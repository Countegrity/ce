"""Countegrity CE: enforce strict sequential counting in Discord channels.

A valid count is exactly the last accepted plus one, by a different person,
with nothing else attached; breaks are deleted on arrival with a transient
notice and the bot's own output is swept after the bot-message TTL or by the
next catch-up/audit pass. The checkpoint is a re-derivable function of the
channel log (``current`` is the newest count by construction), so recent
logs are re-evaluated on every addition and the whole log is re-derived in
bounded sections: a tail fold catches up traffic that arrived while the bot
was down, and a per-channel sweep crawls every section on a rolling daily
rotation (newest counts first; sections proved unchanged are skipped until
their freshness window expires or a gateway gap makes them stale again), so
a deleted or edited count surfaces no matter how long the channel is. A
deleted count below the tip is a permanent hole repaired by admin-confirmed
truncation (the channel is frozen until an admin confirms), a deleted count
at the tip leaves no hole — the ledger below it is still provable — so it is
simply dropped and the count can be written again, and an edited count
self-heals once the message reads as its count again.

Logic lives in :mod:`countegrity.ledger` and :mod:`countegrity.audit`
(pure); this module only marshals Discord I/O and Config state.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import discord
from redbot.core import Config, commands, data_manager
from redbot.core.bot import Red
from redbot.core.utils.chat_formatting import humanize_number, inline

from .audit import SectionStep, next_section, replay_section, span_missing
from .enable import (
    EnableScan,
    LogValidator,
    PendingEnable,
    PendingEvent,
    replay_events,
    violation_reason,
)
from .ledger import (
    ACCEPTED,
    DUPLICATE,
    EXTRA_COMPONENTS,
    GAP_JUMP,
    IGNORED,
    NOT_A_COUNT,
    SAME_AUTHOR,
    WRONG_NUMBER,
    Ledger,
    Record,
    Verdict,
    mask_of_entries,
    mask_range,
    parse_count,
)
from .store import LedgerStore

log = logging.getLogger("red.countegrity.countegrity")

# Arbitrary but fixed: keeps this cog's Config namespace separate.
CONF_IDENTIFIER = 1040432927
_WIPE_CUSTOM_ID = "countegrity:wipe"

# Refusal report: human labels per violation kind, singular and plural.
_VIOLATION_GROUPS = {
    NOT_A_COUNT: ("non-count message", "non-count messages"),
    GAP_JUMP: ("off-sequence number", "off-sequence numbers"),
    DUPLICATE: ("duplicate count", "duplicate counts"),
    WRONG_NUMBER: ("wrong number", "wrong numbers"),
    SAME_AUTHOR: ("same-author count", "same-author counts"),
    EXTRA_COMPONENTS: ("count with extra content", "counts with extra content"),
}

# Live rejection notice per verdict kind; the number-mismatch kinds
# (GAP_JUMP, DUPLICATE, WRONG_NUMBER) build their own sentence instead.
_BREAK_REASON = {
    NOT_A_COUNT: "that message was not a count, so I deleted it",
    SAME_AUTHOR: "counts must alternate between people; you counted last time. Message deleted",
    EXTRA_COMPONENTS: "a count message can contain only the number. Message deleted",
}

# Internal tuning, fixed on purpose: these are the optimal settings for every
# channel. There is no config surface for them, so guild admins have nothing
# extra to manage and behavior cannot drift between deployments. The values
# live in :class:`Tuning`, injected at construction so tests can exercise the
# same flows at a small scale (tiny read caps and section sizes) instead of
# mutating module globals.
AUDIT_PASS_INTERVAL_SECONDS = 600  # per-channel audit pass cadence (~144/day)
AUDIT_SECTION_SIZE = 3_000  # counts per sweep section (one read-budget unit)
AUDIT_READ_PAGES = 30  # history requests per section read (3,000 records max)
HISTORY_PAGE_SLEEP_SECONDS = 0.2  # pacing between history requests (rate-limit budget)
AUDIT_DRAIN_PAGES = 10  # tail fold: history requests the audit may spend per channel per pass
AUDIT_MAX_PASS_SECTIONS = 8  # adaptive sweep backlog ceiling per pass
AUDIT_FRESHNESS_HOURS = 24  # re-derive a section again after this long, even with no gateway gap
ENABLE_CHUNK_PAGES = 20  # history requests per chunk of a whole-log read
CATCH_UP_PAGE_CAP = 5  # history requests per catch-up
CATCH_UP_DEBOUNCE_SECONDS = 2.0  # quiet period before a catch-up re-evaluates
LIVE_NOTICE_COOLDOWN_SECONDS = 5.0  # coalesce break notices within this window
BOT_MESSAGE_TTL_SECONDS = 30.0  # how long the bot's own messages may stay before deletion
REPAIR_NOTICE_DEBOUNCE_SECONDS = 3.0  # coalesce a burst of breaches into one repair notice


@dataclass(frozen=True)
class Tuning:
    """The cog's internal tuning knobs; module constants are the defaults.

    Injected (not monkeypatched): every scaled-down unit test builds a
    :class:`Countegrity` with a small-scale ``Tuning`` so the same code paths
    run against tiny caps (a 300-record enable scan, 100-count sections)
    instead of the full million-record production sizes.
    """

    audit_pass_interval_seconds: float = AUDIT_PASS_INTERVAL_SECONDS
    audit_section_size: int = AUDIT_SECTION_SIZE
    audit_read_pages: int = AUDIT_READ_PAGES
    history_page_sleep_seconds: float = HISTORY_PAGE_SLEEP_SECONDS
    audit_drain_pages: int = AUDIT_DRAIN_PAGES
    audit_max_pass_sections: int = AUDIT_MAX_PASS_SECTIONS
    audit_freshness_hours: float = AUDIT_FRESHNESS_HOURS
    enable_chunk_pages: int = ENABLE_CHUNK_PAGES
    catch_up_page_cap: int = CATCH_UP_PAGE_CAP
    catch_up_debounce_seconds: float = CATCH_UP_DEBOUNCE_SECONDS
    live_notice_cooldown_seconds: float = LIVE_NOTICE_COOLDOWN_SECONDS
    bot_message_ttl_seconds: float = BOT_MESSAGE_TTL_SECONDS
    repair_notice_debounce_seconds: float = REPAIR_NOTICE_DEBOUNCE_SECONDS


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_number(value: Optional[int]) -> str:
    """Render *value* for display; huge values fall back to scientific form.

    ``humanize_number`` quantizes with babel's default precision and raises
    ``decimal.InvalidOperation`` for integers past roughly 10**25, while a
    single Discord message can carry integers up to 2000 digits long, so any
    notice or reply that renders a count is a potential crash site. Values
    that fail to render use a bounded scientific form instead, which also
    keeps every notice within Discord's 2000-character limit.
    """
    if value is None:
        return "?"
    try:
        return humanize_number(value)
    except Exception:  # display-only: the rendering must never crash the handler
        try:
            return _scientific(value)
        except Exception:
            return str(value)


def _scientific(value: int) -> str:
    """A bounded scientific rendering of *value* (7 significant digits).

    Decimal's own ``__format__`` also respects the 28-digit context, so even
    formatting through it fails for a 2000-digit integer: build the digits
    by hand instead, where ``str`` stays exact and the result stays short.
    """
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    rounded = round(magnitude, -(len(str(magnitude)) - 7))
    digits = str(rounded)
    fraction = digits[1:7].ljust(6, "0")
    return f"{sign}{digits[0]}.{fraction}e{len(digits) - 1:+d}"


class WipeConfirmationView(discord.ui.View):
    """Confirm step for the missing-count repair.

    Persistent (stable ``custom_id``, ``timeout=None``): re-attached with
    ``bot.add_view`` on load so button interactions dispatch here.
    """

    def __init__(self, cog: "Countegrity") -> None:
        super().__init__(timeout=None)
        self.cog = cog

    @discord.ui.button(
        label="Confirm repair", style=discord.ButtonStyle.danger, custom_id=_WIPE_CUSTOM_ID
    )
    async def confirm_repair(
        self, interaction: discord.Interaction, button: discord.ui.Button
    ) -> None:
        await self.cog._confirm_wipe(interaction)


class _ProgressReply:
    """The reply of a command that works for a while: posted once, then edited.

    Used by ``setchannel``, whose whole-log validation can run for minutes; the
    invoker must be able to tell that apart from a hang. An edit that cannot
    land (the message was deleted, the channel rate-limits) falls back to a
    fresh message so the outcome still reaches the invoker, and a send that
    fails too is swallowed rather than failing the work.
    """

    def __init__(self, ctx: commands.Context) -> None:
        self._ctx = ctx
        self._message: Optional[discord.Message] = None

    async def post(self, text: str) -> None:
        self._message = await self._ctx.send(text)

    async def update(self, text: str) -> None:
        """Show *text*: an edit of the posted reply, or a fresh message if not."""
        message = self._message
        if message is not None:
            try:
                await message.edit(content=text)
                return
            except (discord.Forbidden, discord.HTTPException):
                pass  # rate-limited or gone: post a fresh message instead
        with contextlib.suppress(discord.Forbidden, discord.HTTPException):
            self._message = await self._ctx.send(text)


class _AuthorLockKeyword(commands.Converter):
    """The leading `before`/`off` keyword of ``count allowsame``.

    A keyword-only converter: the command takes ``[keyword] [limit]`` so a
    bare number still lands in ``limit`` and ``before N`` / ``off`` parse
    the way the docs describe them.
    """

    async def convert(self, ctx: commands.Context, argument: str) -> str:
        keyword = argument.lower()
        if keyword in ("before", "off"):
            return keyword
        raise commands.BadArgument("expected `before`, `off` or a number")


class Countegrity(commands.Cog):
    """Enforce strict sequential counting in configured channels.

    Every message must be exactly the previous count plus one, by a
    different person, with nothing else; breaks are deleted on arrival with
    a transient notice. Enabling is refused when the existing log cannot
    form a clean sequence from 1. Recent logs are re-evaluated on every
    addition and the whole log is re-derived in bounded sections on a daily
    rotation, so tampering is caught while the bot is offline no matter how
    long the channel is: a deleted count below the tip raises an
    admin-confirmed truncation notice (the channel is frozen until then); a
    deleted tip leaves no hole and simply rolls the ledger back so the
    count can be written again; an edited count self-heals once the message
    reads as its count again.
    """

    def __init__(
        self,
        bot: Red,
        config: Optional[Config] = None,
        *,
        tuning: Optional[Tuning] = None,
        store_dir: Optional[Path] = None,
    ) -> None:
        self.bot = bot
        self.tuning = tuning or Tuning()
        self.config = config or Config.get_conf(
            self, identifier=CONF_IDENTIFIER, force_registration=True
        )
        self.config.register_guild(channels={})

        # The ledger's number -> message id mapping lives in a per-channel
        # append-only store under Red's data dir instead of in Config, so the
        # hand-editable Config JSON stays small whatever the count. Tests and
        # unset-up Red instances fall back to the Config-ledger mode.
        self._stores: dict[int, LedgerStore] = {}
        self._store_dir: Optional[Path] = store_dir
        if self._store_dir is None:
            try:
                self._store_dir = data_manager.cog_data_path(self)
            except Exception:
                self._store_dir = None

        self._audit_task: Optional[asyncio.Task] = None
        self._catch_ups: dict[int, asyncio.Task] = {}
        # Channels whose log is currently being validated by ``setchannel``:
        # their live events are queued here and replayed into the derivation,
        # instead of being handled (there is no checkpoint yet) or dropped.
        self._pending_enables: dict[int, PendingEnable] = {}
        self._locks: dict[int, asyncio.Lock] = {}
        self._live_notices: dict[int, tuple[discord.Message, float]] = {}
        self._notice_cleanup_tasks: dict[int, asyncio.Task] = {}
        self._notice_views: dict[int, discord.ui.View] = {}
        self._repairing: set[int] = set()  # channels currently mid-wipe
        self._repair_notices: dict[int, asyncio.Task] = {}  # debounced repair posts
        self._repair_args: dict[int, dict[str, Any]] = {}  # oldest queued breach per channel
        # Gateway-gap tracking for the audit: while the websocket is down the
        # cog sees no events, so every section verified before the gap may be
        # stale and must be re-audited; sections verified after the last gap
        # end are provably unchanged and skipped to save rate-limit budget.
        self._gateway_down_at: Optional[float] = None
        self._last_gap_ended_at: str = _now_iso()  # a fresh cog has seen no gateway yet

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #

    async def cog_load(self) -> None:
        self._audit_task = asyncio.create_task(self._audit_loop())

    async def cog_unload(self) -> None:
        if self._audit_task is not None:
            self._audit_task.cancel()
        tasks = [
            task
            for slot in (self._catch_ups, self._notice_cleanup_tasks, self._repair_notices)
            for task in slot.values()
        ]
        self._catch_ups.clear()
        self._notice_cleanup_tasks.clear()
        self._repair_notices.clear()
        self._repair_args.clear()  # a queued breach must not freeze a channel after unload
        for pending in self._pending_enables.values():
            pending.close_now()  # a running validation's events go back to the live path
        self._pending_enables.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        stores = list(self._stores.values())
        self._stores.clear()
        for store in stores:
            await store.close()

    # ------------------------------------------------------------------ #
    # state helpers
    # ------------------------------------------------------------------ #

    def _lock_for(self, channel_id: int) -> asyncio.Lock:
        lock = self._locks.get(channel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[channel_id] = lock
        return lock

    @staticmethod
    def _cancel_task(slot: dict[int, asyncio.Task], key: int) -> None:
        """Cancel and drop *slot*'s task for *key*, if one is pending."""
        pending = slot.pop(key, None)
        if pending is not None and not pending.done():
            pending.cancel()

    @staticmethod
    def _schedule_task(
        slot: dict[int, asyncio.Task], key: int, coro: Coroutine[Any, Any, None]
    ) -> asyncio.Task:
        """Replace *slot*'s task for *key* with a fresh one running *coro*."""
        Countegrity._cancel_task(slot, key)
        task = asyncio.create_task(coro)
        slot[key] = task
        return task

    @staticmethod
    def _drop_task_if_ours(slot: dict[int, asyncio.Task], key: int, task: asyncio.Task) -> None:
        """Drop *task* from *slot* for *key* if it still owns the slot."""
        if slot.get(key) is task:
            slot.pop(key, None)

    @staticmethod
    def _new_state() -> dict[str, Any]:
        return {
            "current": 0,
            "last_author": None,
            "last_message_id": None,
            "ledger": {},
            "notice": None,
            "last_full_scan": None,
            "allow_same_before": 0,  # author lock: no same-author increments by default
            "audit": {"next_top": None, "sections": {}},  # sweep walk position + freshness
        }

    def _store_for(self, channel: discord.TextChannel) -> Optional[LedgerStore]:
        """The channel's ledger store, created lazily (or ``None`` in Config mode)."""
        if self._store_dir is None:
            return None
        store = self._stores.get(channel.id)
        if store is None:
            store = LedgerStore(self._store_dir / f"ledger-{channel.id}.cg")
            self._stores[channel.id] = store
        return store

    async def _drop_store(self, channel_id: int) -> None:
        """Close and delete the channel's store, if one exists."""
        store = self._stores.pop(channel_id, None)
        if store is not None:
            await store.delete()

    def _store_mode(self) -> bool:
        return self._store_dir is not None

    def _content_intent_missing(self) -> bool:
        """True when the privileged Message Content intent is unavailable.

        Without it every message and every history record arrives with empty
        content (Discord strips it), so enforcing on one would classify each
        count as not-a-count and delete the whole channel. The intent is only
        checked at enable, so it can be lost at runtime (a portal toggle, a
        restore); every enforcement path re-checks and stands down instead of
        shredding the channel until it is back.
        """
        return not bool(getattr(getattr(self.bot, "intents", None), "message_content", False))

    @staticmethod
    def _entries_of(state: dict[str, Any]) -> dict[int, int]:
        """The ledger as {number: message_id} with int keys; corrupt rows are dropped.

        Never raises: the checkpoint is re-derivable from the channel log, so
        a poisoned ledger row must not crash an event listener (the daily
        scan rebuilds it).
        """
        raw = state.get("ledger") or {}
        if not isinstance(raw, dict):
            return {}
        entries: dict[int, int] = {}
        dropped = 0
        for key, value in raw.items():
            try:
                entries[int(key)] = int(value)
            except (TypeError, ValueError):
                dropped += 1
        if dropped:
            log.warning("dropped %d unreadable ledger row(s) from stored state", dropped)
        return entries

    def _checkpoint_unproven(self, state: dict[str, Any]) -> bool:
        """True when the state records progress its ledger rows cannot prove.

        A healthy ledger is exactly the numbers ``1..current``: an accepted
        count is always ``current + 1``, so no number at or below the tip is
        ever absent. The store cache is the live path's ledger and a cancelled
        or superseded fold leaves it ahead of the durable scalars until a save
        syncs them (``_live_ledger``, ``refresh_cache``), so rows *above*
        ``current`` are routine and prove nothing either way; only a number at
        or below the tip that is missing from the rows is a lost ledger (a
        corrupted or missing store file), which the sweep cannot cross and must
        re-derive from the channel log instead.
        """
        try:
            current = int(state.get("current", 0))
        except (TypeError, ValueError):
            return False
        if current <= 0:
            return False
        covered = mask_of_entries(self._entries_of(state))
        recorded = mask_range(1, current)
        return covered & recorded != recorded

    @staticmethod
    def _record_from_message(message: discord.Message) -> Record:
        return Record(
            message_id=message.id,
            content=message.content or "",
            author_id=message.author.id,
            is_bot=bool(getattr(message.author, "bot", False)),
            webhook_id=getattr(message, "webhook_id", None),
            has_extra_components=bool(
                message.embeds
                or message.attachments
                or message.stickers
                or message.reference
                or getattr(message, "poll", None)
                or getattr(message, "activity", None)
            ),
            created_at=getattr(message, "created_at", None),
            pinned=bool(getattr(message, "pinned", False)),
        )

    def _ledger_from_state(
        self, channel: discord.TextChannel, state: dict[str, Any]
    ) -> Optional[Ledger]:
        """The checkpoint as a Ledger, or ``None`` when the stored state is unusable.

        Callers treat ``None`` as "no state": a corrupted checkpoint must not
        crash a listener, and the daily scan re-derives the ledger from the
        channel log to heal it. In store mode the entries dict is the store's
        cache, adopted (not copied) so the live path never iterates the
        ledger; the caller must hold the channel lock to mutate it.
        """
        try:
            current = int(state.get("current", 0))
            allow_same_before = int(state.get("allow_same_before", 0))
        except (TypeError, ValueError):
            return None
        if current < 0 or allow_same_before < 0:
            return None
        store = self._store_for(channel)
        if store is not None:
            entries = store.entries  # the cache; ensured loaded by _get_state
            adopt = True
            # a scan that mutated these rows without saving (a cancelled or
            # superseded catch-up) left the derived fields behind them
            store.refresh_cache()
        else:
            entries = self._entries_of(state)
            adopt = False
        if current > 0 and not entries:
            return None  # recorded progress with no ledger rows cannot be trusted
        ledger = Ledger(
            current=current,
            last_author=state.get("last_author"),
            entries=entries,
            allow_same_before=allow_same_before,
            _adopt=adopt,
        )
        if adopt:
            # seed the mask from the store's cache so the live path never
            # re-derives it from the entries (O(1) per message, whatever N)
            ledger._mask = store.mask
        return ledger

    @staticmethod
    def _provable_run(store: LedgerStore, current: int) -> Optional[tuple[int, int]]:
        """The store cache's run past *current* as ``(tip, mask)``, or ``None``.

        Provable means the cache holds every number from ``current + 1``
        through its own tip: the live and fold paths only ever append accepted
        counts, so a dense run is their own work, while a sparse one is a
        seeded or rolled-back ledger the log must stay the source for.
        """
        width = store.max_number - current
        if width <= 0 or store.mask >> (current + 1) != (1 << width) - 1:
            return None
        return store.max_number, store.mask

    async def _live_ledger(
        self, channel: discord.TextChannel, state: dict[str, Any]
    ) -> Optional[Ledger]:
        """The checkpoint as the live path must see it: the durable scalars,
        advanced to the store cache tip when that run is provable.

        The cache is the live path's entry source and a fold mutates it before
        its save wins, so the cache routinely sits ahead of the durable
        scalars (a superseded catch-up is cancelled at its save and leaves it
        there). Judging a new count against the stale scalars would delete the
        very count the channel is waiting for, so the checkpoint is advanced
        (never backwards) over the provable run. The advance is only sound
        when the run's tip can be *proven*: fetching the tip's message both
        recovers the author lock (the cache stores no authors) and shows the
        count still exists. A tip that cannot be fetched -- deleted while the
        bot was down, so no delete event rolled it back, or a fetch that failed
        outright -- is no more provable than a deleted mid-sequence count,
        exactly as in :meth:`_fold_from_cache`: the durable checkpoint stays
        the base, so the incoming count is judged (and rejected) against it
        instead of being accepted over a count that may be missing. The log is
        left to re-derive the rest.
        """
        ledger = self._ledger_from_state(channel, state)
        if ledger is None:
            return None
        store = self._store_for(channel)
        if store is None:
            return ledger  # Config mode: the state carries its own ledger
        run = self._provable_run(store, ledger.current)
        if run is None:
            return ledger
        tip_number, mask = run
        tip_mid = store.entries[tip_number]
        tip_message = await self._fetch_or_none(channel, tip_mid)
        if store.entries.get(tip_number) != tip_mid:
            # the cache was trimmed while the tip was fetched: stay on the
            # durable checkpoint and let the fold re-derive from the log
            return ledger
        if tip_message is None:
            # the tip's message does not exist: the cache run past the
            # checkpoint is not provable, so the durable checkpoint is the
            # judgement base
            return ledger
        ledger.current = tip_number
        ledger._mask = mask
        ledger.last_author = self._record_from_message(tip_message).author_id
        return ledger

    def _visible_tip(self, channel: discord.TextChannel, state: dict[str, Any]) -> int:
        """The newest recorded count, without proving its message exists.

        The delete and edit handlers act on a message that has just changed,
        so a fetch can prove nothing about the tip (it may be the very message
        that is gone): they need the *visible* tip -- the store cache's dense
        run past the durable scalars, the live path's own appends -- to tell a
        tip change (a no-hole rollback) from a mid-sequence breach. Judging
        them against the lagging scalars would freeze the channel behind a
        repair notice instead.
        """
        try:
            current = int(state.get("current", 0))
        except (TypeError, ValueError):
            return 0
        ledger = self._ledger_from_state(channel, state)
        if ledger is None:
            return current
        store = self._store_for(channel)
        run = self._provable_run(store, ledger.current) if store is not None else None
        return run[0] if run is not None else ledger.current

    def _state_from_ledger(
        self, state: dict[str, Any], ledger: Ledger, last_message_id: Optional[int] = None
    ) -> dict[str, Any]:
        """A copy of *state* with the checkpoint fields replaced by the ledger.

        Non-mutating on purpose: callers keep *state* as a pristine snapshot
        for the ``_save_state_if_unchanged`` merge guard. In store mode the
        heavy ``ledger`` field is carried as the live dict plus its bitset
        mask (``_mask``) and stripped from Config by ``_save_state``; in
        Config mode it is serialized to string keys as before.
        """
        new_state = dict(state)
        new_state["current"] = ledger.current
        new_state["last_author"] = ledger.last_author
        if last_message_id is not None:
            new_state["last_message_id"] = last_message_id
        if self._store_mode():
            new_state["ledger"] = ledger.entries
            new_state["_mask"] = ledger.mask
        else:
            new_state["ledger"] = {str(n): mid for n, mid in ledger.entries.items()}
        return new_state

    def _mark_sections_verified(self, state: dict[str, Any], current: int) -> None:
        """Stamp every section an enable scan just re-derived as fresh.

        The enable scan replays the log from the channel start, so every section
        covering ``1..current`` was verified by that read; recording it keeps
        the sweep from re-reading the same log for nothing within the freshness
        window. Only a scan that read the whole log calls this: a truncated
        scan proves nothing above its cap.
        """
        if current < 1:
            return
        size = self.tuning.audit_section_size
        audit = dict(state.get("audit") or {})
        sections = dict(audit.get("sections") or {})
        stamp = _now_iso()
        for index in range((current - 1) // size + 1):
            sections[str(index)] = stamp
        audit["sections"] = sections
        state["audit"] = audit

    async def _get_state(self, channel: discord.TextChannel) -> Optional[dict[str, Any]]:
        """The channel state with the ledger as a string-keyed mapping (the
        Config-era view, for callers that snapshot or inspect it)."""

        channels = await self.config.guild(channel.guild).channels()
        raw = channels.get(str(channel.id))
        if raw is None:
            return None
        if not self._store_mode():
            return raw
        store = self._store_for(channel)
        await store.ensure_loaded()
        legacy = raw.get("ledger")
        if legacy and not store.entries:
            # a ledger left in Config by an older install: adopt it into the
            # store and write the stripped scalars back right away, so the
            # shrink is unconditional instead of deferred to the next save
            await store.replace_all(self._entries_of({"ledger": legacy}))
            scalars = {k: v for k, v in raw.items() if k not in ("ledger", "_mask")}
            await self._save_state(channel, scalars)
        state = dict(raw)
        state.pop("ledger", None)
        state.pop("_mask", None)
        state["ledger"] = {str(n): mid for n, mid in store.entries.items()}
        state["_mask"] = store.mask  # already-known bitset for _save_state
        return state

    async def _get_state_fast(self, channel: discord.TextChannel) -> Optional[dict[str, Any]]:
        """The channel state with the store cache attached by reference: the
        O(1) view for the live paths, which never materialize the ledger."""

        channels = await self.config.guild(channel.guild).channels()
        raw = channels.get(str(channel.id))
        if raw is None:
            return None
        if not self._store_mode():
            return raw
        store = self._store_for(channel)
        await store.ensure_loaded()
        legacy = raw.get("ledger")
        if legacy and not store.entries:
            await store.replace_all(self._entries_of({"ledger": legacy}))
            scalars = {k: v for k, v in raw.items() if k not in ("ledger", "_mask")}
            await self._save_state(channel, scalars)
        state = dict(raw)
        state.pop("ledger", None)
        state.pop("_mask", None)
        state["ledger"] = store.entries  # the cache, by reference (no copy)
        state["_mask"] = store.mask
        return state

    async def _save_state(self, channel: discord.TextChannel, state: dict[str, Any]) -> None:
        store = self._store_for(channel) if self._store_mode() else None
        if store is None:
            await self.config.guild(channel.guild).channels.set_raw(str(channel.id), value=state)
            return
        await store.ensure_loaded()
        ledger = state.get("ledger")
        if ledger is not None:
            if isinstance(next(iter(ledger), None), int):
                # int-keyed views (live accepts, fold, audit merges) carry the
                # structural guarantee: kept mids are unchanged, so the sync
                # can skip the fingerprint without losing safety
                entries = ledger  # hot path: already int-keyed, no coercion
                trust = True
            else:
                entries = self._entries_of(state)  # rare: string-keyed rows
                trust = False
            await store.sync(entries, mask_hint=state.get("_mask"), trust_mask=trust)
        scalars = {k: v for k, v in state.items() if k not in ("ledger", "_mask")}
        await self.config.guild(channel.guild).channels.set_raw(str(channel.id), value=scalars)

    async def _save_state_if_unchanged(
        self, channel: discord.TextChannel, snapshot: dict[str, Any], new_state: dict[str, Any]
    ) -> bool:
        """Persist *new_state* unless live traffic moved the checkpoint first.

        (Merge guard for the lock-free scans and catch-ups.) On refusal the
        store cache is reverted to the file, so an adopted ledger that
        mutated the cache without its save winning never strands the
        checkpoint ahead of the durable state.
        """
        current = await self._get_state_fast(channel)
        if current is None:
            return False
        if (current.get("current"), current.get("last_message_id")) != (
            snapshot.get("current"),
            snapshot.get("last_message_id"),
        ):
            store = self._store_for(channel)
            if store is not None:
                await store.revert_to_file()
            return False
        await self._save_state(channel, new_state)
        return True

    async def _fetch_or_none(
        self, channel: discord.TextChannel, message_id: int
    ) -> Optional[discord.Message]:
        try:
            return await channel.fetch_message(message_id)
        except discord.NotFound:
            return None
        except (discord.Forbidden, discord.HTTPException):
            return None

    async def _event_channel(self, channel_id: int) -> Optional[discord.TextChannel]:
        """The counting channel for a raw event, or ``None`` (not a counting text channel, or the cog is disabled there)."""
        channel = self.bot.get_channel(channel_id)
        if (
            channel is None
            or not isinstance(channel, discord.TextChannel)
            or channel.guild is None
        ):
            return None
        if await self.bot.cog_disabled_in_guild(self, channel.guild):
            return None
        return channel

    # ------------------------------------------------------------------ #
    # events
    # ------------------------------------------------------------------ #

    @commands.Cog.listener("on_message_without_command")
    async def on_message_without_command(self, message: discord.Message) -> None:
        """Live check: evaluate every new message in a counting channel."""
        if message.author.bot:
            return
        channel = message.channel
        guild = getattr(channel, "guild", None)
        if guild is None or not isinstance(channel, discord.TextChannel):
            return
        if await self.bot.cog_disabled_in_guild(self, guild):
            return
        pending = self._pending_enables.get(channel.id)
        if pending is not None and await pending.record(
            PendingEvent.message(self._record_from_message(message))
        ):
            return  # the enable's validation replays it against the derivation
        async with self._lock_for(channel.id):
            await self._handle_message(message)

    async def _handle_message(self, message: discord.Message) -> None:
        """Process one message under the channel lock (the testable core)."""
        channel = message.channel  # type: ignore[attr-defined]  # TextChannel by caller
        if self._content_intent_missing():
            log.warning(
                "Message Content intent is unavailable; standing down in %s", channel.id
            )
            return
        state = await self._get_state_fast(channel)
        if state is None:
            return
        if state.get("notice") is not None or channel.id in self._repair_args:
            # Hole-in-ledger: the channel is frozen until an admin confirms
            # the repair (or until the debounced repair notice is posted for a
            # breach still queued). The repair notice is the channel's most
            # recent message, so every other message is blocked to keep it
            # there.
            await self._delete_message(message)
            return
        ledger = await self._live_ledger(channel, state)
        if ledger is None:
            log.warning("ignoring message in %s: stored checkpoint is unreadable", channel.id)
            return
        verdict = ledger.ingest(self._record_from_message(message))
        if verdict.kind == ACCEPTED:
            await self._save_state(
                channel, self._state_from_ledger(state, ledger, last_message_id=message.id)
            )
            await self._clear_stale_live_notice(channel)
        elif verdict.kind == IGNORED:
            return
        else:
            await self._delete_message(message)
            text = self._break_notice_text(verdict, offender_id=message.author.id)
            await self._post_live_notice(channel, text, offender_ids=(message.author.id,))
        self._schedule_catch_up(channel)

    @commands.Cog.listener("on_raw_message_delete")
    async def on_raw_message_delete(self, payload: discord.RawMessageDeleteEvent) -> None:
        """A deleted count below the tip is a permanent hole: queue the repair notice.

        A deleted count at the tip leaves no hole — the ledger below it is
        still provable — so it is dropped from the ledger and the checkpoint
        rolls back instead (see :meth:`_drop_deleted_tip`). A deleted repair
        notice is re-posted on the spot, since its id matches no ledger row.
        """
        channel = await self._event_channel(payload.channel_id)
        if channel is None:
            return
        if channel.id in self._repairing:
            return  # mid-wipe: these deletions are ours
        pending = self._pending_enables.get(channel.id)
        if pending is not None and await pending.record(PendingEvent.delete(payload.message_id)):
            return  # a counted message deleted mid-validation refuses the enable
        async with self._lock_for(channel.id):
            await self._handle_deleted_message(channel, payload.message_id)

    @commands.Cog.listener("on_raw_bulk_message_delete")
    async def on_raw_bulk_message_delete(self, payload: discord.RawBulkMessageDeleteEvent) -> None:
        """A batch delete is only ever reported here, one event for many ids.

        discord.py dispatches ``on_raw_message_delete`` per message for single
        deletions only; a mod's multi-select, a purge by another bot and
        ``[p]cleanup`` all arrive as one bulk event. Ignoring it would leave a
        purged tip unrepaired: the checkpoint keeps claiming counts whose
        messages are gone, and the users' real next count is deleted as a
        duplicate. Newest-first, so a purged suffix rolls back exactly like the
        same deletions arriving one at a time.
        """
        channel = await self._event_channel(payload.channel_id)
        if channel is None:
            return
        if channel.id in self._repairing:
            return  # mid-wipe: these deletions are ours
        pending = self._pending_enables.get(channel.id)
        if pending is not None and await pending.record(
            *[PendingEvent.delete(message_id) for message_id in payload.message_ids]
        ):
            return
        async with self._lock_for(channel.id):
            for message_id in sorted(payload.message_ids, reverse=True):
                await self._handle_deleted_message(channel, message_id)

    async def _handle_deleted_message(self, channel: discord.TextChannel, message_id: int) -> None:
        """Reconcile the checkpoint with one deleted message (lock held)."""
        state = await self._get_state(channel)
        if state is None:
            return
        notice = state.get("notice")
        if notice is not None and notice.get("message_id") == message_id:
            # The pending repair notice's own message was deleted (a mod,
            # a purge, automod). Its id matches no ledger row, so it would
            # otherwise be passed over and the freeze would stay silent
            # until the next audit pass: re-post it on the spot.
            await self._ensure_notice_visible(channel, state)
            return
        entries = self._entries_of(state)
        number = next((n for n, mid in entries.items() if mid == message_id), None)
        if number is None:
            return
        # Judge against the *visible* tip, not the durable scalar: the scalars
        # can lag the store cache after a cancelled or superseded fold, and a
        # deleted visible tip must roll back, not freeze the channel behind a
        # repair notice. The deleted message may be the tip itself, so its
        # existence proves nothing here.
        tip = self._visible_tip(channel, state)
        if number == tip:
            await self._drop_deleted_tip(channel, state, number)
            return
        self._queue_repair_notice(
            channel,
            {
                "missing_number": number,
                "known_good": number - 1,
                "anchor_message_id": entries.get(number - 1),
            },
        )

    @commands.Cog.listener("on_raw_message_edit")
    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent) -> None:
        """An edited count message that no longer reads as its number is a breach.

        Below the tip it is reversible: the author can edit the message back
        and the notice (with its truncation button) clears itself on the
        spot. At the tip it is auto-enforced instead: the broken message is
        deleted and the count rolls back, with the same transient notice as
        other automatic enforcement, naming the user who edited the tip.
        """
        channel = await self._event_channel(payload.channel_id)
        if channel is None:
            return
        if self._content_intent_missing():
            # every fetched message reads as empty: an edit on the tip would
            # be "enforced" away, deleting real counts
            log.warning(
                "Message Content intent is unavailable; standing down in %s", channel.id
            )
            return
        pending = self._pending_enables.get(channel.id)
        if pending is not None and await pending.record(PendingEvent.edit(payload.message_id)):
            return  # the validated content is gone: the enable refuses on replay
        async with self._lock_for(channel.id):
            state = await self._get_state(channel)
            if state is None:
                return
            # The visible checkpoint, not the (possibly lagging) durable
            # scalar: the store cache may hold counts a cancelled/superseded
            # fold never saved, and an edited *visible* tip must auto-enforce,
            # not freeze. The edited message may be the tip itself, so its
            # existence proves nothing here.
            tip = self._visible_tip(channel, state)
            notice = state.get("notice")
            if notice is not None and notice.get("offender_message_id") == payload.message_id:
                # The noticed message was edited again: restored to a valid
                # state resolves the breach, anything else keeps the notice.
                if await self._try_heal_edit_notice(channel, state, payload.message_id):
                    await self._save_state(channel, state)
                    return
                # A still-broken edit at the tip is auto-enforced (the count
                # rolls back), which also resolves the stale notice.
                if notice.get("missing_number") == tip:
                    message = await self._fetch_or_none(channel, payload.message_id)
                    if message is not None:
                        await self._delete_message(message)
                    await self._drop_deleted_tip(channel, state, int(notice["missing_number"]))
                    # Only the message's author can edit it, so the fetched
                    # message names the editor; a stored notice without one
                    # covers the (rare) case where the message is gone too.
                    offender_id = (
                        self._record_from_message(message).author_id
                        if message is not None
                        else notice.get("offender_id")
                    )
                    if offender_id is not None:
                        await self._post_live_notice(
                            channel,
                            self._edited_tip_notice_text(
                                int(notice["missing_number"]), offender_id
                            ),
                            offender_ids=(offender_id,),
                        )
                return
            entries = self._entries_of(state)
            number = next((n for n, mid in entries.items() if mid == payload.message_id), None)
            if number is None:
                return
            message = await self._fetch_or_none(channel, payload.message_id)
            if message is None:
                return  # deleted; the delete handler owns it
            record = self._record_from_message(message)
            if self._is_count_record(record, number):
                return  # still the same count, nothing else attached
            if number == tip:
                # The tip no longer reads as its count; deleting it is
                # automatic enforcement, not a breach: it leaves no hole and
                # the count can simply be written again. Like any other
                # automatic enforcement, the transient notice names the user
                # who made the tip unreadable.
                await self._delete_message(message)
                await self._drop_deleted_tip(channel, state, number)
                await self._post_live_notice(
                    channel,
                    self._edited_tip_notice_text(number, record.author_id),
                    offender_ids=(record.author_id,),
                )
                return
            self._queue_repair_notice(
                channel,
                {
                    "missing_number": number,
                    "known_good": number - 1,
                    "kind": "edit",
                    "offender_message_id": payload.message_id,
                    "offender_id": record.author_id,
                    "anchor_message_id": entries.get(number - 1),
                },
            )

    @commands.Cog.listener("on_guild_channel_delete")
    async def on_guild_channel_delete(self, channel: discord.abc.GuildChannel) -> None:
        """Drop state (and the pending notice) when the channel is gone."""
        guild = getattr(channel, "guild", None)
        if guild is None:
            return
        async with self._lock_for(channel.id):
            channels = await self.config.guild(guild).channels()
            state = channels.pop(str(channel.id), None)
            if state is not None:
                await self.config.guild(guild).channels.set(channels)
                notice = state.get("notice") or {}
                self._notice_views.pop(notice.get("message_id"), None)
            self._locks.pop(channel.id, None)
            await self._drop_store(channel.id)
            self._live_notices.pop(channel.id, None)
            self._cancel_notice_cleanup(channel.id)
            self._cancel_task(self._catch_ups, channel.id)
            self._cancel_task(self._repair_notices, channel.id)
            self._repair_args.pop(channel.id, None)
            pending = self._pending_enables.pop(channel.id, None)
            if pending is not None:
                pending.close_now()  # the channel is gone: the enable will refuse

    # ------------------------------------------------------------------ #
    # live notices
    # ------------------------------------------------------------------ #

    async def _post_live_notice(
        self,
        channel: discord.TextChannel,
        text: str,
        offender_ids: Optional[tuple[int, ...]] = None,
    ) -> None:
        """Post or update the channel's transient notice (a break or a reply).

        A notice newer than the cooldown is edited in place (a burst of
        breaks coalesces); otherwise a fresh message is sent. Either way it
        self-deletes after the bot-message TTL. Only *offender_ids* may be
        pinged.
        """
        now = time.monotonic()
        cooldown = self.tuning.live_notice_cooldown_seconds
        mentions = self._allowed_mentions_for(offender_ids)
        previous = self._live_notices.get(channel.id)
        if previous is not None:
            message, posted = previous
            if now - posted < cooldown:
                # coalesce into the standing notice
                with contextlib.suppress(discord.HTTPException):
                    await message.edit(content=text, allowed_mentions=mentions)
                    self._live_notices[channel.id] = (message, now)
                    self._schedule_notice_cleanup(channel, message)
                    return
        try:
            message = await channel.send(text, silent=True, allowed_mentions=mentions)
        except (discord.Forbidden, discord.HTTPException):
            log.warning(
                "cannot post live notice in %s (%d); send failed",
                channel.id,
                channel.guild.id,
            )
            return
        self._live_notices[channel.id] = (message, now)
        self._schedule_notice_cleanup(channel, message)

    @staticmethod
    def _allowed_mentions_for(offender_ids: Optional[tuple[int, ...]]) -> discord.AllowedMentions:
        """The mention policy for a notice: only named offenders are pingable."""
        if offender_ids:
            # AllowedMentions.to_dict() resolves ``user.id`` per entry, so it
            # wants Snowflakes, not bare ids (same rule as history/delete_messages).
            return discord.AllowedMentions(
                users=[discord.Object(id=oid) for oid in offender_ids],
                everyone=False,
                roles=False,
            )
        return discord.AllowedMentions.none()

    def _cancel_notice_cleanup(self, channel_id: int) -> None:
        """Stop the pending self-deletion (if any) for a channel's live notice."""
        self._cancel_task(self._notice_cleanup_tasks, channel_id)

    def _schedule_notice_cleanup(
        self, channel: discord.TextChannel, message: discord.Message
    ) -> None:
        """(Re)arm the deletion of *message* after the bot-message TTL."""
        self._schedule_task(
            self._notice_cleanup_tasks, channel.id, self._run_notice_cleanup(channel, message)
        )

    async def _run_notice_cleanup(
        self, channel: discord.TextChannel, message: discord.Message
    ) -> None:
        task = asyncio.current_task()
        try:
            await asyncio.sleep(self.tuning.bot_message_ttl_seconds)
            entry = self._live_notices.get(channel.id)
            if entry is None or entry[0].id != message.id:
                return  # a valid count cleared it, or a newer notice replaced it
            self._live_notices.pop(channel.id, None)
            await self._delete_message(message)
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("notice cleanup failed for %s", channel.id)
        finally:
            self._drop_task_if_ours(self._notice_cleanup_tasks, channel.id, task)

    async def _clear_stale_live_notice(self, channel: discord.TextChannel) -> None:
        previous = self._live_notices.pop(channel.id, None)
        self._cancel_notice_cleanup(channel.id)
        if previous is None:
            return
        message, _ = previous
        with contextlib.suppress(discord.HTTPException, discord.Forbidden):
            await message.delete()

    @staticmethod
    def _break_notice_text(verdict: Verdict, offender_id: int) -> str:
        """The rejection notice for *verdict*, naming the message's author."""
        who = f"<@{offender_id}>, "
        expected = _format_number(verdict.expected)
        reason = _BREAK_REASON.get(verdict.kind)
        if reason is not None:
            return f"{who}{reason}. Next count: {expected}."
        number = _format_number(verdict.number)
        return f"{who}expected {expected}, got {number}. Message deleted. Next count: {expected}."

    @staticmethod
    def _edited_tip_notice_text(number: int, offender_id: int) -> str:
        """The transient notice for an auto-enforced edited tip, naming the editor.

        The tip's message no longer reads as its count, so automatic
        enforcement deleted it and rolled the count back; the same shape as
        every other automatic-enforcement notice: who, what happened, next.
        """
        who = f"<@{offender_id}>, "
        number_text = _format_number(number)
        return (
            f"{who}the message that counts {number_text} no longer reads as {number_text}, "
            f"so I deleted it. Next count: {number_text}."
        )

    # ------------------------------------------------------------------ #
    # catch-up: re-evaluate recent logs on every new addition
    # ------------------------------------------------------------------ #

    def _schedule_catch_up(self, channel: discord.TextChannel) -> None:
        self._schedule_task(self._catch_ups, channel.id, self._run_catch_up(channel))

    async def _run_catch_up(self, channel: discord.TextChannel) -> None:
        task = asyncio.current_task()
        try:
            await asyncio.sleep(self.tuning.catch_up_debounce_seconds)
            await self._catch_up(channel)
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("catch-up failed for %s", channel.id)
        finally:
            self._drop_task_if_ours(self._catch_ups, channel.id, task)

    async def _catch_up(self, channel: discord.TextChannel) -> None:
        """Replay everything newer than the checkpoint and reconcile state."""
        snapshot = await self._get_state_fast(channel)
        if snapshot is None or snapshot.get("last_message_id") is None:
            return
        await self._fold_tail(channel, snapshot, page_cap=self.tuning.catch_up_page_cap)

    async def _reconcile_tail(self, channel: discord.TextChannel) -> None:
        """Fold everything newer than a re-derived checkpoint before live counting.

        The checkpoint recovery re-derives the whole log in bounded chunks; a
        channel whose log still moved while it read is restored only once the
        whole unread tail is folded into the derivation, so the first live
        counts are judged against the true tip instead of being deleted as gap
        jumps. Folds in bounded pages; the lock is held by the caller so no live
        traffic can outrun it.

        Read-only (``enforce=False``): the recovery is documented to delete
        nothing, so the unvalidated tail is folded for its checkpoint only --
        its violations are left for the daily sweep to enforce, never deleted
        on sight by the recovery.
        """
        while True:
            snapshot = await self._get_state(channel)
            if (
                snapshot is None
                or snapshot.get("last_message_id") is None
                or snapshot.get("notice") is not None
            ):
                return
            more = await self._fold_tail(
                channel, snapshot, page_cap=self.tuning.catch_up_page_cap, enforce=False
            )
            if not more:
                return

    async def _fold_tail(
        self,
        channel: discord.TextChannel,
        snapshot: dict[str, Any],
        *,
        page_cap: int,
        enforce: bool = True,
    ) -> bool:
        """One bounded tail fold: replay *page_cap* pages newer than the
        checkpoint into it. Returns True when the read hit the cap, so the
        audit's drain loop knows more traffic may remain. The store-cache
        absorb returns ``True`` only when it could *not* fold everything in
        one page past the cache: an absorb that reached the log's tip reports
        ``False`` so a caller that counts reads against a page budget (the
        drain loop) does not burn a second page on nothing.

        ``enforce=False`` validates without enforcing: rule-breaking records
        are skipped over instead of deleted, and no break notice is posted.
        Callers that must not touch the log (the checkpoint recovery that
        restored a lost ledger) use it; the daily sweep enforces what they
        leave behind.
        """
        if self._content_intent_missing():
            log.warning("Message Content intent is unavailable; not folding %s", channel.id)
            return False
        # An edit restored while the bot was down sits outside the fold
        # window: verify the noticed message directly so the repair notice
        # clears once it reads as its count again.
        offender_message_id = (snapshot.get("notice") or {}).get("offender_message_id")
        healed = offender_message_id is not None and await self._try_heal_edit_notice(
            channel, snapshot, offender_message_id
        )
        if self._store_mode():
            absorbed = await self._fold_from_cache(channel, snapshot, enforce=enforce)
            if absorbed is not None:
                return absorbed
        records, truncated, _ = await self._read_history(
            channel, after=snapshot["last_message_id"], page_cap=page_cap
        )
        if not records:
            if healed:
                await self._save_state_if_unchanged(channel, snapshot, snapshot)
            return False
        ledger = self._ledger_from_state(channel, snapshot)
        if ledger is None:
            log.warning("skipping catch-up in %s: stored checkpoint is unreadable", channel.id)
            return False
        violations: list[tuple[Record, Verdict]] = []
        for record in records:
            verdict = ledger.ingest(record)
            if verdict.is_violation:
                violations.append((record, verdict))
        if enforce:
            stale = await self._stale_bot_message_ids(channel, records, snapshot)
            to_delete = [record.message_id for record, _verdict in violations] + stale
            if to_delete:
                await self._delete_message_ids(channel, to_delete)
        # The repair notice must stay the channel's most recent message:
        # while one is pending the violations are still cleaned up, but no
        # transient notice is posted on top of it.
        if enforce and violations and snapshot.get("notice") is None:
            await self._post_catch_up_notice(channel, violations, ledger.next_expected)
        new_state = self._state_from_ledger(
            snapshot, ledger, last_message_id=records[-1].message_id
        )
        await self._save_state_if_unchanged(channel, snapshot, new_state)
        return bool(truncated)

    async def _fold_from_cache(
        self,
        channel: discord.TextChannel,
        snapshot: dict[str, Any],
        *,
        enforce: bool = True,
    ) -> Optional[bool]:
        """Absorb the store cache's ahead-of-checkpoint accepts, or ``None``.

        The live accept path commits to the store under the channel lock, so
        a catch-up's fold snapshot can find the cache already past
        ``last_message_id`` (the exact interleaving that made busy channels
        pay one redundant history read per accepted count). When the cache's
        run past the checkpoint is provable -- every intermediate number
        present, so it is the live path's own appends, not a seeded or
        rolled-back ledger -- the fold jumps the checkpoint to the cache tip
        and skips the history read entirely. The author lock is recovered
        from the tip's message itself (the cache stores no authors), so the
        jump is safe under alternation; a fetch failure falls through to the
        regular history fold.

        The cache is not the channel's source of truth, so the jump is never
        trusted to be the log's newest message: one history page past the
        cached tip is folded too, and ``True`` is reported exactly when that
        page truncated (the same "more may remain" contract as a bounded
        read). The page costs the read the absorb just skipped, so a busy
        channel's catch-up still pays one read per fold, never one per
        count; a quiet channel whose log ran past the cache (a crash between
        the store write and the scalar write, or an accept that raced the
        tip fetch) is caught up in the same pass instead of stranding the
        checkpoint a page short. Returns ``None`` when nothing was absorbed.
        """
        store = self._store_for(channel)
        ledger = self._ledger_from_state(channel, snapshot)
        if ledger is None:
            return False
        run = self._provable_run(store, ledger.current)
        if run is None:
            # nothing to absorb, or a sparse run: a seeded or rolled-back
            # ledger means the log must stay the source for what is recorded
            # above the checkpoint, so the history fold still reverifies
            return None
        tip_number, _mask = run
        tip_mid = store.entries[tip_number]
        tip_message = await self._fetch_or_none(channel, tip_mid)
        if tip_message is None:
            # A cache tip whose message is gone must never be trusted: leave
            # it to the history fold (which will replay the tail and surface
            # the breach) rather than persist a checkpoint the log cannot
            # prove.
            return None
        # The cache may keep advancing while the tip message is fetched; the
        # jump can only prove up to the message this fold actually fetched,
        # so snap the absorbed prefix there and fold the rest from the log.
        entries = store.entries
        if entries.get(tip_number) != tip_mid:
            # the fetched tip was trimmed away mid-flight: fall through to
            # the history fold, which re-derives whatever the cache believes
            return None
        absorbed = tip_number
        mask = (
            store.mask
            if store.max_number == absorbed
            else mask_of_entries({n: m for n, m in entries.items() if n <= absorbed})
        )
        # The run from the checkpoint through the fetched tip must stay dense
        # (a rollback or trim that raced the fetch leaves the log to derive
        # the rest, exactly like a sparse seeded cache).
        if (
            absorbed <= ledger.current
            or mask >> (ledger.current + 1) != (1 << (absorbed - ledger.current)) - 1
        ):
            return None
        mid = entries.get(absorbed)
        ledger.current = absorbed
        ledger.last_author = self._record_from_message(tip_message).author_id
        ledger._mask = mask
        # Traffic may sit past the cache tip (a quiet channel's backlog, or
        # an accept that raced the tip fetch): fold one history page beyond
        # it so a drain reaches the truth on this pass, and report truncation
        # exactly like a bounded read. The page is free: it is the read the
        # absorb just skipped, repriced from the tip instead of the stale
        # checkpoint. The jump and the probe fold persist in one save, so the
        # merge guard still compares against this fold's original snapshot.
        records, truncated, _ = await self._read_history(channel, after=mid, page_cap=1)
        violations: list[tuple[Record, Verdict]] = []
        for record in records:
            verdict = ledger.ingest(record)
            if verdict.is_violation:
                violations.append((record, verdict))
        stale = await self._stale_bot_message_ids(channel, records, snapshot)
        to_delete = [record.message_id for record, _verdict in violations] + stale
        if to_delete and enforce:
            await self._delete_message_ids(channel, to_delete)
        # The repair notice must stay the channel's most recent message:
        # while one is pending the violations are still cleaned up, but no
        # transient notice is posted on top of it.
        if enforce and violations and snapshot.get("notice") is None:
            await self._post_catch_up_notice(channel, violations, ledger.next_expected)
        last_message_id = records[-1].message_id if records else mid
        new_state = self._state_from_ledger(snapshot, ledger, last_message_id=last_message_id)
        if not await self._save_state_if_unchanged(channel, snapshot, new_state):
            # a live accept moved the checkpoint mid-fold: its own catch-up
            # takes over, and the drain keeps folding
            return True
        return bool(truncated)

    async def _post_catch_up_notice(
        self,
        channel: discord.TextChannel,
        violations: list[tuple[Record, Verdict]],
        expected: int,
    ) -> None:
        """Post a transient notice for violations a catch-up deleted, by author.

        Each offender is mentioned once; the deletions happen first, so the
        notice is the channel's newest message.
        """
        offenders = tuple(dict.fromkeys(record.author_id for record, _v in violations))
        text = self._catch_up_notice_text(violations, offenders, expected)
        await self._post_live_notice(channel, text, offender_ids=offenders)

    @staticmethod
    def _catch_up_notice_text(
        violations: list[tuple[Record, Verdict]],
        offenders: Sequence[int],
        expected: int,
    ) -> str:
        """The notice text for violations cleaned by a catch-up.

        A single violation reads like its live break notice; several are
        summarized, naming distinct offenders (capped).
        """
        if len(violations) == 1:
            return Countegrity._break_notice_text(violations[0][1], offender_id=offenders[0])
        mention_cap = 8
        mentions = ", ".join(f"<@{oid}>" for oid in offenders[:mention_cap])
        if len(offenders) > mention_cap:
            mentions += f", and {_format_number(len(offenders) - mention_cap)} more users"
        return (
            f"Deleted {_format_number(len(violations))} messages that broke the count "
            f"sequence: {mentions}. Next count: {_format_number(expected)}."
        )

    # ------------------------------------------------------------------ #
    # audit: whole-log coverage through a sectioned daily sweep
    # ------------------------------------------------------------------ #

    @commands.Cog.listener("on_disconnect")
    async def on_gateway_disconnect(self) -> None:
        """The websocket dropped: the cog saw no events until it reconnects."""
        self._gateway_down_at = time.monotonic()

    async def _close_gateway_gap(self) -> None:
        """Mark the last missed-events window over (idempotent: a reconnect
        fires several ready-ish events, the first one closes the gap)."""
        if self._gateway_down_at is not None:
            self._gateway_down_at = None
            self._last_gap_ended_at = _now_iso()

    @commands.Cog.listener("on_connect")
    async def on_gateway_connect(self) -> None:
        await self._close_gateway_gap()

    @commands.Cog.listener("on_ready")
    async def on_gateway_ready(self) -> None:
        await self._close_gateway_gap()

    @commands.Cog.listener("on_resumed")
    async def on_gateway_resumed(self) -> None:
        await self._close_gateway_gap()

    async def _audit_loop(self) -> None:
        try:
            await self.bot.wait_until_ready()
        except asyncio.CancelledError:
            return
        # Re-attach persistent views (and re-post notices that vanished
        # while the cog was unloaded). Guilds are fully known by now.
        with contextlib.suppress(Exception):
            await self._rebind_views()
        while True:
            try:
                await self._run_audit_pass()
            except asyncio.CancelledError:
                return
            except Exception:
                log.exception("audit pass failed")
            await asyncio.sleep(self.tuning.audit_pass_interval_seconds)

    async def _run_audit_pass(self) -> None:
        """One audit pass over every configured channel, paced between them."""
        for guild in list(self.bot.guilds):
            if await self.bot.cog_disabled_in_guild(self, guild):
                continue
            channels = await self.config.guild(guild).channels()
            for channel_id in channels:
                channel = self.bot.get_channel(int(channel_id))
                if channel is None or not isinstance(channel, discord.TextChannel):
                    continue
                try:
                    await self._audit_channel(channel)
                except Exception:
                    log.exception("audit failed for %s", channel_id)
                await asyncio.sleep(1.0)  # gentle pacing between channels

    async def _audit_channel(
        self,
        channel: discord.TextChannel,
        *,
        drain_pages: Optional[int] = None,
        read_pages: Optional[int] = None,
    ) -> None:
        """One bounded audit pass for *channel*: fold the unseen tail, then
        sweep the next section of the log.
        """
        drain_pages = self.tuning.audit_drain_pages if drain_pages is None else drain_pages
        read_pages = self.tuning.audit_read_pages if read_pages is None else read_pages
        if self._content_intent_missing():
            # every history record reads as empty: the sweep would derive an
            # empty log and delete the whole channel
            log.warning("Message Content intent is unavailable; skipping audit of %s", channel.id)
            return
        state = await self._get_state(channel)
        if state is None:
            return
        if state.get("notice") is not None or channel.id in self._repair_args:
            # A repair notice freezes the channel; its remaining audit duties
            # are to clear an edit notice once the author restored the message
            # (a restore that happened while the cog was down), and to restore
            # the notice itself when its message is gone: the freeze is silent
            # and permanent without its anchor.
            notice = state.get("notice") or {}
            if notice.get("kind") == "edit" and notice.get("offender_message_id"):
                healed = await self._try_heal_edit_notice(
                    channel, state, notice["offender_message_id"]
                )
                if healed:
                    await self._save_state_if_unchanged(channel, state, state)
                    return
            if state.get("notice") is not None:
                await self._ensure_notice_visible(channel, state)
            return
        if self._checkpoint_unproven(state):
            # The ledger rows are gone (a corrupted or missing store): the
            # checkpoint can only be re-derived from the channel log.
            await self._recover_unproven_checkpoint(channel, state)
            return
        await self._drain_tail(channel, page_cap=drain_pages)
        state = await self._get_state(channel)
        if state is None:
            return
        if state.get("notice") is not None or channel.id in self._repair_args:
            return  # a live event froze the channel while the drain ran
        audit = state.get("audit") or {}
        current = int(state.get("current", 0))
        per_pass = self._sections_per_pass(audit, current)
        for _ in range(per_pass):
            state = await self._get_state(channel)
            if state is None:
                return
            if state.get("notice") is not None or channel.id in self._repair_args:
                return
            if not await self._audit_section(channel, state, read_pages=read_pages):
                return

    async def _drain_tail(self, channel: discord.TextChannel, *, page_cap: int) -> None:
        """Fold everything newer than the checkpoint into the ledger.

        The old daily pass rebuilt the whole log once a day, so a long
        offline backlog only caught up while the channel stayed short enough
        to read in one pass. The audit instead drains the tail in bounded
        pages on every pass: a quiet channel that fell behind while the bot
        was down still catches up without waiting for traffic to arm a
        catch-up.
        """
        budget = page_cap
        while budget > 0:
            snapshot = await self._get_state_fast(channel)
            if (
                snapshot is None
                or snapshot.get("last_message_id") is None
                or snapshot.get("notice") is not None
            ):
                return
            used = min(self.tuning.catch_up_page_cap, budget)
            budget -= used
            more = await self._fold_tail(channel, snapshot, page_cap=used)
            if not more:
                return

    async def _recover_unproven_checkpoint(
        self, channel: discord.TextChannel, state: dict[str, Any]
    ) -> None:
        """Re-derive a checkpoint whose ledger rows were lost from the log.

        The store is not a source of truth: when its file is corrupted or
        missing, Config still records the count but the rows that prove it are
        gone, so the sweep has no prefix to cross and live traffic is ignored.
        The whole log is replayed exactly like an enable validation -- the same
        streaming derivation, read in ``enable_chunk_pages``-page chunks so even
        a channel longer than a single capped read is fully restored, with the
        tail reconciled afterwards. Nothing is deleted here.

        A log that cannot be re-derived (a count deleted after the ledger was
        lost) is never guessed at: the admin repair notice is raised for the
        first unprovable count so the normal hole flow resolves it, again
        deleting nothing. The derivation is compared against the *checkpoint*,
        not against the highest number anywhere in the log: a stray
        off-sequence message backs no ledger row (it is a rule-3 violation for
        the sweep's deletion gate), so reading it as a hole would freeze an
        intact channel on a repair that deletes every real count above the
        checkpoint.
        """
        try:
            stored_limit = int(state.get("allow_same_before", 0))
            recorded = int(state.get("current", 0))
        except (TypeError, ValueError):
            stored_limit = 0
            recorded = 0
        validator, failed = await self._stream_log(channel, allow_same_before=stored_limit)
        if failed:
            return  # a failed read proves nothing: retry next pass
        strict, permissive = validator.strict, validator.permissive
        reach = permissive.current
        if reach < recorded:
            if reach + 1 < recorded:
                # More than the recorded tip went missing: the hole sits below
                # the tip (the counts above it still exist, or the checkpoint
                # would not claim them), so it is repaired by the admin's
                # truncation. Freeze for that repair rather than deleting
                # counts that back no ledger (there is no ledger left).
                log.warning(
                    "unprovable checkpoint in %s: the log proves only %d of %d",
                    channel.id,
                    reach,
                    recorded,
                )
                await self._raise_notice(
                    channel,
                    missing_number=reach + 1,
                    known_good=reach,
                    anchor_message_id=permissive.entries.get(reach),
                )
                return
            # Exactly the recorded tip is unproven: it leaves no hole (nothing
            # above it survives to depend on it), so the derivation below it is
            # adopted and that count can simply be written again.
        if strict.current == reach:
            ledger, limit = strict, stored_limit
        else:
            # Historical same-author increments (a lenient-bot log): keep them
            # and freeze the author lock at the derived tip, like an enable.
            ledger, limit = permissive, permissive.current
        new_state = self._state_from_ledger(state, ledger)
        new_state["allow_same_before"] = int(limit)
        new_state["last_message_id"] = ledger.entries.get(ledger.current)
        if self._store_mode():
            # the re-derived rows may rewrite mids below the old tip, so hand
            # the store string-keyed rows: the untrusted sync fingerprints the
            # shared prefix instead of trusting the kept rows
            new_state["ledger"] = {str(n): mid for n, mid in ledger.entries.items()}
            new_state.pop("_mask", None)
        if await self._save_state_if_unchanged(channel, state, new_state):
            log.warning(
                "re-derived the lost checkpoint in %s from the channel log (%d counts)",
                channel.id,
                ledger.current,
            )
            await self._reconcile_tail(channel)

    def _sections_per_pass(self, audit: dict[str, Any], current: int) -> int:
        """How many sections this pass may sweep (adaptive backlog drain).

        The sweep must complete a full rotation within a day even for long
        channels, so the remaining sections are spread over the passes left
        in a day, capped by ``audit_max_pass_sections`` so a pass can never
        blow the request budget for hot channels (very long channels degrade
        gracefully, oldest-first, over a few rotations).
        """
        size = self.tuning.audit_section_size
        next_top = audit.get("next_top")
        top = current if not (0 < (next_top or 0) <= current) else next_top
        remaining = (top + size - 1) // size
        cycles_left = max(1, int((24 * 3600) / self.tuning.audit_pass_interval_seconds))
        per_pass = (remaining + cycles_left - 1) // cycles_left
        return max(1, min(self.tuning.audit_max_pass_sections, per_pass))

    async def _audit_section(
        self,
        channel: discord.TextChannel,
        state: dict[str, Any],
        *,
        read_pages: Optional[int] = None,
    ) -> bool:
        """Re-derive the channel's next section against the ledger prefix.

        Returns False when nothing else can be swept right now (nothing
        recorded, a truncated read keeping the section stale, a breach that
        froze the channel, or the rotation completing).

        Deletion gate: only messages backing no recorded ledger entry are
        auto-deleted; recorded counts wait for the admin-confirmed wipe. A
        truncated read cleans leftovers but never touches the checkpoint,
        posts a notice, or advances the walk, so a partial read can never
        raise a false breach. A deeper section's read terminates at the span
        boundary even when its recorded top count is gone (the first user
        count above the span), so a hole below a long newer log surfaces
        instead of the walk parking on it forever. When exactly the newest
        count is unproven the checkpoint rolls back to the derivation instead
        of raising a repair notice: a deleted tip silently, an edited tip
        (whose broken message is deleted as enforcement) with the same
        transient notice as other automatic enforcement. A complete but empty
        read is conclusive (only a failed or partial one is truncated), so a
        span that really holds nothing is resolved the same way rather than
        parking the walk; and a hole below the section -- a gone anchor -- is
        located from the log first, so the notice's last intact count is one
        whose message still exists.
        """
        read_pages = self.tuning.audit_read_pages if read_pages is None else read_pages
        entries = self._entries_of(state)
        current = int(state.get("current", 0))
        audit = state.get("audit") or {}
        step = next_section(audit.get("next_top"), current, self.tuning.audit_section_size)
        if step is None:  # channel has nothing recorded yet
            return False
        start, end = step.start, step.end
        anchor_number = start - 1
        anchor_mid = entries.get(anchor_number)
        if anchor_number > 0 and anchor_mid is None:
            # The count before the section is missing from the ledger: a gap
            # in the prefix the sweep may never cross (it is the live-breach
            # path's job to repair). Wait for it.
            return False
        # A section verified since the last gateway gap is provably unchanged
        # (live edits/deletes are handled on arrival; everything else needs a
        # gap, which bumps the threshold) — but only within its freshness
        # window: after the freshness window it is re-derived again anyway,
        # so the whole log is re-audited on a daily basis even in gap-free
        # operation, and the skip only saves sub-day duplicates. Skips never
        # renew the stamp — only a real re-derivation does — so the daily
        # window always expires on the last verification's schedule, even for
        # channels whose sweep rotates back within a day.
        section_index = (start - 1) // self.tuning.audit_section_size
        verified_at = (audit.get("sections") or {}).get(str(section_index))
        if verified_at is not None and verified_at > self._last_gap_ended_at:
            try:
                fresh = (
                    datetime.now(timezone.utc) - datetime.fromisoformat(verified_at)
                ) < timedelta(hours=self.tuning.audit_freshness_hours)
            except ValueError:
                fresh = False  # an unparseable stamp re-derives, never skips
            if fresh:
                return await self._advance_audit(channel, state, audit, step, news=None)
        last_author = None
        if anchor_mid is not None:
            anchor = await self._fetch_or_none(channel, anchor_mid)
            if anchor is None:
                # The anchor count's message is gone: a hole at or below the
                # section, which must be repaired before sweeping past it. The
                # notice may only advertise a last intact count whose message
                # still exists (the admin's confirm refuses any other, and a
                # fresh scan would raise the identical notice: a purge across
                # the section boundary would freeze the channel with no exit),
                # so the hole is located from the log first.
                known_good = await self._last_intact_below(
                    channel, state, anchor_number, read_pages=read_pages
                )
                if known_good is None:
                    return False  # a partial read proves nothing: retry later
                await self._raise_notice(
                    channel,
                    missing_number=known_good + 1,
                    known_good=known_good,
                    anchor_message_id=entries.get(known_good) if known_good > 0 else None,
                )
                return False
            last_author = anchor.author.id
        # The top section reads on through the recorded tip (and past it, so
        # the merge can stretch to traffic the drain has not folded yet); a
        # deeper section is scoped to its own span -- its recorded top count
        # -- so the newer log above it cannot eat the read budget.
        stop_after = entries.get(end) if end < current else None
        records, truncated, _ = await self._read_history(
            channel,
            after=anchor_mid,
            page_cap=read_pages,
            stop_after=stop_after,
            stop_above=end if end < current else None,
            recorded=entries,
            span_top=entries.get(end),
        )
        if truncated and not records:
            return False  # a failed or partial read proves nothing: retry later
        # An empty read that was not truncated is conclusive: ``_read_history``
        # marks a failed or partial read truncated, so nothing after the anchor
        # means the span really holds nothing. Every recorded count in it is
        # then a breach, which the branches below resolve (a silent rollback
        # when they are all at the tip, else the repair notice). The anchor is
        # then the channel's newest message, so it carries the tip id.
        newest_message_id = records[-1].message_id if records else anchor_mid
        ledger, violations = replay_section(
            entries,
            start,
            end,
            records,
            last_author=last_author,
            allow_same_before=state.get("allow_same_before", 0),
        )
        # Auto-enforcement only deletes messages that back no recorded ledger
        # entry; the admin-confirmed wipe handles the rest.
        referenced = set(entries.values())
        deletable = [
            record.message_id
            for record, _verdict in violations
            if record.message_id not in referenced
        ]
        deletable += await self._stale_bot_message_ids(channel, records, state)
        await self._delete_message_ids(channel, deletable)
        if truncated:
            # Partial read: never drive a breach or move the checkpoint; the
            # section stays stale and gets retried on the next pass.
            return False
        missing = span_missing(entries, ledger.entries, start, end)
        if missing:
            missing_number = missing[0]
            known_good = missing_number - 1
            if missing == [end] and end == current:
                # The newest recorded count is unproven: nothing above it
                # depends on it, so the ledger below stays provable and the
                # count can simply be written again — no recovery involved.
                source, offender_message = await self._breach_source(channel, state, end)
                news = self._merge_span_state(
                    state,
                    entries,
                    ledger,
                    start,
                    end,
                    replace_tip=True,
                    last_message_id=newest_message_id,
                )
                await self._advance_audit(channel, state, audit, step, news=news)
                # The edited tip's message no longer backs a ledger entry, so
                # auto-enforcement deletes it once the rollback is persisted
                # (the delete event then finds nothing recorded for it).
                if source == "edit" and offender_message is not None:
                    await self._delete_message(offender_message)
                    offender_id = self._record_from_message(offender_message).author_id
                    await self._post_live_notice(
                        channel,
                        self._edited_tip_notice_text(end, offender_id),
                        offender_ids=(offender_id,),
                    )
                return False
            anchor_id = entries.get(known_good)
            source, offender_message = await self._breach_source(channel, state, missing_number)
            if source == "edit" and offender_message is not None:
                # The count's message still exists but no longer reads as its
                # number (an edit the cog missed): name the author so they can
                # undo it instead of jumping straight to truncation.
                record = self._record_from_message(offender_message)
                await self._raise_notice(
                    channel,
                    missing_number=missing_number,
                    known_good=known_good,
                    kind="edit",
                    offender_message_id=offender_message.id,
                    offender_id=record.author_id,
                    anchor_message_id=anchor_id,
                )
            else:
                await self._raise_notice(
                    channel,
                    missing_number=missing_number,
                    known_good=known_good,
                    anchor_message_id=anchor_id,
                )
            return False
        # The section re-derived the recorded ledger: persist it (and the tip
        # fields when this is the newest section) and advance the walk.
        news = self._merge_span_state(
            state,
            entries,
            ledger,
            start,
            end,
            replace_tip=end == current,
            last_message_id=newest_message_id if end == current else None,
        )
        return await self._advance_audit(channel, state, audit, step, news=news)

    async def _advance_audit(
        self,
        channel: discord.TextChannel,
        state: dict[str, Any],
        audit: dict[str, Any],
        step: SectionStep,
        *,
        news: Optional[dict[str, Any]],
    ) -> bool:
        """Persist the sweep's walk advanced past *step* — with the section's
        derived checkpoint when *news* is given (a verification), or alone
        (a skip of a still-fresh section). Returns False once the rotation
        completed or nothing could be written, so the caller stops the pass.

        The walk must survive restarts, so both the walk position and the
        per-section freshness stamps live in the channel state; the merge
        guard keeps a concurrent checkpoint move from being overwritten.
        A section's freshness stamp is renewed only by a real verification
        (*news* given); a skip advances the walk without touching it, so the
        daily window is always measured from the last actual re-derivation.
        """
        out = dict(news) if news is not None else dict(state)
        audit_out = dict(audit)
        if news is not None:
            sections = dict(audit_out.get("sections") or {})
            sections[str((step.start - 1) // self.tuning.audit_section_size)] = _now_iso()
            audit_out["sections"] = sections
        audit_out["next_top"] = step.next_top
        out["audit"] = audit_out
        if step.completes_rotation:
            out["last_full_scan"] = _now_iso()
        await self._save_state_if_unchanged(channel, state, out)
        return not step.completes_rotation

    def _merge_span_state(
        self,
        state: dict[str, Any],
        entries: dict[int, int],
        ledger: Ledger,
        start: int,
        end: int,
        *,
        replace_tip: bool,
        last_message_id: Optional[int],
    ) -> dict[str, Any]:
        """A copy of *state* with the section's span replaced by the derived
        ledger's, plus (for the tip span) its count and author.

        The tip replacement extends to the derived tip: the section's read may
        have folded traffic beyond the recorded ``end`` (accepted by the
        replay), and a rolled-back tip drops recorded entries above it, so
        the merged span must track ``ledger.current`` for the ledger and the
        checkpoint to stay consistent.

        The rows are derived from the log, not the live ingest's own accepts,
        so they must never reach the store under its hot-path trust: a span
        whose rows all re-derive as recorded needs no store write at all, and
        one that changed is handed over string-keyed (like the wipe and
        rollback paths) so ``sync`` fingerprints the kept mids and repacks
        when a derivation corrected one.
        """
        out = dict(state)
        merged: dict[int, int] = dict(entries)
        changed = False
        span_end = max(end, ledger.current) if replace_tip else end
        for n in range(start, span_end + 1):
            mid = ledger.entries.get(n)
            if mid == entries.get(n):
                continue  # re-derived the recorded row unchanged
            changed = True
            if mid is None:
                merged.pop(n, None)
            else:
                merged[n] = mid
        if self._store_mode():
            if changed:
                out["ledger"] = {str(n): mid for n, mid in merged.items()}
                out.pop("_mask", None)
            else:
                # the section re-derived exactly the recorded rows: the store
                # already holds them, so there is nothing to sync
                out.pop("ledger", None)
                out.pop("_mask", None)
        else:
            out["ledger"] = {str(n): mid for n, mid in merged.items()}
        if replace_tip:
            out["current"] = ledger.current
            out["last_author"] = ledger.last_author
            if last_message_id is not None:
                out["last_message_id"] = last_message_id
        return out

    async def _breach_source(
        self,
        channel: discord.TextChannel,
        state: dict[str, Any],
        missing_number: int,
    ) -> tuple[str, Optional[discord.Message]]:
        """How is *missing_number* broken: its message edited away or gone?

        Returns ``("edit", message)`` when the recorded message still exists
        but no longer reads as its count, else ``("delete", None)``.
        """
        message_id = self._entries_of(state).get(missing_number)
        if message_id is None:
            return "delete", None
        message = await self._fetch_or_none(channel, message_id)
        if message is None:
            return "delete", None
        return "edit", message

    async def _proven_anchor_below(
        self, channel: discord.TextChannel, state: dict[str, Any], missing_number: int
    ) -> Optional[int]:
        """The highest recorded count below *missing_number* whose message exists.

        A repair notice may only advertise a "last intact count" the admin's
        confirm can prove (see :meth:`_confirm_wipe`): the count right below
        the breach is fetched first -- the common case, one request -- and a
        gone one sends the search down the log in bounded section-sized reads
        (:meth:`_last_intact_below`), because a purge the cog slept through
        leaves no live event to reason from. ``0`` when nothing below the
        breach is provable (the repair wipes the channel).

        Returns ``None`` when a partial read leaves the anchor unprovable: the
        caller keeps its own values rather than guess (the sweep retries).
        """
        known_good = missing_number - 1
        if known_good <= 0:
            return 0
        mid = self._entries_of(state).get(known_good)
        if mid is not None and await self._fetch_or_none(channel, mid) is not None:
            return known_good
        return await self._last_intact_below(
            channel, state, missing_number, read_pages=self.tuning.audit_read_pages
        )

    async def _last_intact_below(
        self,
        channel: discord.TextChannel,
        state: dict[str, Any],
        hole_number: int,
        *,
        read_pages: int,
    ) -> Optional[int]:
        """The highest recorded count below *hole_number* whose message exists.

        The anchor count's message is gone, so the hole sits at or below it;
        the ledger below is walked down one section-sized read at a time (each
        bounded, oldest-first, stopping at the first recorded count above the
        span) until a span yields a count that is still in the log: that count
        is the last intact one, and the hole starts right above it. ``0`` when
        the whole log above count 0 is gone (the repair wipes it all).

        Returns ``None`` when a read was truncated: a partial read proves
        nothing, so the caller parks and retries rather than advertise a count
        whose message may be missing too -- exactly the unconfirmable notice
        that would leave the freeze with no exit.
        """
        entries = self._entries_of(state)
        size = max(1, self.tuning.audit_section_size)
        top = hole_number - 1
        while top >= 1:
            start = ((top - 1) // size) * size + 1
            records, truncated, _ = await self._read_history(
                channel,
                after=entries.get(start - 1),
                page_cap=read_pages,
                stop_after=entries.get(top),
                stop_above=top,
                recorded=entries,
                span_top=entries.get(top),
            )
            if truncated:
                return None
            present = {record.message_id for record in records}
            for number in range(top, start - 1, -1):
                if entries.get(number) in present:
                    return number
            top = start - 1
        return 0

    async def _read_history(
        self,
        channel: discord.TextChannel,
        *,
        after: Optional[int],
        page_cap: int,
        stop_after: Optional[int] = None,
        stop_above: Optional[int] = None,
        recorded: Optional[Mapping[int, int]] = None,
        span_top: Optional[int] = None,
    ) -> tuple[list[Record], bool, bool]:
        """Fetch up to ``page_cap * 100`` records oldest-first after *after*
        (or the channel start); `(records, truncated, failed)`. When
        *stop_after* is given (the sweep section's recorded top count), the
        read stops there instead of chasing the whole newer log, so a deep
        section is scoped to its own span and a long channel's later sections
        do not eat the cap.

        When *span_top* is given (the message id of a span's recorded top
        count), every record up to it is read whatever the budget, and the
        budget is spent only by the records *past* it: a section is
        ``audit_section_size`` *counts* wide while the budget bounds
        *records*, so a span holding extra traffic (a previous counting bot
        confirming each count, a stray) legitimately needs more records than
        the budget allows, and truncating on it every pass would park the walk
        and silently skip the whole-log re-derivation. The budget still bounds
        what lies past the span -- the newer log, which the tail drain owns --
        so the top section, whose read runs on past its recorded tip, completes
        whenever that tail fits the budget (a legacy bot's confirmation of the
        tip, the one record newer than it) and parks when it does not. Charging
        the span's own records to that budget instead spends it before the read
        reaches the traffic past the span, parking the walk on a read whose
        span is fully covered. ``None`` (reads that are not a span) keeps the
        cap absolute.

        When *stop_above* is given (a deep section's last number), the read
        also stops at the first *recorded* user count above it (``recorded``
        is the ledger the number must belong to, with its message id). A
        deleted top count would otherwise never hit *stop_after* and the read
        would chase the newer log until the cap parked the walk forever. The
        stop proves the span was covered because message ids are chronological
        and the recorded ledger is dense below the tip: the recorded count
        above the span sits after every *present* span count, so a recorded
        count absent from the read is a real hole, not a truncation artifact.

        An arbitrary *off-sequence* number above the span (a stray message the
        bot could not delete, which parses to some huge count) must not stop
        the read: it backs no ledger row, so it can sit anywhere -- even before
        the span's own counts -- and stopping there would report the counts it
        hid as edited. Only a number that is actually recorded above the span
        counts as proof. Bot/webhook records never trigger the stop (a bot can
        post any number at any time).

        ``truncated`` means the range held *more* than the cap, not that the
        read filled it: a dense sweep section of exactly ``cap`` records (the
        production shape where ``audit_section_size == audit_read_pages * 100``)
        must prove complete, so the read probes one record past the cap and
        only then reports truncation. A read cut off by an error is also
        ``truncated``, and ``failed`` tells the two apart: a caller that
        continues past the range it read (the enable's next chunk) may treat a
        capped read as complete-up-to-the-cap, but a failed one says nothing
        about where the log ends and must be refused.

        Requests are paced at page boundaries (every 100 records; ``sleep``
        fires only when the next page is actually about to be fetched) so a
        backlog drain issues at most ~5 requests/second, a bound that holds
        regardless of how far behind the fold is.
        """
        records: list[Record] = []
        message_cap = page_cap * 100
        truncated = False
        failed = False
        # The budget bounds the records past the span, not everything read: see
        # the *span_top* paragraph above. Without a span, every record is past
        # it, so this counter is exactly the read's length.
        past_span = 0
        # history(after=...) wants a Snowflake (something with .id), not a raw id.
        after_obj = None if after is None else discord.Object(id=after)
        try:
            async for message in channel.history(limit=None, after=after_obj, oldest_first=True):
                beyond_span = span_top is None or message.id > span_top
                if beyond_span and past_span >= message_cap:
                    # A record past the cap and past the span's own records: the
                    # read is genuinely truncated; it is not appended, keeping
                    # records <= cap past the span.
                    truncated = True
                    break
                record = self._record_from_message(message)
                records.append(record)
                if beyond_span:
                    past_span += 1
                if stop_after is not None and message.id == stop_after:
                    break  # the section's span is fully covered
                # A *recorded* user count beyond the span proves the span is
                # fully covered (message ids are chronological, the ledger is
                # dense below the tip): stop and let the replay surface a
                # recorded count below it that never appeared -- a real hole,
                # not a truncation artifact. An off-sequence number that backs
                # no ledger row (a stray the bot could not delete) is ignored:
                # it can sit before the span's own counts and would otherwise
                # stop the read short. Bot records never trigger it: a bot can
                # post any number at any time.
                number = (
                    None
                    if stop_above is None or record.is_bot or record.webhook_id is not None
                    else parse_count(record.content)
                )
                if (
                    number is not None
                    and number > stop_above
                    and (recorded is None or recorded.get(number) == message.id)
                ):
                    break
                if len(records) % 100 == 0:
                    await asyncio.sleep(self.tuning.history_page_sleep_seconds)
        except discord.Forbidden:
            log.warning("no permission to read history in %s (%d)", channel.id, channel.guild.id)
            truncated = True  # stopped early: never let a partial read look complete
            failed = True
        except discord.HTTPException:
            log.exception("history read failed in %s", channel.id)
            truncated = True
            failed = True
        return records, truncated, failed

    # ------------------------------------------------------------------ #
    # the missing-count repair notice
    # ------------------------------------------------------------------ #

    @staticmethod
    def _is_count_record(record: Record, number: int) -> bool:
        """True if *record* still reads as count *number* (same token, no extras)."""
        return record.content == str(number) and not record.has_extra_components

    @staticmethod
    def _jump_link(channel: discord.TextChannel, message_id: int) -> str:
        """A Discord jump link to *message_id* in *channel*."""
        return f"https://discord.com/channels/{channel.guild.id}/{channel.id}/{message_id}"

    @staticmethod
    def _delete_notice_text(
        channel: discord.TextChannel, missing_number: int, known_good: int
    ) -> str:
        return (
            f"{channel.mention}: the message for count {_format_number(missing_number)} is gone, "
            f"so the sequence cannot continue safely. An admin can repair this: everything after "
            f"the last intact count ({_format_number(known_good)}) will be deleted and counting "
            f"resumes at {_format_number(missing_number)}. Use the button below to confirm."
        )

    @staticmethod
    def _edit_notice_text(
        channel: discord.TextChannel,
        missing_number: int,
        known_good: int,
        offender_id: Optional[int] = None,
        offender_message_id: Optional[int] = None,
    ) -> str:
        """The repair notice for an edited count, naming the author.

        The message reference is a masked jump link when a message id exists.
        """
        who = f"<@{offender_id}>, " if offender_id is not None else ""
        message_ref = f"the message that counts {_format_number(missing_number)}"
        if offender_message_id is not None:
            message_ref = (
                f"[{message_ref}]({Countegrity._jump_link(channel, offender_message_id)})"
            )
        return (
            f"{channel.mention}: {who}{message_ref} no longer reads as "
            f"{_format_number(missing_number)}, so the sequence cannot continue safely. "
            f"Edit that message back to {inline(str(missing_number))} with nothing else "
            f"attached and the channel resumes; this repair notice is removed automatically "
            f"once the count is valid again. Otherwise an admin can confirm the repair: "
            f"everything after the last intact count ({_format_number(known_good)}) is "
            f"deleted and counting resumes at {_format_number(missing_number)}. Use the "
            f"button below to confirm."
        )

    async def _drop_deleted_tip(
        self, channel: discord.TextChannel, state: dict[str, Any], number: int
    ) -> None:
        """Roll the checkpoint back across a deleted tip (a no-hole deletion).

        The deleted message carried the newest recorded count, so nothing
        above it depends on it: the ledger ``1..number-1`` is still provable
        and *number* can simply be counted again by someone else. No repair
        notice is posted and the channel is never frozen. ``last_author`` is
        re-derived from the new tip's message (cleared when that message is
        gone too); a pending repair notice naming the dropped count is
        resolved as stale. *state* is mutated and persisted.
        """
        entries = self._entries_of(state)
        anchor_id = entries.get(number - 1)
        last_author = None
        if anchor_id is not None:
            anchor = await self._fetch_or_none(channel, anchor_id)
            if anchor is not None:
                last_author = anchor.author.id
        notice = state.get("notice") or {}
        if notice and notice.get("missing_number") == number:
            await self._resolve_notice(channel, state)  # the noticed count is gone
        state["current"] = number - 1
        state["last_author"] = last_author
        state["last_message_id"] = anchor_id
        state["ledger"] = {str(n): mid for n, mid in entries.items() if n < number}
        state.pop("_mask", None)  # the stale mask no longer matches: re-derive
        await self._save_state(channel, state)

    def _queue_repair_notice(self, channel: discord.TextChannel, breach: dict[str, Any]) -> None:
        """Coalesce a burst of breaches into one repair notice.

        A purge or mass edit fires one event per message; posting a fresh
        notice per event is a storm of sends, deletes and re-posts. Instead
        the oldest queued breach is kept (later events at or below it win)
        and a per-channel debounce posts a single notice once traffic
        settles. The channel freezes immediately (see ``_handle_message``)
        so nothing slips through while queued.
        """
        queued = self._repair_args.get(channel.id)
        if queued is None or breach["missing_number"] <= queued["missing_number"]:
            self._repair_args[channel.id] = breach
        self._schedule_task(self._repair_notices, channel.id, self._run_repair_notice(channel))

    async def _prove_breach_anchor(
        self, channel: discord.TextChannel, breach: dict[str, Any]
    ) -> dict[str, Any]:
        """A breach whose advertised "last intact count" is proven against the log.

        A live breach names ``number - 1`` from the ledger alone, but the count
        right below it may be gone too: a deletion the cog slept through
        arrived with no event (and a purge leaves the ledger rows behind).
        Nothing re-derives the log while a notice is pending, so a notice may
        not advertise an uncorroborated anchor -- the admin's confirm refuses
        it and the freeze has no exit. The hole is located from the log first
        (:meth:`_proven_anchor_below`), which turns the breach into the
        deletion it really is; a consecutive run of deleted counts leaves no
        recorded message to resume from, so only the log can say where the
        channel can safely continue.
        """
        try:
            missing_number = int(breach["missing_number"])
        except (KeyError, TypeError, ValueError):
            return breach
        if missing_number <= 1:
            return breach
        state = await self._get_state_fast(channel)
        if state is None:
            return breach
        known_good = await self._proven_anchor_below(channel, state, missing_number)
        if known_good is None or known_good >= missing_number - 1:
            # a partial read proves nothing, and an intact anchor needs no
            # adjustment: keep the breach as the caller described it
            return breach
        return {
            "missing_number": known_good + 1,
            "known_good": known_good,
            "anchor_message_id": (
                self._entries_of(state).get(known_good) if known_good > 0 else None
            ),
        }

    async def _run_repair_notice(self, channel: discord.TextChannel) -> None:
        task = asyncio.current_task()
        try:
            await asyncio.sleep(self.tuning.repair_notice_debounce_seconds)
            breach = self._repair_args.pop(channel.id, None)
            if breach is None:
                return
            if not await self._breach_still_holds(channel, breach):
                return
            breach = await self._prove_breach_anchor(channel, breach)
            async with self._lock_for(channel.id):
                await self._raise_notice(channel, **breach)
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("repair notice failed for %s", channel.id)
        finally:
            self._drop_task_if_ours(self._repair_notices, channel.id, task)

    async def _breach_still_holds(
        self, channel: discord.TextChannel, breach: dict[str, Any]
    ) -> bool:
        """False when a queued breach healed before its notice was posted.

        A wipe that resolved the hole drops the missing count from the
        ledger; a restored edit reads as its count again. Re-checking keeps a
        stale notice from re-freezing an already repaired channel.
        """
        state = await self._get_state(channel)
        if state is None:
            return False
        if int(breach["missing_number"]) not in self._entries_of(state):
            return False
        if breach.get("kind") == "edit":
            message = await self._fetch_or_none(channel, breach["offender_message_id"])
            if message is None or self._is_count_record(
                self._record_from_message(message), int(breach["missing_number"])
            ):
                return False
        return True

    async def _raise_notice(
        self,
        channel: discord.TextChannel,
        *,
        missing_number: int,
        known_good: int,
        anchor_message_id: Optional[int] = None,
        anchor_author: Optional[int] = None,
        kind: str = "delete",
        offender_message_id: Optional[int] = None,
        offender_id: Optional[int] = None,
    ) -> None:
        """Post a repair notice for a broken count; one per channel.

        The notice is never pinned: while pending it stays the channel's
        most recent message (every other message is blocked) at the bottom.
        A same-breach notice still visible and most recent is kept; anything
        else is replaced.

        The advertised "last intact count" must already be proven by the
        caller (:meth:`_prove_breach_anchor` for the live paths): the admin's
        confirm refuses an anchor whose message is gone, so a notice built on
        an assumption would freeze the channel with no exit.
        """
        state = await self._get_state(channel)
        if state is None:
            return
        existing = state.get("notice")
        if existing is not None:
            same_breach = (
                existing.get("missing_number") == missing_number
                and existing.get("kind", "delete") == kind
            )
            if same_breach:
                message = await self._fetch_or_none(channel, existing["message_id"])
                if message is not None and await self._notice_is_most_recent(channel, message):
                    return  # same breach, already announced and at the bottom
            await self._resolve_notice(channel, state)
        if anchor_message_id is not None and anchor_author is None:
            anchor = await self._fetch_or_none(channel, anchor_message_id)
            anchor_author = anchor.author.id if anchor is not None else None
        view = WipeConfirmationView(self)
        if kind == "edit":
            text = self._edit_notice_text(
                channel, missing_number, known_good, offender_id, offender_message_id
            )
            allowed_mentions = (
                self._allowed_mentions_for((offender_id,)) if offender_id is not None else None
            )
        else:
            text = self._delete_notice_text(channel, missing_number, known_good)
            allowed_mentions = None
        try:
            message = await channel.send(
                text, view=view, silent=True, allowed_mentions=allowed_mentions
            )
        except (discord.Forbidden, discord.HTTPException):
            log.error(
                "cannot post repair notice in %s (%d); send failed",
                channel.id,
                channel.guild.id,
            )
            return
        self.bot.add_view(view, message_id=message.id)
        current = await self._get_state(channel)
        if current is None:
            with contextlib.suppress(discord.HTTPException, discord.NotFound):
                await message.delete()
            return
        notice = {
            "message_id": message.id,
            "kind": kind,
            "missing_number": missing_number,
            "known_good": known_good,
            "known_good_message_id": anchor_message_id,
            "known_good_author": anchor_author,
        }
        if kind == "edit":
            notice["offender_message_id"] = offender_message_id
            notice["offender_id"] = offender_id
        current["notice"] = notice
        await self._save_state(channel, current)
        self._notice_views[message.id] = view

    async def _heal_notice(self, channel: discord.TextChannel, state: dict[str, Any]) -> None:
        """Resolve a pending notice because the sequence became valid again.

        Deletes the notice message, clears the stored notice and posts a
        short transient notice. *state* is mutated (like :meth:`_resolve_notice`);
        callers persist it.
        """
        notice = state.get("notice") or {}
        missing = notice.get("missing_number")
        await self._resolve_notice(channel, state)
        if missing is not None:
            # The notice froze the channel, so the checkpoint never moved
            # while it was pending: the next count is the recorded current
            # plus one, not the breached count's successor. The breached
            # count can sit below counts that were already accepted.
            next_count = int(state.get("current", missing)) + 1
            await self._post_live_notice(
                channel,
                f"Count {_format_number(missing)} is valid again, so the repair notice was "
                f"removed. Next count: {_format_number(next_count)}.",
            )

    async def _try_heal_edit_notice(
        self, channel: discord.TextChannel, state: dict[str, Any], message_id: int
    ) -> bool:
        """Resolve a pending edit notice if *message_id* now reads as its count again.

        Edits to messages back in the log land outside a catch-up window, so
        the noticed message is verified directly; a restore while the bot was
        offline still clears the notice. *state* is mutated; callers persist.
        """
        notice = state.get("notice")
        if notice is None or notice.get("offender_message_id") != message_id:
            return False
        message = await self._fetch_or_none(channel, message_id)
        if message is None:
            return False
        if not self._is_count_record(
            self._record_from_message(message), int(notice["missing_number"])
        ):
            return False
        await self._heal_notice(channel, state)
        return True

    async def _notice_is_most_recent(
        self, channel: discord.TextChannel, message: discord.Message
    ) -> bool:
        """True if *message* is the channel's most recent message.

        The notice is never pinned; a burying message (posted while the cog
        was down, or undeletable) must trigger a replacement.
        """
        try:
            async for latest in channel.history(limit=1, oldest_first=False):
                return latest.id == message.id
        except (discord.Forbidden, discord.HTTPException):
            log.warning("cannot check the most recent message in %s", channel.id)
        return False

    async def _resolve_notice(self, channel: discord.TextChannel, state: dict[str, Any]) -> None:
        """Delete the notice message referenced by *state* (if any)."""
        notice = state.get("notice") or {}
        message_id = notice.get("message_id")
        if message_id:
            message = await self._fetch_or_none(channel, message_id)
            if message is not None:
                with contextlib.suppress(discord.Forbidden, discord.HTTPException):
                    await message.delete()
            self._notice_views.pop(message_id, None)
        state["notice"] = None

    async def _notice_anchor_holds(
        self, channel: discord.TextChannel, notice: dict[str, Any]
    ) -> bool:
        """True when the notice's "last intact count" still has its message.

        A notice that advertises a count whose message is gone is a dead end:
        ``_confirm_wipe`` refuses it, so the freeze can only be lifted by
        re-deriving the log into a notice with a proven anchor. An edit notice
        needs its anchor just as much -- its button offers the same wipe.
        """
        if int(notice.get("known_good") or 0) <= 0:
            return True  # the wipe's own floor: nothing to prove
        anchor_id = notice.get("known_good_message_id")
        return anchor_id is not None and await self._fetch_or_none(channel, anchor_id) is not None

    async def _ensure_notice_visible(
        self, channel: discord.TextChannel, state: dict[str, Any]
    ) -> bool:
        """Re-post a pending notice whose message is gone, got buried, or
        advertises a last intact count that is gone with it.

        The notice is the freeze's only visible anchor and the admin's repair
        button: deleted outside the cog (a mod, a purge, automod), nothing
        would explain the freeze or lift it, and every later message would be
        silently eaten. A notice whose anchor message was deleted after it was
        raised is just as dead: its button can only refuse, so it is replaced
        with one re-derived from the log. Returns True when a replacement was
        raised.
        """
        notice = state.get("notice")
        if notice is None:
            return False
        message = await self._fetch_or_none(channel, notice["message_id"])
        anchor_holds = await self._notice_anchor_holds(channel, notice)
        if (
            message is not None
            and anchor_holds
            and await self._notice_is_most_recent(channel, message)
        ):
            return False
        breach = {
            "missing_number": notice["missing_number"],
            "known_good": notice["known_good"],
            "kind": notice.get("kind", "delete"),
            "offender_message_id": notice.get("offender_message_id"),
            "offender_id": notice.get("offender_id"),
            "anchor_message_id": notice.get("known_good_message_id"),
            "anchor_author": notice.get("known_good_author"),
        }
        if not anchor_holds:
            # the anchor went with it: re-post a notice the admin can confirm
            breach = await self._prove_breach_anchor(channel, breach)
        await self._raise_notice(channel, **breach)
        return True

    async def _rebind_views(self) -> None:
        """Re-attach persistent views; re-post notices that vanished or got buried."""
        for guild in list(self.bot.guilds):
            channels = await self.config.guild(guild).channels()
            for channel_id, state in channels.items():
                notice = state.get("notice")
                if not notice:
                    continue
                channel = self.bot.get_channel(int(channel_id))
                if channel is None or not isinstance(channel, discord.TextChannel):
                    continue
                if not await self._ensure_notice_visible(channel, state):
                    view = WipeConfirmationView(self)
                    self.bot.add_view(view, message_id=notice["message_id"])
                    self._notice_views[notice["message_id"]] = view

    async def _confirm_wipe(self, interaction: discord.Interaction) -> None:
        """Button callback: admin-gated truncation back to the last intact count."""
        channel = getattr(interaction, "channel", None)
        if (
            channel is None
            or not isinstance(channel, discord.TextChannel)
            or interaction.guild is None
        ):
            await interaction.response.send_message(
                "This repair is not available here.", ephemeral=True
            )
            return
        perms = channel.permissions_for(interaction.user)
        if not (perms.administrator or perms.manage_messages):
            await interaction.response.send_message(
                "Only members with Manage Messages or Administrator can confirm this repair.",
                ephemeral=True,
            )
            return
        await interaction.response.defer(ephemeral=True)
        async with self._lock_for(channel.id):
            state = await self._get_state(channel)
            if state is None:
                await interaction.followup.send(
                    "Counting is no longer enabled in this channel.", ephemeral=True
                )
                return
            notice = state.get("notice")
            if notice is None or notice.get("message_id") != interaction.message.id:
                await interaction.followup.send(
                    "This repair is no longer pending; a newer one may have replaced it.",
                    ephemeral=True,
                )
                return
            known_good = notice["known_good"]
            anchor_id = notice.get("known_good_message_id")
            anchor_author = notice.get("known_good_author")
            if known_good > 0 and (
                anchor_id is None or await self._fetch_or_none(channel, anchor_id) is None
            ):
                await interaction.followup.send(
                    "The anchor count message is gone too, so the last intact count can no "
                    "longer be proven safely. A fresh scan will raise a new repair notice.",
                    ephemeral=True,
                )
                return
            self._repairing.add(channel.id)
            try:
                try:
                    deleted = await self._truncate_tail(channel, anchor_message_id=anchor_id)
                except discord.HTTPException:
                    await interaction.followup.send(
                        "Could not read the channel tail to truncate it, so nothing was "
                        "deleted and the repair is still pending. Try the button again.",
                        ephemeral=True,
                    )
                    return
            finally:
                self._repairing.discard(channel.id)
            state["current"] = known_good
            state["last_author"] = anchor_author
            state["last_message_id"] = anchor_id
            state["ledger"] = {
                str(n): mid for n, mid in self._entries_of(state).items() if n <= known_good
            }
            state["notice"] = None
            state.pop("_mask", None)  # the stale mask no longer matches: re-derive
            await self._save_state(channel, state)
            self._notice_views.pop(interaction.message.id, None)
        await interaction.followup.send(
            f"Channel truncated at {_format_number(known_good)} ({deleted} messages deleted). "
            f"Counting resumes at {_format_number(known_good + 1)}.",
            ephemeral=True,
        )

    async def _truncate_tail(
        self, channel: discord.TextChannel, *, anchor_message_id: Optional[int]
    ) -> int:
        """Delete every message after the anchor (or all when the anchor is None); returns the count.

        Bulk delete only reaches messages younger than 14 days, so the tail
        is split: young messages in chunks, older ones individually.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=14)
        young: list[discord.Message] = []
        old: list[discord.Message] = []
        # history(after=...) wants a Snowflake (something with .id), not a raw id.
        after_obj = None if anchor_message_id is None else discord.Object(id=anchor_message_id)
        try:
            async for message in channel.history(limit=None, after=after_obj, oldest_first=True):
                (young if message.created_at >= cutoff else old).append(message)
        except discord.HTTPException:
            log.exception("failed to read the tail of %s for truncation", channel.id)
            raise  # abort the wipe: the checkpoint must not reset on an unread tail
        deleted = 0
        if len(young) > 1:
            for start in range(0, len(young), 100):
                chunk = young[start : start + 100]
                try:
                    await channel.delete_messages(chunk)
                    deleted += len(chunk)
                except (discord.HTTPException, discord.Forbidden):
                    for message in chunk:
                        if await self._delete_message(message):
                            deleted += 1
                await asyncio.sleep(0.4)
        else:
            for message in young:
                if await self._delete_message(message):
                    deleted += 1
        for message in old:
            if await self._delete_message(message):
                deleted += 1
        return deleted

    # ------------------------------------------------------------------ #
    # deletion helpers
    # ------------------------------------------------------------------ #

    async def _stale_bot_message_ids(
        self, channel: discord.TextChannel, records: list[Record], state: dict[str, Any]
    ) -> list[int]:
        """Our own messages in *records* that outlived the bot-message TTL.

        Pinned messages and the pending repair notice (by id and by
        registered view) are never touched.
        """
        bot_user = getattr(self.bot, "user", None)
        bot_id = getattr(bot_user, "id", None)
        if not isinstance(bot_id, int):
            return []
        ttl = self.tuning.bot_message_ttl_seconds
        cutoff = discord.utils.utcnow() - timedelta(seconds=ttl)
        notice_id = (state.get("notice") or {}).get("message_id")
        stale: list[int] = []
        for record in records:
            if record.author_id != bot_id or record.pinned:
                continue
            if record.message_id == notice_id or record.message_id in self._notice_views:
                continue
            if record.created_at is not None and record.created_at <= cutoff:
                stale.append(record.message_id)
        if stale:
            # The live notice (if any) just got swept: drop its bookkeeping
            # so the record and the timer cannot resurrect it.
            entry = self._live_notices.get(channel.id)
            if entry is not None and entry[0].id in stale:
                self._live_notices.pop(channel.id, None)
                self._cancel_notice_cleanup(channel.id)
        return stale

    async def _delete_message(self, message: discord.Message) -> bool:
        try:
            await message.delete()
            return True
        except discord.NotFound:
            return False
        except (discord.Forbidden, discord.HTTPException):
            log.warning(
                "cannot delete message %s in %s (missing Manage Messages?)",
                message.id,
                message.channel.id,
            )
            return False

    async def _delete_message_id(self, channel: discord.TextChannel, message_id: int) -> bool:
        message = await self._fetch_or_none(channel, message_id)
        if message is None:
            return False
        return await self._delete_message(message)

    async def _delete_message_ids(self, channel: discord.TextChannel, ids: list[int]) -> None:
        if not ids:
            return
        seen: set[int] = set()
        deduped = [i for i in ids if not (i in seen or seen.add(i))]
        for start in range(0, len(deduped), 100):
            chunk = deduped[start : start + 100]
            try:
                # delete_messages wants Snowflakes, not raw ints.
                await channel.delete_messages([discord.Object(id=i) for i in chunk])
            except (discord.HTTPException, discord.Forbidden):
                for message_id in chunk:
                    await self._delete_message_id(channel, message_id)
            await asyncio.sleep(0.4)

    # ------------------------------------------------------------------ #
    # commands
    # ------------------------------------------------------------------ #

    @commands.group(name="count", invoke_without_command=True)
    async def count(self, ctx: commands.Context) -> None:
        """Manage sequential counting channels. See the subcommands below."""
        await ctx.send_help(ctx.command)

    @count.command(name="setchannel")
    @commands.admin_or_permissions(manage_messages=True)
    async def count_setchannel(
        self, ctx: commands.Context, channel: Optional[discord.TextChannel] = None
    ) -> None:
        """Enable counting in this channel, or in the channel you pass.

        The existing log is validated in full on enable: accepted only when
        the channel is empty or its whole log is a clean sequence from 1, so
        an accidental enable never wipes a channel's history. Reading the
        whole log takes a while on a long channel, so the reply is edited with
        the running progress, and the messages, deletions and edits the
        channel receives meanwhile are replayed into the derived checkpoint --
        the enable is refused if they leave the log no longer clean. The bot
        needs View Channel, Send Messages, Read Message History and Manage
        Messages there, plus the Message Content intent.
        """
        channel = channel or ctx.channel
        if not self.bot.intents.message_content:
            await ctx.send(
                "Countegrity reads the content of every message, so the bot needs the "
                "**Message Content intent** enabled in the Discord developer portal. "
                "Re-enable it and restart the bot."
            )
            return
        missing = self._missing_permissions(channel)
        if missing:
            await ctx.send(
                f"The bot lacks these permissions in {channel.mention}: {', '.join(inline(p) for p in missing)}."
            )
            return
        pending = PendingEnable()
        async with self._lock_for(channel.id):
            if await self._get_state(channel) is not None:
                await ctx.send(f"Counting is already enabled in {channel.mention}.")
                return
            if channel.id in self._pending_enables:
                await ctx.send(
                    f"A validation of {channel.mention} is already running; wait for it "
                    "to finish and run this command again if it refuses."
                )
                return
            # From here the channel's events are queued for the validation
            # instead of being handled: there is no checkpoint yet, so the live
            # path could only drop them.
            self._pending_enables[channel.id] = pending
        try:
            reply = _ProgressReply(ctx)
            await reply.post(self._validating_text(channel))

            async def progress(messages: int) -> None:
                await reply.update(self._validating_progress_text(channel, messages))

            gap_marker = self._last_gap_ended_at
            scan = await self._scan_log(channel, progress=progress)
            if not scan.ok:
                await reply.update(
                    self._enable_refusal_text(channel, scan.reason, scan.violations)
                )
                return
            if self._gateway_down_at is not None or self._last_gap_ended_at != gap_marker:
                # The websocket dropped while the log was read: events in that
                # window never reached the queue, so the derivation cannot be
                # trusted to hold the channel's whole log. Refuse and retry.
                await reply.update(self._disconnected_while_validating_text(channel))
                return
            # The read is not a snapshot: close the queue under the channel
            # lock, so every event the listeners recorded is replayed here and
            # everything landing from now on is handled by the live path (the
            # lock orders it after the save).
            async with self._lock_for(channel.id):
                events = await pending.close()
                detached, tip = replay_events(scan.ledger, scan.tip, events)
                if detached is None:
                    state = self._enable_state(scan, tip)
                    await self._save_state(channel, state)
            if detached is not None:
                await reply.update(self._changed_while_validating_text(channel, detached))
                return
            text = f"Counting enabled in {channel.mention}. "
            if scan.auto_threshold:
                limit = int(state["allow_same_before"])
                text += (
                    f"Historical same-author counts up to {_format_number(limit)} were kept; "
                    f"from {_format_number(limit + 1)} on, counts must alternate between people. "
                )
            text += f"Next count: {_format_number(int(state['current']) + 1)}."
            await reply.update(text)
        finally:
            if self._pending_enables.get(channel.id) is pending:  # never another run's queue
                self._pending_enables.pop(channel.id, None)

    @staticmethod
    def _validating_text(channel: discord.TextChannel) -> str:
        """The wait notice posted while the whole log is validated."""
        return (
            f"Validating the log of {channel.mention} before enabling counting. "
            "This can take a while on a long channel; I will edit this message as I go."
        )

    @staticmethod
    def _validating_progress_text(channel: discord.TextChannel, messages: int) -> str:
        """The reply while the validation is still reading."""
        return (
            f"Validating the log of {channel.mention}: "
            f"{_format_number(messages)} messages read so far..."
        )

    @staticmethod
    def _changed_while_validating_text(channel: discord.TextChannel, detail: str) -> str:
        """The refusal for a log that changed under a running validation."""
        return (
            f"Counting is not enabled in {channel.mention}: the channel changed while its "
            f"log was being validated ({detail}). Nothing was changed; run this command "
            "again."
        )

    @staticmethod
    def _disconnected_while_validating_text(channel: discord.TextChannel) -> str:
        """The refusal for a validation that ran through a gateway gap."""
        return (
            f"Counting is not enabled in {channel.mention}: the bot lost its connection to "
            "Discord while the log was being validated, so messages changed in that window "
            "may have gone unobserved. Nothing was changed; run this command again."
        )

    async def _stream_log(
        self,
        channel: discord.TextChannel,
        *,
        allow_same_before: Optional[int] = 0,
        progress: Optional[Callable[[int], Awaitable[None]]] = None,
    ) -> tuple[LogValidator, bool]:
        """Stream the whole log into a :class:`LogValidator`.

        Reads ``enable_chunk_pages``-page chunks until the log is covered, so a
        channel longer than any single capped read (the lost-checkpoint
        recovery's whole-log replay) is derived without materializing the log
        and without a hard cap. Returns ``(validator, failed)``; *failed* is
        True when a chunk's read died, which proves nothing: the caller must
        refuse rather than act on a partial derivation. *progress*, when given,
        is called with the running record count after every chunk that leaves
        more to read. Each chunk starts after the previous chunk's last record,
        so a covered log costs one read.
        """
        validator = LogValidator(allow_same_before=allow_same_before)
        after: Optional[int] = None
        while True:
            records, truncated, failed = await self._read_history(
                channel, after=after, page_cap=self.tuning.enable_chunk_pages
            )
            for record in records:
                validator.ingest(record)
            if failed:
                return validator, True
            if not records or not truncated:
                return validator, False
            after = records[-1].message_id
            if progress is not None:
                await progress(validator.records)

    async def _scan_log(
        self,
        channel: discord.TextChannel,
        *,
        progress: Optional[Callable[[int], Awaitable[None]]] = None,
    ) -> EnableScan:
        """Validate the whole channel log for an enable, in bounded chunks.

        Accepted only for a log whose user messages replay as a clean sequence
        from 1 (an empty or bot-only channel enables fresh); a log that only
        breaks the author lock is accepted with the lock frozen at its current
        count, and anything else is refused (deleting nothing). The read is
        streamed in ``enable_chunk_pages``-page chunks, so a long channel is
        validated without materializing its log and the admin can be shown the
        wait (*progress* is called after every chunk that leaves more to read).
        A read that fails refuses the enable: a partial log proves nothing, and
        no later fold can repair a checkpoint derived from one.
        """
        validator, failed = await self._stream_log(channel, progress=progress)
        if failed:
            return EnableScan(ok=False, reason=self._unreadable_reason(channel))
        if not validator.accepted:
            return EnableScan(
                ok=False,
                reason=self._broken_log_reason(channel),
                violations=validator.violations,
            )
        return EnableScan(
            ok=True,
            ledger=validator.ledger,
            tip=validator.tip,
            auto_threshold=validator.auto_threshold,
        )

    def _enable_state(self, scan: EnableScan, tip: Optional[int] = None) -> dict[str, Any]:
        """The checkpoint an accepted scan enables (Config-era string keys)."""
        if tip is None:
            tip = scan.tip
        ledger = scan.ledger
        state = self._state_from_ledger(self._new_state(), ledger, last_message_id=tip)
        if self._store_mode():
            state["ledger"] = {str(n): mid for n, mid in state["ledger"].items()}
        if scan.auto_threshold:
            state["allow_same_before"] = ledger.current
        # The scan read the whole log, so every section covering it is freshly
        # derived; the sweep need not re-read it within the freshness window.
        self._mark_sections_verified(state, ledger.current)
        return state

    @staticmethod
    def _unreadable_reason(channel: discord.TextChannel) -> str:
        """The refusal for a validation whose read cannot be trusted."""
        return (
            f"Counting is not enabled in {channel.mention}: the channel log "
            "could not be fully read, so it cannot be validated. Nothing was "
            "changed; run this command again."
        )

    @staticmethod
    def _broken_log_reason(channel: discord.TextChannel) -> str:
        """The refusal for a log that is not a clean count sequence from 1."""
        return (
            f"Counting is not enabled in {channel.mention}: the channel log is not a "
            "clean count sequence from 1 (non-counting messages, or the first counts "
            "are missing). Nothing was deleted. Clear the non-counting messages, or "
            "enable counting in an empty channel, then run this command again."
        )

    @staticmethod
    def _enable_refusal_text(
        channel: discord.TextChannel,
        reason: str,
        violations: Sequence[tuple[Record, Verdict]],
    ) -> str:
        """The refusal reply: reason plus a breakdown by rule with jump links.

        Message text is never echoed; only a plain-integer content shows its
        number. *violations* may be a bounded sample with the full tally
        (:class:`countegrity.enable.ViolationSample`), which is what the
        whole-log validation hands over.
        """
        if not violations:
            return reason
        counts = getattr(violations, "counts", None)
        if counts is None:
            counts = Counter(verdict.kind for _record, verdict in violations)
        total = getattr(violations, "total", len(violations))
        parts = []
        for kind, (singular, plural) in _VIOLATION_GROUPS.items():
            number = counts.get(kind, 0)
            if number:
                parts.append(f"{number} {singular if number == 1 else plural}")
        noun = "message" if total == 1 else "messages"
        lines = [reason, f"Found {total} rule-breaking {noun}: {', '.join(parts)}."]
        for record, verdict in violations:
            line = f"- <{Countegrity._jump_link(channel, record.message_id)}>"
            count = parse_count(record.content or "")
            if count is not None:
                line += f" {inline(_format_number(count))}"
            line += f": {violation_reason(verdict)}"
            lines.append(line)
        if total > len(violations):
            lines.append(
                f"... and {total - len(violations)} more rule-breaking messages in the channel log."
            )
        return "\n".join(lines)

    @count.command(name="removechannel", aliases=["disable"])
    @commands.admin_or_permissions(manage_messages=True)
    async def count_removechannel(self, ctx: commands.Context) -> None:
        """Disable counting in this channel; its state is deleted."""
        channel = ctx.channel
        async with self._lock_for(channel.id):
            state = await self._get_state(channel)
            if state is None:
                await ctx.send("Counting is not enabled in this channel.")
                return
            await self._resolve_notice(channel, state)
            channels = await self.config.guild(channel.guild).channels()
            channels.pop(str(channel.id), None)
            await self.config.guild(channel.guild).channels.set(channels)
            await self._drop_store(channel.id)
            self._live_notices.pop(channel.id, None)
        await ctx.send("Counting disabled in this channel.")

    @count.command(name="allowsame", aliases=["allow-same-author"])
    @commands.admin_or_permissions(manage_messages=True)
    async def count_allowsame(
        self,
        ctx: commands.Context,
        keyword: Optional[_AuthorLockKeyword] = None,
        limit: Optional[int] = None,
    ) -> None:
        """Control the author lock (same-author counting) in this channel.

        ``[p]count allowsame`` shows the setting; ``... before N`` sets it
        and ``off`` is a shortcut for ``before 0``. N must be at least the
        current count, so the limit can only be raised (lowering it would
        mark already-recorded counts as breaches on the next scan). In a
        counting channel the invocation is deleted and the reply becomes a
        transient notice.
        """
        if keyword == "before" and limit is None:
            text = "Give a count after `before`, e.g. `[p]count allowsame before 5`."
        elif keyword == "off" and limit is not None:
            text = "Use either `off` or `before <count>`, not both."
        elif keyword == "off":
            error = await self._set_allow_same_before(ctx.channel, 0)
            text = error if error is not None else self._same_author_status_text(0)
        elif limit is not None:
            # ``before N`` or a bare ``N``: both set the limit.
            error = await self._set_allow_same_before(ctx.channel, limit)
            text = error if error is not None else self._same_author_status_text(limit)
        else:
            value = await self._allow_same_before(ctx.channel)
            if value is None:
                text = "Counting is not enabled in this channel."
            else:
                text = self._same_author_status_text(value)
        await self._reply_in_counting_channel(ctx, text)

    @staticmethod
    def _same_author_status_text(limit: int) -> str:
        """Describe the author-lock setting for a given limit."""
        if limit:
            return (
                f"Same-author counting is allowed up to count "
                f"{_format_number(limit)}; the author lock starts at "
                f"{_format_number(limit + 1)}."
            )
        return "Same-author counting is blocked: counts must alternate between people."

    async def _reply_in_counting_channel(self, ctx: commands.Context, text: str) -> None:
        """Reply to *ctx*; inside a counting channel use the live-notice path."""
        if await self._get_state(ctx.channel) is None:
            await ctx.send(text)
            return
        await self._delete_message(ctx.message)
        await self._post_live_notice(ctx.channel, text)

    async def _allow_same_before(self, channel: discord.TextChannel) -> Optional[int]:
        """The channel's author-lock limit, or ``None`` if not enabled."""
        state = await self._get_state(channel)
        if state is None:
            return None
        return int(state.get("allow_same_before", 0))

    async def _set_allow_same_before(
        self, channel: discord.TextChannel, before: int
    ) -> Optional[str]:
        """Persist the author-lock limit; returns an error message or ``None``.

        Refuses to lower the limit below the current count (re-deriving with
        a lower limit would mark recorded same-author counts as breaches).
        """
        if before < 0:
            return "The limit must be 0 or a positive count."
        async with self._lock_for(channel.id):
            state = await self._get_state(channel)
            if state is None:
                return "Counting is not enabled in this channel."
            current = int(state["current"])
            if before < current:
                return (
                    f"{channel.mention} is already at count {_format_number(current)}. "
                    "The same-author limit can only be raised from here (set it to at least "
                    "the current count); lowering it would mark already-recorded counts as "
                    "breaches on the next scan."
                )
            state["allow_same_before"] = int(before)
            await self._save_state(channel, state)
            return None

    @count.command(name="status", aliases=["show"])
    async def count_status(self, ctx: commands.Context) -> None:
        """Show this channel's counting state."""
        channel = ctx.channel
        async with self._lock_for(channel.id):
            state = await self._get_state(channel)
            if state is None:
                await ctx.send("Counting is not enabled in this channel.")
                return
            lines = [
                "Counting is enabled in this channel.",
                f"Current count: {_format_number(int(state['current']))}",
                f"Next expected: {_format_number(int(state['current']) + 1)}",
                f"Counts recorded: {_format_number(len(self._entries_of(state)))}",
            ]
            last_author = state.get("last_author")
            lines.append(
                f"Last counted by: <@{last_author}>"
                if last_author
                else "Last counted by: nobody yet"
            )
            allow_same = int(state.get("allow_same_before", 0))
            if allow_same:
                lines.append(
                    f"Same-author counting: allowed up to count {_format_number(allow_same)} "
                    f"(author lock from {_format_number(allow_same + 1)})"
                )
            else:
                lines.append(
                    "Same-author counting: blocked (counts must alternate between people)"
                )
            notice = state.get("notice")
            if notice:
                missing = _format_number(notice["missing_number"])
                if notice.get("kind") == "edit":
                    offender = notice.get("offender_id")
                    who = f" edited by <@{offender}>" if offender else " (edited)"
                    lines.append(f"Repair notice: pending (missing {missing}{who})")
                else:
                    lines.append(f"Repair notice: pending (missing {missing})")
            else:
                lines.append("Repair notice: none")
            missing = self._missing_permissions(channel)
            if missing:
                lines.append(
                    f"Permission warning: bot lacks {', '.join(inline(m) for m in missing)} here."
                )
            await ctx.send("\n".join(lines))

    def _missing_permissions(self, channel: discord.TextChannel) -> list[str]:
        perms = channel.permissions_for(channel.guild.me)
        wanted = {
            "view_channel": "View Channel",
            "send_messages": "Send Messages",
            "read_message_history": "Read Message History",
            "manage_messages": "Manage Messages",
        }
        return [label for attr, label in wanted.items() if not getattr(perms, attr, False)]

    # ------------------------------------------------------------------ #
    # data handling
    # ------------------------------------------------------------------ #

    @staticmethod
    def _user_fields(state: dict[str, Any], user_id: int) -> list[str]:
        """The state field names that currently reference *user_id*."""
        notice = state.get("notice") or {}
        fields = ["last_author"] if state.get("last_author") == user_id else []
        fields += [f for f in ("known_good_author", "offender_id") if notice.get(f) == user_id]
        return fields

    async def red_get_data_for_user(self, *, user_id: int) -> dict[str, io.BytesIO]:
        """Export the user data the cog keeps: user ids in state and notices."""
        files: dict[str, io.BytesIO] = {}
        for guild in self.bot.guilds:
            channels = await self.config.guild(guild).channels()
            for channel_id, state in channels.items():
                fields = self._user_fields(state, user_id)
                if not fields:
                    continue
                lines = [
                    f"Channel <#{channel_id}> in guild {guild.name} ({guild.id}):",
                    f"  user {user_id} appears as {', '.join(fields)}.",
                    "This cog stores no message content; these fields hold only user ids.",
                ]
                files[f"countegrity-{guild.id}-{channel_id}.txt"] = io.BytesIO(
                    "\n".join(lines).encode("utf-8")
                )
        return files

    async def red_delete_data_for_user(self, *, requester: str, user_id: int) -> None:
        """Scrub the user ids the cog stores in state and notices."""
        for guild in self.bot.guilds:
            channels = await self.config.guild(guild).channels()
            for channel_id, state in channels.items():
                fields = self._user_fields(state, user_id)
                if not fields:
                    continue
                for field in fields:
                    if field == "last_author":
                        state["last_author"] = None
                    else:
                        state["notice"][field] = None  # the field exists: the notice holds it
                await self.config.guild(guild).channels.set_raw(channel_id, value=state)
