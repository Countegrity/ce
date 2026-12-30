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

Logic lives in :mod:`countegrity.ledger` and :mod:`countegrity.audit`, and
the user-facing copy in :mod:`countegrity.texts` (all pure); this module only
marshals Discord I/O and Config state.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import discord
from redbot.core import Config, commands, data_manager
from redbot.core.bot import Red
from redbot.core.utils.chat_formatting import inline

from .audit import (
    SectionStep,
    mark_sections_verified,
    next_section,
    replay_section,
    sections_per_pass,
    span_missing,
)
from .enable import (
    EnableScan,
    LogValidator,
    PendingEnable,
    PendingEvent,
    replay_events,
)
from .ledger import (
    ACCEPTED,
    GAP_JUMP,
    IGNORED,
    INTRO,
    Ledger,
    Record,
    Verdict,
    mask_of_entries,
    mask_range,
    parse_count,
    run_is_dense,
)
from .store import LedgerStore
from .texts import (
    allow_intro_started_text,
    allow_intro_status_text,
    break_notice_text,
    broken_log_reason,
    catch_up_notice_text,
    changed_while_validating_text,
    delete_notice_text,
    disconnected_while_validating_text,
    edit_notice_text,
    edited_tip_notice_text,
    enable_refusal_text,
    format_count,
    format_number,
    same_author_status_text,
    unreadable_reason,
    validating_progress_text,
    validating_text,
)

log = logging.getLogger("red.countegrity.countegrity")

# Arbitrary but fixed: keeps this cog's Config namespace separate.
CONF_IDENTIFIER = 1040432927
_WIPE_CUSTOM_ID = "countegrity:wipe"
_REPAIR_PROOF_ATTEMPTS = 3


class _FetchState(Enum):
    FOUND = "found"
    GONE = "gone"
    UNAVAILABLE = "unavailable"
    INTACT = "intact"  # found and still reads as its count (offender probes only)


@dataclass(frozen=True)
class _FetchResult:
    """Outcome of a message fetch or an offender probe; ``UNAVAILABLE`` is not absence."""

    state: _FetchState
    message: Optional[discord.Message] = None

    @property
    def found(self) -> bool:
        return self.state is _FetchState.FOUND

    @property
    def gone(self) -> bool:
        return self.state is _FetchState.GONE

    @property
    def unavailable(self) -> bool:
        return self.state is _FetchState.UNAVAILABLE

    @property
    def intact(self) -> bool:
        return self.state is _FetchState.INTACT


@dataclass(frozen=True)
class Tuning:
    """The cog's internal tuning knobs: the production values of every cap.

    Fixed on purpose -- these are the optimal settings for every channel, with
    no config surface, so guild admins have nothing extra to manage and
    behavior cannot drift between deployments. Injected (not monkeypatched) at
    construction so every scaled-down test runs the same code paths against
    tiny caps (a 300-record enable scan, 100-count sections) instead of the
    full million-record production sizes.
    """

    audit_pass_interval_seconds: float = 600  # per-channel audit pass cadence (~144/day)
    audit_section_size: int = 3_000  # counts per sweep section (one read-budget unit)
    audit_read_pages: int = 30  # history requests per section read (3,000 records max)
    history_page_sleep_seconds: float = 0.2  # pacing between history requests
    audit_drain_pages: int = 10  # history requests the audit's tail fold may spend per pass
    audit_max_pass_sections: int = 8  # adaptive sweep backlog ceiling per pass
    audit_freshness_hours: float = 24  # re-derive a section after this long, gap or not
    enable_chunk_pages: int = 20  # history requests per chunk of a whole-log read
    catch_up_page_cap: int = 5  # history requests per catch-up
    catch_up_debounce_seconds: float = 2.0  # quiet period before a catch-up re-evaluates
    live_notice_cooldown_seconds: float = 5.0  # coalesce break notices within this window
    bot_message_ttl_seconds: float = 30.0  # how long the bot's own messages may stay
    repair_notice_debounce_seconds: float = 3.0  # coalesce a burst of breaches into one notice


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_int(value: Any, default: Optional[int] = 0) -> Optional[int]:
    """*value* as an int, or *default* when it is not int-like.

    The checkpoint is re-derivable, so a poisoned Config value must never raise
    in a listener.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _is_system_message(message: Any) -> bool:
    """True for a Discord system message (pins, joins, renames, ...).

    Mocks or objects without a usable ``type`` read as user messages; replies
    are user messages, not system ones.
    """
    message_type = getattr(message, "type", None)
    if not isinstance(message_type, discord.MessageType):
        return False
    is_system = getattr(message, "is_system", None)
    if callable(is_system):
        try:
            result = is_system()
        except Exception:
            result = None
        if isinstance(result, bool):
            return result
    return message_type not in (discord.MessageType.default, discord.MessageType.reply)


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

    A keyword-only converter: the command takes ``[keyword] [limit]`` so
    ``before N`` / ``off`` parse the way the docs describe them.
    """

    async def convert(self, ctx: commands.Context, argument: str) -> str:
        keyword = argument.lower()
        if keyword in ("before", "off"):
            return keyword
        raise commands.BadArgument("expected `before` or `off`")


class _IntroKeyword(commands.Converter):
    """The on/off/status keyword of ``count allowintro``."""

    _ON = frozenset({"on", "enable", "true", "yes"})
    _OFF = frozenset({"off", "disable", "false", "no"})

    async def convert(self, ctx: commands.Context, argument: str) -> str:
        keyword = argument.lower()
        if keyword in self._ON:
            return "on"
        if keyword in self._OFF:
            return "off"
        if keyword == "status":
            return "status"
        raise commands.BadArgument("expected `on`, `off` or `status`")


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
        self.config.register_guild(channels={}, intro_channels={})

        # The ledger's number -> message id mapping lives in a per-channel
        # append-only store under Red's data dir instead of in Config, so the
        # hand-editable Config JSON stays small whatever the count.
        self._stores: dict[int, LedgerStore] = {}
        self._store_dir: Path = (
            store_dir if store_dir is not None else data_manager.cog_data_path(self)
        )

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
        # No gap yet; stamped at construction so a persisted section stamp
        # predates it and is re-audited once after startup.
        self._last_gap_ended_at: str = _now_iso()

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
            "allow_intro": False,  # non-count messages before count 1 are allowed
            "audit": {"next_top": None, "sections": {}},  # sweep walk position + freshness
        }

    def _store_for(self, channel: discord.TextChannel) -> LedgerStore:
        """The channel's ledger store, created lazily."""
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

    def _stand_down(self, channel: discord.TextChannel, action: str) -> bool:
        """True (and logged) when *action* must not run on the channel.

        Without the Message Content intent every record reads as empty, so any
        enforcement would delete real counts.
        """
        if not self._content_intent_missing():
            return False
        log.warning("Message Content intent is unavailable; cannot %s in %s", action, channel.id)
        return True

    def _frozen(self, channel: discord.TextChannel, state: Mapping[str, Any]) -> bool:
        """True while a pending or queued repair notice freezes the channel.

        Hole-in-ledger: the channel is frozen until an admin confirms the
        repair (or until the debounced repair notice is posted for a breach
        still queued), because the freeze is what keeps the notice -- its only
        explanation and its repair button -- the channel's most recent message.
        A queued breach keeps its marker until the notice is saved (or the
        breach is dropped), so the freeze never opens during the proof reads.
        """
        return state.get("notice") is not None or channel.id in self._repair_args

    def _number_of(self, state: Mapping[str, Any], message_id: int) -> Optional[int]:
        """The count *message_id* was recorded as, or ``None``."""
        entries = state.get("ledger") or {}
        return next((n for n, mid in entries.items() if mid == message_id), None)

    @staticmethod
    def _fold_after(state: Mapping[str, Any]) -> Optional[int]:
        """Message id a tail fold from *state* reads after, or None for the start."""
        return state["last_message_id"]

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
        current = _as_int(state.get("current", 0))
        if current <= 0:
            return False
        covered = mask_of_entries(state.get("ledger") or {})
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
            is_system=_is_system_message(message),
        )

    def _ledger_from_state(
        self, channel: discord.TextChannel, state: dict[str, Any]
    ) -> Optional[Ledger]:
        """The checkpoint as a Ledger, or ``None`` when the stored state is unusable.

        Callers treat ``None`` as "no state": a corrupted checkpoint must not
        crash a listener, and the daily scan re-derives the ledger from the
        channel log to heal it. The entries dict is the store's cache, adopted
        (not copied) so the live path never iterates the ledger; the caller
        must hold the channel lock to mutate it.
        """
        current = _as_int(state.get("current", 0), None)
        allow_same_before = _as_int(state.get("allow_same_before", 0), None)
        if current is None or allow_same_before is None:
            return None  # unreadable: a listener must not raise, the scan heals it
        if current < 0 or allow_same_before < 0:
            return None
        allow_intro = state.get("allow_intro", False) is True
        store = self._store_for(channel)
        entries = store.entries  # the cache; ensured loaded by _get_state
        # a scan that mutated these rows without saving (a cancelled or
        # superseded catch-up) left the derived fields behind them
        store.refresh_cache()
        if current > 0 and not entries:
            return None  # recorded progress with no ledger rows cannot be trusted
        ledger = Ledger(
            current=current,
            last_author=state.get("last_author"),
            entries=entries,
            allow_same_before=allow_same_before,
            allow_intro=allow_intro,
            _adopt=True,
        )
        # seed the mask from the store's cache so the live path never
        # re-derives it from the entries (O(1) per message, whatever N)
        ledger._mask = store.mask
        return ledger

    @staticmethod
    def _cache_tip(store: LedgerStore, current: int) -> Optional[int]:
        """The store cache's tip when its run past *current* is *provable*.

        Provable means the cache holds every number from ``current + 1`` through
        its own tip: the live and fold paths only ever append accepted counts,
        so a dense run is their own work, while a sparse one is a seeded or
        rolled-back ledger the log must stay the source for. The tip's *message*
        is proven separately (see :meth:`_advance_to_proven_tip`).
        """
        if store.max_number <= current:
            return None
        if not run_is_dense(store.mask, current + 1, store.max_number):
            return None
        return store.max_number

    async def _advance_to_proven_tip(
        self, channel: discord.TextChannel, store: LedgerStore, ledger: Ledger
    ) -> bool:
        """Advance *ledger* over the store cache's provable run, if there is one.

        The live accept path and the folds mutate the cache under the channel
        lock, so it routinely sits ahead of the durable scalars (a superseded
        catch-up is cancelled at its save and leaves it there). *Advance*, not
        jump: the checkpoint moves up to the tip message this call actually
        fetched, and the cache's own mask is adopted only when the run still
        reaches that row -- the cache may keep growing (or be trimmed) while the
        fetch is in flight, and the run past the fetched tip must stay dense for
        the checkpoint to be one the log can prove.
        """
        tip_number = self._cache_tip(store, ledger.current)
        if tip_number is None:
            return False
        tip_mid = store.entries[tip_number]
        fetched = await self._fetch_message(channel, tip_mid)
        if not fetched.found or store.entries.get(tip_number) != tip_mid:
            # the tip's message is gone or unreadable, or its row was trimmed
            # away mid-flight: the run past the checkpoint is not provable, so
            # the durable checkpoint stays the base and the log re-derives the rest
            return False
        if not run_is_dense(store.mask, ledger.current + 1, tip_number):
            return False
        ledger.current = tip_number
        ledger._mask = store.mask
        ledger.last_author = self._record_from_message(fetched.message).author_id
        return True

    async def _live_ledger(
        self, channel: discord.TextChannel, state: dict[str, Any]
    ) -> Optional[Ledger]:
        """The checkpoint as the live path must see it: the durable scalars,
        advanced to the store cache tip when that run is provable.

        Judging a new count against the stale scalars would delete the very
        count the channel is waiting for (see
        :meth:`_advance_to_proven_tip`), so the checkpoint is advanced (never
        backwards) over the provable run; when there is none, the durable
        checkpoint is the judgement base and the incoming count is judged --
        and rejected -- against it rather than accepted over a count that may
        be missing.
        """
        ledger = self._ledger_from_state(channel, state)
        if ledger is None:
            return None
        store = self._store_for(channel)
        await self._advance_to_proven_tip(channel, store, ledger)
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
        current = _as_int(state.get("current", 0))
        ledger = self._ledger_from_state(channel, state)
        if ledger is None:
            return current
        store = self._store_for(channel)
        return self._cache_tip(store, ledger.current) or ledger.current

    def _state_from_ledger(
        self, state: dict[str, Any], ledger: Ledger, last_message_id: Optional[int] = None
    ) -> dict[str, Any]:
        """A copy of *state* with the checkpoint fields replaced by the ledger.

        Non-mutating on purpose: callers keep *state* as a pristine snapshot
        for the ``_save_state_if_unchanged`` merge guard. The heavy ``ledger``
        field is carried as the live int-keyed dict plus its bitset mask
        (``_mask``) and stripped from Config by ``_save_state``.
        """
        new_state = dict(state)
        new_state["current"] = ledger.current
        new_state["last_author"] = ledger.last_author
        if last_message_id is not None:
            new_state["last_message_id"] = last_message_id
        new_state["ledger"] = ledger.entries
        new_state["_mask"] = ledger.mask
        return new_state

    async def _get_state(
        self, channel: discord.TextChannel, *, fast: bool = False
    ) -> Optional[dict[str, Any]]:
        """The channel state, or ``None`` when counting is not enabled here.

        The store cache is attached as ``ledger``: by reference when *fast*
        (the live paths), as an int-keyed copy otherwise, which no live row
        may mutate under.
        """
        channels = await self.config.guild(channel.guild).channels()
        raw = channels.get(str(channel.id))
        if raw is None:
            return None
        store = self._store_for(channel)
        await store.ensure_loaded()
        state = dict(raw)
        state["ledger"] = store.entries if fast else dict(store.entries)
        state["_mask"] = store.mask  # already-known bitset for _save_state
        return state

    async def _get_state_fast(self, channel: discord.TextChannel) -> Optional[dict[str, Any]]:
        """The O(1) view for the live paths (see :meth:`_get_state`)."""
        return await self._get_state(channel, fast=True)

    async def _save_state(self, channel: discord.TextChannel, state: dict[str, Any]) -> None:
        store = self._store_for(channel)
        await store.ensure_loaded()
        ledger = state.get("ledger")
        if ledger is not None:
            # only the live store cache carries the structural guarantee that
            # kept mids are unchanged; copied/derived mappings sync untrusted
            # so the fingerprint catches a mid change
            trusted = ledger is store.entries
            await store.sync(
                ledger,
                mask_hint=state.get("_mask") if trusted else None,
                trust_mask=trusted,
            )
        scalars = {k: v for k, v in state.items() if k not in ("ledger", "_mask")}
        await self.config.guild(channel.guild).channels.set_raw(str(channel.id), value=scalars)

    async def _save_state_if_unchanged(
        self, channel: discord.TextChannel, snapshot: dict[str, Any], new_state: dict[str, Any]
    ) -> bool:
        """Persist *new_state* unless live traffic moved the checkpoint first.

        Merge guard for the folds (the caller holds the channel lock). On
        refusal the store cache is reverted to the file, so an adopted ledger
        that mutated the cache without its save winning never strands the
        checkpoint ahead of the durable state. Lock-free scans use
        :meth:`_save_merged_if_unchanged`.
        """
        return await self._save_if_unchanged_locked(
            channel, snapshot, lambda _fresh: new_state
        )

    async def _save_if_unchanged_locked(
        self,
        channel: discord.TextChannel,
        snapshot: dict[str, Any],
        build: Callable[[dict[str, Any]], Optional[dict[str, Any]]],
        *,
        allow_forward: bool = False,
    ) -> bool:
        """Merge-and-save under the caller's channel lock.

        *build* receives the fresh state and returns the state to persist, or
        ``None`` to refuse the write. The checkpoint guard refuses when
        ``current``/``last_message_id`` moved since *snapshot*. With
        *allow_forward* a checkpoint that only advanced is accepted (the
        caller rebases onto it); a backward move, or a same-current change of
        tip message, is still refused and reverts the store cache to the file.
        """
        current = await self._get_state_fast(channel)
        if current is None:
            return False
        snap_current = _as_int(snapshot.get("current", 0))
        fresh_current = _as_int(current.get("current", 0))
        same_checkpoint = fresh_current == snap_current and current.get(
            "last_message_id"
        ) == snapshot.get("last_message_id")
        if not same_checkpoint and not (allow_forward and fresh_current > snap_current):
            await self._store_for(channel).revert_to_file()
            return False
        new_state = build(current)
        if new_state is None:
            return False
        await self._save_state(channel, new_state)
        return True

    async def _save_merged_if_unchanged(
        self,
        channel: discord.TextChannel,
        snapshot: dict[str, Any],
        build: Callable[[dict[str, Any]], Optional[dict[str, Any]]],
    ) -> bool:
        """Take the channel lock for the fresh read, merge and save of a slow
        lock-free scan.

        *build* rebases the scan's own changes onto the fresh state, so a
        concurrent non-checkpoint write (a repair notice, the author lock,
        ...) survives the save. A checkpoint that legitimately advanced mid-read
        (a live count accepted) is also rebased onto -- the store cache is not
        reverted, since the fresh rows are the ones being merged over -- while
        a backward move or a changed tip message is refused.
        """
        async with self._lock_for(channel.id):
            return await self._save_if_unchanged_locked(
                channel, snapshot, build, allow_forward=True
            )

    async def _fetch_message(
        self, channel: discord.TextChannel, message_id: int
    ) -> _FetchResult:
        """Fetch *message_id* without collapsing absence with failure."""
        try:
            message = await channel.fetch_message(message_id)
        except discord.NotFound:
            return _FetchResult(_FetchState.GONE)
        except (discord.Forbidden, discord.HTTPException, asyncio.TimeoutError):
            return _FetchResult(_FetchState.UNAVAILABLE)
        if message is None:  # stubbed fetch: treat an explicit None as absent
            return _FetchResult(_FetchState.GONE)
        return _FetchResult(_FetchState.FOUND, message)

    async def _deletion_channel(self, channel_id: int) -> Optional[discord.TextChannel]:
        """The counting channel a deletion event applies to, or ``None``.

        A mid-wipe channel is excluded: its deletions are the cog's own
        truncation, not traffic to reconcile.
        """
        channel = await self._event_channel(channel_id)
        if channel is None or channel.id in self._repairing:
            return None
        return channel

    async def _event_channel(self, channel_id: int) -> Optional[discord.TextChannel]:
        """The counting channel for a raw event, or ``None`` (not a counting text channel, or the cog is disabled there)."""
        channel = self._text_channel(channel_id)
        if channel is None or await self.bot.cog_disabled_in_guild(self, channel.guild):
            return None
        return channel

    def _text_channel(self, channel_id: int) -> Optional[discord.TextChannel]:
        """The guild text channel behind *channel_id*, or ``None`` (a stale
        state entry can name a channel that is gone or of another type)."""
        channel = self.bot.get_channel(int(channel_id))
        if not isinstance(channel, discord.TextChannel) or channel.guild is None:
            return None
        return channel

    async def _author_of(
        self, channel: discord.TextChannel, message_id: Optional[int]
    ) -> Optional[int]:
        """The author of *message_id*, or ``None`` when it is gone or unknown."""
        if message_id is None:
            return None
        fetched = await self._fetch_message(channel, message_id)
        return fetched.message.author.id if fetched.found else None

    # ------------------------------------------------------------------ #
    # events
    # ------------------------------------------------------------------ #

    @commands.Cog.listener("on_message_without_command")
    async def on_message_without_command(self, message: discord.Message) -> None:
        """Live check: evaluate every new message in a counting channel."""
        if _is_system_message(message):
            return
        # Ordinary bots are ignored; webhook messages may carry author.bot
        # and must still reach the handler so they are enforced.
        if message.author.bot and getattr(message, "webhook_id", None) is None:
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

    @staticmethod
    def _already_recorded(ledger: Ledger, record: Record, number: Optional[int]) -> bool:
        """True when *record* is already the ledger row for its own number."""
        return (
            record.is_countable
            and number is not None
            and number <= ledger.current
            and ledger.entries.get(number) == record.message_id
        )

    async def _handle_message(self, message: discord.Message) -> None:
        """Process one message under the channel lock (the testable core)."""
        channel = message.channel  # type: ignore[attr-defined]  # TextChannel by caller
        record = self._record_from_message(message)
        if record.is_system:
            return  # Discord system message: never a count, never deleted
        if self._stand_down(channel, "enforce counting"):
            return
        state = await self._get_state_fast(channel)
        if state is None:
            return
        if self._frozen(channel, state):
            # every message is blocked while the freeze holds, so the repair
            # notice stays the channel's most recent one
            await self._delete_message(message)
            return
        ledger = await self._live_ledger(channel, state)
        if ledger is None:
            log.warning("ignoring message in %s: stored checkpoint is unreadable", channel.id)
            return
        number = parse_count(record.content)
        if self._already_recorded(ledger, record, number):
            # this exact message is already recorded at its number (a fold
            # ingested it first, or its gateway event arrived late): not a
            # duplicate count, and it must not be deleted
            return
        verdict = ledger.ingest(record)
        if verdict.kind == GAP_JUMP and ledger.mask.bit_length() <= ledger.current + 1:
            # The checkpoint can lag the log after a gateway gap or a restart
            # whose drain has not run: fold what sits between the checkpoint
            # and this message before rejecting it as a jump. Rows already
            # recorded above the checkpoint (an unprovable store-cache run)
            # are not a gateway gap and keep their existing treatment.
            if await self._fold_missed_tail(channel, before_message_id=message.id):
                state = await self._get_state_fast(channel)
                if state is None:
                    return
                if self._frozen(channel, state):
                    await self._delete_message(message)
                    return
                ledger = await self._live_ledger(channel, state)
                if ledger is None:
                    log.warning(
                        "ignoring message in %s: stored checkpoint is unreadable", channel.id
                    )
                    return
                if self._already_recorded(ledger, record, number):
                    return
                verdict = ledger.ingest(record)
        if verdict.kind == ACCEPTED:
            await self._save_state(
                channel, self._state_from_ledger(state, ledger, last_message_id=message.id)
            )
            await self._clear_stale_live_notice(channel)
        elif verdict.kind in (IGNORED, INTRO):
            return
        else:
            await self._delete_message(message)
            text = break_notice_text(verdict, offender_id=message.author.id)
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
        channel = await self._deletion_channel(payload.channel_id)
        if channel is None:
            return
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
        channel = await self._deletion_channel(payload.channel_id)
        if channel is None:
            return
        pending = self._pending_enables.get(channel.id)
        if pending is not None and await pending.record(
            *[PendingEvent.delete(message_id) for message_id in payload.message_ids]
        ):
            return
        async with self._lock_for(channel.id):
            for message_id in sorted(payload.message_ids, reverse=True):
                await self._handle_deleted_message(channel, message_id)

    async def _handle_deleted_message(self, channel: discord.TextChannel, message_id: int) -> None:
        """Reconcile the checkpoint with one deleted message (lock held).

        A deletion of the pending repair notice's own message (a mod, a purge,
        automod) is re-posted on the spot: its id matches no ledger row, so it
        would otherwise be passed over and the freeze would stay silent until
        the next audit pass. A deletion of an edit notice's *offender* message
        resolves the notice (see :meth:`_drop_deleted_tip`).
        """
        state = await self._get_state(channel)
        if state is None:
            return
        notice = state.get("notice")
        if notice is not None and notice.get("message_id") == message_id:
            await self._ensure_notice_visible(channel, state)
            return
        number = self._number_of(state, message_id)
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
        self._queue_repair_notice(channel, self._breach(state, number))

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
        # every fetched message would read as empty: an edit on the tip would
        # be "enforced" away, deleting real counts
        if self._stand_down(channel, "check the edited tip"):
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
                healed = await self._try_heal_edit_notice(channel, state, payload.message_id)
                if healed:
                    await self._save_state(channel, state)
                    return
                if healed is None:
                    return  # unreadable: cannot prove restored or broken, retry later
                # A still-broken edit at the tip is auto-enforced (the count
                # rolls back), which also resolves the stale notice.
                if notice.get("missing_number") == tip:
                    fetched = await self._fetch_message(channel, payload.message_id)
                    if fetched.unavailable:
                        return  # cannot prove the offender or its author; retry later
                    message = fetched.message if fetched.found else None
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
                            edited_tip_notice_text(int(notice["missing_number"]), offender_id),
                            offender_ids=(offender_id,),
                        )
                return
            number = self._number_of(state, payload.message_id)
            if number is None:
                return
            fetched = await self._fetch_message(channel, payload.message_id)
            if fetched.unavailable:
                return  # cannot tell edited from deleted; the sweep retries
            if fetched.gone:
                return  # deleted; the delete handler owns it
            message = fetched.message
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
                    edited_tip_notice_text(number, record.author_id),
                    offender_ids=(record.author_id,),
                )
                return
            self._queue_repair_notice(channel, self._breach(state, number, edited_message=message))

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
            await self._clear_pending_allow_intro(channel.guild, channel.id)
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
        cooldown = self.tuning.live_notice_cooldown_seconds
        mentions = self._allowed_mentions_for(offender_ids)
        previous = self._live_notices.get(channel.id)
        previous_message: Optional[discord.Message] = None
        if previous is not None:
            message, posted = previous
            if time.monotonic() - posted < cooldown:
                # coalesce into the standing notice
                with contextlib.suppress(discord.HTTPException):
                    await message.edit(content=text, allowed_mentions=mentions)
                    self._set_live_notice(channel, message)
                    return
            previous_message = message
        try:
            message = await channel.send(text, silent=True, allowed_mentions=mentions)
        except (discord.Forbidden, discord.HTTPException):
            log.warning(
                "cannot post live notice in %s (%d); send failed",
                channel.id,
                channel.guild.id,
            )
            return
        # Point the bookkeeping at the new notice before removing the old one,
        # so a pending cleanup timer for the old notice sees the replacement.
        self._set_live_notice(channel, message)
        if previous_message is not None and previous_message.id != message.id:
            await self._delete_message(previous_message)

    def _live_notice(self, channel: discord.TextChannel) -> Optional[discord.Message]:
        """The channel's standing live notice, if one is still within its TTL."""
        entry = self._live_notices.get(channel.id)
        return None if entry is None else entry[0]

    def _set_live_notice(self, channel: discord.TextChannel, message: discord.Message) -> None:
        """Make *message* the channel's standing notice and (re)arm its cleanup."""
        self._live_notices[channel.id] = (message, time.monotonic())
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
            standing = self._live_notice(channel)
            if standing is None or standing.id != message.id:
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
        message = self._live_notice(channel)
        self._live_notices.pop(channel.id, None)
        self._cancel_notice_cleanup(channel.id)
        if message is None:
            return
        with contextlib.suppress(discord.HTTPException, discord.Forbidden):
            await message.delete()

    # ------------------------------------------------------------------ #
    # catch-up: re-evaluate recent logs on every new addition
    # ------------------------------------------------------------------ #

    def _schedule_catch_up(self, channel: discord.TextChannel, *, debounce: bool = True) -> None:
        """Arm a tail fold; a debounced call never pushes out a pending one.

        Replacing the pending task on every message would starve the catch-up
        on a channel where people keep posting inside the debounce window: the
        first armed fold runs on its own schedule while the channel lock keeps
        it consistent with live traffic.
        """
        if debounce:
            pending = self._catch_ups.get(channel.id)
            if pending is not None and not pending.done():
                return
        self._schedule_task(
            self._catch_ups,
            channel.id,
            self._run_catch_up(channel, debounce=debounce),
        )

    async def _run_catch_up(self, channel: discord.TextChannel, *, debounce: bool = True) -> None:
        task = asyncio.current_task()
        try:
            if debounce:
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
        async with self._lock_for(channel.id):
            snapshot = await self._get_state_fast(channel)
            if snapshot is None:
                return
            await self._fold_tail_locked(channel, snapshot, page_cap=self.tuning.catch_up_page_cap)

    async def _reconcile_tail(self, channel: discord.TextChannel) -> None:
        """Fold everything newer than a re-derived checkpoint before live counting.

        The checkpoint recovery re-derives the whole log in bounded chunks; a
        channel whose log still moved while it read is restored only once the
        whole unread tail is folded into the derivation, so the first live
        counts are judged against the true tip instead of being deleted as gap
        jumps. Folds in bounded pages until the log is covered; each fold
        takes the channel lock, so the caller must not hold it. Read-only
        (``enforce=False``): the recovery is documented to delete nothing, so
        its violations are left for the daily sweep to enforce.
        """
        await self._drain_tail(channel, page_cap=None, enforce=False)

    async def _fold_tail(
        self,
        channel: discord.TextChannel,
        snapshot: dict[str, Any],
        *,
        page_cap: int,
        enforce: bool = True,
        before_id: Optional[int] = None,
    ) -> bool:
        """Fold the tail under the channel lock (the testable entry point)."""
        async with self._lock_for(channel.id):
            return await self._fold_tail_locked(
                channel, snapshot, page_cap=page_cap, enforce=enforce, before_id=before_id
            )

    async def _fold_tail_locked(
        self,
        channel: discord.TextChannel,
        snapshot: dict[str, Any],
        *,
        page_cap: int,
        enforce: bool = True,
        before_id: Optional[int] = None,
    ) -> bool:
        """One bounded tail fold, with the channel lock held by the caller.

        Replay *page_cap* pages newer than the checkpoint into it. Returns True
        when the read hit the cap, so the audit's drain loop knows more traffic
        may remain. The store-cache absorb returns ``True`` only when it could
        *not* fold everything in one page past the cache: an absorb that
        reached the log's tip reports ``False`` so a caller that counts reads
        against a page budget (the drain loop) does not burn a second page on
        nothing.

        ``enforce=False`` validates without enforcing: rule-breaking records
        are skipped over instead of deleted, and no break notice is posted.
        Callers that must not touch the log (the checkpoint recovery that
        restored a lost ledger) use it; the daily sweep enforces what they
        leave behind.
        """
        if self._stand_down(channel, "fold the tail"):
            return False
        after = self._fold_after(snapshot)
        # An edit restored while the bot was down sits outside the fold
        # window: verify the noticed message directly so the repair notice
        # clears once it reads as its count again.
        offender_message_id = (snapshot.get("notice") or {}).get("offender_message_id")
        healed = offender_message_id is not None and await self._try_heal_edit_notice(
            channel, snapshot, offender_message_id
        )
        absorbed = await self._fold_from_cache(
            channel, snapshot, enforce=enforce, before_id=before_id
        )
        if absorbed is not None:
            return absorbed
        records, truncated, _ = await self._read_history(
            channel, after=after, page_cap=page_cap, before_id=before_id
        )
        records = [record for record in records if not record.is_system]
        if not records:
            if healed:
                await self._save_state_if_unchanged(channel, snapshot, snapshot)
            return False
        ledger = self._ledger_from_state(channel, snapshot)
        if ledger is None:
            log.warning("skipping catch-up in %s: stored checkpoint is unreadable", channel.id)
            return False
        await self._settle_records(channel, snapshot, ledger, records, enforce=enforce)
        new_state = self._state_from_ledger(
            snapshot, ledger, last_message_id=records[-1].message_id
        )
        await self._save_state_if_unchanged(channel, snapshot, new_state)
        return bool(truncated)

    async def _fold_missed_tail(
        self, channel: discord.TextChannel, *, before_message_id: int
    ) -> bool:
        """Fold the tail between the checkpoint and a live message (lock held).

        A GAP_JUMP means the checkpoint is waiting for numbers the log may
        already hold: after a gateway gap or a restart the missed counts sit in
        history with no live event of their own. Fold them in bounded pages,
        stopping before the live message so that message is still classified by
        the live path; returns True when the checkpoint advanced.
        """
        moved = False
        while True:
            snapshot = await self._get_state_fast(channel)
            if snapshot is None:
                return moved
            if snapshot.get("notice") is not None:
                return moved
            more = await self._fold_tail_locked(
                channel,
                snapshot,
                page_cap=self.tuning.catch_up_page_cap,
                before_id=before_message_id,
            )
            after = await self._get_state_fast(channel)
            if after is None or after.get("last_message_id") == snapshot.get("last_message_id"):
                return moved
            moved = True
            if not more:
                return moved

    async def _settle_records(
        self,
        channel: discord.TextChannel,
        snapshot: dict[str, Any],
        ledger: Ledger,
        records: list[Record],
        *,
        enforce: bool,
    ) -> None:
        """Replay *records* into *ledger* and enforce on what breaks it.

        Every violation is deleted -- the records are all newer than the
        checkpoint, so none backs a recorded count -- along with our own
        messages past the bot-message TTL, and one transient notice names the
        offenders. A pending repair notice must stay the channel's most recent
        message, so no transient notice is posted on top of it.
        """
        violations: list[tuple[Record, Verdict]] = []
        for record in records:
            verdict = ledger.ingest(record)
            if verdict.is_violation:
                violations.append((record, verdict))
        if not enforce:
            return
        stale = await self._stale_bot_message_ids(channel, records, snapshot)
        to_delete = [record.message_id for record, _verdict in violations] + stale
        if to_delete:
            await self._delete_message_ids(channel, to_delete)
        if violations and snapshot.get("notice") is None:
            await self._post_catch_up_notice(channel, violations, ledger.next_expected)

    async def _fold_from_cache(
        self,
        channel: discord.TextChannel,
        snapshot: dict[str, Any],
        *,
        enforce: bool = True,
        before_id: Optional[int] = None,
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
        if not await self._advance_to_proven_tip(channel, store, ledger):
            # nothing to absorb, or the run is not provable: a seeded or
            # rolled-back ledger (or a cache tip whose message is gone) means
            # the log must stay the source for what is recorded above the
            # checkpoint, so the history fold still reverifies it
            return None
        mid = store.entries[ledger.current]
        # Traffic may sit past the cache tip (a quiet channel's backlog, or
        # an accept that raced the tip fetch): fold one history page beyond
        # it so a drain reaches the truth on this pass, and report truncation
        # exactly like a bounded read. The page is free: it is the read the
        # absorb just skipped, repriced from the tip instead of the stale
        # checkpoint. The jump and the probe fold persist in one save, so the
        # merge guard still compares against this fold's original snapshot.
        records, truncated, _ = await self._read_history(
            channel, after=mid, page_cap=1, before_id=before_id
        )
        records = [record for record in records if not record.is_system]
        await self._settle_records(channel, snapshot, ledger, records, enforce=enforce)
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
        text = catch_up_notice_text(violations, offenders, expected)
        await self._post_live_notice(channel, text, offender_ids=offenders)

    # ------------------------------------------------------------------ #
    # audit: whole-log coverage through a sectioned daily sweep
    # ------------------------------------------------------------------ #

    @commands.Cog.listener("on_disconnect")
    async def on_gateway_disconnect(self) -> None:
        """The websocket dropped: the cog saw no events until it reconnects."""
        self._gateway_down_at = time.monotonic()

    def _close_gateway_gap(self) -> bool:
        """Mark the last missed-events window over (idempotent: a reconnect
        fires several ready-ish events, the first one closes the gap).

        Returns True only when this call closed a gap, so the caller can arm
        the tail recovery once per connection instead of per event.
        """
        if self._gateway_down_at is None:
            return False
        self._gateway_down_at = None
        self._last_gap_ended_at = _now_iso()
        return True

    async def _arm_gateway_catch_ups(self, *, immediate: bool = False) -> None:
        """Arm a tail fold for every counting channel after a gateway event.

        Missed counts posted while the connection was down have no live event
        of their own: the fold runs (immediately on a resumed session, after
        the normal debounce otherwise) instead of waiting up to the audit
        interval, and the live GAP_JUMP check still verifies any message that
        reaches the gateway before the fold finishes.
        """
        for guild in list(self.bot.guilds):
            if await self.bot.cog_disabled_in_guild(self, guild):
                continue
            channels = await self.config.guild(guild).channels()
            for channel_id in channels:
                channel = self._text_channel(channel_id)
                if channel is None or channel.id in self._repairing:
                    continue
                self._schedule_catch_up(channel, debounce=not immediate)

    @commands.Cog.listener("on_connect")
    async def on_gateway_connect(self) -> None:
        if self._close_gateway_gap():
            await self._arm_gateway_catch_ups()

    @commands.Cog.listener("on_ready")
    async def on_gateway_ready(self) -> None:
        if self._close_gateway_gap():
            await self._arm_gateway_catch_ups()

    @commands.Cog.listener("on_resumed")
    async def on_gateway_resumed(self) -> None:
        self._close_gateway_gap()
        await self._arm_gateway_catch_ups(immediate=True)

    async def _audit_loop(self) -> None:
        try:
            await self.bot.wait_until_ready()
        except asyncio.CancelledError:
            return
        # Re-attach persistent views (and re-post notices that vanished
        # while the cog was unloaded). Guilds are fully known by now.
        with contextlib.suppress(Exception):
            await self._rebind_views()
        # Arm the tail folds once the bot is ready: a cog loaded at runtime
        # misses the ready/connect events, and a cold start can fire them
        # before cog_load registers the listeners. A pending debounced catch-up
        # is left alone, so an on_ready that already armed one is not duplicated.
        with contextlib.suppress(Exception):
            await self._arm_gateway_catch_ups()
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
                channel = self._text_channel(channel_id)
                if channel is None:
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
        # every history record would read as empty: the sweep would derive an
        # empty log and delete the whole channel
        if self._stand_down(channel, "audit"):
            return
        state = await self._get_state(channel)
        if state is None:
            return
        if self._frozen(channel, state):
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
        if self._frozen(channel, state):
            return  # a live event froze the channel while the drain ran
        audit = state.get("audit") or {}
        current = int(state.get("current", 0))
        per_pass = sections_per_pass(
            audit,
            current,
            section_size=self.tuning.audit_section_size,
            max_per_pass=self.tuning.audit_max_pass_sections,
            pass_interval_seconds=self.tuning.audit_pass_interval_seconds,
        )
        for _ in range(per_pass):
            state = await self._get_state(channel)
            if state is None:
                return
            if self._frozen(channel, state):
                return
            if not await self._audit_section(channel, state, read_pages=read_pages):
                return

    async def _drain_tail(
        self,
        channel: discord.TextChannel,
        *,
        page_cap: Optional[int],
        enforce: bool = True,
    ) -> None:
        """Fold everything newer than the checkpoint into the ledger.

        The tail is drained in ``catch_up_page_cap``-page bites, for at most
        *page_cap* pages (``None``: until the log is covered): the audit calls
        it on every pass, so a quiet channel that fell behind while the bot was
        down still catches up without waiting for traffic to arm a catch-up,
        and the checkpoint recovery calls it after a re-derivation, deleting
        nothing (``enforce=False``).
        """
        remaining = page_cap
        while remaining is None or remaining > 0:
            used = self.tuning.catch_up_page_cap
            if remaining is not None:
                used = min(used, remaining)
            async with self._lock_for(channel.id):
                snapshot = await self._get_state_fast(channel)
                if snapshot is None:
                    return
                if snapshot.get("notice") is not None:
                    return  # a repair notice freezes the channel: the fold is pointless
                more = await self._fold_tail_locked(
                    channel, snapshot, page_cap=used, enforce=enforce
                )
            if remaining is not None:
                remaining -= used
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
        stored_limit = _as_int(state.get("allow_same_before", 0))
        allow_intro = state.get("allow_intro", False) is True
        recorded = _as_int(state.get("current", 0))
        validator, failed = await self._stream_log(
            channel, allow_same_before=stored_limit, allow_intro=allow_intro
        )
        if failed:
            return  # a failed read proves nothing: retry next pass
        ledger = validator.ledger
        reach = ledger.current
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
                    channel, **self._breach(state, reach + 1, entries=ledger.entries)
                )
                return
            # Exactly the recorded tip is unproven: it leaves no hole (nothing
            # above it survives to depend on it), so the derivation below it is
            # adopted and that count can simply be written again.
        new_state = self._state_from_ledger(state, ledger)
        new_state["allow_same_before"] = int(stored_limit)
        new_state["allow_intro"] = allow_intro
        new_state["last_message_id"] = ledger.entries.get(ledger.current)
        # the re-derived rows may rewrite mids below the old tip; the mapping
        # is not the store cache, so its sync is untrusted and fingerprints the
        # shared prefix instead of trusting the kept rows
        new_state.pop("_mask", None)
        if await self._save_state_if_unchanged(channel, state, new_state):
            log.warning(
                "re-derived the lost checkpoint in %s from the channel log (%d counts)",
                channel.id,
                ledger.current,
            )
            await self._reconcile_tail(channel)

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
        entries = state.get("ledger") or {}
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
                return await self._advance_audit(channel, state, step)
        last_author = None
        if anchor_mid is not None:
            fetched = await self._fetch_message(channel, anchor_mid)
            if fetched.unavailable:
                return False  # cannot prove the anchor: retry next pass, touch nothing
            if fetched.gone:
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
                await self._raise_notice(channel, **self._breach(state, known_good + 1))
                return False
            last_author = fetched.message.author.id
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
        records = [record for record in records if not record.is_system]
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
            allow_intro=state.get("allow_intro", False) is True,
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
                offender = await self._edited_message(channel, state, end)
                if offender.unavailable:
                    return False  # cannot tell edit from deletion: retry next pass
                if offender.intact:
                    return False  # still reads as its count: never an edited tip
                offender_message = offender.message if offender.found else None
                await self._advance_audit(
                    channel,
                    state,
                    step,
                    merge=lambda fresh: self._merge_span_state(
                        fresh,
                        entries,
                        ledger,
                        start,
                        end,
                        replace_tip=True,
                        last_message_id=newest_message_id,
                        snapshot_current=current,
                    ),
                )
                # The edited tip's message no longer backs a ledger entry, so
                # auto-enforcement deletes it once the rollback is persisted
                # (the delete event then finds nothing recorded for it).
                if offender_message is not None:
                    await self._delete_message(offender_message)
                    offender_id = self._record_from_message(offender_message).author_id
                    await self._post_live_notice(
                        channel,
                        edited_tip_notice_text(end, offender_id),
                        offender_ids=(offender_id,),
                    )
                return False
            # A recorded message that still exists but no longer reads as its
            # number (an edit the cog missed) is reported as such, naming the
            # author so they can undo it instead of jumping to truncation.
            offender = await self._edited_message(channel, state, missing_number)
            if offender.unavailable:
                return False  # cannot prove edit vs deletion: retry next pass
            if offender.intact:
                return False  # still reads as its count: not an edit
            offender_message = offender.message if offender.found else None
            await self._raise_notice(
                channel, **self._breach(state, missing_number, edited_message=offender_message)
            )
            return False
        # The section re-derived the recorded ledger: persist it (and the tip
        # fields when this is the newest section) and advance the walk.
        return await self._advance_audit(
            channel,
            state,
            step,
            merge=lambda fresh: self._merge_span_state(
                fresh,
                entries,
                ledger,
                start,
                end,
                replace_tip=end == current,
                last_message_id=newest_message_id if end == current else None,
                snapshot_current=current,
            ),
        )

    async def _advance_audit(
        self,
        channel: discord.TextChannel,
        state: dict[str, Any],
        step: SectionStep,
        *,
        merge: Optional[Callable[[dict[str, Any]], Optional[dict[str, Any]]]] = None,
    ) -> bool:
        """Persist the sweep's walk advanced past *step* — with the section's
        derived checkpoint when *merge* is given (a verification), or alone
        (a skip of a still-fresh section). Returns False once the rotation
        completed, or nothing could be written, so the caller stops the pass.

        The walk must survive restarts, so both the walk position and the
        per-section freshness stamps live in the channel state. The fresh
        read, merge and save run under the channel lock: *merge* rebases the
        sweep's own changes onto the fresh state, so concurrent non-checkpoint
        writes (notice, allow_same_before, ...) survive, and a fresh repair
        notice makes the sweep refuse the save rather than stamp over the
        freeze. A checkpoint that only advanced mid-read (a live count) is
        likewise rebased onto; a backward move is refused. A section's
        freshness stamp is renewed only by a real verification (*merge* given);
        a skip advances the walk without touching it, so the daily window is
        always measured from the last actual re-derivation.
        """

        def build(fresh: dict[str, Any]) -> Optional[dict[str, Any]]:
            if self._frozen(channel, fresh):
                return None  # a repair notice raised mid-read: never stamp over it
            if merge is not None:
                out = merge(fresh)
                if out is None:
                    return None  # the section can no longer be proven
            else:
                out = dict(fresh)
            base_audit = fresh.get("audit") or {}
            audit_out = dict(base_audit)
            if merge is not None:
                sections = dict(base_audit.get("sections") or {})
                sections[str((step.start - 1) // self.tuning.audit_section_size)] = _now_iso()
                audit_out["sections"] = sections
            audit_out["next_top"] = step.next_top
            out["audit"] = audit_out
            if step.completes_rotation:
                out["last_full_scan"] = _now_iso()
            return out

        saved = await self._save_merged_if_unchanged(channel, state, build)
        return saved and not step.completes_rotation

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
        snapshot_current: int,
    ) -> Optional[dict[str, Any]]:
        """Rebase *state*'s section *[start..end]* onto the derived *ledger*,
        preserving concurrent live traffic.

        *entries* is the pre-read snapshot's ledger. The fresh state must still
        cover it: a backward checkpoint move, an unproven fresh checkpoint, or
        any change to the verified span's rows refuses the merge (``None``), so
        a section that can no longer be proven is never stamped. Rows the live
        path accepted above the snapshot are kept; the tip fields are replaced
        from the derivation only when the checkpoint did not advance mid-read
        (never rolling ``current``/``last_message_id``/rows backwards).

        The tip replacement extends to the derived tip: the section's read may
        have folded traffic beyond the recorded ``end`` (accepted by the
        replay), and a rolled-back tip drops recorded entries above it, so
        the merged span must track ``ledger.current`` for the ledger and the
        checkpoint to stay consistent.

        The rows are derived from the log, not the live ingest's own accepts,
        so the merged mapping must never reach the store under its hot-path
        trust: a span whose rows all re-derive as recorded needs no store write
        at all, and one that changed is handed over int-keyed without the
        cached mask so ``sync`` fingerprints the kept mids and repacks when a
        derivation corrected one.
        """
        fresh_current = _as_int(state.get("current", 0), 0)
        if fresh_current < snapshot_current:
            return None  # checkpoint rolled back mid-read: cannot prove the section
        if self._checkpoint_unproven(state):
            return None
        fresh_entries = state.get("ledger") or {}
        for n in range(start, end + 1):
            if fresh_entries.get(n) != entries.get(n):
                return None  # the verified span changed mid-read
        out = dict(state)
        merged: dict[int, int] = dict(fresh_entries)
        changed = False
        for n in range(start, end + 1):
            mid = ledger.entries.get(n)
            if mid == entries.get(n):
                continue  # re-derived the recorded row unchanged
            if mid is None:
                if fresh_current > snapshot_current and n in fresh_entries:
                    return None  # never drop a row the live checkpoint covers
                merged.pop(n, None)
            else:
                merged[n] = mid
            changed = True
        if replace_tip and fresh_current == snapshot_current:
            span_end = max(end, ledger.current)
            for n in range(end + 1, span_end + 1):
                mid = ledger.entries.get(n)
                if mid == entries.get(n):
                    continue
                changed = True
                if mid is None:
                    merged.pop(n, None)
                else:
                    merged[n] = mid
            out["current"] = ledger.current
            out["last_author"] = ledger.last_author
            if last_message_id is not None:
                out["last_message_id"] = last_message_id
        if changed:
            out["ledger"] = merged
            out.pop("_mask", None)
        else:
            # the section re-derived exactly the recorded rows: the store
            # already holds them (plus any live rows), so there is nothing
            # to sync
            out.pop("ledger", None)
            out.pop("_mask", None)
        return out

    async def _edited_message(
        self, channel: discord.TextChannel, state: dict[str, Any], number: int
    ) -> _FetchResult:
        """The count *number*'s recorded message, when it exists as an edit.

        FOUND means the message was fetched and no longer reads as *number*:
        the breach is an edit, which the repair notices name so the author can
        undo it. GONE means it is missing (a deletion); INTACT means it still
        reads as its count, so the log read disagrees with the fetch and
        neither an edit nor a deletion is proven. An unavailable fetch proves
        neither.
        """
        message_id = (state.get("ledger") or {}).get(number)
        if message_id is None:
            return _FetchResult(_FetchState.GONE)
        fetched = await self._fetch_message(channel, message_id)
        if fetched.found and self._is_count_record(
            self._record_from_message(fetched.message), number
        ):
            return _FetchResult(_FetchState.INTACT, fetched.message)
        return fetched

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
        mid = (state.get("ledger") or {}).get(known_good)
        if mid is not None:
            fetched = await self._fetch_message(channel, mid)
            if fetched.unavailable:
                return None  # unprovable: never guess a lower anchor
            if fetched.found:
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
        entries = state.get("ledger") or {}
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
        before_id: Optional[int] = None,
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
        whenever that tail fits the budget (a previous counting bot's
        confirmation of the tip, the one record newer than it) and parks when
        it does not. Charging the span's own records to that budget instead
        spends it before the read reaches the traffic past the span, parking
        the walk on a read whose span is fully covered. ``None`` (reads that
        are not a span) keeps the cap absolute.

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

        When *before_id* is given, records at or after that message id are left
        out of the read: a live gap fold stops before the message it is
        judging, so that message is still classified by the live path. Nothing
        at or past the bound counts as truncation, because the read reached
        the end of the range it was asked for.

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
                if before_id is not None and message.id >= before_id:
                    break  # the live message being judged is not part of the fold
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
                    parse_count(record.content)
                    if stop_above is not None and record.is_countable
                    else None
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
        return (
            not record.is_system
            and record.content == str(number)
            and not record.has_extra_components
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
        entries = state.get("ledger") or {}
        anchor_id = entries.get(number - 1)
        last_author = await self._author_of(channel, anchor_id)
        notice = state.get("notice") or {}
        if notice and notice.get("missing_number") == number:
            await self._resolve_notice(channel, state)  # the noticed count is gone
        self._roll_back_state(
            state, number - 1, last_author=last_author, last_message_id=anchor_id
        )
        await self._save_state(channel, state)

    def _roll_back_state(
        self,
        state: dict[str, Any],
        known_good: int,
        *,
        last_author: Optional[int],
        last_message_id: Optional[int],
    ) -> None:
        """Roll *state* (and its ledger rows) back to a proven count.

        The rows are re-derived rather than the live path's own accepts, so
        the mapping is not the store cache and without the cached mask the
        store's sync fingerprints the kept mids instead of trusting them.
        """
        state["current"] = known_good
        state["last_author"] = last_author
        state["last_message_id"] = last_message_id
        state["ledger"] = {
            n: mid for n, mid in (state.get("ledger") or {}).items() if n <= known_good
        }
        state.pop("_mask", None)  # the stale mask no longer matches: re-derive

    def _breach(
        self,
        state: Mapping[str, Any],
        missing_number: int,
        *,
        edited_message: Optional[discord.Message] = None,
        entries: Optional[Mapping[int, int]] = None,
    ) -> dict[str, Any]:
        """The repair a count the log no longer proves needs.

        *edited_message* is that count's message still sitting in the channel
        (an edit the cog missed), which the repair names so the author can undo
        the edit instead of confirming a truncation. *entries* overrides the
        state's ledger rows for the anchor lookup (the recovery passes its own
        re-derived rows, which the state does not carry yet).
        """
        if entries is None:
            entries = state.get("ledger") or {}
        known_good = missing_number - 1
        breach: dict[str, Any] = {
            "missing_number": missing_number,
            "known_good": known_good,
            # count 1's anchor is the empty channel itself: no message to prove
            "anchor_message_id": entries.get(known_good) if known_good > 0 else None,
        }
        if edited_message is not None:
            breach["kind"] = "edit"
            breach["offender_message_id"] = edited_message.id
            breach["offender_id"] = self._record_from_message(edited_message).author_id
        return breach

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
    ) -> Optional[dict[str, Any]]:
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

        Returns ``None`` when a transient fetch or partial read leaves the
        anchor unproven: the caller must retry, never post a notice on an
        anchor it could not prove.
        """
        missing_number = _as_int(breach.get("missing_number"), None)
        if missing_number is None or missing_number <= 1:
            return breach
        state = await self._get_state_fast(channel)
        if state is None:
            return None
        known_good = await self._proven_anchor_below(channel, state, missing_number)
        if known_good is None:
            return None  # unprovable: retry rather than fabricate a lower anchor
        if known_good >= missing_number - 1:
            return breach  # the named anchor itself is proven intact
        return self._breach(state, known_good + 1)

    async def _run_repair_notice(self, channel: discord.TextChannel) -> None:
        # The queued marker stays in ``_repair_args`` for the whole proof and
        # commit: popping it early opens the freeze while the HTTP reads run
        # and lets a live count slip over the hole.
        task = asyncio.current_task()
        keep_freeze = False
        try:
            for attempt in range(_REPAIR_PROOF_ATTEMPTS):
                await asyncio.sleep(self.tuning.repair_notice_debounce_seconds)
                breach = self._repair_args.get(channel.id)
                if breach is None:
                    return
                holds = await self._breach_still_holds(channel, breach)
                if holds is False:
                    return  # healed: no notice will be posted
                proved = None if holds is None else await self._prove_breach_anchor(channel, breach)
                if proved is None:
                    # Unprovable (transient fetch or partial read): keep the
                    # breach queued and retry; after the cap drop it and let the
                    # sweep retry so the channel is not frozen forever.
                    if attempt + 1 < _REPAIR_PROOF_ATTEMPTS:
                        continue
                    return
                retry = False
                async with self._lock_for(channel.id):
                    state = await self._get_state(channel)
                    if state is None:
                        return
                    # State may have moved while the proof reads ran: re-check
                    # the breach against the fresh ledger before committing.
                    holds = await self._breach_still_holds(channel, breach, state=state)
                    if holds is False:
                        return
                    if holds is None or not self._anchor_matches_state(state, proved):
                        retry = True
                    else:
                        await self._raise_notice(channel, **proved)
                        return
                if retry and attempt + 1 < _REPAIR_PROOF_ATTEMPTS:
                    continue
                return
        except asyncio.CancelledError:
            # A replacement task may own the queued breach (and the freeze);
            # its marker must survive this task's teardown.
            keep_freeze = True
        except Exception:
            log.exception("repair notice failed for %s", channel.id)
        finally:
            if not keep_freeze:
                self._repair_args.pop(channel.id, None)
            self._drop_task_if_ours(self._repair_notices, channel.id, task)

    def _anchor_matches_state(self, state: Mapping[str, Any], proved: Mapping[str, Any]) -> bool:
        """True when *proved*'s advertised anchor still matches the fresh ledger."""
        known_good = _as_int(proved.get("known_good"), 0)
        if known_good is None or known_good <= 0:
            return True
        anchor_id = proved.get("anchor_message_id")
        return anchor_id is not None and (state.get("ledger") or {}).get(known_good) == anchor_id

    async def _breach_still_holds(
        self,
        channel: discord.TextChannel,
        breach: dict[str, Any],
        *,
        state: Optional[dict[str, Any]] = None,
    ) -> Optional[bool]:
        """Whether a queued breach still holds when its notice would post.

        False when it healed: a wipe resolved the hole or a restored edit
        reads as its count again. None when an offender fetch is unavailable:
        the breach is neither proven healed nor proven broken.
        """
        if state is None:
            state = await self._get_state(channel)
        if state is None:
            return False
        if int(breach["missing_number"]) not in (state.get("ledger") or {}):
            return False
        if breach.get("kind") == "edit":
            fetched = await self._fetch_message(channel, breach["offender_message_id"])
            if fetched.unavailable:
                return None
            if fetched.gone or self._is_count_record(
                self._record_from_message(fetched.message), int(breach["missing_number"])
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
                and existing["kind"] == kind
            )
            if same_breach:
                fetched = await self._fetch_message(channel, existing["message_id"])
                if fetched.unavailable:
                    return  # cannot tell whether the notice still stands; retry later
                if fetched.found and await self._notice_is_most_recent(
                    channel, fetched.message
                ):
                    return  # same breach, already announced and at the bottom
            await self._resolve_notice(channel, state)
        if anchor_message_id is not None and anchor_author is None:
            anchor_author = await self._author_of(channel, anchor_message_id)
        view = WipeConfirmationView(self)
        if kind == "edit":
            text = edit_notice_text(
                channel, missing_number, known_good, offender_id, offender_message_id
            )
            allowed_mentions = (
                self._allowed_mentions_for((offender_id,)) if offender_id is not None else None
            )
        else:
            text = delete_notice_text(channel, missing_number, known_good)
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
                f"Count {format_count(missing)} is valid again, so the repair notice was "
                f"removed. Next count: {format_count(next_count)}.",
            )

    async def _try_heal_edit_notice(
        self, channel: discord.TextChannel, state: dict[str, Any], message_id: int
    ) -> Optional[bool]:
        """Resolve a pending edit notice if *message_id* now reads as its count again.

        Edits to messages back in the log land outside a catch-up window, so
        the noticed message is verified directly; a restore while the bot was
        offline still clears the notice. Returns None when the fetch is
        unavailable: neither restored nor still broken is proven. *state* is
        mutated; callers persist.
        """
        notice = state.get("notice")
        if notice is None or notice.get("offender_message_id") != message_id:
            return False
        fetched = await self._fetch_message(channel, message_id)
        if fetched.unavailable:
            return None
        if not fetched.found:
            return False
        if not self._is_count_record(
            self._record_from_message(fetched.message), int(notice["missing_number"])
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
            fetched = await self._fetch_message(channel, message_id)
            if fetched.found:  # unavailable: leave the message, clear the state
                with contextlib.suppress(discord.Forbidden, discord.HTTPException):
                    await fetched.message.delete()
            self._notice_views.pop(message_id, None)
        state["notice"] = None

    async def _notice_anchor_holds(
        self, channel: discord.TextChannel, notice: dict[str, Any]
    ) -> Optional[bool]:
        """True when the notice's "last intact count" still has its message.

        A notice that advertises a count whose message is gone is a dead end:
        ``_confirm_wipe`` refuses it, so the freeze can only be lifted by
        re-deriving the log into a notice with a proven anchor. An edit notice
        needs its anchor just as much -- its button offers the same wipe.
        None when the anchor fetch is unavailable: absence is not proven.
        """
        if int(notice.get("known_good") or 0) <= 0:
            return True  # the wipe's own floor: nothing to prove
        fetched = await self._fetch_message(channel, notice["known_good_message_id"])
        if fetched.unavailable:
            return None
        return fetched.found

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
        fetched = await self._fetch_message(channel, notice["message_id"])
        if fetched.unavailable:
            return False  # cannot tell whether the notice is gone; retry next pass
        message = fetched.message if fetched.found else None
        anchor_holds = await self._notice_anchor_holds(channel, notice)
        if anchor_holds is None:
            return False  # anchor unproven (transient): retry next pass
        if (
            message is not None
            and anchor_holds
            and await self._notice_is_most_recent(channel, message)
        ):
            return False
        breach = {
            "missing_number": notice["missing_number"],
            "known_good": notice["known_good"],
            "kind": notice["kind"],
            "offender_message_id": notice.get("offender_message_id"),
            "offender_id": notice.get("offender_id"),
            "anchor_message_id": notice["known_good_message_id"],
            "anchor_author": notice["known_good_author"],
        }
        if not anchor_holds:
            # the anchor went with it: re-post a notice the admin can confirm
            proved = await self._prove_breach_anchor(channel, breach)
            if proved is None:
                return False  # cannot prove a replacement anchor; retry next pass
            breach = proved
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
                channel = self._text_channel(channel_id)
                if channel is None:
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
            anchor_id = notice["known_good_message_id"]
            anchor_author = notice["known_good_author"]
            if known_good > 0:
                fetched = await self._fetch_message(channel, anchor_id)
                if fetched.unavailable:
                    await interaction.followup.send(
                        "The anchor count message could not be fetched right now, so nothing "
                        "was deleted and the repair is still pending. Try the button again.",
                        ephemeral=True,
                    )
                    return
                if fetched.gone:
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
            state["notice"] = None
            self._roll_back_state(
                state, known_good, last_author=anchor_author, last_message_id=anchor_id
            )
            await self._save_state(channel, state)
            self._notice_views.pop(interaction.message.id, None)
        await interaction.followup.send(
            f"Channel truncated at {format_count(known_good)} ({deleted} messages deleted). "
            f"Counting resumes at {format_count(known_good + 1)}.",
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

        Messages are recognised by the bot account's author id, so output from
        another cog sharing the same bot account in the counting channel is
        also swept once it is older than the TTL. Pinned messages and the
        pending repair notice (by id and by registered view) are never touched.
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
            if record.is_system or record.author_id != bot_id or record.pinned:
                continue
            if record.message_id == notice_id or record.message_id in self._notice_views:
                continue
            if record.created_at is not None and record.created_at <= cutoff:
                stale.append(record.message_id)
        if stale:
            # The live notice (if any) just got swept: drop its bookkeeping
            # so the record and the timer cannot resurrect it.
            standing = self._live_notice(channel)
            if standing is not None and standing.id in stale:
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
        fetched = await self._fetch_message(channel, message_id)
        if not fetched.found:
            return False  # gone or unreadable: nothing to delete
        return await self._delete_message(fetched.message)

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
        if await self._get_state(ctx.channel) is not None:
            await self._delete_message(ctx.message)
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
            allow_intro = await self._pending_allow_intro(channel)
            # From here the channel's events are queued for the validation
            # instead of being handled: there is no checkpoint yet, so the live
            # path could only drop them.
            self._pending_enables[channel.id] = pending
        try:
            reply = _ProgressReply(ctx)
            await reply.post(validating_text(channel))

            async def progress(messages: int) -> None:
                await reply.update(validating_progress_text(channel, messages))

            gap_marker = self._last_gap_ended_at
            scan = await self._scan_log(
                channel,
                progress=progress,
                exclude_message_id=getattr(getattr(ctx, "message", None), "id", None),
                allow_intro=allow_intro,
            )
            if not scan.ok:
                await reply.update(enable_refusal_text(channel, scan.reason, scan.violations))
                return
            if self._gateway_down_at is not None or self._last_gap_ended_at != gap_marker:
                # The websocket dropped while the log was read: events in that
                # window never reached the queue, so the derivation cannot be
                # trusted to hold the channel's whole log. Refuse and retry.
                await reply.update(disconnected_while_validating_text(channel))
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
                    await self._clear_pending_allow_intro(channel.guild, channel.id)
            if detached is not None:
                await reply.update(changed_while_validating_text(channel, detached))
                return
            text = f"Counting enabled in {channel.mention}. "
            text += f"Next count: {format_count(int(state['current']) + 1)}."
            await reply.update(text)
        finally:
            if self._pending_enables.get(channel.id) is pending:  # never another run's queue
                self._pending_enables.pop(channel.id, None)

    async def _stream_log(
        self,
        channel: discord.TextChannel,
        *,
        allow_same_before: int = 0,
        allow_intro: bool = False,
        progress: Optional[Callable[[int], Awaitable[None]]] = None,
        exclude_message_id: Optional[int] = None,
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
        so a covered log costs one read. *exclude_message_id* marks the invoking
        command message: read past and left out of the derivation, while its id
        still becomes the validator's tip so the enabled checkpoint covers it.
        """
        validator = LogValidator(
            allow_same_before=allow_same_before,
            allow_intro=allow_intro,
            exclude_message_id=exclude_message_id,
        )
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
        allow_intro: bool = False,
        progress: Optional[Callable[[int], Awaitable[None]]] = None,
        exclude_message_id: Optional[int] = None,
    ) -> EnableScan:
        """Validate the whole channel log for an enable, in bounded chunks.

        Accepted only for a log whose user messages replay as a clean sequence
        from 1 (an empty or bot-only channel enables fresh); anything else is
        refused (deleting nothing). The read is
        streamed in ``enable_chunk_pages``-page chunks, so a long channel is
        validated without materializing its log and the admin can be shown the
        wait (*progress* is called after every chunk that leaves more to read).
        A read that fails refuses the enable: a partial log proves nothing, and
        no later fold can repair a checkpoint derived from one.
        """
        validator, failed = await self._stream_log(
            channel,
            allow_intro=allow_intro,
            progress=progress,
            exclude_message_id=exclude_message_id,
        )
        if failed:
            return EnableScan(ok=False, reason=unreadable_reason(channel))
        if not validator.accepted:
            return EnableScan(
                ok=False,
                reason=broken_log_reason(channel),
                violations=validator.violations,
            )
        return EnableScan(
            ok=True,
            ledger=validator.ledger,
            tip=validator.tip,
            allow_intro=allow_intro,
        )

    def _enable_state(self, scan: EnableScan, tip: Optional[int] = None) -> dict[str, Any]:
        """The checkpoint an accepted scan enables (int-keyed, untrusted sync)."""
        if tip is None:
            tip = scan.tip
        ledger = scan.ledger
        state = self._state_from_ledger(self._new_state(), ledger, last_message_id=tip)
        state["allow_intro"] = bool(scan.allow_intro)
        # The scan read the whole log, so every section covering it is freshly
        # derived; the sweep need not re-read it within the freshness window.
        mark_sections_verified(
            state,
            ledger.current,
            section_size=self.tuning.audit_section_size,
            stamp=_now_iso(),
        )
        return state

    @count.command(name="removechannel", aliases=["disable"])
    @commands.admin_or_permissions(manage_messages=True)
    async def count_removechannel(self, ctx: commands.Context) -> None:
        """Disable counting in this channel; its state is deleted."""
        channel = ctx.channel
        enabled = False
        async with self._lock_for(channel.id):
            state = await self._get_state(channel)
            if state is None:
                text = "Counting is not enabled in this channel."
            else:
                enabled = True
                await self._resolve_notice(channel, state)
                channels = await self.config.guild(channel.guild).channels()
                channels.pop(str(channel.id), None)
                await self.config.guild(channel.guild).channels.set(channels)
                await self._clear_pending_allow_intro(channel.guild, channel.id)
                await self._drop_store(channel.id)
                self._live_notices.pop(channel.id, None)
                text = "Counting disabled in this channel."
        if enabled:
            # the invocation must not linger as a non-count in a channel that
            # is about to lose its state; the reply stays a plain reply because
            # the disabled channel no longer has a sweep to clean up a notice
            await self._delete_message(ctx.message)
        await ctx.send(text)

    @count.command(name="allowsame", aliases=["allow-same-author"])
    @commands.admin_or_permissions(manage_messages=True)
    async def count_allowsame(
        self,
        ctx: commands.Context,
        # not Optional[...]: a Union converter falls through to None on failure
        keyword: _AuthorLockKeyword = None,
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
        elif keyword is None and limit is not None:
            text = "Use `before <count>` or `off`, e.g. `[p]count allowsame before 5`."
        elif keyword == "off":
            error = await self._set_allow_same_before(ctx.channel, 0)
            text = error if error is not None else same_author_status_text(0)
        elif keyword == "before" and limit is not None:
            error = await self._set_allow_same_before(ctx.channel, limit)
            text = error if error is not None else same_author_status_text(limit)
        else:
            value = await self._allow_same_before(ctx.channel)
            if value is None:
                text = "Counting is not enabled in this channel."
            else:
                text = same_author_status_text(value)
        await self._reply_in_counting_channel(ctx, text)

    @count.command(name="allowintro", aliases=["allow-intro"])
    @commands.admin_or_permissions(manage_messages=True)
    async def count_allowintro(
        self,
        ctx: commands.Context,
        keyword: _IntroKeyword = None,
    ) -> None:
        """Allow non-count messages before count 1 (introductory messages).

        ``[p]count allowintro`` (or ``... on``) allows non-count messages posted
        before count 1 and ``... off`` disallows them; ``... status`` shows the
        setting. While allowed, non-count messages before count 1 are ignored
        instead of being treated as violations; count 1 must still be the first
        count, and every message after count 1 is enforced as usual. The
        setting can be changed on a disabled channel too, and applies when
        counting is enabled there.
        """
        if isinstance(keyword, bool):
            keyword = "on" if keyword else "off"
        elif keyword is not None:
            keyword = str(keyword).lower()
        if keyword is None:
            keyword = "on"
        if keyword in _IntroKeyword._ON:
            allow = True
        elif keyword in _IntroKeyword._OFF:
            allow = False
        elif keyword == "status":
            text = allow_intro_status_text(await self._allow_intro(ctx.channel))
            await self._reply_in_counting_channel(ctx, text)
            return
        else:
            text = "Use `on`, `off` or `status`, e.g. `[p]count allowintro on`."
            await self._reply_in_counting_channel(ctx, text)
            return
        error = await self._set_allow_intro(ctx.channel, allow)
        text = error if error is not None else allow_intro_status_text(allow)
        await self._reply_in_counting_channel(ctx, text)

    async def _pending_allow_intro(self, channel: discord.TextChannel) -> bool:
        """The intro setting saved for a not-yet-enabled channel (default off)."""
        values = await self.config.guild(channel.guild).intro_channels()
        return values.get(str(channel.id), False) is True

    async def _clear_pending_allow_intro(self, guild: Any, channel_id: int) -> None:
        """Drop a not-yet-enabled channel's saved intro setting, if any."""
        values = await self.config.guild(guild).intro_channels()
        if values.pop(str(channel_id), None) is not None:
            await self.config.guild(guild).intro_channels.set(values)

    async def _allow_intro(self, channel: discord.TextChannel) -> bool:
        """The channel's intro allowance: state when enabled, else its pending setting."""
        state = await self._get_state(channel)
        if state is None:
            return await self._pending_allow_intro(channel)
        return state.get("allow_intro", False) is True

    async def _set_allow_intro(
        self, channel: discord.TextChannel, allow: bool
    ) -> Optional[str]:
        """Persist the intro allowance; returns an error message or ``None``.

        Once count 1 has been accepted the intro window is over, so changing
        the setting is refused: disabling it would re-derive allowed historical
        intro messages as violations on the next scan.
        """
        async with self._lock_for(channel.id):
            state = await self._get_state(channel)
            if state is None:
                values = await self.config.guild(channel.guild).intro_channels()
                values[str(channel.id)] = bool(allow)
                await self.config.guild(channel.guild).intro_channels.set(values)
                return None
            current = int(state["current"])
            if current >= 1:
                return allow_intro_started_text(channel, current)
            state["allow_intro"] = bool(allow)
            await self._save_state(channel, state)
            return None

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
                    f"{channel.mention} is already at count {format_count(current)}. "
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
                text = "Counting is not enabled in this channel."
            else:
                lines = [
                    "Counting is enabled in this channel.",
                    f"Current count: {format_count(int(state['current']))}",
                    f"Next expected: {format_count(int(state['current']) + 1)}",
                    f"Counts recorded: {format_number(len(state.get('ledger') or {}))}",
                ]
                last_author = state.get("last_author")
                lines.append(
                    f"Last counted by: <@{last_author}>"
                    if last_author
                    else "Last counted by: nobody yet"
                )
                lines.append(same_author_status_text(int(state.get("allow_same_before", 0))))
                lines.append(allow_intro_status_text(state.get("allow_intro", False) is True))
                notice = state.get("notice")
                if notice:
                    missing = format_count(notice["missing_number"])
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
                        "Permission warning: bot lacks "
                        f"{', '.join(inline(m) for m in missing)} here."
                    )
                text = "\n".join(lines)
        await self._reply_in_counting_channel(ctx, text)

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
