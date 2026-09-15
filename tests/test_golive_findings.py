"""Open findings from the go-live audit of the valid 1671-count channel.

A second pass over the same channel (the first batch is pinned in
``tests/test_regressions.py``). Each test encodes the *desired* behaviour and
currently fails, so the red run is the bug report:

1. A failed history read during ``[p]count setchannel`` enables a non-empty
   channel as if it were empty: ``_takeover_state`` discards the read's
   ``truncated`` flag, so a channel whose log could not be read is recorded at
   ``current=0`` with no ``last_message_id``. Nothing recovers that state
   (every fold returns early without a checkpoint, the sweep returns early
   below count 1, ``_checkpoint_unproven`` is false for ``current=0``), so
   every real count is deleted as a gap jump, permanently.
2. The durable ``current`` can lag the store cache (a catch-up/fold cancelled
   or failed between its ingest loop and its save -- the state ``_live_ledger``
   exists for, and which ``test_regressions`` 2a/2b already pin as routine).
   The live *message* path resolves that lag; three other call sites still
   judge against the stale scalar:
   2a the tip-delete handler and 2b the tip-edit handler freeze the channel
   with a repair notice instead of the no-hole tip rollback, and 2c the audit
   reads ``len(entries) != current`` as a *lost ledger* and re-derives the
   whole channel log from its own cache-ahead rows.
3. The sweep's "the read stopped early" break is treated as proof of a breach:
   an off-sequence number above a deep section's span stops the read, and a
   recorded count below it that was never read is reported as an edited (or
   deleted) count -- a gap the admin's truncation button would then turn into
   real data loss, on the word of a read that proves nothing.

The scale notes from the same audit (the wipe's unpaced tail deletion, the
unbounded takeover materialization) are cost/latency properties rather than
wrong behaviour, so they are deliberately not pinned here.

The live path is driven directly (as the rest of this suite does) rather than
through the listener, so the assertions are about the state the handlers leave
behind, not about any lock.
"""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from countegrity.countegrity import Tuning
from tests.test_countegrity import (
    _ctx_for,
    _real_history_channel,
    cog_with,
    fetch_map,
    make_channel,
    make_message,
    rec,
    seed_upto,
    standup_notice,
)

_MID_BASE = 1_000_000  # message id of count n is _MID_BASE + n


def _clean_log(upto, *, base=_MID_BASE):
    """A clean alternating log of counts 1..*upto* (message id == base + n)."""
    return [rec(base + n, str(n), 100 + (n % 2)) for n in range(1, upto + 1)]


async def _enable(cog, channel, log):
    """Enable *channel* over *log*, exactly as ``[p]count setchannel`` does."""
    _real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(return_value=None)
    await cog.count_setchannel.callback(cog, await _ctx_for(channel))


async def _lag_checkpoint(cog, channel, log, upto, extra):
    """Leave the store cache *extra* counts ahead of the durable scalars.

    The state a catch-up or fold leaves behind when it is cancelled or fails
    between its ingest loop and its save: the cache holds the counts, the
    checkpoint does not. Returns the extended log.
    """
    log = log + [rec(_MID_BASE + n, str(n), 100 + (n % 2)) for n in extra]
    _real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(return_value=None)  # force the history fold
    snapshot = await cog._get_state_fast(channel)
    real_save = cog._save_state_if_unchanged
    cancelled = []

    async def cancelling_save(channel_, snapshot_, new_state_):
        if not cancelled:
            cancelled.append(True)
            # a real await point: the cancel lands here, so the fold's ingested
            # rows sit in the cache but never reach Config
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        return await real_save(channel_, snapshot_, new_state_)

    cog._save_state_if_unchanged = cancelling_save
    try:
        await cog._fold_tail(channel, snapshot, page_cap=5)
    except asyncio.CancelledError:
        pass  # the fold cancelled itself, as a superseded catch-up does
    finally:
        cog._save_state_if_unchanged = real_save
    assert cancelled, "harness: the fold never reached its save"
    # the rows moved, the durable scalars did not (the store's derived fields
    # lag them until a refresh, which is the state under test)
    entries = cog._store_for(channel).entries
    assert extra[-1] in entries, "harness: no rows past the checkpoint"
    assert (await cog._get_state(channel))["current"] == upto, "harness: no lag"
    return log


def _event_payload(channel_id, message_id):
    """A raw gateway payload: the delete and edit events both read only these
    two fields."""
    payload = MagicMock()
    payload.channel_id = channel_id
    payload.message_id = message_id
    return payload


def _wire_events(cog, channel):
    """Let the raw event handlers resolve *channel* from the bot."""
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)


@pytest.fixture
async def cc(config_fr):
    """A store-mode cog with counting enabled in a fresh channel (as in the
    rest of the suite; the auto-detected Red data dir makes it store mode)."""
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        assert cog._store_mode()
        yield cog, channel


# --------------------------------------------------------------------------- #
# 1. a failed takeover scan enables a non-empty channel as empty
# --------------------------------------------------------------------------- #


async def test_enable_aborts_when_the_scan_read_fails(config_fr):
    """``count_setchannel`` validates the log before enabling, and an
    unreadable log proves nothing. A transient Discord error (5xx, a
    reset connection, an exhausted rate limit) on the first history page
    leaves ``_read_history`` with no records, and the enable must not read
    that as "the channel is empty": the resulting checkpoint (current=0, no
    last_message_id) is unrecoverable, because every fold returns early
    without a checkpoint, the sweep returns early below count 1, and
    ``_checkpoint_unproven`` is false at current=0."""
    log = _clean_log(1671)  # the channel really holds 1671 counts
    channel, _guild = make_channel()
    _real_history_channel(channel, log)

    async def failing_history(*, limit, after, oldest_first):
        raise discord.HTTPException(MagicMock(status=502), "transient")
        yield  # pragma: no cover

    channel.history = MagicMock(side_effect=failing_history)
    channel.fetch_message = AsyncMock(return_value=None)
    async with cog_with(config_fr) as cog:
        ctx = await _ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)

        state = await cog._get_state(channel)
        fresh = state is not None and int(state["current"]) == 0
        assert not fresh, (
            "the takeover scan's history read failed, and the enable recorded an "
            f"empty checkpoint on a 1671-count channel (reply: "
            f"{ctx.send.await_args.args[0]!r}). Nothing recovers it: the folds "
            "return early without a last_message_id, the sweep returns early "
            "below count 1, and _checkpoint_unproven is false at current=0, so "
            "every real count is deleted as a gap jump until an admin disables "
            "and re-enables the channel"
        )
        if state is not None:
            assert int(state["current"]) == 1671


# --------------------------------------------------------------------------- #
# 2. the durable current lags the store cache
# --------------------------------------------------------------------------- #


async def test_tip_delete_while_the_checkpoint_lags_does_not_freeze(cc):
    """A deleted tip count leaves no hole: nothing above it depends on it, so
    the checkpoint rolls back and the count can be written again. The handler
    decides that by comparing the deleted count with ``state["current"]`` --
    which lags the store cache after a cancelled/failed fold, so the *visible
    tip* looks like a mid-sequence count and the channel freezes behind a
    repair notice instead (``_handle_message`` deletes every message while a
    notice is pending)."""
    cog, channel = cc
    log = _clean_log(20)
    await _enable(cog, channel, log)
    await _lag_checkpoint(cog, channel, log, 20, (21, 22, 23))
    _wire_events(cog, channel)
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    cog._notice_is_most_recent = AsyncMock(return_value=True)
    standup_notice(channel)  # a re-posted notice resolves to a real message
    # the anchor below the deleted tip is still there
    fetch_map(channel, {_MID_BASE + 22: make_message(channel, "22", 100, _MID_BASE + 22)})

    # the author deletes the channel's visible tip (count 23)
    await cog.on_raw_message_delete(_event_payload(channel.id, _MID_BASE + 23))
    queued = cog._repair_notices.get(channel.id)
    if queued is not None:
        await queued  # a queued re-post is debounced; run it out

    state = await cog._get_state(channel)
    assert state["notice"] is None, (
        "the visible tip (count 23) was deleted while the durable current lagged "
        f"at 20, and the channel froze behind a repair notice for count "
        f"{state['notice']['missing_number']}. A tip deletion leaves no hole "
        "(the ledger below it is still provable), so this must be the silent "
        "rollback, not a freeze that eats every count until an admin trips the "
        "truncation button"
    )
    assert int(state["current"]) == 22
    assert channel.id not in cog._repair_args


async def test_tip_edit_while_the_checkpoint_lags_does_not_freeze(cc):
    """A tip that no longer reads as its count is auto-enforced: the message
    is deleted and the count rolls back, with the same transient notice as any
    other automatic enforcement. The edit handler picks that branch with the
    same stale comparison as the delete handler, so a lagging checkpoint turns
    it into a freeze instead."""
    cog, channel = cc
    log = _clean_log(20)
    await _enable(cog, channel, log)
    await _lag_checkpoint(cog, channel, log, 20, (21, 22, 23))
    _wire_events(cog, channel)
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    cog._notice_is_most_recent = AsyncMock(return_value=True)
    standup_notice(channel)  # a re-posted notice resolves to a real message
    broken = make_message(channel, "23 lol", 100 + (23 % 2), _MID_BASE + 23)
    anchor = make_message(channel, "22", 100, _MID_BASE + 22)
    fetch_map(channel, {_MID_BASE + 23: broken, _MID_BASE + 22: anchor})

    await cog.on_raw_message_edit(_event_payload(channel.id, _MID_BASE + 23))
    queued = cog._repair_notices.get(channel.id)
    if queued is not None:
        await queued

    state = await cog._get_state(channel)
    assert state["notice"] is None, (
        "the visible tip (count 23) stopped reading as its count while the "
        f"durable current lagged at 20, and the channel froze behind a repair "
        f"notice for count {state['notice']['missing_number']} instead of "
        "auto-enforcing it. The notice is worse than useless here: it claims the "
        "tip's message no longer reads as its count (it does not exist as a "
        "count any more), and healing it sends users to a stale 'next count' "
        "that the live path then deletes as a duplicate"
    )
    assert broken.delete.await_count == 1, "the broken tip was not auto-enforced away"
    assert int(state["current"]) == 22


async def test_audit_does_not_reread_the_log_for_a_lagging_checkpoint(cc):
    """``_checkpoint_unproven`` reads ``len(entries) != current`` as "the
    ledger rows are gone", but an adopted ledger writes its accepts straight
    into the store cache, which then sits ahead of the durable scalars until a
    save syncs them -- a lag ``_live_ledger`` and ``refresh_cache`` treat as
    routine. The check runs before the drain that would heal the lag, so the
    sweep answers a two-count lag by re-reading the whole channel log from the
    beginning (up to ``enable_page_cap`` history requests, and rolling the
    checkpoint back on a channel longer than that cap)."""
    cog, channel = cc
    log = _clean_log(100)
    await _enable(cog, channel, log)
    await _lag_checkpoint(cog, channel, log, 100, (101, 102))

    # record where every history read of the sweep starts
    reads = []
    real_history = channel.history

    def spying_history(*, limit, after, oldest_first):
        reads.append(None if after is None else after.id)
        return real_history(limit=limit, after=after, oldest_first=oldest_first)

    channel.history = MagicMock(side_effect=spying_history)
    await cog._audit_channel(channel)

    assert reads, "harness: the sweep read no history at all"
    assert None not in reads, (
        "the sweep re-read the channel log from the beginning because the store "
        "cache held 2 counts a failed fold never saved: a cache-ahead checkpoint "
        "is a normal state, not a lost ledger. That read is the whole channel "
        "(up to enable_page_cap history requests) where a single drain from the "
        "checkpoint would have healed the lag, and on a log longer than the cap "
        "it adopts a checkpoint at the cap and rolls the channel back"
    )


# --------------------------------------------------------------------------- #
# 3. the early break counts as proof of a breach
# --------------------------------------------------------------------------- #


async def test_off_span_number_early_in_the_log_is_not_a_breach(config_fr):
    """A deep section's read deliberately stops at the first user count above
    the span, so a deleted top count cannot park the walk. That break is only
    safe when the stop proves the span was covered: an *off-sequence* number
    above the span sitting inside the span's range (a stray message the bot
    could not delete) stops the read before the span's own counts, and the
    recorded counts it never read are then reported as edited -- a breach the
    admin's truncation button would confirm, deleting every count after the
    stray message."""
    tuning = Tuning(audit_section_size=2, audit_read_pages=1, audit_drain_pages=0)
    channel, _guild = make_channel()
    # counts 1..5, plus a stray "9999" (id 90) the bot could not delete, sitting
    # between counts 2 and 3 -- inside the [3..4] span of the sweep's deep section
    log = [
        rec(1, "1", 100),
        rec(2, "2", 101),
        rec(90, "9999", 102),
        rec(3, "3", 100),
        rec(4, "4", 101),
        rec(5, "5", 100),
    ]
    _real_history_channel(channel, log)
    fetch_map(
        channel,
        {
            1: make_message(channel, "1", 100, 1),
            2: make_message(channel, "2", 101, 2),
            3: make_message(channel, "3", 100, 3),
            4: make_message(channel, "4", 101, 4),
            5: make_message(channel, "5", 100, 5),
            90: make_message(channel, "9999", 102, 90),
        },
    )
    async with cog_with(config_fr, tuning=tuning) as cog:
        await seed_upto(cog, channel, 5, last_message_id=5)
        cog._notice_is_most_recent = AsyncMock(return_value=True)
        standup_notice(channel)
        for _ in range(4):  # walk the sections down to [3..4]
            await cog._audit_channel(channel)

        state = await cog._get_state(channel)
        notice = state["notice"]
        assert notice is None, (
            f"the sweep raised a {notice['kind']}-kind repair notice for count "
            f"{notice['missing_number']} although its message is intact: the read stopped "
            "at the stray '9999' (id 90) that sits *inside* the section's span, "
            "so the counts after it were never read and the span comparison took "
            "the absence as proof. Confirming that notice would delete every "
            "count after the stray message"
        )
        assert int(state["current"]) == 5
