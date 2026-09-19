"""Regression tests from the go-live audit of a valid 1671-count channel.

Each test encodes the *desired* behaviour and currently fails, so the red run
is the bug report. The numbers match the audit findings.

1. A pending repair notice whose message is gone freezes the channel forever
   with nothing visible explaining why (``_handle_message`` deletes every
   message while ``state["notice"]`` is set; nothing re-posts or clears it,
   because the delete handler ignores the notice's own deletion and the sweep
   returns early while a notice is pending).
2. A live count is judged against the durable ``current`` while the shared
   store cache may already hold rows a concurrent fold ingested but has not
   saved yet (``_ledger_from_state`` adopts ``store.entries`` by reference),
   so the legitimate next count is deleted as a gap jump. Two ways in:
   the live message landing inside the fold's own post-ingest window (2a),
   and a fold cancelled before its save leaving the divergence persistent
   (2b -- ``_schedule_catch_up`` cancels the in-flight catch-up on every new
   message, so this is routine).
3. Enabling validated only the first ``enable_page_cap`` pages and folded the
   unvalidated tail read-only, so a rule-breaking message above the cap was
   enabled over silently (``_takeover_state`` discarded its truncation flag and
   ``count_setchannel`` folded the tail with ``_fold_tail``). Enabling now
   validates the whole log and refuses in that case, deleting nothing.
4. A runtime loss of the Message Content intent (only checked at enable) turns
   every count into empty content, so the live handler deletes the channel.
5. The deletion of a pending repair notice's own message reaches
   ``on_raw_message_delete`` as an ordinary delete event whose id matches no
   ledger row, so it is passed over: the only thing that re-posts the notice
   is the next audit pass, leaving up to a full pass of silent freeze.

The audit's remaining notes -- the harsh freeze/truncation policy and the
per-event whole-ledger work at very large counts -- are a design choice and a
performance property, not bugs, so they are deliberately not pinned here.

The live path is driven directly (``_handle_message``, as most of this suite
does) rather than through the listener, so the assertions are about the
cache/checkpoint consistency the handlers rely on, not about any lock.
"""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest

from countegrity.countegrity import Tuning
from tests.test_countegrity import (
    _ctx_for,
    _real_history_channel,
    cog_with,
    enable_channel,
    fetch_map,
    fetch_none,
    make_bot,
    make_channel,
    make_delete_notice,
    make_edit_payload,
    make_message,
    rec,
    seed_upto,
    standup_notice,
)


@pytest.fixture
async def cc(config_fr):
    """A store-mode cog with counting enabled in a fresh channel (as in the
    rest of the suite; the auto-detected Red data dir makes it store mode)."""
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        assert cog._store_mode()
        await enable_channel(cog, channel)
        yield cog, channel


def _clean_log(upto, *, base=1_000_000):
    """A clean alternating log of counts 1..*upto* (message id == base + n)."""
    return [rec(base + n, str(n), 100 + (n % 2)) for n in range(1, upto + 1)]


async def _enable(cog, channel, log):
    """Enable *channel* over *log*, exactly as ``[p]count setchannel`` does."""
    _real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(return_value=None)
    await cog.count_setchannel.callback(cog, await _ctx_for(channel))


# --------------------------------------------------------------------------- #
# 1. a pending repair notice whose message is gone
# --------------------------------------------------------------------------- #


async def test_lost_pending_repair_notice_does_not_freeze_silently(cc):
    """A pending repair notice is the channel's anchor and its only explanation
    for the freeze. If that message is deleted (mod, purge, automod), the sweep
    must re-post it: the freeze itself is the deliberate policy, but it must
    never be silent (no notice to explain it, no repair button to lift it)."""
    cog, channel = cc
    notice = standup_notice(channel)  # the re-posted notice resolves to this
    await seed_upto(cog, channel, 5, last_message_id=5)
    state = await cog._get_state(channel)
    state["notice"] = make_delete_notice(900, 3, known_good=2, known_good_message_id=2)
    await cog._save_state(channel, state)

    # the notice message itself no longer exists; its anchor count does, so
    # the re-posted notice keeps the same breach (and needs no re-derivation)
    fetch_map(channel, {2: make_message(channel, "2", 101, 2)})

    valid = make_message(channel, "6", 100, 6)
    await cog._handle_message(valid)
    for _ in range(3):  # the sweep bails out early while a notice is set
        await cog._audit_channel(channel)

    assert channel.send.await_count, (
        "the pending repair notice's message is gone, yet the sweep posted "
        "nothing: the freeze is silent (no notice explains it and its repair "
        "button is unreachable) and every later message is eaten"
    )
    state = await cog._get_state(channel)
    assert state["notice"]["message_id"] == notice.id  # anchored on the live notice
    assert state["notice"]["missing_number"] == 3
    assert state["notice"]["known_good"] == 2
    # the freeze holds (deliberate policy): the new count is still held back,
    # it is just no longer unexplained
    valid.delete.assert_awaited_once()


# --------------------------------------------------------------------------- #
# 2. folds that mutate the shared store cache before they save
# --------------------------------------------------------------------------- #


async def test_live_count_arriving_inside_a_fold_is_not_a_gap_jump(config_fr):
    """A live count landing between the fold's ingest loop and its save must not
    be judged against the stale durable ``current``: whole-log folds and the
    live path share no lock, and the fold's cache is already ahead of the
    checkpoint, so the legitimate next count looks like a jump."""
    log = _clean_log(20)
    channel, _guild = make_channel()
    _real_history_channel(channel, log)
    async with cog_with(config_fr) as cog:
        assert cog._store_mode()
        await _enable(cog, channel, log)
        assert (await cog._get_state(channel))["current"] == 20

        # counts posted while the bot was down (21-23): in the log, not yet in
        # the checkpoint
        log += [rec(1_000_000 + n, str(n), 100 + (n % 2)) for n in (21, 22, 23)]
        _real_history_channel(channel, log)
        # ... and really in the channel, so the cache's tip proves itself to
        # the live path by resolving its message
        fetch_map(
            channel,
            {
                r.message_id: make_message(channel, r.content, r.author_id, r.message_id)
                for r in log
            },
        )
        snapshot = await cog._get_state_fast(channel)
        assert snapshot["current"] == 20

        live = make_message(channel, "24", 100 + (24 % 2), 1_000_000 + 24)
        real_save = cog._save_state_if_unchanged
        interposed = []

        async def save_with_live_count(channel_, snapshot_, new_state_):
            # the fold's own first yield after ingesting is this save (the merge
            # guard's Config read); a live count lands here exactly as it can in
            # production
            if not interposed:
                interposed.append(True)
                await cog._handle_message(live)
            return await real_save(channel_, snapshot_, new_state_)

        cog._save_state_if_unchanged = save_with_live_count
        await cog._fold_tail(channel, snapshot, page_cap=5)

        assert interposed, "harness: the fold never reached its save"
        assert not live.delete.await_count, (
            "the fold had already ingested counts 21-23 into the store cache "
            "while the durable checkpoint still said 20, so the valid count 24 "
            "was deleted as a gap jump (bot posted: "
            f"{channel.send.await_args.args[0]!r})"
        )
        assert (await cog._get_state(channel))["current"] == 24


async def test_cancelled_fold_does_not_delete_the_next_count(config_fr):
    """A fold cancelled (or failed) between ingest and save leaves the store
    cache ahead of the durable checkpoint. The cache is the live path's entry
    source, so every count above the checkpoint is then rejected -- while the
    count the channel is actually waiting for is the cache tip plus one."""
    log = _clean_log(20)
    channel, _guild = make_channel()
    _real_history_channel(channel, log)
    async with cog_with(config_fr) as cog:
        assert cog._store_mode()
        await _enable(cog, channel, log)

        log += [rec(1_000_000 + n, str(n), 100 + (n % 2)) for n in (21, 22)]
        _real_history_channel(channel, log)
        # the counts 21-22 really are in the channel: their messages resolve,
        # so the live path can prove the cache's tip (and recover its author)
        fetch_map(
            channel,
            {
                r.message_id: make_message(channel, r.content, r.author_id, r.message_id)
                for r in log
            },
        )
        snapshot = await cog._get_state_fast(channel)

        real_save = cog._save_state_if_unchanged
        cancelled = []

        async def cancelling_save(channel_, snapshot_, new_state_):
            if not cancelled:
                cancelled.append(True)
                # a real await point: the cancel lands here, so the fold's
                # ingested rows sit in the cache but never reach Config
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

        # the channel's visible tip is 22, so the next count a user posts is 23
        live = make_message(channel, "23", 100 + (23 % 2), 1_000_000 + 23)
        await cog._handle_message(live)

        assert not live.delete.await_count, (
            "the fold was cancelled before it saved, leaving the store cache "
            "(21-22) ahead of the checkpoint (20); the valid next count 23 was "
            "judged against the stale checkpoint and deleted as a gap jump"
        )
        assert (await cog._get_state(channel))["current"] == 23


# --------------------------------------------------------------------------- #
# 3. enabling validates the whole log
# --------------------------------------------------------------------------- #


async def test_enable_over_a_long_log_does_not_delete_tail_messages(config_fr):
    """Enabling validates the *whole* log and is documented to refuse a log
    that is not a clean sequence from 1, deleting nothing. The old enable
    validated at most ``enable_page_cap`` pages and folded the rest read-only,
    so a rule-breaking message above the cap was enabled over silently (the
    tail's violations were left to the sweep's deletion gate)."""
    log = _clean_log(100)
    # beyond the old one-page scan cap: a duplicate and chatter (the tail the
    # old enable never validated) plus a later count
    log.append(rec(1_000_101, "50", 100))
    log.append(rec(1_000_102, "hello", 101))
    log.append(rec(1_000_103, "101", 101))
    channel, _guild = make_channel()

    tuning = Tuning(enable_page_cap=1, enable_chunk_pages=1)
    async with cog_with(config_fr, tuning=tuning) as cog:
        await _enable(cog, channel, log)

        state = await cog._get_state(channel)
        assert state is None, (
            "the log duplicates count 50 and holds chatter past the old scan "
            "cap, so it is not a clean count sequence from 1; the enable "
            f"accepted it at count {state and state['current']} anyway"
        )
        assert channel.delete_messages.await_count == 0, (
            "enabling on a log it must refuse bulk-deleted the log's "
            "rule-breaking messages, but enabling is documented to delete nothing"
        )


# --------------------------------------------------------------------------- #
# 4. the Message Content intent is only checked at enable
# --------------------------------------------------------------------------- #


async def test_lost_message_content_intent_does_not_delete_counts(config_fr):
    """Without the privileged intent every message arrives empty, so enforcing
    on it deletes the whole channel. The intent is checked once at enable, so
    losing it later (portal toggle, restore) turns the cog into a shredder."""
    channel, _guild = make_channel()
    bot = make_bot()
    async with cog_with(config_fr, bot=bot) as cog:
        await enable_channel(cog, channel)
        await cog._handle_message(make_message(channel, "1", 100, 1))  # intent on

        bot.intents.message_content = False
        blind = make_message(channel, "", 101, 2)  # what Discord delivers now
        await cog._handle_message(blind)

        assert not blind.delete.await_count, (
            "the Message Content intent was lost at runtime, so content arrives "
            "empty; the cog deleted the count instead of standing down"
        )


# --------------------------------------------------------------------------- #
# 5. the notice's own message deleted while its notice is pending
# --------------------------------------------------------------------------- #


async def test_deleting_the_pending_notice_reposts_it(cc):
    """The notice message is the freeze's only visible anchor and the admin's
    repair button, so losing it must be repaired on the spot.

    Its deletion arrives as an ordinary delete event whose id matches no
    ledger row, so ``on_raw_message_delete`` passes over it and the only
    thing that ever re-posts the notice is the audit pass -- up to a full
    ``audit_pass_interval_seconds`` (ten minutes) of silent freeze in which
    every count posted is deleted with nothing explaining why.
    """
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    notice = standup_notice(channel)
    await seed_upto(cog, channel, 5, last_message_id=5)
    state = await cog._get_state(channel)
    state["notice"] = make_delete_notice(900, 3, known_good=2, known_good_message_id=2)
    await cog._save_state(channel, state)
    # the notice (900) is gone; the anchor it names is still there
    fetch_map(channel, {notice.id: notice, 2: make_message(channel, "2", 100, 2)})

    await cog.on_raw_message_delete(make_edit_payload(channel.id, 900))
    # a queued re-post would come from a debounced task; a direct one has
    # already happened by now
    queued = cog._repair_notices.get(channel.id)
    if queued is not None:
        await queued

    assert channel.send.await_count, (
        "the pending repair notice's own message was deleted and the delete "
        "handler passed over it (900 matches no ledger row), so nothing "
        "re-posts the notice until the next audit pass: the freeze stays "
        "silent for up to a full pass, eating every count in the meantime"
    )
    state = await cog._get_state(channel)
    assert state["notice"]["message_id"] == notice.id  # anchored on the live notice
    assert state["notice"]["missing_number"] == 3  # the same breach, still repairable
