"""Go-live findings, round five: the store-cache fast paths and a failed scan.

A fifth pass over the same healthy, integrity-intact channel (rounds one to four
are pinned in ``test_regressions.py`` and ``test_golive_findings{,2,3,4}.py``).
Each test encodes the *desired* behaviour and currently fails, so the red run is
the bug report:

1. The live path advances the checkpoint over a store-cache run whose tip it
   could not fetch. ``_live_ledger`` exists so a cache left ahead of the durable
   scalars (a cancelled/superseded fold -- the routine state ``refresh_cache``
   and ``_file_lags`` exist for) is folded in before the next count is judged.
   It recovers the tip's *author* from the tip message and leaves the author
   lock open when that message cannot be fetched, but it still sets
   ``current`` to the cache tip. ``_fetch_or_none`` collapses "the message is
   gone" (``NotFound``) with "the fetch failed" (``Forbidden``/``HTTPException``),
   so a cache tip whose message was deleted while the bot was down (no delete
   event, so no tip rollback) is silently skipped: the count above it is
   accepted and the deleted count the channel is waiting for is never reported
   missing *below* the tip -- the sweep later raises a truncation notice, the
   hardest repair, instead of the no-hole tip rollback the design promises.
   ``_fold_from_cache`` gets this right (it refuses a gone tip and lets the
   history fold re-derive); the live path does not.

2. A takeover scan that *fails* partway is read as a log longer than the enable
   cap. ``_takeover_state`` accepts any log whose read so far replays clean and
   defers the rest to ``_reconcile_tail``; the deferral is only safe when the
   scan was cut off by the enable cap (the tail is then reachable). A read
   that died mid-page (a 5xx, a reset connection, an exhausted rate limit)
   leaves a clean *prefix* and a ``truncated`` flag that means "the read may be
   incomplete", and the tail fold then gives up on its first read that yields
   nothing. The checkpoint is persisted below the true tip and the command
   reports success ("Next count: N"), so the users' real next count -- correct
   against the channel, a gap jump against the short checkpoint -- is deleted
   until the next audit pass folds the tail in.

The rate-limit budget that round four's ``span_top`` change trades for coverage
was measured at production tuning and is a cost property, not a bug, so it is
deliberately not pinned here: a 1671-count channel (and the legacy-bot shape
with two records per count) re-derives the whole log in ~18 history requests per
day, paced by ``history_page_sleep_seconds``.

The live path is driven directly (as the rest of this suite does) rather than
through the listener, so the assertions are about the state the handlers leave
behind, not about any lock.
"""

from unittest.mock import AsyncMock, MagicMock

import discord

from tests.helpers import (
    ctx_for,
    clean_log,
    cog_with,
    enable_over_log,
    fetch_none,
    lag_checkpoint,
    make_channel,
    make_message,
)

_MID_BASE = 1_000_000  # message id of count n is _MID_BASE + n


def _dying_history(messages, *, prefix):
    """A history read that returns *prefix* messages, then dies.

    The first read (the takeover scan) yields the channel's first *prefix*
    messages and raises; every later read raises before its first record, which
    is what a persistent transient outage (5xx, reset connection, exhausted
    rate limit) looks like from inside ``_read_history``.
    """

    def history(*, limit=None, after=None, oldest_first=None):
        after_id = after.id if after else None

        async def gen():
            if after_id is not None:
                raise discord.HTTPException(MagicMock(status=503), "the outage persists")
                yield  # pragma: no cover
            for message in messages[:prefix]:
                yield message
            raise discord.HTTPException(MagicMock(status=503), "the scan read dies")
            yield  # pragma: no cover

        return gen()

    return history


def _short_scan_channel(counts=10, *, prefix=6):
    """A channel whose real log is counts 1..*counts*, and a scan that dies."""
    log = clean_log(counts, base=_MID_BASE)
    channel, _guild = make_channel()
    messages = [make_message(channel, r.content, r.author_id, r.message_id) for r in log]
    channel.history = MagicMock(side_effect=_dying_history(messages, prefix=prefix))
    channel.fetch_message = AsyncMock(return_value=None)
    channel.delete_messages = AsyncMock()
    return channel, log


# --------------------------------------------------------------------------- #
# 1. a cache tip whose message is gone must not be advanced over
# --------------------------------------------------------------------------- #


async def test_gone_cache_tip_is_not_advanced_over_by_the_live_path(config_fr):
    """A store cache left ahead of the checkpoint is the routine state a
    cancelled/superseded fold leaves behind; ``_live_ledger`` folds it in so the
    live path judges a count against the cache tip rather than the stale scalar.
    That advance is only sound when the tip count's message can be fetched: a
    cache tip whose message is gone (deleted while the bot was down, so no
    delete event rolled it back) is no more provable than a deleted mid-sequence
    count. ``_fold_from_cache`` refuses exactly this; the live path advances
    anyway and accepts the count above it, silently skipping the missing count
    at the tip, which then surfaces only as a truncation notice."""
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        assert cog._store_mode()
        await enable_over_log(cog, channel, clean_log(20, base=_MID_BASE))
        assert (await cog._get_state(channel))["current"] == 20

        # a cancelled fold leaves the cache at 22 while the checkpoint says 20
        await lag_checkpoint(cog, channel, clean_log(20, base=_MID_BASE), 20, (21, 22))
        # count 22's message is deleted while the bot is offline: no event, and
        # the fetch cannot prove it
        fetch_none(channel)

        # the channel is waiting for 22 (or, once its absence is known, for 21)
        live = make_message(channel, "23", 100 + (23 % 2), _MID_BASE + 23)
        await cog._handle_message(live)

        state = await cog._get_state(channel)
        assert live.delete.await_count, (
            "the store cache was left ahead of the checkpoint (rows 21-22) by a "
            "cancelled fold, and count 22's message is gone (deleted while the bot "
            "was offline), yet the live path advanced over the cache run to a tip it "
            "could not fetch and accepted count 23: count 22 is silently skipped, and "
            "the breach will only surface later as a truncation notice instead of the "
            "no-hole tip rollback. The count the channel is really waiting for is 21"
        )
        assert int(state["current"]) != 23, (
            "the checkpoint recorded count 23 over a cache tip (22) whose message does "
            "not exist, so the ledger's 1..current is no longer provable from the log"
        )


# --------------------------------------------------------------------------- #
# 2. a failed takeover scan enables below the true tip
# --------------------------------------------------------------------------- #


async def test_failed_partial_scan_does_not_enable_below_the_tip(config_fr):
    """``count_setchannel`` accepts a log only when it replays as a clean
    sequence from 1, and is documented to delete nothing. A read that died
    partway through a 10-count channel leaves the first 6 counts as a clean
    prefix, so the enable is accepted at 6 while the channel is at 10: the tail
    fold cannot repair it (its read fails too and a fold that reads nothing
    gives up), and the command reports success at the wrong count."""
    channel, _guild = _short_scan_channel()  # real log 1..10, scan dies at 6
    async with cog_with(config_fr) as cog:
        ctx = await ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)

        state = await cog._get_state(channel)
        accepted_short = state is not None and int(state["current"]) != 10
        assert not accepted_short, (
            "the takeover scan's read failed partway (6 of 10 counts read, then a "
            f"503), and the enable still succeeded at count {state and state['current']} "
            f"on a channel that is really at 10 (reply: "
            f"{ctx.send.await_args.args[0]!r}). The tail fold cannot repair it -- its "
            "read fails too -- so the checkpoint is left below the true tip"
        )


async def test_short_checkpoint_after_a_failed_scan_does_not_delete_real_counts(config_fr):
    """Finding 2's consequence, and why it matters. With the checkpoint left at 6
    on a channel whose log holds 1..10, the users' real next count (11) is a gap
    jump against the short checkpoint and is deleted, even though it is correct
    against the channel. Only the next audit pass folds the tail in (the fold
    accepts 7..10 as the sequence continuation), so the damage is every count
    posted before it."""
    channel, _guild = _short_scan_channel()
    async with cog_with(config_fr) as cog:
        await cog.count_setchannel.callback(cog, await ctx_for(channel))
        state = await cog._get_state(channel)
        # the scan was cut short, so the enable either refused (no state) or
        # accepted below the true tip; either way it did not reach 10
        assert state is None or int(state["current"]) != 10, "harness: the scan completed"

        live = make_message(channel, "11", 100 + (11 % 2), _MID_BASE + 11)
        await cog._handle_message(live)

        assert not live.delete.await_count, (
            "the users' real next count 11 was deleted as a gap jump because a failed "
            f"takeover scan left the checkpoint at {state['current']} on a channel that "
            "holds counts 1..10"
        )
