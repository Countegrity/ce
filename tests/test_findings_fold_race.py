"""Go-live findings: the lock-free tail folds raced the live handler.

A catch-up or audit drain folds recent history while the gateway delivers the
same messages to ``_handle_message``. The fold's adopted ledger is the store
cache, so a count the fold ingested is already in ``store.entries`` when the
listener runs: the live path advances to that cache tip and then classifies the
same message as a DUPLICATE, deleting a valid count and posting a break notice.
Worse, the fold then persists the just-deleted message as a ledger row, whose
Discord delete echo finds a recorded count below the tip and freezes the
channel behind a repair notice.

The two shapes pinned here are the fold paused mid-save with the message
already in the cache (cancelled or in-flight fold) and the late gateway event
arriving after the fold saved the count.
"""

import asyncio

import pytest

from tests.helpers import (
    clean_log,
    enable_channel,
    fetch_map,
    lag_checkpoint,
    make_channel,
    make_message,
    real_history_channel,
    seed,
    store_cog,
)


async def _seed_log(cog, channel, log, upto):
    await seed(
        cog,
        channel,
        current=upto,
        last_author=log[upto - 1].author_id,
        last_message_id=log[upto - 1].message_id,
        ledger={n: log[n - 1].message_id for n in range(1, upto + 1)},
    )


async def test_live_message_already_in_cache_mid_fold_is_not_deleted(config_fr, tmp_path):
    """A fold that has ingested count 4 is paused at its save, with the row in
    the store cache and the durable checkpoint still at 3. The live handler for
    the same message must leave it alone instead of deleting it as a duplicate,
    and the fold must persist the valid row without a repair notice."""
    log = clean_log(4, base=1_000)
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await _seed_log(cog, channel, log, 3)
        real_history_channel(channel, log)

        live = make_message(channel, "4", log[3].author_id, log[3].message_id)
        fetch_map(channel, {live.id: live})

        entered = asyncio.Event()
        release = asyncio.Event()
        real_save = cog._save_state_if_unchanged

        async def paused_save(channel_, snapshot_, new_state_):
            entered.set()
            await release.wait()
            return await real_save(channel_, snapshot_, new_state_)

        cog._save_state_if_unchanged = paused_save
        snapshot = await cog._get_state_fast(channel)
        fold_task = asyncio.create_task(cog._fold_tail(channel, snapshot, page_cap=5))
        try:
            await entered.wait()
            # the fold's ingest already put the count in the shared cache
            assert cog._store_for(channel).entries.get(4) == live.id

            await cog._handle_message(live)

            assert live.delete.await_count == 0, "the valid count was deleted"
            assert channel.send.await_count == 0, "a false break notice was posted"
        finally:
            release.set()
            await fold_task

        state = await cog._get_state(channel)
        assert state["current"] == 4
        assert state["last_message_id"] == live.id
        assert state["ledger"] == {str(n): log[n - 1].message_id for n in range(1, 5)}
        assert state["notice"] is None
        assert channel.id not in cog._repair_args


@pytest.mark.parametrize("fold", ["catch_up", "audit_drain"])
async def test_late_gateway_event_after_fold_saved_is_not_deleted(config_fr, tmp_path, fold):
    """The fold saved count 4 before the gateway delivered its message event.
    The late handler must see the recorded row and no-op instead of deleting
    the valid count as a duplicate."""
    log = clean_log(4, base=1_000)
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await _seed_log(cog, channel, log, 3)
        real_history_channel(channel, log)

        if fold == "catch_up":
            await cog._catch_up(channel)
        else:
            await cog._drain_tail(channel, page_cap=5)
        state = await cog._get_state(channel)
        assert state["current"] == 4, "harness: the fold did not save the count"

        live = make_message(channel, "4", log[3].author_id, log[3].message_id)
        fetch_map(channel, {live.id: live})
        await cog._handle_message(live)

        assert live.delete.await_count == 0, "the late valid count was deleted"
        assert channel.send.await_count == 0, "a false break notice was posted"
        state = await cog._get_state(channel)
        assert state["current"] == 4
        assert state["ledger"]["4"] == live.id
        assert state["notice"] is None


async def test_late_event_after_cancelled_fold_cache_ahead_is_not_deleted(config_fr, tmp_path):
    """A superseded catch-up cancelled at its save leaves the count only in the
    store cache, ahead of the durable scalars. The live event for that message
    finds the cache tip, proves it, and must no-op instead of classifying the
    very message it just proved as a duplicate."""
    log = clean_log(3, base=1_000)
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await _seed_log(cog, channel, log, 3)
        log = await lag_checkpoint(cog, channel, log, 3, [4])

        live = make_message(channel, "4", log[3].author_id, log[3].message_id)
        fetch_map(channel, {live.id: live})
        await cog._handle_message(live)

        assert live.delete.await_count == 0, "the valid count was deleted"
        assert channel.send.await_count == 0, "a false break notice was posted"

        # the next fold absorbs the cache row into the durable checkpoint
        await cog._catch_up(channel)
        state = await cog._get_state(channel)
        assert state["current"] == 4
        assert state["ledger"]["4"] == live.id
        assert state["notice"] is None
