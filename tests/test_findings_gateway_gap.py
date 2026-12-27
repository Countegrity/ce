"""Regression tests for counts deleted as gap jumps after a gateway gap.

The checkpoint is persisted, so while the websocket is down users keep
counting into the channel log without live events. On reconnect (or after a
restart before the audit drain runs) the next live message was judged against
the stale checkpoint and deleted as a GAP_JUMP even though the missing counts
were already in the log. The live path now folds the records between the
checkpoint and the live message before deciding, and a resumed gateway arms an
immediate tail fold for every counting channel; a debounced catch-up is no
longer pushed out by every new message.
"""

import asyncio

from countegrity.countegrity import Countegrity
from tests.helpers import (
    clean_log,
    cog_with,
    enable_channel,
    make_bot,
    make_channel,
    make_message,
    real_history_channel,
    seed,
    store_cog,
    wire_events,
)

_MID = 5_000_000


async def _seed_checkpoint(cog, channel, log, upto):
    await seed(
        cog,
        channel,
        current=upto,
        last_author=log[upto - 1].author_id,
        last_message_id=log[upto - 1].message_id,
        ledger={n: log[n - 1].message_id for n in range(1, upto + 1)},
    )


async def _wait_for_current(cog, channel, expected, *, attempts=200):
    for _ in range(attempts):
        state = await cog._get_state(channel)
        if state is not None and state["current"] == expected:
            return state
        await asyncio.sleep(0.01)
    return await cog._get_state(channel)


async def test_live_message_after_gateway_gap_is_not_deleted(config_fr, tmp_path):
    """Counts 21 and 22 were posted while the gateway was down; the next live
    message is 23. It must not be rejected as a gap jump after disconnect and
    resume, even before the tail fold has run."""
    log = clean_log(22, base=_MID)
    channel, guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await _seed_checkpoint(cog, channel, log, 20)
        real_history_channel(channel, log)
        wire_events(cog, channel)
        cog.bot.guilds = [guild]

        await cog.on_gateway_disconnect()
        await cog.on_gateway_resumed()

        live = make_message(channel, "23", 100 + (23 % 2), log[-1].message_id + 1)
        await cog.on_message_without_command(live)

        assert live.delete.await_count == 0, "the first count after resume was deleted"
        assert channel.send.await_count == 0, "a false gap-jump notice was posted"
        state = await cog._get_state(channel)
        assert state["current"] == 23
        assert state["ledger"]["21"] == log[20].message_id
        assert state["ledger"]["22"] == log[21].message_id
        assert state["ledger"]["23"] == live.id
        assert state["notice"] is None


async def test_resumed_gateway_folds_missed_tail_for_quiet_channel(config_fr, tmp_path):
    """Resuming arms a tail fold so a quiet channel catches up without waiting
    for the audit interval; the next live count is then accepted normally."""
    log = clean_log(22, base=_MID)
    channel, guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await _seed_checkpoint(cog, channel, log, 20)
        real_history_channel(channel, log)
        wire_events(cog, channel)
        cog.bot.guilds = [guild]

        await cog.on_gateway_disconnect()
        await cog.on_gateway_resumed()

        state = await _wait_for_current(cog, channel, 22)
        assert state["current"] == 22, "resuming did not fold the missed counts"
        assert state["ledger"]["21"] == log[20].message_id
        assert state["ledger"]["22"] == log[21].message_id

        live = make_message(channel, "23", 100 + (23 % 2), log[-1].message_id + 1)
        await cog.on_message_without_command(live)
        assert live.delete.await_count == 0
        state = await cog._get_state(channel)
        assert state["current"] == 23
        assert state["ledger"]["23"] == live.id


async def test_restart_before_audit_drain_accepts_next_live_count(config_fr, tmp_path):
    """A fresh process has the checkpoint at 20 while counts 21 and 22 sit in
    the log. Before the audit drain runs, the first live message (23) must fold
    the missed tail instead of deleting the user's valid count."""
    log = clean_log(22, base=_MID)
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await _seed_checkpoint(cog, channel, log, 20)

    restarted = Countegrity(make_bot(), config=config_fr, store_dir=tmp_path)
    try:
        real_history_channel(channel, log)
        wire_events(restarted, channel)
        live = make_message(channel, "23", 100 + (23 % 2), log[-1].message_id + 1)
        await restarted.on_message_without_command(live)

        assert live.delete.await_count == 0, "the first count after restart was deleted"
        assert channel.send.await_count == 0, "a false gap-jump notice was posted"
        state = await restarted._get_state(channel)
        assert state["current"] == 23
        assert state["ledger"]["23"] == live.id
        assert state["notice"] is None
    finally:
        await restarted.cog_unload()


async def test_genuine_gap_jump_is_still_deleted(config_fr, tmp_path):
    """The recovery only folds records that really exist before the live
    message: a true jump over a missing number is still enforced."""
    log = clean_log(20, base=_MID)
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await _seed_checkpoint(cog, channel, log, 20)
        real_history_channel(channel, log)
        wire_events(cog, channel)

        live = make_message(channel, "22", log[19].author_id, _MID + 100)
        await cog.on_message_without_command(live)

        assert live.delete.await_count == 1, "a true gap jump was not deleted"
        state = await cog._get_state(channel)
        assert state["current"] == 20


async def test_debounced_catch_up_is_not_starved_by_new_messages(config_fr):
    """A pending debounced catch-up is kept, not replaced, by later messages:
    steady traffic inside the debounce window must no longer postpone it
    forever."""
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        await cog._handle_message(make_message(channel, "1", 100, 1))
        first = cog._catch_ups.get(channel.id)
        assert first is not None and not first.done()

        await cog._handle_message(make_message(channel, "2", 101, 2))
        assert cog._catch_ups.get(channel.id) is first, (
            "a new message replaced the pending debounced catch-up, starving it "
            "for as long as the channel stays busy"
        )
        state = await cog._get_state(channel)
        assert state["current"] == 2
