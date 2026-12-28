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
import contextlib
from unittest.mock import AsyncMock, MagicMock

from countegrity.countegrity import Countegrity, Tuning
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
        assert state["ledger"][21] == log[20].message_id
        assert state["ledger"][22] == log[21].message_id
        assert state["ledger"][23] == live.id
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
        assert state["ledger"][21] == log[20].message_id
        assert state["ledger"][22] == log[21].message_id

        live = make_message(channel, "23", 100 + (23 % 2), log[-1].message_id + 1)
        await cog.on_message_without_command(live)
        assert live.delete.await_count == 0
        state = await cog._get_state(channel)
        assert state["current"] == 23
        assert state["ledger"][23] == live.id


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
        assert state["ledger"][23] == live.id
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


async def _ready_cog(config, tmp_path, channel, guild, *, tuning=None):
    """A cog whose bot is already ready and resolves *channel*."""
    bot = make_bot()
    bot.guilds = [guild]
    bot.get_channel = MagicMock(return_value=channel)
    bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    bot.wait_until_ready = AsyncMock(return_value=None)  # ready before cog load
    return Countegrity(bot, config=config, store_dir=tmp_path, tuning=tuning)


async def _start_audit_loop(cog):
    """Run the loop's startup work, parking it before the first audit pass.

    Returns the event that releases the parked pass for teardown.
    """
    released = asyncio.Event()
    reached_pass = asyncio.Event()

    async def parked_pass():
        reached_pass.set()
        await released.wait()

    cog._run_audit_pass = parked_pass
    await cog.cog_load()
    await reached_pass.wait()
    return released


async def _stop_ready_cog(cog, released):
    released.set()
    task = cog._audit_task
    if task is not None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    await cog.cog_unload()


async def test_runtime_loaded_cog_arms_catch_up_after_ready(config_fr, tmp_path):
    """A cog loaded after the bot is already ready (no on_ready/on_connect)
    still arms a tail fold for its configured counting channels."""
    channel, guild = make_channel()
    cog = await _ready_cog(config_fr, tmp_path, channel, guild)
    await enable_channel(cog, channel)
    released = await _start_audit_loop(cog)
    try:
        pending = cog._catch_ups.get(channel.id)
        assert pending is not None and not pending.done(), (
            "the ready-start catch-up was not armed"
        )
    finally:
        await _stop_ready_cog(cog, released)


async def test_runtime_start_folds_missed_history_without_live_message(config_fr, tmp_path):
    """The ready-start catch-up folds counts posted while the cog was not
    loaded, with no live message arriving to trigger the GAP_JUMP fold."""
    log = clean_log(22, base=_MID)
    channel, guild = make_channel()
    cog = await _ready_cog(
        config_fr, tmp_path, channel, guild, tuning=Tuning(catch_up_debounce_seconds=0)
    )
    await enable_channel(cog, channel)
    await _seed_checkpoint(cog, channel, log, 20)
    real_history_channel(channel, log)
    released = await _start_audit_loop(cog)
    try:
        state = await _wait_for_current(cog, channel, 22)
        assert state["current"] == 22, "the ready-start catch-up did not fold missed counts"
        assert state["ledger"][21] == log[20].message_id
        assert state["ledger"][22] == log[21].message_id
    finally:
        await _stop_ready_cog(cog, released)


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
