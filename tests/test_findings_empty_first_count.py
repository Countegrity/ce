"""Go-live finding #1: a missed first count in a fresh enabled-empty channel.

An empty channel enabled with ``current=0`` and ``last_message_id=None`` used
to early-return from every tail fold. A first count posted while the bot was
down then never entered the ledger, and the next live count was deleted as a
GAP_JUMP forever. The folds now read from channel start for that fresh state.
"""

from contextlib import asynccontextmanager
from unittest.mock import MagicMock

from tests.helpers import (
    enable_channel,
    make_channel,
    make_message,
    real_history_channel,
    rec,
    store_cog,
)


@asynccontextmanager
async def _empty_cog(config_fr, tmp_path):
    async with store_cog(config_fr, tmp_path) as cog:
        yield cog


def _record_reads(channel):
    """Wrap the channel history to record each read's ``after`` message id."""
    afters = []
    real_history = channel.history.side_effect

    def history(*, limit, after, oldest_first):
        afters.append(None if after is None else after.id)
        return real_history(limit=limit, after=after, oldest_first=oldest_first)

    channel.history = MagicMock(side_effect=history)
    return afters


async def test_catch_up_recovers_missed_first_count(config_fr, tmp_path):
    channel, _guild = make_channel()
    async with _empty_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        real_history_channel(channel, [rec(1_010, "1", 100)])

        await cog._catch_up(channel)

        state = await cog._get_state(channel)
        assert state["current"] == 1
        assert state["last_message_id"] == 1_010
        assert state["ledger"] == {1: 1_010}
        channel.delete_messages.assert_not_awaited()
        channel.send.assert_not_awaited()


async def test_drain_tail_recovers_missed_first_count(config_fr, tmp_path):
    channel, _guild = make_channel()
    async with _empty_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        real_history_channel(channel, [rec(1_010, "1", 100)])

        await cog._drain_tail(channel, page_cap=5)

        state = await cog._get_state(channel)
        assert state["current"] == 1
        assert state["last_message_id"] == 1_010
        assert state["ledger"] == {1: 1_010}
        channel.delete_messages.assert_not_awaited()
        channel.send.assert_not_awaited()


async def test_live_next_count_folds_missed_first_count(config_fr, tmp_path):
    channel, _guild = make_channel()
    async with _empty_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        real_history_channel(channel, [rec(1_010, "1", 100), rec(1_011, "2", 101)])
        live = make_message(channel, "2", 101, 1_011)

        await cog._handle_message(live)

        assert live.delete.await_count == 0, "the valid next count was deleted"
        channel.send.assert_not_awaited()  # no false gap notice
        state = await cog._get_state(channel)
        assert state["current"] == 2
        assert state["last_message_id"] == 1_011
        assert state["ledger"] == {1: 1_010, 2: 1_011}
        assert state["notice"] is None


async def test_genuine_gap_is_still_rejected(config_fr, tmp_path):
    channel, _guild = make_channel()
    async with _empty_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        real_history_channel(channel, [rec(1_011, "2", 101)])
        live = make_message(channel, "2", 101, 1_011)

        await cog._handle_message(live)

        assert live.delete.await_count == 1, "a genuine gap jump was accepted"
        state = await cog._get_state(channel)
        assert state["current"] == 0
        assert state["last_message_id"] is None
        assert state["ledger"] == {}
        assert state["notice"] is None


async def test_bot_only_history_advances_tip_without_rereading(config_fr, tmp_path):
    channel, _guild = make_channel()
    async with _empty_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        bot_log = [rec(1_010, "hello", 200, is_bot=True)]
        real_history_channel(channel, bot_log)
        afters = _record_reads(channel)

        await cog._catch_up(channel)
        state = await cog._get_state(channel)
        assert state["current"] == 0
        assert state["last_message_id"] == 1_010, "the fold did not advance past the bot record"
        assert afters == [None]

        log = bot_log + [rec(1_011, "1", 100)]
        real_history_channel(channel, log)
        afters = _record_reads(channel)

        await cog._catch_up(channel)
        state = await cog._get_state(channel)
        assert state["current"] == 1
        assert state["last_message_id"] == 1_011
        assert state["ledger"] == {1: 1_011}
        assert afters == [1_010], "the fold re-read from channel start"

        await cog._catch_up(channel)
        state = await cog._get_state(channel)
        assert state["current"] == 1
        assert state["last_message_id"] == 1_011
        assert afters == [1_010, 1_011]
