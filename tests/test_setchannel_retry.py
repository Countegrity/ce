"""Regression tests for retrying ``[p]count setchannel``.

Only the current invocation message is excluded from the enable scan, by its
message id, while still being covered by the checkpoint tip so the first
catch-up does not delete it. Any other non-count message in the target log --
including an earlier ``count setchannel`` invocation -- refuses the enable.
A retry after an unreadable scan or a gateway gap still succeeds when the
command is invoked from a different channel and the target channel's log is
clean.
"""

from unittest.mock import MagicMock

import discord
import pytest

from countegrity.countegrity import Tuning
from countegrity.enable import LogValidator
from tests.helpers import (
    clean_log,
    cog_with,
    ctx_for,
    final_reply,
    make_channel,
    make_message,
    real_history_channel,
    rec,
    wire_events,
)

_BASE = 1_000_000  # message id of count n is _BASE + n


async def _failing_history(*, limit, after, oldest_first):
    raise discord.HTTPException(MagicMock(status=502), "transient")
    yield  # pragma: no cover


async def test_retry_after_unreadable_scan_enables(config_fr):
    log = clean_log(3, base=_BASE)
    target, _guild = make_channel(channel_id=1)
    other, _other_guild = make_channel(channel_id=2)
    attempt1 = make_message(other, "!count setchannel", 100, _BASE + 10_000)
    attempt2 = make_message(other, "!count setchannel", 100, _BASE + 10_005)

    target.history = MagicMock(side_effect=_failing_history)
    async with cog_with(config_fr) as cog:
        ctx1 = await ctx_for(other)
        ctx1.message = attempt1
        await cog.count_setchannel.callback(cog, ctx1, target)
        assert await cog._get_state(target) is None
        assert "run this command again" in final_reply(ctx1)

        real_history_channel(target, list(log))
        wire_events(cog, target)
        ctx2 = await ctx_for(other)
        ctx2.message = attempt2
        await cog.count_setchannel.callback(cog, ctx2, target)

        state = await cog._get_state(target)
        assert state is not None, f"reply: {final_reply(ctx2)!r}"
        assert int(state["current"]) == 3
        assert int(state["last_message_id"]) == log[-1].message_id
        assert "Counting enabled" in final_reply(ctx2)

        await cog._catch_up(target)
        assert target.delete_messages.await_count == 0


async def test_retry_after_gateway_gap_enables(config_fr):
    n = 150
    log = clean_log(n, base=_BASE)
    target, _guild = make_channel(channel_id=1)
    other, _other_guild = make_channel(channel_id=2)
    attempt1 = make_message(other, "!count setchannel", 100, _BASE + 10_000)
    attempt2 = make_message(other, "!count setchannel", 100, _BASE + 10_005)
    tuning = Tuning(enable_chunk_pages=1)

    async with cog_with(config_fr, tuning=tuning) as cog:
        wire_events(cog, target)
        messages = [
            make_message(target, r.content, r.author_id, r.message_id) for r in log
        ]
        fired = []

        def history(*, limit, after, oldest_first):
            after_id = after.id if after else None

            async def gen():
                if after_id == _BASE + 100 and not fired:
                    fired.append(True)
                    await cog.on_gateway_disconnect()
                    await cog.on_gateway_connect()
                for message in messages:
                    if after_id is None or message.id > after_id:
                        yield message

            return gen()

        target.history = MagicMock(side_effect=history)
        ctx1 = await ctx_for(other)
        ctx1.message = attempt1
        await cog.count_setchannel.callback(cog, ctx1, target)
        assert await cog._get_state(target) is None
        assert "lost its connection" in final_reply(ctx1)

        real_history_channel(target, list(log))
        ctx2 = await ctx_for(other)
        ctx2.message = attempt2
        await cog.count_setchannel.callback(cog, ctx2, target)

        state = await cog._get_state(target)
        assert state is not None, f"reply: {final_reply(ctx2)!r}"
        assert int(state["current"]) == n
        assert int(state["last_message_id"]) == log[-1].message_id

        await cog._catch_up(target)
        assert target.delete_messages.await_count == 0


async def test_prior_invocation_left_in_target_channel_refuses(config_fr):
    log = clean_log(2, base=_BASE)
    channel, _guild = make_channel()
    prior_id = _BASE + 100
    current_id = _BASE + 200
    current_message = make_message(channel, "!count setchannel", 100, current_id)
    real_history_channel(
        channel,
        list(log)
        + [
            rec(prior_id, "!count setchannel", 100),
            rec(current_id, "!count setchannel", 100),
        ],
    )
    async with cog_with(config_fr) as cog:
        wire_events(cog, channel)
        ctx = await ctx_for(channel)
        ctx.message = current_message
        await cog.count_setchannel.callback(cog, ctx)

        assert await cog._get_state(channel) is None, (
            "an earlier setchannel invocation in the target log was excluded "
            f"as if it were the current one (reply: {final_reply(ctx)!r})"
        )
        assert "not a clean count sequence" in final_reply(ctx)
        assert channel.delete_messages.await_count == 0


@pytest.mark.parametrize(
    "content",
    [
        "hello",
        "count setchannel",
        "!count setchannel",
        "!count setchannel <#1>",
    ],
)
async def test_non_invocation_similar_text_still_refuses(config_fr, content):
    log = clean_log(2, base=_BASE)
    channel, _guild = make_channel()
    real_history_channel(channel, list(log) + [rec(_BASE + 100, content, 100)])
    async with cog_with(config_fr) as cog:
        ctx = await ctx_for(channel)
        ctx.message = make_message(channel, ";count setchannel", 100, _BASE + 200)
        await cog.count_setchannel.callback(cog, ctx)

        assert await cog._get_state(channel) is None, (
            f"an ordinary non-count {content!r} did not refuse the enable "
            f"(reply: {final_reply(ctx)!r})"
        )
        assert "not a clean count sequence" in final_reply(ctx)
        assert channel.delete_messages.await_count == 0


async def test_current_invocation_is_still_excluded_by_id(config_fr):
    log = clean_log(2, base=_BASE)
    channel, _guild = make_channel()
    current = _BASE + 100
    real_history_channel(
        channel,
        list(log) + [rec(current, "!count setchannel", 100)],
    )
    async with cog_with(config_fr) as cog:
        wire_events(cog, channel)
        ctx = await ctx_for(channel)
        ctx.message = make_message(channel, "!count setchannel", 100, current)
        await cog.count_setchannel.callback(cog, ctx)

        state = await cog._get_state(channel)
        assert state is not None, f"reply: {final_reply(ctx)!r}"
        assert int(state["current"]) == 2
        assert int(state["last_message_id"]) == current

        await cog._catch_up(channel)
        assert channel.delete_messages.await_count == 0


def test_log_validator_excluded_id_advances_tip_without_counting():
    validator = LogValidator(exclude_message_id=2)
    validator.ingest(rec(1, "1", 100))
    validator.ingest(rec(2, "cmd", 100))
    validator.ingest(rec(3, "2", 101))

    assert validator.accepted
    assert validator.records == 3
    assert validator.tip == 3
    assert validator.ledger.current == 2
    assert validator.violations.total == 0
