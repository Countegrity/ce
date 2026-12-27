"""Regression tests for retrying ``[p]count setchannel`` in the target channel.

A refused attempt leaves its command message in the channel log. The retry
must exclude every earlier invocation of the command (any configured prefix,
case-insensitive command names, extra arguments, surrounding whitespace), not
just its own message, while still covering those messages with the checkpoint
tip so the first catch-up does not delete them. Ordinary non-count messages --
even ones that resemble the command words without a valid prefix -- must
still refuse the enable.
"""

from unittest.mock import AsyncMock, MagicMock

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


async def test_retry_after_unreadable_scan_enables_over_previous_invocation(config_fr):
    log = clean_log(3, base=_BASE)
    channel, _guild = make_channel()
    attempt1_id = _BASE + 10_000
    attempt2_id = attempt1_id + 5
    attempt1 = make_message(channel, "!count setchannel", 100, attempt1_id)
    attempt2 = make_message(channel, "!count setchannel", 100, attempt2_id)

    channel.history = MagicMock(side_effect=_failing_history)
    async with cog_with(config_fr) as cog:
        ctx1 = await ctx_for(channel)
        ctx1.message = attempt1
        await cog.count_setchannel.callback(cog, ctx1)
        assert await cog._get_state(channel) is None
        assert "run this command again" in final_reply(ctx1)

        # The retry's history still holds attempt 1's invocation message.
        real_history_channel(
            channel,
            list(log)
            + [
                rec(attempt1_id, "!count setchannel", 100),
                rec(attempt2_id, "!count setchannel", 100),
            ],
        )
        wire_events(cog, channel)
        ctx2 = await ctx_for(channel)
        ctx2.message = attempt2
        await cog.count_setchannel.callback(cog, ctx2)

        state = await cog._get_state(channel)
        assert state is not None, f"reply: {final_reply(ctx2)!r}"
        assert int(state["current"]) == 3
        assert int(state["last_message_id"]) == attempt2_id
        assert "Counting enabled" in final_reply(ctx2)

        await cog._catch_up(channel)
        assert channel.delete_messages.await_count == 0
        assert not attempt1.delete.await_count
        assert not attempt2.delete.await_count


async def test_retry_after_gateway_gap_enables_over_previous_invocation(config_fr):
    n = 150
    log = clean_log(n, base=_BASE)
    channel, _guild = make_channel()
    attempt1_id = _BASE + 10_000
    attempt2_id = attempt1_id + 5
    attempt1 = make_message(channel, "!count setchannel", 100, attempt1_id)
    attempt2 = make_message(channel, "!count setchannel", 100, attempt2_id)
    tuning = Tuning(enable_chunk_pages=1)

    async with cog_with(config_fr, tuning=tuning) as cog:
        wire_events(cog, channel)
        messages = [
            make_message(channel, r.content, r.author_id, r.message_id) for r in log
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

        channel.history = MagicMock(side_effect=history)
        ctx1 = await ctx_for(channel)
        ctx1.message = attempt1
        await cog.count_setchannel.callback(cog, ctx1)
        assert await cog._get_state(channel) is None
        assert "lost its connection" in final_reply(ctx1)

        real_history_channel(
            channel,
            list(log)
            + [
                rec(attempt1_id, "!count setchannel", 100),
                rec(attempt2_id, "!count setchannel", 100),
            ],
        )
        ctx2 = await ctx_for(channel)
        ctx2.message = attempt2
        await cog.count_setchannel.callback(cog, ctx2)

        state = await cog._get_state(channel)
        assert state is not None, f"reply: {final_reply(ctx2)!r}"
        assert int(state["current"]) == n
        assert int(state["last_message_id"]) == attempt2_id

        await cog._catch_up(channel)
        assert channel.delete_messages.await_count == 0
        assert not attempt1.delete.await_count
        assert not attempt2.delete.await_count


async def test_multiple_prior_invocations_and_custom_prefixes_are_excluded(config_fr):
    log = clean_log(2, base=_BASE)
    channel, _guild = make_channel()
    old_inv = _BASE - 10
    mid_inv = _BASE + 100
    current = _BASE + 200
    current_message = make_message(channel, ";count setchannel", 100, current)
    real_history_channel(
        channel,
        [
            rec(old_inv, "  ;COUNT   SETCHANNEL  ", 100),
            *log,
            rec(mid_inv, "!!count setchannel <#1>", 100),
            rec(current, ";count setchannel", 100),
        ],
    )
    async with cog_with(config_fr) as cog:
        cog.bot.get_prefix = AsyncMock(return_value=["!!", ";"])
        wire_events(cog, channel)
        ctx = await ctx_for(channel)
        ctx.prefix = None  # resolve the server prefixes through the bot
        ctx.message = current_message
        await cog.count_setchannel.callback(cog, ctx)

        state = await cog._get_state(channel)
        assert state is not None, f"reply: {final_reply(ctx)!r}"
        assert int(state["current"]) == 2
        assert int(state["last_message_id"]) == current
        assert "Counting enabled" in final_reply(ctx)

        await cog._catch_up(channel)
        assert channel.delete_messages.await_count == 0
        assert not current_message.delete.await_count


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
        ctx.prefix = ";"  # the only configured prefix; "!" and bare words are not
        ctx.message = make_message(channel, ";count setchannel", 100, _BASE + 200)
        await cog.count_setchannel.callback(cog, ctx)

        assert await cog._get_state(channel) is None, (
            f"a non-invocation message {content!r} was excluded as if it were a "
            f"setchannel invocation (reply: {final_reply(ctx)!r})"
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
        # The resolved prefix does not match the stored command text, so only
        # the invocation-id exclusion can leave it out.
        ctx.prefix = ";"
        ctx.message = make_message(channel, "!count setchannel", 100, current)
        await cog.count_setchannel.callback(cog, ctx)

        state = await cog._get_state(channel)
        assert state is not None, f"reply: {final_reply(ctx)!r}"
        assert int(state["current"]) == 2
        assert int(state["last_message_id"]) == current

        await cog._catch_up(channel)
        assert channel.delete_messages.await_count == 0


def test_log_validator_predicate_advances_tip_without_counting():
    validator = LogValidator(exclude_predicate=lambda r: r.content == "cmd")
    validator.ingest(rec(1, "1", 100))
    validator.ingest(rec(2, "cmd", 100))
    validator.ingest(rec(3, "2", 101))

    assert validator.accepted
    assert validator.records == 3
    assert validator.tip == 3
    assert validator.ledger.current == 2
    assert validator.violations.total == 0
