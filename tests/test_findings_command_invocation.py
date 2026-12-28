"""Go-live finding #2: command invocations left in a counting channel's log.

Commands never reach ``on_message_without_command``, so their invocation
messages stay in the log and the next live tail fold or audit treats them as a
NOT_A_COUNT violation and sweeps them (and the reply) away. Inside a counting
channel the invocation must be deleted by the command itself; outside one it
must be left alone.
"""

from unittest.mock import AsyncMock, MagicMock

from tests.helpers import (
    cog_with,
    ctx_for,
    enable_channel,
    make_channel,
    make_message,
    rec,
    seed_upto,
    standup_notice,
    store_cog,
)


def _history_channel(channel, records):
    """Attach a history that filters ``after`` and can be read repeatedly."""
    messages = [make_message(channel, r.content, r.author_id, r.message_id) for r in records]

    def history(*, limit=None, after=None, oldest_first=False):
        after_id = after.id if after is not None else None

        async def gen():
            iterable = messages if oldest_first else list(reversed(messages))
            for message in iterable:
                if after_id is not None and message.id <= after_id:
                    continue
                yield message

        return gen()

    channel.history = MagicMock(side_effect=history)
    channel.delete_messages = AsyncMock()
    return messages


async def test_count_status_in_counting_channel_is_a_live_notice(cc):
    cog, channel = cc
    records = [rec(i, str(i), 100 + (i % 2)) for i in range(1, 4)]
    records.append(rec(4, "!count status", 100))
    messages = _history_channel(channel, records)
    invocation = messages[-1]
    invocation.delete = AsyncMock(side_effect=lambda: messages.remove(invocation))
    ctx = await ctx_for(channel)
    ctx.message = invocation
    notice = standup_notice(channel)
    await seed_upto(cog, channel, 3, last_message_id=3)

    await cog.count_status.callback(cog, ctx)

    invocation.delete.assert_awaited_once()
    ctx.send.assert_not_awaited()
    channel.send.assert_awaited_once()
    assert "Counting is enabled in this channel" in channel.send.await_args.args[0]
    assert cog._live_notice(channel) is notice
    assert channel.id in cog._live_notices
    assert channel.id in cog._notice_cleanup_tasks

    # The invocation is gone from the log, so a sweep/fold does not treat it
    # as a non-count violation.
    await cog._audit_channel(channel)
    channel.delete_messages.assert_not_awaited()


async def test_count_status_outside_counting_channel_replies_plain(config_fr):
    channel, _guild = make_channel()
    ctx = await ctx_for(channel)
    ctx.message = make_message(channel, "!count status", 100, 50)
    async with cog_with(config_fr) as cog:
        await cog.count_status.callback(cog, ctx)
        assert "not enabled" in ctx.send.await_args.args[0]
        ctx.message.delete.assert_not_awaited()
        channel.send.assert_not_awaited()


async def test_count_removechannel_deletes_invocation_and_replies_plain(cc):
    cog, channel = cc
    ctx = await ctx_for(channel)
    ctx.message = make_message(channel, "!count removechannel", 100, 50)
    await cog._handle_message(make_message(channel, "1", 100, 1))

    await cog.count_removechannel.callback(cog, ctx)

    ctx.message.delete.assert_awaited_once()
    assert "Counting disabled" in ctx.send.await_args.args[0]
    assert await cog._get_state(channel) is None
    channel.send.assert_not_awaited()
    assert cog._live_notice(channel) is None
    assert channel.id not in cog._live_notices


async def test_count_removechannel_outside_counting_channel_replies_plain(config_fr):
    channel, _guild = make_channel()
    ctx = await ctx_for(channel)
    ctx.message = make_message(channel, "!count removechannel", 100, 50)
    async with cog_with(config_fr) as cog:
        await cog.count_removechannel.callback(cog, ctx)
        assert "not enabled" in ctx.send.await_args.args[0]
        ctx.message.delete.assert_not_awaited()
        channel.send.assert_not_awaited()


async def test_count_removechannel_in_store_mode_deletes_invocation(config_fr, tmp_path):
    channel, _guild = make_channel()
    ctx = await ctx_for(channel)
    ctx.message = make_message(channel, "!count removechannel", 100, 50)
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await cog._handle_message(make_message(channel, "1", 100, 1))
        await cog.count_removechannel.callback(cog, ctx)
        ctx.message.delete.assert_awaited_once()
        assert "Counting disabled" in ctx.send.await_args.args[0]
        assert channel.id not in cog._stores
        assert channel.send.await_count == 0


async def test_bare_count_in_counting_channel_deletes_invocation(cc):
    cog, channel = cc
    ctx = await ctx_for(channel)
    ctx.message = make_message(channel, "!count", 100, 50)
    ctx.send_help = AsyncMock()

    await cog.count.callback(cog, ctx)

    ctx.message.delete.assert_awaited_once()
    ctx.send_help.assert_awaited_once_with(ctx.command)


async def test_bare_count_outside_counting_channel_leaves_invocation(config_fr):
    channel, _guild = make_channel()
    ctx = await ctx_for(channel)
    ctx.message = make_message(channel, "!count", 100, 50)
    ctx.send_help = AsyncMock()
    async with cog_with(config_fr) as cog:
        await cog.count.callback(cog, ctx)

    ctx.message.delete.assert_not_awaited()
    ctx.send_help.assert_awaited_once_with(ctx.command)
