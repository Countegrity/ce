"""Regression tests for ``[p]count setchannel`` invoked in the target channel.

The documented go-live step is running the command *in* the counting channel.
That invocation message sits in the channel history, is not a count, and used
to make the whole-log validation refuse every channel -- even an empty one --
because the admin's own command was classified as a NOT_A_COUNT violation.
These tests pin the behaviour focus: the invoking message is left out of the
derivation, its position is still covered by the enabled checkpoint so the
first catch-up does not delete it, and any other non-count message still
refuses the enable.
"""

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
_INVOCATION_ID = _BASE + 10_000
_INVOCATION_TEXT = "!count setchannel"


def _history_with_invocation(channel, log, *, invocation_id=_INVOCATION_ID):
    """Attach a history of *log* followed by the invoking command message."""
    invocation = make_message(channel, _INVOCATION_TEXT, 100, invocation_id)
    records = list(log) + [rec(invocation_id, _INVOCATION_TEXT, 100)]
    real_history_channel(channel, records)
    return invocation


async def _ctx_invoking(channel, invocation):
    ctx = await ctx_for(channel)
    ctx.message = invocation
    return ctx


async def test_clean_log_with_invocation_newest_enables(config_fr):
    log = clean_log(3, base=_BASE)
    channel, _guild = make_channel()
    invocation = _history_with_invocation(channel, log)
    async with cog_with(config_fr) as cog:
        wire_events(cog, channel)
        ctx = await _ctx_invoking(channel, invocation)
        await cog.count_setchannel.callback(cog, ctx)

        state = await cog._get_state(channel)
        assert state is not None, (
            "running setchannel in the target channel refused a clean log "
            f"because of its own invocation message (reply: {final_reply(ctx)!r})"
        )
        assert state["current"] == 3
        assert "Counting enabled" in final_reply(ctx)

        # The checkpoint covers the invocation message: the first catch-up
        # must not re-read it and delete it as a non-count.
        await cog._catch_up(channel)
        assert channel.delete_messages.await_count == 0
        assert not invocation.delete.await_count

        # And the channel counts on normally afterwards.
        live = make_message(channel, "4", 100, _INVOCATION_ID + 1)
        await cog.on_message_without_command(live)
        state = await cog._get_state(channel)
        assert state["current"] == 4
        assert not live.delete.await_count


async def test_empty_channel_with_invocation_enables(config_fr):
    channel, _guild = make_channel()
    invocation = _history_with_invocation(channel, [])
    async with cog_with(config_fr) as cog:
        wire_events(cog, channel)
        ctx = await _ctx_invoking(channel, invocation)
        await cog.count_setchannel.callback(cog, ctx)

        state = await cog._get_state(channel)
        assert state is not None, (
            "an empty channel refused to enable because its only message was "
            f"the admin's setchannel invocation (reply: {final_reply(ctx)!r})"
        )
        assert state["current"] == 0
        assert "Counting enabled" in final_reply(ctx)

        await cog._catch_up(channel)
        assert channel.delete_messages.await_count == 0
        assert not invocation.delete.await_count

        first = make_message(channel, "1", 101, _INVOCATION_ID + 1)
        await cog.on_message_without_command(first)
        state = await cog._get_state(channel)
        assert state["current"] == 1
        assert not first.delete.await_count


async def test_setchannel_from_another_channel_with_arg_still_works(config_fr):
    target, _guild = make_channel(channel_id=1)
    other, _other_guild = make_channel(channel_id=2)
    log = clean_log(2, base=_BASE)
    real_history_channel(target, log)
    async with cog_with(config_fr) as cog:
        ctx = await ctx_for(other)
        await cog.count_setchannel.callback(cog, ctx, target)

        state = await cog._get_state(target)
        assert state is not None, f"reply: {final_reply(ctx)!r}"
        assert state["current"] == 2
        assert await cog._get_state(other) is None


async def test_another_non_count_message_still_refuses(config_fr):
    log = clean_log(3, base=_BASE)
    channel, _guild = make_channel()
    invocation = make_message(channel, _INVOCATION_TEXT, 100, _INVOCATION_ID)
    records = list(log) + [
        rec(_INVOCATION_ID, _INVOCATION_TEXT, 100),
        rec(_INVOCATION_ID + 1, "hello", 100),
    ]
    real_history_channel(channel, records)
    async with cog_with(config_fr) as cog:
        ctx = await _ctx_invoking(channel, invocation)
        await cog.count_setchannel.callback(cog, ctx)

        assert await cog._get_state(channel) is None, (
            "a real non-count message in the log was ignored because the "
            f"invocation was excluded (reply: {final_reply(ctx)!r})"
        )
        text = final_reply(ctx)
        assert "not a clean count sequence" in text
        assert channel.delete_messages.await_count == 0
