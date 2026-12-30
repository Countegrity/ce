"""Intro messages: non-count messages before count 1 when ``allow_intro`` is on.

The allowance only covers ordinary non-count user messages before the first
accepted count. Count 1 must still be the first count, count messages with the
wrong number are still violations, and once count 1 is accepted every later
message is enforced exactly as usual. The setting has to survive every
derivation path (live path, enable validation, catch-up folds, checkpoint
recovery and the sectioned sweep).
"""

from unittest.mock import AsyncMock

import discord

from countegrity.audit import replay_section
from countegrity.enable import LogValidator
from countegrity.ledger import (
    ACCEPTED,
    GAP_JUMP,
    INTRO,
    NOT_A_COUNT,
    WEBHOOK,
    Ledger,
)
from tests.helpers import (
    cog_with,
    ctx_for,
    final_reply,
    make_channel,
    make_message,
    real_history_channel,
    rec,
    seed,
    standup_notice,
)


# pure rules


def test_ledger_allows_non_count_messages_before_count_one():
    ledger = Ledger(allow_intro=True)
    assert ledger.ingest(rec(1, "welcome everyone", 100)).kind == INTRO
    assert ledger.ingest(rec(2, "hi", 101)).kind == INTRO
    assert ledger.current == 0
    assert ledger.entries == {}
    assert ledger.ingest(rec(3, "1", 100)).kind == ACCEPTED
    assert ledger.current == 1
    # after count 1 the allowance ends
    verdict = ledger.ingest(rec(4, "chat", 101))
    assert verdict.kind == NOT_A_COUNT
    assert verdict.is_violation is True
    assert ledger.current == 1


def test_ledger_allow_intro_defaults_off():
    verdict = Ledger().ingest(rec(1, "hello", 100))
    assert verdict.kind == NOT_A_COUNT
    assert verdict.is_violation is True


def test_allow_intro_does_not_allow_wrong_number_counts_or_webhooks():
    ledger = Ledger(allow_intro=True)
    assert ledger.ingest(rec(1, "2", 100)).kind == GAP_JUMP
    assert ledger.ingest(rec(2, "hello", 101, webhook_id=7)).kind == WEBHOOK
    assert ledger.current == 0
    assert ledger.ingest(rec(3, "1", 100)).kind == ACCEPTED


def test_log_validator_accepts_intros_before_one_and_enforces_after():
    validator = LogValidator(allow_intro=True)
    for record in [rec(1, "intro", 100), rec(2, "1", 100), rec(3, "2", 101)]:
        validator.ingest(record)
    assert validator.accepted
    assert validator.ledger.current == 2
    assert validator.ledger.entries == {1: 2, 2: 3}
    assert validator.violations.total == 0

    bad = LogValidator(allow_intro=True)
    bad.ingest(rec(1, "intro", 100))
    bad.ingest(rec(2, "1", 100))
    bad.ingest(rec(3, "chat", 101))
    assert not bad.accepted
    assert bad.violations.counts == {NOT_A_COUNT: 1}


def test_audit_replay_section_ignores_intros_before_one():
    ledger, violations = replay_section(
        {1: 2, 2: 3},
        1,
        2,
        [rec(1, "intro", 100), rec(2, "1", 100), rec(3, "2", 101)],
        last_author=101,
        allow_intro=True,
    )
    assert violations == []
    assert ledger.entries == {1: 2, 2: 3}
    assert ledger.current == 2


# cog paths


async def test_live_path_allows_intro_until_count_one_then_enforces(cc):
    cog, channel = cc
    await seed(cog, channel, allow_intro=True)
    standup_notice(channel)
    intro = make_message(channel, "welcome", 100, 1)
    await cog._handle_message(intro)
    intro.delete.assert_not_awaited()
    assert (await cog._get_state(channel))["current"] == 0

    one = make_message(channel, "1", 100, 2)
    await cog._handle_message(one)
    one.delete.assert_not_awaited()
    assert (await cog._get_state(channel))["current"] == 1

    after = make_message(channel, "chatter", 101, 3)
    await cog._handle_message(after)
    after.delete.assert_awaited_once()
    assert (await cog._get_state(channel))["current"] == 1


async def test_allowintro_command_shows_and_sets_the_setting(cc):
    cog, channel = cc
    await seed(cog, channel, allow_intro=False)
    assert await cog._allow_intro(channel) is False
    assert await cog._set_allow_intro(channel, True) is None
    state = await cog._get_state(channel)
    assert state["allow_intro"] is True
    assert await cog._allow_intro(channel) is True

    # bare command turns the allowance on; off disables it; status reports it
    ctx = await ctx_for(channel)
    await cog.count_allowintro.callback(cog, ctx)
    assert "Intro messages are allowed" in channel.send.await_args.args[0]
    assert (await cog._get_state(channel))["allow_intro"] is True

    cog._live_notices.clear()
    cog._cancel_notice_cleanup(channel.id)
    ctx = await ctx_for(channel)
    notice = standup_notice(channel)
    await cog.count_allowintro.callback(cog, ctx, "off")
    ctx.message.delete.assert_awaited_once()
    assert "Intro messages are not allowed" in channel.send.await_args.args[0]
    assert cog._live_notice(channel) is notice
    assert (await cog._get_state(channel))["allow_intro"] is False

    cog._live_notices.clear()
    cog._cancel_notice_cleanup(channel.id)
    ctx = await ctx_for(channel)
    standup_notice(channel)
    await cog.count_allowintro.callback(cog, ctx, "status")
    assert "not allowed" in channel.send.await_args.args[0]


async def test_allowintro_command_is_refused_after_counting_started(cc):
    cog, channel = cc
    await seed(cog, channel, current=3, ledger={1: 1, 2: 2, 3: 3}, allow_intro=True)
    error = await cog._set_allow_intro(channel, False)
    assert error is not None
    assert "already started counting" in error
    assert await cog._allow_intro(channel) is True


async def test_allow_intro_set_before_enable_lets_setchannel_accept_intros(config_fr):
    channel, _guild = make_channel()
    log = [
        rec(1, "welcome to the new server", 100),
        rec(2, "rules in pins", 101),
        rec(3, "1", 100),
        rec(4, "2", 101),
    ]
    real_history_channel(channel, log)
    perms = discord.Permissions.none()
    perms.update(
        view_channel=True,
        send_messages=True,
        read_message_history=True,
        manage_messages=True,
    )
    channel.permissions_for.return_value = perms

    async with cog_with(config_fr) as cog:
        ctx = await ctx_for(channel)
        await cog.count_allowintro.callback(cog, ctx, "on")
        assert "Intro messages are allowed" in ctx.send.await_args.args[0]
        assert await cog._allow_intro(channel) is True

        ctx = await ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)
        state = await cog._get_state(channel)
        assert state is not None
        assert state["allow_intro"] is True
        assert state["current"] == 2
        assert state["ledger"] == {1: 3, 2: 4}
        assert "Counting enabled" in final_reply(ctx)
        # the pending setting was consumed by the enable
        assert await cog._pending_allow_intro(channel) is False


async def test_setchannel_still_refuses_intros_without_allow_intro(config_fr):
    channel, _guild = make_channel()
    real_history_channel(
        channel,
        [rec(1, "welcome", 100), rec(2, "1", 100), rec(3, "2", 101)],
    )
    perms = discord.Permissions.none()
    perms.update(
        view_channel=True,
        send_messages=True,
        read_message_history=True,
        manage_messages=True,
    )
    channel.permissions_for.return_value = perms
    async with cog_with(config_fr) as cog:
        ctx = await ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)
        assert await cog._get_state(channel) is None
        assert "not a clean count sequence" in final_reply(ctx)


async def test_audit_sweep_does_not_delete_allowed_intro_messages(cc):
    cog, channel = cc
    log = [rec(10, "welcome", 100), rec(20, "1", 100), rec(30, "2", 101)]
    real_history_channel(channel, log)
    channel.delete_messages = AsyncMock()
    await seed(
        cog,
        channel,
        current=2,
        last_author=101,
        last_message_id=30,
        ledger={1: 20, 2: 30},
        allow_intro=True,
    )
    channel.fetch_message = AsyncMock(return_value=None)
    await cog._audit_section(channel, await cog._get_state(channel))
    assert channel.delete_messages.await_count == 0
    state = await cog._get_state(channel)
    assert state["current"] == 2
    assert state["ledger"] == {1: 20, 2: 30}
