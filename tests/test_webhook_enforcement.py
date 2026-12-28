"""Webhook messages never count and are enforced like rule-1 violations.

Bots stay ignored (a previous counting bot's confirmation messages are
tolerated) and system messages stay untouched, but a webhook message is a
violation: deleted live and by catch-up/sweep, never ingesting a count.
Enable validation still ignores webhooks so historical webhook noise never
refuses a channel.
"""

import discord

from countegrity.enable import (
    LogValidator,
    PendingEvent,
    replay_events,
)
from countegrity.ledger import WEBHOOK, Ledger
from countegrity.texts import break_notice_text, enable_refusal_text
from tests.helpers import (
    clean_log,
    make_channel,
    make_message,
    real_history_channel,
    rec,
    scan_channel,
    seed,
    seed_upto,
    standup_notice,
    wire_events,
)


def test_ledger_webhook_is_always_a_violation():
    ledger = Ledger()
    verdict = ledger.ingest(rec(1, "1", 100, webhook_id=7))
    assert verdict.kind == WEBHOOK
    assert verdict.is_violation is True
    assert ledger.current == 0
    assert ledger.entries == {}

    # a webhook carrying the exact expected count still never counts
    ledger.ingest(rec(1, "1", 100))
    verdict = ledger.ingest(rec(2, "2", 101, webhook_id=7))
    assert verdict.kind == WEBHOOK
    assert verdict.is_violation is True
    assert ledger.current == 1
    assert ledger.entries == {1: 1}


def test_webhook_copy_is_rendered():
    verdict = Ledger().ingest(rec(1, "1", 100, webhook_id=7))
    text = break_notice_text(verdict, offender_id=100)
    assert "webhooks cannot count" in text
    assert "Next count: 1" in text
    channel, _guild = make_channel()
    refusal = enable_refusal_text(
        channel, "refused", [(rec(1, "1", 100, webhook_id=7), verdict)]
    )
    assert "1 webhook message" in refusal
    assert "posted by a webhook" in refusal


async def test_listener_enforces_webhook_with_user_author(cc):
    cog, channel = cc
    wire_events(cog, channel)
    standup_notice(channel)
    message = make_message(channel, "1", 101, 1, bot=False, webhook=7)
    await cog.on_message_without_command(message)
    message.delete.assert_awaited_once()
    channel.send.assert_awaited_once()
    assert "webhooks cannot count" in channel.send.await_args.args[0]
    state = await cog._get_state(channel)
    assert state["current"] == 0


async def test_listener_enforces_webhook_even_with_bot_author(cc):
    cog, channel = cc
    wire_events(cog, channel)
    standup_notice(channel)
    await seed_upto(cog, channel, 1, last_author=100, last_message_id=1)
    message = make_message(channel, "2", 101, 2, bot=True, webhook=7)
    await cog.on_message_without_command(message)
    message.delete.assert_awaited_once()
    channel.send.assert_awaited_once()
    assert "webhooks cannot count" in channel.send.await_args.args[0]
    state = await cog._get_state(channel)
    assert state["current"] == 1
    assert state["ledger"] == {1: 1}


async def test_listener_skips_ordinary_bot_and_system_messages(cc):
    cog, channel = cc
    wire_events(cog, channel)
    standup_notice(channel)
    ordinary_bot = make_message(channel, "1", 100, 1, bot=True)
    await cog.on_message_without_command(ordinary_bot)
    ordinary_bot.delete.assert_not_awaited()

    system = make_message(
        channel,
        "",
        4242,
        2,
        webhook=7,
        message_type=discord.MessageType.pins_add,
    )
    await cog.on_message_without_command(system)
    await cog._handle_message(system)
    system.delete.assert_not_awaited()
    channel.send.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["current"] == 0
    assert state["ledger"] == {}


async def test_sweep_deletes_webhook_and_does_not_count_it(cc):
    cog, channel = cc
    scan_channel(channel, [rec(10, "1", 100), rec(20, "2", 101, webhook_id=7)])
    await seed(cog, channel, current=1, last_author=100, ledger={1: 10})
    await cog._audit_channel(channel)
    deleted = {
        m.id for call in channel.delete_messages.await_args_list for m in call.args[0]
    }
    assert deleted == {20}
    state = await cog._get_state(channel)
    assert state["current"] == 1
    assert state["ledger"] == {1: 10}
    assert state["notice"] is None


async def test_catch_up_deletes_and_notices_webhook(cc):
    cog, channel = cc
    real_history_channel(
        channel, [rec(10, "1", 100), rec(20, "2", 101, webhook_id=7)]
    )
    standup_notice(channel)
    await seed(
        cog, channel, current=1, last_author=100, last_message_id=10, ledger={1: 10}
    )
    await cog._catch_up(channel)
    channel.delete_messages.assert_awaited_once()
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {20}
    channel.send.assert_awaited_once()
    text = channel.send.await_args.args[0]
    assert "webhooks cannot count" in text
    assert "Next count: 2" in text
    state = await cog._get_state(channel)
    assert state["current"] == 1
    assert state["ledger"] == {1: 10}


def test_enable_validation_ignores_webhooks():
    log = clean_log(2, base=10) + [rec(30, "3", 101, webhook_id=7)]
    validator = LogValidator()
    for record in log:
        validator.ingest(record)
    assert validator.accepted
    assert validator.violations.total == 0
    assert validator.ledger.entries == {1: 11, 2: 12}

    detail, tip = replay_events(
        validator.ledger,
        12,
        [PendingEvent.message(rec(30, "3", 101, webhook_id=7))],
    )
    assert detail is None
    assert tip == 30
    assert validator.ledger.current == 2
