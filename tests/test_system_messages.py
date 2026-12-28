"""Discord system messages (pins, joins, renames, ...) are not user counts.

A system message has a real user as its author and empty content, so before
this fix it looked like a non-count user message: enable refused a clean log
that ever had a pin, and the live/sweep paths deleted it and posted a break
notice. System messages are now ignored everywhere: not counted, not a
violation, never deleted, and never the checkpoint tip.
"""

from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from countegrity.audit import replay_section
from countegrity.countegrity import Countegrity
from countegrity.enable import (
    LogValidator,
    PendingEnable,
    PendingEvent,
    replay_events,
)
from countegrity.ledger import ACCEPTED, IGNORED, Ledger
from tests.helpers import (
    clean_log,
    cog_with,
    ctx_for,
    final_reply,
    make_bot,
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


def test_record_from_message_marks_system_types_as_system():
    cog = Countegrity(make_bot())
    for message_type in (
        discord.MessageType.pins_add,
        discord.MessageType.new_member,
        discord.MessageType.channel_name_change,
    ):
        record = cog._record_from_message(
            make_message(MagicMock(), "", 4242, 1, message_type=message_type)
        )
        assert record.is_system is True
        assert record.is_countable is False

    plain = cog._record_from_message(make_message(MagicMock(), "1"))
    assert plain.is_system is False and plain.is_countable is True

    reply = make_message(MagicMock(), "2", message_type=discord.MessageType.reply)
    reply.reference = object()
    reply_record = cog._record_from_message(reply)
    assert reply_record.is_system is False
    assert reply_record.has_extra_components is True


def test_record_from_message_tolerates_a_mock_without_a_usable_type():
    cog = Countegrity(make_bot())
    bare = MagicMock(spec=discord.Message)
    assert cog._record_from_message(bare).is_system is False


def test_ledger_ignores_system_records():
    ledger = Ledger()
    assert ledger.ingest(rec(1, "1", 100, is_system=True)).kind == IGNORED
    assert ledger.ingest(rec(2, "", 4242, is_system=True)).kind == IGNORED
    assert ledger.current == 0 and ledger.entries == {}

    ledger.ingest(rec(3, "1", 100))
    assert ledger.ingest(rec(4, "2", 101, is_system=True)).kind == IGNORED
    assert ledger.current == 1
    assert ledger.entries == {1: 3}

    replay = Ledger()
    verdicts = [
        replay.ingest(record).kind
        for record in [
            rec(1, "1", 100),
            rec(2, "", 4242, is_system=True),
            rec(3, "2", 101),
        ]
    ]
    assert verdicts == [ACCEPTED, IGNORED, ACCEPTED]
    assert replay.current == 2
    assert replay.entries == {1: 1, 2: 3}


def test_log_validator_ignores_system_records_and_keeps_the_tip_on_a_count():
    log = [
        rec(10, "1", 100),
        rec(20, "", 4242, is_system=True),
        rec(30, "2", 101),
        rec(40, "", 4242, is_system=True),
    ]
    validator = LogValidator()
    for record in log:
        validator.ingest(record)
    assert validator.accepted
    assert validator.violations.total == 0
    assert validator.ledger.current == 2
    assert validator.ledger.entries == {1: 10, 2: 30}
    assert validator.tip == 30  # the trailing system record is not the tip

    ledger = Ledger()
    for record in log[:3]:
        ledger.ingest(record)
    detail, tip = replay_events(
        ledger, 30, [PendingEvent.message(rec(40, "", 4242, is_system=True))]
    )
    assert detail is None
    assert tip == 30
    assert ledger.current == 2


def test_audit_replay_ignores_system_records():
    ledger, violations = replay_section(
        {},
        1,
        2,
        [
            rec(1, "", 4242, is_system=True),
            rec(2, "1", 100),
            rec(3, "", 4242, is_system=True),
            rec(4, "2", 101),
        ],
        last_author=None,
        allow_same_before=0,
    )
    assert violations == []
    assert ledger.current == 2
    assert ledger.entries == {1: 2, 2: 4}


async def test_setchannel_enables_a_clean_log_containing_system_messages(config_fr):
    log = [
        rec(100, "", 4242, is_system=True),
        rec(110, "1", 100),
        rec(120, "2", 101),
        rec(130, "", 4242, is_system=True),
        rec(140, "3", 100),
        rec(150, "", 4242, is_system=True),
    ]
    channel, _guild = make_channel()
    messages = scan_channel(channel, log)
    system_types = iter(
        (
            discord.MessageType.pins_add,
            discord.MessageType.new_member,
            discord.MessageType.channel_name_change,
        )
    )
    for message, record in zip(messages, log):
        if record.is_system:
            message.type = next(system_types)

    async with cog_with(config_fr) as cog:
        ctx = await ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)

        state = await cog._get_state(channel)
        assert state is not None, f"enable refused a clean log: {final_reply(ctx)!r}"
        assert "Counting enabled" in final_reply(ctx)
        assert state["current"] == 3
        assert state["ledger"] == {1: 110, 2: 120, 3: 140}
        assert state["last_message_id"] == 140  # the trailing system message is no tip


async def test_live_system_message_is_ignored_silently(cc):
    cog, channel = cc
    await seed_upto(cog, channel, 1, last_author=100, last_message_id=1)
    standup_notice(channel)
    message = make_message(channel, "", 4242, 2, message_type=discord.MessageType.pins_add)

    await cog._handle_message(message)

    message.delete.assert_not_awaited()
    channel.send.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["current"] == 1
    assert state["last_message_id"] == 1


async def test_live_system_message_is_ignored_even_while_frozen(cc):
    cog, channel = cc
    await seed_upto(cog, channel, 1, last_author=100, last_message_id=1)
    await seed(
        cog,
        channel,
        current=1,
        ledger={1: 10},
        notice={
            "message_id": 900,
            "kind": "delete",
            "missing_number": 2,
            "known_good": 1,
            "known_good_message_id": 10,
            "known_good_author": 100,
        },
    )
    message = make_message(channel, "", 4242, 20, message_type=discord.MessageType.new_member)

    await cog._handle_message(message)

    message.delete.assert_not_awaited()
    channel.send.assert_not_awaited()


async def test_listener_does_not_queue_or_delete_a_system_message(cc):
    cog, channel = cc
    wire_events(cog, channel)
    pending = PendingEnable()
    cog._pending_enables[channel.id] = pending
    message = make_message(
        channel, "", 4242, 5, message_type=discord.MessageType.channel_name_change
    )

    await cog.on_message_without_command(message)

    message.delete.assert_not_awaited()
    assert await pending.close() == []
    channel.send.assert_not_awaited()


async def test_sweep_ignores_system_messages_and_keeps_the_tip_on_a_count(cc):
    cog, channel = cc
    real_history_channel(
        channel,
        [
            rec(10, "1", 100),
            rec(20, "", 4242, is_system=True),
            rec(30, "2", 101),
            rec(40, "", 4242, is_system=True),
        ],
    )
    await seed(cog, channel, current=2, last_author=101, last_message_id=30, ledger={1: 10, 2: 30})

    await cog._audit_channel(channel)

    channel.delete_messages.assert_not_awaited()
    channel.send.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["current"] == 2
    assert state["ledger"] == {1: 10, 2: 30}
    assert state["last_message_id"] == 30  # not the system message at 40
    assert state["notice"] is None


async def test_setchannel_still_refuses_an_ordinary_non_count_user_message(config_fr):
    log = clean_log(3, base=1000) + [rec(1004, "hello", 101)]
    channel, _guild = make_channel()
    scan_channel(channel, log)
    async with cog_with(config_fr) as cog:
        ctx = await ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)

        assert await cog._get_state(channel) is None
        assert "not a clean count sequence" in final_reply(ctx)
        channel.delete_messages.assert_not_awaited()


async def test_live_non_count_user_message_is_still_deleted(cc):
    cog, channel = cc
    await seed_upto(cog, channel, 1, last_author=100, last_message_id=1)
    standup_notice(channel)
    message = make_message(channel, "lol", 101, 2)

    await cog._handle_message(message)

    message.delete.assert_awaited_once()
    channel.send.assert_awaited_once()
    assert "not a count" in channel.send.await_args.args[0]
    state = await cog._get_state(channel)
    assert state["current"] == 1


async def test_live_reply_still_counts_as_extra_components(cc):
    cog, channel = cc
    await seed_upto(cog, channel, 1, last_author=100, last_message_id=1)
    standup_notice(channel)
    reply = make_message(channel, "2", 101, 2, message_type=discord.MessageType.reply)
    reply.reference = object()

    record = cog._record_from_message(reply)
    assert record.is_system is False
    assert record.has_extra_components is True

    await cog._handle_message(reply)

    reply.delete.assert_awaited_once()
    channel.send.assert_awaited_once()
    assert "can contain only the number" in channel.send.await_args.args[0]
    state = await cog._get_state(channel)
    assert state["current"] == 1
