"""Cog-level tests: Config-backed live handling, notices, scans, wipe flow.

These build the cog around Red's ``config_fr`` fixture and mock the Discord
side with ``MagicMock``; no gateway is involved. The ``cc`` fixture provides
a cog with counting already enabled in a fresh channel; tests unpack it and
override the channel/bot mocks they need.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

import countegrity
from countegrity.countegrity import Countegrity, Tuning, WipeConfirmationView, _format_number
from countegrity.ledger import (
    DUPLICATE,
    EXTRA_COMPONENTS,
    GAP_JUMP,
    NOT_A_COUNT,
    SAME_AUTHOR,
    Record,
)


def make_bot():
    bot = MagicMock()
    bot.intents = MagicMock(message_content=True)
    bot.user = None  # no sweepable "own messages" unless a test sets it
    return bot


def make_channel(channel_id=1, guild_id=10):
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.mention = f"<#{channel_id}>"
    guild = MagicMock()
    guild.id = guild_id
    channel.guild = guild
    channel.send = AsyncMock()
    return channel, guild


def make_message(
    channel,
    content="1",
    author_id=100,
    message_id=1,
    *,
    bot=False,
    webhook=None,
    extra=False,
    created_at=None,
    pinned=False,
):
    message = MagicMock(spec=discord.Message)
    message.channel = channel
    message.id = message_id
    message.content = content
    author = MagicMock()
    author.id = author_id
    author.bot = bot
    message.author = author
    message.webhook_id = webhook
    message.embeds = [object()] if extra else []
    message.attachments = []
    message.stickers = []
    message.reference = None
    message.poll = None
    message.activity = None
    message.created_at = created_at or datetime.now(timezone.utc)
    message.pinned = pinned
    message.delete = AsyncMock()
    message.edit = AsyncMock()
    return message


def async_iter(items):
    async def gen():
        for item in items:
            yield item

    return gen()


def mention_ids(mentions):
    """The user ids in an AllowedMentions allowlist (entries are Snowflakes)."""
    return [u.id for u in mentions.users]


@asynccontextmanager
async def cog_with(config, bot=None, *, tuning=None):
    cog = Countegrity(bot or make_bot(), config=config, tuning=tuning)
    try:
        yield cog
    finally:
        await cog.cog_unload()  # cancels scan task and pending catch-ups


async def enable_channel(cog, channel):
    await cog.config.guild(channel.guild).channels.set_raw(str(channel.id), value=cog._new_state())


async def seed(
    cog,
    channel,
    *,
    current=0,
    last_author=None,
    last_message_id=None,
    ledger=None,
    notice=None,
    allow_same_before=0,
):
    """Replace the channel state wholesale (like enable plus manual tweaks)."""
    state = {
        "current": current,
        "last_author": last_author,
        "last_message_id": last_message_id,
        "ledger": {str(n): mid for n, mid in (ledger or {}).items()},
        "notice": notice,
        "last_full_scan": None,
        "allow_same_before": allow_same_before,
    }
    await cog._save_state(channel, state)


@pytest.fixture
async def cc(config_fr):
    """A cog with counting already enabled in a fresh channel (id 1, guild 10).

    Tests unpack ``cog, channel = cc`` and override the mock channel
    (``channel.send``/``history``/``fetch_message``) or bot attributes
    as needed.
    """
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        yield cog, channel


def make_delete_notice(
    message_id=900,
    missing=2,
    *,
    known_good=None,
    known_good_message_id=None,
    known_good_author=None,
):
    """A stored delete-kind repair notice (the admin truncation flow)."""
    return {
        "message_id": message_id,
        "kind": "delete",
        "missing_number": missing,
        "known_good": missing - 1 if known_good is None else known_good,
        "known_good_message_id": known_good_message_id,
        "known_good_author": known_good_author,
    }


def make_edit_notice(message_id=900, missing=2, offender_message_id=2, offender_id=101, **extra):
    """A stored edit-kind repair notice; *extra* overrides any field."""
    notice = {
        "message_id": message_id,
        "kind": "edit",
        "missing_number": missing,
        "known_good": missing - 1,
        "known_good_message_id": None,
        "known_good_author": None,
        "offender_message_id": offender_message_id,
        "offender_id": offender_id,
    }
    notice.update(extra)
    return notice


def make_edit_payload(channel_id, message_id):
    payload = MagicMock()
    payload.channel_id = channel_id
    payload.message_id = message_id
    return payload


def _interaction_for(channel, user_id=200, *, manage_messages=True):
    interaction = MagicMock()
    interaction.channel = channel
    interaction.guild = channel.guild
    interaction.message = MagicMock(id=900)
    user = MagicMock()
    user.id = user_id
    interaction.user = user
    perms = discord.Permissions.none()
    perms.update(manage_messages=manage_messages)
    channel.permissions_for.return_value = perms
    interaction.response = MagicMock(send_message=AsyncMock(), defer=AsyncMock())
    interaction.followup = MagicMock(send=AsyncMock())
    return interaction


def _scan_channel(channel, records):
    """Attach a whole-log history over *records* (message mocks) to *channel*.

    Returns the messages so tests can wire ``fetch_message`` to them.
    """
    messages = [
        make_message(
            channel,
            r.content,
            r.author_id,
            r.message_id,
            bot=r.is_bot,
            webhook=r.webhook_id,
            created_at=r.created_at,
            pinned=r.pinned,
        )
        for r in records
    ]
    channel.history = MagicMock(return_value=async_iter(messages))
    channel.delete_messages = AsyncMock()
    return messages


def _real_history_channel(channel, records):
    """Attach a history that resolves ``after.id`` like discord.py does.

    discord.py's ``_after_strategy`` starts with ``after_id = after.id if
    after else None`` and the ``after`` parameter only accepts a Snowflake
    (something with an ``.id``) or a datetime. This mock keeps that shape, so
    a bare int passed as ``after`` fails here exactly like it does in the real
    library.
    """
    messages = [
        make_message(
            channel,
            r.content,
            r.author_id,
            r.message_id,
            bot=r.is_bot,
            webhook=r.webhook_id,
            created_at=r.created_at,
            pinned=r.pinned,
        )
        for r in records
    ]

    def history(*, limit, after, oldest_first):
        after_id = after.id if after else None

        async def gen():
            for message in messages:
                if after_id is None or message.id > after_id:
                    yield message

        return gen()

    channel.history = MagicMock(side_effect=history)
    channel.delete_messages = AsyncMock()


def _recency_channel(channel, records):
    """Attach a history that resolves most-recent-first like discord.py.

    ``history(limit=1, oldest_first=False)`` must yield the newest message
    first; ``oldest_first=True`` yields records oldest first.
    """
    messages = [make_message(channel, r.content, r.author_id, r.message_id) for r in records]

    def history(*, limit=None, after=None, oldest_first=None):
        seq = sorted(messages, key=lambda m: m.id)
        if not oldest_first:
            seq = list(reversed(seq))
        return async_iter(seq[:limit])

    channel.history = MagicMock(side_effect=history)


async def _failing_history(messages, error_after):
    """Yield *messages*, then raise HTTPException once *error_after* came out."""
    seen = 0
    for message in messages:
        yield message
        seen += 1
        if seen >= error_after:
            raise discord.HTTPException(MagicMock(status=500), "mid-iteration failure")


def _wipe_channel(*, fail_history=False):
    """A channel for the wipe flow: young tail after the anchor (id 3).

    The anchor count message (id 3) resolves via ``fetch_message``; the tail
    read yields counts 4 and 5. ``fail_history=True`` makes the tail read die
    with an HTTPException.
    """
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = 1
    channel.mention = "<#1>"
    guild = MagicMock()
    guild.id = 10
    channel.guild = guild
    tail = [rec(4, "4", 100), rec(5, "5", 101)]
    if fail_history:
        channel.history = MagicMock(
            side_effect=discord.HTTPException(MagicMock(status=500), "tail read failed")
        )
    else:
        channel.history = MagicMock(
            return_value=async_iter(
                [make_message(channel, t.content, t.author_id, t.message_id) for t in tail]
            )
        )
    channel.delete_messages = AsyncMock()
    anchor = make_message(MagicMock(), "3", 101, 3)
    fetch_map(channel, {3: anchor})
    return channel


def _wipe_state(*, kind="delete"):
    """The state a wipe test starts from: counts 1-5, repair notice on 3."""
    notice = (
        make_delete_notice(900, 3, known_good=3, known_good_message_id=3, known_good_author=101)
        if kind == "delete"
        else make_edit_notice(
            900,
            3,
            offender_message_id=3,
            offender_id=100,
            known_good=3,
            known_good_message_id=3,
            known_good_author=101,
        )
    )
    return dict(current=5, last_message_id=5, ledger={i: i for i in range(1, 6)}, notice=notice)

    return dict(
        current=5,
        last_message_id=5,
        ledger={1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
        notice=notice,
    )


async def _ctx_for(channel):
    ctx = MagicMock()
    ctx.channel = channel
    # commands that post a reply and edit it as they work (setchannel's
    # validation) need a real message back from send
    ctx.send = AsyncMock(return_value=make_message(channel, "reply", 999, 500, bot=True))
    ctx.message = make_message(channel, "!count allowsame", 100, 50)
    return ctx


def final_reply(ctx):
    """The text the command's reply shows last: its last edit, else the send."""
    edits = ctx.send.return_value.edit.await_args_list
    return edits[-1].kwargs["content"] if edits else ctx.send.await_args.args[0]


def rec(message_id, content, author_id, **kw):
    """A :class:`Record` in the compact ``rec(id, content, author)`` form."""
    return Record(message_id=message_id, content=content, author_id=author_id, **kw)


async def seed_upto(cog, channel, upto, *, last_author=None, last_message_id=None, **extra):
    """Seed the checkpoint with counts 1..*upto* (message id == count)."""
    await seed(
        cog,
        channel,
        current=upto,
        last_author=last_author,
        last_message_id=last_message_id,
        ledger={i: i for i in range(1, upto + 1)},
        **extra,
    )


def standup_notice(channel, *, message_id=999):
    """Wire *channel* so the next ``send`` is a captured bot notice; returns it."""
    notice = make_message(channel, "notice", author_id=999, message_id=message_id, bot=True)
    channel.send = AsyncMock(return_value=notice)
    return notice


def fetch_none(channel):
    """Fetching any message in *channel* finds nothing (deleted or unreadable)."""
    channel.fetch_message = AsyncMock(return_value=None)


def fetch_map(channel, by_id):
    """Resolve ``fetch_message`` in *channel* from a {message_id: message} mapping."""
    channel.fetch_message = AsyncMock(side_effect=lambda mid: by_id.get(mid))


# record building


def test_record_from_message_detects_extra_components():
    cog = Countegrity(make_bot())
    plain = make_message(MagicMock(), "42")
    assert cog._record_from_message(plain).has_extra_components is False
    assert cog._record_from_message(plain).content == "42"
    fancy = make_message(MagicMock(), "42", extra=True)
    assert cog._record_from_message(fancy).has_extra_components is True


def test_record_from_message_webhook():
    cog = Countegrity(make_bot())
    record = cog._record_from_message(make_message(MagicMock(), "5", webhook=7))
    assert record.webhook_id == 7


# live handling


async def test_live_accepts_sequence_and_persists(cc):
    cog, channel = cc
    await cog._handle_message(make_message(channel, "1", 100, 1))
    await cog._handle_message(make_message(channel, "2", 101, 2))
    state = await cog._get_state(channel)
    assert state["current"] == 2
    assert state["last_author"] == 101
    assert state["last_message_id"] == 2
    assert state["ledger"] == {"1": 1, "2": 2}


@pytest.mark.parametrize(
    ("content", "author_id", "extra"),
    [
        ("3", 101, False),  # gap jump
        ("2", 100, False),  # same author
        ("2", 101, True),  # extra components
        ("lol", 101, False),  # not a count
        ("007", 101, False),  # zero-padding
        (" 2", 101, False),  # leading whitespace
        ("2 ", 101, False),  # trailing whitespace
    ],
)
async def test_live_violation_deleted(cc, content, author_id, extra):
    cog, channel = cc
    await cog._handle_message(make_message(channel, "1", 100, 1))
    bad = make_message(channel, content, author_id, 2, extra=extra)
    await cog._handle_message(bad)
    bad.delete.assert_awaited_once()
    state = await cog._get_state(channel)
    assert state["current"] == 1  # nothing past the valid first count


async def test_live_allows_same_author_up_to_the_limit(cc):
    cog, channel = cc
    await seed(cog, channel, allow_same_before=3)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    second = make_message(channel, "2", 100, 2)
    await cog._handle_message(second)
    second.delete.assert_not_awaited()
    third = make_message(channel, "3", 100, 3)  # at the limit: accepted
    await cog._handle_message(third)
    third.delete.assert_not_awaited()
    fourth = make_message(channel, "4", 100, 4)  # past the limit: deleted
    await cog._handle_message(fourth)
    fourth.delete.assert_awaited_once()
    state = await cog._get_state(channel)
    assert state["current"] == 3
    assert state["last_author"] == 100
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3}


async def test_live_bot_and_webhook_untouched(cc):
    cog, channel = cc
    bot_message = make_message(channel, "1", 100, 1, bot=True)
    webhook_message = make_message(channel, "2", 101, 2, webhook=9)
    await cog._handle_message(bot_message)
    await cog._handle_message(webhook_message)
    bot_message.delete.assert_not_awaited()
    webhook_message.delete.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["current"] == 0


async def test_live_blocks_all_messages_while_repair_pending(cc):
    # a pending repair notice freezes the channel: the notice is the most
    # recent message, so every other message is deleted on arrival, and
    # nothing advances the ledger or arms a break notice
    cog, channel = cc
    await seed_upto(cog, channel, 3, notice=make_delete_notice(900, 2))
    valid = make_message(channel, "4", 101, 4)
    await cog._handle_message(valid)
    valid.delete.assert_awaited_once()  # counts are blocked, not accepted
    chatter = make_message(channel, "lol", 102, 5)
    await cog._handle_message(chatter)
    chatter.delete.assert_awaited_once()
    channel.send.assert_not_awaited()  # no break notice: the last message stays the notice
    assert cog._catch_ups == {}  # and no catch-up is armed either
    state = await cog._get_state(channel)
    assert state["current"] == 3  # the ledger did not move
    assert state["notice"]["missing_number"] == 2  # still pending


async def test_live_break_notice_mentions_the_offender(cc):
    # the author of a deleted violating message is the offender: the notice
    # names them, and only they are pingable
    cog, channel = cc
    notice = standup_notice(channel)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    offending = make_message(channel, "3", 101, 2)  # gap jump
    await cog._handle_message(offending)
    offending.delete.assert_awaited_once()
    text = channel.send.await_args.args[0]
    assert "<@101>" in text
    assert "Next count: 2" in text
    mentions = channel.send.await_args.kwargs["allowed_mentions"]
    assert mention_ids(mentions) == [101]


async def test_live_same_author_notice_mentions_the_offender(cc):
    cog, channel = cc
    notice = standup_notice(channel)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    repeat = make_message(channel, "2", 100, 2)  # same author
    await cog._handle_message(repeat)
    text = channel.send.await_args.args[0]
    assert "<@100>" in text
    assert "you counted last time" in text


async def test_live_notice_coalesce_updates_the_mention(cc):
    # a burst of breaks by different users edits the standing notice: the
    # newest offender's mention and ping policy replace the previous one
    cog, channel = cc
    notice = standup_notice(channel)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    await cog._handle_message(make_message(channel, "3", 101, 2))
    assert mention_ids(channel.send.await_args.kwargs["allowed_mentions"]) == [101]
    await cog._handle_message(make_message(channel, "5", 102, 3))  # still inside cooldown
    mentions = notice.edit.await_args.kwargs["allowed_mentions"]
    assert mention_ids(mentions) == [102]
    assert "<@102>" in notice.edit.await_args.kwargs["content"]
    assert "<@101>" not in notice.edit.await_args.kwargs["content"]


def test_allowed_mentions_for_uses_snowflakes():
    """Regression: notice mention allowlists must hold Snowflakes, not raw ids.

    ``AllowedMentions.to_dict()`` resolves ``user.id`` for every entry; raw
    author ids made every offender notice crash with ``AttributeError: 'int'
    object has no attribute 'id'`` the moment the real send path built the
    payload. The allowlist in the payload is what Discord actually receives.
    """
    cog = Countegrity(make_bot())
    mentions = cog._allowed_mentions_for((101, 102))
    assert mention_ids(mentions) == [101, 102]
    assert all(isinstance(u, discord.Object) for u in mentions.users)
    assert mentions.to_dict()["users"] == [101, 102]
    # without offenders nothing is pingable: no users key reaches the API
    assert "users" not in cog._allowed_mentions_for(None).to_dict()


# bot self-deletion: notices expire after the TTL, or are cleared earlier


async def test_live_notice_deleted_after_ttl(cc):
    cog, channel = cc
    cog.tuning = replace(cog.tuning, bot_message_ttl_seconds=0.0)
    notice = standup_notice(channel)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    await cog._handle_message(make_message(channel, "3", 101, 2))  # gap: notice posted
    task = cog._notice_cleanup_tasks[channel.id]
    await task
    notice.delete.assert_awaited_once()
    assert cog._live_notices == {}
    assert cog._notice_cleanup_tasks == {}


async def test_live_notice_cleanup_rescheduled_when_coalesced(cc):
    # a second break inside the cooldown edits the standing notice and re-arms
    # its deletion timer; the first timer is cancelled and never deletes
    cog, channel = cc
    cog.tuning = replace(cog.tuning, bot_message_ttl_seconds=0.05)
    notice = standup_notice(channel)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    await cog._handle_message(make_message(channel, "3", 101, 2))
    first_task = cog._notice_cleanup_tasks[channel.id]
    await cog._handle_message(make_message(channel, "5", 102, 3))  # still inside cooldown
    second_task = cog._notice_cleanup_tasks[channel.id]
    assert second_task is not first_task
    await asyncio.sleep(0.15)  # let the re-armed timer fire
    notice.edit.assert_awaited_once()
    notice.delete.assert_awaited_once()
    assert first_task.done()  # superseded timer retired without deleting
    assert cog._live_notices == {}
    assert cog._notice_cleanup_tasks == {}


async def test_live_notice_cleared_by_valid_count_cancels_timer(cc):
    cog, channel = cc
    notice = standup_notice(channel)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    await cog._handle_message(make_message(channel, "3", 101, 2))  # gap: notice posted
    pending = cog._notice_cleanup_tasks[channel.id]
    await cog._handle_message(make_message(channel, "2", 101, 3))  # valid count resumes
    notice.delete.assert_awaited_once()
    assert cog._live_notices == {}
    assert cog._notice_cleanup_tasks == {}
    await asyncio.sleep(0)
    assert pending.done()  # timer retired early when the standalone clear fired


# break notice copy


def test_break_notice_texts_mention_the_offender_and_have_no_em_dash():
    cog = Countegrity(make_bot())
    texts = [
        cog._break_notice_text(MagicMock(kind=NOT_A_COUNT, expected=2), offender_id=101),
        cog._break_notice_text(MagicMock(kind=SAME_AUTHOR, expected=2), offender_id=101),
        cog._break_notice_text(MagicMock(kind=GAP_JUMP, number=9, expected=2), offender_id=101),
        cog._break_notice_text(MagicMock(kind=DUPLICATE, number=9, expected=2), offender_id=101),
        cog._break_notice_text(
            MagicMock(kind=EXTRA_COMPONENTS, number=2, expected=2), offender_id=101
        ),
    ]
    assert all("—" not in text for text in texts)
    assert all("<@101>" in text for text in texts)  # the offender is named
    assert all("Next count: 2" in text for text in texts)


def test_edit_notice_text_jump_links_the_violating_message():
    # the message reference in an edit repair notice is a masked jump link to
    # the offending message, so the author clicks straight back to it
    channel, _guild = make_channel()  # channel id 1, guild id 10
    cog = Countegrity(make_bot())
    text = cog._edit_notice_text(channel, 3, 2, offender_id=101, offender_message_id=7)
    assert "[the message that counts 3](https://discord.com/channels/10/1/7)" in text
    assert "<@101>" in text
    assert "edit that message back to `3`" in text.lower()


def test_edit_notice_text_without_message_id_has_no_link():
    # defensive: a stored notice without a message id still produces readable
    # copy (plain phrase, no broken markdown)
    channel, _guild = make_channel()
    cog = Countegrity(make_bot())
    text = cog._edit_notice_text(channel, 3, 2, offender_id=101)
    assert "https://discord.com" not in text
    assert "[the message that counts 3]" not in text
    assert "the message that counts 3" in text


def test_edited_tip_notice_text_names_the_editor():
    # auto-enforced edited-tip deletion: the transient notice follows the
    # break-notice shape (who, what happened, next count)
    cog = Countegrity(make_bot())
    text = cog._edited_tip_notice_text(5, offender_id=102)
    assert "<@102>" in text
    assert "the message that counts 5 no longer reads as 5" in text
    assert "deleted" in text
    assert "Next count: 5" in text


def test_wipe_view_custom_id_is_stable():
    view = WipeConfirmationView(cog=MagicMock())
    assert view.children[0].custom_id == "countegrity:wipe"
    assert view.timeout is None


def test_end_user_data_statement_is_single_sourced_from_info_json():
    expected = json.loads(
        (Path(countegrity.__file__).parent / "info.json").read_text(encoding="utf-8")
    )["end_user_data_statement"]
    assert countegrity.__red_end_user_data_statement__ == expected


# permissions


def test_missing_permissions_lists_all_four():
    channel, _guild = make_channel()
    channel.permissions_for.return_value = discord.Permissions.none()
    cog = Countegrity(make_bot())
    missing = cog._missing_permissions(channel)
    assert missing == [
        "View Channel",
        "Send Messages",
        "Read Message History",
        "Manage Messages",
    ]


def test_missing_permissions_empty_when_allowed():
    channel, _guild = make_channel()
    perms = discord.Permissions.none()
    perms.update(
        view_channel=True,
        send_messages=True,
        read_message_history=True,
        manage_messages=True,
    )
    channel.permissions_for.return_value = perms
    cog = Countegrity(make_bot())
    assert cog._missing_permissions(channel) == []


# full scan: enforcement, persistence, hole detection


# sweep: the sectioned whole-log audit (tail fold + rolling rotation)

# The sweep is the replacement for the old daily whole-log scan: the log is
# re-derived in bounded numeric sections (AUDIT_SECTION_SIZE counts each),
# newest first, on a rolling daily rotation. Each section replays against the
# checkpoint prefix, so it verifies in isolation and idempotently; the tests
# below drive `_audit_channel` (a full pass) on channels small enough to fit
# in one section, and shrink AUDIT_SECTION_SIZE via Tuning for multi-section walks.


async def test_sweep_persists_derived_state(cc):
    cog, channel = cc
    records = [rec(i, str(i), 100 + (i % 2)) for i in range(1, 6)]
    _scan_channel(channel, records)
    await seed_upto(cog, channel, 5)  # the checkpoint keys the sweep
    await cog._audit_channel(channel)
    state = await cog._get_state(channel)
    assert state["current"] == 5
    assert state["last_author"] == 101
    assert state["last_message_id"] == 5
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
    assert state["last_full_scan"] is not None  # one section covered the rotation


async def test_sweep_deletes_leftover_violations(cc):
    cog, channel = cc
    _scan_channel(channel, [rec(1, "1", 100), rec(2, "lol", 101), rec(3, "3", 100)])
    await seed(cog, channel, current=1, ledger={1: 1})
    await cog._audit_channel(channel)
    # violation ids 2 ("lol") and 3 (unanchored gap) were bulk-deleted
    channel.delete_messages.assert_awaited_once()
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {2, 3}
    state = await cog._get_state(channel)
    # 2 was never counted, so the derived sequence stops at 1
    assert state["current"] == 1


async def test_sweep_respects_same_author_limit(cc):
    # one person counted 1,2,3 with the limit at 3: a strict replay would see
    # repeats, derive nothing past 1, and raise a false breach. The section
    # must replay with the same limit so the log stays consistent.
    cog, channel = cc
    _scan_channel(channel, [rec(1, "1", 100), rec(2, "2", 100), rec(3, "3", 100)])
    await seed(cog, channel, current=3, ledger={1: 1, 2: 2, 3: 3}, allow_same_before=3)
    await cog._audit_channel(channel)
    channel.send.assert_not_awaited()  # no false repair notice
    channel.delete_messages.assert_not_awaited()  # counts stay
    state = await cog._get_state(channel)
    assert state["current"] == 3
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3}
    assert state["allow_same_before"] == 3


async def test_sweep_enforces_lock_past_the_limit(cc):
    # limit 3, but the log has a same-author repeat landing on 4: the section
    # derives 1..3 and flags 4 (backs no ledger entry), so it is deleted. No
    # breach: the sequence simply pauses at 3.
    cog, channel = cc
    _scan_channel(
        channel, [rec(1, "1", 100), rec(2, "2", 100), rec(3, "3", 100), rec(4, "4", 100)]
    )
    await seed(cog, channel, current=3, ledger={1: 1, 2: 2, 3: 3}, allow_same_before=3)
    await cog._audit_channel(channel)
    channel.delete_messages.assert_awaited_once()
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {4}
    state = await cog._get_state(channel)
    assert state["current"] == 3
    assert state["notice"] is None


async def test_sweep_passes_snowflakes_to_delete_messages(cc):
    """Regression: delete_messages resolves m.id per item, so raw ints crash
    the sweep.

    The real discord.py channel.delete_messages builds ``[m.id for m in
    messages]``; passing the plain message ids used to raise
    ``AttributeError: 'int' object has no attribute 'id'`` and abort the whole
    daily pass. The cog must hand it Snowflakes (discord.Object).
    """
    cog, channel = cc

    def real_delete_messages(messages):
        return [m.id for m in messages]  # same shape as discord.py's implementation

    _scan_channel(channel, [rec(1, "1", 100), rec(2, "lol", 101), rec(3, "3", 100)])
    channel.delete_messages = AsyncMock(side_effect=real_delete_messages)
    await seed(cog, channel, current=1, ledger={1: 1})
    await cog._audit_channel(channel)
    items = channel.delete_messages.await_args.args[0]
    # every item must carry a .id (i.e. be a Snowflake, not a bare int)
    assert {m.id for m in items} == {2, 3}
    assert all(isinstance(m, discord.abc.Snowflake) for m in items)


@pytest.mark.parametrize(
    ("records", "deleted"),
    [
        # count 2's message (id 20) is gone: nothing to auto-delete, only the notice
        ([(10, "1", 100), (30, "3", 101)], None),
        # ...plus a stray "lol" (id 25) backing no ledger entry: it is cleaned anyway
        ([(10, "1", 100), (25, "lol", 101), (30, "3", 100)], {25}),
        # ...plus a reposted duplicate (id 40): cleaned; count 3 stays for the wipe
        ([(10, "1", 100), (30, "3", 101), (40, "1", 100)], {40}),
    ],
)
async def test_sweep_hole_enforcement(cc, records, deleted):
    # ledger 1-3 was counted; count 2's message is gone from the log. The
    # repair notice is posted and recorded, never pinned (its position as the
    # channel's most recent message is what keeps it visible).
    cog, channel = cc
    _scan_channel(channel, [rec(*r) for r in records])
    channel.send = AsyncMock(return_value=MagicMock(id=900, pin=AsyncMock(), edit=AsyncMock()))
    fetch_none(channel)
    await seed(cog, channel, current=3, ledger={1: 10, 2: 20, 3: 30})
    await cog._audit_channel(channel)
    channel.send.assert_awaited_once()
    channel.send.return_value.pin.assert_not_awaited()
    if deleted:
        channel.delete_messages.assert_awaited_once()
        assert {m.id for m in channel.delete_messages.await_args.args[0]} == deleted
    else:
        # count 3 backs a ledger entry: held for the wipe, never auto-deleted
        channel.delete_messages.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["notice"]["missing_number"] == 2
    assert state["notice"]["known_good"] == 1
    assert state["notice"]["message_id"] == 900
    assert state["current"] == 3  # the wipe is admin-gated: state not rolled back


async def test_sweep_deletes_edited_tip_and_rolls_back(cc):
    # an edited tip no longer reads as its count: auto-enforcement deletes
    # the broken message and the checkpoint rolls back, with the same
    # transient notice as other automatic enforcement, naming the editor
    cog, channel = cc
    messages = _scan_channel(
        channel,
        [rec(10, "1", 100), rec(20, "2", 101), rec(30, "3", 100), rec(40, "lol", 101)],
    )
    channel.send = AsyncMock(return_value=MagicMock(id=900, pin=AsyncMock(), edit=AsyncMock()))
    fetch_map(channel, {m.id: m for m in messages})
    await seed(cog, channel, current=4, ledger={1: 10, 2: 20, 3: 30, 4: 40})
    await cog._audit_channel(channel)
    messages[-1].delete.assert_awaited_once()  # the edited tip message was deleted
    text = channel.send.await_args.args[0]
    assert "<@101>" in text  # the user who edited the tip is named
    assert "no longer reads as 4" in text
    assert "Next count: 4" in text
    state = await cog._get_state(channel)
    assert state["notice"] is None  # the transient notice is not a repair
    assert state["current"] == 3  # rolled back
    assert state["ledger"] == {"1": 10, "2": 20, "3": 30}


async def test_sweep_edited_mid_count_stays_a_notice(cc):
    # an edited count below the tip is still reversible: its message stays
    # and the notice lets the author restore it (or an admin truncate)
    cog, channel = cc
    messages = _scan_channel(
        channel,
        [rec(10, "1", 100), rec(20, "lol", 101), rec(30, "3", 100), rec(40, "4", 101)],
    )
    notice = standup_notice(channel, message_id=900)
    fetch_map(channel, {m.id: m for m in messages})
    await seed(cog, channel, current=4, ledger={1: 10, 2: 20, 3: 30, 4: 40})
    await cog._audit_channel(channel)
    messages[1].delete.assert_not_awaited()  # held: the author may restore it
    state = await cog._get_state(channel)
    assert state["notice"]["kind"] == "edit"
    assert state["notice"]["missing_number"] == 2
    assert state["notice"]["offender_message_id"] == 20
    assert state["current"] == 4  # not rolled back


async def test_sweep_rolls_back_deleted_tip(cc):
    # the newest recorded count is gone from the log: the sweep rolls the
    # checkpoint back to the derivation instead of raising a notice
    cog, channel = cc
    _scan_channel(channel, [rec(10, "1", 100), rec(20, "2", 101), rec(30, "3", 100)])
    channel.send = AsyncMock(return_value=MagicMock(id=900, pin=AsyncMock(), edit=AsyncMock()))
    fetch_none(channel)
    await seed(cog, channel, current=4, ledger={1: 10, 2: 20, 3: 30, 4: 40})
    await cog._audit_channel(channel)
    channel.send.assert_not_awaited()  # no repair notice
    state = await cog._get_state(channel)
    assert state["current"] == 3
    assert state["last_author"] == 100
    assert state["ledger"] == {"1": 10, "2": 20, "3": 30}
    assert state["notice"] is None
    assert state["last_full_scan"] is not None


async def test_sweep_tip_deletion_cleans_unrecorded_tail(cc):
    # the tip was deleted while offline and the channel moved on: the later
    # counts back no recorded entry, so the sweep cleans them and still rolls
    # the checkpoint back — no recovery needed
    cog, channel = cc
    _scan_channel(
        channel,
        [
            rec(10, "1", 100),
            rec(20, "2", 101),
            rec(50, "4", 101),
            rec(60, "5", 100),
        ],
    )
    channel.send = AsyncMock(return_value=MagicMock(id=900, pin=AsyncMock(), edit=AsyncMock()))
    fetch_none(channel)
    await seed(cog, channel, current=3, ledger={1: 10, 2: 20, 3: 30})
    await cog._audit_channel(channel)
    channel.delete_messages.assert_awaited_once()
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {50, 60}
    channel.send.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["current"] == 2
    assert state["ledger"] == {"1": 10, "2": 20}
    assert state["notice"] is None


async def test_sweep_sweeps_stale_bot_messages(cc):
    # the audit also prunes the bot's own output: old rejection notices and
    # command replies go away, fresh ones and pinned messages stay
    cog, channel = cc
    cog.bot.user = MagicMock(id=999)
    now = datetime.now(timezone.utc)
    records = [
        rec(1, "1", 100, created_at=now - timedelta(hours=2)),
        rec(2, "old reply", 999, is_bot=True, created_at=now - timedelta(hours=1)),
        rec(3, "2", 101, created_at=now - timedelta(hours=2)),
        rec(4, "fresh notice", 999, is_bot=True, created_at=now - timedelta(seconds=10)),
        rec(5, "pinned note", 999, is_bot=True, pinned=True, created_at=now - timedelta(hours=1)),
    ]
    _scan_channel(channel, records)
    await seed(cog, channel, current=2, ledger={1: 1, 2: 3})
    await cog._audit_channel(channel)
    channel.delete_messages.assert_awaited_once()
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {2}
    state = await cog._get_state(channel)
    assert state["current"] == 2  # the sweep never disturbs the sequence/counts
    assert state["ledger"] == {"1": 1, "2": 3}


async def test_truncated_sweep_touches_nothing(cc):
    # a pass whose read truncates drives nothing: the span's own records are
    # read whatever the budget, so the truncation here comes from the traffic
    # *above* it (read_pages=0 leaves the cap for those at zero)
    cog, channel = cc
    _scan_channel(channel, [rec(1, "1", 100), rec(2, "2", 101), rec(50, "spam", 999, is_bot=True)])
    channel.send = AsyncMock(return_value=MagicMock(id=900, pin=AsyncMock()))
    fetch_none(channel)
    await seed_upto(cog, channel, 2)
    await cog._audit_channel(channel, read_pages=0)
    state = await cog._get_state(channel)
    assert state["current"] == 2
    assert state["notice"] is None
    channel.send.assert_not_awaited()


async def test_truncated_sweep_still_respects_the_deletion_gate(cc):
    # a partial pass flags a recorded count (id 30) as out of place; it backs
    # a ledger entry, so even a truncated sweep must not delete it. Truncation
    # comes from the traffic above the span (the span's own records are read
    # whatever the budget): the cap is one page and the tail holds more bot
    # messages than that, so the read truncates.
    cog, channel = cc
    records = [rec(30, "3", 101)]
    records += [rec(100 + i, "spam", 999, is_bot=True) for i in range(150)]
    _scan_channel(channel, records)
    await seed(cog, channel, current=3, ledger={1: 10, 2: 20, 3: 30})
    await cog._audit_channel(channel, read_pages=1)  # cap 100: the tail truncates
    channel.delete_messages.assert_not_awaited()


async def test_sweep_read_error_is_treated_as_truncation(cc):
    # persisted 1..10 plus a stray "lol" (id 2); the history read dies after 4
    # records. An error mid-read must behave like a truncated pass: clean
    # unreferenced violations, but never raise a repair notice or move the
    # checkpoint (a partial read must not be mistaken for a full one).
    cog, channel = cc
    records = [
        rec(1101, "1", 100),
        rec(2000, "lol", 101),
        rec(1103, "3", 100),
        rec(1104, "4", 101),
    ]
    messages = [make_message(channel, r.content, r.author_id, r.message_id) for r in records]
    channel.history = MagicMock(return_value=_failing_history(messages, error_after=4))
    channel.delete_messages = AsyncMock()
    fetch_none(channel)
    channel.send = AsyncMock(return_value=MagicMock(id=900, pin=AsyncMock()))
    await seed(cog, channel, current=10, ledger={i: 1100 + i for i in range(1, 11)})
    await cog._audit_channel(channel, read_pages=1)
    # the unreferenced "lol" was cleaned...
    channel.delete_messages.assert_awaited_once()
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {2000}
    # ...but no false breach: no notice, checkpoint untouched
    channel.send.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["notice"] is None
    assert state["current"] == 10


# sweep walk: newest-first sections, freshness skips, the tail drain


async def test_sweep_walks_newest_first_and_rotates(cc):
    # With tiny sections the sweep walks the log top-down: the newest section
    # is verified first, then the one below it, and once number 1 is covered
    # the rotation completes (stamping the last full scan) and restarts.
    cog, channel = cc
    cog.tuning = replace(cog.tuning, audit_section_size=2)
    messages = [
        make_message(channel, "1", 100, 10),
        make_message(channel, "2", 101, 20),
        make_message(channel, "3", 100, 30),
        make_message(channel, "4", 101, 40),
    ]
    _real_history_channel(
        channel, [rec(10, "1", 100), rec(20, "2", 101), rec(30, "3", 100), rec(40, "4", 101)]
    )
    fetch_map(channel, {m.id: m for m in messages})
    await seed(cog, channel, current=4, ledger={1: 10, 2: 20, 3: 30, 4: 40})
    await cog._audit_channel(channel)
    state = await cog._get_state(channel)
    # the newest section [3..4] was swept first; the walk pauses below it
    assert state["audit"]["next_top"] == 2
    assert state["current"] == 4
    assert state["last_full_scan"] is None  # rotation not complete yet
    channel.delete_messages.assert_not_awaited()
    # second pass sweeps the bottom section [1..2], completing the rotation
    await cog._audit_channel(channel)
    state = await cog._get_state(channel)
    assert state["last_full_scan"] is not None
    assert state["ledger"] == {"1": 10, "2": 20, "3": 30, "4": 40}


async def test_sweep_skips_fresh_sections(cc):
    # a section verified since the last gateway gap is provably unchanged
    # (live edits/deletes are handled on arrival; everything else needs a
    # gap): the walk advances past it without re-reading a single record
    cog, channel = cc
    _real_history_channel(channel, [rec(1, "1", 100), rec(2, "2", 101)])
    await seed_upto(cog, channel, 2)
    await cog._audit_channel(channel)  # verifies the whole (one-section) log
    assert channel.history.call_count == 1
    await cog._audit_channel(channel)
    # pass 2: one empty tail-drain read, and the fresh section is skipped
    assert channel.history.call_count == 2
    state = await cog._get_state(channel)
    assert state["current"] == 2
    assert state["ledger"] == {"1": 1, "2": 2}


async def test_sweep_skip_does_not_renew_freshness(cc, monkeypatch):
    # a skip of a still-fresh section must not re-stamp it: the stamp stays
    # at the last real verification, so the whole log is still re-derived on
    # a daily basis even when the rotation is faster than the freshness
    # window (the exact case the daily guarantee exists for)
    cog, channel = cc
    now = datetime.now(timezone.utc)
    stamps = iter((now - timedelta(minutes=m)).isoformat() for m in range(10))
    monkeypatch.setattr("countegrity.countegrity._now_iso", lambda: next(stamps))
    cog._last_gap_ended_at = (now - timedelta(hours=30)).isoformat()
    _real_history_channel(channel, [rec(1, "1", 100), rec(2, "2", 101)])
    await seed_upto(cog, channel, 2)
    await cog._audit_channel(channel)  # real verification (one-section rotation)
    state = await cog._get_state(channel)
    stamp = state["audit"]["sections"]["0"]
    assert stamp == now.isoformat()
    await cog._audit_channel(channel)  # still fresh: skipped, not re-read
    assert channel.history.call_count == 2  # drain read only, no section read
    state = await cog._get_state(channel)
    # the skip must not have renewed the stamp: the window still expires on
    # the verification's schedule, so a fast rotation re-derives daily too
    assert state["audit"]["sections"]["0"] == stamp
    # once that window has passed (an old, post-gap stamp) the section is
    # re-derived again even though it was skipped in between
    state["audit"]["sections"]["0"] = (now - timedelta(hours=25)).isoformat()
    await cog._save_state(channel, state)
    await cog._audit_channel(channel)
    assert channel.history.call_count == 4  # drain read + expired section re-read


async def test_sweep_reverifies_after_gateway_gap(cc):
    # a gateway gap means the cog may have missed events at any depth, so
    # every section becomes stale again and is re-read even if it was fresh
    cog, channel = cc
    _real_history_channel(channel, [rec(1, "1", 100), rec(2, "2", 101)])
    await seed_upto(cog, channel, 2)
    await cog._audit_channel(channel)
    assert channel.history.call_count == 1
    cog._last_gap_ended_at = "2999-01-01T00:00:00+00:00"  # simulated outage
    await cog._audit_channel(channel)
    # stale again: the section is re-derived from scratch (drain + section read)
    assert channel.history.call_count == 3
    state = await cog._get_state(channel)
    assert state["current"] == 2
    assert state["ledger"] == {"1": 1, "2": 2}


async def test_sweep_reverifies_after_freshness_expiry(cc):
    # even with no gateway gap, a section older than the freshness window is
    # re-derived: the daily guarantee never depends on gaps alone
    cog, channel = cc
    cog.tuning = replace(cog.tuning, audit_freshness_hours=0)
    _real_history_channel(channel, [rec(1, "1", 100), rec(2, "2", 101)])
    await seed_upto(cog, channel, 2)
    await cog._audit_channel(channel)
    assert channel.history.call_count == 1
    await cog._audit_channel(channel)
    assert channel.history.call_count == 3  # drain read + expired section re-read


async def test_gateway_gap_makes_everything_stale(cc):
    # the disconnect/connect listeners drive the same threshold the sweep
    # compares against; closing a gap re-opens all sections for re-audit
    cog, channel = cc
    _real_history_channel(channel, [rec(1, "1", 100), rec(2, "2", 101)])
    await seed_upto(cog, channel, 2)
    await cog._audit_channel(channel)
    assert channel.history.call_count == 1
    await cog.on_gateway_disconnect()
    await cog.on_gateway_ready()  # either ready-ish event closes the gap
    await cog._audit_channel(channel)
    assert channel.history.call_count == 3  # gap closed: the section is stale again


async def test_sweep_anchor_missing_raises_notice(cc):
    # the count right below the next section is gone: a genuine hole that
    # must be repaired before the sweep can cross it (not a silent skip)
    cog, channel = cc
    cog.tuning = replace(cog.tuning, audit_section_size=2)
    _scan_channel(
        channel, [rec(10, "1", 100), rec(20, "2", 101), rec(30, "3", 100), rec(40, "4", 101)]
    )
    channel.send = AsyncMock(return_value=MagicMock(id=900, pin=AsyncMock(), edit=AsyncMock()))
    fetch_none(channel)  # including the anchor message (id 20)
    await seed(cog, channel, current=4, ledger={1: 10, 2: 20, 3: 30, 4: 40})
    await cog._audit_channel(channel)
    channel.send.assert_awaited_once()
    state = await cog._get_state(channel)
    assert state["notice"]["missing_number"] == 2
    assert state["notice"]["known_good"] == 1
    # nothing was swept or written: the walk is parked until the repair
    assert state.get("audit") is None
    channel.delete_messages.assert_not_awaited()


async def test_drain_folds_quiet_offline_backlog(cc):
    # the audit pass drains the tail even when no new message armed a
    # catch-up (the old daily pass only caught up traffic while the channel
    # stayed short enough to read in one pass): the ledger folds the gap
    cog, channel = cc
    _real_history_channel(
        channel,
        [rec(1, "1", 100), rec(2, "2", 101), rec(3, "3", 100), rec(4, "4", 101), rec(5, "5", 100)],
    )
    await seed_upto(cog, channel, 3, last_author=100, last_message_id=3)
    await cog._audit_channel(channel)
    state = await cog._get_state(channel)
    assert state["current"] == 5
    assert state["last_message_id"] == 5
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}


async def test_drain_folds_in_bounded_pages(cc):
    # a huge backlog is folded in bounded pages across passes, never in one
    # unbounded read: with a budget of two 100-message folds the drain makes
    # exactly two history calls, and the sweep's own capped read completes
    # the fold
    cog, channel = cc
    cog.tuning = replace(cog.tuning, catch_up_page_cap=1)
    _real_history_channel(channel, [rec(i, str(i), 100 + (i % 2)) for i in range(1, 254)])
    await seed_upto(cog, channel, 3, last_author=101, last_message_id=3)
    await cog._audit_channel(channel, drain_pages=2)
    # two bounded drain folds + one sweep section read
    assert channel.history.call_count == 3
    state = await cog._get_state(channel)
    assert state["current"] == 253
    assert state["last_message_id"] == 253
    assert state["ledger"]["253"] == 253
    assert state["ledger"]["1"] == 1


async def test_sweep_verifies_section_exactly_filling_the_read_cap(config_fr):
    # A dense section whose record count exactly equals the sweep's read cap
    # (section size == read_pages * 100, the production AUDIT_SECTION_SIZE ==
    # AUDIT_READ_PAGES * 100 shape) proves the read complete: the walk must
    # advance past it and finish the rotation, not park on a false truncation
    # that leaves deeper sections forever unverified.
    tuning = Tuning(audit_section_size=100)  # read_pages=1 => cap 100 == size
    channel, _guild = make_channel()
    messages = [make_message(channel, str(i), 100 + (i % 2), 1000 + i) for i in range(1, 201)]
    _real_history_channel(channel, [rec(1000 + i, str(i), 100 + (i % 2)) for i in range(1, 201)])
    fetch_map(channel, {m.id: m for m in messages})
    async with cog_with(config_fr, tuning=tuning) as cog:
        await seed(
            cog,
            channel,
            current=200,
            last_author=101,
            last_message_id=1200,
            ledger={i: 1000 + i for i in range(1, 201)},
        )
        # pass 1: the top section [101..200] is exactly 100 records: verified
        await cog._audit_channel(channel, read_pages=1)
        state = await cog._get_state(channel)
        assert state["audit"]["next_top"] == 100
        assert state["last_full_scan"] is None
        # pass 2: the bottom section [1..100] is exactly 100 records too:
        # the rotation completes
        await cog._audit_channel(channel, read_pages=1)
        state = await cog._get_state(channel)
        assert state["last_full_scan"] is not None
        assert state["ledger"] == {str(i): 1000 + i for i in range(1, 201)}


async def test_sweep_verifies_a_span_holding_extra_traffic(config_fr):
    # A span holding extra messages (here: a bot notice inside the [1..100]
    # span) is still verified: a section is audit_section_size *counts* wide
    # while the read budget is in *records*, so the span's own records are
    # read whatever the budget allows. Parking on that false truncation would
    # silently skip the whole-log re-derivation (finding 3 of
    # tests/test_golive_findings3.py).
    tuning = Tuning(audit_section_size=100)  # read_pages=1 => cap 100
    channel, _guild = make_channel()
    records = [rec(1500, "notice", 999, is_bot=True)]  # inside the [1..100] span
    records += [rec(2000 + i, str(i), 100 + (i % 2)) for i in range(1, 101)]  # 101 in span
    _real_history_channel(channel, records)
    async with cog_with(config_fr, tuning=tuning) as cog:
        await seed(
            cog,
            channel,
            current=100,
            last_author=101,
            last_message_id=2100,
            ledger={i: 2000 + i for i in range(1, 101)},
        )
        await cog._audit_channel(channel, read_pages=1)
        state = await cog._get_state(channel)
        assert state["audit"]["next_top"] == 0  # the span verified: rotation done
        assert state["last_full_scan"] is not None
        assert state["ledger"] == {str(i): 2000 + i for i in range(1, 101)}


async def test_sweep_stays_parked_when_the_tail_overflows_the_cap(config_fr):
    # The budget still bounds what lies *past* the span (the newer log, which
    # the tail drain owns): a read truncated above the span's top count must
    # not confirm the section or advance the walk past it.
    tuning = Tuning(audit_section_size=100)  # read_pages=1 => cap 100
    channel, _guild = make_channel()
    records = [rec(1500, "notice", 999, is_bot=True)]
    records += [rec(2000 + i, str(i), 100 + (i % 2)) for i in range(1, 101)]
    records += [rec(3000 + i, "spam", 999, is_bot=True) for i in range(150)]  # past the span
    _real_history_channel(channel, records)
    async with cog_with(config_fr, tuning=tuning) as cog:
        await seed(
            cog,
            channel,
            current=100,
            last_author=101,
            last_message_id=2100,
            ledger={i: 2000 + i for i in range(1, 101)},
        )
        await cog._audit_channel(channel, read_pages=1)
        state = await cog._get_state(channel)
        assert (state.get("audit") or {}).get("next_top") is None
        assert state["last_full_scan"] is None


async def test_sweep_hole_deep_in_long_channel_surfaces_notice(config_fr):
    # A recorded count at a deep section's top is gone (deleted while the bot
    # was offline) and the sections above it were already re-verified (a
    # freshness skip that never re-checks the missing anchor). The holed
    # section's read must terminate at the span's boundary -- the first user
    # count above it -- instead of chasing the newer log until the read cap
    # parks the walk forever: the hole surfaces no matter how long the
    # channel is.
    tuning = Tuning(audit_section_size=100)  # read_pages=1 => cap 100
    channel, _guild = make_channel()
    N = 300  # the holed [101..200] is deep below a long newer log [201..300]
    records = [rec(1000 + i, str(i), 100 + (i % 2)) for i in range(1, N + 1)]
    records = [r for r in records if r.message_id != 1000 + 200]  # count 200's message gone
    _real_history_channel(channel, records)
    # the section's anchor (count 100) resolves; count 200's message is gone
    fetch_map(channel, {1000 + 100: make_message(channel, "100", 100, 1000 + 100)})
    notice = standup_notice(channel)
    async with cog_with(config_fr, tuning=tuning) as cog:
        await seed(
            cog,
            channel,
            current=N,
            last_author=101,
            last_message_id=1000 + N,
            ledger={i: 1000 + i for i in range(1, N + 1)},
        )
        state = await cog._get_state(channel)
        state["audit"] = {"next_top": 200}  # the walk already passed [201..300]
        await cog._save_state(channel, state)
        await cog._audit_channel(channel, read_pages=1)
        state = await cog._get_state(channel)
        assert state["notice"] is not None
        assert state["notice"]["kind"] == "delete"
        assert state["notice"]["missing_number"] == 200
        assert state["notice"]["known_good"] == 199
        assert state["notice"]["message_id"] == notice.id
        # the counts above the hole still back ledger entries: held for the
        # admin-confirmed wipe, never auto-deleted
        channel.delete_messages.assert_not_awaited()


async def test_sweep_bot_number_above_span_does_not_false_stop(config_fr):
    # A bot posting a parseable number inside a deep span must not stop the
    # section read (bots post any number at any time): only a *user* count
    # above the span proves it is fully covered. Without the guard the read
    # would stop at the bot, miss the real counts under it, and raise a false
    # repair notice.
    tuning = Tuning(audit_section_size=100)
    channel, _guild = make_channel()
    N = 300
    # counts at even message ids leave odd ids free for the bot mid-span
    records = [rec(1000 + 2 * i, str(i), 100 + (i % 2)) for i in range(1, N + 1)]
    records.append(rec(1399, "500000", 999, is_bot=True))  # between counts 199 and 200
    records.sort(key=lambda r: r.message_id)
    _real_history_channel(channel, records)
    fetch_map(channel, {1200: make_message(channel, "100", 100, 1200)})  # the anchor
    async with cog_with(config_fr, tuning=tuning) as cog:
        await seed(
            cog,
            channel,
            current=N,
            last_author=100,
            last_message_id=1000 + 2 * N,
            ledger={i: 1000 + 2 * i for i in range(1, N + 1)},
        )
        state = await cog._get_state(channel)
        state["audit"] = {"next_top": 200}
        await cog._save_state(channel, state)
        await cog._audit_channel(channel, read_pages=2)  # cap 200: the span fits
        state = await cog._get_state(channel)
        assert state["notice"] is None  # no false repair notice
        assert state["audit"]["next_top"] == 100  # the span was verified, not parked
        channel.send.assert_not_awaited()


async def test_sweep_heals_restored_edit_notice(cc):
    # an edit notice is the channel's only duty while it freezes the count:
    # the audit clears it once the message reads as its count again (a
    # restore that happened while the cog was down)
    cog, channel = cc
    records = [rec(10, "1", 100), rec(20, "2", 101), rec(30, "3", 100)]
    _scan_channel(channel, records)
    notice = standup_notice(channel, message_id=900)
    messages = [
        make_message(channel, "1", 100, 10),
        make_message(channel, "2", 101, 20),
        make_message(channel, "3", 100, 30),
    ]
    fetch_map(channel, {m.id: m for m in [*messages, notice]})
    await seed(
        cog,
        channel,
        current=3,
        ledger={1: 10, 2: 20, 3: 30},
        notice=make_edit_notice(900, 2, offender_message_id=20),
    )
    await cog._audit_channel(channel)
    notice.delete.assert_awaited_once()
    state = await cog._get_state(channel)
    assert state["notice"] is None
    assert "valid again" in channel.send.await_args.args[0]
    assert state["current"] == 3  # the checkpoint itself did not move


# enable validation (setchannel): accept only empty or a clean 1..n sequence


async def test_sweep_replaces_a_notice_whose_anchor_is_gone(cc):
    # a deletion the cog slept through can take the "last intact count" out
    # from under a pending notice: its repair button can then only refuse, and
    # nothing would ever re-derive the log, so the sweep must replace it with a
    # notice built on a count whose message still exists
    cog, channel = cc
    # counts 1 and 2 and 5 are in the log; counts 3 and 4's messages are gone
    _real_history_channel(channel, [rec(10, "1", 100), rec(20, "2", 101), rec(50, "5", 100)])
    notice = standup_notice(channel, message_id=901)
    fetch_map(
        channel,
        {
            10: make_message(channel, "1", 100, 10),  # count 3's anchor (id 30) is gone
            20: make_message(channel, "2", 101, 20),
            50: make_message(channel, "5", 100, 50),
            900: make_message(channel, "notice", 999, 900, bot=True),  # the old notice
        },
    )
    await seed(
        cog,
        channel,
        current=5,
        ledger={n: 10 * n for n in range(1, 6)},
        notice=make_delete_notice(900, 4, known_good=3, known_good_message_id=30),
    )
    await cog._audit_channel(channel)
    state = await cog._get_state(channel)
    assert state["notice"]["known_good"] == 2  # not the gone count 3
    assert state["notice"]["missing_number"] == 3
    assert state["notice"]["known_good_message_id"] == 20
    assert state["notice"]["message_id"] == notice.id
    assert await cog._fetch_or_none(channel, 20) is not None  # confirmable anchor


async def enable_scan(cog, channel):
    """The whole-log validation plus the state it enables, as the command does."""
    scan = await cog._scan_log(channel)
    return scan, cog._enable_state(scan) if scan.ok else None


async def test_enable_derives_existing_sequence(cc):
    cog, channel = cc
    _scan_channel(channel, [rec(1, "1", 100), rec(3, "2", 101), rec(4, "3", 100)])
    scan, state = await enable_scan(cog, channel)
    assert scan.ok and scan.reason is None
    assert list(scan.violations) == []
    assert scan.auto_threshold is False
    assert state["current"] == 3
    assert state["ledger"] == {"1": 1, "2": 3, "3": 4}
    assert state["last_message_id"] == 4
    assert state["allow_same_before"] == 0  # clean log: the lock stays strict
    channel.delete_messages.assert_not_awaited()


async def test_enable_preserves_same_author_history(cc):
    # bot-era channel: the same person counted 1-3. The only rule-breaks are
    # historical same-author increments, so the enable succeeds and freezes
    # the author-lock point at the current count.
    cog, channel = cc
    _scan_channel(channel, [rec(1, "1", 100), rec(2, "2", 100), rec(3, "3", 100)])
    scan, state = await enable_scan(cog, channel)
    assert scan.ok and scan.reason is None
    assert list(scan.violations) == []
    assert scan.auto_threshold is True
    assert state["current"] == 3
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3}
    assert state["allow_same_before"] == 3  # lock enforced from 4 on
    channel.delete_messages.assert_not_awaited()


@pytest.mark.parametrize(
    ("records", "reason_part", "kinds"),
    [
        # same-author history plus chatter: refused even with the lock dropped
        ([(1, "1", 100), (2, "2", 100), (3, "lol", 101)], None, [NOT_A_COUNT]),
        # same-author increment plus a missing count (5 without 4)
        ([(1, "1", 100), (2, "2", 100), (3, "5", 101)], "clean count sequence from 1", None),
        # a channel resuming at 57 has no counts below it
        ([(1, "57", 100), (2, "58", 101)], "clean count sequence from 1", [GAP_JUMP, GAP_JUMP]),
        # an accidental enable on a channel full of chatter deletes nothing
        ([(1, "lol", 100), (2, "hi everyone", 101)], "non-counting", [NOT_A_COUNT, NOT_A_COUNT]),
        # a valid sequence with stray chatter is not a clean log
        ([(1, "1", 100), (2, "lol", 101), (3, "2", 101)], None, [NOT_A_COUNT]),
    ],
)
async def test_enable_refusals(cc, records, reason_part, kinds):
    cog, channel = cc
    _scan_channel(
        channel,
        [rec(mid, content, author) for mid, content, author in records],
    )
    scan, state = await enable_scan(cog, channel)
    assert not scan.ok
    assert state is None
    assert scan.auto_threshold is False
    if reason_part is not None:
        assert reason_part in scan.reason
    if kinds is not None:
        assert [v.kind for _r, v in scan.violations] == kinds
    else:
        assert scan.violations
    channel.delete_messages.assert_not_awaited()


async def test_enable_empty_channel_enables_fresh(cc):
    cog, channel = cc
    _scan_channel(channel, [])
    scan, state = await enable_scan(cog, channel)
    assert scan.ok and scan.reason is None
    assert list(scan.violations) == []
    assert state["current"] == 0
    assert state["ledger"] == {}
    assert state["last_message_id"] is None
    channel.delete_messages.assert_not_awaited()


def test_enable_refusal_text_points_at_offenders():
    records = [
        rec(1, "lol", 100),
        rec(2, "57", 101),
    ]
    channel, _guild = make_channel()  # channel id 1, guild id 10
    cog = Countegrity(make_bot())
    violations = [
        (records[0], MagicMock(kind=NOT_A_COUNT, number=None, expected=1)),
        (records[1], MagicMock(kind=GAP_JUMP, number=57, expected=1)),
    ]
    text = cog._enable_refusal_text(channel, "reason text", violations)
    # breakdown by rule
    assert "1 non-count message" in text
    assert "1 off-sequence number" in text
    # exact locations, as Discord jump links
    assert "https://discord.com/channels/10/1/1" in text
    assert "https://discord.com/channels/10/1/2" in text
    assert "not a count" in text
    assert "skips the sequence" in text
    # message text is never echoed: arbitrary content stays out of the reply,
    # only a plain-integer content shows its number
    assert "lol" not in text
    assert "`57`" in text


def test_enable_refusal_text_returns_reason_when_no_violations():
    channel, _guild = make_channel()
    cog = Countegrity(make_bot())
    assert cog._enable_refusal_text(channel, "reason text", []) == "reason text"


# setchannel command: the Message Content intent gate comes before anything else


async def test_setchannel_refuses_without_message_content_intent(config_fr):
    # With the intent off every message arrives with empty content, so an
    # enable would record every count as a break and delete the channel. The
    # command must refuse up front and touch neither state nor the log.
    channel, _guild = make_channel()
    bot = make_bot()
    bot.intents.message_content = False
    async with cog_with(config_fr, bot=bot) as cog:
        ctx = MagicMock(channel=channel)
        ctx.send = AsyncMock()
        await cog.count_setchannel.callback(cog, ctx, channel)
    ctx.send.assert_awaited_once()
    assert "Message Content intent" in ctx.send.await_args.args[0]
    assert await cog._get_state(channel) is None  # nothing was enabled
    channel.delete_messages.assert_not_called()


async def test_setchannel_intent_refusal_keeps_existing_state(config_fr):
    # The gate runs before the log validation, so a channel that is already
    # enabled is never re-validated (and never deleted) while the intent is off.
    channel, _guild = make_channel()
    bot = make_bot()
    bot.intents.message_content = False
    async with cog_with(config_fr, bot=bot) as cog:
        await enable_channel(cog, channel)
        ctx = MagicMock(channel=channel)
        ctx.send = AsyncMock()
        await cog.count_setchannel.callback(cog, ctx, channel)
    ctx.send.assert_awaited_once()
    assert "Message Content intent" in ctx.send.await_args.args[0]
    state = await cog._get_state(channel)
    assert state is not None and state["current"] == 0  # untouched
    channel.delete_messages.assert_not_called()


async def test_setchannel_enables_empty_channel_with_intent(config_fr):
    # Positive control: with the intent on, an empty channel enables cleanly.
    channel, _guild = make_channel()
    _scan_channel(channel, [])
    perms = discord.Permissions.none()
    perms.update(
        view_channel=True,
        send_messages=True,
        read_message_history=True,
        manage_messages=True,
    )
    channel.permissions_for.return_value = perms
    async with cog_with(config_fr) as cog:
        ctx = await _ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx, channel)
    assert "Counting enabled" in final_reply(ctx)
    state = await cog._get_state(channel)
    assert state is not None and state["current"] == 0
    assert state["ledger"] == {}


async def test_setchannel_validates_a_log_larger_than_the_chunk(config_fr):
    # A channel whose log does not fit one chunk of the streaming validation
    # must be read to its end before the enable completes: the checkpoint
    # reaches the true tip, so the channel's real next count is accepted
    # instead of deleted as a gap jump against a stale checkpoint.
    # Scaled down: 100-record chunks on a 500-count channel — the production
    # shape of a >1,000,000-count channel against ENABLE_CHUNK_PAGES.
    tuning = Tuning(enable_chunk_pages=1)
    channel, _guild = make_channel()
    perms = discord.Permissions.none()
    perms.update(
        view_channel=True,
        send_messages=True,
        read_message_history=True,
        manage_messages=True,
    )
    channel.permissions_for.return_value = perms
    N = 500
    _real_history_channel(channel, [rec(1000 + i, str(i), 100 + (i % 2)) for i in range(1, N + 1)])
    async with cog_with(config_fr, tuning=tuning) as cog:
        ctx = await _ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx, channel)
        state = await cog._get_state(channel)
        # validated all the way to the true tip, not parked at a read chunk
        assert state["current"] == N
        assert state["last_message_id"] == 1000 + N
        assert "Next count: 501" in final_reply(ctx)
        # the channel's real next count is accepted, never deleted
        real = make_message(channel, str(N + 1), 102, 3000 + N)
        await cog._handle_message(real)
        real.delete.assert_not_awaited()
        state = await cog._get_state(channel)
        assert state["current"] == N + 1


# catch-up


async def test_catch_up_reconciles_after_offline_period(cc):
    # bot missed counts 4-6 while offline
    cog, channel = cc
    records = [rec(i, str(i), 100 + (i % 2)) for i in range(4, 7)]
    _scan_channel(channel, records)
    await seed_upto(cog, channel, 3, last_author=101, last_message_id=3)
    await cog._catch_up(channel)
    state = await cog._get_state(channel)
    assert state["current"] == 6
    assert state["last_message_id"] == 6
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}


@pytest.mark.parametrize(
    ("data", "limit", "deleted", "current", "extra"),
    [
        # same person counted 4-6 while the bot was offline; the limit at 10
        # keeps all of them accepted and persisted
        ([(4, 100), (5, 100), (6, 100)], 10, None, 6, {"4": 4, "5": 5, "6": 6}),
        # limit 3: a repeat landing on 4 is cleaned like any other break,
        # with the checkpoint left at 3
        ([(4, 100)], 3, {4}, 3, {}),
    ],
)
async def test_catch_up_same_author_limit(cc, data, limit, deleted, current, extra):
    cog, channel = cc
    _scan_channel(channel, [rec(mid, str(mid), author) for mid, author in data])
    await seed_upto(cog, channel, 3, last_author=100, last_message_id=3, allow_same_before=limit)
    await cog._catch_up(channel)
    if deleted:
        channel.delete_messages.assert_awaited_once()
        assert {m.id for m in channel.delete_messages.await_args.args[0]} == deleted
    else:
        channel.delete_messages.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["current"] == current
    assert state["ledger"] == {**{"1": 1, "2": 2, "3": 3}, **extra}


async def test_catch_up_passes_snowflake_to_history(cc):
    """Regression: history(after=...) wants a Snowflake, not a bare int.

    discord.py's ``_after_strategy`` resolves ``after.id``; passing the raw
    stored message id (an int) used to raise ``AttributeError: 'int' object
    has no attribute 'id'`` on every catch-up, leaving the checkpoint stale.
    """
    cog, channel = cc
    records = [rec(i, str(i), 100 + (i % 2)) for i in range(4, 7)]
    _real_history_channel(channel, records)
    await seed_upto(cog, channel, 3, last_author=101, last_message_id=3)
    await cog._catch_up(channel)
    after = channel.history.call_args_list[0].kwargs["after"]
    assert isinstance(after, discord.Object)
    assert after.id == 3
    state = await cog._get_state(channel)
    assert state["current"] == 6
    assert state["last_message_id"] == 6
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}


async def test_catch_up_sweeps_stale_bot_messages(cc):
    # "or on catch-up": a stale bot notice that outlived its timer (for
    # example after a restart) is swept here; a fresh one and the pinned
    # repair notice are left alone
    cog, channel = cc
    cog.bot.user = MagicMock(id=999)
    now = datetime.now(timezone.utc)
    records = [
        rec(4, "4", 101, created_at=now - timedelta(minutes=1)),
        rec(11, "old notice", 999, is_bot=True, created_at=now - timedelta(hours=1)),
        rec(12, "fresh notice", 999, is_bot=True, created_at=now - timedelta(seconds=10)),
        rec(
            13, "pinned repair", 999, is_bot=True, pinned=True, created_at=now - timedelta(hours=1)
        ),
    ]
    _scan_channel(channel, records)
    await seed_upto(
        cog, channel, 3, last_author=100, last_message_id=3, notice=make_delete_notice(13, 4)
    )
    await cog._catch_up(channel)
    channel.delete_messages.assert_awaited_once()
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {11}
    state = await cog._get_state(channel)
    assert state["current"] == 4  # the count still lands, the sweep is separate
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4}


async def test_catch_up_posts_notice_mentioning_a_single_offender(cc):
    # a violation missed while the bot was down (here a message rewritten
    # into "lol", i.e. an edit: the author is the offender) is deleted by
    # the catch-up, which names the author in the transient notice
    cog, channel = cc
    _scan_channel(channel, [rec(4, "lol", 101)])
    notice = standup_notice(channel)
    await seed_upto(cog, channel, 3, last_author=100, last_message_id=3)
    await cog._catch_up(channel)
    channel.delete_messages.assert_awaited_once()
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {4}
    text = channel.send.await_args.args[0]
    assert "<@101>" in text
    assert "not a count" in text
    assert "Next count: 4" in text
    mentions = channel.send.await_args.kwargs["allowed_mentions"]
    assert mention_ids(mentions) == [101]


async def test_catch_up_notice_names_each_offender_once(cc):
    # several violations by two users: one notice, each offender once
    cog, channel = cc
    _scan_channel(channel, [rec(4, "lol", 101), rec(5, "5", 100), rec(6, "hi", 101)])
    notice = standup_notice(channel)
    await seed_upto(cog, channel, 3, last_author=100, last_message_id=3)
    await cog._catch_up(channel)
    assert {m.id for m in channel.delete_messages.await_args.args[0]} == {4, 5, 6}
    text = channel.send.await_args.args[0]
    assert "<@101>" in text and text.count("<@101>") == 1
    assert "<@100>" in text and text.count("<@100>") == 1
    assert "Deleted 3 messages" in text
    assert "Next count: 4" in text
    mentions = channel.send.await_args.kwargs["allowed_mentions"]
    assert mention_ids(mentions) == [101, 100]


async def test_catch_up_skips_notice_while_repair_pending(cc):
    # a pending repair notice must stay the channel's most recent message:
    # the catch-up still deletes violations, but posts no transient notice
    # on top of it
    cog, channel = cc
    _scan_channel(channel, [rec(4, "lol", 101)])
    await seed_upto(
        cog, channel, 3, last_author=100, last_message_id=3, notice=make_delete_notice(900, 2)
    )
    await cog._catch_up(channel)
    channel.delete_messages.assert_awaited_once()
    channel.send.assert_not_awaited()


# repair notice recency: the unpinned notice must stay the last message


async def test_repair_notice_keeps_most_recent_notice(cc):
    # the pending notice is visible and is the channel's most recent message:
    # raising the same breach again keeps it, nothing is re-posted
    cog, channel = cc
    notice = standup_notice(channel, message_id=2)
    fetch_map(channel, {2: notice})
    _recency_channel(channel, [rec(2, "2", 100)])
    await seed_upto(cog, channel, 3, notice=make_delete_notice(2, 2))
    await cog._raise_notice(channel, missing_number=2, known_good=1, anchor_message_id=1)
    channel.send.assert_not_awaited()
    notice.delete.assert_not_awaited()


async def test_repair_notice_replaces_buried_notice(cc):
    # the notice is visible but no longer the channel's most recent message
    # (something was posted over it, e.g. while the cog was down): it is
    # replaced with a fresh one so the breach is again at the bottom
    cog, channel = cc
    old_notice = make_message(channel, "notice", author_id=999, message_id=900, bot=True)
    channel.send = AsyncMock(return_value=MagicMock(id=955, delete=AsyncMock()))
    fetch_map(channel, {900: old_notice})
    _recency_channel(
        channel,
        [
            rec(900, "notice", 999, is_bot=True),
            rec(950, "hello", 100),
        ],
    )
    await seed_upto(cog, channel, 3, notice=make_delete_notice(900, 2))
    await cog._raise_notice(channel, missing_number=2, known_good=1, anchor_message_id=1)
    old_notice.delete.assert_awaited_once()  # the buried notice was removed
    channel.send.assert_awaited_once()  # a fresh notice was posted at the bottom
    state = await cog._get_state(channel)
    assert state["notice"]["message_id"] == 955


# wipe confirmation flow


async def test_confirm_wipe_refuses_non_admins(config_fr):
    channel = _wipe_channel()
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        interaction = _interaction_for(channel, manage_messages=False)
        await cog._confirm_wipe(interaction)
        interaction.response.send_message.assert_awaited_once()
        assert "Manage Messages" in interaction.response.send_message.await_args.args[0]
        interaction.response.defer.assert_not_awaited()


@pytest.mark.parametrize("kind", ["delete", "edit"])
async def test_confirm_wipe_truncates_and_resumes(config_fr, kind):
    # the delete notice and the edit notice are both admin-gated repairs:
    # confirming truncates the channel back to the last intact count, notice
    # included. The tail read resolves ``after.id`` like discord.py, so the
    # anchor must reach ``history`` as a Snowflake, not a bare int (that
    # raised AttributeError and broke the button).
    channel = _wipe_channel()
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        await seed(cog, channel, **_wipe_state(kind=kind))
        interaction = _interaction_for(channel)
        await cog._confirm_wipe(interaction)
        interaction.response.defer.assert_awaited_once()
        after = channel.history.call_args_list[0].kwargs["after"]
        assert isinstance(after, discord.Object) and after.id == 3
        state = await cog._get_state(channel)
        assert state["current"] == 3
        assert state["last_author"] == 101
        assert state["notice"] is None
        assert state["ledger"] == {"1": 1, "2": 2, "3": 3}
        interaction.followup.send.assert_awaited_once()
        assert "resumes at 4" in interaction.followup.send.await_args.args[0]


async def test_confirm_wipe_aborts_when_tail_cannot_be_read(config_fr):
    # the truncation's history read fails: the wipe must abort and leave both
    # the checkpoint and the pending notice intact, instead of resetting to a
    # "known good" the leftover messages still contradict
    channel = _wipe_channel(fail_history=True)
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        await seed(cog, channel, **_wipe_state())
        interaction = _interaction_for(channel)
        await cog._confirm_wipe(interaction)
        interaction.followup.send.assert_awaited_once()
        assert "nothing was deleted" in interaction.followup.send.await_args.args[0]
        channel.delete_messages.assert_not_awaited()
        state = await cog._get_state(channel)
        assert state["current"] == 5
        assert state["notice"] is not None


# guild channel deletion


async def test_guild_channel_delete_prunes_state_and_bookkeeping(cc):
    cog, channel = cc
    await seed(cog, channel, notice=make_delete_notice(900, 2))
    cog._live_notices[channel.id] = (MagicMock(), 1.0)
    cog._notice_views[900] = MagicMock()
    await cog.on_guild_channel_delete(channel)
    assert await cog._get_state(channel) is None
    assert cog._locks == {}
    assert cog._live_notices == {}
    assert cog._notice_views == {}
    assert cog._catch_ups == {}


# guild channel deletion cleanup


async def test_guild_channel_delete_cancels_pending_notice_cleanup(cc):
    cog, channel = cc
    notice = standup_notice(channel)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    await cog._handle_message(make_message(channel, "3", 101, 2))  # notice armed
    pending = cog._notice_cleanup_tasks[channel.id]
    await cog.on_guild_channel_delete(channel)
    await asyncio.sleep(0)
    assert cog._notice_cleanup_tasks == {}
    assert pending.done()  # retired; the gone channel's notice is not deleted
    notice.delete.assert_not_awaited()


async def test_red_delete_data_for_user_scrubs_author(cc):
    cog, channel = cc
    cog.bot.guilds = [channel.guild]
    await seed(
        cog, channel, last_author=100, notice=make_delete_notice(1, 2, known_good_author=100)
    )
    await cog.red_delete_data_for_user(requester="owner", user_id=100)
    state = await cog._get_state(channel)
    assert state["last_author"] is None
    assert state["notice"]["known_good_author"] is None


async def test_red_get_data_for_user_exports_only_matching_channels(cc):
    cog, channel = cc
    other, other_guild = make_channel(channel_id=2, guild_id=11)
    cog.bot.guilds = [channel.guild, other_guild]
    await enable_channel(cog, other)
    await seed(
        cog, channel, last_author=100, notice=make_delete_notice(1, 2, known_good_author=100)
    )
    state = await cog._get_state(other)
    state["last_author"] = 200
    await cog._save_state(other, state)
    files = await cog.red_get_data_for_user(user_id=100)
    assert set(files) == {"countegrity-10-1.txt"}
    content = files["countegrity-10-1.txt"].getvalue().decode()
    assert "user 100 appears as last_author, known_good_author" in content
    assert await cog.red_get_data_for_user(user_id=999) == {}


# count allowsame


async def test_allowsame_limit_defaults_to_zero_and_can_be_raised(cc):
    cog, channel = cc
    assert await cog._allow_same_before(channel) == 0
    assert await cog._set_allow_same_before(channel, 7) is None
    state = await cog._get_state(channel)
    assert state["allow_same_before"] == 7


async def test_allowsame_limit_forbids_lowering_below_current(cc):
    cog, channel = cc
    await seed(cog, channel, current=5, allow_same_before=10)
    error = await cog._set_allow_same_before(channel, 9)  # still >= current: ok
    assert error is None
    error = await cog._set_allow_same_before(channel, 0)  # below current: refused
    assert error is not None
    assert "only be raised" in error
    state = await cog._get_state(channel)
    assert state["allow_same_before"] == 9  # unchanged after the refusal


async def test_allowsame_limit_refuses_disabled_channel(config_fr):
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        assert await cog._allow_same_before(channel) is None
        error = await cog._set_allow_same_before(channel, 5)
        assert error is not None
        assert "not enabled" in error


async def test_allowsame_outside_counting_channel_replies_plain(config_fr):
    # not a counting channel: the reply is a normal command reply and the
    # invocation is left alone
    channel, _guild = make_channel()
    ctx = await _ctx_for(channel)
    async with cog_with(config_fr) as cog:
        await cog.count_allowsame.callback(cog, ctx)
        assert "not enabled" in ctx.send.await_args.args[0]
        ctx.message.delete.assert_not_awaited()


@pytest.mark.parametrize(
    ("current", "allow", "before", "expected"),
    [
        (0, 0, 5, "allowed up to count 5"),
        (7, 7, None, "allowed up to count 7"),  # showing the setting
        (5, 0, 2, "only be raised"),  # below current: refused, still a notice
    ],
)
async def test_allowsame_in_counting_channel_is_a_notice(cc, current, allow, before, expected):
    # in a counting channel the invocation is deleted on arrival and the
    # reply (setting, status or refusal) is a transient live notice armed
    # for self-deletion, not a plain command reply
    cog, channel = cc
    notice = standup_notice(channel)
    ctx = await _ctx_for(channel)
    if current:
        await seed(cog, channel, current=current, allow_same_before=allow)
    args = () if before is None else ("before", before)
    await cog.count_allowsame.callback(cog, ctx, *args)
    ctx.message.delete.assert_awaited_once()
    ctx.send.assert_not_awaited()
    channel.send.assert_awaited_once()
    assert expected in channel.send.await_args.args[0]
    assert cog._live_notices[channel.id][0] is notice
    assert channel.id in cog._notice_cleanup_tasks


async def test_allowsame_reply_edits_standing_notice(cc):
    # like a rejection burst: with a fresh break notice standing, the reply
    # coalesces into it (the standing message is edited, no second send)
    cog, channel = cc
    notice = standup_notice(channel)
    ctx = await _ctx_for(channel)
    await cog._handle_message(make_message(channel, "1", 100, 1))
    await cog._handle_message(make_message(channel, "3", 101, 2))  # break: notice posted
    channel.send.assert_awaited_once()
    await cog.count_allowsame.callback(cog, ctx, "before", 2)  # still inside the cooldown
    ctx.message.delete.assert_awaited_once()
    channel.send.assert_awaited_once()  # the standing notice was edited, not replaced
    notice.edit.assert_awaited_once()
    assert "allowed up to count 2" in notice.edit.await_args.kwargs["content"]


async def test_allowsame_notice_deleted_after_ttl(cc):
    # the update notice self-deletes after the bot-message TTL, like a
    # rejection notice
    cog, channel = cc
    cog.tuning = replace(cog.tuning, bot_message_ttl_seconds=0.0)
    notice = standup_notice(channel)
    ctx = await _ctx_for(channel)
    await cog.count_allowsame.callback(cog, ctx, "before", 5)
    task = cog._notice_cleanup_tasks[channel.id]
    await task
    notice.delete.assert_awaited_once()
    assert cog._notice_cleanup_tasks == {}


async def test_allowsame_bare_number_still_sets_the_limit(cc):
    # a bare number (not documented) keeps working as `before N`
    cog, channel = cc
    notice = standup_notice(channel)
    ctx = await _ctx_for(channel)
    await seed(cog, channel, current=3, allow_same_before=3)
    await cog.count_allowsame.callback(cog, ctx, None, 5)
    text = channel.send.await_args.args[0]
    assert "allowed up to count 5" in text
    state = await cog._get_state(channel)
    assert state["allow_same_before"] == 5


async def test_allowsame_off_zeros_the_limit(cc):
    # `off` is a shortcut for `before 0`: the strict lock, on a fresh channel
    cog, channel = cc
    notice = standup_notice(channel)
    ctx = await _ctx_for(channel)
    await cog.count_allowsame.callback(cog, ctx, "off")
    text = channel.send.await_args.args[0]
    assert "blocked" in text  # "counts must alternate between people"
    state = await cog._get_state(channel)
    assert state["allow_same_before"] == 0


async def test_allowsame_off_refuses_to_lower_a_live_limit(cc):
    # at a nonzero count `off` (= 0) is a lowering, and lowering is refused
    cog, channel = cc
    notice = standup_notice(channel)
    ctx = await _ctx_for(channel)
    await seed(cog, channel, current=5, allow_same_before=5)
    await cog.count_allowsame.callback(cog, ctx, "off")
    text = channel.send.await_args.args[0]
    assert "only be raised" in text
    state = await cog._get_state(channel)
    assert state["allow_same_before"] == 5


async def test_allowsame_before_without_a_count_hints(cc):
    cog, channel = cc
    notice = standup_notice(channel)
    ctx = await _ctx_for(channel)
    await cog.count_allowsame.callback(cog, ctx, "before")
    text = channel.send.await_args.args[0]
    assert "Give a count after `before`" in text


async def test_allowsame_off_with_a_count_conflicts(cc):
    cog, channel = cc
    notice = standup_notice(channel)
    ctx = await _ctx_for(channel)
    await cog.count_allowsame.callback(cog, ctx, "off", 5)
    text = channel.send.await_args.args[0]
    assert "not both" in text


# edited counts: the reversible breach flow


def test_is_count_record():
    cog = Countegrity(make_bot())
    assert cog._is_count_record(rec(1, "5", 1), 5) is True
    assert cog._is_count_record(rec(1, "6", 1), 5) is False
    assert cog._is_count_record(rec(1, "5", 1, has_extra_components=True), 5) is False
    assert cog._is_count_record(rec(1, " 5", 1), 5) is False


async def test_edit_breach_mentions_offender_and_freezes(cc):
    # editing a recorded count so it no longer reads as its number is a
    # breach: the notice names the author, tells them to edit the message
    # back, and still carries the truncation button for the admin fallback.
    # The channel stays frozen until the breach is resolved.
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    notice = standup_notice(channel, message_id=900)
    channel.fetch_message = AsyncMock(return_value=make_message(channel, "lol", 101, 2))
    await cog._handle_message(make_message(channel, "1", 100, 1))
    await cog._handle_message(make_message(channel, "2", 101, 2))
    await cog._handle_message(make_message(channel, "3", 100, 3))
    await cog.on_raw_message_edit(make_edit_payload(channel.id, 2))
    task = cog._repair_notices[channel.id]  # the debounced repair posts now
    await task
    state = await cog._get_state(channel)
    assert state["notice"]["kind"] == "edit"
    assert state["notice"]["missing_number"] == 2
    assert state["notice"]["known_good"] == 1
    assert state["notice"]["offender_message_id"] == 2
    assert state["notice"]["offender_id"] == 101
    text = channel.send.await_args.args[0]
    assert "<@101>" in text  # the offender is mentioned
    assert "edit that message back to `2`" in text.lower()
    # the message reference is a masked jump link to the violating message
    assert "[the message that counts 2](https://discord.com/channels/10/1/2)" in text
    mentions = channel.send.await_args.kwargs["allowed_mentions"]
    assert mentions is not None
    assert mention_ids(mentions) == [101]  # only the offender may be pinged
    # the channel is frozen: even a valid next count is deleted
    valid = make_message(channel, "4", 102, 4)
    await cog._handle_message(valid)
    valid.delete.assert_awaited_once()
    state = await cog._get_state(channel)
    assert state["current"] == 3  # nothing advanced


async def test_edit_event_on_tip_deletes_and_rolls_back(cc):
    # editing the newest count so it no longer reads as its number is
    # automatic, non-destructive enforcement: the broken message is deleted
    # and the count rolls back, so the number can simply be counted again.
    # Like every other automatic enforcement, a transient notice names the
    # user who edited the now-deleted tip; no repair notice, no freeze.
    cog, channel = cc
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    edited = make_message(channel, "lol", 102, 5)
    anchor = make_message(channel, "4", 101, 4)
    standup_notice(channel, message_id=900)
    fetch_map(channel, {5: edited, 4: anchor})
    await seed_upto(cog, channel, 5, last_author=102, last_message_id=5)
    await cog.on_raw_message_edit(make_edit_payload(channel.id, 5))
    edited.delete.assert_awaited_once()  # auto-enforcement, not a repair notice
    text = channel.send.await_args.args[0]
    assert "<@102>" in text  # the user who edited the tip is named
    assert "no longer reads as 5" in text
    assert "Next count: 5" in text
    mentions = channel.send.await_args.kwargs["allowed_mentions"]
    assert mention_ids(mentions) == [102]  # only the editor may be pinged
    assert cog._repair_notices == {}
    state = await cog._get_state(channel)
    assert state["current"] == 4
    assert state["last_author"] == 101  # re-derived from the new tip's message
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4}
    assert state["notice"] is None  # only the transient notice, no repair
    # the count lands normally again, by a different person
    next_count = make_message(channel, "5", 103, 6)
    next_count.delete.assert_not_awaited()
    await cog._handle_message(next_count)
    assert (await cog._get_state(channel))["current"] == 5


async def test_edit_event_on_tip_with_pending_notice_auto_enforces(cc):
    # a stored edit notice for the tip (pre-existing before this behavior)
    # whose message is edited again and still broken is auto-enforced: the
    # message is deleted, the stale notice resolved, and the count rolls
    # back, with the transient notice naming the user who edited the tip
    cog, channel = cc
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    edited = make_message(channel, "lol", 102, 5)
    anchor = make_message(channel, "4", 101, 4)
    notice = standup_notice(channel, message_id=900)
    fetch_map(channel, {5: edited, 4: anchor, 900: notice})
    await seed_upto(
        cog,
        channel,
        5,
        last_author=102,
        last_message_id=5,
        notice=make_edit_notice(900, 5, offender_message_id=5),
    )
    await cog.on_raw_message_edit(make_edit_payload(channel.id, 5))
    edited.delete.assert_awaited_once()
    notice.delete.assert_awaited_once()  # the stale notice is resolved
    text = channel.send.await_args.args[0]
    assert "<@102>" in text  # the message's author is the editor
    assert "Next count: 5" in text
    state = await cog._get_state(channel)
    assert state["notice"] is None
    assert state["current"] == 4
    assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4}


@pytest.mark.parametrize(
    ("restored", "missing", "current", "resolved"),
    [
        (("2", 101, 2, False), 2, 3, True),  # edited back to the bare count
        # mid-run breach (3 of 1..6): the heal must announce the checkpoint's
        # next count (7), not the breached count's successor (4)
        (("3", 101, 3, False), 3, 6, True),
        (("2", 101, 2, True), 2, 3, False),  # right number, content attached
    ],
)
async def test_edit_back_heals_or_keeps_notice(cc, restored, missing, current, resolved):
    # the offender edits the noticed message: back to the bare count and the
    # whole notice (truncation button included) is removed and counting
    # resumes; anything else keeps the notice pending
    cog, channel = cc
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    notice = standup_notice(channel, message_id=900)
    restored_msg = make_message(channel, restored[0], restored[1], restored[2], extra=restored[3])
    fetch_map(channel, {restored[2]: restored_msg, 900: notice})
    await seed_upto(
        cog,
        channel,
        current,
        notice=make_edit_notice(900, missing, offender_message_id=restored[2]),
    )
    await cog.on_raw_message_edit(make_edit_payload(channel.id, restored[2]))
    if resolved:
        notice.delete.assert_awaited_once()  # the confirmation message is gone
        text = channel.send.await_args.args[0]
        assert f"Count {missing} is valid again" in text
        assert f"Next count: {current + 1}" in text
        state = await cog._get_state(channel)
        assert state["notice"] is None
        assert state["current"] == current  # the checkpoint itself did not move
        # the channel is live again: the next count lands normally
        live = make_message(channel, str(current + 1), 102, 7)
        await cog._handle_message(live)
        live.delete.assert_not_awaited()
    else:
        notice.delete.assert_not_awaited()
        state = await cog._get_state(channel)
        assert state["notice"]["missing_number"] == missing  # still pending


@pytest.mark.parametrize("content", ["2", "lol"])
async def test_catch_up_heals_edit_notice_only_when_restored(cc, content):
    # a restore while the bot was down lands outside the catch-up window:
    # the noticed message is fetched directly and verified, so the repair
    # notice is removed once it reads as the bare count again, and kept
    # while it still reads as a violation (the freeze stays)
    cog, channel = cc
    _scan_channel(channel, [])
    notice = standup_notice(channel, message_id=900)
    restored = make_message(channel, content, 101, 2)
    fetch_map(channel, {2: restored, 900: notice})
    await seed_upto(cog, channel, 3, last_message_id=3, notice=make_edit_notice(900, 2))
    await cog._catch_up(channel)
    if content == "2":
        notice.delete.assert_awaited_once()
        state = await cog._get_state(channel)
        assert state["notice"] is None
        assert "valid again" in channel.send.await_args.args[0]
    else:
        notice.delete.assert_not_awaited()
        state = await cog._get_state(channel)
        assert state["notice"] is not None  # still pending


@pytest.mark.parametrize(
    ("records", "edit", "kind"),
    [
        # count 2's message still exists but reads "lol" (an edit the cog
        # missed while offline): the notice names the author, who can restore
        ([(10, "1", 100), (20, "lol", 101), (30, "3", 100)], True, "edit"),
        # a truly deleted count message: the admin-only truncation flow, with
        # no offender to edit it back
        ([(10, "1", 100), (30, "3", 101)], False, "delete"),
    ],
)
async def test_sweep_breach_notice_kind(cc, records, edit, kind):
    cog, channel = cc
    if edit:
        messages = _scan_channel(channel, [rec(*r) for r in records])
        notice = standup_notice(channel, message_id=900)
        fetch_map(channel, {m.id: m for m in messages})
    else:
        _scan_channel(channel, [rec(*r) for r in records])
        channel.send = AsyncMock(return_value=MagicMock(id=900, pin=AsyncMock(), edit=AsyncMock()))
        fetch_none(channel)
    await seed(cog, channel, current=3, ledger={1: 10, 2: 20, 3: 30})
    await cog._audit_channel(channel)
    state = await cog._get_state(channel)
    assert state["notice"]["kind"] == kind
    assert state["notice"]["missing_number"] == 2
    if edit:
        assert state["notice"]["offender_message_id"] == 20
        assert state["notice"]["offender_id"] == 101
        assert "<@101>" in channel.send.await_args.args[0]
    else:
        assert "<@101>" not in channel.send.await_args.args[0]
    # count 3 still backs a ledger entry: held for the wipe, not deleted
    channel.delete_messages.assert_not_awaited()


async def test_rebind_reposts_edit_notice_with_offender(cc):
    # after a restart the stored edit notice is re-posted with the offender
    # mention intact (the old notice message vanished while the cog was down)
    cog, channel = cc
    cog.bot.guilds = [channel.guild]
    cog.bot.get_channel = MagicMock(return_value=channel)
    anchor = make_message(channel, "1", 100, 1)
    notice = standup_notice(channel, message_id=900)
    fetch_map(channel, {1: anchor})  # the old notice is gone
    await seed_upto(
        cog,
        channel,
        3,
        notice=make_edit_notice(
            900, 2, offender_message_id=2, known_good_message_id=1, known_good_author=100
        ),
    )
    await cog._rebind_views()
    assert "<@101>" in channel.send.await_args.args[0]


async def test_red_delete_data_for_user_scrubs_offender_id(cc):
    cog, channel = cc
    cog.bot.guilds = [channel.guild]
    await seed(
        cog,
        channel,
        notice=make_edit_notice(
            1, 2, offender_id=100, known_good_message_id=1, known_good_author=200
        ),
    )
    await cog.red_delete_data_for_user(requester="owner", user_id=100)
    state = await cog._get_state(channel)
    assert state["notice"]["offender_id"] is None
    assert state["notice"]["known_good_author"] == 200  # untouched


# adversarial inputs: numbers beyond babel's formatting precision


def test_format_number_groups_modest_values():
    assert _format_number(None) == "?"
    assert _format_number(0) == "0"
    assert _format_number(2) == "2"
    assert _format_number(1234567) == "1,234,567"


def test_format_number_huge_values_fall_back_to_scientific():
    # past ~10**25 babel's quantize raises InvalidOperation; the fallback stays
    # short, so a notice can never render a 2000-digit count or blow the
    # Discord message-length limit
    assert _format_number(10**26) == "1.000000e+26"
    assert _format_number(int("9" * 2000)) == "1.000000e+2000"
    assert len(_format_number(int("9" * 2000))) < 25


async def test_live_huge_count_message_is_deleted_and_noticed_not_crashed(cc):
    # Discord lets a message carry up to 2000 digits: exactly the adversarial
    # input that crashed on_message_without_command in humanize_number
    cog, channel = cc
    await cog._handle_message(make_message(channel, "1", 100, 1))
    bad = make_message(channel, "9" * 2000, 101, 2)
    await cog._handle_message(bad)  # must not raise
    bad.delete.assert_awaited_once()
    text = channel.send.await_args.args[0]
    assert "<@101>" in text
    assert len(text) <= 2000
    assert "e+2000" in text
    assert "Next count: 2" in text
    state = await cog._get_state(channel)
    assert state["current"] == 1  # the ledger did not move


def test_break_notice_text_huge_number_stays_bounded():
    cog = Countegrity(make_bot())
    text = cog._break_notice_text(
        MagicMock(kind=GAP_JUMP, number=int("9" * 2000), expected=2), offender_id=101
    )
    assert len(text) <= 2000
    assert "e+2000" in text


def test_repair_notice_texts_huge_counts_stay_bounded():
    channel, _guild = make_channel()
    cog = Countegrity(make_bot())
    text = cog._delete_notice_text(channel, missing_number=10**30, known_good=10**30 - 1)
    assert len(text) <= 2000
    assert "1.000000e+30" in text


def test_enable_refusal_text_huge_count_stays_bounded():
    # a refusal must not echo a 2000-digit token either: it would push the
    # reply past Discord's length limit
    records = [rec(1, "9" * 2000, 101)]
    channel, _guild = make_channel()
    cog = Countegrity(make_bot())
    violations = [(records[0], MagicMock(kind=GAP_JUMP, number=int("9" * 2000), expected=1))]
    text = cog._enable_refusal_text(channel, "reason text", violations)
    assert len(text) <= 2000
    assert "e+2000" in text


def test_same_author_status_text_huge_limit_stays_bounded():
    cog = Countegrity(make_bot())
    text = cog._same_author_status_text(10**30)
    assert "1.000000e+30" in text


# breach bursts: one repair notice per purge, not one per event


async def test_bulk_purge_coalesces_repair_notices(cc):
    # a purge of mid-log counts fires one delete event per count; the repair
    # notice posts once, for the oldest breach, and the channel freezes the
    # moment the burst starts (so nothing slips through while the notice is
    # queued). Tail counts (5) are untouched, so 4 and 3 are true holes.
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    notice = standup_notice(channel)
    # the purge took counts 3 and 4's messages; the anchor count (2) is still
    # there, so the live breach can advertise it
    fetch_map(
        channel,
        {i: make_message(channel, str(i), 100 + (i % 2), i) for i in (1, 2, 5)},
    )
    await seed_upto(cog, channel, 5, last_message_id=5)
    # events arrive newest-first on purpose: the oldest breach must still win
    for mid in (4, 3):
        await cog.on_raw_message_delete(make_edit_payload(channel.id, mid))
    task = cog._repair_notices[channel.id]  # capture before it can fire
    # frozen while the notice is queued, exactly like while it is pending
    valid = make_message(channel, "6", 102, 6)
    await cog._handle_message(valid)
    valid.delete.assert_awaited_once()
    await task  # the debounce settled: one post
    assert channel.send.await_count == 1
    assert "count 3 is gone" in channel.send.await_args.args[0]
    assert cog._repair_args == {}
    state = await cog._get_state(channel)
    assert state["notice"]["missing_number"] == 3  # the oldest hole is announced


async def test_queued_breach_dropped_once_repaired(cc):
    # a breach queued while a wipe resolves the hole must not post later: the
    # debounced task re-checks the ledger before announcing, so a repaired
    # channel is never re-frozen by a stale notice
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    notice = standup_notice(channel)
    await seed_upto(cog, channel, 5, last_message_id=5)
    cog._queue_repair_notice(
        channel, {"missing_number": 3, "known_good": 2, "anchor_message_id": 2}
    )
    task = cog._repair_notices[channel.id]
    state = await cog._get_state(channel)
    state["current"] = 2
    state["ledger"] = {"1": 1, "2": 2}  # the wipe resolved the hole while queued
    await cog._save_state(channel, state)
    await task
    channel.send.assert_not_awaited()
    assert cog._repair_args == {}


# corrupted checkpoint state: never crash a listener, let the scan heal it


def test_entries_of_drops_corrupt_rows():
    cog = Countegrity(make_bot())
    assert cog._entries_of({"ledger": {"1": 1, "2": "junk", "3": None}}) == {1: 1}


async def test_live_handler_survives_unreadable_checkpoint(cc):
    # an unparseable stored checkpoint (an int cast that would raise) must not
    # crash the live handler: the message is left alone and the next daily
    # scan re-derives the ledger from the channel log
    cog, channel = cc
    await seed(cog, channel, current="abc", ledger={"1": 1})
    message = make_message(channel, "2", 101, 2)
    await cog._handle_message(message)  # must not raise
    message.delete.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["current"] == "abc"  # untouched, awaiting the next scan


async def test_delete_event_survives_corrupt_ledger_row(cc):
    # One poisoned ledger row is dropped; the intact rows still protect their
    # counts against storms and notices (a mid-log deletion still repairs).
    # The dropped row was count 2's, so the notice cannot anchor on it: the
    # live path proves the last intact count from the log (count 1 here) and
    # announces the hole right above it, which an admin can actually confirm.
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    notice = standup_notice(channel)
    fetch_none(channel)
    _real_history_channel(channel, [rec(1, "1", 100), rec(4, "4", 100)])
    await seed(cog, channel, current=4, ledger={1: 1, 2: "junk", 3: 3, 4: 4})
    await cog.on_raw_message_delete(make_edit_payload(channel.id, 3))  # a mid-log row
    task = cog._repair_notices[channel.id]
    await task
    assert channel.send.await_count == 1
    assert "count 2 is gone" in channel.send.await_args.args[0]
    state = await cog._get_state(channel)
    assert state["notice"]["known_good"] == 1
    assert state["notice"]["known_good_message_id"] == 1


async def test_guild_channel_delete_drops_queued_breach(cc):
    # a queued (still debounced) breach must not survive channel deletion:
    # the freeze marker is in-memory, so dropping it with the channel keeps a
    # deleted channel from ever freezing again
    cog, channel = cc
    cog._queue_repair_notice(
        channel, {"missing_number": 2, "known_good": 1, "anchor_message_id": 1}
    )
    assert channel.id in cog._repair_args
    await cog.on_guild_channel_delete(channel)
    assert cog._repair_args == {}
    assert cog._repair_notices == {}


async def test_unproven_checkpoint_rebuilds_in_config_mode(config_fr, monkeypatch):
    # Config-ledger fallback (unset-up Red): a sparse ledger (its rows were
    # lost) is re-derived from the log exactly like the store-backed case
    def _no_data_dir(_cog):
        raise RuntimeError("no cog data dir")

    monkeypatch.setattr(countegrity.countegrity.data_manager, "cog_data_path", _no_data_dir)
    channel, _guild = make_channel()
    cog = Countegrity(
        make_bot(), config=config_fr, tuning=Tuning(audit_section_size=2, audit_read_pages=50)
    )
    assert not cog._store_mode()
    try:
        await seed(
            cog,
            channel,
            current=6,
            last_author=100,
            last_message_id=6,
            ledger={1: 1, 2: 2, 3: 3},  # 4-6 lost, tip row included
        )
        _real_history_channel(channel, [rec(100 + i, str(i), 100 + (i % 2)) for i in range(1, 7)])
        assert cog._checkpoint_unproven(await cog._get_state(channel))
        await cog._audit_channel(channel, drain_pages=0, read_pages=50)
        state = await cog._get_state(channel)
        assert state["current"] == 6
        assert state["ledger"] == {str(i): 100 + i for i in range(1, 7)}
    finally:
        await cog.cog_unload()
