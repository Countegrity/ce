"""Shared builders and harness for the countegrity test suite.

Every test module imports its support from here: the mocks of the Discord
surface (channels, messages, ctxs, interactions), the state builders, and the
harness functions that drive the cog's folds and commands. Fixtures live in
``tests/conftest.py`` instead.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import discord

from countegrity.countegrity import Countegrity
from countegrity.ledger import Record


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
    message_type=discord.MessageType.default,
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
    message.type = message_type
    message.is_system = lambda: message.type not in (
        discord.MessageType.default,
        discord.MessageType.reply,
    )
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
    allow_intro=False,
):
    """Replace the channel state wholesale (like enable plus manual tweaks)."""
    entries = dict(ledger or {})
    if last_message_id is None and isinstance(current, int) and current > 0:
        last_message_id = entries.get(current, current)
    state = {
        "current": current,
        "last_author": last_author,
        "last_message_id": last_message_id,
        "ledger": entries,
        "notice": notice,
        "last_full_scan": None,
        "allow_same_before": allow_same_before,
        "allow_intro": allow_intro,
    }
    await cog._save_state(channel, state)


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


def payload(channel_id, message_id):
    """A raw single-message gateway payload: the delete and edit events both
    read only these two fields."""
    event = MagicMock()
    event.channel_id = channel_id
    event.message_id = message_id
    return event


def interaction_for(channel, user_id=200, *, manage_messages=True):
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


def scan_channel(channel, records):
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
            message_type=(
                discord.MessageType.pins_add if r.is_system else discord.MessageType.default
            ),
        )
        for r in records
    ]
    def history(*, limit=None, after=None, oldest_first=None):
        after_id = after.id if after else None
        return async_iter([m for m in messages if after_id is None or m.id > after_id])

    channel.history = MagicMock(side_effect=history)
    channel.delete_messages = AsyncMock()
    return messages


def real_history_channel(channel, records):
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
            message_type=(
                discord.MessageType.pins_add if r.is_system else discord.MessageType.default
            ),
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


def recency_channel(channel, records):
    """Attach a history that resolves most-recent-first like discord.py.

    ``history(limit=1, oldest_first=False)`` must yield the newest message
    first; ``oldest_first=True`` yields records oldest first.
    """
    messages = [
        make_message(
            channel,
            r.content,
            r.author_id,
            r.message_id,
            message_type=(
                discord.MessageType.pins_add if r.is_system else discord.MessageType.default
            ),
        )
        for r in records
    ]

    def history(*, limit=None, after=None, oldest_first=None):
        seq = sorted(messages, key=lambda m: m.id)
        if not oldest_first:
            seq = list(reversed(seq))
        return async_iter(seq[:limit])

    channel.history = MagicMock(side_effect=history)


async def failing_history(messages, error_after):
    """Yield *messages*, then raise HTTPException once *error_after* came out."""
    seen = 0
    for message in messages:
        yield message
        seen += 1
        if seen >= error_after:
            raise discord.HTTPException(MagicMock(status=500), "mid-iteration failure")


def wipe_channel(*, fail_history=False):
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


def wipe_state(*, kind="delete"):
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


async def ctx_for(channel):
    ctx = MagicMock()
    ctx.channel = channel
    ctx.prefix = "!"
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


def bulk_payload(channel_id, message_ids):
    """A raw bulk-delete payload: the listener reads only these two fields."""
    event = MagicMock()
    event.channel_id = channel_id
    event.message_ids = list(message_ids)
    return event


def clean_log(upto, *, base):
    """A clean alternating log of counts 1..*upto* (message id == base + n)."""
    return [rec(base + n, str(n), 100 + (n % 2)) for n in range(1, upto + 1)]


async def enable_over_log(cog, channel, log):
    """Enable *channel* over *log*, exactly as ``[p]count setchannel`` does."""
    real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(return_value=None)
    await cog.count_setchannel.callback(cog, await ctx_for(channel))


def wire_events(cog, channel):
    """Let the raw event handlers resolve *channel* from the bot."""
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)


@asynccontextmanager
async def store_cog(config, tmp_path, *, tuning=None):
    """A cog whose ledger store lives under *tmp_path* (so the file is readable)."""
    cog = Countegrity(make_bot(), config=config, store_dir=tmp_path, tuning=tuning)
    try:
        yield cog
    finally:
        await cog.cog_unload()


async def raw_config(cog, channel):
    """The channel state exactly as Red's Config stores it (scalars only)."""
    channels = await cog.config.guild(channel.guild).channels()
    return channels.get(str(channel.id))


def fetch_from_log(channel, log):
    """Resolve ``fetch_message`` in *channel* from the records in *log*."""
    by_id = {
        r.message_id: make_message(
            channel,
            r.content,
            r.author_id,
            r.message_id,
            bot=r.is_bot,
            webhook=r.webhook_id,
            message_type=(
                discord.MessageType.pins_add if r.is_system else discord.MessageType.default
            ),
        )
        for r in log
    }
    channel.fetch_message = AsyncMock(side_effect=lambda mid: by_id.get(mid))


async def cancelled_fold(cog, channel, *, page_cap=5):
    """Cancel a tail fold exactly at its save, leaving the cache ahead of the scalars.

    Replaces ``_save_state_if_unchanged`` with a wrapper that cancels its own
    task at the first call (a real await point, so the fold's ingested rows sit
    in the store cache but never reach Config) and restores the real save
    afterwards. Returns the snapshot the fold started from.
    """
    snapshot = await cog._get_state_fast(channel)
    real_save = cog._save_state_if_unchanged
    cancelled = []

    async def cancelling_save(channel_, snapshot_, new_state_):
        if not cancelled:
            cancelled.append(True)
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        return await real_save(channel_, snapshot_, new_state_)

    cog._save_state_if_unchanged = cancelling_save
    try:
        await cog._fold_tail(channel, snapshot, page_cap=page_cap)
    except asyncio.CancelledError:
        pass  # the fold cancelled itself, as a superseded catch-up does
    finally:
        cog._save_state_if_unchanged = real_save
    assert cancelled, "harness: the fold never reached its save"
    return snapshot


async def lag_checkpoint(cog, channel, log, upto, extra):
    """Leave the store cache *extra* counts ahead of the durable scalars.

    The state a catch-up or fold leaves behind when it is cancelled or fails
    between its ingest loop and its save: the cache holds the counts, the
    checkpoint does not. Returns the extended log.
    """
    base = log[-1].message_id - upto  # the clean log's message-id base
    log = log + [rec(base + n, str(n), 100 + (n % 2)) for n in extra]
    real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(return_value=None)  # force the history fold
    await cancelled_fold(cog, channel)
    # the rows moved, the durable scalars did not (the store's derived fields
    # lag them until a refresh, which is the state under test)
    entries = cog._store_for(channel).entries
    assert extra[-1] in entries, "harness: no rows past the checkpoint"
    assert (await cog._get_state(channel))["current"] == upto, "harness: no lag"
    return log
