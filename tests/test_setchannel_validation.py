"""``[p]count setchannel``: the full-log validation, its visible wait, its queue.

Each test encodes the *desired* behaviour and fails against the previous
implementation (a capped scan whose unvalidated tail was folded read-only), so
the red run is the specification:

1. Enabling validates the *whole* log. A rule-breaking message above the old
   scan cap used to be folded over silently; it must now refuse the enable and
   delete nothing.
2. A whole-log validation of a long channel takes minutes. The reply is posted
   once ("Validating the log of #channel...") and *edited* with the running
   progress; the last edit carries the outcome.
3. The read is not a snapshot. The events the channel receives while it runs
   (new messages, deletions, edits) are queued and replayed into the
   derivation: a valid count posted mid-validation is kept, so the enabled
   checkpoint is at the true tip; a counted message deleted or edited
   mid-validation refuses the enable, as does a rule-breaking message posted
   mid-validation, because the log the scan proved is no longer the log the
   channel holds. Nothing is deleted either way. A dropped connection during
   the read refuses too: changes in that window reached no queue at all.
4. One validation per channel at a time.

The live path is driven directly (the listeners are awaited from inside the
mocked history read, which is what a concurrent event looks like to a running
validation), so the assertions are about the state the command leaves behind.
"""

import asyncio
import re
from unittest.mock import AsyncMock, MagicMock

from countegrity.countegrity import Tuning
from countegrity.enable import PendingEnable
from tests.test_countegrity import (
    _ctx_for,
    _real_history_channel,
    cog_with,
    final_reply,
    make_channel,
    make_message,
    rec,
)

_MID_BASE = 1_000_000  # message id of count n is base + n


def _clean_log(upto, *, base=_MID_BASE):
    """A clean alternating log of counts 1..*upto* (message id == base + n)."""
    return [rec(base + n, str(n), 100 + (n % 2)) for n in range(1, upto + 1)]


async def _noop():
    pass


def _hook_history(channel, records, *, at_after, hook):
    """A history read that awaits *hook* once, when it resumes after *at_after*.

    A mocked generator that awaits a listener is what a live event landing
    between two history pages looks like to the running validation.
    """
    messages = [make_message(channel, r.content, r.author_id, r.message_id) for r in records]
    fired = []

    def history(*, limit, after, oldest_first):
        after_id = after.id if after else None

        async def gen():
            if after_id == at_after and not fired:
                fired.append(True)
                await hook()
            for message in messages:
                if after_id is None or message.id > after_id:
                    yield message

        return gen()

    channel.history = MagicMock(side_effect=history)
    channel.delete_messages = AsyncMock()
    return messages


def _wire_events(cog, channel):
    """Let the message listener and the raw event handlers resolve *channel*."""
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)


def _payload(channel_id, message_id):
    payload = MagicMock()
    payload.channel_id = channel_id
    payload.message_id = message_id
    return payload


def _progress_counts(edits):
    """The "N messages read" tallies in a reply's edits, in order."""
    found = [re.search(r"([\d,]+) messages read", text) for text in edits]
    return [int(match.group(1).replace(",", "")) for match in found if match]


# --------------------------------------------------------------------------- #
# 1. the whole log is validated, not just the first capped page
# --------------------------------------------------------------------------- #


async def test_violation_beyond_the_old_scan_cap_refuses_the_enable(config_fr):
    """Enabling is accepted only for a log that replays as a clean sequence
    from 1, and is documented to delete nothing. The old enable validated one
    capped page and folded the rest read-only, so a rule-breaking message above
    the cap was enabled over silently; the full validation must refuse it."""
    log = _clean_log(150) + [rec(_MID_BASE + 151, "hello", 101)]
    channel, _guild = make_channel()
    _real_history_channel(channel, log)
    tuning = Tuning(enable_page_cap=1, enable_chunk_pages=1)
    async with cog_with(config_fr, tuning=tuning) as cog:
        ctx = await _ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)

        assert await cog._get_state(channel) is None, (
            "the log holds a non-count message at 151, beyond the old one-page "
            "scan cap; the enable accepted the channel anyway instead of "
            f"refusing it (reply: {final_reply(ctx)!r})"
        )
        assert "not a clean count sequence" in final_reply(ctx)
        assert (
            channel.delete_messages.await_count == 0
        ), "the enable deleted messages from a channel whose log it had not validated"


# --------------------------------------------------------------------------- #
# 2. the wait is visible: one reply, edited as the validation proceeds
# --------------------------------------------------------------------------- #


async def test_validation_posts_once_and_edits_its_progress(config_fr):
    """A long channel's validation takes minutes. The command posts the reply
    once and edits it with the progress ("N messages read"), and the last edit
    is the outcome; the old enable read one capped page and answered in a fresh
    message, so a long wait was indistinguishable from a hang."""
    N = 250
    log = _clean_log(N)
    channel, _guild = make_channel()
    _real_history_channel(channel, log)
    tuning = Tuning(enable_chunk_pages=1)  # 100-record chunks: 2 progress edits
    async with cog_with(config_fr, tuning=tuning) as cog:
        ctx = await _ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)

        assert ctx.send.await_count == 1, (
            "the command posted more than one message; the reply must be posted "
            "once and edited while the validation runs"
        )
        posted = ctx.send.await_args.args[0]
        assert "Validating" in posted, f"the first reply is not a wait notice: {posted!r}"

        edits = [call.kwargs["content"] for call in ctx.send.return_value.edit.await_args_list]
        counts = _progress_counts(edits)
        assert len(counts) >= 2, (
            "the reply was never edited with the running progress (edits: "
            f"{edits!r}), so the admin stares at a static message for a whole "
            "log read"
        )
        assert counts == sorted(counts), f"progress went backwards: {counts!r}"
        assert counts[-1] <= N, f"progress claimed more records than the log holds: {counts!r}"
        assert "Counting enabled" in edits[-1], f"the last edit is not the outcome: {edits[-1]!r}"
        assert f"Next count: {N + 1}" in edits[-1]


# --------------------------------------------------------------------------- #
# 3. events during the validation are queued and replayed
# --------------------------------------------------------------------------- #


async def test_count_posted_during_validation_is_replayed(config_fr):
    """The read is not a snapshot: a count posted while the validation runs is
    not in the log the scan read. Its event is queued and replayed into the
    derivation, so the enabled checkpoint is at the true tip and the count is
    never judged -- and deleted -- by the path that runs after the enable."""
    N = 250
    log = _clean_log(N)
    channel, _guild = make_channel()
    live = make_message(channel, str(N + 1), 100 + ((N + 1) % 2), _MID_BASE + N + 1)
    tuning = Tuning(enable_chunk_pages=1)
    async with cog_with(config_fr, tuning=tuning) as cog:
        _wire_events(cog, channel)
        _hook_history(
            channel,
            log,
            at_after=_MID_BASE + 100,
            hook=lambda: cog.on_message_without_command(live),
        )
        ctx = await _ctx_for(channel)
        await asyncio.wait_for(cog.count_setchannel.callback(cog, ctx), timeout=5)

        state = await cog._get_state(channel)
        assert state is not None and int(state["current"]) == N + 1, (
            f"count {N + 1} was posted while the log was being validated and the "
            f"enabled checkpoint is {state and state['current']}, not {N + 1}: the "
            "event was dropped instead of replayed"
        )
        assert f"Next count: {N + 2}" in final_reply(ctx), (
            "the enable reply speaks from the scan's snapshot instead of the "
            "replayed checkpoint"
        )
        assert not live.delete.await_count, "the replayed count was judged again and deleted"
        assert channel.id not in cog._pending_enables, "the event queue was left registered"


async def test_counted_message_deleted_during_validation_refuses_the_enable(config_fr):
    """A message the scan counted is deleted while the validation runs: the log
    the scan proved is no longer the log the channel holds, so the enable must
    refuse (nothing is enabled, nothing is deleted) and the admin rerun it."""
    N = 250
    log = _clean_log(N)
    channel, _guild = make_channel()
    tuning = Tuning(enable_chunk_pages=1)
    async with cog_with(config_fr, tuning=tuning) as cog:
        _wire_events(cog, channel)
        _hook_history(
            channel,
            log,
            at_after=_MID_BASE + 100,  # count 50 (chunk 1) was already validated
            hook=lambda: cog.on_raw_message_delete(_payload(channel.id, _MID_BASE + 50)),
        )
        ctx = await _ctx_for(channel)
        await asyncio.wait_for(cog.count_setchannel.callback(cog, ctx), timeout=5)

        assert await cog._get_state(channel) is None, (
            "count 50's message was deleted while the validation ran, so the "
            "derived checkpoint counts a message that does not exist; the enable "
            f"accepted it anyway (reply: {final_reply(ctx)!r})"
        )
        text = final_reply(ctx)
        assert "changed while its log was being validated" in text
        assert "count 50" in text, f"the refusal does not name the breach: {text!r}"
        assert channel.delete_messages.await_count == 0


async def test_counted_message_edited_during_validation_refuses_the_enable(config_fr):
    """The same for an edit: the content the scan validated is not what the
    channel holds any more, so the derivation cannot be trusted and the enable
    is refused."""
    N = 250
    log = _clean_log(N)
    channel, _guild = make_channel()
    tuning = Tuning(enable_chunk_pages=1)
    async with cog_with(config_fr, tuning=tuning) as cog:
        _wire_events(cog, channel)
        _hook_history(
            channel,
            log,
            at_after=_MID_BASE + 100,
            hook=lambda: cog.on_raw_message_edit(_payload(channel.id, _MID_BASE + 50)),
        )
        ctx = await _ctx_for(channel)
        await asyncio.wait_for(cog.count_setchannel.callback(cog, ctx), timeout=5)

        assert await cog._get_state(channel) is None, (
            "count 50's message was edited while the validation ran, so the "
            "content the scan validated is not what the channel holds; the "
            f"enable accepted it anyway (reply: {final_reply(ctx)!r})"
        )
        assert "changed while its log was being validated" in final_reply(ctx)


async def test_rule_breaking_message_posted_during_validation_refuses_the_enable(config_fr):
    """A message posted while the validation runs is part of the log the enable
    is judged on. A non-count one makes the whole log not a clean sequence, so
    the enable refuses -- and deletes nothing, unlike the live path, which
    would have deleted it once the channel was enabled."""
    N = 250
    log = _clean_log(N)
    channel, _guild = make_channel()
    live = make_message(channel, "hello", 101, _MID_BASE + N + 1)
    tuning = Tuning(enable_chunk_pages=1)
    async with cog_with(config_fr, tuning=tuning) as cog:
        _wire_events(cog, channel)
        _hook_history(
            channel,
            log,
            at_after=_MID_BASE + 100,
            hook=lambda: cog.on_message_without_command(live),
        )
        ctx = await _ctx_for(channel)
        await asyncio.wait_for(cog.count_setchannel.callback(cog, ctx), timeout=5)

        assert await cog._get_state(channel) is None, (
            "a non-count message was posted while the validation ran; the enable "
            f"accepted the channel anyway (reply: {final_reply(ctx)!r})"
        )
        assert "changed while its log was being validated" in final_reply(ctx)
        assert not live.delete.await_count, "the enable deleted a message while refusing"


async def test_gateway_gap_during_validation_refuses_the_enable(config_fr):
    """Events only reach the queue while the bot is connected. A validation
    that ran through a disconnect read a log whose changes it could not have
    seen, so the enable must refuse rather than adopt it."""
    N = 250
    log = _clean_log(N)
    channel, _guild = make_channel()
    tuning = Tuning(enable_chunk_pages=1)

    async def drop_and_reconnect():
        await cog.on_gateway_disconnect()
        await cog.on_gateway_connect()

    async with cog_with(config_fr, tuning=tuning) as cog:
        _wire_events(cog, channel)
        _hook_history(channel, log, at_after=_MID_BASE + 100, hook=drop_and_reconnect)
        ctx = await _ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)

        assert await cog._get_state(channel) is None, (
            "the websocket dropped while the log was read, so changes could not "
            "have reached the event queue; the enable adopted the derivation anyway "
            f"(reply: {final_reply(ctx)!r})"
        )
        assert "lost its connection" in final_reply(ctx)


# --------------------------------------------------------------------------- #
# 4. one validation per channel at a time
# --------------------------------------------------------------------------- #


async def test_setchannel_during_a_running_validation_is_refused(config_fr):
    """Two validations of the same channel would each queue the channel's
    events and race to enable it, so the second invocation must be refused
    while the first runs."""
    log = _clean_log(3)
    channel, _guild = make_channel()
    _real_history_channel(channel, log)
    async with cog_with(config_fr) as cog:
        cog._pending_enables[channel.id] = PendingEnable()
        ctx = await _ctx_for(channel)
        await cog.count_setchannel.callback(cog, ctx)

        assert await cog._get_state(channel) is None
        assert "already" in ctx.send.await_args.args[0].lower(), (
            f"a second setchannel ran during a running validation: "
            f"{ctx.send.await_args.args[0]!r}"
        )
