"""Go-live findings, round two: the tamper and repair paths of a valid channel.

A second pass over a healthy, integrity-intact counting channel (the first
batch is pinned in ``test_regressions.py`` and ``test_golive_findings.py``);
the channel here has counted correctly from 1 and is about to be enforced
live. Each test encodes the *desired* behaviour and currently fails, so the red
run is the bug report:

1. A repair notice can advertise a "last intact count" whose message is gone.
   ``_audit_section``'s anchor-gone branch raises for the section's anchor
   without proving the count below it, and ``_confirm_wipe`` refuses exactly
   that notice ("The anchor count message is gone too... a fresh scan will
   raise a new repair notice") while a fresh scan raises the identical notice.
   A purge that spans a section boundary therefore freezes the channel with no
   exit at all: ``_handle_message`` deletes every message posted, and the
   freeze is only lifted by hand.
2. ``_recover_unproven_checkpoint`` compares its re-derivation against the
   *highest number anywhere in the log*, so one stray off-sequence message
   (posted while the bot was down, or left after Manage Messages was revoked)
   turns a provable, intact log into a "missing count" freeze, and confirming
   it deletes every real count above the checkpoint.
3. Bulk deletions never reach the live path: discord.py reports a multi-select
   delete (and any purge by another bot or by ``[p]cleanup``) only as
   ``on_raw_bulk_message_delete``, which the cog does not listen to. A purged
   tip neither rolls back nor raises a notice, so the checkpoint keeps claiming
   counts whose messages are gone and the users' real next count is deleted as
   a duplicate until the daily sweep re-derives that section (up to
   ``audit_freshness_hours`` later).
4. ``_breach_source`` reports any message it can still fetch as an "edit", so a
   recorded count the replay rejected for a *rule* reason (the author lock) is
   diagnosed as "no longer reads as its count": at the tip the sweep deletes a
   message whose content is exactly its count and posts a false reason, and
   mid-log it asks the author to edit that message back to what it already
   says.
5. An empty section read is treated as "retry later" although ``_read_history``
   marks a failed or partial read truncated. When a deletion leaves the
   section's anchor as the newest message, the walk parks, no notice is raised
   and the checkpoint keeps claiming the deleted count, so the live path
   deletes the count the users actually post (as a duplicate of the checkpoint)
   with nothing but a transient notice to explain it.

Findings 1 and 5 need more than one audit section, so those tests scale the
tuning down (``audit_section_size``) exactly as the rest of the suite does
rather than mutating the production constant.

The live path is driven directly (as the rest of this suite does) rather than
through the listener, so the assertions are about the state the handlers leave
behind, not about any lock.
"""

from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from countegrity.countegrity import Tuning
from tests.test_countegrity import (
    _ctx_for,
    _interaction_for,
    _real_history_channel,
    cog_with,
    fetch_map,
    make_channel,
    make_message,
    rec,
    seed,
    standup_notice,
)

_MID = 1_000_000  # message id of count n is _MID + n


def _clean_log(upto, *, base=_MID):
    """A clean alternating log of counts 1..*upto* (message id == base + n)."""
    return [rec(base + n, str(n), 100 + (n % 2)) for n in range(1, upto + 1)]


def _messages(channel, upto, *, base=_MID):
    """The message mocks matching :func:`_clean_log` (for ``fetch_message``)."""
    return [make_message(channel, str(n), 100 + (n % 2), base + n) for n in range(1, upto + 1)]


async def _enable(cog, channel, log):
    """Enable *channel* over *log*, exactly as ``[p]count setchannel`` does."""
    _real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(return_value=None)
    await cog.count_setchannel.callback(cog, await _ctx_for(channel))


def _rehome(channel, log):
    """Point the channel's history at *log* (a tamper the bot saw no event for)."""
    _real_history_channel(channel, log)


async def _offline_tamper(cog):
    """A gateway gap, so every section verified before it must be re-derived.

    A deletion the bot was down for arrives with no event at all, which leaves
    the log as the only witness: the gap end invalidates the enable scan's
    freshness stamps (``_last_gap_ended_at``), exactly as a reconnect does.
    """
    await cog.on_gateway_disconnect()
    await cog.on_gateway_connect()


def _wire_events(cog, channel):
    """Let the raw event handlers resolve *channel* from the bot."""
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)


def _wire_author_lock_channel(channel, authors):
    """Wire *channel* to the counts in *authors* (message id == 10 * count).

    Every message reads exactly as its number; only the author lock is broken,
    so a replay under ``allow_same_before=0`` rejects the repeating-author count
    while nothing about the log's content is wrong. Returns the message mocks.
    """
    records = [rec(10 * n, str(n), author) for n, author in authors.items()]
    messages = [make_message(channel, str(n), author, 10 * n) for n, author in authors.items()]
    _real_history_channel(channel, records)
    fetch_map(channel, {m.id: m for m in messages})
    return messages


def _delete_payload(channel_id, message_id):
    """A raw single-message delete payload."""
    payload = MagicMock()
    payload.channel_id = channel_id
    payload.message_id = message_id
    return payload


def _bulk_payload(channel_id, message_ids):
    """The real bulk-delete event discord.py dispatches (``on_raw_bulk_message_delete``)."""
    return discord.RawBulkMessageDeleteEvent(
        {"channel_id": str(channel_id), "ids": [str(i) for i in message_ids]}
    )


@pytest.fixture
async def cc(config_fr):
    """A store-mode cog with counting enabled in a fresh channel (store mode via
    the auto-detected Red data dir, as the rest of the suite)."""
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        assert cog._store_mode()
        yield cog, channel


# --------------------------------------------------------------------------- #
# 1. a purge across a section boundary leaves a notice nobody can confirm
# --------------------------------------------------------------------------- #


async def test_a_purge_across_a_section_boundary_leaves_a_repairable_freeze(config_fr):
    """The repair notice must name a "last intact count" that still exists, or
    the freeze has no exit. A mod multi-select (or a cleanup the bot was down
    for) that removes counts 8, 9 and 10 leaves the top section ``[10..10]``
    with a missing anchor (9): the sweep raises for 9 with ``known_good`` 8
    without checking that 8 is still there, and ``_confirm_wipe`` then refuses
    precisely that notice -- while every later pass raises the identical one.
    """
    tuning = Tuning(audit_section_size=3)  # count 10's section is [10..10], anchor 9
    channel, _guild = make_channel()
    log = _clean_log(10)
    async with cog_with(config_fr, tuning=tuning) as cog:
        await _enable(cog, channel, log)
        standup_notice(channel, message_id=900)
        # the purge: counts 8, 9 and 10 are gone and no event ever arrived
        _rehome(channel, log[:7])
        fetch_map(channel, {m.id: m for m in _messages(channel, 7)})
        await _offline_tamper(cog)

        await cog._audit_channel(channel)
        state = await cog._get_state(channel)
        notice = state["notice"]
        if notice is None:
            # a silent rollback to the derivation is a fine resolution here:
            # 8, 9 and 10 all went, so nothing is missing above count 7
            assert int(state["current"]) < 10
            return
        interaction = _interaction_for(channel)
        await cog._confirm_wipe(interaction)
        state = await cog._get_state(channel)
        refusals = [call.args[0] for call in interaction.followup.send.await_args_list]
        assert state["notice"] is None, (
            f"the repair notice for count {notice['missing_number']} advertises "
            f"{notice['known_good']} as the last intact count, but that count's message "
            f"is gone too ({notice['known_good_message_id']}): the admin's confirm is "
            f"refused ({refusals!r}), a fresh scan raises the identical notice, and "
            "every message posted until then is deleted -- the freeze has no exit"
        )
        assert int(state["current"]) < 10


# --------------------------------------------------------------------------- #
# 2. a stray off-sequence message reads as a missing count during recovery
# --------------------------------------------------------------------------- #


async def test_lost_store_recovery_is_not_fooled_by_a_stray_number(config_fr):
    """A lost or corrupt store file leaves the log as the only source of truth,
    and the re-derivation must be compared against the *checkpoint*, not against
    the highest number anywhere in the log: a stray off-sequence message backs
    no ledger row (it is a rule-3 violation for the sweep's deletion gate), so
    reading it as a hole freezes an intact channel on a notice whose repair
    would delete every real count above the checkpoint.
    """
    channel, _guild = make_channel()
    log = _clean_log(10)
    async with cog_with(config_fr) as cog:
        await _enable(cog, channel, log)
        # the documented failure mode: Config keeps the scalars, the rows are
        # lost (test_store_cog's corrupt-file boot leaves the same state)
        await cog._drop_store(channel.id)
        stray = rec(_MID + 5000, "5000", 777)
        _rehome(channel, log + [stray])
        standup_notice(channel)
        fetch_map(channel, {m.id: m for m in _messages(channel, 10)})

        for _ in range(3):  # the recovery raises on the first pass
            await cog._audit_channel(channel)
            state = await cog._get_state(channel)
            if state["notice"] is not None:
                break
        state = await cog._get_state(channel)
        assert state["notice"] is None, (
            "the log is a complete alternating 1..10 sequence plus one stray "
            f"off-sequence number, yet the lost-store recovery froze the channel on "
            f"{state['notice']}: a re-derivation proves exactly the checkpoint (10), "
            "and confirming that notice would delete every real count above it"
        )
        assert int(state["current"]) == 10
        assert len(cog._entries_of(state)) == 10, (
            "the re-derived rows were not adopted, so the live path stays stood down "
            "on a channel the log proves"
        )


# --------------------------------------------------------------------------- #
# 3. bulk deletions are invisible to the live path
# --------------------------------------------------------------------------- #


async def test_bulk_delete_of_the_tip_is_handled_on_arrival(cc):
    """discord.py reports a multi-select delete -- and any purge by another bot
    or by ``[p]cleanup`` -- only as ``on_raw_bulk_message_delete``; it
    dispatches ``raw_message_delete`` per message only for single deletions.
    Without that listener a purged tip neither rolls back nor raises a notice,
    so the checkpoint keeps claiming counts whose messages are gone and the
    users' real next count is deleted as a duplicate (until the sweep re-derives
    that section, up to ``audit_freshness_hours`` later). The purged suffix must
    resolve exactly like a single deleted tip: the ids handled newest-first (or
    as one set), since counts 18-20 leave no hole below them.
    """
    cog, channel = cc
    log = _clean_log(20)
    await _enable(cog, channel, log)
    _wire_events(cog, channel)

    listener = getattr(cog, "on_raw_bulk_message_delete", None)
    assert listener is not None, (
        "the cog has no on_raw_bulk_message_delete listener, so a bulk purge is "
        "never seen: a multi-select delete of counts 18-20 leaves the checkpoint "
        "claiming 20 and every count the users post is deleted"
    )
    # counts 18, 19 and 20 are purged: the users see 17 as the last count
    _rehome(channel, log[:17])
    fetch_map(channel, {m.id: m for m in _messages(channel, 17)})
    await listener(_bulk_payload(channel.id, [_MID + 18, _MID + 19, _MID + 20]))

    state = await cog._get_state(channel)
    assert state["notice"] is None, (
        "the purged counts 18-20 leave no hole (everything below them is still "
        f"provable), yet the channel froze on {state['notice']}"
    )
    assert int(state["current"]) == 17, (
        "after the bulk delete of counts 18-20 the checkpoint still says "
        f"{state['current']}: the purged tip must roll back like a single deleted "
        "count does, or the next count the users post is rejected"
    )
    live = make_message(channel, "18", 100 + (18 % 2), _MID + 100_018)
    await cog._handle_message(live)
    assert (
        not live.delete.await_count
    ), "the real next count (18) was deleted: the checkpoint was still claiming it"


async def test_single_delete_of_the_tip_is_handled_on_arrival(cc):
    """Control for the test above, which passes today: the same deletion
    reported one message at a time is rolled back on arrival, and that asymmetry
    is what makes the bulk-delete gap an oversight rather than policy."""
    cog, channel = cc
    log = _clean_log(20)
    await _enable(cog, channel, log)
    _wire_events(cog, channel)
    _rehome(channel, log[:19])  # count 20's message is gone
    fetch_map(channel, {m.id: m for m in _messages(channel, 19)})

    await cog.on_raw_message_delete(_delete_payload(channel.id, _MID + 20))

    state = await cog._get_state(channel)
    assert state["notice"] is None
    assert int(state["current"]) == 19
    assert len(cog._entries_of(state)) == 19


# --------------------------------------------------------------------------- #
# 4. a count that still reads as its count is diagnosed as an "edit"
# --------------------------------------------------------------------------- #


async def test_intact_tip_count_is_not_reported_as_an_edit(cc):
    """``_breach_source`` calls any message it can still fetch an "edit", so a
    recorded count the replay rejected for a *rule* reason is diagnosed as a
    content change -- and the tip branch then deletes the message. Here count 5
    reads exactly "5" and is the sequence's own next count; the stored ledger
    had its author lock open (``_live_ledger`` recovers the author from the tip
    message and leaves the lock open when that fetch fails), so the only
    disagreement is a rule-4 one. Deleting user data on that misdiagnosis and
    telling them it "no longer reads as 5" is wrong either way.
    """
    cog, channel = cc
    # count 5 repeats count 4's author: the content of every message is fine
    messages = _wire_author_lock_channel(channel, {1: 100, 2: 101, 3: 100, 4: 101, 5: 101})
    standup_notice(channel, message_id=900)
    await seed(
        cog,
        channel,
        current=5,
        last_author=None,  # the lock the live path leaves open after a failed tip fetch
        last_message_id=50,
        ledger={1: 10, 2: 20, 3: 30, 4: 40, 5: 50},
    )

    await cog._audit_channel(channel)

    tips = [call.args[0] for call in channel.send.await_args_list if call.args]
    assert messages[4].delete.await_count == 0, (
        "the sweep deleted count 5's message, whose content is exactly '5': the "
        "replay rejected it for the author lock (its author also counted 4), not "
        "because its content changed"
    )
    false_edits = [text for text in tips if "no longer reads as" in text]
    assert (
        not false_edits
    ), f"the sweep posted {false_edits!r} for a message that reads exactly '5'"
    state = await cog._get_state(channel)
    notice = state["notice"]
    assert notice is None or notice["kind"] != "edit", (
        f"the sweep raised an {notice['kind']}-kind repair notice for count 5, whose "
        "message still reads exactly '5'"
    )


async def test_intact_mid_count_is_not_reported_as_an_edit(cc):
    """The same misdiagnosis below the tip: count 6 reads exactly "6" (its
    author also counted 5), so the notice must not claim it no longer reads as
    6 -- the rendered text then instructs the author to "edit that message back
    to 6" and invites an admin to truncate the counts after it. What a *rule*
    breach below the tip should raise is deliberately not prescribed here; the
    misdiagnosis is.
    """
    cog, channel = cc
    # counts 1-5 are clean; count 6 repeats count 5's author
    messages = _wire_author_lock_channel(
        channel, {1: 100, 2: 101, 3: 100, 4: 101, 5: 100, 6: 100, 7: 101}
    )
    standup_notice(channel, message_id=900)
    await seed(
        cog,
        channel,
        current=7,
        last_author=None,
        last_message_id=70,
        ledger={1: 10, 2: 20, 3: 30, 4: 40, 5: 50, 6: 60, 7: 70},
    )

    await cog._audit_channel(channel)

    state = await cog._get_state(channel)
    notice = state["notice"]
    texts = [call.args[0] for call in channel.send.await_args_list if call.args]
    assert messages[5].delete.await_count == 0, "count 6's message backs a ledger row"
    assert notice is None or notice["kind"] != "edit", (
        f"the sweep raised an {notice['kind']}-kind notice for count 6, whose message "
        "still reads exactly '6': the replay rejected it for the author lock (6 has "
        "the same author as 5), not because its content changed"
    )
    assert not [text for text in texts if "Edit that message back" in text], (
        f"the notice asks the author to edit a message back to what it already says: " f"{texts!r}"
    )


# --------------------------------------------------------------------------- #
# 5. an empty section read parks the walk
# --------------------------------------------------------------------------- #


async def test_a_deleted_tip_in_a_deep_section_does_not_park_the_walk(config_fr):
    """An empty (non-truncated) section read is conclusive: ``_read_history``
    marks a failed or partial read ``truncated=True``, so "no records" means the
    span really holds nothing. When the deleted count is the section's whole
    span, ``_audit_section`` answers "retry later" instead: the walk never
    advances, no notice is raised, and the checkpoint keeps claiming the deleted
    count -- so the live path deletes the count the users actually post (9 reads
    as a duplicate of the checkpoint's 10, 11 as a gap jump) with nothing but a
    30-second transient notice to explain it.
    """
    tuning = Tuning(audit_section_size=3)  # count 10's section is [10..10], anchor 9
    channel, _guild = make_channel()
    log = _clean_log(10)
    async with cog_with(config_fr, tuning=tuning) as cog:
        await _enable(cog, channel, log)
        standup_notice(channel, message_id=900)
        # count 10's message is gone and count 9 is the newest message left
        _rehome(channel, log[:9])
        fetch_map(channel, {m.id: m for m in _messages(channel, 9)})
        await _offline_tamper(cog)
        for _ in range(4):
            await cog._audit_channel(channel)

        state = await cog._get_state(channel)
        assert state["notice"] is not None or int(state["current"]) < 10, (
            "the sweep read nothing after the section's anchor (count 9, the newest "
            "message left) and parked: no repair notice, no rollback, and the "
            f"checkpoint still claims {state['current']} although its message is "
            "gone -- every count the users post is deleted, as a duplicate or a gap "
            "jump, with only a transient notice to explain it"
        )
