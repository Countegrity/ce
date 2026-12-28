"""Regression tests: a missing count's notice matches what actually happened.

A count whose message is gone must be reported as gone (the delete notice),
never as an edit; and a fetched message that still reads exactly as its count
must not be diagnosed as an edit either (the log read and the fetch disagree,
so neither an edit nor a deletion is proven).
"""

from countegrity.countegrity import Tuning
from tests.helpers import (
    clean_log,
    cog_with,
    fetch_map,
    interaction_for,
    make_channel,
    make_message,
    real_history_channel,
    seed,
    standup_notice,
)

_MID = 1_000_000


def _messages(channel, numbers):
    return [make_message(channel, str(n), 100 + (n % 2), _MID + n) for n in numbers]


async def test_deleted_mid_count_at_2048_is_announced_as_deleted(config_fr):
    """Count 2048 deleted while offline (fetch returns gone) with 2049 above it
    lands in the mid-sequence breach branch: the stored notice must be a
    delete notice and the posted text must say the message is gone, not that
    it no longer reads as 2048. The admin confirm must still repair it.
    """
    tuning = Tuning(audit_section_size=3_000, history_page_sleep_seconds=0.0)
    channel, _guild = make_channel()
    total, victim = 2049, 2048
    log = clean_log(total, base=_MID)
    live_log = [r for r in log if r.content != str(victim)]
    real_history_channel(channel, live_log)
    present = [n for n in range(1, total + 1) if n != victim]
    fetch_map(channel, {_MID + n: m for n, m in zip(present, _messages(channel, present))})
    standup_notice(channel, message_id=900)

    async with cog_with(config_fr, tuning=tuning) as cog:
        await seed(
            cog,
            channel,
            current=total,
            last_author=100 + (total % 2),
            last_message_id=_MID + total,
            ledger={n: _MID + n for n in range(1, total + 1)},
        )
        await cog._audit_channel(channel, drain_pages=0)

        state = await cog._get_state(channel)
        notice = state["notice"]
        assert notice is not None
        assert notice["kind"] == "delete"
        assert notice["missing_number"] == victim
        assert notice["known_good"] == victim - 1
        text = channel.send.await_args.args[0]
        assert f"the message for count {victim} is gone" in text
        assert "no longer reads as" not in text
        assert "Edit that message back" not in text

        interaction = interaction_for(channel)
        await cog._confirm_wipe(interaction)
        state = await cog._get_state(channel)
        assert state["notice"] is None
        assert int(state["current"]) == victim - 1
        reply = interaction.followup.send.await_args.args[0]
        assert f"Channel truncated at {victim - 1}" in reply


async def test_found_count_still_reading_as_its_count_is_not_an_edit_notice(config_fr):
    """The history read lost count 3 while the fetch still returns its intact
    '3' message: the checkpoint recorded it but the replay cannot prove it.
    That is not an edit (the message still reads exactly as its count), so no
    edit notice may be posted and the intact message must not be deleted.
    """
    channel, _guild = make_channel()
    log = clean_log(5, base=_MID)
    messages = _messages(channel, range(1, 6))
    real_history_channel(channel, [r for r in log if r.content != "3"])
    fetch_map(channel, {m.id: m for m in messages})
    standup_notice(channel, message_id=900)

    async with cog_with(config_fr) as cog:
        await seed(
            cog,
            channel,
            current=5,
            last_author=101,
            last_message_id=_MID + 5,
            ledger={n: _MID + n for n in range(1, 6)},
        )
        await cog._audit_channel(channel, drain_pages=0)

        state = await cog._get_state(channel)
        notice = state["notice"]
        texts = [call.args[0] for call in channel.send.await_args_list if call.args]
        assert notice is None or notice["kind"] != "edit"
        assert not [
            text
            for text in texts
            if "no longer reads as" in text or "Edit that message back" in text
        ]
        assert messages[2].delete.await_count == 0, "count 3's intact message was deleted"


async def test_intact_fetched_tip_is_not_deleted_as_an_edit(config_fr):
    """The same misdiagnosis at the tip: the history read omitted count 5 while
    its message still reads '5'. The tip branch must not delete it or announce
    that it no longer reads as 5.
    """
    channel, _guild = make_channel()
    log = clean_log(5, base=_MID)
    messages = _messages(channel, range(1, 6))
    real_history_channel(channel, [r for r in log if r.content != "5"])
    fetch_map(channel, {m.id: m for m in messages})
    standup_notice(channel, message_id=900)

    async with cog_with(config_fr) as cog:
        await seed(
            cog,
            channel,
            current=5,
            last_author=101,
            last_message_id=_MID + 5,
            ledger={n: _MID + n for n in range(1, 6)},
        )
        await cog._audit_channel(channel, drain_pages=0)

        state = await cog._get_state(channel)
        texts = [call.args[0] for call in channel.send.await_args_list if call.args]
        assert messages[4].delete.await_count == 0, "the intact tip was deleted as an edit"
        assert not [text for text in texts if "no longer reads as" in text]
        assert state["notice"] is None
