"""Regression tests: a transient message fetch is unproven, not absence.

A fetch can find the message, prove it gone (``NotFound``), or fail
transiently (``Forbidden``/``HTTPException``/rate limit). Only the first two
are evidence: an unreadable message must never be treated as deleted, edited,
or healed.
"""

from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from tests.helpers import (
    cog_with,
    enable_channel,
    fetch_from_log,
    interaction_for,
    make_delete_notice,
    make_edit_notice,
    make_message,
    real_history_channel,
    rec,
    seed,
    standup_notice,
    wipe_channel,
    wipe_state,
)


def _http_503():
    return discord.HTTPException(MagicMock(status=503), "service unavailable")


def _forbidden():
    return discord.Forbidden(MagicMock(status=403), "missing access")


def _not_found():
    return discord.NotFound(MagicMock(status=404), "unknown message")


def _log4():
    return [
        rec(10, "1", 100),
        rec(20, "2", 101),
        rec(30, "3", 100),
        rec(40, "4", 101),
    ]


@pytest.mark.parametrize("error_factory", [_http_503, _forbidden], ids=["503", "forbidden"])
async def test_audit_anchor_transient_fetch_proves_nothing(cc, error_factory):
    """A transient anchor fetch neither raises a notice nor advances the walk;
    the section is retried next pass and then verifies normally."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, audit_section_size=2)
    log = _log4()
    real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(side_effect=error_factory())
    await seed(
        cog,
        channel,
        current=4,
        last_author=101,
        last_message_id=40,
        ledger={n: log[n - 1].message_id for n in range(1, 5)},
    )

    await cog._audit_channel(channel, drain_pages=0)

    state = await cog._get_state(channel)
    assert state["notice"] is None, "a transient anchor fetch raised a false repair notice"
    assert state["current"] == 4
    assert state["last_message_id"] == 40
    assert state["ledger"] == {1: 10, 2: 20, 3: 30, 4: 40}
    assert state.get("audit") is None, "the sweep advanced or stamped on an unproven anchor"
    channel.send.assert_not_awaited()
    channel.delete_messages.assert_not_awaited()

    # the outage clears: the same section now verifies and advances
    fetch_from_log(channel, log)
    await cog._audit_channel(channel, drain_pages=0)

    state = await cog._get_state(channel)
    assert state["notice"] is None
    audit = state.get("audit") or {}
    assert audit.get("next_top") == 2, "the walk did not advance after recovery"
    assert audit.get("sections", {}).get("1"), "the verified section was not stamped"
    assert state["current"] == 4


async def test_audit_anchor_not_found_is_still_a_real_hole(cc):
    """NotFound remains proof of absence: the anchor hole is located in the log
    and a repair notice is raised."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, audit_section_size=2)
    # counts 1, 3, 4 are in the log; count 2's anchor message is gone
    log = [rec(10, "1", 100), rec(30, "3", 100), rec(40, "4", 101)]
    real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(side_effect=_not_found())
    channel.send = AsyncMock(
        return_value=make_message(channel, "notice", 999, 900, bot=True)
    )
    await seed(
        cog,
        channel,
        current=4,
        last_author=101,
        last_message_id=40,
        ledger={1: 10, 2: 20, 3: 30, 4: 40},
    )

    await cog._audit_channel(channel, drain_pages=0)

    channel.send.assert_awaited_once()
    state = await cog._get_state(channel)
    assert state["notice"] is not None
    assert state["notice"]["missing_number"] == 2
    assert state["notice"]["known_good"] == 1
    assert state["notice"]["known_good_message_id"] == 10


async def test_prove_breach_anchor_transient_does_not_fabricate_lower_anchor(cc):
    """A transient fetch of the named anchor must not fall back to the log and
    advertise a lower (or assumed) last intact count."""
    cog, channel = cc
    log = _log4() + [rec(50, "5", 100)]
    real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(side_effect=_http_503())
    await seed(
        cog,
        channel,
        current=5,
        last_author=100,
        last_message_id=50,
        ledger={n: log[n - 1].message_id for n in range(1, 6)},
    )
    breach = {"missing_number": 4, "known_good": 3, "anchor_message_id": 30}

    assert await cog._proven_anchor_below(channel, await cog._get_state(channel), 4) is None
    assert await cog._prove_breach_anchor(channel, breach) is None
    channel.history.assert_not_called()


async def test_queued_breach_retries_transient_anchor_then_posts(cc):
    """An unprovable queued breach is retried rather than posted on a guessed
    anchor; once the fetch succeeds the proven notice is raised."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    log = _log4() + [rec(50, "5", 100)]
    real_history_channel(channel, log)
    standup_notice(channel, message_id=900)
    await seed(
        cog,
        channel,
        current=5,
        last_author=100,
        last_message_id=50,
        ledger={n: log[n - 1].message_id for n in range(1, 6)},
    )
    by_id = {
        r.message_id: make_message(channel, r.content, r.author_id, r.message_id) for r in log
    }
    calls = {"count": 0}

    async def flaky_fetch(message_id):
        if message_id == 30 and calls["count"] == 0:
            calls["count"] += 1
            raise _http_503()
        return by_id.get(message_id)

    channel.fetch_message = AsyncMock(side_effect=flaky_fetch)
    cog._queue_repair_notice(
        channel, {"missing_number": 4, "known_good": 3, "anchor_message_id": 30}
    )
    await cog._repair_notices[channel.id]

    assert calls["count"] == 1, "the transient anchor fetch was not retried"
    channel.send.assert_awaited_once()
    state = await cog._get_state(channel)
    assert state["notice"]["missing_number"] == 4
    assert state["notice"]["known_good"] == 3
    assert state["notice"]["known_good_message_id"] == 30


async def test_unprovable_queued_breach_posts_nothing_and_releases_freeze(cc):
    """A persistent transient failure posts no guessed notice and does not
    keep the channel frozen forever; the sweep retries next pass."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    log = _log4() + [rec(50, "5", 100)]
    real_history_channel(channel, log)
    standup_notice(channel, message_id=900)
    await seed(
        cog,
        channel,
        current=5,
        last_author=100,
        last_message_id=50,
        ledger={n: log[n - 1].message_id for n in range(1, 6)},
    )
    channel.fetch_message = AsyncMock(side_effect=_forbidden())
    cog._queue_repair_notice(
        channel, {"missing_number": 4, "known_good": 3, "anchor_message_id": 30}
    )
    await cog._repair_notices[channel.id]

    channel.send.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["notice"] is None
    assert channel.id not in cog._repair_args, "the channel stayed frozen on an unproven anchor"


async def test_edit_checks_treat_transient_fetch_as_unproven(cc):
    """A transient offender fetch is neither 'healed' nor 'still broken'."""
    cog, channel = cc
    state = await cog._get_state(channel)
    state.update(
        current=2,
        last_message_id=20,
        ledger={1: 10, 2: 20},
        notice=make_edit_notice(900, 2, offender_message_id=20, offender_id=101),
    )
    await cog._save_state(channel, state)
    channel.fetch_message = AsyncMock(side_effect=_http_503())
    breach = {
        "missing_number": 2,
        "known_good": 1,
        "kind": "edit",
        "offender_message_id": 20,
        "offender_id": 101,
    }

    assert await cog._breach_still_holds(channel, breach) is None
    assert await cog._try_heal_edit_notice(channel, state, 20) is None
    assert state["notice"] is not None


async def test_confirm_wipe_does_not_claim_anchor_gone_on_transient_fetch(config_fr):
    """A transient anchor fetch on the confirm button deletes nothing and
    reports a retryable failure instead of claiming the anchor is gone."""
    channel = wipe_channel()
    channel.fetch_message = AsyncMock(side_effect=_http_503())
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        await seed(cog, channel, **wipe_state())
        interaction = interaction_for(channel)

        await cog._confirm_wipe(interaction)

        interaction.followup.send.assert_awaited_once()
        reply = interaction.followup.send.await_args.args[0]
        assert "gone too" not in reply, "transient failure was reported as a missing anchor"
        channel.delete_messages.assert_not_awaited()
        state = await cog._get_state(channel)
        assert state["current"] == 5
        assert state["notice"] is not None


async def test_confirm_wipe_not_found_still_reports_anchor_gone(config_fr):
    """NotFound on the confirm button still means the anchor is gone."""
    channel = wipe_channel()
    channel.fetch_message = AsyncMock(side_effect=_not_found())
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        await seed(cog, channel, **wipe_state())
        interaction = interaction_for(channel)

        await cog._confirm_wipe(interaction)

        interaction.followup.send.assert_awaited_once()
        assert "gone too" in interaction.followup.send.await_args.args[0]
        channel.delete_messages.assert_not_awaited()
        state = await cog._get_state(channel)
        assert state["current"] == 5
        assert state["notice"] is not None


async def test_delete_notice_with_gone_anchor_and_transient_anchor_check_keeps_notice(cc):
    """Re-posting a notice whose anchor fetch is transient leaves its state
    untouched for the next pass instead of replacing it with an unproven one."""
    cog, channel = cc
    notice_msg = make_message(channel, "notice", 999, 900, bot=True)
    channel.send = AsyncMock(return_value=make_message(channel, "fresh", 999, 901, bot=True))
    by_id = {900: notice_msg}

    async def fetch(message_id):
        if message_id not in by_id:
            raise _http_503()
        return by_id[message_id]

    channel.fetch_message = AsyncMock(side_effect=fetch)
    notice = make_delete_notice(
        900, 3, known_good=2, known_good_message_id=20, known_good_author=101
    )
    await seed(
        cog,
        channel,
        current=5,
        last_message_id=50,
        ledger={1: 10, 2: 20, 3: 30, 4: 40, 5: 50},
        notice=notice,
    )
    state = await cog._get_state(channel)

    raised = await cog._ensure_notice_visible(channel, state)

    assert raised is False
    channel.send.assert_not_awaited()
    current = await cog._get_state(channel)
    assert current["notice"]["message_id"] == 900
    assert current["notice"]["known_good"] == 2
