"""Regression tests: the repair freeze holds across the breach proof window.

A queued breach freezes the channel from the moment it is queued until its
notice is saved (or the breach is dropped). Popping the queued marker before
the proof reads run opened the freeze mid-window, so a live count was accepted
over the hole and the notice was then posted against an inconsistent ledger.
"""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from countegrity.countegrity import _REPAIR_PROOF_ATTEMPTS
from tests.helpers import (
    fetch_map,
    make_message,
    payload,
    real_history_channel,
    rec,
    seed,
    standup_notice,
    wire_events,
)


def _http_503():
    return discord.HTTPException(MagicMock(status=503), "service unavailable")


def _log5():
    return [rec(i, str(i), 100 + (i % 2)) for i in range(1, 6)]


def _state5():
    return dict(
        current=5,
        last_author=101,
        last_message_id=5,
        ledger={i: i for i in range(1, 6)},
    )


async def test_freeze_holds_during_proof_and_blocks_live_count(cc):
    """The channel stays frozen while the anchor proof is in flight: a live
    count is deleted, current does not move, and the notice that then saves is
    consistent with the untouched ledger."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    wire_events(cog, channel)
    standup_notice(channel, message_id=900)
    real_history_channel(channel, _log5())
    fetch_map(
        channel,
        {i: make_message(channel, str(i), 100 + (i % 2), i) for i in (1, 2, 4, 5)},
    )
    await seed(cog, channel, **_state5())

    entered = asyncio.Event()
    release = asyncio.Event()
    real_prove = cog._prove_breach_anchor

    async def stalled_prove(channel_, breach_):
        entered.set()
        await release.wait()
        return await real_prove(channel_, breach_)

    cog._prove_breach_anchor = stalled_prove
    await cog.on_raw_message_delete(payload(channel.id, 3))  # count 3 gone
    task = cog._repair_notices[channel.id]
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert channel.id in cog._repair_args
        assert cog._frozen(channel, await cog._get_state(channel))

        live = make_message(channel, "6", 102, 6)
        await cog._handle_message(live)

        live.delete.assert_awaited_once()
        mid = await cog._get_state(channel)
        assert mid["current"] == 5, "the live count moved current over the hole"
        assert mid["notice"] is None
        assert channel.send.await_count == 0
        assert channel.id in cog._repair_args, "the freeze opened during the proof"
    finally:
        release.set()
    await task

    state = await cog._get_state(channel)
    assert state["notice"]["missing_number"] == 3
    assert state["notice"]["known_good"] == 2
    assert state["notice"]["known_good_message_id"] == 2
    assert state["current"] == 5
    assert state["ledger"] == {str(i): i for i in range(1, 6)}
    assert cog._repair_args == {}
    assert cog._frozen(channel, state)  # the saved notice keeps the freeze
    channel.send.assert_awaited_once()


async def test_breach_healed_during_proof_posts_nothing_and_unfreezes(cc):
    """A wipe resolving the hole while the proof reads run is re-checked under
    the lock: no notice is posted and the freeze is released."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    wire_events(cog, channel)
    standup_notice(channel, message_id=900)
    real_history_channel(channel, _log5())
    fetch_map(
        channel,
        {i: make_message(channel, str(i), 100 + (i % 2), i) for i in (1, 2, 4, 5)},
    )
    await seed(cog, channel, **_state5())

    entered = asyncio.Event()
    release = asyncio.Event()
    real_prove = cog._prove_breach_anchor

    async def stalled_prove(channel_, breach_):
        entered.set()
        await release.wait()
        return await real_prove(channel_, breach_)

    cog._prove_breach_anchor = stalled_prove
    await cog.on_raw_message_delete(payload(channel.id, 3))
    task = cog._repair_notices[channel.id]
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        healed = await cog._get_state(channel)
        healed["current"] = 2
        healed["ledger"] = {"1": 1, "2": 2}  # the wipe resolved the hole
        await cog._save_state(channel, healed)
    finally:
        release.set()
    await task

    channel.send.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["notice"] is None
    assert state["current"] == 2
    assert cog._repair_args == {}
    assert not cog._frozen(channel, state)


async def test_unprovable_after_retry_cap_posts_nothing_and_unfreezes(cc):
    """A persistent transient anchor fetch retries to the cap, posts no guessed
    notice, and then releases the freeze so the sweep can retry."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    standup_notice(channel, message_id=900)
    await seed(cog, channel, **_state5())
    attempts = {"count": 0}

    async def unavailable(message_id):
        attempts["count"] += 1
        raise _http_503()

    channel.fetch_message = AsyncMock(side_effect=unavailable)
    cog._queue_repair_notice(
        channel, {"missing_number": 3, "known_good": 2, "anchor_message_id": 2}
    )
    await cog._repair_notices[channel.id]

    assert attempts["count"] == _REPAIR_PROOF_ATTEMPTS
    channel.send.assert_not_awaited()
    state = await cog._get_state(channel)
    assert state["notice"] is None
    assert cog._repair_args == {}
    assert not cog._frozen(channel, state)


async def test_transient_breach_check_is_retried_not_treated_as_healed(cc):
    """A transient offender fetch (breach check returns None) keeps the freeze
    and retries within the cap instead of posting nothing immediately."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    standup_notice(channel, message_id=900)
    fetch_map(
        channel,
        {
            2: make_message(channel, "2", 101, 2),
            3: make_message(channel, "lol", 100, 3),  # broken edit
        },
    )
    real_fetch = channel.fetch_message
    failed_once = []

    async def flaky(message_id):
        if message_id == 3 and not failed_once:
            failed_once.append(True)
            assert channel.id in cog._repair_args, "freeze released on transient check"
            assert cog._frozen(channel, await cog._get_state(channel))
            raise _http_503()
        return await real_fetch(message_id)

    channel.fetch_message = AsyncMock(side_effect=flaky)
    await seed(
        cog,
        channel,
        current=5,
        last_author=101,
        last_message_id=5,
        ledger={i: i for i in range(1, 6)},
    )
    cog._queue_repair_notice(
        channel,
        {
            "missing_number": 3,
            "known_good": 2,
            "anchor_message_id": 2,
            "kind": "edit",
            "offender_message_id": 3,
            "offender_id": 100,
        },
    )
    await cog._repair_notices[channel.id]

    assert failed_once
    channel.send.assert_awaited_once()
    state = await cog._get_state(channel)
    assert state["notice"]["kind"] == "edit"
    assert state["notice"]["missing_number"] == 3
    assert cog._repair_args == {}
    assert cog._frozen(channel, state)


@pytest.mark.parametrize(
    ("second_mid", "expected_missing"), [(1, 1), (4, 3)], ids=["lower-wins", "oldest-kept"]
)
async def test_second_breach_during_proof_keeps_freeze_and_oldest(
    cc, second_mid, expected_missing
):
    """A second breach queued while the first is being proven replaces the
    debounce task without opening the freeze; the lowest missing number wins
    and the older task's teardown does not clear the new freeze marker."""
    cog, channel = cc
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    wire_events(cog, channel)
    standup_notice(channel, message_id=900)
    real_history_channel(channel, _log5())
    fetch_map(
        channel,
        {i: make_message(channel, str(i), 100 + (i % 2), i) for i in (2, 3, 4, 5)},
    )
    await seed(cog, channel, **_state5())

    entered = asyncio.Event()
    release = asyncio.Event()
    real_prove = cog._prove_breach_anchor

    async def stalled_prove(channel_, breach_):
        entered.set()
        await release.wait()
        return await real_prove(channel_, breach_)

    cog._prove_breach_anchor = stalled_prove
    await cog.on_raw_message_delete(payload(channel.id, 3))
    first_task = cog._repair_notices[channel.id]
    await asyncio.wait_for(entered.wait(), timeout=1)

    await cog.on_raw_message_delete(payload(channel.id, second_mid))
    assert channel.id in cog._repair_args
    assert cog._repair_args[channel.id]["missing_number"] == min(3, second_mid)
    assert cog._frozen(channel, await cog._get_state(channel))
    second_task = cog._repair_notices[channel.id]
    assert second_task is not first_task

    try:
        await first_task  # cancelled by the replacement
        assert channel.id in cog._repair_args, "the replaced task cleared the freeze"
        assert cog._frozen(channel, await cog._get_state(channel))
    finally:
        release.set()
    await second_task

    state = await cog._get_state(channel)
    assert state["notice"]["missing_number"] == expected_missing
    assert state["current"] == 5
    assert cog._repair_args == {}
    channel.send.assert_awaited_once()
