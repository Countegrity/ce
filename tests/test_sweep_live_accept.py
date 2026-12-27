"""Regression tests: a live count accepted mid-read must not drop the sweep.

``_audit_section`` reads history without the channel lock. When live traffic
accepts the next count during that read, the sweep's verification is rebased
onto the fresh checkpoint (preserving the live row and tip), the walk advances
and a rotation can complete; a backward checkpoint move or a repair notice
raised mid-read still refuses to stamp the section.
"""

from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from countegrity.countegrity import Tuning
from tests.helpers import (
    clean_log,
    cog_with,
    fetch_from_log,
    make_channel,
    make_message,
    real_history_channel,
    seed,
    standup_notice,
    store_cog,
)


@asynccontextmanager
async def _counting_cog(config_fr, tmp_path, store_mode, tuning=None):
    if store_mode:
        async with store_cog(config_fr, tmp_path, tuning=tuning) as cog:
            yield cog
    else:
        async with cog_with(config_fr, tuning=tuning) as cog:
            cog._store_dir = None
            assert not cog._store_mode()
            yield cog


async def _seed_log(cog, channel, log):
    await seed(
        cog,
        channel,
        current=len(log),
        last_author=log[-1].author_id,
        last_message_id=log[-1].message_id,
        ledger={n: log[n - 1].message_id for n in range(1, len(log) + 1)},
    )


def _live_message(channel, number, *, base):
    return make_message(channel, str(number), 100 + (number % 2), base + number)


@pytest.mark.parametrize("store_mode", [True, False], ids=["store", "config"])
async def test_live_accept_mid_read_persists_verification_and_rotation(
    config_fr, tmp_path, store_mode
):
    """A count accepted while the section is re-derived is preserved and the
    walk/stamp/last_full_scan are still saved; the follow-up pass skips."""
    log = clean_log(20, base=1_000)
    channel, _guild = make_channel()
    async with _counting_cog(config_fr, tmp_path, store_mode) as cog:
        await _seed_log(cog, channel, log)
        real_history_channel(channel, log)
        live = _live_message(channel, 21, base=1_000)

        real_read = cog._read_history
        accepted = []

        async def read_then_accept(channel_, **kw):
            result = await real_read(channel_, **kw)
            if kw.get("span_top") is not None and not accepted:
                accepted.append(True)
                async with cog._lock_for(channel_.id):
                    await cog._handle_message(live)
            return result

        cog._read_history = read_then_accept
        await cog._audit_channel(channel, drain_pages=0)

        assert accepted, "harness: the section read never ran"
        state = await cog._get_state(channel)
        assert state["current"] == 21
        assert state["last_message_id"] == 1021
        assert state["last_author"] == 101
        assert state["ledger"]["20"] == 1020
        assert state["ledger"]["21"] == 1021
        audit = state.get("audit") or {}
        assert audit["sections"].get("0"), "the sweep dropped the freshness stamp"
        assert audit["next_top"] == 0, "the walk did not advance past the section"
        assert state["last_full_scan"] is not None, "rotation completion was dropped"

        calls = channel.history.call_count
        await cog._audit_channel(channel, drain_pages=0)
        assert channel.history.call_count == calls, "follow-up pass re-read a fresh section"
        state = await cog._get_state(channel)
        assert state["current"] == 21
        assert state["last_full_scan"] is not None


@pytest.mark.parametrize("store_mode", [True, False], ids=["store", "config"])
async def test_live_accepts_through_a_walk_still_complete_the_rotation(
    config_fr, tmp_path, store_mode
):
    """Live counts landing mid-read on both sections of a two-section rotation
    keep the walk moving and still stamp completion."""
    log = clean_log(10, base=1_000)
    channel, _guild = make_channel()
    tuning = replace(Tuning(), audit_section_size=5)
    async with _counting_cog(config_fr, tmp_path, store_mode, tuning=tuning) as cog:
        await _seed_log(cog, channel, log)
        real_history_channel(channel, log)
        fetch_from_log(channel, log)
        lives = [
            _live_message(channel, 11, base=1_000),
            _live_message(channel, 12, base=1_000),
        ]

        real_read = cog._read_history
        accepted = []

        async def read_then_accept(channel_, **kw):
            result = await real_read(channel_, **kw)
            if kw.get("span_top") is not None and len(accepted) < len(lives):
                live = lives[len(accepted)]
                accepted.append(True)
                async with cog._lock_for(channel_.id):
                    await cog._handle_message(live)
            return result

        cog._read_history = read_then_accept
        await cog._audit_channel(channel, drain_pages=0)
        state = await cog._get_state(channel)
        assert state["current"] == 11
        assert state["audit"]["next_top"] == 5
        assert state["audit"]["sections"].get("1")
        assert state["last_full_scan"] is None

        await cog._audit_channel(channel, drain_pages=0)
        assert len(accepted) == 2, "harness: the second section read never ran"
        state = await cog._get_state(channel)
        assert state["current"] == 12
        assert state["ledger"]["11"] == 1011
        assert state["ledger"]["12"] == 1012
        assert state["audit"]["next_top"] == 0
        assert state["audit"]["sections"].get("0")
        assert state["last_full_scan"] is not None


@pytest.mark.parametrize("store_mode", [True, False], ids=["store", "config"])
async def test_repair_notice_mid_read_still_prevents_stamping_after_a_live_accept(
    config_fr, tmp_path, store_mode
):
    """A freeze raised mid-read wins over the forward merge: the live count is
    kept, the notice survives, and nothing is stamped fresh over the freeze."""
    log = clean_log(20, base=1_000)
    channel, _guild = make_channel()
    async with _counting_cog(config_fr, tmp_path, store_mode) as cog:
        await _seed_log(cog, channel, log)
        real_history_channel(channel, log)
        standup_notice(channel, message_id=999)
        live = _live_message(channel, 21, base=1_000)

        real_read = cog._read_history
        raised = []

        async def read_then_freeze(channel_, **kw):
            result = await real_read(channel_, **kw)
            if kw.get("span_top") is not None and not raised:
                raised.append(True)
                async with cog._lock_for(channel_.id):
                    await cog._handle_message(live)
                    await cog._raise_notice(
                        channel_,
                        missing_number=10,
                        known_good=9,
                        anchor_message_id=log[8].message_id,
                        anchor_author=log[8].author_id,
                    )
            return result

        cog._read_history = read_then_freeze
        await cog._audit_channel(channel, drain_pages=0)

        assert raised, "harness: the section read never ran"
        state = await cog._get_state(channel)
        assert state["current"] == 21
        assert state["ledger"]["21"] == 1021
        assert state["notice"] is not None
        assert state["notice"]["missing_number"] == 10
        assert "0" not in ((state.get("audit") or {}).get("sections") or {})
        assert state["last_full_scan"] is None


@pytest.mark.parametrize("store_mode", [True, False], ids=["store", "config"])
async def test_checkpoint_rolled_back_mid_read_is_not_stamped(
    config_fr, tmp_path, store_mode
):
    """A backward checkpoint move during the read means the section is no
    longer provable: the sweep refuses to stamp or advance the walk."""
    log = clean_log(20, base=1_000)
    channel, _guild = make_channel()
    async with _counting_cog(config_fr, tmp_path, store_mode) as cog:
        await _seed_log(cog, channel, log)
        real_history_channel(channel, log)
        fetch_from_log(channel, log)

        real_read = cog._read_history
        rolled = []

        async def read_then_rollback(channel_, **kw):
            result = await real_read(channel_, **kw)
            if kw.get("span_top") is not None and not rolled:
                rolled.append(True)
                async with cog._lock_for(channel_.id):
                    fresh = await cog._get_state_fast(channel_)
                    cog._roll_back_state(
                        fresh, 19, last_author=101, last_message_id=1019
                    )
                    await cog._save_state(channel_, fresh)
            return result

        cog._read_history = read_then_rollback
        await cog._audit_section(channel, await cog._get_state(channel))

        assert rolled, "harness: the section read never ran"
        state = await cog._get_state(channel)
        assert state["current"] == 19
        assert "20" not in state["ledger"]
        assert "0" not in ((state.get("audit") or {}).get("sections") or {})
        assert state["last_full_scan"] is None
