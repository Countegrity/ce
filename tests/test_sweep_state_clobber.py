"""Regression tests: a lock-free sweep save clobbered concurrent state.

``_audit_section`` reads history without the channel lock (a section read is
slow). A state write landing during that read -- a repair notice raised by a
deletion, an admin raising ``allow_same_before`` -- must survive the sweep's
merge/save, and a repair notice must stop the sweep from stamping the section
or the full scan fresh over the freeze.
"""

from contextlib import asynccontextmanager

import pytest

from tests.helpers import (
    clean_log,
    cog_with,
    make_channel,
    real_history_channel,
    seed,
    standup_notice,
    store_cog,
)


@asynccontextmanager
async def _counting_cog(config_fr, tmp_path, store_mode):
    if store_mode:
        async with store_cog(config_fr, tmp_path) as cog:
            yield cog
    else:
        async with cog_with(config_fr) as cog:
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


@pytest.mark.parametrize("store_mode", [True, False], ids=["store", "config"])
async def test_repair_notice_raised_mid_read_survives_the_sweep_save(
    config_fr, tmp_path, store_mode
):
    """A repair notice saved while the section read is in flight is not erased
    by the sweep's save, and the sweep does not stamp the section or the full
    scan over the freeze."""
    log = clean_log(20, base=1_000)
    channel, _guild = make_channel()
    async with _counting_cog(config_fr, tmp_path, store_mode) as cog:
        await _seed_log(cog, channel, log)
        real_history_channel(channel, log)
        standup_notice(channel, message_id=999)

        real_read = cog._read_history
        raised = []

        async def read_then_raise_notice(channel_, **kw):
            result = await real_read(channel_, **kw)
            if not raised:
                raised.append(True)
                async with cog._lock_for(channel_.id):
                    await cog._raise_notice(
                        channel_,
                        missing_number=10,
                        known_good=9,
                        anchor_message_id=log[8].message_id,
                        anchor_author=log[8].author_id,
                    )
            return result

        cog._read_history = read_then_raise_notice
        await cog._audit_section(channel, await cog._get_state(channel))

        assert raised, "harness: the section read never ran"
        state = await cog._get_state(channel)
        notice = state.get("notice")
        assert notice is not None, "the repair notice raised mid-read was erased"
        assert notice["missing_number"] == 10
        assert notice["message_id"] == 999
        audit = state.get("audit") or {}
        assert "0" not in (audit.get("sections") or {}), (
            "the sweep stamped the section fresh over a pending repair notice"
        )
        assert state.get("last_full_scan") is None, (
            "the sweep recorded a full scan over a pending repair notice"
        )
        assert state["current"] == 20
        assert state["ledger"]["10"] == log[9].message_id


@pytest.mark.parametrize("store_mode", [True, False], ids=["store", "config"])
async def test_allow_same_before_raised_mid_read_survives_the_sweep_save(
    config_fr, tmp_path, store_mode
):
    """An admin raising the author-lock limit while the section read is in
    flight keeps the raised value when the sweep merges and saves its own
    verification fields."""
    log = clean_log(20, base=1_000)
    channel, _guild = make_channel()
    async with _counting_cog(config_fr, tmp_path, store_mode) as cog:
        await _seed_log(cog, channel, log)
        real_history_channel(channel, log)

        real_read = cog._read_history
        raised = []

        async def read_then_raise_limit(channel_, **kw):
            result = await real_read(channel_, **kw)
            if not raised:
                raised.append(True)
                error = await cog._set_allow_same_before(channel_, 20)
                assert error is None
            return result

        cog._read_history = read_then_raise_limit
        await cog._audit_section(channel, await cog._get_state(channel))

        assert raised, "harness: the section read never ran"
        state = await cog._get_state(channel)
        assert state["allow_same_before"] == 20, (
            "the sweep save reverted allow_same_before raised mid-read"
        )
        assert state["current"] == 20
        audit = state.get("audit") or {}
        assert "0" in (audit.get("sections") or {}), (
            "harness: the sweep did not verify the clean section"
        )
