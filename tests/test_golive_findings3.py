"""Go-live findings, round three: the durability and freeze edges of a valid channel.

A third pass over the same healthy, integrity-intact counting channel (rounds
one and two are pinned in ``test_regressions.py``, ``test_golive_findings.py``
and ``test_golive_findings2.py``). Each test encodes the *desired* behaviour and
currently fails, so the red run is the bug report:

1. A store cache left ahead of the durable checkpoint (a cancelled or
   superseded catch-up -- the routine state ``refresh_cache`` exists for) can
   have its checkpoint persisted without its rows ever reaching the store
   *file*: ``refresh_cache`` moves the cache's mask onto those rows and
   :meth:`LedgerStore.sync` then short-circuits on "the number set is
   unchanged" while the file still lags. The file is the durable ledger, so a
   restart drops the rows (the checkpoint stops being provable and the sweep
   re-reads the whole log), and the next live accept appends its record at the
   wrong slot of the file -- leaving a file that claims counts it does not
   hold.
2. A repair notice raised from a live event (delete or edit) advertises
   ``known_good = number - 1`` without proving that count's message still
   exists; a deletion the bot slept through never reported it, so the message
   may be gone. ``_confirm_wipe`` refuses exactly such a notice ("The anchor
   count message is gone too... a fresh scan will raise a new repair notice"),
   and the promised fresh scan cannot happen: while a notice is pending the
   sweep returns early (it only tries to heal *edit* notices), so no pass ever
   re-derives the log to raise a notice with a proven anchor. The channel then
   deletes every message posted, with no repair button that works, until an
   admin disables counting by hand. Round two taught the sweep's own branch to
   prove its anchor (:meth:`Countegrity._last_intact_below`); the live paths
   were left unproven.
3. The sweep's section read is bounded by ``audit_read_pages * 100`` *records*
   while a section is ``audit_section_size`` *counts*, and in production the
   two are equal (3000 == 30 * 100), so a span holding a single extra message
   (a previous counting bot posting a confirmation per count, a stray) exceeds
   the cap. The read then truncates on every pass, the walk never advances past
   that section and ``last_full_scan`` is never recorded: the whole-log
   re-derivation the cog promises silently does not happen (a count deleted or
   edited while the bot was down is never caught), while every pass pays the
   full cap in history requests for the same unverifiable read.

Finding 3 needs a span holding more messages than the read cap, so it scales
the tuning down while keeping the production shape
(``audit_read_pages * 100 == audit_section_size``) rather than materializing a
3,342-message log; the other findings run at their natural size.

The live path is driven directly (as the rest of this suite does) rather than
through the listener, so the assertions are about the state the handlers leave
behind, not about any lock.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest

from countegrity.countegrity import Countegrity, Tuning
from countegrity.store import _HEADER_BYTES, _RECORD
from tests.test_countegrity import (
    _ctx_for,
    _interaction_for,
    _real_history_channel,
    cog_with,
    enable_channel,
    fetch_map,
    make_bot,
    make_channel,
    make_message,
    rec,
    seed,
    standup_notice,
)

_MID = 1_000_000_000_000  # message id of count n in the round's clean logs


def _numbers_in_file(tmp_path, channel_id):
    """The count numbers the channel's store file actually holds, ascending."""
    path = tmp_path / f"ledger-{channel_id}.cg"
    if not path.exists():
        return []
    raw = path.read_bytes()
    return [number for number, _mid in _RECORD.iter_unpack(raw[_HEADER_BYTES:])]


@asynccontextmanager
async def store_cog(config, tmp_path):
    """A cog whose ledger store lives under *tmp_path* (so the file is readable)."""
    cog = Countegrity(make_bot(), config=config, store_dir=tmp_path)
    try:
        yield cog
    finally:
        await cog.cog_unload()


async def _raw_config(cog, channel):
    """The channel state exactly as Red's Config stores it (scalars only)."""
    channels = await cog.config.guild(channel.guild).channels()
    return channels.get(str(channel.id))


async def _lag_then_absorb(cog, channel, upto, extra):
    """Leave the cache *extra* counts ahead of the scalars, then fold them in.

    The two-step shape of ordinary traffic: a catch-up is cancelled or
    superseded between its ingest loop and its save (``_schedule_catch_up``
    cancels the in-flight one on every new message), and the next fold's
    store-cache absorb jumps the checkpoint to the cache tip and saves it.
    """
    log = [rec(_MID + n, str(n), 100 + (n % 2)) for n in range(1, upto + len(extra) + 1)]
    _real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(return_value=None)
    snapshot = await cog._get_state_fast(channel)
    real_save = cog._save_state_if_unchanged
    cancelled = []

    async def cancelling_save(channel_, snapshot_, new_state_):
        if not cancelled:
            cancelled.append(True)
            # a real await point: the cancel lands here, so the fold's ingested
            # rows sit in the cache but never reach the file or Config
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        return await real_save(channel_, snapshot_, new_state_)

    cog._save_state_if_unchanged = cancelling_save
    try:
        await cog._fold_tail(channel, snapshot, page_cap=5)
    except asyncio.CancelledError:
        pass  # the fold cancelled itself, as a superseded catch-up does
    finally:
        cog._save_state_if_unchanged = real_save
    assert cancelled, "harness: the fold never reached its save"
    fetch_map(
        channel,
        {_MID + n: make_message(channel, str(n), 100 + (n % 2), _MID + n) for n in extra},
    )
    await cog._catch_up(channel)


@pytest.fixture
async def cc(config_fr):
    """A store-mode cog with counting enabled in a fresh channel (store mode via
    the auto-detected Red data dir, as the rest of the suite)."""
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        assert cog._store_mode()
        yield cog, channel


# --------------------------------------------------------------------------- #
# 1. a cache ahead of the file is persisted without its rows
# --------------------------------------------------------------------------- #


async def test_cache_ahead_rows_reach_the_store_file(config_fr, tmp_path):
    """The store file is the durable ledger, so a checkpoint may not be
    persisted while the file still lags the rows it describes. The absorb jumps
    the checkpoint to the store cache tip -- rows only ever held in memory
    after the cancelled fold -- and ``sync`` answers "the number set is
    unchanged" without consulting the file, so the scalars claim counts the
    durable ledger does not hold."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed(
            cog,
            channel,
            current=20,
            last_author=100,
            last_message_id=_MID + 20,
            ledger={n: _MID + n for n in range(1, 21)},
        )
        await _lag_then_absorb(cog, channel, 20, (21, 22))

        state = await cog._get_state(channel)
        rows = sorted(cog._entries_of(state))
        in_file = sorted(_numbers_in_file(tmp_path, channel.id))
        assert in_file == rows, (
            f"the checkpoint claims count {state['current']} and records {len(rows)} rows, "
            f"but the store file holds only {in_file[-3:]}: the two counts the cancelled "
            "fold left in the cache were persisted as scalars without ever reaching the "
            "file, so the durable ledger silently loses them"
        )


async def test_restart_after_a_lagging_absorb_keeps_the_ledger(config_fr, tmp_path):
    """A fresh process (new cog, same Config and store dir) must see the
    checkpoint the file proves. When the scalars ran ahead of the file the
    restart drops the missing rows -- the checkpoint stops being provable (a
    whole-log re-read) and every tamper event on a dropped count is passed over
    -- and the next live accept appends its record at the wrong slot of the
    file, leaving a file that claims counts it does not hold."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed(
            cog,
            channel,
            current=20,
            last_author=100,
            last_message_id=_MID + 20,
            ledger={n: _MID + n for n in range(1, 21)},
        )
        await _lag_then_absorb(cog, channel, 20, (21, 22))

    cog2 = Countegrity(make_bot(), config=config_fr, store_dir=tmp_path)
    try:
        state = await cog2._get_state(channel)
        rows = sorted(cog2._entries_of(state))
        assert rows == list(range(1, state["current"] + 1)), (
            f"after the restart the checkpoint says {state['current']} but records only "
            f"{rows[-4:]} (unproven={cog2._checkpoint_unproven(state)}): the store file "
            "never received the rows the scalars claimed, so the durable ledger lost them"
        )
        # the count the channel is visibly waiting for, written at the file's slot
        nxt = state["current"] + 1
        live = make_message(channel, str(nxt), 100 + (nxt % 2), _MID + nxt)
        await cog2._handle_message(live)
        assert not live.delete.await_count, f"the real next count {nxt} was deleted"
        assert sorted(_numbers_in_file(tmp_path, channel.id)) == list(range(1, nxt + 1)), (
            "the live accept appended its record past the file's last record, so the file "
            "now claims a count its rows do not hold and a sparse gap"
        )
    finally:
        await cog2.cog_unload()


# --------------------------------------------------------------------------- #
# 2. a live repair notice whose anchor is already gone
# --------------------------------------------------------------------------- #


async def test_live_notice_with_a_gone_anchor_is_repairable(cc):
    """A repair notice is the freeze's only exit, so it may not advertise a
    "last intact count" whose message is gone: ``_confirm_wipe`` refuses that
    notice, and the pending notice makes the sweep return early, so nothing
    re-derives the log to raise a notice with a proven anchor. Here count 17
    was deleted while the bot was down (no event: the ledger keeps its row) and
    count 18's deletion then arrives live, so the notice names a gone anchor."""
    cog, channel = cc
    cog.bot.get_channel = MagicMock(return_value=channel)
    cog.bot.cog_disabled_in_guild = AsyncMock(return_value=False)
    cog.tuning = replace(cog.tuning, repair_notice_debounce_seconds=0.0)
    standup_notice(channel, message_id=900)
    cog._notice_is_most_recent = AsyncMock(return_value=True)
    await seed(
        cog,
        channel,
        current=20,
        last_author=100,
        last_message_id=_MID + 20,
        ledger={n: _MID + n for n in range(1, 21)},
    )
    fetch_map(
        channel,
        {
            _MID + n: make_message(channel, str(n), 100 + (n % 2), _MID + n)
            for n in range(1, 21)
            if n != 17  # gone while the bot was offline
        },
    )

    payload = MagicMock(channel_id=channel.id, message_id=_MID + 18)
    await cog.on_raw_message_delete(payload)
    queued = cog._repair_notices.get(channel.id)
    if queued is not None:
        await queued  # a queued post is debounced; run it out
    state = await cog._get_state(channel)
    assert state["notice"] is not None, "harness: no repair notice was raised"

    interaction = _interaction_for(channel)
    interaction.message = MagicMock(id=900)
    await cog._confirm_wipe(interaction)
    for _ in range(3):  # the sweep must be able to replace a dead-end notice
        await cog._audit_channel(channel)

    state = await cog._get_state(channel)
    notice = state["notice"]
    repairable = notice is None or (
        notice["known_good"] == 0
        or await cog._fetch_or_none(channel, notice.get("known_good_message_id")) is not None
    )
    assert repairable, (
        f"the live delete of count 18 raised a notice advertising count "
        f"{notice['known_good']} as the last intact one, but that message is gone: the "
        "admin's confirm is refused, the sweep returns early while a notice is pending, "
        "and no pass ever re-derives the log to find the real hole (17). The channel "
        "deletes every message posted until an admin disables counting by hand"
    )


# --------------------------------------------------------------------------- #
# 3. a log whose span holds more messages than the read cap
# --------------------------------------------------------------------------- #


async def test_sweep_verifies_a_span_filling_more_than_the_read_cap(config_fr):
    """The daily promise is that the whole log is re-derived. Production sizes a
    section at ``audit_section_size`` counts and its read at ``audit_read_pages
    * 100`` records -- the same number -- so one extra message inside a span
    (here: the previous bot confirming each count) overflows the cap. The read
    then truncates on every pass, the walk never advances and
    ``last_full_scan`` is never recorded: a count deleted or edited while the
    bot was down is never caught, at the full cap in history requests per pass
    for the same unverifiable read."""
    tuning = Tuning(audit_section_size=300, audit_read_pages=3)  # cap 300 records
    channel, _guild = make_channel()
    # counts 1..300 at even message ids, plus one bot confirmation inside the
    # span: 301 records for a 300-count section, exactly the production shape
    log = [rec(1000 + 2 * n, str(n), 100 + (n % 2)) for n in range(1, 301)]
    log.append(rec(1301, "150 counted!", 999, is_bot=True))
    log.sort(key=lambda record: record.message_id)
    _real_history_channel(channel, log)
    channel.fetch_message = AsyncMock(return_value=None)
    async with cog_with(config_fr, tuning=tuning) as cog:
        await cog.count_setchannel.callback(cog, await _ctx_for(channel))
        assert (await cog._get_state(channel))["current"] == 300
        # a reconnect: the enable scan's freshness stamps no longer count
        await cog.on_gateway_disconnect()
        await cog.on_gateway_connect()
        for _ in range(3):
            await cog._audit_channel(channel)

        state = await cog._get_state(channel)
        assert state["last_full_scan"] is not None, (
            f"the {len(log)}-message span of the section [1..300] holds more than the "
            f"sweep's read cap and truncates on every pass (walk={state['audit'].get('next_top')}, "
            "full scan never recorded, current still "
            f"{state['current']}): the whole-log re-derivation silently does not happen, "
            "so a count deleted or edited while the bot was down is never caught"
        )