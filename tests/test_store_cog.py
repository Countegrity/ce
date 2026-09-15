"""Cog-level ledger store tests: Config stays small, the store owns the ledger.

These build the cog with an explicit ``store_dir`` (or rely on the auto-detected
Red data dir) and assert on the *store file* and on Red's Config *raw* state,
which the plain suite only reaches through ``_get_state``.
"""

import os
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import countegrity.countegrity as cog_module
from countegrity.countegrity import Countegrity, Tuning
from countegrity.store import _RECORD, LedgerStore
from tests.test_countegrity import (
    _real_history_channel,
    _scan_channel,
    enable_channel,
    fetch_map,
    make_bot,
    make_channel,
    make_message,
    rec,
    seed,
    seed_upto,
    standup_notice,
)


def _store_path_for(tmp_path, channel_id):
    return tmp_path / f"ledger-{channel_id}.cg"


async def _raw_config(cog, channel):
    """The channel state exactly as Red's Config stores it (scalars only in
    store mode — no synthetic ledger view)."""
    channels = await cog.config.guild(channel.guild).channels()
    return channels.get(str(channel.id))


@asynccontextmanager
async def store_cog(config, tmp_path):
    cog = Countegrity(make_bot(), config=config, store_dir=tmp_path)
    try:
        yield cog
    finally:
        await cog.cog_unload()


async def test_live_accept_keeps_config_small(config_fr, tmp_path):
    """The ledger never round-trips Config in store mode: a live accept writes
    one store record and the Config state keeps only the scalars."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await cog._handle_message(make_message(channel, "1", 100, 1))
        await cog._handle_message(make_message(channel, "2", 101, 2))

        raw = await _raw_config(cog, channel)
        assert "ledger" not in raw
        assert raw["current"] == 2

        path = _store_path_for(tmp_path, channel.id)
        assert path.exists()
        store = cog._store_for(channel)
        assert store.entries == {1: 1, 2: 2}
        assert path.stat().st_size == 4 + 2 * 16  # header + one record per count


async def test_live_accept_appends_one_record(config_fr, tmp_path, monkeypatch):
    """A live accept is a single 16-byte store append: the ledger is adopted by
    reference, so by save time the accepted number is already in the cache and
    a cache-blind append path would repack the whole file on every count."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await cog._handle_message(make_message(channel, "1", 100, 1))
        path = _store_path_for(tmp_path, channel.id)
        size = path.stat().st_size

        writes = []
        real_pwrite = os.pwrite

        def spy(fd, data, offset):
            writes.append(len(data))
            return real_pwrite(fd, data, offset)

        monkeypatch.setattr(os, "pwrite", spy)
        await cog._handle_message(make_message(channel, "2", 101, 2))

        assert path.stat().st_size == size + _RECORD.size  # grew by one record
        assert writes == [_RECORD.size]  # and nothing but that record was written


async def test_restart_reloads_ledger_from_the_store(config_fr, tmp_path):
    """A fresh process (new cog, same Config and store dir) rebuilds the full
    ledger from the append-only file with no ledger ever stored in Config."""
    channel, _guild = make_channel()
    cog1 = Countegrity(make_bot(), config=config_fr, store_dir=tmp_path)
    await enable_channel(cog1, channel)
    await cog1._handle_message(make_message(channel, "1", 100, 1))
    await cog1._handle_message(make_message(channel, "2", 101, 2))
    await cog1.cog_unload()

    cog2 = Countegrity(make_bot(), config=config_fr, store_dir=tmp_path)
    try:
        state = await cog2._get_state(channel)
        assert state["current"] == 2
        assert state["ledger"] == {"1": 1, "2": 2}
        raw = await _raw_config(cog2, channel)
        assert "ledger" not in raw
    finally:
        await cog2.cog_unload()


async def test_legacy_config_ledger_migrates_on_first_touch(config_fr, tmp_path):
    """An upgrade from the Config-ledger era: the stored JSON still carries the
    ledger; the first touch moves it into the store and immediately drops the
    field from Config — the shrink is unconditional, not deferred to the next
    traffic-driven save."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        # simulate an old install: full state incl. ledger, no store file yet
        legacy = {
            "current": 2,
            "last_author": 101,
            "last_message_id": 2,
            "ledger": {"1": 10, "2": 20},
            "notice": None,
            "last_full_scan": None,
            "allow_same_before": 0,
        }
        await cog.config.guild(channel.guild).channels.set_raw(str(channel.id), value=legacy)

        state = await cog._get_state(channel)  # first touch migrates
        assert state["ledger"] == {"1": 10, "2": 20}
        store = cog._store_for(channel)
        assert store.entries == {1: 10, 2: 20}
        # the migration writes the stripped scalars back immediately: Config
        # no longer carries the ledger even though no traffic has happened
        raw = await _raw_config(cog, channel)
        assert "ledger" not in raw
        assert raw["current"] == 2
        assert raw["last_author"] == 101

        # a live count continues from the migrated ledger; Config stays small
        await cog._handle_message(make_message(channel, "3", 100, 3))
        raw = await _raw_config(cog, channel)
        assert "ledger" not in raw
        assert store.entries == {1: 10, 2: 20, 3: 3}


async def test_legacy_config_ledger_migrates_via_fast_path(config_fr, tmp_path):
    """The live fast view (the path real traffic hits) also strips the legacy
    ledger from Config on first touch, so a channel that goes quiet right after
    the upgrade doesn't keep the dead JSON."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        legacy = {
            "current": 2,
            "last_author": 101,
            "last_message_id": 2,
            "ledger": {"1": 10, "2": 20},
            "notice": None,
            "last_full_scan": None,
            "allow_same_before": 0,
        }
        await cog.config.guild(channel.guild).channels.set_raw(str(channel.id), value=legacy)

        fast = await cog._get_state_fast(channel)  # live path migrates
        assert fast["ledger"] == {1: 10, 2: 20}
        assert cog._store_for(channel).entries == {1: 10, 2: 20}
        # still no traffic, yet Config already dropped the field
        raw = await _raw_config(cog, channel)
        assert "ledger" not in raw
        assert raw["current"] == 2


async def test_tip_rollback_trims_the_store(config_fr, tmp_path):
    """A deleted tip rolls the checkpoint back: the store file is ftruncated to
    the new tip instead of keeping a tombstone."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed(cog, channel, current=3, last_author=101, ledger={1: 1, 2: 2, 3: 3})
        state = await cog._get_state(channel)
        # the anchor (count 2) resolves via fetch_message
        anchor = make_message(channel, "2", 101, 2)
        channel.fetch_message = AsyncMock(return_value=anchor)

        await cog._drop_deleted_tip(channel, state, 3)
        path = _store_path_for(tmp_path, channel.id)
        store = cog._store_for(channel)
        assert store.entries == {1: 1, 2: 2}
        assert path.stat().st_size == 4 + 2 * 16


async def test_wipe_trim_is_a_suffix_ftruncate(config_fr, tmp_path):
    """The admin wipe keeps only the prefix: syncing the filtered ledger from
    Config-shaped string keys trims the store to the intact count."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed(cog, channel, current=4, last_author=101, ledger={1: 1, 2: 2, 3: 3, 4: 4})
        state = await cog._get_state(channel)
        # the wipe's own shape: string-keyed rows filtered to the intact prefix
        state["ledger"] = {str(n): mid for n, mid in cog._entries_of(state).items() if n <= 2}

        await cog._save_state(channel, state)
        path = _store_path_for(tmp_path, channel.id)
        assert path.stat().st_size == 4 + 2 * 16
        assert cog._store_for(channel).entries == {1: 1, 2: 2}


async def test_removechannel_deletes_the_store(config_fr, tmp_path):
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await cog._handle_message(make_message(channel, "1", 100, 1))
        ctx = MagicMock(channel=channel)
        ctx.send = AsyncMock()
        await cog.count_removechannel.callback(cog, ctx)
        assert not _store_path_for(tmp_path, channel.id).exists()
        assert channel.id not in cog._stores


async def test_get_state_views_differ_by_design(config_fr, tmp_path):
    """The public view is Config-era (string keys); the fast live view is the
    store cache by reference (int keys, O(1))."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await cog._handle_message(make_message(channel, "1", 100, 1))

        view = await cog._get_state(channel)
        assert view["ledger"] == {"1": 1}
        fast = await cog._get_state_fast(channel)
        assert fast["ledger"] == {1: 1}
        assert fast["_mask"] == 0b10
        # the fast view attaches the store cache itself: the live path never
        # copies or re-serializes the ledger (O(1) per message, whatever N)
        assert fast["ledger"] is cog._store_for(channel).entries


async def test_config_fallback_without_a_red_data_dir(config_fr, tmp_path, monkeypatch):
    """Without a usable Red data path the cog falls back to the Config-ledger
    mode and stores the mapping exactly as before (string keys in Config)."""

    def _raise(*a, **kw):
        raise RuntimeError("no data instance in this environment")

    monkeypatch.setattr(cog_module.data_manager, "cog_data_path", _raise)
    bot = make_bot()
    cog = Countegrity(bot, config=config_fr)
    try:
        assert cog._store_dir is None
        channel, _guild = make_channel()
        await enable_channel(cog, channel)
        await cog._handle_message(make_message(channel, "1", 100, 1))
        raw = await _raw_config(cog, channel)
        assert "ledger" in raw
        assert raw["ledger"] == {"1": 1}
        assert cog._stores == {}
    finally:
        await cog.cog_unload()


async def test_sweep_verify_does_not_rewrite_a_consistent_store(config_fr, tmp_path):
    """An audit section that re-derives identical entries leaves the store file
    untouched (the delta is empty); only the sweep scalars reach Config."""
    from tests.test_countegrity import _scan_channel, rec

    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        for n in range(1, 4):
            await cog._handle_message(make_message(channel, str(n), 100 + n, n))
        await cog._handle_message(make_message(channel, "4", 100, 4))
        path = _store_path_for(tmp_path, channel.id)
        size_before = path.stat().st_size

        records = [rec(1, "1", 101), rec(2, "2", 102), rec(3, "3", 103), rec(4, "4", 100)]
        _scan_channel(channel, records)
        await cog._audit_section(channel, await cog._get_state_fast(channel), read_pages=30)

        assert path.stat().st_size == size_before  # consistent: no store write
        store = cog._store_for(channel)
        assert store.entries == {1: 1, 2: 2, 3: 3, 4: 4}


async def test_sweep_repairs_a_message_id_the_log_no_longer_proves(config_fr, tmp_path):
    """A recorded row pointing at the wrong message is a breach only the sweep
    can fix: its replay re-derives the mids, so the row must be corrected and
    repacked. Left alone, the delete/edit handlers key off a message that is
    not the count, so a real breach of that count goes unnoticed."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        # the log proves count 2 is message 25; the checkpoint still says 20
        await seed(
            cog,
            channel,
            current=3,
            last_message_id=30,
            last_author=100,
            ledger={1: 10, 2: 20, 3: 30},
        )
        _real_history_channel(channel, [rec(10, "1", 100), rec(25, "2", 101), rec(30, "3", 100)])
        fetch_map(
            channel,
            {
                10: make_message(channel, "1", 100, 10),
                25: make_message(channel, "2", 101, 25),
                30: make_message(channel, "3", 100, 30),
            },
        )
        await cog._audit_section(channel, await cog._get_state_fast(channel))

        store = cog._store_for(channel)
        assert store.entries == {1: 10, 2: 25, 3: 30}
        state = await cog._get_state(channel)
        assert state["ledger"] == {"1": 10, "2": 25, "3": 30}
        # the repair is durable, not just cached
        reloaded = LedgerStore(store.path)
        await reloaded.ensure_loaded()
        assert reloaded.entries == {1: 10, 2: 25, 3: 30}
        await reloaded.close()


# catch-up rate-limit regression: the fold ingests from the store cache


async def test_fold_skips_history_when_the_store_cache_is_already_ahead(config_fr, tmp_path):
    """A live accept committed to the store under the lock; the scheduled
    catch-up's fold must absorb that accept from the cache instead of doing a
    duplicate history read (busy channels were paying ~1 read per count)."""
    from tests.test_countegrity import _real_history_channel, fetch_map, make_message, rec

    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed_upto(cog, channel, 3, last_author=100, last_message_id=3)
        store = cog._store_for(channel)
        # the live accept (count 4, mid 4) committed to the store after the
        # fold's snapshot; the checkpoint scalars still say 3
        store.entries[4] = 4
        store.mask |= 1 << 4
        store.max_number = 4
        # nothing sits past the cache tip: the absorb's one probe page (the
        # read the stale history fold was about to do anyway) comes back empty
        _real_history_channel(channel, [])
        fetch_map(channel, {4: make_message(channel, "4", 101, 4)})

        await cog._catch_up(channel)
        state = await cog._get_state(channel)
        assert state["current"] == 4
        assert state["last_message_id"] == 4
        assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4}
        # the absorb folded the accept from the cache; its probe cost exactly
        # the one read the old history fold would have spent on the stale tail
        assert channel.history.call_count == 1
        # the author lock is recovered from the tip message, not guessed
        assert state["last_author"] == 101


async def test_busy_channel_pays_one_read_per_fold_not_per_accept(config_fr, tmp_path):
    """The regression, at full rate: every accepted count arms a catch-up,
    and every catch-up previously re-read the tail the accept already folded.
    In store mode the absorb folds the accepts from the cache and its one
    probe page reads only the true backlog -- never one read per count."""
    from tests.test_countegrity import _real_history_channel, fetch_map, make_message, rec

    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed_upto(cog, channel, 1, last_author=100, last_message_id=1)
        store = cog._store_for(channel)
        # the catch-up's probe read sees only the true backlog: records 2..6
        _real_history_channel(channel, [rec(i, str(i), 100 + (i % 3)) for i in range(2, 7)])
        fetch_map(
            channel,
            {i: make_message(channel, str(i), 100 + (i % 3), i) for i in range(2, 7)},
        )
        # five busy accepts: each commits to the store (the live path) and
        # arms a catch-up... but they all coalesce into one debounced fold,
        # which must fold the accepts from the cache, not re-read them
        for n in range(2, 7):
            store.entries[n] = n
            store.mask |= 1 << n
            store.max_number = n
        await cog._run_catch_up(channel)
        state = await cog._get_state(channel)
        assert state["current"] == 6
        # one probe page for the whole burst -- the accepts were folded from
        # the cache; only the lane past the cache tip was read (empty here)
        assert channel.history.call_count == 1


async def test_fold_absorb_folds_one_page_past_the_cache_tip(config_fr, tmp_path):
    """The absorb never trusts the cache to be the log's newest message: it
    jumps the checkpoint to the cached tip and folds one history page past
    it, so a quiet channel's backlog (or an accept that raced the tip fetch)
    is caught up in the same fold instead of stranding a page short."""
    from tests.test_countegrity import _real_history_channel, fetch_map, make_message, rec

    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed_upto(cog, channel, 3, last_author=100, last_message_id=3)
        store = cog._store_for(channel)
        store.entries[4] = 4
        store.mask |= 1 << 4
        store.max_number = 4
        _real_history_channel(channel, [rec(5, "5", 100), rec(6, "6", 101)])
        fetch_map(channel, {4: make_message(channel, "4", 101, 4)})

        more = await cog._fold_tail(channel, await cog._get_state_fast(channel), page_cap=5)
        # one probe page folded 5,6 fully: nothing truncated remains
        assert more is False
        state = await cog._get_state(channel)
        assert state["current"] == 6
        assert state["last_message_id"] == 6
        assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
        # the drain's next fold finds nothing newer: no extra read is spent
        more = await cog._fold_tail(channel, await cog._get_state_fast(channel), page_cap=5)
        assert more is False


async def test_fold_absorb_reports_truncation_past_the_cache_tip(config_fr, tmp_path):
    """When a whole page sits past the cached tip the absorb reports the same
    'more may remain' truth as a truncated history read, so the audit drain
    keeps folding instead of stopping a page short of the log."""
    from tests.test_countegrity import _real_history_channel, fetch_map, make_message, rec

    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed_upto(cog, channel, 3, last_author=100, last_message_id=3)
        store = cog._store_for(channel)
        store.entries[4] = 4
        store.mask |= 1 << 4
        store.max_number = 4
        # 100 records past the tip: the probe page fills exactly and must
        # report truncation (the 101st record proves more may remain)
        _real_history_channel(
            channel,
            [rec(i, str(i), 100 + (i % 3)) for i in range(5, 105)] + [rec(105, "105", 100)],
        )
        fetch_map(channel, {4: make_message(channel, "4", 101, 4)})
        tuning = replace(cog.tuning, catch_up_page_cap=1)
        cog.tuning = tuning

        more = await cog._fold_tail(channel, await cog._get_state_fast(channel), page_cap=1)
        assert more is True  # the probe page truncated: the drain keeps folding
        state = await cog._get_state(channel)
        assert state["current"] == 104  # this fold reached 104, not the tip's 4
        more = await cog._fold_tail(channel, await cog._get_state_fast(channel), page_cap=1)
        assert more is False
        state = await cog._get_state(channel)
        assert state["current"] == 105
        assert state["ledger"]["105"] == 105


async def test_drain_absorb_folds_past_cache_tip_in_one_pass(config_fr, tmp_path):
    """The audit drain's first fold absorbs the cache tip and folds one page
    past it, so a quiet channel straddling a page boundary is caught up in
    the same pass instead of stalling a record short of the log."""
    from tests.test_countegrity import _real_history_channel, fetch_map, make_message, rec

    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed_upto(cog, channel, 3, last_author=100, last_message_id=3)
        store = cog._store_for(channel)
        store.entries[4] = 104  # real message ids: never equal to the count
        store.mask |= 1 << 4
        store.max_number = 4
        # the log holds the cached count's message (104) plus traffic 5,6 that
        # the store never saw; the probe must read after 104 and fold 5,6
        _real_history_channel(
            channel, [rec(104, "4", 101), rec(105, "5", 100), rec(106, "6", 101)]
        )
        fetch_map(channel, {104: make_message(channel, "4", 101, 104)})

        await cog._drain_tail(channel, page_cap=5)
        state = await cog._get_state(channel)
        assert state["current"] == 6  # the drain reached the true tip
        assert state["last_message_id"] == 106
        assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 104, "5": 105, "6": 106}
        # one probe page, then the drain stopped (nothing newer remains)
        assert channel.history.call_count == 1
        # the next pass finds nothing to do: no absorb, no read past the tip
        await cog._drain_tail(channel, page_cap=5)
        state = await cog._get_state(channel)
        assert state["current"] == 6


async def test_fold_only_absorbs_still_consistent_counts(config_fr, tmp_path):
    """The cache jump stays re-derived from the log whenever it cannot prove
    the whole span: a sparse cache (wipe/rollback) is never absorbed."""
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed_upto(cog, channel, 3, last_author=101, last_message_id=3)
        _scan_channel(channel, [rec(4, "4", 100), rec(5, "5", 101), rec(6, "6", 100)])
        store = cog._store_for(channel)
        store.entries[5] = 55  # sparse: counts 1,2,3,5 (4 missing)
        store.mask = 0
        for n in store.entries:
            store.mask |= 1 << n
        store.max_number = 5

        await cog._catch_up(channel)
        state = await cog._get_state(channel)
        # the sparse cache was NOT trusted: 4-6 re-derive from the log
        # (5's mid is the log's real one; 4 and 6 are absent from the cache)
        assert state["current"] == 6
        assert state["ledger"] == {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}


# ------------------------------------------------------------------ #
# lost / corrupt store: the log is the source of truth, so the checkpoint
# is re-derived from it instead of parking the sweep forever
# ------------------------------------------------------------------ #


async def _lost_store(config_fr, tmp_path, records, *, current, section_size=2):
    """A fresh store-backed cog whose ledger file was corrupted.

    Seeds counts 1..`current`, corrupts the store file, then boots a new cog
    (same Config, same data dir) with the channel history wired to `records`
    -- the state a corrupt-store boot leaves behind (Config still records the
    count, the store has no rows).
    """
    channel, _guild = make_channel()
    tuning = Tuning(audit_section_size=section_size, audit_read_pages=50)
    cog1 = Countegrity(make_bot(), config=config_fr, store_dir=tmp_path, tuning=tuning)
    await seed_upto(cog1, channel, current, last_author=100, last_message_id=current)
    await cog1.cog_unload()

    path = _store_path_for(tmp_path, channel.id)
    assert path.exists()
    path.write_bytes(b"not a countegrity ledger")

    cog2 = Countegrity(make_bot(), config=config_fr, store_dir=tmp_path, tuning=tuning)
    _real_history_channel(channel, records)
    return cog2, channel


def _counts(*numbers):
    """Records for `numbers` with alternating authors (message id = 100 + n)."""
    return [rec(100 + n, str(n), 100 + (i % 2)) for i, n in enumerate(numbers)]


async def test_lost_store_rebuilds_the_ledger_from_the_log(config_fr, tmp_path):
    """A corrupt store must not leave the checkpoint unprovable: the audit
    re-derives the whole log and adopts it, deleting nothing."""
    cog, channel = await _lost_store(config_fr, tmp_path, _counts(*range(1, 7)), current=6)
    try:
        assert cog._checkpoint_unproven(await cog._get_state(channel))
        await cog._audit_channel(channel, drain_pages=0, read_pages=50)
        state = await cog._get_state(channel)
        assert state["current"] == 6
        assert cog._entries_of(state) == {n: 100 + n for n in range(1, 7)}
        assert state["last_message_id"] == 106
        assert state["notice"] is None
        assert channel.delete_messages.await_count == 0
    finally:
        await cog.cog_unload()


async def test_lost_store_rebuild_never_deletes(config_fr, tmp_path):
    """Recovery deletes nothing: a stray duplicate the log still carries is
    left for the normal sweep rather than auto-deleted against a ledger that
    was just re-derived."""
    records = _counts(1, 2, 2, 3, 4, 5, 6)
    cog, channel = await _lost_store(config_fr, tmp_path, records, current=6)
    try:
        await cog._audit_channel(channel, drain_pages=0, read_pages=50)
        state = await cog._get_state(channel)
        assert state["current"] == 6
        assert len(cog._entries_of(state)) == 6
        assert channel.delete_messages.await_count == 0
    finally:
        await cog.cog_unload()


async def test_lost_store_with_a_deleted_tip_rolls_back(config_fr, tmp_path):
    """The log proves 1..5 but the recorded count is 6 (its tip message was
    deleted too): the derived tip wins, no hole, no notice, no deletion."""
    cog, channel = await _lost_store(config_fr, tmp_path, _counts(*range(1, 6)), current=6)
    try:
        await cog._audit_channel(channel, drain_pages=0, read_pages=50)
        state = await cog._get_state(channel)
        assert state["current"] == 5
        assert cog._entries_of(state) == {n: 100 + n for n in range(1, 6)}
        assert state["notice"] is None
        assert channel.delete_messages.await_count == 0
    finally:
        await cog.cog_unload()


async def test_lost_store_with_a_hole_freezes_for_repair(config_fr, tmp_path):
    """When the log cannot prove a dense sequence (3's message is gone), the
    rebuild is not guessed at: nothing is deleted and the admin repair notice
    is raised for the first unprovable count, restoring the hole flow."""
    records = _counts(1, 2, 4, 5, 6)
    cog, channel = await _lost_store(config_fr, tmp_path, records, current=6)
    standup_notice(channel)
    fetch_map(channel, {102: make_message(channel, "2", 100, 102)})
    try:
        await cog._audit_channel(channel, drain_pages=0, read_pages=50)
        state = await cog._get_state(channel)
        assert state["notice"] is not None
        assert state["notice"]["missing_number"] == 3
        assert state["notice"]["known_good"] == 2
        channel.send.assert_awaited_once()
        assert "count 3 is gone" in channel.send.await_args.args[0]
        assert channel.delete_messages.await_count == 0
    finally:
        await cog.cog_unload()


async def test_truncated_store_rebuilds_from_the_log(config_fr, tmp_path):
    """A torn store (valid magic, rows cut short) is just as unprovable as a
    corrupt one: the audit re-derives the missing rows from the log."""
    channel, _guild = make_channel()
    tuning = Tuning(audit_section_size=2, audit_read_pages=50)
    cog1 = Countegrity(make_bot(), config=config_fr, store_dir=tmp_path, tuning=tuning)
    await seed_upto(cog1, channel, 6, last_author=100, last_message_id=6)
    await cog1.cog_unload()

    path = _store_path_for(tmp_path, channel.id)
    # the magic plus the first three 16-byte records, everything after cut off
    path.write_bytes(path.read_bytes()[: 4 + 3 * 16])

    cog2 = Countegrity(make_bot(), config=config_fr, store_dir=tmp_path, tuning=tuning)
    _real_history_channel(channel, _counts(*range(1, 7)))
    try:
        assert cog2._checkpoint_unproven(await cog2._get_state(channel))
        await cog2._audit_channel(channel, drain_pages=0, read_pages=50)
        state = await cog2._get_state(channel)
        assert state["current"] == 6
        assert cog2._entries_of(state) == {n: 100 + n for n in range(1, 7)}
        assert channel.delete_messages.await_count == 0
    finally:
        await cog2.cog_unload()
