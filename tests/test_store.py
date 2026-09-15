"""Unit tests for the append-only ledger store (countegrity/store.py)."""

import os
from pathlib import Path

import pytest

from countegrity.store import _HEADER_BYTES, _RECORD, LedgerStore

MAGIC = b"CGST"


def entries(store):
    return dict(store.entries)


async def test_fresh_store_is_empty():
    store = LedgerStore(Path("/tmp/countegrity-test-store/nonexistent.cg"))
    await store.ensure_loaded()
    assert entries(store) == {}
    assert store.mask == 0
    assert store.max_number == 0
    assert store.size == 0


async def test_append_and_restart_round_trip(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.append(1, 101)
    await store.append(2, 202)
    await store.append(3, 303)
    assert entries(store) == {1: 101, 2: 202, 3: 303}
    assert store.mask == 0b1110
    assert store.max_number == 3

    # a second instance on the same path (restart) reloads from the file
    reloaded = LedgerStore(path)
    await reloaded.ensure_loaded()
    assert entries(reloaded) == {1: 101, 2: 202, 3: 303}
    assert reloaded.mask == store.mask
    assert reloaded._dense is True
    await reloaded.close()


async def test_append_is_a_single_16_byte_record(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.append(1, 101)
    assert path.stat().st_size == _HEADER_BYTES + 1 * _RECORD.size
    await store.append(2, 202)
    assert path.stat().st_size == _HEADER_BYTES + 2 * _RECORD.size


async def test_trim_after_ftruncates_the_dense_file(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    for n in range(1, 6):
        await store.append(n, 100 + n)
    await store.trim_after(2)  # wipe / tip-rollback shape: a suffix trim
    assert entries(store) == {1: 101, 2: 102}
    assert store.max_number == 2
    assert path.stat().st_size == _HEADER_BYTES + 2 * _RECORD.size

    reloaded = LedgerStore(path)
    await reloaded.ensure_loaded()
    assert entries(reloaded) == {1: 101, 2: 102}
    await reloaded.close()


async def test_sync_appends_only_the_delta(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22, 3: 33})
    size = path.stat().st_size
    await store.sync({1: 11, 2: 22, 3: 33, 4: 44, 5: 55}, mask_hint=0b111110)
    assert entries(store) == {1: 11, 2: 22, 3: 33, 4: 44, 5: 55}
    assert path.stat().st_size == size + 2 * _RECORD.size  # two records, not a rewrite


async def test_sync_append_over_an_adopted_cache_is_one_record(tmp_path, monkeypatch):
    """The cog's live accept adopts the store cache and mutates it in place
    (``Ledger._accept``), so by the time ``sync`` runs the new number is
    already in ``entries``. The pure-append path must still write one 16-byte
    record: a cache-blind append rewrites the whole file per count."""
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22, 3: 33})
    size = path.stat().st_size

    writes = []
    real_pwrite = os.pwrite

    def spy(fd, data, offset):
        writes.append(len(data))
        return real_pwrite(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", spy)
    # the adopted cache already carries the accept; the ledger's mask (the
    # sync's ``mask_hint``) is ahead of the store's cached mask
    store.entries[4] = 44
    await store.sync(store.entries, mask_hint=store.mask | (1 << 4), trust_mask=True)

    assert entries(store) == {1: 11, 2: 22, 3: 33, 4: 44}
    assert path.stat().st_size == size + _RECORD.size  # one append
    assert writes == [_RECORD.size]  # nothing was repacked


async def test_sync_untrusted_append_over_changed_mids_repacks(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22, 3: 33})
    # adds 4 above the max AND rewrites 1: a pure append would keep the stale
    # row for 1, so the untrusted path must fingerprint the shared prefix
    await store.sync({1: 111, 2: 22, 3: 33, 4: 44}, mask_hint=0b11110)
    assert entries(store) == {1: 111, 2: 22, 3: 33, 4: 44}
    fresh = LedgerStore(path)
    await fresh.ensure_loaded()
    assert entries(fresh) == {1: 111, 2: 22, 3: 33, 4: 44}
    await fresh.close()


async def test_sync_suffix_trim_is_one_ftruncate(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22, 3: 33, 4: 44})
    await store.sync({1: 11, 2: 22}, mask_hint=0b110)
    assert entries(store) == {1: 11, 2: 22}
    assert path.stat().st_size == _HEADER_BYTES + 2 * _RECORD.size


async def test_sync_identical_is_a_no_op(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22})
    size = path.stat().st_size
    await store.sync({1: 11, 2: 22}, mask_hint=0b110)
    assert path.stat().st_size == size
    assert entries(store) == {1: 11, 2: 22}


async def test_sync_trust_mask_skips_the_fingerprint(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22})
    # trust_mask=True trusts the caller's structural guarantee: the same-mask
    # entry keeps the old mid and the file is untouched
    await store.sync({1: 11, 2: 22}, mask_hint=0b110, trust_mask=True)
    assert entries(store) == {1: 11, 2: 22}
    # trust_mask=False verifies the fingerprint and repacks on a mid change
    await store.sync({1: 99, 2: 22}, mask_hint=0b110, trust_mask=False)
    assert entries(store) == {1: 99, 2: 22}


async def test_sync_same_numbers_different_mids_repacks(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22})
    await store.sync({1: 99, 2: 22}, mask_hint=0b110)
    assert entries(store) == {1: 99, 2: 22}


async def test_sync_overlap_changes_repack(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22, 3: 33})
    # adds 4 AND drops 3: neither a pure append nor a pure suffix trim
    await store.sync({1: 11, 2: 22, 4: 44}, mask_hint=0b10110)
    assert entries(store) == {1: 11, 2: 22, 4: 44}


async def test_empty_store_takes_any_shape_in_one_write(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.sync({3: 33, 7: 77}, mask_hint=(1 << 3) | (1 << 7))
    assert entries(store) == {3: 33, 7: 77}
    reloaded = LedgerStore(path)
    await reloaded.ensure_loaded()
    assert entries(reloaded) == {3: 33, 7: 77}


async def test_sparse_trim_rewrites_the_file(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 3: 33, 7: 77})  # sparse: not dense by number
    assert store._dense is False
    await store.trim_after(3)
    assert entries(store) == {1: 11, 3: 33}
    reloaded = LedgerStore(path)
    await reloaded.ensure_loaded()
    assert entries(reloaded) == {1: 11, 3: 33}


async def test_torn_tail_record_is_dropped_on_load(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.append(1, 101)
    await store.close()
    # simulate a crash mid-append: 8 stray bytes past the last record
    with open(path, "ab") as fh:
        fh.write(b"\x2a\x00\x00\x00\x00\x00\x00\x00")
    reloaded = LedgerStore(path)
    await reloaded.ensure_loaded()
    assert entries(reloaded) == {1: 101}
    assert path.stat().st_size == _HEADER_BYTES + 1 * _RECORD.size  # self-healed
    await reloaded.close()


async def test_append_of_existing_number_rewrites_not_duplicates(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    for n in range(1, 6):
        await store.append(n, 100 + n)
    await store.append(3, 900)  # a mid replacement (re-derive repaired a mid)
    assert entries(store) == {1: 101, 2: 102, 3: 900, 4: 104, 5: 105}
    assert store._dense is True
    # one record per number: a later count-based trim cannot cut into a
    # duplicate row and serve the stale mid
    assert path.stat().st_size == _HEADER_BYTES + 5 * _RECORD.size
    reloaded = LedgerStore(path)
    await reloaded.ensure_loaded()
    assert entries(reloaded) == {1: 101, 2: 102, 3: 900, 4: 104, 5: 105}
    await reloaded.close()


async def test_suffix_trim_repacks_when_the_file_holds_a_duplicate(tmp_path):
    # a crash left the file with a duplicate row: [(1,101),(2,102),(3,103),
    # (4,104),(3,900)] while the surviving cache holds {1:101, 2:102, 3:900,
    # 4:104} and still looks dense. A positional ftruncate at 3 would keep
    # the stale (3,103) and drop the fresh (3,900); the guard must repack.
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    for n in range(1, 5):
        await store.append(n, 100 + n)
    os.pwrite(store._fd, _RECORD.pack(3, 900), _HEADER_BYTES + 4 * _RECORD.size)
    store.entries = {1: 101, 2: 102, 3: 900, 4: 104}  # the divergence: cache
    store.mask = 0b11110
    store.max_number = 4
    store._fingerprint = LedgerStore._fingerprint_of(store.entries)
    store._dense = True  # the cache has no reason to know the file diverged
    await store.trim_after(3)
    assert entries(store) == {1: 101, 2: 102, 3: 900}
    assert path.stat().st_size == _HEADER_BYTES + 3 * _RECORD.size
    fresh = LedgerStore(path)
    await fresh.ensure_loaded()
    assert entries(fresh) == {1: 101, 2: 102, 3: 900}  # not the stale 103
    await fresh.close()


async def test_sync_suffix_trim_repacks_when_file_counts_diverge(tmp_path):
    # the same forged duplicate, reconciled through sync's suffix-trim path
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    for n in range(1, 5):
        await store.append(n, 100 + n)
    os.pwrite(store._fd, _RECORD.pack(3, 900), _HEADER_BYTES + 4 * _RECORD.size)
    store.entries = {1: 101, 2: 102, 3: 900, 4: 104}
    store.mask = 0b11110
    store.max_number = 4
    store._fingerprint = LedgerStore._fingerprint_of(store.entries)
    store._dense = True
    await store.sync({1: 101, 2: 102, 3: 900}, mask_hint=0b1110, trust_mask=True)
    assert entries(store) == {1: 101, 2: 102, 3: 900}
    assert path.stat().st_size == _HEADER_BYTES + 3 * _RECORD.size
    fresh = LedgerStore(path)
    await fresh.ensure_loaded()
    assert entries(fresh) == {1: 101, 2: 102, 3: 900}  # not the stale 103
    await fresh.close()


async def test_sync_repacks_a_cache_left_ahead_of_the_file(tmp_path):
    """A cancelled fold leaves rows in the cache that never reached the file
    (``refresh_cache`` then re-derives the derived fields from those rows), so
    ``sync`` may not answer "the number set is unchanged": the file is the
    durable ledger and must receive the rows before the checkpoint claims
    them."""
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22})

    store.entries[3] = 33  # the fold's ingest, cancelled before its save
    store.refresh_cache()  # the derived fields catch up to the rows
    await store.sync(store.entries, mask_hint=store.mask, trust_mask=True)

    assert entries(store) == {1: 11, 2: 22, 3: 33}
    assert path.stat().st_size == _HEADER_BYTES + 3 * _RECORD.size
    reloaded = LedgerStore(path)
    await reloaded.ensure_loaded()
    assert entries(reloaded) == {1: 11, 2: 22, 3: 33}
    await reloaded.close()


async def test_append_during_a_cache_ahead_of_the_file_keeps_the_file_dense(tmp_path):
    """A live accept that lands while the cache runs ahead of the file must
    leave the file with one record per number: a positional append past a
    shorter file would put the record at the wrong slot, leaving a file that
    claims counts its rows do not hold (and a sparse gap)."""
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({n: 100 + n for n in range(1, 6)})
    store.entries[6] = 106  # the cancelled fold's rows, never written
    store.entries[7] = 107
    store.refresh_cache()

    await store.append(8, 108)  # the channel's next count

    assert path.stat().st_size == _HEADER_BYTES + 8 * _RECORD.size
    reloaded = LedgerStore(path)
    await reloaded.ensure_loaded()
    assert entries(reloaded) == {n: 100 + n for n in range(1, 9)}
    await reloaded.close()


async def test_corrupt_file_is_set_aside_not_read(tmp_path):
    path = tmp_path / "ledger-1.cg"
    path.write_bytes(b"this is not a countegrity ledger")
    store = LedgerStore(path)
    await store.ensure_loaded()
    assert entries(store) == {}
    corrupt = list(tmp_path.glob("ledger-1.cg.corrupt-*"))
    assert len(corrupt) == 1  # the garbage was preserved for inspection


async def test_delete_removes_the_file(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.append(1, 101)
    await store.delete()
    assert not path.exists()
    assert store._fd is None


async def test_append_after_trim_rebuilds_a_dense_tail(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    for n in range(1, 6):
        await store.append(n, 100 + n)
    await store.trim_after(2)
    await store.append(3, 303)
    assert entries(store) == {1: 101, 2: 102, 3: 303}
    assert store._dense is True


async def test_store_recreates_after_delete(tmp_path):
    path = tmp_path / "ledger-1.cg"
    store = LedgerStore(path)
    await store.ensure_loaded()
    await store.replace_all({1: 11, 2: 22, 3: 33})
    await store.delete()
    assert not path.exists()
    await store.ensure_loaded()
    assert entries(store) == {}  # deleted cleared both the file and the cache


def test_header_constants_are_sane():
    assert _HEADER_BYTES == len(MAGIC) == 4
    assert _RECORD.size == 16


def test_min_max_numbers_reflect_cache():
    store = LedgerStore(Path("/tmp/nonexistent-store/ledger.cg"))
    store.entries = {2: 5, 9: 5}
    store.mask = (1 << 2) | (1 << 9)
    assert store.max_number == 0  # max_number is maintained by ops, not derived
    assert store.size == 2


async def test_oserror_cleanup_does_not_raise():
    store = LedgerStore(Path("/nonexistent-dir/ledger-1.cg"))
    store.entries = {}
    store._fd = None
    await store.delete()  # unlink of a missing file is fine (suppressed)
