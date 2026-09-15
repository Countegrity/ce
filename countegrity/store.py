"""The per-channel ledger store: a compact append-only checkpoint file.

Red's Config keeps only the small scalar state (``current``, ``last_author``,
``last_message_id``, audit walk, notice); the bulk -- the ``number -> message
id`` mapping -- lives here, so a million-count channel is a ~16 MB file
instead of a ~30 MB JSON document rewritten on every message. The store is
not the source of truth: the channel log is, and the checkpoint is re-derived
by the daily sweep, so crash durability is deliberately loose:

- appends are written to the page cache and fsynced only on close,
- a torn final record is silently dropped on the next load,
- a corrupted file is renamed aside and rebuilt from the log.

Concurrency: one :class:`asyncio.Lock` per store serializes file mutations
(the cog can append from live traffic and from the audit's tail drain at the
same time); readers see only the consistent in-memory cache.

Layout: ``b"CGST"`` magic, then 16-byte little-endian ``(number, message id)``
records. Numbers are dense ``1..N`` in production, so record *k* lives at
offset ``4 + k * 16`` and a suffix trim is a single ``ftruncate``; a sparse
state (a seeded or migrated ledger), a mid replacement, or a file whose
record count disagrees with the cache rewrites the file instead.

The in-memory cache also carries the number set as a big-int bitset (see
:mod:`countegrity.ledger`) plus an XOR fingerprint of the ``(number, mid)``
pairs, so :meth:`sync` detects "only appends", "only a suffix trim" or "no
change" in O(1) and touches the disk only for the delta: the live-count path
never iterates the ledger.
"""

from __future__ import annotations

import asyncio
import logging
import os
import struct
import time
from pathlib import Path
from typing import Optional

from .ledger import mask_bits, mask_of_entries

log = logging.getLogger("red.countegrity.store")

_MAGIC = b"CGST"
_RECORD = struct.Struct("<QQ")  # (number, message id); 16 bytes, little-endian
_HEADER_BYTES = len(_MAGIC)


def _fold(number: int, mid: int) -> int:
    """A cheap XOR-composable fingerprint entry (collisions only cost a rewrite)."""
    return hash((number, mid))


class LedgerStore:
    """A channel's durable ``number -> message id`` mapping plus cached view.

    The cache (``entries``, ``mask``, ``max_number``, ``size``) is the hot
    path: the cog's live handlers read and mutate it in place, and the
    mutations reach the file when a save syncs them (``sync``), under the
    store's lock. In between, the cache legitimately runs ahead of the file
    (``_file_lags``): the file is the durable side then, never the cache, so
    no write path may assume the two agree.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[int, int] = {}
        self.mask: int = 0
        self.max_number: int = 0
        self._fingerprint = 0
        self._loaded = False
        self._dense = True
        # A cancelled or superseded fold mutates the cache without ever
        # reaching a write, so the rows it added exist only in memory; the
        # derived fields above then describe rows the *file* does not hold
        # (see refresh_cache) and every write path must treat the file as the
        # lagging side instead of assuming it matches the cache.
        self._file_lags = False
        self._fd: Optional[int] = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ #
    # public surface
    # ------------------------------------------------------------------ #

    @property
    def size(self) -> int:
        return len(self.entries)

    async def ensure_loaded(self) -> None:
        """Read the file into the cache once (idempotent; a missing file is empty)."""
        async with self._lock:
            self._open()
            if not self._loaded:
                self._load()

    async def append(self, number: int, mid: int) -> None:
        """Record one accepted count (hot path: a single 16-byte write)."""
        async with self._lock:
            self._open()
            if not self._loaded:
                self._load()
            self._append_record(number, mid)

    async def trim_after(self, number: int) -> None:
        """Drop everything above *number* (wipe / tip-rollback: a suffix trim)."""
        async with self._lock:
            self._open()
            if not self._loaded:
                self._load()
            if self.max_number <= number:
                return
            if self._dense and self._file_shape_matches():
                os.ftruncate(self._fd, _HEADER_BYTES + number * _RECORD.size)
            else:
                kept = {n: m for n, m in self.entries.items() if n <= number}
                self._rewrite(kept)
            removals = [n for n in self.entries if n > number]
            for n in removals:
                self._forget(n)

    async def replace_all(self, entries: dict[int, int]) -> None:
        """Wholesale replace (enable, seed, migration); rewrites the file."""
        async with self._lock:
            self._open()
            if not self._loaded:
                self._load()
            self._apply_replace(entries)

    async def sync(
        self,
        entries: dict[int, int],
        mask_hint: Optional[int] = None,
        *,
        trust_mask: bool = False,
    ) -> None:
        """Reconcile the file with *entries*, touching the disk only for the delta.

        *mask_hint* is the caller's already-known number-set mask (the hot
        path maintains it), so change detection is O(1). *trust_mask* asserts
        the caller's structural guarantee that kept ``(number, mid)`` pairs
        are unchanged (the cog's int-keyed ledger views), letting the common
        consistent case skip even the O(N) fingerprint verification; callers
        that hand the store string-keyed rows (wipes, seeds, migration) leave
        it off so the fingerprint catches a mid change. The deltas realized
        without a full repack, in order:

        - an empty store -> a single wholesale write,
        - identical mask (and fingerprint, when not trusted) -> nothing,
        - pure appends above the current max -> one record each,
        - a pure suffix trim -> one ``ftruncate``,
        - anything else (overlap edits, mid changes) -> full rewrite.

        The "nothing" case needs the *file* to hold the same rows as the
        cache: a cache left ahead of the file (``_file_lags``) makes the mask
        comparison meaningless, so the delta is repacked into the file
        instead of being declared already durable.
        """
        async with self._lock:
            self._open()
            if not self._loaded:
                self._load()
            if not entries and not self.entries:
                return
            if not self.entries:
                # an empty store takes any shape in one write (enable/takeover)
                self._apply_replace(entries)
                return
            new_mask = mask_hint if mask_hint is not None else mask_of_entries(entries)
            if new_mask == self.mask and not self._file_lags:
                if trust_mask or self._fingerprint == LedgerStore._fingerprint_of(entries):
                    return  # identical
                self._apply_replace(entries)  # same numbers, changed mids
                return
            max_n = self.max_number
            additions = new_mask & ~self.mask
            removals = self.mask & ~new_mask
            new_max = max(entries) if entries else 0
            if removals == 0 and additions and not additions & ((1 << (max_n + 1)) - 1):
                # only new numbers above the old max: append each -- but only
                # when the kept rows are actually unchanged and the file holds
                # exactly the cached ones (no redundant trailing record for an
                # append to land behind). A caller that has not vouched for the
                # rows (``trust_mask``) may have rewritten a mid below the max,
                # which the mask alone cannot see; the shared prefix is
                # fingerprinted first, like the same-mask case
                if not self._file_shape_matches():
                    self._apply_replace(entries)
                    return
                if not trust_mask and not self._prefix_unchanged(entries):
                    self._apply_replace(entries)
                    return
                for n in mask_bits(additions):
                    mid = entries.get(n)
                    if mid is None:
                        self._apply_replace(entries)  # the hint lied: repack
                        return
                    self._append_new_record(n, mid)
                return
            if additions == 0 and removals and not removals & ((1 << (new_max + 1)) - 1):
                # only a suffix above the new max: trim once, then repack if
                # the trimmed part was keeping the file sparse-shaped
                if self._dense and self._file_shape_matches():
                    os.ftruncate(self._fd, _HEADER_BYTES + new_max * _RECORD.size)
                for n in mask_bits(removals):
                    self._forget(n)
                if not self._file_shape_matches():
                    self._rewrite(self.entries)
                return
            self._apply_replace(entries)

    async def revert_to_file(self) -> None:
        """Drop any in-memory-only mutations and re-read the authoritative file.

        The merge guard calls this when a lock-free fold lost a race against
        live traffic: the fold's adopted ledger may have mutated the cache
        without its save winning, and the cache must not strand ahead of the
        durable state.
        """
        async with self._lock:
            if self._fd is not None:
                self._load()

    def refresh_cache(self) -> None:
        """Re-derive the cache's derived fields from the rows, when they lag.

        An adopted ledger (the live, fold and audit paths) appends accepted
        counts straight into ``entries``; ``mask``, ``max_number`` and the
        fingerprint catch up only when a save syncs them, so a scan that never
        reaches its save (a superseded catch-up is cancelled at exactly that
        point) leaves the derived fields behind the rows they describe and the
        live path would judge counts against a tip the cache already passed.
        The fields describe the cache, not the file, which is reconciled by
        :meth:`sync` (the file's own shape is read from the descriptor, never
        assumed from here).

        Growth is the only way an in-place ledger mutation moves the rows
        (accepts append ``current + 1``), so the row count passing the
        recorded max is the cheap signal; a derivation that re-numbers rows
        they already cover goes through :meth:`sync`/``_apply_replace``.

        Those grown rows were never synced, so the file cannot hold them: the
        cache is marked ahead of the file (``_file_lags``) until a write path
        puts the rows on disk, and :meth:`sync` may not answer "already
        durable" in the meantime.
        """
        if len(self.entries) <= self.max_number:
            return
        self.mask = mask_of_entries(self.entries)
        self.max_number = max(self.entries) if self.entries else 0
        self._fingerprint = LedgerStore._fingerprint_of(self.entries)
        self._dense = self.max_number == len(self.entries)
        self._file_lags = True

    async def close(self) -> None:
        """Flush and release the file handle."""
        async with self._lock:
            if self._fd is not None:
                with os.fdopen(self._fd, "wb", closefd=True) as fh:
                    fh.flush()
                    os.fsync(fh.fileno())
                self._fd = None

    async def delete(self) -> None:
        """Close and remove the store (channel disabled / guild channel gone)."""
        await self.close()
        with _suppress_oserror():
            self.path.unlink()
        self.entries = {}
        self.mask = 0
        self.max_number = 0
        self._fingerprint = 0
        self._loaded = False
        self._dense = True
        self._file_lags = False

    # ------------------------------------------------------------------ #
    # internals (always under self._lock)
    # ------------------------------------------------------------------ #

    def _open(self) -> None:
        if self._fd is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            self._ensure_magic()

    def _ensure_magic(self) -> None:
        """Write the magic header into a brand-new (empty) file so records
        never land where the header belongs."""
        if os.fstat(self._fd).st_size == 0:
            os.pwrite(self._fd, _MAGIC, 0)

    def _load(self) -> None:
        raw = self._read_all()
        payload = raw[_HEADER_BYTES:]
        count, extra = divmod(len(payload), _RECORD.size)
        if extra:
            # a torn final record (crash mid-append): drop it and heal the file
            log.warning("dropped %d-byte torn tail record in %s", extra, self.path)
            payload = payload[: count * _RECORD.size]
            os.ftruncate(self._fd, _HEADER_BYTES + count * _RECORD.size)
        entries: dict[int, int] = {}
        prev = 0
        dense = True
        for number, mid in _RECORD.iter_unpack(payload):
            if number != prev + 1:
                dense = False
            entries[number] = mid
            prev = number
        self.entries = entries
        self.mask = mask_of_entries(entries)
        self.max_number = max(entries) if entries else 0
        self._fingerprint = LedgerStore._fingerprint_of(entries)
        self._dense = not entries or (dense and self.max_number == len(entries))
        self._file_lags = False  # the cache is the file: loaded from it
        self._loaded = True

    def _read_all(self) -> bytes:
        size = os.fstat(self._fd).st_size
        if size <= 0:
            return b""
        data = os.pread(self._fd, size, 0)
        if data[: len(_MAGIC)] != _MAGIC:
            # a foreign or corrupted file: set it aside, never read garbage
            backup = self.path.with_name(f"{self.path.name}.corrupt-{int(time.time())}")
            with _suppress_oserror():
                os.replace(self.path, backup)
                log.warning("set aside corrupt ledger store %s as %s", self.path, backup)
            self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            self._ensure_magic()
            return b""
        return data

    def _append_record(self, number: int, mid: int) -> None:
        if number in self.entries or self._file_lags:
            # Neither can stay append-shaped: a mid replacement would keep the
            # stale on-disk row while a count-based trim cuts into the wrong
            # record, and an append to a lagging file would not sit at the
            # number's slot. Repack the cache instead.
            self.entries[number] = mid
            self.mask |= 1 << number
            self.max_number = max(self.max_number, number)
            self._rewrite(self.entries)
            self._dense = self.max_number == len(self.entries)
            self._fingerprint = LedgerStore._fingerprint_of(self.entries)
            return
        self._append_new_record(number, mid)

    def _append_new_record(self, number: int, mid: int) -> None:
        """Append one record at the file's end; *number* must be unrecorded.

        The live accept path (the ledger mutating an adopted cache in place)
        leaves the store's cache already holding the row, so the caller proves
        the number is new and only the durable record is missing -- that is
        what makes an accept a single 16-byte write.
        """
        offset = os.fstat(self._fd).st_size
        os.pwrite(self._fd, _RECORD.pack(number, mid), offset)
        self._fingerprint ^= _fold(number, mid)
        self.mask |= 1 << number
        self.entries[number] = mid
        if number != self.max_number + 1:
            self._dense = False
        self.max_number = max(self.max_number, number)

    def _prefix_unchanged(self, entries: dict[int, int]) -> bool:
        """True when every cached ``(number, mid)`` row is identical in *entries*.

        The append fast path may only reuse the on-disk rows it does not
        touch, so a caller that has not asserted the structural guarantee
        (see :meth:`sync`) is checked here: a rewritten mid below the max
        forces a repack instead of stranding the stale record.
        """
        fp = 0
        for n in self.entries:
            mid = entries.get(n)
            if mid is None:
                return False
            fp ^= _fold(n, mid)
        return fp == self._fingerprint

    def _file_shape_matches(self) -> bool:
        """True when a positional truncate can safely reach the cache's rows.

        The dense fast-path ``ftruncate``s by the cache's record count, which
        is only valid when on-disk record *k* is cache row *k*: no duplicate
        numbers may precede the cut. A file left with a redundant trailing
        record (a crash mid-replacement re-appended against a surviving
        cache) makes the counts diverge; the caller must repack instead.
        """
        file_records = (os.fstat(self._fd).st_size - _HEADER_BYTES) // _RECORD.size
        return self._dense and file_records == self.max_number

    def _forget(self, number: int) -> None:
        mid = self.entries.pop(number, None)
        if mid is None:
            return
        self.mask ^= 1 << number
        self._fingerprint ^= _fold(number, mid)
        if number == self.max_number:
            self.max_number = max(self.entries) if self.entries else 0

    def _apply_replace(self, entries: dict[int, int]) -> None:
        self._rewrite(entries)
        self.entries = dict(entries)
        self.mask = mask_of_entries(self.entries)
        self.max_number = max(self.entries) if self.entries else 0
        self._fingerprint = LedgerStore._fingerprint_of(self.entries)
        self._dense = bool(self.entries) and self.max_number == len(self.entries)

    def _rewrite(self, entries: dict[int, int]) -> None:
        records = sorted(entries.items())
        buf = _MAGIC + b"".join(_RECORD.pack(n, m) for n, m in records)
        os.pwrite(self._fd, buf, 0)
        os.ftruncate(self._fd, len(buf))
        # a wholesale write carries the cache's rows (its callers adopt the
        # same rows), so the file no longer lags it
        self._file_lags = False

    @staticmethod
    def _fingerprint_of(entries: dict[int, int]) -> int:
        fp = 0
        for n, m in entries.items():
            fp ^= _fold(n, m)
        return fp


class _suppress_oserror:
    """Context manager swallowing (and logging) OSError from cleanup paths."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and issubclass(exc_type, OSError):
            log.warning("cleanup failed: %s", exc)
            return True
        return False
