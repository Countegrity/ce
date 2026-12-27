"""Pure counting logic for Countegrity: no Discord imports, unit-testable.

A channel's log is reduced to :class:`Record` objects (message id, content,
author, components) and evaluated by :class:`Ledger`. Everything here is
deterministic: the same ordered log always yields the same state, which is
what makes full whole-log scans idempotent.

Rules enforced:

1. the author must be a user, not a bot or webhook,
2. the content must be a strict single-token positive integer,
3. the integer must be exactly ``last accepted + 1``,
4. the author must differ from the author of the last accepted count,
5. the count body must be the only component (no embeds, attachments,
   stickers, reply reference, poll or activity),
6. reactions are never a component and are ignored entirely.

Rule 4 (the author lock) is conditional: ``allow_same_before`` sets the
highest count for which a same-author increment is still accepted. Counts at
or below it (historical increments, for example from a lenient bot) re-derive
as accepted forever, which keeps whole-log scans idempotent; from
``allow_same_before + 1`` on, counts must alternate. ``None`` lifts the lock
entirely (permissive derivation).

The sequence always starts at 1: the first accepted count must be ``"1"``,
and any number that cannot continue the sequence from 1 is a violation. The
ledger is the persisted checkpoint, but it is a re-derivable function of the
log, so the stored ``current`` is the value of the newest count message by
construction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

__all__ = [
    "ACCEPTED",
    "DUPLICATE",
    "EXTRA_COMPONENTS",
    "GAP_JUMP",
    "IGNORED",
    "NOT_A_COUNT",
    "SAME_AUTHOR",
    "WRONG_NUMBER",
    "Ledger",
    "RebuildResult",
    "Record",
    "Verdict",
    "detect_holes",
    "lowest_bit",
    "mask_bits",
    "mask_of_entries",
    "mask_range",
    "parse_count",
    "run_is_dense",
]

# The ledger's number set is dense by construction (accepted counts are
# exactly current + 1), so it can ride a Python big-int as a bitset: "bit n
# set" means "count n is recorded". Comparisons, differences and "first hole"
# queries run as single C-loop word ops on the int -- the pure-Python answer
# to a Roaring Bitmap for this data shape -- instead of materializing full
# Python sets. The payload (message ids) stays in the entries mapping.


def mask_of_entries(entries: Mapping[int, int]) -> int:
    """Bit *n* set for every recorded number *n* in *entries*."""
    mask = 0
    for n in entries:
        mask |= 1 << n
    return mask


def mask_range(start: int, end: int) -> int:
    """A mask covering numbers [start..end] inclusive (0 for an empty range)."""
    if end < start:
        return 0
    width = end - start + 1
    return ((1 << width) - 1) << start


def run_is_dense(mask: int, start: int, end: int) -> bool:
    """True when *mask*'s numbers are exactly the run ``[start..end]``.

    Every number of the run must be set and nothing may sit above *end*: the
    callers ask this of a ledger whose rows are supposed to stop at the tip
    they name, where a row past *end* means the mask has moved on and the run
    no longer describes it. An empty run (``end < start``) is dense: there is
    nothing to prove.
    """
    width = end - start + 1
    return width <= 0 or mask >> start == (1 << width) - 1


def mask_bits(mask: int) -> list[int]:
    """The members of *mask* in ascending order (``[]`` for 0)."""
    out: list[int] = []
    while mask:
        bit = mask & -mask
        out.append(bit.bit_length() - 1)
        mask ^= bit
    return out


def lowest_bit(mask: int) -> Optional[int]:
    """The smallest set bit of *mask*, or ``None`` for 0."""
    if not mask:
        return None
    return (mask & -mask).bit_length() - 1


# Verdict kinds.
ACCEPTED = "accepted"  # a valid count that advanced the sequence
DUPLICATE = "duplicate"  # a number that was already counted
EXTRA_COMPONENTS = "extra_components"  # right number/author, but carries extras
GAP_JUMP = "gap_jump"  # number jumps over the expected one (missed counts)
IGNORED = "ignored"  # bot, webhook or system message: never processed
NOT_A_COUNT = "not_a_count"  # content is not a strict positive integer
SAME_AUTHOR = "same_author"  # same user as the last accepted count
WRONG_NUMBER = "wrong_number"  # a number at or below current, never counted

_VIOLATION_KINDS = frozenset(
    {
        DUPLICATE,
        EXTRA_COMPONENTS,
        GAP_JUMP,
        NOT_A_COUNT,
        SAME_AUTHOR,
        WRONG_NUMBER,
    }
)


def parse_count(content: str) -> Optional[int]:
    """Return the count iff *content* is a strict positive-integer token.

    Zero tolerance: no surrounding whitespace, no sign, no separators, no
    zero-padding, no Unicode digit lookalikes. ``"0"`` is not positive, so it
    parses to ``None``.
    """
    if not content:
        return None
    if len(content) > 1 and content[0] == "0":
        return None
    if not content.isascii() or not content.isdigit():
        return None
    value = int(content)
    if value < 1:
        return None
    return value


@dataclass(frozen=True)
class Record:
    """A single message from a counting channel, reduced to what matters.

    ``created_at`` and ``pinned`` are metadata rather than counting inputs:
    the cog uses them to prune its own transient messages (rejection notices,
    command replies) without ever touching a pinned message.
    """

    message_id: int
    content: str
    author_id: int
    is_bot: bool = False
    webhook_id: Optional[int] = None
    has_extra_components: bool = False
    created_at: Optional[datetime] = None
    pinned: bool = False
    is_system: bool = False

    @property
    def is_countable(self) -> bool:
        """True for a user message; bots, webhooks and system messages never count."""
        return not self.is_bot and self.webhook_id is None and not self.is_system


@dataclass(frozen=True)
class Verdict:
    """Classification of one :class:`Record` against a :class:`Ledger`."""

    kind: str
    number: Optional[int] = None  # parsed number, when the content had one
    expected: Optional[int] = None  # the number the sequence was waiting for

    @property
    def is_violation(self) -> bool:
        return self.kind in _VIOLATION_KINDS


class Ledger:
    """Evaluates an ordered log and holds the derived state.

    State is ``current`` (the last accepted number, or 0 before the first
    count), ``last_author`` (author of the last accepted count) and
    ``entries`` (number -> message id for every accepted count). ``entries``
    is the persisted checkpoint used for gap detection and for the repair
    commands. ``allow_same_before`` softens rule 4 (the author lock): a
    same-author increment is accepted for counts up to and including it,
    which keeps historical bot-era counts re-derivable while the lock is
    enforced above it.
    """

    def __init__(
        self,
        current: Optional[int] = None,
        last_author: Optional[int] = None,
        entries: Optional[Mapping[int, int]] = None,
        allow_same_before: Optional[int] = 0,
        *,
        _adopt: bool = False,
    ) -> None:
        # A fresh ledger expects 1: the sequence always starts at 1.
        self.current = 0 if current is None else current
        self.last_author = last_author
        # Preserve insertion order: numbers are added strictly increasing.
        # ``_adopt`` (the cog's store fast path) reuses the caller's dict
        # instead of copying so the live path never copies the ledger.
        self.entries: dict[int, int] = entries if _adopt else dict(entries or {})
        self.allow_same_before = allow_same_before
        self._mask: Optional[int] = None

    @property
    def next_expected(self) -> int:
        """The number the next accepted message must carry."""
        return self.current + 1

    @property
    def mask(self) -> int:
        """Bit *n* set for every accepted count *n* (the number set).

        Built lazily and maintained by :meth:`_accept`, so set algebra on the
        ledger (hole detection, span comparisons) never rebuilds Python sets.
        """
        if self._mask is None:
            self._mask = mask_of_entries(self.entries)
        return self._mask

    def ingest(self, record: Record) -> Verdict:
        """Classify one record and advance the state if it is a valid count.

        Does not handle deletions or re-orders: callers feed records in
        chronological order; ``rebuild`` does that from a whole log.
        """
        if record.is_system or not record.is_countable:
            return Verdict(IGNORED)

        number = parse_count(record.content)
        if number is None:
            return Verdict(NOT_A_COUNT, expected=self.next_expected)

        if number != self.next_expected:
            if number > self.current:
                kind = GAP_JUMP
            elif number in self.entries:
                kind = DUPLICATE
            else:
                kind = WRONG_NUMBER
            return Verdict(kind, number=number, expected=self.next_expected)

        if (
            self.last_author is not None
            and record.author_id == self.last_author
            and (self.allow_same_before is not None and number > self.allow_same_before)
        ):
            return Verdict(SAME_AUTHOR, number=number, expected=self.next_expected)

        if record.has_extra_components:
            return Verdict(EXTRA_COMPONENTS, number=number, expected=self.next_expected)

        self._accept(record, number)
        return Verdict(ACCEPTED, number=number)

    def accept_recorded(self, record: Record, number: int) -> None:
        """Accept *record* as count *number* on the strength of a recorded row.

        The author lock is the one rule whose outcome depends on state the
        checkpoint does not store (the author of the count below), so the live
        path may accept a same-author count with the lock left open and record
        it; re-litigating that accept would report a recorded count as a breach
        it is not. Callers pass the number this ledger is waiting for, and only
        after checking the row really is this message.
        """
        self._accept(record, number)

    def _accept(self, record: Record, number: int) -> None:
        self.current = number
        self.last_author = record.author_id
        self.entries[number] = record.message_id
        if self._mask is not None:
            self._mask |= 1 << number


@dataclass
class RebuildResult:
    """Outcome of evaluating a whole log from scratch."""

    ledger: Ledger
    accepted: list[Record] = field(default_factory=list)
    violations: list[tuple[Record, Verdict]] = field(default_factory=list)


def rebuild(records: Sequence[Record], *, allow_same_before: Optional[int] = 0) -> RebuildResult:
    """Evaluate an ordered log from scratch (a full scan).

    Deterministic and idempotent: replaying the same log always produces the
    same ledger, so a scan can overwrite the checkpoint safely.
    ``allow_same_before`` mirrors :class:`Ledger`: it keeps historical
    same-author counts (at or below the limit) accepted, so a channel taken
    over from a lenient bot re-derives consistently with its live state.
    """
    ledger = Ledger(allow_same_before=allow_same_before)
    result = RebuildResult(ledger=ledger)
    for record in records:
        verdict = ledger.ingest(record)
        if verdict.kind == ACCEPTED:
            result.accepted.append(record)
        elif verdict.is_violation:
            result.violations.append((record, verdict))
    return result


def detect_holes(
    persisted_entries: Mapping[int, int],
    derived_entries: Mapping[int, int],
    start: int = 1,
    end: Optional[int] = None,
) -> list[int]:
    """Numbers the checkpoint recorded but the log no longer proves.

    A count whose message was deleted (or edited until it no longer reads as
    its number) is missing from a fresh derivation, so ``persisted - derived``
    is exactly the set of breaches. Restricted to ``[start..end]`` when *end*
    is given (one sweep section; see
    :func:`countegrity.audit.span_missing`), unbounded otherwise. Sorted
    ascending; the first entry is the oldest breach. Runs on integer bitsets,
    so a whole-log comparison never materializes full Python sets.
    """
    missing = mask_of_entries(persisted_entries) & ~mask_of_entries(derived_entries)
    if end is not None:
        missing &= mask_range(max(1, start), end)
    return mask_bits(missing)
