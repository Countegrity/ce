"""Whole-log enable validation: a streaming derivation and a live-event queue.

``[p]count setchannel`` must validate a channel's *entire* log before it can
enable counting: a validation that stops early leaves whatever sits above its
cap in a channel the cog then treats as a clean sequence from 1. A whole-log
read of a long channel takes minutes, and it is not a snapshot, so the two pure
pieces of that work live here (the Discord I/O stays in the cog):

- :class:`LogValidator` streams the log into the derivation an enable adopts
  (mirroring a whole-log replay through :class:`~countegrity.ledger.Ledger`) while keeping only a bounded
  sample of the violations plus their exact tallies, so a million-message log
  never materializes in memory.
- :class:`PendingEnable` queues the live events (new messages, deletions and
  edits) the channel receives *while* that read runs, and
  :func:`replay_events` folds them into the derivation afterwards: a message
  the scan counted can be deleted mid-read, and a count posted mid-read may
  never reach the scan at all. Replay either brings the checkpoint to the true
  tip (a valid count posted while validating is kept) or refuses the enable,
  because the log the scan proved is no longer the log the channel holds.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

from .ledger import (
    DUPLICATE,
    EXTRA_COMPONENTS,
    GAP_JUMP,
    NOT_A_COUNT,
    SAME_AUTHOR,
    WEBHOOK,
    WRONG_NUMBER,
    Ledger,
    Record,
    Verdict,
)

__all__ = [
    "DELETE",
    "EDIT",
    "MESSAGE",
    "EnableScan",
    "LogValidator",
    "PendingEnable",
    "PendingEvent",
    "ViolationSample",
    "replay_events",
    "violation_reason",
]

# How many rule-breaking records the refusal report lists with a jump link;
# every violation is still counted (see ViolationSample).
MAX_REPORTED_VIOLATIONS = 8

# Event kinds the live listeners hand to a channel's queue while its log is
# validated.
MESSAGE = "message"  # a user message arrived
DELETE = "delete"  # a message was deleted
EDIT = "edit"  # a message was edited


def violation_reason(verdict: Verdict) -> str:
    """A short human label for the rule *verdict* broke."""
    if verdict.kind == NOT_A_COUNT:
        return "not a count"
    if verdict.kind == GAP_JUMP:
        return f"skips the sequence (next expected {verdict.expected})"
    if verdict.kind == DUPLICATE:
        return "already counted"
    if verdict.kind == WRONG_NUMBER:
        return "wrong number"
    if verdict.kind == SAME_AUTHOR:
        return "same author as the previous count"
    if verdict.kind == EXTRA_COMPONENTS:
        return "carries extra content"
    if verdict.kind == WEBHOOK:
        return "posted by a webhook"
    return verdict.kind


class ViolationSample(list):
    """A bounded sample of rule-breaking records plus the full tally.

    A ``list`` so callers (the refusal report) can iterate the sample directly;
    ``counts`` and ``total`` describe *every* violation the validation saw,
    because a million-message log must not be materialized just to report on it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.counts: Counter[str] = Counter()
        self.total = 0

    def add(self, record: Record, verdict: Verdict) -> None:
        self.total += 1
        self.counts[verdict.kind] += 1
        if len(self) < MAX_REPORTED_VIOLATIONS:
            self.append((record, verdict))


class LogValidator:
    """A streaming whole-log enable validation.

    Mirrors one pass of a whole-log replay over the records, which is what an
    enable adopts: every rule violation (including a same-author increment
    above the limit) refuses the enable. Every countable record is fed the one
    derivation, so the result matches a whole-log replay exactly without
    holding the log. *allow_same_before* is the lock
    limit (the enable uses the default, 0: no checkpoint exists yet; the
    lost-checkpoint recovery passes the stored admin limit).
    *exclude_message_id* is a message read from the log but left out of the
    derivation (the ``setchannel`` invocation itself, which sits in the target
    channel's history and is not a count); its position still advances the
    read tip so a later catch-up does not replay it as a violation.
    """

    def __init__(
        self,
        *,
        allow_same_before: int = 0,
        allow_intro: bool = False,
        exclude_message_id: Optional[int] = None,
    ) -> None:
        self.strict = Ledger(allow_same_before=allow_same_before, allow_intro=allow_intro)
        self.violations = ViolationSample()
        self.records = 0  # every record read, for the progress notice
        self.tip: Optional[int] = None  # the newest record read
        self._exclude_message_id = exclude_message_id

    def _excluded(self, record: Record) -> bool:
        return record.message_id == self._exclude_message_id

    def ingest(self, record: Record) -> None:
        """Feed one record, in log order."""
        self.records += 1
        if record.is_system:
            return  # Discord system message: not a user record, never the tip
        self.tip = record.message_id
        if self._excluded(record):
            return  # an invoking command message: read, but never a count
        if not record.is_countable:
            return  # never a count (rule 1): skip the derivation entirely
        verdict = self.strict.ingest(record)
        if verdict.is_violation:
            self.violations.add(record, verdict)

    @property
    def accepted(self) -> bool:
        """The log replays as a clean sequence from 1 (or holds no user message)."""
        return self.violations.total == 0

    @property
    def ledger(self) -> Ledger:
        """The derivation to adopt: the strict ledger."""
        return self.strict


@dataclass
class EnableScan:
    """The outcome of a whole-log enable validation."""

    ok: bool
    reason: Optional[str] = None  # why not, when ``not ok``
    ledger: Optional[Ledger] = None  # the derivation to adopt
    tip: Optional[int] = None  # the newest message the scan read
    violations: ViolationSample = field(default_factory=ViolationSample)
    allow_intro: bool = False  # carry the intro setting the scan accepted with


@dataclass(frozen=True)
class PendingEvent:
    """One live event for a channel whose log is being validated."""

    kind: str
    message_id: int
    record: Optional[Record] = None  # set for MESSAGE, the record to replay

    @classmethod
    def message(cls, record: Record) -> PendingEvent:
        return cls(MESSAGE, record.message_id, record)

    @classmethod
    def delete(cls, message_id: int) -> PendingEvent:
        return cls(DELETE, message_id)

    @classmethod
    def edit(cls, message_id: int) -> PendingEvent:
        return cls(EDIT, message_id)


class PendingEnable:
    """The live events a channel receives while its log is validated.

    The listeners hand events here instead of handling them: the channel has no
    checkpoint yet, so the live path would drop a message it cannot judge, and
    a deletion of a message the running scan counted would go unnoticed.
    Recording is lock-guarded so that closing the queue (the enable's final
    phase, under the channel lock) cannot race an event into a queue nobody
    reads: :meth:`record` answers ``False`` once closed, and the listener then
    takes the normal live path.
    """

    def __init__(self) -> None:
        self._events: list[PendingEvent] = []
        self._lock = asyncio.Lock()
        self._closed = False

    async def record(self, *events: PendingEvent) -> bool:
        """Queue *events*; ``False`` once the queue is closed (take the live path)."""
        async with self._lock:
            if self._closed:
                return False
            self._events.extend(events)
            return True

    async def close(self) -> list[PendingEvent]:
        """Close the queue and take the events recorded so far (final phase)."""
        async with self._lock:
            self._closed = True
            events = self._events
            self._events = []
            return events

    def close_now(self) -> None:
        """Close without awaiting (cog unload, the channel is gone)."""
        self._closed = True


def replay_events(
    ledger: Ledger, tip: Optional[int], events: Sequence[PendingEvent]
) -> tuple[Optional[str], Optional[int]]:
    """Apply the events observed during validation to the derivation.

    Returns ``(refusal, tip)``: a human-readable *refusal* detail when the
    channel no longer holds the log the scan proved -- a counted message
    deleted or edited, or a new message that cannot continue the sequence --
    else ``None`` and the checkpoint's tip. Events at or below the scan's own
    tip are skipped: the read already classified that position, so a count the
    scan itself saw is never replayed as a duplicate. An edit of a counted
    message refuses without re-reading it: the content the scan validated is
    not what the channel holds any more, and a retry is cheap next to judging
    a derivation the channel has already moved past.
    """
    recorded = (
        {mid: number for number, mid in ledger.entries.items()}
        if any(event.kind in (DELETE, EDIT) for event in events)
        else None
    )
    for event in events:
        if event.kind == MESSAGE:
            record = event.record
            if (
                record is None
                or record.is_system
                or (tip is not None and record.message_id <= tip)
            ):
                continue
            verdict = ledger.ingest(record)
            # Enable validation ignores non-countable records (bots and
            # webhooks): a webhook history must not refuse the channel.
            if verdict.is_violation and record.is_countable:
                return (f"a message posted while validating was {violation_reason(verdict)}", tip)
            tip = record.message_id
            if recorded is not None and verdict.number is not None:
                # keep the lookup current: this count can be deleted later in
                # the same validation, and that must refuse the enable
                recorded[record.message_id] = verdict.number
            continue
        number = recorded.get(event.message_id) if recorded is not None else None
        if number is None:
            continue  # not a counted message: nothing the derivation depends on
        if event.kind == DELETE:
            return (f"count {number}'s message was deleted while validating", tip)
        return (f"the message counting {number} was edited while validating", tip)
    return None, tip
