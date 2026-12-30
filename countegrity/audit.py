"""Pure sectioned-audit logic for Countegrity: no Discord imports, unit-testable.

The audit's promise is that the whole channel log is re-derived against the
checkpoint every day, regardless of how long the channel is. Doing that with
one whole-log read would burst the history rate limit for long channels, so
the log is split into fixed numeric *sections* (``section_size`` counts each)
and every section is re-derived independently: the messages that belong to it
are replayed against the persisted ledger *prefix* (everything the checkpoint
recorded below the section), which makes a section verify deterministically
and idempotently -- replaying the same messages always yields the same
derived entries, exactly like a whole-log replay but without re-reading
anything older than the section.

Correctness rests on the prefix being exact, which holds because:

- the persisted ledger is only ever written under the channel lock (live
  traffic and tail folds), and
- the numbers below the recorded tip are dense: a missing count / edited
  message raises a repair notice and freezes the channel until an admin
  confirms, so the audit never has to sweep across an un-recorded gap.

A section is verified as *consistent* when every number the checkpoint
recorded in it re-derives to the same message id; a number it recorded but
the replay lost is a breach (its message was deleted, or edited until it no
longer reads as its count). A recorded count only the author lock rejects is
not a breach: the row is proof the live path accepted it (with the lock left
open, as it does when it cannot read the tip author), so the replay re-derives
it from that row. Violations the replay classifies are only deletable when
they back no recorded ledger row (the same deletion gate the whole-log scan
always used), so a partial read can never delete a count.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from .ledger import (
    ACCEPTED,
    SAME_AUTHOR,
    Ledger,
    Record,
    Verdict,
    detect_holes,
)

__all__ = [
    "mark_sections_verified",
    "next_section",
    "replay_section",
    "sections_per_pass",
    "span_missing",
    "walk_top",
]


@dataclass(frozen=True)
class SectionStep:
    """The next section a sweep should visit (see :func:`next_section`)."""

    start: int  # first number of the section (inclusive)
    end: int  # last number of the section (inclusive)
    next_top: int  # the walk position after this section (0 = rotation done)
    completes_rotation: bool  # this section covers number 1: the rotation ends


def walk_top(next_top: Optional[int], current: int) -> int:
    """The number the sweep is parked on for a channel at *current*.

    *next_top* while it is a live walk position (within ``1..current``), else
    *current*: a fresh channel starts at its tip, and a wiped (shrunken)
    ledger clamps the walk back to the tip it now has.
    """
    if next_top is not None and 0 < next_top <= current:
        return next_top
    return current


def next_section(
    next_top: Optional[int], current: int, section_size: int
) -> Optional[SectionStep]:
    """The next section to sweep for a channel at *current*, or ``None`` when
    the channel has nothing recorded.

    Sections are fixed number ranges of ``section_size`` counts. The sweep
    visits them newest-first: it starts at the section containing the
    recorded tip and walks down one section at a time, so new counts are
    audited before anything deeper (deprioritizing the older items). When
    the walk reaches number 1 the rotation is complete and the walk restarts
    from the tip on the next pass. A tip that grew while the walk was in
    flight is folded by the tail drain; the walk position itself only ever
    decreases, and a wiped (shrunken) ledger clamps it back to the tip.
    """
    if current < 1:
        return None
    size = max(1, section_size)
    top = walk_top(next_top, current)
    start = ((top - 1) // size) * size + 1
    return SectionStep(start=start, end=top, next_top=start - 1, completes_rotation=start == 1)


def sections_per_pass(
    audit: Mapping[str, Any],
    current: int,
    *,
    section_size: int,
    max_per_pass: int,
    pass_interval_seconds: float,
) -> int:
    """How many sections one audit pass may sweep (adaptive backlog drain).

    The sweep must complete a full rotation within a day even for long
    channels, so the remaining sections are spread over the passes left in a
    day, capped by *max_per_pass* so a pass can never blow the request budget
    for hot channels (very long channels degrade gracefully, oldest-first,
    over a few rotations).
    """
    top = walk_top(audit.get("next_top"), current)
    remaining = (top + section_size - 1) // section_size
    cycles_left = max(1, int((24 * 3600) / pass_interval_seconds))
    per_pass = (remaining + cycles_left - 1) // cycles_left
    return max(1, min(max_per_pass, per_pass))


def mark_sections_verified(
    state: dict[str, Any], current: int, *, section_size: int, stamp: str
) -> None:
    """Stamp every section *stamp* just re-derived as fresh, in *state*.

    A whole-log read (an enable scan) replays the log from the channel start,
    so every section covering ``1..current`` was verified by that read;
    recording it keeps the sweep from re-reading the same log for nothing
    within the freshness window. Only a caller that read the whole log may
    call this: a truncated read proves nothing above its cap.
    """
    if current < 1:
        return
    audit = dict(state.get("audit") or {})
    sections = dict(audit.get("sections") or {})
    for index in range((current - 1) // section_size + 1):
        sections[str(index)] = stamp
    audit["sections"] = sections
    state["audit"] = audit


def replay_section(
    persisted_entries: Mapping[int, int],
    start: int,
    end: int,
    records: Sequence[Record],
    *,
    last_author: Optional[int],
    allow_same_before: int = 0,
    allow_intro: bool = False,
) -> tuple[Ledger, list[tuple[Record, Verdict]]]:
    """Re-derive numbers [start..end] by replaying *records* after the prefix.

    The prefix is the persisted ledger up to ``start - 1`` -- its count, last
    author and entries are the replay's starting state -- so the section is
    verified in isolation *and* idempotently (replaying the same messages
    always yields the same derived ledger, like a whole-log replay, because
    only the section's own messages and the immutable prefix are consulted).

    Records are expected oldest-first, the order discord's history returns.
    Records that replay as ACCEPTED advance the derived ledger; violations
    are returned for the caller's deletion gate. Bot and Discord system
    records are ignored, exactly as when the log is built live; webhook
    records are violations (they never count and are enforced).

    A record that is the message the checkpoint recorded for the number the
    sequence is waiting for is accepted even when only the author lock rejects
    it (see the loop below): the checkpoint proves that count was accepted, so
    the section must re-derive it rather than report a false breach.
    *allow_intro* lets non-count messages before count 1 re-derive as allowed
    intros, exactly as the live path and whole-log validation treat them.
    """
    prefix = {n: mid for n, mid in persisted_entries.items() if n < start}
    ledger = Ledger(
        current=start - 1 if start > 1 else 0,
        last_author=last_author,
        entries=prefix,
        allow_same_before=allow_same_before,
        allow_intro=allow_intro,
    )
    violations: list[tuple[Record, Verdict]] = []
    for record in records:
        verdict = ledger.ingest(record)
        if verdict.kind == ACCEPTED:
            continue
        if (
            verdict.kind == SAME_AUTHOR
            and persisted_entries.get(verdict.number) == record.message_id
        ):
            # The record is the message the checkpoint recorded for the number
            # the sequence is waiting for, so the count was accepted live --
            # with the author lock open, which the live path does when it
            # cannot read the tip author (it stores no authors). Re-litigating
            # rule 4 here would report a recorded count as a breach whose
            # message reads exactly as its count; the row is the proof instead.
            ledger.accept_recorded(record, verdict.number)
            continue
        if verdict.is_violation:
            violations.append((record, verdict))
    return ledger, violations


def span_missing(
    persisted_entries: Mapping[int, int],
    derived_entries: Mapping[int, int],
    start: int,
    end: int,
) -> list[int]:
    """Numbers in [start..end] the checkpoint recorded but the replay lost.

    A count whose message is gone (deleted) or no longer reads as its number
    (edited) never makes it into the derived entries, so ``persisted -
    derived`` restricted to the section is exactly the set of breaches there;
    the first entry drives the repair notice. The comparison is
    :func:`countegrity.ledger.detect_holes` scoped to the section, so a
    section never builds temporary sets either.
    """
    return detect_holes(persisted_entries, derived_entries, start=start, end=end)
