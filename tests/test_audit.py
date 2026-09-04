"""Unit tests for the pure sectioned-audit logic in countegrity.audit."""

from countegrity.audit import next_section, replay_section, span_missing
from countegrity.ledger import NOT_A_COUNT, SAME_AUTHOR, Record


# fmt: off
def rec(message_id, content, author_id, **kw):
    return Record(message_id=message_id, content=content, author_id=author_id, **kw)
# fmt: on


def test_next_section_empty_channel():
    assert next_section(None, 0, 3000) is None
    assert next_section(0, 0, 3000) is None


def test_next_section_small_channel_is_one_section():
    step = next_section(None, 5, 3000)
    assert step.start == 1
    assert step.end == 5
    assert step.next_top == 0
    assert step.completes_rotation  # number 1 was covered: rotation done


def test_next_section_walks_newest_first_in_aligned_chunks():
    # current 9 with size 3: first the top section [7..9], then [4..6],
    # then [1..3]; only the last one completes the rotation
    step = next_section(None, 9, 3)
    assert (step.start, step.end, step.next_top) == (7, 9, 6)
    assert not step.completes_rotation

    step = next_section(6, 9, 3)
    assert (step.start, step.end, step.next_top) == (4, 6, 3)
    assert not step.completes_rotation

    step = next_section(3, 9, 3)
    assert (step.start, step.end, step.next_top) == (1, 3, 0)
    assert step.completes_rotation

    # after the rotation the walk restarts from the (possibly grew) tip
    step = next_section(0, 9, 3)
    assert (step.start, step.end) == (7, 9)


def test_next_section_walk_ignores_growth_mid_rotation():
    # the tip may grow while the walk is in flight; the drain folds the new
    # counts, so the walk itself keeps descending (the new section is swept
    # when the rotation restarts at the tip)
    step = next_section(2, 9, 3)
    assert (step.start, step.end, step.next_top) == (1, 2, 0)
    assert step.completes_rotation


def test_next_section_restarts_from_a_grown_tip():
    # once the walk is done, the next rotation starts at the current tip
    step = next_section(0, 9, 3)
    assert (step.start, step.end) == (7, 9)


def test_next_section_clamps_when_the_ledger_shrank():
    # a remake wiped the log back below the walk position
    step = next_section(7, 4, 3)
    assert (step.start, step.end) == (4, 4)


def test_replay_section_from_channel_start_is_a_rebuild():
    persisted = {}
    ledger, violations = replay_section(
        persisted,
        1,
        3,
        [rec(1, "1", 100), rec(2, "2", 101), rec(3, "3", 100)],
        last_author=None,
        allow_same_before=0,
    )
    assert ledger.current == 3
    assert ledger.last_author == 100
    assert ledger.entries == {1: 1, 2: 2, 3: 3}
    assert violations == []


def test_replay_section_against_a_prefix():
    # numbers 3..4 replay against the persisted prefix 1..2, so the derived
    # ledger carries the whole sequence and numbering keeps no gap
    persisted = {1: 10, 2: 20}
    ledger, violations = replay_section(
        persisted,
        3,
        4,
        [rec(11, "3", 100), rec(12, "4", 101)],
        last_author=101,  # the author of count 2
        allow_same_before=0,
    )
    assert ledger.current == 4
    assert ledger.entries == {1: 10, 2: 20, 3: 11, 4: 12}
    assert violations == []


def test_replay_section_enforces_the_author_lock_at_the_boundary():
    # count 3 by the same person who counted 2 (the prefix's last author) is
    # a same-author violation even though the prefix starts below the section
    persisted = {1: 10, 2: 20}
    ledger, violations = replay_section(
        persisted,
        3,
        3,
        [rec(11, "3", 101)],
        last_author=101,
        allow_same_before=0,
    )
    assert ledger.current == 2  # nothing accepted
    assert [(v.kind, v.number) for _r, v in violations] == [(SAME_AUTHOR, 3)]


def test_replay_section_ignores_bots_and_webhooks():
    # a bot's message never claims a count: the sequence starts at the first
    # user message regardless of how many bot messages came before it
    ledger, violations = replay_section(
        {},
        1,
        3,
        [rec(1, "1", 999, is_bot=True), rec(2, "1", 100), rec(3, "2", 101)],
        last_author=None,
        allow_same_before=0,
    )
    assert violations == []
    assert ledger.entries == {1: 2, 2: 3}
    assert ledger.current == 2


def test_replay_section_marks_gap_jumps_and_non_counts():
    ledger, violations = replay_section(
        {},
        1,
        4,
        [rec(1, "1", 100), rec(2, "lol", 101), rec(3, "5", 100)],
        last_author=None,
        allow_same_before=0,
    )
    kinds = [v.kind for _r, v in violations]
    assert NOT_A_COUNT in kinds
    assert ledger.current == 1  # 5 skips 2..4; nothing past it is accepted


def test_replay_section_is_idempotent():
    persisted = {1: 10, 2: 20}
    records = [rec(11, "3", 100), rec(12, "4", 101)]
    a, _ = replay_section(persisted, 3, 4, records, last_author=101, allow_same_before=0)
    b, _ = replay_section(persisted, 3, 4, records, last_author=101, allow_same_before=0)
    assert a.entries == b.entries
    assert a.current == b.current
    assert a.last_author == b.last_author


def test_span_missing_scoped_to_the_section():
    persisted = {1: 10, 2: 20, 3: 30, 4: 40}
    derived = {1: 10, 3: 30, 4: 40}  # count 2's message is gone
    assert span_missing(persisted, derived, 1, 4) == [2]
    # a deleted count just outside the section must not leak in
    assert span_missing(persisted, derived, 3, 4) == []
    assert span_missing(persisted, derived, 1, 1) == []


def test_span_missing_never_reports_unrecorded_numbers():
    persisted = {2: 20}  # an odd prefix (number 1 unrecorded)
    derived = {}
    assert span_missing(persisted, derived, 1, 2) == [2]
    assert span_missing(persisted, derived, 1, 1) == []
