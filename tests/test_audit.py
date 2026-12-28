"""Unit tests for the pure sectioned-audit logic in countegrity.audit."""

from countegrity.audit import (
    mark_sections_verified,
    next_section,
    replay_section,
    sections_per_pass,
    span_missing,
)
from countegrity.ledger import NOT_A_COUNT, SAME_AUTHOR, WEBHOOK
from tests.helpers import rec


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


def test_replay_section_from_channel_start_is_a_whole_log_replay():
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


def test_replay_section_ignores_bots_and_enforces_webhooks():
    # bots never claim a count; webhook messages are violations that do not
    # advance the derived sequence either, so the user count after one still
    # re-derives cleanly
    ledger, violations = replay_section(
        {},
        1,
        4,
        [
            rec(1, "1", 999, is_bot=True),
            rec(2, "1", 100),
            rec(3, "2", 101, webhook_id=7),
            rec(4, "2", 101),
        ],
        last_author=None,
        allow_same_before=0,
    )
    assert [(r.message_id, v.kind) for r, v in violations] == [(3, WEBHOOK)]
    assert ledger.entries == {1: 2, 2: 4}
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


def test_sections_per_pass_spreads_the_rotation_over_a_day():
    # 3,000,000 counts at 3,000 per section is 1,000 sections; the default
    # cadence is 144 passes a day, so the walk needs 7 a pass
    assert (
        sections_per_pass(
            {},
            3_000_000,
            section_size=3000,
            max_per_pass=8,
            pass_interval_seconds=600,
        )
        == 7
    )


def test_sections_per_pass_is_capped_and_never_zero():
    # a single-section channel sweeps once, and an enormous backlog degrades
    # to the per-pass ceiling instead of bursting the request budget
    assert (
        sections_per_pass({}, 5, section_size=3000, max_per_pass=8, pass_interval_seconds=600) == 1
    )
    assert (
        sections_per_pass(
            {},
            300_000_000,
            section_size=3000,
            max_per_pass=8,
            pass_interval_seconds=600,
        )
        == 8
    )


def test_sections_per_pass_honours_the_walk_position():
    # a walk parked deep in the log has only that much left to sweep, however
    # long the channel above it is
    audit = {"next_top": 3000}  # 1 section left (3,000..1)
    assert (
        sections_per_pass(
            audit, 3_000_000, section_size=3000, max_per_pass=8, pass_interval_seconds=600
        )
        == 1
    )


def test_mark_sections_verified_stamps_every_section_read():
    state = {"audit": {"next_top": 7, "sections": {"0": "old"}}}
    mark_sections_verified(state, 6500, section_size=3000, stamp="now")
    # 6,500 counts span sections 0, 1 and 2; untouched sections keep their stamp
    assert state["audit"]["sections"] == {"0": "now", "1": "now", "2": "now"}
    assert state["audit"]["next_top"] == 7  # the walk position is not the scan's business


def test_mark_sections_verified_leaves_nothing_to_stamp_alone():
    state = {"audit": {"sections": {}}}
    mark_sections_verified(state, 0, section_size=3000, stamp="now")
    assert state["audit"]["sections"] == {}
    assert "audit" in state  # a scan of an empty channel touches nothing


def test_mark_sections_verified_does_not_alias_the_caller_state():
    original = {"next_top": None, "sections": {"0": "old"}}
    state = {"audit": original}
    mark_sections_verified(state, 3000, section_size=3000, stamp="now")
    assert original == {"next_top": None, "sections": {"0": "old"}}
