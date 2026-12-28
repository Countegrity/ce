"""Unit tests for the pure pieces of the enable validation (``enable.py``).

The streaming validator must re-derive exactly what a whole-log replay does,
keep the violation tally exact while holding only a bounded sample, and replay
a validation's live events with the skip rule that keeps what the read already
classified from being judged twice.
"""

from collections import Counter

from countegrity.enable import (
    DELETE,
    EDIT,
    MESSAGE,
    LogValidator,
    PendingEnable,
    PendingEvent,
    replay_events,
)
from countegrity.ledger import (
    GAP_JUMP,
    NOT_A_COUNT,
    SAME_AUTHOR,
    Ledger,
)
from tests.helpers import rec

_BASE = 1_000_000


def _log(upto, *, same_author=False, base=_BASE):
    return [
        rec(base + n, str(n), 100 if same_author else 100 + (n % 2)) for n in range(1, upto + 1)
    ]


def _validate(log):
    validator = LogValidator()
    for record in log:
        validator.ingest(record)
    return validator


def test_log_validator_matches_a_whole_log_replay():
    valid = _log(20)
    validator = _validate(valid)
    assert validator.accepted
    assert validator.ledger.entries == {n: _BASE + n for n in range(1, 21)}
    assert validator.ledger.current == 20
    assert validator.violations.total == 0
    assert validator.violations.counts == Counter()
    assert validator.records == 20
    assert validator.tip == _BASE + 20

    # same-author history: count 1 is accepted, count 2 is a same-author
    # violation, and every number after it is a gap jump past the missing 2
    validator = _validate(_log(20, same_author=True))
    assert not validator.accepted
    assert validator.ledger.entries == {1: _BASE + 1}
    assert validator.ledger.current == 1
    assert validator.violations.total == 19
    assert validator.violations.counts == Counter({SAME_AUTHOR: 1, GAP_JUMP: 18})
    assert validator.records == 20
    assert validator.tip == _BASE + 20

    # chatter: the non-count is the only violation, counting continues after it
    validator = _validate([rec(1, "1", 100), rec(2, "lol", 101), rec(3, "2", 101)])
    assert not validator.accepted
    assert validator.ledger.entries == {1: 1, 2: 3}
    assert validator.ledger.current == 2
    assert validator.violations.total == 1
    assert validator.violations.counts == Counter({NOT_A_COUNT: 1})
    assert validator.records == 3
    assert validator.tip == 3

    # nothing below it: a log starting at 57 cannot continue the sequence from 1
    validator = _validate([rec(5, "57", 100)])
    assert not validator.accepted
    assert validator.ledger.entries == {}
    assert validator.ledger.current == 0
    assert validator.violations.total == 1
    assert validator.violations.counts == Counter({GAP_JUMP: 1})
    assert validator.records == 1
    assert validator.tip == 5

    # empty channel
    validator = _validate([])
    assert validator.accepted
    assert validator.ledger.entries == {}
    assert validator.violations.total == 0
    assert validator.violations.counts == Counter()
    assert validator.records == 0
    assert validator.tip is None


def test_log_validator_keeps_a_bounded_sample_and_the_full_tally():
    # a channel full of chatter must not be materialized just to report on it
    validator = _validate([rec(_BASE + n, "lol", 100) for n in range(1, 51)])
    assert validator.violations.total == 50
    assert validator.violations.counts[NOT_A_COUNT] == 50
    assert len(validator.violations) == 8  # the report's jump-link sample
    assert not validator.accepted


def test_replay_skips_what_the_scan_already_classified():
    # the read saw count 1 itself: replaying its event must not re-count it
    ledger = Ledger()
    record = rec(10, "1", 100)
    ledger.ingest(record)
    detail, tip = replay_events(ledger, 10, [PendingEvent.message(record)])
    assert detail is None
    assert tip == 10
    assert ledger.current == 1


def test_replay_keeps_a_count_posted_after_the_scan_tip():
    ledger = Ledger()
    detail, tip = replay_events(ledger, None, [PendingEvent.message(rec(10, "1", 100))])
    assert detail is None
    assert tip == 10
    assert ledger.current == 1
    assert ledger.entries == {1: 10}


def test_replay_refuses_a_rule_break_posted_during_validation():
    ledger = Ledger()
    ledger.ingest(rec(10, "1", 100))
    detail, _tip = replay_events(ledger, 10, [PendingEvent.message(rec(11, "lol", 101))])
    assert detail is not None and "not a count" in detail


def test_replay_refuses_a_counted_message_deleted_or_edited():
    cases = (
        (PendingEvent.delete(10), "count 1's message was deleted"),
        (PendingEvent.edit(10), "the message counting 1 was edited"),
    )
    for event, expected in cases:
        ledger = Ledger()
        ledger.ingest(rec(10, "1", 100))
        detail, _tip = replay_events(ledger, 10, [event])
        assert detail is not None and expected in detail, (event, detail)


def test_replay_refuses_a_replayed_count_deleted_later_in_the_same_validation():
    # the count is posted, then deleted, both while the validation runs: the
    # derivation would keep a row whose message is gone, so the enable refuses
    ledger = Ledger()
    events = [PendingEvent.message(rec(10, "1", 100)), PendingEvent.delete(10)]
    detail, _tip = replay_events(ledger, None, events)
    assert detail is not None and "deleted" in detail, detail


def test_replay_ignores_events_for_messages_backing_no_count():
    ledger = Ledger()
    ledger.ingest(rec(10, "1", 100))
    detail, tip = replay_events(ledger, 10, [PendingEvent.delete(11), PendingEvent.edit(12)])
    assert detail is None
    assert tip == 10
    assert ledger.current == 1


def test_pending_event_kinds_are_distinct():
    assert {
        PendingEvent.message(rec(1, "1", 100)).kind,
        PendingEvent.delete(1).kind,
        PendingEvent.edit(1).kind,
    } == {
        MESSAGE,
        DELETE,
        EDIT,
    }


async def test_pending_enable_closes_against_late_events():
    pending = PendingEnable()
    assert await pending.record(PendingEvent.delete(1))
    events = await pending.close()
    assert [event.message_id for event in events] == [1]
    # a listener racing the close must be told to take the live path instead
    assert not await pending.record(PendingEvent.delete(2))
    assert await pending.close() == []  # nothing was queued after the close
