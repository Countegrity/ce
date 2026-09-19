"""Unit tests for the pure counting logic (countegrity/ledger.py)."""

from countegrity.ledger import (
    ACCEPTED,
    DUPLICATE,
    EXTRA_COMPONENTS,
    GAP_JUMP,
    IGNORED,
    NOT_A_COUNT,
    SAME_AUTHOR,
    WRONG_NUMBER,
    Ledger,
    detect_holes,
    lowest_bit,
    mask_bits,
    mask_of_entries,
    mask_range,
    parse_count,
    rebuild,
    run_is_dense,
)
from tests.helpers import rec

# parse_count: strict single-token positive integer


def test_parse_accepts_plain_numbers():
    assert parse_count("1") == 1
    assert parse_count("42") == 42
    assert parse_count("12345678901234567890") == 12345678901234567890


def test_parse_rejects_everything_else():
    rejected = [
        "",
        " ",
        "1 ",
        " 1",
        "\n1",
        "1\t",  # whitespace, any position
        "0",
        "00",
        "007",
        "01",  # zero and zero-padding
        "+1",
        "-1",
        "1.5",
        "1,000",
        "1_000",  # sign, separators
        "abc",
        "1a",
        "a1",
        "one",
        "true",  # not decimal
        "²",
        "¹",
        "١٢",
        "１２",
        "∞",  # non-ASCII digit lookalikes
        "1 2",
        "1\n2",
    ]
    for content in rejected:
        assert parse_count(content) is None, f"accepted {content!r}"


def test_parse_rejects_unicode_confusables():
    """Digit lookalikes must never count: only bare ASCII digits are accepted.

    Discord renders many of these indistinguishably from real digits, so a
    user pasting one cannot accidentally (or adversarially) slip a number
    past the parser.
    """
    confusables = [
        "\uff15",  # FULLWIDTH DIGIT FIVE
        "\uff11\uff10",  # FULLWIDTH 10
        "\u0665",  # ARABIC-INDIC DIGIT FIVE
        "\u0661\u0660",  # ARABIC-INDIC 10
        "\u096b",  # DEVANAGARI DIGIT FIVE
        "\u06f5",  # PERSIAN (EXTENDED ARABIC-INDIC) DIGIT FIVE
        "\u17e3",  # KHMER DIGIT THREE
        "\u1818",  # MONGOLIAN DIGIT EIGHT
        "\u2075",  # SUPERSCRIPT FIVE
        "\u2085",  # SUBSCRIPT FIVE
        "\u246a",  # CIRCLED NUMBER ELEVEN
        "\u00bd",  # VULGAR FRACTION ONE HALF
        "\u2164",  # ROMAN NUMERAL FIVE
        "\U0001d7d9",  # MATHEMATICAL DOUBLE-STRUCK ONE
        "5\u200b",  # ZERO WIDTH SPACE after an ascii digit
        "\u200b5",  # ZERO WIDTH SPACE before an ascii digit
        "5\u200f",  # RIGHT-TO-LEFT MARK after an ascii digit
        "\u202e5",  # RIGHT-TO-LEFT OVERRIDE before a digit
        "5\u00ad",  # SOFT HYPHEN after a digit
        "5\u0305",  # COMBINING OVERLINE over a digit
        "5\ufe0f\u20e3",  # KEYCAP SEQUENCE (the 5 emoji)
    ]
    for content in confusables:
        assert parse_count(content) is None, f"accepted {content!r}"


# basic acceptance and sequence rules


def test_first_count_accepted():
    ledger = Ledger()
    verdict = ledger.ingest(rec(1, "1", 100))
    assert verdict.kind == ACCEPTED
    assert ledger.current == 1
    assert ledger.next_expected == 2
    assert ledger.entries == {1: 1}


def test_sequence_advances_with_alternating_authors():
    ledger = Ledger()
    for message_id, content, author in [(1, "1", 100), (2, "2", 101), (3, "3", 100)]:
        assert ledger.ingest(rec(message_id, content, author)).kind == ACCEPTED
    assert ledger.current == 3
    assert ledger.last_author == 100
    assert ledger.entries == {1: 1, 2: 2, 3: 3}


def test_fresh_ledger_expects_one():
    ledger = Ledger()
    assert ledger.current == 0
    assert ledger.next_expected == 1


def test_first_count_must_be_one():
    ledger = Ledger()
    verdict = ledger.ingest(rec(1, "5", 100))
    assert verdict.kind == GAP_JUMP
    assert verdict.expected == 1
    assert ledger.current == 0  # nothing was accepted
    assert ledger.ingest(rec(2, "1", 100)).kind == ACCEPTED


# violation classification


def test_same_author_is_a_break():
    ledger = Ledger()
    assert ledger.ingest(rec(1, "1", 100)).kind == ACCEPTED
    verdict = ledger.ingest(rec(2, "2", 100))
    assert verdict.kind == SAME_AUTHOR
    assert ledger.current == 1  # unchanged


def test_wrong_number_and_duplicate_distinguished():
    ledger = Ledger()
    for message_id, content, author in [(1, "1", 100), (2, "2", 101), (3, "3", 100)]:
        assert ledger.ingest(rec(message_id, content, author)).kind == ACCEPTED
    # a number that was already counted
    assert ledger.ingest(rec(5, "2", 101)).kind == DUPLICATE
    # a number above the expected one is a gap jump
    verdict = ledger.ingest(rec(6, "40", 101))
    assert verdict.kind == GAP_JUMP
    assert verdict.expected == 4


def test_wrong_number_covers_unrecorded_numbers_below_current():
    # a sparse ledger (hypothetical): numbers below current that were never
    # recorded are wrong numbers, not duplicates
    ledger = Ledger(current=10, entries={5: 99})
    assert ledger.ingest(rec(1, "7", 100)).kind == WRONG_NUMBER
    assert ledger.ingest(rec(2, "5", 100)).kind == DUPLICATE


def test_gap_jump_marks_missing_count():
    ledger = Ledger()
    for message_id, content, author in [(1, "1", 100), (2, "3", 101)]:
        ledger.ingest(rec(message_id, content, author))
    # 2 was never present: 3 is a gap jump, current stays at 1
    assert ledger.current == 1
    assert ledger.next_expected == 2


def test_extra_components_only_when_number_is_right():
    ledger = Ledger()
    ledger.ingest(rec(1, "1", 100))
    verdict = ledger.ingest(rec(2, "2", 101, has_extra_components=True))
    assert verdict.kind == EXTRA_COMPONENTS
    assert ledger.current == 1
    # wrong number wins over components
    verdict = ledger.ingest(rec(3, "9", 101, has_extra_components=True))
    assert verdict.kind == GAP_JUMP


def test_bot_and_webhook_messages_ignored():
    ledger = Ledger()
    assert ledger.ingest(rec(1, "1", 100, is_bot=True)).kind == IGNORED
    assert ledger.ingest(rec(2, "2", 101, webhook_id=7)).kind == IGNORED
    assert ledger.current == 0  # untouched


def test_non_number_is_not_a_count():
    ledger = Ledger()
    ledger.ingest(rec(1, "1", 100))
    verdict = ledger.ingest(rec(2, "lol", 101))
    assert verdict.kind == NOT_A_COUNT
    assert ledger.current == 1


def test_same_author_allowed_up_to_the_limit():
    ledger = Ledger(allow_same_before=2)
    assert ledger.ingest(rec(1, "1", 100)).kind == ACCEPTED
    assert ledger.ingest(rec(2, "2", 100)).kind == ACCEPTED  # count 2 <= limit
    assert ledger.ingest(rec(3, "3", 100)).kind == SAME_AUTHOR  # count 3 > limit
    assert ledger.current == 2
    assert ledger.last_author == 100
    assert ledger.entries == {1: 1, 2: 2}


def test_same_author_limit_is_inclusive_at_the_boundary():
    ledger = Ledger(allow_same_before=3)
    for message_id in (1, 2):
        assert ledger.ingest(rec(message_id, str(message_id), 100)).kind == ACCEPTED
    assert ledger.ingest(rec(3, "3", 100)).kind == ACCEPTED  # exactly the limit


def test_permissive_mode_allows_all_same_author():
    ledger = Ledger(allow_same_before=None)
    for message_id in (1, 2, 3, 4):
        assert ledger.ingest(rec(message_id, str(message_id), 100)).kind == ACCEPTED
    assert ledger.current == 4


def test_default_author_lock_strict():
    # default (limit 0): the lock holds even when the same number would fit
    ledger = Ledger()
    assert ledger.ingest(rec(1, "1", 100)).kind == ACCEPTED
    assert ledger.ingest(rec(2, "2", 100)).kind == SAME_AUTHOR
    assert ledger.current == 1


def test_verdict_is_violation_flag():
    ledger = Ledger()
    assert ledger.ingest(rec(1, "1", 100)).is_violation is False
    assert ledger.ingest(rec(2, "lol", 101)).is_violation is True
    assert ledger.ingest(rec(3, "2", 100)).is_violation is True
    assert ledger.ingest(rec(4, "2", 101, webhook_id=7)).is_violation is False


# the sequence must start at 1


def test_first_number_off_sequence_is_a_violation():
    # a log that resumes at 57 has no counts below it: every number is a gap
    # jump, nothing is accepted, and the ledger stays empty
    ledger = Ledger()
    records = [rec(1, "57", 100), rec(2, "58", 101), rec(3, "59", 100)]
    kinds = [ledger.ingest(r).kind for r in records]
    assert kinds == [GAP_JUMP, GAP_JUMP, GAP_JUMP]
    assert ledger.entries == {}
    assert ledger.current == 0


def test_first_count_missing_then_restored():
    # count 1's message is gone; "2" cannot start a sequence from 1
    ledger = Ledger()
    assert ledger.ingest(rec(1, "2", 100)).kind == GAP_JUMP
    # once 1 is re-established the sequence continues normally
    assert ledger.ingest(rec(2, "1", 100)).kind == ACCEPTED
    assert ledger.ingest(rec(3, "2", 101)).kind == ACCEPTED


# rebuild (whole-log evaluation) and idempotency


def _healthy_records(n, start_author=100):
    records = []
    for i in range(1, n + 1):
        records.append(rec(i, str(i), start_author + (i % 2)))
    return records


def test_rebuild_derives_state_from_scratch():
    records = _healthy_records(50)
    result = rebuild(records)
    assert result.ledger.current == 50
    assert len(result.accepted) == 50
    assert result.violations == []
    assert result.ledger.entries[42] == 42


def test_rebuild_is_idempotent():
    records = _healthy_records(20)
    first = rebuild(records)
    second = rebuild(records)
    assert first.ledger.current == second.ledger.current
    assert first.ledger.entries == second.ledger.entries
    assert first.ledger.last_author == second.ledger.last_author


def test_rebuild_skips_bots_and_webhooks():
    records = _healthy_records(5) + [rec(6, "6", 999, webhook_id=1), rec(7, "7", 998, is_bot=True)]
    result = rebuild(records)
    assert result.ledger.current == 5
    assert len(result.accepted) == 5


def test_detect_holes_finds_deleted_mid_log_count():
    persisted = {i: i for i in range(1, 51)}  # 1-50 recorded as accepted
    derived = {i: i for i in range(1, 42)}  # 42 was deleted from the log
    assert detect_holes(persisted, derived) == [42, 43, 44, 45, 46, 47, 48, 49, 50]


def test_detect_holes_finds_deleted_tip():
    # deleting the newest count is a breach, not a no-op: the log can no
    # longer prove it, so it differs from the checkpoint exactly at the tip
    persisted = {i: i for i in range(1, 6)}  # 1-5 recorded as accepted
    derived = {i: i for i in range(1, 5)}  # 5 was deleted from the log
    assert detect_holes(persisted, derived) == [5]


def test_detect_holes_empty_when_consistent():
    persisted = {i: i for i in range(1, 4)}
    assert detect_holes(persisted, dict(persisted)) == []


def test_rebuild_from_one_only():
    # rebuild always starts the sequence at 1: a log that begins higher
    # derives no entries and flags every message as a violation
    records = [rec(1, "57", 100), rec(2, "58", 101)]
    result = rebuild(records)
    assert result.ledger.entries == {}
    assert [v.kind for _r, v in result.violations] == [GAP_JUMP, GAP_JUMP]
    assert result.accepted == []


def test_rebuild_respects_allow_same_before():
    # one-person history with a limit at 3: repeats up to 3 re-derive as
    # accepted, the repeat landing on 4 is a violation; strict (limit 0)
    # flags the first repeat and then the sequence stalls (later numbers
    # are gap jumps past the missing increment), and limit None accepts
    # the whole log
    records = [rec(i, str(i), 100) for i in range(1, 5)]
    strict = rebuild(records)
    assert [v.kind for _r, v in strict.violations] == [SAME_AUTHOR, GAP_JUMP, GAP_JUMP]
    assert strict.ledger.current == 1
    assert strict.ledger.entries == {1: 1}
    limited = rebuild(records, allow_same_before=3)
    assert [v.kind for _r, v in limited.violations] == [SAME_AUTHOR]
    assert limited.ledger.current == 3
    assert limited.ledger.entries == {1: 1, 2: 2, 3: 3}
    permissive = rebuild(records, allow_same_before=None)
    assert permissive.violations == []
    assert permissive.ledger.current == 4
    assert permissive.ledger.entries == {1: 1, 2: 2, 3: 3, 4: 4}


# bitset helpers: the number set rides a big-int mask (dense by construction)


def test_mask_of_entries_sets_a_bit_per_number():
    assert mask_of_entries({}) == 0
    assert mask_of_entries({1: 10, 2: 20, 3: 30}) == 0b1110
    assert mask_of_entries({5: 99}) == 1 << 5


def test_mask_range_covers_inclusive_bounds():
    assert mask_range(1, 1) == 0b10
    assert mask_range(3, 5) == 0b111000
    assert mask_range(5, 3) == 0  # empty range
    assert mask_range(1, 0) == 0


def test_mask_bits_ascending_and_empty():
    assert mask_bits(0) == []
    assert mask_bits(0b10110) == [1, 2, 4]  # 0b10110: bits 1, 2, 4
    assert mask_bits((1 << 1000) | 1) == [0, 1000]


def test_lowest_bit_is_oldest_breach():
    assert lowest_bit(0) is None
    assert lowest_bit(0b10110) == 1
    assert lowest_bit(1 << 42) == 42


def test_ledger_mask_tracks_accepted_counts():
    ledger = Ledger()
    assert ledger.mask == 0
    ledger.ingest(rec(1, "1", 100))
    assert ledger.mask == 0b10
    ledger.ingest(rec(2, "2", 101))
    assert ledger.mask == 0b110
    assert ledger.entries == {1: 1, 2: 2}
    # a pre-seeded ledger builds its mask from the entries
    assert Ledger(current=5, entries={1: 1, 3: 3}).mask == 0b1010


def test_detect_holes_runs_on_masks():
    persisted = {n: n for n in range(1, 51)}
    derived = {n: n for n in range(1, 42)}
    assert detect_holes(persisted, derived) == list(range(42, 51))
    assert detect_holes(persisted, dict(persisted)) == []


def test_run_is_dense_needs_every_number_in_the_run():
    mask = mask_range(1, 5)
    assert run_is_dense(mask, 1, 5)
    assert run_is_dense(mask, 2, 5)  # a sub-run of a dense run is dense
    assert not run_is_dense(mask, 1, 6)  # 6 is not set
    holed = mask_range(1, 4) | (1 << 6)
    assert not run_is_dense(holed, 1, 5)  # 5 is missing


def test_run_is_dense_rejects_rows_above_the_run():
    # *end* is the tip the run is asked to end at: a row above it means the
    # mask has moved on (the store cache grew), so the run no longer
    # describes the mask the caller is about to adopt
    mask = mask_range(1, 9)
    assert run_is_dense(mask, 1, 9)
    assert not run_is_dense(mask, 1, 5)


def test_run_is_dense_empty_run_is_dense():
    # a checkpoint at the tip has no run to prove either way
    assert run_is_dense(0, 1, 0)
    assert run_is_dense(0, 5, 4)
