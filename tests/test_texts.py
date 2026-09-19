"""Copy tests: count rendering, transient notices and command replies.

``countegrity.texts`` is pure string building, so these need no cog and no
Config -- only the Discord objects the copy mentions, for their ids and
mention.
"""

from unittest.mock import MagicMock

from countegrity.ledger import (
    DUPLICATE,
    EXTRA_COMPONENTS,
    GAP_JUMP,
    NOT_A_COUNT,
    SAME_AUTHOR,
)
from countegrity.texts import (
    break_notice_text,
    delete_notice_text,
    edit_notice_text,
    edited_tip_notice_text,
    enable_refusal_text,
    format_number,
    same_author_status_text,
)
from tests.helpers import make_channel, rec


def test_break_notice_texts_mention_the_offender_and_have_no_em_dash():
    texts = [
        break_notice_text(MagicMock(kind=NOT_A_COUNT, expected=2), offender_id=101),
        break_notice_text(MagicMock(kind=SAME_AUTHOR, expected=2), offender_id=101),
        break_notice_text(MagicMock(kind=GAP_JUMP, number=9, expected=2), offender_id=101),
        break_notice_text(MagicMock(kind=DUPLICATE, number=9, expected=2), offender_id=101),
        break_notice_text(MagicMock(kind=EXTRA_COMPONENTS, number=2, expected=2), offender_id=101),
    ]
    assert all("—" not in text for text in texts)
    assert all("<@101>" in text for text in texts)  # the offender is named
    assert all("Next count: 2" in text for text in texts)


def test_edit_notice_text_jump_links_the_violating_message():
    # the message reference in an edit repair notice is a masked jump link to
    # the offending message, so the author clicks straight back to it
    channel, _guild = make_channel()  # channel id 1, guild id 10
    text = edit_notice_text(channel, 3, 2, offender_id=101, offender_message_id=7)
    assert "[the message that counts 3](https://discord.com/channels/10/1/7)" in text
    assert "<@101>" in text
    assert "edit that message back to `3`" in text.lower()


def test_edit_notice_text_without_message_id_has_no_link():
    # defensive: a stored notice without a message id still produces readable
    # copy (plain phrase, no broken markdown)
    channel, _guild = make_channel()
    text = edit_notice_text(channel, 3, 2, offender_id=101)
    assert "https://discord.com" not in text
    assert "[the message that counts 3]" not in text
    assert "the message that counts 3" in text


def test_edited_tip_notice_text_names_the_editor():
    # auto-enforced edited-tip deletion: the transient notice follows the
    # break-notice shape (who, what happened, next count)
    text = edited_tip_notice_text(5, offender_id=102)
    assert "<@102>" in text
    assert "the message that counts 5 no longer reads as 5" in text
    assert "deleted" in text
    assert "Next count: 5" in text


def test_enable_refusal_text_points_at_offenders():
    records = [
        rec(1, "lol", 100),
        rec(2, "57", 101),
    ]
    channel, _guild = make_channel()  # channel id 1, guild id 10
    violations = [
        (records[0], MagicMock(kind=NOT_A_COUNT, number=None, expected=1)),
        (records[1], MagicMock(kind=GAP_JUMP, number=57, expected=1)),
    ]
    text = enable_refusal_text(channel, "reason text", violations)
    # breakdown by rule
    assert "1 non-count message" in text
    assert "1 off-sequence number" in text
    # exact locations, as Discord jump links
    assert "https://discord.com/channels/10/1/1" in text
    assert "https://discord.com/channels/10/1/2" in text
    assert "not a count" in text
    assert "skips the sequence" in text
    # message text is never echoed: arbitrary content stays out of the reply,
    # only a plain-integer content shows its number
    assert "lol" not in text
    assert "`57`" in text


def test_enable_refusal_text_returns_reason_when_no_violations():
    channel, _guild = make_channel()
    assert enable_refusal_text(channel, "reason text", []) == "reason text"


# adversarial inputs: numbers beyond babel's formatting precision


def test_format_number_groups_modest_values():
    assert format_number(None) == "?"
    assert format_number(0) == "0"
    assert format_number(2) == "2"
    assert format_number(1234567) == "1,234,567"


def test_format_number_huge_values_fall_back_to_scientific():
    # past ~10**25 babel's quantize raises InvalidOperation; the fallback stays
    # short, so a notice can never render a 2000-digit count or blow the
    # Discord message-length limit
    assert format_number(10**26) == "1.000000e+26"
    assert format_number(int("9" * 2000)) == "1.000000e+2000"
    assert len(format_number(int("9" * 2000))) < 25


def test_break_notice_text_huge_number_stays_bounded():
    text = break_notice_text(
        MagicMock(kind=GAP_JUMP, number=int("9" * 2000), expected=2), offender_id=101
    )
    assert len(text) <= 2000
    assert "e+2000" in text


def test_repair_notice_texts_huge_counts_stay_bounded():
    channel, _guild = make_channel()
    text = delete_notice_text(channel, missing_number=10**30, known_good=10**30 - 1)
    assert len(text) <= 2000
    assert "1.000000e+30" in text


def test_enable_refusal_text_huge_count_stays_bounded():
    # a refusal must not echo a 2000-digit token either: it would push the
    # reply past Discord's length limit
    records = [rec(1, "9" * 2000, 101)]
    channel, _guild = make_channel()
    violations = [(records[0], MagicMock(kind=GAP_JUMP, number=int("9" * 2000), expected=1))]
    text = enable_refusal_text(channel, "reason text", violations)
    assert len(text) <= 2000
    assert "e+2000" in text


def test_same_author_status_text_huge_limit_stays_bounded():
    text = same_author_status_text(10**30)
    assert "1.000000e+30" in text
