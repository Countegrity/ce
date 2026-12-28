"""Regression tests: count tokens render as bare digits the parser accepts.

Copying a printed count back must work. ``parse_count`` rejects thousands
separators, so every user-facing count token must be bare digits (bounded
only for absurdly long integers), while general quantities stay humanized.
"""

import re
from unittest.mock import MagicMock

import pytest

from countegrity.ledger import GAP_JUMP, NOT_A_COUNT, parse_count
from countegrity.texts import (
    break_notice_text,
    catch_up_notice_text,
    delete_notice_text,
    edit_notice_text,
    edited_tip_notice_text,
    enable_refusal_text,
    same_author_status_text,
    validating_progress_text,
)
from tests.helpers import (
    clean_log,
    cog_with,
    ctx_for,
    enable_channel,
    fetch_map,
    fetch_none,
    final_reply,
    interaction_for,
    make_channel,
    make_delete_notice,
    make_message,
    real_history_channel,
    rec,
    seed,
    seed_upto,
    standup_notice,
)


@pytest.mark.parametrize("n", [2048, 1_234_567])
def test_count_tokens_are_bare_digits(n):
    channel, _guild = make_channel()
    grouped = f"{n:,}"
    assert grouped != str(n)
    texts = [
        break_notice_text(MagicMock(kind=GAP_JUMP, number=n + 1, expected=n), offender_id=101),
        break_notice_text(MagicMock(kind=NOT_A_COUNT, expected=n), offender_id=101),
        catch_up_notice_text(
            [
                (rec(1, "x", 101), MagicMock(kind=NOT_A_COUNT, number=None, expected=n)),
                (rec(2, "y", 102), MagicMock(kind=NOT_A_COUNT, number=None, expected=n)),
            ],
            [101, 102],
            expected=n,
        ),
        delete_notice_text(channel, missing_number=n, known_good=n - 1),
        edit_notice_text(channel, n, n - 1, offender_id=101, offender_message_id=7),
        edited_tip_notice_text(n, offender_id=102),
        same_author_status_text(n),
    ]
    for text in texts:
        assert grouped not in text
    assert f"expected {n}, got {n + 1}" in texts[0]
    assert f"Next count: {n}" in texts[0]
    assert f"Next count: {n}" in texts[1]
    assert f"Next count: {n}" in texts[2]
    assert f"count {n}" in texts[3] and f"({n - 1})" in texts[3]
    assert f"resumes at {n}" in texts[3]
    assert f"counts {n}" in texts[4] and f"reads as {n}" in texts[4]
    assert f"`{n}`" in texts[4] and f"({n - 1})" in texts[4]
    assert f"counts {n} no longer reads as {n}" in texts[5]
    assert f"up to count {n}" in texts[6] and f"starts at {n + 1}" in texts[6]


@pytest.mark.parametrize("n", [2048, 1_234_567])
def test_refusal_count_token_is_bare_and_parseable(n):
    channel, _guild = make_channel()
    record = rec(1, str(n), 101)
    violations = [(record, MagicMock(kind=GAP_JUMP, number=n, expected=1))]
    text = enable_refusal_text(channel, "reason text", violations)
    assert f"`{n}`" in text
    assert f"{n:,}" not in text


async def test_next_count_token_in_deleted_message_notice_parses(cc):
    cog, channel = cc
    standup_notice(channel)
    await seed_upto(cog, channel, 2048)
    bad = make_message(channel, "definitely not a count", 101, 2049)
    await cog._handle_message(bad)
    bad.delete.assert_awaited_once()
    text = channel.send.await_args.args[0]
    match = re.search(r"Next count: ([^.\s]+)", text)
    assert match is not None
    assert match.group(1) == "2049"
    assert parse_count(match.group(1)) == 2049
    assert "2,049" not in text


async def test_status_replies_bare_count_tokens_and_humanized_quantities(cc):
    cog, channel = cc
    standup_notice(channel)
    await seed_upto(cog, channel, 2048)
    ctx = await ctx_for(channel)
    await cog.count_status.callback(cog, ctx)
    text = channel.send.await_args.args[0]
    assert "Current count: 2048" in text
    assert "Next expected: 2049" in text
    assert "Counts recorded: 2,048" in text
    assert "Current count: 2,048" not in text


async def test_enable_reply_next_count_is_bare(config_fr):
    channel, _guild = make_channel()
    log = clean_log(2048, base=1_000_000)
    real_history_channel(channel, log)
    fetch_none(channel)
    ctx = await ctx_for(channel)
    async with cog_with(config_fr) as cog:
        await cog.count_setchannel.callback(cog, ctx)
        text = final_reply(ctx)
    assert "Next count: 2049" in text
    assert "2,049" not in text


async def test_heal_notice_reply_count_tokens_are_bare(cc):
    cog, channel = cc
    standup_notice(channel)
    await seed(
        cog,
        channel,
        current=2048,
        notice=make_delete_notice(
            900, 2048, known_good_message_id=2047, known_good_author=100
        ),
    )
    state = await cog._get_state(channel)
    await cog._heal_notice(channel, state)
    text = channel.send.await_args.args[0]
    assert "Count 2048 is valid again" in text
    assert "Next count: 2049" in text
    assert "2,048" not in text and "2,049" not in text


async def test_truncation_reply_count_tokens_are_bare(config_fr):
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        await seed_upto(cog, channel, 2048)
        state = await cog._get_state(channel)
        state["current"] = 2049
        state["notice"] = make_delete_notice(
            900, 2049, known_good=2048, known_good_message_id=2048, known_good_author=100
        )
        await cog._save_state(channel, state)
        real_history_channel(channel, [])
        fetch_map(channel, {2048: make_message(channel, "2048", 100, 2048)})
        interaction = interaction_for(channel)
        await cog._confirm_wipe(interaction)
        text = interaction.followup.send.await_args.args[0]
    assert "Channel truncated at 2048" in text
    assert "resumes at 2049" in text
    assert "2,048" not in text and "2,049" not in text


@pytest.mark.parametrize("n", [2048, 1_234_567])
def test_quantity_renderings_still_humanize(n):
    channel, _guild = make_channel()
    assert f"{n:,} messages read so far" in validating_progress_text(channel, n)
    violations = [(rec(i, "x", 101 + i), MagicMock(kind=NOT_A_COUNT, expected=n)) for i in range(2)]
    text = catch_up_notice_text(violations, [101, 102], expected=n)
    assert "Deleted 2 messages" in text
