"""Countegrity's user-facing copy: count rendering, notices and command replies.

Every function here is a deterministic function of its arguments -- channel
objects are taken only for their mention, ids and guild id -- so the wording of
each notice, rejection and refusal is unit-testable without a cog, a gateway or
a Config. The module depends downward (:mod:`countegrity.ledger`,
:mod:`countegrity.enable`) and is imported by
:mod:`countegrity.countegrity`, never the other way around.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Optional

import discord
from redbot.core.utils.chat_formatting import humanize_number, inline

from .enable import violation_reason
from .ledger import (
    DUPLICATE,
    EXTRA_COMPONENTS,
    GAP_JUMP,
    NOT_A_COUNT,
    SAME_AUTHOR,
    WEBHOOK,
    WRONG_NUMBER,
    Record,
    Verdict,
    parse_count,
)

__all__ = [
    "allow_intro_started_text",
    "allow_intro_status_text",
    "break_notice_text",
    "broken_log_reason",
    "catch_up_notice_text",
    "changed_while_validating_text",
    "delete_notice_text",
    "disconnected_while_validating_text",
    "edit_notice_text",
    "edited_tip_notice_text",
    "enable_refusal_text",
    "format_count",
    "format_number",
    "same_author_status_text",
    "unreadable_reason",
    "validating_progress_text",
    "validating_text",
]

# Refusal report: human labels per violation kind, singular and plural.
_VIOLATION_GROUPS = {
    NOT_A_COUNT: ("non-count message", "non-count messages"),
    GAP_JUMP: ("off-sequence number", "off-sequence numbers"),
    DUPLICATE: ("duplicate count", "duplicate counts"),
    WRONG_NUMBER: ("wrong number", "wrong numbers"),
    SAME_AUTHOR: ("same-author count", "same-author counts"),
    EXTRA_COMPONENTS: ("count with extra content", "counts with extra content"),
    WEBHOOK: ("webhook message", "webhook messages"),
}

# Live rejection notice per verdict kind; the number-mismatch kinds
# (GAP_JUMP, DUPLICATE, WRONG_NUMBER) build their own sentence instead.
_BREAK_REASON = {
    NOT_A_COUNT: "that message was not a count, so I deleted it",
    SAME_AUTHOR: "counts must alternate between people; you counted last time. Message deleted",
    EXTRA_COMPONENTS: "a count message can contain only the number. Message deleted",
    WEBHOOK: "webhooks cannot count. Message deleted",
}


# --------------------------------------------------------------------------- #
# number rendering
# --------------------------------------------------------------------------- #


def format_number(value: Optional[int]) -> str:
    """Render *value* for display; huge values fall back to scientific form.

    ``humanize_number`` quantizes with babel's default precision and raises
    ``decimal.InvalidOperation`` for integers past roughly 10**25, while a
    single Discord message can carry integers up to 2000 digits long, so any
    notice or reply that renders a count is a potential crash site. Values
    that fail to render use a bounded scientific form instead, which also
    keeps every notice within Discord's 2000-character limit.
    """
    if value is None:
        return "?"
    try:
        return humanize_number(value)
    except Exception:  # display-only: the rendering must never crash the handler
        try:
            return _scientific(value)
        except Exception:
            return str(value)


# More digits than this cannot be typed back and would risk Discord's limit.
_COUNT_TOKEN_MAX_DIGITS = 30


def format_count(value: Optional[int]) -> str:
    """Render a count token as bare digits so a user can type it back.

    ``parse_count`` rejects grouping separators, so counts must never be
    humanized. Absurdly long integers (a single Discord message can carry
    2000 digits) still fall back to scientific form to stay bounded.
    """
    if value is None:
        return "?"
    if len(str(abs(value))) > _COUNT_TOKEN_MAX_DIGITS:
        return _scientific(value)
    return str(value)


def _scientific(value: int) -> str:
    """A bounded scientific rendering of *value* (7 significant digits).

    Decimal's own ``__format__`` also respects the 28-digit context, so even
    formatting through it fails for a 2000-digit integer: build the digits
    by hand instead, where ``str`` stays exact and the result stays short.
    """
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    rounded = round(magnitude, -(len(str(magnitude)) - 7))
    digits = str(rounded)
    fraction = digits[1:7].ljust(6, "0")
    return f"{sign}{digits[0]}.{fraction}e{len(digits) - 1:+d}"


def _jump_link(channel: discord.TextChannel, message_id: int) -> str:
    """A Discord jump link to *message_id* in *channel*."""
    return f"https://discord.com/channels/{channel.guild.id}/{channel.id}/{message_id}"


# --------------------------------------------------------------------------- #
# transient notices (live enforcement and catch-ups)
# --------------------------------------------------------------------------- #


def break_notice_text(verdict: Verdict, offender_id: int) -> str:
    """The rejection notice for *verdict*, naming the message's author."""
    who = f"<@{offender_id}>, "
    expected = format_count(verdict.expected)
    reason = _BREAK_REASON.get(verdict.kind)
    if reason is not None:
        return f"{who}{reason}. Next count: {expected}."
    number = format_count(verdict.number)
    return f"{who}expected {expected}, got {number}. Message deleted. Next count: {expected}."


def edited_tip_notice_text(number: int, offender_id: int) -> str:
    """The transient notice for an auto-enforced edited tip, naming the editor.

    The tip's message no longer reads as its count, so automatic
    enforcement deleted it and rolled the count back; the same shape as
    every other automatic-enforcement notice: who, what happened, next.
    """
    who = f"<@{offender_id}>, "
    number_text = format_count(number)
    return (
        f"{who}the message that counts {number_text} no longer reads as {number_text}, "
        f"so I deleted it. Next count: {number_text}."
    )


def catch_up_notice_text(
    violations: list[tuple[Record, Verdict]],
    offenders: Sequence[int],
    expected: int,
) -> str:
    """The notice text for violations cleaned by a catch-up.

    A single violation reads like its live break notice; several are
    summarized, naming distinct offenders (capped).
    """
    if len(violations) == 1:
        return break_notice_text(violations[0][1], offender_id=offenders[0])
    mention_cap = 8
    mentions = ", ".join(f"<@{oid}>" for oid in offenders[:mention_cap])
    if len(offenders) > mention_cap:
        mentions += f", and {format_number(len(offenders) - mention_cap)} more users"
    return (
        f"Deleted {format_number(len(violations))} messages that broke the count "
        f"sequence: {mentions}. Next count: {format_count(expected)}."
    )


# --------------------------------------------------------------------------- #
# repair notices (the frozen channel's notice and its confirm button)
# --------------------------------------------------------------------------- #


def delete_notice_text(channel: discord.TextChannel, missing_number: int, known_good: int) -> str:
    return (
        f"{channel.mention}: the message for count {format_count(missing_number)} is gone, "
        f"so the sequence cannot continue safely. An admin can repair this: everything after "
        f"the last intact count ({format_count(known_good)}) will be deleted and counting "
        f"resumes at {format_count(missing_number)}. Use the button below to confirm."
    )


def edit_notice_text(
    channel: discord.TextChannel,
    missing_number: int,
    known_good: int,
    offender_id: Optional[int] = None,
    offender_message_id: Optional[int] = None,
) -> str:
    """The repair notice for an edited count, naming the author.

    The message reference is a masked jump link when a message id exists.
    """
    who = f"<@{offender_id}>, " if offender_id is not None else ""
    message_ref = f"the message that counts {format_count(missing_number)}"
    if offender_message_id is not None:
        message_ref = f"[{message_ref}]({_jump_link(channel, offender_message_id)})"
    return (
        f"{channel.mention}: {who}{message_ref} no longer reads as "
        f"{format_count(missing_number)}, so the sequence cannot continue safely. "
        f"Edit that message back to {inline(format_count(missing_number))} with nothing else "
        f"attached and the channel resumes; this repair notice is removed automatically "
        f"once the count is valid again. Otherwise an admin can confirm the repair: "
        f"everything after the last intact count ({format_count(known_good)}) is "
        f"deleted and counting resumes at {format_count(missing_number)}. Use the "
        f"button below to confirm."
    )


# --------------------------------------------------------------------------- #
# command replies
# --------------------------------------------------------------------------- #


def validating_text(channel: discord.TextChannel) -> str:
    """The wait notice posted while the whole log is validated."""
    return (
        f"Validating the log of {channel.mention} before enabling counting. "
        "This can take a while on a long channel; I will edit this message as I go."
    )


def validating_progress_text(channel: discord.TextChannel, messages: int) -> str:
    """The reply while the validation is still reading."""
    return (
        f"Validating the log of {channel.mention}: "
        f"{format_number(messages)} messages read so far..."
    )


def changed_while_validating_text(channel: discord.TextChannel, detail: str) -> str:
    """The refusal for a log that changed under a running validation."""
    return (
        f"Counting is not enabled in {channel.mention}: the channel changed while its "
        f"log was being validated ({detail}). Nothing was changed; run this command "
        "again."
    )


def disconnected_while_validating_text(channel: discord.TextChannel) -> str:
    """The refusal for a validation that ran through a gateway gap."""
    return (
        f"Counting is not enabled in {channel.mention}: the bot lost its connection to "
        "Discord while the log was being validated, so messages changed in that window "
        "may have gone unobserved. Nothing was changed; run this command again."
    )


def unreadable_reason(channel: discord.TextChannel) -> str:
    """The refusal for a validation whose read cannot be trusted."""
    return (
        f"Counting is not enabled in {channel.mention}: the channel log "
        "could not be fully read, so it cannot be validated. Nothing was "
        "changed; run this command again."
    )


def broken_log_reason(channel: discord.TextChannel) -> str:
    """The refusal for a log that is not a clean count sequence from 1."""
    return (
        f"Counting is not enabled in {channel.mention}: the channel log is not a "
        "clean count sequence from 1 (non-counting messages, or the first counts "
        "are missing). Nothing was deleted. Clear the non-counting messages, or "
        "enable counting in an empty channel, then run this command again. If a "
        "previous setchannel attempt left its command message in the channel, "
        "delete that message too."
    )


def enable_refusal_text(
    channel: discord.TextChannel,
    reason: str,
    violations: Sequence[tuple[Record, Verdict]],
) -> str:
    """The refusal reply: reason plus a breakdown by rule with jump links.

    Message text is never echoed; only a plain-integer content shows its
    number. *violations* may be a bounded sample with the full tally
    (:class:`countegrity.enable.ViolationSample`), which is what the
    whole-log validation hands over.
    """
    if not violations:
        return reason
    counts = getattr(violations, "counts", None)
    if counts is None:
        counts = Counter(verdict.kind for _record, verdict in violations)
    total = getattr(violations, "total", len(violations))
    parts = []
    for kind, (singular, plural) in _VIOLATION_GROUPS.items():
        number = counts.get(kind, 0)
        if number:
            parts.append(f"{number} {singular if number == 1 else plural}")
    noun = "message" if total == 1 else "messages"
    lines = [reason, f"Found {total} rule-breaking {noun}: {', '.join(parts)}."]
    for record, verdict in violations:
        line = f"- <{_jump_link(channel, record.message_id)}>"
        count = parse_count(record.content or "")
        if count is not None:
            line += f" {inline(format_count(count))}"
        line += f": {violation_reason(verdict)}"
        lines.append(line)
    if total > len(violations):
        lines.append(
            f"... and {total - len(violations)} more rule-breaking messages in the channel log."
        )
    return "\n".join(lines)


def allow_intro_status_text(enabled: bool) -> str:
    """Describe the intro-message allowance for its current setting."""
    if enabled:
        return (
            "Intro messages are allowed before count 1: non-count messages posted "
            "before the first count are ignored. Count 1 must still be the first "
            "count, and every message after it is enforced as usual."
        )
    return (
        "Intro messages are not allowed: non-count messages posted before count 1 "
        "are treated as violations."
    )


def allow_intro_started_text(channel: discord.TextChannel, current: int) -> str:
    """The refusal to change intro messages once counting has started."""
    return (
        f"{channel.mention} has already started counting at "
        f"{format_count(current)}; intro messages can only be allowed before count 1."
    )


def same_author_status_text(limit: int) -> str:
    """Describe the author-lock setting for a given limit."""
    if limit:
        return (
            f"Same-author counting is allowed up to count "
            f"{format_count(limit)}; the author lock starts at "
            f"{format_count(limit + 1)}."
        )
    return "Same-author counting is blocked: counts must alternate between people."
