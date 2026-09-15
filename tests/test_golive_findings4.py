"""Go-live findings, round four: an intact channel at production size.

The channel this round describes is the one about to go live: it has counted
correctly from 1 to ~1671, integrity intact. Every finding here is therefore
about *coverage* -- what the cog silently stops doing on a healthy channel --
not about tamper handling, which rounds one to three cover.

The audit re-derives one section per read. A section covers a fixed number of
*counts* (`audit_section_size`, 3000 in production) while its read is bounded
by a fixed number of *records* (`audit_read_pages * 100`, also 3000), and the
bounds coincide only when the log holds one record per count. Whenever a
section's read meets more records than the budget, `_read_history` reports it
as truncated, and `_audit_section` treats a truncated read as "proves nothing,
retry later": it does not verify the section, does not advance the walk and
does not record `last_full_scan`.

For a *deep* section that is the right call, and the read is scoped so it can
still fit (it stops at the span's own recorded top count, or at the first
recorded count above it -- `stop_after`/`stop_above`, with `span_top` lifting
the budget for the span's own records). The *top* section is read without
those stops: it runs from the anchor to the newest message, because it also
has to fold traffic the tail drain has not folded and to reach the message the
checkpoint records as newest. So a log holding more records than the budget
before its own tip parks the sweep on the top section forever: the same 3000
records are re-read on every pass (at ~5 requests per 5 s per channel), every
other section stops being re-audited once its freshness window expires, and
the whole-log re-derivation the cog is sold on never completes -- notably it
never surfaces a count deleted while the bot was down, the case the audit
exists for.

Round three fixed this overflow for deep sections (whose read stops at the
span's recorded top count, `span_top`); the top section's read has no such
stop (`stop_after`/`stop_above` are `None` at the tip), so `span_top` cannot
help it: the records it needs past the recorded tip are, by definition, newer
than `span_top` and so stay subject to the cap.

The two tests below scale the tuning down while keeping the production shape
(`audit_read_pages * 100 == audit_section_size`) rather than materializing a
multi-thousand-message log; the numbers in each docstring are the production
ones they stand in for.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

from countegrity.countegrity import Countegrity, Tuning
from tests.test_countegrity import (
    _ctx_for,
    _real_history_channel,
    make_bot,
    make_channel,
    make_message,
    rec,
    standup_notice,
)

_MID = 10_000  # message id base for the round's logs

# production shape at 1/10 scale: a 300-count section read with a 300-record cap
_SMALL = dict(audit_section_size=300, audit_read_pages=3)


@asynccontextmanager
async def store_cog(config, tmp_path, *, tuning=None):
    cog = Countegrity(make_bot(), config=config, store_dir=tmp_path, tuning=tuning)
    try:
        yield cog
    finally:
        await cog.cog_unload()


def _log(counts, *, confirmations=False):
    """Counts 1..*counts*, at even message ids.

    ``confirmations=True`` adds one message after every count: a previous
    counting bot acknowledging it (the legacy-bot shape, which also leaves the
    log's newest message a non-count).
    """
    log = []
    for n in range(1, counts + 1):
        log.append(rec(_MID + 2 * n, str(n), 100 + (n % 2)))
        if confirmations:
            log.append(rec(_MID + 2 * n + 1, f"{n} counted!", 999, is_bot=True))
    log.sort(key=lambda r: r.message_id)
    return log


def _fetch_from(channel, log):
    by_id = {
        r.message_id: make_message(
            channel, r.content, r.author_id, r.message_id, bot=r.is_bot, webhook=r.webhook_id
        )
        for r in log
    }
    channel.fetch_message = AsyncMock(side_effect=lambda mid: by_id.get(mid))


async def _enable(cog, channel, log):
    await cog.count_setchannel.callback(cog, await _ctx_for(channel))
    state = await cog._get_state(channel)
    counted = max(
        (int(r.content) for r in log if r.content.isdigit() and not r.is_bot), default=0
    )
    assert state["current"] == counted, f"the enable did not read the log clean: {state['current']}"
    return state


# --------------------------------------------------------------------------- #
# 1. a log past the record cap parks the sweep forever
# --------------------------------------------------------------------------- #


async def test_sweep_finishes_a_rotation_on_a_log_past_the_record_cap(config_fr, tmp_path):
    """A channel whose log holds more records than one read budget: 1671 counts
    with a legacy bot acknowledging each one (3342 records against a 3000-record
    cap), standing in for any channel that has simply passed 3000 counts.

    The top section's read runs from the channel start to the newest message
    and cannot stop at the span (there is no recorded count above the tip to
    stop at), so it truncates on every pass. ``_audit_section`` returns
    "retry later" without re-deriving, advancing the walk or stamping the
    section, so each pass re-reads the same 3000 records and the rotation --
    and with it the whole-log re-derivation -- never completes. It is not a
    transient state: the extra records are a bot's, so nothing sweeps them
    away."""
    tuning = Tuning(**_SMALL)
    log = _log(300, confirmations=True)  # 600 records for a 300-count log
    channel, _guild = make_channel()
    _real_history_channel(channel, log)
    _fetch_from(channel, log)
    async with store_cog(config_fr, tmp_path, tuning=tuning) as cog:
        await _enable(cog, channel, log)
        await cog.on_gateway_disconnect()  # a reconnect: the enable's stamps no longer count
        await cog.on_gateway_connect()
        reads = []
        real_read = cog._read_history

        async def read(channel_, **kw):
            records, truncated, failed = await real_read(channel_, **kw)
            reads.append((len(records), truncated))
            return records, truncated, failed

        cog._read_history = read
        for pass_number in range(4):
            reads.clear()
            await cog._audit_channel(channel)
            state = await cog._get_state(channel)
            print(
                f"\n[cap] pass {pass_number}: reads={reads} "
                f"walk={state['audit'].get('next_top')} "
                f"full_scan={state['last_full_scan'] is not None}"
            )
        state = await cog._get_state(channel)
        assert state["last_full_scan"] is not None, (
            f"the top section's read ({len(log)} records) exceeds the sweep's budget "
            f"({tuning.audit_read_pages * 100} records) and truncates on every pass: the "
            f"walk never advances (walk={state['audit'].get('next_top')}), no section is "
            f"ever verified, so the whole-log re-derivation never happens at all -- while "
            "each pass pays the full read cap for the same unverifiable read"
        )


async def test_parked_sweep_still_surfaces_a_count_deleted_while_down(config_fr, tmp_path):
    """Finding 1's consequence, and the reason it matters. With the walk parked
    on the cap-sized top section, a count deleted below the tip while the bot
    was down is never reported: no number of passes re-derives that section, so
    the repair notice the audit exists to raise (the docs' "a count deleted or
    edited while the bot was offline surfaces no matter how long the channel
    is") never appears. The channel keeps claiming a count whose message is
    gone, and the next real count its users post is deleted as a duplicate."""
    tuning = Tuning(**_SMALL)
    intact = _log(600, confirmations=True)  # 1200 records against a 300-record cap
    channel, _guild = make_channel()
    standup_notice(channel)  # the repair notice the sweep must raise resolves to this
    _real_history_channel(channel, intact)
    _fetch_from(channel, intact)
    async with store_cog(config_fr, tmp_path, tuning=tuning) as cog:
        await _enable(cog, channel, intact)
        # an older count's message deleted while the bot was down: no event
        log = [r for r in intact if not (r.content == "250" and not r.is_bot)]
        _real_history_channel(channel, log)
        _fetch_from(channel, log)
        await cog.on_gateway_disconnect()
        await cog.on_gateway_connect()
        for _ in range(3):
            await cog._audit_channel(channel)
        state = await cog._get_state(channel)
        print(
            f"\n[parked] notice={state['notice'] is not None} "
            f"walk={state['audit'].get('next_top')} "
            f"full_scan={state['last_full_scan'] is not None}"
        )
        assert state["notice"] is not None, (
            "count 250's message is gone (deleted while the bot was down) and the checkpoint "
            f"still claims it, but the walk is parked (walk={state['audit'].get('next_top')}, "
            f"full_scan={state['last_full_scan']}): the section holding the hole is never "
            "re-derived, so the breach surfaces only as the users' next count being deleted "
            "as a duplicate"
        )