"""Go-live findings, round six: a hard cap on the lost-store recovery scan.

Rounds one to five are pinned in ``test_regressions.py`` and
``test_golive_findings{,2,3,4,5}.py``. This round audits every history read for
a hard cap that breaks the cog's promise of *total*, eventually-consistent
coverage: that no message in a channel's log is silently disregarded, however
long the channel is. Every other read -- the enable validation, the tail drain,
the sweep's sections (``span_top`` lifts the budget for a span's own records),
``_last_intact_below`` and the wipe's tail read -- either loops until the range
is covered or has no depth cap at all.

1. The lost-store recovery scan was not one of them: it was a single capped
   read (10,000 pages, one million records in production). A channel
   whose log is longer than that read made ``reach < recorded`` with
   ``truncated`` set, and the recovery returned "retry next pass" *without
   adopting anything*. Every pass then re-read the same capped prefix and threw
   it away, forever: the checkpoint stayed unprovable, the live path stood down
   (every count posted was ignored), and the module's promise that "even a
   channel longer than the cap is fully restored" was never kept. The recovery
   now streams the whole log in ``enable_chunk_pages`` chunks, exactly like the
   enable scan.

The recovery read's cap is a property of the *read*, not of any one knob, so
the tests below simulate it directly (``_capped_read``) rather than scaling a
Tuning field: that keeps the reproduction faithful at a test-sized log and
independent of how the production constant is named. The cap stands in for the
one-million-record read; the log stands in for a channel past it.
"""

from countegrity.countegrity import Tuning
from tests.helpers import (
    real_history_channel,
    clean_log,
    fetch_from_log,
    make_channel,
    seed_upto,
    standup_notice,
    store_cog,
)

_MID = 1_000_000

# Stand-in for production's one-million-record recovery read: a single read
# yields at most this prefix and reports truncation, exactly like the old
# 10,000-page read did.
_SIM_CAP = 100


def _capped_read(cog, *, sim_cap=_SIM_CAP):
    """Wrap ``_read_history`` with an absolute per-read record cap.

    Production's old recovery read was one 10,000-page request, so a
    log longer than it yielded a prefix and ``truncated``; the fix streams the
    log in chunks instead, which is only complete if every chunk starts where
    the previous one ended. Capping each read here reproduces both the prefix
    (so a single capped read cannot adopt a longer log) and the chunking (so
    the chunked read still can). Returns the list of each read's ``after``.
    """
    reads: list = []
    real_read = cog._read_history

    async def read(channel_, **kw):
        reads.append(kw.get("after"))
        records, truncated, failed = await real_read(channel_, **kw)
        if len(records) > sim_cap:
            return records[:sim_cap], True, failed
        return records, truncated, failed

    cog._read_history = read
    return reads


# --------------------------------------------------------------------------- #
# the lost-store recovery read is a hard cap
# --------------------------------------------------------------------------- #


async def test_lost_store_recovery_adopts_a_log_longer_than_the_cap(config_fr, tmp_path):
    """A corrupt/lost store leaves the log as the only source of truth, and the
    recovery is documented to restore "even a channel longer than the cap"
    (:meth:`Countegrity._recover_unproven_checkpoint`). One capped read of a
    longer log yields a prefix (``reach < recorded``) with ``truncated`` set,
    which the old recovery answered with "retry next pass" *without adopting
    anything*: every pass re-read the same prefix, the checkpoint stayed
    unprovable, and the live path stood down on a channel the log proves. The
    recovery must stream the log in chunks until it is covered.
    """
    N = 150
    log = clean_log(N, base=_MID)
    channel, _guild = make_channel()
    standup_notice(channel)  # so a raised repair notice can be persisted
    async with store_cog(config_fr, tmp_path, tuning=Tuning(enable_chunk_pages=1)) as cog:
        await seed_upto(cog, channel, N, last_author=100, last_message_id=log[-1].message_id)
        await cog._drop_store(channel.id)
        real_history_channel(channel, log)
        fetch_from_log(channel, log)
        assert cog._checkpoint_unproven(await cog._get_state(channel))

        reads = _capped_read(cog)  # every read is capped, as production's is
        for _ in range(2):  # the recovery raises on the first pass
            await cog._audit_channel(channel, drain_pages=0, read_pages=50)
        state = await cog._get_state(channel)
        assert cog._entries_of(state) == {n: _MID + n for n in range(1, N + 1)}, (
            f"the log holds {N} counts but one capped recovery read yields {_SIM_CAP}: "
            f"the recovery adopted {len(cog._entries_of(state))} rows and returns 'retry "
            "next pass' whenever the read truncates, so the checkpoint the log proves is "
            "never restored and the live path stays stood down"
        )
        assert state["current"] == N
        assert state["last_message_id"] == _MID + N
        assert state["notice"] is None, "a provable log must not freeze on a repair notice"
        assert [after for after in reads if after is not None], (
            f"the recovery read the log as one capped pass ({reads!r}) instead of "
            "chunking: it must start each chunk after the previous chunk's last record, "
            "so a log longer than one chunk is fully covered"
        )


async def test_lost_store_recovery_reads_only_until_the_log_is_covered(config_fr, tmp_path):
    """Control for the test above: the loop the fix adds must not read the log
    from the start more than once. A log that one capped read still cannot
    cover is read in chunks, each starting where the last one ended, and the
    recovery never re-reads a range it has already re-derived."""
    N = 150
    log = clean_log(N, base=_MID)
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path, tuning=Tuning(enable_chunk_pages=1)) as cog:
        await seed_upto(cog, channel, N, last_author=100, last_message_id=log[-1].message_id)
        await cog._drop_store(channel.id)
        real_history_channel(channel, log)
        fetch_from_log(channel, log)

        reads = _capped_read(cog)
        await cog._audit_channel(channel, drain_pages=0, read_pages=50)
        state = await cog._get_state(channel)
        assert cog._entries_of(state) == {n: _MID + n for n in range(1, N + 1)}
        assert [after for after in reads if after is None] == [None], (
            f"the recovery read the log from the start more than once ({reads!r}): each "
            "chunk must start after the previous chunk's last record, so a covered log "
            "costs one from-the-start read, not a re-read of the whole log per pass"
        )
