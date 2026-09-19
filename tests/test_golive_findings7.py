"""Go-live findings, round seven: the channels a sweep must never act on.

Rounds one to six are pinned in ``test_regressions.py`` and
``test_golive_findings{,2,3,4,5,6}.py``. This round pins the two guards the
sweep's channel enumeration shares with the event handlers, because they gate
every read and every deletion:

1. ``_text_channel`` only resolves a cached state entry to a text channel in a
   guild. A state entry outlives the channel it names, and ``bot.get_channel``
   answers for voice, category and forum channels too, so a sweep that acted on
   whatever id came back would read history (and delete messages) somewhere the
   cog was never enabled.
2. A drained tail never crosses a pending repair notice. The notice is the
   channel's most recent message and the channel is frozen until an admin
   confirms, so a fold running anyway would save a checkpoint over the frozen
   state.
"""

from unittest.mock import MagicMock

import discord

from countegrity.countegrity import Tuning
from tests.helpers import (
    clean_log,
    enable_channel,
    make_channel,
    real_history_channel,
    seed,
    store_cog,
    wire_events,
)


async def test_sweep_skips_a_state_entry_that_is_not_a_text_channel(config_fr, tmp_path):
    """A cached channel id that no longer resolves to a guild text channel is
    skipped, not swept: the entry outlives the channel it names, and reading and
    deleting in a voice channel is outside anything the cog was enabled for.

    The enabled channel's tip count really is gone, so the pass has work to do:
    it must roll that channel's checkpoint back and leave the stale entry alone.
    """
    log = clean_log(3, base=1_000)
    channel, guild = make_channel(channel_id=1)
    gone = MagicMock(spec=discord.VoiceChannel)  # not a text channel
    gone.id = 2
    gone.guild = guild
    async with store_cog(config_fr, tmp_path) as cog:
        await enable_channel(cog, channel)
        await seed(
            cog,
            channel,
            current=3,
            last_message_id=log[2].message_id,
            ledger={n: log[n - 1].message_id for n in (1, 2, 3)},
        )
        real_history_channel(channel, log[:2])  # the tip count's message is gone
        wire_events(cog, channel)
        cog.bot.get_channel = lambda cid: {1: channel, 2: gone}[int(cid)]
        cog.bot.guilds = [guild]
        channels = await cog.config.guild(guild).channels()
        channels[str(gone.id)] = cog._new_state()
        await cog.config.guild(guild).channels.set(channels)

        await cog._run_audit_pass()  # must not raise on the unresolvable entry

        state = await cog._get_state(channel)
        assert state["current"] == 2, "the sweep did not re-derive the enabled channel"
        assert state["notice"] is None  # a deleted tip rolls back, no repair
        assert (await cog._get_state(gone))["current"] == 0  # the stale entry is untouched


async def test_tail_drain_stops_at_a_pending_repair_notice(config_fr, tmp_path):
    """A pending repair notice freezes the channel: the drain folds nothing and
    leaves the checkpoint exactly as it was."""
    log = clean_log(3, base=1_000)
    channel, _guild = make_channel()
    async with store_cog(config_fr, tmp_path, tuning=Tuning(catch_up_page_cap=1)) as cog:
        await enable_channel(cog, channel)
        notice = {
            "message_id": 999,
            "kind": "delete",
            "missing_number": 3,
            "known_good": 2,
            "known_good_message_id": log[1].message_id,
            "known_good_author": 101,
        }
        await seed(
            cog,
            channel,
            current=2,
            last_message_id=log[1].message_id,
            ledger={n: log[n - 1].message_id for n in (1, 2)},
            notice=notice,
        )
        real_history_channel(channel, log)  # count 3's message sits in the log

        await cog._drain_tail(channel, page_cap=5)

        state = await cog._get_state(channel)
        assert state["current"] == 2, "the drain folded a frozen channel's tail"
        assert state["notice"] == notice
        channel.send.assert_not_awaited()  # no transient notice over the anchor
