"""Shared pytest fixtures for the countegrity test suite."""

import pytest

from tests.helpers import cog_with, enable_channel, make_channel


@pytest.fixture
async def cc(config_fr):
    """A cog with counting already enabled in a fresh channel (id 1, guild 10).

    Tests unpack ``cog, channel = cc`` and override the mock channel
    (``channel.send``/``history``/``fetch_message``) or bot attributes
    as needed.
    """
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        await enable_channel(cog, channel)
        yield cog, channel


@pytest.fixture
async def store_cc(config_fr):
    """A store-mode cog with counting enabled in a fresh channel (store mode via
    the auto-detected Red data dir, as the rest of the suite)."""
    channel, _guild = make_channel()
    async with cog_with(config_fr) as cog:
        assert cog._store_mode()
        yield cog, channel
