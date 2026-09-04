# Contributing

## Local setup

```bash
uv venv --seed --python 3.11 .venv
uv pip install --python .venv/bin/python "Red-DiscordBot" pytest pytest-asyncio pytest-mock
.venv/bin/pytest
```

Gotchas that cost real time on a fresh checkout:

- Red imports `pip` at import time, so the venv must be seeded with `--seed`.
  A bare `uv venv` fails every test run with
  `ModuleNotFoundError: No module named 'pip'`.
- Installing Red alone registers its `redbot.pytest` fixtures; no separate
  plugin install is needed. Red pins older pytest versions, but newer ones
  work (pytest-asyncio 1.x prints a loop-scope deprecation notice unless
  `asyncio_default_fixture_loop_scope` is set, as it is in `pyproject.toml`).

## Where things live

- `countegrity/ledger.py` - pure counting logic, no Discord imports; the
  enforced rules and their rationale are in the module docstring.
- `countegrity/audit.py` - pure sectioned re-derivation for the daily
  whole-log audit (no Discord imports): a channel log is split into numeric
  sections that replay against the checkpoint prefix, so arbitrarily long
  logs are fully re-audited without one unbounded read.
- `countegrity/countegrity.py` - marshals Discord I/O and Config against the
  ledger and the audit.
- `tests/` - pytest suite: unit tests for the ledger and the audit, mocked-
  Discord tests for the cog.

## Testing conventions

- Keep counting logic in `ledger.py` so it unit-tests cleanly without Discord.
- Mock Discord objects with `mocker.MagicMock(spec=...)` and stub async
  methods like `channel.history` with `AsyncMock`; keep command tests thin.
- A live-gateway smoke test is a manual step; Red's tooling does not spin up a
  real gateway for external cogs.