# Contributing

Bug reports, fixes and small focused features are welcome. For anything larger, open an issue first so we can agree on the shape before you write it.

## Set up

```bash
git clone <this repo> && cd <the clone>
uv venv && uv pip install -e ".[dev]"
uv run pytest            # needs no vendor CLI, login or network
uvx ruff check .
```

The tests run against `tests/fixtures/fake_cli.py`, a stand-in CLI that replays recorded transcripts. To try a change against the real CLI, run `uv run openai-shim serve` and send it a request.

## Rules

- **No runtime dependencies.** Standard library only; a test checks that `project.dependencies` is empty. Dev-only tools go in the `dev` extra.
- **Every safety check has a test that fails without it.** Delete your guard, watch a test go red, then put it back.
- **Fixtures are recorded, not invented.** Capture real CLI output, scrub paths and ids, and say in the PR what you scrubbed. `tests/test_fixtures.py` rejects fields no parser reads. A failure you cannot provoke on demand, such as a usage limit, may be written by hand if the file is named `*_synthetic_*`, starts with a `# SYNTHETIC` line, and its test module says so.
- **Nothing personal in the tree.** `tests/test_hygiene.py` rejects home paths, real emails, IPs and token-shaped strings. Use `example.com`, `192.0.2.x` and obviously fake keys.
- **Keep it small.** Short comments that explain *why*. Prefer a clear 400 or 404 over a half-supported feature.
- **New provider?** One file in `openai_shim/providers/`, see [docs/providers.md](docs/providers.md).

## Pull requests

1. One change per PR, with a test.
2. `uv run pytest` and `uvx ruff check .` pass.
3. User-visible changes get a line in `CHANGELOG.md`.

By contributing you agree that your contribution is licensed under the [MIT licence](LICENSE).

Security issues: see [SECURITY.md](SECURITY.md), not a public issue.
