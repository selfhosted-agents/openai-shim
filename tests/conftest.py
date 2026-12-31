"""Fixtures: recorded CLI transcripts, and a server whose CLI is the fake one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .kit import FIXTURES, LiveServer, fake_env, make_router


def records(name: str) -> list[dict]:
    """The records of a recorded transcript in tests/fixtures."""
    path: Path = FIXTURES / name
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip().startswith("{")]


@pytest.fixture(autouse=True)
def _workspace(monkeypatch, tmp_path):
    """The claude provider's fixed working folder, made under the test's own directory."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _start(server: LiveServer, started: list) -> LiveServer:
    try:
        server.start()
    except PermissionError as exc:  # a sandbox that forbids binding a local port
        pytest.skip(f"cannot listen on a localhost port here: {exc}")
    started.append(server)
    return server


@pytest.fixture
def servers():
    started: list[LiveServer] = []
    yield started
    for server in started:
        server.stop()


@pytest.fixture
def serve(monkeypatch, tmp_path, servers):
    """Start a server in front of the fake CLI, replaying a transcript.

        server = serve("chat_streamed.jsonl", timeout_s=5)

    `env` sets FAKE_CLI_* variables for the run, `provider_settings` and `pass_env` go to
    the provider, `plan_login` (on here, off by default in the product) is the server-wide setting,
    and every other keyword is a `ServerConfig` field. `server.calls()` is how the fake was called.
    """
    log = tmp_path / "fake-cli.log"

    def make(transcript: str | None = None, *, name: str = "claude", env: dict | None = None,
             provider_settings: dict | None = None, pass_env=(), plan_login: bool = True,
             **config) -> LiveServer:
        fake_env(monkeypatch, name, log, transcript, **(env or {}))
        router = make_router(name, pass_env, plan_login, **(provider_settings or {}))
        server = _start(LiveServer(router, config), servers)
        server.log = log
        return server

    return make


@pytest.fixture
def serve_router(servers):
    """Start a server in front of any router, such as one of scripted providers."""

    def make(router, **config) -> LiveServer:
        return _start(LiveServer(router, config), servers)

    return make
