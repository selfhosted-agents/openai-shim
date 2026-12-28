"""Spawning, reading and killing a CLI, and the environment it gets."""

from __future__ import annotations

import asyncio
import json
import os
import time

import pytest

from openai_shim import proc
from openai_shim.proc import LineTooLong, child_env, flags_in, probe_help, spawn

from .kit import FAKE_CLI, fake_env, is_running, wait_until

posix = pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX")


def run(coro):
    return asyncio.run(coro)


def fake(monkeypatch, tmp_path, transcript="claude_stream.jsonl", **env):
    fake_env(monkeypatch, "claude", tmp_path / "log", transcript, **env)
    return [FAKE_CLI, "--model", "x"]


def logged(tmp_path, event="start") -> dict:
    return next(r for r in map(json.loads, (tmp_path / "log").read_text().splitlines())
                if r["event"] == event)


# --------------------------------------------------------------------- environment

def test_credential_shaped_variables_are_stripped(monkeypatch):
    names = ["GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "DB_PASSWORD", "STRIPE_API_KEY",
             "SOME_APIKEY", "MY_CREDENTIALS", "DEPLOY_PRIVATE_KEY", "lowercase_token"]
    for name in names:
        monkeypatch.setenv(name, "secret")
    assert not set(names) & set(child_env())


def test_ordinary_variables_survive(monkeypatch):
    monkeypatch.setenv("SOME_SETTING", "1")
    env = child_env()
    assert env["SOME_SETTING"] == "1" and "PATH" in env


def test_the_keep_list_is_by_name_and_does_not_exempt_the_suffix(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "kept")
    monkeypatch.setenv("OPENAI_API_KEY", "not-kept")
    env = child_env(["anthropic_api_key"])
    assert env["ANTHROPIC_API_KEY"] == "kept" and "OPENAI_API_KEY" not in env


def test_the_servers_own_key_is_never_passed_on_even_if_asked(monkeypatch):
    monkeypatch.setenv(proc.SERVER_KEY_ENV, "server-key")
    assert proc.SERVER_KEY_ENV not in child_env()
    assert proc.SERVER_KEY_ENV not in child_env([proc.SERVER_KEY_ENV])


def test_flags_are_read_from_help_text():
    flags = flags_in("  --tools <t...>   x\n  -p, --print   y\n  --no-session-persistence\n a--b")
    assert flags == {"--tools", "--print", "--no-session-persistence"}


# -------------------------------------------------------------------------- probing

def test_probe_lists_the_flags_help_mentions(monkeypatch, tmp_path):
    fake(monkeypatch, tmp_path)
    flags = run(probe_help(FAKE_CLI))
    assert "--tools" in flags and "--json-schema" in flags
    assert "--max-turns" not in flags, "hidden from --help, so never something to gate on"


def test_probe_runs_help_with_a_scrubbed_environment_and_no_stdin(monkeypatch, tmp_path):
    fake(monkeypatch, tmp_path)
    monkeypatch.setenv("DEPLOY_TOKEN", "canary")
    run(probe_help(FAKE_CLI))
    seen = logged(tmp_path, "help")
    assert "DEPLOY_TOKEN" not in seen["env"] and seen["stdin_is_devnull"]


def test_probe_of_a_missing_binary_is_none():
    assert run(probe_help("/nonexistent/path/to/cli")) is None


def test_probe_gives_up_on_a_cli_that_hangs(monkeypatch, tmp_path):
    script = tmp_path / "slow"
    script.write_text("#!/bin/sh\nexec sleep 30\n")
    script.chmod(0o755)
    started = time.monotonic()
    assert run(probe_help(str(script), timeout=0.5)) is None
    assert time.monotonic() - started < 5


# ---------------------------------------------------------------------------- stdin

@pytest.mark.parametrize("prompt", ["- a question\nover two lines", "word " * 200_000])
def test_the_prompt_arrives_on_stdin_whatever_it_looks_like(monkeypatch, tmp_path, prompt):
    argv = fake(monkeypatch, tmp_path)

    async def go():
        child = await spawn(argv, cwd=str(tmp_path), env=child_env(), prompt=prompt,
                            deadline=time.monotonic() + 30)
        lines = [line async for line in child.lines(time.monotonic() + 30)]
        await child.stop()
        return lines

    assert run(go())
    seen = logged(tmp_path)
    assert seen["stdin"] == prompt
    assert prompt not in " ".join(seen["argv"])


def test_the_child_runs_where_it_is_told_and_with_the_given_environment(monkeypatch, tmp_path):
    argv = fake(monkeypatch, tmp_path)
    where = tmp_path / "work"
    where.mkdir()

    async def go():
        child = await spawn(argv, cwd=str(where), env={**child_env(), "SPAWN_CANARY": "1"},
                            prompt="hi", deadline=time.monotonic() + 30)
        _ = [line async for line in child.lines(time.monotonic() + 30)]
        await child.stop()

    run(go())
    seen = logged(tmp_path)
    assert os.path.realpath(seen["cwd"]) == os.path.realpath(where)
    assert "SPAWN_CANARY" in seen["env"]


# ------------------------------------------------------------------------- reading

def test_reading_stops_at_the_deadline(monkeypatch, tmp_path):
    argv = fake(monkeypatch, tmp_path, FAKE_CLI_MODE="hang", FAKE_CLI_PIDS=str(tmp_path / "pids"))

    async def go():
        child = await spawn(argv, cwd=str(tmp_path), env=child_env(), prompt="hi",
                            deadline=time.monotonic() + 30)
        try:
            return [line async for line in child.lines(time.monotonic() + 1)]
        finally:
            await child.stop()

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        run(go())
    assert time.monotonic() - started < 10


def test_one_record_over_the_limit_is_an_error_not_a_hang(monkeypatch, tmp_path):
    long_line = tmp_path / "long.jsonl"
    long_line.write_text('{"x": "' + "y" * 5000 + '"}\n')
    argv = fake(monkeypatch, tmp_path)
    monkeypatch.setenv("FAKE_CLI_TRANSCRIPT", str(long_line))
    monkeypatch.setattr(proc, "LINE_LIMIT", 1024)

    async def go():
        child = await spawn(argv, cwd=str(tmp_path), env=child_env(), prompt="hi",
                            deadline=time.monotonic() + 30)
        try:
            return [line async for line in child.lines(time.monotonic() + 30)]
        finally:
            await child.stop()

    with pytest.raises(LineTooLong):
        run(go())


def test_the_limit_is_far_above_asyncios_default_and_still_bounded():
    assert 64 * 1024 < proc.LINE_LIMIT <= 64 * 1024 * 1024


def test_stderr_is_read_after_the_child_is_stopped(monkeypatch, tmp_path):
    argv = fake(monkeypatch, tmp_path, "error_not_logged_in.jsonl", FAKE_CLI_MODE="fail",
                FAKE_CLI_STDERR="boom: cannot start")

    async def go():
        child = await spawn(argv, cwd=str(tmp_path), env=child_env(), prompt="hi",
                            deadline=time.monotonic() + 30)
        _ = [line async for line in child.lines(time.monotonic() + 30)]
        await child.stop()
        return await child.stderr_tail()

    assert run(go()) == "boom: cannot start"


# ------------------------------------------------------------------------- killing

def _hung(monkeypatch, tmp_path, mode):
    pids = tmp_path / "pids.json"
    argv = fake(monkeypatch, tmp_path, FAKE_CLI_MODE=mode, FAKE_CLI_PIDS=str(pids))
    return argv, pids


@posix
def test_stopping_kills_the_child_and_what_it_started(monkeypatch, tmp_path):
    argv, pids = _hung(monkeypatch, tmp_path, "hang")

    async def go():
        child = await spawn(argv, cwd=str(tmp_path), env=child_env(), prompt="hi",
                            deadline=time.monotonic() + 30)
        async for _ in child.lines(time.monotonic() + 30):
            break  # the first record: the grandchild exists once it has been written
        for _ in range(100):
            if pids.exists() and pids.read_text().endswith("}"):
                break
            await asyncio.sleep(0.05)
        found = json.loads(pids.read_text())
        await child.stop()
        return found

    found = run(go())
    assert wait_until(lambda: not is_running(found["child"]))
    assert wait_until(lambda: not is_running(found["grandchild"]))


@posix
def test_the_group_is_signalled_even_after_the_leader_has_exited(monkeypatch, tmp_path):
    argv, pids = _hung(monkeypatch, tmp_path, "orphan")

    async def go():
        child = await spawn(argv, cwd=str(tmp_path), env=child_env(), prompt="hi",
                            deadline=time.monotonic() + 30)
        _ = [line async for line in child.lines(time.monotonic() + 30)]
        await child.proc.wait()
        found = json.loads(pids.read_text())
        assert is_running(found["grandchild"]), "the orphan should outlive its leader"
        await child.stop()
        return found

    found = run(go())
    assert wait_until(lambda: not is_running(found["grandchild"]))


@posix
def test_a_child_that_ignores_sigterm_is_killed_after_about_a_second(tmp_path):
    script = tmp_path / "stubborn"
    script.write_text("#!/bin/sh\ntrap '' TERM\nwhile true; do sleep 1; done\n")
    script.chmod(0o755)

    async def go():
        child = await spawn([str(script)], cwd=str(tmp_path), env=child_env(), prompt="",
                            deadline=time.monotonic() + 30)
        await asyncio.sleep(0.3)
        started = time.monotonic()
        await child.stop()
        return time.monotonic() - started, child.proc.returncode

    elapsed, code = run(go())
    assert elapsed < 4 and code != 0
