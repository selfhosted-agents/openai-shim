"""What every provider must satisfy, run against each registered one with the fake CLI.

Adding a provider means adding a `Case` for it in tests/kit.py; these tests then apply.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time

import pytest

from openai_shim import providers
from openai_shim.providers.base import (
    EFFORTS,
    JSON_OBJECT_HINT,
    Done,
    Error,
    Request,
    TextDelta,
    Usage,
    not_found,
    num,
    pick_tag,
    record,
    squash,
    system_text,
)

from .kit import CASES, FAKE_CLI, fake_env, is_running, wait_until

NAMES = providers.names()

# Flags that skip a permission check, widen what the model may touch, or reuse a session.
FORBIDDEN_FLAGS = {
    "--dangerously-skip-permissions", "--allow-dangerously-skip-permissions",
    "--permission-mode", "--allowedTools", "--allowed-tools", "--settings", "--add-dir",
    "--mcp-config", "--resume", "--continue", "--dangerously-bypass-approvals",
    # Codex: the bypasses, a wider sandbox, other ways to add tools or config, a past session.
    "--dangerously-bypass-approvals-and-sandbox", "--dangerously-bypass-hook-trust",
    "--approve-for-me", "--full-auto", "--yolo", "--enable", "--profile", "--oss", "--worktree",
    "danger-full-access", "workspace-write", "resume", "fork",
}
BYPASS_WORDS = re.compile(r"danger|bypass|yolo|skip-perm|full-auto|sandbox_mode", re.I)


def make(name, **settings):
    # Plan login on: the fake CLI has no API key to find. The default is tested in test_claude/test_codex.
    return providers.load(name)(
        bin=settings.pop("bin", FAKE_CLI), plan_login=settings.pop("plan_login", True), **settings)


def request(**fields) -> Request:
    return Request(**{"model": "m", "system": None, "prompt": "hello", **fields})


def drive(provider, req, cwd, timeout=30.0):
    async def go():
        return [e async for e in provider.run(req, cwd, time.monotonic() + timeout)]

    return asyncio.run(go())


def only_call(log) -> dict:
    calls = [r for r in map(json.loads, log.read_text().splitlines()) if r["event"] == "start"]
    assert len(calls) == 1, calls
    return calls[0]


@pytest.fixture
def log(tmp_path):
    return tmp_path / "log"


def test_every_registered_provider_has_a_test_case():
    assert set(NAMES) <= set(CASES)


@pytest.mark.parametrize("name", NAMES)
def test_a_provider_describes_itself(name):
    provider = make(name)
    assert provider.name == name
    assert isinstance(provider.streams_tokens, bool)
    assert isinstance(provider.supports_tools, bool)
    assert provider.tool_schema in ("string", "native")
    ids = list(provider.models())
    assert ids and all(isinstance(m, str) and m for m in ids)
    assert list(make(name, models=["x", "y"]).models()) == ["x", "y"]


@pytest.mark.parametrize("name", NAMES)
def test_a_provider_never_asks_for_more_than_a_plain_model(name, monkeypatch, tmp_path, log):
    fake_env(monkeypatch, name, log)
    drive(make(name), request(stream=True), str(tmp_path))
    argv = only_call(log)["argv"]
    assert not FORBIDDEN_FLAGS & set(argv)
    assert not any(BYPASS_WORDS.search(arg) for arg in argv)
    assert "--session-id" not in argv or "--no-session-persistence" in argv, "a fixed id, never a stored session"


@pytest.mark.parametrize("name", NAMES)
def test_the_prompt_goes_on_stdin_and_never_on_the_command_line(name, monkeypatch, tmp_path, log):
    fake_env(monkeypatch, name, log)
    prompt = "- dash-led secret question\n" + "word " * 50_000
    drive(make(name), request(prompt=prompt, system="a system canary"), str(tmp_path))
    call = only_call(log)
    if CASES[name].system_in_prompt:  # no system-prompt flag: the system text leads the prompt
        assert call["stdin"].endswith(prompt) and "a system canary" in call["stdin"]
    else:  # a file in the request's directory, which `ps` cannot show
        assert call["stdin"] == prompt
        assert call["system_prompt"] == "a system canary"
    assert "a system canary" not in " ".join(call["argv"])
    assert "secret question" not in " ".join(call["argv"])


@pytest.mark.parametrize("name", NAMES)
def test_the_cli_runs_in_the_directory_it_is_given(name, monkeypatch, tmp_path, log):
    fake_env(monkeypatch, name, log)
    work = tmp_path / "work"
    work.mkdir()
    drive(make(name), request(), str(work))
    ran = os.path.realpath(only_call(log)["cwd"])
    if name == "claude":  # one fixed, empty folder for every run, so no request's path is ever said
        from openai_shim.providers.claude import workspace
        assert ran == os.path.realpath(workspace()) and not os.listdir(ran)
    else:
        assert ran == os.path.realpath(work)


@pytest.mark.parametrize("name", NAMES)
def test_credentials_stay_out_of_the_child_environment(name, monkeypatch, tmp_path, log):
    fake_env(monkeypatch, name, log)
    monkeypatch.setenv("OPENAI_SHIM_API_KEY", "server-key")
    monkeypatch.setenv("UNRELATED_SERVICE_TOKEN", "t")
    monkeypatch.setenv("DEPLOY_API_KEY", "d")
    drive(make(name, pass_env=["DEPLOY_API_KEY"]), request(), str(tmp_path))
    env = only_call(log)["env"]
    assert "OPENAI_SHIM_API_KEY" not in env and "UNRELATED_SERVICE_TOKEN" not in env
    assert "DEPLOY_API_KEY" in env, "pass_env is deliberate and honoured"


@pytest.mark.parametrize("name", NAMES)
def test_events_follow_the_contract(name, monkeypatch, tmp_path):
    fake_env(monkeypatch, name)
    events = drive(make(name), request(stream=True), str(tmp_path))
    assert isinstance(events[-1], Done)
    assert all(isinstance(e, TextDelta | Usage) for e in events[:-1])
    assert sum(isinstance(e, Usage) for e in events) <= 1
    assert "".join(e.text for e in events if isinstance(e, TextDelta)).strip()


@pytest.mark.parametrize("name", NAMES)
def test_a_missing_cli_is_unavailable_not_a_crash(name, tmp_path):
    provider = make(name, bin="/nonexistent/path/to/cli")
    assert asyncio.run(provider.probe()) is False
    events = drive(provider, request(), str(tmp_path))
    assert len(events) == 1 and isinstance(events[0], Error)
    assert events[0].kind == "unavailable" and events[0].code == "cli_not_found"


@pytest.mark.parametrize("name", NAMES)
def test_the_deadline_ends_the_run_with_a_timeout_error(name, monkeypatch, tmp_path):
    pids = tmp_path / "pids.json"
    fake_env(monkeypatch, name, FAKE_CLI_MODE="hang", FAKE_CLI_PIDS=str(pids))
    started = time.monotonic()
    events = drive(make(name), request(), str(tmp_path), timeout=1.0)
    assert time.monotonic() - started < 15
    assert isinstance(events[-1], Error) and events[-1].kind == "timeout"
    found = json.loads(pids.read_text())
    assert wait_until(lambda: not is_running(found["child"]))
    assert wait_until(lambda: not is_running(found["grandchild"]))


@pytest.mark.parametrize("name", NAMES)
def test_cancelling_the_run_stops_the_cli_and_its_children(name, monkeypatch, tmp_path):
    pids = tmp_path / "pids.json"
    fake_env(monkeypatch, name, FAKE_CLI_MODE="hang", FAKE_CLI_PIDS=str(pids))
    provider = make(name)

    async def go():
        task = asyncio.create_task(_collect(provider, str(tmp_path)))
        for _ in range(200):
            if pids.exists() and pids.read_text().endswith("}"):
                break
            await asyncio.sleep(0.05)
        found = json.loads(pids.read_text())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return found

    found = asyncio.run(go())
    assert wait_until(lambda: not is_running(found["child"]))
    assert wait_until(lambda: not is_running(found["grandchild"]))


async def _collect(provider, cwd):
    return [e async for e in provider.run(request(), cwd, time.monotonic() + 60)]


# ------------------------------------------------------------ the helpers they share

def test_record_reads_json_objects_and_skips_everything_else():
    assert record(b"Warning: no stdin data received in 3s\n") is None
    assert record(b"Reading prompt from stdin...\n") is None
    assert record(b"\n") is None and record(b"{broken") is None and record(b"[1]") is None
    assert record(b'{"type": "result"}\n') == {"type": "result"}
    assert record(b'{"text": "caf\xc3\xa9"}') == {"text": "café"}


def test_num_is_a_token_count_or_zero():
    assert (num(3), num(2.9), num(None), num("4"), num(True), num([1])) == (3, 2, 0, 0, 0, 0)


def test_squash_puts_text_on_one_line_and_cuts_it_with_an_ellipsis():
    assert squash("a \n  b\tc") == "a b c"
    assert squash("x" * 300) == "x" * 300
    assert squash("x" * 301) == "x" * 299 + "…" and len(squash("x" * 301)) == 300
    assert squash("hello world", 6) == "hello…"


def test_pick_tag_is_the_shortest_one_the_text_does_not_use():
    assert pick_tag("nothing here", "m") == "m"
    assert pick_tag("a <m> b", "m") == "m1"
    assert pick_tag("</M2> and <m> and <m1", "m") == "m3"
    assert pick_tag("a </system>", "system") == "system1"
    assert pick_tag("<M\n and <m", "m") == "m1", "an element named the tag, in any case or at the end, counts"
    assert pick_tag("<meta> <mark> </main> <m-x", "m") == "m", (
        "a longer name is another element: an HTML tool result must not re-tag, and so re-cache, the whole history")


def test_system_text_joins_the_request_system_and_the_json_object_hint():
    assert system_text(request()) == ""
    assert system_text(request(system="Be terse.")) == "Be terse."
    assert system_text(request(json_object=True)) == JSON_OBJECT_HINT
    assert system_text(request(system="Be terse.", json_object=True)) == (
        f"Be terse.\n\n{JSON_OBJECT_HINT}")


def test_not_found_names_the_cli_and_how_to_point_the_server_at_one():
    err = not_found("claude", "/x/claude", "Install Claude Code")
    assert (err.kind, err.code) == ("unavailable", "cli_not_found")
    assert "'/x/claude'" in err.message and "Install Claude Code, or" in err.message
    assert "--bin claude=PATH" in err.message


def test_efforts_are_defined_once_and_each_provider_takes_what_it_can():
    assert EFFORTS == ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    for effort in ("none", "minimal", "max"):  # Claude maps minimal to its low
        providers.load("claude")(effort=effort)
    providers.load("codex")(effort="minimal")
    for effort in ("none", "max"):
        with pytest.raises(ValueError):
            providers.load("codex")(effort=effort)
    with pytest.raises(ValueError):
        providers.load("claude")(effort="ludicrous")
