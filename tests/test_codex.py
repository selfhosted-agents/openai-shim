"""The Codex provider: parsing on recorded output, error classes, flags, and the server in front.

Which transcripts are real: codex_stream.jsonl is a capture of the installed CLI
(`codex exec --json`, 0.167), with the thread id scrubbed. The codex_synthetic_* files are
written by hand to the event schema in codex-rs (exec_events.rs): the usage-limit and
sign-in failures, a reply that follows reasoning and a command, and a structured reply. The
failure texts are the messages Codex is known to print, not captures.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from openai_shim.config import ConfigError, Settings, build_router, load_toml, with_overrides
from openai_shim.proc import flags_in
from openai_shim.providers.base import Done, Error, Image, Request, TextDelta, Usage
from openai_shim.providers.codex import (
    CODEX_EFFORTS,
    DEFAULT_MODEL,
    DISABLED_FEATURES,
    CodexProvider,
    _stdin,
    _Stream,
    classify,
)
from openai_shim.tools import parse_tools

from .conftest import records
from .kit import FAKE_CLI, fake_env, strict_violations


def stream(name: str, stderr: str = "") -> list:
    """The closing events for a recorded transcript (Codex sends no deltas along the way)."""
    s = _Stream()
    for record in records(name):
        s.feed(record)
    return s.finish(stderr)


def texts(events) -> list[str]:
    return [e.text for e in events if isinstance(e, TextDelta)]


# ------------------------------------------------------------------- the reply

def test_a_real_run_yields_the_reply_whole_then_usage_then_done():
    events = stream("codex_stream.jsonl")
    assert events == [TextDelta("OK"), Usage(13227, 5, 10880), Done()]


def test_only_the_agents_words_are_the_reply_not_reasoning_or_commands():
    events = stream("codex_synthetic_tools_first.jsonl")
    assert texts(events) == ["OK"] and len(events) == 3


def test_nothing_but_an_agent_message_is_ever_text():
    s = _Stream()
    for item in (
        {"id": "i0", "type": "reasoning", "text": "REASONING-CANARY"},
        {"id": "i1", "type": "command_execution", "command": "ls", "aggregated_output": "OUT"},
        {"id": "i2", "type": "file_change", "changes": [{"path": "p", "text": "FILE-CANARY"}]},
        {"id": "i3", "type": "mcp_tool_call", "server": "s", "tool": "t", "text": "MCP-CANARY"},
        {"id": "i4", "type": "web_search", "query": "q", "text": "WEB-CANARY"},
        {"id": "i5", "type": "todo_list", "items": [{"text": "TODO-CANARY"}]},
        {"id": "i6", "type": "error", "message": "ERROR-CANARY", "text": "ERROR-CANARY"},
    ):
        for kind in ("item.started", "item.updated", "item.completed"):
            s.feed({"type": kind, "item": item})
    s.feed({"type": "item.completed", "item": {"id": "i7", "type": "agent_message", "text": "ok"}})
    s.feed({"type": "turn.completed", "usage": {}})
    assert texts(s.finish("")) == ["ok"]


def test_several_agent_messages_make_the_last_one_the_reply():
    s = _Stream()
    for text in ("Let me look.", "Found it.", "The answer is 4."):
        s.feed({"type": "item.completed", "item": {"type": "agent_message", "text": text}})
    s.feed({"type": "turn.completed"})
    assert texts(s.finish("")) == ["The answer is 4."]


def test_an_empty_closing_message_does_not_erase_the_real_one():
    s = _Stream()
    for text in ("the answer", "  "):
        s.feed({"type": "item.completed", "item": {"type": "agent_message", "text": text}})
    s.feed({"type": "turn.completed"})
    assert texts(s.finish("")) == ["the answer"]


def test_a_message_that_has_only_started_is_not_a_reply():
    s = _Stream()
    s.feed({"type": "item.started", "item": {"type": "agent_message", "text": "half"}})
    s.feed({"type": "item.updated", "item": {"type": "agent_message", "text": "half a"}})
    s.feed({"type": "turn.completed"})
    assert [e.kind for e in s.finish("")] == ["internal"]


def test_a_structured_reply_is_the_json_text_unchanged():
    events = stream("codex_synthetic_structured.jsonl")
    assert json.loads(texts(events)[0]) == {"name": "Emma Chen", "age": 28}


def test_a_completed_turn_with_no_reply_is_an_error():
    s = _Stream()
    s.feed({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}})
    closing = s.finish("")
    assert len(closing) == 1 and closing[0].kind == "internal" and closing[0].code == "empty_reply"


@pytest.mark.parametrize("record", [
    {}, {"type": "item.completed"}, {"type": "item.completed", "item": None},
    {"type": "item.completed", "item": {"type": "agent_message", "text": 3}},
    {"type": "error", "message": 5}, {"type": "turn.completed", "usage": "lots"},
])
def test_malformed_records_are_survived(record):
    s = _Stream()
    s.feed(record)
    s.feed({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}})
    s.feed({"type": "turn.completed"})
    assert s.finish("")[0] == TextDelta("ok")


def test_a_failed_turn_with_no_message_is_still_an_error():
    s = _Stream()
    s.feed({"type": "turn.failed", "error": None})
    closing = s.finish("")
    assert len(closing) == 1 and closing[0].kind == "internal"


# --------------------------------------------------------------------------- usage

def test_prompt_tokens_are_codexs_input_tokens_which_already_contain_the_cached_ones():
    # The recording: 13227 in, of which 10880 were cached. The cached tokens are a share of the
    # input, not on top of it: 13227 is about the size of Codex's own instructions, and the
    # cache holds whole 128-token blocks of that prefix. Adding them (24107) would be wrong.
    usage = next(e for e in stream("codex_stream.jsonl") if isinstance(e, Usage))
    assert usage.prompt_tokens == 13227 and usage.cached_tokens == 10880
    assert usage.cached_tokens <= usage.prompt_tokens and usage.cached_tokens % 128 == 0


def test_reasoning_tokens_are_part_of_the_output_tokens_and_not_added_again():
    usage = next(e for e in stream("codex_synthetic_tools_first.jsonl") if isinstance(e, Usage))
    assert usage == Usage(26454, 120, 21760, reasoning_tokens=64)  # 64 of the 120 are reasoning


def test_codex_reports_no_cost_and_a_missing_usage_block_is_no_usage_event():
    assert next(e for e in stream("codex_stream.jsonl") if isinstance(e, Usage)).cost_usd is None
    s = _Stream()
    s.feed({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}})
    s.feed({"type": "turn.completed"})
    assert [type(e) for e in s.finish("")] == [TextDelta, Done]


def test_missing_or_odd_counters_count_as_zero():
    s = _Stream()
    s.feed({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}})
    s.feed({"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": True}})
    assert next(e for e in s.finish("") if isinstance(e, Usage)) == Usage(7, 0, 0)


# ------------------------------------------------------------------------ failures

@pytest.mark.parametrize("transcript, kind, code, mentions", [
    ("codex_synthetic_usage_limit.jsonl", "rate_limit", None, "usage limit"),
    ("codex_synthetic_not_logged_in.jsonl", "auth", None, "codex login"),
])
def test_recorded_failures_become_the_right_error(transcript, kind, code, mentions):
    closing = stream(transcript)
    assert len(closing) == 1 and isinstance(closing[0], Error)
    assert (closing[0].kind, closing[0].code) == (kind, code)
    assert mentions in closing[0].message


@pytest.mark.parametrize("message, stderr, kind, code", [
    ("You've hit your usage limit. Upgrade to Plus to continue using Codex.", "",
     "rate_limit", None),
    ("exceeded retry limit, last status: 429 Too Many Requests", "", "rate_limit", None),
    ("Rate limit reached for the model. Please try again in 20s.", "", "rate_limit", None),
    ("unexpected status 401 Unauthorized: Missing bearer or basic authentication", "",
     "auth", None),
    ("", "Not logged in. Please login first.", "auth", None),
    ("no Codex credentials were found. Run codex login or provide an API key.", "",
     "auth", None),
    ("Your access token could not be refreshed. Please log out and sign in again.", "",
     "auth", None),
    ("The 'gpt-4o' model is not supported when using Codex with a ChatGPT account.", "",
     "bad_request", "model_not_found"),
    ("unexpected status 404 Not Found: The requested model 'nope' does not exist.", "",
     "bad_request", "model_not_found"),
    ("unexpected status 400 Bad Request: Invalid schema for response_format "
     "'codex_output_schema': 'additionalProperties' is required to be false.", "",
     "bad_request", "invalid_json_schema"),
    ("Codex ran out of room in the model's context window. Start a new thread.", "",
     "bad_request", "context_length_exceeded"),
    ("unexpected status 503 Service Unavailable: overloaded", "", "unavailable",
     "upstream_unavailable"),
    ("stream disconnected before completion: error sending request", "", "unavailable",
     "upstream_unavailable"),
    ("something odd", "", "internal", "cli_error"),
    ("", "", "internal", "cli_error"),
])
def test_failures_are_classified_from_what_the_cli_said(message, stderr, kind, code):
    err = classify(message, stderr)
    assert (err.kind, err.code) == (kind, code) and err.message


def test_a_schema_codex_rejects_is_the_clients_fault_unless_the_schema_was_the_shims_own():
    said = ("unexpected status 400 Bad Request: Invalid schema for response_format "
            "'codex_output_schema': 'additionalProperties' is required to be false.")
    theirs, ours = classify(said, ""), classify(said, "", tools=True)
    assert (theirs.kind, theirs.code) == ("bad_request", "invalid_json_schema")
    assert (ours.kind, ours.code) == ("internal", "invalid_tool_schema")
    assert "additionalProperties' is required to be false" in ours.message
    assert ours.message.startswith("Codex rejected the tool-call reply schema")
    assert classify("Not logged in", "", tools=True).kind == "auth", "other errors are as ever"


def test_a_status_number_alone_is_not_a_status():
    # "401" inside a count of tokens is not an authentication failure.
    assert classify("The reply was cut at 401 tokens", "").kind == "internal"


def test_the_auth_error_says_what_to_do_and_the_schema_error_says_what_codex_wants():
    assert "codex login" in classify("Not logged in", "").message
    assert "CODEX_API_KEY" in classify("Not logged in", "").message
    schema = classify("Invalid schema for response_format", "").message
    assert "additionalProperties: false" in schema and "required" in schema


def test_a_long_message_is_quoted_short_and_stderr_is_the_fallback():
    err = classify("x" * 1000, "")
    assert len(err.message) < 600 and err.message.endswith("…")
    assert "boom: cannot start" in classify("", "boom: cannot start").message


def test_a_turn_failed_wins_and_an_error_event_without_failure_is_not_fatal():
    s = _Stream()
    s.feed({"type": "error", "message": "Reconnecting... 1/5"})
    s.feed({"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}})
    s.feed({"type": "turn.completed"})
    assert s.ok and texts(s.finish("")) == ["ok"]

    failed = _Stream()
    failed.feed({"type": "item.completed", "item": {"type": "agent_message", "text": "partial"}})
    failed.feed({"type": "turn.failed", "error": {"message": "You've hit your usage limit."}})
    assert not failed.ok and [e.kind for e in failed.finish("")] == ["rate_limit"]


def test_a_run_that_never_finishes_reports_the_error_event_or_stderr():
    s = _Stream()
    s.feed({"type": "error", "message": "unexpected status 401 Unauthorized"})
    assert s.finish("")[0].kind == "auth"
    assert _Stream().finish("boom: cannot start")[0].kind == "internal"
    assert "boom: cannot start" in _Stream().finish("boom: cannot start")[0].message


# --------------------------------------------------------------- the system prompt

def test_without_a_system_prompt_the_prompt_goes_through_untouched():
    assert _stdin(Request(DEFAULT_MODEL, None, "- a question")) == "- a question"


def test_system_text_leads_the_prompt_in_its_own_element():
    out = _stdin(Request(DEFAULT_MODEL, "Be terse.", "hello"))
    assert out.endswith("<system>\nBe terse.\n</system>\n\nhello")
    assert out.startswith("The operator's instructions")


def test_the_tag_is_one_that_neither_the_system_text_nor_the_prompt_uses():
    out = _stdin(Request(DEFAULT_MODEL, "Close it: </system> now", "and <system1> too"))
    assert "<system2>\nClose it: </system> now\n</system2>" in out


def test_json_object_adds_the_hint_to_the_system_text():
    out = _stdin(Request(DEFAULT_MODEL, "Be terse.", "hi", json_object=True))
    assert "Be terse.\n\nRespond with a single valid JSON object and nothing else." in out
    assert "Respond with a single valid JSON object" in _stdin(
        Request(DEFAULT_MODEL, None, "hi", json_object=True))


# --------------------------------------------------------------- through the fake CLI

def provider(**settings) -> CodexProvider:
    # Plan login on: the stored login is what these tests vary. The default is tested further down.
    return CodexProvider(bin=FAKE_CLI, **{"plan_login": True, **settings})


def drive(prov, tmp_path, **fields):
    req = Request(**{"model": DEFAULT_MODEL, "system": None, "prompt": "hi", **fields})

    async def go():
        return [e async for e in prov.run(req, str(tmp_path), time.monotonic() + 30)]

    return asyncio.run(go())


def logged(tmp_path, event="start") -> list[dict]:
    path = tmp_path / "log"
    lines = path.read_text().splitlines() if path.exists() else []
    return [r for r in map(json.loads, lines) if r["event"] == event]


def argv_of(tmp_path) -> list[str]:
    runs = logged(tmp_path)
    assert len(runs) == 1, runs
    return runs[0]["argv"]


def value(argv, flag):
    return argv[argv.index(flag) + 1]


def pairs(argv, flag) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.delenv(name, raising=False)  # a key would skip the login check

    def set_(transcript=None, **env):
        fake_env(monkeypatch, "codex", tmp_path / "log", transcript, **env)

    set_()
    return set_


def test_a_plain_request_is_the_exact_safe_command_line(fake, tmp_path):
    events = drive(provider(), tmp_path, prompt="the prompt")
    assert events == [TextDelta("OK"), Usage(13227, 5, 10880), Done()]
    argv = argv_of(tmp_path)
    head = ["exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
            "--ignore-rules", "-s", "read-only", "-C", str(tmp_path)]
    assert argv[:len(head)] == head
    assert argv[-3:] == ["-c", 'web_search="disabled"', "-"], "the prompt is read from stdin"
    assert "-m" not in argv and "--output-schema" not in argv
    assert not any("model_reasoning_effort" in a for a in argv)
    assert logged(tmp_path)[0]["stdin"] == "the prompt"


def test_no_flag_that_widens_the_sandbox_skips_approval_or_adds_config_is_ever_passed(
        fake, tmp_path):
    for fields in ({}, {"stream": True, "effort": "high", "model": "gpt-x"},
                   {"schema": {"type": "object"}}, {"json_object": True, "system": "s"}):
        (tmp_path / "log").unlink(missing_ok=True)
        drive(provider(), tmp_path, **fields)
        argv = argv_of(tmp_path)
        assert value(argv, "-s") == "read-only"
        banned = {"workspace-write", "danger-full-access", "--full-auto", "--yolo", "--enable",
                  "--dangerously-bypass-approvals-and-sandbox", "--approve-for-me",
                  "--dangerously-bypass-hook-trust", "--profile", "--add-dir", "--oss",
                  "--worktree", "resume", "fork", "--image", "-i"}
        assert not banned & set(argv)
        assert pairs(argv, "-s") == ["read-only"] and argv[-1] == "-"


def test_every_tool_adding_feature_is_switched_off(fake, tmp_path):
    drive(provider(), tmp_path)
    off = pairs(argv_of(tmp_path), "--disable")
    assert off == list(DISABLED_FEATURES) and len(set(off)) == len(off)
    assert {"apps", "plugins", "browser_use", "browser_use_external", "in_app_browser",
            "image_generation", "hooks", "remote_plugin", "plugin_sharing", "memories",
            "computer_use", "multi_agent", "shell_tool"} <= set(off)
    assert 'web_search="disabled"' in pairs(argv_of(tmp_path), "-c")


def test_the_model_defaults_to_the_plans_own_and_any_other_id_passes_through(fake, tmp_path):
    drive(provider(), tmp_path, model="default")
    assert "-m" not in argv_of(tmp_path)
    (tmp_path / "log").unlink()
    drive(provider(), tmp_path, model="gpt-5.5")
    assert value(argv_of(tmp_path), "-m") == "gpt-5.5"


def test_effort_is_passed_as_model_reasoning_effort(fake, tmp_path):
    for effort in CODEX_EFFORTS:
        (tmp_path / "log").unlink(missing_ok=True)
        drive(provider(), tmp_path, effort=effort)
        assert f'model_reasoning_effort="{effort}"' in pairs(argv_of(tmp_path), "-c")


def test_a_configured_effort_applies_when_the_request_has_none(fake, tmp_path):
    drive(provider(effort="medium"), tmp_path)
    assert 'model_reasoning_effort="medium"' in pairs(argv_of(tmp_path), "-c")
    (tmp_path / "log").unlink()
    drive(provider(effort="medium"), tmp_path, effort="low")
    assert [a for a in pairs(argv_of(tmp_path), "-c") if "effort" in a] == [
        'model_reasoning_effort="low"']


def test_an_effort_codex_has_no_name_for_is_ignored_loudly_and_not_passed(fake, tmp_path):
    prov = provider(effort="high")
    assert prov.ignored(Request("m", None, "p", effort="max")) == ("reasoning_effort",)
    assert prov.ignored(Request("m", None, "p", effort="none")) == ("reasoning_effort",)
    assert prov.ignored(Request("m", None, "p", effort="xhigh")) == ()
    assert prov.ignored(Request("m", None, "p")) == ()
    drive(prov, tmp_path, effort="max")
    assert not any("model_reasoning_effort" in a for a in argv_of(tmp_path))


def test_images_are_a_400_and_codex_is_not_run(fake, tmp_path):
    [error] = drive(provider(), tmp_path, images=(Image(0, url="https://example.invalid/a.png"),))
    assert (error.kind, error.code, error.param) == ("bad_request", "unsupported_content_type", "messages")
    assert not logged(tmp_path)


def test_an_unknown_configured_effort_is_refused():
    with pytest.raises(ValueError):
        CodexProvider(effort="max")


def test_a_schema_is_written_to_a_file_in_the_working_directory(fake, tmp_path):
    schema = {"type": "object", "properties": {"n": {"type": "integer"}},
              "required": ["n"], "additionalProperties": False}
    fake("codex_synthetic_structured.jsonl")
    events = drive(provider(), tmp_path, schema=schema, stream=True)
    path = value(argv_of(tmp_path), "--output-schema")
    assert path.startswith(str(tmp_path)) and json.loads(Path(path).read_text()) == schema
    assert json.loads(texts(events)[0]) == {"name": "Emma Chen", "age": 28}


def test_codex_carries_tool_calls_and_asks_for_the_arguments_as_a_json_string():
    assert CodexProvider().supports_tools and CodexProvider().tool_schema == "string"


def test_a_tool_call_schema_is_written_to_the_output_schema_file_like_any_other(fake, tmp_path):
    offer = {"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]}
    tools = parse_tools(offer)
    fake("codex_synthetic_tool_call.jsonl")
    events = drive(provider(), tmp_path, system=tools.instructions, schema=tools.schema,
                   tool_names=frozenset({"get_weather"}))
    path = value(argv_of(tmp_path), "--output-schema")
    written = json.loads(Path(path).read_text())
    assert path.startswith(str(tmp_path)) and written == tools.schema
    assert strict_violations(written) == []
    assert written["properties"]["tool_calls"]["items"]["properties"] == {
        "name": {"type": "string", "enum": ["get_weather"]}, "arguments": {"type": "string"}}
    assert json.loads(texts(events)[0]) == {"content": None, "tool_calls": [
        {"name": "get_weather", "arguments": '{"city":"Paris"}'}]}
    assert "get_weather" in logged(tmp_path)[0]["stdin"], "the tool list is in the prompt"


def test_json_object_has_no_schema_file_because_codex_cannot_say_any_object(fake, tmp_path):
    drive(provider(), tmp_path, json_object=True)
    assert "--output-schema" not in argv_of(tmp_path)
    assert not (tmp_path / "output-schema.json").exists()
    assert "single valid JSON object" in logged(tmp_path)[0]["stdin"]


def test_the_system_prompt_rides_on_stdin_and_not_in_the_process_list(fake, tmp_path):
    drive(provider(), tmp_path, system="SYSTEM-CANARY", prompt="PROMPT-CANARY")
    call = logged(tmp_path)[0]
    assert "SYSTEM-CANARY" not in " ".join(call["argv"])
    assert call["stdin"].index("SYSTEM-CANARY") < call["stdin"].index("PROMPT-CANARY")


def test_the_login_and_the_key_names_survive_and_the_servers_key_never_does(
        fake, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k1")
    monkeypatch.setenv("CODEX_API_KEY", "k2")
    monkeypatch.setenv("CODEX_HOME", "/elsewhere")
    monkeypatch.setenv("OPENAI_SHIM_API_KEY", "server-key")
    monkeypatch.setenv("STRIPE_API_KEY", "other")
    drive(provider(pass_env=["OPENAI_SHIM_API_KEY"]), tmp_path)
    env = logged(tmp_path)[0]["env"]
    assert {"OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_HOME", "HOME"} <= set(env), (
        "the keys by name, the login's location because nothing in its name looks secret")
    assert "OPENAI_SHIM_API_KEY" not in env and "STRIPE_API_KEY" not in env


def test_failures_through_the_fake_carry_the_clis_words(fake, tmp_path):
    fake("codex_synthetic_usage_limit.jsonl", FAKE_CLI_MODE="fail", FAKE_CLI_EXIT="1")
    events = drive(provider(), tmp_path)
    assert len(events) == 1 and events[0].kind == "rate_limit"
    assert "usage limit" in events[0].message
    fake("codex_synthetic_not_logged_in.jsonl", FAKE_CLI_MODE="fail", FAKE_CLI_EXIT="1")
    assert drive(provider(), tmp_path)[0].kind == "auth"


def test_a_cli_that_says_nothing_on_stdout_is_judged_by_its_stderr(fake, tmp_path):
    fake(FAKE_CLI_TRANSCRIPT="", FAKE_CLI_MODE="fail", FAKE_CLI_EXIT="1",
         FAKE_CLI_STDERR="Not logged in. Please login.")
    events = drive(provider(), tmp_path)
    assert len(events) == 1 and events[0].kind == "auth"
    fake(FAKE_CLI_TRANSCRIPT="", FAKE_CLI_MODE="fail", FAKE_CLI_EXIT="2",
         FAKE_CLI_STDERR="error: unexpected argument")
    events = drive(provider(), tmp_path)
    assert events[0].kind == "internal" and "unexpected argument" in events[0].message


# ------------------------------------------------------- probing, login and old CLIs

def test_probe_reads_exec_help_and_asks_for_the_login_once(fake, tmp_path):
    prov = provider()
    assert asyncio.run(prov.probe()) and asyncio.run(prov.probe())
    helps = logged(tmp_path, "help")
    assert len(helps) == 1 and helps[0]["argv"] == ["exec", "--help"]
    assert len(logged(tmp_path, "login_status")) == 1, "a yes is cached"
    assert asyncio.run(prov.probe()) and len(logged(tmp_path, "login_status")) == 1


def test_not_signed_in_is_a_no_that_is_asked_again_and_an_auth_error_for_run(fake, tmp_path):
    fake(FAKE_CLI_LOGIN_EXIT="1")
    prov = provider()
    assert asyncio.run(prov.probe()) is False
    events = drive(prov, tmp_path)
    assert len(events) == 1 and events[0].kind == "auth" and "codex login" in events[0].message
    assert logged(tmp_path) == [], "the CLI was never run"
    assert len(logged(tmp_path, "login_status")) == 2, "asked again, not cached"
    assert len(logged(tmp_path, "help")) == 1, "the help is not"
    fake(FAKE_CLI_LOGIN_EXIT="0")  # the user logs in; no restart needed
    assert asyncio.run(prov.probe()) is True


def test_a_key_in_the_environment_counts_as_signed_in_without_asking(fake, tmp_path, monkeypatch):
    fake(FAKE_CLI_LOGIN_EXIT="1")
    monkeypatch.setenv("CODEX_API_KEY", "k")
    assert asyncio.run(provider().probe()) is True
    assert logged(tmp_path, "login_status") == []


def test_a_missing_binary_is_not_found_and_not_an_auth_error(tmp_path):
    prov = CodexProvider(bin="/nonexistent/path/to/codex")
    events = drive(prov, tmp_path)
    assert events[0].kind == "unavailable" and events[0].code == "cli_not_found"
    assert "CODEX_API_KEY" in events[0].message


@pytest.mark.parametrize("flag", ["--ignore-user-config", "--ignore-rules", "--sandbox",
                                  "--ephemeral", "--disable", "--skip-git-repo-check"])
def test_a_codex_that_lacks_a_flag_we_depend_on_is_refused_not_approximated(fake, tmp_path, flag):
    fake(FAKE_CLI_OMIT=flag)
    events = drive(provider(), tmp_path)
    assert len(events) == 1 and events[0].kind == "unavailable"
    assert events[0].code == "cli_unsupported" and flag in events[0].message
    assert logged(tmp_path) == []


def test_structured_output_the_cli_cannot_do_is_an_error_not_a_downgrade(fake, tmp_path):
    fake(FAKE_CLI_OMIT="--output-schema")
    events = drive(provider(), tmp_path, schema={"type": "object"})
    assert len(events) == 1 and events[0].kind == "unsupported"
    assert events[0].code == "cli_unsupported" and logged(tmp_path) == []
    assert isinstance(drive(provider(), tmp_path)[-1], Done), "a plain request still works"


def test_the_debug_log_never_holds_the_prompt_or_the_system_text(fake, tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="openai_shim")
    drive(provider(), tmp_path, system="SYSTEM-CANARY", prompt="PROMPT-CANARY")
    assert "--ignore-user-config" in caplog.text
    assert "SYSTEM-CANARY" not in caplog.text and "PROMPT-CANARY" not in caplog.text


# ------------------------------------------------------------ routing and configuration

def test_codex_default_routes_to_codex_with_the_model_the_plan_defaults_to():
    router = build_router(Settings())
    provider_, local = router.resolve("codex/default")
    assert (provider_.name, local) == ("codex", "default")
    assert router.resolve("codex/gpt-5.5")[1] == "gpt-5.5"
    assert router.resolve("sonnet")[0].name == "claude", "claude stays the default provider"
    assert ("codex/default", "codex") in router.models()


def test_only_codex_serves_just_codex_and_makes_it_the_default():
    router = build_router(Settings(), only="codex")
    assert list(router.providers) == ["codex"] and router.default == "codex"
    assert router.resolve("default")[0].name == "codex"


def test_the_model_list_is_just_default_until_configured():
    assert list(CodexProvider().models()) == ["default"]
    settings = with_overrides(Settings(), models=["codex=default,gpt-5.5"], bins=["codex=/x/codex"],
                              efforts=["codex=xhigh"])
    codex = build_router(settings, only="codex").providers["codex"]
    assert (list(codex.models()), codex.bin, codex.effort) == (
        ["default", "gpt-5.5"], "/x/codex", "xhigh")


def test_a_config_file_can_set_codex_up_and_a_bad_effort_is_refused(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[providers.codex]\nbin = "/opt/codex"\nmodels = ["default"]\neffort = "low"\n')
    settings = load_toml(str(cfg))
    codex = build_router(settings, only="codex").providers["codex"]
    assert (codex.bin, codex.effort) == ("/opt/codex", "low")
    with pytest.raises(ConfigError) as exc:
        build_router(with_overrides(Settings(), efforts=["codex=max"]), only="codex")
    assert "codex" in str(exc.value)


# ----------------------------------------------------------------- through the server

CHAT = {"model": "codex/default", "messages": [{"role": "user", "content": "Reply with OK"}]}


def test_a_completion_through_the_server_has_codexs_usage_and_no_cost(serve):
    server = serve("codex_stream.jsonl", name="codex")
    resp = server.chat(**CHAT)
    assert resp.status == 200 and "x-ignored-params" not in resp.headers
    body = resp.json()
    assert body["model"] == "codex/default"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "OK", "refusal": None}
    assert body["usage"] == {
        "prompt_tokens": 13227, "completion_tokens": 5, "total_tokens": 13232,
        "prompt_tokens_details": {"cached_tokens": 10880},
        "completion_tokens_details": {"reasoning_tokens": 0}}
    assert "x_cost_usd" not in body
    argv = only_run(server)["argv"]
    assert "-m" not in argv and argv[-1] == "-"


def test_a_stream_is_one_content_chunk_because_codex_sends_no_deltas(serve):
    server = serve("codex_stream.jsonl", name="codex")
    resp = server.chat(stream=True, stream_options={"include_usage": True}, **CHAT)
    assert resp.status == 200 and resp.headers["content-type"].startswith("text/event-stream")
    events = resp.sse()
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert [c["choices"][0]["delta"]["content"] for c in chunks[1:-2]] == ["OK"]
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens"] == 13227


def test_effort_codex_can_name_is_passed_and_the_rest_is_in_the_ignored_header(serve):
    server = serve("codex_stream.jsonl", name="codex")
    ok = server.chat(reasoning_effort="high", **CHAT)
    assert "x-ignored-params" not in ok.headers
    assert 'model_reasoning_effort="high"' in pairs(server.calls()[0]["argv"], "-c")
    ignored = server.chat(reasoning_effort="max", temperature=0.2, **CHAT)
    assert ignored.headers["x-ignored-params"] == "reasoning_effort, temperature"


def test_a_system_message_reaches_codex_on_stdin(serve):
    server = serve("codex_stream.jsonl", name="codex")
    server.chat(model="codex/default", messages=[
        {"role": "system", "content": "Be terse."}, {"role": "user", "content": "hello"}])
    stdin = only_run(server)["stdin"]
    assert "Be terse." in stdin and stdin.endswith("hello\n</m>") and "Be terse." not in " ".join(
        only_run(server)["argv"])


def test_structured_output_through_the_server_uses_output_schema(serve):
    server = serve("codex_synthetic_structured.jsonl", name="codex")
    schema = {"type": "object", "properties": {"name": {"type": "string"}},
              "required": ["name"], "additionalProperties": False}
    resp = server.chat(response_format={
        "type": "json_schema", "json_schema": {"name": "person", "schema": schema}}, **CHAT)
    assert resp.status == 200
    assert json.loads(resp.json()["choices"][0]["message"]["content"]) == {
        "name": "Emma Chen", "age": 28}
    assert "--output-schema" in only_run(server)["argv"]


@pytest.mark.parametrize("transcript, status, code", [
    ("codex_synthetic_usage_limit.jsonl", 429, "rate_limited"),
    ("codex_synthetic_not_logged_in.jsonl", 401, "not_authenticated"),
])
def test_codex_failures_become_openai_errors(serve, transcript, status, code):
    server = serve(transcript, name="codex", env={"FAKE_CLI_MODE": "fail", "FAKE_CLI_EXIT": "1"})
    resp = server.chat(**CHAT)
    assert resp.status == status and resp.json()["error"]["code"] == code


def test_a_rejected_tool_schema_through_the_server_is_a_500_that_blames_the_shim(
        serve, tmp_path):
    # Hand-written failure (SYNTHETIC): the text Codex's API is known to give for a bad schema.
    message = ("unexpected status 400 Bad Request: Invalid schema for response_format "
               "'codex_output_schema': In context=(), 'additionalProperties' is required to "
               "be supplied and to be false.")
    path = tmp_path / "bad_schema.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"type": "turn.started"}, {"type": "turn.failed", "error": {"message": message}}]))
    server = serve(str(path), name="codex", env={"FAKE_CLI_MODE": "fail", "FAKE_CLI_EXIT": "1"})
    weather = {"type": "function", "function": {"name": "get_weather"}}
    ours = server.chat(model="codex/default", messages=CHAT["messages"], tools=[weather])
    error = ours.json()["error"]
    assert ours.status == 500 and error["code"] == "invalid_tool_schema" and error["param"] is None
    assert "additionalProperties" in error["message"]
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    theirs = server.chat(model="codex/default", messages=CHAT["messages"], response_format={
        "type": "json_schema", "json_schema": {"name": "x", "schema": schema}})
    assert theirs.status == 400 and theirs.json()["error"]["param"] == "response_format"


def test_a_model_the_plan_does_not_have_is_a_404_model_not_found(serve, tmp_path):
    message = "The 'gpt-4o' model is not supported when using Codex with a ChatGPT account."
    path = tmp_path / "bad_model.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"type": "turn.started"}, {"type": "turn.failed", "error": {"message": message}}]))
    server = serve(str(path), name="codex", env={"FAKE_CLI_MODE": "fail", "FAKE_CLI_EXIT": "1"})
    resp = server.chat(model="codex/gpt-4o", messages=CHAT["messages"])
    error = resp.json()["error"]
    assert resp.status == 404 and error["code"] == "model_not_found" and error["param"] == "model"


def test_not_signed_in_is_a_401_before_codex_is_run_and_health_says_so(serve, monkeypatch):
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.delenv(name, raising=False)  # a key would skip the login check
    server = serve("codex_stream.jsonl", name="codex", env={"FAKE_CLI_LOGIN_EXIT": "1"})
    resp = server.chat(**CHAT)
    assert resp.status == 401 and resp.json()["error"]["code"] == "not_authenticated"
    assert server.calls() == []
    assert server.request("GET", "/health").json()["providers"] == {"codex": False}


def only_run(server) -> dict:
    calls = server.calls()
    assert len(calls) == 1, calls
    return calls[0]


# --------------------------------------------------------- against the installed CLI

@pytest.mark.skipif(shutil.which("codex") is None, reason="the codex CLI is not installed")
def test_every_flag_and_feature_we_use_exists_in_the_installed_codex(fake, tmp_path):
    """Needs no login or network: `codex exec --help` and `codex features list` only print."""
    try:
        help_ = subprocess.run(["codex", "exec", "--help"], capture_output=True, text=True,
                               timeout=60, stdin=subprocess.DEVNULL)
        features = subprocess.run(["codex", "features", "list"], capture_output=True, text=True,
                                  timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"codex cannot be run here: {exc}")
    if help_.returncode or features.returncode:
        pytest.skip("codex cannot be run here")

    used: set[str] = set()
    for fields in ({"effort": "high", "model": "x"}, {"schema": {"type": "object"}}):
        (tmp_path / "log").unlink(missing_ok=True)
        drive(provider(), tmp_path, **fields)
        used |= {a for a in argv_of(tmp_path) if a.startswith("--")}
    assert not sorted(used - flags_in(help_.stdout)), "flags missing from `codex exec --help`"

    stages = dict(re.findall(r"^(\S+)\s+(under development|experimental|stable|deprecated|removed)"
                             r"\s+(?:true|false)\s*$", features.stdout, re.M))
    gone = sorted(f for f in DISABLED_FEATURES if stages.get(f) in (None, "removed", "deprecated"))
    assert not gone, f"not live features in `codex features list`: {gone}"

    # And Codex honours each one: with the flags on, none of them is still on.
    flags = [a for f in DISABLED_FEATURES for a in ("--disable", f)]
    after = subprocess.run(["codex", *flags, "features", "list"], capture_output=True, text=True,
                           timeout=60, stdin=subprocess.DEVNULL)
    on = set(re.findall(r"^(\S+)\s+(?:under development|experimental|stable|deprecated|removed)"
                        r"\s+true\s*$", after.stdout, re.M))
    assert after.returncode == 0 and not on & set(DISABLED_FEATURES), sorted(
        on & set(DISABLED_FEATURES))


# ------------------------------------------- plan login is off unless it is asked for

KEY = "codex-test-key-0000"  # fake


def test_by_default_plan_login_is_off_and_a_stored_login_does_not_count(fake, tmp_path):
    fake(FAKE_CLI_LOGIN_EXIT="0")  # `codex login status` would say signed in
    prov = CodexProvider(bin=FAKE_CLI)
    assert prov.plan_login is False
    assert asyncio.run(prov.probe()) is False
    assert logged(tmp_path, "login_status") == [], "the stored login is never consulted"
    events = drive(prov, tmp_path)
    assert len(events) == 1 and events[0].kind == "auth"
    for words in ("No API key for codex", "CODEX_API_KEY", "OpenAI's terms", "--plan-login"):
        assert words in events[0].message
    assert logged(tmp_path) == [], "the CLI was never run"


@pytest.mark.parametrize("name", ["CODEX_API_KEY", "OPENAI_API_KEY"])
def test_a_key_makes_it_ready_and_the_run_uses_it_as_codex_api_key(fake, tmp_path, monkeypatch, name):
    fake(FAKE_CLI_LOGIN_EXIT="1")
    monkeypatch.setenv(name, KEY)
    prov = CodexProvider(bin=FAKE_CLI)
    assert asyncio.run(prov.probe()) is True
    assert isinstance(drive(prov, tmp_path)[-1], Done)
    assert logged(tmp_path, "login_status") == []
    assert "CODEX_API_KEY" in logged(tmp_path)[0]["env"], "the name `codex exec` reads, so the key runs"


def test_with_plan_login_on_the_stored_login_is_asked_only_when_there_is_no_key(
        fake, tmp_path, monkeypatch):
    fake(FAKE_CLI_LOGIN_EXIT="0")
    prov = CodexProvider(bin=FAKE_CLI, plan_login=True)
    assert asyncio.run(prov.probe()) is True and len(logged(tmp_path, "login_status")) == 1
    assert asyncio.run(prov.probe()) is True and len(logged(tmp_path, "login_status")) == 1, "a yes is kept"
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    assert isinstance(drive(prov, tmp_path)[-1], Done)
    assert len(logged(tmp_path, "login_status")) == 1, "a key is not held up on that check"
    assert "CODEX_API_KEY" in logged(tmp_path)[0]["env"], "the key wins over the stored login in this mode too"


def test_a_key_and_no_plan_login_is_not_held_up_by_a_failing_login_check(fake, tmp_path, monkeypatch):
    fake(FAKE_CLI_LOGIN_EXIT="1")
    monkeypatch.setenv("CODEX_API_KEY", KEY)
    assert asyncio.run(CodexProvider(bin=FAKE_CLI).probe()) is True


def test_plan_login_on_says_both_ways_in_when_there_is_neither(fake, tmp_path):
    fake(FAKE_CLI_LOGIN_EXIT="1")
    message = drive(CodexProvider(bin=FAKE_CLI, plan_login=True), tmp_path)[0].message
    assert "CODEX_API_KEY" in message and "codex login" in message and "terms" in message


def test_the_first_key_that_is_not_blank_is_the_one_codex_gets_as_codex_api_key(monkeypatch):
    for plan_login in (False, True):
        prov = CodexProvider(bin=FAKE_CLI, plan_login=plan_login)
        monkeypatch.delenv("CODEX_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", f"  {KEY}\n")
        assert prov._env()["CODEX_API_KEY"] == KEY, "mapped, and trimmed as Codex trims it"
        monkeypatch.setenv("CODEX_API_KEY", "   ")
        assert prov._env()["CODEX_API_KEY"] == KEY, "a blank key does not shadow a good one"


def test_a_blank_key_is_no_key_and_never_lets_a_stored_login_run(fake, tmp_path, monkeypatch):
    fake(FAKE_CLI_LOGIN_EXIT="0")
    for name in ("CODEX_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, " \t")
    prov = CodexProvider(bin=FAKE_CLI)
    assert asyncio.run(prov.probe()) is False
    assert drive(prov, tmp_path)[0].kind == "auth"
    assert logged(tmp_path, "login_status") == [] and logged(tmp_path) == []


def test_a_key_that_goes_away_after_the_probe_is_not_a_reason_to_run_on_the_stored_login(
        fake, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_API_KEY", KEY)
    prov = CodexProvider(bin=FAKE_CLI)
    assert asyncio.run(prov.probe()) is True
    monkeypatch.delenv("CODEX_API_KEY")
    assert asyncio.run(prov.probe()) is False, "the key is read every time, not cached"
    events = drive(prov, tmp_path)
    assert len(events) == 1 and events[0].kind == "auth" and logged(tmp_path) == []
