"""The Claude provider: stream parsing on recorded output, error classes, and flag handling."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import time
import uuid

import pytest

from openai_shim.native import HISTORY_NOTE, ToolRequest, definitions
from openai_shim.providers.base import (
    ContentDelta,
    Done,
    Error,
    Image,
    Request,
    TextDelta,
    ToolUse,
    Usage,
)
from openai_shim.providers.claude import (
    BRIDGE,
    MAX_SCHEMA_BYTES,
    PREFIX,
    ClaudeProvider,
    _Stream,
    classify,
    cli_names,
    workspace,
)
from openai_shim.tools import parse_tools
from openai_shim.wire import render_prompt

from .conftest import records
from .kit import CASES, FAKE_CLI, fake_env


def stream(name: str, *, live=True, structured=False, stderr="") -> tuple[list, list]:
    """(events while reading, closing events) for a recorded transcript."""
    s = _Stream(live=live, structured=structured)
    during = [d for r in records(name) for d in s.feed(r)]
    return during, s.finish(stderr)


def texts(events) -> list[str]:
    return [e.text for e in events if isinstance(e, TextDelta)]


# ------------------------------------------------------------------ deltas and dedupe

def test_deltas_go_out_as_they_arrive_and_the_full_text_is_not_sent_again():
    during, closing = stream("chat_streamed.jsonl")
    assert texts(during) == ["Hel", "lo ", "there"]
    assert texts(closing) == [] and isinstance(closing[-1], Done)


def test_a_real_partial_run_yields_one_delta_and_ignores_thinking():
    during, closing = stream("chat_streamed_real.jsonl")
    assert texts(during) == ["OK"] and texts(closing) == []


def test_without_partial_messages_each_assistant_record_is_the_stream_once():
    during, closing = stream("claude_stream.jsonl")
    assert texts(during) == ["OK"] and texts(closing) == []


def test_a_request_that_is_not_streaming_gets_the_final_text_once_at_the_end():
    during, closing = stream("chat_streamed.jsonl", live=False)
    assert during == [] and texts(closing) == ["Hello there"]


def test_a_subagents_words_are_not_the_answer():
    s = _Stream(live=True, structured=False)
    delta = {"type": "stream_event", "parent_tool_use_id": "toolu_1",
             "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "x"}}}
    assistant = {"type": "assistant", "parent_tool_use_id": "toolu_1",
                 "message": {"content": [{"type": "text", "text": "x"}]}}
    assert s.feed(delta) == [] and s.feed(assistant) == []


@pytest.mark.parametrize("record", [
    {"type": "stream_event"},
    {"type": "stream_event", "event": {"type": "content_block_delta", "delta": None}},
    {"type": "stream_event", "event": {"type": "content_block_delta",
                                       "delta": {"type": "text_delta", "text": ""}}},
    {"type": "assistant", "message": None},
])
def test_malformed_or_irrelevant_records_are_skipped(record):
    assert _Stream(live=True, structured=False).feed(record) == []


# ------------------------------------------------------------------ structured output

def test_a_structured_answer_is_sent_whole_from_the_result():
    during, closing = stream("chat_structured.jsonl", live=False, structured=True)
    assert during == []
    assert texts(closing) == ['{"name": "Emma Chen", "age": 28}']


def test_a_structured_result_with_no_text_is_still_an_answer():
    s = _Stream(live=False, structured=True)
    for r in records("chat_structured.jsonl")[:-1]:
        s.feed(r)
    s.feed({**records("chat_structured.jsonl")[-1], "result": ""})
    assert texts(s.finish("")) == ['{"name": "Emma Chen", "age": 28}']


# --------------------------------------------------------------------------- usage

def test_usage_is_read_from_model_usage_and_prompt_tokens_include_cached_ones():
    _, closing = stream("claude_stream.jsonl")
    usage = next(e for e in closing if isinstance(e, Usage))
    assert usage.prompt_tokens == 531 + 20000 + 7000
    assert usage.completion_tokens == 81
    assert usage.cached_tokens == 20000
    assert usage.cost_usd == pytest.approx(0.0173709)


def test_usage_covers_the_work_that_never_appears_as_a_turn():
    # The one streamed turn says 10 in / 4 out; the CLI charged for far more.
    _, closing = stream("claude_stream_unattributed.jsonl")
    usage = next(e for e in closing if isinstance(e, Usage))
    assert (usage.prompt_tokens, usage.completion_tokens) == (912 + 31733, 156)
    assert usage.cost_usd == pytest.approx(0.065158)


def test_usage_sums_every_model_the_run_used():
    s = _Stream(live=False, structured=False)
    s.feed({"type": "result", "subtype": "success", "result": "x", "modelUsage": {
        "a": {"inputTokens": 1, "outputTokens": 2, "cacheReadInputTokens": 3,
              "cacheCreationInputTokens": 4, "costUSD": 0.5},
        "b": {"inputTokens": 10, "outputTokens": 20, "costUSD": 0.25}}})
    usage = next(e for e in s.finish("") if isinstance(e, Usage))
    assert usage == Usage(1 + 3 + 4 + 10, 22, 3, 0.75)


def test_thinking_tokens_are_reported_as_reasoning_tokens():
    s = _Stream(live=False, structured=False)
    s.feed({"type": "result", "subtype": "success", "result": "x", "modelUsage": {
        "a": {"inputTokens": 251, "outputTokens": 492, "thinkingTokens": 460}}})
    usage = next(e for e in s.finish("") if isinstance(e, Usage))
    assert (usage.completion_tokens, usage.reasoning_tokens) == (492, 460)


def test_no_reported_cost_means_none_rather_than_zero():
    s = _Stream(live=False, structured=False)
    s.feed({"type": "result", "subtype": "success", "result": "x",
            "modelUsage": {"a": {"inputTokens": 1, "outputTokens": 2}}})
    usage = next(e for e in s.finish("") if isinstance(e, Usage))
    assert usage.cost_usd is None


def test_a_result_without_model_usage_has_no_usage_event():
    s = _Stream(live=False, structured=False)
    s.feed({"type": "result", "subtype": "success", "result": "x", "modelUsage": {}})
    assert [type(e) for e in s.finish("")] == [TextDelta, Done]


# ----------------------------------------------------------------------- failures

@pytest.mark.parametrize("transcript, kind, code, mentions", [
    ("error_not_logged_in.jsonl", "auth", None, "/login"),
    ("error_rate_limited.jsonl", "rate_limit", None, "limit"),
    ("error_bad_model.jsonl", "bad_request", "model_not_found", "model"),
])
def test_recorded_failures_become_the_right_error(transcript, kind, code, mentions):
    _, closing = stream(transcript)
    assert len(closing) == 1 and isinstance(closing[0], Error)
    assert (closing[0].kind, closing[0].code) == (kind, code)
    assert mentions in closing[0].message


@pytest.mark.parametrize("output, api_status, stderr, limited, kind, code", [
    ("Not logged in · Please run /login", None, "", False, "auth", None),
    ("Claude AI usage limit reached|1900000000", 429, "", False, "rate_limit", None),
    ("stopped", None, "", True, "rate_limit", None),
    ("x", 401, "", False, "auth", None),
    ("There's an issue with the selected model (x). It may not exist", None, "", False,
     "bad_request", "model_not_found"),
    ("", 404, "", False, "bad_request", "model_not_found"),
    ("Prompt is too long", None, "", False, "bad_request", "context_length_exceeded"),
    ("overloaded_error", None, "", False, "unavailable", "upstream_unavailable"),
    ("something odd", None, "", False, "internal", "cli_error"),
])
def test_failures_are_classified_from_what_the_cli_said(
        output, api_status, stderr, limited, kind, code):
    err = classify(output, api_status, stderr, limited)
    assert (err.kind, err.code) == (kind, code) and err.message


def test_the_auth_error_says_what_to_do():
    message = classify("Not logged in", None, "").message
    assert "/login" in message and "ANTHROPIC_API_KEY" in message


def test_a_failing_result_is_an_error_even_when_the_assistant_had_spoken():
    s = _Stream(live=False, structured=False)
    s.feed({"type": "assistant", "message": {"content": [{"type": "text", "text": "partial"}]}})
    s.feed({"type": "result", "subtype": "error_during_execution", "is_error": True,
            "result": "", "api_error_status": 529})
    assert s.failed
    closing = s.finish("")
    assert [e.kind for e in closing] == ["unavailable"]


def test_a_successful_result_with_nothing_to_say_is_an_error():
    s = _Stream(live=False, structured=False)
    s.feed({"type": "result", "subtype": "success", "result": "", "modelUsage": {}})
    closing = s.finish("")
    assert len(closing) == 1 and closing[0].kind == "internal" and closing[0].code == "empty_reply"


def test_an_empty_result_does_not_erase_what_the_assistant_said():
    s = _Stream(live=False, structured=False)
    s.feed({"type": "assistant", "message": {"content": [{"type": "text", "text": "the answer"}]}})
    s.feed({"type": "result", "subtype": "success", "result": "", "modelUsage": {}})
    assert texts(s.finish("")) == ["the answer"]


def test_a_run_with_no_result_reports_what_stderr_said():
    s = _Stream(live=False, structured=False)
    assert s.failed
    closing = s.finish("boom: cannot start")
    assert closing[0].kind == "internal" and "boom: cannot start" in closing[0].message


def test_a_throttle_blocks_but_a_warning_does_not():
    warned, blocked = _Stream(True, False), _Stream(True, False)
    warned.feed({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed_warning"}})
    blocked.feed({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}})
    assert (warned.limited, blocked.limited) == (False, True)


# --------------------------------------------------------------- through the fake CLI

def provider(**settings) -> ClaudeProvider:
    # Plan login on: the fake CLI has no API key to find. The default is tested at the end of this file.
    return ClaudeProvider(bin=FAKE_CLI, **{"plan_login": True, **settings})


def drive(prov, tmp_path, **fields):
    kind = ToolRequest if "tools" in fields else Request
    req = kind(**{"model": "haiku", "system": None, "prompt": "hi", **fields})

    async def go():
        return [e async for e in prov.run(req, str(tmp_path), time.monotonic() + 30)]

    return asyncio.run(go())


def starts(tmp_path) -> list[dict]:
    """The runs the fake CLI saw (its --help probes are not runs)."""
    path = tmp_path / "log"
    lines = path.read_text().splitlines() if path.exists() else []
    return [r for r in map(json.loads, lines) if r["event"] == "start"]


def argv_of(tmp_path) -> list[str]:
    return starts(tmp_path)[0]["argv"]


def system_prompt(tmp_path) -> str:
    """What the fake CLI read from the file named by --system-prompt-file."""
    return starts(tmp_path)[0]["system_prompt"]


def value(argv, flag):
    return argv[argv.index(flag) + 1]


# The flags a tools run adds, listed or merely accepted as by the real CLI. Set here as well as in
# kit.CASES, so these tests stand alone.
LISTED, ACCEPTED = "--mcp-config", "--allowed-tools"


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))  # where the workspace is made

    def set_(transcript=None, **env):
        env.setdefault("FAKE_CLI_FLAGS", ",".join({*CASES["claude"].flags, LISTED}))
        env.setdefault("FAKE_CLI_HIDDEN", ",".join({*CASES["claude"].hidden, ACCEPTED}))
        fake_env(monkeypatch, "claude", tmp_path / "log", transcript, **env)

    set_()
    return set_


def test_a_plain_request_is_a_plain_model(fake, tmp_path):
    drive(provider(), tmp_path, system="Be terse.")
    argv = argv_of(tmp_path)
    assert argv[:3] == ["-p", "--model", "haiku"]
    assert value(argv, "--model") == "haiku"
    assert value(argv, "--tools") == "", "built-in tools are off"
    assert value(argv, "--max-turns") == "1"
    assert "--system-prompt" not in argv and "Be terse." not in argv, "the text is not in argv"
    assert system_prompt(tmp_path) == "Be terse."
    assert value(argv, "--output-format") == "stream-json"
    assert value(argv, "--setting-sources") == "project"
    assert {"--strict-mcp-config", "--disable-slash-commands", "--safe-mode",
            "--no-session-persistence", "--verbose"} <= set(argv)
    assert not {"--include-partial-messages", "--effort", "--json-schema"} & set(argv)
    (tmp_path / "log").unlink()
    drive(provider(), tmp_path)
    assert system_prompt(tmp_path) == "You are a helpful assistant."


def test_streaming_asks_for_partial_messages(fake, tmp_path):
    drive(provider(), tmp_path, stream=True)
    assert "--include-partial-messages" in argv_of(tmp_path)


def test_effort_is_passed_and_minimal_is_the_clis_low(fake, tmp_path):
    drive(provider(), tmp_path, effort="high")
    assert value(argv_of(tmp_path), "--effort") == "high"
    (tmp_path / "log").unlink()
    drive(provider(), tmp_path, effort="minimal")
    assert value(argv_of(tmp_path), "--effort") == "low"


def test_a_configured_effort_applies_when_the_request_has_none(fake, tmp_path):
    drive(provider(effort="medium"), tmp_path)
    assert value(argv_of(tmp_path), "--effort") == "medium"
    (tmp_path / "log").unlink()
    drive(provider(effort="medium"), tmp_path, effort="max")
    assert value(argv_of(tmp_path), "--effort") == "max"


def test_effort_none_turns_thinking_off_and_passes_no_effort(fake, tmp_path):
    for prov, effort in ((provider(), "none"), (provider(effort="none"), None)):
        drive(prov, tmp_path, effort=effort)
        [run] = starts(tmp_path)
        assert "--effort" not in run["argv"] and "MAX_THINKING_TOKENS" in run["env"]
        assert prov.ignored(Request("m", None, "p", effort=effort)) == ()
        (tmp_path / "log").unlink()
    drive(provider(effort="none"), tmp_path, effort="high")
    [run] = starts(tmp_path)
    assert value(run["argv"], "--effort") == "high" and "MAX_THINKING_TOKENS" not in run["env"]


def test_claude_takes_the_clients_tools_as_tools():
    assert ClaudeProvider().supports_tools and ClaudeProvider().tool_schema == "native"


def test_an_unknown_configured_effort_is_refused():
    with pytest.raises(ValueError):
        ClaudeProvider(effort="ludicrous")


def test_a_schema_is_passed_through_and_needs_a_second_turn(fake, tmp_path):
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
    drive(provider(), tmp_path, schema=schema, stream=True)
    argv = argv_of(tmp_path)
    assert json.loads(value(argv, "--json-schema")) == schema
    assert "--max-turns" not in argv
    assert "--include-partial-messages" not in argv, "a structured answer is sent whole"


def test_json_object_asks_for_an_object_and_says_so_in_the_system_prompt(fake, tmp_path):
    drive(provider(), tmp_path, json_object=True, system="Be terse.")
    argv = argv_of(tmp_path)
    assert json.loads(value(argv, "--json-schema")) == {"type": "object"}
    assert system_prompt(tmp_path) == (
        "Be terse.\n\nRespond with a single valid JSON object and nothing else.")


def test_the_events_through_the_fake_match_the_recording(fake, tmp_path):
    fake("chat_streamed.jsonl")
    events = drive(provider(), tmp_path, stream=True)
    assert [type(e) for e in events] == [TextDelta] * 3 + [Usage, Done]
    assert events[3] == Usage(12, 3, 0, 2.7e-05)


def test_a_failing_run_is_an_error_event_with_the_clis_words(fake, tmp_path):
    fake("error_not_logged_in.jsonl", FAKE_CLI_MODE="fail", FAKE_CLI_EXIT="1")
    events = drive(provider(), tmp_path)
    assert len(events) == 1 and events[0].kind == "auth" and "/login" in events[0].message


# ------------------------------------------------------------ older and absent CLIs

def test_flags_an_older_cli_lacks_are_left_off(fake, tmp_path):
    fake(FAKE_CLI_OMIT="--safe-mode,--no-session-persistence,--include-partial-messages,--effort")
    events = drive(provider(), tmp_path, stream=True, effort="high")
    argv = argv_of(tmp_path)
    assert isinstance(events[-1], Done)
    assert not {"--safe-mode", "--no-session-persistence", "--include-partial-messages",
                "--effort"} & set(argv)
    assert value(argv, "--tools") == "" and value(argv, "--max-turns") == "1"


def test_a_missing_effort_flag_is_named_as_an_ignored_parameter(fake, tmp_path):
    fake(FAKE_CLI_OMIT="--effort")
    prov = provider()
    asyncio.run(prov.probe())
    assert prov.ignored(Request("m", None, "p", effort="high")) == ("reasoning_effort",)
    assert prov.ignored(Request("m", None, "p")) == ()
    fake(FAKE_CLI_OMIT="")
    present = provider()
    asyncio.run(present.probe())
    assert present.ignored(Request("m", None, "p", effort="high")) == ()


def test_structured_output_the_cli_cannot_do_is_an_error_not_a_downgrade(fake, tmp_path):
    fake(FAKE_CLI_OMIT="--json-schema")
    events = drive(provider(), tmp_path, json_object=True)
    assert len(events) == 1 and events[0].kind == "unsupported"
    assert events[0].code == "cli_unsupported"
    assert starts(tmp_path) == [], "the CLI was never started"


def test_a_cli_without_tools_flag_cannot_be_run_as_a_plain_model(fake, tmp_path):
    fake(FAKE_CLI_OMIT="--tools")
    events = drive(provider(), tmp_path)
    assert events[0].kind == "unavailable" and "--tools" in events[0].message
    assert starts(tmp_path) == []


def test_max_turns_is_never_gated_on_the_help_listing(fake, tmp_path):
    # The real CLI accepts --max-turns but does not list it; only --tools gates the run.
    assert "--max-turns" not in CASES["claude"].flags
    assert isinstance(drive(provider(), tmp_path)[-1], Done)


def test_a_huge_system_prompt_goes_in_a_file_not_in_argv(fake, tmp_path):
    # One argument over 128 KiB fails on Linux with E2BIG, and argv shows in `ps`.
    big = "é" * 400_000
    events = drive(provider(), tmp_path, system=big)
    assert isinstance(events[-1], Done)
    argv = argv_of(tmp_path)
    assert value(argv, "--system-prompt-file") == str(tmp_path / "system-prompt.txt")
    assert "--system-prompt" not in argv and max(map(len, argv)) < 1000
    assert system_prompt(tmp_path) == big


def test_a_system_prompt_that_cannot_be_written_is_an_internal_error(fake, tmp_path):
    events = drive(provider(), tmp_path / "missing" / "dir")
    assert len(events) == 1 and events[0].kind == "internal"
    assert "system prompt" in events[0].message and starts(tmp_path) == []


def test_a_schema_too_big_for_one_argument_is_a_400_before_the_cli_starts(fake, tmp_path):
    schema = {"type": "object", "description": "x" * MAX_SCHEMA_BYTES}
    events = drive(provider(), tmp_path, schema=schema)
    assert len(events) == 1 and isinstance(events[0], Error)
    assert (events[0].kind, events[0].code, events[0].param) == (
        "bad_request", "context_length_exceeded", "response_format")
    assert "smaller response_format schema" in events[0].message
    assert starts(tmp_path) == []
    just_fits = {"type": "object", "description": "x" * (MAX_SCHEMA_BYTES - 100)}
    assert isinstance(drive(provider(), tmp_path, schema=just_fits)[-1], Done)


def test_the_debug_log_hides_the_system_prompt_and_schema(fake, tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="openai_shim")
    drive(provider(), tmp_path, system="SYSTEM-CANARY", prompt="PROMPT-CANARY",
          schema={"type": "object", "title": "SCHEMA-CANARY"})
    assert "--model" in caplog.text
    for secret in ("SYSTEM-CANARY", "PROMPT-CANARY", "SCHEMA-CANARY"):
        assert secret not in caplog.text


# ------------------------------------------------------- against the installed CLI

@pytest.mark.skipif(shutil.which("claude") is None, reason="the claude CLI is not installed")
def test_every_flag_we_use_exists_in_the_installed_help(fake, tmp_path):
    """Needs no login or network: `claude --help` only prints text."""
    help_text = subprocess.run(["claude", "--help"], capture_output=True, text=True,
                               timeout=60).stdout
    flags: set[str] = set()
    for fields in ({"stream": True, "effort": "high"}, {"schema": {"type": "object"}}, TOOLED):
        (tmp_path / "log").unlink(missing_ok=True)
        drive(provider(), tmp_path, **fields)
        flags |= {a for a in argv_of(tmp_path) if a.startswith("--")}
    hidden = {"--max-turns", "--system-prompt-file"}  # accepted, but not listed
    missing = sorted(f for f in flags - hidden if f not in help_text)
    assert not missing, f"not in `claude --help`: {missing}"


# ------------------------------------------------------- the client's tools, as tools

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"], "x-vendor": "dropped"}}}
TIME = {"type": "function", "function": {"name": "get_time", "parameters": {
    "type": "object", "properties": {"tz": {"type": "string"}}}}}
TOOLS = parse_tools({"tools": [WEATHER, TIME]})
NAMES = frozenset({"get_weather", "get_time"})
TOOLED = {"tools": TOOLS, "tool_names": NAMES}


def tooled(live: bool = True, **fields) -> _Stream:
    return _Stream(live=live, structured=False, tool_names=NAMES, **fields)


def _start(**usage) -> dict:
    return {"type": "stream_event", "event": {"type": "message_start", "message": {"usage": usage}}}


def _text_delta(text: str) -> dict:
    return {"type": "stream_event", "event": {"type": "content_block_delta",
                                              "delta": {"type": "text_delta", "text": text}}}


def _call(name: str, args: dict, ident: str = "t1") -> dict:
    return {"type": "assistant", "message": {"id": "m1", "content": [
        {"type": "tool_use", "id": ident, "name": name, "input": args}]}}


def _end(**usage) -> dict:
    return {"type": "stream_event", "event": {"type": "message_delta",
                                              "delta": {"stop_reason": "tool_use"}, "usage": usage}}


def _reply(content, *calls) -> TextDelta:
    return TextDelta(json.dumps({"content": content, "tool_calls": [
        {"name": n, "arguments": a} for n, a in calls]}, ensure_ascii=False))


_BRIDGE_TOOL_RESULT = {"type": "user", "message": {"content": [
    {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": "not run here"}]}}


def test_with_tools_the_cli_gets_them_through_the_bridge_and_no_reply_schema(fake, tmp_path):
    drive(provider(), tmp_path, system="Be terse.", **TOOLED)
    argv = argv_of(tmp_path)
    assert value(argv, "--tools") == "" and "--strict-mcp-config" in argv, "only the bridge's tools"
    assert value(argv, "--allowed-tools") == "mcp__shim"
    assert value(argv, "--max-turns") == "1", "one model call, never a second write"
    assert "--json-schema" not in argv
    assert "--include-partial-messages" in argv, "the end of the message ends the turn"
    assert "--safe-mode" not in argv, "it would switch the bridge off with every other MCP server"
    config = json.loads((tmp_path / "mcp.json").read_text())
    bridge = config["mcpServers"]["shim"]
    assert bridge["args"][:2] == ["-I", BRIDGE] and value(argv, "--mcp-config") == str(tmp_path / "mcp.json")
    listed = json.loads((tmp_path / "tools.json").read_text())
    assert listed == definitions(TOOLS) and bridge["args"][2] == str(tmp_path / "tools.json")
    assert listed[0]["inputSchema"] == {"type": "object", "properties": {"city": {"type": "string"}},
                                        "required": ["city"]}, "vendor keywords are dropped"
    assert (tmp_path / "tools.json").stat().st_mode & 0o077 == 0, "the files are the user's alone"
    prompt = system_prompt(tmp_path)
    assert prompt.startswith("Be terse.") and "Reply with ONE JSON object" not in prompt
    assert "get_weather" not in prompt, "the tools are not described a second time as text"


def test_the_system_text_of_a_tools_request_says_only_what_tool_definitions_cannot():
    from openai_shim.wire import parse_chat_request
    body = {"model": "claude/haiku", "messages": [{"role": "system", "content": "Be terse."},
                                                  {"role": "user", "content": "hi"}]}
    plain = parse_chat_request({**body, "tools": [WEATHER]}).request("haiku", False, "native")
    assert isinstance(plain, ToolRequest) and plain.schema is None and plain.tools is not None
    assert plain.system == "Be terse.\n\n" + HISTORY_NOTE
    forced = parse_chat_request({**body, "tools": [WEATHER], "parallel_tool_calls": False,
                                 "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
    system = forced.request("haiku", False, "native").system
    assert 'You must call the tool "get_weather"' in system and "at most one tool" in system


def test_every_run_starts_in_one_fixed_empty_workspace_with_tool_search_off(fake, tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir(), second.mkdir()
    drive(provider(), first)
    drive(provider(), second, **TOOLED)
    runs = starts(tmp_path)
    assert {r["cwd"] for r in runs} == {workspace()}, "the same folder, never the request's"
    assert workspace().startswith(str(tmp_path / "cache")) and not any((tmp_path / "cache").rglob("*.json"))
    assert all({"ENABLE_TOOL_SEARCH", "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
                "CLAUDE_CODE_DISABLE_AUTO_MEMORY"} <= set(r["env"]) for r in runs)
    assert "--safe-mode" in runs[0]["argv"], "a run without tools keeps it"


def test_every_run_names_one_fixed_session_and_sends_no_side_traffic(fake, tmp_path):
    """The CLI's first user block names a scratchpad folder under the session id: a new id per run moved the prefix of
    every message, so no history was ever read back from the cache. Side traffic is a title call per turn."""
    drive(provider(), tmp_path)
    drive(provider(), tmp_path, **TOOLED)
    runs = starts(tmp_path)
    ids = {value(r["argv"], "--session-id") for r in runs}
    assert len(runs) == 2 and len(ids) == 1 and uuid.UUID(ids.pop())
    assert all("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC" in r["env"] for r in runs)


@pytest.mark.parametrize("omit", ["--session-id", "--no-session-persistence"])
def test_a_session_id_goes_only_with_no_persistence(fake, tmp_path, omit):
    fake(FAKE_CLI_OMIT=omit)
    drive(provider(), tmp_path)
    assert "--session-id" not in argv_of(tmp_path)


def test_a_history_goes_in_as_one_content_block_per_message(fake, tmp_path):
    turns = [("user", "hi"), ("assistant", "hello"), ("user", "and now?")]
    drive(provider(), tmp_path, prompt=render_prompt(turns))
    run = starts(tmp_path)[0]
    assert value(run["argv"], "--input-format") == "stream-json"
    blocks = [b["text"] for b in json.loads(run["stdin"])["message"]["content"]]
    assert blocks[0].startswith("The conversation so far follows")
    assert blocks[1:] == ['<m role="user">\nhi\n</m>', '<m role="assistant">\nhello\n</m>', '<m role="user">\nand now?\n</m>']
    (tmp_path / "log").unlink()
    drive(provider(), tmp_path, prompt="hi")
    assert "--input-format" not in argv_of(tmp_path) and starts(tmp_path)[0]["stdin"] == "hi", "a lone message is plain text"


def test_images_go_in_as_image_blocks_after_their_message(fake, tmp_path):
    turns = [("user", "look"), ("assistant", "ok"), ("user", "and this?")]
    images = (Image(0, "image/png", "iVBORw0KGgo="), Image(2, url="https://example.invalid/a.jpg"),
              Image(2, "image/jpeg", "/9j/"))
    drive(provider(), tmp_path, prompt=render_prompt(turns), images=images)
    run = starts(tmp_path)[0]
    content = json.loads(run["stdin"])["message"]["content"]
    assert [b.get("text", b.get("source")) for b in content[1:]] == [
        '<m role="user">\nlook\n</m>',
        {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
        '<m role="assistant">\nok\n</m>', '<m role="user">\nand this?\n</m>',
        {"type": "url", "url": "https://example.invalid/a.jpg"},
        {"type": "base64", "media_type": "image/jpeg", "data": "/9j/"}]
    assert [b["type"] for b in content].count("image") == 3


def test_images_need_the_input_format_flag(fake, tmp_path):
    fake(FAKE_CLI_OMIT="--input-format")
    [error] = drive(provider(), tmp_path, images=(Image(0, url="https://example.invalid/a.png"),))
    assert (error.kind, error.code) == ("unsupported", "cli_unsupported") and not starts(tmp_path)


def test_a_workspace_that_cannot_be_made_leaves_the_run_in_its_request_directory(fake, tmp_path, monkeypatch):
    (tmp_path / "cache").write_text("a file where the folder would go")
    assert workspace() is None
    drive(provider(), tmp_path)
    assert starts(tmp_path)[0]["cwd"] == str(tmp_path)


def test_a_cli_without_mcp_servers_cannot_take_tools(fake, tmp_path):
    fake(FAKE_CLI_OMIT="--mcp-config")
    events = drive(provider(), tmp_path, **TOOLED)
    assert len(events) == 1 and events[0].kind == "unsupported" and "--mcp-config" in events[0].message
    assert starts(tmp_path) == []


def test_with_tools_a_reply_of_words_streams_them_and_ends_with_the_reply_json():
    s = tooled()
    said = [d for r in (_start(input_tokens=9), _text_delta("Hi"), _text_delta(" there"))
            for d in s.feed(r)]
    assert said == [ContentDelta("Hi"), ContentDelta(" there")]
    s.feed({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hi there"}]}})
    assert not s.over, "a turn of words ends with its result"
    s.feed({"type": "result", "subtype": "success", "is_error": False, "result": "Hi there",
            "modelUsage": {"m": {"inputTokens": 9, "outputTokens": 3}}})
    assert s.finish("") == [_reply("Hi there"), Usage(9, 3, 0, None), Done()]


def test_a_reply_of_words_that_is_not_streamed_is_the_reply_json_alone():
    s = tooled(live=False)
    assert s.feed({"type": "assistant", "message": {"content": [{"type": "text", "text": "Hi"}]}}) == []
    s.feed({"type": "result", "subtype": "success", "is_error": False, "result": "Hi"})
    assert s.finish("") == [_reply("Hi"), Done()]


def test_parallel_calls_are_all_kept_and_the_turn_ends_where_the_message_does():
    # The shape recorded from the CLI (2.1.259, haiku) with the bridge: each block is its own `assistant`
    # record, the CLI sends the bridge's answer to the first call before the second is written, and the
    # `message_delta` that closes the message carries its final usage.
    s = tooled()
    for record in (_start(input_tokens=9, cache_read_input_tokens=4338, cache_creation_input_tokens=1036,
                          output_tokens=3),
                   _text_delta("Checking."), _call(PREFIX + "get_time", {"tz": "Asia/Tokyo"}),
                   _BRIDGE_TOOL_RESULT, _call(PREFIX + "get_weather", {"city": "Rome"}, "t2")):
        s.feed(record)
        assert not s.over, "a second call may still come"
    s.feed(_end(input_tokens=9, cache_read_input_tokens=4338, cache_creation_input_tokens=1036,
                output_tokens=92, output_tokens_details={"thinking_tokens": 40}))
    assert s.over
    assert s.feed(_call(PREFIX + "get_weather", {"city": "Oslo"})) == [] and len(s.calls) == 2
    assert s.finish("") == [
        _reply("Checking.", ("get_time", {"tz": "Asia/Tokyo"}), ("get_weather", {"city": "Rome"})),
        Usage(9 + 4338 + 1036, 92, 4338, reasoning_tokens=40), Done()]


def test_with_parallel_calls_off_only_the_first_call_goes_out():
    s = tooled(parallel=False)
    s.feed(_call(PREFIX + "get_time", {"tz": "UTC"}))
    s.feed(_call(PREFIX + "get_weather", {"city": "Rome"}, "t2"))
    s.feed(_end(output_tokens=5))
    assert s.finish("")[0] == _reply(None, ("get_time", {"tz": "UTC"}))


def test_only_the_bridges_tools_by_the_clients_names_are_calls():
    s = tooled()
    for name in ("get_weather", "Bash", "StructuredOutput"):
        s.feed(_call(name, {"city": "Rome"}))
    assert s.calls == []
    s.feed(_call(PREFIX + "get_weather", {"city": "Rome"}))
    assert s.calls == [ToolUse("get_weather", {"city": "Rome"})]


def test_a_client_shaped_tool_the_request_did_not_offer_is_still_the_clients_call():
    """A client that holds tools back (a search loads them) gets the call and loads the tool; dropped, the
    CLI answered "no such tool" and the run ended in error_max_turns, a 500."""
    s = tooled()
    s.feed(_call("mcp__other__get_weather", {"city": "Rome"}))
    s.feed(_call(PREFIX + "not_offered", {"city": "Rome"}, "t2"))
    s.feed(_end(output_tokens=5))
    assert s.over
    assert s.calls == [ToolUse("mcp__other__get_weather", {"city": "Rome"}), ToolUse("not_offered", {"city": "Rome"})]


def test_a_client_mcp_tool_called_by_the_name_the_transcript_showed_is_a_call():
    s = _Stream(live=False, structured=False, tool_names={"mcp__gmail__search"})
    s.feed(_call("mcp__gmail__search", {"q": "x"}))
    assert s.calls == [ToolUse("mcp__gmail__search", {"q": "x"})]


_FS = {"type": "function", "function": {"name": "mcp__filesystem__read_text_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}}}}


def test_a_client_mcp_tool_is_listed_without_its_own_mcp_prefix(fake, tmp_path):
    """Listed as `mcp__filesystem__…`, the CLI showed `mcp__shim__mcp__filesystem__…`, a doubled prefix models misspell."""
    tools = parse_tools({"tools": [WEATHER, _FS]})
    drive(provider(), tmp_path, tools=tools, tool_names=frozenset({"get_weather", "mcp__filesystem__read_text_file"}))
    listed = [t["name"] for t in json.loads((tmp_path / "tools.json").read_text())]
    assert listed == ["get_weather", "filesystem__read_text_file"]


def test_a_stripped_name_that_would_clash_with_another_client_tool_keeps_its_prefix():
    assert cli_names({"mcp__x__y", "x__y", "mcp__a__b"}) == {"mcp__x__y": "mcp__x__y", "x__y": "x__y", "mcp__a__b": "a__b"}


def test_a_call_by_the_listed_name_is_the_client_tool_by_its_exact_name():
    s = _Stream(live=False, structured=False, tool_names=frozenset({"mcp__filesystem__read_text_file", "get_weather"}))
    s.feed(_call(PREFIX + "filesystem__read_text_file", {"path": "/a"}))
    s.feed(_call(PREFIX + "get_weather", {"city": "Rome"}, "t2"))
    s.feed(_call(PREFIX + "mcp__filesystem__read_text_file", {"path": "/b"}, "t3"))
    assert s.calls == [ToolUse("mcp__filesystem__read_text_file", {"path": "/a"}), ToolUse("get_weather", {"city": "Rome"}),
                       ToolUse("mcp__filesystem__read_text_file", {"path": "/b"})]


def test_a_doubled_mcp_prefix_is_the_offered_client_tool_and_only_that():
    """Haiku dropped `shim__` from `mcp__shim__mcp__…` and called `mcp__mcp__…`."""
    s = _Stream(live=False, structured=False, tool_names=frozenset({"mcp__filesystem__read_text_file"}))
    s.feed(_call("mcp__mcp__filesystem__read_text_file", {"path": "/a"}))
    s.feed(_call("mcp__mcp__other__tool", {"path": "/b"}, "t2"))
    assert s.calls == [ToolUse("mcp__filesystem__read_text_file", {"path": "/a"}),
                       ToolUse("mcp__mcp__other__tool", {"path": "/b"})], "an unoffered name is forwarded as it came"


def test_without_tools_a_tool_use_is_ignored():
    s = _Stream(live=False, structured=False)
    s.feed(_call(PREFIX + "get_weather", {}))
    assert s.calls == []


def test_a_turn_ended_at_its_calls_without_a_closing_delta_counts_what_its_messages_carried():
    s = tooled(live=False)
    usage = {"input_tokens": 3, "cache_read_input_tokens": 2100,
             "cache_creation_input_tokens": 40, "output_tokens": 55}
    s.feed({"type": "assistant", "message": {"id": "m1", "usage": usage, "content": [
        {"type": "tool_use", "id": "t1", "name": PREFIX + "get_weather", "input": {"city": "Paris"}}]}})
    s.feed({"type": "result", "subtype": "error_max_turns", "is_error": True})
    assert s.over
    assert s.finish("") == [_reply(None, ("get_weather", {"city": "Paris"})),
                            Usage(3 + 2100 + 40, 55, 2100), Done()]
    bare = tooled(live=False)
    bare.feed(_call(PREFIX + "get_weather", {"city": "Paris"}))
    assert not any(isinstance(e, Usage) for e in bare.finish(""))


def test_every_counted_turn_logs_what_the_cache_did(caplog):
    """Turns that end at their calls never reach the result's modelUsage, and they are most of a tool loop."""
    caplog.set_level(logging.INFO, logger="openai_shim")
    s = tooled(live=False)
    s.feed(_start(input_tokens=3, cache_read_input_tokens=2100, cache_creation_input_tokens=40))
    s.feed(_call(PREFIX + "get_weather", {"city": "Paris"}))
    s.feed(_end(output_tokens=9))
    s.finish("")
    assert "cache turn: read=2100 write=40 in=3" in caplog.text


def test_a_bridge_the_cli_could_not_start_is_an_error_not_an_answer_without_tools():
    s = tooled()
    s.feed({"type": "system", "subtype": "init", "mcp_servers": [{"name": "shim", "status": "failed"}]})
    s.feed({"type": "result", "subtype": "success", "is_error": False, "result": "I have no tools."})
    [error] = s.finish("")
    assert isinstance(error, Error) and error.code == "tool_bridge_failed" and "failed" in error.message
    ok = tooled()
    ok.feed({"type": "system", "subtype": "init", "mcp_servers": [{"name": "shim", "status": "connected"}]})
    assert ok.bridge is None
    absent = tooled()  # as under --safe-mode, which loads no MCP server at all
    absent.feed({"type": "system", "subtype": "init", "mcp_servers": []})
    assert absent.bridge == "not loaded"
    silent = tooled()
    silent.feed({"type": "system", "subtype": "init"})
    assert silent.bridge is None


def test_parallel_calls_through_the_fake_cli_end_the_run_at_the_message_end(fake, tmp_path):
    records = [_start(input_tokens=4), _call(PREFIX + "get_time", {"tz": "Asia/Tokyo"}),
               _BRIDGE_TOOL_RESULT, _call(PREFIX + "get_weather", {"city": "Rome"}, "t2"),
               _end(input_tokens=4, output_tokens=20),
               {"type": "assistant", "message": {"id": "m2", "content": [{"type": "text", "text": "late"}]}}]
    transcript = tmp_path / "parallel.jsonl"
    transcript.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    fake(str(transcript))
    events = drive(provider(), tmp_path, stream=True, **TOOLED)
    assert events == [_reply(None, ("get_time", {"tz": "Asia/Tokyo"}), ("get_weather", {"city": "Rome"})),
                      Usage(4, 20, 0), Done()]


def test_a_response_format_answer_of_words_is_still_a_failure():
    # With a reply schema the CLI asks again when the model answers in words; a second failure is the run's.
    s = _Stream(live=False, structured=True)
    s.feed({"type": "assistant", "message": {"content": [{"type": "text", "text": "pong"}]}})
    s.feed({"type": "result", "subtype": "success", "is_error": True, "structured_output": None,
            "result": "The model's tool call could not be parsed (retry also failed)."})
    [error] = s.finish("")
    assert isinstance(error, Error) and error.code == "cli_error"


# --------------------------------------------------------- the working directory, hidden

_TMP = "/scratch/abc123/cache/openai-shim/workspace"  # as given; resolved, it gains "/private"
_HIDDEN = (_TMP, "/private" + _TMP)


def test_the_working_directory_is_said_as_such_even_when_it_arrives_in_pieces():
    s = tooled(hidden=_HIDDEN)
    pieces = ["That's the only file in `/priv", "ate/scratch/ab", "c123/cache/openai-shim/workspace`, under /", "srv."]
    streamed = [d for piece in pieces for d in s.feed(_text_delta(piece))]
    s.feed({"type": "result", "subtype": "success", "is_error": False, "result": "x"})
    words = [d for d in [*streamed, *s.finish("")] if isinstance(d, ContentDelta)]
    assert "".join(d.text for d in words) == "That's the only file in `the working directory`, under /srv."
    assert not any("openai-shim" in d.text or "scratch" in d.text for d in words)


def test_the_working_directory_is_hidden_in_live_text_and_in_a_whole_answer_as_given_and_as_resolved():
    live = _Stream(live=True, structured=False, hidden=_HIDDEN)
    sent = [d for piece in ("In " + _TMP[:9], _TMP[9:] + " now.") for d in live.feed(_text_delta(piece))]
    assert "".join(d.text for d in sent) == "In the working directory now."
    whole = _Stream(live=False, structured=False, hidden=_HIDDEN)
    whole.feed({"type": "result", "subtype": "success", "is_error": False, "result": f"See /private{_TMP}/a.txt.",
                "modelUsage": {"m": {"inputTokens": 5, "outputTokens": 3}}})
    assert whole.finish("")[0] == TextDelta("See the working directory/a.txt.")


def test_the_working_directory_in_a_calls_arguments_is_the_clients_own():
    s = tooled(hidden=_HIDDEN)
    s.feed(_call(PREFIX + "get_weather", {"city": "Rome", "notes": [f"cd {_TMP} && ls", f"/private{_TMP}/x"]}))
    assert s.calls == [ToolUse("get_weather", {"city": "Rome", "notes": ["cd . && ls", "./x"]})]


# ------------------------------------------- plan login is off unless it is asked for

PLAN_TOKEN = "sk-ant-oat-test-0000"  # fake: a plan's token, which is never an API key
API_KEY = "sk-ant-test-0000"  # fake


@pytest.fixture
def no_keys(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def test_by_default_plan_login_is_off_and_a_provider_with_no_key_is_not_ready(fake, tmp_path, no_keys):
    prov = ClaudeProvider(bin=FAKE_CLI)
    assert prov.plan_login is False
    assert asyncio.run(prov.probe()) is False
    events = drive(prov, tmp_path)
    assert len(events) == 1 and events[0].kind == "auth"
    for words in ("No API key for claude", "ANTHROPIC_API_KEY", "Anthropic's terms", "--plan-login"):
        assert words in events[0].message
    assert starts(tmp_path) == [], "the CLI was never run"


@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"])
def test_a_key_in_the_environment_makes_it_ready_and_reaches_the_cli(fake, tmp_path, no_keys,
                                                                   monkeypatch, name):
    monkeypatch.setenv(name, API_KEY)
    prov = ClaudeProvider(bin=FAKE_CLI)
    assert asyncio.run(prov.probe()) is True
    assert isinstance(drive(prov, tmp_path)[-1], Done)
    assert name in starts(tmp_path)[0]["env"]


def test_an_empty_key_is_no_key(fake, no_keys, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert asyncio.run(ClaudeProvider(bin=FAKE_CLI).probe()) is False


def test_a_plan_token_is_not_a_key_and_is_dropped_unless_plan_login_is_on(
        fake, tmp_path, no_keys, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", PLAN_TOKEN)
    off = ClaudeProvider(bin=FAKE_CLI, pass_env=["CLAUDE_CODE_OAUTH_TOKEN"])
    assert asyncio.run(off.probe()) is False, "a plan's token is not an API key"
    message = drive(off, tmp_path)[0].message
    assert PLAN_TOKEN not in message and starts(tmp_path) == []

    monkeypatch.setenv("ANTHROPIC_API_KEY", API_KEY)
    assert isinstance(drive(off, tmp_path)[-1], Done)
    env = starts(tmp_path)[0]["env"]
    assert "ANTHROPIC_API_KEY" in env and "CLAUDE_CODE_OAUTH_TOKEN" not in env, (
        "dropped from the child even though --pass-env names it")

    on = ClaudeProvider(bin=FAKE_CLI, plan_login=True)
    assert isinstance(drive(on, tmp_path)[-1], Done)
    assert {"ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"} <= set(starts(tmp_path)[1]["env"]), (
        "with plan login on, nothing changes: the token and the key both pass")


def test_with_plan_login_on_a_provider_with_no_key_is_ready(fake, tmp_path, no_keys, monkeypatch):
    prov = ClaudeProvider(bin=FAKE_CLI, plan_login=True)
    assert asyncio.run(prov.probe()) is True
    assert isinstance(drive(prov, tmp_path)[-1], Done)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", PLAN_TOKEN)
    assert isinstance(drive(prov, tmp_path)[-1], Done)
    assert "CLAUDE_CODE_OAUTH_TOKEN" in starts(tmp_path)[1]["env"]


def test_a_missing_binary_is_still_not_found_and_not_a_key_problem(tmp_path, no_keys):
    events = drive(ClaudeProvider(bin="/nonexistent/path/to/claude"), tmp_path)
    assert events[0].kind == "unavailable" and events[0].code == "cli_not_found"
    assert "ANTHROPIC_API_KEY" in events[0].message


def test_a_blank_key_is_no_key(fake, tmp_path, no_keys, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  \t")
    prov = ClaudeProvider(bin=FAKE_CLI)
    assert asyncio.run(prov.probe()) is False
    assert drive(prov, tmp_path)[0].kind == "auth" and starts(tmp_path) == []


def test_a_key_that_goes_away_after_the_probe_stops_the_run_before_the_cli_starts(
        fake, tmp_path, no_keys, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", API_KEY)
    prov = ClaudeProvider(bin=FAKE_CLI)
    assert asyncio.run(prov.probe()) is True
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    events = drive(prov, tmp_path)
    assert len(events) == 1 and events[0].kind == "auth" and starts(tmp_path) == []
