"""Tool calls through the server: the fake CLI answers with a synthetic reply.

The `claude_synthetic_native_*.jsonl` transcripts are written by hand to the shape of a real
run with the tool bridge (`providers/claude.py`, `mcp_bridge.py`): the model calls the client's
tools as its own, named `mcp__shim__<name>`, since which tool the model picks cannot be recorded
on demand. They stand in for the model; the server turns what they say into OpenAI tool calls.

The `codex_synthetic_tool_*.jsonl` transcripts are the same idea for Codex: the shape of
`codex_synthetic_structured.jsonl`, a final `agent_message` that is the JSON text of the reply,
with each call's arguments as a JSON-encoded string, as the strict schema Codex is given
requires. Nothing here has been run against the real codex CLI.
"""

from __future__ import annotations

import json

import pytest

from openai_shim import server as server_module
from openai_shim.providers.base import ContentDelta, Done, TextDelta, Usage
from openai_shim.router import Router
from openai_shim.tools import parse_tools
from openai_shim.wire import render_prompt

from .kit import ScriptedProvider, strict_violations
from .test_server import error_of, flag_value, only_call

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
TIME = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}
CALL = "claude_synthetic_native_call.jsonl"
CONTENT = "claude_synthetic_native_content.jsonl"
TWO = "claude_synthetic_native_two_calls.jsonl"
MISSING = "claude_synthetic_native_missing_argument.jsonl"
CODEX_CALL = "codex_synthetic_tool_call.jsonl"
CODEX_CONTENT = "codex_synthetic_tool_content.jsonl"
CODEX_TWO = "codex_synthetic_tool_two_calls.jsonl"
CODEX_MALFORMED = "codex_synthetic_tool_malformed.jsonl"
CODEX_BAD_ARGUMENTS = "codex_synthetic_tool_bad_arguments.jsonl"
# What Codex's --output-schema must hold for WEATHER and TIME: nothing free-form, all required.
CODEX_SCHEMA = {
    "type": "object",
    "properties": {
        "content": {"type": ["string", "null"]},
        "tool_calls": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {"type": "string", "enum": ["get_weather", "get_time"]},
                           "arguments": {"type": "string"}},
            "required": ["name", "arguments"], "additionalProperties": False}}},
    "required": ["content", "tool_calls"], "additionalProperties": False}


def ask(server, **fields):
    return server.chat([{"role": "user", "content": "Weather in Paris?"}],
                       tools=[WEATHER, TIME], **fields)


def ask_codex(server, messages=None, **fields):
    return server.chat(messages or [{"role": "user", "content": "Weather in Paris?"}],
                       model="codex/default", tools=[WEATHER, TIME], **fields)


def message_of(resp) -> dict:
    assert resp.status == 200, resp.body
    return resp.json()["choices"][0]["message"]


# ------------------------------------------------------- the CLI gets the tools as tools

def test_the_cli_gets_the_tools_through_the_bridge_and_still_runs_with_no_tools_of_its_own(serve):
    server = serve(CALL)
    server.chat([{"role": "system", "content": "Be terse."},
                 {"role": "user", "content": "Weather in Paris?"}], tools=[WEATHER, TIME])
    call = only_call(server)
    argv = call["argv"]
    assert flag_value(argv, "--tools") == "", "the CLI's own tools stay off"
    assert not {"--resume", "--continue", "--permission-mode"} & set(argv)
    assert "--session-id" not in argv or "--no-session-persistence" in argv, "a fixed id, never a stored session"
    assert not any("dangerously" in a for a in argv)
    assert {"--no-session-persistence", "--strict-mcp-config"} <= set(argv)
    assert "--safe-mode" not in argv, "it would switch off the bridge with every other MCP server"
    assert {"ENABLE_TOOL_SEARCH", "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY"} <= set(call["env"]), "what safe mode would turn off"
    assert flag_value(argv, "--allowed-tools") == "mcp__shim", "only the bridge's, which runs none"
    assert flag_value(argv, "--max-turns") == "1" and "--json-schema" not in argv
    assert "--mcp-config" in argv
    system = call["system_prompt"]
    assert "--system-prompt" not in argv and "Be terse." not in argv, "not in argv"
    assert system.startswith("Be terse.\n\n") and "get_weather" not in system
    assert "Current weather for a city." not in " ".join(argv), "tool definitions are not in argv"
    blocks = [b["text"] for b in json.loads(call["stdin"])["message"]["content"]]
    assert blocks[-1] == '<m role="user">\nWeather in Paris?\n</m>', "the prompt is on stdin, as ever"


def test_a_client_tool_named_like_one_of_the_clis_own_is_still_the_clients(serve):
    clash = {"type": "function", "function": {
        "name": "StructuredOutput", "parameters": {"type": "object"}}}
    server = serve(CALL)
    message = message_of(server.chat([{"role": "user", "content": "Weather in Paris?"}],
                                     tools=[clash, WEATHER]))
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["get_weather"]
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}


def test_tool_choice_none_is_a_plain_run(serve):
    server = serve(CONTENT)
    assert "tool_calls" not in message_of(ask(server, tool_choice="none"))
    argv = only_call(server)["argv"]
    assert not {"--json-schema", "--mcp-config"} & set(argv) and flag_value(argv, "--max-turns") == "1"
    assert only_call(server)["system_prompt"] == "You are a helpful assistant."


def test_the_forced_function_and_parallel_false_are_said_in_the_system_text(serve):
    server = serve(CALL)
    ask(server, tool_choice={"type": "function", "function": {"name": "get_weather"}},
        parallel_tool_calls=False)
    system = only_call(server)["system_prompt"]
    assert 'You must call the tool "get_weather"' in system and "at most one tool" in system


def test_required_is_said_in_the_system_text(serve):
    server = serve(CALL)
    ask(server, tool_choice="required")
    assert "You must call at least one tool" in only_call(server)["system_prompt"]


def test_the_history_of_a_tool_loop_is_on_stdin(serve):
    server = serve(CONTENT)
    server.chat([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_9", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call_9", "content": "Sunny, 21C"},
    ], tools=[WEATHER])
    blocks = [b["text"] for b in json.loads(only_call(server)["stdin"])["message"]["content"]]
    assert blocks[2] == ('<m role="assistant">\n'
                         'tool_call: {"id":"call_9","name":"get_weather","arguments":{"city":"Paris"}}\n</m>')
    assert blocks[-1] == '<m role="tool">\ntool_result: {"id":"call_9"}\nSunny, 21C\n</m>', "one block per message"


# ------------------------------------------------------------------------------ non-stream

def test_a_proposed_call_is_a_tool_calls_message(serve):
    resp = ask(serve(CALL), temperature=0.2)
    body = resp.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    assert message["role"] == "assistant" and message["content"] is None
    [call] = message["tool_calls"]
    assert call["id"].startswith("call_") and call["type"] == "function"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert body["usage"]["completion_tokens"] == 176
    assert resp.headers["x-ignored-params"] == "temperature", "tools are not among them"


def test_two_calls_have_two_ids_and_keep_the_note_before_them(serve):
    message = message_of(ask(serve(TWO)))
    assert message["content"] == "Checking both."
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["get_weather", "get_time"]
    assert len({c["id"] for c in message["tool_calls"]}) == 2


def test_no_call_is_a_normal_stop(serve):
    resp = ask(serve(CONTENT))
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": "It is sunny in Paris.",
                                 "refusal": None}


def test_parallel_false_sends_only_the_first_of_two_calls(serve):
    [call] = message_of(ask(serve(TWO), parallel_tool_calls=False))["tool_calls"]
    assert call["function"]["name"] == "get_weather"


def test_a_call_without_its_required_argument_is_a_502_and_is_not_retried(serve):
    server = serve(MISSING)
    error = error_of(ask(server), 502, "upstream_invalid_tool_call")
    assert error["type"] == "server_error" and 'required argument "city"' in error["message"]
    assert len(server.calls()) == 1, "one attempt"


# --------------------------------------------------------------------------------- stream

def test_a_streamed_call_is_a_role_chunk_indexed_deltas_a_finish_a_usage_chunk_and_done(serve):
    resp = ask(serve(TWO), stream=True, stream_options={"include_usage": True})
    assert resp.status == 200 and resp.headers["content-type"].startswith("text/event-stream")
    events = resp.sse()
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert len({c["id"] for c in chunks}) == 1
    deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
    assert deltas[0] == {"role": "assistant", "content": ""}
    assert deltas[1] == {"content": "Checking both."}
    first, second = deltas[2]["tool_calls"][0], deltas[3]["tool_calls"][0]
    assert (first["index"], first["type"], first["function"]["name"]) == (
        0, "function", "get_weather")
    assert (second["index"], second["function"]["name"]) == (1, "get_time")
    assert first["id"].startswith("call_") and first["id"] != second["id"]
    assert json.loads(first["function"]["arguments"]) == {"city": "Paris"}
    finish = chunks[-2]["choices"][0]
    assert finish["finish_reason"] == "tool_calls" and finish["delta"] == {}
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 176


def test_a_stream_with_no_call_is_a_normal_stream(serve):
    events = ask(serve(CONTENT), stream=True).sse()
    deltas = [e["choices"][0] for e in events[:-1]]
    assert [d["delta"] for d in deltas] == [
        {"role": "assistant", "content": ""}, {"content": "It is sunny in Paris."}, {}]
    assert deltas[-1]["finish_reason"] == "stop"
    assert not any("usage" in e for e in events[:-1])


def test_a_bad_call_in_a_stream_that_already_spoke_is_an_sse_error(serve):
    events = ask(serve(MISSING), stream=True).sse()
    assert events[1]["choices"][0]["delta"] == {"content": "Sure, I will look up the weather."}
    assert events[-1] == "[DONE]" and events[-2]["error"]["code"] == "upstream_invalid_tool_call"


# ------------------------------------------------------------------------ what is refused

def test_a_provider_without_tool_support_is_a_400_and_never_starts(serve_router):
    provider = ScriptedProvider(supports_tools=False, script=[TextDelta("x"), Done()])
    server = serve_router(Router({"scripted": provider}, "scripted"))
    error = error_of(server.chat(tools=[WEATHER]), 400, "unsupported_parameter")
    assert error["param"] == "tools" and "not supported by scripted yet" in error["message"]
    assert provider.requests == []
    assert server.chat().status == 200, "it still answers a request with no tools"


def test_codex_still_answers_when_no_tool_is_offered(serve):
    server = serve("codex_stream.jsonl", name="codex")
    assert server.chat(model="default", tools=[WEATHER], tool_choice="none").status == 200
    assert server.chat(model="default").status == 200
    assert all("--output-schema" not in c["argv"] for c in server.calls()), "the plain path"


@pytest.mark.parametrize("fields", [
    {"response_format": {"type": "json_object"}},
    {"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}},
])
def test_tools_with_a_response_format_is_a_400(serve, fields):
    server = serve(CALL)
    error = error_of(ask(server, **fields), 400, "unsupported_parameter")
    assert error["param"] == "response_format"
    assert server.calls() == []


def test_bad_tool_requests_never_start_the_cli(serve):
    server = serve(CALL)
    error_of(server.chat(tools=[{"type": "function", "function": {"name": "no spaces"}}]),
             400, "invalid_value")
    error_of(server.chat(tools=[WEATHER], tool_choice="required", parallel_tool_calls="x"),
             400, "invalid_type")
    assert server.calls() == []


# ---------------------------------------------------------- by script, for the slow cases

def test_a_slow_tool_reply_keeps_the_stream_alive_and_an_invalid_one_then_is_an_sse_error(
        serve_router, monkeypatch):
    monkeypatch.setattr(server_module, "KEEPALIVE_S", 0.2)
    reply = '{"content": null, "tool_calls": [{"name": "get_weather", "arguments": {"city": "Oslo"}}]}'
    provider = ScriptedProvider(script=[0.7, TextDelta(reply), Done()])
    resp = serve_router(Router({"scripted": provider}, "scripted")).chat(
        tools=[WEATHER], stream=True)
    assert b": keep-alive" in resp.body
    last = resp.sse()[-2]["choices"][0]
    assert last["finish_reason"] == "tool_calls" and last["delta"] == {}

    bad = ScriptedProvider(script=[0.7, TextDelta("not json"), Done()])
    resp = serve_router(Router({"scripted": bad}, "scripted")).chat(tools=[WEATHER], stream=True)
    assert resp.status == 200 and b": keep-alive" in resp.body
    events = resp.sse()
    assert events[-1] == "[DONE]" and events[-2]["error"]["code"] == "upstream_invalid_tool_call"


def test_content_words_stream_as_they_come_with_tools_and_are_not_sent_twice(serve_router):
    reply = '{"content": "Hello there", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]}'
    provider = ScriptedProvider(script=[ContentDelta("Hello "), 0.3, ContentDelta("there"),
                                        TextDelta(reply), Usage(10, 4), Done()])
    server = serve_router(Router({"scripted": provider}, "scripted"))
    events = server.chat(tools=[WEATHER], stream=True, stream_options={"include_usage": True}).sse()
    words = [e["choices"][0]["delta"].get("content") for e in events[:-1] if e["choices"]]
    assert [w for w in words if w] == ["Hello ", "there"]            # once, in two pieces
    calls = [e["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] for e in events[:-1]
             if e["choices"] and e["choices"][0]["delta"].get("tool_calls")]
    assert calls == ["get_weather"] and events[-2]["usage"]["completion_tokens"] == 4


def test_a_reply_with_tools_and_no_streamed_words_still_sends_its_content_whole(serve_router):
    reply = '{"content": "All at once", "tool_calls": []}'
    provider = ScriptedProvider(script=[TextDelta(reply), Done()])
    server = serve_router(Router({"scripted": provider}, "scripted"))
    events = server.chat(tools=[WEATHER], stream=True).sse()
    words = [e["choices"][0]["delta"].get("content") for e in events[:-1] if e["choices"]]
    assert [w for w in words if w] == ["All at once"]


# ------------------------------------------------- a "string" provider gets the schema and prompt

def test_a_string_provider_gets_the_reply_schema_and_the_tools_in_its_system_text(serve_router):
    reply = '{"content": null, "tool_calls": [{"name": "get_weather", "arguments": %s}]}'
    stringish = ScriptedProvider("s", [TextDelta(reply % '"{\\"city\\": \\"Rome\\"}"'), Done()])
    server = serve_router(Router({"s": stringish}, "s"))
    [call] = message_of(server.chat(model="s/m", tools=[WEATHER]))["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"city": "Rome"}
    toolset = parse_tools({"tools": [WEATHER]})
    assert stringish.requests[0][0].schema == toolset.schema
    assert stringish.requests[0][0].system == toolset.instructions


def test_claude_is_given_no_reply_schema_and_no_tools_as_text(serve):
    server = serve(CALL)
    ask(server)
    call = only_call(server)
    toolset = parse_tools({"tools": [WEATHER, TIME]})
    assert "--json-schema" not in call["argv"] and toolset.instructions not in call["system_prompt"]
    assert "--output-schema" not in call["argv"] and call["output_schema"] is None


# --------------------------------------------------------------------------- Codex, non-stream

def test_codex_is_given_the_string_arguments_schema_as_its_output_schema(serve):
    server = serve(CODEX_CALL, name="codex")
    ask_codex(server, [{"role": "system", "content": "Be terse."},
                       {"role": "user", "content": "Weather in Paris?"}])
    call = only_call(server)
    argv = call["argv"]
    assert flag_value(argv, "--output-schema").endswith("output-schema.json")
    assert call["output_schema"] == CODEX_SCHEMA
    assert strict_violations(call["output_schema"]) == []
    assert "--json-schema" not in argv

    assert flag_value(argv, "-s") == "read-only", "the sandbox is what it was"
    assert not {"--full-auto", "--yolo", "--enable", "resume"} & set(argv)
    assert not any("dangerously" in a for a in argv)
    assert "Be terse." not in " ".join(argv) and "get_weather" not in " ".join(argv), (
        "the system text and the tools ride on stdin and in the schema file, not in argv")
    stdin = call["stdin"]
    assert stdin.endswith('</system>\n\n' + render_prompt([("user", "Weather in Paris?")])), (
        "the conversation follows the system")
    system = stdin.split("<system>\n", 1)[1].split("\n</system>", 1)[0]
    assert system.startswith("Be terse.\n\nYou can call the tools listed below")
    assert '"tool_calls": [{"name": string, "arguments": string}]' in system
    assert '"name":"get_weather","description":"Current weather for a city."' in system


def test_a_codex_call_is_a_tool_calls_message_with_the_arguments_as_json_text(serve):
    server = serve(CODEX_CALL, name="codex")
    resp = ask_codex(server, temperature=0.2)
    body = resp.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    assert message["role"] == "assistant" and message["content"] is None
    [call] = message["tool_calls"]
    assert call["id"].startswith("call_") and call["type"] == "function"
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}
    assert body["usage"] == {"prompt_tokens": 13480, "completion_tokens": 60, "total_tokens": 13540,
                             "prompt_tokens_details": {"cached_tokens": 10880},
                             "completion_tokens_details": {"reasoning_tokens": 0}}
    assert resp.headers["x-ignored-params"] == "temperature", "tools are not among them"
    assert len(server.calls()) == 1


def test_two_codex_calls_have_two_ids_and_a_note_is_kept(serve):
    message = message_of(ask_codex(serve(CODEX_TWO, name="codex")))
    assert message["content"] == "Checking both."
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["get_weather", "get_time"]
    assert [c["function"]["arguments"] for c in message["tool_calls"]] == [
        '{"city": "Paris"}', "{}"]
    assert len({c["id"] for c in message["tool_calls"]}) == 2


def test_a_codex_reply_with_no_call_is_a_normal_stop(serve):
    choice = ask_codex(serve(CODEX_CONTENT, name="codex")).json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": "It is sunny in Paris.",
                                 "refusal": None}


def test_the_history_of_a_codex_tool_loop_is_on_stdin(serve):
    server = serve(CODEX_CONTENT, name="codex")
    ask_codex(server, [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_9", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call_9", "content": "Sunny, 21C"}])
    stdin = only_call(server)["stdin"]
    assert 'tool_call: {"id":"call_9","name":"get_weather","arguments":{"city":"Paris"}}' in stdin
    assert stdin.rstrip().endswith('<m role="tool">\ntool_result: {"id":"call_9"}\nSunny, 21C\n</m>')
    assert "A tool message is the result of a tool call you made." in stdin


@pytest.mark.parametrize("fields, min_items, max_items, names", [
    ({}, None, None, ["get_weather", "get_time"]),
    ({"tool_choice": "required"}, 1, None, ["get_weather", "get_time"]),
    ({"parallel_tool_calls": False}, None, 1, ["get_weather", "get_time"]),
    ({"tool_choice": {"type": "function", "function": {"name": "get_time"}},
      "parallel_tool_calls": False}, 1, 1, ["get_time"]),
])
def test_required_forced_and_parallel_false_reach_the_codex_output_schema(
        serve, fields, min_items, max_items, names):
    server = serve(CODEX_CONTENT, name="codex")
    ask_codex(server, **fields)
    schema = only_call(server)["output_schema"]
    calls = schema["properties"]["tool_calls"]
    assert (calls.get("minItems"), calls.get("maxItems")) == (min_items, max_items)
    assert calls["items"]["properties"]["name"] == {"type": "string", "enum": names}
    assert strict_violations(schema) == []


def test_parallel_false_refuses_a_codex_reply_with_two_calls_and_accepts_one(serve):
    error = error_of(ask_codex(serve(CODEX_TWO, name="codex"), parallel_tool_calls=False),
                     502, "upstream_invalid_tool_call")
    assert "parallel_tool_calls is false" in error["message"]
    one = message_of(ask_codex(serve(CODEX_CALL, name="codex"), parallel_tool_calls=False))
    assert [c["function"]["name"] for c in one["tool_calls"]] == ["get_weather"]


def test_required_refuses_a_codex_reply_that_makes_no_call(serve):
    error = error_of(ask_codex(serve(CODEX_CONTENT, name="codex"), tool_choice="required"),
                     502, "upstream_invalid_tool_call")
    assert "one was required" in error["message"]


def test_a_malformed_codex_reply_is_a_502_with_the_reason_and_is_not_retried(serve):
    server = serve(CODEX_MALFORMED, name="codex")
    error = error_of(ask_codex(server), 502, "upstream_invalid_tool_call")
    assert error["type"] == "server_error" and "not JSON" in error["message"]
    assert "Sure, I will look up the weather in Paris." in error["message"]
    assert len(server.calls()) == 1, "one attempt"


def test_codex_arguments_that_are_not_json_text_are_a_502(serve):
    server = serve(CODEX_BAD_ARGUMENTS, name="codex")
    error = error_of(ask_codex(server), 502, "upstream_invalid_tool_call")
    assert 'the arguments of "get_weather" are a string that is not JSON' in error["message"]
    assert len(server.calls()) == 1


# ------------------------------------------------------------------------------ Codex, stream

def test_a_streamed_codex_call_is_the_same_openai_stream_from_one_reply(serve):
    resp = ask_codex(serve(CODEX_TWO, name="codex"), stream=True,
                     stream_options={"include_usage": True})
    assert resp.status == 200 and resp.headers["content-type"].startswith("text/event-stream")
    events = resp.sse()
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert len({c["id"] for c in chunks}) == 1
    deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
    assert deltas[0] == {"role": "assistant", "content": ""}
    assert deltas[1] == {"content": "Checking both."}
    first, second = deltas[2]["tool_calls"][0], deltas[3]["tool_calls"][0]
    assert (first["index"], first["type"], first["function"]["name"]) == (
        0, "function", "get_weather")
    assert (second["index"], second["function"]["name"], second["function"]["arguments"]) == (
        1, "get_time", "{}")
    assert first["id"].startswith("call_") and first["id"] != second["id"]
    assert json.loads(first["function"]["arguments"]) == {"city": "Paris"}
    finish = chunks[-2]["choices"][0]
    assert finish["finish_reason"] == "tool_calls" and finish["delta"] == {}
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens"] == 13480


def test_a_streamed_codex_reply_with_no_call_is_a_normal_stream(serve):
    events = ask_codex(serve(CODEX_CONTENT, name="codex"), stream=True).sse()
    deltas = [e["choices"][0] for e in events[:-1]]
    assert [d["delta"] for d in deltas] == [
        {"role": "assistant", "content": ""}, {"content": "It is sunny in Paris."}, {}]
    assert deltas[-1]["finish_reason"] == "stop"
    assert not any("usage" in e for e in events[:-1])


@pytest.mark.parametrize("transcript", [CODEX_MALFORMED, CODEX_BAD_ARGUMENTS])
def test_a_malformed_codex_reply_in_a_stream_is_still_a_plain_http_502(serve, transcript):
    error_of(ask_codex(serve(transcript, name="codex"), stream=True), 502,
             "upstream_invalid_tool_call")


# ------------------------------------------------------------------ Codex, what is still refused

def test_codex_with_tools_and_a_response_format_is_a_400_and_never_starts(serve):
    server = serve(CODEX_CALL, name="codex")
    error = error_of(ask_codex(server, response_format={"type": "json_object"}), 400,
                     "unsupported_parameter")
    assert error["param"] == "response_format" and server.calls() == []
