"""The official `openai` client against the server.

`openai` is a dev extra, never a runtime dependency; without it these are skipped. Whatever
the unit tests say, the client people actually use has to be able to read what comes back.
"""

from __future__ import annotations

import json

import pytest

openai = pytest.importorskip("openai")

KEY = "sdk-test-key"


def client(server, key: str = "unused-by-the-server") -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{server.base_url}/v1", api_key=key, max_retries=0, timeout=30)


def test_chat_completion(serve):
    reply = client(serve("claude_stream.jsonl")).chat.completions.create(
        model="claude/haiku", messages=[{"role": "user", "content": "Reply with OK"}])
    assert reply.choices[0].message.content == "OK"
    assert reply.choices[0].finish_reason == "stop"
    assert reply.model == "claude/haiku"
    assert reply.usage.completion_tokens == 81 and reply.usage.total_tokens == 531 + 81 + 20_000 + 7_000
    assert reply.model_extra["x_cost_usd"] == pytest.approx(0.0173709)


def test_streaming_with_usage(serve):
    stream = client(serve("chat_streamed.jsonl")).chat.completions.create(
        model="claude/haiku", stream=True, stream_options={"include_usage": True},
        messages=[{"role": "user", "content": "hi"}])
    chunks = list(stream)
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "Hello there"
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-1].choices == [] and chunks[-1].usage.completion_tokens == 3
    assert [c.choices[0].finish_reason for c in chunks if c.choices][-1] == "stop"


def test_models_list_and_retrieve(serve):
    sdk = client(serve())
    assert [m.id for m in sdk.models.list()] == ["claude/sonnet", "claude/opus", "claude/haiku"]
    assert sdk.models.retrieve("claude/claude-opus-4-5").id == "claude/claude-opus-4-5"


def test_the_sdk_sends_its_key_as_a_bearer_token(serve):
    server = serve(api_key=KEY)
    assert client(server, KEY).models.list().data
    with pytest.raises(openai.AuthenticationError) as exc:
        client(server, "wrong").models.list()
    assert "Incorrect API key" in str(exc.value)


def test_errors_surface_as_the_sdks_own_exception_types(serve):
    sdk = client(serve())
    with pytest.raises(openai.BadRequestError) as exc:
        sdk.chat.completions.create(model="haiku", n=2,
                                    messages=[{"role": "user", "content": "hi"}])
    assert "'n' greater than 1" in str(exc.value)
    with pytest.raises(openai.NotFoundError):
        sdk.chat.completions.create(model="nope/x", messages=[{"role": "user", "content": "hi"}])


def test_a_failing_run_is_an_api_status_error_not_a_broken_stream(serve):
    sdk = client(serve("error_rate_limited.jsonl", env={"FAKE_CLI_MODE": "fail"}))
    with pytest.raises(openai.RateLimitError):
        sdk.chat.completions.create(model="haiku", stream=True,
                                    messages=[{"role": "user", "content": "hi"}])


# ------------------------------------------------------------------------------ tool calls

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}},
]
ASK = [{"role": "user", "content": "Weather and time in Paris?"}]
TWO_CALLS = "claude_synthetic_native_two_calls.jsonl"


def test_tool_calls_parse_in_the_sdk(serve):
    reply = client(serve(TWO_CALLS)).chat.completions.create(
        model="claude/haiku", messages=ASK, tools=TOOLS)
    choice = reply.choices[0]
    assert choice.finish_reason == "tool_calls" and choice.message.content == "Checking both."
    assert [(c.type, c.function.name) for c in choice.message.tool_calls] == [
        ("function", "get_weather"), ("function", "get_time")]
    assert json.loads(choice.message.tool_calls[0].function.arguments) == {"city": "Paris"}


def test_a_stream_of_tool_calls_is_rebuilt_by_a_harness_that_merges_by_index(serve):
    stream = client(serve(TWO_CALLS)).chat.completions.create(
        model="claude/haiku", messages=ASK, tools=TOOLS, stream=True,
        stream_options={"include_usage": True})
    chunks = list(stream)
    calls: dict[int, dict] = {}
    for chunk in chunks:
        for choice in chunk.choices:
            for part in choice.delta.tool_calls or []:
                slot = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                slot["id"] += part.id or ""
                slot["name"] += part.function.name or ""
                slot["arguments"] += part.function.arguments or ""
    assert [c["name"] for c in calls.values()] == ["get_weather", "get_time"]
    assert all(c["id"].startswith("call_") for c in calls.values())
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris"}
    assert [c.choices[0].finish_reason for c in chunks if c.choices][-1] == "tool_calls"
    assert chunks[-1].choices == [] and chunks[-1].usage.completion_tokens == 176


def test_the_sdks_own_stream_accumulation_reconstructs_the_calls(serve):
    from openai.lib.streaming.chat import ChatCompletionStreamState

    state = ChatCompletionStreamState()
    stream = client(serve(TWO_CALLS)).chat.completions.create(
        model="claude/haiku", messages=ASK, tools=TOOLS, stream=True)
    for chunk in stream:
        state.handle_chunk(chunk)
    choice = state.get_final_completion().choices[0]
    assert choice.finish_reason == "tool_calls" and choice.message.content == "Checking both."
    assert [c.function.name for c in choice.message.tool_calls] == ["get_weather", "get_time"]
    assert json.loads(choice.message.tool_calls[1].function.arguments) == {"city": "Paris"}


def test_the_sdks_stream_helper_works_too(serve):
    with client(serve(TWO_CALLS)).chat.completions.stream(
            model="claude/haiku", messages=ASK, tools=TOOLS) as stream:
        for _ in stream:
            pass
        final = stream.get_final_completion()
    assert [c.function.name for c in final.choices[0].message.tool_calls] == [
        "get_weather", "get_time"]


def test_a_tool_loop_the_sdk_built_is_accepted_and_answered(serve):
    history = [
        *ASK,
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21C"},
    ]
    sdk = client(serve("claude_synthetic_native_content.jsonl"))
    for stream in (False, True):
        reply = sdk.chat.completions.create(model="claude/haiku", messages=history, tools=TOOLS,
                                            stream=stream)
        if stream:
            chunks = list(reply)
            assert "".join(c.choices[0].delta.content or "" for c in chunks) == (
                "It is sunny in Paris.")
            assert chunks[-1].choices[0].finish_reason == "stop"
        else:
            assert reply.choices[0].message.content == "It is sunny in Paris."
            assert reply.choices[0].finish_reason == "stop"
            assert not reply.choices[0].message.tool_calls


def test_a_bad_tool_call_is_the_sdks_server_error(serve):
    sdk = client(serve("claude_synthetic_native_missing_argument.jsonl"))
    with pytest.raises(openai.InternalServerError) as exc:
        sdk.chat.completions.create(model="claude/haiku", messages=ASK, tools=TOOLS)
    assert exc.value.status_code == 502 and 'required argument "city"' in str(exc.value)
