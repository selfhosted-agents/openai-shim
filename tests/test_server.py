"""The server end to end: a real localhost socket in front of a fake CLI or a scripted provider.

Which transcripts are real: claude_stream.jsonl, chat_structured.jsonl and
chat_streamed_real.jsonl are captures of the installed CLI, minimised. chat_streamed.jsonl has
the record sequence of a partial-messages run but splits the answer into three deltas, since a
real run of a short reply produces only one. The error_* files carry the messages the CLI
prints for each failure.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import threading
import time
from pathlib import Path

import pytest

from openai_shim import cli as cli_module
from openai_shim import server as server_module
from openai_shim.providers.base import Done, Error, TextDelta, Usage
from openai_shim.router import Router
from openai_shim.server import API_KEY_ENV, Server, ServerConfig, is_loopback
from openai_shim.wire import ApiError

from .conftest import records
from .kit import FAKE_CLI, ScriptedProvider, is_running, wait_until

CHAT = "/v1/chat/completions"
KEY = "test-server-key-0123456789"


def bearer(key: str = KEY) -> dict:
    return {"Authorization": f"Bearer {key}"}


def error_of(resp, status: int, code: str) -> dict:
    assert resp.status == status, resp.body
    error = resp.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert error["code"] == code
    return error


def only_call(server) -> dict:
    calls = server.calls()
    assert len(calls) == 1, calls
    return calls[0]


def flag_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def request_dir(call: dict) -> str:
    """The request's temporary directory, which holds its system prompt. The claude CLI itself
    runs in one fixed, empty workspace instead (`providers.claude.workspace`)."""
    return os.path.dirname(flag_value(call["argv"], "--system-prompt-file"))


def post_raw(server, body: bytes, extra: bytes = b"") -> bytes:
    """A POST written by hand, and everything the server sends back until it closes."""
    sock = server.connect()
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 b"Content-Type: application/json\r\n" + extra + b"\r\n" + body)
    raw = b""
    while piece := sock.recv(65536):
        raw += piece
    sock.close()
    return raw


def scripted(*script, **options):
    provider = ScriptedProvider(script=script, **options)
    return provider, Router({provider.name: provider}, provider.name)


# ------------------------------------------------------------------- the small routes

def test_health_says_which_providers_can_run(serve):
    resp = serve().request("GET", "/health")
    assert resp.status == 200 and resp.json() == {"status": "ok", "providers": {"claude": True}}


def test_health_needs_the_key_when_one_is_set(serve):
    server = serve(api_key=KEY)
    error_of(server.request("GET", "/health"), 401, "invalid_api_key")
    error_of(server.request("GET", "/health", headers=bearer("not-the-key")), 401,
             "invalid_api_key")
    resp = server.request("GET", "/health", headers=bearer())
    assert resp.status == 200 and resp.json() == {"status": "ok", "providers": {"claude": True}}
    error_of(server.request("POST", "/health", headers=bearer()), 405, "method_not_allowed")


def test_health_is_ok_while_one_provider_can_run_and_degraded_when_none_can(serve_router):
    one, two = ScriptedProvider("one", [Done()]), ScriptedProvider("two", [Done()], up=False)
    mixed = serve_router(Router({"one": one, "two": two}, "one")).request("GET", "/health")
    assert mixed.status == 200
    assert mixed.json() == {"status": "ok", "providers": {"one": True, "two": False}}

    none = serve_router(Router({"two": two}, "two")).request("GET", "/health")
    assert none.status == 200, "still a 200, so a liveness probe passes: the server is up"
    assert none.json() == {"status": "degraded", "providers": {"two": False}}


def test_health_says_degraded_for_a_missing_cli_and_ok_once_it_appears(
        serve, tmp_path, monkeypatch):
    target = tmp_path / "late-claude"
    server = serve(provider_settings={"bin": str(target)})
    assert server.request("GET", "/health").json() == {
        "status": "degraded", "providers": {"claude": False}}
    target.write_text(Path(FAKE_CLI).read_text())
    target.chmod(0o755)
    assert server.chat().status == 200  # a chat request looks again
    monkeypatch.setattr(server_module, "HEALTH_CACHE_S", 0.0)  # the window has passed
    assert server.request("GET", "/health").json() == {
        "status": "ok", "providers": {"claude": True}}


class CountingProvider(ScriptedProvider):
    """A provider whose probe is slow, and counts how often it is asked."""

    def __init__(self, **options):
        super().__init__(**options)
        self.probes = 0

    async def probe(self) -> bool:
        self.probes += 1
        await asyncio.sleep(0.1)
        return self.up


def test_health_asks_each_provider_once_per_window_however_often_it_is_polled(
        serve_router, monkeypatch):
    provider = CountingProvider(script=[Done()], up=False)
    server = serve_router(Router({"scripted": provider}, "scripted"))
    started = provider.probes  # the server probed once when it started
    body = server.request("GET", "/health").json()
    assert body["providers"] == {"scripted": False}
    for _ in range(3):
        server.request("GET", "/health")
    assert provider.probes == started + 1, "four polls, one probe"

    provider.up = True  # installed since: the answer is stale for at most one window
    assert server.request("GET", "/health").json()["providers"] == {"scripted": False}
    monkeypatch.setattr(server_module, "HEALTH_CACHE_S", 0.0)  # the window has passed
    assert server.request("GET", "/health").json()["providers"] == {"scripted": True}
    assert provider.probes == started + 2


def test_polling_health_at_once_does_not_probe_at_once(serve_router):
    provider = CountingProvider(script=[Done()])
    server = serve_router(Router({"scripted": provider}, "scripted"))
    started = provider.probes
    threads = [threading.Thread(target=server.request, args=("GET", "/health"))
               for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert provider.probes == started + 1


def test_models_lists_the_prefixed_ids(serve):
    resp = serve().request("GET", "/v1/models")
    body = resp.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["claude/sonnet", "claude/opus", "claude/haiku"]
    assert all(m["object"] == "model" and m["owned_by"] == "claude" for m in body["data"])


def test_models_publish_a_context_length_only_where_the_provider_knows_one(serve):
    body = serve().request("GET", "/v1/models").json()
    assert {m["id"]: m.get("context_length") for m in body["data"]} == {
        "claude/sonnet": 200_000, "claude/opus": 200_000, "claude/haiku": 200_000}
    assert serve().request("GET", "/v1/models/claude/sonnet").json()["context_length"] == 200_000


def test_models_lists_only_what_a_provider_can_run_and_agrees_with_health(
        serve_router, monkeypatch):
    one = ScriptedProvider("one", [Done()])
    two = ScriptedProvider("two", [Done()], up=False)
    server = serve_router(Router({"one": one, "two": two}, "one"))

    def listed():
        return [m["id"] for m in server.request("GET", "/v1/models").json()["data"]]

    assert listed() == ["one/one", "one/two"], "two's ids are dropped while its CLI is down"
    assert server.request("GET", "/v1/models/one/one").status == 200
    error = error_of(server.request("GET", "/v1/models/two/one"), 404, "model_not_found")
    assert "two CLI cannot be run" in error["message"] and error["param"] == "model"

    one.up = False  # now nothing can run: an empty list, and /health says degraded
    monkeypatch.setattr(server_module, "HEALTH_CACHE_S", 0.0)
    assert listed() == []
    assert server.request("GET", "/health").json()["status"] == "degraded"

    two.up = True  # and it is listed again as soon as it can run
    assert listed() == ["two/one", "two/two"]
    assert server.request("GET", "/v1/models/two/one").status == 200
    error_of(server.request("GET", "/v1/models/one/one"), 404, "model_not_found")


def test_any_model_id_can_be_retrieved_or_used_under_a_known_provider(serve):
    server = serve()
    got = server.request("GET", "/v1/models/claude/claude-sonnet-4-5")
    assert got.status == 200 and got.json()["id"] == "claude/claude-sonnet-4-5"
    assert server.request("GET", "/v1/models/claude%2Fopus").json()["id"] == "claude/opus"
    assert server.request("GET", "/v1/models/sonnet").json()["owned_by"] == "claude"
    error_of(server.request("GET", "/v1/models/nope/x"), 404, "model_not_found")
    assert server.chat(model="claude/claude-sonnet-4-5").status == 200
    assert flag_value(only_call(server)["argv"], "--model") == "claude-sonnet-4-5"


@pytest.mark.parametrize("target, path", [
    ("/v1/models", "/models"),
    ("/models?x=1", "/models"),
    ("/health", "/health"),
    ("http://127.0.0.1:8765/v1/models", "/models"),
    ("http://localhost/v1/chat/completions?stream=1", "/chat/completions"),
    ("HTTPS://example.com:8443/health", "/health"),
    ("http://localhost", ""),
    ("//v1/models", "//v1/models"),
])
def test_an_absolute_form_target_is_routed_like_its_path(target, path):
    assert server_module._Request("GET", target, {}).path == path


def test_an_absolute_form_request_is_served(serve):
    server = serve()
    resp = server.request("GET", f"http://127.0.0.1:{server.port}/v1/models")
    assert resp.status == 200 and resp.json()["data"][0]["id"] == "claude/sonnet"
    assert server.request("GET", f"http://localhost:{server.port}/health").status == 200


def test_a_malformed_absolute_form_target_is_a_400(serve):
    sock = serve().connect()
    sock.sendall(b"GET http://[::1/v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
    assert b" 400 " in sock.recv(65536).split(b"\r\n", 1)[0]
    sock.close()


def test_a_base_url_without_v1_works_and_bad_routes_have_openai_shaped_errors(serve):
    server = serve()
    assert server.request("GET", "/models").status == 200
    assert server.request("POST", "/chat/completions",
                          {"model": "haiku", "messages": [{"role": "user", "content": "hi"}]}
                          ).status == 200
    error_of(server.request("GET", "/nope"), 404, "not_found")
    wrong = server.request("GET", CHAT)
    error_of(wrong, 405, "method_not_allowed")
    assert wrong.headers["allow"] == "POST"


# ----------------------------------------------------------------------- routing

def test_the_prefix_is_stripped_and_a_bare_id_goes_to_the_default_provider(serve):
    server = serve()
    assert server.chat(model="claude/sonnet").json()["model"] == "claude/sonnet"
    assert server.chat(model="opus").json()["model"] == "opus"
    models = [flag_value(c["argv"], "--model") for c in server.calls()]
    assert models == ["sonnet", "opus"]


def test_an_unknown_provider_is_a_404_and_nothing_runs(serve):
    server = serve()
    error = error_of(server.chat(model="gemini/pro"), 404, "model_not_found")
    assert error["param"] == "model" and "claude" in error["message"]
    assert server.calls() == []


def test_a_model_that_could_be_read_as_a_flag_is_a_400_and_nothing_runs(serve):
    server = serve()
    error_of(server.chat(model="claude/--dangerously-skip-permissions"), 400, "invalid_value")
    error_of(server.chat(model="-x"), 400, "invalid_value")
    assert server.calls() == []


def test_requests_are_routed_by_prefix_between_providers(serve_router):
    one, two = ScriptedProvider("one", [TextDelta("from one"), Done()]), ScriptedProvider(
        "two", [TextDelta("from two"), Done()])
    server = serve_router(Router({"one": one, "two": two}, "one"))
    texts = {m: server.chat(model=m).json()["choices"][0]["message"]["content"]
             for m in ("one/x", "two/x", "x")}
    assert texts == {"one/x": "from one", "two/x": "from two", "x": "from one"}
    assert [r[0].model for r in one.requests + two.requests] == ["x", "x", "x"]
    assert [m["id"] for m in server.request("GET", "/v1/models").json()["data"]] == [
        "one/one", "one/two", "two/one", "two/two"]


# ----------------------------------------------------------------- non-streaming

def test_a_completion_has_the_openai_shape_and_the_clis_own_usage(serve):
    server = serve("claude_stream.jsonl")
    resp = server.chat([{"role": "user", "content": "Reply with OK"}], model="claude/haiku")

    assert resp.status == 200 and resp.headers["content-type"] == "application/json"
    body = resp.json()
    assert body["object"] == "chat.completion" and body["id"].startswith("chatcmpl-")
    assert isinstance(body["created"], int) and body["model"] == "claude/haiku"
    choice, = body["choices"]
    assert choice["index"] == 0 and choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": "OK", "refusal": None}
    # modelUsage: 531 input + 20000 cache read + 7000 cache write, 81 output. The streamed
    # turn alone says 10 and 4; the rest is work the CLI did that never shows as a turn.
    assert body["usage"] == {
        "prompt_tokens": 531 + 20000 + 7000, "completion_tokens": 81,
        "total_tokens": 531 + 20000 + 7000 + 81,
        "prompt_tokens_details": {"cached_tokens": 20000},
        "completion_tokens_details": {"reasoning_tokens": 0}}
    assert body["x_cost_usd"] == pytest.approx(0.0173709)


def test_the_cost_is_left_out_when_the_cli_did_not_report_one(serve, tmp_path):
    transcript = tmp_path / "nocost.jsonl"
    source = records("claude_stream.jsonl")
    result = source[-1]
    result.pop("total_cost_usd")
    for usage in result["modelUsage"].values():
        usage.pop("costUSD")
    transcript.write_text("\n".join(json.dumps(r) for r in source))
    body = serve(str(transcript)).chat().json()
    assert "x_cost_usd" not in body and body["usage"]["completion_tokens"] == 81


def test_the_request_becomes_one_stateless_run_of_a_plain_model(serve):
    server = serve()
    server.chat([
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "- second question"},
    ], reasoning_effort="high")

    call = only_call(server)
    argv = call["argv"]
    assert flag_value(argv, "--model") == "haiku"
    assert flag_value(argv, "--effort") == "high"
    assert flag_value(argv, "--tools") == "", "built-in tools are off"
    assert flag_value(argv, "--max-turns") == "1"
    assert call["system_prompt"] == "Be terse." and "--system-prompt" not in argv
    assert not {"--resume", "--continue", "--permission-mode"} & set(argv)
    assert "--session-id" not in argv or "--no-session-persistence" in argv, "a fixed id, never a stored session"
    assert not any("dangerously" in a for a in argv)

    # The conversation is on stdin, so it is not in the process list and a leading dash
    # cannot be read as an option.
    assert "first question" not in " ".join(argv)
    stdin = call["stdin"]
    assert stdin.index("first question") < stdin.index("first answer") < stdin.index(
        "- second question")
    blocks = [b["text"] for b in json.loads(stdin)["message"]["content"]]
    assert blocks[-1] == '<m role="user">\n- second question\n</m>', "one content block per message"


def test_each_request_gets_a_fresh_temporary_directory_that_is_removed(serve):
    server = serve()
    server.chat()
    server.chat()
    first, second = (request_dir(c) for c in server.calls())
    assert first != second
    assert wait_until(lambda: not os.path.exists(first) and not os.path.exists(second))
    assert not os.path.realpath(first).startswith(os.path.realpath(os.getcwd()))
    ran = {c["cwd"] for c in server.calls()}
    assert len(ran) == 1 and first not in ran, "the CLI runs in the same workspace each time"


def test_the_child_environment_is_scrubbed_of_credentials(serve, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "server-key-canary")
    monkeypatch.setenv("UNRELATED_SERVICE_TOKEN", "token-canary")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "cli-key")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "login-token")
    monkeypatch.setenv("DEPLOY_API_KEY", "deploy-key")
    server = serve(api_key="server-key-canary", pass_env=("DEPLOY_API_KEY",))
    assert server.chat(headers=bearer("server-key-canary")).status == 200
    names = only_call(server)["env"]
    assert API_KEY_ENV not in names, "the server's own key must not reach the child"
    assert "UNRELATED_SERVICE_TOKEN" not in names
    assert "ANTHROPIC_API_KEY" in names and "CLAUDE_CODE_OAUTH_TOKEN" in names
    assert "DEPLOY_API_KEY" in names, "--pass-env is deliberate and honoured"


def test_without_plan_login_a_plan_token_never_reaches_the_child_but_the_key_does(
        serve, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat-test-0000")
    server = serve(plan_login=False)
    assert server.chat().status == 200
    names = only_call(server)["env"]
    assert "ANTHROPIC_API_KEY" in names and "CLAUDE_CODE_OAUTH_TOKEN" not in names


def test_without_plan_login_and_no_key_every_route_says_the_provider_is_not_ready(
        serve, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat-test-0000")  # a plan token is no key
    server = serve(plan_login=False)
    error = error_of(server.chat(), 401, "not_authenticated")
    assert error["type"] == "authentication_error"
    assert "No API key for claude: set ANTHROPIC_API_KEY (recommended)" in error["message"]
    assert "--plan-login" in error["message"] and "sk-ant-oat-test-0000" not in error["message"]
    error_of(server.chat(stream=True), 401, "not_authenticated")
    assert server.calls() == [], "the CLI was never run"
    assert server.request("GET", "/health").json() == {"status": "degraded", "providers": {"claude": False}}
    assert server.request("GET", "/v1/models").json()["data"] == []
    error_of(server.request("GET", "/v1/models/claude/haiku"), 404, "model_not_found")


def test_without_plan_login_a_key_in_the_environment_is_what_makes_it_ready(serve, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0000")
    server = serve(plan_login=False)
    assert server.chat().status == 200
    assert server.request("GET", "/health").json() == {"status": "ok", "providers": {"claude": True}}


def test_with_plan_login_a_provider_with_no_key_runs_on_the_clis_own_sign_in(serve, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    server = serve(plan_login=True)
    assert server.chat().status == 200
    assert server.request("GET", "/health").json()["providers"] == {"claude": True}


def test_ignored_parameters_are_named_in_a_response_header(serve):
    server = serve()
    resp = server.chat(temperature=0.1, top_p=0.5, stop=["x"], max_tokens=10)
    assert resp.status == 200
    assert resp.headers["x-ignored-params"] == "max_tokens, stop, temperature, top_p"
    assert "x-ignored-params" not in server.chat().headers
    streamed = server.chat(stream=True, temperature=0)
    assert streamed.headers["x-ignored-params"] == "temperature"


def test_the_cli_missing_a_flag_adds_to_the_ignored_header(serve):
    server = serve(env={"FAKE_CLI_OMIT": "--effort"})
    resp = server.chat(temperature=0.1, reasoning_effort="high")
    assert resp.headers["x-ignored-params"] == "reasoning_effort, temperature"
    assert "--effort" not in only_call(server)["argv"]


def test_the_ignored_header_cannot_be_used_to_inject_headers(serve):
    resp = serve().chat(**{"evil\r\nX-Injected: 1": 1})
    assert resp.status == 200 and "x-injected" not in resp.headers
    assert "\r" not in resp.headers["x-ignored-params"]


def test_structured_output_comes_back_as_the_message_content(serve):
    server = serve("chat_structured.jsonl")
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    resp = server.chat(response_format={
        "type": "json_schema", "json_schema": {"name": "person", "schema": schema}})
    assert resp.status == 200
    assert json.loads(resp.json()["choices"][0]["message"]["content"]) == {
        "name": "Emma Chen", "age": 28}
    assert json.loads(flag_value(only_call(server)["argv"], "--json-schema")) == schema


# --------------------------------------------------------------------- streaming

def test_a_stream_is_a_role_chunk_deltas_a_finish_a_usage_chunk_and_done(serve):
    server = serve("chat_streamed.jsonl")
    resp = server.chat(stream=True, stream_options={"include_usage": True}, model="claude/haiku")

    assert resp.status == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["transfer-encoding"] == "chunked"
    events = resp.sse()
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert len({c["id"] for c in chunks}) == 1
    assert all(c["object"] == "chat.completion.chunk" and c["model"] == "claude/haiku"
               for c in chunks)

    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    deltas = [c["choices"][0]["delta"]["content"] for c in chunks[1:-2]]
    assert deltas == ["Hel", "lo ", "there"], "real token deltas, and the full text not again"
    finish = chunks[-2]
    assert finish["choices"][0]["finish_reason"] == "stop" and finish["choices"][0]["delta"] == {}
    usage = chunks[-1]
    assert usage["choices"] == []
    assert usage["usage"]["prompt_tokens"] == 12 and usage["usage"]["completion_tokens"] == 3
    assert all(c["usage"] is None for c in chunks[:-1]), "OpenAI puts usage: null on the rest"


def test_there_is_no_usage_chunk_unless_it_was_asked_for(serve):
    events = serve("chat_streamed.jsonl").chat(stream=True).sse()
    assert events[-1] == "[DONE]"
    assert not any(isinstance(e, dict) and e["choices"] == [] for e in events)
    assert all("usage" not in e for e in events[:-1])


def test_the_wire_framing_is_valid_chunked_encoding_ending_in_the_terminator(serve):
    server = serve("chat_streamed.jsonl")
    sock = server.connect()
    body = json.dumps({"model": "haiku", "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}).encode()
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                 % (len(body), body))
    raw = b""
    while not raw.endswith(b"0\r\n\r\n"):
        piece = sock.recv(65536)
        assert piece, f"closed before the chunked terminator: {raw!r}"
        raw += piece
    head, _, rest = raw.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200 OK")
    assert b"Transfer-Encoding: chunked" in head and b"Connection: close" in head

    payload = b""
    while rest != b"0\r\n\r\n":
        size_line, _, rest = rest.partition(b"\r\n")
        size = int(size_line, 16)
        payload += rest[:size]
        assert rest[size:size + 2] == b"\r\n", "each chunk ends with CRLF"
        rest = rest[size + 2:]
    assert payload.endswith(b"data: [DONE]\n\n")
    sock.close()


def test_deltas_arrive_while_the_model_is_still_working(serve):
    server = serve("chat_streamed.jsonl", env={"FAKE_CLI_DELAY": "0.3"})
    conn, resp = server.open("POST", CHAT, {
        "model": "haiku", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    arrivals = []
    started = time.monotonic()
    while line := resp.readline():
        if line.startswith(b"data: "):
            arrivals.append((time.monotonic() - started, line.strip()))
    conn.close()
    assert arrivals[-1][1] == b"data: [DONE]"
    first_text = next(t for t, line in arrivals if b'"Hel"' in line)
    assert arrivals[-1][0] - first_text > 0.5, "the first delta should reach the client early"


def test_a_cli_without_partial_messages_streams_per_assistant_record(serve):
    server = serve("claude_stream.jsonl", env={"FAKE_CLI_OMIT": "--include-partial-messages"})
    events = server.chat(stream=True).sse()
    texts = [e["choices"][0]["delta"].get("content") for e in events[:-1] if e["choices"]]
    assert texts.count("OK") == 1
    assert "--include-partial-messages" not in only_call(server)["argv"]


def test_a_stream_with_a_schema_sends_the_structured_answer_whole(serve):
    events = serve("chat_structured.jsonl").chat(
        stream=True, response_format={"type": "json_object"}).sse()
    texts = [e["choices"][0]["delta"].get("content") for e in events[:-1] if e["choices"]]
    assert json.loads("".join(t for t in texts if t)) == {"name": "Emma Chen", "age": 28}


# ----------------------------------------- when the status line goes out, by script

def test_the_status_is_held_back_until_the_first_text_so_an_early_error_is_http(serve_router):
    provider, router = scripted(0.3, Error("auth", "log in"))
    server = serve_router(router)
    resp = server.chat(stream=True)
    assert resp.headers["content-type"] == "application/json", "not an SSE body behind a 200"
    error_of(resp, 401, "not_authenticated")


def test_an_error_after_text_is_an_sse_error_then_done(serve_router):
    provider, router = scripted(TextDelta("Hel"), Error("unavailable", "overloaded", "upstream"))
    resp = serve_router(router).chat(stream=True)
    assert resp.status == 200 and resp.headers["content-type"].startswith("text/event-stream")
    events = resp.sse()
    assert events[-1] == "[DONE]"
    assert events[1]["choices"][0]["delta"] == {"content": "Hel"}
    assert events[2] == {"error": {"message": "overloaded", "type": "server_error",
                                   "param": None, "code": "upstream"}}


def test_a_json_request_fails_as_plain_http_whatever_came_before(serve_router):
    provider, router = scripted(TextDelta("partial"), Error("rate_limit", "slow down"))
    error_of(serve_router(router).chat(), 429, "rate_limited")


def test_a_provider_that_stops_without_finishing_is_an_internal_error(serve_router):
    provider, router = scripted(TextDelta("partial"))
    server = serve_router(router)
    error_of(server.chat(), 500, "internal_error")
    events = server.chat(stream=True).sse()  # text had gone out, so the error rides the stream
    assert events[-2]["error"]["code"] == "internal_error" and events[-1] == "[DONE]"


def test_keepalives_start_the_stream_early_and_an_error_after_them_is_an_sse_error(
        serve_router, monkeypatch):
    monkeypatch.setattr(server_module, "KEEPALIVE_S", 0.2)
    provider, router = scripted(1.0, Error("timeout", "too slow"))
    resp = serve_router(router).chat(stream=True)
    assert resp.status == 200 and b": keep-alive" in resp.body
    events = resp.sse()
    assert events[-1] == "[DONE]" and events[-2]["error"]["code"] == "timeout"
    late, router = scripted(0.7, TextDelta("late"), Done())
    resp = serve_router(router).chat(stream=True)
    assert b": keep-alive" in resp.body and b'"late"' in resp.body


def test_a_provider_that_cannot_stream_gets_a_non_streaming_request_and_still_streams(
        serve_router):
    provider, router = scripted(TextDelta("whole reply"), Usage(5, 2), Done(), streams_tokens=False)
    events = serve_router(router).chat(stream=True, stream_options={"include_usage": True}).sse()
    assert provider.requests[0][0].stream is False
    texts = [e["choices"][0]["delta"].get("content") for e in events[:-1] if e["choices"]]
    assert "whole reply" in texts and events[-2]["usage"]["completion_tokens"] == 2


def test_a_run_with_no_usage_sends_no_usage_chunk_and_no_zeros(serve_router):
    provider, router = scripted(TextDelta("hi"), Done())
    server = serve_router(router)
    events = server.chat(stream=True, stream_options={"include_usage": True}).sse()
    assert events[-1] == "[DONE]" and not any("usage" in e and e["usage"] for e in events[:-1])
    assert "usage" not in server.chat().json()


def test_what_the_provider_ignores_is_merged_into_the_header(serve_router):
    provider, router = scripted(TextDelta("x"), Done(), ignored=("reasoning_effort",))
    resp = serve_router(router).chat(temperature=1)
    assert resp.headers["x-ignored-params"] == "reasoning_effort, temperature"


def test_a_provider_that_raises_is_a_500_that_leaks_nothing(serve_router):
    class Broken(ScriptedProvider):
        async def run(self, req, cwd, deadline):
            raise RuntimeError("secret internals")
            yield  # pragma: no cover

    provider = Broken("broken")
    resp = serve_router(Router({"broken": provider}, "broken")).chat()
    error = error_of(resp, 500, "internal_error")
    assert "secret internals" not in error["message"]


def test_the_directory_exists_while_the_provider_runs_and_the_deadline_is_in_the_future(
        serve_router):
    provider, router = scripted(TextDelta("x"), Done())
    server = serve_router(router, timeout_s=100)
    before = time.monotonic()
    server.chat()
    req, cwd, deadline = provider.requests[0]
    assert provider.cwds_existed == [True]
    assert wait_until(lambda: not os.path.exists(cwd)), "the directory is removed afterwards"
    assert before + 99 < deadline < time.monotonic() + 101


# ------------------------------------------------------------------------- auth

def test_a_request_without_the_key_is_401_and_never_reaches_the_cli(serve):
    server = serve(api_key=KEY)
    resp = server.chat()
    error_of(resp, 401, "invalid_api_key")
    assert resp.headers["www-authenticate"] == "Bearer"
    assert server.calls() == []
    assert server.request("GET", "/v1/models").status == 401


def test_a_wrong_key_is_401_and_is_not_echoed(serve):
    server = serve(api_key=KEY)
    resp = server.chat(headers=bearer("not-the-key"))
    error_of(resp, 401, "invalid_api_key")
    assert b"not-the-key" not in resp.body and KEY.encode() not in resp.body
    assert server.chat(headers={"Authorization": f"Basic {KEY}"}).status == 401
    assert server.chat(headers=bearer()).status == 200, "the right key is accepted"
    assert server.request("GET", "/v1/models", headers=bearer()).status == 200


def test_the_key_is_compared_in_constant_time(serve, monkeypatch):
    seen = []
    real = hmac.compare_digest

    def spy(a, b):
        seen.append((a, b))
        return real(a, b)

    monkeypatch.setattr(hmac, "compare_digest", spy)
    serve(api_key=KEY).chat(headers=bearer())
    assert seen == [(KEY.encode(), KEY.encode())]


# ----------------------------------------------------------- binding and hosts

def test_which_addresses_count_as_loopback():
    for host in ("127.0.0.1", "127.8.8.8", "localhost", "::1", "[::1]"):
        assert is_loopback(host), host
    for host in ("0.0.0.0", "::", "192.0.2.20", "example.com", ""):
        assert not is_loopback(host), host


def test_a_non_loopback_bind_needs_a_key():
    from openai_shim.config import ConfigError

    for host in ("0.0.0.0", "::", "myhost.example"):
        with pytest.raises(ConfigError) as exc:
            ServerConfig(host=host)
        assert API_KEY_ENV in str(exc.value)
        ServerConfig(host=host, api_key=KEY)
    ServerConfig(host="127.0.0.1")


def test_plan_login_binds_only_to_loopback_even_with_a_key():
    from openai_shim.config import ConfigError

    # A name is refused whatever it resolves to now: that can change after the check.
    for host in ("0.0.0.0", "::", "[::]", "", "0", "192.0.2.20", "myhost.example", "localhost.example"):
        for key in (None, KEY):
            with pytest.raises(ConfigError, match="plan sign-in"):
                ServerConfig(host=host, api_key=key, plan_login=True)
    for host in ("127.0.0.1", "::1", "localhost"):
        ServerConfig(host=host, plan_login=True)


@pytest.mark.parametrize("plan_login", [True, False])
def test_plan_login_is_refused_when_localhost_resolves_elsewhere(monkeypatch, plan_login):
    """An edited hosts file can point `localhost` at a network address."""
    import socket

    from openai_shim.config import ConfigError

    from .kit import make_router

    bound = []

    async def resolve(self, host, port, **kw):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in ("127.0.0.1", "192.0.2.20")]

    async def bind(*args, **kwargs):
        bound.append(args)
        raise OSError("stop here")

    monkeypatch.setattr(asyncio.base_events.BaseEventLoop, "getaddrinfo", resolve)
    monkeypatch.setattr(asyncio, "start_server", bind)
    server = Server(ServerConfig(host="localhost", port=0, plan_login=plan_login), make_router())
    with pytest.raises(ConfigError if plan_login else OSError):
        asyncio.run(server.start())
    assert bool(bound) is not plan_login, "refused before anything listens"


@pytest.mark.parametrize("fields", [
    {"timeout_s": float("nan")}, {"timeout_s": float("inf")}, {"timeout_s": 0.0},
    {"timeout_s": -1.0}, {"port": 70000}, {"max_concurrency": 0}, {"max_body_bytes": 0},
])
def test_a_config_is_checked_when_it_is_built_and_refuses_nonsense(fields):
    from openai_shim.config import ConfigError

    with pytest.raises(ConfigError):
        ServerConfig(**fields)
    assert not hasattr(ServerConfig, "validate"), "validated once, at construction"


def test_without_a_key_a_foreign_host_header_is_refused(serve):
    """DNS rebinding: a page on another origin that resolves its own name to 127.0.0.1 sends
    that name as the Host header. A key makes that moot, so it is only checked without one."""
    server = serve()
    error_of(server.chat(headers={"Host": "attacker.example"}), 403, "host_not_allowed")
    assert server.chat(headers={"Host": "localhost:8765"}).status == 200
    assert server.chat(headers={"Host": "[::1]:8765"}).status == 200
    assert len(server.calls()) == 2


def test_the_host_refusal_names_the_fix_and_the_fix_works_from_a_container(serve):
    """host.docker.internal is what a container calls the host: without a key it is a 403 that
    says what to do, and with the key the same request is served."""
    docker = {"Host": "host.docker.internal:8765"}
    error = error_of(serve().chat(headers=docker), 403, "host_not_allowed")
    assert "'host.docker.internal:8765'" in error["message"]
    assert API_KEY_ENV in error["message"] and "bearer" in error["message"]
    assert "--key auto" in error["message"]

    server = serve(api_key=KEY)
    error_of(server.chat(headers=docker), 401, "invalid_api_key")
    assert server.chat(headers={**docker, **bearer()}).status == 200


def test_a_form_post_is_refused_so_a_web_page_cannot_fire_one_blind(serve):
    server = serve()
    error_of(server.request("POST", CHAT, b'{"model":"haiku"}', {"Content-Type": "text/plain"}),
             415, "unsupported_media_type")
    assert server.request("POST", CHAT, b"model=haiku", {}).status == 415
    assert server.calls() == []


# ------------------------------------------------------------ bad requests (400)

def test_an_image_reaches_the_cli_and_a_bad_one_or_audio_is_a_400_that_never_starts_it(serve):
    server = serve()
    link = {"type": "image_url", "image_url": {"url": "http://example.invalid/cat.png"}}
    error = error_of(server.chat([{"role": "user", "content": [link]}]), 400, "invalid_image_url")
    assert error["param"] == "messages[0].content[0].image_url"
    audio = {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}
    error_of(server.chat([{"role": "user", "content": [audio]}]), 400, "unsupported_content_type")
    assert server.calls() == []
    link["image_url"]["url"] = "https://example.invalid/cat.png"
    assert server.chat([{"role": "user", "content": [{"type": "text", "text": "what is this"}, link]}]).status == 200
    [call] = server.calls()
    assert json.loads(call["stdin"])["message"]["content"][-1] == {
        "type": "image", "source": {"type": "url", "url": "https://example.invalid/cat.png"}}


def test_legacy_functions_and_n_above_one_are_a_400(serve):
    server = serve()
    for fields in ({"functions": [{"name": "f"}]}, {"function_call": {"name": "f"}}, {"n": 2}):
        error_of(server.chat(**fields), 400, "unsupported_parameter")
    error_of(server.chat(tools=[{"type": "web_search"}]), 400, "invalid_value")
    assert server.calls() == []


def test_invalid_json_and_a_missing_length_are_clear_errors(serve):
    server = serve()
    error_of(server.request("POST", CHAT, b"{not json", {"Content-Type": "application/json"}),
             400, "invalid_json")
    assert b" 411 " in post_raw(server, b"").split(b"\r\n", 1)[0]


def test_absurdly_nested_json_is_a_400_not_a_crash(serve):
    error_of(serve().request("POST", CHAT, b"[" * 200_000, {"Content-Type": "application/json"}),
             400, "invalid_json")


def test_a_malformed_request_line_is_a_400(serve):
    sock = serve().connect()
    sock.sendall(b"NONSENSE\r\n\r\n")
    assert b" 400 " in sock.recv(65536).split(b"\r\n", 1)[0]
    sock.close()


# ------------------------------------------------------------------ body limits

def test_a_body_over_the_cap_is_413_and_never_parsed(serve):
    server = serve(max_body_bytes=2048)
    big = {"model": "haiku", "messages": [{"role": "user", "content": "x" * 50_000}]}
    error_of(server.request("POST", CHAT, big), 413, "request_too_large")
    assert server.calls() == []
    assert server.chat([{"role": "user", "content": "small"}]).status == 200


def test_a_chunked_body_is_counted_against_the_cap_too(serve):
    server = serve(max_body_bytes=1024)
    payload = json.dumps({"model": "haiku",
                          "messages": [{"role": "user", "content": "y" * 4000}]}).encode()
    raw = post_raw(server, b"%x\r\n" % len(payload) + payload + b"\r\n0\r\n\r\n",
                   b"Transfer-Encoding: chunked\r\n")
    assert b" 413 " in raw.split(b"\r\n", 1)[0] and server.calls() == []


def test_a_chunked_request_body_within_the_cap_is_accepted(serve):
    payload = json.dumps({"model": "haiku",
                          "messages": [{"role": "user", "content": "hello"}]}).encode()
    half = len(payload) // 2
    raw = post_raw(serve(), b"%x\r\n%s\r\n%x\r\n%s\r\n0\r\n\r\n" % (
        half, payload[:half], len(payload) - half, payload[half:]),
        b"Transfer-Encoding: chunked\r\n")
    assert raw.startswith(b"HTTP/1.1 200") and b'"content":"OK"' in raw


@pytest.mark.parametrize("length", [
    "²", "¹", "+5", "-1", "1_0", "0x10", "5, 5", "1e3", "5.0", "", "9" * 5000, "9" * 19,
])
def test_a_content_length_that_is_not_plain_ascii_digits_is_a_400(length):
    request = server_module._Request(
        "POST", "/v1/chat/completions", {"content-length": length})
    with pytest.raises(ApiError) as exc:
        _ = request.content_length
    assert exc.value.status == 400


def test_content_lengths_that_are_digits_are_read():
    for text, number in (("0", 0), ("17", 17), ("007", 7), ("9" * 18, 10**18 - 1)):
        request = server_module._Request("POST", "/", {"content-length": text})
        assert request.content_length == number
    assert server_module._Request("POST", "/", {}).content_length is None


def test_a_bad_content_length_on_the_wire_is_a_400_and_nothing_runs(serve):
    server = serve()
    for length in ("²".encode("latin-1"), b"-1", b"0x10", b"9" * 5000):
        raw = post_raw(server, b"{}", b"Content-Length: " + length + b"\r\n")
        assert raw.startswith(b"HTTP/1.1 400"), (length[:10], raw[:60])
    assert server.calls() == []


def read_chunked(data: bytes, limit: int = 1024) -> bytes:
    async def go():
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        return await server_module._read_chunked(reader, limit)

    return asyncio.run(go())


@pytest.mark.parametrize("data, body", [
    (b"5\r\nhello\r\n0\r\n\r\n", b"hello"),
    (b"A\r\n0123456789\r\n0\r\n\r\n", b"0123456789"),
    (b"a\r\n0123456789\r\n0\r\n\r\n", b"0123456789"),
    (b"5;name=value\r\nhello\r\n0;done\r\nTrailer: x\r\n\r\n", b"hello"),
    (b"2 ;ext\r\nhi\r\n0\r\n\r\n", b"hi"),
])
def test_chunk_sizes_are_hex_digits_with_an_optional_extension(data, body):
    assert read_chunked(data) == body


@pytest.mark.parametrize("size", [
    b"-5", b"+5", b"0x5", b"0X5", b"5_0", b"5 5", b"g", b"", b"  ", b"\xb2", b"1" * 17,
])
def test_any_other_chunk_size_is_a_400_not_a_crash(size):
    with pytest.raises(ApiError) as exc:
        read_chunked(size + b"\r\nhello\r\n0\r\n\r\n")
    assert exc.value.status == 400


def test_a_malformed_chunk_size_on_the_wire_is_a_400(serve):
    server = serve()
    for size in (b"-5", b"0x5", b"5_0"):
        raw = post_raw(server, size + b"\r\nhello\r\n0\r\n\r\n",
                       b"Transfer-Encoding: chunked\r\n")
        assert raw.startswith(b"HTTP/1.1 400"), (size, raw[:60])
    assert server.calls() == []


def test_text_that_cannot_be_encoded_is_a_400_naming_the_field_and_nothing_runs(serve):
    server = serve()
    body = (b'{"model": "haiku", "messages": [{"role": "user", "content": "hi"},'
            b' {"role": "assistant", "content": "ok"},'
            b' {"role": "user", "content": "hi\\ud800"}]}')
    resp = server.request("POST", CHAT, body, {"Content-Type": "application/json"})
    error = error_of(resp, 400, "invalid_value")
    assert error["param"] == "messages[2].content" and "ud800" not in resp.body.decode()
    assert server.calls() == []
    pair = body.replace(b"hi\\ud800", b"\\ud83d\\ude00")  # a surrogate pair is an emoji
    assert server.request("POST", CHAT, pair, {"Content-Type": "application/json"}).status == 200


def test_expect_continue_gets_a_go_ahead_before_the_body(serve):
    server = serve()
    payload = json.dumps({"model": "haiku",
                          "messages": [{"role": "user", "content": "hello"}]}).encode()
    sock = server.connect()
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 b"Content-Type: application/json\r\nExpect: 100-continue\r\n"
                 b"Content-Length: %d\r\n\r\n" % len(payload))
    assert sock.recv(64).startswith(b"HTTP/1.1 100 Continue")
    sock.sendall(payload)
    raw = b""
    while chunk := sock.recv(65536):
        raw += chunk
    assert b"HTTP/1.1 200" in raw
    sock.close()


# ------------------------------------------------------- a client that stops reading

class Stuck:
    """A writer whose peer never reads: it takes data and never finishes draining."""

    def __init__(self):
        self.aborted = False
        self.written = b""
        self.transport = self

    def abort(self):
        self.aborted = True

    def write(self, data):
        self.written += data

    async def drain(self):
        await asyncio.Event().wait()


def test_a_write_to_a_client_that_never_reads_times_out_and_aborts(monkeypatch):
    monkeypatch.setattr(server_module, "WRITE_TIMEOUT_S", 0.05)
    for send in (lambda w: server_module._write_chunk(w, b"data"),
                 lambda w: server_module._send_json(w, 200, {"a": 1})):
        writer = Stuck()
        with pytest.raises(ConnectionError):
            asyncio.run(send(writer))
        assert writer.aborted and writer.written, "dropped hard, not closed politely"


def test_a_client_that_stops_reading_releases_its_slot_and_its_directory(
        serve_router, monkeypatch):
    monkeypatch.setattr(server_module, "WRITE_TIMEOUT_S", 0.3)
    flood = ScriptedProvider("flood", [TextDelta("x" * 262_144)] * 300 + [Done()])
    ok = ScriptedProvider("ok", [TextDelta("fine"), Done()])
    server = serve_router(Router({"flood": flood, "ok": ok}, "ok"), max_concurrency=1)

    body = json.dumps({"model": "flood/x", "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}).encode()
    stalled = server.connect()  # asks for a stream and then never reads a byte of it
    stalled.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                    b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                    % (len(body), body))
    assert wait_until(lambda: flood.requests), "the stream never started"
    cwd = flood.requests[0][1]

    # With one slot, the next request can only be served once the stalled one has let go.
    resp = server.chat(model="ok/x")
    assert resp.status == 200 and resp.json()["choices"][0]["message"]["content"] == "fine"
    assert wait_until(lambda: not os.path.exists(cwd)), "the directory outlived the client"
    stalled.close()


# ------------------------------------------------------------- the CLI failing

def test_a_missing_cli_is_a_503_for_both_modes_and_health_says_so(serve):
    server = serve(provider_settings={"bin": "/nonexistent/path/to/claude"})
    assert server.request("GET", "/health").json()["providers"] == {"claude": False}
    for stream in (False, True):
        error = error_of(server.chat(stream=stream), 503, "cli_not_found")
        assert "--bin claude=PATH" in error["message"] and error["type"] == "server_error"


def test_the_cli_is_looked_for_again_when_it_appears(serve, tmp_path):
    target = tmp_path / "late-claude"
    server = serve(provider_settings={"bin": str(target)})
    error_of(server.chat(), 503, "cli_not_found")
    target.write_text(Path(FAKE_CLI).read_text())
    target.chmod(0o755)
    assert server.chat().status == 200
    assert server.request("GET", "/health").json()["providers"] == {"claude": True}


@pytest.mark.parametrize("transcript, status, code, mentions", [
    ("error_not_logged_in.jsonl", 401, "not_authenticated", "/login"),
    ("error_rate_limited.jsonl", 429, "rate_limited", "limit"),
    ("error_bad_model.jsonl", 404, "model_not_found", "model"),
])
def test_a_failing_run_is_a_real_http_error_before_any_stream_starts(
        serve, transcript, status, code, mentions):
    server = serve(transcript, env={"FAKE_CLI_MODE": "fail", "FAKE_CLI_EXIT": "1"})
    for stream in (False, True):
        resp = server.chat(stream=stream)
        assert resp.headers["content-type"] == "application/json", "not an SSE body with a 200"
        assert mentions in error_of(resp, status, code)["message"]


def test_a_timeout_is_a_504_and_the_child_is_stopped(serve, tmp_path):
    pids = tmp_path / "pids.json"
    server = serve(timeout_s=1.0, env={"FAKE_CLI_MODE": "hang", "FAKE_CLI_PIDS": str(pids)})
    started = time.monotonic()
    error = error_of(server.chat(), 504, "timeout")
    assert time.monotonic() - started < 15 and "--timeout" in error["message"]
    found = json.loads(pids.read_text())
    assert wait_until(lambda: not is_running(found["child"]))
    assert wait_until(lambda: not is_running(found["grandchild"]))
    assert not os.path.exists(request_dir(only_call(server))), "the directory goes after the stop"


@pytest.mark.parametrize("stream", [False, True])
def test_a_client_that_disconnects_takes_the_child_and_its_children_with_it(
        serve, tmp_path, stream):
    pids = tmp_path / "pids.json"
    server = serve(env={"FAKE_CLI_MODE": "hang", "FAKE_CLI_PIDS": str(pids)})
    body = json.dumps({"model": "haiku", "stream": stream,
                       "messages": [{"role": "user", "content": "hi"}]}).encode()
    sock = server.connect()
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                 % (len(body), body))

    assert wait_until(pids.exists), "the fake CLI never started"
    time.sleep(0.2)
    found = json.loads(pids.read_text())
    assert is_running(found["child"]) and is_running(found["grandchild"])

    sock.close()
    assert wait_until(lambda: not is_running(found["child"])), "the child outlived its client"
    assert wait_until(lambda: not is_running(found["grandchild"])), (
        "the child's own child outlived its client: only the child was signalled")
    assert wait_until(lambda: not os.path.exists(request_dir(only_call(server))))


def _starts_and_ends(server):
    records = [json.loads(line) for line in server.log.read_text().splitlines()]
    return ([r["time"] for r in sorted(records, key=lambda r: r["time"]) if r["event"] == "start"],
            [r["time"] for r in sorted(records, key=lambda r: r["time"]) if r["event"] == "end"])


def _two_at_once(server):
    threads = [threading.Thread(target=server.chat) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    return _starts_and_ends(server)


def test_concurrency_is_limited_by_the_semaphore(serve):
    starts, ends = _two_at_once(serve("chat_streamed.jsonl", max_concurrency=1,
                                      env={"FAKE_CLI_DELAY": "0.08"}))
    assert starts[1] >= ends[0], "the second run began before the first had finished"


def test_without_the_limit_the_same_two_requests_overlap(serve):
    """The negative control for the test above: the limit is what serialises them."""
    starts, ends = _two_at_once(serve("chat_streamed.jsonl", max_concurrency=2,
                                      env={"FAKE_CLI_DELAY": "0.08"}))
    assert starts[1] < ends[0]


def test_time_spent_queued_does_not_count_against_the_timeout(serve):
    server = serve("chat_streamed.jsonl", max_concurrency=1, timeout_s=2.5,
                   env={"FAKE_CLI_DELAY": "0.15"})  # about 1.5 s a run, 3 s for two in a row
    results = []
    threads = [threading.Thread(target=lambda: results.append(server.chat().status))
               for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert results == [200, 200]


# ------------------------------------------------------------------- the serve loop

def test_serve_logs_the_banner_and_stops_cleanly_when_cancelled(caplog):
    from .kit import make_router

    caplog.set_level(logging.INFO, logger="openai_shim")

    async def go():
        task = asyncio.create_task(cli_module._serve(ServerConfig(port=0), make_router()))
        for _ in range(300):  # the banner follows the providers' --help probes: slow on a busy machine
            if "models sonnet" in caplog.text or task.done():
                break
            await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        asyncio.run(go())
    except PermissionError as exc:
        pytest.skip(f"cannot listen on a localhost port here: {exc}")
    assert "openai-shim serving http://127.0.0.1:" in caplog.text
    assert "claude (default): models sonnet, opus, haiku" in caplog.text


# ---------------------------------------------------------------------------- logs

@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
def test_prompts_and_keys_never_reach_the_log(serve, caplog, level):
    caplog.set_level(level, logger="openai_shim")
    server = serve(api_key=KEY)
    server.chat([{"role": "system", "content": "SYSTEM-CANARY"},
                 {"role": "user", "content": "PROMPT-CANARY"}], headers=bearer())
    server.chat(headers=bearer("WRONG-KEY-CANARY"))
    assert wait_until(lambda: sum("->" in r.getMessage() for r in caplog.records) >= 2)
    for secret in ("SYSTEM-CANARY", "PROMPT-CANARY", "WRONG-KEY-CANARY", KEY):
        assert secret not in caplog.text
    assert any("POST /chat/completions -> 200" in r.getMessage() for r in caplog.records)
    assert any("prompt_tokens=" in r.getMessage() and "reasoning_tokens=" in r.getMessage()
               for r in caplog.records)
