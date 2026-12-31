"""Shared test machinery: the fake CLI, per-provider cases, and a live server with a client."""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from openai_shim.config import ProviderSettings, Settings, build_router
from openai_shim.providers.base import Error
from openai_shim.server import Server, ServerConfig

FIXTURES = Path(__file__).parent / "fixtures"
FAKE_CLI = str(FIXTURES / "fake_cli.py")


@dataclass(frozen=True)
class Case:
    """What the fake CLI must look like for one provider, and a transcript it can replay."""

    flags: tuple[str, ...]  # listed by --help
    hidden: tuple[str, ...] = ()  # accepted, not listed
    transcript: str = "claude_stream.jsonl"
    system_in_prompt: bool = False  # the CLI has no system-prompt flag: it rides on stdin


CASES = {
    "claude": Case(
        flags=("--effort", "--include-partial-messages", "--json-schema", "--mcp-config",
               "--model", "--no-session-persistence", "--output-format", "--safe-mode",
               "--setting-sources", "--strict-mcp-config", "--system-prompt", "--tools",
               "--verbose", "--disable-slash-commands", "--input-format", "--session-id"),
        # The help says `--system-prompt[-file]`, and lists `--allowedTools, --allowed-tools`.
        hidden=("--max-turns", "--system-prompt-file", "--allowed-tools")),
    "codex": Case(
        flags=("--cd", "--config", "--disable", "--ephemeral", "--ignore-rules",
               "--ignore-user-config", "--json", "--model", "--output-schema", "--sandbox",
               "--skip-git-repo-check"),
        transcript="codex_stream.jsonl", system_in_prompt=True),
}


def fake_env(monkeypatch, name: str, log: Path | None = None, transcript: str | None = None,
             **extra: str) -> None:
    """Point the fake CLI at provider `name`'s flags and a transcript (via the environment)."""
    case = CASES[name]
    monkeypatch.setenv("FAKE_CLI_FLAGS", ",".join(case.flags))
    monkeypatch.setenv("FAKE_CLI_HIDDEN", ",".join(case.hidden))
    monkeypatch.setenv("FAKE_CLI_TRANSCRIPT", str(FIXTURES / (transcript or case.transcript)))
    if log is not None:
        monkeypatch.setenv("FAKE_CLI_LOG", str(log))
    for key, value in extra.items():
        monkeypatch.setenv(key, value)


class ScriptedProvider:
    """A provider that plays back a list of events, so the server can be tested on its own.

    An item may be a float, which sleeps that many seconds before the next event.
    """

    def __init__(self, name="scripted", script=(), streams_tokens=True, ignored=(), up=True,
                 supports_tools=True, tool_schema="string"):
        self.name = name
        self.streams_tokens = streams_tokens
        self.supports_tools = supports_tools
        self.tool_schema = tool_schema
        self.script = list(script)
        self._ignored = tuple(ignored)
        self.up = up
        self.requests: list[tuple] = []  # (Request, cwd, deadline), one per run
        self.cwds_existed: list[bool] = []

    def models(self):
        return ["one", "two"]

    async def probe(self) -> bool:
        return self.up

    def unready(self):
        return Error("unavailable", f"The {self.name} CLI could not be run.", "cli_not_found")

    def ignored(self, req):
        return self._ignored

    async def run(self, req, cwd, deadline):
        self.requests.append((req, cwd, deadline))
        self.cwds_existed.append(os.path.isdir(cwd))
        for item in self.script:
            if isinstance(item, float):
                await asyncio.sleep(item)
            else:
                yield item


# The keywords OpenAI's strict structured outputs accept, of the ones a tool-call reply needs
# (platform docs, "Supported schemas"). `const` is not among them, nor are the composition
# keywords. This is the subset Codex's --output-schema is held to.
STRICT_KEYWORDS = frozenset({"type", "properties", "required", "additionalProperties", "items",
                             "enum", "anyOf", "description", "minItems", "maxItems"})
STRICT_MAX_DEPTH, STRICT_MAX_PROPERTIES, STRICT_MAX_ENUM = 10, 5000, 1000


def strict_violations(schema: object) -> list[str]:
    """Why `schema` would not pass strict structured outputs; empty if it would.

    Every object lists all its properties in `required` and is closed with
    `additionalProperties: false` (so no free-form object), the root is an object and not an
    `anyOf`, only the supported keywords appear, and the depth and size limits hold.
    """
    found: list[str] = []
    totals = {"properties": 0, "enum": 0}

    def walk(node: object, path: str, depth: int) -> None:
        if not isinstance(node, dict):
            found.append(f"{path}: a schema must be an object")
            return
        if unknown := sorted(set(node) - STRICT_KEYWORDS):
            found.append(f"{path}: {unknown} are outside the strict subset")
        kinds = node["type"] if isinstance(node.get("type"), list) else [node.get("type")]
        if "anyOf" in node:
            for i, branch in enumerate(node["anyOf"]):
                walk(branch, f"{path}.anyOf[{i}]", depth)
        elif node.get("type") is None and "enum" not in node:
            found.append(f"{path}: no type")
        totals["enum"] += len(node.get("enum", []))
        if "object" in kinds:
            if depth > STRICT_MAX_DEPTH:
                found.append(f"{path}: nested deeper than {STRICT_MAX_DEPTH} levels")
            props = node.get("properties")
            if not isinstance(props, dict):
                found.append(f"{path}: an object with no properties is free-form")
                props = {}
            if node.get("additionalProperties") is not False:
                found.append(f"{path}: additionalProperties must be false")
            if sorted(node.get("required", [])) != sorted(props):
                found.append(f"{path}: required must list every property")
            totals["properties"] += len(props)
            for name, sub in props.items():
                walk(sub, f"{path}.{name}", depth + 1)
        if "array" in kinds:
            walk(node.get("items"), f"{path}[]", depth)

    walk(schema, "$", 1)
    if isinstance(schema, dict) and (schema.get("type") != "object" or "anyOf" in schema):
        found.append("$: the root must be an object and not an anyOf")
    if totals["properties"] > STRICT_MAX_PROPERTIES:
        found.append("$: more than 5000 properties")
    if totals["enum"] > STRICT_MAX_ENUM:
        found.append("$: more than 1000 enum values")
    return found


def make_router(name: str = "claude", pass_env=(), plan_login: bool = True, **provider_settings):
    """A router serving provider `name`, run through the fake CLI.

    Plan login is on, since the fake CLI has no API key to find; pass `plan_login=False` to test
    the default, where a provider runs only on a key in the environment.
    """
    settings = Settings(providers={
        name: ProviderSettings(**{"bin": FAKE_CLI, **provider_settings})}, plan_login=plan_login)
    return build_router(settings, only=name, pass_env=pass_env)


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self):
        return json.loads(self.body)

    def sse(self) -> list:
        """The `data:` payloads of a server-sent-events body: parsed JSON, or "[DONE]"."""
        events = []
        for block in self.body.decode().split("\n\n"):
            for line in block.splitlines():
                if line.startswith("data: "):
                    payload = line[len("data: "):]
                    events.append(payload if payload == "[DONE]" else json.loads(payload))
        return events


@dataclass
class LiveServer:
    """A real `Server` on its own event loop in a thread, bound to port 0."""

    router: object
    config: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.config = ServerConfig(**{"port": 0, **self.config})
        self.loop = asyncio.new_event_loop()
        self.server: Server | None = None
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._stopped = False
        self.log: Path | None = None

    def start(self) -> LiveServer:
        self._thread.start()
        try:
            self.server = asyncio.run_coroutine_threadsafe(self._create(), self.loop).result(30)
        except BaseException:
            self._stopped = True
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=10)
            self.loop.close()
            raise
        return self

    async def _create(self) -> Server:
        server = Server(self.config, self.router)
        await server.start()
        return server

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        if self.server is not None:
            asyncio.run_coroutine_threadsafe(self.server.close(), self.loop).result(30)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=10)
        self.loop.close()

    @property
    def port(self) -> int:
        assert self.server is not None
        return self.server.port

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # -- clients: connect() is the one place a test opens a socket -----------------------

    def connect(self) -> socket.socket:
        return socket.create_connection(("127.0.0.1", self.port), timeout=30)

    def open(self, method: str, path: str, body=None, headers=None):
        """Send a request and return the connection and the response, body unread."""
        conn = http.client.HTTPConnection("127.0.0.1", timeout=30)
        conn.sock = self.connect()
        sent = dict(headers or {})
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
            sent.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=sent)
        return conn, conn.getresponse()

    def request(self, method: str, path: str, body=None, headers=None) -> Response:
        conn, resp = self.open(method, path, body, headers)
        try:
            return Response(resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read())
        finally:
            conn.close()

    def chat(self, messages=None, headers=None, model="haiku", **fields) -> Response:
        body = {"model": model, "messages": messages or [{"role": "user", "content": "hi"}]}
        body.update(fields)
        return self.request("POST", "/v1/chat/completions", body, headers)

    def calls(self) -> list[dict]:
        """The `start` records the fake CLI wrote: one per time the server ran it."""
        if self.log is None or not self.log.exists():
            return []
        records = [json.loads(line) for line in self.log.read_text().splitlines() if line]
        return [r for r in records if r["event"] == "start"]


def is_running(pid: int) -> bool:
    """Whether a process exists and is not a zombie."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                               capture_output=True, text=True)
    except OSError:
        return True
    return not state.stdout.strip().startswith("Z")


def wait_until(condition: Callable[[], bool], timeout: float = 10.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(interval)
    return condition()
