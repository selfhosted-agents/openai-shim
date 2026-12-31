"""Claude Code (`claude -p --output-format stream-json`) as a provider."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import sys
from collections.abc import AsyncIterator, Collection, Sequence

from ..native import NATIVE, definitions
from ..proc import LineTooLong, child_env, probe_help, spawn
from ..tools import Toolset
from .base import (
    EFFORTS,
    ContentDelta,
    Done,
    Error,
    Event,
    Request,
    TextDelta,
    ToolUse,
    Usage,
    first_key,
    no_key,
    not_found,
    num,
    record,
    squash,
    system_text,
)

LOG = logging.getLogger("openai_shim.claude")

DEFAULT_MODELS = ("sonnet", "opus", "haiku")
# The published context window of each family's standard model. Not the 1M-token variants, which a
# plan may or may not include: `context_length` in the config file overrides this for every model.
DEFAULT_WINDOW = 200_000
DEFAULT_SYSTEM = "You are a helpful assistant."
SYSTEM_FILE = "system-prompt.txt"  # in the request's directory; `--system-prompt-file` reads it
TOOLS_FILE = "tools.json"  # in the request's directory: the client's tools, for the bridge
MCP_FILE = "mcp.json"  # in the request's directory: the `--mcp-config` that starts the bridge
# The client's tools reach the model as the tools of one MCP server, `mcp_bridge.py`, which the CLI
# names `mcp__<server>__<tool>`. Only that server is loaded (`--strict-mcp-config`).
SERVER = "shim"
PREFIX = f"mcp__{SERVER}__"
BRIDGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mcp_bridge.py")
# The CLI may hold MCP tools back behind a ToolSearch call of its own, which is one more model call
# per turn and a tool the client never offered. Off, so the client's tools are all in the request.
# `--safe-mode` would switch off every MCP server, the bridge too, so a run with tools goes without
# it; the two customizations it would still load (CLAUDE.md files and the auto-memory folder) are
# switched off here instead, for every run.
# The rest keep the first block of the user message the same on every run, so the cache can match
# it: no token-count reminder, and no session-title call or fetched flags that add reminders.
CHILD_ENV = {"ENABLE_TOOL_SEARCH": "false", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
             "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
             "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
# One session id for every run: the CLI names a folder under it in the first block, so a new id per
# run changed every block after it. Nothing is stored under it (`--no-session-persistence`).
SESSION_ID = "6f1d3c2e-9a4b-5e7f-8c1d-2b3a4c5d6e7f"
# `reasoning_effort: "none"`: the CLI thinks at every effort level unless its thinking budget is 0.
NO_THINKING = {"MAX_THINKING_TOKENS": "0"}
# `--json-schema` has no file form, so the schema rides in argv, where Linux caps one argument
# at 128 KiB (a larger one fails with E2BIG).
MAX_SCHEMA_BYTES = 120 * 1024
SYNTHETIC_MODEL = "<synthetic>"  # the model name on a message the CLI writes itself, such as its error line
# What the answer says in place of the CLI's working directory. The CLI tells the model its working directory, so a
# model can name it in an answer, and the client has no use for a path on the server.
WORKDIR = "the working directory"
# ... and what a tool call's arguments say in its place: the client's own working directory, where it runs the call.
HERE = "."

INSTALL = "Install Claude Code (https://code.claude.com) and set ANTHROPIC_API_KEY"

# Credentials that live in the environment and must survive the scrub. A `claude setup-token`
# login is a *_TOKEN, which the scrub would otherwise strip.
KEY_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")  # what counts as an API key
PLAN_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"  # a plan's token: only with --plan-login, never a key
KEEP_ENV = (*KEY_ENV, PLAN_TOKEN_ENV)

_AUTH_HINTS = ("not logged in", "/login", "invalid api key", "authentication_error",
               "authentication failed", "oauth token", "please run claude")
_LIMIT_HINTS = ("usage limit", "rate limit", "rate_limit", "limit reached", "too many requests")
_NON_BLOCKING = ("allowed", "allowed_warning")  # rate-limit statuses that are not a throttle


def workspace() -> str | None:
    """The one folder every run starts in: empty, private, and the same for every request, so the
    working directory the CLI tells the model about never changes and never names a request.
    None when it cannot be made; a run then starts in its request's directory."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    path = os.path.join(base, "openai-shim", "workspace")
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
    except OSError:
        return None
    return path


class ClaudeProvider:
    name = "claude"
    streams_tokens = True
    supports_tools = True
    tool_schema = NATIVE  # the client's tools go to the CLI as tools, through mcp_bridge.py

    def __init__(
        self, *, bin: str | None = None, models: Sequence[str] | None = None,
        effort: str | None = None, pass_env: Sequence[str] = (), context_length: int | None = None,
        plan_login: bool = False,
    ) -> None:
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}, got {effort!r}")
        self._window = context_length or DEFAULT_WINDOW
        self.bin = bin or "claude"
        self.effort = effort
        self._models = tuple(models) if models else DEFAULT_MODELS
        self._keep = (*KEEP_ENV, *pass_env)
        self.plan_login = plan_login  # False: a run needs an API key; True: the CLI's own sign-in will do
        self._flags: frozenset[str] | None = None
        self._lock = asyncio.Lock()
        self.workdir = workspace  # called once per run: the folder can be deleted while serving

    def models(self) -> Sequence[str]:
        return self._models

    def context_length(self, model: str) -> int | None:
        return self._window

    async def probe(self) -> bool:
        if self._flags is None:
            async with self._lock:
                if self._flags is None:
                    self._flags = await probe_help(self.bin)
        return self._flags is not None and (self.plan_login or self._has_key())

    def unready(self) -> Error:
        if self._flags is None:
            return not_found(self.name, self.bin, INSTALL)
        return no_key(self.name, KEY_ENV[0], "Anthropic")

    def _env(self) -> dict[str, str]:
        """The CLI's environment. A plan's token is dropped unless plan login is on, whatever
        `--pass-env` says: it is the one credential the shim must not hand over by default."""
        env = child_env(self._keep)
        if not self.plan_login:
            for name in [n for n in env if n.upper() == PLAN_TOKEN_ENV]:
                del env[name]
        return env

    def _has_key(self) -> bool:
        return first_key(self._env(), KEY_ENV) is not None

    def ignored(self, req: Request) -> tuple[str, ...]:
        if req.effort not in (None, "none") and "--effort" not in (self._flags or ()):
            return ("reasoning_effort",)
        return ()

    def _argv(self, req: Request, system_path: str, schema: str | None,
              mcp_path: str | None = None) -> list[str]:
        flags = self._flags or frozenset()
        effort = req.effort or self.effort
        argv = [self.bin, "-p", "--model", req.model, "--output-format", "stream-json", "--verbose"]
        if effort not in (None, "none") and "--effort" in flags:
            argv += ["--effort", "low" if effort == "minimal" else effort]
        argv += [
            "--system-prompt-file", system_path, "--strict-mcp-config",
            "--disable-slash-commands", "--setting-sources", "project", "--tools", "",
        ]
        if mcp_path:
            # The bridge's tools are allowed so that the CLI never stops on a permission check in
            # the middle of the model's message; the run ends when that message does.
            argv += ["--mcp-config", mcp_path, "--allowed-tools", f"mcp__{SERVER}"]
        if {"--session-id", "--no-session-persistence"} <= flags:
            argv += ["--session-id", SESSION_ID]
        for flag in ("--safe-mode", "--no-session-persistence"):
            if flag in flags and not (flag == "--safe-mode" and mcp_path):
                argv.append(flag)
        # With tools the stream says where the model's message ends (`message_delta`), which is
        # where a turn that calls tools is over, so it is asked for even when nothing streams.
        if (req.stream and not schema or mcp_path) and "--include-partial-messages" in flags:
            argv.append("--include-partial-messages")
        if schema:
            # The answer arrives through a tool call of the CLI's own, which needs a second turn.
            argv += ["--json-schema", schema]
        else:
            argv += ["--max-turns", "1"]  # hidden from --help, so never gated on it
        return argv

    async def run(self, req: Request, cwd: str, deadline: float) -> AsyncIterator[Event]:
        if not await self.probe():
            yield self.unready()
            return
        keyed = self._env()  # one snapshot: what is checked here is what the child gets
        if not self.plan_login and first_key(keyed, KEY_ENV) is None:  # the key went away since probe()
            yield self.unready()
            return
        flags = self._flags or frozenset()
        tools: Toolset | None = getattr(req, "tools", None)  # set on a `native.ToolRequest`
        schema = None
        if req.schema is not None:
            schema = json.dumps(req.schema, separators=(",", ":"))
        elif req.json_object:
            schema = '{"type":"object"}'
        if schema and "--json-schema" not in flags:
            yield Error("unsupported", "This claude CLI does not support structured output "
                        "(--json-schema); upgrade Claude Code to use response_format.",
                        "cli_unsupported")
            return
        if tools and "--mcp-config" not in flags:
            yield Error("unsupported", "This claude CLI does not support MCP servers "
                        "(--mcp-config), which is how a request's tools reach it; upgrade "
                        "Claude Code to use tools.", "cli_unsupported")
            return
        if req.images and "--input-format" not in flags:
            yield Error("unsupported", "This claude CLI does not support --input-format, which is "
                        "how images reach it; upgrade Claude Code to send images.", "cli_unsupported")
            return
        if "--tools" not in flags:
            yield Error("unavailable", "This claude CLI does not support --tools, so it cannot "
                        "be run without built-in tools. Upgrade Claude Code.", "cli_unsupported")
            return
        if schema and len(schema) > MAX_SCHEMA_BYTES:  # ASCII: json.dumps escapes the rest
            yield Error("bad_request", f"The JSON schema is {len(schema)} bytes, and the claude "
                        f"CLI takes it on its command line, which allows {MAX_SCHEMA_BYTES}. "
                        "Send a smaller response_format schema.", "context_length_exceeded",
                        "response_format")
            return
        # Files, not argv: no size limit, and not visible in the process list.
        system_path = os.path.join(cwd, SYSTEM_FILE)
        mcp_path = os.path.join(cwd, MCP_FILE) if tools else None
        try:
            _write(system_path, system_text(req) or DEFAULT_SYSTEM)
            if tools and mcp_path:
                tools_path = os.path.join(cwd, TOOLS_FILE)
                listed = cli_names({s.name for s in tools.specs})
                _write(tools_path, json.dumps([{**d, "name": listed[d["name"]]} for d in definitions(tools)],
                                              ensure_ascii=False))
                _write(mcp_path, json.dumps({"mcpServers": {SERVER: {
                    "type": "stdio", "command": sys.executable,
                    "args": ["-I", BRIDGE, tools_path]}}}))
        except OSError as exc:
            yield Error("internal", f"Could not write the system prompt: {exc.strerror or exc}")
            return

        argv = self._argv(req, system_path, schema, mcp_path)
        stdin = req.prompt
        blocks = _blocks(req.prompt)
        if (len(blocks) > 1 or req.images) and "--input-format" in flags:
            # One content block per message: the cache matches a prefix only at a block boundary.
            argv += ["--input-format", "stream-json"]
            content = [{"type": "text", "text": block} for block in blocks]
            for image in reversed(req.images):  # each after its message, which is block turn + 1
                content.insert(image.turn + 2, {"type": "image", "source": {
                    "type": "base64", "media_type": image.media_type, "data": image.data}
                    if image.data else {"type": "url", "url": image.url}})
            stdin = json.dumps({"type": "user", "message": {"role": "user", "content": content}},
                               ensure_ascii=False) + "\n"
        LOG.debug("argv %s", _loggable(argv))
        workdir = self.workdir() or cwd
        stream = _Stream(live=req.stream and not schema, structured=schema is not None,
                         tool_names=req.tool_names if tools else frozenset(),
                         parallel=tools.parallel if tools else True,
                         hidden=(workdir, os.path.realpath(workdir), cwd, os.path.realpath(cwd)))
        child = None
        failure: Error | None = None
        try:
            env = {**keyed, **CHILD_ENV,
                   **(NO_THINKING if (req.effort or self.effort) == "none" else {})}
            child = await spawn(argv, cwd=workdir, env=env, prompt=stdin, deadline=deadline)
            async with contextlib.aclosing(child.lines(deadline)) as lines:
                async for line in lines:
                    parsed = record(line)
                    if parsed is None:
                        continue
                    for delta in stream.feed(parsed):
                        yield delta
                    if stream.over:  # the client runs the tools, so the turn ends at its calls
                        break
        except FileNotFoundError:
            failure = not_found(self.name, self.bin, INSTALL)
        except TimeoutError:  # an OSError subclass, so it must be caught first
            if stream.result is None and not stream.over:  # a CLI that lingers after its answer still answered
                failure = Error("timeout", "The request timed out before the claude CLI "
                                "finished. Raise the server's --timeout, or ask for less.")
        except OSError as exc:
            failure = Error("unavailable", f"Could not start {self.bin!r}: {exc.strerror or exc}",
                            "cli_failed_to_start")
        except LineTooLong:
            failure = Error("internal", "The claude CLI wrote a single record over the size limit.")
        finally:
            if child is not None:
                await child.stop()
        if failure is None:
            tail = await child.stderr_tail() if child and stream.failed else ""
            for event in stream.finish(tail):
                yield event
        else:
            yield failure


_HEADER = re.compile(r'The conversation so far follows, one <(m\d*) role="')


def _blocks(prompt: str) -> list[str]:
    """`wire.render_prompt`'s text cut back into its header and one piece per message, at the tag
    it chose (no message holds it); any other prompt whole."""
    found = _HEADER.match(prompt)
    if found is None:
        return [prompt]
    cut = f'\n<{found[1]} role="'
    head, *rest = prompt.split(cut)
    return [head, *(cut[1:] + part for part in rest)]


def cli_names(names: Collection[str]) -> dict[str, str]:
    """The name the bridge lists each client tool under, by client name. A client's `mcp__<plugin>__<tool>` drops its
    `mcp__`, so the CLI shows `mcp__shim__<plugin>__<tool>`, not a doubled `mcp__shim__mcp__…` that models misspell;
    one that would then clash with another client tool keeps it."""
    return {n: n[5:] if n.startswith("mcp__") and n[5:] not in names else n for n in names}


def _write(path: str, text: str) -> None:
    """A file only this user can read: it holds the client's system prompt or tools."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with open(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


class _Stream:
    """Turns stream-json records into events. Pure, so it can be tested on recorded output.

    With tools, the client's tools are the model's own (`mcp_bridge.py`), and the turn is one model
    call (`--max-turns 1`). Its words go out as `ContentDelta`s as they are written, and the reply
    ends with one `TextDelta`: the JSON of `{"content", "tool_calls"}` that the server turns into an
    OpenAI message. A turn that calls tools is over when the model's message is (`over`).
    """

    def __init__(self, live: bool, structured: bool, tool_names: frozenset[str] = frozenset(),
                 hidden: Sequence[str] = (), parallel: bool = True) -> None:
        self.live = live  # forward words as they arrive
        # The CLI's working directory, as given and as resolved, said as `WORKDIR` in every word that goes out and as
        # `HERE` in a call's arguments (`_Hider`).
        self._hide_text, self._hide_content = _Hider(hidden), _Hider(hidden)
        self._hide_args = _Hider(hidden, HERE)
        self.structured = structured  # the answer is the result's structured output
        self.tool_names = tool_names  # the client's tools, by the client's names; empty without tools
        self._client_name = {cli: client for client, cli in cli_names(tool_names).items()}
        self.parallel = parallel
        self.calls: list[ToolUse] = []
        self.result: dict | None = None
        self.over = False  # the turn has ended at its calls: nothing after this is the answer
        self.bridge: str | None = None  # the tool bridge's status, when the CLI did not connect it
        self.limited = False  # a rate-limit event that blocked the run was seen
        self._text = ""  # assistant text blocks, in case the result carries none
        self._streamed = ""  # the same words as they were streamed, in case no text block follows
        self._saw_delta = self._sent = False
        # The last `usage` each assistant message carried, by message id, and the stream's own
        # account of the model's message: `message_start` and the closing `message_delta`, which
        # holds the final output count. A run ended at its calls never reaches the `result`.
        self._message_usage: dict[str, dict] = {}
        self._start_usage: dict | None = None
        self._final_usage: dict | None = None

    @property
    def failed(self) -> bool:
        r = self.result
        return r is None or bool(r.get("is_error")) or r.get("subtype") != "success"

    def _say(self, text: str) -> TextDelta | ContentDelta:
        return ContentDelta(text) if self.tool_names else TextDelta(text)

    def feed(self, record: dict) -> list[TextDelta | ContentDelta]:
        if record.get("parent_tool_use_id") or self.over:
            return []  # a subagent's words are not the run's answer, nor anything after the turn
        kind = record.get("type")
        out: list[TextDelta | ContentDelta] = []
        if kind == "system" and record.get("subtype") == "init" and self.tool_names:
            servers = record.get("mcp_servers")
            if isinstance(servers, list):  # a record that says nothing of its servers is no verdict
                status = next((str(s.get("status") or "unknown") for s in servers
                               if isinstance(s, dict) and s.get("name") == SERVER), "not loaded")
                self.bridge = None if status == "connected" else status
        elif kind == "stream_event":
            event = record.get("event")
            if not isinstance(event, dict):
                return []
            kind = event.get("type")
            delta = event.get("delta")
            if kind == "message_start" and isinstance(event.get("message"), dict):
                usage = event["message"].get("usage")
                self._start_usage = usage if isinstance(usage, dict) else None
            elif kind == "message_delta":
                if isinstance(event.get("usage"), dict):
                    self._final_usage = event["usage"]
                if self.calls:
                    self.over = True
            elif kind == "content_block_delta" and isinstance(delta, dict) and delta.get("type") == "text_delta":
                text = delta.get("text")
                if isinstance(text, str) and text:
                    self._streamed += text
                    if self.live:
                        self._saw_delta = self._sent = True
                        out.append(self._say(text))
        elif kind == "assistant":
            message = record.get("message") or {}
            if isinstance(message.get("usage"), dict):
                self._message_usage[str(message.get("id") or len(self._message_usage))] = message["usage"]
            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    name = str(block.get("name") or "")
                    # A client tool named `mcp__…` may be called by the bare name the transcript
                    # shows; any other bare name could be one of the CLI's own tools.
                    bare = (self._client_name.get(name[len(PREFIX):], name[len(PREFIX):]) if name.startswith(PREFIX)
                            else name if name.startswith("mcp__") else "")
                    # `mcp__shim__mcp__X` with `shim__` dropped: the offered `mcp__X`, when that is a client tool.
                    if name.startswith("mcp__mcp__") and bare not in self.tool_names and bare[5:] in self.tool_names:
                        bare = bare[5:]
                    # A bridge or `mcp__` name the request did not offer is still the client's call:
                    # a client that holds tools back loads it and asks again. Dropped here, the CLI
                    # answers "no such tool" itself and the run dies at --max-turns 1.
                    if bare in self.tool_names or (bare and self.tool_names):
                        args = block.get("input")
                        args = args if isinstance(args, dict) else {}
                        self.calls.append(ToolUse(bare, self._hide_args.hide_in(args)))
                elif block.get("type") == "text":
                    text = block.get("text") or ""
                    self._text += text
                    # The same text already went out as deltas when partial messages are on.
                    if self.live and not self._saw_delta and text.strip():
                        self._sent = True
                        out.append(self._say(text))
        elif kind == "rate_limit_event":
            info = record.get("rate_limit_info")
            status = str(info.get("status") or "").lower() if isinstance(info, dict) else ""
            if status and status not in _NON_BLOCKING:
                self.limited = True
        elif kind == "result":
            self.result = record
            self.over = self.over or bool(self.calls)
        return self._hidden(out)

    def _hidden(self, deltas: list[TextDelta | ContentDelta]) -> list[TextDelta | ContentDelta]:
        """The deltas with the working directory said as `WORKDIR`; a piece that may be the start
        of it waits for the next."""
        out: list[TextDelta | ContentDelta] = []
        for delta in deltas:
            if isinstance(delta, TextDelta) and (text := self._hide_text.feed(delta.text)):
                out.append(TextDelta(text))
            elif isinstance(delta, ContentDelta) and (text := self._hide_content.feed(delta.text)):
                out.append(ContentDelta(text))
        return out

    def _rest(self) -> list[TextDelta | ContentDelta]:
        """The words still waiting in case they began the hidden directory, once nothing more can follow them."""
        content, text = self._hide_content.flush(), self._hide_text.flush()
        return [*([ContentDelta(content)] if content else []), *([TextDelta(text)] if text else [])]

    def _reply(self, content: str | None) -> TextDelta:
        """The whole reply with tools: the JSON the server parses into content and calls."""
        calls = self.calls if self.parallel else self.calls[:1]
        return TextDelta(json.dumps({
            "content": content if content and content.strip() else None,
            "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in calls],
        }, ensure_ascii=False))

    def finish(self, stderr: str) -> list[Event]:
        """The closing events, once the CLI has stopped. `stderr` is read only on failure."""
        said = self._rest()
        if self.bridge is not None:
            return [Error("internal", f"The claude CLI could not start the tool bridge "
                          f"(status: {self.bridge}), so the request's tools could not be offered.",
                          "tool_bridge_failed")]
        if self.calls:  # the run ended at the calls; its `result`, if one came, is a turn-limit stop
            usage = (_usage(self.result) if self.result else None) or self._turn_usage()
            return [*said, self._reply(self._hide_content.hide(self._text or self._streamed)),
                    *([usage] if usage else []), Done()]
        r = self.result
        if r is None:
            return [classify("", None, stderr, self.limited)]
        output = r.get("result") if isinstance(r.get("result"), str) else ""
        if self.failed:
            # With no text and no stderr, say what kind of stop it was, not just "no output".
            said = output or stderr or (f"{r.get('subtype') or 'no subtype'} after "
                                        f"{r.get('num_turns', '?')} turn(s), "
                                        f"{r.get('terminal_reason') or 'no reason given'}")
            return [classify(said, r.get("api_error_status"), stderr, self.limited)]
        if self.structured and r.get("structured_output") is not None:
            answer = json.dumps(r["structured_output"], ensure_ascii=False)
        else:
            answer = output or self._text
        events: list[Event] = [*said]
        if not answer.strip() and not self._sent:
            return [Error("internal", "The claude CLI returned a successful result with "
                          "no text.", "empty_reply")]
        if self.tool_names:
            events.append(self._reply(self._hide_content.hide(answer)))
        elif not self._sent:
            events.append(TextDelta(self._hide_text.hide(answer)))
        usage = _usage(r)
        if usage is not None:
            events.append(usage)
        events.append(Done())
        return events

    def _turn_usage(self) -> Usage | None:
        """The usage of a turn that ended at its calls. The closing `message_delta` has the final
        counts; without it, what the messages carried, where the output count is only a floor."""
        if self._final_usage is not None:
            merged = {**(self._start_usage or {}), **self._final_usage}
            return _message_usage([merged])
        return _message_usage(self._message_usage.values())


class _Hider:
    """Says the request's directory as `WORKDIR` in words that arrive in pieces. A piece that ends
    in what may be the start of the path is held until the next piece says, or until `flush`."""

    def __init__(self, paths: Sequence[str], said: str = WORKDIR) -> None:
        # Longest first: a resolved path holds the shorter one it was given.
        self.paths = sorted({p.rstrip("/") for p in paths if p and p.strip("/")}, key=len, reverse=True)
        self.said = said
        self._pending = ""

    def hide(self, text: str) -> str:
        for path in self.paths:
            text = text.replace(path, self.said)
        return text

    def hide_in(self, value):
        """`value` with every string in it, at any depth, hidden: a tool call's arguments."""
        if isinstance(value, str):
            return self.hide(value)
        if isinstance(value, dict):
            return {k: self.hide_in(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.hide_in(v) for v in value]
        return value

    def feed(self, piece: str) -> str:
        if not self.paths:
            return piece
        text = self.hide(self._pending + piece)
        keep = max((n for path in self.paths for n in range(min(len(path) - 1, len(text)), 0, -1)
                    if text.endswith(path[:n])), default=0)
        self._pending = text[len(text) - keep:] if keep else ""
        return text[:len(text) - keep] if keep else text

    def flush(self) -> str:
        rest, self._pending = self._pending, ""
        return rest


def _log_cache(counts: dict[str, tuple[int, int, int]]) -> None:
    """Logs (read, write, uncached input) per model. Writes and no reads, turn after turn, mean the
    prefix differs between calls; nothing written means no breakpoint was reached."""
    LOG.info("cache %s", " ".join(f"{name}: read={r} write={w} in={i}"
                                  for name, (r, w, i) in counts.items()))


def _message_usage(usages) -> Usage | None:
    """Totals from the `usage` of assistant messages: the same sum as `_usage`, without a cost.
    `output_tokens` on a message can be an early count, so the input side is exact and the output
    side a floor. None when nothing was counted: a zero would claim the call was free."""
    prompt = completion = cached = written = thinking = 0
    for u in usages:
        read, write = num(u.get("cache_read_input_tokens")), num(u.get("cache_creation_input_tokens"))
        prompt += num(u.get("input_tokens")) + read + write
        completion += num(u.get("output_tokens"))
        cached += read
        written += write
        details = u.get("output_tokens_details")
        thinking += num(details.get("thinking_tokens")) if isinstance(details, dict) else 0
    if not (prompt or completion):
        return None
    _log_cache({"turn": (cached, written, prompt - cached - written)})
    return Usage(prompt, completion, cached, reasoning_tokens=thinking)


def _usage(result: dict) -> Usage | None:
    """Totals from `modelUsage`, which covers the CLI's own helper calls as well as the turns."""
    models = result.get("modelUsage")
    if not isinstance(models, dict) or not models:
        return None
    prompt = completion = cached = thinking = 0
    costs = []
    _log_cache({name: (num(m.get("cacheReadInputTokens")), num(m.get("cacheCreationInputTokens")),
                       num(m.get("inputTokens"))) for name, m in models.items() if isinstance(m, dict)})
    for m in models.values():
        if not isinstance(m, dict):
            continue
        read = num(m.get("cacheReadInputTokens"))
        prompt += num(m.get("inputTokens")) + read + num(m.get("cacheCreationInputTokens"))
        completion += num(m.get("outputTokens"))
        thinking += num(m.get("thinkingTokens"))
        cached += read
        if isinstance(m.get("costUSD"), (int, float)):
            costs.append(m["costUSD"])
    cost = result.get("total_cost_usd")
    if not isinstance(cost, (int, float)):
        cost = sum(costs) if costs else None
    return Usage(prompt, completion, cached, None if cost is None else round(cost, 8), thinking)


def classify(output: str, api_status: object, stderr: str, limited: bool = False) -> Error:
    """The error for a run that failed, read from what the CLI said and its API status."""
    said = squash(output or stderr or "")
    text = f"{output} {stderr}".lower()
    if limited or api_status == 429 or any(h in text for h in _LIMIT_HINTS):
        return Error("rate_limit", f"Claude Code reports a usage or rate limit: {said} "
                     "Try again later.")
    if api_status in (401, 403) or any(h in text for h in _AUTH_HINTS):
        return Error("auth", "The claude CLI has no credentials it accepts. Check that "
                     "ANTHROPIC_API_KEY is valid (with --plan-login, run `claude` and complete "
                     f"/login instead). The CLI said: {said}")
    if api_status == 404 or "selected model" in text:
        return Error("bad_request", "The model does not exist or is not available to this "
                     f"account. The CLI said: {said}", "model_not_found")
    if "prompt is too long" in text or "context length" in text:
        return Error("bad_request", f"The conversation is too long for the model: {said}",
                     "context_length_exceeded")
    if api_status in (500, 502, 503, 529) or "overloaded" in text:
        return Error("unavailable", f"Anthropic's API is overloaded or unavailable: {said}",
                     "upstream_unavailable")
    return Error("internal", f"Claude Code failed: {said or 'no output'}", "cli_error")


def _loggable(argv: list[str]) -> list[str]:
    """The command line with the schema replaced by its size."""
    return [f"<{len(arg)} chars>" if i and argv[i - 1] == "--json-schema" else arg
            for i, arg in enumerate(argv)]


PROVIDER = ClaudeProvider
