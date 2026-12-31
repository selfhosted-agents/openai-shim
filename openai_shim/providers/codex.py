"""OpenAI Codex (`codex exec --json`) as a provider. How it differs from Claude: docs/providers.md."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
from collections.abc import AsyncIterator, Sequence

from ..proc import LineTooLong, child_env, probe_help, run_quiet, spawn
from .base import (
    EFFORTS,
    Done,
    Error,
    Event,
    Request,
    TextDelta,
    Usage,
    first_key,
    no_key,
    not_found,
    num,
    pick_tag,
    record,
    squash,
    system_text,
)

LOG = logging.getLogger("openai_shim.codex")

CODEX_EFFORTS = tuple(e for e in EFFORTS if e not in ("none", "max"))  # no "max"; "none" only on some models
DEFAULT_MODEL = "default"  # not a Codex model: it means "no -m", so Codex's own default runs
DEFAULT_MODELS = (DEFAULT_MODEL,)
SCHEMA_FILE = "output-schema.json"
INSTALL = "Install the Codex CLI (https://github.com/openai/codex) and set CODEX_API_KEY"

# API keys that must survive the scrub (they end in _API_KEY). The login lives in
# CODEX_HOME or ~/.codex, which the scrub does not touch.
KEEP_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY")
_KEY_ENV = ("CODEX_API_KEY", "OPENAI_API_KEY")  # in the order the first one set is used

# Every feature that adds a tool, a connector or a way out of the sandbox: docs/providers.md.
DISABLED_FEATURES = (
    "apps", "plugins", "remote_plugin", "plugin_sharing", "plugin_discovery_prefetch",
    "tool_suggest", "skill_search", "skill_mcp_dependency_install",   # connectors and skills
    "browser_use", "browser_use_external", "browser_use_full_cdp_access",
    "browser_annotation_api", "in_app_browser", "in_app_local_automation",
    "computer_use", "image_generation", "view_image",                 # browsers, desktop, images
    "hooks", "multi_agent", "goals", "sleep_tool", "memories",        # other actors and state
    "shell_tool",                                                     # the shell, if it can go
)
# Not a feature flag: Codex's web search is a config key with its own off switch.
CONFIG_OVERRIDES = ('web_search="disabled"',)

# The safe command line is built from these. A Codex that lacks one would either fail with a
# usage error or run with the user's own config, so it is refused rather than approximated.
_REQUIRED_FLAGS = (
    "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
    "--sandbox", "--disable", "--config", "--model", "--cd",
)

_LIMIT_HINTS = ("usage limit", "rate limit", "rate_limit", "too many requests",
                "insufficient_quota", "exceeded your current quota")
_AUTH_HINTS = ("not logged in", "not signed in", "please log in", "please login",
               "please sign in", "log in again", "sign in again", "codex login",
               "no codex credentials", "unauthorized", "invalid api key", "incorrect api key",
               "invalid_api_key", "missing bearer", "authentication", "access token",
               "refresh token", "token_expired")
_SCHEMA_HINTS = ("invalid schema", "invalid_json_schema", "json schema", "output schema",
                 "output-schema", "response_format", "additionalproperties")
_MODEL_HINTS = ("does not exist", "not supported", "unsupported", "not found", "unknown",
                "invalid model", "no access", "do not have access", "does not have access")
_CONTEXT_HINTS = ("context length", "context_length_exceeded", "context window",
                  "maximum context")
_UNAVAILABLE_HINTS = ("overloaded", "service unavailable", "stream disconnected",
                      "error sending request")
_STATUS = re.compile(r"(?:status(?: code)?|http)[:\s]+(\d{3})\b")


class CodexProvider:
    name = "codex"
    streams_tokens = False
    supports_tools = True
    tool_schema = "string"  # --output-schema is strict mode, so arguments travel as JSON text

    def __init__(
        self, *, bin: str | None = None, models: Sequence[str] | None = None,
        effort: str | None = None, pass_env: Sequence[str] = (), context_length: int | None = None,
        plan_login: bool = False,
    ) -> None:
        if effort is not None and effort not in CODEX_EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(CODEX_EFFORTS)}, got {effort!r}")
        self._window = context_length  # no built-in: the default model changes under the CLI
        self.bin = bin or "codex"
        self.effort = effort
        self._models = tuple(models) if models else DEFAULT_MODELS
        self._keep = (*KEEP_ENV, *pass_env)
        self.plan_login = plan_login  # False: a run needs an API key; True: `codex login` will do
        self._flags: frozenset[str] | None = None
        self._signed_in = False
        self._lock = asyncio.Lock()

    def models(self) -> Sequence[str]:
        return self._models

    def context_length(self, model: str) -> int | None:
        return self._window

    async def probe(self) -> bool:
        """The CLI runs and has an API key (or, with plan login, is signed in). The key is read
        every time; a stored login's yes is kept, and a no is asked again next time."""
        if self._flags is None:
            async with self._lock:
                if self._flags is None:
                    self._flags = await probe_help(self.bin, args=("exec",))
        if self._flags is None:
            return False
        if first_key(self._env(), _KEY_ENV) is not None:
            return True  # a key is a login of its own, and exec uses it: no `login status` needed
        if not self.plan_login:
            return False  # the stored login is never asked
        if not self._signed_in:
            async with self._lock:
                self._signed_in = self._signed_in or await self._login_ok()
        return self._signed_in

    def _env(self) -> dict[str, str]:
        """The CLI's environment. The first key set is also given as CODEX_API_KEY, the name
        `codex exec` reads, so the key is what runs and a stored `codex login` is not."""
        env = child_env(self._keep)
        key = first_key(env, _KEY_ENV)
        if key:
            env["CODEX_API_KEY"] = key
        return env

    async def _login_ok(self) -> bool:
        # `codex login status` reads the stored login only: asked with plan login on, and no key.
        done = await run_quiet([self.bin, "login", "status"], env=self._env())
        return done is not None and done[0] == 0

    def ignored(self, req: Request) -> tuple[str, ...]:
        return ("reasoning_effort",) if req.effort and req.effort not in CODEX_EFFORTS else ()

    def _argv(self, req: Request, cwd: str, schema_path: str | None) -> list[str]:
        argv = [self.bin, "exec", "--json", "--ephemeral", "--skip-git-repo-check",
                "--ignore-user-config", "--ignore-rules", "-s", "read-only", "-C", cwd]
        for feature in DISABLED_FEATURES:
            argv += ["--disable", feature]
        for override in CONFIG_OVERRIDES:
            argv += ["-c", override]
        if req.model != DEFAULT_MODEL:
            argv += ["-m", req.model]
        effort = req.effort or self.effort
        if effort in CODEX_EFFORTS:
            argv += ["-c", f'model_reasoning_effort="{effort}"']
        if schema_path:
            argv += ["--output-schema", schema_path]
        argv.append("-")  # read the prompt from stdin
        return argv

    def unready(self) -> Error:
        if self._flags is None:
            return not_found(self.name, self.bin, INSTALL)
        if not self.plan_login:
            return no_key(self.name, _KEY_ENV[0], "OpenAI")
        return Error("auth", "No API key for codex, and the codex CLI is not signed in. Set "
                     "CODEX_API_KEY (recommended), or run `codex login` (your own plan, for local "
                     "personal use; check OpenAI's terms first).")

    async def run(self, req: Request, cwd: str, deadline: float) -> AsyncIterator[Event]:
        if not await self.probe():
            yield self.unready()
            return
        if req.images:
            yield Error("bad_request", "Images are not supported by codex yet: send them to a "
                        "claude model, or remove the image parts.", "unsupported_content_type",
                        "messages")
            return
        env = self._env()  # one snapshot: what is checked here is what the child gets
        if not self.plan_login and first_key(env, _KEY_ENV) is None:  # the key went away since probe()
            yield self.unready()
            return
        flags = self._flags or frozenset()
        missing = [f for f in _REQUIRED_FLAGS if f not in flags]
        if missing:
            yield Error("unavailable", f"This codex CLI does not list {', '.join(missing)} for "
                        "`codex exec`, so it cannot be run as a plain model. Upgrade Codex.",
                        "cli_unsupported")
            return
        schema_path = None
        if req.schema is not None:
            if "--output-schema" not in flags:
                yield Error("unsupported", "This codex CLI does not support structured output "
                            "(--output-schema); upgrade Codex to use response_format.",
                            "cli_unsupported")
                return
            schema_path = os.path.join(cwd, SCHEMA_FILE)
            try:
                with open(schema_path, "w", encoding="utf-8") as handle:
                    json.dump(req.schema, handle)
            except OSError as exc:
                yield Error("internal", f"Could not write the output schema: {exc.strerror or exc}")
                return

        argv = self._argv(req, cwd, schema_path)
        LOG.debug("argv %s", argv)
        stream = _Stream(tools=bool(req.tool_names))
        child = None
        failure: Error | None = None
        try:
            child = await spawn(argv, cwd=cwd, env=env, prompt=_stdin(req),
                                deadline=deadline)
            async with contextlib.aclosing(child.lines(deadline)) as lines:
                async for line in lines:
                    parsed = record(line)
                    if parsed is not None:
                        stream.feed(parsed)
        except FileNotFoundError:
            failure = not_found(self.name, self.bin, INSTALL)
        except TimeoutError:  # an OSError subclass, so it must be caught first
            if not stream.completed:  # a CLI that lingers after its turn still answered
                failure = Error("timeout", "The request timed out before the codex CLI "
                                "finished. Raise the server's --timeout, or ask for less.")
        except OSError as exc:
            failure = Error("unavailable", f"Could not start {self.bin!r}: {exc.strerror or exc}",
                            "cli_failed_to_start")
        except LineTooLong:
            failure = Error("internal", "The codex CLI wrote a single record over the size limit.")
        finally:
            if child is not None:
                await child.stop()
        if failure is None:
            tail = await child.stderr_tail() if child and not stream.ok else ""
            for event in stream.finish(tail):
                yield event
        else:
            yield failure


class _Stream:
    """Reads `exec --json` records. Pure, so it can be tested on recorded output."""

    def __init__(self, tools: bool = False) -> None:
        self.tools = tools  # the request offered tools, so the schema was built by the shim
        self.answer = ""  # the last non-empty agent_message
        self.usage: Usage | None = None
        self.completed = False  # turn.completed
        self.failed = False  # turn.failed
        self.message = ""  # what turn.failed said
        self.error = ""  # the last top-level error event: fatal only if no turn completes

    @property
    def ok(self) -> bool:
        return self.completed and not self.failed

    def feed(self, record: dict) -> None:
        kind = record.get("type")
        if kind == "item.completed":
            item = record.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    self.answer = text
        elif kind == "turn.completed":
            self.completed = True
            self.usage = _usage(record.get("usage"))
        elif kind == "turn.failed":
            self.failed = True
            error = record.get("error")
            message = error.get("message") if isinstance(error, dict) else None
            self.message = message if isinstance(message, str) else ""
        elif kind == "error":
            message = record.get("message")
            if isinstance(message, str):
                self.error = message

    def finish(self, stderr: str) -> list[Event]:
        """The closing events, once the CLI has stopped. `stderr` is read only on failure."""
        if self.failed:
            return [classify(self.message or self.error, stderr, self.tools)]
        if not self.completed:
            return [classify(self.error, stderr, self.tools)]
        if not self.answer:
            return [Error("internal", "The codex CLI finished the turn with no reply.",
                          "empty_reply")]
        events: list[Event] = [TextDelta(self.answer)]
        if self.usage is not None:
            events.append(self.usage)
        events.append(Done())
        return events


def _usage(raw: object) -> Usage | None:
    """Codex's `input_tokens` already contains the cached ones, as `prompt_tokens` should.

    `output_tokens` contains the reasoning ones (`reasoning_output_tokens` is a share of it,
    as in OpenAI's own usage), so adding them would count them twice. No cost is reported.
    """
    if not isinstance(raw, dict):
        return None
    return Usage(num(raw.get("input_tokens")), num(raw.get("output_tokens")),
                 num(raw.get("cached_input_tokens")),
                 reasoning_tokens=num(raw.get("reasoning_output_tokens")))


def _stdin(req: Request) -> str:
    """The prompt, with the system text in front in a tag nothing else in the prompt uses."""
    system = system_text(req)
    if not system:
        return req.prompt
    tag = pick_tag(f"{system}\n{req.prompt}", "system")
    return (f"The operator's instructions for this conversation are in the <{tag}> element "
            f"below. Follow them in every reply.\n\n<{tag}>\n{system}\n</{tag}>\n\n{req.prompt}")


def classify(message: str, stderr: str, tools: bool = False) -> Error:
    """The error for a run that failed, read from what Codex said and then from stderr.

    `tools` is whether the request offered tools: then the schema is the shim's own, so a
    schema Codex rejects is not the client's `response_format` and is not the client's to fix.
    """
    said = squash(message or stderr or "")
    text = f"{message} {stderr}".lower()
    found = _STATUS.search(text)
    status = int(found.group(1)) if found else None
    if status == 429 or _has(text, _LIMIT_HINTS):
        return Error("rate_limit", f"Codex reports a usage or rate limit: {said} Try again later.")
    if status in (401, 403) or _has(text, _AUTH_HINTS):
        return Error("auth", "The codex CLI has no credentials it accepts. Check that "
                     "CODEX_API_KEY is valid (with --plan-login, run `codex login` instead). "
                     f"The CLI said: {said}")
    if _has(text, _SCHEMA_HINTS):
        if tools:
            return Error("internal", "Codex rejected the tool-call reply schema that openai-shim "
                         "built for this request, which is a bug here or a change in Codex's "
                         f"strict output rules, not in your request. The CLI said: {said}",
                         "invalid_tool_schema")
        return Error("bad_request", "Codex rejected the response_format schema. Its structured "
                     "output is strict: every object needs additionalProperties: false and every "
                     f"property listed in required. The CLI said: {said}", "invalid_json_schema")
    if "model_not_found" in text or ("model" in text and (
            status == 404 or _has(text, _MODEL_HINTS))):
        return Error("bad_request", "The model does not exist or is not available on this "
                     f"account. Use codex/default for Codex's own default model. The CLI said: {said}",
                     "model_not_found")
    if _has(text, _CONTEXT_HINTS):
        return Error("bad_request", f"The conversation is too long for the model: {said}",
                     "context_length_exceeded")
    if status in (500, 502, 503, 504, 529) or _has(text, _UNAVAILABLE_HINTS):
        return Error("unavailable", f"OpenAI's API is overloaded or unreachable: {said}",
                     "upstream_unavailable")
    return Error("internal", f"Codex failed: {said or 'no output'}", "cli_error")


def _has(text: str, hints: Sequence[str]) -> bool:
    return any(hint in text for hint in hints)


PROVIDER = CodexProvider
