"""The contract between the server and a vendor CLI, and the helpers providers share.

See docs/providers.md.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

# reasoning_effort, in OpenAI terms. "none" turns thinking off, where the CLI can.
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
JSON_OBJECT_HINT = "Respond with a single valid JSON object and nothing else."


@dataclass(frozen=True)
class Image:
    """An image in a user message: base64 `data` of `media_type`, or an https `url` that the
    model's API fetches (the server never does)."""

    turn: int  # the index of its message in the conversation: the image follows that text
    media_type: str | None = None
    data: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class Request:
    """One chat request, reduced to what a headless CLI can act on."""

    model: str  # the provider's own id: the routing prefix is already gone
    system: str | None
    prompt: str  # the whole conversation, already rendered as text
    effort: str | None = None  # one of EFFORTS
    schema: dict | None = None  # JSON Schema the answer must follow
    json_object: bool = False  # any JSON object will do
    stream: bool = False  # emit text as it is produced
    tool_names: frozenset[str] = frozenset()  # client tools a native call may name (ToolUse)
    images: tuple[Image, ...] = ()  # a provider that cannot take them answers a bad_request Error


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ContentDelta:
    """Words of the reply's `content` in a request with tools, sent to the client as they arrive.
    The whole reply still follows as one `TextDelta` (its JSON), which carries the calls."""

    text: str


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int  # includes cached tokens
    completion_tokens: int
    cached_tokens: int = 0
    cost_usd: float | None = None  # the CLI's own figure, if it reports one
    reasoning_tokens: int = 0  # thinking, a share of completion_tokens


@dataclass(frozen=True)
class Done:
    pass


ErrorKind = Literal[
    "auth", "rate_limit", "bad_request", "unsupported", "unavailable", "timeout", "internal"
]


@dataclass(frozen=True)
class Error:
    kind: ErrorKind
    message: str  # shown to the client: say what to do, quote the CLI, never the prompt
    code: str | None = None  # overrides the kind's default error code
    param: str | None = None  # overrides the request field the code usually names


@dataclass(frozen=True)
class ToolUse:
    """A native tool call the model made to one of `Request.tool_names`. The run stops there:
    the client runs the tool, so the reply is the call itself."""

    name: str
    arguments: dict


Event = TextDelta | ContentDelta | Usage | ToolUse | Done | Error

# How a request's tools reach the CLI: in a reply schema whose call arguments are a JSON string, or
# ("native") as the CLI's own tools, in a `native.ToolRequest`. See `Provider.tool_schema`.
ToolSchema = Literal["string", "native"]


class Provider(Protocol):
    """A vendor CLI the server can route to. The module name is the routing prefix."""

    name: str
    streams_tokens: bool  # False if the CLI only returns whole replies
    supports_tools: bool  # True if it can answer in the JSON Schema it is given (tool calls)
    tool_schema: ToolSchema  # "string" or "native", read only if `supports_tools`: docs/providers.md

    def models(self) -> Sequence[str]:
        """Ids listed under /v1/models (the CLI also takes ids that are not listed)."""
        ...

    def context_length(self, model: str) -> int | None:
        """Tokens one request to `model` may hold, published as `context_length` on /v1/models; None when
        nobody here knows (a client then assumes nothing of its own)."""
        ...

    async def probe(self) -> bool:
        """Whether the CLI can be run, with a credential it may use: an API key, or with `plan_login`
        the CLI's own sign-in. Cheap once it has answered yes; retried after no."""
        ...

    def unready(self) -> Error:
        """The error a request gets while `probe()` says no: no CLI to run, or no API key."""
        ...

    def ignored(self, req: Request) -> tuple[str, ...]:
        """Names of request parameters this CLI cannot honour, for X-Ignored-Params."""
        ...

    def run(self, req: Request, cwd: str, deadline: float) -> AsyncIterator[Event]:
        """Run the CLI and stream events until `time.monotonic()` reaches `deadline`.

        `cwd` is the request's own temporary directory, removed after the run: the CLI runs in it, or
        keeps its files there and runs in a fixed folder of the provider's (claude does).

        Zero or more TextDelta, then any ToolUse, at most one Usage, then exactly one Done or
        Error, last. The child must be stopped, with everything it started, when the iterator
        is closed or cancelled.
        """
        ...


# ------------------------------------------------------------------ shared by providers

def system_text(req: Request) -> str:
    """The request's system text, with the instruction for `json_object` added."""
    return "\n\n".join(filter(None, [req.system, JSON_OBJECT_HINT if req.json_object else None]))


def pick_tag(text: str, base: str) -> str:
    """The shortest of `base`, `base1`, `base2`, ... that no element in `text` is named (`<tag`, `</tag`, any case).

    A message wrapped in that tag cannot close its own element or open another one. The choice
    depends on `text` alone, so the same conversation always gets the same tag.
    """
    tag, n = base, 0
    while re.search(rf"</?{tag}(?![\w-])", text, re.IGNORECASE):
        n += 1
        tag = f"{base}{n}"
    return tag


def squash(text: str, limit: int = 300) -> str:
    """`text` on one line, cut to `limit` characters (an ellipsis is the last one)."""
    said = " ".join(text.split())
    return said if len(said) <= limit else said[: limit - 1] + "…"


def num(value: object) -> int:
    """`value` as a token count: 0 for anything that is not a number."""
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0


def record(line: bytes) -> dict | None:
    """A CLI output line as a JSON object, or None for warnings, blank lines and other text."""
    text = line.decode(errors="replace").strip()
    if not text.startswith("{"):
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def first_key(env: Mapping[str, str], names: Sequence[str]) -> str | None:
    """The first of `names` that `env` sets to something besides blanks, trimmed (the CLIs
    trim a key too and then ignore a blank one), or None."""
    return next((v for n in names if (v := (env.get(n) or "").strip())), None)


def no_key(name: str, key_env: str, vendor: str) -> Error:
    """The error for a provider that has no API key while plan sign-in is off (the default)."""
    return Error(
        "auth", f"No API key for {name}: set {key_env} (recommended). To use your own plan's "
        f"sign-in instead, check {vendor}'s terms first, then start with --plan-login.")


def not_found(name: str, bin: str, install: str) -> Error:
    """The error for a CLI that cannot be started: `install` says where to get it."""
    return Error(
        "unavailable", f"The {bin!r} command was not found. {install}, or point the server at "
        f"it with --bin {name}=PATH.", "cli_not_found")
