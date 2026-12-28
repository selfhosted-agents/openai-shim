"""OpenAI chat-completions on the wire: request parsing, prompt rendering, response bodies.

Pure functions over dicts and dataclasses: no sockets, no processes, no vendor.
"""

from __future__ import annotations

import base64
import json
import re
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .native import NATIVE, CallError, ToolRequest, checked, system_note
from .providers.base import EFFORTS, Error, Image, Request, ToolSchema, Usage, pick_tag
from .tools import (
    ToolCall,
    ToolReplyError,
    ToolsError,
    Toolset,
    native_calls,
    parse_reply,
    parse_tools,
    render_call,
    render_result,
)

# Request keys that are read and acted on, so they never appear in the ignored list.
_HANDLED_KEYS = frozenset({
    "model", "messages", "stream", "stream_options", "reasoning_effort",
    "response_format", "n", "user", "tools", "tool_choice", "parallel_tool_calls",
})
_LEGACY_TOOL_KEYS = ("functions", "function_call")  # superseded by tools and tool_choice
_DATA_URL = re.compile(r"data:(image/(?:png|jpeg|gif|webp));base64,(.+)")
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # Anthropic's cap on one image, as base64

# Error.kind -> (HTTP status, OpenAI error type, default code).
ERRORS = {
    "auth": (401, "authentication_error", "not_authenticated"),
    "rate_limit": (429, "rate_limit_error", "rate_limited"),
    "bad_request": (400, "invalid_request_error", "bad_request"),
    "unsupported": (501, "server_error", "unsupported"),
    "unavailable": (503, "server_error", "unavailable"),
    "timeout": (504, "server_error", "timeout"),
    "internal": (500, "server_error", "internal_error"),
}
_ERROR_PARAMS = {"model_not_found": "model", "context_length_exceeded": "messages",
                 "invalid_json_schema": "response_format"}


class ApiError(Exception):
    """An error with an HTTP status, rendered in OpenAI's error shape."""

    def __init__(
        self, status: int, message: str, *, type: str = "invalid_request_error",
        code: str | None = None, param: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type
        self.code = code
        self.param = param
        self.headers = dict(headers or {})

    def body(self) -> dict:
        return {"error": {
            "message": self.message, "type": self.type, "param": self.param, "code": self.code}}


def api_error(err: Error) -> ApiError:
    status, type_, code = ERRORS[err.kind]
    code = err.code or code
    if code == "model_not_found":  # OpenAI's status for it, whichever provider said so
        status = 404
    return ApiError(status, err.message, type=type_, code=code,
                    param=err.param or _ERROR_PARAMS.get(code))


# ----------------------------------------------------------------------------- request

@dataclass(frozen=True)
class Chat:
    """A validated chat-completions request."""

    model: str  # as the client sent it, prefix included
    system: str | None
    turns: tuple[tuple[str, str], ...]  # (role, text); the last is the user's or a tool's
    stream: bool = False
    include_usage: bool = False
    effort: str | None = None
    schema: dict | None = None
    json_object: bool = False
    ignored: tuple[str, ...] = ()  # parameters that were sent and cannot be honoured
    tools: Toolset | None = None  # None when there is nothing to offer (or tool_choice is none)
    images: tuple[Image, ...] = ()

    def request(self, model: str, stream: bool, tool_schema: ToolSchema = "string") -> Request:
        """The provider's request. `tool_schema` is the provider's own (`Provider.tool_schema`):
        it decides how the tools are described to the model and what shape the reply must have.
        A "native" provider gets the tools themselves (`native.ToolRequest`) and no reply schema."""
        system, schema = self.system, self.schema
        if self.tools is not None and tool_schema == NATIVE:
            return ToolRequest(
                model=model, system="\n\n".join(filter(None, [system, system_note(self.tools)])),
                prompt=render_prompt(self.turns), effort=self.effort, schema=None,
                json_object=self.json_object, stream=stream, images=self.images,
                tool_names=frozenset(s.name for s in self.tools.specs), tools=self.tools)
        if self.tools is not None:  # the provider only sees a system text and a schema
            system = "\n\n".join(filter(None, [system, self.tools.instructions]))
            schema = self.tools.schema
        return Request(
            model=model, system=system, prompt=render_prompt(self.turns),
            effort=self.effort, schema=schema, json_object=self.json_object, stream=stream,
            tool_names=frozenset(s.name for s in self.tools.specs) if self.tools else frozenset(),
            images=self.images)


def _bad(message: str, param: str | None = None, code: str | None = None) -> ApiError:
    return ApiError(400, message, param=param, code=code)


def _utf8(text: str, at: str) -> str:
    """`text`, or a 400 naming `at` if it cannot be encoded as UTF-8 (a lone surrogate)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise _bad(f"{at} contains a lone surrogate, which is not valid text.", at,
                   "invalid_value") from None
    return text


def _message_text(content: Any, where: str, *, allow_none: bool, images: list | None = None) -> str:
    """The text of a message's content. Its images go to `images`, or are a 400 where that is None."""
    if content is None:
        if allow_none:
            return ""
        raise _bad(f"{where} is required.", where, "missing_required_parameter")
    if isinstance(content, str):
        return _utf8(content, where)
    if isinstance(content, list):
        pieces: list[str] = []
        for i, part in enumerate(content):
            at = f"{where}[{i}]"
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "image_url" and images is not None:
                images.append(_image(part, at))
                continue
            if kind != "text":
                raise _bad(
                    f"Only text content, and images in user messages, are supported, but {at} "
                    f"has type {kind!r}.", at, "unsupported_content_type")
            text = part.get("text")
            if not isinstance(text, str):
                raise _bad(f"{at}.text must be a string.", at, "invalid_type")
            pieces.append(_utf8(text, f"{at}.text"))
        return "".join(pieces)
    raise _bad(f"{where} must be a string or a list of text parts.", where, "invalid_type")


def _image(part: dict, at: str) -> tuple[str | None, str | None, str | None]:
    """`(media_type, data, url)` of an `image_url` part: an https link, or a base64 data URL."""
    value = part.get("image_url")
    url = value.get("url") if isinstance(value, dict) else None
    if isinstance(url, str) and url.startswith("https://"):
        return None, None, _utf8(url, f"{at}.image_url.url")
    found = _DATA_URL.fullmatch(url) if isinstance(url, str) else None
    try:
        if found is None or len(found[2]) > MAX_IMAGE_BYTES:
            raise ValueError
        base64.b64decode(found[2], validate=True)
    except ValueError:
        raise _bad(f"{at}.image_url.url must be an https link, or a base64 data URL of a PNG, "
                   "JPEG, GIF or WebP image of at most 5 MB.", f"{at}.image_url",
                   "invalid_image_url") from None
    return found[1], found[2], None


def parse_chat_request(body: Any) -> Chat:
    """Validate a chat-completions body. Raises `ApiError` (400) on anything unsupported."""
    if not isinstance(body, dict):
        raise _bad("The request body must be a JSON object.")

    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        raise _bad("'model' is required, for example 'claude/sonnet'.", "model",
                   "missing_required_parameter")

    for key in _LEGACY_TOOL_KEYS:
        if body.get(key) not in (None, [], "none"):
            raise _bad(f"'{key}' is deprecated and not supported: send 'tools' and "
                       f"'tool_choice' instead.", key, "unsupported_parameter")
    try:
        tools = parse_tools(body)
    except ToolsError as exc:
        raise _bad(str(exc), exc.param, exc.code) from None

    n = 1 if body.get("n") is None else body["n"]
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise _bad("'n' must be a positive integer.", "n", "invalid_value")
    if n > 1:
        raise _bad("'n' greater than 1 is not supported; only one choice is generated.",
                   "n", "unsupported_parameter")

    if body.get("modalities") not in (None, ["text"]):
        raise _bad("Only text output is supported; remove 'modalities'.", "modalities",
                   "unsupported_parameter")
    if body.get("audio") is not None:
        raise _bad("Audio output is not supported.", "audio", "unsupported_parameter")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise _bad("'messages' must be a non-empty list.", "messages",
                   "missing_required_parameter")

    system: list[str] = []
    turns: list[tuple[str, str]] = []
    images: list[Image] = []
    named = False
    for i, message in enumerate(messages):
        at = f"messages[{i}]"
        if not isinstance(message, dict):
            raise _bad(f"{at} must be an object.", at, "invalid_type")
        role = message.get("role")
        if role == "function" or message.get("function_call"):
            raise _bad(f"{at}: legacy function messages are not supported; use tool_calls and "
                       f"the 'tool' role.", at, "unsupported_parameter")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise _bad(f"{at}.role must be system, developer, user, assistant or tool.",
                       f"{at}.role", "invalid_value")
        found: list = []
        text = _message_text(message.get("content"), f"{at}.content",
                             allow_none=role == "assistant", images=found if role == "user" else None)
        if message.get("tool_calls") and role != "assistant":
            raise _bad(f"{at}.tool_calls is only allowed on assistant messages.",
                       f"{at}.tool_calls", "invalid_value")
        if role == "assistant":
            text = "\n".join(filter(None, [text, *_call_lines(message.get("tool_calls"), at)]))
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise _bad(f"{at}.tool_call_id is required on a tool message.",
                           f"{at}.tool_call_id", "missing_required_parameter")
            text = render_result(_utf8(call_id, f"{at}.tool_call_id"), text)
        named = named or message.get("name") is not None
        if role in ("system", "developer"):
            if text.strip():
                system.append(text)
        else:
            images += [Image(len(turns), *image) for image in found]
            turns.append((role, text))

    if not turns or turns[-1][0] not in ("user", "tool"):
        raise _bad("The last message must be from the user, or a tool result.", "messages",
                   "invalid_value")
    if not turns[-1][1].strip() and not (images and images[-1].turn == len(turns) - 1):
        raise _bad("The last user message is empty.", "messages", "invalid_value")

    stream = body.get("stream")
    if stream is not None and not isinstance(stream, bool):
        raise _bad("'stream' must be a boolean.", "stream", "invalid_type")
    options = body.get("stream_options")

    ignored = {key for key, value in body.items()
               if key not in _HANDLED_KEYS and key not in _LEGACY_TOOL_KEYS
               and key not in ("modalities", "audio") and value is not None}
    if named:
        ignored.add("messages[].name")

    effort = body.get("reasoning_effort")
    if effort is not None and effort not in EFFORTS:
        raise _bad(f"'reasoning_effort' must be one of: {', '.join(EFFORTS)}.",
                   "reasoning_effort", "invalid_value")

    schema, json_object = _response_format(body.get("response_format"))
    if tools is not None and (schema is not None or json_object):
        raise _bad("'response_format' cannot be combined with 'tools': the reply is already "
                   "structured. Send one or the other.", "response_format",
                   "unsupported_parameter")
    return Chat(
        model=model, system="\n\n".join(system) or None, turns=tuple(turns),
        stream=bool(stream), include_usage=bool(isinstance(options, dict)
                                                and options.get("include_usage")),
        effort=effort, schema=schema, json_object=json_object, ignored=tuple(sorted(ignored)),
        tools=tools, images=tuple(images))


def _call_lines(calls: Any, at: str) -> list[str]:
    """The transcript lines for an assistant message's `tool_calls`."""
    if calls is None:
        return []
    if not isinstance(calls, list):
        raise _bad(f"{at}.tool_calls must be a list.", f"{at}.tool_calls", "invalid_type")
    lines = []
    for j, call in enumerate(calls):
        where = f"{at}.tool_calls[{j}]"
        fn = call.get("function") if isinstance(call, dict) else None
        if not (isinstance(fn, dict) and call.get("type", "function") == "function"
                and isinstance(call.get("id"), str) and isinstance(fn.get("name"), str)
                and isinstance(fn.get("arguments"), str)):
            raise _bad(f"{where} must be a function call with an id, a name and arguments "
                       f"as a JSON string.", where, "invalid_value")
        call_id, name, arguments = (
            _utf8(v, where) for v in (call["id"], fn["name"], fn["arguments"]))
        lines.append(render_call(call_id, name, arguments))
    return lines


def _response_format(value: Any) -> tuple[dict | None, bool]:
    """`(schema, json_object)` from a `response_format` value."""
    if value is None:
        return None, False
    kind = value.get("type") if isinstance(value, dict) else None
    if kind == "text":
        return None, False
    if kind == "json_object":
        return None, True
    if kind == "json_schema":
        spec = value.get("json_schema")
        schema = spec.get("schema") if isinstance(spec, dict) else None
        if not isinstance(schema, dict):
            raise _bad("'response_format.json_schema.schema' must be a JSON Schema object.",
                       "response_format", "invalid_value")
        return schema, False
    raise _bad("'response_format.type' must be text, json_object or json_schema.",
               "response_format", "invalid_value")


def render_prompt(turns: Sequence[tuple[str, str]]) -> str:
    """One prompt from the user and assistant turns; the last turn is the ask.

    Each message, a lone first one too, is wrapped in a tag that carries its role, so a message
    that quotes another speaker cannot pass as one. The tag is the shortest of m, m1, m2, ...
    that no message names (`pick_tag`): a message cannot close its own turn, and the same
    conversation always renders the same bytes, which keeps a growing history's prefix cacheable. Tool calls and results are lines inside the
    assistant's and the tool's turns (see `tools.render_call`), so they get the same protection.
    """
    tag = pick_tag("\n".join(text for _, text in turns), "m")
    blocks = [f'<{tag} role="{role}">\n{text}\n</{tag}>' for role, text in turns]
    # The same words with or without tool turns: the header opens every request, so a change re-caches the history.
    return (
        f'The conversation so far follows, one <{tag} role="..."> element per message. '
        "Reply to the latest message as the assistant. A tool message is the result of a tool call you made. "
        f"Output only your reply, without <{tag}> tags.\n\n" + "\n".join(blocks)
    )


# ---------------------------------------------------------------------------- responses

def new_completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def usage_dict(usage: Usage | None) -> dict:
    u = usage or Usage(0, 0)
    return {
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": u.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": u.reasoning_tokens},
    }


def tool_call_wire(call: ToolCall, index: int | None = None) -> dict:
    """A call as OpenAI sends it; a stream's delta also carries the call's `index`."""
    wire: dict[str, Any] = {"id": call.id, "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments}}
    return wire if index is None else {"index": index, **wire}


def parse_tool_reply(text: str, tools: Toolset,
                     uses: list | tuple = ()) -> tuple[str | None, tuple[ToolCall, ...]]:
    """The model's answer as `(content, calls)`, or a 502 that shows how it began.

    Native calls (`uses`) win: they are the model's own tool calling. Otherwise the answer is
    the JSON reply. There is no retry: a second run costs as much as the first and fails the
    same way as often as not, so the client gets a clear error and decides.

    Every call is then repaired and checked against its tool's parameters (`native.checked`):
    one that leaves out a required argument is the same 502, never a call the client must refuse.
    """
    try:
        if uses:
            content, calls = None, native_calls(list(uses), tools)
        else:
            content, calls = parse_reply(text, tools)
        return content, tuple(
            ToolCall(c.id, c.name, checked(c.name, c.arguments, tools)) for c in calls)
    except (ToolReplyError, CallError) as exc:
        began = " ".join(text.split())[:160]
        raise ApiError(
            502, f"The model's reply was not a valid tool-call reply: {exc}. Send the request "
                 f"again. The reply began: {began}", type="server_error",
            code="upstream_invalid_tool_call") from None


def completion_body(
    *, id: str, model: str, content: str | None, usage: Usage | None,
    created: int | None = None, tool_calls: Sequence[ToolCall] = (),
) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content, "refusal": None}
    if tool_calls:
        message["tool_calls"] = [tool_call_wire(c) for c in tool_calls]
    body: dict[str, Any] = {
        "id": id,
        "object": "chat.completion",
        "created": int(time.time()) if created is None else created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
    }
    if usage is not None:  # unknown is absent, never 0 tokens
        body["usage"] = usage_dict(usage)
        if usage.cost_usd is not None:
            body["x_cost_usd"] = usage.cost_usd  # not OpenAI schema: the CLI's own figure
    return body


def chunk_body(
    *, id: str, model: str, created: int, delta: Mapping[str, Any] | None = None,
    finish_reason: str | None = None, usage: Usage | None = None,
    with_usage_field: bool = False,
) -> dict:
    """One `chat.completion.chunk`.

    The final usage chunk has no choices. With `stream_options.include_usage` OpenAI also
    puts `usage: null` on every other chunk, which `with_usage_field` reproduces.
    """
    chunk: dict[str, Any] = {
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model}
    if usage is not None:
        chunk["choices"] = []
        chunk["usage"] = usage_dict(usage)
        if usage.cost_usd is not None:
            chunk["x_cost_usd"] = usage.cost_usd
        return chunk
    chunk["choices"] = [{"index": 0, "delta": dict(delta or {}), "finish_reason": finish_reason}]
    if with_usage_field:
        chunk["usage"] = None
    return chunk


def sse_event(data: Any) -> bytes:
    return b"data: " + json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode() + b"\n\n"


SSE_DONE = b"data: [DONE]\n\n"


def model_object(model_id: str, owner: str, context_length: int | None = None) -> dict:
    """`context_length` is how much one request may hold, the field OpenAI-compatible servers publish for it; absent
    when nobody here knows, so a client never reads a guess as a limit."""
    return {"id": model_id, "object": "model", "created": 0, "owned_by": owner,
            **({"context_length": context_length} if context_length else {})}


def models_body(models: Iterable[tuple[str, str]], windows: Mapping[str, int] | None = None) -> dict:
    """`models` is (id, owner) pairs; `windows` maps an id to its `context_length`, for the ids that have one."""
    windows = windows or {}
    return {"object": "list", "data": [model_object(m, owner, windows.get(m)) for m, owner in models]}
