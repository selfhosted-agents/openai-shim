"""Tool-call passthrough: the model proposes calls, the client runs them.

The request side turns `tools` into a block of system-prompt text and a JSON Schema the CLI
must answer in; the reply side turns that answer back into OpenAI tool calls. Pure functions:
no sockets, no processes, no vendor. A provider never sees any of it, only the finished system
text, prompt and schema, and the CLI's own tools stay off throughout.

The schema is OpenAI's strict subset (every object closed, every property required, no
free-form object), where a tool's arguments cannot be written down, so `arguments` is a
JSON-encoded string and the parameters are in the prompt only. A "native" provider gets the
tools themselves instead (`native.py`).
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field, replace

MAX_TOOLS = 128  # OpenAI's own cap
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ToolsError(ValueError):
    """A bad `tools`, `tool_choice` or `parallel_tool_calls`; `param` names the field."""

    def __init__(self, message: str, param: str, code: str = "invalid_value") -> None:
        super().__init__(message)
        self.param = param
        self.code = code


class ToolReplyError(ValueError):
    """The model's answer is not a valid tool-call reply. The message says why."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str | None
    parameters: dict


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as OpenAI sends it


@dataclass(frozen=True)
class Toolset:
    """The tools on offer for one request, already narrowed to the forced one if any."""

    specs: tuple[ToolSpec, ...]
    required: bool  # at least one call (also true when one function is forced)
    forced: str | None
    parallel: bool
    instructions: str = ""  # appended to the system prompt
    schema: dict = field(default_factory=dict)  # the shape the CLI must answer in


def _dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------- the request

def parse_tools(body: dict) -> Toolset | None:
    """The tools to offer for a request body, or None when there is nothing to offer.

    `tool_choice: "none"` offers nothing, so that request takes the plain path.
    """
    specs = _specs(body.get("tools"))
    required, forced, off = _choice(body.get("tool_choice"), specs)
    parallel = body.get("parallel_tool_calls")
    if parallel is not None and not isinstance(parallel, bool):
        raise ToolsError("'parallel_tool_calls' must be a boolean.", "parallel_tool_calls",
                         "invalid_type")
    if off or not specs:
        return None
    offered = tuple(s for s in specs if s.name == forced) if forced else specs
    core = Toolset(offered, required, forced, parallel is not False)
    try:  # built here, so a schema too deep to serialise or clean is a 400 and not a crash later
        built = replace(core, instructions=_instructions(core), schema=_schema(core))
        for spec in offered:
            clean_schema(spec.parameters)  # as `native.definitions` will
    except RecursionError:
        raise ToolsError("The tool parameter schemas are nested too deeply.", "tools") from None
    try:  # the instructions hold every description and parameter schema, and go to a CLI as UTF-8
        built.instructions.encode("utf-8")
    except UnicodeEncodeError:
        raise ToolsError("'tools' contains a lone surrogate, which is not valid text.",
                         "tools") from None
    return built


def _specs(tools: object) -> tuple[ToolSpec, ...]:
    if tools is None or tools == []:
        return ()
    if not isinstance(tools, list):
        raise ToolsError("'tools' must be a list.", "tools", "invalid_type")
    if len(tools) > MAX_TOOLS:
        raise ToolsError(f"At most {MAX_TOOLS} tools are supported; {len(tools)} were sent.",
                         "tools")
    specs: list[ToolSpec] = []
    for i, tool in enumerate(tools):
        at = f"tools[{i}]"
        if not isinstance(tool, dict) or tool.get("type") != "function":
            kind = tool.get("type") if isinstance(tool, dict) else None
            raise ToolsError(f"{at}.type must be 'function', not {kind!r}: only function tools "
                             f"are supported.", f"{at}.type")
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise ToolsError(f"{at}.function must be an object.", f"{at}.function", "invalid_type")
        name, description, parameters = fn.get("name"), fn.get("description"), fn.get("parameters")
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ToolsError(f"{at}.function.name must be 1 to 64 letters, digits, underscores "
                             f"or dashes.", f"{at}.function.name")
        if any(s.name == name for s in specs):
            raise ToolsError(f"The tool name {name!r} is used twice.", f"{at}.function.name")
        if description is not None and not isinstance(description, str):
            raise ToolsError(f"{at}.function.description must be a string.",
                             f"{at}.function.description", "invalid_type")
        if parameters is not None and not isinstance(parameters, dict):
            raise ToolsError(f"{at}.function.parameters must be a JSON Schema object.",
                             f"{at}.function.parameters", "invalid_type")
        specs.append(ToolSpec(name, description, parameters or {"type": "object", "properties": {}}))
    return tuple(specs)


def _choice(choice: object, specs: tuple[ToolSpec, ...]) -> tuple[bool, str | None, bool]:
    """`(required, forced name, off)` from `tool_choice`."""
    if choice is None or choice == "auto":
        return False, None, False
    if choice == "none":
        return False, None, True
    forced = None
    if choice != "required":
        fn = choice.get("function") if isinstance(choice, dict) else None
        if not (isinstance(choice, dict) and choice.get("type") == "function"
                and isinstance(fn, dict) and isinstance(fn.get("name"), str)):
            raise ToolsError(
                "'tool_choice' must be 'auto', 'none', 'required' or "
                '{"type": "function", "function": {"name": ...}}.', "tool_choice")
        forced = fn["name"]
    if not specs:
        raise ToolsError("'tool_choice' needs 'tools'.", "tool_choice")
    if forced is not None and all(s.name != forced for s in specs):
        raise ToolsError(f"'tool_choice' names {forced!r}, which is not in 'tools'.", "tool_choice")
    return True, forced, False


def _instructions(tools: Toolset) -> str:
    lines = [
        "You can call the tools listed below, but you cannot run them: the caller runs them and "
        "sends the results back.",
        'Reply with ONE JSON object and nothing else: {"content": string or null, "tool_calls": '
        '[{"name": string, "arguments": string}]}.',
        'To use a tool, put the call in "tool_calls" ("content" may then be null or a short '
        'note). Otherwise answer in "content" and leave "tool_calls" empty.',
        '"name" must be one of the listed tools. "arguments" is a string holding that '
        "tool's arguments as a JSON object, and the object must follow its parameters "
        'schema: the object {"city":"Paris"} is written "{\\"city\\":\\"Paris\\"}", and '
        'a tool that takes no arguments gets "{}".',
        'In the conversation your earlier calls are "tool_call:" lines and their results are '
        "tool messages; never write those markers yourself.",
    ]
    if tools.forced:
        lines.append(f"You must call the tool {_dumps(tools.forced)} in this reply.")
    elif tools.required:
        lines.append("You must call at least one tool in this reply.")
    if not tools.parallel:
        lines.append("Call at most one tool in this reply.")
    lines.append("Tools, one JSON object per line:")
    for spec in tools.specs:
        entry: dict = {"name": spec.name}
        if spec.description:
            entry["description"] = spec.description
        entry["parameters"] = spec.parameters
        lines.append(_dumps(entry))
    return "\n".join(lines)


def _schema(tools: Toolset) -> dict:
    """A tool name on offer and the arguments as a JSON-encoded string: nothing in it is free-form,
    which is all a strict-mode CLI accepts, and the parameters are not in it."""
    call = {"type": "object", "properties": {
        "name": {"type": "string", "enum": [s.name for s in tools.specs]},
        "arguments": {"type": "string"}}, "required": ["name", "arguments"], "additionalProperties": False}
    calls: dict = {"type": "array", "items": call}
    if tools.required:
        calls["minItems"] = 1
    if not tools.parallel:
        calls["maxItems"] = 1
    return {
        "type": "object",
        "properties": {"content": {"type": ["string", "null"]}, "tool_calls": calls},
        "required": ["content", "tool_calls"], "additionalProperties": False}


# Standard JSON Schema keywords. A validator in strict mode rejects a whole schema over one vendor
# extension (MCP servers send `x-mcp-header`, OpenAPI tools send `nullable`), so anything else is
# dropped before a tool's schema reaches a CLI (`native.definitions`).
_KEYWORDS = frozenset({
    "type", "properties", "required", "items", "prefixItems", "additionalProperties",
    "patternProperties", "propertyNames", "unevaluatedProperties", "unevaluatedItems",
    "enum", "const", "default", "examples", "description", "title", "format", "pattern",
    "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "multipleOf", "minItems", "maxItems", "uniqueItems", "contains", "minContains",
    "maxContains", "minProperties", "maxProperties", "dependentRequired", "dependentSchemas",
    "anyOf", "oneOf", "allOf", "not", "if", "then", "else", "$ref", "$defs", "definitions",
    "$id", "$comment", "deprecated", "readOnly", "writeOnly", "contentEncoding",
    "contentMediaType"})
# Keywords whose value is data or names, never a schema: kept exactly as sent.
_DATA = frozenset({"enum", "const", "default", "examples", "required", "dependentRequired"})
# Keywords whose value maps names (which may look like anything) to schemas.
_NAMED = frozenset({"properties", "patternProperties", "dependentSchemas", "$defs", "definitions"})


def clean_schema(node: object) -> object:
    """`node` with every non-standard keyword removed, at every depth."""
    if isinstance(node, list):
        return [clean_schema(v) for v in node]
    if not isinstance(node, dict):
        return node
    out: dict = {}
    for key, value in node.items():
        if key not in _KEYWORDS:
            continue
        if key in _DATA:
            out[key] = value
        elif key in _NAMED and isinstance(value, dict):
            out[key] = {name: clean_schema(sub) for name, sub in value.items()}
        else:
            out[key] = clean_schema(value)
    return out



# ----------------------------------------------------------------------------- the history

def render_call(call_id: str, name: str, arguments: str) -> str:
    """An earlier call, as one line of the assistant's turn in the transcript."""
    try:
        args: object = json.loads(arguments)
    except (ValueError, RecursionError):
        args = arguments  # not JSON: show it as it was sent
    return "tool_call: " + _dumps({"id": call_id, "name": name, "arguments": args})


def render_result(call_id: str, text: str) -> str:
    """A tool's result, as the text of a `tool` turn in the transcript."""
    return f"tool_result: {_dumps({'id': call_id})}\n{text}"


# ------------------------------------------------------------------------------ the reply

def native_calls(uses: list, tools: Toolset) -> tuple[ToolCall, ...]:
    """Calls the model made natively (`ToolUse` events), as OpenAI tool calls."""
    if not tools.parallel:
        uses = uses[:1]
    return tuple(ToolCall("call_" + uuid.uuid4().hex[:24], u.name, _dumps(u.arguments))
                 for u in uses)


def parse_reply(text: str, tools: Toolset) -> tuple[str | None, tuple[ToolCall, ...]]:
    """`(content, calls)` from the model's JSON answer; `ToolReplyError` if it does not fit.

    `arguments` is an object, or a string that decodes to one (a strict-schema CLI cannot write
    an object of any shape and sends it as JSON text). Nothing here checks a call's arguments
    against its tool's parameters, only that they are an object (`native.checked` does).
    """
    try:
        reply = json.loads(text)
    except (ValueError, RecursionError):
        raise ToolReplyError("it is not JSON") from None
    if not isinstance(reply, dict):
        raise ToolReplyError("it is not a JSON object")
    content, raw = reply.get("content"), reply.get("tool_calls") or []
    if content is not None and not isinstance(content, str):
        raise ToolReplyError('"content" is not a string or null')
    if not isinstance(raw, list):
        raise ToolReplyError('"tool_calls" is not a list')
    offered = {s.name for s in tools.specs}
    calls: list[ToolCall] = []
    for item in raw:
        name = item.get("name") if isinstance(item, dict) else None
        args = item.get("arguments") if isinstance(item, dict) else None
        # An `mcp__` name the request did not offer is still the client's call: a client that holds
        # tools back (a search loads them) answers it or loads the tool. Refused here, the turn died
        # on a 502 that a retry met again.
        if not isinstance(name, str) or (name not in offered and not name.startswith("mcp__")):
            raise ToolReplyError(f"it calls {name!r}, which is not a tool on offer")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, RecursionError):
                raise ToolReplyError(f'the arguments of "{name}" are a string that is not '
                                     f"JSON") from None
        if not isinstance(args, dict):
            raise ToolReplyError(f'the arguments of "{name}" are not a JSON object')
        calls.append(ToolCall("call_" + uuid.uuid4().hex[:24], name,
                              json.dumps(args, ensure_ascii=False)))
    if tools.required and not calls:
        raise ToolReplyError("it makes no tool call, but one was required")
    if len(calls) > 1 and not tools.parallel:
        raise ToolReplyError("it makes several tool calls, but parallel_tool_calls is false")
    if calls:
        return content or None, tuple(calls)
    if not (content or "").strip():
        raise ToolReplyError("it has neither content nor a tool call")
    return content, ()
