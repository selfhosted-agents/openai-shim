"""Client tools handed to a CLI as real tool definitions, and the checks a call gets before it goes out.

A provider whose `tool_schema` is "native" gets a `ToolRequest`: the system text and prompt as
usual, no reply schema, and the `Toolset` itself, which it gives to its CLI as tools (the claude
provider does so through `mcp_bridge.py`). The model then calls a tool the way it was trained to,
instead of writing a JSON reply that describes the call.

Whatever the path, every call is repaired and checked against its tool's parameters before the
client sees it (`checked`): a number or boolean written as a string is turned back into one, and
a call that leaves out a required argument is refused rather than passed on.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from .providers.base import Request
from .tools import Toolset, clean_schema

NATIVE = "native"  # the `Provider.tool_schema` of a CLI that takes the client's tools as tools

# Said whenever tools are on offer, worded the same every time so it stays in the cached prefix.
# The history renders earlier calls as text lines (`tools.render_call`), which a model may copy
# instead of calling the tool.
HISTORY_NOTE = ('In the conversation, your earlier tool calls are "tool_call:" lines and their '
                'results are tool messages. To call a tool, call it; never write those lines '
                'yourself.')


@dataclass(frozen=True)
class ToolRequest(Request):
    """A `Request` that carries the client's tools for a native provider to offer as tools."""

    tools: Toolset | None = None


def system_note(tools: Toolset) -> str:
    """What the system text says about tools that the tool definitions cannot."""
    lines = [HISTORY_NOTE]
    if tools.forced:
        lines.append(f"You must call the tool {json.dumps(tools.forced)} in this reply.")
    elif tools.required:
        lines.append("You must call at least one tool in this reply.")
    if not tools.parallel:
        lines.append("Call at most one tool in this reply.")
    return "\n".join(lines)


def definitions(tools: Toolset) -> list[dict]:
    """The tools as MCP `tools/list` entries: name, description and an object input schema."""
    out = []
    for spec in tools.specs:
        schema = clean_schema(spec.parameters)
        if not isinstance(schema, dict):
            schema = {}
        schema = {"type": "object", **schema} if "type" not in schema else schema
        entry: dict = {"name": spec.name}
        if spec.description:
            entry["description"] = spec.description
        entry["inputSchema"] = schema
        out.append(entry)
    return out


# ------------------------------------------------------------------- repairing a call's arguments

_NUMBER = re.compile(r"-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?")


def _types(schema: dict) -> list[str]:
    kind = schema.get("type")
    if isinstance(kind, str):
        return [kind]
    return [k for k in kind if isinstance(k, str)] if isinstance(kind, list) else []


def _slip(value: str, kinds: list[str]) -> object:
    """A string the model wrote for a number, boolean, object or array, as that; else unchanged."""
    if "string" in kinds:
        return value
    text = value.strip()
    if ("integer" in kinds or "number" in kinds) and _NUMBER.fullmatch(text):
        number = float(text)
        if math.isfinite(number):
            if "integer" in kinds and number.is_integer() and not re.search(r"[.eE]", text):
                return int(text)
            if "number" in kinds:
                return int(text) if re.fullmatch(r"-?\d+", text) else number
    if "boolean" in kinds and text in ("true", "false"):
        return text == "true"
    if ("object" in kinds or "array" in kinds) and text[:1] in ("{", "["):
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            return value
        if isinstance(parsed, dict) and "object" in kinds:
            return parsed
        if isinstance(parsed, list) and "array" in kinds:
            return parsed
    return value


def repair(value: object, schema: object) -> object:
    """`value` with type slips fixed where `schema` says what a field holds. Keys the schema does not
    describe are kept as they are."""
    if not isinstance(schema, dict):
        return value
    kinds = _types(schema)
    if isinstance(value, str) and kinds:
        value = _slip(value, kinds)
    if isinstance(value, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            return {k: repair(v, props.get(k)) for k, v in value.items()}
        return value
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return [repair(v, schema["items"]) for v in value]
    return value


def missing(arguments: dict, schema: object) -> list[str]:
    """The top-level arguments `schema` requires that `arguments` leaves out."""
    if not isinstance(schema, dict) or not isinstance(schema.get("required"), list):
        return []
    return [name for name in schema["required"] if isinstance(name, str) and name not in arguments]


class CallError(ValueError):
    """A call that cannot go out as it is. The message says why."""


def checked(name: str, arguments: str, tools: Toolset) -> str:
    """A call's arguments (JSON text) repaired against its tool's parameters, or `CallError`."""
    spec = next((s for s in tools.specs if s.name == name), None)
    if spec is None:
        return arguments
    try:
        args = json.loads(arguments)
    except (ValueError, RecursionError):
        return arguments  # the reply parser has already said what it accepts
    if not isinstance(args, dict):
        return arguments
    fixed = repair(args, spec.parameters)
    assert isinstance(fixed, dict)
    if absent := missing(fixed, spec.parameters):
        raise CallError(f'the call to "{name}" leaves out its required argument'
                        f'{"s" if len(absent) > 1 else ""} {", ".join(map(json.dumps, absent))}')
    return arguments if fixed == args else json.dumps(fixed, ensure_ascii=False)
