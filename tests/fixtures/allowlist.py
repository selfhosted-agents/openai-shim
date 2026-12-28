"""The only fields a committed fixture may contain.

A CLI transcript carries far more than the parsers read (paths, tool lists, ids, rate-limit
details, opaque `signature` blobs). A fixture keeps only what a parser needs, so this is an
allowlist and `test_fixtures.py` enforces it: a field not named below is not in the fixture. Adding a
capture means extending the list deliberately, which turns "does this look sensitive?" into
"does a parser read this?". Keep it in step with providers/claude.py and providers/codex.py.

Fixtures written by hand, not recorded, are named `*_synthetic_*` and start with a `# SYNTHETIC`
line; the loaders skip any line that is not a JSON object.
"""

from __future__ import annotations

#: Fields allowed on any record, whatever its type.
COMMON = {"type", "subtype", "parent_tool_use_id"}

#: `rate_limit_event`. Only the status is read; the rest of a record describes the
#: account, which no test needs.
RATE_LIMIT_INFO = {"status"}

#: `assistant` — the message envelope. Its ids, model and usage are not read.
MESSAGE = {"content"}

#: One content block. A real block also carries `signature`, which is opaque server state.
CONTENT_BLOCK = {"type", "name", "input", "text"}

#: `result` — the authoritative record. Usage is read from `modelUsage`, not `usage`.
RESULT = {
    "is_error",
    "total_cost_usd",
    "modelUsage",
    "result",
    "api_error_status",
    "structured_output",
}

#: `stream_event` — the CLI's partial messages, which the provider reads only for text deltas.
#: Everything else a real one carries (request ids, usage snapshots, the whole message on
#: `message_start`) is dropped.
STREAM_EVENT = {"type", "delta"}

#: The delta inside a `content_block_delta`. A `thinking_delta` or `signature_delta` is kept
#: out by this: only the type and the text survive.
STREAM_DELTA = {"type", "text"}

#: Per-model totals inside `result.modelUsage`.
MODEL_USAGE = {
    "inputTokens",
    "outputTokens",
    "cacheReadInputTokens",
    "cacheCreationInputTokens",
    "costUSD",
}


#: Codex `exec --json` records: `thread.started`, `turn.started`, `turn.completed`,
#: `turn.failed`, a top-level `error`, and `item.started`/`item.updated`/`item.completed`.
CODEX_TYPES = {
    "thread.started", "turn.started", "turn.completed", "turn.failed", "error",
    "item.started", "item.updated", "item.completed",
}

#: `thread.started` — scrubbed to a nil UUID in the fixtures.
CODEX_THREAD = {"thread_id"}

#: An `item`. `text` is the reply of an `agent_message` and the notes of a `reasoning` item;
#: a `command_execution` or any other item keeps only its id and type.
CODEX_ITEM = {"id", "type", "text"}

#: `turn.completed.usage`. Three counters are read; `reasoning_output_tokens` is a share of
#: `output_tokens` and `cache_write_input_tokens` is inside `input_tokens`, kept so the tests
#: can show that neither is added a second time.
CODEX_USAGE = {
    "input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens",
    "reasoning_output_tokens",
}

#: The failure text, in `turn.failed.error` and in a top-level `error` record.
CODEX_MESSAGE = {"message"}


def _filter(node: dict, allowed: set[str]) -> dict:
    return {k: v for k, v in node.items() if k in allowed}


def minimise(record: dict) -> dict:
    """One stream record, reduced to the fields the parser reads."""
    kind = record.get("type")
    if kind in CODEX_TYPES:
        return _minimise_codex(record)
    out = _filter(record, COMMON)

    if kind == "rate_limit_event":
        info = record.get("rate_limit_info")
        if isinstance(info, dict):
            out["rate_limit_info"] = _filter(info, RATE_LIMIT_INFO)

    elif kind in ("assistant", "user"):
        message = record.get("message")
        if isinstance(message, dict):
            msg = _filter(message, MESSAGE)
            if isinstance(msg.get("content"), list):
                msg["content"] = [
                    _filter(b, CONTENT_BLOCK) if isinstance(b, dict) else b
                    for b in msg["content"]
                ]
            out["message"] = msg

    elif kind == "stream_event":
        event = record.get("event")
        if isinstance(event, dict):
            ev = _filter(event, STREAM_EVENT)
            if isinstance(ev.get("delta"), dict):
                ev["delta"] = _filter(ev["delta"], STREAM_DELTA)
            out["event"] = ev

    elif kind == "result":
        out.update(_filter(record, RESULT))
        if isinstance(out.get("modelUsage"), dict):
            out["modelUsage"] = {
                model: _filter(totals, MODEL_USAGE)
                for model, totals in out["modelUsage"].items()
                if isinstance(totals, dict)
            }

    return out


def _minimise_codex(record: dict) -> dict:
    out = _filter(record, {"type"})
    if record["type"] == "thread.started":
        out.update(_filter(record, CODEX_THREAD))
    elif record["type"] == "error":
        out.update(_filter(record, CODEX_MESSAGE))
    elif record["type"] == "turn.failed" and isinstance(record.get("error"), dict):
        out["error"] = _filter(record["error"], CODEX_MESSAGE)
    elif record["type"] == "turn.completed" and isinstance(record.get("usage"), dict):
        out["usage"] = _filter(record["usage"], CODEX_USAGE)
    elif record["type"].startswith("item.") and isinstance(record.get("item"), dict):
        out["item"] = _filter(record["item"], CODEX_ITEM)
    return out


def _paths(node, prefix: str = "") -> set[str]:
    """Every key path in a nested structure, list indices collapsed to `[]`."""
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}{key}"
            found.add(path)
            found |= _paths(value, f"{path}.")
    elif isinstance(node, list):
        for item in node:
            found |= _paths(item, f"{prefix[:-1]}[].")
    return found


def offending_fields(record: dict) -> list[str]:
    """Field paths present in `record` that `minimise` would drop. Empty means clean."""
    return sorted(_paths(record) - _paths(minimise(record)))
