"""The MCP server that hands a request's client tools to the claude CLI as real tool definitions.

The CLI starts it from the `--mcp-config` file the claude provider writes for one run, and talks
to it over stdio: newline-delimited JSON-RPC 2.0. It does two things. It answers `tools/list`
with the client's tools, so the model sees them as tools (named `mcp__<server>__<name>`) rather
than as text. And it never runs one: the tools belong to the client, which runs them and sends
the results back in its next request.

The provider ends the run as soon as the model's message that calls a tool is over, which is
before the CLI would send `tools/call`. If a `tools/call` arrives anyway, it is answered with an
error result at once, so a run the provider failed to end still stops on its own (`--max-turns 1`
leaves no turn to answer it in) instead of waiting for the server's timeout.

Run as a file (`python -I mcp_bridge.py TOOLS_FILE`), not as part of the package: it imports
nothing but the standard library, so it starts fast in any working directory. TOOLS_FILE is a
JSON list of `{"name", "description", "inputSchema"}` objects.
"""

from __future__ import annotations

import json
import sys

PROTOCOL = "2025-06-18"  # the newest MCP revision this speaks; the client's own is echoed back
NOT_RUN = ("This tool is not run here: the caller runs it and sends the result in its next "
           "message.")


def reply(message: dict, tools: list[dict]) -> dict | None:
    """The response to one JSON-RPC message, or None when it gets none."""
    method, ident = message.get("method"), message.get("id")
    if ident is None:  # a notification: nothing is said back
        return None
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    if method == "initialize":
        result: dict = {
            "protocolVersion": params.get("protocolVersion") or PROTOCOL,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "openai-shim", "version": "1"},
        }
    elif method == "tools/list":
        result = {"tools": tools}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": NOT_RUN}], "isError": True}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": ident,
                "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        tools = json.load(handle)
    if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
        raise ValueError("the tools file must hold a JSON list of objects")
    return tools


def serve(tools: list[dict], stdin, stdout) -> None:
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        answer = reply(message, tools)
        if answer is not None:
            stdout.write(json.dumps(answer, ensure_ascii=False, separators=(",", ":")) + "\n")
            stdout.flush()


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        sys.stderr.write("usage: mcp_bridge.py TOOLS_FILE\n")
        return 2
    try:
        tools = load(argv[0])
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"openai-shim tool bridge: cannot read the tools file: {exc}\n")
        return 2
    serve(tools, sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
