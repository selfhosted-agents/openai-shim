"""The tool bridge: the MCP server that lists a request's client tools to the claude CLI and runs none of them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from openai_shim import mcp_bridge
from openai_shim.mcp_bridge import NOT_RUN, reply
from openai_shim.providers.claude import BRIDGE

TOOLS = [{"name": "get_weather", "description": "Weather.", "inputSchema": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def test_initialize_echoes_the_clients_protocol_and_offers_tools():
    answer = reply({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"}}, TOOLS)
    assert answer["id"] == 1 and answer["result"]["protocolVersion"] == "2024-11-05"
    assert "tools" in answer["result"]["capabilities"]
    bare = reply({"jsonrpc": "2.0", "id": 2, "method": "initialize"}, TOOLS)
    assert bare["result"]["protocolVersion"] == mcp_bridge.PROTOCOL


def test_tools_list_is_the_clients_tools_as_given():
    assert reply({"jsonrpc": "2.0", "id": "a", "method": "tools/list"}, TOOLS) == {
        "jsonrpc": "2.0", "id": "a", "result": {"tools": TOOLS}}


def test_a_tool_call_is_never_run_and_says_so_as_an_error_result():
    answer = reply({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "get_weather", "arguments": {"city": "Rome"}}}, TOOLS)
    assert answer["result"] == {"content": [{"type": "text", "text": NOT_RUN}], "isError": True}


def test_notifications_get_nothing_and_unknown_methods_get_an_error():
    assert reply({"jsonrpc": "2.0", "method": "notifications/initialized"}, TOOLS) is None
    assert reply({"jsonrpc": "2.0", "id": 4, "method": "ping"}, TOOLS)["result"] == {}
    assert reply({"jsonrpc": "2.0", "id": 5, "method": "resources/list"}, TOOLS)["error"]["code"] == -32601


def _run(tmp_path, lines: list[str], tools=TOOLS) -> subprocess.CompletedProcess:
    path = tmp_path / "tools.json"
    path.write_text(json.dumps(tools))
    # As the CLI starts it: isolated mode, by file, from a folder that is not the package's.
    return subprocess.run([sys.executable, "-I", BRIDGE, str(path)], input="\n".join(lines) + "\n",
                          capture_output=True, text=True, timeout=30, cwd=tmp_path)


def test_the_bridge_speaks_json_rpc_over_stdio_and_exits_when_its_input_ends(tmp_path):
    sent = [
        {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_weather"}},
    ]
    done = _run(tmp_path, ["", "not json", "[1]", *map(json.dumps, sent)])
    assert done.returncode == 0, done.stderr
    answers = [json.loads(line) for line in done.stdout.splitlines()]
    assert [a["id"] for a in answers] == [0, 1, 2], "one answer per request, none for the rest"
    assert answers[1]["result"]["tools"] == TOOLS and answers[2]["result"]["isError"] is True


@pytest.mark.parametrize("tools", [{"name": "x"}, ["x"]])
def test_a_tools_file_that_is_not_a_list_of_tools_stops_it_at_once(tmp_path, tools):
    done = _run(tmp_path, [], tools)
    assert done.returncode == 2 and "tools file" in done.stderr


def test_the_bridge_imports_nothing_from_the_package():
    source = Path(BRIDGE).read_text(encoding="utf-8")
    assert "openai_shim" not in source and "from ." not in source
