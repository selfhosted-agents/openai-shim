"""Tool calls checked against their tool's parameters before they go out, whichever path made them."""

from __future__ import annotations

import json

import pytest

from openai_shim.native import CallError, checked, definitions, missing, repair
from openai_shim.providers.base import ToolUse
from openai_shim.tools import parse_tools
from openai_shim.wire import ApiError, parse_tool_reply

SEARCH = {"type": "function", "function": {"name": "memory_search", "parameters": {
    "type": "object",
    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"},
                   "score": {"type": "number"}, "history": {"type": "boolean"},
                   "filter": {"type": "object", "properties": {"days": {"type": ["integer", "null"]}}},
                   "tags": {"type": "array", "items": {"type": "integer"}},
                   "code": {"type": "string"}},
    "required": ["query"]}}}
BARE = {"type": "function", "function": {"name": "ping"}}
TOOLS = parse_tools({"tools": [SEARCH, BARE]})
SCHEMA = SEARCH["function"]["parameters"]


@pytest.mark.parametrize("sent, fixed", [
    ({"query": "x", "limit": "5"}, {"query": "x", "limit": 5}),
    ({"query": "x", "score": "0.5"}, {"query": "x", "score": 0.5}),
    ({"query": "x", "score": "2"}, {"query": "x", "score": 2}),
    ({"query": "x", "history": "true"}, {"query": "x", "history": True}),
    ({"query": "x", "filter": '{"days": "7"}'}, {"query": "x", "filter": {"days": 7}}),
    ({"query": "x", "tags": "[1, 2]"}, {"query": "x", "tags": [1, 2]}),
    ({"query": "x", "tags": ["1", 2]}, {"query": "x", "tags": [1, 2]}),
])
def test_a_number_boolean_object_or_array_written_as_a_string_is_turned_back(sent, fixed):
    assert repair(sent, SCHEMA) == fixed


@pytest.mark.parametrize("sent", [
    {"query": "5"},                       # a string field keeps its digits
    {"query": "x", "limit": "5.5"},       # not an integer
    {"query": "x", "limit": "five"},
    {"query": "x", "history": "yes"},
    {"query": "x", "code": "007"},
    {"query": "x", "extra": "1"},         # a key the schema does not describe is kept as it is
    {"query": "x", "filter": "{not json"},
])
def test_anything_else_is_left_as_the_model_wrote_it(sent):
    assert repair(sent, SCHEMA) == sent


def test_missing_names_the_required_arguments_left_out():
    assert missing({}, SCHEMA) == ["query"] and missing({"query": ""}, SCHEMA) == []
    assert missing({}, {"type": "object"}) == []


def test_checked_repairs_a_call_and_refuses_one_without_its_required_arguments():
    assert json.loads(checked("memory_search", '{"query": "x", "limit": "3"}', TOOLS)) == {
        "query": "x", "limit": 3}
    untouched = '{"query": "x"}'
    assert checked("memory_search", untouched, TOOLS) is untouched
    with pytest.raises(CallError, match='leaves out its required argument "query"'):
        checked("memory_search", '{"arguments": "{\\"query\\": \\"x\\"}"}', TOOLS)
    assert checked("ping", "{}", TOOLS) == "{}"


def test_a_reply_whose_call_leaves_out_a_required_argument_is_a_502():
    reply = json.dumps({"content": None, "tool_calls": [{"name": "memory_search", "arguments": {}}]})
    with pytest.raises(ApiError) as exc:
        parse_tool_reply(reply, TOOLS)
    assert exc.value.status == 502 and exc.value.code == "upstream_invalid_tool_call"
    assert '"query"' in exc.value.message


def test_a_reply_and_a_native_call_both_come_out_repaired():
    reply = json.dumps({"content": "Looking.", "tool_calls": [
        {"name": "memory_search", "arguments": {"query": "car", "limit": "2"}}]})
    content, [call] = parse_tool_reply(reply, TOOLS)
    assert content == "Looking." and json.loads(call.arguments) == {"query": "car", "limit": 2}
    _, [native] = parse_tool_reply("", TOOLS, [ToolUse("memory_search", {"query": "car", "limit": "2"})])
    assert json.loads(native.arguments) == {"query": "car", "limit": 2}


def test_definitions_are_mcp_tools_with_an_object_input_schema():
    no_type = parse_tools({"tools": [{"type": "function", "function": {
        "name": "f", "parameters": {"properties": {"a": {"type": "string"}}}}}]})
    assert definitions(no_type) == [{"name": "f", "inputSchema": {
        "type": "object", "properties": {"a": {"type": "string"}}}}]
    assert definitions(TOOLS)[1] == {"name": "ping", "inputSchema": {"type": "object", "properties": {}}}
