"""Tool-call passthrough on its own: the prompt block, the reply schema and the reply parser.

The reply schema is held to OpenAI's strict structured outputs, so arguments travel as JSON text.
"""

from __future__ import annotations

import json

import pytest

from openai_shim.native import definitions
from openai_shim.tools import ToolReplyError, parse_reply, parse_tools

from .kit import strict_violations

CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def tool(name, parameters=CITY, description=None):
    fn = {"name": name, "parameters": parameters}
    if description:
        fn["description"] = description
    return {"type": "function", "function": fn}


def offered(*tools, **fields):
    return parse_tools({"tools": list(tools) or [tool("get_weather"), tool("get_time")], **fields})


def items(toolset) -> dict:
    return toolset.schema["properties"]["tool_calls"]


# ---------------------------------------------------------------------------- the schema

def test_auto_is_a_list_of_calls_with_no_minimum():
    schema = offered().schema
    assert schema["required"] == ["content", "tool_calls"] and not schema["additionalProperties"]
    assert schema["properties"]["content"] == {"type": ["string", "null"]}
    assert "minItems" not in items(offered()) and "maxItems" not in items(offered())


def test_a_tool_without_parameters_takes_an_object():
    last = offered(tool("ping", None)).instructions.splitlines()[-1]
    assert json.loads(last) == {"name": "ping", "parameters": {"type": "object", "properties": {}}}


def test_required_needs_at_least_one_call():
    toolset = offered(tool_choice="required")
    assert items(toolset)["minItems"] == 1 and "maxItems" not in items(toolset)
    assert "You must call at least one tool" in toolset.instructions


def test_a_forced_function_is_the_only_one_offered_and_must_be_called():
    toolset = offered(tool_choice={"type": "function", "function": {"name": "get_time"}})
    assert items(toolset)["minItems"] == 1
    assert items(toolset)["items"]["properties"]["name"] == {"type": "string", "enum": ["get_time"]}
    assert 'You must call the tool "get_time"' in toolset.instructions
    assert "get_weather" not in toolset.instructions and "get_weather" not in json.dumps(
        toolset.schema)


def test_parallel_false_allows_at_most_one_call():
    toolset = offered(parallel_tool_calls=False)
    assert items(toolset)["maxItems"] == 1
    assert "Call at most one tool" in toolset.instructions
    assert "maxItems" not in items(offered(parallel_tool_calls=True))


# --------------------------------------------------------------------------- the prompt

def test_the_instructions_list_every_tool_with_its_description_and_schema():
    text = offered(tool("get_weather", description="Weather for a city."), tool("get_time")
                   ).instructions
    assert '"tool_calls"' in text and "ONE JSON object" in text
    lines = text.splitlines()
    assert json.loads(lines[-2]) == {"name": "get_weather", "description": "Weather for a city.",
                                     "parameters": CITY}
    assert json.loads(lines[-1]) == {"name": "get_time", "parameters": CITY}
    assert "must call" not in text and "at most one" not in text


def test_the_instructions_are_the_same_bytes_every_time():
    assert offered().instructions == offered().instructions
    assert offered().schema == offered().schema


# ---------------------------------------------------------------------------- the reply

def reply(toolset, answer) -> tuple:
    return parse_reply(answer if isinstance(answer, str) else json.dumps(answer), toolset)


def test_a_call_becomes_an_id_a_name_and_arguments_as_json_text():
    content, calls = reply(offered(), {"content": None, "tool_calls": [
        {"name": "get_weather", "arguments": {"city": "Zürich"}}]})
    assert content is None and len(calls) == 1
    assert calls[0].id.startswith("call_") and len(calls[0].id) == 29
    assert calls[0].name == "get_weather" and json.loads(calls[0].arguments) == {"city": "Zürich"}
    assert "Zürich" in calls[0].arguments, "not escaped to \\u00fc"


def test_two_calls_get_two_ids_and_a_note_is_kept():
    content, calls = reply(offered(), {"content": "On it.", "tool_calls": [
        {"name": "get_weather", "arguments": {"city": "A"}},
        {"name": "get_time", "arguments": {"city": "A"}}]})
    assert content == "On it." and [c.name for c in calls] == ["get_weather", "get_time"]
    assert len({c.id for c in calls}) == 2


def test_no_call_is_a_plain_answer():
    assert reply(offered(), {"content": "Sunny.", "tool_calls": []}) == ("Sunny.", ())
    assert reply(offered(), {"content": "Sunny."}) == ("Sunny.", ())
    assert reply(offered(), {"content": "Sunny.", "tool_calls": None}) == ("Sunny.", ())


def test_an_mcp_tool_the_request_did_not_offer_is_still_the_clients_call():
    """A client that holds tools back loads the tool and answers; refused, the turn ended in a 502."""
    content, calls = reply(offered(), {"content": None, "tool_calls": [
        {"name": "mcp__filesystem__list_directory_with_sizes", "arguments": {"path": "/x"}}]})
    assert content is None and [c.name for c in calls] == ["mcp__filesystem__list_directory_with_sizes"]


@pytest.mark.parametrize("answer, why", [
    ("Sure, I will check.", "not JSON"),
    ('["get_weather"]', "not a JSON object"),
    ({"content": 5, "tool_calls": []}, '"content" is not a string'),
    ({"content": None, "tool_calls": "get_weather"}, '"tool_calls" is not a list'),
    ({"content": None, "tool_calls": ["get_weather"]}, "None, which is not a tool"),
    ({"content": None, "tool_calls": [{"name": "rm_rf", "arguments": {}}]}, "'rm_rf'"),
    ({"content": None, "tool_calls": [{"name": ["get_weather"], "arguments": {}}]},
     "not a tool on offer"),
    ({"content": None, "tool_calls": [{"name": "get_weather"}]}, "not a JSON object"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": '["A"]'}]},
     "not a JSON object"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": '"A"'}]},
     "not a JSON object"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": "null"}]},
     "not a JSON object"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": "{city: A}"}]},
     "a string that is not JSON"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": ""}]},
     "a string that is not JSON"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": "[" * 100_000}]},
     "a string that is not JSON"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": 5}]},
     "not a JSON object"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": ["A"]}]},
     "not a JSON object"),
    ({"content": None, "tool_calls": [{"name": "get_weather", "arguments": None}]},
     "not a JSON object"),
    ({"content": None, "tool_calls": []}, "neither content nor a tool call"),
    ({"content": "  ", "tool_calls": []}, "neither content nor a tool call"),
    ({}, "neither content nor a tool call"),
])
def test_a_reply_that_does_not_fit_is_refused_with_the_reason(answer, why):
    with pytest.raises(ToolReplyError) as exc:
        reply(offered(), answer)
    assert why in str(exc.value)


def test_required_and_forced_and_not_parallel_are_checked_on_the_reply_too():
    none = {"content": "I will not.", "tool_calls": []}
    with pytest.raises(ToolReplyError, match="one was required"):
        reply(offered(tool_choice="required"), none)
    forced = offered(tool_choice={"type": "function", "function": {"name": "get_time"}})
    with pytest.raises(ToolReplyError, match="'get_weather'"):
        reply(forced, {"content": None, "tool_calls": [
            {"name": "get_weather", "arguments": {"city": "A"}}]})
    two = {"content": None, "tool_calls": [{"name": "get_weather", "arguments": {}},
                                           {"name": "get_time", "arguments": {}}]}
    with pytest.raises(ToolReplyError, match="parallel_tool_calls is false"):
        reply(offered(parallel_tool_calls=False), two)
    assert len(reply(offered(), two)[1]) == 2


def test_vendor_keywords_are_dropped_from_the_tool_definitions():
    # A strict validator rejects the whole schema over one unknown keyword (MCP's `x-mcp-header`).
    params = {"type": "object", "nullable": True, "x-mcp-header": "X-Owner",
              "properties": {"x-owner": {"type": "string", "x-mcp-header": "X-Owner",
                                         "enum": [{"x-keep": 1}]}},
              "required": ["x-owner"]}
    schema = json.dumps(definitions(parse_tools({"tools": [tool("get_me", params)]})))
    assert "x-mcp-header" not in schema and "nullable" not in schema
    assert '"x-owner"' in schema           # a property NAME is not a keyword
    assert '{"x-keep": 1}' in schema       # enum values are data, kept as sent


def test_native_calls_become_openai_tool_calls():
    from openai_shim.providers.base import ToolUse
    from openai_shim.tools import native_calls
    uses = [ToolUse("get_weather", {"city": "Paris"}), ToolUse("get_time", {})]
    calls = native_calls(uses, offered())
    assert [(c.name, json.loads(c.arguments)) for c in calls] == [
        ("get_weather", {"city": "Paris"}), ("get_time", {})]
    assert all(c.id.startswith("call_") for c in calls)
    assert len(native_calls(uses, offered(parallel_tool_calls=False))) == 1


# ------------------------------------------------------------- the strict shape: arguments as text

def test_the_schema_is_the_documented_strict_shape_exactly():
    assert offered().schema == {
        "type": "object",
        "properties": {
            "content": {"type": ["string", "null"]},
            "tool_calls": {"type": "array", "items": {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": ["get_weather", "get_time"]},
                               "arguments": {"type": "string"}},
                "required": ["name", "arguments"], "additionalProperties": False}}},
        "required": ["content", "tool_calls"], "additionalProperties": False}


@pytest.mark.parametrize("fields", [
    {}, {"tool_choice": "required"}, {"parallel_tool_calls": False},
    {"tool_choice": {"type": "function", "function": {"name": "get_time"}},
     "parallel_tool_calls": False},
])
def test_the_schema_passes_the_strict_checker(fields):
    assert strict_violations(offered(**fields).schema) == []


def test_the_strict_checker_catches_each_way_a_schema_fails_strict_mode():
    ok = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"],
          "additionalProperties": False}
    assert strict_violations(ok) == []
    cases = {
        "free-form": {**ok, "properties": {"a": {"type": "object"}}},
        "must be false": {k: v for k, v in ok.items() if k != "additionalProperties"},
        "every property": {**ok, "required": []},
        "outside the strict subset": {**ok, "properties": {"a": {"type": "string", "default": "x"}}},
        "root must be": {"anyOf": [ok]},
        "no type": {**ok, "properties": {"a": {}}},
        "must be an object": {**ok, "properties": {"a": {"type": "array"}}},
    }
    for why, schema in cases.items():
        assert any(why in v for v in strict_violations(schema)), (why, strict_violations(schema))
    deep = ok
    for _ in range(11):
        deep = {"type": "object", "properties": {"x": deep}, "required": ["x"],
                "additionalProperties": False}
    assert any("deeper" in v for v in strict_violations(deep))
    wide = {"type": "object", "properties": {"x": {"type": "string", "enum": list("ab") * 501}},
            "required": ["x"], "additionalProperties": False}
    assert any("1000 enum" in v for v in strict_violations(wide))


def test_the_schema_ignores_the_parameters_so_nothing_in_them_can_break_strict_mode():
    free = {"type": "object", "properties": {
        "opts": {"type": "object"}, "n": {"type": "integer", "default": 3, "maximum": 9},
        "x": {"$ref": "#/$defs/X"}}, "$defs": {"X": {"type": "string"}}}
    toolset = offered(tool("free", free), tool("big", {"type": "object", "properties": {
        f"p{i}": {"type": "string", "description": "x" * 100}
        for i in range(600)}}))
    assert strict_violations(toolset.schema) == []
    assert toolset.schema == offered(tool("free"), tool("big")).schema
    assert "opts" not in json.dumps(toolset.schema) and "$ref" not in json.dumps(toolset.schema)
    assert json.dumps(free, separators=(",", ":")) in toolset.instructions, (
        "the prompt carries every real parameter schema")


def test_the_schema_keeps_min_and_max_items():
    assert items(offered(tool_choice="required"))["minItems"] == 1
    assert "maxItems" not in items(offered(tool_choice="required"))
    one = items(offered(parallel_tool_calls=False))
    assert one["maxItems"] == 1 and "minItems" not in one
    forced = offered(tool_choice={"type": "function", "function": {"name": "get_time"}})
    assert (items(forced)["minItems"], items(forced)["items"]["properties"]["name"]) == (
        1, {"type": "string", "enum": ["get_time"]})


def test_the_prompt_tells_the_model_to_write_the_arguments_as_json_text():
    text = offered(tool("get_weather", description="Weather for a city."), tool("get_time")
                    ).instructions
    assert '"tool_calls": [{"name": string, "arguments": string}]' in text
    assert '"arguments": object' not in text
    assert 'is written "{\\"city\\":\\"Paris\\"}"' in text and '"{}"' in text
    lines = text.splitlines()
    assert json.loads(lines[-2]) == {"name": "get_weather", "description": "Weather for a city.",
                                     "parameters": CITY}
    assert "ONE JSON object" in text and "must call" not in text and "at most one" not in text


def test_a_128_tool_offer_fits_strict_mode_limits():
    many = [tool(f"f{i}") for i in range(128)]
    assert strict_violations(offered(*many).schema) == []


# ------------------------------------------------------ the reply with arguments as JSON text

def test_arguments_as_json_text_become_the_same_call_as_an_object():
    as_text = reply(offered(), {"content": None, "tool_calls": [
        {"name": "get_weather", "arguments": '{"city": "Zürich", "days": [1, 2]}'}]})
    as_object = reply(offered(), {"content": None, "tool_calls": [
        {"name": "get_weather", "arguments": {"city": "Zürich", "days": [1, 2]}}]})
    [text_call], [object_call] = as_text[1], as_object[1]
    assert text_call.arguments == object_call.arguments == '{"city": "Zürich", "days": [1, 2]}'
    assert as_text[0] is None


def test_text_arguments_may_be_an_empty_object_and_a_mix_of_shapes_is_fine():
    content, calls = reply(offered(), {"content": "On it.", "tool_calls": [
        {"name": "get_time", "arguments": "{}"},
        {"name": "get_weather", "arguments": {"city": "A"}},
        {"name": "get_weather", "arguments": ' {"city":\n"B"} '}]})
    assert content == "On it."
    assert [json.loads(c.arguments) for c in calls] == [{}, {"city": "A"}, {"city": "B"}]
    assert len({c.id for c in calls}) == 3


def test_the_checks_on_the_reply_apply_to_text_arguments_too():
    two = {"content": None, "tool_calls": [{"name": "get_weather", "arguments": "{}"},
                                           {"name": "get_time", "arguments": "{}"}]}
    with pytest.raises(ToolReplyError, match="parallel_tool_calls is false"):
        reply(offered(parallel_tool_calls=False), two)
    with pytest.raises(ToolReplyError, match="'rm_rf'"):
        reply(offered(), {"content": None, "tool_calls": [{"name": "rm_rf", "arguments": "{}"}]})
    with pytest.raises(ToolReplyError, match="one was required"):
        reply(offered(tool_choice="required"), {"content": "no", "tool_calls": []})
