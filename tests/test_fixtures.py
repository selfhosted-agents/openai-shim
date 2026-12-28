"""The recorded transcripts may contain only the fields the parsers read.

A CLI transcript carries far more, so the rule is an allowlist: a field nobody has justified in
`allowlist.py` is not in the fixture. If this fails after a new capture, decide whether a parser needs the field
and either justify it there or minimise the capture.
"""

from __future__ import annotations

import json
from pathlib import Path

from .fixtures.allowlist import offending_fields

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*.jsonl"))


def test_every_field_of_every_fixture_is_on_the_allowlist():
    assert FIXTURES, "a glob that matches nothing would pass vacuously"
    offenders = {
        path.name: sorted({f for line in path.read_text().splitlines()
                           if line.strip().startswith("{")
                           for f in offending_fields(json.loads(line))})
        for path in FIXTURES}
    assert {k: v for k, v in offenders.items() if v} == {}


def test_codex_records_are_held_to_the_same_rule():
    leaky = {"type": "item.completed", "item": {
        "id": "item_1", "type": "command_execution", "command": "ls /some/path"}}
    assert offending_fields(leaky) == ["item.command"]
    assert offending_fields({"type": "thread.started", "thread_id": "x", "cwd": "/p"}) == ["cwd"]
    assert offending_fields({"type": "turn.completed", "usage": {"input_tokens": 1,
                                                                 "cost": 2}}) == ["usage.cost"]


def test_fixtures_written_by_hand_say_so():
    synthetic = [p for p in FIXTURES if "_synthetic_" in p.name]
    assert synthetic, "a glob that matches nothing would pass vacuously"
    assert all(p.read_text().startswith("# SYNTHETIC") for p in synthetic)
