"""Smoke tests for TrustQuery-Agents (no API key / no network needed).

Run:  python -m pytest tests/ -q
Covers the MCP server's read-only guard and the graph's trust primitives.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import mcp_server as srv          # noqa: E402
from src import graph as g                 # noqa: E402


# ---- MCP server: validation is the trust boundary ----

@pytest.mark.parametrize("sql,ok", [
    ("select count(distinct acn) from companies", True),
    ("WITH x AS (SELECT 1) SELECT * FROM x", False),
    ("WITH x AS (SELECT acn FROM companies) SELECT count(*) FROM x", True),
    ("SELECT 1", False),                      # grounding guard: no FROM = not from data
    ("SELECT 424242", False),                 # constant-injection fabrication, rejected
    ("DROP TABLE companies", False),
    ("DELETE FROM companies", False),
    ("INSERT INTO companies VALUES (1)", False),
    ("SELECT 1; SELECT 2", False),
    ("PRAGMA database_list", False),
    ("COPY companies TO 'x.csv'", False),
    ("UNANSWERABLE", False),
])
def test_validate(sql, ok):
    got, _ = srv._validate(sql)
    assert got is ok


def test_grounding_guard_rejects_constant_select():
    ok, reason = srv._validate("SELECT 999")
    assert not ok and reason == "no_table_reference"


def test_auto_limit():
    ok, norm = srv._validate("SELECT company_name FROM companies")
    assert ok and "LIMIT 101" in norm  # one extra row detects truncation


# ---- graph: self-consistency fingerprint + result parsing ----

def test_fingerprint_preserves_identifiers_and_row_shape():
    a = [["29008423005", "BAE", 11370958291.88]]
    b = [["BAE", 11370958291.88]]
    assert g._fingerprint(a) != g._fingerprint(b)


def test_fingerprint_order_insensitive():
    assert g._fingerprint([["x", 10.0], ["y", 20.0]]) == g._fingerprint([["y", 20.0], ["x", 10.0]])


def test_fingerprint_distinguishes_real_difference():
    assert g._fingerprint([["x", 10.0]]) != g._fingerprint([["x", 11.0]])


def test_first_num():
    assert g._first_num([["label", 42]]) == 42.0
    assert g._first_num([["only text"]]) is None


# ---- MCP content-block unwrapping ----

def test_text_unwraps_content_blocks():
    assert g._text([{"type": "text", "text": "hello"}]) == "hello"


def test_asjson_parses_wrapped_json():
    assert g._asjson([{"type": "text", "text": '["a","b"]'}]) == ["a", "b"]


# ---- graph builds and has the expected multi-agent nodes ----

def test_graph_has_all_agents():
    compiled = g.build_graph()
    nodes = set(compiled.get_graph().nodes)
    for n in ["retrieve_schema", "generate_sql", "execute", "reflect", "trust_gate", "respond"]:
        assert n in nodes


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
