"""Tests for the derivation-chain trace + provenance (no API key / no network).

These lock in the two properties the visualisation promises:
  1. a rendered trace is structurally non-empty (real stages present), and
  2. every number in an ANSWER maps back to exactly one executed SQL
     ("数字可回溯到哪条查询"), while an ABSTAIN emits no un-sourced number.

We feed build_trace() synthetic *final states* shaped exactly like what the
LangGraph pipeline returns, so the tests are deterministic and offline. The
real end-to-end run is exercised by src/derivation.py against the warehouse.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import derivation as d  # noqa: E402


_ANSWER_STATE = {
    "question": "how many companies are currently registered (status REGD)?",
    "decision": "answer",
    "confidence": 1.0,
    "answer": "registered_companies = 3691909",
    "log": [
        "[retrieve_schema] grounded on tables: ['companies']",
        "[generate_sql] drafted 3 candidates",
        "[execute] 3/3 candidates valid",
        "[trust_gate] consistent (3/3) -> answer",
        "[respond] grounded answer (conf=1.0)",
    ],
    "candidates": [
        {"sql": "SELECT COUNT(DISTINCT acn) AS registered_companies FROM companies WHERE status='REGD'",
         "valid": True, "value": 3691909.0, "cols": ["registered_companies"],
         "rows": [[3691909]], "fp": "N:abc"},
        {"sql": "SELECT COUNT(DISTINCT acn) FROM companies WHERE status='REGD'",
         "valid": True, "value": 3691909.0, "cols": ["c"], "rows": [[3691909]], "fp": "N:abc"},
        {"sql": "SELECT COUNT(DISTINCT acn) FROM companies WHERE status='REGD'",
         "valid": True, "value": 3691909.0, "cols": ["c"], "rows": [[3691909]], "fp": "N:abc"},
    ],
}

_ABSTAIN_STATE = {
    "question": "what is the average number of employees per registered company?",
    "decision": "abstain",
    "confidence": None,
    "answer": "I can't answer this reliably from the warehouse — abstaining rather than guessing.",
    "log": [
        "[retrieve_schema] grounded on tables: ['companies']",
        "[generate_sql] drafted 3 candidates",
        "[execute] 0/3 candidates valid",
        "[reflect] retry 1/2: no such column",
        "[respond] abstained",
    ],
    "candidates": [
        {"sql": "SELECT AVG(employees) FROM companies", "valid": False, "value": None,
         "note": "exec_error: no such column employees"},
    ],
}


def test_trace_structure_non_empty():
    t = d.build_trace(_ANSWER_STATE)
    assert t["question"]
    assert t["tables"] == ["companies"]          # plan parsed from real log line
    assert len(t["candidates"]) == 3
    assert t["decision"] == "answer"
    assert t["n_valid"] == 3
    assert t["log"]                               # execution narration carried through


def test_every_answer_number_maps_to_a_sql():
    t = d.build_trace(_ANSWER_STATE)
    assert t["provenance"], "answer must expose provenance"
    for p in t["provenance"]:
        assert p["sql_idx"] is not None, f"number {p['number']} has no source SQL"
        assert t["candidates"][p["sql_idx"]]["sql"]   # source SQL is a real string
    # the headline number is traceable to the winning candidate
    nums = {p["number"] for p in t["provenance"]}
    assert 3691909.0 in nums


def test_winner_is_marked_and_unique():
    t = d.build_trace(_ANSWER_STATE)
    winners = [c for c in t["candidates"] if c["is_winner"]]
    assert len(winners) == 1
    assert t["winner_idx"] == 0


def test_abstain_emits_no_unsourced_number():
    t = d.build_trace(_ABSTAIN_STATE)
    assert t["decision"] == "abstain"
    assert t["winner_idx"] is None
    assert t["provenance"] == []          # nothing claimed, nothing to source
    assert t["reflections"] >= 1          # reflection loop recorded


def test_id_like_numbers_not_treated_as_answer():
    # ABN/ACN-length digit runs must not be mistaken for a metric.
    assert d._nums_in("abn 29008423005 total = 42") == [42.0]


def test_fmt_no_scientific_notation():
    assert d._fmt(3691909.0) == "3,691,909"
    assert d._fmt(1234.5) == "1,234.50"


def test_render_smoke(tmp_path):
    t = d.build_trace(_ANSWER_STATE)
    png, html = tmp_path / "x.png", tmp_path / "x.html"
    d.render_png(t, png)
    d.render_html(t, html)
    assert png.stat().st_size > 5000        # a real image, not an empty file
    body = html.read_text(encoding="utf-8")
    assert "flowchart TD" in body and "3,691,909" in body


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
