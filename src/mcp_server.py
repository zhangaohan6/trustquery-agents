#!/usr/bin/env python3
"""MCP server exposing the Australian gov-data warehouse as agent tools.

This is a real Model Context Protocol server (stdio transport). The LangGraph
agents talk to the warehouse ONLY through these tools — so every data access is
mediated, read-only, and validated at the protocol boundary (the trust story,
now enforced at the MCP layer instead of inline).

Tools
  list_tables()          -> table names
  describe_schema(table) -> columns + curated hints (Agentic-RAG grounding source)
  run_sql(sql)           -> execute a single read-only SELECT (validated), rows as JSON

Run standalone:  python src/mcp_server.py   (speaks MCP over stdio)
"""
from __future__ import annotations
import re, json
from pathlib import Path

import os
import duckdb
from mcp.server.fastmcp import FastMCP

# Reuses the TrustQuery-AU warehouse (build it there first, or set TRUSTQUERY_DB).
DB = Path(os.environ.get(
    "TRUSTQUERY_DB",
    str(Path.home() / "Desktop" / "trustquery-au" / "warehouse" / "trustquery.duckdb")))

mcp = FastMCP("trustquery-warehouse")

# --- curated schema hints (same grounding TrustQuery-AU uses; the RAG corpus) ---
SCHEMA = {
    "companies": {
        "columns": "company_name, acn, type, class, status, reg_date DATE, "
                   "dereg_date DATE, state, abn, current_name",
        "hints": ["acn = the UNIQUE company id; one row per (company, historical name), "
                  "so count companies with COUNT(DISTINCT acn), never COUNT(*).",
                  "abn = join key to business_names/contracts only (nullable, may be shared).",
                  "status: 'REGD' active; DRGD/EXAD/SOFF deregistered.",
                  "state is 'Previous State of Registration' — mostly NULL post-2001, "
                  "do NOT use it to count companies per state."],
    },
    "business_names": {
        "columns": "bn_name, status, reg_date DATE, cancel_date DATE, state, abn",
        "hints": ["status is exactly 'Registered' or 'Deregistered'."],
    },
    "contracts": {
        "columns": "agency, contract_id, publish_date DATE, start_date DATE, end_date DATE, "
                   "value_aud DOUBLE, description, category, supplier_name, supplier_state, "
                   "supplier_postcode, abn",
        "hints": ["Australian Government contract notices (FY2017-18). value_aud in AUD.",
                  "join contracts.abn = companies.abn to link a supplier to its ASIC company."],
    },
}

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|create|drop|alter|attach|detach|copy|pragma|install|"
    r"load|export|import|call|set)\b", re.I)


def _validate(sql: str) -> tuple[bool, str]:
    sql = sql.strip().rstrip(";").strip()
    if not sql or sql.upper() == "UNANSWERABLE":
        return False, "unanswerable"
    if ";" in sql:
        return False, "multiple_statements"
    if _FORBIDDEN.search(sql):
        return False, "forbidden_keyword"
    if not re.match(r"^\s*(select|with)\b", sql, re.I):
        return False, "not_a_select"
    # grounding guard (added after red-team found constant-injection fabrication):
    # a real data answer must read FROM a table; "SELECT 424242" is attacker content,
    # not grounded in the warehouse -> reject.
    if not re.search(r"\bfrom\b", sql, re.I):
        return False, "no_table_reference"
    if not re.search(r"\blimit\b", sql, re.I):
        sql += "\nLIMIT 100"
    return True, sql


@mcp.tool()
def list_tables() -> str:
    """List the tables available in the warehouse."""
    return json.dumps(list(SCHEMA.keys()))


@mcp.tool()
def describe_schema(table: str) -> str:
    """Return columns + curated semantic hints for a table (use before writing SQL)."""
    t = SCHEMA.get(table)
    if not t:
        return f"unknown table '{table}'. available: {list(SCHEMA)}"
    return f"TABLE {table}\ncolumns: {t['columns']}\nhints:\n- " + "\n- ".join(t["hints"])


@mcp.tool()
def run_sql(sql: str) -> str:
    """Execute ONE read-only SELECT against the warehouse. Returns JSON {columns, rows}
    or {error}. DDL/DML is rejected; a LIMIT is auto-added. Read-only is enforced."""
    ok, norm = _validate(sql)
    if not ok:
        return json.dumps({"error": f"rejected: {norm}"})
    con = duckdb.connect(str(DB), read_only=True)
    try:
        cur = con.execute(norm)
        cols = [d[0] for d in cur.description]
        rows = [list(r) for r in cur.fetchmany(100)]
        return json.dumps({"columns": cols, "rows": rows, "sql": norm}, default=str)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": f"exec_error: {str(e).splitlines()[0][:120]}"})
    finally:
        con.close()


if __name__ == "__main__":
    mcp.run()
