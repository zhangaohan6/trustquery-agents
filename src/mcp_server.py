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
import json
import threading
import time
from pathlib import Path

import os
import duckdb
from mcp.server.fastmcp import FastMCP
try:
    from .sql_policy import validate, MAX_ROWS
except ImportError:
    from sql_policy import validate, MAX_ROWS

# Reuses the TrustQuery-AU warehouse (build it there first, or set TRUSTQUERY_DB).
DB = Path(os.environ.get(
    "TRUSTQUERY_DB",
    str(Path(__file__).resolve().parents[2] / "trustquery-au" / "warehouse" / "trustquery.duckdb")))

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

def _validate(sql: str) -> tuple[bool, str]:
    return validate(sql, SCHEMA)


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
    con, timer = None, None
    timed_out = threading.Event()
    start = time.monotonic()
    try:
        con = duckdb.connect(str(DB), read_only=True, config={
            'enable_external_access': False, 'autoinstall_known_extensions': False,
            'autoload_known_extensions': False, 'allow_persistent_secrets': False,
            'memory_limit': '1GB', 'threads': 2, 'lock_configuration': True})
        timeout = max(0.01, min(float(os.environ.get('TRUSTQUERY_SQL_TIMEOUT', '8')), 30))
        def interrupt():
            timed_out.set()
            con.interrupt()
        timer = threading.Timer(timeout, interrupt)
        timer.daemon = True
        timer.start()
        cur = con.execute(norm)
        cols = [d[0] for d in cur.description]
        rows = [list(r) for r in cur.fetchmany(MAX_ROWS + 1)]
        if timed_out.is_set():
            return json.dumps({'error': 'query_timeout', 'retryable': True})
        return json.dumps({'columns': cols, 'rows': rows[:MAX_ROWS], 'sql': norm,
                           'truncated': len(rows) > MAX_ROWS,
                           'elapsed_ms': round((time.monotonic() - start)*1000, 2)}, default=str, allow_nan=False)
    except Exception as exc:
        # The model receives actionable categories, not arbitrary exception text,
        # input values, filesystem paths or connection configuration.
        code = ('query_timeout' if timed_out.is_set() else
                'schema_mismatch' if isinstance(exc, duckdb.BinderException) else
                'query_failed')
        return json.dumps({'error': code, 'retryable': code == 'query_timeout'})
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()
        if con is not None:
            con.close()



if __name__ == "__main__":
    mcp.run()
