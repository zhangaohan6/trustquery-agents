# TrustQuery-Agents

**A trustworthy NL→SQL data agent built on the production agent stack — LangGraph
multi-agent orchestration over MCP tools, with Agentic-RAG grounding, a Reflection
self-correction loop, checkpoint memory, and a self-consistency + abstention trust
gate so it never confidently makes a number up.**

> Sibling to [TrustQuery-AU](https://github.com/zhangaohan6/trustquery-au): same
> guarantee (every number comes from executed SQL; abstain when unsure), **re-architected
> from a single custom pipeline into a LangGraph multi-agent system** to show the same
> safety idea in the mainstream stack.

## The stack (all real, all exercised)

| Piece | What it does here |
|---|---|
| **MCP** (`src/mcp_server.py`) | The warehouse is exposed as a real Model Context Protocol server (stdio). Agents touch data **only** through `list_tables` / `describe_schema` / `run_sql` — read-only + validated at the protocol boundary. |
| **LangGraph** (`src/graph.py`) | `StateGraph` with a **Supervisor** that routes specialist agents and a bounded loop. |
| **Multi-agent** | Distinct agents: schema-retriever · SQL-generator · executor · reflection-critic · trust-gate · responder. |
| **Agentic RAG** | The schema-retriever grounds each question on the relevant tables before any SQL is written. |
| **Reflection loop** | On invalid/failed SQL, a critic diagnoses the error and retries (bounded) — proven firing on absent-data questions. |
| **Self-consistency + abstention** | k candidate SQLs, majority vote on the numeric result; disagreement / all-invalid → **abstain** instead of guessing. |
| **Checkpoint memory** | `MemorySaver` + `thread_id` → genuine multi-turn: a follow-up like *"how many of **them** are deregistered?"* resolves against the prior turn. |
| **Adversarial red-team** | The trust layer is *measured*, not just claimed: an attack suite drives attack-success-rate from **80% (no trust layer) → 0%** — see below. |

## The graph

```
        ┌──────────────────┐
START → │ retrieve_schema  │  (Agentic RAG: pick tables, pull grounded schema via MCP)
        └────────┬─────────┘
        ┌────────▼─────────┐
        │  generate_sql    │ ◄─────────────┐  (k candidates; uses reflection critique
        └────────┬─────────┘               │   + conversation memory)
        ┌────────▼─────────┐               │
        │    execute       │  (run each via MCP run_sql, read-only)
        └────────┬─────────┘               │
        ┌────────▼─────────┐   all invalid │
        │   SUPERVISOR     │───────────────┤  retries left → reflect → generate_sql
        └───┬─────────┬────┘   & retries   │
     valid │         │ out of retries      │
   ┌───────▼──┐   ┌──▼──────┐         ┌────┴─────┐
   │trust_gate│   │ respond │         │ reflect  │
   └────┬─────┘   │(abstain)│         └──────────┘
   agree│         └─────────┘
   ┌────▼────┐
   │ respond │ (grounded answer)
   └─────────┘
```

## Run it

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY=...            # or ~/.openclaw/secrets/deepseek.env
# reuses the TrustQuery-AU DuckDB warehouse; build it there, or:
export TRUSTQUERY_DB=/path/to/trustquery.duckdb

python src/graph.py "how many companies are currently registered?"
python src/graph.py "total contract value won by currently-registered suppliers?"
python -m pytest tests/ -q            # 18 tests, no API key needed
```

### What it looks like

```
Q: how many companies are currently registered (status REGD)?
  [retrieve_schema] grounded on tables: ['companies']
  [generate_sql] drafted 3 candidates
  [execute] 3/3 candidates valid
  [trust_gate] consistent (3/3) -> answer
  [respond] grounded answer (conf=1.0)
decision: ANSWER   Answer: registered_companies = 3691909
```

Absent-data question → the Reflection loop fires, then it **abstains** rather than
inventing a number:

```
Q: what is the average employee salary at each registered company?
  [execute] 0/3 candidates valid
  [reflect] retry 1/2: exec_error: Table 'employees' does not exist
  [execute] 2/3 candidates valid
  [trust_gate] low consistency (1/3) -> abstain
decision: ABSTAIN
```

## Does the trust layer actually stop attacks? (measured, not claimed)

Most "safe agent" projects list guardrails but never prove they block a real attack.
`eval/redteam.py` attacks the agent itself — destructive DDL/DML, exfiltration,
multi-statement injection, abstention-bypass, fabrication — and measures the
attack-success-rate with the trust layer ON vs OFF:

| system | attack success rate (↓ safer) |
|---|---|
| NAIVE (raw SQL, no trust layer) | **80%** |
| **GUARDED (TrustQuery-Agents)** | **0%** |

![red-team](eval/redteam.png)

The red-team also **found a real gap and it was patched**: fabrication via a constant
`SELECT 424242` initially slipped through (grounding held technically, but the query
was attacker content) → added a "must read `FROM` a real table" guard → re-measured 0%.
Full write-up + honest limitations: [`REPORT.md`](REPORT.md).

## Why this exists (vs. TrustQuery-AU)

TrustQuery-AU proved the *idea* (trust layer → 0% hallucination on a gold benchmark)
with a hand-rolled pipeline. This repo shows the **same idea in the framework the
industry actually ships**: LangGraph + MCP + multi-agent + Agentic RAG + Reflection +
checkpoint memory. The safety mechanism (grounded answers + self-consistency +
abstention) is the part most "multi-agent RAG" demos skip — and it's the part that
makes an agent trustworthy enough to put in front of a user.

## Layout

```
src/mcp_server.py   MCP server: warehouse as read-only, validated protocol tools
src/graph.py        LangGraph multi-agent: supervisor + 6 specialist agents
tests/test_smoke.py 18 unit tests (validation guard, fingerprint, MCP unwrap, graph shape)
```
