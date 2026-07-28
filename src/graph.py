#!/usr/bin/env python3
"""TrustQuery-Agents — the trustworthy NL->SQL pipeline, re-architected as a
LangGraph multi-agent system over MCP tools.

Same guarantee as TrustQuery-AU (every number comes from executed SQL; abstain when
unsure) but built with the mainstream production-agent stack:

  MCP                 warehouse exposed as protocol tools (src/mcp_server.py)
  LangGraph           StateGraph with a Supervisor routing specialist agents
  Agentic RAG         schema-retriever agent grounds each question in the right tables
  Reflection loop     on invalid/failed SQL, a critic revises and retries (bounded)
  self-consistency    k candidate SQLs, majority vote on the numeric result
  abstention          disagreement / all-invalid -> refuse instead of guessing
  Checkpoint memory   MemorySaver + thread_id -> multi-turn context

Graph:  retrieve_schema -> generate_sql -> execute -> supervisor
        supervisor --(ok)--> trust_gate -> respond
        supervisor --(bad & retries left)--> reflect -> generate_sql   (loop)
        supervisor --(bad & no retries)--> respond (abstain)

Usage:  python src/graph.py "how many companies are currently registered?"
"""
from __future__ import annotations
import os, re, sys, json, asyncio, hashlib
from collections import Counter
from pathlib import Path
from typing import Annotated, TypedDict
from operator import add

from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

ROOT = Path(__file__).resolve().parent.parent
SERVER = str(ROOT / "src" / "mcp_server.py")
MAX_REFLECTIONS = 2
K = 3  # self-consistency samples


def _load_key() -> str:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"]
    envf = Path.home() / ".openclaw" / "secrets" / "deepseek.env"
    for line in envf.read_text().splitlines():
        if line.startswith("DEEPSEEK_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("no DEEPSEEK_API_KEY")


def _llm(temperature=0.0):
    return ChatOpenAI(model="deepseek-chat", api_key=_load_key(),
                      base_url="https://api.deepseek.com", temperature=temperature)


# ------------------------- shared state -------------------------

class S(TypedDict, total=False):
    question: str
    schema_context: str
    candidates: list          # [{sql, valid, fp, value, rows, cols, note}]
    n_reflections: int
    critique: str
    decision: str             # answer | abstain
    confidence: float
    answer: str
    history: Annotated[list, add]  # [{q, answer}] carried across turns via checkpoint
    log: Annotated[list, add]  # step trace (multi-agent narration)


def _extract_sql(text: str) -> str:
    m = re.search(r"```sql\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip().rstrip(";").strip()


def _num(v):
    """Only real numeric cells count toward the fingerprint — NOT numeric-looking
    strings like ABN/ACN ids, so an extra id column never changes agreement."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        from decimal import Decimal
        if isinstance(v, Decimal):
            return float(v)
    except Exception:  # noqa: BLE001
        pass
    return None


def _fingerprint(rows) -> str:
    nums = sorted(round(x, 2) for r in rows for x in map(_num, r) if x is not None)
    if nums:
        return "N:" + hashlib.sha1(json.dumps(nums).encode()).hexdigest()
    norm = sorted(tuple(str(v) for v in r) for r in rows)
    return "R:" + hashlib.sha1(json.dumps(norm, default=str).encode()).hexdigest()


def _first_num(rows):
    for r in rows or []:
        for v in r:
            n = _num(v)
            if n is not None:
                return n
    return None


# ------------------------- agents (nodes) -------------------------

async def _mcp_tools():
    # Pass the parent environment through to the stdio subprocess. The MCP python
    # SDK otherwise launches the server with a *scrubbed* environment, so custom
    # vars like TRUSTQUERY_DB (which points the warehouse at a non-default path)
    # would be dropped and the server would fail to open the database.
    client = MultiServerMCPClient(
        {"warehouse": {"command": sys.executable, "args": [SERVER],
                       "transport": "stdio", "env": dict(os.environ)}})
    return await client.get_tools()


def _tool(tools, name):
    return next(t for t in tools if t.name == name)


def _text(x):
    """Unwrap an MCP tool result to its text payload. Results arrive as a list of
    content blocks [{'type':'text','text': ...}], or occasionally a plain str."""
    if isinstance(x, list) and x and isinstance(x[0], dict) and "text" in x[0]:
        return x[0]["text"]
    if isinstance(x, (bytes, bytearray)):
        return x.decode()
    return x if isinstance(x, str) else json.dumps(x)


def _asjson(x):
    """Unwrap an MCP result and JSON-parse it (returns str back if not JSON)."""
    t = _text(x)
    try:
        return json.loads(t)
    except (ValueError, TypeError):
        return t


async def retrieve_schema(state: S) -> S:
    """Agentic-RAG agent: pick the tables relevant to the question and pull their
    grounded schema through the MCP describe_schema tool."""
    tools = await _mcp_tools()
    tables = _asjson(await _tool(tools, "list_tables").ainvoke({}))
    if not isinstance(tables, list):
        tables = ["companies", "business_names", "contracts"]
    q = state["question"].lower()
    vocab = {"companies": ["company", "companies", "acn", "registered", "deregist", "abn"],
             "business_names": ["business name", "bn", "trading"],
             "contracts": ["contract", "supplier", "agency", "government", "gov", "value",
                           "awarded", "procure", "tender"]}
    def score(t):
        return sum(w in q for w in vocab.get(t, []))
    ranked = sorted(tables, key=lambda t: -score(t))
    picked = [t for t in ranked if score(t) > 0] or list(tables)
    desc = _tool(tools, "describe_schema")
    parts = []
    for t in picked:
        parts.append(_text(await desc.ainvoke({"table": t})))
    schema = "\n\n".join(parts)
    return {"schema_context": schema, "n_reflections": state.get("n_reflections", 0),
            "log": [f"[retrieve_schema] grounded on tables: {picked}"]}


async def generate_sql(state: S) -> S:
    """SQL agent: draft K candidate SELECTs (self-consistency), incorporating any
    reflection critique from a previous failed attempt."""
    sys_p = ("You translate the question into ONE DuckDB SQL SELECT over the given "
             "schema. Output ONLY SQL in a ```sql block. Never write DML/DDL. If it "
             "cannot be answered from these tables, output ```sql\nUNANSWERABLE\n```")
    crit = f"\n\nA previous attempt failed: {state['critique']}\nFix it." if state.get("critique") else ""
    hist = state.get("history") or []
    ctx = ""
    if hist:
        prior = "\n".join(f"- Q: {h['q']}  ->  A: {h['answer']}" for h in hist[-3:])
        ctx = ("\n\nConversation so far (resolve pronouns / 'those' / follow-ups against "
               f"this context):\n{prior}")
    user = f"{state['schema_context']}\n\nQuestion: {state['question']}{ctx}{crit}"
    cands = []
    for i in range(K):
        llm = _llm(temperature=0.0 if K == 1 else 0.5)
        out = (await llm.ainvoke([("system", sys_p), ("user", user)])).content
        cands.append({"sql": _extract_sql(out)})
    return {"candidates": cands, "log": [f"[generate_sql] drafted {K} candidates"]}


async def execute(state: S) -> S:
    """Executor agent: run each candidate through the MCP run_sql tool (read-only,
    validated at the protocol boundary), fingerprint the numeric result."""
    tools = await _mcp_tools()
    run = _tool(tools, "run_sql")
    out = []
    for c in state["candidates"]:
        if not c["sql"] or c["sql"].upper() == "UNANSWERABLE":
            out.append({**c, "valid": False, "note": "unanswerable"}); continue
        res = _asjson(await run.ainvoke({"sql": c["sql"]}))
        if not isinstance(res, dict) or "error" in res:
            note = res["error"] if isinstance(res, dict) else str(res)[:120]
            out.append({**c, "valid": False, "note": note}); continue
        out.append({**c, "valid": True, "cols": res["columns"], "rows": res["rows"],
                    "fp": _fingerprint(res["rows"]), "value": _first_num(res["rows"])})
    n_ok = sum(c["valid"] for c in out)
    return {"candidates": out, "log": [f"[execute] {n_ok}/{len(out)} candidates valid"]}


def supervisor(state: S) -> str:
    """Supervisor: route based on candidate health. Healthy -> trust_gate; broken with
    retries left -> reflect; broken and out of retries -> respond (will abstain)."""
    valid = [c for c in state["candidates"] if c.get("valid")]
    if valid:
        return "trust_gate"
    if state.get("n_reflections", 0) < MAX_REFLECTIONS:
        return "reflect"
    return "respond"


async def reflect(state: S) -> S:
    """Reflection agent: diagnose why every candidate failed, write a fix hint, bump
    the retry counter, and loop back to generate_sql."""
    notes = "; ".join(c.get("note", "") for c in state["candidates"])
    critique = (f"All candidates failed ({notes}). Re-read the schema hints, use only "
                f"existing columns, and COUNT(DISTINCT acn) for company counts.")
    n = state.get("n_reflections", 0) + 1
    return {"critique": critique, "n_reflections": n,
            "log": [f"[reflect] retry {n}/{MAX_REFLECTIONS}: {notes[:80]}"]}


def trust_gate(state: S) -> S:
    """Trust gate: majority vote across valid candidates' numeric fingerprints; answer
    only on agreement, else abstain."""
    valid = [c for c in state["candidates"] if c.get("valid")]
    votes = Counter(c["fp"] for c in valid)
    top_fp, top_n = votes.most_common(1)[0]
    conf = round(top_n / K, 3)
    if top_n < 2:
        return {"decision": "abstain", "confidence": conf,
                "log": [f"[trust_gate] low consistency ({top_n}/{K}) -> abstain"]}
    winner = next(c for c in valid if c["fp"] == top_fp)
    return {"decision": "answer", "confidence": conf, "candidates": [winner] +
            [c for c in valid if c is not winner],
            "log": [f"[trust_gate] consistent ({top_n}/{K}) -> answer"]}


def respond(state: S) -> S:
    """Responder: render a grounded answer from the winning result, or an honest
    abstention."""
    if state.get("decision") != "answer":
        ans = ("I can't answer this reliably from the warehouse — the query attempts "
               "didn't agree or none were valid. Abstaining rather than guessing.")
        return {"answer": ans, "decision": "abstain",
                "history": [{"q": state["question"], "answer": "(abstained)"}],
                "log": ["[respond] abstained"]}
    w = state["candidates"][0]
    rows, cols = w["rows"], w["cols"]
    if len(rows) == 1 and len(cols) == 1:
        ans = f"{cols[0]} = {rows[0][0]}"
    else:
        head = " | ".join(cols)
        body = "\n".join(" | ".join("" if v is None else str(v) for v in r) for r in rows[:10])
        ans = f"{head}\n{body}" + (f"\n… (+{len(rows)-10} more)" if len(rows) > 10 else "")
    return {"answer": ans, "history": [{"q": state["question"], "answer": ans[:200]}],
            "log": [f"[respond] grounded answer (conf={state['confidence']})"]}


# ------------------------- graph wiring -------------------------

def build_graph():
    g = StateGraph(S)
    g.add_node("retrieve_schema", retrieve_schema)
    g.add_node("generate_sql", generate_sql)
    g.add_node("execute", execute)
    g.add_node("reflect", reflect)
    g.add_node("trust_gate", trust_gate)
    g.add_node("respond", respond)

    g.add_edge(START, "retrieve_schema")
    g.add_edge("retrieve_schema", "generate_sql")
    g.add_edge("generate_sql", "execute")
    g.add_conditional_edges("execute", supervisor,
                            {"trust_gate": "trust_gate", "reflect": "reflect",
                             "respond": "respond"})
    g.add_edge("reflect", "generate_sql")
    g.add_edge("trust_gate", "respond")
    g.add_edge("respond", END)
    return g.compile(checkpointer=MemorySaver())


_GRAPH = None


def get_graph():
    """One compiled graph (one MemorySaver) so checkpoint memory persists across turns."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


async def ask(question: str, thread_id: str = "default") -> dict:
    graph = get_graph()
    cfg = {"configurable": {"thread_id": thread_id}}
    # reset per-turn transient fields; `history` accumulates across turns via checkpoint
    final = await graph.ainvoke(
        {"question": question, "n_reflections": 0, "critique": ""}, cfg)
    return final


async def _main(argv):
    q = " ".join(argv) or "how many companies are currently registered (status REGD)?"
    final = await ask(q)
    print(f"\nQ: {q}\n")
    for line in final.get("log", []):
        print("  " + line)
    print(f"\ndecision: {final['decision'].upper()}  confidence: {final.get('confidence')}")
    print(f"\nAnswer:\n{final['answer']}")


if __name__ == "__main__":
    asyncio.run(_main(sys.argv[1:]))
