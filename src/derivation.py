#!/usr/bin/env python3
"""Derivation-chain visualiser for TrustQuery-Agents.

The PM-facing differentiator: don't ask the user to trust a black box — show
*how the answer was derived*, with every number traceable back to the exact SQL
that produced it.

This module runs REAL queries through the LangGraph pipeline (src/graph.py), reads
the real agent trace out of the final graph state, and renders it as a relation
chain:

    用户问题 → 拆解/plan(命中的表) → 多路 SQL → 只读执行+静态校验
             → 交叉验证/信任门(多数投票) → 最终答案 / 或弃权(附原因)

Every emitted number is annotated with the candidate SQL it came from ("数字可回溯
到哪条查询"). No numbers are invented here — they are read from the executed rows.

Outputs (into ROOT/assets/):
    derivation_<slug>.png    self-contained image (matplotlib, no external binary)
    derivation_<slug>.html   interactive (mermaid + collapsible full SQL)
    derivation_<slug>.json   the normalized trace (for tests / audit)

Usage:
    python src/derivation.py            # regenerate the default 3 scenarios
    python src/derivation.py "your question here"
"""
from __future__ import annotations
import os, re, sys, json, asyncio, textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
sys.path.insert(0, str(ROOT))

from src.graph import ask, K  # noqa: E402

# Default DB lives next to trustquery-au; honour an override but fall back to the
# real path in this workspace so the script is runnable out of the box.
_DEFAULT_DB = ROOT.parent / "trustquery-au" / "warehouse" / "trustquery.duckdb"
os.environ.setdefault("TRUSTQUERY_DB", str(_DEFAULT_DB))

# Real scenarios: two that answer, one that abstains (unanswerable from the schema).
SCENARIOS = [
    "how many companies are currently registered (status REGD)?",
    "how many government contracts are there in total?",
    "what is the average number of employees per registered company?",  # -> abstain
]


# --------------------------- trace extraction ---------------------------

def _nums_in(text: str) -> list[float]:
    """Numbers a human would read as the *answer* — plain ints/decimals, but NOT
    long id-like digit runs (ACN/ABN) or years."""
    out = []
    for m in re.findall(r"-?\d[\d,]*\.?\d*", text or ""):
        raw = m.replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        digits = raw.lstrip("-").replace(".", "")
        if len(digits) >= 9:      # ABN(11)/ACN(9) — an identifier, not a metric
            continue
        out.append(v)
    return out


def build_trace(final: dict) -> dict:
    """Normalize a LangGraph final state into a derivation trace we can render and
    test. Reads only what the pipeline actually produced — no fabrication."""
    log = final.get("log", [])
    tables = []
    for line in log:
        m = re.search(r"grounded on tables:\s*(\[[^\]]*\])", line)
        if m:
            try:
                tables = json.loads(m.group(1).replace("'", '"'))
            except json.JSONDecodeError:
                tables = re.findall(r"'([^']+)'", m.group(1))
    decision = final.get("decision", "abstain")

    cands_raw = final.get("candidates", []) or []
    winner_idx = 0 if decision == "answer" and cands_raw else None
    cands = []
    for i, c in enumerate(cands_raw):
        cands.append({
            "idx": i,
            "sql": c.get("sql", ""),
            "valid": bool(c.get("valid")),
            "value": c.get("value"),
            "note": c.get("note", ""),
            "cols": c.get("cols"),
            "rows": c.get("rows"),
            "is_winner": (i == winner_idx),
        })

    # Provenance: which SQL produced each number in the final answer.
    answer = final.get("answer", "")
    provenance = []
    if winner_idx is not None:
        w = cands[winner_idx]
        wnums = set()
        for r in (w.get("rows") or []):
            for v in r:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    wnums.add(round(float(v), 2))
        for n in _nums_in(answer):
            frm = winner_idx if round(n, 2) in wnums or w.get("value") == n else None
            provenance.append({"number": n, "sql_idx": frm})

    n_valid = sum(c["valid"] for c in cands)
    reflections = sum(1 for l in log if l.startswith("[reflect]"))
    return {
        "question": final.get("question", ""),
        "tables": tables,
        "candidates": cands,
        "k": K,
        "n_valid": n_valid,
        "reflections": reflections,
        "decision": decision,
        "confidence": final.get("confidence"),
        "answer": answer,
        "winner_idx": winner_idx,
        "provenance": provenance,
        "log": log,
    }


# --------------------------- rendering: PNG ---------------------------

def _fmt(n) -> str:
    """Human-readable number: thousands-separated int, else 2dp — never sci-notation."""
    if isinstance(n, (int, float)) and float(n).is_integer():
        return f"{int(n):,}"
    return f"{n:,.2f}"


_GOOD = "#1f8a4c"
_BAD = "#b5372f"
_INK = "#1a1a1a"
_MUTE = "#6b6b6b"
_STAGE_BG = "#eef3fb"
_STAGE_ED = "#2f5fb0"


def _box(ax, x, y, w, h, text, *, fc, ec, tc=_INK, fs=9, weight="normal", va="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2))
    ax.text(x + 0.012, y + h / 2 if va == "center" else y + h - 0.02, text,
            ha="left", va=va, fontsize=fs, color=tc, weight=weight, zorder=3,
            family="sans-serif")


def _arrow(ax, x1, y1, x2, y2, *, color=_STAGE_ED, style="-|>", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 linewidth=lw, color=color, linestyle=ls, zorder=1,
                                 shrinkA=0, shrinkB=0))


def render_png(trace: dict, out: Path):
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC",
                                       "STHeiti", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(14.5, 8.6), dpi=140)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    is_answer = trace["decision"] == "answer"
    ax.text(0.5, 0.965, "TrustQuery 推导链  ·  答案是怎么推导出来的", ha="center",
            va="center", fontsize=15, weight="bold", color=_INK)
    ax.text(0.5, 0.935, "每个数字都可回溯到具体的一条 SQL；不确定时弃权，不猜。", ha="center",
            va="center", fontsize=9.5, color=_MUTE)

    # ---- left column: the pipeline stages ----
    lx, lw = 0.035, 0.40
    conf = trace["confidence"]
    conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else "—"
    stages = [
        ("① 用户问题", trace["question"], _STAGE_BG, _STAGE_ED),
        ("② 拆解 / Plan · agentic-RAG",
         f"命中的表: {', '.join(trace['tables']) or '—'}", _STAGE_BG, _STAGE_ED),
        ("③ 生成多路 SQL · self-consistency",
         f"起草 K={trace['k']} 条候选" +
         (f"  ·  反思重试 {trace['reflections']} 次" if trace['reflections'] else ""),
         _STAGE_BG, _STAGE_ED),
        ("④ 只读执行 + 静态校验 · MCP run_sql",
         f"{trace['n_valid']}/{len(trace['candidates'])} 条候选通过校验并取到数",
         _STAGE_BG, _STAGE_ED),
        ("⑤ 交叉验证 / 信任门 · 多数投票",
         (f"{int(round((conf or 0)*trace['k']))}/{trace['k']} 条结果一致  →  置信 {conf_s}"
          if is_answer else "候选不一致 / 全部无效  →  触发弃权"),
         _STAGE_BG, _STAGE_ED),
    ]
    n = len(stages)
    top, bot = 0.90, 0.20
    gap = 0.028
    bh = (top - bot - gap * (n - 1)) / n
    ys = []
    for i, (title, body, fc, ec) in enumerate(stages):
        y = top - bh - i * (bh + gap)
        ys.append(y)
        ax.add_patch(FancyBboxPatch((lx, y), lw, bh, boxstyle="round,pad=0.004,rounding_size=0.01",
                                    linewidth=1.5, edgecolor=ec, facecolor=fc, zorder=2))
        ax.text(lx + 0.014, y + bh - 0.026, title, ha="left", va="top", fontsize=10,
                weight="bold", color=_STAGE_ED, zorder=3)
        wrapped = "\n".join(textwrap.wrap(body, width=42)[:3])
        ax.text(lx + 0.014, y + bh - 0.062, wrapped, ha="left", va="top", fontsize=9,
                color=_INK, zorder=3)
        if i > 0:
            _arrow(ax, lx + lw / 2, ys[i - 1], lx + lw / 2, y + bh)

    # final answer / abstain box
    fy = bot - bh - 0.008
    fc = "#e7f5ec" if is_answer else "#fbeceb"
    ec = _GOOD if is_answer else _BAD
    ax.add_patch(FancyBboxPatch((lx, fy), lw, bh, boxstyle="round,pad=0.004,rounding_size=0.01",
                                linewidth=1.8, edgecolor=ec, facecolor=fc, zorder=2))
    ax.text(lx + 0.014, fy + bh - 0.026,
            "⑥ 最终答案" if is_answer else "⑥ 诚实弃权（不猜）",
            ha="left", va="top", fontsize=10, weight="bold", color=ec, zorder=3)
    ans_wrapped = "\n".join(textwrap.wrap(trace["answer"], width=44)[:3])
    ax.text(lx + 0.014, fy + bh - 0.062, ans_wrapped, ha="left", va="top", fontsize=9,
            color=_INK, zorder=3)
    _arrow(ax, lx + lw / 2, ys[-1], lx + lw / 2, fy + bh, color=ec)

    # ---- right column: candidate SQLs + provenance ----
    rx, rw = 0.50, 0.465
    ax.text(rx, 0.905, "SQL 候选与取数  ·  数字回溯到哪条查询", ha="left", va="center",
            fontsize=11, weight="bold", color=_INK)
    cands = trace["candidates"]
    ctop, cbot = 0.875, 0.22
    cg = 0.02
    m = max(len(cands), 1)
    ch = (ctop - cbot - cg * (m - 1)) / m
    winner_y = None
    for i, c in enumerate(cands):
        y = ctop - ch - i * (ch + cg)
        if c["is_winner"]:
            cfc, cec = "#e7f5ec", _GOOD
            winner_y = y + ch / 2
        elif c["valid"]:
            cfc, cec = "#f4f6f9", "#9aa4b2"
        else:
            cfc, cec = "#fbeceb", "#d99a95"
        ax.add_patch(FancyBboxPatch((rx, y), rw, ch, boxstyle="round,pad=0.004,rounding_size=0.008",
                                    linewidth=1.4, edgecolor=cec, facecolor=cfc, zorder=2))
        if c["valid"]:
            badge = f"取数 = {c['value']}" if c["value"] is not None else "已执行"
            badge += "   ✓ 胜出(被采纳)" if c["is_winner"] else "   ✓ 有效"
            btc = _GOOD if c["is_winner"] else _MUTE
        else:
            badge = f"✗ 无效：{c['note'][:40]}"
            btc = _BAD
        ax.text(rx + 0.012, y + ch - 0.022, f"候选 SQL #{i+1}", ha="left", va="top",
                fontsize=9, weight="bold", color=_INK, zorder=3)
        ax.text(rx + 0.135, y + ch - 0.022, badge, ha="left", va="top", fontsize=8.5,
                weight="bold", color=btc, zorder=3)
        sql = c["sql"] or "(空)"
        sql_wrapped = "\n".join(textwrap.wrap(re.sub(r"\s+", " ", sql), width=64)[:3])
        ax.text(rx + 0.012, y + ch - 0.05, sql_wrapped, ha="left", va="top", fontsize=7.6,
                color="#2a2a2a", family="monospace", zorder=3)

    # provenance arrow: answer number -> winning SQL
    if winner_y is not None and trace["provenance"]:
        pnum = next((p for p in trace["provenance"] if p["sql_idx"] is not None), None)
        if pnum:
            _arrow(ax, lx + lw, fy + bh / 2, rx, winner_y, color=_GOOD, style="-|>",
                   lw=2.0, ls=(0, (4, 2)))
            ax.text((lx + lw + rx) / 2, (fy + bh / 2 + winner_y) / 2 + 0.012,
                    f"数字 {_fmt(pnum['number'])}\n来自此 SQL", ha="center", va="bottom",
                    fontsize=8.5, color=_GOOD, weight="bold")

    ax.text(0.5, 0.03,
            "生成方式：真实一次查询跑过 LangGraph 8 节点管线，trace 直接读自图的最终 state（非 mock）。",
            ha="center", va="center", fontsize=8.5, color=_MUTE)
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


# --------------------------- rendering: HTML (mermaid) ---------------------------

def _mermaid(trace: dict) -> str:
    is_answer = trace["decision"] == "answer"
    tbl = ", ".join(trace["tables"]) or "—"
    conf = trace["confidence"]
    conf_s = f"{conf:.2f}" if isinstance(conf, (int, float)) else "—"
    vote = (f"{int(round((conf or 0)*trace['k']))}/{trace['k']} 一致 → 置信 {conf_s}"
            if is_answer else "不一致/全无效 → 弃权")
    q = trace["question"].replace('"', "'")
    ans = trace["answer"].replace('"', "'").replace("\n", " ⏎ ")[:120]
    lines = [
        "flowchart TD",
        f'  Q["① 用户问题<br/>{q}"]',
        f'  P["② 拆解/Plan · agentic-RAG<br/>命中表: {tbl}"]',
        f'  G["③ 生成多路 SQL<br/>K={trace["k"]} 候选 · 反思 {trace["reflections"]} 次"]',
        f'  E["④ 只读执行+校验 · MCP<br/>{trace["n_valid"]}/{len(trace["candidates"])} 有效"]',
        f'  V["⑤ 交叉验证/信任门<br/>{vote}"]',
    ]
    final_id = "A" if is_answer else "AB"
    final_txt = f'⑥ 最终答案<br/>{ans}' if is_answer else f'⑥ 诚实弃权<br/>{ans}'
    lines.append(f'  {final_id}["{final_txt}"]')
    # candidate nodes
    for c in trace["candidates"]:
        cid = f"C{c['idx']}"
        if c["valid"]:
            label = f"SQL#{c['idx']+1} → {c['value']}" + (" ✓胜出" if c["is_winner"] else " ✓有效")
        else:
            label = f"SQL#{c['idx']+1} ✗ {c['note'][:24]}"
        lines.append(f'  {cid}["{label}"]')
    lines += ["  Q --> P", "  P --> G", "  G --> E", "  E --> V", f"  V --> {final_id}"]
    for c in trace["candidates"]:
        lines.append(f"  G -.-> C{c['idx']}")
        lines.append(f"  C{c['idx']} -.-> E")
    # provenance edge
    if is_answer and trace["winner_idx"] is not None:
        pn = next((p for p in trace["provenance"] if p["sql_idx"] is not None), None)
        if pn:
            lines.append(f'  {final_id} == "数字 {_fmt(pn["number"])} 来源" ==> C{trace["winner_idx"]}')
    lines.append("  classDef win fill:#e7f5ec,stroke:#1f8a4c,stroke-width:2px;")
    lines.append("  classDef bad fill:#fbeceb,stroke:#b5372f;")
    for c in trace["candidates"]:
        if c["is_winner"]:
            lines.append(f"  class C{c['idx']} win;")
        elif not c["valid"]:
            lines.append(f"  class C{c['idx']} bad;")
    if is_answer:
        lines.append(f"  class {final_id} win;")
    else:
        lines.append(f"  class {final_id} bad;")
    return "\n".join(lines)


def render_html(trace: dict, out: Path):
    diagram = _mermaid(trace)
    sql_blocks = []
    for c in trace["candidates"]:
        badge = (f"取数 = {c['value']}" if c["valid"] and c["value"] is not None
                 else ("已执行" if c["valid"] else f"无效: {c['note']}"))
        win = " · 胜出(被采纳)" if c["is_winner"] else ""
        sql_blocks.append(
            f"<details {'open' if c['is_winner'] else ''}><summary>候选 SQL #{c['idx']+1} "
            f"— {badge}{win}</summary><pre>{(c['sql'] or '(空)')}</pre></details>")
    prov_rows = "".join(
        f"<tr><td>{_fmt(p['number'])}</td><td>{'SQL #%d' % (p['sql_idx']+1) if p['sql_idx'] is not None else '—'}</td></tr>"
        for p in trace["provenance"]) or "<tr><td colspan=2>（弃权，无输出数字）</td></tr>"
    log_html = "<br/>".join(l.replace("<", "&lt;") for l in trace["log"])
    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>TrustQuery 推导链 · {trace['question'][:40]}</title>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<style>
 body{{font-family:-apple-system,'PingFang SC',sans-serif;max-width:1080px;margin:24px auto;padding:0 20px;color:#1a1a1a}}
 h1{{font-size:20px}} h2{{font-size:15px;margin-top:28px}}
 .q{{background:#eef3fb;border-left:4px solid #2f5fb0;padding:10px 14px;border-radius:6px}}
 .ans{{background:{'#e7f5ec' if trace['decision']=='answer' else '#fbeceb'};border-left:4px solid {'#1f8a4c' if trace['decision']=='answer' else '#b5372f'};padding:10px 14px;border-radius:6px;white-space:pre-wrap}}
 pre{{background:#0f1622;color:#d6e2f0;padding:10px;border-radius:6px;overflow:auto;font-size:12.5px}}
 details{{margin:6px 0}} summary{{cursor:pointer;font-weight:600}}
 table{{border-collapse:collapse;margin-top:8px}} td,th{{border:1px solid #ccc;padding:6px 12px;text-align:left}}
 .foot{{color:#6b6b6b;font-size:12px;margin-top:24px}}
</style></head><body>
<h1>TrustQuery 推导链 · 答案是怎么推导出来的</h1>
<p class="q"><b>用户问题：</b>{trace['question']}</p>
<h2>推导链关系图</h2>
<pre class="mermaid">{diagram}</pre>
<h2>最终结果</h2>
<p class="ans">{trace['answer']}</p>
<h2>每个数字来自哪条 SQL（可回溯）</h2>
<table><tr><th>答案中的数字</th><th>来源</th></tr>{prov_rows}</table>
<h2>候选 SQL 原文（可折叠）</h2>
{''.join(sql_blocks)}
<h2>Agent 执行 trace（真实运行日志）</h2>
<pre>{log_html}</pre>
<p class="foot">生成方式：真实一次查询跑过 LangGraph 多 Agent 管线，trace 直接读自图最终 state；数字均来自已执行的 SQL，非 mock。决策={trace['decision']}，置信={trace['confidence']}。</p>
<script>mermaid.initialize({{startOnLoad:true,theme:'neutral'}});</script>
</body></html>"""
    out.write_text(html, encoding="utf-8")


# --------------------------- driver ---------------------------

def _slug(q: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", q.lower()).strip("_")
    return s[:40]


async def run_one(question: str, thread: str) -> dict:
    final = await ask(question, thread_id=thread)
    trace = build_trace(final)
    ASSETS.mkdir(exist_ok=True)
    slug = _slug(question)
    (ASSETS / f"derivation_{slug}.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    render_png(trace, ASSETS / f"derivation_{slug}.png")
    render_html(trace, ASSETS / f"derivation_{slug}.html")
    print(f"  [{trace['decision'].upper():7}] {question[:52]:52}  -> assets/derivation_{slug}.png")
    return {"question": question, "slug": slug, **{k: trace[k] for k in
            ("decision", "confidence", "answer", "n_valid")}}


async def main(argv):
    questions = argv or SCENARIOS
    print(f"Generating derivation chains ({len(questions)} scenario(s))…")
    index = []
    for i, q in enumerate(questions):
        index.append(await run_one(q, thread=f"deriv-{i}"))
    (ASSETS / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nDone. {len(index)} derivation chain(s) in {ASSETS}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
