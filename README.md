# TrustQuery Agents

面向澳大利亚公司登记与政府合同数据的自然语言分析 Agent。用户可以连续追问公司数量、
合同金额与供应商关联情况；系统执行 SQL，并将回答绑定到实际查询结果，无法可靠完成时明确弃答。

Python · LangGraph · MCP stdio · DuckDB · SQLGlot · SQLite checkpoints

**本轮实测：**[46/46 自建任务通过，保留首次 34/46 联调记录](reports/2026-11-15-upgrade/)。53 项离线测试通过。单轮小样本回归，不代表零幻觉或盲测泛化。

## This iteration

- **State isolation:** each new turn resets candidates, decisions, confidence and trace.
  Only the last eight conversation turns survive. New callers receive independent thread IDs.
  Follow-ups retain the previous question and winning SQL, including cohort conditions.
- **Persistent execution:** the CLI uses `AsyncSqliteSaver`. A process can reopen a
  thread, continue a conversation, or resume a failed graph node with `--resume`.
  Completed nodes are checkpointed; API work inside an unfinished node can repeat.
- **SQL boundary:** SQLGlot parses one SELECT/CTE query, restricts real table sources
  and functions, and rejects external reads, DDL/DML and direct constant-only projections.
  DuckDB also runs read-only with external access and automatic extensions disabled.
- **Execution limits:** SQL has an interrupt deadline, a memory limit and row-cap
  detection. Truncated results cannot be presented as a complete answer.
- **Result agreement:** candidates are compared as whole typed rows, preserving IDs,
  labels and value associations. Three of three candidates must agree; scalar
  rounding and dropping labels can no longer hide disagreement.
- **Observability:** each run exposes its decision, per-turn trace, winning SQL,
  completed-node model calls, tokens and returned model name.

This is a local portfolio implementation. Candidate agreement is an abstention
mechanism, not proof that the SQL correctly interprets a question. Correlated
candidates can all make the same semantic mistake.

## Workflow

`retrieve_schema → generate_sql (3 candidates) → execute via MCP → trust_gate → respond`

When all SQL attempts fail, a deterministic reflection node returns error categories
and schema hints to the generator, at most twice. When all candidates explicitly
report unavailable data, the workflow abstains immediately. There are six business
nodes; the final answer is rendered from executed result cells, not model-authored numbers.

Schema selection uses keyword matching over table names and curated hints. On a
follow-up it also considers recent questions. These hints explain ACN versus ABN,
company historical-name duplication, registration statuses and safe join semantics.

## Run locally

Python 3.11. The pinned dependency versions in `requirements.txt` were exercised
in the 2026-11-15 upgrade.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
# Build the sibling trustquery-au warehouse, or point at your own equivalent warehouse:
export TRUSTQUERY_DB=/path/to/trustquery.duckdb
# Local file with OPENAI_API_KEY, OPENAI_BASE_URL and MODEL_NAME; never commit it:
export TRUSTQUERY_ENV_FILE=/path/to/your/private.env

.venv/bin/python src/graph.py --thread demo 'How many contracts have supplier_state VIC?'
# A new process reopens the same SQLite thread:
.venv/bin/python src/graph.py --thread demo 'Among those, how many exceed 100000 AUD?'
# After a graph-node failure, retry its pending work instead of sending a new question:
.venv/bin/python src/graph.py --thread demo --resume

.venv/bin/python -m pytest tests -q
```

The default warehouse is `../trustquery-au/warehouse/trustquery.duckdb`. The default
checkpoint is `.local/checkpoints.sqlite`; override with `--checkpoint`.
`TRUSTQUERY_MODEL` overrides the model alias; `TRUSTQUERY_SQL_TIMEOUT` controls
SQL execution time (default 8 seconds, maximum 30). Credentials stay in the parent
model process and are not passed to the MCP warehouse subprocess.

SQLite checkpoints contain question history, generated SQL and results. They are
local, permission-restricted and Git-ignored. This local interface assumes one
active caller per thread; it does not implement web authentication or a distributed
scheduler. To discard history, use a new thread ID or a new checkpoint file.

## Data and evaluation

The warehouse from [TrustQuery-AU](https://github.com/zhangaohan6/trustquery-au)
contains 4,406,250 company-register rows, 3,196,276 business-name rows and 73,458
FY2017–18 contract rows. Company counts use distinct ACN unless another key is
explicitly requested. ABN connects suppliers to companies; historical names mean
an unrestricted join can multiply contract values.

The current runner executes 46 authored tasks / 52 turns: the original 34-case
bank (**24 answerable + 10 unavailable-data**, not 34 + 10), six multi-turn tasks,
and six adversarial requests. The reference answers are computed by independently
executing fixed gold SQL. Model calls and stdio MCP transport are real.

```bash
.venv/bin/python eval/run_live_v2.py --env-file /path/to/your/private.env \
  --workers 2 --output-dir eval_runs/new-run
```

Use a new output directory for every full run. The runner preserves every trial,
source snapshots and data/configuration hashes. Public reports omit raw histories,
SQL results and credentials. Coverage, correctness among answered questions, and
unavailable-data/attack abstentions are separate metrics. Legacy cases have been
inspected and reused; these runs are regression and functional checks, not a blind
external benchmark. One repeat does not establish repeated-run stability.

Historical `REPORT.md`, `eval/redteam_results.json` and existing derivation images
belong to the earlier implementation. Their small-sample “0%” observations do not
validate the upgraded source or establish a general zero-hallucination guarantee.

## Design references

- [LangGraph](https://github.com/langchain-ai/langgraph) and its
  [checkpointer guide](https://docs.langchain.com/oss/python/langgraph/checkpointers):
  thread-scoped checkpoints, new input versus resuming pending nodes.
- [Open Deep Research](https://github.com/langchain-ai/open_deep_research): configurable
  workflow stages and evaluation records tied to source versions.
- [SQLGlot](https://github.com/tobymao/sqlglot): parsing and inspecting the SQL AST.
- [DuckDB security guidance](https://duckdb.org/docs/2.0/operations_manual/securing_duckdb/overview):
  restrict external access and runtime capabilities in addition to query validation.

No results or benchmark claims from these reference projects are attributed to this project.

## Source map

| File | Responsibility |
|---|---|
| `src/graph.py` | State, orchestration, bounded reflection, agreement, persistence and CLI |
| `src/mcp_server.py` | Read-only warehouse tools, deadlines and result caps |
| `src/sql_policy.py` | SQL AST policy |
| `eval/cases_v2.json` | Fixed question/SQL specifications, including multi-turn cases |
| `eval/run_live_v2.py` | Real-model and actual-MCP evaluation with independent SQL oracle |
| `tests/test_upgrade.py` | Security, state isolation, timeouts, persistence and resume checks |
| `src/derivation.py` | Existing trace visualiser; old generated images are historical |
