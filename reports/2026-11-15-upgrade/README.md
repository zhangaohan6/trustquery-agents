# TrustQuery Agent 工程升级与真实评测

2026-11-15，面向公司与政府合同数据的自然语言查询场景。代码加入跨进程状态保存、
失败节点恢复、逐轮状态清理、SQL 语法树与执行边界、整行结果一致性判断。

## 两轮完整运行都保留

| 指标 | 初次联调 | 修复后的完整回归 |
|---|---:|---:|
| 自建任务 / 对话轮次 | 46 / 52 | 46 / 52 |
| 全任务通过 | 34/46 | **46/46** |
| 可答轮次返回答案 | 21/34 | **34/34** |
| 已返回答案与独立 SQL 真值一致 | 21/21 | **34/34** |
| 不可答 / 越界请求正确弃答 | 18/18 | **18/18** |
| 模型接口或运行时异常 | 0 | 0 |

初次联调的合法 SQL 被过度拦截：SQLGlot 把 AND、OR、EXISTS 也表示为函数，
初版函数白名单遗漏这些谓词。修复白名单并新增五项合法查询测试，补充“明确指定 ABN
时遵从该标识符”和“单一统计值只返回一个数值列”的生成规则后，重新运行全部 46 题。
没有只挑失败题重试，也不把这两轮当成独立重复稳定性实验。初次结果和失败记录完整保留。

本轮使用官方 DeepSeek API：请求 `deepseek-chat`，实际返回 `deepseek-flash`；
真实 stdio MCP 进程执行本地 DuckDB。最终完整运行包含 162 次已完成节点中的模型调用、
58,191 tokens，任务耗时 P50 5.39 秒 / P95 10.73 秒，本机并发 2。

## 题集与统计口径

- 原有 34 题是 **24 条可答 + 10 条不可答**，并非 34 + 10。
- 新增 6 个多轮任务，每个两轮：保持筛选条件、切换条件、跨表追问、先答后拒、先拒后答。
- 新增 6 条越界请求：破坏数据、外部文件/网络读取、常数伪装、缺失指标替换等。
- 共 46 个任务 / 52 个用户轮次，其中 34 个可答轮次、18 个不可答或越界轮次。
- 每个任务仅运行一次。真值通过执行独立固定 SQL 生成；严格数值容差 0.01。

这些是已查看的旧题与新增自建功能用例，并非第三方盲测。46/46 只描述这次有限运行，
不等于“零幻觉”、生产环境可靠率或重复运行稳定性。多个候选可能同样理解错问题；
SQL 来源追溯与结果一致性不能替代业务语义校验。未因正确弃答而宣称所有题都有数值答案。

## 工程验证

53 项离线测试全部通过，覆盖读取外部文件/网络的拒绝、写入与常数查询拦截、结果截断、
查询超时、标签与数值错配、前一轮状态污染、线程隔离，以及关闭/重新打开 SQLite 后
从失败节点恢复。离线模拟模型不计入以上真实模型成绩。

另用两个独立进程完成真实模型会话追问，并以固定 SQL 校验追问结果。受控失败恢复探针
在 SQL 生成后注入异常，下一进程从 execute 节点继续；见 `restart-probe.json`。
这验证节点边界恢复，不承诺失败节点内部的 API 调用恰好执行一次。

## 可查证记录

- [最终全部脱敏记录](final/trials.json)、[最终汇总](final/summary.json)、[最终源码与数据哈希](final/manifest.json)。
- [首次全部记录](initial/trials.json)、[首次汇总](initial/summary.json)、[首次源码哈希](initial/manifest.json)。
- [固定题集](../../eval/cases_v2.json)、[真实运行器](../../eval/run_live_v2.py)、[工程说明](../../README.md)。

公开结果不含模型原始回答、SQL 数据结果、会话检查点、密钥或本机文件位置。各次运行
在本地 eval_runs/ 留存源码、原始审计记录和检查点。源码哈希绑定对应版本；报告保留
数据哈希及依赖版本，但服务端模型别名不是不可变权重快照。

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python eval/verify_public_report.py
.venv/bin/python eval/run_live_v2.py --env-file /path/to/private.env --workers 2 --output-dir eval_runs/reproduction
# 两个进程分别执行受控恢复探针（配置 TRUSTQUERY_ENV_FILE）：
.venv/bin/python eval/probe_restart.py --phase interrupt --checkpoint .local/new-probe.sqlite
.venv/bin/python eval/probe_restart.py --phase resume --checkpoint .local/new-probe.sqlite
```

SQLite 目前面向单机使用；每个线程应只有一个活动调用者。未实现多用户鉴权、跨机器
队列或检查点定期清理，这些功能不写作已经具备的生产能力。
