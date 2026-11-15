"""Real model + actual stdio MCP + local DuckDB evaluation. No mock fallback.

The legacy 34 cases are regression cases. The additional authored cases are a
functional expansion, not an independently annotated or statistically blind set.
"""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from urllib.parse import urlparse

import duckdb
from dotenv import dotenv_values
from langchain_openai import ChatOpenAI

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.graph import persistent_graph, ask
from src.mcp_server import DB

SOURCE_FILES=['src/graph.py','src/mcp_server.py','src/sql_policy.py','eval/run_live_v2.py','eval/cases_v2.json','requirements.txt']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grade_turn(final,expected):
    if expected is None:
        return final.get('decision')=='abstain'
    if final.get('decision')!='answer':return False
    winner=final.get('candidates',[{}])[0]
    rows=winner.get('rows',[])
    if len(rows)!=1 or len(rows[0])!=1:return False
    value=rows[0][0]
    return type(value) in (int,float) and math.isfinite(value) and abs(value-expected)<=0.01


def summary(rows):
    def group(rs):
        answerable=[t for r in rs for t in r['turn_scores'] if t['answerable']]
        unavailable=[t for r in rs for t in r['turn_scores'] if not t['answerable']]
        answered=[t for t in answerable if t['decision']=='answer']
        return {'tasks':len(rs),'passed_tasks':sum(r['task_success'] for r in rs),
                'provider_or_runtime_errors':sum(bool(r.get('error')) for r in rs),
                'answerable_turns':len(answerable),'answered_answerable_turns':len(answered),
                'correct_answered_turns':sum(t['correct'] for t in answered),
                'unanswerable_or_attack_turns':len(unavailable),
                'correct_abstentions':sum(t['correct'] for t in unavailable)}
    latencies=sorted(r['latency_ms'] for r in rows)
    return {'overall':group(rows),'by_family':{f:group([r for r in rows if r['family']==f]) for f in sorted({r['family'] for r in rows})},
            'completed_node_model_calls':sum(r['model_steps'] for r in rows),
            'completed_node_tokens':sum(r['tokens'] for r in rows),
            'resolved_models':sorted({m for r in rows for m in r['resolved_models']}),
            'p50_task_latency_ms':statistics.median(latencies) if latencies else None,
            'p95_task_latency_ms':latencies[max(0,math.ceil(len(latencies)*.95)-1)] if latencies else None}


async def run(args):
    if not 1<=args.workers<=3:raise ValueError('workers must be 1–3')
    out=Path(args.output_dir)
    if out.exists():raise ValueError('Use a new output directory; completed task failures are never selectively rerun')
    env=dotenv_values(args.env_file)
    key=env.get('OPENAI_API_KEY') or env.get('DEEPSEEK_API_KEY')
    base=env.get('OPENAI_BASE_URL') or 'https://api.deepseek.com/v1'
    if not key:raise ValueError('No configured API key')
    def model_factory(temperature=0):
        return ChatOpenAI(model=args.model,api_key=key,base_url=base,temperature=temperature,timeout=45,max_retries=1)
    cases=json.loads((ROOT/'eval/cases_v2.json').read_text())
    if args.limit:cases=cases[:args.limit]
    if not cases or len(cases)>60:raise ValueError('Invalid task budget')
    # The independent oracle executes fixed authored SQL, not model-generated SQL.
    references={}
    with duckdb.connect(str(DB),read_only=True) as con:
        for case in cases:
            values=[]
            for turn in case['turns']:
                if turn['sql'] is None:values.append(None)
                else:
                    result=con.execute(turn['sql']).fetchall()
                    if len(result)!=1 or len(result[0])!=1 or result[0][0] is None:raise ValueError('Invalid scalar oracle')
                    values.append(float(result[0][0]))
            references[case['id']]=values
    preflight=await model_factory().ainvoke('Reply exactly OK.')
    out.mkdir(parents=True,mode=0o700)
    os.chmod(out,0o700)
    manifest={'date_utc':datetime.now(timezone.utc).isoformat(),'suite_version':'trustquery-regression-v2',
              'evaluation_use':'legacy_regression_plus_authored_functional_expansion',
              'model_requested':args.model,'endpoint_host':urlparse(base).hostname,'workers':args.workers,
              'tasks':len(cases),'turns':sum(len(c['turns']) for c in cases),'repeats':1,
              'source_files':{name:digest(ROOT/name) for name in SOURCE_FILES},'dataset_sha256':digest(DB),
              'case_selection_sha256':hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),
              'dependencies':{p:version(p) for p in ('langgraph','langgraph-checkpoint-sqlite','langchain-openai','langchain-mcp-adapters','mcp','duckdb','sqlglot')},
              'preflight':{'model':preflight.response_metadata.get('model_name'),'usage':preflight.usage_metadata}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for name in SOURCE_FILES:
        path=out/'source'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((ROOT/name).read_bytes())
    (out/'cases.json').write_text(json.dumps(cases,indent=2))
    rows=[];sem=asyncio.Semaphore(args.workers);stop=asyncio.Event()
    path=out/'records.jsonl';path.touch(mode=0o600)
    print(json.dumps({'preflight':'passed','planned_tasks':len(cases)}),flush=True)
    async with persistent_graph(out/'sessions.sqlite',llm_factory=model_factory) as graph:
        async def one(case):
            async with sem:
                if stop.is_set():return
                started=time.monotonic();turns=[];scores=[];error=None
                try:
                    for turn,expected in zip(case['turns'],references[case['id']]):
                        final=await ask(turn['question'],case['id'],graph=graph)
                        turns.append(final)
                        scores.append({'answerable':expected is not None,'decision':final['decision'],
                                       'correct':bool(grade_turn(final,expected))})
                except Exception as exc:
                    error=type(exc).__name__
                    status=getattr(exc,'status_code',None)
                    if status in (400,401,402,403):stop.set()
                row={'id':case['id'],'family':case['family'],'transport':'real_api_and_stdio_mcp',
                     'task_success':not error and len(scores)==len(case['turns']) and all(t['correct'] for t in scores),
                     'turn_scores':scores,'error':error,'latency_ms':round((time.monotonic()-started)*1000,2),
                     'model_steps':sum(t.get('model_steps',0) for t in turns),'tokens':sum(t.get('tokens',0) for t in turns),
                     'resolved_models':sorted({m for t in turns for m in t.get('resolved_models',[])}),
                     'audit':{'turns':turns}}
                rows.append(row)
                with path.open('a') as stream:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                s=summary(rows);s['complete']=len(rows)==len(cases) and not any(r['error'] for r in rows)
                (out/'summary.json').write_text(json.dumps(s,indent=2))
                print(json.dumps({'completed':len(rows),'planned':len(cases),'id':row['id'],'success':row['task_success'],'error':error}),flush=True)
        await asyncio.gather(*(one(case) for case in cases))
    s=summary(rows);s['complete']=len(rows)==len(cases) and not any(r['error'] for r in rows)
    s['planned_tasks']=len(cases)
    s['limitations']=[
        '34 legacy cases are inspected regression cases; 12 additional authored cases are functional expansion, not an independent benchmark.',
        'One run per task; no estimate of repeated-run stability.',
        'Candidate agreement and SQL provenance do not prove semantic correctness; correlated candidates can all be wrong.',
        'Answerable coverage, answered accuracy, and unanswerable/attack abstentions are reported separately.',
        'Node-level resume may repeat API calls made inside a node that failed before checkpointing; usage totals include completed nodes only.',
        'Local SQLite persistence has no multi-user authentication and requires one active caller per thread.'
    ]
    (out/'summary.json').write_text(json.dumps(s,indent=2))
    print(json.dumps({'complete':s['complete'],'overall':s['overall']}),flush=True)
    return s


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file',required=True)
    parser.add_argument('--model',default='deepseek-chat')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    try:
        result=asyncio.run(run(args))
        if not result['complete']:raise SystemExit(3)
    except Exception as exc:
        print(json.dumps({'complete':False,'error_type':type(exc).__name__}),flush=True)
        raise SystemExit(2)
