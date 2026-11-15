"""Opt-in two-process recovery probe using a real model and actual MCP.

First run --phase interrupt, then run --phase resume with the same checkpoint.
The injected exception occurs after SQL generation, before the execute node.
"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import duckdb

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import graph as g
from src.mcp_server import DB

class InjectedInterruption(RuntimeError):pass

async def run(args):
    path=Path(args.checkpoint)
    if args.phase=='interrupt':
        if path.exists():raise ValueError('Use a new checkpoint for the interruption phase')
        async def fail(state):raise InjectedInterruption('Controlled interruption before SQL execution')
        g.execute=fail
        async with g.persistent_graph(path) as graph:
            try:await g.ask('How many government contracts are in the dataset?', 'restart-probe', graph=graph)
            except InjectedInterruption:pass
            snapshot=await graph.aget_state(g.thread_config('restart-probe'))
            assert snapshot.next==('execute',)
            assert snapshot.values['model_steps']==3
            print(json.dumps({'phase':'interrupted','pending_node':'execute','completed_model_calls':3}))
    else:
        async with g.persistent_graph(path) as graph:
            before=await graph.aget_state(g.thread_config('restart-probe'))
            assert before.next==('execute',)
            final=await g.resume('restart-probe',graph=graph)
            with duckdb.connect(str(DB),read_only=True) as con:
                expected=con.execute('SELECT count(*) FROM contracts').fetchone()[0]
            assert final['decision']=='answer' and final['candidates'][0]['rows']==[[expected]]
            assert final['model_steps']==before.values['model_steps']==3
            result={'phase':'resumed','transport':'real_api_and_stdio_mcp','decision':'answer',
                    'oracle_match':True,'completed_model_calls_before':3,'completed_model_calls_after':3,
                    'completed_generate_node_repeated':False,
                    'resolved_models':final['resolved_models']}
            (path.parent/'restart-probe-result.json').write_text(json.dumps(result,indent=2))
            print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['interrupt','resume'],required=True)
    p.add_argument('--checkpoint',required=True)
    asyncio.run(run(p.parse_args()))
