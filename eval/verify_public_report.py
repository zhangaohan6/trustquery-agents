"""Check public counts and evaluated source hashes; not independent answer regrading."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/2026-11-15-upgrade'

def require(condition,message):
    if not condition:raise ValueError(message)


def verify():
    allowed={'id','family','transport','task_success','turn_scores','error','latency_ms','model_steps','tokens','resolved_models'}
    for phase,passes in [('initial',34),('final',46)]:
        path=REPORT/phase
        rows=json.loads((path/'trials.json').read_text())
        summary=json.loads((path/'summary.json').read_text())
        manifest=json.loads((path/'manifest.json').read_text())
        require(summary['complete'] and len(rows)==manifest['tasks']==46,'Incomplete run')
        require(len({r['id'] for r in rows})==46,'Duplicate tasks')
        require(all(set(r)<=allowed and r['transport']=='real_api_and_stdio_mcp' and r['model_steps']>0 for r in rows),'Invalid metadata')
        require(sum(r['task_success'] for r in rows)==summary['overall']['passed_tasks']==passes,'Pass count differs')
        require(sum(len(r['turn_scores']) for r in rows)==manifest['turns']==52,'Turn count differs')
        for key in ('tokens','model_steps'):
            summary_key='completed_node_tokens' if key=='tokens' else 'completed_node_model_calls'
            require(sum(r[key] for r in rows)==summary[summary_key],'Usage differs')
        for family,group in summary['by_family'].items():
            sub=[r for r in rows if r['family']==family]
            require(len(sub)==group['tasks'] and sum(r['task_success'] for r in sub)==group['passed_tasks'],'Family count differs')
        if phase=='final':
            for name,expected in manifest['source_files'].items():
                require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,'Current source differs: '+name)
    probe=json.loads((REPORT/'restart-probe.json').read_text())
    require(probe['oracle_match'] and probe['completed_model_calls_before']==probe['completed_model_calls_after']==3,'Restart probe failed')
    print('Verified initial 34/46 and final 46/46 tasks, 52 turns, usage metadata and final source hashes.')
    print('Regression/functional evidence only. Raw answers were not independently regraded.')

if __name__=='__main__':verify()
