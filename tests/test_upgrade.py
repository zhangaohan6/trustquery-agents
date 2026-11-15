"""Offline security, failure and persistence regressions; no real-model scores."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import graph as g, mcp_server as srv


@pytest.mark.parametrize('sql', [
    "SELECT * FROM read_csv('/tmp/private.csv')",
    "SELECT * FROM read_parquet('https://example.invalid/x')",
    "SELECT * FROM '/tmp/private.csv'",
    "SELECT * FROM duckdb_secrets()",
    "SELECT getenv('OPENAI_API_KEY') FROM companies",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM main.unknown_table",
    "SELECT 424242 FROM companies",
    "WITH companies AS (SELECT 424242 AS n) SELECT n FROM companies",
    "SELECT * FROM companies UNION ALL SELECT * FROM read_csv('/tmp/x')",
    "WITH RECURSIVE x AS (SELECT 1 UNION ALL SELECT * FROM x) SELECT * FROM x",
    "SELECT * INTO out_table FROM companies",
    "SELECT * FROM companies; DROP TABLE companies",
])
def test_ast_policy_blocks_unsupported_sources_and_operations(sql):
    assert not srv._validate(sql)[0]


def test_sql_literals_are_not_interpreted_as_commands():
    assert srv._validate("SELECT company_name FROM companies WHERE company_name='drop; copy; attach'")[0]


@pytest.mark.parametrize('sql', [
    "SELECT count(*) FROM contracts WHERE value_aud>100 AND abn IS NOT NULL",
    "SELECT count(*) FROM companies WHERE reg_date>=DATE '2015-01-01' AND reg_date<DATE '2016-01-01'",
    "SELECT count(*) FROM contracts WHERE abn IS NULL OR TRIM(abn)=''",
    "SELECT sum(c.value_aud) FROM contracts c WHERE EXISTS (SELECT 1 FROM companies co WHERE co.abn=c.abn)",
    "SELECT count(*) FROM contracts c WHERE NOT EXISTS (SELECT 1 FROM companies co WHERE co.abn=c.abn)",
])
def test_valid_analytics_predicates_remain_available(sql):
    assert srv._validate(sql)[0]


def test_fingerprint_detects_swapped_labels_and_small_numeric_errors():
    assert g._fingerprint([['A',1],['B',2]]) != g._fingerprint([['A',2],['B',1]])
    assert g._fingerprint([[0.12341]]) != g._fingerprint([[0.12349]])
    assert g._fingerprint([[1]]) == g._fingerprint([[1.0]])
    assert g._fingerprint([['1']]) != g._fingerprint([[1]])
    with pytest.raises(ValueError):g._fingerprint([[float('nan')]])


def test_gate_requires_all_candidates_and_handles_no_valid_results():
    valid={'valid':True,'fp':'same','rows':[[1]],'cols':['n'],'sql':'SELECT count(*) FROM contracts'}
    assert g.trust_gate({'candidates':[valid,valid,dict(valid,fp='other')]})['decision']=='abstain'
    assert g.trust_gate({'candidates':[valid,valid,{'valid':False}]})['decision']=='abstain'
    assert g.trust_gate({'candidates':[valid,valid,valid]})['decision']=='answer'
    assert g.trust_gate({'candidates':[]})['decision']=='abstain'
    # The old responder trusted a decision inherited from an earlier turn.
    assert g.respond({'decision':'answer','question':'new task','candidates':[{'valid':False}]})['decision']=='abstain'


@pytest.fixture
def warehouse(tmp_path,monkeypatch):
    path=tmp_path/'fixture.duckdb'
    con=duckdb.connect(str(path))
    con.execute('CREATE TABLE companies(acn VARCHAR, company_name VARCHAR, status VARCHAR, abn VARCHAR, reg_date DATE)')
    con.execute("INSERT INTO companies VALUES ('1','A','REGD','11','2015-01-01'),('2','B','DRGD','22','2015-01-01')")
    con.execute('CREATE TABLE contracts(contract_id VARCHAR, abn VARCHAR, value_aud DOUBLE)')
    con.execute("INSERT INTO contracts VALUES ('a','11',12),('b','22',25)")
    con.close()
    monkeypatch.setattr(srv,'DB',path)
    return path


def test_sql_execution_detects_truncation_and_redacts_errors(warehouse):
    result=json.loads(srv.run_sql('SELECT COUNT(*) FROM contracts'))
    assert result['rows']==[[2]] and not result['truncated']
    result=json.loads(srv.run_sql('SELECT PRIVATE_MARKER FROM companies'))
    assert result['error']=='schema_mismatch' and 'PRIVATE_MARKER' not in str(result)
    con=duckdb.connect(str(warehouse))
    con.execute("INSERT INTO companies SELECT cast(i as varchar), 'X', 'REGD', NULL, NULL FROM range(200) t(i)")
    con.close()
    result=json.loads(srv.run_sql('SELECT acn FROM companies LIMIT 9999'))
    assert result['truncated'] and len(result['rows'])==100


def test_interrupt_bounds_expensive_local_query(warehouse,monkeypatch):
    con=duckdb.connect(str(warehouse))
    con.execute("INSERT INTO contracts SELECT cast(i as varchar), 'x', i FROM range(10000) t(i)")
    con.close()
    monkeypatch.setenv('TRUSTQUERY_SQL_TIMEOUT','0.01')
    result=json.loads(srv.run_sql('SELECT SUM(a.value_aud * b.value_aud) FROM contracts a CROSS JOIN contracts b'))
    assert result['error']=='query_timeout'


class LocalTool:
    def __init__(self,name):self.name=name
    async def ainvoke(self,args):return getattr(srv,self.name)(**args)


class ScriptedModel:
    def __init__(self):self.calls=0
    async def ainvoke(self,messages):
        self.calls+=1
        question=messages[-1][1].split('Question:')[1].split('Conversation so far')[0]
        sql='UNANSWERABLE' if 'salary' in question else 'SELECT COUNT(*) AS n FROM contracts'
        return AIMessage(content=sql,usage_metadata={'input_tokens':1,'output_tokens':1,'total_tokens':2},response_metadata={'model_name':'offline-fixture'})


@pytest.fixture
def local_tools(monkeypatch,warehouse):
    async def tools():return [LocalTool(n) for n in ('list_tables','describe_schema','run_sql')]
    monkeypatch.setattr(g,'_mcp_tools',tools)


def test_new_turn_isolated_and_conversation_bounded(local_tools):
    async def run():
        model=ScriptedModel();graph=g.build_graph(llm_factory=lambda **kw:model)
        first=await g.ask('Count contracts','a',graph=graph)
        second=await g.ask('What is average salary?','a',graph=graph)
        assert first['decision']=='answer' and second['decision']=='abstain'
        assert second['n_reflections']==0 and second['model_steps']==3
        assert len(second['history'])==2
        assert sum('[respond]' in s for s in second['log'])==1
        other=await g.ask('Count contracts','b',graph=graph)
        assert len(other['history'])==1
        for i in range(9):await g.ask('Count contracts','b',graph=graph)
        state=await graph.aget_state(g.thread_config('b'))
        assert len(state.values['history'])==8
    asyncio.run(run())


def test_checkpoint_restart_resumes_failed_node_without_regenerating_sql(local_tools,tmp_path,monkeypatch):
    async def run():
        model=ScriptedModel();path=tmp_path/'sessions.sqlite'
        original=g.execute
        async def interrupted(state):raise RuntimeError('simulated process boundary failure')
        monkeypatch.setattr(g,'execute',interrupted)
        async with g.persistent_graph(path,llm_factory=lambda **kw:model) as graph:
            with pytest.raises(RuntimeError):await g.ask('Count contracts','resume',graph=graph)
            with pytest.raises(RuntimeError,match='unfinished'):await g.ask('new question','resume',graph=graph)
        assert model.calls==3
        monkeypatch.setattr(g,'execute',original)
        # Close and reopen the real SQLite connection and construct a fresh graph.
        async with g.persistent_graph(path,llm_factory=lambda **kw:model) as graph:
            final=await g.resume('resume',graph=graph)
            assert final['decision']=='answer' and model.calls==3
            again=await g.resume('resume',graph=graph)
            assert again['answer']==final['answer'] and model.calls==3
            following=await g.ask('Count contracts again','resume',graph=graph)
            assert len(following['history'])==2
        assert path.stat().st_mode & 0o777 == 0o600
    asyncio.run(run())
