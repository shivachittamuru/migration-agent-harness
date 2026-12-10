"""Offline fixtures only. No SDKs, Docker, Hugging Face or Azure required."""
import asyncio
import json
from types import SimpleNamespace
import pytest
from migration_agent_harness.contracts import ARMS,FunctionCase
from migration_agent_harness.agents.common import DevelopmentChecker,new_trace
from migration_agent_harness.agents.maf import MAFAdapter
from migration_agent_harness.agents.copilot import collect_event
from migration_agent_harness.benchmarking.economics import cost_from_trace,usage_record
from migration_agent_harness.benchmarking.metrics import summarize,paired,increment
from migration_agent_harness.benchmarking.persistence import RunStore,atomic_json,sha,canonical_json
from migration_agent_harness.benchmarking.runner import FunctionCaseExecutor,BenchmarkRunner,regression_ready
from migration_agent_harness.benchmarking.reporting import generate_report,historical_report
from migration_agent_harness.evaluation.docker import DockerEvaluator
from migration_agent_harness.workloads.humaneval_x import split_tests


def verdict(status='PASS',reason='benchmark_tests_completed'):
    return dict(status=status,reason=reason,output='',seconds=0.01)


def fake_eval(candidate,tests):
    # Deliberately no execution of generated code on host.
    return verdict() if candidate.strip()=='correct' else verdict('FAIL','candidate_or_test_exception')


class Workload:
    def case(self,i):return FunctionCase(i,{'task_id':i,'source_code':'PUBLIC'},'DEVELOPMENT','PRIVATE_HIDDEN','PRIVATE_ORIGINAL','PRIVATE_REFERENCE',10,('iteration',))


async def good(task,checker,trace,repair):
    assert set(task)=={'task_id','source_code'} and task['source_code']=='PUBLIC'
    trace['candidate']='correct';trace['usage'].append(usage_record(100,20));trace['model_invocations']=1
    if repair:assert (await checker.check('correct'))['status']=='PASS'


def executor(maf=good,copilot=good,evaluator=fake_eval):
    return FunctionCaseExecutor(Workload(),evaluator,maf,copilot,input_rate=1.75,output_rate=14)


def test_split():
    dev,hidden=split_tests('def check(f):\n    assert f(2)==4\n    assert f(3)==6\ncheck(twice)')
    assert 'f(2)' in dev and 'f(3)' not in dev and 'f(2)' not in hidden and 'f(3)' in hidden
    with pytest.raises(ValueError):split_tests('def check(f):\n    assert f(2)==4\ncheck(twice)')


def test_cost_missing_and_all_calls():
    trace=new_trace();trace['usage']=[usage_record(100,20),usage_record(200,10)]
    assert cost_from_trace(trace,1.75,14)==(300,30,0.000945)
    trace['usage'].append(usage_record(None,0));assert cost_from_trace(trace,1.75,14)==(None,None,None)
    trace['usage']=[usage_record(100,20)];trace['model_error']='RuntimeError';assert cost_from_trace(trace,1.75,14)==(None,None,None)


def test_checker_budget():
    async def run():
        trace=new_trace();c=DevelopmentChecker('DEVELOPMENT',trace,fake_eval,3)
        for _ in range(3):assert (await c.check('correct'))['status']=='PASS'
        assert (await c.check('correct'))['status']=='DENIED';assert c.used==3;assert len(trace['calls'])==4
    asyncio.run(run())


def test_maf_repair_flow():
    class FakeMAF(MAFAdapter):
        async def generate(self,prompt,instructions,trace):
            trace['model_invocations']+=1;trace['usage'].append(usage_record(100,20))
            assert 'PRIVATE' not in prompt
            return 'wrong' if trace['model_invocations']==1 else 'correct'
    row=asyncio.run(executor(maf=FakeMAF(None))('0','MAF_REPAIR','regression'))
    assert row['acceptance']=='PASS' and row['check_count']==2 and row['trace']['model_invocations']==2


def test_copilot_usage_event():
    trace=new_trace()
    collect_event(trace,SimpleNamespace(type=SimpleNamespace(value='assistant.usage'),data=SimpleNamespace(input_tokens=100,output_tokens=20,model='gpt-5.2',cache_read_tokens=0)))
    assert trace['model_invocations']==1 and trace['usage'][0]['reported_model']=='gpt-5.2'


def test_independent_acceptance_and_error():
    def hidden_fails(candidate,tests):return verdict('FAIL','candidate_or_test_exception') if tests=='PRIVATE_HIDDEN' else verdict()
    row=asyncio.run(executor(evaluator=hidden_fails)('0','MAF_REPAIR','regression'))
    assert row['acceptance']=='FAIL' and row['original']['status']=='PASS'
    async def broken(*args):raise RuntimeError('secret should not persist')
    row=asyncio.run(executor(maf=broken)('0','MAF_BASE','regression'))
    assert row['acceptance']=='ERROR' and row['estimated_model_usd'] is None and 'secret' not in json.dumps(row)


def test_checker_inconclusive_not_accepted():
    def fail_dev(candidate,tests):return verdict('ERROR','infrastructure_error') if tests=='DEVELOPMENT' else verdict()
    async def swallow(task,checker,trace,repair):
        trace['candidate']='correct';trace['usage'].append(usage_record(100,20))
        try:await checker.check('correct')
        except RuntimeError:pass
    row=asyncio.run(executor(copilot=swallow,evaluator=fail_dev)('0','COPILOT_REPAIR','regression'))
    assert row['acceptance']=='ERROR'


def test_docker_syntax_and_command():
    ev=DockerEvaluator('sha256:test');assert ev('def broken(:','')['reason']=='syntax_error'
    cmd=ev.container_command('test');assert '--network=none' in cmd and '--read-only' in cmd and '--pull=never' in cmd and '--user=65534:65534' in cmd


def test_resume_and_report(tmp_path):
    store=RunStore(tmp_path/'run',{'arms':list(ARMS),'model':'offline fixture'})
    called=[]
    async def counted(*args):called.append(args);return await executor()(*args)
    runner=BenchmarkRunner(store,counted)
    rows=asyncio.run(runner.run(['0','4'],'regression',block_size=1))
    assert len(rows)==8 and len(called)==8 and regression_ready(rows,['0','4'])
    asyncio.run(runner.run(['0','4'],'regression',block_size=1));assert len(called)==8
    result=generate_report(store,['0','4'],'regression',tmp_path/'report',label='OFFLINE FIXTURE')
    assert result['summaries']['MAF_BASE']['passed']==2 and result['summaries']['MAF_BASE']['cost_per_accepted'] is not None
    assert 'OFFLINE FIXTURE' in (tmp_path/'report/comparative_report.html').read_text()
    assert (tmp_path/'report/task_metrics.csv').is_file()
    assert all(v is not None for v in result['throughput'].values())
    with pytest.raises(ValueError):asyncio.run(runner.run(['0'],'regression',block_size=1))
    with pytest.raises(ValueError):RunStore(tmp_path/'run',{'arms':['MAF_BASE']})


def test_retry_archive(tmp_path):
    store=RunStore(tmp_path/'run',{'arms':list(ARMS)})
    async def broken(*args):raise RuntimeError()
    r=BenchmarkRunner(store,executor(maf=broken));asyncio.run(r.run(['0'],'regression',block_size=1))
    good_runner=BenchmarkRunner(store,executor());rows=asyncio.run(good_runner.run(['0'],'regression',block_size=1,retry_diagnostic_errors=True))
    assert regression_ready(rows,['0']) and len(list((store.directory/'diagnostic-history').rglob('*.json')))==2
    report=generate_report(store,['0'],'regression',tmp_path/'report')
    assert report['throughput']['MAF_BASE'] is None
    with pytest.raises(ValueError):asyncio.run(good_runner.run(['0'],'full',retry_diagnostic_errors=True))


def test_full_fixture_replay_320(tmp_path):
    # Synthetic verdicts matching aggregate counts, NOT original task outcomes or measured timings.
    manifest={'tasks':[{'problem_id':str(i)} for i in range(80)]};manifest['fingerprint']=sha(canonical_json(manifest))
    atomic_json(tmp_path/'benchmarks/golden/hex-java-python-challenge-v1.json',manifest)
    store=RunStore(tmp_path/'run',{'arms':list(ARMS),'challenge_hash':manifest['fingerprint'],'model':'synthetic fixture'})
    for arm,passes in zip(ARMS,(74,74,79,76)):
        for i in range(80):
            row=asyncio.run(executor()(str(i),arm,'full')); status='PASS' if i<passes else 'FAIL'
            if arm=='COPILOT_REPAIR' and i==79:status='ERROR';row['estimated_model_usd']=None
            row.update(acceptance=status,hidden=verdict(status),original=verdict(status))
            store.save(row)
    result=historical_report(tmp_path,store,tmp_path/'report')
    assert result['status']=='COMPLETE — CONTAINS ERRORS'
    assert [result['summaries'][a]['passed'] for a in ARMS]==[74,74,79,76]
    assert result['summaries']['COPILOT_REPAIR']['cost_per_accepted'] is None
    assert result['pairs'][0]['counts']=={'Both pass':74,'Both fail':6}
    assert result['increments']['MAF_BASE → MAF_REPAIR']['net_additional_accepted']==5
    assert result['increments']['COPILOT_BASE → COPILOT_REPAIR']['incremental_model_cost'] is None
    (store.path('full','MAF_BASE','0')).unlink()
    result=historical_report(tmp_path,store,tmp_path/'partial')
    assert result['status'].startswith('INCOMPLETE') and result['summaries']['MAF_BASE']['cost_per_accepted'] is None


def test_previous_summary_verification():
    from migration_agent_harness.benchmarking.reporting import verify_previous_summary
    result={'summaries':{'MAF_BASE':{'passed':74,'cost_per_accepted':0.002209138513513513}},'pairs':[],'increments':{},'failure_counts':{}}
    old=json.loads(json.dumps(result))
    assert len(verify_previous_summary(result,old))==4
    old['summaries']['MAF_BASE']['passed']=73
    with pytest.raises(ValueError,match='summaries'):verify_previous_summary(result,old)
