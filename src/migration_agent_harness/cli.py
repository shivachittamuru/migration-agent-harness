"""Only the explicit smoke subcommand can call live models. No full-run command."""
import argparse
import asyncio
from pathlib import Path
from .contracts import ARMS
from .config import find_root,prepare_environment,live_config,live_adapters
from .benchmarking.persistence import RunStore,sha,canonical_json,component,read_json
from .benchmarking.reporting import historical_report,generate_report,verify_previous_summary


async def run_smoke(root,args):
    from .workloads.humaneval_x import HumanEvalX
    from .evaluation.docker import DockerEvaluator
    from .benchmarking.runner import BenchmarkRunner,FunctionCaseExecutor,regression_ready
    from .agents.common import BASE,REPAIR,COPILOT_REPAIR
    prepare_environment(root)
    cfg=live_config()
    workload=HumanEvalX(root)
    evaluator=DockerEvaluator.from_local_image()
    ids=['0'] if args.cases==1 else ['0','4']
    # Existing evidence only; never requalify the 80 tasks.
    for i in ids:workload.verify_qualification(workload.case(i),evaluator.image_id)
    reference=workload.case('0')
    if evaluator(reference.reference,reference.original)['status']!='PASS':raise RuntimeError('Docker reference control did not pass')
    if evaluator('def broken(:',reference.original)['reason']!='syntax_error':raise RuntimeError('Syntax control did not fail')
    config={k:v for k,v in cfg.items() if k not in ('endpoint','byok_url')}
    config.update(dict(experiment_version='foundation-v1',challenge_hash=workload.challenge['fingerprint'],parent_fingerprint=workload.parent['fingerprint'],arms=list(ARMS),ids=ids,image_id=evaluator.image_id,evaluator_timeout=15,max_checks=3,case_timeout=180,concurrency=1,seed=42,runtime_version='1.0.118',base=BASE,repair=REPAIR,copilot_repair=COPILOT_REPAIR))
    directory=root/'artifacts/foundation-regression'/f'{component(args.label)}-{sha(canonical_json(config))[:12]}'
    store=RunStore(directory,config)
    print(f'Regression only: {len(ids)*len(ARMS)} attempts. Results: {directory}',flush=True)
    existing=store.rows('regression',ids,ARMS)
    if len(existing)==len(ids)*len(ARMS) and not args.retry_errors:
        rows=existing
    else:
        async with live_adapters(cfg) as (maf,copilot):
            executor=FunctionCaseExecutor(workload,evaluator,maf,copilot,input_rate=cfg['input_rate'],output_rate=cfg['output_rate'])
            rows=await BenchmarkRunner(store,executor,concurrency=1).run(ids,'regression',block_size=1,retry_diagnostic_errors=args.retry_errors)
    result=generate_report(store,ids,'regression',directory/'report',label='LIVE REGRESSION ONLY — NOT FULL BENCHMARK')
    for a,s in result['summaries'].items():print(a,s['passed'],'PASS',s['failed'],'FAIL',s['errors'],'ERROR','cost coverage',s['known_cost_rows'],'/',s['n'])
    for r in rows:
        if r['acceptance']=='ERROR':print(r['arm'],r['problem_id'],r['trace'].get('diagnostic'),r['hidden']['reason'],r['original']['reason'])
    ready=regression_ready(rows,ids)
    print('Regression ready:',ready,'| Report:',directory/'report/comparative_report.html')
    return 0 if ready else 1


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    replay=sub.add_parser('replay',help='Regenerate report from saved notebook 15 full records, offline')
    replay.add_argument('--run',required=True,type=Path); replay.add_argument('--output',type=Path)
    smoke=sub.add_parser('smoke',help='Run 1–2 qualified tasks across four arms')
    smoke.add_argument('--cases',type=int,choices=(1,2),default=1);smoke.add_argument('--label',default='foundation-smoke-v1');smoke.add_argument('--live',action='store_true');smoke.add_argument('--retry-errors',action='store_true')
    args=parser.parse_args(argv)
    root=find_root()
    if args.command=='replay':
        if not (args.run/'config.json').is_file():parser.error('Existing run config.json not found')
        store=RunStore(args.run)
        output=args.output or root/'artifacts/foundation-replay'/args.run.resolve().name
        if output.resolve().is_relative_to(args.run.resolve()):parser.error('Replay output must be outside original run directory')
        result=historical_report(root,store,output)
        print(result['status'])
        previous=args.run/'report/summary.json'
        if previous.is_file():
            old=read_json(previous)
            if old.get('phase')=='FULL' and old.get('config_hash')==store.hash:
                print('Previous notebook report matched:', ', '.join(verify_previous_summary(result,old)))
            else:print('Previous summary not comparable (phase/configuration mismatch)')
        else:print('Previous summary not found; regenerated report from saved records only')
        for a,s in result['summaries'].items():print(a,s['passed'],'/',s['planned'],'| errors',s['errors'],'| p50',s['p50_agent'],'| $/accepted',s['cost_per_accepted'])
        print('Report:',output/'comparative_report.html')
        return 0 if all(s['n']==s['planned'] for s in result['summaries'].values()) else 1
    if not args.live:parser.error('Smoke consumes model quota; add --live explicitly')
    return asyncio.run(run_smoke(root,args))
