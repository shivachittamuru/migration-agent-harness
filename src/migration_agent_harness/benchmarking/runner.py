import asyncio
import random
import time
from ..agents.common import DevelopmentChecker,new_trace,diagnostic
from ..contracts import ARMS
from .economics import cost_from_trace
from .persistence import atomic_json,component


def error_verdict(reason):
    return {'status':'ERROR','reason':reason,'output':'','seconds':0.0}


class FunctionCaseExecutor:
    """Function-level implementation; repository migration will get its own executor."""
    def __init__(self,workload,evaluator,maf,copilot,*,input_rate,output_rate,max_checks=3,timeout=180):
        self.workload,self.evaluator=workload,evaluator
        self.maf,self.copilot=maf,copilot
        self.input_rate,self.output_rate=input_rate,output_rate
        self.max_checks,self.timeout=max_checks,timeout
    async def __call__(self,i,arm,phase):
        if arm not in ARMS:raise ValueError(f'Unknown function arm: {arm}')
        case=self.workload.case(i)
        trace=new_trace()
        checker=DevelopmentChecker(case.development,trace,self.evaluator,self.max_checks)
        start=time.perf_counter()
        try:
            adapter=self.maf if arm.startswith('MAF') else self.copilot
            await asyncio.wait_for(adapter(dict(case.public_input),checker,trace,arm.endswith('REPAIR')),timeout=self.timeout)
        except Exception as exc:
            trace['model_error']=type(exc).__name__
            trace['diagnostic']=diagnostic(exc)
        agent_seconds=time.perf_counter()-start
        if trace['model_error']:
            hidden=error_verdict('agent_invocation_error'); original=error_verdict('agent_invocation_error')
        else:
            hidden=await asyncio.to_thread(self.evaluator,trace['candidate'],case.hidden)
            original=await asyncio.to_thread(self.evaluator,trace['candidate'],case.original)
        if any(v.get('status')=='ERROR' or v.get('reason')=='execution_timeout' or 'status' not in v for v in trace['calls']):
            trace['model_error']='DevelopmentEvaluatorInconclusive'
            hidden=error_verdict('development_evaluator_inconclusive'); original=error_verdict('development_evaluator_inconclusive')
        a,b,cost=cost_from_trace(trace,self.input_rate,self.output_rate)
        statuses=[hidden['status'],original['status']]
        acceptance='ERROR' if 'ERROR' in statuses else 'PASS' if statuses==['PASS','PASS'] else 'FAIL'
        return dict(problem_id=i,arm=arm,phase=phase,agent_seconds=round(agent_seconds,4),elapsed_seconds=round(time.perf_counter()-start,4),hidden=hidden,original=original,acceptance=acceptance,input_tokens=a,output_tokens=b,estimated_model_usd=cost,trace=trace,check_count=checker.used,score=case.score,tags=list(case.tags))


class BenchmarkRunner:
    """Generic batch orchestration. Executor owns workload-specific semantics."""
    def __init__(self,store,executor,*,arms=ARMS,concurrency=2,seed=42):
        if concurrency<1:raise ValueError('Concurrency must be positive')
        self.store,self.executor=store,executor
        self.arms=tuple(arms); self.concurrency=concurrency; self.seed=seed
        if not self.arms or len(set(self.arms))!=len(self.arms):raise ValueError('Arms must be unique')
    async def run(self,ids,phase,*,block_size=8,retry_diagnostic_errors=False):
        ids=list(ids)
        if not ids or len(ids)!=len(set(ids)) or block_size<1:raise ValueError('Unique nonempty task IDs and positive block size required')
        if retry_diagnostic_errors and phase not in ('smoke','pilot','regression'):raise ValueError('Full benchmark errors are immutable')
        component(phase)
        # Pin plan before execution: changes in ordering/block size cannot reuse timings.
        plan={'ids':ids,'arms':list(self.arms),'block_size':block_size,'concurrency':self.concurrency,'seed':self.seed}
        plan_path=self.store.directory/phase/'plan.json'
        from .persistence import read_json
        if plan_path.exists() and read_json(plan_path)!=plan:raise ValueError('Phase plan mismatch; start a new run')
        if not plan_path.exists():atomic_json(plan_path,plan)
        results=[]
        for index in range(0,len(ids),block_size):
            batch=ids[index:index+block_size]; order=list(self.arms)
            random.Random(self.seed+index).shuffle(order)
            for arm in order:
                existing={i:self.store.read(phase,arm,i) for i in batch}
                slots=asyncio.Semaphore(self.concurrency)
                async def one(i):
                    cached=existing[i]
                    if cached is not None:
                        if not (retry_diagnostic_errors and cached['acceptance']=='ERROR'):
                            print(f'{phase} {arm} {i}: cached {cached["acceptance"]}',flush=True)
                            return cached
                        self.store.archive(cached)
                    async with slots:
                        row=await self.executor(i,arm,phase)
                        if (row['problem_id'],row['arm'],row['phase'])!=(i,arm,phase):raise ValueError('Executor identity mismatch')
                        row=self.store.save(row)
                        print(f'{phase} {arm} {i}: {row["acceptance"]} ({row["agent_seconds"]:.2f}s)',flush=True)
                        return row
                start=time.perf_counter()
                group=await asyncio.gather(*(one(i) for i in batch))
                block=self.store.directory/phase/'blocks'/f'{index}-{arm}.json'
                retried=retry_diagnostic_errors and any(r is not None and r['acceptance']=='ERROR' for r in existing.values())
                if retried or not block.exists():
                    resumed=any(r is not None for r in existing.values())
                    atomic_json(block,dict(arm=arm,ids=batch,seconds=None if resumed else time.perf_counter()-start,resumed=resumed,accepted=sum(r['acceptance']=='PASS' for r in group)))
                results.extend(group)
                if phase=='full' and sum(r['acceptance']=='ERROR' for r in group)>len(group)/2:
                    raise RuntimeError(f'Excessive errors in full {arm}; evidence saved')
        return results


def regression_ready(rows,ids,arms=ARMS):
    expected={(a,i) for a in arms for i in ids}
    return (len(rows)==len(expected) and {(r['arm'],r['problem_id']) for r in rows}==expected
            and all(r['acceptance']!='ERROR' and r['estimated_model_usd'] is not None for r in rows)
            and all(r['acceptance']=='PASS' for r in rows if r['problem_id']=='0')
            and all(r['check_count']>=1 for r in rows if r['arm'].endswith('REPAIR')))
