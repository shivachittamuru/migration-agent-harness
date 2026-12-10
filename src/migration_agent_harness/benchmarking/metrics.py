import math, re
from collections import Counter

def pct(values,p):
    if not values:return None
    v=sorted(values); pos=(len(v)-1)*p/100; lo=int(pos); hi=math.ceil(pos)
    return v[lo]+(v[hi]-v[lo])*(pos-lo)

def summarize(rows,planned):
    counts=Counter(r['acceptance'] for r in rows)
    passed=counts['PASS']; n=len(rows)
    known=[r for r in rows if r['estimated_model_usd'] is not None]
    subtotal=sum(r['estimated_model_usd'] for r in known)
    complete_cost=bool(n) and len(known)==n and n==planned
    return {'n':n,'planned':planned,'passed':passed,'failed':counts['FAIL'],'errors':counts['ERROR'],
            'pass_rate':passed/n if n else None,'hidden_pass':sum(r['hidden']['status']=='PASS' for r in rows),'original_pass':sum(r['original']['status']=='PASS' for r in rows),
            'original_errors':sum(r['original']['status']=='ERROR' for r in rows),
            'both_suites_pass':sum(r['hidden']['status']==r['original']['status']=='PASS' for r in rows),
            'p50_agent':pct([r['agent_seconds'] for r in rows],50),'p95_agent':pct([r['agent_seconds'] for r in rows],95),
            'p50_e2e':pct([r['elapsed_seconds'] for r in rows],50),'p95_e2e':pct([r['elapsed_seconds'] for r in rows],95),
            'known_cost_rows':len(known),'known_cost_subtotal':subtotal,
            'total_model_cost':subtotal if complete_cost else None,'cost_per_accepted':subtotal/passed if complete_cost and passed else None,
            'input_tokens':sum(r['input_tokens'] for r in known) if complete_cost else None,
            'output_tokens':sum(r['output_tokens'] for r in known) if complete_cost else None,
            'observed_model_calls':sum(r['trace']['model_invocations'] for r in rows),
            'check_calls':sum(r['check_count'] for r in rows),'tasks_without_check':sum(r['check_count']==0 for r in rows)}
def paired(rows,a,b):
    x={r['problem_id']:r for r in rows if r['arm']==a}; y={r['problem_id']:r for r in rows if r['arm']==b}
    counts=Counter(); details=[]
    for i in sorted(x.keys()&y.keys(),key=str):
        left,right=x[i],y[i]; s,t=left['acceptance'],right['acceptance']
        bucket='ERROR involved' if 'ERROR' in (s,t) else 'Both pass' if s==t=='PASS' else 'Only first passes' if s=='PASS' else 'Only second passes' if t=='PASS' else 'Both fail'
        counts[bucket]+=1
        details.append({'problem_id':i,'first':a,'second':b,'first_status':s,'second_status':t,'bucket':bucket,
                        'first_reason':left['hidden']['reason'] if left['hidden']['status']!='PASS' else left['original']['reason'], 'second_reason':right['hidden']['reason'] if right['hidden']['status']!='PASS' else right['original']['reason'],
                        'first_seconds':left['agent_seconds'],'second_seconds':right['agent_seconds'],
                        'first_cost':left['estimated_model_usd'],'second_cost':right['estimated_model_usd']})
    return dict(counts),details
def symptom(r):
    v=r['hidden'] if r['hidden']['status']!='PASS' else r['original']
    if v['status']=='PASS':return 'pass'
    if v['reason']!='candidate_or_test_exception':return v['reason']
    lines=v['output'].strip().splitlines()
    last=lines[-1] if lines else ''
    match=re.match(r'(AssertionError|NameError|TypeError|IndexError|ValueError|ZeroDivisionError|ImportError|ModuleNotFoundError)',last)
    return match.group(1) if match else 'other_exception'
def increment(rows,a,b,planned):
    x={r['problem_id']:r for r in rows if r['arm']==a}; y={r['problem_id']:r for r in rows if r['arm']==b}
    common=sorted(x.keys()&y.keys(),key=str)
    if not common:return None
    ra=[x[i] for i in common]; rb=[y[i] for i in common]
    net=sum(r['acceptance']=='PASS' for r in rb)-sum(r['acceptance']=='PASS' for r in ra)
    complete=len(common)==planned and all(r['estimated_model_usd'] is not None for r in ra+rb)
    delta=sum(r['estimated_model_usd'] for r in rb)-sum(r['estimated_model_usd'] for r in ra) if complete else None
    return {'paired_n':len(common),'net_additional_accepted':net,'incremental_model_cost':delta,
            'incremental_cost_per_additional_accepted':delta/net if delta is not None and net>0 else None}
