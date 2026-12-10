"""Offline report generation from the v3 record schema (no cloud calls)."""
import csv
import html
from collections import Counter
from pathlib import Path
from .metrics import summarize,paired,increment,symptom
from .persistence import atomic_json,read_json,checked_manifest
from ..contracts import PAIRS


def fmt(x,digits=2):return 'N/A' if x is None else f'{x:.{digits}f}'

def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


def generate_report(store,ids,phase,output,*,label=None):
    ids=list(ids); arms=store.config['arms']; output=Path(output)
    if not ids or len(set(ids))!=len(ids):raise ValueError('Unique planned IDs required')
    rows=store.rows(phase,ids,arms)
    summaries={a:summarize([r for r in rows if r['arm']==a],len(ids)) for a in arms}
    pairs=[]; differences=[]; increments={}
    for a,b in PAIRS:
        if a not in arms or b not in arms:continue
        counts,details=paired(rows,a,b); pairs.append(dict(first=a,second=b,counts=counts,matched=len(details))); differences.extend(details)
        if a.split('_')[0]==b.split('_')[0]:increments[f'{a} → {b}']=increment(rows,a,b,len(ids))
    failures={a:dict(Counter(symptom(r) for r in rows if r['arm']==a and r['acceptance']!='PASS')) for a in arms}
    throughput={}
    for a in arms:
        blocks=[read_json(p) for p in (store.directory/phase/'blocks').glob(f'*-{a}.json')]
        coverage=[i for b in blocks for i in b['ids']]
        if len(coverage)==len(ids) and set(coverage)==set(ids) and all(b['seconds'] is not None and b['seconds']>0 and not b.get('resumed') for b in blocks) and summaries[a]['n']==len(ids) and sum(b['accepted'] for b in blocks)==summaries[a]['passed']:
            seconds=sum(b['seconds'] for b in blocks); throughput[a]=dict(wall_seconds=seconds,accepted_per_min=summaries[a]['passed']*60/seconds)
        else:throughput[a]=None
    complete=len(rows)==len(ids)*len(arms)
    status=('COMPLETE' if complete else 'INCOMPLETE')+(' — CONTAINS ERRORS' if any(r['acceptance']=='ERROR' for r in rows) else '')
    title=label or ('HISTORICAL FULL BENCHMARK' if phase=='full' else phase.upper()+' — NOT FULL BENCHMARK')
    result=dict(status=status,phase=phase,label=title,config_hash=store.hash,summaries=summaries,pairs=pairs,increments=increments,failure_counts=failures,throughput=throughput,differences=differences)
    def chart(name,key,scale=1,suffix='',digits=2):
        vals=[None if summaries[a][key] is None else summaries[a][key]*scale for a in arms]
        maximum=100 if key=='pass_rate' else max([v for v in vals if v is not None]+[0]) or 1
        bars=[]
        for a,v in zip(arms,vals):
            color='#2563eb' if a.startswith('MAF') else '#0d9488'
            bars.append(f'<div class="bar"><span>{html.escape(a)}</span><div class="track"><div style="width:{0 if v is None else 100*v/maximum:.3f}%;background:{color}"></div></div><b>{fmt(v,digits)}{suffix if v is not None else ""}</b></div>')
        return '<h2>'+html.escape(name)+'</h2>'+''.join(bars)
    body='<h1>Migration Agent Harness — Comparative Benchmark</h1><p><strong>'+html.escape(title+' | '+status)+'</strong></p>'
    body+=f'<p>{len(rows)} / {len(ids)*len(arms)} attempts · configuration {store.hash[:12]} · deployment {html.escape(str(store.config.get("model","offline fixture")))}</p>'
    body+=chart('1. Acceptance rate','pass_rate',100,'%',1)+chart('2. Median agent execution time','p50_agent',1,' s')+chart('3. Estimated model cost per accepted migration','cost_per_accepted',1,' USD',6)
    body+='<p>Rates: '+html.escape(str(store.config.get('rate_label','unspecified')))+'. Missing usage or incomplete coverage suppresses aggregate cost. Model-rate estimates, not billed or all-in costs.</p>'
    body+='<h2>Scorecard</h2>'+table(['Arm','Coverage','PASS','FAIL','ERROR','Hidden PASS','Original PASS','Agent p50 s','Agent p95 s','E2E p50 s','E2E p95 s','Usage coverage','Total model $','$/accepted','Observed calls','Checks'],[[a,f"{s['n']}/{s['planned']}",s['passed'],s['failed'],s['errors'],s['hidden_pass'],s['original_pass'],fmt(s['p50_agent']),fmt(s['p95_agent']),fmt(s['p50_e2e']),fmt(s['p95_e2e']),f"{s['known_cost_rows']}/{s['n']}",fmt(s['total_model_cost'],6),fmt(s['cost_per_accepted'],6),s['observed_model_calls'],s['check_calls']] for a,s in summaries.items()])
    buckets=['Both pass','Only first passes','Only second passes','Both fail','ERROR involved']
    body+='<h2>Paired comparisons</h2>'+table(['First','Second','Matched',*buckets],[[p['first'],p['second'],p['matched'],*[p['counts'].get(k,0) for k in buckets]] for p in pairs])
    body+='<h2>Incremental repair economics</h2>'+table(['Comparison','Matched','Additional accepted','Incremental $','$/additional accepted'],[[k,v['paired_n'],v['net_additional_accepted'],fmt(v['incremental_model_cost'],6),fmt(v['incremental_cost_per_additional_accepted'],6)] for k,v in increments.items() if v])
    body+='<h2>Disagreements and errors</h2>'+table(['Task','First','Second','First status','Second status','First reason','Second reason'],[[d[k] for k in ('problem_id','first','second','first_status','second_status','first_reason','second_reason')] for d in differences if d['bucket'] not in ('Both pass','Both fail')])
    body+='<h2>Failure symptoms</h2>'+table(['Arm','Symptoms'],[[a,str(v)] for a,v in failures.items()])
    body+='<h2>Measured finite-burst throughput</h2>'+table(['Arm','Accepted/min','Wall seconds'],[[a,fmt(v['accepted_per_min']) if v else 'N/A',fmt(v['wall_seconds']) if v else 'N/A'] for a,v in throughput.items()])
    body+='<p>Acceptance requires hidden and original tests to pass. Latency includes runtime overhead and development checks; E2E additionally includes independent evaluation, not admission queue. Public function benchmark, heuristic difficulty, possible contamination, unequal internal model calls, educational Docker isolation. No repository-level superiority or causal claims. Symptoms are not root causes. No infrastructure or engineering costs.</p>'
    style='<style>body{font:15px system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 24px;color:#172033;background:white}h1{font-size:28px}h2{font-size:19px;margin-top:30px}table{border-collapse:collapse;width:100%;font-size:12px;display:block;overflow-x:auto}th,td{border-bottom:1px solid #e2e8f0;text-align:left;padding:8px}th{background:#f1f5f9}.bar{display:grid;grid-template-columns:150px 1fr 110px;gap:10px;align-items:center;margin:8px 0}.track{background:#eef2f6;height:20px;border-radius:4px;overflow:hidden}.track div{height:100%}p{line-height:1.5}</style>'
    output.mkdir(parents=True,exist_ok=True)
    (output/'comparative_report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Migration benchmark</title>'+style+'<body>'+body+'</body></html>',encoding='utf-8')
    atomic_json(output/'summary.json',result)
    with (output/'task_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['id','arm','phase','acceptance','hidden','original','agent_seconds','elapsed_seconds','input_tokens','output_tokens','estimated_model_usd','check_count','symptom','score'])
        for r in rows:writer.writerow([r['problem_id'],r['arm'],r['phase'],r['acceptance'],r['hidden']['status'],r['original']['status'],r['agent_seconds'],r['elapsed_seconds'],r['input_tokens'],r['output_tokens'],r['estimated_model_usd'],r['check_count'],symptom(r),r['score']])
    return result


def historical_report(root,store,output):
    manifest=checked_manifest(Path(root)/'benchmarks/golden/hex-java-python-challenge-v1.json')
    if manifest['fingerprint']!=store.config['challenge_hash']:raise ValueError('Historical dataset mismatch')
    return generate_report(store,[r['problem_id'] for r in manifest['tasks']],'full',output)


def verify_previous_summary(result, previous):
    """Compare numeric aggregates with the notebook report; ignore display labels and ordering."""
    import math
    def equal(a,b):
        if isinstance(a,(int,float)) and isinstance(b,(int,float)):
            return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
        if isinstance(a,dict) and isinstance(b,dict):
            return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,list) and isinstance(b,list):
            return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    keys=('summaries','pairs','increments','failure_counts')
    mismatched=[k for k in keys if k not in previous or not equal(result[k],previous[k])]
    if mismatched:raise ValueError('Historical report differs in: '+', '.join(mismatched))
    return list(keys)
