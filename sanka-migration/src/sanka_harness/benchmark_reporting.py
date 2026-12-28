"""Static delivery, no third-party scripts, no network."""

import csv
import json
from pathlib import Path

from .benchmark_evidence import kql, payload


def export(rows, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, value):
        (folder / name).write_bytes(value.encode("utf-8"))

    write(
        "attempts.jsonl", "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    with (folder / "attempts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: (
                        "'" + v
                        if isinstance(v, str)
                        and v.lstrip().startswith(("=", "+", "-", "@"))
                        else v
                    )
                    for k, v in r.items()
                }
            )
    write("trace-lookup.kql", kql(rows))
    pinned = [r for r in rows if r["pinned"]]
    write(
        "foundry-preview.jsonl",
        payload(pinned).decode()
        if any(r["acceptance"] in ("PASS", "FAIL") for r in pinned)
        else "",
    )
    write(
        "spotlight.html",
        PAGE.replace(
            "__DATA__", json.dumps(rows, allow_nan=False).replace("<", r"\u003c")
        ),
    )
    return folder / "spotlight.html"


PAGE = r"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Sanka • Migration evidence</title>
<style>
*{box-sizing:border-box}body{background:#edf2f5;color:#152e40;margin:0;font:15px/1.5 system-ui}
main{max-width:1100px;margin:3vh auto;padding:18px}header{background:#102c3e;color:white;padding:28px;border-radius:16px}
small{color:#70e2c9;letter-spacing:2px;font-weight:bold}h1{font-size:clamp(24px,4vw,40px);letter-spacing:-1px;margin:5px 0}
#stats,nav{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0}article,section{background:white;border-radius:14px;padding:17px}
article{flex:1;min-width:140px;color:#485c6a}strong{display:block;font-size:23px;color:#11384d}
button,select{font:inherit;padding:8px 12px;border:1px solid #d6dfe5;border-radius:8px;background:white;color:inherit;cursor:pointer}
button[aria-pressed=true]{color:white;background:#125969}select{margin-left:auto}
.line{width:100%;display:grid;grid-template-columns:185px 1fr 100px 124px;gap:10px;text-align:left;border:0;align-items:center;padding:13px 6px;border-bottom:1px solid #edf1f4}
.line:hover,.line.active{background:#eaf6f3}.track{display:flex;background:#eff3f6;height:20px;border-radius:4px;overflow:hidden}
i{display:block;background:#098776}i+ i{background:#7898cf}b{text-align:right;font-variant-numeric:tabular-nums}
em{font:600 12px system-ui;color:#986117;text-align:right}.ok{color:#087463}
p,footer{color:#4c6373;font-size:14px}aside{border-left:4px solid #098776;background:#f2f6f8;padding:16px;margin-top:18px;overflow-wrap:anywhere}
code{font-size:13px}footer{padding:12px}#chart{max-height:560px;overflow:auto}
@media(max-width:690px){.line{grid-template-columns:1fr 85px 105px;font-size:12px;gap:4px}.track{grid-area:2/1/3/4;height:12px}main{padding:6px}section{padding:10px}select{margin:0}}
</style><main><header><small>SANKA &nbsp; / &nbsp; MIGRATION LAB &nbsp; 24</small><h1>From generation to acceptance</h1>
DRF → FastAPI &nbsp; · &nbsp; <span id="scope"></span></header>
<div id="stats"></div><nav id="nav"></nav><section><p id="legend"></p><div id="chart"></div><aside id="detail"></aside></section>
<footer>Snapshot rows come from saved notebook output. Local rows use the harness comparison. Review indicates missing or conflicting evidence. These historical attempts do not establish reliability. Token totals may include cached input and are not cost.</footer></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), fmt=x=>x==null?'—':Number(x).toLocaleString('en-US',{maximumFractionDigits:1}),esc=x=>String(x??'—').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
let metric=0,all=!data.some(r=>r.pinned),pick=Math.max(0,data.findIndex(r=>r.architecture==='maf-workflow-v2'));
function draw(){
const rows=data.filter(r=>all||r.pinned), accepted=rows.filter(r=>r.acceptance==='PASS'),graded=rows.filter(r=>['PASS','FAIL'].includes(r.acceptance));
const fastest=k=>accepted.filter(r=>r[k]!=null).sort((a,b)=>a[k]-b[k])[0],card=(name,r,k)=>'<article>'+name+'<strong>'+(r?fmt(r[k])+' s':'—')+'</strong>'+esc(r?.experiment)+'</article>';
$('scope').textContent=data.length?data[0].task_id+' · '+data[0].model:'No records';
$('stats').innerHTML='<article>Accepted / graded<strong>'+accepted.length+' / '+graded.length+'</strong>'+(rows.length-graded.length)+' outside grading</article>'+card('Fastest accepted generation',fastest('agent_seconds'),'agent_seconds')+card('Fastest accepted total',fastest('combined_seconds'),'combined_seconds');
$('nav').innerHTML=['Elapsed time','Input tokens','Output tokens','Tools'].map((s,i)=>'<button aria-pressed="'+(metric===i)+'" onclick="metric='+i+';draw()">'+s+'</button>').join('')+'<select aria-label="Attempts" onchange="all=this.selectedIndex===1;pick=0;draw()"><option>Original seven</option><option '+(all?'selected':'')+'>All matching attempts</option></select>';
$('legend').innerHTML=['<span style="color:#098776">■ Generation</span> &nbsp; <span style="color:#5375ad">■ Evaluation</span> · seconds · * generation only','Reported input, including any cache usage counted by the adapter','Reported output across model calls','Native starts for 21 and 23, scoped attempts for other lanes'][metric]+' · Select a row for evidence';
const key=['agent_seconds','input_tokens','output_tokens','tool_attempts'][metric], val=r=>metric?r[key]:r.combined_seconds??r[key], max=Math.max(1,...rows.map(r=>val(r)||0));
$('chart').innerHTML=rows.map((r,i)=>'<button class="line '+(pick===i?'active':'')+'" onclick="pick='+i+';draw()"><span>'+esc(r.experiment)+'</span><span class="track"><i style="width:'+100*(Number(r[key])||0)/max+'%"></i><i style="width:'+100*(metric?0:Number(r.evaluation_seconds)||0)/max+'%"></i></span><b>'+fmt(val(r))+(!metric&&r.combined_seconds==null&&r.agent_seconds!=null?' *':'')+'</b><em class="'+(r.acceptance==='PASS'?'ok':'')+'">'+esc(r.acceptance)+'</em></button>').join('');
const r=rows[pick];$('detail').innerHTML=r?'<b>'+esc(r.experiment)+'</b> · '+esc(r.source)+' · '+esc(r.execution_status)+' · Gates '+esc(r.gates)+'<br>Generation '+fmt(r.agent_seconds)+' s · Evaluation '+fmt(r.evaluation_seconds)+' s · First write '+fmt(r.first_write_seconds)+' s · Repairs '+fmt(r.repairs)+'<br>Artifact '+esc(r.artifact_status)+' · Evaluator / repeat '+esc(r.evaluator_repeat)+'<br><code>'+esc(r.run_id)+'</code><br>Linked traces '+esc(r.trace_ids.join(', ')||'—'):'No rows in this view';
}draw()
</script></html>"""
