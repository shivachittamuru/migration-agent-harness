"""Optional metadata-only tracing, independent of the global OTel provider.

No framework autoinstrumentation, no cloud calls at import. Local records remain
canonical. This module never reads prompts, command output, source or credentials
for attributes. Future adapters can create live spans with the explicit API.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import json, math, re
from contextvars import ContextVar
from opentelemetry import trace
from .contracts import GATES, new_id

AGENTS = {'maf-native-v2':'sanka-maf-native-v2', 'maf-workflow-v2':'sanka-maf-workflow-v2',
          'maf':'sanka-maf', 'copilot':'sanka-copilot', 'hybrid':'sanka-hybrid',
          'copilot-native':'sanka-copilot-native', 'maf-native':'sanka-maf-native',
          'hybrid-native':'sanka-hybrid-native', 'smoke':'sanka-observability-smoke'}
KINDS = {'live','synthetic','historical','regrade'}
STAGES = {'plan','execute','review','revise','setup','validate','repair','freeze','prepare'}
OPERATIONS = {'list','read','write','check','search','edit','terminal','test','other'}
STATUSES = {'OK','DENIED','ERROR','COMPLETED','TIMEOUT','LIMIT_REACHED','CANCELLED','PASS','FAIL','NOT_EVALUATED','PRESENT','PARTIAL','EMPTY','INTEGRITY_ERROR','UNFROZEN','UNKNOWN_OR_EMPTY','INTERRUPTED_OR_UNKNOWN'}
ID_RE = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9._:-]{0,159}\Z')
COUNTERS = ('input_tokens','output_tokens','cache_read_tokens','cache_write_tokens','reasoning_tokens')

def ident(x):
    return x if isinstance(x,str) and ID_RE.fullmatch(x) else None

def number(x):
    return x if type(x) in (float,int) and math.isfinite(x) and x>=0 else None

def attrs(**kw):
    return {k.replace('__','.'):v for k,v in kw.items() if v is not None}

def status(x): return x if isinstance(x,str) and x in STATUSES else 'UNKNOWN'
def stage(x): return x if isinstance(x,str) and x in STAGES else 'other'
def operation(x): return x if isinstance(x,str) and x in OPERATIONS else 'other'

def safe_usage(data):
    data = data if isinstance(data,dict) else {}
    return {f'migration.reported.{k}':data[k] for k in COUNTERS if type(data.get(k)) is int and data[k]>=0}

def utc_ns(value):
    try:
        t=datetime.fromisoformat(value.replace('Z','+00:00'))
        return int(t.timestamp()*1e9) if t.tzinfo else None
    except (ValueError,TypeError,AttributeError,OverflowError): return None

class Observability:
    """One explicit provider per notebook session. Use close() at the end.

    Local in-memory spans are for a small development run, not production storage.
    Only caller-authorized metadata is sent to the cloud. No global provider changes.
    """
    def __init__(self, *, connection_string=None, credential=None, harness_only=False):
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor, BatchSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        self.provider=TracerProvider(resource=Resource.create({'service.name':'sanka-migration-harness'}))
        if connection_string:
            if not isinstance(trace.get_tracer_provider(), TracerProvider):
                trace.set_tracer_provider(self.provider)
        self.memory=InMemorySpanExporter()
        self.provider.add_span_processor(SimpleSpanProcessor(self.memory))
        self.cloud_enabled=False
        self.cloud_setup_error=None
        if connection_string:
            try:
                from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter
                kw={'disable_offline_storage':True}
                if credential is not None: kw['credential']=credential
                exporter=AzureMonitorTraceExporter.from_connection_string(connection_string,**kw)
                # Workflow runtimes can emit additional spans through the global provider.
                # Only our explicit, metadata-only instrumentation is approved for 22A/B.
                class HarnessProcessor(BatchSpanProcessor):
                    def on_end(self, span):
                        if getattr(span.instrumentation_scope, "name", None) == "sanka_harness.observability":
                            super().on_end(span)

                processor = HarnessProcessor if harness_only else BatchSpanProcessor
                self.provider.add_span_processor(processor(exporter))
                self.cloud_enabled=True
            except Exception as exc:
                self.cloud_setup_error=type(exc).__name__
        self.tracer=self.provider.get_tracer('sanka_harness.observability','1.0')
        self.closed=False
        self.errors=[]
        self._context=ContextVar("sanka_trace_context", default={})
        self._generation_contexts={}
    def flush(self):
        # SDK flush completion is not proof of successful ingestion.
        try: return self.provider.force_flush(timeout_millis=15000)
        except Exception as exc:
            self.errors.append({"operation":"flush","error_type":type(exc).__name__}); return False
    def close(self):
        if not self.closed:
            try: self.provider.shutdown()
            except Exception as exc: self.errors.append({"operation":"shutdown","error_type":type(exc).__name__})
            finally: self.closed=True
    def spans(self): return self.memory.get_finished_spans()
    def rows(self):
        return [{'name':s.name,'trace_id':f'{s.context.trace_id:032x}', 'span_id':f'{s.context.span_id:016x}',
                 'parent_id':f'{s.parent.span_id:016x}' if s.parent else None,
                 'duration_ms':round((s.end_time-s.start_time)/1e6,3),'attributes':dict(s.attributes or {})} for s in self.spans()]
    def common(self, *, run_id, task_id, architecture, kind):
        if kind not in KINDS: raise ValueError('Invalid trace kind')
        agent=AGENTS.get(architecture)
        return attrs(migration__run_id=ident(run_id),migration__task_id=ident(task_id),
                     migration__architecture=ident(architecture),migration__trace_kind=kind,
                     migration__agent_id=agent,
                     gen_ai__agent__id=agent if kind in ("live","synthetic") else None,
                     gen_ai__agent__name=agent if kind in ("live","synthetic") else None)
    @contextmanager
    def root(self, *, run_id, task_id, architecture, kind='live', model=None):
        from opentelemetry.context import Context
        from opentelemetry.trace import Status, StatusCode
        data=self.common(run_id=run_id,task_id=task_id,architecture=architecture,kind=kind)
        if kind in ('live','synthetic'):
            data['gen_ai.operation.name']='invoke_agent'
            name='invoke_agent '+(AGENTS.get(architecture) or 'sanka')
        else: name='migration.'+kind
        if ident(model): data['gen_ai.request.model']=model
        with self.tracer.start_as_current_span(name,context=Context(),attributes=data,
                record_exception=False,set_status_on_exception=False) as s:
            token=self._context.set(data)
            try: yield s
            except BaseException as exc:
                s.set_attribute('error.type',type(exc).__name__); s.set_status(Status(StatusCode.ERROR)); raise
            finally: self._context.reset(token)
    @contextmanager
    def step(self, name, *, stage_name=None, operation_name=None):
        """Live adapter span; name is restricted, no raw tool args or output."""
        from opentelemetry.trace import Status, StatusCode
        allowed={'migration.stage','migration.tool','migration.model','migration.test','migration.freeze','migration.evaluate','migration.sandbox'}
        if name not in allowed: raise ValueError('Unknown step name')
        data={k:v for k,v in self._context.get().items() if k!='gen_ai.operation.name'}
        data.update(attrs(migration__stage=stage(stage_name) if stage_name else None,
                migration__operation=operation(operation_name) if operation_name else None))
        with self.tracer.start_as_current_span(name,attributes=data,record_exception=False,set_status_on_exception=False) as s:
            try: yield s
            except BaseException as exc:
                s.set_attribute('error.type',type(exc).__name__); s.set_status(Status(StatusCode.ERROR)); raise
    def result(self, span, record):
        for key in ('execution_status','artifact_status','acceptance'):
            if key in record: span.set_attribute('migration.'+key,status(record[key]))
        for key in ('candidate_digest','evaluation_id'):
            if ident(record.get(key)): span.set_attribute('migration.'+key,record[key])
        for key in ('agent_seconds','evaluation_seconds','tool_attempts','denied_attempts','estimated_model_usd'):
            if number(record.get(key)) is not None: span.set_attribute('migration.'+key,record[key])
        usage=record.get('usage') or {}
        if isinstance(usage,dict):
            span.set_attributes(safe_usage(usage.get('reported_totals')))
            if type(usage.get('coverage_confirmed')) is bool: span.set_attribute('migration.usage_coverage_confirmed',usage['coverage_confirmed'])
        gates=record.get('hard_gates') or {}
        if isinstance(gates,dict):
            for key in GATES:
                if type(gates.get(key)) is bool: span.set_attribute('migration.gate.'+key,gates[key])
        for key in ('preflight_seconds','transport_seconds','evaluation_seconds','postflight_seconds','total_evaluation_attempt_seconds'):
            v=(record.get('timings') or {}).get(key)
            if number(v) is not None: span.set_attribute('migration.timing.'+key,v)
    def native_tool_starter(self):
        """Bind the parent before the SDK dispatches events from its own context."""
        from opentelemetry.context import get_current
        parent=get_current()
        data={k:v for k,v in self._context.get().items() if k!='gen_ai.operation.name'}
        def start(name):
            return self.tracer.start_span('migration.tool', context=parent,
                                          attributes={**data, 'migration.operation':operation(name)})
        return start

    def journal(self, span, path):
        """Attach recorded events, not fabricated model spans or durations."""
        path=Path(path)
        if not path.is_file(): return 0
        count=0
        with path.open(encoding='utf-8') as f:
            for line in f:
                try: r=json.loads(line)
                except ValueError: continue
                if not isinstance(r,dict): continue
                event=r.get('event')
                if event not in ('generation.started','generation.stopped','stage.started','stage.finished',
                                 'tool.attempt','artifact.native_handoff','copilot.sandbox_started',
                                 'copilot.sandbox_stopped','copilot.tool_started','copilot.tool_finished',
                                 'copilot.permission','copilot.session_error','copilot.provider_request','copilot.provider_response',
                                 'copilot.provider_usage','copilot.broker_rejected','copilot.native_counts',
                                 'copilot.tool_incomplete','copilot.development_started',
                                 'copilot.development_finished','copilot.development_repair'): continue
                data=attrs(migration__stage=stage(r.get('stage')) if 'stage' in r else None,
                    migration__operation=operation(r.get('operation')) if 'operation' in r else None,
                    migration__status=status(r.get('status')) if 'status' in r else None,
                    migration__elapsed_seconds=number(r.get('elapsed_seconds')),
                    migration__duration_seconds=number(r.get('seconds')),
                    migration__sequence=number(r.get('sequence')))
                if event in ('copilot.provider_response','copilot.broker_rejected'):
                    data.update(attrs(migration__http_status=number(r.get('status_code'))))
                if event == 'copilot.provider_request':
                    data.update(attrs(migration__request_number=number(r.get('request_number'))))
                if event == 'copilot.development_repair':
                    data.update(attrs(migration__repair_attempt=number(r.get('attempt'))))
                if event == 'copilot.development_finished':
                    from .development import CHECK_CODES
                    code = r.get('check_code')
                    if isinstance(code,str) and code in CHECK_CODES | {'infrastructure'}:
                        data['migration.check_code'] = code
                if event == 'copilot.provider_usage':
                    data.update(safe_usage({'input_tokens':r.get('input_tokens'),
                        'output_tokens':r.get('output_tokens'), 'cache_read_tokens':r.get('cache_read_input_tokens'),
                        'cache_write_tokens':r.get('cache_creation_input_tokens')}))
                    if type(r.get('stream_complete')) is bool:
                        data['migration.stream_complete'] = r['stream_complete']
                if event == 'copilot.native_counts':
                    for op in OPERATIONS:
                        if number(r.get(op)) is not None:
                            data['migration.native_count.'+op] = r[op]
                ts=utc_ns(r.get('recorded_utc'))
                span.add_event(event,attributes=data,timestamp=ts)
                count+=1
        return count
    async def generate(self, run, adapter, *, kind="live", **kwargs):
        from .runner import run_generation
        if kind not in ('live','synthetic') or (kind=='synthetic' and run.architecture!='smoke'):
            raise ValueError('Synthetic generation requires the smoke architecture')
        with self.root(run_id=run.run_id,task_id=run.task.task_id,architecture=run.architecture,kind=kind,
                       model=run.policy.model if kind=='live' else None) as s:
            self._generation_contexts[run.run_id]=s.get_span_context()
            try:
                result=await run_generation(run,adapter,**kwargs)
                self._safe_result(s,result.record)
                return result
            finally:
                try: self.journal(s,run.root/'events.jsonl')
                except Exception as exc: self.errors.append({'operation':'journal','error_type':type(exc).__name__})
    def _safe_result(self,s,record):
        from opentelemetry.trace import Status, StatusCode
        try:
            self.result(s,record)
            if record.get('execution_status') in ('TIMEOUT','ERROR','CANCELLED','LIMIT_REACHED') or record.get('acceptance')=='ERROR':
                s.set_status(Status(StatusCode.ERROR))
        except Exception as exc: self.errors.append({'operation':'result','error_type':type(exc).__name__})
    def evaluate(self, env, task, candidate, evidence_root, *, generation_id, architecture, kind='live', **kwargs):
        from .evaluator import evaluate_candidate
        # Separate trace when called independently; run_id joins it to generation.
        # Regrades never impersonate a fresh agent invocation.
        trace_kind='regrade' if kind=='regrade' else 'live'
        common=self.common(run_id=generation_id,task_id=task.task_id,architecture=architecture,kind=trace_kind)
        from opentelemetry.context import Context
        from opentelemetry.trace import Link, Status, StatusCode
        previous=self._generation_contexts.get(generation_id) if kind=='live' else None
        links=[Link(previous)] if previous and previous.is_valid else []
        with self.tracer.start_as_current_span('migration.evaluate',context=Context(),links=links,attributes=common,
                record_exception=False,set_status_on_exception=False) as s:
            try:
                result=evaluate_candidate(env,task,candidate,evidence_root,generation_id=generation_id,**kwargs)
                self._safe_result(s,result)
                return result
            except BaseException as exc:
                s.set_attribute('error.type',type(exc).__name__); s.set_status(Status(StatusCode.ERROR)); raise
    def history(self, record):
        """Summary trace published now, not a replay of exact historical latency.
        Tool log events include recorded relative gaps only; content/path omitted.
        """
        with self.root(run_id=record['run_id'],task_id=record.get('task_id'),architecture=record['architecture'],kind='historical') as s:
            self.result(s,record)
            s.set_attributes(safe_usage({'input_tokens':record.get('input_tokens'),'output_tokens':record.get('output_tokens')}))
            path=Path(record['run_dir'])/'tool-log.json'
            if path.is_file():
                try: rows=json.loads(path.read_text(encoding='utf-8'))
                except (OSError,ValueError): rows=[]
                first=None
                for i,r in enumerate(rows if isinstance(rows,list) else []):
                    if not isinstance(r,dict): continue
                    t=utc_ns(r.get('utc'))
                    if first is None and t is not None: first=t
                    s.add_event('historical.tool.attempt',attributes=attrs(migration__sequence=i+1,
                        migration__operation=operation(r.get('operation')),migration__status=status(r.get('status')),
                        migration__relative_seconds=round((t-first)/1e9,6) if first is not None and t is not None and t>=first else None))
            return f'{s.get_span_context().trace_id:032x}'


def write_demo_report(path, history, traces):
    """Portable metadata-only HTML fallback, generated from recorded data."""
    from html import escape
    def e(x): return escape('—' if x is None else str(x),quote=True)
    def table(headers, rows):
        return '<table><thead><tr>'+''.join('<th>'+e(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
    hist=table(['Architecture','Generation ID','Execution','Acceptance','Agent s','Eval s','Reported input','Reported output'],
        [[ident(r.get('architecture')),ident(r.get('run_id')),status(r.get('execution_status')),status(r.get('acceptance')),number(r.get('agent_seconds')),number(r.get('evaluation_seconds')),number(r.get('input_tokens')),number(r.get('output_tokens'))] for r in history])
    rows=[]
    for s in traces:
        a=s.get('attributes',{})
        rows.append([s.get('name'),a.get('migration.trace_kind'),a.get('migration.architecture'),a.get('migration.run_id'),s.get('duration_ms'),a.get('migration.execution_status'),a.get('migration.acceptance'),s.get('trace_id')])
    span_table=table(['Span','Kind','Architecture','Run','Duration ms','Execution','Acceptance','Trace ID'],rows)
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sanka migration observability</title><style>body{font:15px system-ui,sans-serif;max-width:1200px;margin:36px auto;padding:0 20px;color:#172033;background:#f8fafc}h1{font-size:28px}h2{margin-top:32px;font-size:20px}table{border-collapse:collapse;width:100%;background:white;font-size:13px}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce2ea;overflow-wrap:anywhere}th{background:#e8eef6}.note{color:#536174;line-height:1.5}.scroll{overflow-x:auto}</style><h1>Migration observability — development evidence</h1><p class="note">Historical SDK usage is not provider-verified billing. Synthetic smoke operations are not successful migrations. A regrade is not a new generation. Missing observations remain unknown.</p><h2>Retained generation attempts</h2><div class="scroll">'''+hist+'''</div><h2>Spans emitted in this session</h2><p class="note">Historical summary span duration is publication time, not historical agent execution. Join generation and evaluation by run ID; inspect the trace ID in Application Insights if exported.</p><div class="scroll">'''+span_table+'</div></html>'
    Path(path).write_text(html,encoding='utf-8')
