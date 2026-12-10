import json, tempfile
from .common import BASE, COPILOT_REPAIR, task_prompt, normalize
from ..benchmarking.economics import usage_record

def collect_event(trace,event):
    kind=getattr(event.type,'value',str(event.type))
    trace['event_counts'][kind]=trace['event_counts'].get(kind,0)+1
    if len(trace['events'])<200:
        trace['events'].append(kind)
    if kind=='assistant.usage':
        d=event.data
        trace['usage'].append(usage_record(getattr(d,'input_tokens',None),getattr(d,'output_tokens',None),getattr(d,'model',None),getattr(d,'cache_read_tokens',None)))
        trace['model_invocations']+=1  # observed usage events, not a provider invoice
    if kind=='session.error':
        trace['runtime_error_event']=True


def make_check_tool(checker):
    from copilot import define_tool
    from pydantic import BaseModel, Field
    class CheckParams(BaseModel):
        candidate: str = Field(description='Complete proposed Python source code')
    @define_tool(name='check_migration',description='Check candidate using the development test only',skip_permission=True,defer='never')
    async def check_migration(params: CheckParams) -> str:
        return json.dumps(await checker.check(params.candidate))
    return check_migration

class CopilotAdapter:
    def __init__(self,client,model,byok_url,bearer,deny_permission):
        self.client,self.model,self.byok_url,self.bearer,self.deny_permission=client,model,byok_url,bearer,deny_permission
    def options(self,workspace,checker,repair):
        opts=dict(model=self.model,working_directory=workspace,
                  permissions={'on_request':self.deny_permission},
                  github={'capi':{'enabled':False}},
                  inference={'default_provider':'byok','providers':[{'name':'byok','type':'openai',
                      'base_url':self.byok_url,'wire_api':'responses','bearer_token_provider':self.bearer}]},
                  system_message={'mode':'append','content':BASE+('\n'+COPILOT_REPAIR if repair else '\nDo not use tools.')},
                  events={'streaming':True},
                  state={'enable_cross_session_store':False,'memory':{'enabled':False}},
                  tools={'available_tools':[]})
        if repair:
            opts['tools']={'available_tools':['check_migration'],'definitions':[make_check_tool(checker)]}
        return opts
    async def __call__(self,task,checker,trace,repair=False):
        with tempfile.TemporaryDirectory(prefix='migration-compare-') as scratch:
            async with await self.client.create_session(**self.options(scratch,checker,repair)) as session:
                unsub=session.on(lambda event:collect_event(trace,event))
                try:
                    response=await session.send_and_wait(task_prompt(task))
                    content=getattr(getattr(response,'data',None),'content',None)
                    if not isinstance(content,str):raise RuntimeError('No final assistant message')
                    trace['candidate']=normalize(content)
                    if trace.get('runtime_error_event'):raise RuntimeError('Session error event observed')
                finally:
                    unsub()
