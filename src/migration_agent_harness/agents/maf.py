import json
from .common import BASE, REPAIR, normalize, task_prompt
from ..benchmarking.economics import maf_usage

class MAFAdapter:
    def __init__(self, client):
        self.client=client
    async def generate(self,prompt,instructions,trace):
        from agent_framework import Agent
        agent=Agent(client=self.client,name='ComparativeMigrationAgent',instructions=instructions)
        trace['model_invocations']+=1
        response=await agent.run(prompt)
        trace['usage'].append(maf_usage(response))
        return normalize(response.text)
    async def __call__(self,task,checker,trace,repair=False):
        candidate=await self.generate(task_prompt(task),BASE,trace)
        trace['candidate']=candidate
        if not repair:return
        for attempt in range(checker.max_checks):
            feedback=await checker.check(candidate)
            if feedback['status']=='ERROR':raise RuntimeError('Development evaluator infrastructure error')
            if feedback['status']=='PASS' or attempt==checker.max_checks-1:break
            prompt=task_prompt(task)+'\nPrevious candidate:\n'+candidate+'\nDevelopment check:\n'+json.dumps(feedback)
            candidate=await self.generate(prompt,BASE+'\n'+REPAIR,trace)
            trace['candidate']=candidate
