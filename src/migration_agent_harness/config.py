"""Explicit live initialization. Nothing cloud-related runs on import."""
import asyncio
import math
import os
import sys
from pathlib import Path
from urllib.parse import urlparse
from importlib.metadata import version
from contextlib import asynccontextmanager
from .agents.maf import MAFAdapter
from .agents.copilot import CopilotAdapter


def find_root(start=None):
    p=Path(start or Path.cwd()).resolve()
    for parent in (p,*p.parents):
        if (parent/'pyproject.toml').is_file() and (parent/'benchmarks/golden').is_dir():
            return parent
    raise RuntimeError('Run from the migration-agent-harness repository')


def prepare_environment(root):
    import truststore
    truststore.inject_into_ssl()
    from dotenv import load_dotenv
    load_dotenv(Path(root)/'.env',override=False)


def live_config():
    endpoint=os.environ['FOUNDRY_PROJECT_ENDPOINT'].rstrip('/')
    model=os.environ['FOUNDRY_MODEL']
    host=urlparse(endpoint).hostname
    if not host or not host.endswith('.services.ai.azure.com') or urlparse(endpoint).scheme!='https' or model.lower()=='auto' or 'router' in model.lower():
        raise ValueError('Expected HTTPS Foundry project endpoint and non-router model')
    resource=host.split('.')[0]
    byok=os.getenv('FOUNDRY_BYOK_BASE_URL',f'https://{resource}.openai.azure.com/openai/v1/').rstrip('/')+'/'
    u=urlparse(byok)
    if u.scheme!='https' or u.hostname not in {host,f'{resource}.openai.azure.com'} or u.path!='/openai/v1/' or u.query or u.fragment or u.username or u.port not in (None,443):
        raise ValueError('Use same-resource OpenAI v1 endpoint')
    given=('BENCH_INPUT_USD_PER_M' in os.environ,'BENCH_OUTPUT_USD_PER_M' in os.environ)
    if given[0]!=given[1]:raise ValueError('Set both model rates or neither')
    a,b=(float(os.environ['BENCH_INPUT_USD_PER_M']),float(os.environ['BENCH_OUTPUT_USD_PER_M'])) if all(given) else (1.75,14.0)
    if not all(math.isfinite(x) and x>=0 for x in (a,b)):raise ValueError('Invalid rates')
    versions={p:version(p) for p in ('agent-framework-core','agent-framework-foundry','microsoft-copilot-sdk','azure-identity')}
    expected={'agent-framework-core':'1.26.0','agent-framework-foundry':'1.16.2','microsoft-copilot-sdk':'2.0.5'}
    for p,v in expected.items():
        if versions[p]!=v:raise ValueError(f'{p}: expected {v}, found {versions[p]}')
    return dict(endpoint=endpoint,model=model,byok_url=byok,project_host=host,byok_host=u.hostname,sdk_versions=versions,input_rate=a,output_rate=b,rate_label=os.getenv('BENCH_RATE_LABEL','User-supplied model-rate scenario (not billed cost)' if all(given) else 'Illustrative GPT-5.2 rates (not Azure billed cost)'))


@asynccontextmanager
async def live_adapters(cfg):
    runtime=Path(os.getenv('COPILOT_CLI_EXTRACT_DIR') or (Path(sys.executable).parent.parent/'copilot-runtime'/'1.0.118'))
    if not runtime.is_dir() or not list(runtime.rglob('runtime.node')):
        raise RuntimeError(f'Existing native runtime 1.0.118 not found: {runtime}. Follow notebook 14 setup.')
    os.environ['COPILOT_CLI_EXTRACT_DIR']=str(runtime)
    from azure.identity import AzureCliCredential
    from agent_framework.foundry import FoundryChatClient
    from copilot import CopilotClient
    from copilot.rpc import PermissionDecisionReject
    credential=AzureCliCredential()
    copilot=None
    try:
        maf=FoundryChatClient(project_endpoint=cfg['endpoint'],model=cfg['model'],credential=credential)
        async def bearer(_args):
            token=await asyncio.to_thread(credential.get_token,'https://ai.azure.com/.default')
            return token.token
        def deny_permission(request,invocation):
            return PermissionDecisionReject(feedback='No ambient repository, shell or external actions in this benchmark.')
        copilot=CopilotClient(mode='coding-agent')
        await copilot.start()
        yield MAFAdapter(maf),CopilotAdapter(copilot,cfg['model'],cfg['byok_url'],bearer,deny_permission)
    finally:
        try:
            if copilot is not None:await copilot.stop()
        finally:credential.close()
