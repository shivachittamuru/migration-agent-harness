import ast, copy, json, re
from pathlib import Path
from ..contracts import FunctionCase
from ..benchmarking.persistence import checked_manifest, sha, canonical_json, read_json

def split_tests(tests):
    tree = ast.parse(tests)
    checks = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'check']
    calls = [x for x in tree.body if isinstance(x, ast.Expr) and isinstance(x.value, ast.Call)
             and isinstance(x.value.func, ast.Name) and x.value.func.id == 'check']
    if len(checks) != 1 or len(calls) != 1:
        raise ValueError('unfamiliar check structure')
    check = checks[0]
    direct = [j for j, x in enumerate(check.body) if isinstance(x, ast.Assert)]
    if not direct or sum(isinstance(x, ast.Assert) for x in ast.walk(check)) < 2:
        raise ValueError('no separable assertions')
    # Expose up to one third of direct assertions, at most three. Keep the rest hidden.
    take = min(3, max(1, len(direct)//3))
    chosen = direct[:take]
    cut = chosen[-1]
    if any(isinstance(x, ast.Assert) for stmt in tree.body if stmt is not check for x in ast.walk(stmt)):
        raise ValueError('assertions outside check are not separable')
    if any(isinstance(x, ast.Assert) for j,stmt in enumerate(check.body[:cut+1]) if j not in chosen for x in ast.walk(stmt)):
        raise ValueError('nested assertions in development prefix')
    dev, hidden = copy.deepcopy(tree), copy.deepcopy(tree)
    dev_check = next(x for x in dev.body if isinstance(x, ast.FunctionDef) and x.name == 'check')
    hidden_check = next(x for x in hidden.body if isinstance(x, ast.FunctionDef) and x.name == 'check')
    dev_check.body = dev_check.body[:cut+1]
    # Use pass instead of removing setup or changing block structure.
    for j in chosen:
        hidden_check.body[j] = ast.Pass()
    return ast.unparse(ast.fix_missing_locations(dev)), ast.unparse(ast.fix_missing_locations(hidden))


class HumanEvalX:
    """Loads pinned original data and existing qualification evidence, no reselection."""
    def __init__(self,root,*,local_only=True):
        from huggingface_hub import hf_hub_download
        self.root=Path(root)
        self.parent=checked_manifest(self.root/'benchmarks/golden/hex-java-python-v1.json')
        self.challenge=checked_manifest(self.root/'benchmarks/golden/hex-java-python-challenge-v1.json')
        if self.challenge['parent_fingerprint']!=self.parent['fingerprint'] or self.challenge['revision']!=self.parent['dataset_revision'] or self.challenge['dataset_id']!=self.parent['dataset_id']:
            raise ValueError('Challenge provenance mismatch')
        self.records={r['problem_id']:r for r in self.parent['tasks']}
        self.selected={r['problem_id']:r for r in self.challenge['tasks']}
        if len(self.selected)!=80 or any(self.records[i]['split']!='reserve' for i in self.selected):raise ValueError('Unexpected challenge set')
        def load(language):
            path=hf_hub_download(self.parent['dataset_id'],f'data/{language}/data/humaneval.jsonl',repo_type='dataset',revision=self.parent['dataset_revision'],local_files_only=local_only)
            with open(path,encoding='utf-8') as f:
                rows=[json.loads(line) for line in f if line.strip()]
            out={r['task_id'].rsplit('/',1)[-1]:r for r in rows}
            if len(out)!=len(rows) or set(out)!=set(self.records):raise ValueError('Dataset identities mismatch')
            return out
        self.java,self.python=load('java'),load('python')
    def case(self,i):
        j,p,r=self.java[i],self.python[i],self.records[i]
        task={'task_id':f'hex-java-python-{i}','source_language':'java','target_language':'python','source_code':j['declaration']+'\n'+j['canonical_solution'],'target_declaration':p['declaration']}
        reference=p['declaration']+'\n'+p['canonical_solution']; tests=p['test']
        if j['task_id']!=r['source_task_id'] or p['task_id']!=r['target_task_id']:raise ValueError('Task ID mismatch')
        for key,value in [('source_sha256',task['source_code']),('target_declaration_sha256',task['target_declaration']),('reference_sha256',reference),('tests_sha256',tests)]:
            if sha(value)!=r[key]:raise ValueError(f'{i}: {key} mismatch')
        dev,hidden=split_tests(tests)
        if i in self.selected:
            selected=self.selected[i]
            for key,value in [('dev_sha256',dev),('hidden_sha256',hidden),('source_sha256',task['source_code']),('tests_sha256',tests)]:
                if sha(value)!=selected[key]:raise ValueError('Challenge task mismatch')
        elif r['split'] not in ('smoke','working_dev'):
            raise ValueError('Only qualified challenge or smoke/development tasks allowed')
        features={'control_flow':len(re.findall(r'\b(?:if|else|for|while|switch|case)\b',task['source_code'])),'collections':len(re.findall(r'\b(?:List|Map|Set|ArrayList|HashMap|HashSet|Arrays|Collections)\b',task['source_code'])),'semantic_risk':len(re.findall(r'(?<!/)/(?!/)|%|\b(?:substring|charAt|Math|equals|compareTo|parseInt)\b',task['source_code']))}
        score=r['source_lines']+3*len(r['tags'])+2*min(features['control_flow'],8)+min(features['collections'],6)+2*min(features['semantic_risk'],5)
        return FunctionCase(i,task,dev,hidden,tests,reference,score,tuple(r['tags']))
    def verify_qualification(self,case,image_id):
        key=sha(canonical_json({'dataset':self.parent['fingerprint'],'image':image_id,'selection':'complexity-v1','test_split':'direct-assert-prefix-v1','evaluator':'docker-v1','target':80}))
        if key!=self.challenge['qualification_key']:raise ValueError('Docker image differs from qualification; do not silently reuse')
        q=read_json(self.root/'artifacts/comparative-qualification'/key[:16]/(case.problem_id+'.json'))
        if q['problem_id']!=case.problem_id or not q['qualified'] or q['dev_sha256']!=sha(case.development) or q['hidden_sha256']!=sha(case.hidden) or set(q['checks'])!={'original','dev','hidden'} or any(v['status']!='PASS' for v in q['checks'].values()):
            raise ValueError('Qualification evidence not valid')
