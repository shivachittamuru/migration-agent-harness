import hashlib, json, os, re, uuid
from pathlib import Path
def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

# def atomic_json(path, value):
#     path.parent.mkdir(parents=True, exist_ok=True)
#     tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
#     tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
#     os.replace(tmp, path)

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Short temporary filename to avoid Windows path limits.
    tmp = path.parent / f".{uuid.uuid4().hex[:8]}.tmp"

    try:
        tmp.write_text(
            json.dumps(
                value,
                indent=2,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n",
            encoding="utf-8"
        )

        os.replace(tmp, path)

    finally:
        if tmp.exists():
            tmp.unlink()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def checked_manifest(path):
    value = read_json(path)
    if sha(canonical_json({k:v for k,v in value.items() if k!='fingerprint'})) != value['fingerprint']:
        raise ValueError(f'Manifest fingerprint mismatch: {path}')
    return value

def component(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',value):
        raise ValueError('Invalid path component')
    return value

class RunStore:
    """One immutable configuration per run. Single writer process only."""
    def __init__(self, directory, config=None):
        self.directory=Path(directory)
        path=self.directory/'config.json'
        if config is None:
            config=read_json(path)
        self.config=json.loads(canonical_json(config))
        self.hash=sha(canonical_json(self.config))
        if path.exists():
            if read_json(path)!=self.config: raise ValueError('Configuration mismatch')
        else:
            atomic_json(path,self.config)
    def path(self,phase,arm,i):
        return self.directory/component(phase)/component(arm)/(component(i)+'.json')
    def read(self,phase,arm,i):
        path=self.path(phase,arm,i)
        if not path.exists(): return None
        row=read_json(path)
        if (row['phase'],row['arm'],row['problem_id'],row['config_hash'])!=(phase,arm,i,self.hash):
            raise ValueError(f'Record identity/config mismatch: {path}')
        return row
    def save(self,row):
        row={**row,'config_hash':self.hash}
        atomic_json(self.path(row['phase'],row['arm'],row['problem_id']),row)
        return row
    def archive(self,row):
        path=self.directory/'diagnostic-history'/component(row['phase'])/component(row['arm'])/(component(row['problem_id'])+'-'+uuid.uuid4().hex+'.json')
        atomic_json(path,row)
    def rows(self,phase,ids,arms):
        return [r for a in arms for i in ids if (r:=self.read(phase,a,i)) is not None]
