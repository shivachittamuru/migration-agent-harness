import ast, json, shutil, subprocess, time, uuid

RUNNER = """
import json, sys, traceback
payload = json.load(sys.stdin)
namespace = {"__name__": "__main__"}
try:
    exec(compile(payload["candidate"], "candidate.py", "exec"), namespace)
    exec(compile(payload["tests"], "benchmark_tests.py", "exec"), namespace)
except BaseException:
    traceback.print_exc()
    sys.exit(1)
print("HARNESS_TESTS_COMPLETED")
"""
limits = ["--network=none", "--read-only", "--user=65534:65534",
          "--cap-drop=ALL", "--security-opt=no-new-privileges",
          "--memory=256m", "--cpus=1", "--pids-limit=32", "--log-driver=none"]


def docker(*args,timeout=60):
    return subprocess.run(['docker',*args],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)

def require_ok(result):
    if result.returncode:raise RuntimeError(result.stderr or result.stdout)
    return result.stdout.strip()

class DockerEvaluator:
    def __init__(self,image_id,timeout=15):
        self.image_id,self.timeout=image_id,timeout
    @classmethod
    def from_local_image(cls,tag='python:3.12-slim',timeout=15):
        if not shutil.which('docker'):raise RuntimeError('Docker CLI unavailable')
        if require_ok(docker('info','--format','{{.OSType}}'))!='linux':raise RuntimeError('Linux containers required')
        # Do not pull anything automatically: preserve existing image identity.
        image_id=require_ok(docker('image','inspect',tag,'--format','{{.Id}}'))
        return cls(image_id,timeout)
    def container_command(self,name):
        return ['docker','run','--rm','--name',name,'-i','--pull=never',*limits,self.image_id,'python','-I','-B','-c',RUNNER]
    def execute(self,candidate,tests):
        name = f"golden-eval-{uuid.uuid4().hex}"
        try:
            return subprocess.run(self.container_command(name),
                                  input=json.dumps({"candidate": candidate, "tests": tests}),
                                  capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=self.timeout)
        except subprocess.TimeoutExpired:
            try:
                cleanup = docker("rm", "-f", name, timeout=10)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError("Timeout cleanup failed") from exc
            if cleanup.returncode and "No such container" not in cleanup.stderr:
                raise RuntimeError("Timeout cleanup failed")
            raise

    def evaluate(self,candidate,tests):
        start = time.perf_counter()
        def verdict(status, reason, output=""):
            return {"status": status, "reason": reason, "output": output[-4000:],
                    "seconds": round(time.perf_counter()-start, 3)}
        try:
            ast.parse(candidate)
        except SyntaxError as exc:
            return verdict("FAIL", "syntax_error", str(exc))
        try:
            p = self.execute(candidate, tests)
        except subprocess.TimeoutExpired:
            return verdict("FAIL", "execution_timeout")
        except (OSError, RuntimeError) as exc:
            return verdict("ERROR", "infrastructure_error", str(exc))
        output = p.stdout + "\n" + p.stderr
        if p.returncode == 0 and p.stdout.strip().endswith("HARNESS_TESTS_COMPLETED"):
            return verdict("PASS", "benchmark_tests_completed", output)
        if p.returncode == 1:
            return verdict("FAIL", "candidate_or_test_exception", output)
        return verdict("ERROR", "unexpected_exit_or_incomplete_run", output)

    def __call__(self,candidate,tests):
        if not candidate or len(candidate)>12000:
            return {'status':'FAIL','reason':'output_contract','output':'','seconds':0.0}
        return self.evaluate(candidate,tests)
