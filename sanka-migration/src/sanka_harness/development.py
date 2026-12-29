"""Source-derived checks for the DRF development fixture, independent of any agent."""
from __future__ import annotations

import subprocess
from collections.abc import Callable

from .workspace import FORBIDDEN_IMPORTS

SOURCE_TEST = "python manage.py test --noinput"
CHECK_CODES = frozenset({"passed", "source_regressions", "database_setup", "target_boot",
                         "development_route", "legacy_modules", "check_timeout"})
REPAIR_FEEDBACK = {
    "source_regressions": "The original source regression suite failed. Preserve the originals.",
    "target_boot": "target_app:app did not boot as a FastAPI app in a fresh process.",
    "development_route": "GET /api/widgets/ did not return HTTP 200 and [] against an empty migrated database.",
    "legacy_modules": "The target loaded a prohibited legacy serving module, possibly indirectly via Django settings.",
}

# The route is from widgets/tests.py; an empty migrated database needs no grader fixtures.
_TARGET = """
import sys
from pathlib import Path

def forbidden(name):
    return any(name == p or name.startswith(p + '.') for p in sys.argv[1:])

attempted = set()
def monitor(event, args):
    if event == 'import' and forbidden(args[0]):
        attempted.add(args[0])

sys.addaudithook(monitor)
sys.path.insert(0, str(Path.cwd()))
try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from target_app import app
    code = 0 if isinstance(app, FastAPI) else 10
except Exception:
    code = 10
def loaded_legacy():
    return attempted or any(forbidden(name) for name in tuple(sys.modules))

if code == 0 and not loaded_legacy():
    try:
        with TestClient(app) as client:
            response = client.get('/api/widgets/', follow_redirects=False)
            code = 13 if response.status_code == 200 and response.json() == [] else 11
    except Exception:
        code = 11
if loaded_legacy():
    code = 12
sys.exit(code)
"""

_CHECK = """
import os
import subprocess
import sys
import tempfile
import time

deadline = time.monotonic() + float(sys.argv[1])
def call(*args, env):
    return subprocess.run([sys.executable, '-B', *args], env=env, check=False,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                          timeout=max(0.001, deadline - time.monotonic())).returncode

with tempfile.TemporaryDirectory(prefix='sanka-development-', dir='/tmp') as scratch:
    env = {**os.environ, 'BENCH_DB_PATH': scratch + '/widgets.sqlite3'}
    env.pop('DJANGO_SETTINGS_MODULE', None)
    try:
        if call('manage.py', 'test', '--noinput', env=env):
            result = 'source_regressions'
        elif call('manage.py', 'migrate', '--noinput', env=env):
            result = 'database_setup'
        else:
            code = call('-I', '-c', sys.argv[2], *sys.argv[3:], env=env)
            result = {13: 'passed', 10: 'target_boot', 11: 'development_route',
                      12: 'legacy_modules'}.get(code, 'target_boot')
    except subprocess.TimeoutExpired:
        result = 'check_timeout'
    print(result)
"""


# A fresh database can legitimately return 401/403. Check startup and native
# route registration without assuming any URL, fixture, or response contract.
_GENERIC = _TARGET[:_TARGET.index("if code == 0 and not loaded_legacy():")] + """
if code == 0 and not loaded_legacy():
    try:
        from fastapi.routing import APIRoute
        with TestClient(app):
            code = 13 if any(isinstance(r, APIRoute) and r.methods for r in app.routes) else 10
    except Exception:
        code = 10
if loaded_legacy():
    code = 12
sys.exit(code)
"""


def verify_development(exec_in_sandbox: Callable[..., bytes], *, timeout: float, generic=False) -> str:
    """Run the original regressions and a fresh-process target check in the sandbox."""
    if timeout <= 1:
        return "check_timeout"
    try:
        result = exec_in_sandbox("python", "-I", "-B", "-c", _CHECK, str(timeout - 1),
                                 _GENERIC if generic else _TARGET, *FORBIDDEN_IMPORTS, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "check_timeout"
    code = result.decode("ascii").strip()
    if code not in CHECK_CODES:
        raise RuntimeError("Invalid sandbox development check result")
    return code
