import asyncio
import json
import os
import time
from functools import partial

import httpx
import pytest
from copilot.rpc import PermissionDecisionApproveOnce, PermissionDecisionReject
from copilot.session_events import PermissionRequestRead, PermissionRequestWrite
from sanka_harness import copilot_native
from sanka_harness.contracts import RunPolicy
from sanka_harness.copilot_native import (
    NativeEvents,
    _verified_turns,
    migrate_native,
    permission_handler,
    run_session,
)
from sanka_harness.development import verify_development
from sanka_harness.inference_broker import InferenceBroker
from sanka_harness.observability import Observability
from sanka_harness.runner import run_generation
from sanka_harness.sandbox import DockerWorkspace, _run, image_id
from test_foundation import prepare
from test_inference_broker import ENDPOINT, MODEL, Chunks, mock_token


def test_permissions_are_scoped_and_do_not_record_paths():
    rows = []
    decide = permission_handler(lambda event, **fields: rows.append((event, fields)))
    invocation = {"session_id": "test"}
    assert isinstance(decide(PermissionRequestRead(intention="view", path="/workspace/fixture"), invocation),
                      PermissionDecisionApproveOnce)
    assert isinstance(decide(PermissionRequestRead(intention="view", path="../private"), invocation),
                      PermissionDecisionReject)
    assert isinstance(decide(PermissionRequestWrite(can_offer_session_approval=False, diff="private",
        file_name="/workspace/source.py", intention="write"), invocation), PermissionDecisionReject)
    assert isinstance(decide(PermissionRequestWrite(can_offer_session_approval=False, diff="private",
        file_name="/workspace/target_app.py", intention="write", request_sandbox_bypass=True),
        invocation), PermissionDecisionReject)
    assert "private" not in repr(rows) and "workspace" not in repr(rows)
    assert [fields["status"] for _, fields in rows] == ["OK", "DENIED", "DENIED", "DENIED"]


@pytest.mark.parametrize(("results", "status", "repairs"), [
    (["legacy_modules", "passed"], "COMPLETED", 1),
    (["legacy_modules"] * 3, "LIMIT_REACHED", 2),
    (["check_timeout"], "TIMEOUT", 0),
    (["database_setup"], "ERROR", 0),
])
def test_development_gate_controls_completion(results, status, repairs):
    sent, rows = [], []
    checks = iter(results)

    async def send(prompt):
        sent.append(prompt)

    outcome = asyncio.run(_verified_turns(send, "Migrate", lambda: next(checks),
        lambda event, **fields: rows.append((event, fields))))
    assert outcome.execution_status == status
    assert len(sent) == repairs + 1
    assert all("indirectly via Django settings" in prompt for prompt in sent[1:])
    assert [fields["attempt"] for event, fields in rows
            if event == "copilot.development_repair"] == list(range(1, repairs + 1))


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
def test_development_detects_django_and_request_imports_without_contaminating_clean_target():
    source = {
        "manage.py": b"""
import os
import sqlite3
import sys
if sys.argv[1] == 'test':
    import rest_framework
else:
    with sqlite3.connect(os.environ['BENCH_DB_PATH']) as db:
        db.execute('create table widgets (id integer)')
""",
        "fixture_settings.py": b"SECRET_KEY = 'test'\nINSTALLED_APPS = ['rest_framework']\n",
    }
    clean = """
import os
import sqlite3
from fastapi import FastAPI
app = FastAPI()

@app.get('/api/widgets/')
def list_widgets():
    with sqlite3.connect(os.environ['BENCH_DB_PATH']) as db:
        return db.execute('select id from widgets').fetchall()
"""
    boot_import = """
import os
import django
os.environ['DJANGO_SETTINGS_MODULE'] = 'fixture_settings'
django.setup()
"""
    with DockerWorkspace(image_id(), source) as workspace:
        for target, expected in (
            (boot_import + clean, "legacy_modules"),
            (clean.replace("    with sqlite3", "    import rest_framework\n    with sqlite3"), "legacy_modules"),
            (clean.replace("/api/widgets/", "/wrong-route/"), "development_route"),
            (clean, "passed"),
        ):
            workspace.exec("python", "-c",
                           "import sys; from pathlib import Path; Path('target_app.py').write_text(sys.argv[1])",
                           target)
            assert verify_development(workspace.exec, timeout=20) == expected
        assert workspace.stop_and_export(RunPolicy()) == {**source, "target_app.py": clean.encode()}


def sse(model, block, index):
    reason = "tool_use" if block["type"] == "tool_use" else "end_turn"
    delta = ({"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
             if reason == "tool_use" else {"type": "text_delta", "text": block["text"]})
    start = {**block, "input": {}} if reason == "tool_use" else {**block, "text": ""}
    events = [
        {"type": "message_start", "message": {"type": "message", "id": f"msg_{index}",
         "role": "assistant", "model": model, "content": [], "stop_reason": None, "stop_sequence": None,
         "usage": {"input_tokens": 10, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": start},
        {"type": "content_block_delta", "index": 0, "delta": delta},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
         "usage": {"output_tokens": 4}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def openai_response(model, block, index):
    if block["type"] == "tool_use" and block["name"] == "apply_patch":
        item = {"type": "custom_tool_call", "id": f"ctc_{index}", "call_id": block["id"],
                "name": block["name"], "input": block["input"]["input"], "status": "completed"}
    elif block["type"] == "tool_use":
        item = {"type": "function_call", "id": f"fc_{index}", "call_id": block["id"],
                "name": block["name"], "arguments": json.dumps(block["input"]), "status": "completed"}
    else:
        item = {"type": "message", "id": f"msg_{index}", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": block["text"], "annotations": []}]}
    return {"id": f"resp_{index}", "object": "response", "model": model,
            "status": "completed", "output": [item], "created_at": 1,
            "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14,
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_real_runtime_mock_trajectory(provider):
    async def run():
        rows, calls = [], []
        model = MODEL if provider == "anthropic" else "gpt-5.4"
        edits = [
            ("create", {"path": "/workspace/target_app.py", "file_text": "app = None\n"}),
            ("edit", {"path": "/workspace/target_app.py", "old_str": "app = None", "new_str": "app = 1"}),
        ] if provider == "anthropic" else [
            ("apply_patch", {"input": "*** Begin Patch\n*** Add File: /workspace/target_app.py\n+app = None\n*** End Patch"}),
            ("apply_patch", {"input": "*** Begin Patch\n*** Update File: /workspace/target_app.py\n@@\n-app = None\n+app = 1\n*** End Patch"}),
        ]
        commands = [
            ("grep" if provider == "anthropic" else "rg", {"pattern": "fixture", "paths": "/workspace"}),
            ("view", {"path": "/workspace/fixture.txt"}),
            *edits,
            ("bash", {"command": "python -m ast target_app.py && printf checked >/tmp/nb21-shell-ok",
                      "description": "Check syntax"}),
            ("view", {"path": "/tmp/outside-fixture.txt"}),
        ]

        def respond(request):
            body = json.loads(request.content)
            if provider == "anthropic":
                assert body["output_config"]["effort"] == "medium"
            else:
                assert body["reasoning"]["effort"] == "medium"
            calls.append(body)
            index = len(calls) - 1
            if index < len(commands):
                tool, arguments = commands[index]
                names = {item["name"] for item in body.get("tools", [])}
                assert tool in names, sorted(names)
                block = {"type": "tool_use", "id": f"toolu_{index}", "name": tool, "input": arguments}
            else:
                block = {"type": "text", "text": "Mock complete"}
            if provider == "openai":
                return httpx.Response(200, json=openai_response(model, block, index))
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  stream=Chunks(sse(model, block, index).encode()))

        def emit(event, **fields):
            rows.append((event, fields))

        source = {"fixture.txt": b"private-fixture\n"}
        obs = Observability()
        try:
            events = NativeEvents(emit, lambda _: None, model, obs)
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False) as http:
                broker = InferenceBroker(http, project_endpoint=ENDPOINT, model=model, get_token=mock_token,
                                         deadline=time.monotonic() + 40, emit=emit, provider=provider)
                with (
                    obs.root(run_id="mock", task_id="drf-fastapi-001", architecture="copilot-native"),
                    DockerWorkspace(image_id(), source) as workspace,
                ):
                    workspace.exec("python", "-c", "from pathlib import Path; Path('/tmp/outside-fixture.txt').write_text('must-not-read')")
                    checks = iter(["legacy_modules", "passed"])
                    outcome = await run_session(workspace, broker, events, "Run the fixture qualification.",
                                                timeout=30, check=lambda: next(checks))
                    assert outcome.execution_status == "COMPLETED"
                    assert workspace.exec("cat", "/tmp/nb21-shell-ok") == b"checked"
                    exported = workspace.stop_and_export(RunPolicy())
            traces = obs.rows()
            tools = [row for row in traces if row["name"] == "migration.tool"]
            assert len(tools) == len(commands)
            assert all(row["parent_id"] == traces[-1]["span_id"] for row in tools)
            assert "Check syntax" not in repr(traces) and "private-fixture" not in repr(traces)
        finally:
            obs.close()

        assert exported["target_app.py"] == b"app = 1\n"
        assert events.counts == {"search": 1, "read": 2, "edit": 2, "terminal": 1}
        assert len(calls) == 8
        assert "indirectly via Django settings" in repr(calls[-1]["messages" if provider == "anthropic" else "input"])
        assert "private-fixture" in repr(calls)
        assert "private-fixture" not in repr(rows) and "Check syntax" not in repr(rows)
        assert "must-not-read" not in repr(calls)
        assert [f["status"] for e, f in rows if e == "copilot.tool_finished"] == ["OK"] * 5 + ["ERROR"]
        assert ("copilot.permission", {"operation": "read", "status": "DENIED"}) in rows

    asyncio.run(run())


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
@pytest.mark.parametrize("interrupt", ["cancel", "timeout", "tamper"])
def test_native_adapter_recovers_or_rejects_and_cleans_up(tmp_path, monkeypatch, interrupt):
    async def exercise():
        staged = asyncio.Event()
        names = []

        async def mock_session(workspace, *_args, **_kwargs):
            names.append((workspace.docker, workspace.volume))
            workspace.exec("python", "-c",
                           "from pathlib import Path; Path('/workspace/target_app.py').write_text('app = 1')")
            staged.set()
            if interrupt == "tamper":
                workspace.exec("python", "-c", "from pathlib import Path; Path('/workspace/README.md').unlink()")
                return
            if interrupt == "timeout":
                raise TimeoutError
            await asyncio.Future()

        monkeypatch.setattr(copilot_native, "run_session", mock_session)
        run = prepare(tmp_path)
        task = asyncio.create_task(run_generation(run, partial(
            migrate_native, image=image_id(), project_endpoint=ENDPOINT, get_token=mock_token,
            transport=httpx.MockTransport(lambda _: pytest.fail("No inference expected")))))
        if interrupt == "cancel":
            await asyncio.wait_for(staged.wait(), timeout=20)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        record = json.loads((run.root / "generation.json").read_text())
        assert record["execution_status"] == {"cancel": "CANCELLED", "timeout": "TIMEOUT", "tamper": "ERROR"}[interrupt]
        assert record["artifact_status"] == ("INTEGRITY_ERROR" if interrupt == "tamper" else "PRESENT")
        assert record["acceptance"] == "NOT_EVALUATED" and record["tool_attempts"] == 0
        [(docker, volume)] = names
        current = _run(docker, "volume", "ls", "--format", "{{.Name}}").decode().splitlines()
        assert volume not in current

    asyncio.run(exercise())
