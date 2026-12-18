"""Offline/SDK and Docker-backed qualification for the new full-run path.

Uses the existing ScriptedClient and public fixture stand-ins; no paid model.
"""
import asyncio
import json
import os
import time
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
from agent_framework import Content
from sanka_harness.contracts import RunPolicy, digest_files
from sanka_harness.maf_native_agent import migrate_maf, single_agent
from sanka_harness.maf_native_workflow import native_workflow
from sanka_harness.maf_qualified import (
    FULL_PROMPT, FullMigrationProfile, FullProgress, QualifiedExecution, require_matching_22a,
)
from sanka_harness.runner import prepare_run, run_generation
from sanka_harness.sandbox import image_id
from test_foundation import IDENTITY, PILOT, SOURCE, TASK
from test_maf_native_agent import ScriptedClient


def test_default_model_options_and_tool_surface():
    profile = FullMigrationProfile()
    assert profile.model_options() == {"max_tokens": 8192}
    assert profile.use_session is False
    assert profile.tools() == ("list_files", "read_file", "write_target", "development_checks")
    assert "terminal" in replace(profile, enable_terminal=True).tools()
    assert replace(profile, max_tokens=None).model_options() == {}
    assert replace(profile, reasoning="medium").model_options()["reasoning"] == {"effort": "medium"}
    assert "Complete the entire migration" in FULL_PROMPT
    assert "not just a read-only smoke route" in FULL_PROMPT
    with pytest.raises(ValueError):
        FullMigrationProfile(first_target_seconds=20)


@pytest.mark.parametrize(("age", "read", "target", "verified", "reason"), [
    (61, False, False, False, "no_repository_exploration"),
    (181, True, False, False, "no_nonempty_target"),
    (301, True, True, False, "verification_not_reached"),
    (811, True, True, True, "full_migration_budget_exhausted"),
])
def test_full_progress_stops_with_specific_reason(age, read, target, verified, reason):
    async def exercise():
        rows = []
        ctx = SimpleNamespace(budget=SimpleNamespace(started=time.monotonic() - age),
                              recorder=SimpleNamespace(event=lambda *a, **kw: rows.append((a, kw))))
        p = FullProgress(ctx, FullMigrationProfile(print_events=False), 810)
        p.read = read
        p.files = {"target_app.py": "digest"} if target else {}
        p.checked = verified
        await asyncio.wait_for(p.watch(), timeout=0.1)
        assert p.stop.is_set() and p.reason == reason
        assert rows == [(('maf_native.progress_guard',), {'reason': reason})]
    asyncio.run(exercise())


def test_host_verification_is_a_real_progress_milestone():
    ctx = SimpleNamespace(budget=SimpleNamespace(started=time.monotonic()),
                          recorder=SimpleNamespace(event=lambda *a, **kw: None))
    p = FullProgress(ctx, FullMigrationProfile(print_events=False), 810)
    p.observe("verification", "start", operation="test")
    assert p.checked
    p.observe("verification", "end", status="OK", check_code="passed")
    assert p.passed


def test_22b_gate_requires_same_successful_22a_profile(tmp_path, monkeypatch):
    profile = FullMigrationProfile(print_events=False)
    monkeypatch.setattr("sanka_harness.maf_qualified.compare_attempts", lambda *_: [{
        "lane": "maf-native-agent", "execution_status": "COMPLETED", "run_id": "test",
        "evaluations": [{"acceptance": "PASS"}],
    }])
    path = tmp_path / "artifacts/sanka-migration/maf-native-agent/test/run.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"runtime_config": {"image": "image", "qualified_profile": profile.provenance()}}))
    assert require_matching_22a(tmp_path, TASK, "model", "image", profile) == "test"
    with pytest.raises(RuntimeError):
        require_matching_22a(tmp_path, TASK, "model", "image", replace(profile, enable_terminal=True))
    with pytest.raises(RuntimeError):
        require_matching_22a(tmp_path, TASK, "model", "different-image", profile)


def _run(tmp_path, execution, blocks, *, profile=None, client_type=ScriptedClient):
    profile = profile or FullMigrationProfile(print_events=False)
    source = {**SOURCE, "manage.py": b"import sys\nassert sys.argv[1] in ('test', 'migrate')\n"}
    task = replace(TASK, source_digest=digest_files(source))
    pilot = replace(PILOT, tasks=(task,))
    run = prepare_run(tmp_path, pilot=pilot, task=task, source=source, policy=RunPolicy(),
                      architecture="maf-native-agent" if execution is single_agent else "maf-native-workflow",
                      revision="b" * 40, evaluator_identity=IDENTITY)
    controller = QualifiedExecution(profile, execution)
    clients = []

    def factory(middleware):
        clients.append(client_type(blocks, middleware))
        return clients[-1]

    async def adapter(ctx):
        controller.bind(ctx)
        return await migrate_maf(ctx, image=image_id(), client_factory=factory, diagnostic=controller)

    return run, adapter, clients


SLICE = ("from fastapi import FastAPI\napp = FastAPI()\n"
         "@app.get('/api/widgets/')\ndef widgets(): return []\n")


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
@pytest.mark.parametrize("execution", [single_agent, native_workflow])
def test_actual_agent_and_workflow_use_same_profile_and_repair(tmp_path, execution):
    blocks = [
        Content.from_function_call("l", "list_files", arguments={}),
        Content.from_function_call("r", "read_file", arguments={"path": "app/source.py"}),
        Content.from_function_call("w", "write_target", arguments={"path": "target_app.py", "content": "import rest_framework\n" + SLICE}),
        Content.from_text("done"),
        Content.from_function_call("fix", "write_target", arguments={"path": "target_app.py", "content": SLICE}),
        Content.from_text("repaired"),
    ]
    run, adapter, clients = _run(tmp_path, execution, blocks)
    result = asyncio.run(run_generation(run, adapter, expected_stages=("execute",)))
    assert result.record["execution_status"] == "COMPLETED", result.record
    assert result.record["artifact_status"] == "PRESENT"
    assert result.record["acceptance"] == "NOT_EVALUATED"
    events = [json.loads(line) for line in (run.root / "events.jsonl").read_text().splitlines()]
    assert [row["check_code"] for row in events if row["event"] == "maf_native.verification"] == ["legacy_modules", "passed"]
    assert all("reasoning" not in options and options["max_tokens"] == 8192 for _, options in clients[0].calls)
    # The stub covers boot/repair, not migration quality or live model behavior.


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
def test_full_guard_cancels_pending_model_and_preserves_partial(tmp_path, monkeypatch):
    cancelled = []

    class Stall(ScriptedClient):
        async def _inner_get_response(self, **kwargs):
            if len(self.calls) >= 1:
                try:
                    await asyncio.Future()
                finally:
                    cancelled.append(True)
            return await super()._inner_get_response(**kwargs)

    # Move the deadline close to the first inference, not to Docker startup.
    original = FullProgress.deadlines
    def deadlines(p):
        if p.files:
            if not hasattr(p, "test_deadline"):
                p.test_deadline = time.monotonic() - p.started + 0.1
            yield p.test_deadline, "verification_not_reached"
        else:
            yield from original(p)
    monkeypatch.setattr(FullProgress, "deadlines", deadlines)
    blocks = [Content.from_function_call("w", "write_target", arguments={
        "path": "target_partial.py", "content": "x=1\n"})]
    run, adapter, _ = _run(tmp_path, single_agent, blocks, client_type=Stall)
    result = asyncio.run(run_generation(run, adapter, expected_stages=("execute",)))
    assert cancelled
    assert result.record["termination_reason"] == "verification_not_reached"
    assert result.record["artifact_status"] == "PARTIAL"
    assert result.record["target_files"] == ["target_partial.py"]
