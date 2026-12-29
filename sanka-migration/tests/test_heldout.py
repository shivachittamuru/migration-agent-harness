import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_foundation import IDENTITY, SOURCE, TASK

from sanka_harness import AdapterOutcome, Pilot, RunPolicy, prepare_run, run_generation
from sanka_harness import heldout as h
from sanka_harness.contracts import GATES, write_once
from sanka_harness.development import verify_development
from sanka_harness.observability import Observability

A = replace(TASK, task_id=h.TASKS[0], role="heldout")
B = replace(A, task_id=h.TASKS[1])
P = Pilot(h.PIN, TASK.task_digest, (TASK, A, B))
ID = {**IDENTITY, "upstream_commit": h.PIN}
POL = RunPolicy()


def test_matrix_and_lock(tmp_path):
    assert len(set(h.ORDER)) == len(h.ORDER) == 6
    with pytest.raises(ValueError):
        h.lock(tmp_path, {})
    seal = h.lock(tmp_path, {"repairs": 2}, True)
    with pytest.raises(ValueError):
        h.lock(tmp_path, {"repairs": 3}, True)
    with pytest.raises(ValueError):
        h.reserve(tmp_path, 2, seal)
    h.reserve(tmp_path, 1, seal)
    with pytest.raises(FileExistsError):
        h.reserve(tmp_path, 1, seal)
    with pytest.raises(ValueError):
        h.slot(tmp_path, 0)


def test_check():
    ctx = SimpleNamespace(task=A, tools=SimpleNamespace(source=SOURCE))
    h.check_task(ctx, A)
    with pytest.raises(ValueError):
        h.check_task(ctx, B)
    ctx.tools.source = {}
    with pytest.raises(ValueError):
        h.check_task(ctx, A)


def test_generic_checker_keeps_old_default():
    seen = []

    def capture(*args, **kw):
        seen.append(args[6])
        return b"passed"

    verify_development(capture, timeout=10)
    verify_development(capture, timeout=10, generic=True)
    assert "/api/widgets/" in seen[0] and "widgets" not in seen[1]
    assert "APIRoute" in seen[1] and "loaded_legacy" in seen[1]
    compile(seen[1], "boot", "exec")


def test_empty_report(tmp_path):
    table, rows, page = h.report(tmp_path, P, POL.model)
    assert not rows and table.count("Pending") == 6 and page.exists()


def test_scoped_registration():
    obs = Observability()
    try:
        tools = h.scoped_tools(None, obs)
        assert [tool.name for tool in tools] == [
            "list_files",
            "read_file",
            "write_file",
            "check_python",
        ]
    finally:
        obs.close()


def fixture_run(root):
    base = h.campaign(root)
    key = h.lock(base, {}, True)
    h.reserve(base, 1, key)
    return prepare_run(
        base / h.MAF,
        pilot=P,
        task=A,
        source=SOURCE,
        policy=POL,
        architecture=h.MAF,
        revision="a" * 40,
        evaluator_identity=ID,
        runtime_config={"slot": 1, "plan": key},
        allow_heldout=True,
    )


def test_regrade_and_receipts(tmp_path):
    run = fixture_run(tmp_path)

    async def fake(ctx):
        ctx.tools.call("write", "target_app.py", "app=None")
        return AdapterOutcome("TIMEOUT", "mock")

    res = asyncio.run(run_generation(run, fake))
    assert res.record["artifact_status"] == "PRESENT"
    calls = []

    def evaluate(env, task, candidate, folder, **kwargs):
        calls.append(kwargs)
        path = folder / "evaluations" / f"eval-{len(calls)}"
        path.mkdir(parents=True)
        grade = dict(
            evaluation_id=path.name,
            generation_id=run.run_id,
            acceptance="ERROR" if len(calls) == 1 else "PASS",
            candidate_digest=candidate.digest,
            evaluation_seconds=2,
        )
        write_once(path / "evaluation.json", grade)
        write_once(
            path / "result.json",
            dict(
                task_id=A.task_id,
                schema_version="sanka-bench/result/v0.2",
                candidate_id=candidate.candidate_id,
                hard_gates=dict.fromkeys(GATES, True),
                status="passed",
                fully_migrated=True,
                provenance=dict(
                    task_digest=A.task_digest,
                    source_digest=A.source_digest,
                    candidate_digest=candidate.digest,
                ),
            ),
        )
        return grade

    args = (
        SimpleNamespace(evaluate=evaluate),
        SimpleNamespace(policy=POL),
        A,
        h.MAF,
        run.root,
        ID,
    )
    h.evaluate(*args)
    h.evaluate(*args)
    assert calls[1]["retry_of"] == "eval-1"
    with pytest.raises(ValueError):
        h.evaluate(*args)
    table, rows, page = h.report(tmp_path, P, POL.model)
    assert (
        len(rows) == 1
        and rows[0]["acceptance"] == "PASS"
        and rows[0]["execution_status"] == "TIMEOUT"
    )
    assert (
        json.loads((page.parent / "foundry-preview.jsonl").read_text())["gates"]
        == "8/8"
    )


def test_no_source_before_lock(tmp_path, monkeypatch):
    env = SimpleNamespace(
        policy=POL,
        pilot=P,
        verify=lambda: (ID, b""),
        source=lambda *a, **kw: pytest.fail("read source"),
    )
    monkeypatch.setenv("FOUNDRY_MODEL", POL.model)
    monkeypatch.setattr(h, "image_id", lambda: "img")
    monkeypatch.setattr(h, "design", lambda *a: {})
    with pytest.raises(ValueError, match="Plan missing"):
        asyncio.run(
            h.execute(
                tmp_path,
                env,
                1,
                "https://offline.services.ai.azure.com/api/projects/demo",
            )
        )


@pytest.mark.skipif(
    os.getenv("SANKA_NB21_DOCKER_TESTS") != "1", reason="needs Notebook 21 image"
)
def test_docker_controlled_loop(tmp_path, monkeypatch):
    import httpx
    from test_copilot_native import ENDPOINT, Chunks, mock_token, sse

    from sanka_harness import maf_native_agent as maf

    monkeypatch.setattr(maf, "check_snapshot", lambda *a, **kw: "passed")
    calls = []

    def respond(request):
        body = json.loads(request.content)
        names = {t["name"] for t in body["tools"]}
        assert "write_file" in names and not names.intersection(
            {"bash", "view", "edit", "create"}
        )
        block = (
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "write_file",
                "input": {"path": "target_app.py", "content": "app=None"},
            }
            if not calls
            else {"type": "text", "text": "done"}
        )
        calls.append(1)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Chunks(sse(POL.model, block, len(calls) - 1).encode()),
        )

    run = fixture_run(tmp_path)
    obs = Observability()

    async def fake(ctx):
        return await h.controlled(
            ctx,
            image=h.image_id(),
            endpoint=ENDPOINT,
            token=mock_token,
            obs=obs,
            frozen_task=A,
            transport=httpx.MockTransport(respond),
        )

    try:
        result = asyncio.run(run_generation(run, fake))
        assert (
            result.record["artifact_status"] == "PRESENT"
            and result.record["execution_status"] == "COMPLETED"
        ), result.record
    finally:
        obs.close()


def test_real_manifest_freezes_without_opening_workloads():
    root = Path(__file__).resolve().parents[2]
    pilot = Pilot.load(root / "sanka-migration/benchmarks/pilot-v1.json")
    env = SimpleNamespace(policy=POL, pilot=pilot)
    profile = h.design(
        root,
        env,
        "test-image",
        ID,
        "https://test.services.ai.azure.com/api/projects/demo",
    )
    assert profile["policy"]["generation_seconds"] == 900
    assert len(profile["tasks"]) == 2
    for lane in (h.MAF, h.SCOPED, h.NATIVE):
        h.inspect.signature(h.adapter(lane, A, "test", "endpoint", None, None)).bind(
            None
        )


def test_controlled_mock_roundtrip(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager

    from test_inference_broker import ENDPOINT, mock_token

    from sanka_harness import copilot_native as cp
    from sanka_harness import maf_native_agent as maf

    run = fixture_run(tmp_path)

    class Box:
        def __init__(self, image, source):
            self.source = source

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stop_and_export(self, policy):
            return self.source

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def on(self, fn):
            return lambda: None

        async def send_and_wait(self, prompt, timeout):
            assert A.task_id in prompt and TASK.task_id not in prompt
            self.broker.completed_streams = 1
            params = SimpleNamespace(
                arguments={"path": "target_app.py", "content": "app=None"}
            )
            await self.write.handler(params)
            return object()

    class Client:
        async def create_session(self, **opts):
            assert len(opts["tools"]["available_tools"]) == 4
            session = Session()
            session.write = opts["tools"]["definitions"][2]
            session.broker = self.broker
            return session

    @asynccontextmanager
    async def client(box, broker):
        c = Client()
        c.broker = broker
        yield c

    async def verify(*a):
        pass

    monkeypatch.setattr(cp, "_client", client)
    monkeypatch.setattr(cp, "verify_runtime", verify)
    monkeypatch.setattr(h, "DockerWorkspace", Box)
    monkeypatch.setattr(maf, "check_snapshot", lambda *a, **kw: "passed")
    obs = Observability()

    async def invoke(ctx):
        return await h.controlled(
            ctx,
            image="image",
            endpoint=ENDPOINT,
            token=mock_token,
            obs=obs,
            frozen_task=A,
        )

    try:
        result = asyncio.run(run_generation(run, invoke))
        assert result.record["artifact_status"] == "PRESENT", result.record[
            "termination_reason"
        ]
    finally:
        obs.close()


def test_six_synthetic_attempts(tmp_path, monkeypatch):
    import azure.identity
    from sanka_harness import development

    base = h.campaign(tmp_path)
    h.lock(base, {}, True)

    class Cred:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get_token(self, *a):
            return None

    class Box:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def exec(self):
            pass

        def stop_and_export(self, policy):
            return SOURCE

    calls = []

    async def stub(ctx):
        calls.append(ctx.task.task_id)
        return AdapterOutcome("LIMIT_REACHED", "synthetic")

    monkeypatch.setattr(h, "adapter", lambda *a: stub)
    monkeypatch.setattr(azure.identity, "AzureCliCredential", Cred)
    monkeypatch.setattr(h, "DockerWorkspace", Box)
    monkeypatch.setattr(h, "image_id", lambda: "img")
    monkeypatch.setattr(h, "design", lambda *a: {})
    monkeypatch.setattr(h.subprocess, "check_output", lambda *a, **kw: "a" * 40)
    monkeypatch.setattr(
        development, "verify_development", lambda *a, **kw: "target_boot"
    )
    monkeypatch.setenv("FOUNDRY_MODEL", POL.model)
    env = SimpleNamespace(
        policy=POL,
        pilot=P,
        verify=lambda: (ID, b""),
        source=lambda *a, **kw: SOURCE,
        check_docker=lambda: None,
    )

    def go(i):
        asyncio.run(
            h.execute(
                tmp_path,
                env,
                i,
                "https://offline.services.ai.azure.com/api/projects/demo",
            )
        )

    for i in range(1, 7):
        go(i)
    with pytest.raises(ValueError):
        go(1)
    table, records, page = h.report(tmp_path, P, POL.model)
    assert calls == [t for t, _ in h.ORDER]
    assert len(records) == 6 and table.count("NOT_EVALUATED") == 6
    assert not (page.parent / "foundry-preview.jsonl").read_bytes()


def test_trace_identity(monkeypatch):
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
    obs = h.PilotTrace(harness_only=True)
    try:
        with obs.root(run_id="simulated", task_id=A.task_id, architecture=h.SCOPED):
            pass
        span = obs.rows()[0]
        assert span["name"] == "invoke_agent sanka-copilot-native"
        assert span["attributes"]["migration.architecture"] == "copilot"
        assert span["attributes"]["gen_ai.agent.id"] == "sanka-copilot-native"
    finally:
        obs.close()
