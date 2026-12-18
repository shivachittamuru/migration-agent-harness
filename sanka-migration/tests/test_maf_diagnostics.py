import asyncio
import json
import os
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from agent_framework import Content
from sanka_harness.contracts import RunPolicy, digest_files
from sanka_harness.maf_diagnostics import Diagnostic, Progress, ProbeOptions, probe_comparison, qualified_d6_profile, qualify_probe
from sanka_harness.maf_native_agent import InferenceMeasurements, Measurements
from sanka_harness.sandbox import DockerWorkspace, image_id
from test_foundation import IDENTITY, PILOT, SOURCE, TASK
from test_maf_native_agent import ScriptedClient


@pytest.mark.parametrize(("probe", "age", "explored", "wrote", "reason"), [
    ("D2", 61, False, False, "no_repository_exploration"),
    ("D5", 181, True, False, "no_nonempty_target"),
    ("D5", 301, True, True, "verification_not_reached"),
    ("D1", 46, False, False, "diagnostic_budget_exhausted"),
])
def test_milestone_watch_cancels_while_no_response_arrives(probe, age, explored, wrote, reason):
    async def exercise():
        p = Progress(probe, ProbeOptions(print_events=False), time.monotonic() - age, 300 if probe != "D1" else 45)
        p.listed = explored
        p.files = {"target_app.py": "digest"} if wrote else {}
        await asyncio.wait_for(p.watch(), timeout=0.1)
        assert p.stop.is_set() and p.reason == reason

    asyncio.run(exercise())


@pytest.mark.parametrize(("call_limit", "reason"), [
    (120, "no_nonempty_target"),
    (0.005, "per_call_inference_timeout"),
])
def test_inference_timeout_reports_the_limit_that_armed_it(monkeypatch, call_limit, reason):
    async def exercise():
        ctx = SimpleNamespace(remaining_seconds=300, budget=SimpleNamespace(started=0),
                              recorder=SimpleNamespace(event=lambda *_args, **_fields: None))
        diagnostic = Diagnostic("D6", ProbeOptions(print_events=False))
        diagnostic.bind(ctx)
        diagnostic.progress.listed = True
        # Model a coarse Windows clock that has not ticked past the milestone
        # when asyncio dispatches the timer callback.
        monkeypatch.setattr("sanka_harness.maf_diagnostics.time", SimpleNamespace(monotonic=lambda: 179.99))
        monkeypatch.setattr("sanka_harness.maf_native_agent.MAF_CALL_SECONDS", call_limit)
        middleware = InferenceMeasurements(ctx, Measurements(ctx, None, diagnostic.observe), diagnostic)

        async def stall():
            await asyncio.Future()

        with pytest.raises(TimeoutError):
            await middleware.process(SimpleNamespace(result=None), stall)
        assert diagnostic.progress.reason == reason

    asyncio.run(exercise())


@pytest.mark.parametrize("reason", [
    "consecutive_tool_failures", "repeated_tool_operation", "repeated_response_truncation",
])
def test_guard_latches_after_repeated_no_progress(reason):
    p = Progress("D3", ProbeOptions(print_events=False), time.monotonic(), 120)
    p.operation("one", "ERROR", False)
    p.operation("one", "OK", True)
    assert not p.stop.is_set()
    if reason == "repeated_response_truncation":
        for finish in ("length", "tool_calls", "length", "length"):
            p.observe("inference", "end", status="OK", finish_reason=finish)
    else:
        for n in range(3):
            p.operation(str(n) if reason == "consecutive_tool_failures" else "same",
                        "ERROR" if reason == "consecutive_tool_failures" else "OK", False)
    assert p.stop.is_set() and p.reason == reason


def write(path, content):
    return Content.from_function_call(path, "write_target", arguments={"path": path, "content": content})


def tool(name, **args):
    return Content.from_function_call(name, name, arguments=args)


MODULE = 'print("SANKA_D4_OK")\n'
SLICE = (
    "from fastapi import FastAPI\napp = FastAPI()\n"
    "@app.get('/api/widgets/')\ndef widgets(): return []\n"
)
QUALIFICATION_SOURCE = {**SOURCE, "manage.py": b"import sys\nassert sys.argv[1] in ('test', 'migrate')\n"}
QUALIFICATION_TASK = replace(TASK, source_digest=digest_files(QUALIFICATION_SOURCE))


async def qualify(tmp_path, monkeypatch, probe, factory):
    monkeypatch.setattr("sanka_harness.maf_diagnostics.subprocess.check_output", lambda *a, **kw: "b" * 40)
    return await qualify_probe(tmp_path, probe=probe, options=ProbeOptions(),
                               pilot=replace(PILOT, tasks=(QUALIFICATION_TASK,)),
                               task=QUALIFICATION_TASK, policy=RunPolicy(), source=QUALIFICATION_SOURCE, image=image_id(),
                               identity=IDENTITY, client_factory=factory)


@pytest.mark.parametrize(("selection", "change"), [
    ("D5-A", {"reasoning": "medium"}),
    ("D5-B", {"terminal_for_slice": True}),
    ("D5-C", {"use_session": True}),
])
def test_ablation_changes_one_option_and_preserves_the_task(selection, change):
    baseline = Diagnostic("D5", ProbeOptions())
    variant = Diagnostic(selection, ProbeOptions(max_tokens=100))
    assert variant.options == replace(baseline.options, **change)
    assert (baseline.prompt, baseline.seconds) == (variant.prompt, variant.seconds)
    assert set(variant.tools) - set(baseline.tools) == ({"terminal"} if selection == "D5-B" else set())


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
@pytest.mark.parametrize("late_edit", [False, True])
def test_d6_profile_requires_current_verification_and_matching_audited_artifact(tmp_path, monkeypatch, late_edit):
    blocks = [tool("list_files"), write("target_app.py", SLICE), tool("development_checks")]
    if late_edit:
        blocks.append(write("target_app.py", SLICE + "# changed after verification\n"))
    blocks.append(Content.from_text("Implemented staged routes."))
    directory, record = asyncio.run(qualify(tmp_path, monkeypatch, "D6", lambda mw: ScriptedClient(blocks, mw)))
    settings = {"task": QUALIFICATION_TASK, "model": RunPolicy().model, "image": image_id()}
    assert record["artifact_status"] == "PRESENT" and not (directory / "evaluations").exists()
    [row] = probe_comparison(tmp_path, **settings)
    assert row["probe"] == "D6" and row["input_tokens"] == 5 * len(blocks)
    assert row["tool_counts"]["edit"] == 1 + late_edit and row["verification"] == ["passed"]
    assert row["finish_reasons"][-1] == "stop" and row["first_target_s"] > 0
    if late_edit:
        with pytest.raises(ValueError, match="audited D6 pass"):
            qualified_d6_profile(tmp_path, directory.name, **settings)
    else:
        assert qualified_d6_profile(tmp_path, directory.name, **settings) == ProbeOptions()
        with pytest.raises(ValueError, match="audited D6 pass"):
            qualified_d6_profile(tmp_path, directory.name, **{**settings, "image": "different"})


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
@pytest.mark.parametrize(("probe", "blocks", "artifact"), [
    ("D1", [Content.from_text("SANKA_D1_OK")], "EMPTY"),
    ("D2", [tool("list_files"), tool("read_file", path="app/source.py"), Content.from_text("done")], "EMPTY"),
    ("D3", [write("target_probe.py", MODULE), Content.from_text("done")], "PARTIAL"),
    ("D4", [write("target_probe.py", MODULE), tool("terminal", command="python -B target_probe.py"),
            Content.from_text("SANKA_D4_OK")], "PARTIAL"),
    ("D5", [tool("list_files"), tool("read_file", path="app/source.py"), write("target_app.py", SLICE),
            tool("development_checks"), Content.from_text("done")], "PRESENT"),
])
def test_probe_success_and_local_isolation(tmp_path, monkeypatch, capsys, probe, blocks, artifact):
    client = []

    def factory(middleware):
        client.append(ScriptedClient(blocks, middleware))
        return client[0]

    directory, record = asyncio.run(qualify(tmp_path, monkeypatch, probe, factory))
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert record["termination_reason"] == "probe_passed", events
    assert record["artifact_status"] == artifact
    assert record["acceptance"] == "NOT_EVALUATED"
    assert directory.parent.name == "maf-diagnostics"
    assert not (directory / "evaluations").exists() and not (directory / "trace-summary.json").exists()
    assert all("reasoning" not in options for _, options in client[0].calls)
    if probe == "D1":
        assert not client[0].calls[0][1].get("tools")
    assert events[-1]["event"] == "terminated"
    assert any(e["event"] == "inference.start" and e["call_number"] == 1 for e in events)
    assert any(e["event"] == "inference.end" and e["output_tokens"] == 2 for e in events)
    assert "app/source.py" not in repr(events) and MODULE.strip() not in repr(events)
    if probe in ("D3", "D4", "D5"):
        assert any(e["event"] == "target.changed" and e["created"] == 1 for e in events)


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
def test_latched_tool_failure_stops_loop_and_preserves_existing_write(tmp_path, monkeypatch):
    blocks = [write("target_probe.py", MODULE), *(
        write(f"../target_bad{n}.py", MODULE) for n in range(3)
    ), write("target_unreachable.py", MODULE)]
    directory, record = asyncio.run(qualify(
        tmp_path, monkeypatch, "D3", lambda mw: ScriptedClient(blocks, mw),
    ))
    assert record["termination_reason"] == "consecutive_tool_failures"
    assert record["target_files"] == ["target_probe.py"]
    assert not (directory / "evaluations").exists()


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
def test_missing_target_deadline_cancels_pending_inference(tmp_path, monkeypatch):
    cancelled = []

    class Stall(ScriptedClient):
        async def _inner_get_response(self, **kwargs):
            try:
                await asyncio.Future()
            finally:
                cancelled.append(True)

    # Allow SDK startup after Docker setup, but keep the test well below the real budget.
    def factory(middleware):
        age = time.monotonic() - middleware.ctx.budget.started
        monkeypatch.setattr(Progress, "deadlines", lambda progress: iter([(age + 0.25, "no_nonempty_target")]))
        return Stall([], middleware)

    _, record = asyncio.run(qualify(tmp_path, monkeypatch, "D3", factory))
    assert cancelled and record["termination_reason"] == "no_nonempty_target"
    assert record["artifact_status"] == "EMPTY"


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
def test_interrupted_tool_is_drained_before_audited_export(tmp_path, monkeypatch):
    async def exercise():
        writing = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        execute = DockerWorkspace.exec
        export = DockerWorkspace.stop_and_export
        order = []

        def block_write(workspace, *args, **kwargs):
            if kwargs.get("data") == MODULE.encode():
                loop.call_soon_threadsafe(writing.set)
                assert release.wait(5)
                try:
                    return execute(workspace, *args, **kwargs)
                finally:
                    order.append("writer_done")
            return execute(workspace, *args, **kwargs)

        def record_export(workspace, policy):
            order.append("export")
            return export(workspace, policy)

        monkeypatch.setattr(DockerWorkspace, "exec", block_write)
        monkeypatch.setattr(DockerWorkspace, "stop_and_export", record_export)
        attempt = asyncio.create_task(qualify(
            tmp_path, monkeypatch, "D3", lambda mw: ScriptedClient([write("target_probe.py", MODULE)], mw),
        ))
        await asyncio.wait_for(writing.wait(), 30)
        attempt.cancel()
        try:
            await asyncio.sleep(0.03)
            assert not attempt.done() and not order
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await attempt
        assert order == ["writer_done", "export"]
        [saved] = (tmp_path / "artifacts" / "sanka-migration" / "maf-diagnostics").glob("*/generation.json")
        assert json.loads(saved.read_text())["target_files"] == ["target_probe.py"]

    asyncio.run(exercise())
