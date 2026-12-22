"""Offline tests run the real MAF and Foundry SDKs against scripted HTTP responses."""

import asyncio
import json
import os
from functools import partial
from unittest.mock import MagicMock

import httpx2
import pytest
from azure.core.credentials import AccessToken
from sanka_harness import Pilot, RunPolicy, Task, prepare_run
from sanka_harness import maf_native_agent as maf
from sanka_harness import maf_native_workflow as workflow
from sanka_harness.contracts import digest_files
from sanka_harness.observability import Observability


class OfflineCredential:
    def get_token(self, *args, **kwargs):
        return AccessToken("offline-only", 4102444800)


def write(text="app = 1", path="target_app.py"):
    return ("write_file", {"path": path, "content": text})


@pytest.fixture(params=[maf, workflow], ids=["22a", "22b"])
def simulate(tmp_path, monkeypatch, request):
    module = request.param
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    source = {"manage.py": b"# source"}
    task = Task("drf-fastapi-001", "development", "CRUD", digest_files(source), digest_files(source))
    pilot = Pilot("a" * 40, task.task_digest, (task,))

    def run(script, checks=(), **limits):
        requests = []
        replies = iter(script)

        async def send(self, request, **kwargs):
            body = json.loads(request.content)
            requests.append(body)
            i = str(len(requests))
            item = next(replies, "unexpected")
            assert item != "unexpected", "Unexpected provider request"
            if item == "stall":
                await asyncio.sleep(5)
                raise AssertionError("Deadline did not interrupt request")
            if item is None:
                output = {
                    "type": "message",
                    "role": "assistant",
                    "id": "msg_" + i,
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "done", "annotations": []}],
                }
            else:
                name, args = item
                output = {
                    "type": "function_call",
                    "name": name,
                    "arguments": json.dumps(args),
                    "call_id": "call_" + i,
                    "id": "fc_" + i,
                    "status": "completed",
                }
            return httpx2.Response(
                200,
                request=request,
                json={
                    "id": "resp_" + i,
                    "object": "response",
                    "created_at": 1700000000,
                    "status": "completed",
                    "model": "claude-opus-5-5",
                    "output": [output],
                    "parallel_tool_calls": False,
                    "tools": body.get("tools", []),
                    "tool_choice": "auto",
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                },
            )

        monkeypatch.setattr(httpx2.AsyncClient, "send", send)
        checker = MagicMock(side_effect=checks)
        monkeypatch.setattr(maf, "check_snapshot", checker)
        prepared = prepare_run(
            tmp_path,
            pilot=pilot,
            task=task,
            source=source,
            policy=RunPolicy(requested_reasoning_effort="provider-default", **limits),
            architecture=module.ARCHITECTURE,
            revision="b" * 40,
            evaluator_identity={"upstream_commit": pilot.upstream_commit},
        )
        obs = Observability()
        adapter = partial(
            maf.migrate_maf if module is maf else workflow.migrate_workflow,
            obs=obs,
            image="offline",
            endpoint="https://offline.services.ai.azure.com/api/projects/offline",
            credential=OfflineCredential(),
        )
        try:
            result = asyncio.run(obs.generate(prepared, adapter, expected_stages=("execute",)))
            run.spans = obs.rows()
            assert not obs.errors
        finally:
            obs.close()
        return result, requests, checker, prepared.root

    return run


def test_real_maf_loop_and_wire_defaults(simulate):
    result, calls, check, root = simulate(
        [("list_files", {}), ("read_file", {"path": "manage.py"}), write(), ("check_python", {}), None],
        ["passed"],
    )
    assert maf.ready_for_evaluation(result), result.record
    assert {"migration.stage", "migration.test", "migration.tool"} <= {s["name"] for s in simulate.spans}
    assert "target_app.py" not in str(simulate.spans)
    assert "offline-only" not in str(simulate.spans)
    assert len(calls) == 5 and result.record["tool_attempts"] == 4
    assert all("reasoning" not in body and "max_output_tokens" not in body for body in calls)
    assert {t["name"] for t in calls[0]["tools"]} == {
        "list_files",
        "read_file",
        "write_file",
        "check_python",
    }
    assert check.call_args.args[1]["target_app.py"] == b"app = 1"
    assert (root / "events.jsonl").read_text().count("maf.first_write") == 1
    assert result.record["usage"]["observation_count"] == 1
    assert result.record["acceptance"] == "NOT_EVALUATED"


def test_repair_preserves_workspace(simulate):
    result, calls, check, root = simulate(
        [write(), None, write("app = 2"), None], ["target_boot", "passed"]
    )
    assert maf.ready_for_evaluation(result)
    assert check.call_count == 2
    assert "did not boot" in json.dumps(calls[2])
    assert (root / "candidate/overlay/target_app.py").read_bytes() == b"app = 2"


@pytest.mark.parametrize("code,status", [("database_setup", "ERROR"), ("check_timeout", "TIMEOUT")])
def test_check_failures_preserve_files(simulate, code, status):
    result, _, check, _ = simulate([write(), None], [code])
    assert result.record["execution_status"] == status and check.call_count == 1
    assert result.record["artifact_status"] == "PRESENT"
    assert not maf.ready_for_evaluation(result)


def test_bounded_repair(simulate):
    result, _, check, _ = simulate(
        [write(), None, write("a=2"), None, write("a=3"), None], ["target_boot"] * 3
    )
    assert result.record["execution_status"] == "LIMIT_REACHED"
    assert check.call_count == 3 and not maf.ready_for_evaluation(result)


def test_noop_repair_stops(simulate):
    result, _, check, _ = simulate([write(), None, None], ["legacy_modules"])
    assert result.record["termination_reason"] == "repair_made_no_change"
    assert check.call_count == 1


def test_original_protected(simulate):
    result, _, check, root = simulate([write(path="manage.py"), None])
    assert result.record["denied_attempts"] == 1
    assert (root / "workspace/manage.py").read_bytes() == b"# source"
    assert result.record["artifact_status"] == "EMPTY"
    assert not check.called and not maf.ready_for_evaluation(result)


def test_first_write_timeout(simulate, monkeypatch):
    monkeypatch.setattr(maf, "FIRST_WRITE_SECONDS", 1.5)
    result, calls, check, _ = simulate(["stall"])
    assert len(calls) == 1 and result.record["execution_status"] == "TIMEOUT"
    assert result.record["termination_reason"] == "first_write_timeout"
    assert not check.called and not maf.ready_for_evaluation(result)


def test_snapshot_integrity(monkeypatch):
    sandbox = MagicMock()
    sandbox.__enter__.return_value = sandbox
    sandbox.exec.return_value = b"passed"
    sandbox.stop_and_export.return_value = {"extra.py": b""}
    monkeypatch.setattr(maf, "DockerWorkspace", lambda *a: sandbox)
    with pytest.raises(ValueError, match="workspace changed"):
        maf.check_snapshot("image", {}, RunPolicy(), 10)
    sandbox.__exit__.assert_called_once()


def test_total_timeout_keeps_successful_write(simulate):
    result, calls, check, _ = simulate([write(), "stall"], generation_seconds=2)
    assert len(calls) == 2
    assert result.record["execution_status"] == "TIMEOUT"
    assert result.record["artifact_status"] == "PRESENT"
    assert not check.called and not maf.ready_for_evaluation(result)


def test_tool_budget_shared_across_repairs(simulate):
    result, _, check, _ = simulate([write(), None], ["target_boot"], tool_attempts=1)
    assert result.record["termination_reason"] == "tool_budget"
    assert check.call_count == 1
    assert not maf.ready_for_evaluation(result)


def test_redacted_startup_failure(simulate, monkeypatch):
    def broken(**kwargs):
        raise TypeError("sensitive-payload")

    monkeypatch.setattr(maf, "FoundryChatClient", broken)
    result, calls, check, root = simulate([])
    assert not calls and not check.called
    assert result.record["termination_reason"] == "startup_TypeError"
    events = (root / "events.jsonl").read_text()
    assert "sensitive-payload" not in events and "broken" in events


def test_saved_comparison(simulate, tmp_path):
    from sanka_harness.contracts import GATES, read_json, write_once
    from sanka_harness.maf_comparison import comparison

    result, _, _, root = simulate([write(), None], ["passed"])
    lane = result.record["architecture"]
    meta = read_json(root / "run.json")
    task = Task(**meta["task"])
    model = meta["policy"]["model"]
    report = {
        "schema_version": "sanka-bench/result/v0.2",
        "status": "passed",
        "fully_migrated": True,
        "hard_gates": dict.fromkeys(GATES, True),
        "task_id": task.task_id,
        "candidate_id": result.candidate.candidate_id,
        "provenance": {
            "task_digest": task.task_digest,
            "source_digest": task.source_digest,
            "candidate_digest": result.candidate.digest,
        },
    }
    folder = root / "evaluations" / "eval-1"
    folder.mkdir(parents=True)
    write_once(
        folder / "evaluation.json",
        {
            "generation_id": root.name,
            "candidate_digest": result.candidate.digest,
            "acceptance": "PASS",
            "evaluation_seconds": 10,
        },
    )
    write_once(folder / "result.json", report)
    (tmp_path / lane).mkdir()
    run = root.rename(tmp_path / lane / root.name)
    rows = comparison(tmp_path, task, model)
    row = next(r for r in rows if r.get("Run") == run.name)
    assert row["Gates"] == "8/8" and row["Sum s"] == result.record["agent_seconds"] + 10
    assert row["First write s"] is not None and row["Repairs"] == 0
    assert all(r["Grade"] == "No matching run" for r in comparison(tmp_path, task, "different"))
    (run / "evaluations/eval-1/result.json").write_text(json.dumps({**report, "candidate_id": "wrong"}))
    assert any(r["Grade"] == "Unverified report" for r in comparison(tmp_path, task, model))


def test_legacy_and_latest_attempt(tmp_path):
    from sanka_harness.contracts import GATES, write_once
    from sanka_harness.maf_comparison import comparison, table

    digest = digest_files({"source": b"data"})
    task = Task("drf-fastapi-001", "development", "CRUD", digest, digest)
    for name in ("20260101", "20260102"):
        p = tmp_path / "maf" / name
        p.mkdir(parents=True)
        write_once(
            p / "provenance.json", {"model_requested": "fixed", "task": {"task_id": task.task_id}}
        )
    p = tmp_path / "maf" / "20260101"
    write_once(
        p / "summary.json",
        {
            "acceptance": "PASS",
            "task_id": task.task_id,
            "candidate_digest": digest,
            "candidate_id": "first",
            "input_tokens": 20,
            "output_tokens": 10,
            "evaluation_seconds": 2,
            "agent_seconds": 1,
        },
    )
    write_once(
        p / "result.json",
        {
            "schema_version": "sanka-bench/result/v0.2",
            "status": "passed",
            "fully_migrated": True,
            "hard_gates": dict.fromkeys(GATES, True),
            "task_id": task.task_id,
            "candidate_id": "first",
            "provenance": {"candidate_digest": digest, "task_digest": digest, "source_digest": digest},
        },
    )
    write_once(tmp_path / "maf" / "20260102" / "generation.json", {"agent_error": "TimeoutError"})
    assert comparison(tmp_path, task, "fixed")[0]["Execution"] == "TIMEOUT"
    rows = comparison(tmp_path, task, "fixed", all_runs=True)
    assert rows[1]["Sum s"] == 3 and rows[1]["Input"] == 20
    assert "8/8" in table(rows)
    assert "20260102" in table(rows, details=True)


def test_cloud_filter_and_link(monkeypatch):
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from sanka_harness import evaluator

    exporter_module = pytest.importorskip("azure.monitor.opentelemetry.exporter")
    sink = InMemorySpanExporter()
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
    monkeypatch.setattr(trace, "set_tracer_provider", lambda provider: None)
    monkeypatch.setattr(
        exporter_module.AzureMonitorTraceExporter, "from_connection_string", lambda *args, **kwargs: sink
    )
    monkeypatch.setattr(evaluator, "evaluate_candidate", lambda *a, **k: {"acceptance": "PASS"})
    obs = Observability(connection_string="fake", harness_only=True)
    try:
        assert obs.cloud_enabled
        with obs.root(
            run_id="abc", task_id="drf-fastapi-001", architecture=workflow.ARCHITECTURE
        ) as root:
            obs._generation_contexts["abc"] = root.get_span_context()
            with obs.provider.get_tracer("external").start_as_current_span("sensitive") as other:
                other.set_attribute("raw", "secret")
            with obs.step("migration.test", stage_name="validate"):
                pass
        task = MagicMock(task_id="drf-fastapi-001")
        obs.evaluate(None, task, None, None, generation_id="abc", architecture=workflow.ARCHITECTURE)
        assert obs.flush()
        sent = sink.get_finished_spans()
        assert [s.name for s in sent] == [
            "migration.test",
            "invoke_agent sanka-maf-workflow-v2",
            "migration.evaluate",
        ]
        assert sent[-1].links[0].context == sent[-2].context
        assert all("secret" not in s.to_json() for s in sent)
    finally:
        obs.close()
