"""Offline integration tests for MAF routing over a single native session."""

import asyncio
from functools import partial
from unittest.mock import AsyncMock, MagicMock

import pytest
from sanka_harness import copilot_native as native
from sanka_harness import maf_native_workflow as workflow
from sanka_harness.maf_comparison import LANES
from sanka_harness.observability import AGENTS
from sanka_harness.runner import run_generation
from test_foundation import prepare
from test_inference_broker import ENDPOINT, mock_token


@pytest.mark.parametrize(
    "results,status",
    [
        (["passed"], "COMPLETED"),
        (["target_boot", "passed"], "COMPLETED"),
        (["legacy_modules"] * 3, "LIMIT_REACHED"),
        (["check_timeout"], "TIMEOUT"),
        (["database_setup"], "ERROR"),
    ],
)
def test_equivalent_turns(results, status):
    async def run(route):
        checks = iter(results)
        send = AsyncMock()
        events = []
        outcome = await native._verified_turns(
            send, native.PROMPT, lambda: next(checks), lambda e, **kw: events.append((e, kw)), route
        )
        assert outcome.execution_status == status
        assert send.await_count == len(results)
        return outcome, send.await_args_list, events

    assert asyncio.run(run(None)) == asyncio.run(run(workflow.workflow_loop))


def test_hybrid_session(tmp_path, monkeypatch):
    assert AGENTS["hybrid-native"] == "sanka-hybrid-native"
    assert LANES["hybrid-native"].startswith("23")
    assert native.MAX_DEVELOPMENT_REPAIRS == workflow.MAX_REPAIRS == 2
    run = prepare(tmp_path)
    sandbox = MagicMock()
    sandbox.__enter__.return_value = sandbox
    sandbox.stop_and_export.return_value = run.source | {"target_app.py": b"app = 1"}
    monkeypatch.setattr(native, "DockerWorkspace", lambda *_: sandbox)
    monkeypatch.setattr(native, "verify_runtime", AsyncMock())
    checks = MagicMock(side_effect=["target_boot", "passed"])
    monkeypatch.setattr(native, "verify_development", checks)
    session = MagicMock()
    session.disconnect = AsyncMock()
    client = MagicMock()
    client.__aenter__.return_value = client
    client.create_session = AsyncMock(return_value=session)

    def connect(workspace, broker):
        async def respond(*args, **kwargs):
            broker.completed_streams += 1
            return object()

        session.send_and_wait = AsyncMock(side_effect=respond)
        return client

    monkeypatch.setattr(native, "_client", connect)
    route = AsyncMock(wraps=workflow.workflow_loop)
    adapter = partial(
        native.migrate_native,
        image="fake",
        project_endpoint=ENDPOINT,
        get_token=mock_token,
        provider="anthropic",
        orchestrate=route,
    )
    result = asyncio.run(run_generation(run, adapter))
    assert result.record["execution_status"] == "COMPLETED", result.record
    assert result.record["artifact_status"] == "PRESENT"
    assert result.record["acceptance"] == "NOT_EVALUATED"
    route.assert_awaited_once()
    client.create_session.assert_awaited_once()
    session.disconnect.assert_awaited_once()
    assert session.send_and_wait.await_count == checks.call_count == 2
    assert "did not boot" in session.send_and_wait.await_args.args[0]
    sandbox.stop_and_export.assert_called_once()


def test_native_tool_count(tmp_path):
    import json

    from sanka_harness.contracts import write_once
    from sanka_harness.maf_comparison import comparison

    run = prepare(tmp_path)
    folder = tmp_path / "hybrid-native" / "trial"
    folder.mkdir(parents=True)
    write_once(
        folder / "run.json",
        {"schema_version": "v1", "run_id": "trial", "policy": {"model": run.policy.model}},
    )
    write_once(
        folder / "generation.json",
        {"task_id": run.task.task_id, "tool_attempts": 0, "execution_status": "TIMEOUT"},
    )
    (folder / "events.jsonl").write_text(
        "".join(
            json.dumps({"event": e}) + "\n"
            for e in ["copilot.tool_started", "copilot.development_repair", "copilot.tool_started"]
        )
    )
    row = comparison(tmp_path, run.task, run.policy.model)[-1]
    assert row["Tools"] == 2 and row["Repairs"] == 1
    assert row["Grade"] == "NOT_EVALUATED"
