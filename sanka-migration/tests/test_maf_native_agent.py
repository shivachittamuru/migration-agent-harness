"""Offline tests run the real MAF and Foundry SDKs against scripted HTTP responses."""

import asyncio
import json
import os
from functools import partial
from unittest.mock import MagicMock

import httpx2
import pytest
from azure.core.credentials import AccessToken
from sanka_harness import Pilot, RunPolicy, Task, prepare_run, run_generation
from sanka_harness import maf_native_agent as maf
from sanka_harness.contracts import digest_files


class OfflineCredential:
    def get_token(self, *args, **kwargs):
        return AccessToken("offline-only", 4102444800)


def write(text="app = 1", path="target_app.py"):
    return ("write_file", {"path": path, "content": text})


@pytest.fixture
def simulate(tmp_path, monkeypatch):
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
            architecture=maf.ARCHITECTURE,
            revision="b" * 40,
            evaluator_identity={"upstream_commit": pilot.upstream_commit},
        )
        adapter = partial(
            maf.migrate_maf,
            image="offline",
            endpoint="https://offline.services.ai.azure.com/api/projects/offline",
            credential=OfflineCredential(),
        )
        result = asyncio.run(run_generation(prepared, adapter, expected_stages=("execute",)))
        return result, requests, checker, prepared.root

    return run


def test_real_maf_loop_and_wire_defaults(simulate):
    result, calls, check, root = simulate(
        [("list_files", {}), ("read_file", {"path": "manage.py"}), write(), ("check_python", {}), None],
        ["passed"],
    )
    assert maf.ready_for_evaluation(result), result.record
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
