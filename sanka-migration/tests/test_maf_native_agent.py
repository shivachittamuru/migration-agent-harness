import asyncio
import json
import os
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import httpx
import pytest
from agent_framework import Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, Content, FunctionInvocationLayer, Message, tool
from agent_framework.exceptions import ChatClientException
from agent_framework.foundry import FoundryChatClient
from openai import AsyncOpenAI
from sanka_harness.contracts import RunPolicy, digest_files
from sanka_harness.maf_experiment import generation_diagnostics
from sanka_harness.maf_native_agent import (
    D6_PROMPT, MAF_MAX_OUTPUT_TOKENS, CodingAgent, InferenceMeasurements, Measurements,
    ProbeOptions, migrate_maf, single_agent, verify_sdk,
)
from sanka_harness.observability import Observability
from sanka_harness.runner import prepare_run, run_generation
from sanka_harness.sandbox import DockerWorkspace, _run, image_id
from test_foundation import IDENTITY, PILOT, SOURCE, TASK, prepare


class ScriptedClient(FunctionInvocationLayer, ChatMiddlewareLayer, BaseChatClient):
    def __init__(self, blocks, middleware):
        super().__init__(middleware=[middleware])
        self.blocks = iter(blocks)
        self.calls = []

    async def _inner_get_response(self, *, messages, stream, options, **kwargs):
        assert not stream
        self.calls.append((messages, options))
        block = next(self.blocks)
        return ChatResponse(messages=Message("assistant", [block]),
                            finish_reason="tool_calls" if block.type == "function_call" else "stop",
                            model="scripted", usage_details={"input_token_count": 5, "output_token_count": 2,
                                                            "reasoning_output_token_count": 1})


def test_pinned_maf_packages():
    verify_sdk()


@pytest.mark.parametrize("explicit_session", [False, True])
def test_d6_benchmark_repairs_with_self_contained_context_and_a_hard_bound(explicit_session):
    async def exercise():
        ctx = SimpleNamespace(remaining_seconds=900, policy=RunPolicy(), recorder=SimpleNamespace(
            event=lambda *_args, **_fields: None, usage=lambda _: None))
        measure = Measurements(ctx, None)
        client = ScriptedClient([Content.from_text("attempt") for _ in range(3)], InferenceMeasurements(ctx, measure))

        @tool
        def terminal(command: str) -> str:
            """Run a sandbox command."""
            raise AssertionError(command)

        @tool
        def list_files() -> str:
            """List one fixture file."""
            return "fixture.py"

        agent = CodingAgent(client, SimpleNamespace(register=lambda: [terminal, list_files]), ctx, measure,
                            ProbeOptions(use_session=explicit_session))
        outcome = await single_agent(agent, lambda: "target_boot", measure)
        assert outcome.execution_status == "LIMIT_REACHED"
        assert len(client.calls) == 3
        for messages, options in client.calls:
            assert "reasoning" not in options and options["max_tokens"] == 8192
            assert [tool.name for tool in options["tools"]] == ["list_files"]
            assert D6_PROMPT in messages[-1].text
        for messages, _ in client.calls[1:]:
            assert "Mandatory development verification failed" in messages[-1].text
            assert "target files already in the workspace" in messages[-1].text
        assert any(message.role == "assistant" for message in client.calls[1][0]) is explicit_session

    asyncio.run(exercise())


def test_pinned_foundry_sdk_serializes_responses_request_options():
    async def exercise():
        def capture(request):
            assert request.url.path.endswith("/responses")
            sent.append(json.loads(request.content))
            return httpx.Response(400, json={"error": {"message": "offline probe"}})

        sent = []
        transport = httpx.MockTransport(capture)
        for options in (None, {"reasoning": {"effort": "medium"}, "max_tokens": 48_000},
                        {"reasoning": {"effort": "medium"}, "max_tokens": MAF_MAX_OUTPUT_TOKENS}):
            raw = AsyncOpenAI(base_url="https://mock.invalid/openai/v1", api_key="offline",
                              max_retries=0, http_client=httpx.AsyncClient(transport=transport))
            project = SimpleNamespace(get_openai_client=lambda **_: raw)
            client = FoundryChatClient(project_client=project, model="claude-opus-5-5")
            try:
                with pytest.raises(ChatClientException, match="offline probe"):
                    await Agent(client=client).run("offline", options=options)
            finally:
                await client.close()
        baseline, historical, current = sent
        assert not {"reasoning", "max_output_tokens"} & baseline.keys()
        assert historical["max_output_tokens"] == 48_000
        assert current["max_output_tokens"] == 8_192
        assert historical["reasoning"] == current["reasoning"] == {"effort": "medium"}
        assert all("max_tokens" not in request for request in sent)

    asyncio.run(exercise())


def test_inference_timeout_uses_remaining_budget_and_records_call(monkeypatch):
    async def exercise():
        rows = []
        ctx = SimpleNamespace(remaining_seconds=0.01, recorder=SimpleNamespace(
            event=lambda event, **fields: rows.append((event, fields))))
        monkeypatch.setattr("sanka_harness.maf_native_agent.MAF_CALL_SECONDS", 0.02)
        middleware = InferenceMeasurements(ctx, Measurements(ctx, None))

        async def stall():
            await asyncio.Future()

        with pytest.raises(TimeoutError):
            await middleware.process(SimpleNamespace(result=None), stall)
        [(event, row)] = rows
        assert event == "maf_native.inference"
        assert row["timeout_seconds"] == 0.01 and row["status"] == "TIMEOUT"
        assert row["call_number"] == 1

    asyncio.run(exercise())


def test_pinned_foundry_timeout_wraps_each_responses_request(monkeypatch):
    async def exercise():
        requests, events, invoked, cancelled = [], [], [], []

        @tool
        def list_files() -> str:
            """List one fixture file."""
            invoked.append(True)
            return "fixture.py"

        async def respond(request):
            requests.append(json.loads(request.content))
            if len(requests) == 2:
                try:
                    await asyncio.Future()
                finally:
                    cancelled.append(True)
            return httpx.Response(200, json={
                "id": "resp_1", "object": "response", "created_at": 0,
                "model": "mock", "status": "completed", "output": [{
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "list_files", "arguments": "{}", "status": "completed",
                }],
                "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25,
                          "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens_details": {"reasoning_tokens": 0}},
            })

        ctx = SimpleNamespace(remaining_seconds=60, policy=RunPolicy(), recorder=SimpleNamespace(
            event=lambda event, **fields: events.append((event, fields)), usage=lambda _: None))
        raw = AsyncOpenAI(base_url="https://mock.invalid/openai/v1", api_key="offline", max_retries=0,
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
        client = FoundryChatClient(project_client=SimpleNamespace(get_openai_client=lambda **_: raw),
                                   model="claude-opus-5-5",
                                   middleware=[InferenceMeasurements(ctx, Measurements(ctx, None))])
        monkeypatch.setattr("sanka_harness.maf_native_agent.MAF_CALL_SECONDS", 0.5)
        try:
            with pytest.raises(TimeoutError):
                await Agent(client=client, tools=[list_files]).run(
                    "offline", options={"max_tokens": MAF_MAX_OUTPUT_TOKENS})
        finally:
            await client.close()
        assert invoked == cancelled == [True]
        assert len(requests) == 2
        assert all(req["max_output_tokens"] == 8192 and "reasoning" not in req for req in requests)
        assert any(item.get("output") == "fixture.py" for item in requests[1]["input"])
        assert [(r["call_number"], r["status"]) for _, r in events] == [(1, "OK"), (2, "TIMEOUT")]
        assert events[0][1]["output_tokens"] == 5

    asyncio.run(exercise())


def test_empty_timeout_diagnostics_distinguish_export_from_evaluation(tmp_path):
    (tmp_path / "generation.json").write_text(json.dumps({
        "execution_status": "TIMEOUT", "termination_reason": "Deadline reached",
        "artifact_status": "EMPTY", "target_files": [],
    }))
    events = [
        {"event": "maf_native.export", "status": "OK"},
        {"event": "maf_native.inference", "status": "OK", "seconds": 230.613},
        {"event": "maf_native.tool", "sequence": 3, "status": "ERROR", "exit_code": 2, "command": "private"},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    (tmp_path / "usage.jsonl").write_text(json.dumps({"observation_id": "maf-call-1", "output_tokens": 18_932}))
    result = generation_diagnostics(tmp_path)
    assert result["sandbox"] == {"export": "OK"}
    assert result["evaluation_attempts"] == result["verification_runs"] == 0
    assert result["longest_model_call_seconds"] == 230.613
    assert result["model_calls"][0]["output_tokens"] == 18_932
    assert result["first_target_observed_seconds"] is None
    assert result["tool_failures"] == [{"sequence": 3, "status": "ERROR", "exit_code": 2}]


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
def test_maf_tools_repair_legacy_import_and_freeze_candidate(tmp_path):
    async def exercise():
        target = (
            "from fastapi import FastAPI\napp = FastAPI()\n"
            "@app.get('/api/widgets/')\ndef widgets(): return []  # private source\n"
        )
        blocks = [
            Content.from_function_call("list", "list_files", arguments={}),
            Content.from_function_call("read", "read_file", arguments={"path": "app/source.py", "lines": 1}),
            Content.from_function_call("escape", "read_file", arguments={"path": "../app/source.py"}),
            Content.from_function_call("a", "terminal", arguments={
                "command": "set -e; ls; test ! -e /var/run/docker.sock; python -c 'print(\"x\" * 40000)'"}),
            Content.from_function_call("denied", "write_target", arguments={
                "path": "../target_escape.py", "content": "not written"}),
            Content.from_function_call("b", "write_target", arguments={
                "path": "target_app.py", "content": "import rest_framework\n" + target}),
            Content.from_text("done"),
            Content.from_function_call("c", "write_target", arguments={"path": "target_app.py", "content": target}),
            Content.from_text("repaired"),
        ]
        clients = []

        def factory(middleware):
            clients.append(ScriptedClient(blocks, middleware))
            return clients[-1]

        obs = Observability()
        try:
            source = {**SOURCE, "manage.py": b"import sys\nassert sys.argv[1] in ('test', 'migrate')\n"}
            task = replace(TASK, source_digest=digest_files(source))
            pilot = replace(PILOT, tasks=(task,))
            run = prepare_run(tmp_path, pilot=pilot, task=task, source=source, policy=RunPolicy(),
                              architecture="maf-native-agent",
                              revision="b" * 40, evaluator_identity=IDENTITY)
            result = await obs.generate(run, partial(migrate_maf, image=image_id(), client_factory=factory,
                                                     obs=obs))
            assert result.record["execution_status"] == "COMPLETED", result.record["termination_reason"]
            assert result.record["artifact_status"] == "PRESENT"
            rows = [json.loads(line) for line in (run.root / "events.jsonl").read_text().splitlines()]
            assert [r["status"] for r in rows if r["event"] == "maf_native.tool"] == [
                "OK", "OK", "DENIED", "OK", "DENIED", "OK", "OK"]
            terminal = next(r for r in rows if r.get("operation") == "terminal")
            assert terminal["exit_code"] == 0 and terminal["truncated"] is True
            calls = [r for r in rows if r["event"] == "maf_native.inference"]
            assert len(calls) == 9 and all(
                (r["input_tokens"], r["output_tokens"], r["reasoning_tokens"]) == (5, 2, 1) for r in calls)
            assert calls[0]["finish_reason"] == "tool_calls" and calls[-1]["finish_reason"] == "stop"
            [first_target] = [r for r in rows if r["event"] == "maf_native.first_target"]
            assert first_target["operation"] == "edit" and first_target["elapsed_seconds"] > 0
            assert [r["check_code"] for r in rows if r["event"] == "maf_native.verification"] == ["legacy_modules", "passed"]
            [timing] = [r for r in rows if r["event"] == "maf_native.timing"]
            phases = ("inference", "tool", "verification", "workflow", "sandbox_setup", "export", "cleanup", "unattributed")
            assert sum(timing[phase] for phase in phases) == pytest.approx(result.record["agent_seconds"], abs=0.1)
            assert timing["tool"] > 0 and timing["verification"] > 0
            assert timing["workflow"] == 0
            assert any(span["attributes"].get("gen_ai.agent.id") == "sanka-maf-native" for span in obs.rows())
            observed = result.record["usage"]
            assert observed["reported_totals"]["input_tokens"] == 45
            assert not observed["coverage_confirmed"] and result.record["estimated_model_usd"] is None
            assert all(options["reasoning"] == {"effort": "medium"} for _, options in clients[0].calls)
            assert "private source" not in repr(rows) + repr(obs.rows())
            tool_result = [str(c.result) for messages, _ in clients[0].calls for m in messages
                           for c in m.contents if c.type == "function_result" and c.call_id == "a"]
            assert tool_result and '"truncated": true' in tool_result[0] and len(tool_result[0]) < 17_000
            assert "README.md" in tool_result[0] and '"exit_code": 0' in tool_result[0]
            assert any(c.call_id == "read" and "x = 1" in str(c.result)
                       for messages, _ in clients[0].calls for m in messages for c in m.contents
                       if c.type == "function_result")
        finally:
            obs.close()
    asyncio.run(exercise())


@pytest.mark.skipif(os.environ.get("SANKA_NB21_DOCKER_TESTS") != "1", reason="requires coding image")
@pytest.mark.parametrize("interrupt", ["cancel", "timeout"])
def test_maf_interruption_stops_writers_and_freezes_partial_output(tmp_path, monkeypatch, interrupt):
    async def exercise():
        workspaces = []
        turn_started = asyncio.Event()

        def workspace_factory(*args):
            workspace = DockerWorkspace(*args)
            workspaces.append(workspace)
            return workspace

        async def execute(*_):
            workspaces[0].exec("python", "-IB", "-c",
                               "from pathlib import Path; Path('target_app.py').write_text('app=None')")
            turn_started.set()
            if interrupt == "timeout":
                raise TimeoutError
            await asyncio.Future()

        monkeypatch.setattr("sanka_harness.maf_native_agent.DockerWorkspace", workspace_factory)
        run = prepare(tmp_path)
        task = asyncio.create_task(run_generation(run, partial(migrate_maf, image=image_id(),
            client_factory=lambda middleware: ScriptedClient([], middleware), execution=execute)))
        if interrupt == "cancel":
            await asyncio.wait_for(turn_started.wait(), timeout=60)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task

        record = json.loads((run.root / "generation.json").read_text())
        assert record["execution_status"] == {"cancel": "CANCELLED", "timeout": "TIMEOUT"}[interrupt]
        assert record["artifact_status"] == "PRESENT" and record["acceptance"] == "NOT_EVALUATED"
        [workspace] = workspaces
        volumes = _run(workspace.docker, "volume", "ls", "--format", "{{.Name}}").decode().splitlines()
        assert workspace.volume not in volumes

    asyncio.run(exercise())
