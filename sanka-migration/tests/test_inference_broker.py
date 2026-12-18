import asyncio
import json
import time

import httpx
import pytest
from copilot.copilot_request_handler import CopilotRequestContext
from sanka_harness.inference_broker import (
    MAX_TOKENS,
    MESSAGES,
    RESPONSES,
    InferenceBroker,
    foundry_messages,
    foundry_responses,
)

MODEL = "claude-opus-5-5"
ENDPOINT = "https://mock.services.ai.azure.com/api/projects/test"
BODY = {"model": MODEL, "max_tokens": 64, "stream": True,
        "messages": [{"role": "user", "content": "private-fixture"}]}


async def mock_token():
    return "host-only-test-token"


class Chunks(httpx.AsyncByteStream):
    def __init__(self, content: bytes):
        self.content = content

    async def __aiter__(self):
        for offset in range(0, len(self.content), 251):
            yield self.content[offset:offset + 251]


@pytest.mark.parametrize("endpoint", ["http://mock.services.ai.azure.com",
    "https://mock.services.ai.azure.com.evil.invalid", "https://user@mock.services.ai.azure.com",
    "https://mock.services.ai.azure.com:8080", "https://mock.services.ai.azure.com/?redirect=elsewhere"])
def test_foundry_endpoint_rejects_noncanonical_hosts(endpoint):
    with pytest.raises(ValueError):
        foundry_messages(endpoint)


def test_broker_shared_budget_headers_and_sse():
    async def run():
        upstream = []
        events = []

        def respond(request):
            upstream.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                stream=Chunks(b'data: {"type":"message_start","message":{"usage":{"input_tokens":8}}}\n\n'
                        b'data: {"type":"message_delta","usage":{"output_tokens":4}}\n\n'
                        b'data: {"type":"message_stop"}\n\n'))

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            broker = InferenceBroker(http, project_endpoint=ENDPOINT, model=MODEL,
                get_token=mock_token, deadline=time.monotonic() + 10, max_requests=1,
                emit=lambda name, **fields: events.append((name, fields)))
            ctx = CopilotRequestContext("test", "http", MESSAGES, {}, asyncio.Event())
            request = httpx.Request("POST", MESSAGES, json=BODY,
                                    headers={"Authorization": "untrusted", "X-Metadata": "private-fixture",
                                             "anthropic-beta": "thinking-binding-controls-2026-08-01"})
            assert (await broker.send_request(httpx.Request("POST", MESSAGES + "?alternate=1", json=BODY), ctx)).status_code == 403
            assert (await broker.send_request(httpx.Request("POST", MESSAGES, json={**BODY, "model": "other"}), ctx)).status_code == 400
            assert (await broker.send_request(httpx.Request("POST", MESSAGES, json=BODY,
                    headers={"anthropic-beta": "unapproved"}), ctx)).status_code == 400
            assert (await broker.send_request(httpx.Request("POST", MESSAGES, content=b"x" * (2**21 + 1)), ctx)).status_code == 413
            response = await broker.send_request(request, ctx)
            assert response.status_code == 200 and broker.active == 1
            assert (await broker.send_request(request, ctx)).status_code == 429
            assert b"message_stop" in await response.aread()
            assert broker.active == 0
            assert (await broker.send_request(request, ctx)).status_code == 429
            broker.deadline = 0
            assert (await broker.send_request(request, ctx)).status_code == 408

        assert len(upstream) == 1
        assert str(upstream[0].url) == "https://mock.services.ai.azure.com/anthropic/v1/messages"
        assert upstream[0].headers["authorization"] == "Bearer host-only-test-token"
        assert upstream[0].headers["anthropic-beta"] == "thinking-binding-controls-2026-08-01"
        assert "x-metadata" not in upstream[0].headers
        assert json.loads(upstream[0].content) == BODY
        assert ("copilot.provider_usage", {"stream_complete": True, "input_tokens": 8, "output_tokens": 4}) in events
        assert "private-fixture" not in str(events) and "host-only-test-token" not in str(events)

    asyncio.run(run())


def test_broker_does_not_follow_upstream_redirects():
    async def run():
        urls = []

        def redirect(request):
            urls.append(str(request.url))
            return httpx.Response(307, headers={"Location": "https://unrelated.invalid/credential-trap"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(redirect), follow_redirects=True) as http:
            broker = InferenceBroker(http, project_endpoint=ENDPOINT, model=MODEL, get_token=mock_token,
                                     deadline=time.monotonic() + 10, emit=lambda *_a, **_kw: None)
            ctx = CopilotRequestContext("test", "http", MESSAGES, {}, asyncio.Event())
            reply = await broker.send_request(httpx.Request("POST", MESSAGES, json=BODY), ctx)
            assert reply.status_code == 502 and broker.active == 0
        assert urls == [foundry_messages(ENDPOINT)]

    asyncio.run(run())


def test_openai_responses_are_bounded_host_authenticated_and_accounted():
    async def run():
        upstream, events = [], []

        def respond(request):
            upstream.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                stream=Chunks(b'data: {"type":"response.completed","response":{"status":"completed",'
                              b'"usage":{"input_tokens":8,"output_tokens":4,'
                              b'"input_tokens_details":{"cached_tokens":3}}}}\n\ndata: [DONE]\n\n'))

        body = {"model": "gpt-5.4", "stream": True, "reasoning": {"effort": "medium"},
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "private-fixture"}]},
                          {"type": "function_call", "call_id": "call", "name": "view", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": "call", "output": "private-fixture"}],
                "tools": [{"type": "function", "name": "view", "parameters": {"type": "object"}}]}
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            broker = InferenceBroker(http, project_endpoint=ENDPOINT, model="gpt-5.4", provider="openai",
                get_token=mock_token, deadline=time.monotonic() + 10, max_requests=1,
                emit=lambda name, **fields: events.append((name, fields)))
            ctx = CopilotRequestContext("test", "http", RESPONSES, {}, asyncio.Event())
            request = httpx.Request("POST", RESPONSES, json=body,
                                   headers={"Authorization": "untrusted", "X-Metadata": "private-fixture"})
            assert (await broker.send_request(httpx.Request("POST", MESSAGES, json=body), ctx)).status_code == 403
            response = await broker.send_request(request, ctx)
            assert response.status_code == 200 and broker.active == 1
            await response.aread()
            assert broker.active == 0 and broker.completed_streams == 1
            assert (await broker.send_request(request, ctx)).status_code == 429
        assert str(upstream[0].url) == foundry_responses(ENDPOINT)
        assert upstream[0].headers["authorization"] == "Bearer host-only-test-token"
        assert "x-metadata" not in upstream[0].headers and "anthropic-version" not in upstream[0].headers
        assert json.loads(upstream[0].content) == {**body, "store": False, "max_output_tokens": MAX_TOKENS}
        assert ("copilot.provider_usage", {"stream_complete": True, "input_tokens": 8,
                "output_tokens": 4, "cached_input_tokens": 3}) in events
        assert "private-fixture" not in repr(events) and "host-only-test-token" not in repr(events)
    asyncio.run(run())


@pytest.mark.parametrize("patch", [
    {"model": "other"},
    {"store": True},
    {"stream": "true"},
    {"previous_response_id": "unrelated"},
    {"max_output_tokens": MAX_TOKENS + 1},
    {"input": [{"role": "user", "content": [{"type": "input_file", "file_url": "https://other.invalid"}]}]},
    {"tools": [{"type": "web_search"}]},
])
def test_openai_rejects_unapproved_request_shapes_before_authentication(patch):
    async def run():
        async def token():
            pytest.fail("Rejected payload must not acquire credentials")

        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda _: pytest.fail("Rejected payload must not reach Azure"))) as http:
            broker = InferenceBroker(http, project_endpoint=ENDPOINT, model="gpt-5.4", provider="openai",
                get_token=token, deadline=time.monotonic() + 10, emit=lambda *_a, **_kw: None)
            ctx = CopilotRequestContext("test", "http", RESPONSES, {}, asyncio.Event())
            response = await broker.send_request(httpx.Request("POST", RESPONSES, json={
                "model": "gpt-5.4", "stream": True, "input": "test", **patch}), ctx)
            assert response.status_code == 400
            assert broker.requests == 0 and broker.active == 0
    asyncio.run(run())


def test_openai_incomplete_stream_is_not_a_completed_turn():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(
                200, headers={"content-type": "text/event-stream"},
                stream=Chunks(b'data: {"type":"response.incomplete"}\n\n'
                              b'data: {"type":"message_stop"}\n\ndata: [DONE]\n\n')))) as http:
            broker = InferenceBroker(http, project_endpoint=ENDPOINT, model="gpt-5.4", provider="openai",
                get_token=mock_token, deadline=time.monotonic() + 10, emit=lambda *_a, **_kw: None)
            ctx = CopilotRequestContext("test", "http", RESPONSES, {}, asyncio.Event())
            response = await broker.send_request(httpx.Request("POST", RESPONSES, json={
                "model": "gpt-5.4", "stream": True, "input": "test"}), ctx)
            await response.aread()
            assert broker.active == 0 and broker.completed_streams == 0
    asyncio.run(run())


@pytest.mark.parametrize(("status", "code", "completed"), [
    ("completed", 200, 1), ("incomplete", 502, 0), ("failed", 502, 0),
])
def test_openai_native_runtime_json_responses(status, code, completed):
    async def run():
        upstream = []

        def respond(request):
            upstream.append(json.loads(request.content))
            return httpx.Response(200, json={"status": status, "output": [],
                "usage": {"input_tokens": 8, "output_tokens": 4, "input_tokens_details": None}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            broker = InferenceBroker(http, project_endpoint=ENDPOINT, model="gpt-5.4", provider="openai",
                get_token=mock_token, deadline=time.monotonic() + 10, emit=lambda *_a, **_kw: None)
            ctx = CopilotRequestContext("test", "http", RESPONSES, {}, asyncio.Event())
            reply = await broker.send_request(httpx.Request("POST", RESPONSES, json={
                "model": "gpt-5.4", "input": "test"}), ctx)
            assert reply.status_code == code
            assert broker.completed_streams == completed and broker.active == 0
            assert upstream == [{"model": "gpt-5.4", "input": "test",
                                 "store": False, "max_output_tokens": MAX_TOKENS}]
    asyncio.run(run())
