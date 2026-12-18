"""Use the SDK's LLM-inference RPC bridge as a single-route host broker."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Literal
from urllib.parse import urlsplit

import httpx
from copilot.copilot_request_handler import CopilotRequestContext, CopilotRequestHandler
from copilot.session import NamedProviderConfig

BASE_URL = "https://nb21.invalid/anthropic"
MESSAGES = BASE_URL + "/v1/messages"
OPENAI_BASE_URL = "https://nb21.invalid/openai/v1"
RESPONSES = OPENAI_BASE_URL + "/responses"
REQUEST_BYTES = 2 * 1024 * 1024
RESPONSE_BYTES = 8 * 1024 * 1024
REQUESTS = 40
MAX_TOKENS = 48_000
ANTHROPIC_VERSION = "2023-06-01"
ANTHROPIC_BETAS = {"thinking-binding-controls-2026-08-01", "mid-conversation-output-config-2026-07-01"}
MESSAGE_FIELDS = {
    "model", "max_tokens", "messages", "system", "tools", "tool_choice", "stream",
    "temperature", "top_p", "top_k", "stop_sequences", "thinking", "output_config",
}
RESPONSE_FIELDS = {
    "model", "input", "instructions", "tools", "tool_choice", "stream", "reasoning",
    "text", "max_output_tokens", "temperature", "top_p", "parallel_tool_calls",
    "store", "truncation", "include", "prompt_cache_key", "safety_identifier",
    "service_tier", "metadata", "context_management",
}
Provider = Literal["anthropic", "openai"]


def _foundry_route(project_endpoint: str, route: str) -> str:
    endpoint = urlsplit(project_endpoint)
    if not (endpoint.scheme == "https" and re.fullmatch(
            r"[a-z0-9][a-z0-9-]*\.services\.ai\.azure\.com", endpoint.hostname or "")
            and endpoint.username is None and endpoint.password is None and endpoint.port in (None, 443)
            and not endpoint.query and not endpoint.fragment):
        raise ValueError("Expected an approved HTTPS Azure AI Foundry project endpoint")
    return f"https://{endpoint.hostname}{route}"


def foundry_messages(project_endpoint: str) -> str:
    return _foundry_route(project_endpoint, "/anthropic/v1/messages")


def foundry_responses(project_endpoint: str) -> str:
    return _foundry_route(project_endpoint, "/openai/v1/responses")


def _text_content(content: object) -> bool:
    if isinstance(content, str):
        return True
    if not isinstance(content, list):
        return False
    for block in content:
        if not isinstance(block, dict):
            return False
        kind = block.get("type")
        if kind == "tool_result":
            result = block.get("content", "")
            if not (isinstance(result, str) or isinstance(result, list) and all(
                    isinstance(item, dict) and item.get("type") == "text" for item in result)):
                return False
        elif kind not in ("text", "thinking", "redacted_thinking", "tool_use"):
            return False
    return True


def _valid_payload(body: object, model: str) -> bool:
    if not isinstance(body, dict) or set(body) - MESSAGE_FIELDS or body.get("model") != model:
        return False
    tokens = body.get("max_tokens")
    messages = body.get("messages")
    tools = body.get("tools", [])
    return (
        type(tokens) is int and 0 < tokens <= MAX_TOKENS and body.get("stream") is True
        and _text_content(body.get("system", ""))
        and isinstance(messages, list) and bool(messages)
        and all(isinstance(msg, dict) and msg.get("role") in ("user", "assistant")
                and _text_content(msg.get("content")) for msg in messages)
        and isinstance(tools, list) and all(isinstance(tool, dict)
            and tool.get("type", "custom") == "custom"
            and isinstance(tool.get("input_schema"), dict) for tool in tools)
    )


def _response_text(content: object) -> bool:
    return isinstance(content, str) or isinstance(content, list) and all(
        isinstance(block, dict) and block.get("type") in ("input_text", "output_text", "refusal")
        for block in content)


def _response_item(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    kind = item.get("type", "message")
    if kind == "message":
        return (item.get("role") in ("system", "developer", "user", "assistant")
                and _response_text(item.get("content")))
    if kind == "function_call":
        return all(isinstance(item.get(key), str) for key in ("call_id", "name", "arguments"))
    if kind == "custom_tool_call":
        return all(isinstance(item.get(key), str) for key in ("call_id", "name", "input"))
    if kind in ("function_call_output", "custom_tool_call_output"):
        return isinstance(item.get("call_id"), str) and _response_text(item.get("output"))
    if kind == "reasoning":
        return isinstance(item.get("summary", []), list)
    return False


def _valid_response_payload(body: object, model: str) -> bool:
    if not isinstance(body, dict) or set(body) - RESPONSE_FIELDS or body.get("model") != model:
        return False
    tokens = body.get("max_output_tokens", MAX_TOKENS)
    inputs = body.get("input")
    tools = body.get("tools", [])
    return (
        type(tokens) is int and 0 < tokens <= MAX_TOKENS
        and type(body.get("stream", False)) is bool and body.get("store", False) is False
        and isinstance(body.get("instructions", ""), str)
        and (isinstance(inputs, str) and bool(inputs)
             or isinstance(inputs, list) and bool(inputs) and all(map(_response_item, inputs)))
        and isinstance(tools, list) and all(isinstance(tool, dict) and (
            tool.get("type") == "function" and isinstance(tool.get("parameters"), dict)
            or tool.get("type") == "custom" and isinstance(tool.get("format"), dict))
            for tool in tools)
    )


def _openai_usage(response: dict) -> dict[str, int]:
    values = response.get("usage") or {}
    usage = {name: values[name] for name in ("input_tokens", "output_tokens")
             if type(values.get(name)) is int and values[name] >= 0}
    cached = (values.get("input_tokens_details") or {}).get("cached_tokens")
    if type(cached) is int and cached >= 0:
        usage["cached_input_tokens"] = cached
    return usage


class _SSE(httpx.AsyncByteStream):
    def __init__(self, response: httpx.Response, broker: InferenceBroker, deadline: float,
                 cancelled: asyncio.Event):
        self.response = response
        self.broker = broker
        self.deadline = deadline
        self.cancelled = cancelled
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        total = 0
        usage: dict[str, int] = {}
        lines = bytearray()
        complete = False
        try:
            async with asyncio.timeout(self.deadline - time.monotonic()):
                async for chunk in self.response.aiter_raw():
                    if self.cancelled.is_set():
                        raise asyncio.CancelledError
                    total += len(chunk)
                    if total > RESPONSE_BYTES:
                        raise ValueError("Inference response size limit exceeded")
                    lines.extend(chunk)
                    while (pos := lines.find(b"\n")) >= 0:
                        line = bytes(lines[:pos]).strip()
                        del lines[:pos + 1]
                        if line.startswith(b"data:"):
                            if line[5:].strip() == b"[DONE]":
                                continue
                            event = json.loads(line[5:])
                            event_kind = event.get("type")
                            complete |= self.broker.provider == "anthropic" and event_kind == "message_stop"
                            if self.broker.provider == "anthropic" and event_kind in ("message_start", "message_delta"):
                                values = (event.get("message", {}) if event_kind == "message_start" else event).get("usage", {})
                                for name in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                             "cache_creation_input_tokens"):
                                    value = values.get(name)
                                    if type(value) is int and value >= 0:
                                        usage[name] = value
                            if self.broker.provider == "openai" and event_kind == "response.completed":
                                response = event.get("response", {})
                                complete |= response.get("status") == "completed"
                                usage.update(_openai_usage(response))
                    yield chunk
        finally:
            try:
                if complete:
                    self.broker.completed_streams += 1
                self.broker.emit("copilot.provider_usage", stream_complete=complete, **usage)
            finally:
                await self.aclose()

    async def aclose(self) -> None:
        if not self.closed:
            self.closed = True
            try:
                await self.response.aclose()
            finally:
                self.broker.active -= 1


class InferenceBroker(CopilotRequestHandler):
    """No listener or Azure credentials in Docker. Never forward runtime URLs or headers."""

    def __init__(self, client: httpx.AsyncClient, *, project_endpoint: str, model: str,
                 get_token: Callable[[], Awaitable[str]], deadline: float, emit: Callable,
                 max_requests: int = REQUESTS, provider: Provider = "anthropic"):
        if provider not in ("anthropic", "openai"):
            raise ValueError("Unsupported inference provider")
        self.client = client
        self.provider = provider
        self.upstream = (foundry_messages(project_endpoint) if provider == "anthropic"
                         else foundry_responses(project_endpoint))
        self.runtime_url = MESSAGES if provider == "anthropic" else RESPONSES
        self.model = model
        self.get_token = get_token
        self.deadline = deadline
        self.emit = emit
        self.max_requests = max_requests
        self.requests = 0
        self.completed_streams = 0
        self.active = 0

    def provider_config(self) -> NamedProviderConfig:
        if self.provider == "openai":
            return {"name": "foundry", "type": "openai", "base_url": OPENAI_BASE_URL,
                    "wire_api": "responses", "transport": "http", "api_key": "nb21-no-credential"}
        return {"name": "foundry", "type": "anthropic", "base_url": BASE_URL,
                "api_key": "nb21-no-credential"}

    def _deny(self, status: int, reason: str) -> httpx.Response:
        self.emit("copilot.broker_rejected", status_code=status, reason=reason)
        return httpx.Response(status, json={"type": "error", "error": {
            "type": "invalid_request_error", "message": reason}})

    async def _json_response(self, response: httpx.Response, ctx: CopilotRequestContext) -> httpx.Response:
        content = bytearray()
        try:
            async with asyncio.timeout(self.deadline - time.monotonic()):
                async for chunk in response.aiter_bytes():
                    if ctx.cancel_event.is_set():
                        raise asyncio.CancelledError
                    content.extend(chunk)
                    if len(content) > RESPONSE_BYTES:
                        raise ValueError("Inference response size limit exceeded")
        finally:
            await response.aclose()
        body = json.loads(content)
        if not isinstance(body, dict):
            raise TypeError("Expected an OpenAI response object")
        complete = body.get("status") == "completed"
        self.emit("copilot.provider_usage", stream_complete=complete, **_openai_usage(body))
        if not complete:
            return self._deny(502, "incomplete_response")
        self.completed_streams += 1
        return httpx.Response(200, headers={"Content-Type": "application/json"}, content=bytes(content))

    async def open_websocket(self, context: CopilotRequestContext):
        self.emit("copilot.broker_rejected", status_code=403, reason="transport")
        raise PermissionError("WebSocket inference is not enabled")

    async def send_request(self, request: httpx.Request, ctx: CopilotRequestContext) -> httpx.Response:
        if request.method != "POST" or str(request.url) != self.runtime_url or ctx.transport != "http":
            return self._deny(403, "route")
        if ctx.cancel_event.is_set() or time.monotonic() >= self.deadline:
            return self._deny(408, "deadline")
        if self.requests >= self.max_requests or self.active:
            return self._deny(429, "budget")
        if len(request.content) > REQUEST_BYTES:
            return self._deny(413, "body_size")
        flags = {v.strip() for v in request.headers.get("anthropic-beta", "").split(",") if v.strip()}
        if self.provider == "anthropic" and (not flags <= ANTHROPIC_BETAS
                or request.headers.get("anthropic-version", ANTHROPIC_VERSION) != ANTHROPIC_VERSION):
            return self._deny(400, "anthropic_protocol")
        try:
            body = json.loads(request.content)
        except (ValueError, RecursionError):
            return self._deny(400, "body_json")
        valid = (_valid_payload(body, self.model) if self.provider == "anthropic"
                 else _valid_response_payload(body, self.model))
        if not valid:
            return self._deny(400, "messages_shape")
        if self.provider == "openai":
            body = {**body, "store": False, "max_output_tokens": body.get("max_output_tokens", MAX_TOKENS)}

        self.requests += 1
        self.active += 1
        stream_transferred = False
        try:
            self.emit("copilot.provider_request", request_number=self.requests)
            async with asyncio.timeout(self.deadline - time.monotonic()):
                token = await self.get_token()
                if ctx.cancel_event.is_set():
                    return self._deny(408, "cancelled")
                headers = {"Authorization": f"Bearer {token}",
                           "Accept": "text/event-stream", "Accept-Encoding": "identity"}
                if self.provider == "anthropic":
                    headers["anthropic-version"] = ANTHROPIC_VERSION
                    if flags:
                        headers["anthropic-beta"] = ",".join(sorted(flags))
                upstream = self.client.build_request("POST", self.upstream, headers=headers, json=body)
                response = await self.client.send(upstream, stream=True, follow_redirects=False)
            self.emit("copilot.provider_response", status_code=response.status_code)
            json_response = self.provider == "openai" and not body.get("stream", False)
            content_type = "application/json" if json_response else "text/event-stream"
            if (response.status_code != 200 or response.headers.get("content-type", "").split(";")[0] != content_type
                    or response.headers.get("content-encoding", "identity") != "identity"):
                await response.aclose()
                return self._deny(502, "upstream_response")
            if json_response:
                return await self._json_response(response, ctx)
            stream_transferred = True
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  stream=_SSE(response, self, self.deadline, ctx.cancel_event))
        finally:
            if not stream_transferred:
                self.active -= 1
