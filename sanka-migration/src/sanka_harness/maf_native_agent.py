"""Host-side MAF agent and shared sandbox lifecycle for the 22A and 22B experiments."""
from __future__ import annotations

import asyncio
import json
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path

from agent_framework import Agent, ChatContext, ChatMiddleware, ChatResponse
from agent_framework.foundry import FoundryChatClient
from agent_framework.observability import OBSERVABILITY_SETTINGS
from opentelemetry.trace import Status, StatusCode

from .contracts import digest_files
from .development import REPAIR_FEEDBACK
from .inference_broker import REQUESTS, foundry_messages
from .maf_coding_tools import CodingTools
from .runner import AdapterOutcome
from .sandbox import DockerWorkspace
from .telemetry import maf_observation, token_count
from .workspace import create_workspace

MAX_REPAIRS = 2
TOOL_LIMIT = 128
EFFORT = "medium"
MAF_MAX_OUTPUT_TOKENS = 8_192
MAF_CALL_SECONDS = 120
VERSIONS = {"agent-framework-core": "1.26.0", "agent-framework-foundry": "1.16.2"}
PROMPT = """Migrate the staged DRF development fixture to a native FastAPI app exported
as target_app:app. Use list_files and read_file for relevant source and public tests, then write a bootable
first slice with write_target early. Iterate on it in small edits. Prefer focused
file reads and test output over complete file dumps. Use small tool calls rather
than composing the whole migration in a shell command or in chat.
Add only root target_*.py files. Preserve all originals including Django settings,
models, schema, migrations and source regressions. Use the existing Django ORM,
but never load legacy serving modules (including DRF) directly or indirectly
during target execution. Do not mount Django or DRF request handlers. Preserve
validation, errors, status codes and database effects. Use /tmp for databases and
scratch. Run source-derived checks and repair failures. The harness independently
verifies source regressions, target boot, a public route and runtime imports before
normal completion. No grader material or feedback is available."""

D6_PROMPT = """Use list_files and read_file to inspect the source routes, models, validation and
original regression tests. Migrate the complete staged DRF request contract to native
FastAPI, not just a sample read route. Derive all endpoints and methods, request and
response shapes, validation, status codes, errors and database side effects from the
source. Write a small bootable slice early with write_target, then complete the contract.
Export target_app:app. Add only root target_*.py files; preserve all originals including
Django models, settings, schema, migrations and regression tests. Keep the Django ORM
and honor BENCH_DB_PATH. Do not mount legacy request handlers or load DRF or Django
request-serving modules, directly or through target initialization. Do not hardcode
test-specific behavior. Use /tmp for scratch and databases. Run development_checks
after the final edit, fix failures and summarize the implemented contract and any
remaining uncertainty. Development checks are not independent acceptance."""


@dataclass(frozen=True)
class ProbeOptions:
    reasoning: str | None = None
    max_tokens: int | None = MAF_MAX_OUTPUT_TOKENS
    terminal_for_slice: bool = False
    use_session: bool = False
    print_events: bool = True

    def model_options(self):
        options = {}
        if self.reasoning is not None:
            options["reasoning"] = {"effort": self.reasoning}
        if self.max_tokens is not None:
            options["max_tokens"] = self.max_tokens
        return options


def print_progress(started, budget_seconds, event, **fields):
    elapsed = time.monotonic() - started
    print(json.dumps({"event": event, "elapsed": round(elapsed, 3),
                      "remaining": round(max(0, budget_seconds - elapsed), 3), **fields}), flush=True)


def verify_sdk():
    actual = {name: version(name) for name in VERSIONS}
    if actual != VERSIONS:
        raise RuntimeError(f"Unexpected MAF SDK versions: {actual}")
    return actual


class Measurements:
    def __init__(self, ctx, obs, observer=None):
        self.ctx, self.obs, self.observer = ctx, obs, observer
        self.started = time.perf_counter()
        self.intervals = []

    @contextmanager
    def __call__(self, phase, span_name, *, stage_name=None, operation_name=None, **initial):
        start = time.perf_counter()
        data = {"status": "OK", **initial}
        if self.observer:
            self.observer(phase, "start", operation=operation_name, **initial)
        step = (self.obs.step(span_name, stage_name=stage_name, operation_name=operation_name)
                if self.obs else nullcontext())
        with step as span:
            try:
                yield data
            except BaseException as exc:
                if data["status"] == "OK":
                    data["status"] = "TIMEOUT" if isinstance(exc, TimeoutError) else "ERROR"
                data["error_type"] = type(exc).__name__
                raise
            finally:
                end = time.perf_counter()
                self.intervals.append((start, end, phase))
                self.ctx.recorder.event(f"maf_native.{phase}", seconds=round(end - start, 6),
                                        stage=stage_name, operation=operation_name, **data)
                if self.observer:
                    self.observer(phase, "end", operation=operation_name, seconds=round(end - start, 3), **data)
                if span:
                    for key, value in data.items():
                        span.set_attribute(f"migration.{key}", value)
                    if data["status"] in ("ERROR", "TIMEOUT"):
                        span.set_status(Status(StatusCode.ERROR))

    def finish(self):
        # Slice the timeline at every observed boundary; inner work takes precedence.
        end = time.perf_counter()
        cuts = sorted({self.started, end, *(t for a, b, _ in self.intervals for t in (a, b))})
        priority = ("verification", "tool", "inference", "sandbox_setup", "export", "cleanup", "turn", "workflow")
        totals = dict.fromkeys((*(phase for phase in priority if phase != "turn"), "unattributed"), 0.0)
        for left, right in zip(cuts, cuts[1:]):
            active = {phase for a, b, phase in self.intervals if a <= left and right <= b}
            phase = next((phase for phase in priority if phase in active), "unattributed")
            totals["unattributed" if phase == "turn" else phase] += right - left
        self.ctx.recorder.event("maf_native.timing", **{k: round(v, 6) for k, v in totals.items()})


class InferenceMeasurements(ChatMiddleware):
    def __init__(self, ctx, measure, diagnostic=None):
        self.ctx, self.measure = ctx, measure
        self.diagnostic = diagnostic
        self.calls = 0

    async def process(self, context: ChatContext, call_next):
        timeout = min(MAF_CALL_SECONDS, self.ctx.remaining_seconds)
        timeout_reason = "per_call_inference_timeout"
        if self.diagnostic:
            remaining, reason = self.diagnostic.inference_limit()
            if remaining <= timeout:
                timeout, timeout_reason = remaining, reason
        if timeout <= 0:
            raise TimeoutError("Generation deadline reached")
        if self.calls >= REQUESTS:
            raise RuntimeError("MAF inference call limit reached")
        self.calls += 1
        with self.measure("inference", "migration.model", stage_name="execute",
                          call_number=self.calls, timeout_seconds=timeout) as fields:
            timer = asyncio.timeout(timeout)
            try:
                async with timer:
                    await call_next()
            except TimeoutError:
                if self.diagnostic and timer.expired():
                    # The callback can run before a coarse wall-clock read crosses the deadline.
                    fields["timeout_reason"] = timeout_reason
                raise
            if isinstance(context.result, ChatResponse):
                reason = context.result.finish_reason
                reason = getattr(reason, "value", reason)
                if reason in ("stop", "length", "tool_calls", "content_filter"):
                    fields["finish_reason"] = reason
                observation = maf_observation(context.result, observation_id=f"maf-call-{self.calls}",
                                              stage="execute", requested_model=self.ctx.policy.model)
                usage = context.result.usage_details or {}
                observation = replace(
                    observation, scope="call", model_reported=context.result.model,
                    cache_read_tokens=token_count(usage.get("cache_read_input_token_count")),
                    cache_write_tokens=token_count(usage.get("cache_creation_input_token_count")),
                    reasoning_tokens=token_count(usage.get("reasoning_output_token_count")),
                )
                self.ctx.recorder.usage(observation)
                for key in ("input_tokens", "output_tokens", "reasoning_tokens"):
                    if (value := getattr(observation, key)) is not None:
                        fields[key] = value


class CodingAgent:
    def __init__(self, client, tools, ctx, measure, profile=None):
        self.ctx, self.measure = ctx, measure
        self.profile = profile
        self.options = (profile.model_options() if profile else
                        {"reasoning": {"effort": EFFORT}, "max_tokens": MAF_MAX_OUTPUT_TOKENS})
        client.function_invocation_configuration.update({
            "max_iterations": REQUESTS, "max_function_calls": TOOL_LIMIT,
            "max_duration_seconds": float(ctx.policy.generation_seconds), "allow_concurrent_invocation": False,
        })
        registered = [tool for tool in tools.register()
                      if profile is None or profile.terminal_for_slice or tool.name != "terminal"]
        self.agent = Agent(client=client, name="SankaMAFNative",
                           instructions=PROMPT if profile is None else None, tools=registered)
        self.session = self.agent.create_session() if profile is None or profile.use_session else None

    async def turn(self, attempt, failure=None):
        if attempt:
            message = f"Mandatory development verification failed: {REPAIR_FEEDBACK[failure]} Repair target files and verify again."
            if self.profile:
                message = f"{D6_PROMPT}\n\nContinue from the target files already in the workspace.\n{message}"
            self.ctx.recorder.event("maf_native.repair", stage="repair", attempt=attempt)
        else:
            message = D6_PROMPT if self.profile else "Implement the development migration in the staged repository."
        with self.measure("turn", "migration.stage", stage_name="repair" if attempt else "execute"):
            response = await self.agent.run(message, session=self.session, options=self.options)
            if not response.text:
                raise RuntimeError("MAF agent did not return a completion response")


def verification_outcome(code, attempt):
    if code == "passed":
        return AdapterOutcome()
    if code == "check_timeout":
        return AdapterOutcome("TIMEOUT", "Development verification timed out")
    if code not in REPAIR_FEEDBACK:
        return AdapterOutcome("ERROR", "Development verification infrastructure failed")
    if attempt == MAX_REPAIRS:
        return AdapterOutcome("LIMIT_REACHED", "Mandatory development verification failed after bounded repairs")
    return None


async def single_agent(agent, check, measure):
    failure = None
    for attempt in range(MAX_REPAIRS + 1):
        await agent.turn(attempt, failure)
        failure = check()
        if (outcome := verification_outcome(failure, attempt)) is not None:
            return outcome
    raise AssertionError("Repair loop must terminate")


async def migrate_maf(ctx, *, image, client_factory, obs=None, execution=single_agent, diagnostic=None,
                      profile=None, print_events=False):
    if (ctx.task.task_id, ctx.task.role) != ("drf-fastapi-001", "development"):
        raise ValueError("MAF native experiments are development-task only")
    source = ctx.tools.source
    if digest_files(source) != ctx.task.source_digest:
        raise ValueError("MAF sandbox source digest mismatch")
    def observe(phase, boundary, **fields):
        print_progress(ctx.budget.started, ctx.policy.generation_seconds, f"{phase}.{boundary}", **fields)

    measure = Measurements(ctx, obs, diagnostic.observe if diagnostic else observe if print_events else None)
    started = admitted = False
    instrumentation = OBSERVABILITY_SETTINGS.enable_instrumentation
    OBSERVABILITY_SETTINGS.enable_instrumentation = False  # Only the explicit metadata spans may export.
    try:
        workspace = DockerWorkspace(image, source)
        with measure("sandbox_setup", "migration.sandbox", stage_name="setup"):
            workspace.__enter__()
            started = True
        try:
            tools = CodingTools(workspace, ctx, measure)
            client = client_factory(InferenceMeasurements(ctx, measure, diagnostic))
            try:
                if diagnostic:
                    result = await diagnostic.run(ctx, client, tools)
                else:
                    result = await execution(CodingAgent(client, tools, ctx, measure, profile), tools.check, measure)
            finally:
                if isinstance(client, FoundryChatClient):
                    await client.close()
        finally:
            with measure("export", "migration.freeze", stage_name="freeze"):
                with tempfile.TemporaryDirectory(prefix="sanka-maf-export-") as directory:
                    files = workspace.stop_and_export(ctx.policy)
                    ctx.admit_native_workspace(create_workspace(Path(directory) / "export", files, digest_files(files)))
                    admitted = True
        return result
    finally:
        try:
            if started:
                with measure("cleanup", "migration.sandbox"):
                    workspace.__exit__()
        finally:
            OBSERVABILITY_SETTINGS.enable_instrumentation = instrumentation
            if not admitted:
                ctx.reject_native_workspace()
            measure.finish()


def foundry_factory(endpoint, model, credential):
    foundry_messages(endpoint)  # Reuse the fixed HTTPS project endpoint validator, not the broker.
    if OBSERVABILITY_SETTINGS.enable_sensitive_data:
        raise RuntimeError("Disable MAF sensitive-data observability before running the experiment")
    return lambda middleware: FoundryChatClient(project_endpoint=endpoint, model=model,
                                               credential=credential, middleware=[middleware])
