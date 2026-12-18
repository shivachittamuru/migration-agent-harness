"""Fail-fast full migration for 22A and 22B, built on the D1–D5 qualified path.

The legacy adapter, diagnostics, evaluator and sandbox remain unchanged. This
module supplies a new explicit profile and a diagnostic-compatible execution
controller to migrate_maf. All model tools still run inside Docker.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import time
import traceback
from types import SimpleNamespace
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from agent_framework import Agent
from azure.identity import AzureCliCredential
from dotenv import load_dotenv

from .contracts import read_json, sha, write_once
from .development import REPAIR_FEEDBACK, verify_development
from .maf_diagnostics import ProbeOptions, ProbeTools, Progress
from .maf_experiment import compare_attempts
from .maf_native_agent import (
    MAF_CALL_SECONDS, MAF_MAX_OUTPUT_TOKENS, MAX_REPAIRS, PROMPT,
    InferenceMeasurements, Measurements, foundry_factory, migrate_maf, single_agent, verify_sdk,
)
from .maf_coding_tools import CodingTools
from .inference_broker import REQUESTS
from .observability import Observability
from .runner import AdapterOutcome, prepare_run, run_generation
from .sandbox import POLICY_FLAGS, VOLUME_OPTIONS, image_id

# Full task, not the D5 GET-only smoke task. No hidden scenarios or solutions.
FULL_PROMPT = PROMPT + """
Complete the entire migration, not just a read-only smoke route. Implement all
source-defined routes and methods, validation, response shapes, persistence and
errors. Read the relevant source and public tests with the dedicated tools.
Write a usable target early; avoid lengthy plans or repeated file discovery.
After implementing the complete contract, run development_checks. If it fails,
repair the concrete issue. The public smoke check is necessary but not proof of
full acceptance. Prefer write_target over generating shell scripts. Finish with
only a short summary of work performed and unresolved issues.
"""
PROFILE_VERSION = "maf22-qualified-v2-startup-diagnostics"


@dataclass(frozen=True)
class FullMigrationProfile:
    reasoning: str | None = None
    max_tokens: int | None = MAF_MAX_OUTPUT_TOKENS
    use_session: bool = False
    enable_terminal: bool = False
    function_calls_per_turn: int = 32
    explore_seconds: int = 60
    first_target_seconds: int = 180
    verification_seconds: int = 300
    print_events: bool = True

    def __post_init__(self):
        if self.reasoning not in (None, "low", "medium", "high"):
            raise ValueError("Use a verified reasoning option or None")
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens <= 0):
            raise ValueError("max_tokens must be a positive integer or None")
        if not 0 < self.function_calls_per_turn <= 128:
            raise ValueError("Invalid function-call bound")
        if not 0 < self.explore_seconds <= self.first_target_seconds <= self.verification_seconds:
            raise ValueError("Invalid milestone order")

    def model_options(self):
        return ProbeOptions(reasoning=self.reasoning, max_tokens=self.max_tokens).model_options()

    def tools(self):
        names = ("list_files", "read_file", "write_target", "development_checks")
        return (*names, "terminal") if self.enable_terminal else names

    def provenance(self):
        return {"profile_version": PROFILE_VERSION,
                **{k: v for k, v in asdict(self).items() if k != "print_events"},
                "model_options": self.model_options(), "tools": list(self.tools()),
                "model_call_limit": REQUESTS, "per_call_seconds": MAF_CALL_SECONDS,
                "repair_limit": MAX_REPAIRS, "prompt_digest": sha(FULL_PROMPT.encode()),
                "implementation_digest": sha(Path(__file__).read_bytes()),
                "shared_code_digests": {name: sha(Path(__file__).with_name(name).read_bytes())
                    for name in ("maf_native_agent.py", "maf_diagnostics.py", "maf_coding_tools.py",
                                 "development.py", "sandbox.py", "runner.py", "workspace.py")}}


class FullProgress(Progress):
    """Reuse the qualified diagnostic watchdog, with configurable full-run milestones."""
    def __init__(self, ctx, profile, seconds):
        super().__init__("full-migration", ProbeOptions(print_events=profile.print_events),
                         ctx.budget.started, seconds)
        self.ctx, self.profile = ctx, profile

    def deadlines(self):
        # Require a real successful source read, not merely listing the tree.
        if not self.read:
            yield self.profile.explore_seconds, "no_repository_exploration"
        if not self.files:
            yield self.profile.first_target_seconds, "no_nonempty_target"
        if not self.checked:
            yield self.profile.verification_seconds, "verification_not_reached"
        yield self.seconds, "full_migration_budget_exhausted"

    def terminate(self, reason):
        if self.reason is None:
            self.ctx.recorder.event("maf_native.progress_guard", reason=reason)
        super().terminate(reason)

    def observe(self, phase, boundary, **fields):
        # Host-enforced verification (not only a model tool call) is a real milestone.
        if phase == "verification" and boundary == "start":
            self.checked = True
        super().observe(phase, boundary, **fields)


class FullTools(ProbeTools):
    """Latch the successful source-read milestone across subsequent operations."""
    async def record_progress(self, context, name, args, status, previous):
        already_read = self.progress.read
        changed = await super().record_progress(context, name, args, status, previous)
        self.progress.read = self.progress.read or already_read
        return changed


class QualifiedAgent:
    """One agent, no extra planning/review model calls. Fresh turn context by default."""
    def __init__(self, client, tools, ctx, progress, profile, middleware):
        self.ctx, self.progress, self.profile = ctx, progress, profile
        progress.emit("startup.stage", stage="function_invocation_configuration")
        client.function_invocation_configuration.update({
            "allow_concurrent_invocation": False, "terminate_on_unknown_calls": True,
            "max_iterations": REQUESTS, "max_function_calls": profile.function_calls_per_turn,
            "max_duration_seconds": float(ctx.policy.generation_seconds),
        })
        progress.emit("startup.stage", stage="register_tools")
        registered = [tool for tool in tools.register() if tool.name in profile.tools()]
        if {tool.name for tool in registered} != set(profile.tools()):
            raise RuntimeError("Qualified coding tool registry does not match the profile")
        progress.emit("startup.stage", stage="construct_agent")
        self.agent = Agent(client=client, name="SankaMAFQualified", tools=registered,
                           middleware=[middleware])
        progress.emit("startup.stage", stage="session_configuration")
        self.session = self.agent.create_session() if profile.use_session else None
        self.measure = tools.measure

    async def turn(self, attempt, failure=None):
        p = self.progress
        p.check_deadlines()
        if p.stop.is_set():
            return
        if attempt:
            # No dependence on conversation history. The current sandbox is the
            # source of truth; repair receives the complete contract and public failure.
            self.ctx.recorder.event("maf_native.repair", stage="repair", attempt=attempt)
            message = (FULL_PROMPT + "\nExisting target files are in the workspace. "
                       "Read them before making a focused repair. Mandatory development "
                       f"verification failed: {REPAIR_FEEDBACK[failure]}")
        else:
            message = FULL_PROMPT
        with self.measure("turn", "migration.stage", stage_name="repair" if attempt else "execute"):
            await self.agent.run(message, session=self.session, options=self.profile.model_options())
        # An empty chat summary is not itself a failed migration. The host checks
        # the actual workspace; repeated truncation is handled by the watchdog.


class QualifiedExecution:
    """migrate_maf's existing diagnostic protocol, now for a full agent/workflow.

    This wraps the original single_agent or native_workflow executor. It does not
    replace the workflow graph. The same watchdog and FunctionMiddleware used in
    D1–D5 cancel pending inference and drain in-flight model tools before export.
    """
    def __init__(self, profile, execution=single_agent, *, seconds=None):
        self.profile, self.execution, self.seconds = profile, execution, seconds
        self.progress = None
        self.startup_complete = False

    def bind(self, ctx):
        # Reserve cleanup time inside the nominal benchmark budget. In-flight
        # bounded tools may still drain; the outer runner remains authoritative.
        reserve = ctx.policy.command_seconds + 30
        seconds = self.seconds if self.seconds is not None else ctx.policy.generation_seconds - reserve
        if seconds <= 0 or seconds + reserve > ctx.policy.generation_seconds:
            raise ValueError("Full migration budget must leave room for bounded cleanup")
        self.progress = FullProgress(ctx, self.profile, seconds)

    def observe(self, *args, **kwargs):
        if self.progress:
            self.progress.observe(*args, **kwargs)

    def inference_limit(self):
        progress = self.progress
        if progress is None:
            raise RuntimeError("Bind the execution controller before checking its deadline")
        remaining, reason = progress.deadline_limit()
        return (0, progress.reason) if progress.stop.is_set() else (remaining, reason)

    def build_agent(self, ctx, client, tools):
        p = self.progress
        if p is None:
            raise RuntimeError("Bind the execution controller before starting the adapter")
        p.emit("startup.stage", stage="construct_function_middleware")
        middleware = FullTools(p, tools)
        agent = QualifiedAgent(client, tools, ctx, p, self.profile, middleware)
        p.emit("configuration", profile=PROFILE_VERSION, tools=list(self.profile.tools()),
               session=self.profile.use_session, model_options=self.profile.model_options(),
               budget_seconds=p.seconds)
        return agent, middleware

    async def run(self, ctx, client, tools):
        p = self.progress
        if p is None:
            raise RuntimeError("Bind the execution controller before starting the adapter")
        agent, middleware = self.build_agent(ctx, client, tools)
        self.startup_complete = True

        def check():
            remaining, _ = self.inference_limit()
            if remaining <= 1:
                return "check_timeout"
            # Native workflow and single_agent expect a synchronous verifier.
            # Bound this trusted check by the progress deadline as well as the
            # ordinary command/runner bounds. No generated code runs on the host.
            with tools.measure("verification", "migration.test", operation_name="test") as row:
                code = verify_development(tools.workspace.exec, timeout=min(
                    ctx.policy.command_seconds, ctx.remaining_seconds, remaining))
                row["status"] = "OK" if code == "passed" else "ERROR"
                row["check_code"] = code
                return code

        run = asyncio.create_task(self.execution(agent, check, tools.measure))
        watch = asyncio.create_task(p.watch())
        try:
            await asyncio.wait((run, watch), return_when=asyncio.FIRST_COMPLETED)
            p.check_deadlines()
            if p.reason:
                timeout = p.reason in {"no_repository_exploration", "no_nonempty_target",
                                       "verification_not_reached", "full_migration_budget_exhausted",
                                       "per_call_inference_timeout"}
                return AdapterOutcome("TIMEOUT" if timeout else "LIMIT_REACHED", p.reason)
            outcome = run.result()
            if outcome.execution_status == "COMPLETED" and (not p.passed or "target_app.py" not in p.files):
                return AdapterOutcome("ERROR", "mandatory_development_verification_not_confirmed")
            return outcome
        finally:
            for task in (run, watch):
                if not task.done():
                    task.cancel()
            await asyncio.gather(run, watch, return_exceptions=True)
            await middleware.drain()


async def preflight_qualified_startup(root, *, policy, source, profile=None):
    """Exercise the actual client and agent constructors without calling Agent.run.

    No sandbox command, model inference, evaluator, or cloud exporter is invoked.
    Any startup exception propagates to the notebook instead of being swallowed
    by the shared runner. Source is only used to construct tool closures.
    """
    profile = profile or FullMigrationProfile()
    load_dotenv(root / ".env", override=False)
    verify_sdk()
    model = os.environ["FOUNDRY_MODEL"]
    if model != policy.model:
        raise ValueError("Configured model differs from policy")
    ctx = SimpleNamespace(policy=policy, budget=SimpleNamespace(started=time.monotonic()),
                          recorder=SimpleNamespace(event=lambda *a, **kw: None),
                          tools=SimpleNamespace(source=source))
    controller = QualifiedExecution(profile)
    controller.bind(ctx)
    measure = Measurements(ctx, None, controller.observe)
    with AzureCliCredential(process_timeout=10) as credential:
        controller.progress.emit("startup.stage", stage="construct_foundry_client")
        factory = foundry_factory(os.environ["FOUNDRY_PROJECT_ENDPOINT"], model, credential)
        client = factory(InferenceMeasurements(ctx, measure, controller))
        try:
            tools = CodingTools(None, ctx, measure)
            controller.build_agent(ctx, client, tools)
            print("Startup preflight passed: no model inference invoked.", flush=True)
        finally:
            await client.close()


def runtime_config(profile, image, *, cloud=False, diagnostic=False, generation_seconds=900, command_seconds=60):
    return {"sdk": verify_sdk(), "image": image, "docker_flags": list(POLICY_FLAGS),
            "workspace_limits": VOLUME_OPTIONS, "inference_route": "maf-foundry-responses",
            "qualified_profile": profile.provenance(), "cloud_traces": cloud,
            "diagnostic": diagnostic, "live_checkpointing": False,
            "nominal_generation_seconds": generation_seconds,
            "active_generation_seconds": generation_seconds - command_seconds - 30,
            "reasoning_effort_requested": profile.reasoning,
            "max_output_tokens": profile.max_tokens, "inference_timeout_seconds": MAF_CALL_SECONDS}


def require_matching_22a(root, task, model, image, profile):
    """Only a prior independently accepted 22A with the same profile qualifies 22B."""
    for row in compare_attempts(root, task, model):
        if row["lane"] != "maf-native-agent" or row["execution_status"] != "COMPLETED":
            continue
        if not any(e["acceptance"] == "PASS" for e in row["evaluations"]):
            continue
        path = root / "artifacts" / "sanka-migration" / row["lane"] / row["run_id"] / "run.json"
        if not path.is_file():
            continue
        config = read_json(path).get("runtime_config", {})
        if (config.get("image") == image and config.get("qualified_profile") == profile.provenance()):
            return row["run_id"]
    raise RuntimeError("Run and independently pass 22A using this exact profile and image before 22B.")


async def qualified_attempt(root, *, env, task, source, image, identity, patch, architecture,
                            execution=single_agent, profile=None, cloud=False, diagnostic=False,
                            evaluate_incomplete=False):
    """Opt-in notebook entry point. D6 and scored attempts remain separate lanes."""
    profile = profile or FullMigrationProfile()
    if (task.task_id, task.role) != ("drf-fastapi-001", "development"):
        raise ValueError("Only the frozen development task is allowed")
    if architecture not in ("maf-native-agent", "maf-native-workflow"):
        raise ValueError("Unexpected architecture")
    if diagnostic and (cloud or evaluate_incomplete or architecture != "maf-native-agent"):
        raise ValueError("D6 is local-only and uses the single agent")
    if architecture == "maf-native-workflow":
        print("Matching accepted 22A:", require_matching_22a(root, task, env.policy.model, image, profile))
    load_dotenv(root / ".env", override=False)
    model = os.environ["FOUNDRY_MODEL"]
    if model != env.policy.model or image != image_id():
        raise ValueError("Qualified image or model changed")
    endpoint = os.environ["FOUNDRY_PROJECT_ENDPOINT"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    # The run's nominal policy reflects what was actually requested. Provider-default
    # is a provenance label, never serialized into the model request.
    policy = replace(env.policy, requested_reasoning_effort=profile.reasoning or "provider-default")
    if diagnostic:
        policy = replace(policy, generation_seconds=300 + policy.command_seconds + 30)
    controller = QualifiedExecution(profile, execution, seconds=300 if diagnostic else None)
    lane = "maf-diagnostics" if diagnostic else architecture
    run = prepare_run(root / "artifacts" / "sanka-migration" / lane, pilot=env.pilot,
                      task=task, source=source, policy=policy,
                      architecture="maf-probe-d6" if diagnostic else architecture,
                      revision=revision, evaluator_identity=identity, environment_patch=patch,
                      runtime_config={**runtime_config(profile, image, cloud=cloud, diagnostic=diagnostic,
                          generation_seconds=policy.generation_seconds, command_seconds=policy.command_seconds),
                          "evaluate_incomplete": evaluate_incomplete})
    print("Generation evidence:", run.root)
    connection = os.environ["APPLICATIONINSIGHTS_CONNECTION_STRING"] if cloud else None
    with AzureCliCredential(process_timeout=10) as credential:
        factory = foundry_factory(endpoint, model, credential)
        obs = None if diagnostic else Observability(connection_string=connection,
                                                        credential=credential if connection else None)
        try:
            if cloud and not obs.cloud_enabled:
                raise RuntimeError(f"Cloud exporter setup failed: {obs.cloud_setup_error}")

            async def adapter(ctx):
                controller.bind(ctx)
                try:
                    return await migrate_maf(ctx, image=image, client_factory=factory, obs=obs,
                                             diagnostic=controller)
                except Exception as exc:
                    # Local notebook stdout only. Never forward exception strings or
                    # stack frames to the recorder, traces or provider.
                    if not controller.startup_complete:
                        print("Qualified agent startup failed:", type(exc).__name__, flush=True)
                        if isinstance(exc, TypeError):
                            print(str(exc), flush=True)
                        traceback.print_tb(exc.__traceback__)
                    raise

            if diagnostic:
                result = await run_generation(run, adapter, expected_stages=("execute",))
            else:
                result = await obs.generate(run, adapter, expected_stages=("execute",))
            print({k: result.record[k] for k in ("execution_status", "artifact_status",
                                                 "termination_reason", "agent_seconds")})
            grade = None
            # A benchmark can preserve partial work, but only a completed,
            # development-verified and present candidate proceeds automatically.
            if (not diagnostic and (result.record["execution_status"] == "COMPLETED" or evaluate_incomplete)
                    and result.candidate and result.candidate.artifact_status == "PRESENT"):
                grade = obs.evaluate(env, task, result.candidate, run.root, generation_id=run.run_id,
                                     architecture=architecture, expected_identity=identity)
                print("Independent evaluation:", grade["evaluation_id"], grade["acceptance"])
            else:
                print("Independent evaluation not started (diagnostic or incomplete generation).")
            return run, result, grade
        finally:
            if obs is not None:
                try:
                    write_once(run.root / "trace-summary.json", {"spans": obs.rows(), "export_requested": cloud})
                    if cloud:
                        print("Exporter flush (not ingestion confirmation):", obs.flush())
                finally:
                    obs.close()
