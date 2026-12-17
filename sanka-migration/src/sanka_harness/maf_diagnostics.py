"""Opt-in Notebook 22A probes; no evaluation or cloud exporter."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from dataclasses import dataclass, replace
from functools import partial

from agent_framework import Agent, FunctionMiddleware
from azure.identity import AzureCliCredential
from dotenv import load_dotenv

from .contracts import TARGET_NAME, sha
from .maf_native_agent import MAF_CALL_SECONDS, MAF_MAX_OUTPUT_TOKENS, foundry_factory, migrate_maf, verify_sdk
from .runner import AdapterOutcome, prepare_run, run_generation
from .sandbox import image_id

_MARKER = "SANKA_D4_OK"
_MODULE = f'print("{_MARKER}")\n'
_SNAPSHOT = """
import errno, hashlib, json, os, re, stat, sys
from itertools import islice
from pathlib import Path
limit = int(sys.argv[2])
found = {}
for path in islice(Path.cwd().glob('target_*.py'), 64):
    if not re.fullmatch(sys.argv[1], path.name):
        continue
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ELOOP):
            continue
        raise
    with os.fdopen(fd, 'rb') as file:
        if stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            data = file.read(limit + 1)
            if data and len(data) <= limit:
                found[path.name] = 'sha256:' + hashlib.sha256(data).hexdigest()
print(json.dumps(found))
"""
_PROBES = {
    "D1": (45, (), "Reply with exactly SANKA_D1_OK."),
    "D2": (90, ("list_files", "read_file"),
           "List the staged repository, then read a listed source file using read_file. Summarize it briefly."),
    "D3": (120, ("write_target",),
           f"Use write_target to create target_probe.py with exactly this single line and a newline: {_MODULE!r}."),
    "D4": (150, ("write_target", "terminal"),
           f"Use write_target to create target_probe.py containing {_MODULE!r}. "
           "Run `python -B target_probe.py` in the sandbox terminal and reply with exactly its output line."),
    "D5": (300, ("list_files", "read_file", "write_target", "development_checks"),
           "Use list_files and read_file to inspect relevant staged source. Implement only the public "
           "GET /api/widgets/ read path in target_app:app using the existing Django ORM. "
           "Write a small bootable slice early. Reuse models but do not import DRF or legacy serving "
           "modules, including indirectly through settings. Preserve original files. Run development_checks "
           "and repair any failure. Do not implement other routes."),
}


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


class Progress:
    def __init__(self, probe, options, started, seconds):
        self.probe, self.options, self.started, self.seconds = probe, options, started, seconds
        self.listed = self.read = self.checked = self.passed = self.executed = False
        self.files = {}
        self.writes = 0
        self.failures = self.truncations = self.repeats = 0
        self.last_operation = self.reason = self.tool_status = None
        self.stop = asyncio.Event()

    def emit(self, event, **fields):
        if self.options.print_events:
            elapsed = time.monotonic() - self.started
            print(json.dumps({"event": event, "elapsed": round(elapsed, 3),
                              "remaining": round(max(0, self.seconds - elapsed), 3), **fields}), flush=True)

    def terminate(self, reason):
        if self.reason is None:
            self.reason = reason
            self.emit("guard", reason=reason)
            self.stop.set()

    def deadlines(self):
        if self.probe in ("D2", "D5") and not (self.listed or self.read):
            yield 60, "no_repository_exploration"
        if self.probe in ("D3", "D4", "D5") and not self.files:
            yield 180, "no_nonempty_target"
        if self.probe == "D5" and not self.checked:
            yield 300, "verification_not_reached"
        yield self.seconds, "diagnostic_budget_exhausted"

    def check_deadlines(self):
        seconds, reason = min(self.deadlines(), key=lambda deadline: deadline[0])
        remaining = self.started + seconds - time.monotonic()
        if remaining <= 0:
            self.terminate(reason)
        return remaining

    async def watch(self):
        while not self.stop.is_set():
            remaining = self.check_deadlines()
            if remaining > 0:
                try:
                    await asyncio.wait_for(self.stop.wait(), timeout=remaining)
                except TimeoutError:
                    continue

    def observe(self, phase, boundary, **fields):
        self.emit(f"{phase}.{boundary}", **fields)
        if boundary != "end":
            return
        if phase == "inference":
            if fields["status"] == "TIMEOUT":
                self.check_deadlines()
                self.terminate("per_call_inference_timeout")
            self.truncations = self.truncations + 1 if fields.get("finish_reason") == "length" else 0
            if self.truncations >= 2:
                self.terminate("repeated_response_truncation")
        elif phase in ("tool", "verification"):
            self.tool_status = fields["status"]
            if phase == "verification":
                self.passed = fields.get("check_code") == "passed"

    def operation(self, fingerprint, status, progressed):
        self.failures = 0 if status == "OK" else self.failures + 1
        self.repeats = self.repeats + 1 if fingerprint == self.last_operation and not progressed else 1
        self.last_operation = fingerprint
        if self.failures >= 3:
            self.terminate("consecutive_tool_failures")
        elif self.repeats >= 3:
            self.terminate("repeated_tool_operation")


class ProbeTools(FunctionMiddleware):
    def __init__(self, progress, tools):
        self.progress, self.tools = progress, tools
        self.pending = set()

    async def process(self, context, call_next):
        # The pinned SDK runs synchronous tools in threads. Shield their invocation
        # and drain it before the adapter stops writers and exports.
        task = asyncio.create_task(self.invoke(context, call_next))
        self.pending.add(task)
        try:
            await asyncio.shield(task)
        finally:
            if task.done():
                self.pending.discard(task)

    async def drain(self):
        if self.pending:
            await asyncio.gather(*self.pending, return_exceptions=True)
            self.pending.clear()

    async def invoke(self, context, call_next):
        p = self.progress
        p.check_deadlines()
        if p.stop.is_set():
            return
        name = context.function.name
        args = context.arguments
        if not isinstance(args, dict):
            args = dict(args)
        fingerprint = sha(json.dumps([name, args], sort_keys=True, default=str).encode())
        p.tool_status = None
        if name == "development_checks":
            p.checked = True
        previous = (p.listed, p.read, p.passed, p.executed, p.files)
        started = time.monotonic()
        p.emit("function.start", tool=name)
        try:
            await call_next()
            status = p.tool_status or "ERROR"
        except Exception as exc:
            status = p.tool_status or "ERROR"
            p.emit("function.exception", tool=name, error_type=type(exc).__name__)
            raise
        finally:
            p.emit("function.end", tool=name, status=status, seconds=round(time.monotonic() - started, 3))
            p.operation(fingerprint, status, await self.record_progress(context, name, args, status, previous))

    async def record_progress(self, context, name, args, status, previous):
        p = self.progress
        if status == "OK":
            if name == "list_files":
                p.listed = True
            elif name == "read_file" and args.get("path") in self.tools.ctx.tools.source:
                p.read = any(getattr(item, "text", "") for item in context.result)
            elif name == "write_target":
                p.writes += 1
            elif (name == "terminal" and p.probe == "D4" and "target_probe.py" in p.files
                  and args.get("command", "").strip() == "python -B target_probe.py"):
                p.executed = p.executed or any(
                    getattr(item, "text", None) and json.loads(item.text)["output"].strip() == _MARKER
                    for item in context.result
                )
        if name in ("write_target", "terminal") and not p.stop.is_set():
            try:
                raw = await asyncio.to_thread(
                    self.tools.workspace.exec, "python", "-IB", "-c", _SNAPSHOT, TARGET_NAME.pattern,
                    str(self.tools.ctx.policy.max_file_bytes), timeout=3,
                )
                current = json.loads(raw)
            except (subprocess.SubprocessError, TimeoutError, ValueError) as exc:
                p.emit("target.observation_error", error_type=type(exc).__name__)
                p.terminate("target_observation_failed")
            else:
                if current != p.files:
                    p.emit("target.changed", created=len(current.keys() - p.files.keys()),
                           removed=len(p.files.keys() - current.keys()),
                           modified=sum(p.files[k] != current[k] for k in current.keys() & p.files.keys()))
                    p.files = current
                    p.passed = False
        return previous != (p.listed, p.read, p.passed, p.executed, p.files)


class Diagnostic:
    def __init__(self, probe, options):
        self.probe, self.options = probe, options
        self.seconds, self.tools, self.prompt = _PROBES[probe]
        self.progress = None

    def bind(self, ctx):
        self.progress = Progress(self.probe, self.options, ctx.budget.started, self.seconds)

    def observe(self, *args, **kwargs):
        if self.progress:
            self.progress.observe(*args, **kwargs)

    def inference_remaining(self):
        remaining = self.progress.check_deadlines()
        return 0 if self.progress.stop.is_set() else remaining

    async def run(self, ctx, client, tools):
        p = self.progress
        middleware = ProbeTools(p, tools)
        allowed = (*self.tools, "terminal") if self.probe == "D5" and self.options.terminal_for_slice else self.tools
        registered = [tool for tool in tools.register() if tool.name in allowed]
        client.function_invocation_configuration.update({
            "allow_concurrent_invocation": False, "terminate_on_unknown_calls": True, "max_function_calls": 24,
        })
        agent = Agent(client=client, tools=registered, middleware=[middleware])
        p.emit("configuration", probe=self.probe, tools=list(allowed), session=self.options.use_session,
               model_options=self.options.model_options())
        run = asyncio.create_task(agent.run(self.prompt, options=self.options.model_options(),
                                            session=agent.create_session() if self.options.use_session else None))
        watch = asyncio.create_task(p.watch())
        try:
            await asyncio.wait((run, watch), return_when=asyncio.FIRST_COMPLETED)
            p.check_deadlines()
            if p.reason:
                status = "TIMEOUT" if p.reason in {
                    "no_repository_exploration", "no_nonempty_target", "verification_not_reached",
                    "diagnostic_budget_exhausted", "per_call_inference_timeout",
                } else "LIMIT_REACHED"
                return AdapterOutcome(status, p.reason)
            try:
                response = run.result()
            except Exception as exc:
                p.emit("agent.exception", error_type=type(exc).__name__)
                raise
            module_written = p.writes and p.files.get("target_probe.py") == sha(_MODULE.encode())
            passed = {
                "D1": (response.text or "").strip() == "SANKA_D1_OK",
                "D2": p.listed and p.read,
                "D3": module_written,
                "D4": module_written and p.executed and (response.text or "").strip() == _MARKER,
                "D5": p.checked and p.passed and "target_app.py" in p.files,
            }[self.probe]
            return AdapterOutcome("COMPLETED" if passed else "ERROR",
                                  "probe_passed" if passed else "probe_success_criterion_not_met")
        finally:
            for task in (run, watch):
                if not task.done():
                    task.cancel()
            await asyncio.gather(run, watch, return_exceptions=True)
            await middleware.drain()


async def run_probe(root, *, probe, options, pilot, task, policy, source, image, identity):
    """Start one diagnostic attempt; this is a paid call only when invoked explicitly."""
    load_dotenv(root / ".env", override=False)
    model = os.environ["FOUNDRY_MODEL"]
    if model != policy.model or image != image_id():
        raise ValueError("Probe requires the benchmark deployment and qualified sandbox image")
    with AzureCliCredential(process_timeout=10) as credential:
        return await qualify_probe(
            root, probe=probe, options=options, pilot=pilot, task=task, policy=policy, source=source,
            image=image, identity=identity,
            client_factory=foundry_factory(os.environ["FOUNDRY_PROJECT_ENDPOINT"], model, credential),
        )


async def qualify_probe(root, *, probe, options, pilot, task, policy, source, image, identity, client_factory):
    diagnostic = Diagnostic(probe, options)
    if (task.task_id, task.role) != ("drf-fastapi-001", "development"):
        raise ValueError("Probes are restricted to the public development fixture")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    cleanup_reserve = policy.command_seconds + 30
    run = prepare_run(
        root / "artifacts" / "sanka-migration" / "maf-diagnostics",
        pilot=pilot, task=task, source=source, policy=replace(policy, generation_seconds=diagnostic.seconds + cleanup_reserve),
        architecture=f"maf-probe-{probe.lower()}", revision=revision, evaluator_identity=identity,
        runtime_config={"sdk": verify_sdk(), "image": image, "cloud_traces": False, "probe": probe,
                        "model_options": options.model_options(), "session": options.use_session,
                        "terminal_for_slice": options.terminal_for_slice, "budget_seconds": diagnostic.seconds,
                        "prompt_digest": sha(diagnostic.prompt.encode()),
                        "inference_timeout_seconds": MAF_CALL_SECONDS, "cleanup_reserve_seconds": cleanup_reserve},
    )

    async def adapter(ctx):
        diagnostic.bind(ctx)
        return await migrate_maf(ctx, image=image, client_factory=client_factory, diagnostic=diagnostic)

    try:
        result = await run_generation(run, adapter, expected_stages=("execute",))
    except asyncio.CancelledError:
        diagnostic.progress.emit("terminated", reason="cancelled")
        raise
    record = result.record
    diagnostic.progress.emit("terminated", reason=record["termination_reason"],
                             status=record["execution_status"], artifact=record["artifact_status"])
    return run.root, record
