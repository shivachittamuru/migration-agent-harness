"""Notebook 25. Freeze the six slots before any held-out source access."""

import asyncio
import inspect
import json
import os
import ssl
import subprocess
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

from . import benchmark_evidence as evidence
from .candidate import load_candidate
from .contracts import (
    Pilot,
    RunPolicy,
    digest_files,
    read_json,
    require,
    sha,
    write_once,
)
from .observability import Observability
from .runner import AdapterOutcome, prepare_run
from .sandbox import DockerWorkspace, image_id

TASKS = ("drf-fastapi-002", "drf-fastapi-004")
MAF, SCOPED, NATIVE = "maf-workflow-v2", "copilot", "copilot-native"
ORDER = [
    (t, a)
    for t, lanes in zip(TASKS, [(MAF, SCOPED, NATIVE), (NATIVE, SCOPED, MAF)])
    for a in lanes
]
PIN = "80c119fea59bc3993881e52c83ecdd9773095663"
PINS = {
    "agent-framework-core": "1.26.0",
    "agent-framework-foundry": "1.16.2",
    "microsoft-copilot-sdk": "2.0.5",
}


class PilotTrace(Observability):
    """Group both Docker Copilot variants under the registered external agent."""

    def common(self, *, run_id, task_id, architecture, kind):
        data = super().common(
            run_id=run_id,
            task_id=task_id,
            architecture=NATIVE if architecture == SCOPED else architecture,
            kind=kind,
        )
        if architecture == SCOPED:
            data["migration.architecture"] = SCOPED
        return data

    def root(self, **kwargs):
        from contextlib import contextmanager

        @contextmanager
        def named():
            with super(PilotTrace, self).root(**kwargs) as span:
                if (
                    kwargs.get("architecture") == SCOPED
                    and kwargs.get("kind", "live") == "live"
                ):
                    span.update_name("invoke_agent sanka-copilot-native")
                yield span

        return named()


def check_task(ctx, task):
    require(
        ctx.task == task
        and task.task_id in TASKS
        and task.role == "heldout"
        and digest_files(ctx.tools.source) == task.source_digest,
        "Frozen task/source mismatch",
    )


def design(root, env, image, identity, endpoint):
    pkg = root / "sanka-migration/src/sanka_harness"
    files = {p.name: p.read_bytes() for p in pkg.glob("*.py")}
    # Always qualify and freeze from the selected checkout.
    require(Path(__file__).resolve().parent == pkg.resolve(), "Wrong kernel checkout")
    require(
        Pilot.load(root / "sanka-migration/benchmarks/pilot-v1.json") == env.pilot,
        "Pilot changed on disk",
    )
    require(
        env.pilot.upstream_commit == PIN and identity["upstream_commit"] == PIN,
        "Wrong upstream",
    )
    require(env.policy == RunPolicy(), "Unexpected policy")
    tasks = [env.pilot.task(t, allow_heldout=True) for t in TASKS]
    require(all(t.role == "heldout" for t in tasks), "Invalid split")
    sdk = {p: version(p) for p in PINS}
    require(sdk == PINS, "SDK drift")
    return dict(
        schema="heldout-v1",
        project_hash=sha(endpoint.rstrip("/").encode()),
        tasks=list(map(asdict, tasks)),
        pilot=env.pilot.manifest_digest,
        sdk=sdk,
        image=image,
        identity=identity,
        policy=env.policy.as_dict(),
        adapter_digest=digest_files(files),
        order=[list(x) for x in ORDER],
        model_options={MAF: "provider defaults", NATIVE: "medium", SCOPED: "medium"},
        repairs={MAF: 2, SCOPED: 0, NATIVE: 2},
        check="source tests, migration, fresh FastAPI lifespan, APIRoute, legacy imports",
        controlled="NB18 scoped tools with NB21 isolated runtime and broker; no repair",
    )


def campaign(root):
    return Path(root) / "artifacts/sanka-migration/heldout-v1"


def lock(base, plan, create=False):
    path = base / "plan.json"
    if create and not path.exists():
        base.mkdir(parents=True, exist_ok=True)
        write_once(path, plan)
    require(
        path.exists() and read_json(path) == plan,
        "Plan missing or changed. Check code, SDKs, image and evaluator before proceeding.",
    )
    return sha(json.dumps(plan, sort_keys=True).encode())


def qualify(root, env, endpoint, *, freeze=False):
    from . import copilot_native, maf_native_agent, maf_native_workflow
    from .development import verify_development
    from .inference_broker import foundry_messages

    foundry_messages(endpoint)
    require(os.environ.get("FOUNDRY_MODEL") == env.policy.model, "Wrong deployment")
    inspect.signature(maf_native_agent.migrate_maf).bind(
        None,
        image=None,
        endpoint=None,
        credential=None,
        obs=None,
        orchestrate=maf_native_workflow.workflow_loop,
        frozen_task=None,
    )
    inspect.signature(copilot_native.migrate_native).bind(
        None,
        image=None,
        project_endpoint=None,
        get_token=None,
        obs=None,
        frozen_task=None,
    )
    identity, _ = env.verify()
    env.check_docker()
    image = image_id()
    plan = design(root, env, image, identity, endpoint)
    for lane in (MAF, SCOPED, NATIVE):
        inspect.signature(
            adapter(lane, env.pilot.task(), image, endpoint, None, None)
        ).bind(None)
    source = env.source(env.pilot.task())
    with DockerWorkspace(image, source) as box:
        require(
            verify_development(
                box.exec, timeout=env.policy.command_seconds, generic=True
            )
            == "target_boot",
            "Check 001 source or image",
        )
        require(box.stop_and_export(env.policy) == source, "Unexpected source changes")
    if freeze:
        print("Frozen", lock(campaign(root), plan, True))
    return plan


def scoped_tools(ctx, obs):
    from copilot import define_tool
    from pydantic import BaseModel

    class Empty(BaseModel):
        pass

    class Read(BaseModel):
        path: str

    class Write(Read):
        content: str

    def invoke(op, *args):
        with obs.step("migration.tool", operation_name=op) as span:
            result = ctx.tools.call(op, *args)
            span.set_attribute("migration.status", ctx.tools.log[-1]["status"])
            return result

    @define_tool(
        name="list_files",
        description="List source and target modules",
        skip_permission=True,
        defer="never",
    )
    async def listing(params: Empty) -> str:
        return invoke("list")

    @define_tool(
        name="read_file",
        description="Read one listed UTF-8 file",
        skip_permission=True,
        defer="never",
    )
    async def read(params: Read) -> str:
        return invoke("read", params.path)

    @define_tool(
        name="write_file",
        description="Write a complete root target_*.py module",
        skip_permission=True,
        defer="never",
    )
    async def write(params: Write) -> str:
        return invoke("write", params.path, params.content)

    @define_tool(
        name="check_python",
        description="Check syntax and imports",
        skip_permission=True,
        defer="never",
    )
    async def check(params: Empty) -> str:
        return invoke("check")

    return [listing, read, write, check]


async def controlled(ctx, *, image, endpoint, token, obs, frozen_task, transport=None):
    """18's four custom tools. No shell. Model has no access to the host runtime."""
    import httpx
    import truststore
    from copilot.rpc import PermissionDecisionReject, SandboxConfig

    from . import copilot_native as cp
    from . import maf_native_agent as maf
    from .inference_broker import MAX_TOKENS, InferenceBroker
    from .workspace import audit_workspace

    check_task(ctx, frozen_task)

    def deny(request, invocation):
        ctx.recorder.event("copilot.permission", operation="other", status="DENIED")
        return PermissionDecisionReject(
            feedback="Only the four repository tools are permitted."
        )

    events = cp.NativeEvents(ctx.recorder.event, ctx.recorder.usage, ctx.policy.model)
    defs = scoped_tools(ctx, obs)
    with DockerWorkspace(image, ctx.tools.source) as box:
        async with httpx.AsyncClient(
            transport=transport,
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
            trust_env=False,
            timeout=45,
        ) as http:
            broker = InferenceBroker(
                http,
                project_endpoint=endpoint,
                model=ctx.policy.model,
                get_token=token,
                deadline=ctx.budget.deadline,
                emit=events.emit,
                provider="anthropic",
            )
            async with cp._client(box, broker) as client:
                await cp.verify_runtime(client, box)
                async with await client.create_session(
                    model=f"foundry/{broker.model}",
                    working_directory=cp.WORKSPACE,
                    github={
                        "capi": {"enabled": False},
                        "telemetry_enabled": False,
                        "fetch_managed_settings": False,
                    },
                    enable_config_discovery=False,
                    skills={"enabled": False},
                    state={
                        "enable_cross_session_store": False,
                        "memory": {"enabled": False},
                    },
                    inference={
                        "default_provider": "foundry",
                        "reasoning_effort": "medium",
                        "providers": [broker.provider_config()],
                        "models": [
                            {
                                "id": broker.model,
                                "provider": "foundry",
                                "max_output_tokens": MAX_TOKENS,
                            }
                        ],
                    },
                    permissions={
                        "on_request": deny,
                        "sandbox": SandboxConfig(enabled=False, allow_bypass=False),
                    },
                    tools={
                        "available_tools": [
                            "list_files",
                            "read_file",
                            "write_file",
                            "check_python",
                        ],
                        "definitions": defs,
                    },
                    system_message={
                        "mode": "append",
                        "content": maf.INSTRUCTIONS.replace("DRF CRUD", "DRF"),
                    },
                ) as session:
                    off = session.on(events)
                    try:
                        with obs.step("migration.stage", stage_name="execute"):
                            answer = await session.send_and_wait(
                                maf.PROMPT.replace("drf-fastapi-001", ctx.task.task_id),
                                timeout=ctx.remaining_seconds,
                            )
                    finally:
                        off()
                        events.close()
        require(
            box.stop_and_export(ctx.policy) == ctx.tools.source,
            "Unexpected runtime writes",
        )
    if answer is None or events.errors or not broker.completed_streams:
        return AdapterOutcome("ERROR", "session_incomplete")
    overlay = audit_workspace(ctx.tools.root, ctx.tools.source, ctx.policy)
    if not overlay.get("target_app.py"):
        return AdapterOutcome("LIMIT_REACHED", "missing_target")
    with obs.step("migration.test", stage_name="validate") as span:
        code = maf.check_snapshot(
            image,
            ctx.tools.source | overlay,
            ctx.policy,
            min(ctx.remaining_seconds, ctx.policy.command_seconds),
            generic=True,
        )
        span.set_attribute("migration.check_code", code)
        ctx.recorder.event("controlled.check", result=code)
    return AdapterOutcome("COMPLETED", "development_" + code)


def adapter(lane, task, image, endpoint, cred, obs):
    from . import copilot_native as cp
    from . import maf_native_agent as maf
    from . import maf_native_workflow as wf

    async def token():
        return (
            await asyncio.to_thread(cred.get_token, "https://ai.azure.com/.default")
        ).token

    common = dict(image=image, obs=obs, frozen_task=task)
    if lane == MAF:
        return partial(
            maf.migrate_maf,
            endpoint=endpoint,
            credential=cred,
            orchestrate=wf.workflow_loop,
            **common,
        )
    if lane == SCOPED:
        return partial(controlled, endpoint=endpoint, token=token, **common)
    require(lane == NATIVE, "Unknown lane")
    return partial(
        cp.migrate_native, project_endpoint=endpoint, get_token=token, **common
    )


def slot(base, index):
    require(type(index) is int and 1 <= index <= len(ORDER), "Select 1 through 6")
    return base / f"slot-{index}.json"


def reserve(base, index, seal):
    path = slot(base, index)
    require(
        all(slot(base, i).exists() for i in range(1, index)), "Follow the frozen order"
    )
    write_once(
        path, dict(slot=index, plan=seal)
    )  # exclusive creation prevents duplicate spend


def locate(base, index, seal):
    require(read_json(slot(base, index))["plan"] == seal, "Wrong freeze")
    tid, lane = ORDER[index - 1]
    hits = []
    for path in (base / lane).glob("*/run.json"):
        r = read_json(path)
        if r["runtime_config"].get("slot") == index:
            require(
                r["run_id"] == path.parent.name
                and r["architecture"] == lane
                and r["task"]["task_id"] == tid
                and r["runtime_config"]["plan"] == seal,
                "Run identity mismatch",
            )
            hits.append(path.parent)
    require(len(hits) == 1, "No unique prepared run for slot")
    return hits[0]


def evaluate(obs, env, task, lane, path, identity):
    record = read_json(path / "generation.json")
    require(
        record["artifact_status"] == "PRESENT" and record["run_id"] == path.name,
        "No eligible candidate",
    )
    frozen = load_candidate(
        path / "candidate",
        env.policy,
        expected_digest=record["candidate_digest"],
        expected_id=record["candidate_id"],
    )
    old = sorted((path / "evaluations").glob("eval-*"))
    for attempt in old:
        file = attempt / "evaluation.json"
        require(
            file.exists() and read_json(file)["acceptance"] == "ERROR",
            "Grade already exists or evaluator was interrupted. Inspect evidence.",
        )
    grade = obs.evaluate(
        env,
        task,
        frozen,
        path,
        generation_id=path.name,
        architecture=lane,
        expected_identity=identity,
        allow_heldout=True,
        retry_of=old[-1].name if old else None,
        kind="regrade" if old else "live",
    )
    print("Independent evaluation", grade["evaluation_id"], grade["acceptance"])
    return grade


async def execute(root, env, index, endpoint, *, cloud=False, retry=False):
    from azure.identity import AzureCliCredential

    from .inference_broker import foundry_messages

    base = campaign(root)
    path = slot(base, index)
    if not retry:
        require(
            not path.exists() and all(slot(base, i).exists() for i in range(1, index)),
            "Use the next unreserved slot",
        )
    tid, lane = ORDER[index - 1]
    foundry_messages(endpoint)
    require(os.environ["FOUNDRY_MODEL"] == env.policy.model, "Deployment mismatch")
    identity, patch = env.verify()
    image = image_id()
    seal = lock(base, design(root, env, image, identity, endpoint))
    task = env.pilot.task(tid, allow_heldout=True)
    env.check_docker()
    with AzureCliCredential(process_timeout=15) as cred:
        connection = (
            os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING") if cloud else None
        )
        obs = PilotTrace(
            connection_string=connection,
            credential=cred if connection else None,
            harness_only=True,
        )
        folder = None
        try:
            if cloud and not obs.cloud_enabled:
                print("Cloud unavailable. Continuing with local records.")
            if retry:
                folder = locate(base, index, seal)
                return evaluate(obs, env, task, lane, folder, identity)
            require(
                not path.exists(), "Slot already reserved. No automatic regeneration."
            )
            invoke = adapter(lane, task, image, endpoint, cred, obs)
            inspect.signature(invoke).bind(None)
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            cred.get_token("https://ai.azure.com/.default")
            source = env.source(task, allow_heldout=True)
            # Unmodified source must pass before paying for inference.
            from .development import verify_development

            with DockerWorkspace(image, source) as box:
                code = verify_development(
                    box.exec, timeout=env.policy.command_seconds, generic=True
                )
                require(
                    code == "target_boot" and box.stop_and_export(env.policy) == source,
                    "Source preflight failed",
                )
            reserve(base, index, seal)
            run = prepare_run(
                base / lane,
                pilot=env.pilot,
                task=task,
                policy=env.policy,
                source=source,
                architecture=lane,
                revision=revision,
                evaluator_identity=identity,
                environment_patch=patch,
                runtime_config=dict(
                    slot=index, plan=seal, image=image, cloud=obs.cloud_enabled
                ),
                allow_heldout=True,
            )
            folder = run.root
            print("Run", run.run_id, flush=True)
            result = await obs.generate(run, invoke, expected_stages=("execute",))
            print(
                {
                    k: result.record[k]
                    for k in (
                        "execution_status",
                        "termination_reason",
                        "artifact_status",
                        "agent_seconds",
                    )
                }
            )
            if result.record["artifact_status"] == "PRESENT":
                return evaluate(obs, env, task, lane, folder, identity)
            print("No present candidate. Independent grade unavailable.")
        finally:
            try:
                if folder:
                    ids = sorted({r["trace_id"] for r in obs.rows()})
                    with (folder / "trace-links.jsonl").open("a", encoding="utf8") as f:
                        print(
                            json.dumps(dict(trace_ids=ids, cloud=obs.cloud_enabled)),
                            file=f,
                        )
                    print("Local trace IDs", ids)
                if obs.cloud_enabled:
                    print("Exporter flush", obs.flush())
            finally:
                obs.close()


def report(root, pilot, model):
    """Keep all slots visible. Reuse 24's verified rollup and publish only valid grades."""
    from html import escape

    from .benchmark_reporting import export
    from .maf_comparison import LANES

    base = campaign(root)
    out = base / "report"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for tid in TASKS:
        task = pilot.task(tid, allow_heldout=True)
        for row in evidence.collect(base, task, model):
            folder = base / row["architecture"] / row["run_id"]
            meta = read_json(folder / "run.json")
            i = meta["runtime_config"]["slot"]
            require(
                ORDER[i - 1] == (tid, row["architecture"])
                and locate(base, i, lock(base, read_json(base / "plan.json")))
                == folder,
                "Slot mismatch",
            )
            row.update(
                slot=i,
                plan=meta["runtime_config"]["plan"],
                experiment=tid[-3:]
                + " · "
                + LANES[row["architecture"]].replace(
                    "18 · Copilot", "18 style · Scoped Copilot"
                ),
            )
            links = folder / "trace-links.jsonl"
            if links.exists():
                row["trace_ids"] = sorted(
                    {
                        x
                        for line in links.read_text().splitlines()
                        for x in json.loads(line)["trace_ids"]
                    }
                )
            gen = (
                read_json(folder / "generation.json")
                if (folder / "generation.json").exists()
                else {}
            )
            totals = (gen.get("usage") or {}).get("reported_totals", {})
            row.update(
                {
                    k: totals.get(k)
                    for k in (
                        "cache_read_tokens",
                        "cache_write_tokens",
                        "reasoning_tokens",
                    )
                }
            )
            row["evaluation_ids"] = [
                p.name for p in sorted((folder / "evaluations").glob("eval-*"))
            ]
            records.append(row)
    records.sort(key=lambda r: r["slot"])
    page = export(records, out)
    html = (
        page.read_text(encoding="utf8")
        .replace("Original seven", "Snapshot (unused)")
        .replace("Linked traces ", "Recorded trace IDs ")
        .replace("Native starts for 21 and 23", "Native starts for 21")
        .replace("185px 1fr", "240px 1fr")
        .replace("<select ", "<select disabled ")
        .replace("data[0].task_id+", "'002 + 004'+")
        .replace("MIGRATION LAB &nbsp; 24", "HELD-OUT PILOT &nbsp; 25")
    )
    header = [
        "Slot",
        "Task",
        "Architecture",
        "Execution",
        "Artifact",
        "Independent grade",
        "Gates",
        "Agent s",
        "Eval s",
        "Tools",
    ]
    body = []
    for i, (tid, lane) in enumerate(ORDER, 1):
        r = next((r for r in records if r["slot"] == i), {})
        state = "Reserved / inspect" if slot(base, i).exists() else "Pending"
        body.append(
            [
                i,
                tid[-3:],
                LANES[lane].replace("18 · Copilot", "18 style · Scoped Copilot"),
                r.get("execution_status") or state,
                r.get("artifact_status"),
                r.get("acceptance"),
                r.get("gates"),
                r.get("agent_seconds"),
                r.get("evaluation_seconds"),
                r.get("tool_attempts"),
            ]
        )
    table = (
        '<table style="width:100%;text-align:left;font-size:13px">'
        + "".join(
            "<tr>"
            + "".join(
                f'<{tag} style="padding:6px">{escape(str(x if x is not None else "—"))}</{tag}>'
                for x in cells
            )
            + "</tr>"
            for tag, cells in [("th", header)] + [("td", r) for r in body]
        )
        + "</table>"
    )
    page.write_text(
        html.replace(
            "</header>",
            '</header><section style="overflow:auto">' + table + "</section>",
        ),
        encoding="utf8",
    )
    preview = out / "foundry-preview.jsonl"
    preview.write_bytes(
        evidence.payload(records)
        if any(r["acceptance"] in ("PASS", "FAIL") for r in records)
        else b""
    )
    return table, records, page
