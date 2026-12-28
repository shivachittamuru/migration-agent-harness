"""Notebook 24. Read existing evidence only. No agent or evaluator execution."""

import hashlib
import json
import re
from pathlib import Path

from .contracts import GATES, SAFE_ID, read_json, require
from .history import read_attempt
from .maf_comparison import LANES, comparison

FIELDS = {
    "Run": "run_id",
    "Execution": "execution_status",
    "Grade": "acceptance",
    "Gates": "gates",
    "Agent s": "agent_seconds",
    "Eval s": "evaluation_seconds",
    "Sum s": "combined_seconds",
    "Tools": "tool_attempts",
    "Input": "input_tokens",
    "Output": "output_tokens",
    "First write s": "first_write_seconds",
    "Repairs": "repairs",
    "Evaluator / repeat": "evaluator_repeat",
}
BY_LABEL = {v: k for k, v in LANES.items()}


def collect(base, task, model, snapshot=None):
    """Keep pinned IDs separate from later attempts, even when later attempts fail."""
    base = Path(base)
    index = {}
    if snapshot:
        data = read_json(snapshot)
        require(
            (task.task_id, model) == (data["task"], data["model"]),
            "Wrong snapshot for task/model. Use snapshot=None.",
        )
        for r in data["rows"]:
            key = (BY_LABEL[r["Experiment"]], r["Run"])
            require(key not in index and SAFE_ID.fullmatch(key[1]), "Bad snapshot ID")
            index[key] = r
        require(
            len(index) == len(LANES) and {k[0] for k in index} == set(LANES),
            "Incomplete snapshot",
        )
    local = {}
    for r in comparison(base, task, model, all_runs=True):
        if "Run" in r:
            local[BY_LABEL[r["Experiment"]], r["Run"]] = r
    rows = []
    for key in dict.fromkeys([*index, *local]):
        lane, run = key
        path = base / lane / run
        saved = index.get(key)
        current = local.get(key)
        source = "snapshot"
        r = saved
        extra = {}
        if current or path.exists():
            source = "local"
            try:
                require(
                    current
                    and current.get("Grade")
                    in ("PASS", "FAIL", "NOT_EVALUATED", "ERROR", "SKIPPED"),
                    "Unverified record",
                )
                raw = read_attempt(path, lane)
                require(
                    raw["architecture"] == lane and raw["task_id"] == task.task_id,
                    "Wrong identity",
                )
                meta = read_json(
                    path
                    / (
                        "run.json"
                        if (path / "run.json").exists()
                        else "provenance.json"
                    )
                )
                extra = {
                    k: raw.get(k)
                    for k in (
                        "candidate_digest",
                        "artifact_status",
                        "known_cache_read_tokens",
                        "estimated_model_usd",
                        "legacy_reported_estimated_model_usd",
                        "evaluation_attempts_observed",
                    )
                }
                extra["harness_commit"] = meta.get("harness_commit")
                if saved:
                    require(
                        all(
                            saved.get(k) == current.get(k)
                            for k in ("Grade", "Gates", "Execution", "Input", "Output")
                        ),
                        "Snapshot conflict",
                    )
                r = current
            except (OSError, TypeError, ValueError, KeyError, AttributeError):
                source = "review"
                r = {"Run": run, "Grade": "REVIEW"}
        row = {v: r.get(k) for k, v in FIELDS.items()}
        if source == "snapshot" and lane == "hybrid-native":
            extra["artifact_status"] = "INTEGRITY_ERROR"
        rows.append(
            dict(
                row,
                **extra,
                schema_version=1,
                architecture=lane,
                experiment=LANES[lane],
                task_id=task.task_id,
                task_digest=task.task_digest,
                model=model,
                model_version=None,
                actual_model_usd=None,
                source=source,
                pinned=bool(saved),
                trace_ids=[],
                snapshot_sha256=data["sha256"] if saved else None,
            )
        )
    return rows


def kql(rows):
    ids = [r["run_id"] for r in rows if SAFE_ID.fullmatch(r["run_id"])]
    return f"""let ids = dynamic({json.dumps(ids)});
union requests, dependencies, traces
| extend run_id=tostring(customDimensions["migration.run_id"]), kind=tostring(customDimensions["migration.trace_kind"])
| where run_id in (ids)
| summarize first_seen=min(timestamp), last_seen=max(timestamp), spans=count() by run_id, trace_id=operation_Id, kind
| order by first_seen desc"""


def correlate(rows, results):
    """Join only matching operation IDs obtained from Application Insights."""
    for row in rows:
        row["trace_ids"] = sorted(
            {
                str(x["trace_id"])
                for x in results
                if x.get("run_id") == row["run_id"]
                and re.fullmatch("[a-f0-9]{32}", str(x.get("trace_id", "")))
            }
        )
    return rows


def payload(rows):
    """Only allow predefined categories, opaque run IDs and gate totals into Foundry."""
    lines = []
    for r in rows:
        if r["acceptance"] not in ("PASS", "FAIL"):
            continue
        require(
            r["source"] in ("local", "snapshot")
            and SAFE_ID.fullmatch(r["run_id"])
            and r["architecture"] in LANES,
            "Unsafe identity",
        )
        require(re.fullmatch(r"drf-fastapi-\d{3}", r["task_id"]), "Unexpected task")
        require(
            r["gates"] in {f"{i}/{len(GATES)}" for i in range(len(GATES) + 1)},
            "Missing gate evidence",
        )
        out = {
            k: r[k]
            for k in (
                "run_id",
                "architecture",
                "task_id",
                "source",
                "acceptance",
                "gates",
            )
        }
        out["expected"] = (
            "PASS" if r["gates"] == f"{len(GATES)}/{len(GATES)}" else "FAIL"
        )
        lines.append(json.dumps(out, sort_keys=True))
    require(lines, "No graded rows to publish")
    return ("\n".join(lines) + "\n").encode()


def publish(client, rows, directory, *, evaluate=False):
    """Resume from a local receipt. Query evaluation status separately."""
    content = payload(rows)
    tag = hashlib.sha256(content).hexdigest()[:16]
    name = "sanka-gate-consistency"
    root = Path(directory)
    root.mkdir(exist_ok=True, parents=True)
    file = root / f"{name}-{tag}.jsonl"
    file.write_bytes(content)
    receipt = root / f"receipt-{tag}.json"
    state = read_json(receipt) if receipt.exists() else {"version": tag}

    def save(**kw):
        state.update(kw)
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(receipt)

    if "dataset" not in state:
        save(
            dataset=client.datasets.upload_file(
                name=name, version=tag, file_path=str(file)
            ).id
        )
    if evaluate and "run" not in state:
        with client.get_openai_client() as api:
            if "evaluation" not in state:
                schema = {
                    "type": "object",
                    "properties": {
                        k: {"type": "string"}
                        for k in json.loads(content.splitlines()[0])
                    },
                    "required": ["acceptance", "expected"],
                }
                save(
                    evaluation=api.evals.create(
                        name=name + "-" + tag,
                        data_source_config={"type": "custom", "item_schema": schema},
                        testing_criteria=[
                            {
                                "name": "grade_matches_gate_count",
                                "type": "string_check",
                                "operation": "eq",
                                "input": "{{item.acceptance}}",
                                "reference": "{{item.expected}}",
                            }
                        ],
                    ).id
                )
            save(
                run=api.evals.runs.create(
                    eval_id=state["evaluation"],
                    name=name + "-" + tag,
                    data_source={
                        "type": "jsonl",
                        "source": {"type": "file_id", "id": state["dataset"]},
                    },
                ).id
            )
    return state
