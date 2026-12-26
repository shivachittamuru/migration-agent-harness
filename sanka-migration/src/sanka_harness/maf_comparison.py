"""Read-only, task-specific comparison of the controlled and native Sanka lanes."""

import json
from pathlib import Path
from types import SimpleNamespace

from .contracts import GATES, read_json
from .evaluator import verdict
from .history import read_attempt

LANES = {
    "maf": "17 · MAF",
    "copilot": "18 · Copilot",
    "hybrid": "19 · Hybrid",
    "copilot-native": "21 · Copilot native",
    "maf-native-v2": "22A · MAF agent",
    "maf-workflow-v2": "22B · MAF workflow",
    "hybrid-native": "23 · Hybrid native",
}


def _grade(path, row, task, modern):
    if row["acceptance"] not in ("PASS", "FAIL"):
        return row["acceptance"], None, None
    if modern:
        attempts = sorted((path / "evaluations").glob("eval-*"))
        if not attempts:
            return "Missing evaluation", None, None
        path = attempts[-1]
        if not (path / "evaluation.json").exists():
            return "Interrupted evaluation", None, None
        grade = read_json(path / "evaluation.json")
        if (grade.get("generation_id"), grade.get("candidate_digest")) != (
            row["run_id"],
            row["candidate_digest"],
        ):
            return "Identity mismatch", None, None
        if grade.get("acceptance") != row["acceptance"]:
            return "Review regrade", None, None
    report = read_json(path / "result.json")
    candidate = SimpleNamespace(candidate_id=row["candidate_id"], digest=row["candidate_digest"])
    decision, _ = verdict(report, 0, task, candidate)
    if not candidate.digest or not candidate.candidate_id or decision != row["acceptance"]:
        return "Unverified report", None, None
    passed = sum(report["hard_gates"][k] for k in GATES)
    prov = report["provenance"]
    return decision, f"{passed}/{len(GATES)}", (prov.get("evaluator_version"), prov.get("repeat"))


def _events(path):
    log = path / "events.jsonl"
    first, repairs, tools = None, None, None
    if log.exists():
        repairs = 0
        for line in log.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            kind = event.get("event")
            if kind == "maf.first_write":
                first = event.get("elapsed_seconds")
            if kind == "copilot.tool_started":
                tools = (tools or 0) + 1
            if kind == "copilot.development_repair" or (
                kind == "maf.start" and event.get("stage", "").startswith("repair-")
            ):
                repairs += 1
    return first, repairs, tools


def comparison(base, task, model, *, all_runs=False):
    """Latest matching attempt per lane by run ID, including unsuccessful generations."""
    rows = []
    for lane, label in LANES.items():
        found = False
        for path in sorted((Path(base) / lane).glob("*"), reverse=True):
            if not path.is_dir():
                continue
            info = {"Experiment": label, "Run": path.name}
            try:
                row = read_attempt(path, lane)
                if not row or row["task_id"] != task.task_id:
                    continue
                modern = (path / "run.json").exists()
                meta = read_json(path / ("run.json" if modern else "provenance.json"))
                deployed = meta["policy"]["model"] if modern else meta.get("model_requested")
                if deployed != model:
                    continue
                if row["run_id"] != path.name:
                    raise ValueError("Run ID mismatch")
                status, gates, version = _grade(path, row, task, modern)
                first, repairs, native = _events(path)
                agent = row["agent_seconds"]
                evaluation = row["evaluation_seconds"] if gates else None
                info.update(
                    {
                        "Execution": row["execution_status"],
                        "Grade": status,
                        "Gates": gates,
                        "Agent s": agent,
                        "Eval s": evaluation,
                        "Sum s": agent + evaluation
                        if evaluation is not None and agent is not None
                        else None,
                        "Tools": native if lane in ("copilot-native", "hybrid-native") else row["tool_attempts"],
                        "Input": row["input_tokens"],
                        "Output": row["output_tokens"],
                        "First write s": first,
                        "Repairs": repairs,
                        "Evaluator / repeat": f"{version[0]} / {version[1]}"
                        if version and None not in version
                        else None,
                    }
                )
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                info["Grade"] = "Check evidence"
            found = True
            rows.append(info)
            if not all_runs:
                break
        if not found:
            rows.append({"Experiment": label, "Grade": "No matching run"})
    return rows


def table(rows, *, details=False):
    from html import escape

    columns = [
        "Experiment",
        "Execution",
        "Grade",
        "Gates",
        "Agent s",
        "Eval s",
        "Sum s",
        "Tools",
        "Input",
        "Output",
    ]
    if details:
        columns = ["Experiment", "Run", "First write s", "Repairs", "Evaluator / repeat"]

    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:,.1f}"
        if isinstance(v, int):
            return f"{v:,}"
        return escape(str(v))

    header = "".join(f"<th>{c}</th>" for c in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{fmt(r.get(c))}</td>" for c in columns) + "</tr>" for r in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"
