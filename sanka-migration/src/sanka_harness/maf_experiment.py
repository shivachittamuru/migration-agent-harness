"""Shared notebook entry points; evaluation is deliberately outside agent execution."""
from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from functools import partial

from azure.identity import AzureCliCredential
from dotenv import load_dotenv

from .contracts import GATES, read_json, sha, write_once
from .inference_broker import REQUESTS
from .maf_coding_tools import COMMAND_BYTES, OUTPUT_BYTES
from .maf_native_agent import (
    D6_PROMPT, EFFORT, MAF_CALL_SECONDS, MAF_MAX_OUTPUT_TOKENS, MAX_REPAIRS, PROMPT,
    TOOL_LIMIT, foundry_factory, migrate_maf, verify_sdk,
)
from .observability import Observability
from .runner import prepare_run
from .sandbox import POLICY_FLAGS, VOLUME_OPTIONS, image_id

LANES = ("maf", "copilot-native", "maf-native-agent", "maf-native-workflow")


async def live_attempt(root, *, env, task, source, image, identity, patch, architecture, execution, cloud,
                       benchmark_profile="historical", d6_run_id=None, print_events=False):
    load_dotenv(root / ".env", override=False)
    endpoint = os.environ["FOUNDRY_PROJECT_ENDPOINT"]
    model = os.environ["FOUNDRY_MODEL"]
    if model != env.policy.model or env.policy.requested_reasoning_effort != EFFORT or image != image_id():
        raise ValueError("Live configuration differs from the qualified image, deployment or reasoning effort")
    profile = None
    if benchmark_profile == "d6":
        from .maf_diagnostics import qualified_d6_profile

        if architecture != "maf-native-agent" or env.policy.generation_seconds != 900:
            raise ValueError("The D6 benchmark profile is restricted to Notebook 22A with the 900-second budget")
        profile = qualified_d6_profile(root, d6_run_id, task=task, model=model, image=image)
    elif benchmark_profile != "historical" or d6_run_id:
        raise ValueError("Use an explicit historical profile or select a matching D6 run")
    connection = os.environ["APPLICATIONINSIGHTS_CONNECTION_STRING"] if cloud else None
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    with AzureCliCredential(process_timeout=10) as credential:
        factory = foundry_factory(endpoint, model, credential)
        obs = Observability(connection_string=connection, credential=credential if connection else None)
        try:
            if cloud and not obs.cloud_enabled:
                raise RuntimeError(f"Cloud exporter setup failed: {obs.cloud_setup_error}")
            run = prepare_run(root / "artifacts" / "sanka-migration" / architecture, pilot=env.pilot,
                task=task, source=source, policy=env.policy, architecture=architecture, revision=revision,
                evaluator_identity=identity, environment_patch=patch, runtime_config={
                    "sdk": verify_sdk(), "image": image, "docker_flags": list(POLICY_FLAGS),
                    "workspace_limits": VOLUME_OPTIONS, "inference_route": "maf-foundry-responses",
                    "benchmark_profile": benchmark_profile, "qualifying_d6_run_id": d6_run_id,
                    "reasoning_effort_requested": profile.reasoning if profile else EFFORT,
                    "explicit_session": profile.use_session if profile else True,
                    "terminal_enabled": profile.terminal_for_slice if profile else True,
                    "print_events": print_events, "model_call_limit": REQUESTS,
                    "max_output_tokens": profile.max_tokens if profile else MAF_MAX_OUTPUT_TOKENS,
                    "inference_timeout_seconds": MAF_CALL_SECONDS,
                    "function_calls_per_turn": TOOL_LIMIT,
                    "terminal_command_bytes": COMMAND_BYTES, "terminal_output_bytes": OUTPUT_BYTES,
                    "development_repair_limit": MAX_REPAIRS, "cloud_traces": cloud,
                    "live_checkpointing": False,
                    "coding_prompt_digest": sha((D6_PROMPT if profile else PROMPT).encode("utf-8")),
                })
            print("Generation evidence:", run.root)
            result = await obs.generate(run, partial(migrate_maf, image=image, client_factory=factory,
                                                     obs=obs, execution=execution, profile=profile,
                                                     print_events=print_events), expected_stages=("execute",))
            print({k: result.record[k] for k in ("execution_status", "artifact_status", "termination_reason", "agent_seconds")},
                  flush=True)
            grade = None
            if result.candidate and result.candidate.artifact_status == "PRESENT":
                grade = obs.evaluate(env, task, result.candidate, run.root, generation_id=run.run_id,
                                     architecture=architecture, expected_identity=identity)
                print("Independent evaluation:", grade["evaluation_id"], grade["acceptance"])
            else:
                print("Independent evaluation not started: no complete frozen candidate "
                      f"({result.record['artifact_status']}).")
            return run, result, grade
        finally:
            try:
                if "run" in locals():
                    write_once(run.root / "trace-summary.json", {"spans": obs.rows(), "export_requested": cloud})
                if cloud:
                    print("Exporter flush (not ingestion confirmation):", obs.flush())
            finally:
                obs.close()


def compare_attempts(root, task, model):
    """Return all comparable development verdicts, including failed attempts and regrades."""
    base = root / "artifacts" / "sanka-migration"
    rows = []
    for lane in LANES:
        for directory in sorted((base / lane).glob("*")):
            record_path = directory / ("summary.json" if lane == "maf" else "generation.json")
            if not record_path.is_file():
                continue
            record = read_json(record_path)
            if record.get("task_id") != task.task_id:
                continue
            meta = read_json(directory / "run.json") if (directory / "run.json").is_file() else {}
            requested = meta.get("policy", {}).get("model", record.get("model_requested"))
            if requested != model:
                continue
            evaluations = [directory] if lane == "maf" else sorted((directory / "evaluations").glob("eval-*"))
            comparable = []
            for attempt in evaluations:
                result_path = attempt / "result.json"
                if not result_path.is_file():
                    continue
                report = read_json(result_path)
                provenance = report.get("provenance", {})
                if (provenance.get("task_digest"), provenance.get("source_digest"),
                    provenance.get("evaluator_version"), provenance.get("repeat"),
                    provenance.get("candidate_digest")) != (
                        task.task_digest, task.source_digest, "1.0.0", 2, record.get("candidate_digest")):
                    continue
                if lane == "maf":
                    grade = record
                elif (attempt / "evaluation.json").is_file():
                    grade = read_json(attempt / "evaluation.json")
                    if grade.get("generation_id") != directory.name or grade.get("candidate_digest") != record.get("candidate_digest"):
                        continue
                else:
                    continue
                comparable.append({
                    "evaluation_id": grade.get("evaluation_id", "legacy"),
                    "acceptance": grade["acceptance"], "evaluation_seconds": grade.get("evaluation_seconds"),
                    "gates_passed": sum(report["hard_gates"].get(g) is True for g in GATES),
                })
            rows.append({"lane": lane, "run_id": directory.name, "agent_seconds": record.get("agent_seconds"),
                         "execution_status": record.get("execution_status", "legacy"),
                         "termination_reason": record.get("termination_reason"),
                         "artifact_status": record.get("artifact_status", "legacy"),
                         "evaluation_status": ("COMPARABLE" if comparable else "NOT_STARTED" if not evaluations
                                               else "NO_COMPARABLE_RESULT"),
                         "usage": (record.get("usage") or {}).get("reported_totals"),
                         "estimated_model_usd": record.get("estimated_model_usd") if lane != "maf" else None,
                         "evaluations": comparable})
    return rows


def timing_breakdown(run):
    if run is None:
        return "No live generation in this notebook session."
    for line in (run.root / "events.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["event"] == "maf_native.timing":
            phases = ("inference", "tool", "verification", "workflow", "sandbox_setup", "export", "cleanup", "unattributed")
            return {phase: record[phase] for phase in phases}
    raise RuntimeError("No MAF timing summary in recorded generation")


def generation_diagnostics(evidence):
    """Read the recorded run without starting a model, Docker or evaluator."""
    record = read_json(evidence / "generation.json")
    events = [json.loads(line) for line in (evidence / "events.jsonl").read_text(
        encoding="utf-8").splitlines()]
    model = [row for row in events if row["event"] == "maf_native.inference"]
    tools = [row for row in events if row["event"] == "maf_native.tool"]
    ledger_path = evidence / "usage.jsonl"
    ledger = {}
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            observation = json.loads(line)
            ledger[observation["observation_id"]] = observation
    calls = []
    for index, row in enumerate(model, 1):
        call = row.get("call_number", index)
        observation = ledger.get(f"maf-call-{call}", {})
        calls.append({"call_number": call, "seconds": row["seconds"], "status": row["status"],
                      "finish_reason": row.get("finish_reason"),
                      **{key: row.get(key, observation.get(key))
                         for key in ("input_tokens", "output_tokens", "reasoning_tokens")}})
    sandbox_events = {"maf_native.sandbox_setup", "maf_native.export", "maf_native.cleanup"}
    return {
        "execution": record["execution_status"],
        "termination": record["termination_reason"],
        "artifact": record["artifact_status"],
        "target_files": record["target_files"],
        "evaluation_attempts": sum(path.is_dir() for path in (evidence / "evaluations").glob("eval-*")),
        "sandbox": {row["event"].split(".")[1]: row["status"] for row in events
                    if row["event"] in sandbox_events},
        "observed_model_calls": len(model),
        "longest_model_call_seconds": round(max((row["seconds"] for row in model), default=0), 3) if model else None,
        "observed_tool_calls": len(tools),
        "tool_counts": dict(Counter(row.get("operation") or "unknown" for row in tools)),
        "first_target_observed_seconds": next((row["elapsed_seconds"] for row in events
                                              if row["event"] == "maf_native.first_target"), None),
        "model_calls": calls,
        "tool_failures": [{key: row[key] for key in ("sequence", "status", "exit_code", "error_type") if key in row}
                          for row in tools if row["status"] != "OK"],
        "verification_runs": sum(row["event"] == "maf_native.verification" for row in events),
        "verification_outcomes": [row.get("check_code") or row["status"] for row in events
                                  if row["event"] == "maf_native.verification"],
    }
