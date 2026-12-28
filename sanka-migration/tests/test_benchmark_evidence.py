import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sanka_harness import Pilot, RunPolicy
from sanka_harness.benchmark_evidence import collect, correlate, kql, payload, publish
from sanka_harness.benchmark_reporting import export

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
TASK = Pilot.load(BENCH / "pilot-v1.json").task()
MODEL = RunPolicy().model
SNAP = BENCH / "spotlight-001.json"


@pytest.fixture
def rows(tmp_path):
    return collect(tmp_path, TASK, MODEL, SNAP)


def test_snapshot(rows):
    assert len(rows) == 7 and sum(r["acceptance"] == "PASS" for r in rows) == 6
    assert (
        rows[0]["execution_status"] == "LIMIT_REACHED"
        and rows[0]["acceptance"] == "PASS"
    )
    assert (
        rows[-1]["combined_seconds"] is None
        and rows[-1]["acceptance"] == "NOT_EVALUATED"
    )
    assert rows[-1]["artifact_status"] == "INTEGRITY_ERROR"
    assert rows[-2]["agent_seconds"] == 289.4 and rows[1]["combined_seconds"] == 666
    assert all(r["actual_model_usd"] is None for r in rows)


def test_wrong_model(tmp_path):
    with pytest.raises(ValueError):
        collect(tmp_path, TASK, "unrelated", SNAP)


def test_no_silent_fallback(rows, tmp_path):
    (tmp_path / "maf" / rows[0]["run_id"]).mkdir(parents=True)
    assert collect(tmp_path, TASK, MODEL, SNAP)[0]["acceptance"] == "REVIEW"


def test_failed_attempt_preserved(tmp_path):
    p = tmp_path / "hybrid-native" / "new-attempt"
    p.mkdir(parents=True)
    (p / "run.json").write_text(
        json.dumps(
            dict(
                run_id=p.name,
                task=dict(task_id=TASK.task_id),
                policy=dict(model=MODEL),
                schema_version="v1",
            )
        )
    )
    (p / "generation.json").write_text(
        json.dumps(
            dict(execution_status="ERROR", artifact_status="EMPTY", agent_seconds=1)
        )
    )
    rows = collect(tmp_path, TASK, MODEL, SNAP)
    assert (
        len(rows) == 8
        and rows[-1]["source"] == "local"
        and rows[-1]["artifact_status"] == "EMPTY"
    )
    assert not rows[-1]["pinned"] and len(payload(rows).splitlines()) == 6
    assert len(collect(tmp_path, TASK, MODEL)) == 1


def test_preview(rows):
    rows[0].update(prompt="SECRET", acceptance="FAIL", gates="7/8")
    raw = payload(rows)
    assert b"SECRET" not in raw and len(raw.splitlines()) == 6
    assert json.loads(raw.splitlines()[0])["expected"] == "FAIL"
    rows[0]["run_id"] = "../../bad"
    with pytest.raises(ValueError):
        payload(rows)


def test_export(tmp_path, rows):
    rows[0]["experiment"] = "</script><img>"
    html = export(rows, tmp_path).read_text(encoding="utf8")
    assert "</script><img>" not in html
    assert len((tmp_path / "attempts.jsonl").read_bytes().splitlines()) == 7
    assert (tmp_path / "foundry-preview.jsonl").read_bytes() == payload(rows)
    assert all(r["run_id"] in kql(rows) for r in rows)


def test_link(rows):
    result = {"run_id": rows[0]["run_id"], "trace_id": "f" * 32}
    correlate(rows, [result, result, dict(result, trace_id="bad")])
    assert rows[0]["trace_ids"] == ["f" * 32] and not rows[-1]["trace_ids"]


def test_cloud_resume(tmp_path, rows):
    client = MagicMock()
    api = client.get_openai_client.return_value.__enter__.return_value
    client.datasets.upload_file.return_value.id = "dataset"
    api.evals.create.return_value.id = "eval"
    api.evals.runs.create.return_value.id = "run"
    assert "run" not in publish(client, rows, tmp_path)
    client.get_openai_client.assert_not_called()
    for _ in range(2):
        assert publish(client, rows, tmp_path, evaluate=True)["run"] == "run"
    client.datasets.upload_file.assert_called_once()
    api.evals.create.assert_called_once()
    api.evals.runs.create.assert_called_once()
    assert (
        api.evals.runs.create.call_args.kwargs["data_source"]["source"]["id"]
        == "dataset"
    )
    assert (
        api.evals.create.call_args.kwargs["testing_criteria"][0]["type"]
        == "string_check"
    )


def test_historical_root(rows, monkeypatch):
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
    from sanka_harness.observability import Observability

    obs = Observability(harness_only=True)
    try:
        r = rows[-2]
        with obs.root(
            run_id=r["run_id"],
            task_id=r["task_id"],
            architecture=r["architecture"],
            kind="historical",
        ) as span:
            obs.result(span, r)
        assert (
            not obs.cloud_enabled
            and obs.spans()[0].attributes["migration.run_id"] == r["run_id"]
        )
    finally:
        obs.close()
