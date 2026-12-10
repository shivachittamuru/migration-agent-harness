# Reusable benchmarking foundation

Extract this archive into the root of `migration-agent-harness`. It adds/replaces
`src/migration_agent_harness/`, adds `tests/test_benchmark_foundation.py`, and adds
this guide. It does not change the notebook, dataset manifests, lock file, or
existing benchmark artifacts. The existing project console entry point is kept.

## Validate without model calls

In PowerShell, from the repository root, using the existing combined environment:

```powershell
.\.venv-copilot\Scripts\Activate.ps1
$env:PYTHONPATH = Join-Path $PWD 'src'
python -m pytest tests/test_benchmark_foundation.py -q
python -m migration_agent_harness --help
```

If pytest is absent, install it with the already-approved project package index
(e.g. `uv pip install pytest --default-index https://packagefeedproxy.microsoft.io/pypi/simple`).
No other installation is needed for offline tests or report replay.

## Replay notebook 15 (zero model calls, zero Docker runs)

```powershell
python -m migration_agent_harness replay --run artifacts/comparative-benchmark/comparison-v3-af9d5c82dbc3
```

If your run directory name differs, use the directory containing the completed
notebook 15 `config.json`, `full/`, and `report/`. The existing challenge manifest
must be at `benchmarks/golden/hex-java-python-challenge-v1.json`.

The regenerated report is under `artifacts/foundation-replay/<old-run-name>/`.
The old records and report are untouched. If the previous summary is available
and belongs to the same full run, the CLI compares the four arms' aggregates,
paired counts, incremental economics, and failure symptoms against it. It does
not compare HTML appearance or throughput (the refactored runner is stricter
about timing provenance). Missing records are marked incomplete. The historical
Copilot repair error remains an error, with aggregate cost unavailable.

## Optional live regression (four task attempts, not 320)

Keep the previous .env, SDK versions and native runtime. Ensure Docker Desktop
uses Linux containers, `az login` is valid, and the previously qualified local
image and Hugging Face cache are present. The CLI does not download images or
requalify the dataset. This command uses problem 0 only, all four arms, serially:

```powershell
python -m migration_agent_harness smoke --cases 1 --live
```

Optionally use `--cases 2` to include previously qualified problem 4 (eight task
attempts). Each repair arm can make multiple model calls; the flag is not a hard
monetary cap. The test deliberately creates a new `foundation-regression` run,
not a new full benchmark. Running the same command resumes cached attempts. Use
`--retry-errors` to retry only archived diagnostic ERROR rows after fixing the
cause, or `--label foundation-smoke-v2` for an independent fresh run. A functional
FAIL is not silently replaced. `Regression ready: True` means smoke passes,
usage is observed, and repair checks were exercised; it is not statistical
proof of equal quality or cost.

The runner uses dependency injection: `BenchmarkRunner` calls a case executor,
which owns workload-specific acceptance semantics. `FunctionCaseExecutor`
implements the existing HumanEval-X rules. A repository executor is deliberately
not implemented yet. Metrics/reports currently require notebook 15-compatible
row fields including hidden/original verdicts. Extend that contract after actual
repository experiments, not before.

## Evidence and limits

- Offline tests use synthetic fixture verdicts, not actual inference or Docker.
- The historical replay command uses your real local artifact records; these
  were not accessible when packaging this distribution.
- Live integration is based on the working committed notebook's exact SDK
  versions and calls, but has not been executed here.
- Docker isolation remains educational, not an adversarial production sandbox.
- Estimates use observed token counts and configured rates, not billed costs.
- Single writer per experiment directory; no distributed scheduling or CI/CD.
- No full-run CLI is exposed. Keep notebook 15 as the historical experiment.
