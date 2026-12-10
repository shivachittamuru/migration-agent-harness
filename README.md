# Migration Agent Harness

A reusable engineering and evaluation harness for AI-powered software migration using Microsoft Agent Framework (MAF) with Microsoft Foundry, and Microsoft Copilot SDK.

The project compares deterministic orchestration, autonomous coding agents, and hybrid architectures across increasingly complex migration workloads — measuring quality, performance, reliability, and cost per accepted migration.

## Current status

- Completed an 80-task Java-to-Python HumanEval-X benchmark across four agent configurations.
- Extracted reusable agent adapters, independent evaluation, experiment execution, persistence, metrics, and reporting into a tested Python package.
- Next: repository-level migration using native coding tools and MAF + Copilot hybrid orchestration.

See [Research and findings](docs/research-and-findings.md) for benchmark results, architectural insights, and the roadmap.

## Getting started

Requires Python 3.12, uv, and the dependencies in `pyproject.toml`. For live experiments, configure Microsoft Foundry, the Copilot native runtime, and Docker Desktop (Linux containers). See [environment and validation instructions](FOUNDATION_SETUP.md) and the setup cells in notebook 14.

```powershell
git clone https://github.com/shivachittamuru/migration-agent-harness.git
cd migration-agent-harness
```

From the configured combined environment:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = Join-Path $PWD "src"
python -m pytest tests/test_benchmark_foundation.py -q
python -m migration_agent_harness --help
```

Replay existing benchmark artifacts without model calls or Docker execution (replace the example path with your local run directory):

```powershell
python -m migration_agent_harness replay `
    --run artifacts/comparative-benchmark/comparison-v3-af9d5c82dbc3
```

Run a small live regression: one qualified task across four agent configurations. Requires valid Azure CLI authentication, `.env` configuration, the installed Copilot runtime, qualified dataset cache, and the local Docker image. This consumes model quota.

```powershell
az login
python -m migration_agent_harness smoke --cases 1 --live
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/migration_agent_harness/` | Reusable benchmarking infrastructure and agent adapters |
| `notebooks/` | Incremental experiments and learning labs |
| `benchmarks/` | Versioned datasets and evaluation manifests |
| `tests/` | Automated regression tests |
| `docs/` | Research findings and architectural direction |
| `artifacts/` | Locally generated execution evidence and reports |

This is an experimental harness, not a production-ready migration platform. Generated artifacts and credentials should remain local.
