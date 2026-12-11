# MigrationBench repository lab — setup and troubleshooting

This guide accompanies `17_copilot_native_repository_migration.ipynb`. The first repository experiment uses the existing pinned `mb-java-001` manifest, `yandex-qatools/uri-differ` at commit `70266516e1d8092d369e9453a17396a23c75551f` (Java 8 → Java 17, minimal migration).

## 1. Use the existing consolidated environment

From the `migration-agent-harness` repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = Join-Path $PWD "src"
python --version
python -m pytest tests/test_benchmark_foundation.py -q
python -c "from importlib.metadata import version; print(version('microsoft-copilot-sdk')); print(version('agent-framework-foundry'))"
```

Expected Python: 3.12; SDK: 2.0.5; MAF Foundry: 1.16.2. If the environment needs synchronization, use `uv sync --locked` from the repository root. Do not reinstall or upgrade packages simply because this is a new workload.

Open the notebook in the consolidated `.venv` kernel. If VS Code does not discover it, register it explicitly:

```powershell
python -m ipykernel install --user --name migration-harness --display-name "Migration Harness (.venv)"
```

Check the native runtime:

```powershell
$runtime = Join-Path $PWD ".venv\copilot-runtime\1.0.118"
Get-ChildItem $runtime -Recurse -Filter runtime.node
```

If your previously verified runtime was retained in another directory, set the exact directory containing the extracted bundle before launching the kernel (or set it in the notebook before the runtime preflight):

```powershell
$env:COPILOT_CLI_EXTRACT_DIR = $runtime
```

Do not download the runtime again if it is already present. `truststore` initialization happens in the notebook before cloud SDK imports. Use the existing `.env` containing `FOUNDRY_PROJECT_ENDPOINT` and `FOUNDRY_MODEL`, and optional same-resource BYOK URL / model-rate overrides.

```powershell
az login
```

The live notebook uses `AzureCliCredential(process_timeout=30)`. It checks token acquisition without printing the token. No Azure resources are provisioned.

## 2. Verify Git and Docker Desktop

```powershell
git --version
docker version
docker info --format '{{.OSType}}'
```

The last command must return `linux`. Start Docker Desktop and switch to Linux containers if necessary. Ensure Docker has sufficient memory for a 2 GiB container, and adequate disk space for both Java images and dependency caches. A host JDK or host Maven installation is not required.

Optional: pull the base images before opening the notebook to separate image-download failures from build failures. The notebook also pulls them automatically if absent.

```powershell
docker pull maven:3.9.9-eclipse-temurin-8
docker pull maven:3.9.9-eclipse-temurin-17
```

Use these isolated compatibility images only for the lab, not production deployment. The notebook records the resolved image IDs; registry tags are not immutable.

## 3. Run the notebook in the repository

Run `copilot_native_repository_migration.ipynb` in `notebooks/`. 

The notebook checks `benchmarks/smoke/mb-java-001.json`, clones the pinned public source into a dedicated local artifact cache if needed, exports tracked files only, prepares trusted controls, and builds two cache images. It does **not** reuse the original mutable source checkout or edit the MigrationBench repository.

Initial trusted preparation needs access to GitHub, Docker Hub and the approved Maven dependency registry. Copilot/Foundry inference requires approved connectivity later. Once prepared, candidate Maven builds use `--network=none` and `mvn -o` (offline). No model calls occur by default.

If Docker image or Maven cache preparation fails, stop and inspect its log under `artifacts/repository-migration/mb-java-001/`. Configure the organization's approved Maven mirror and certificates for the trusted preparation step as required; never disable TLS or write credentials into Dockerfile layers. The notebook intentionally does not guess internal mirror URLs or credentials.

## 4. Required controls before live execution

| Control | Required outcome |
|---|---|
| Original Java 8 source | Build and original tests pass; class major version 52 |
| Human-authored Java 17 control | Build and original test identities preserved; class major version 61 |
| Java 8 bytecode control built on Java 17 | Build executes, but evaluator rejects wrong bytecode (52) |
| Original test file tampering | Rejected before build |
| Invalid POM policy / out-of-scope permissions | Rejected |

A green Maven exit code alone is insufficient. If any control fails, do not weaken the gate or proceed with live inference. Record whether the issue is dependency resolution, compiler/toolchain compatibility, test discovery, or the actual control patch. A positive control is a proposed reference, not a previously verified migration.

## 5. Run one live repository migration

Native Copilot file tools are **not an operating-system sandbox**. Prefer an approved disposable development machine/VM with no unrelated sensitive files. This lab allows native `view`, `grep`, `glob`, `edit`, rejects shell/external access and out-of-scope permissions, and supplies only the fixed `build_migration` custom tool. It uses a disposable public repository workspace; generated code executes in offline Docker snapshots, with no Docker socket, credentials, home directory, or original checkout mounted. The policy is educational, not hardened adversarial isolation. Keep generated evidence local.

After all controls pass, set `RUN_LIVE = True` immediately before the live execution cell and rerun that cell. The initial budget is one repository, up to five development builds, with a bounded session timeout and independent final evaluation. This is **not** a fixed dollar cap. No HumanEval-X benchmark is repeated.

Inspect the scorecard, patch, build trajectory, usage events and permission decisions. The output includes `repository-summary.json`, per-case JSON, build logs and candidate patch under the run directory. A model's claim that the migration passed is never the acceptance decision.

To retry an infrastructure `ERROR`, set `RETRY_ERRORS = True` and rerun the live cell. Cached successes remain unchanged; previous errors are archived. To deliberately repeat a completed functional attempt, change `RUN_LABEL` and rerun the configuration/RunStore cell, then the live cell. Do not retry failures just to improve a reported score.

## 6. Common blockers

| Symptom | Action |
|---|---|
| `ModuleNotFoundError: migration_agent_harness` | Select `.venv`, run from repo root, verify `uv sync --locked` or `PYTHONPATH` |
| Runtime missing / SSL download | Verify `COPILOT_CLI_EXTRACT_DIR` points at the already installed 1.0.118 bundle; restart kernel; do not disable TLS |
| Azure token subprocess timeout | Check `az login`; notebook sets 30 seconds |
| Docker daemon missing / Windows mode | Start Docker Desktop, use Linux containers |
| Maven online cache build fails | Review the trusted preparation log; check approved Maven Central/mirror and CA access |
| Maven offline dependency missing | Hold: dependency cache/policy gap, not a migration failure; qualify the dependency via trusted preparation before another versioned experiment |
| Wrong class version | Check compiler `source`/`target`/`release`; do not count build success alone |
| Test identity mismatch | Inspect baseline and candidate Surefire XML; do not lower the preservation requirement without recording a new evaluator policy |
| Copilot denies all edits | Inspect recorded permission kinds/path-in-scope flags; verify the request schema and tool names against installed SDK 2.0.5. Do not replace the handler with approve-all |
| Cached error | Explicit `RETRY_ERRORS=True`; verify run directory rather than changing a label alone |

## 7. Upstream MigrationBench checkout (optional for this notebook)

Notebook 17 uses a **local MigrationBench-inspired evaluator** with the pinned task. It does not claim an official MigrationBench score. The upstream evaluator checkout is not required for this notebook, so there is no need to reinstall its environment or rebuild the old evaluator Dockerfile to begin.

For subsequent official evaluator integration, inspect the previous sibling checkout without overwriting local compatibility patches:

```powershell
$bench = Join-Path (Split-Path $PWD -Parent) "MigrationBench"
if (Test-Path (Join-Path $bench ".git")) {
    git -C $bench rev-parse HEAD
    git -C $bench status --short
} else {
    git clone https://github.com/amazon-science/MigrationBench.git $bench
    git -C $bench checkout --detach a022ab3c622deac52f9e8deb4c1111174615301a
}
```

Expected pinned upstream revision: `a022ab3c622deac52f9e8deb4c1111174615301a`. If the existing checkout differs, inspect local changes before switching versions; no destructive reset. If its original environment still exists:

```powershell
Push-Location $bench
try {
    if (Test-Path ".venv\Scripts\python.exe") {
        .\.venv\Scripts\python.exe -m migration_bench.run_eval --help
    }
} finally { Pop-Location }
```

The earlier notebook recorded two upstream evaluator build issues: an ARM64-specific `JAVA_HOME` on AMD64 (resolved locally by symlinking the actual JDK to `/opt/java`) and package-download TLS failure (resolved through the approved enterprise package proxy). Preserve reviewed local patches separately. The earlier evaluator rejected the original project under Java 17, but that negative control was inconclusive because the build itself failed; official scoring must wait for independent positive and negative control validation.

## References

- [MigrationBench](https://github.com/amazon-science/MigrationBench)
- [Selected dataset](https://huggingface.co/datasets/AmazonScience/migration-bench-java-selected)
- [Copilot SDK](https://github.com/microsoft/copilot-sdk)
- [Maven official container images](https://hub.docker.com/_/maven)

After the smoke run, shortlist harder candidates using the optional metadata cell. Do not assume the single-module `uri-differ` evaluator generalizes to other repositories, multi-module projects or dependency-heavy migrations.
