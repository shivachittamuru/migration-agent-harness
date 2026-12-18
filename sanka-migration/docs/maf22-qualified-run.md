# Notebook 22A / 22B: qualified full-migration update

**Base inspected:** `feature/sanka-migration` at `a59084a99765b17e6b760446cc4c8296c8b4a263`.

This is a five-file overlay, not a new repository. The existing Notebook 21 coding image, evaluator, original MAF adapter, diagnostic runner, workflow graph, and benchmark evidence are deliberately unchanged. Both replacement notebooks call the new `maf_qualified.py` entry point. They retain the original development task and independent acceptance criteria. The notebooks have no saved live outputs; the D1–D5 evidence remains in Git history/local artifacts, with the observed timings summarized in 22A.

## Apply and execute

1. Stop Copilot from editing these files. Back up or commit any local notebook changes first. Verify that the existing checkout includes the base revision or compatible versions of `maf_diagnostics.py`, `maf_native_agent.py`, `maf_experiment.py`, and `maf_native_workflow.py`.
2. From the repository root in PowerShell, extract the ZIP into the checkout (replace the example ZIP path):

   ```powershell
   git status --short
   Expand-Archive -LiteralPath "$HOME\Downloads\maf22_qualified_update.zip" -DestinationPath . -Force
   git status --short
   ```

   Only the two notebooks are replaced; the new adapter, test file, and this note are added. No artifacts, credentials, or source fixture files are included. Restart the repository `.venv` kernel; start Docker Desktop with Linux containers and use the qualified Notebook 21 image.
3. Open **22A**. Run setup, sandbox qualification, and offline tests with `RUN_LIVE=False` and `EXPORT_CLOUD_TRACES=False`. If tests fail, stop and inspect the failure rather than running the paid experiment.
4. Since the saved D1–D5 probes passed, repeating them is optional. Keep `LIVE_PROBE=None`. Set `RUN_LIVE=True` in the live cell or after setup, then run the full benchmark cell once. It prints immediate metadata and stops on missing progress. Optional D6 is the same complete migration under a 300-second active diagnostic budget, without grading or cloud export; it need not be run before the full benchmark.
5. Once 22A independently passes, run **22B** offline setup and recovery qualification, then its live cell using the same profile. A matching accepted 22A is required automatically. If 22A fails, do not run 22B.
6. To evaluate unrestricted terminal capability, explicitly change `enable_terminal=True` in both notebooks. Qualify 22A again before 22B. The initial dedicated-tools-only profile executes source and target checks in Docker, but does not expose a general-purpose shell to the model. It is intentionally a more constrained capability configuration, not an equivalent measurement of the full shell-enabled agent.

## What changed and why

The previous full run used explicit medium effort and a persistent session, with broad shell access and no progress watchdog. The successful D5 slice omitted reasoning effort, used an 8,192-token ceiling, omitted explicit sessions, and offered dedicated list/read/write and development-check tools. It generated a file in 24.9 seconds and completed in 37.2 seconds. Earlier full failures used substantially more inference and wrote nothing or wrote very late. These facts do not isolate a single cause.

The new shared profile starts from the D5 settings but requests the **entire** source-derived migration contract. Both notebooks use the same agent construction, options, bounded tool registry and watchdog. There are no extra planning or review model calls. `QualifiedExecution` plugs into the existing `migrate_maf` diagnostic protocol and drives either the existing `single_agent` loop or the existing `native_workflow` graph. The original `CodingAgent` is retained for reproducibility and its existing tests. It is not the path used by the new notebook live cells.

- No explicit reasoning option by default; 8,192 output-token ceiling; no explicit persistent session. A repair turn repeats the full contract and receives the public development failure, so it does not depend on a previous chat history.
- Dedicated tools by default; general shell is a controlled opt-in. Maximum 32 function calls per turn; existing 40 model-call limit, 120-second per-call timeout, and two host-directed repairs remain.
- Mandatory host development verification is required even if the model says it has finished. An empty chat summary alone is not treated as a migration failure; inspect the actual workspace instead.
- Progress guards: a successful source read by 60 s, nonempty target by 180 s, verification started by 300 s; inherited consecutive-failure, repeated-operation, and repeated-truncation guards. The same D1–D5 middleware shields/drains bounded in-flight tools before export. With default policy, 810 seconds are available to active generation and 90 seconds reserved inside the nominal 900-second budget for cancellation/draining/cleanup. This is cooperative, not a provider billing hard cap.
- Live metadata includes model/tool start/end, token and finish-reason observations, target changes, verification outcomes and guard reason. Raw model/tool contents are not exported. Historical and new profiles are distinguished by recorded model options, image, tools, guard thresholds, prompt hash and shared implementation hashes. D6 artifacts are stored in the diagnostics lane and excluded from benchmark comparisons.
- By default the evaluator starts only after completed generation with a present candidate, avoiding an expensive grade for a known stopped attempt. The `EVALUATE_INCOMPLETE=True` switch explicitly restores the historical policy of grading a present candidate regardless of execution status. Frozen incomplete artifacts remain available for later regrading; acceptance gates are unchanged. A development smoke pass is not independent acceptance.
- 22B requires an independently accepted 22A with matching shared code/profile, image and comparable task provenance. The existing local recovery experiment remains separate; live checkpointing is still off.

## Validation and remaining limits

The replacement notebooks are valid nbformat v4 notebooks and every code cell compiles (including notebook top-level await). The two new Python files compile. Local isolated smoke tests used stand-ins for the unavailable SDK to validate profile options, progress deadlines, full execution and cancellation logic; these are not pinned-MAF or Docker integration tests. The included `test_maf_qualified.py` adds actual scripted-client/Docker regressions, using the existing test infrastructure. The notebook qualification cell runs them on your machine alongside the existing MAF tests. No paid Foundry inference, Docker, or Sanka evaluation was executed in the creation environment; the pinned SDK and your qualified image were not available. Live success is not yet established.

The next paid 22A run should tell us whether the healthy D5 settings generalize to the full migration. If it stops, inspect `termination_reason`, the first observed target time, call usage, and the public development check; don't extend the deadline or run 22B reflexively.
