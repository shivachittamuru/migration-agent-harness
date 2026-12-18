---
title: Capability-optimized MAF experiments
description: Run and compare the isolated 22A coding agent and 22B workflow.
---

## Run the experiments

1. Start Docker Desktop in Linux container mode. Use the same local coding
   image as [Notebook 21](../notebooks/21_copilot_native_coding_agent.ipynb).
   If it is missing, use the build command in the
   [Copilot-native design](./copilot-native-design.md).
2. Select the repository `.venv` kernel in
   [Notebook 22A](../notebooks/22a_maf_native_coding_agent.ipynb) and
   [Notebook 22B](../notebooks/22b_maf_native_workflow.ipynb). Run all with
   `RUN_LIVE=False` and `EXPORT_CLOUD_TRACES=False`. The notebook checks
   verify `agent-framework-core==1.26.0` and
   `agent-framework-foundry==1.16.2` without upgrading dependencies.
3. Use your existing host Azure CLI identity and the same
   `FOUNDRY_PROJECT_ENDPOINT` and `FOUNDRY_MODEL=claude-opus-5-5` as the earlier
   notebooks. After local qualification, approve disclosure of the development
   fixture to that deployment, enable `RUN_LIVE`, restart and run all.
   Enable cloud export only when needed. It uses the existing Application
   Insights connection and `sanka-maf-native` identity.

## Shared design

MAF reasoning and authentication stay on the host. The only model-controlled
code runs in Notebook 21's network-disabled Docker workspace. There is no
MAF inference broker. The native MAF function loop gets bounded list and read
tools, a shell for search, editing and tests, a writer for root `target_*.py`,
and the shared development checker. Shell access can change
source inside the sandbox, but export rejects changed originals, extra files
and unsafe entries. Source tests and settings remain part of the frozen input.

Both experiments request medium reasoning via Foundry Responses options and
use the common 900-second generation deadline. The route and tool serialization
differ from Copilot's Anthropic Messages transport; equal requested effort
does not prove equal effective reasoning. MAF keeps the shared 40-call cap
but requests at most 8,192 output tokens per response instead of the Copilot
broker's 48,000. Each MAF call, including SDK retries inside it, gets at most
120 seconds or the remaining generation budget, whichever is shorter. A
call timeout ends generation and preserves any exportable work; it does not
start another agent turn. The MAF function loop allows
up to 128 function calls per turn instead of the controlled harness's 40
operations. The ordinary command limit is 60 seconds or the remaining
generation budget, whichever is shorter. Shell input and returned output
are each limited to 16 KiB, and the shell caps output files at 256 KiB.
Docker remains the security boundary, not the command wrapper or tool schema.

22A continues one MAF session in a small host loop. 22B uses a MAF
`WorkflowBuilder` graph with typed executors, conditional edges and the same
session. Both permit two repairs and only share development check outcomes.
Independent grading stays outside the loop. The live configuration switch is
the approval boundary; no workflow stage grants new privileges.

## What recovery demonstrates

22B's separate offline experiment writes a smoke-only target, stops the
original workspace's writers, and pairs an audited archive with a digest in
MAF workflow state. It cancels during the next executor, opens a new
`FileCheckpointStorage`, stages a new Docker workspace, checks the restored
digest and resumes verification without rerunning implementation. The
checkpoint and snapshot are temporary local data. This does not demonstrate
atomic crash recovery, paid chat history persistence, or safe replay of
arbitrary side effects. Live comparisons do not enable checkpoints or include
the recovery time.

## Interpret the evidence

The original 22A and 22B runs used 871.5 and 867.4 seconds inside model calls,
respectively, and reported 78,382 and 79,048 output tokens. Per-call input
grew from 771 to 51,678 and 55,082 tokens, respectively. All observed coding
tool calls were terminal calls (22A: four errors out of 16; 22B: three out of
21). The 22A notebook logged a disconnect and retry; the evidence does not
separate retry time or prove which component logged it. Neither run reached
verification. Both completed the sandbox export and cleanup without finding
any target files.

A later 22A attempt had the prompt-only change but still requested 48,000
tokens per call. It was cancelled after 729.4 seconds (702.9 inside model calls,
54,174 reported output tokens) with no target files. This is evidence against
relying on a prompt change alone.

The latest saved 22A notebook output points to that 729.4-second cancellation
(`maf-native-agent-20261217t190725z-806db07c`), not a revised 900-second attempt.
Its recorded Git HEAD is `5104c24`. It had 15 completed calls and one cancelled
call; completed-call inputs grew from 844 to 30,392 tokens. It recorded 16
terminal operations (one failure), no dedicated write, no nonempty target and no
development verification. Its older journal does not record finish reasons or
reasoning-token splits. The HEAD identifies the repository commit, not uncommitted
notebook or module edits loaded by the kernel.

The revised settings are visible in saved **22B** attempt
`maf-native-workflow-20261217t193141z-c7b4a012` (recorded HEAD `2810b13`):
8,192 output tokens and a 120-second per-call deadline. It did not report a
generation timeout. Across 24 completed calls, inference took 853.7 of 884.45
seconds and reported 86,587 output tokens. Inputs grew from 1,098 to 35,488.
The agent used the dedicated list once, never used the dedicated read, and did
most pre-write work through the terminal (two terminal errors). The first
dedicated write was at 539.266 seconds. Mandatory verification reached
`target_boot`, repair ended with two consecutive `length` responses at 8,192
output tokens, and the turn reported `RuntimeError`. The journal records the
exception class, not its cause or stack; the adapter's empty-completion check
is consistent with these events but cannot be confirmed from that record.
Export and cleanup succeeded, preserving two target files as `PARTIAL`.
No recorded call timed out. The evidence confirms late editing, failed boot
and response truncation, not a Docker failure or a provider retry count.

Notebook 17 used the same deployment alias with no explicit effort or output
ceiling. It passed in 328.602 seconds with 34,794 reported output tokens and
18 controlled tool attempts: one list, 13 reads and four writes. An offline
HTTP capture through the pinned Foundry SDK confirmed the old 22A and 22B
configuration sent `reasoning.effort=medium` and `max_output_tokens=48000`
on each Responses call. These are wire options, not proof of how Foundry
translated them for Claude. The larger context and long responses are
observed. How much came from reasoning, generated shell text, repeated
diagnosis, provider latency, or retries is unknown. The lower response cap
and dedicated reads target those costs without changing Docker or acceptance.

The local journal reports exclusive timing slices plus per-turn and per-stage
durations, including repair turns. Do not add those nested durations to the
exclusive totals. SDK model-call wall time includes network and SDK overhead;
internal provider compute and retries are not separately observed. Sandbox
setup, stop-and-export, cleanup and unattributed time stay visible. The
evaluator runs outside generation and uses the existing timeout and frozen
candidate identity.

For an empty export, run the final diagnostics cell in Notebook 22A after
setup, without running live generation. `EMPTY` means the export passed audit
but contained no target files; `NOT_STARTED` means the evaluator did not run.
Successful sandbox startup, export and cleanup distinguish this from a Docker
failure. Check inference wall time separately from shell failures. New runs
record shell exit codes or exception types, per-call usage and finish reason when reported,
and elapsed time to the first nonempty target observed by a coding tool.
Shell writes are sampled after the command returns; neither measurement
confirms that the file later passed audit. No raw commands or output are
recorded.

Count SDK response usage once per call, never also the aggregated agent
response. Observed tokens are not billing; coverage and costs remain unknown.
Compare gate outcomes and provenance before comparing time or usage.
The notebook lists matching historical verdicts without picking only passing
attempts. For developer experience, compare the code and tests needed to
build MAF's coding tools against Copilot's native features, then compare the
workflow's explicit transitions and recoverability against its extra code,
snapshot coordination and debugging overhead.

## Qualify Notebook 22A before another benchmark

1. Start Docker, select the repository `.venv` kernel, restart it, and run
   setup and offline qualification in [Notebook 22A](../notebooks/22a_maf_native_coding_agent.ipynb).
2. Keep `RUN_LIVE=False` and `EXPORT_CLOUD_TRACES=False`. Set `LIVE_PROBE='D1'`
   in the diagnostic configuration cell. Run D1 only. Each selected probe
   invokes the existing paid deployment; an unselected cell does not.
3. Run D2 (list and read), D3 (write), D4 (execute and observe output) and D5
   (one public read-route slice plus development checks) in order. Advance
   only after `probe_passed` and a successful audit. You can use matching
   saved evidence instead of repeating probes. Do not proceed to 22B based
   on a mock pass.

Probe limits for D1–D6 are 45, 90, 120, 150, 300 and 300 seconds, from sandbox
setup. Applicable milestones require exploration by 60 seconds, a nonempty
target by 180 seconds and verification by 300 seconds; shorter probes can end
earlier. The diagnostic path has a 24-function bound, stops on three
consecutive failed tools, three identical consecutive operations without
progress, or two consecutive truncated responses, and cancels pending
inference. Bounded in-flight tools drain before the sandbox stops writers and
audits output. Export and cleanup may finish after the inference deadline.

The diagnostic profile omits reasoning effort by default; for D1–D4, set
`max_tokens=None` to omit the limit as Notebook 17 did. D2–D4 isolate dedicated
reads, writes and terminal execution.

The saved D5 pass used no explicit reasoning, an 8,192-token output cap,
no explicit session and no terminal. The notebook observer reported 37.235
seconds including finalization; the generation record reports 37.151 seconds.
Four model calls took 22.18 seconds and reported 7,949 input, 1,657 output and
116 reasoning tokens. The first target was observed at 24.047 seconds.
There was one list, eight reads, one write and a passing development check;
finish reasons were three `tool_calls` and one `stop`. Omitting the effort
option does not mean the provider reports zero reasoning tokens.

Select `D5-A`, `D5-B` or `D5-C` and run the D5 cell to change only reasoning
(`medium`), terminal access, or explicit session creation, respectively.
The read-only comparison includes failed attempts and reports observed usage,
tool counts, first target, finish reasons and checks. A single observation per
variant does not establish causality.

Select `D6` and run the D6 cell to attempt the complete source-derived
migration with the D5 baseline. D6 requires a nonempty target, a passing
development check on the latest observed target contents, a normal model
completion and a successful audit. The check is still a smoke test, not
proof that every source behavior was migrated. Use `D6-T` only as a separate
terminal-enabled comparison. Both runs save diagnostic artifacts without
grading or reusing them as benchmark inputs.

For the next benchmark, set `LIVE_PROBE=None`, `BENCHMARK_PROFILE='d6'`,
and `D6_RUN_ID` to the exact matching audited D6 pass. Then enable
`RUN_LIVE` and run only the benchmark cell. The benchmark starts fresh,
uses the D6 model and tool settings under the same 900-second budget, and
runs the unchanged independent evaluator. With no explicit session, each
repair turn repeats the complete task and the current verification failure
and continues from the existing sandbox files, not from an assumed chat
history. The historical profile remains available for deliberate reuse.

Live output is flushed metadata only. Probe code does not log raw prompts,
tool inputs, tool output, exception messages, or credentials. The journal
reports inference wall time and exceptions observable at SDK boundaries, not
the number or cost of hidden client/provider retries. The pinned SDK's HTTP
mock test distinguishes two real Responses requests around a tool call and
verifies cancellation inside the second request. It does not test provider
reasoning semantics or live quality. Diagnostic evidence and audited outputs
stay in the separate `maf-diagnostics` lane; no evaluator or cloud exporter
runs, and comparisons do not include these outputs.
