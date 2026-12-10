# Migration Agent Harness — Research and Findings

**Research question:** How much agentic autonomy does a migration workload actually need, and when does that autonomy justify its additional complexity and cost?

Status: function-level comparative experiment and reusable benchmarking foundation completed; repository-level evaluation planned. This document records evidence, interpretations, and hypotheses separately and should evolve with subsequent experiments.

## 1. Research approach

Separate the workload, agent architecture, and independent evaluator. Compare architectures on the same tasks under comparable constraints. Pin dataset revisions, task hashes, SDK versions, execution images, and configuration fingerprints. Preserve errors and failed attempts rather than silently replacing them. Measure accepted work rather than trusting agent-reported success.

```mermaid
flowchart TD
    A[Workload adapter] --> B[Workload-specific case executor]
    B --> C[MAF adapter]
    B --> D[Copilot adapter]
    C --> E[Independent evaluator]
    D --> E
    E --> F[Execution evidence]
    F --> G[Quality, performance and economics]
    G --> H[Comparative reports]
```

## 2. Experiment 1 — HumanEval-X function migration

**Evidence:** [Comparative benchmark notebook](../notebooks/15_comparative_migration_benchmark.ipynb) (the completed fixed version was also committed as `15_comparative_migration_benchmark_fixed.ipynb`). Historical run: `comparison-v3-af9d5c82dbc3`. Challenge manifest: [hex-java-python-challenge-v1.json](../benchmarks/golden/hex-java-python-challenge-v1.json).

### Design

- 80 challenge-enriched Java-to-Python tasks selected from the reserve split using source complexity heuristics; references qualified before inference. The original frozen 24 tasks remained untouched.
- Four arms, 320 attempts, with the same configured GPT-5.2 Foundry deployment and common migration instructions. MAF and Copilot use different runtime APIs and native context defaults.
- MAF Base: direct model generation. Copilot Base: native runtime with built-in coding tools disabled.
- MAF Repair: explicit Python-hosted generate/check/repair loop, not the MAF workflow/checkpoint engine. Copilot Repair: native loop with equivalent custom development-checking tool.
- Maximum three development checks; internal model-call budgets are not identical.
- Acceptance requires both held-out and original benchmark suites to pass. Hidden results never enter repair feedback. Concurrency: two tasks per arm.

### Results

| Configuration | Accepted | Acceptance | Median agent latency | p95 agent latency | Estimated model cost / accepted |
|---|---:|---:|---:|---:|---:|
| MAF Base | 74/80 | 92.50% | 1.84 s | 4.00 s | $0.002209 |
| Copilot Base | 74/80 | 92.50% | 8.98 s | 17.48 s | $0.007386 |
| MAF Repair | 79/80 | 98.75% | 3.32 s | 6.11 s | $0.002196 |
| Copilot Repair | 76/80 | 95.00% | 20.62 s | 31.18 s | N/A |

Copilot Repair had three functional failures and one execution error, leaving aggregate cost unavailable. Latency includes generation and development checks, but excludes independent final evaluation and admission queueing. Costs use a standardized $1.75/M input and $14/M output rate scenario without cache discounts, not billed Azure charges.

| Configuration | Input tokens | Output tokens | Observed model calls | Development checks | Total estimated model cost |
|---|---:|---:|---:|---:|---:|
| MAF Base | 24,511 | 8,613 | 80 | 0 | $0.16347625 |
| Copilot Base | 204,297 | 13,502 | 80 | 0 | $0.54654775 |
| MAF Repair | 27,505 | 8,952 | 85 | 85 | $0.17346175 |
| Copilot Repair | N/A | N/A | 161 | 82 | N/A |

MAF counts explicit agent calls; Copilot counts observed usage events. Unobserved internal retries are possible.

### Observations and interpretations

**Native runtime overhead:** Both baselines passed exactly the same 74 tasks and failed the same six. Copilot Base had 4.88x median agent latency, 3.34x cost per accepted migration, and 8.33x input token consumption. This is consistent with richer runtime context and processing overhead, but the precise causes were not isolated.

**Repair economics:** MAF Repair passed five tasks that MAF Base failed, retaining all 74 baseline successes. Incremental estimated model cost was $0.0099855 in total, or $0.0019971 per net additional accepted migration. Cost per accepted migration remained effectively unchanged.

**Bounded autonomy:** Explicit orchestration was more efficient for this particular workload and implementation. This does not establish general framework superiority. Copilot's native repository exploration, editing, and coding capabilities were deliberately disabled, so the benchmark did not test their potential benefit.

**Next hypothesis:** Native coding machinery may justify its overhead when migration requires repository discovery, multi-file editing, dependency resolution, build debugging, and substantial iteration. Hybrid orchestration may offer a better balance of control and engineering effort; this remains untested.

### Limitations

Public benchmark contamination is possible. The challenge-enriched selection is not representative of all migrations. Test partitioning modifies the original benchmark protocol. Related assertions can overlap semantically. Equal configured deployments do not establish identical inference settings. Model-call budgets differ, and this is a single comparative run rather than a repeated statistical study. Model-rate estimates exclude runtime infrastructure, human review, engineering, and maintenance. The Docker evaluator is educational isolation, not a hardened adversarial sandbox.

## 3. Reusable benchmarking foundation

The stable infrastructure from notebook 15 has been extracted into `src/migration_agent_harness/`:

| Component | Responsibility |
|---|---|
| `config.py`, `contracts.py` | Environment configuration and execution interfaces |
| `agents/` | MAF and Copilot adapters, shared prompts and development checks |
| `workloads/` | Pinned HumanEval-X workload and qualification evidence |
| `evaluation/` | Independent restricted Docker evaluator |
| `benchmarking/runner.py` | Concurrency, ordering, execution and resume |
| `benchmarking/persistence.py` | Atomic records and configuration identity |
| `benchmarking/metrics.py`, `economics.py` | Acceptance, latency, paired comparisons and cost accounting |
| `benchmarking/reporting.py` | HTML, JSON and CSV reporting |
| `cli.py` | Offline historical replay and bounded live regression |

**Design decision:** Standardize the benchmarking infrastructure now; defer generic repository migration abstractions until actual repository experiments reveal requirements. The runner is separated from the workload-specific executor. Reporting still uses notebook-15-compatible result fields and will evolve as repository-level acceptance contracts emerge.

Validation: 12 offline tests and a simulated 320-record replay passed during packaging. The project author subsequently confirmed local tests, historical replay, and live regression commands worked. Historical notebook results remain separate from the regression runs. See [FOUNDATION_SETUP.md](../FOUNDATION_SETUP.md) for operational instructions.

## 4. AI economics

```text
Cost per accepted migration = Total estimated model cost / Accepted migrations

Incremental cost per additional accepted migration =
    Incremental estimated model cost / Net additional accepted migrations
```

Include failed attempts when their consumption is known. Unknown usage is not zero; incomplete accounting suppresses aggregate cost metrics. Report incremental cost per additional acceptance only for a positive net gain and complete comparable costs.

Future repository experiments should add infrastructure cost, engineering hours, human intervention, maintenance, and outcome value. A higher model cost can be economically justified if it reduces engineering effort or increases accepted work sufficiently.

## 5. Next experiment — repository-level migration

Start with MigrationBench, using the previously explored `uri-differ` repository for infrastructure validation, then qualify medium and challenging tasks that require meaningful repair loops. Expand to ScarfBench where appropriate after the initial experiment stabilizes.

Compare three architectures:

| Architecture | Outer orchestration | Coding execution |
|---|---|---|
| MAF-only | Explicit MAF workflow | Custom repository tools and agent |
| Copilot-native | Native runtime | Built-in coding capabilities |
| Hybrid | MAF workflow, budgets and acceptance gates | Scoped Copilot coding worker |

```mermaid
flowchart TD
    A[Migration objective] --> B[MAF: Plan and scope task]
    B --> C[Copilot coding worker]
    C --> D[Independent build and test]
    D --> E{Acceptance criteria met?}
    E -->|Yes| F[Accept and checkpoint]
    E -->|No, budget available| B
    E -->|No, budget exhausted| G[Stop or escalate]
```

**Hypothesis, not a result:** MAF may provide useful outer-loop control while Copilot reduces the need to engineer repository tools. Nested loops could also duplicate planning, context, and retries. Use the same Copilot worker in standalone and hybrid configurations where practical to isolate the effect of outer orchestration.

Measure functional acceptance, build/test outcomes, latency, token and infrastructure cost, tool activity, engineering effort, human intervention, and recovery behavior. Use identical pinned starting repositories, comparable budgets, isolated workspaces, controlled command permissions, and an independent acceptance process. Begin with a small development sample, then freeze a separate comparison set and repeat runs before drawing broader conclusions.

## 6. Research roadmap

| Stage | Status |
|---|---|
| Agent fundamentals, tools, repair, workflow orchestration | Completed notebook experiments |
| Checkpointing, security, observability and failure recovery | Explored in notebooks; not fully integrated into production package |
| Golden datasets, quality and performance evaluation | Validated in function-level experiments |
| HumanEval-X comparative benchmark | Completed (320 attempts, including one error) |
| Reusable benchmarking foundation | Validated locally by project author |
| Native Copilot repository migration | Next |
| Comparable MAF repository migration | Planned |
| Hybrid MAF + Copilot architecture | Planned |
| Repository-level comparative benchmark and ScarfBench expansion | Planned |
| Durable production execution, scheduled evaluation, CI/CD, release gates and Foundry hosted deployment | Planned |

## 7. References

- [Microsoft Agent Framework](https://github.com/microsoft/agent-framework)
- [Microsoft Foundry](https://learn.microsoft.com/en-us/azure/ai-foundry/)
- [Microsoft Copilot SDK](https://github.com/microsoft/copilot-sdk)
- [HumanEval-X](https://huggingface.co/datasets/zai-org/humaneval-x)
- [MigrationBench](https://github.com/amazon-science/MigrationBench)
- [OpenTelemetry](https://opentelemetry.io/)
- [Foundation setup and validation](../FOUNDATION_SETUP.md)

Build incrementally. Evaluate independently. Measure accepted work. Let evidence drive architecture.
