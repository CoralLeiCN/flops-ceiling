# GB10 GEMM shapes experiment

`GB10-GEMM-SHAPES-001` · Reviewed 2026-10-17 (Europe/London).

This study asks how GB10's SM/core organization relates to GEMM performance,
which shapes a hardware model predicts, and whether measurements support those
predictions. Inventory, shape comparisons, output-format comparisons, numerical
controls and profiling are parts of one experiment.

The bounded Tensor Core and paired BF16/FP32-output comparisons are complete.
The earlier broad sweep remains stopped; missing complete-GEMM modes and causal
explanations remain explicit gaps. No further large full-FP32, TF32 or FP64 sweep
is planned. See [execution status](plan.md#execution-status-and-bounds) for queue
status and the [results report](../../docs/final-report.md) for findings.

Start with the [specification](spec.md#required-answers-and-evidence) to understand
what each comparison should teach us. Use the [experiment manual](protocol.md)
to run a declared comparison, and the [plan](plan.md#execution-status-and-bounds)
to check its bounds and status. The manual includes preparation, exact commands,
expected artifacts, review points and failure handling.

| Document | Owns |
| --- | --- |
| [intent.md](intent.md) | User's purpose, questions and scope |
| [spec.md](spec.md) | Learning questions, comparisons, models, required evidence and completion criteria |
| [plan.md](plan.md) | Comparisons, hypotheses, shape lists, ordering and status |
| [protocol.md](protocol.md) | Experiment manual: execution walkthrough and shared measurement rules |
| [harness/README.md](harness/README.md) | Rust driver command reference |
| [AGENTS.md](AGENTS.md) | Maintenance, provenance and journal instructions |

[capabilities.json](capabilities.json) tracks observed and unresolved modes.
[theory-model.json](theory-model.json) supplies explicit rate, clock and tile
assumptions. The original [eligible modes](eligible-modes.json),
[predictions](predictions.json) and cancelled [FP64 proposal](fp64-predictions.json)
remain frozen evidence, not current run queues.

The versioned workspace holds study policy, documents and Rust drivers. Reusable
execution and analysis come from the package's public Cargo APIs; their
[implementation boundary](../../docs/reusable-gemm-design.md) and
[package scope](../../docs/SPEC.md) remain separate from this study's questions.

Raw measurements, generated analysis, profiler captures and append-only journals
live outside Git at
`/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes/`.
Each attempt has a unique UTC-stamped `runs/` directory; journals use
`journals/dgx-spark/<precision>/` with indexed RUN IDs. Keep observed results in
the single report, organized by the question tested. Cohorts with different
arithmetic, timing or cache conditions retain their identity even when their
shared methods are described together.
