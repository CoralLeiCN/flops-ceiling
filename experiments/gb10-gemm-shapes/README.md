# GB10 GEMM shapes experiment

Experiment ID: `GB10-GEMM-SHAPES-001`.
Last reviewed with the user: 2026-10-10 (Europe/London).
Status: revised on 2026-10-10 to use arithmetic intensity and compute/bandwidth
balance and a Tensor Core-only comparison setup. Full-FP32 CUDA-core controls
remain separate historical diagnostics. The expanded sweep stopped at the
user's direction after 712 cases;
no further large full-FP32, TF32 or FP64 cases will run. Small theory-guided
controls and profiling completed (42 cases / 210 trials, 14 captures).
The subsequent Tensor Core-only setup completed 108 cases / 540 trials across
12 modes; all 102 selected configuration variants passed native-path profiling.
This is a local three-shape comparison, not complete all-mode coverage.
Split-K variants pass the unchanged numerical
tolerance, and FP64 native DMMA attribution is resolved. No all-mode winner
is established by the incomplete sweep. The 61 native register forms and the
small rounding diagnostic were also checked; six forms lower to INT8 rather
than directly executing the requested width. See the maintained results report.

This is one experiment using the `flops-ceiling` package to investigate how
GB10's hardware organization relates to GEMM shape and performance, propose
best-performing shapes from that hardware model, and test those predictions. It is
separate from the package's general purpose and implementation specification.

- [intent.md](intent.md): why we are doing this and the questions to answer.
- [spec.md](spec.md): scope, required evidence and completion criteria.
- [plan.md](plan.md): the execution phases and measurement protocol.
- [protocol.md](protocol.md): implemented input and validation rules.
- [capabilities.json](capabilities.json): observed coverage and unresolved modes.
- [theory-model.json](theory-model.json): explicit hardware, clock, rate and tile
  assumptions for per-test theoretical calculations and measured comparisons.
- [eligible-modes.json](eligible-modes.json) and [predictions.json](predictions.json):
  frozen first-cohort modes and hardware-based shape predictions.
- [fp64-predictions.json](fp64-predictions.json): the cancelled FP64 companion's
  original prediction, preserved without claiming its measurements ran.
- [harness/](harness/README.md): Rust driver and analysis commands.
- [AGENTS.md](AGENTS.md): instructions for agents working on this experiment.

Inventory, implementation preparation, shape measurements, confirmation,
profiling and synthesis are phases of this same experiment. A phase, datatype,
trial or retry is not a new experiment. All artifacts and run records should
carry the experiment ID and identify their phase and arithmetic mode.

## Workspace and package boundary

The maintained workspace is `experiments/gb10-gemm-shapes/` in this Git
repository. Version the intent, specification, plan, agent instructions and
any experiment-specific Rust/Cargo drivers or analysis source here.

The [package specification](../../docs/SPEC.md)
and API guides describe implemented reusable behavior. This experiment's
requirements do not automatically become the package's scope or roadmap.
Record the actual revision and source used for execution.

Raw measurements, generated analysis, profiler captures and append-only journals
stay outside Git at
`/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes/`
on the measurement host. Keep each raw attempt in a unique UTC-timestamped
`runs/` directory there, with journal records under
`journals/dgx-spark/<precision>/`, README indexes and RUN IDs. The external
evidence directory contains the new inventory and validation attempts.
Local build and output directories are ignored.
The Git-tracked files here are the maintained experiment documents.

Verified findings will be summarized in the package's existing
[single results report](../../docs/final-report.md)
under this experiment ID, with links to this workspace's evidence. Existing
measurements remain historical references; they are not runs of this experiment.
