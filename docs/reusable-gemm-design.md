# Shared GEMM implementation

Implemented 2026-10-11 (Europe/London). The package CLI and GB10 experiment
consume one configurable GEMM engine in `flops_ceiling::gemm`. The experiment
has a normal Cargo path dependency; it no longer includes private bindings or
owns a second GEMM engine. Backward compatibility was explicitly not required.
The old `BenchmarkConfig` and root-level GEMM entry points have been removed.
This completes the shared execution engine, not the entire workflow separation.

## Ownership

| Package | Experiment |
| --- | --- |
| Typed arithmetic, scaling and output configuration; backend contract checks | Arithmetic cohorts and which outputs to compare |
| Deterministic encoding, padded scales, decoded-input references, validation | Seeds, scale patterns, sample counts and numerical acceptance limits |
| GPU resources, heuristic/split-K search, graph/stream timing and checked replay | Shapes, ordering, warmups, repetitions, confirmation and tie rules |
| Versioned execution records and telemetry | Study ID, job envelopes, artifact paths, journals and interpretation |
| Numerical output inspection and owned instruction-probe execution | Diagnostic hypotheses, CPU reduction controls and PTX generation |
| Statistics, Nsight CSV decoding, unit conversion, capacity and wave math | GB10 constants, assumed rates, profiler commands/container and evidence joins |

The package contains no study ID, 48-SM assumption, shape sweep or external
artifact path. `gemm::Config` records each caller's supplied policy. CUDA
handles and ABI structures remain private. The optional cuTile kernels use the
same inputs, resources, validation, selection and measurement path as cuBLASLt.

## Public surface

- `gemm::{Mode, DataType, Compute, ScaleMode}` describe A/B, accumulator and
  output independently. `Mode::preset(Precision)` supplies CLI arithmetic
  shortcuts; it does not supply experiment timing or numerical policy.
- `gemm::Config` combines input, validation, timing and tuning policies with
  shape, device, backend, execution kind and optional saved replay.
- `gemm::execute` returns a version-2 JSON record. `Execution::Validate`
  returns correctness evidence without rates; `Execution::Measure` reports
  CUDA-event rates and complete supplied configuration. JSON records are
  intentionally extensible; the configuration and replay descriptor are typed.
- `gemm::probe` inventories descriptor/heuristic exposure without executing
  GEMM. A returned heuristic is not proof of valid or native execution.
- `gemm::SavedAlgorithm` binds an opaque descriptor to arithmetic, backend,
  shape and device/library identity. Replay never retunes. Shape transfer is
  opt-in and triggers a fresh backend/workspace check. Versioned library
  basenames permit the study's container bind mount without ignoring versions.
- `gemm::inputs` supplies encoders and references. `gemm::diagnostic::Session`
  accepts checked operand lengths and returns sampled outputs even when their
  numerical validation fails. These are diagnostic results, not benchmarks.
- `probe::run_u32` owns allocation/module/launch/download for a single-warp
  caller-authored cubin. It is explicitly unsafe: the caller must meet the
  documented parameter ABI and output bounds. No raw CUDA handles are exposed.
- `analysis` and `theory` provide study-independent calculations and parsing.

Native Tensor Core attribution still requires separate profiler evidence.
Configuration and numerical implementation flags alone do not establish it.

## Remaining mixed infrastructure

A source audit on 2026-10-11 found 3,694 Rust lines still in the experiment
harness. They are not all experiment-specific. The ownership table above is
the intended boundary; these mechanisms still need further separation:

| Current source | Reusable mechanism still local | Study choices to retain |
| --- | --- | --- |
| [run.rs](../experiments/gb10-gemm-shapes/harness/src/run.rs) | Child-process logs/exit records, telemetry process lifetime, duplicated profiler command construction | Queues, phase ordering, artifact locations, image/tool paths and capture settings |
| [analysis.rs](../experiments/gb10-gemm-shapes/harness/src/analysis.rs) | Record loading/grouping, operation/time consistency checks, Nsight export invocation | Required rounds/trials, confirmation membership and interpretation |
| [tensor.rs](../experiments/gb10-gemm-shapes/harness/src/tensor.rs) | Descriptor deduplication and matching measurements to replay evidence | Which rows require native evidence, counters and capture counts |
| [outputs.rs](../experiments/gb10-gemm-shapes/harness/src/outputs.rs), [roofline.rs](../experiments/gb10-gemm-shapes/harness/src/roofline.rs), [theory.rs](../experiments/gb10-gemm-shapes/harness/src/theory.rs) | Repeated byte/scale-footprint formulas and statistics, despite existing package statistics | Output pairing, shapes, hardware assumptions and prediction rules |
| [native.rs](../experiments/gb10-gemm-shapes/harness/src/native.rs) | Compiler invocation and capture of tool output/status | Instruction cases, generated probes, expected values and rounding hypotheses |

Further extraction is proposed, not implemented by this audit. Generic checks
can accept the experiment's explicit protocol rather than embedding three rounds,
five trials or its 2% leading-group rule. The remaining `engine.rs` is a
100-line policy adapter calling the package, not another execution engine.
The hardcoded study plans and historical diagnostic interpretation legitimately
remain local. Moving entire modules would also move those research decisions.

## Evidence and scope

The source and raw measurements of earlier experiments remain frozen. They
have not been relabeled as measurements of this implementation. New saved
replay records are required; no historical-record conversion layer was added.
The experiment's existing analysis of historical JSON remains useful.

The extraction adds no new sparse GEMM or FP6 execution backend. See
[SPEC.md](SPEC.md) for supported mechanisms, [benchmarking.md](benchmarking.md)
for use, and [final-report.md](final-report.md) for migration verification.
