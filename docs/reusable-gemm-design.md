# Shared GEMM implementation

Implemented 2026-10-11 (Europe/London). The package CLI and GB10 experiment
consume one configurable GEMM engine in `flops_ceiling::gemm`. The experiment
has a normal Cargo path dependency; it no longer includes private bindings or
owns a second GEMM engine. Backward compatibility was explicitly not required.
The old `BenchmarkConfig` and root-level GEMM entry points have been removed.
Execution and workflow mechanisms are package APIs; research policy remains local.

## Ownership

| Package | Experiment |
| --- | --- |
| Typed arithmetic, scaling and output configuration; backend contract checks | Arithmetic cohorts and which outputs to compare |
| Deterministic encoding, padded scales, decoded-input references, validation | Seeds, scale patterns, sample counts and numerical acceptance limits |
| GPU resources, heuristic/split-K search, graph/stream timing and checked replay | Shapes, ordering, warmups, repetitions, confirmation and tie rules |
| Versioned execution records, process logs/exit records and owned telemetry processes | Study ID, job envelopes, queues, artifact paths, journals and interpretation |
| Numerical output inspection and owned instruction-probe execution | Diagnostic hypotheses, CPU reduction controls and PTX generation |
| Cohort checks, statistics, encoded footprints, Nsight capture/export and replay evidence coverage | GB10 constants, assumed rates, tool/container paths, capture settings and acceptance rules |
| Unit conversion, capacity and wave math | Hardware model, hypotheses and interpretation |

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

## Shared workflow

- `workflow::{CommandSpec, Logs, run}` execute tools directly, capture stdout and
  stderr, and record command/environment overrides, timestamps, exit status and
  spawn errors. Nonzero exits are recorded outcomes; callers choose whether to
  stop or retain an unsupported capability probe. `Monitor` owns a background
  sampler, kills/reaps it on drop and records whether the owner stopped it.
  `stop` also reports shutdown/record-write errors to the caller. Callers supply
  fresh artifact paths; these APIs do not allocate run IDs or journal entries.
- `analysis::cohort::{collect, TimingContract}` checks the planned job multiset,
  successful exits, matching mode/shape, numerical validity, finite timings,
  `2*M*N*K` rate consistency and requested round coverage. A caller callback
  supplies the expected timing mode and counts per record. The experiment
  derives its contract from its execution policy adapter. For unversioned
  archival records without configuration, it supplies the graph timing mode
  from the frozen protocol. Group statistics use audited samples.
- `profiling::Capture` builds direct or container-launched Nsight commands from
  explicit replay/cache/clock settings, metrics, sections and optional launch
  counts. `details`/`export` preserve tool exit evidence alongside CSV and SASS.
  The experiment owns its pinned image, mounts, host tool paths and counter list.
- `profiling::{distinct_selections, verify_replay, verify_coverage}` deduplicate
  mode/shape/opaque-algorithm identities and match measured selections to valid
  saved replays. Counter, required launch counts and SASS requirements are explicit
  caller policy. Evidence matching is scoped to a caller's comparison environment;
  permission to execute saved algorithms still uses `gemm::SavedAlgorithm` checks.
- `gemm::Mode::footprint` and datatype/scale `storage_bytes` share allocation math
  with the encoders and output buffer. They account for packed FP4, FP64 and
  padded block scales, check overflow, and reject unimplemented storage layouts.
  No/scalar scaling reserves four bytes per operand as the engine does. Workspace
  and host reference buffers are excluded; this is not measured memory traffic.
- `analysis::summary`, `csv_columns` and `metric_si` handle statistics, telemetry
  availability and profiler units. Missing/nonfinite telemetry is unavailable,
  never zero; malformed CSV rows are counted separately.

The experiment retains shape/mode cohorts, phase ordering, numerical thresholds,
three-round/five-trial repetitions, the 2% leading-group rule, historical stopped-run
interpretation, generated PTX probes and report composition. Its `engine.rs` is
an execution-policy adapter, not a second GEMM engine. The package neither
chooses a best shape nor embeds GB10 assumptions in these shared mechanisms.

## Evidence and scope

The source and raw measurements of earlier experiments remain frozen. They
have not been relabeled as measurements of this implementation. New saved
replay records are required; no historical-record conversion layer was added.
The experiment's existing analysis of historical JSON remains useful.

The extraction adds no new sparse GEMM or FP6 execution backend. See
[SPEC.md](SPEC.md) for supported mechanisms, [benchmarking.md](benchmarking.md)
for use, and [final-report.md](final-report.md) for migration verification.
