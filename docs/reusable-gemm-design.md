# Reusable GEMM implementation and experiment integration

Status: **proposed architecture and migration**, 2026-10-11 (Europe/London).
No extraction or new public API is implemented by this document. The current
implemented package contract remains [SPEC.md](SPEC.md).

The agreed direction is to make reusable benchmarking capabilities part of
`flops-ceiling`, and have experiments consume that package through Cargo and
its public Rust API. The GB10 study retains its own intent, protocol and results.
The module names, interfaces and migration sequence below are proposals.

## Target boundary

Use the existing `flops-ceiling` crate initially. Its existing CLI and the
experiment harness should call **one configurable GEMM implementation**.
Moving a second independent engine into the package would leave the underlying
duplication unresolved. Additional crates can be considered when a concrete
consumer or dependency boundary justifies them.

```mermaid
flowchart TD
    CLI[Package CLI] --> API[flops-ceiling public Rust API]
    EXP[Experiment: protocol, jobs, hypotheses, analysis rules] --> API
    API --> CORE[Shared GEMM execution, inputs, validation and measurement]
    CORE --> BACKEND[Private cuBLASLt and optional cuTile backends]
```

| Package owns | Experiment owns |
| --- | --- |
| Typed input/accumulator/output/scaling configuration and backend validation | Which supported modes enter a comparison |
| Encoding, scale layout, CPU references and numerical-check mechanisms | Input distributions, seeds, scale values, sample selection and acceptance limits |
| Device/resource ownership, GEMM execution, algorithm search and replay | Candidate shapes, search bounds, ordering and confirmation rules |
| Configurable warmup, tuning, timing and capture ranges | The actual repetition counts, cache protocol and stopping rules |
| Structured execution records, telemetry collection, profiler parsing and statistics | Artifact locations, journal IDs, cohort audits, interpretation and reporting |
| Work/byte/intensity/roofline/wave calculations with explicit inputs | GB10 resource/rate assumptions, their provenance and predicted shapes |

The package must not import experiment files, embed `GB10-GEMM-SHAPES-001`,
assume 48 SMs, select three rounds/five trials, or contain this host's artifact
paths and pinned profiler-container choice. CUDA handles and raw ABI bindings
remain private. The harness must stop including `src/ffi.rs` by relative path.

## Proposed public contracts

Keep the existing `BenchmarkConfig`, `Precision` shortcuts and
`benchmark`/`benchmark_with_profiler_range` entry points compatible. Add an
advanced API for the independently configurable fields the study needs, then
adapt the existing API to that same implementation. Existing output defaults,
input distributions and timing behavior remain explicit compatibility presets.

| Proposed contract | Required information and behavior |
| --- | --- |
| `GemmMode` | Independent A/B encodings and scale layouts, multiplication policy, accumulator and output type; full FP32 and TF32 remain distinct |
| `GemmConfig` | Shape, device/backend, mode, input, validation, timing and tuning policies; checked dimensions/allocation sizes and supported combinations |
| `InputPolicy` | Separate source generation from encoding; explicit A/B seeds and scale policy; preserve both existing input families through named/configured policies |
| `ValidationPolicy` | Decoded-input or original-input reference, exact bounded integer checks, exhaustive or explicitly selected samples, finiteness and supplied error limits |
| `TimingPolicy` | Graph/stream timing, warmups, untimed graph replay, GEMMs per trial and trial count; profiling is a separate execution mode |
| `TuningPolicy` | Workspace cap, requested heuristics, legal split-K candidates, selection rule and tuning repetitions; retain every rejection |
| `SavedAlgorithm` | Opaque backend descriptor plus mode/layout/shape and device/library compatibility metadata; replay validates compatibility and never silently retunes |
| `GemmRecord` | Versioned typed results: complete configuration, inputs/footprints, candidate outcomes, selected descriptor, timing boundaries, validation and explicit TFLOPS/TOPS units |

Proposed operations are `probe_gemm`, `validate_gemm`, `benchmark_gemm` and
`replay_gemm`. These names describe the intended separation; they are not
currently callable functions. Validation-only work must not return a fabricated
performance result. Shape-transfer replay must be an explicit request, retain
the descriptor, and perform a fresh backend compatibility/workspace check.

The first extraction covers the implemented paths needed by the 20-row paired
output comparison and the existing package API. It does not claim new native
FP6, sparse GEMM or other unresolved hardware support. Wider inventory probes
must distinguish unsupported contracts, no exposed candidates, missing encoders
and unverified native execution. Backend validation owns datatype constraints,
including the guard currently called from `engine` into `outputs`.

Preserve the distinction between a requested Tensor Core policy, algorithm
descriptor flags and **observed native execution**. A package result must not
claim profiler confirmation solely because configuration validation passed.
Counter evidence attaches to the exact saved configuration and records its
capture scope. Generic and FP64-specific Tensor Core counters remain distinct.

## Source migration

| Current source | Proposed treatment |
| --- | --- |
| Package `cuda.rs` and harness `main.rs`/`engine.rs` | Consolidate resource ownership, descriptors, tuning, timing and replay into shared package internals; retain device restoration and error cleanup guarantees |
| Package `input.rs` and harness `inputs.rs` | Share encoding/reference mechanisms; retain explicit legacy and experiment source/sampling policies |
| Harness `outputs::output_contract` | Move validity rules to backend configuration validation; keep output-pair selection in the experiment |
| Harness `run.rs` | Extract useful process/telemetry/capture primitives; retain job queues, hardcoded study paths and phase policies in the harness |
| Harness `analysis.rs` | Extract statistics, record validation and profiler decoding; retain exact 3×5 cohort checks, leading-group selection and study-specific joins |
| Harness `theory.rs`/`roofline.rs` | Extract pure calculations and unit conversion; keep model JSON, provenance, GB10 defaults and diagnostic plans in the experiment |
| Harness `tensor.rs`/`outputs.rs` | Keep planners and evidence requirements; call package APIs instead of owning execution machinery |
| Harness `native.rs`/`engine/diagnostic.rs` | Keep probe generation and diagnostic hypotheses local; route shared allocation/launch/validation through package facilities without publishing private raw handles |

The diagnostics need a separate treatment during migration: the current
numerical diagnostic uses private `Plan` internals, and instruction probes own
CUDA Driver calls. Ordinary GEMM migration alone does not remove those
dependencies. Propose a narrowly scoped package diagnostic interface for saved
GEMM output inspection and owned probe execution only where existing consumers
require it. Keep PTX generation, instruction-case lists and interpretation local;
do not promote the entire research diagnostic into the normal benchmark API.

## Compatibility that must be preserved

The implementations are not interchangeable today. The package uses its own
input-generation and B-seed conventions; the experiment uses common signed
FP32 sources with seeds 42/137 and different scale patterns. Their reference
sampling, tolerances, warmups and launch counts also differ. Sharing code must
preserve these choices through configuration, not silently choose one set of
defaults for both callers.

The experiment's three rounds, five trials, 100 warmups, size-dependent
1000/100 GEMMs, split-K list and per-mode tolerances remain in its protocol
adapter. The library records the supplied values and checks their validity.
Existing stream timing and optional cuTile behavior must continue to work;
new cuBLASLt-only combinations must return explicit unsupported-backend errors.

Preserve frozen binaries and raw artifacts. Use a versioned package record plus
an experiment envelope for experiment ID, round, job and artifact paths. Keep a
reader/adapter for historical records; do not relabel old measurements as runs
of the extracted implementation. Serialized algorithm descriptors are not
portable across arbitrary library/device changes. A migration validation run
is separate evidence, not permission to replace existing rankings.

## Proposed implementation sequence

1. **Define configuration and records.** Add typed arithmetic/scaling/output
   and configurable input, validation, timing and tuning policies. Move backend
   contract checks out of the experiment. Define compatibility conversion for
   current package configurations and historical experiment records.
2. **Consolidate GEMM execution.** Reuse one resource, descriptor, encoding,
   validation, tuning and measurement implementation for both APIs. Add checked
   saved-algorithm replay. Remove duplicate core implementations as their callers
   migrate; temporary adapters have explicit removal tasks.
3. **Migrate the experiment consumer.** Add
   `flops-ceiling = { path = "../../.." }` to the harness Cargo dependencies.
   Convert frozen jobs to public configurations and wrap returned records.
   Migrate inventory and diagnostics, remove relative private-source imports and
   redundant GEMM linker setup, and keep source/artifact provenance intact.
4. **Extract shared analysis utilities.** Move selected telemetry, profiler
   parsing, statistics and theory functions with caller-supplied assumptions.
   Keep the frozen GB10 protocol and interpretation in the study. Avoid a general
   experiment scheduler or plugin framework without a demonstrated need.

Each step is a separately reviewable change. The migration is complete when
the package CLI and experiment execute GEMM through the same core, the harness
uses a normal Cargo dependency without reaching into package-private source,
and shared code has no dependency on this experiment's identity or files.

Verification is proposed, **not executed by this design pass**: build both
consumers and preserve existing checks; compare input bytes, scale layouts,
reference samples, acceptance decisions and replay metadata against the frozen
implementation. Predeclare a small correctness/replay comparison for all 20
implemented rows, including integer exactness and both output formats. Check
legacy API/CLI behavior and optional backend compatibility. No new unit tests
are prescribed beyond repository policy, and no large FP32/TF32/FP64 sweep is
needed. Any later performance comparison needs its own declared repetitions
and matched timing; successful compilation alone does not prove equivalence.
