# GEMM benchmarking

The CLI and experiment drivers use `flops_ceiling::gemm`, a single configurable
execution engine. See [the architecture](reusable-gemm-design.md) for ownership
and [the results report](final-report.md) for measurements.

## Build and run

CUDA 13 libraries and a supported NVIDIA GPU are required. Build before timing:

```sh
cargo build --release --locked
cargo run --release --locked -- --precision bf16 \
  --shapes 1024x1536x1024 --output artifacts/bf16-001
```

An output directory must be new. The CLI writes `manifest.json`, `results.jsonl`,
`summary.csv`, errors and a Cargo lockfile. The manifest records the command,
revision, toolchain, binary hash and relevant environment. Applications using
the library own their artifact persistence.

`CUDA_HOME` defaults to `/usr/local/cuda`; `CUBLAS_LIB_DIR` can select a different
cuBLAS library directory at build time. A consuming application's dynamic
loader must find the selected CUDA libraries. Set `LD_LIBRARY_PATH` when they
are not registered in its system library search path; Cargo does not propagate
the package binary's RUNPATH to an external executable.

## CLI controls

| Option | Meaning/default |
| --- | --- |
| `--backend` | `cublaslt` (default) or optional `cutile` |
| `--precision` | `fp32`, `tf32`, `bf16`, `fp8`, `nvfp4` (default) |
| `--shapes` | Comma-separated MxNxK; defaults 64x4096x4096,512x4096x4096,4096x4096x4096 |
| `--device` | CUDA ordinal, default 0 |
| `--timing` | `graph` (default) or `stream` |
| `--selection` | `tune` (default) or first validated `heuristic` |
| `--workspace-mib`, `--candidates` | Workspace cap 64 MiB, up to 32 initial heuristics |
| `--warmup`, `--iterations`, `--trials` | 10 warmups, 100 GEMMs/trial, 5 trials |
| `--tune-warmup`, `--tune-iterations`, `--tune-trials` | 5 warmups, 20 GEMMs/trial, 3 trials per candidate |
| `--validation-samples`, `--seed` | 256 coordinates, A seed 42; B uses seed+95 |
| `--profile-range` | Mark diagnostic GEMMs for external Nsight capture |

M/N must be positive multiples of 16, K a positive multiple of 32, with checked
BLAS dimension and allocation sizes. The CLI uses split-K candidates 2/4/8 in
addition to backend heuristics. The library makes this list configurable.

CLI presets use FP32 output for full FP32/TF32 and BF16 output for BF16, E4M3
FP8 and NVFP4. All five accumulate in FP32. `gemm::Mode` also supports independent
A/B encodings, output, accumulation and scaling for the wider experiment cohort.
These broader modes are configured through Rust, not additional CLI presets.

## Arithmetic and validation

Full FP32 requests cuBLASLt pedantic FP32 and rejects Tensor Core fallback flags.
TF32 retains FP32 storage/output but requests TF32 multiplication, with required
TF32 and FP32-accumulator flags. cuTile does not implement the TF32 mode.
Algorithm flags are not proof of observed native execution; use profiler evidence
for that claim. Unknown/zero flags on scaled kernels require separate attribution.

Inputs start from deterministic signed FP32 values, then use nearest-even
encoding. NVFP4 is packed E2M1 with padded E4M3 block scales; MXFP8 uses padded
E8M0 block scales. Input policy supplies A/B seeds, ordinary/edge input choice,
and four scale encodings for each block-scale family. CLI NVFP4 scales decode to
0.25, 0.5, 1 and 2. Scalar FP8 scale is one. Integer inputs are bounded to [-7,7].
FP64 inputs widen the generated FP32 values, rather than sampling full FP64 range.

CPU references accumulate decoded operands in FP64. Sampling includes layout
boundaries and deterministic hashed coordinates; counts at least M*N use all
coordinates. Validation checks every output for finiteness and the chosen
coordinates for error. The caller supplies relative-RMSE and RMS-scaled limits;
INT32 outputs instead require exact reference agreement. CLI relative/RMS limits
are 1e-5/5e-6 for full FP32, 0.001/0.002 for TF32 and 0.01/0.005 for BF16 output.
The experiment supplies its own per-mode policy.

Each candidate is poisoned, launched and numerically checked before tuning.
Tuning selects the smallest median CUDA-event time across valid candidates,
retains rejections, and checks final outputs again after measurement. Split-K
mutations must pass the backend workspace/configuration check. A validation-only
call returns correctness evidence and no throughput estimate.

## Timing and replay

Useful work is `2*M*N*K`: multiply-add counts as two operations. Rates are dense
TFLOPS, or TOPS for integer arithmetic, divided by CUDA-event GEMM time. No
sparsity multiplier or padded tile work is added. Setup, compilation, encoding,
transfers, reference generation, tuning and validation are excluded.

Both paths issue a separate final warmup. Graph timing captures the configured
GEMMs, performs an untimed replay, then measures each replay. Stream timing
submits the configured launches between CUDA events; submission gaps can affect
that interval. Tuning uses graphs. Host submission latency is not a separate
reported metric. Records include the supplied counts, warmup/measurement/trial
boundaries and per-trial telemetry, with unavailable telemetry explicitly marked.

Buffers are reused and there is no explicit L2 flush. This measures a warm,
repeated-operand workload, not cold-cache or quantization-inclusive performance.
Run cases sequentially to avoid measuring contention. Report repeated results
and variability before claiming performance winners.

`SavedAlgorithm` stores the opaque descriptor with mode, shape, backend and
runtime/device/library identity. Set `Config.replay` to replay it without tuning.
A different shape requires `allow_shape_transfer=true`; cuBLASLt then rechecks
legality and workspace. It never silently substitutes a new descriptor. Native
library versions and versioned basenames must match; container mount paths may
differ. Historical records require their frozen executables; no conversion layer
for the previous GEMM API is provided.

## Optional cuTile backend

The Rust-authored kernels support BF16/E4M3/NVFP4 with BF16 output and full FP32
with FP32 output. Resources, generation, validation and timing use the shared
engine. NVFP4 scale bytes are repacked for cuTile's row-major scale views.

```sh
BINDGEN_EXTRA_CLANG_ARGS='-isystem /usr/lib/gcc/aarch64-linux-gnu/13/include' \
  cargo build --release --locked --features cutile
CUTILE_TILEIRAS_PATH=/path/to/nvidia/cu13/bin/tileiras \
  target/release/flops-ceiling --backend cutile --precision bf16 \
  --shapes 256x256x256 --output artifacts/cutile-bf16-001
```

The include override addresses this host's bindgen `stddef.h` lookup failure;
use the installed compiler's corresponding include path elsewhere. cuTile
requires the matching `tileiras`/`ptxas` tools. JIT compilation happens on the
initial untimed candidate launch. Populate Cargo's optional dependencies before
using `--offline`. The dependency is pinned in `Cargo.toml`.

cuTile tile tuples are `[tile_N,tile_M,tile_K]`, because the kernel writes the
column-major result using row-major views. Selected tiles are recorded in
`selected.config.tile` and the first three saved descriptor words. FP32 uses
smaller candidate tiles than the Tensor Core kernels. Unsupported arithmetic or
an unavailable feature returns an error.

## Library API

```toml
[dependencies]
flops-ceiling = { path = "/path/to/flops-ceiling" }
```

Use `gemm::Config` with explicit `Mode`, `InputPolicy`, `ValidationPolicy`,
`TimingPolicy`, `TuningPolicy` and `Execution`, then call `gemm::execute(&config)`.
The complete runnable example is [examples/benchmark.rs](../examples/benchmark.rs).
`cargo doc --no-deps` exposes the typed configuration and diagnostic APIs.

The result is a version-2 JSON record containing configuration, device identity,
inputs' footprints, candidate decisions, selected descriptor, validation and,
for measurements, trial times/rates. Set `Execution::Validate` for correctness
only. Set `profile=true` to mark capture ranges; external Nsight timings are
separate diagnostics. See [profiling.md](profiling.md).

Each call owns its CUDA resources and restores the caller's current device.
`gemm::probe` performs descriptor inventory only. `gemm::diagnostic::Session`
provides owned numerical output inspection. `probe::run_u32` executes a
caller-authored single-warp cubin through an explicitly unsafe, bounded-output
contract; the experiment keeps instruction generation and expected values.
`analysis` and `theory` offer statistics, profiler parsing and conditional
capacity/wave calculations without GB10 assumptions.
