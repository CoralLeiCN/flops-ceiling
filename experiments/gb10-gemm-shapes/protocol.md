# Execution protocol

`GB10-GEMM-SHAPES-001` · Reviewed 2026-10-11 (Europe/London).

These are the shared rules for the implemented study comparisons. The
[plan](plan.md) defines each queue, ordering, bounds and confirmation selection;
the [specification](spec.md) defines eligibility and interpretation. Frozen
artifacts retain the exact protocol of each historical run.

## Eligibility and preparation

The current shape comparisons contain validated Tensor Core GEMM rows only.
Full-FP32 CUDA-core controls, register-only probes and the unexecuted FP64
performance companion are separate comparisons. Supporting address, conversion,
store and reduction instructions are permitted within a Tensor Core GEMM.

Check the documented cuBLASLt datatype contract before execution, even when
heuristics return candidates: TF32/BF16 output and FP16 inputs with FP32
accumulation/BF16 output are excluded. Require validated complete GEMM and
native instruction/counter evidence for every eligible row. FMA-only candidates
are excluded; zero numerical flags on block-scaled modes require profiler
attribution. FP64 attribution needs the specific DMMA counter because the
generic Tensor Core counter does not include those instructions.

The Rust harness consumes public `flops-ceiling` APIs through Cargo. Inventory
records every descriptor/shape rejection, which does not prove absent hardware
support. Before timing a new row, check every output at 128×128×256 and
128×256×512, each with ordinary and finite edge inputs. Keep unresolved routes
in [capabilities.json](capabilities.json).

## Inputs and numerical acceptance

For matched floating shapes, use the same signed-uniform FP32 source:
SplitMix64, A seed 42, B seed 137. Integer input is bounded to [-7,7]. Floating
encoders use nearest-even rounding. Tensorwide FP8 scales are one; NVFP4
block-16 E4M3 scales vary deterministically over 0.25/0.5/1/2 and MXFP8 block-32
UE8M0 scales over 2^-8/2^-7/2^-6/2^-5. Block-scale storage uses the 128×4 tiled
layout. Record source-to-decoded quantization error separately from GEMM error.
Setup, encoding and references are untimed.

The CPU reference accumulates decoded operands in FP64; TF32 is compared with
original FP32 inputs. Integer sums must match exactly and fit INT32. Floating
outputs must all be finite, have relative RMSE below the first limit, and satisfy
`absolute_error <= relative*abs(reference) + rms*reference_RMS` at every checked
coordinate. Performance cases check 256 distributed references; preparation
checks every output. Validate candidates before tuning and the selected result
after measurement. Never relax a threshold to admit a failed candidate.

| Arithmetic/output | Relative limit | RMS-scaled limit |
| --- | ---: | ---: |
| FP32 accumulation and FP32 output | 1e-5 | 5e-6 |
| TF32 | 0.001 | 0.002 |
| BF16 output | 0.01 | 0.005 |
| FP16 output with FP32 accumulation | 0.002 | 0.001 |
| Native FP16 accumulation/output | 0.08 | 0.08 |
| FP64 probe | 1e-11 | 1e-12 |

Native FP16's wider threshold reflects its reduced accumulation precision;
keep that row separate from FP32 accumulation. New sparse/binary or unsigned
rows require declared metadata/reference rules before becoming timed GEMM rows.
Register diagnostic container layouts follow the
[PTX MMA specification](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma):
E2M1 occupies bits 5:2 and FP6 bits 5:0 in mixed-width byte containers;
packed `mxf4nvf4` uses consecutive E2M1 nibbles.

## Tuning and measurement

| Setting | Common GEMM protocol |
| --- | --- |
| Workload | Device 0, column-major TN, alpha=1, beta=0; operands/allocations reused without a cache flush |
| Candidate search | Up to 32 original cuBLASLt heuristics; legal split-K 2/4/8 in-place output-type reductions for floating rows, deduplicated and AlgoCheck-validated; original search for INT8 |
| Workspace | 64 MiB cap; record actual use and rejected configurations |
| Candidate timing | 10 warmup GEMMs, an untimed graph replay, then three 20-GEMM batches; choose the validated candidate with minimum median time |
| Final timing | 100 warmups and one untimed measurement-graph replay, then five CUDA-event trials per case |
| Batch length | 1000 GEMMs/trial when M, N and K are all <=3072; 100 otherwise |
| Repetition | Three rounds with the comparison's frozen shape/mode order; fresh tuning per case unless the control explicitly fixes a saved descriptor |
| Counting | 2MNK useful operations per GEMM; TFLOPS for floating arithmetic, TOPS for integer arithmetic; report per-GEMM latency and sample variability |
| Telemetry | Temperature, utilization, power and SM clocks at trial boundaries and about once per second; unavailable readings stay unavailable |

Compilation, initialization, encoding, transfers, allocation, tuning, graph
construction, warmup, validation and telemetry queries are outside CUDA-event
measurement. Timed GEMM includes its workspace/reduction operations. Record
automatic-clock behavior and other GPU users; do not change clock/power/fan
settings within a comparison or run competing GPU benchmarks.

The original heuristic-only sweep predates the split-K search extension; its
failed prefix stays separate. FP64 correctness/diagnostic settings use two
warmups and one GEMM per tuning/final batch; its proposed performance cohort was
cancelled. Neither exception changes the current Tensor Core comparison.

## Confirmation, profiling and records

The paired-output plan selects independent confirmation cases. Keep discovery
and confirmation statistics separate; report round means and sample standard
deviation. Retain every shape within 2% of the highest confirmation mean and
every round winner. This is a descriptive leading-group rule, not a confidence
interval. The original three-shape setup applies the rule locally without a
separate confirmation phase.

Profile selected algorithms only after throughput timing. Replay the exact
saved descriptor with matching arithmetic, shape and device/library identity,
backend compatibility and numerical checks; no retuning or silent fallback.
Use three single-GEMM launches per selected-variant capture, preserving all
kernels, supported counters, SASS and export status. Capture durations are
diagnostic and cannot enter throughput rankings.

Freeze jobs, predictions, policy and source/binary hashes before performance
tuning. Stop a measurement queue at the first unsuccessful case; retain failed
attempts and candidate exclusions. Store raw trials, commands, timestamps,
telemetry and profiler evidence in unique external directories. Audit job/round
coverage, numerical acceptance, rate/time arithmetic and required native evidence
before reporting a ranking. Consolidate findings in the
[single results report](../../docs/final-report.md); storage and journal rules
are maintained in [AGENTS.md](AGENTS.md).
