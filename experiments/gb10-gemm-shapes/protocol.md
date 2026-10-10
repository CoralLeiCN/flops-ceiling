# Execution protocol

`GB10-GEMM-SHAPES-001` · 2026-10-10 (Europe/London).

This predeclared protocol implements the [plan](plan.md). The first sweep
stopped at numerical validation after 64 cases / 320 trials; it has no complete
ranking or confirmation. Input rules, predictions and tolerances remain as
declared before timing. Unresolved modes remain visible in the
[capability registry](capabilities.json).

The current comparison setup is Tensor Core GEMM only, as specified in the
[current plan](plan.md#current-comparison-setup-tensor-core-gemm-only).
The [paired-output follow-up](plan.md#bf16fp32-output-and-shape-gap-declared-2026-10-10)
adds BF16/FP32 output comparisons and bounded shape confirmation under the
same arithmetic, input, timing and validation rules. Its datatype-contract
guard excludes TF32/BF16-output and FP16/BF16-output before GEMM execution.
Its guarded runner excludes full FP32 and requires validated native-mode
evidence. All selected algorithm variants receive separate profiler checks;
ordinary instructions used for supporting work are permitted. The original
mixed manifest below is preserved as historical design, not the current queue.

The originally prepared cohort contains 12 Tensor Core rows and one full FP32 control.
All 56 small correctness cases passed across 14 probed rows. Nsight captured
generic Tensor Core instructions for the 12 eligible Tensor Core rows, and zero
for the FP32 control and tested FP64 kernel. Follow-up profiling resolved the
FP64 ambiguity: `sm__inst_executed_pipe_fp64_op_dmma.sum` records 16,384 DMMA
instructions, matching the disassembly. The generic Tensor Core counter does
not include those instructions. Native FP64 matrix execution is confirmed for
that kernel; it remains outside the frozen 13-row performance cohort and needs
a separately declared performance comparison.
Counter evidence is specific to the captured kernel, not a claim that every
library algorithm or every hardware mode was enumerated.

The experiment-only Rust/Cargo harness uses the package's CUDA/cuBLASLt ABI.
The initial inventory queries 263 descriptor configurations at two shapes
(128×128×256 and 4096³), requesting 32 candidates under a 64 MiB workspace cap.
It records every rejection and does not interpret library rejection as proof
of absent hardware support. Ordinary output variants are inventoried; shape
comparisons prefer FP32 output, with separate native FP16-accumulator/FP16-output,
INT32-output integer and FP64 probe rows. No new package API is implied.

Before timing, each eligible row checks every output of 128×128×256 and
128×256×512 using both deterministic signed inputs and explicit zero/sign/finite
edge inputs. Inputs derive from the same signed-uniform FP32 source for each
shape: SplitMix64, A seed 42, B seed 137. Integer input instead uses [-7,7].
Floating encoders round to nearest, ties to even. NVFP4 block-16 E4M3 scales
cycle deterministically among 0.25, 0.5, 1 and 2; MXFP8 block-32 UE8M0 scales
among 2^-8, 2^-7, 2^-6 and 2^-5. Scale storage uses NVIDIA's 128×4 tiled layout.
These choices deliberately exercise varying finite scales; original-input
quantization error is reported separately from GEMM error on decoded operands.
Tensorwide FP8 scales are one. Setup, encoding and validation are untimed.

The separate register-operand native probes follow the
[PTX MMA container layouts](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma):
for `f8f6f4`/`mxf8f6f4`, E2M1 occupies bits 5:2 of each byte, while FP6
occupies bits 5:0. Packed `mxf4nvf4` uses consecutive E2M1 nibbles. The native
probe's initial E2M1 byte-padding bug was corrected independently of the GEMM
encoders; the failed attempt remains archived and a CPU regression check covers
the padded and packed layouts.

Acceptance rules, fixed before the first correctness run: integer outputs must
equal the exact reference (all bounded sums fit INT32). Floating-point checks
require all outputs finite, relative RMSE below the first limit below, and
each sampled absolute error no larger than `relative*abs(reference) + rms*RMS`.
The CPU reference accumulates decoded operands in FP64; TF32 uses original FP32
inputs. Large performance cases check 256 distributed outputs plus all-output
finiteness. No tolerance is relaxed after a failed candidate.

| Arithmetic/output | Relative limit | RMS-scaled limit |
| --- | ---: | ---: |
| FP32 accumulation and FP32 output | 1e-5 | 5e-6 |
| TF32 | 0.001 | 0.002 |
| BF16 output | 0.01 | 0.005 |
| FP16 output with FP32 accumulation | 0.002 | 0.001 |
| Native FP16 accumulation/output | 0.08 | 0.08 |
| FP64 probe | 1e-11 | 1e-12 |

The wider native FP16 threshold acknowledges reduced accumulation precision;
record actual errors and keep this row separate from FP32 accumulation.
All returned candidates are validated before tuning. FMA-only candidates are
excluded from Tensor Core rows. Zero numerical flags on block-scaled modes
require native-kernel/profiler evidence before performance eligibility. The
FP64 descriptor probe likewise requires native Tensor Core execution evidence.

After the failed first sweep, the numerical diagnostic established passing
FP16 split-K choices at the original tolerance. Large-shape preflight then
found analogous BF16 error. The revised search retains up to 32 original
heuristics and adds legal split-K 2/4/8 variants with in-place output-type
reduction for every floating row, deduplicated and checked against the 64 MiB
workspace cap. INT8 retains the original search. All candidates still pass
the original numerical criteria before tuning. Repeat the small checks and
39 large/rectangular sampled checks before a fresh complete cohort; never pool
it with the earlier stopped prefix. The original predictions are unchanged.

Predictions, final eligible rows and result counts must be frozen before any
performance tuning. Use the current plan's bounded shapes and counts; the
original 22-shape queue remains stopped. Retain three rounds, five trials,
warmup and graph timing. Missing complete-GEMM implementations
cannot be counted as measured modes by substituting register-only probes.
