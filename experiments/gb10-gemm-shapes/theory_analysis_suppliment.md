# Theory analysis supplement

`GB10-GEMM-SHAPES-001` · 2026-10-10 (Europe/London).

This supplement explains output precision, prediction limits, relative gains
and arithmetic intensity discussed alongside the completed three-shape Tensor
Core comparison. Its derived tables refer specifically to that frozen cohort,
not to subsequent output-format experiments. The
[maintained results report](../../docs/final-report.md#tensor-core-performance-summary)
remains authoritative for measured performance, variability and current findings.
The [theory specification](spec.md#calculations-accompanying-each-gemm-test)
defines the implemented calculations. No new GPU measurements are introduced here.

## Input, accumulation and output precision are separate choices

For `D = A × B` with alpha=1 and beta=0, a BF16-input GEMM can use Tensor
Core multiplication with FP32 accumulation and then store either BF16 or FP32:

| Stage | BF16-output example | FP32-output example |
| --- | --- | --- |
| A and B storage | BF16 | BF16 |
| Matrix arithmetic | Tensor Core, FP32 accumulation | Tensor Core, FP32 accumulation |
| D storage | Result rounded to BF16 | Result stored in FP32 |
| Output bytes per element | 2 | 4 |

FP32 output preserves more of the computed result. It cannot recover precision
lost when inputs were encoded, and it does not imply full-FP32 multiplication
on CUDA cores. Output format alone also does not determine internal reduction
order or rounding. BF16 has 7 fraction bits versus FP32's 23, with the same
8-bit exponent width and similar numerical range.
[NVIDIA's format and mixed-precision explanation](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html)
describes these distinctions.

For M=1024 and N=1536, D contains 1,572,864 elements: **3 MiB in BF16 or
6 MiB in FP32**. With BF16 A/B and K=1024, nominal A+B+D storage is therefore
8 versus 11 MiB, excluding the small scalar descriptors. Useful work is unchanged
at 3,221,225,472 operations. The corresponding nominal intensities are about
384.0 and 279.3 FLOPs/byte. This is a storage calculation, not a measured
BF16-output speedup: halving output storage does not halve total traffic or
double GEMM throughput. Available algorithms, epilogues and workspace traffic
can also change with output format.

The earlier large-square measurements used BF16 output; the completed small
comparison generally used FP32 output. Their different shapes, inputs and
timing conditions prevent attributing their rate differences to output format
alone. A matched comparison is defined separately in the
[output-format plan](plan.md#bf16fp32-output-and-shape-gap-declared-2026-10-10).
Output combinations must also satisfy the backend's datatype contract; the
example above does not assert that every input format supports both outputs.

## Connection to LLM training and inference

BF16 layer activations and outputs are common in mixed-precision training.
FP32 master weights and optimizer state preserve small parameter updates;
normalization or softmax can use higher precision internally while retaining
lower-precision input/output tensors. See
[NVIDIA's training explanation](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html).
Some training GEMMs directly accumulate weight gradients into FP32 storage,
as illustrated by Transformer Engine's
[gradient accumulation fusion](https://docs.nvidia.com/deeplearning/transformer-engine/examples/advanced_optimizations.html#gradient-accumulation-fusion).

BF16/FP16 activations are also common in inference. For example,
[vLLM's dtype setting](https://docs.vllm.ai/en/latest/configuration/engine_args/#--dtype)
uses BF16 weights and activations for BF16 models under `auto`. Low-bit
matrix inputs do not require equally low-bit outputs: Transformer Engine's
[linear-layer data flow](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html)
describes FP8 GEMMs returning higher-precision tensors.
Consequently, both output formats are relevant, but their relevance depends
on the layer and numerical policy. These synthetic GEMM measurements do not
establish LLM accuracy, training convergence or tokens per second.

## What the theoretical shape prediction actually tested

The completed comparison fixed **M=K=1024** and tested N=1280/1536/1792.
Its predeclared conditional model predicted **1024×1536×1024** for all twelve
arithmetic rows. For 128×256 output tiles, split-K=1 and one resident block
per SM, the block count is `ceil(M/128) × ceil(N/256)`. With 48 SMs:

| N | Output blocks | Scheduling waves | Conditional wave efficiency |
| ---: | ---: | ---: | ---: |
| 1280 | 40 | 1 | 83.3% |
| 1536 | 48 | 1 | 100.0% |
| 1792 | 56 | 2 | 58.3% |

Efficiency here is `blocks / (48 × waves)`, assuming equal-duration blocks.
A 128×128 tile instead gives 80/96/112 blocks and also favors the middle shape.
These are scheduling scenarios, not measurements of Tensor Core utilization.
**K=1024 was a test constraint; the wave calculation does not derive the best K.**

The middle shape led TF32, BF16, both FP16 rows, all three MXFP8 rows and NVFP4
in every round. Scalar FP8 retained N=1280/1536 as a leading group; INT8 retained
N=1536/1792. Thus eight rows had the predicted clear local leader, while four
retained ties. The 2% practical tie threshold is not a confidence interval.
See the [measured rankings and kernel evidence](../../docs/final-report.md#tensor-core-only-comparison-2026-10-10).

Actual grids differed by datatype: the middle shape used 48 blocks for
TF32/BF16/FP16 with FP32 accumulation, 96 for MXFP8/NVFP4, 88 for scalar FP8,
and 192 for INT8 in the cited captures. Algorithm changes prevent treating
every tuned ranking as an isolated wave-efficiency effect.

The [earlier broad prediction](predictions.json) nominated 1536³ for BF16/FP16
and 1024×1536×4096 or its M/N swap for the eligible low-bit rows. Its sweep
stopped before completing confirmation. Those predictions and the historical
6144³/8192³ BF16-output winners cannot be substituted for a validated global
optimum in the completed small FP32-output cohort.

## Quantifying the shape advantage

For the same arithmetic/output row, calculate
`gain_percent = 100 × (mean_rate_candidate / mean_rate_comparison - 1)`.
The following values use unrounded 15-trial means from the archived summary;
they compare **N=1536** against each neighbor, with M=K=1024.
Negative values indicate a lower mean for N=1536.

| Arithmetic | Gain over N=1280 | Gain over N=1792 |
| --- | ---: | ---: |
| TF32 | 17.0% | 34.2% |
| BF16, FP32 output | 14.4% | 29.8% |
| FP16, FP32 accumulation/output | 15.5% | 29.5% |
| FP16, native FP16 accumulation/output | 16.6% | 27.0% |
| FP8 E4M3×E4M3, scalar scales | -0.3% | 17.8% |
| FP8 E4M3×E5M2, scalar scales | -1.2% | 15.6% |
| FP8 E5M2×E4M3, scalar scales | 1.5% | 14.9% |
| MXFP8, three pairings | 12.1–12.8% | 15.2–17.1% |
| NVFP4 | 10.9% | 9.1% |
| INT8 | 8.3% | 1.4% |

The scalar FP8 gains against N=1280 and INT8's gain against N=1792 remain
within the practical tie threshold. Scalar FP8 rankings also reverse between
rounds. The MXFP8 ranges span datatype pairings, not confidence intervals.
The report retains the underlying sample standard deviations and round behavior.

These percentages describe throughput on different-sized workloads. They are
not latency reductions for an unchanged GEMM. A comparison of output formats
must instead hold M, N, K, input values, accumulation and timing conditions
fixed; independently tuning both formats also includes algorithm-selection effects.

## Arithmetic intensity, with the memory level named

“Arithmetic density” here means arithmetic intensity: useful operations per
byte. For beta=0, the nominal single-fetch model is
`I_nominal = 2MNK / (s_A MK + s_B KN + s_D MN + Q_scales)`, with storage bytes
per element `s`, padded scales and the scalar descriptors included by the
analyzer. It counts one read of each input and one output write. Workspace,
reductions, repeated tile loads and cache effects are not captured by this estimate.

The separate profiler quantity is
`I_L2 = 2MNK / measured_L2_bytes_per_GEMM`, including the captured GEMM kernels
and any reductions. These denominators describe different traffic models.
For M=K=1024, the archived calculations give:

| Arithmetic / output | Nominal, N=1280 | Nominal, N=1536 | Nominal, N=1792 | Measured L2, N=1536 |
| --- | ---: | ---: | ---: | ---: |
| TF32 / FP32 | 182.9 | 192.0 | 199.1 | 39.3 |
| BF16 or FP16 / FP32, FP32 accumulation | 269.5 | 279.3 | 286.7 | about 72.8 |
| FP16 / FP16, native FP16 accumulation | 365.7 | 384.0 | 398.2 | 48.6–60.1 |
| Scalar-scaled FP8 / FP32 | 353.1 | 361.4 | 367.6 | 104.1–104.2 |
| MXFP8 / FP32 | 349.7 | 358.1 | 364.4 | 98.8–98.9 |
| NVFP4 / FP32 | 408.6 | 414.8 | 419.3 | 154.5–155.1 |
| INT8 / INT32 | 353.1 | 361.4 | 367.6 | 72.9 |

Units are FLOPs/byte for floating arithmetic and integer operations/byte for
INT8; one multiply-add counts as two operations. FP8/MXFP8 aggregate the
E4M3×E4M3, E4M3×E5M2 and E5M2×E4M3 pairs. The L2 ranges span separately
profiled configurations and pairings, not timing variability or error bars.
The FP16-output row changes both accumulation and output precision; it cannot
isolate output precision alone. TF32 retains FP32 input storage.

Lower-bit inputs increase nominal intensity, but the FP32 output and scale
storage limit the gain. Actual L2 traffic can be larger because multiple
output tiles request the same inputs. Warm repeated operands can meanwhile
avoid repeated DRAM transfers. L2 intensity is not DRAM intensity, and allocated
workspace capacity is not a measurement of bytes transferred.

Nominal intensity rises with N for every row, yet the middle shape is often
faster. For example, BF16 intensity increases from 279.3 to 286.7 while its
mean throughput decreases from 89.18 to 68.68 TFLOPS. That observation rejects
nominal intensity alone as a predictor of the ranking; it does not by itself
identify the bottleneck.

## Limits of the roofline interpretation

The existing model uses `P = 48 × R × clock`, where R is useful operations per
cycle per SM for the exact arithmetic mode. GB10 per-mode peak R values remain
unresolved in this analysis. The 2.4 GHz clock and numeric rate scenarios are
assumptions. Neither 6,144 CUDA cores nor the conditional 192 Tensor Core count
determines a Tensor Core mode's peak or best shape.

A roofline `min(P, bandwidth × intensity)` must use bandwidth and traffic from
the **same memory level**. Sustainable L2 bandwidth is unmeasured, and DRAM
traffic counters were unavailable in this cohort. A cold single-fetch DRAM
scenario therefore cannot bound its warm-cache timing. A rate divided by an
assumed peak is a scenario ratio, not measured hardware utilization. See the
[worked roofline calculation](../../docs/final-report.md#theoretical-calculations-alongside-gemm-2026-10-10).

## Evidence for the derived quantities

Both archives are outside Git under the experiment's artifact workspace.
The comparison has 108 cases, 540 timing trials and separate native-counter
evidence for all 102 selected configuration variants. Its profiler timings
are excluded from the throughput means. Original predictions and raw data are
preserved; the later theory analysis interprets them retrospectively.

- [Frozen predictions](/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes/runs/2026-10-10T20-40-39Z-tensor-only-comparison/design/predictions.json).
- [Unrounded rates and per-round rankings](/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes/runs/2026-10-10T20-40-39Z-tensor-only-comparison/analysis/summary.json).
- [Per-shape theory and joined L2 evidence](/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes/runs/2026-10-10T20-58-07Z-tensor-theory-analysis/theory.json).

For reproducibility metadata, validation limits, telemetry, raw capture paths
and subsequent results, consult the
[single maintained report](../../docs/final-report.md#tensor-core-only-comparison-2026-10-10).
