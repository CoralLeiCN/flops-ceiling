# DGX Spark performance: final report

Consolidated on 2026-09-29 from measurements on 2026-09-27–28.
Build and correctness verification updated on 2026-10-03; a cuBLASLt shape
comparison was added on 2026-10-06, with theoretical and measured FP32
candidate-shape follow-ups on 2026-10-07 and an explicit FP32/TF32 comparison
on 2026-10-08 UTC. The dedicated GB10 experiment added inventory, numerical
diagnostics, small roofline/wave controls and paired-output shape confirmation
on 2026-10-10 UTC. September results retain their original measurement cohorts
and are reported separately from the new comparisons.
This is the repository's single maintained results report. Detailed journals,
imported reports, research notes and raw artifacts are stored outside Git.

The Rust benchmarks produce validated BF16, FP8, NVFP4 and full FP32 results,
with an explicit cuBLASLt TF32 mode added for the Oct 8 UTC comparison.
Observed NVFP4 rates include approximately **493 TFLOPS for repeated register
instructions** in September and **344 TFLOPS for an 8192³ cuBLASLt GEMM** in
the October shape comparison. These are different workloads and do not
establish sustained hardware ceilings or inference throughput.

## Tensor Core performance summary

`GB10-GEMM-SHAPES-001` · Reviewed 2026-10-11 (Europe/London).

**The paired-output follow-up finds different best tested shapes by arithmetic
mode: 1024×1536×4096 for BF16/MXFP8, 8192³ for scalar FP8, and a close
NVFP4/BF16-output result between those two shapes.** Both output formats now
have fresh matched measurements. FP32 output still uses Tensor Core arithmetic
in these rows; full-FP32 CUDA-core GEMM is excluded.

The table reports **confirmation** mean ± sample standard deviation in TFLOPS,
15 trials per shape (three rounds of five), counting `2MNK`. All rows in this
table accumulate in **FP32**. Shapes are M×N×K; R = **1024×1536×4096** and
S = **1024×1536×1024**. These are each row's highest-mean tested shapes, not
a comparison at identical work or equivalent numerical accuracy.

| Tensor Core inputs/scaling | BF16-output shape | BF16-output TFLOPS | FP32-output shape | FP32-output TFLOPS |
| --- | --- | ---: | --- | ---: |
| BF16×BF16 | R | 102.53 ± 1.72 | R; retain S¹ | 92.08 ± 3.89 |
| FP8 E4M3×E4M3, scalar scales | 8192³ | 194.33 ± 0.70 | 8192³ | 185.27 ± 0.51 |
| FP8 E4M3×E5M2, scalar scales | 8192³ | 196.38 ± 0.55 | 8192³ | 186.52 ± 0.50 |
| FP8 E5M2×E4M3, scalar scales | 8192³ | 194.14 ± 1.47 | 8192³ | 185.98 ± 1.12 |
| MXFP8 E4M3×E4M3 | R | 186.14 ± 4.74 | R | 178.84 ± 6.41 |
| MXFP8 E4M3×E5M2 | R | 187.08 ± 4.04 | R | 180.45 ± 6.27 |
| MXFP8 E5M2×E4M3 | R | 186.48 ± 3.67 | R | 178.11 ± 6.65 |
| NVFP4 E2M1×E2M1 | R / 8192³ tied² | 351.10 ± 15.34 at R | R | 329.50 ± 14.52 |
| TF32 | Unsupported direct library output | — | S | 48.11 ± 0.81 |
| FP16×FP16 | Unsupported direct library output | — | S / 4096³ tied³ | 86.55 ± 1.63 at S |

1. BF16 inputs with FP32 output: S measured **88.32 ± 0.54** and won the
   third round. Retain both shapes despite R's higher pooled mean.
2. NVFP4 with BF16 output: 8192³ measured **349.74 ± 1.65**, within 0.4%
   of R and faster in the second round. There is no unique confirmed winner.
3. FP16 with FP32 accumulation/output: 4096³ measured **85.40 ± 0.68**,
   within 1.4% of S and faster in the second round. Retain both.

The separate companion rows are **native FP16 accumulation/output** at R,
**101.36 ± 2.80 TFLOPS**, and **signed INT8 with INT32 accumulation/output**
at **6144³, 163.04 ± 1.56 TOPS**. Their accumulation/output contracts differ
from the paired table. TF32 and FP16 inputs with FP32 accumulation do not
support direct BF16 output under the tested
[cuBLASLt datatype contract](https://docs.nvidia.com/cuda/archive/13.0.2/cublas/index.html#cublasltmatmul).
This is a library configuration limit, not a claim that the hardware cannot
perform an additional output conversion.

Discovery tested eight shapes for each lower-precision row and three small
rectangles for TF32. The separate confirmation retested the union of both
outputs' top two and predicted shapes. **465 discovery cases / 2325 trials**
and **153 confirmation cases / 765 trials** passed validation. A leading group
includes every shape within the predeclared 2% threshold and every round winner;
this is a descriptive rule, not a confidence interval. All **593 selected
configurations** passed separate validated Nsight replays with positive Tensor
Core counters. See the
[paired-output method and evidence](#paired-bf16fp32-outputs-and-shape-confirmation-2026-10-10)
for timing, output ratios, theoretical prediction outcomes and limitations.

**What the hardware model explains.** The queried 48 SMs constrain scheduling,
but the selected kernel determines the work per SM. The new frozen wave/cache
proposal matched the highest confirmation mean in nine of twenty rows; it did
not predict the other eleven. In the earlier three-shape cohort, N=1536
captures show 48 blocks for TF32/BF16/FP16 with FP32 accumulation, 96 for
MXFP8/NVFP4, 88 for scalar FP8 and 192 for INT8. In the separate
[fixed-algorithm TF32 control](#arithmetic-intensity-revision-2026-10-10),
40/48/56 blocks achieved 42.65/48.25/29.26 TFLOPS, supporting a partial-wave
penalty. Tuned comparisons in other modes also change algorithms, so that
explanation cannot be transferred unchanged to every row.

The accompanying theory uses `P = 48 × R × clock`, `F = 2MNK` and intensity
`F/bytes`, where R depends on the exact Tensor Core arithmetic mode. GB10
per-mode R ceilings remain unresolved. For BF16 with FP32 output at
1024×1536×1024 in the earlier cohort, nominal intensity is 279.3 FLOPs/byte,
versus about 72.8 per measured L2 byte. Warm
operand reuse means a single-fetch DRAM roofline is not a performance bound
for this setup. The [worked calculation](#theoretical-calculations-alongside-gemm-2026-10-10)
keeps rate assumptions, cache levels and measurements distinct.

The [earlier three-shape comparison](#tensor-core-only-comparison-2026-10-10)
and [Oct 6 square comparison](#cublaslt-shape-comparison-2026-10-06) retain their
original cohorts below; no historical trials enter the new table. Register-only
and sparse dense-equivalent rates remain separate from dense GEMM performance.

**Remaining gaps.** The earlier 712-case sweep remains stopped. The new bounded
output/shape follow-up does not complete the all-mode study. FP64 native matrix
execution is verified, but its separate
performance comparison remains unexecuted. FP6, additional FP4/MX and integer
pairs, and sparse GEMM still lack complete GEMM coverage. The current evidence
supports the local rankings above and a kernel-dependent scheduling explanation;
it does not close the all-mode study or identify one best shape from core counts.

## Evidence sufficiency for GB10-GEMM-SHAPES-001

Reviewed 2026-10-11 (Europe/London) against the experiment's
[intent](../experiments/gb10-gemm-shapes/intent.md). Existing results answer
the hardware-count question and establish bounded shape rankings, but do not
fully answer the hardware-to-performance question or the all-mode scope.
The Oct 6–8 shape comparisons below contain **157 performance result records
and 785 measured trials**, excluding tuning and correctness-only runs. Their
original cohorts and timing settings remain separate; this count is not a
pooled comparison or evidence that the new protocol has run.

| Intent question | Evidence available | What remains unresolved |
| --- | --- | --- |
| How many SMs and CUDA cores does GB10 have? | Device records report 48 SMs; [NVIDIA publishes 6,144 CUDA cores](https://docs.nvidia.com/dgx/dgx-spark/hardware.html), giving a derived 128 cores/SM | The broader Tensor Core mode inventory is incomplete |
| How do those specifications relate to shape and performance? | Oct 10 fixed-algorithm FP32/TF32 controls and Nsight verify 40/48/56 blocks, one resident block per SM, a partial-wave deficit and about 39 FLOPs per L2 byte | Other modes' causal shape explanations and DRAM traffic remain incomplete; nominal arithmetic intensity alone does not predict the winner |
| Can we propose a best shape from SM/core specifications and verify it? | Fresh bounded discovery/confirmation covers 20 arithmetic/output rows; the frozen wave/cache proposal matched the highest confirmation mean in nine rows, including one tied row. BF16/FP32 outputs are compared at matched shapes for eight families | Three rows retain leading groups or round reversals; the model fails in eleven rows. The bounded search is not a global optimum, and missing GEMM implementations remain uncovered |

The dedicated [experiment plan](../experiments/gb10-gemm-shapes/plan.md) has now
started. The [first attempt](#gb10-gemm-shapes-001-execution-2026-10-10) completed
inventory/probes for the eligible library cohort, froze hardware-based shape
predictions, and stopped at a numerical validation failure during the first
measurement round. Existing results retain their original identity. Remaining
work includes other modes' causal shape explanations and missing-mode GEMM
coverage. The expanded sweep stopped at user direction; further large
FP32/TF32/FP64 cases were cancelled. The numerical follow-up found passing
configurations without changing tolerances, and the small controls below
completed under the revised plan. The paired-output follow-up subsequently
completed 465 discovery and 153 confirmation cases with both output formats;
its fresh bounded results do not complete the stopped sweep.
Register-only and sparse
instruction probes do not fill missing complete-GEMM shape coverage.
Completion should report best tested shapes and unresolved explanations within
the declared bounds, not an unrestricted optimum.

## Implementations and measurement scope

The reusable package has three implementations behind two APIs:

| Implementation | API | Supported arithmetic |
| --- | --- | --- |
| cuBLASLt | GEMM | BF16, FP8 E4M3, NVFP4, full FP32, TF32 |
| Native Rust cuTile, optional feature | GEMM | BF16, FP8 E4M3, NVFP4, full FP32 |
| Rust-generated PTX | Registers | BF16, FP8 E4M3, NVFP4, MXFP4, full FP32 |

Tensor register modes support dense and structured 2:4 sparse instructions;
FP32 registers use dense scalar FMA. GEMM accumulates in FP32, with BF16 output
except for full FP32 and TF32 modes, which use FP32 storage/output. cuBLASLt
FP32 uses PEDANTIC compute without TF32 substitution. Register kernels reuse uniform operands;
complete GEMM also moves matrices and scales through the memory hierarchy.
The separate experiment harness extends its private cuBLASLt coverage to the
input/scaling/output rows in the summary; it does not change these package APIs
or their output defaults.

The FP32 shape comparisons on Oct 6–7 all used the **same cuBLASLt backend and
`CUBLAS_COMPUTE_32F_PEDANTIC` arithmetic mode**, including 3072³, 4096³ and
the rectangular candidates. Their throughput differences cannot be attributed
to switching between FP32 and TF32. TF32 is a separate arithmetic mode that
cuBLASLt supports through Tensor Core execution. The Oct 8 UTC implementation
adds `--precision tf32` / `Precision::Tf32` with explicit verification of
TF32 Tensor Core algorithm flags; the earlier cohorts remain full FP32.
FP32 output alone does not identify the multiplication precision. See the
[FP32/TF32 and backend definitions](benchmarking.md#arithmetic-and-validation)
for the distinction and recorded configuration fields. The specific bottleneck
behind the 3072³ deficit remains unisolated.

## September TFLOPS (no profiler attached)

Values are means ± sample standard deviation. No Nsight Systems or Nsight
Compute was attached to these measurements. The cohorts have different trial
counts and configurations; the table is not a controlled cross-precision comparison.

| Precision | Dense register TFLOPS (no profiler attached) | cuBLASLt 4096³ TFLOPS (no profiler attached) | Measurement cohort |
| --- | ---: | ---: | --- |
| BF16 | 122.44 ± 0.62 | 94.93 ± 1.53 | Sep 27, 3 rounds × 5 trials |
| FP8 E4M3 | 244.92 ± 1.31 | 190.66 ± 3.80 | Sep 27, 3 rounds × 5 trials |
| NVFP4 | 493.47 ± 0.88 | 334.17 ± 1.44 | Sep 28, 1 session × 3 trials |
| FP32 | 29.691 ± 0.002 | 15.79 ± 0.05 | Sep 28, 1 session × 3 trials |

All register cases use 384 blocks, 128 threads/block and 16 independent chains.
BF16/FP8 use 700 loop iterations, 100 warmups and 100 launches/trial. Their GEMM
runs tune up to eight candidates and use 10 warmups plus an untimed graph replay,
then 20 GEMMs/trial. Inputs use seed 42, a 64 MiB workspace limit and 256 reference
validation samples. Candidate tuning is excluded from measurement.

The Sep 28 cases use 10 warmups and 300 launches/GEMMs per trial. NVFP4 registers
use 700 loop iterations; FP32 uses 20,000. GEMM selects the first validated
heuristic and uses graph timing with an extra untimed replay. The earlier FP32
700-loop cohort measured 27.86 ± 0.33 register TFLOPS and 16.11 ± 0.12 GEMM TFLOPS
over 15 trials; the different configurations do not establish an improvement.

Longer NVFP4 register batches on Sep 27 measured **490.49 ± 2.36 dense** and
**981.91 ± 4.80 sparse dense-equivalent TFLOPS** over three alternating rounds,
10 trials/round and 1,000 launches/trial, with 100 warmups. BF16/FP8 sparse
register cohorts measured **245.30 ± 1.04** and **490.57 ± 2.10** respectively
over 15 trials. Sparse counts include implicit zeros; executed nonzero arithmetic
is half the reported dense-equivalent count.

For cuBLASLt NVFP4, an earlier longer 4096³ comparison pooled **322.72 ± 3.20**
TFLOPS for installed cuBLASLt 13.1.1.3 and **323.97 ± 3.66** for isolated
cuBLASLt 13.8.0.4. Each library had two five-trial runs, with 10,000 GEMMs/trial.
It did not establish a sustained library-version win. The short-session 334.17
result above should remain separate from these longer measurements.

Native Rust cuTile measured **250.86 ± 0.66 NVFP4 TFLOPS at 4096³** in five
100-GEMM trials, and **1.69 ± 0.01 FP32 TFLOPS at 1024³** in three tuned rounds
of three 20-GEMM trials. Smaller FP32 tiles removed observed spills, but cuTile
remains an initial implementation. BF16/FP8 cuTile correctness and diagnostic
captures succeeded; there is no complete matched performance matrix for all
three implementations.

## cuBLASLt shape comparison, 2026-10-06

The three tested square sizes have different winners by precision: **6144³
for BF16, 8192³ for FP8 and NVFP4, and 4096³ for full FP32**. Every precision
retained its shape ranking in all three rounds. Values below are means ± sample
standard deviation across 15 trials, including variation between rounds.
Percentage changes use this comparison's own 4096³ baseline.

| Precision | 4096³ TFLOPS | 6144³ TFLOPS | 8192³ TFLOPS | Best tested shape; change from 4096³ |
| --- | ---: | ---: | ---: | --- |
| BF16 | 94.04 ± 1.05 | **98.24 ± 1.08** | 95.45 ± 0.41 | 6144³; +4.48% |
| FP8 E4M3 | 178.38 ± 0.90 | 185.79 ± 0.49 | **190.12 ± 0.95** | 8192³; +6.58% |
| NVFP4 | 325.26 ± 2.51 | 334.62 ± 1.50 | **344.09 ± 0.51** | 8192³; +5.79% |
| Full FP32 | **15.56 ± 0.11** | 13.48 ± 0.04 | 14.95 ± 0.19 | 4096³; no larger-shape improvement |

The winning larger shapes improved over 4096³ by 4.11–5.04% for BF16,
5.69–7.18% for FP8 and 5.06–6.33% for NVFP4 across the three individual
rounds. FP32 instead fell 13.35% at 6144³ and 3.91% at 8192³ in the pooled
comparison. These are throughput comparisons between different workloads,
not latency improvements for an unchanged GEMM or a proof of optimal size.
They do not establish an improvement or regression against the September cohort.

The predeclared protocol used three rounds per precision and five trials per
shape per round. Shape order rotated as 4096/6144/8192, 6144/8192/4096 and
8192/4096/6144; precision groups ran sequentially as BF16, FP8, NVFP4 and FP32.
All cases used seed 42, a 64 MiB workspace limit, graph timing, 100 final
warmup GEMMs and one additional untimed 300-GEMM graph replay, followed by
five measured batches of 300 GEMMs. Each shape/round was independently tuned
with up to 32 requested heuristic candidates, 10 candidate warmups, an untimed
tuning graph replay and three 20-GEMM tuning batches. Actual returned candidate
counts were three for BF16; six for FP8 at 4096³ and four at its larger sizes;
six for NVFP4; and eight for FP32. All returned lists were shorter than the
requested limit.

CUDA-event time covers repeated GEMMs, including any library workspace
operations, with useful work counted as `2*M*N*K`. Benchmark compilation,
initialization, encoding, transfers, allocation, tuning, warmup, graph setup,
validation and telemetry queries are outside event timing. Operands and
allocations are reused without an explicit cache flush. Arithmetic/output
formats are unchanged: FP32 accumulation with BF16 output for the tensor
formats, and PEDANTIC full FP32 arithmetic/output for FP32. No profiler was
attached. All **36 shape/round results, 180 trials and 195 candidate validation
checks** succeeded; each validation scans all outputs for finiteness and checks
256 outputs against CPU FP64 reference sums. Large-matrix validation is sampled.

Host-side queries of the saved algorithms, using the same cuBLASLt version,
confirmed BF16 output tile IDs of 128×208 and NVFP4 tile IDs of 128×128, both
with split-K=1. FP8 selected 128×128 at 4096³ and either 192×176 or 128×256 at
the larger sizes. FP32 selected 128×256, with split-K=1 at 4096³ and split-K=2
at both larger sizes. These configuration changes do not isolate the cause of
the performance differences. In particular, NVFP4 used 128×128 tiles yet
8192³ outperformed 6144³: the illustrative full-wave argument is insufficient
to identify the best size. Actual residency and scheduling waves were not
profiled, and matching a dimension to the CUDA core count is not an optimization.

Execution ran from **00:30:20 to 00:51:29 UTC on 2026-10-06**, at revision
`6e58a5c7997cbfe56df59da7768fd3682ba910f6`, with benchmark source and dependencies
unchanged. The device/library identity was GB10, SM12.1, 48 SMs, 24 MiB L2,
driver 580.173.02, CUDA runtime 13.0.96, cuBLASLt 13.1.1.3 and Rust/Cargo 1.98.1.
The release build completed before GPU measurements. Per-trial snapshots and
1,266 approximately one-second device-wide samples recorded 33–83 °C,
4.71–96.72 W and 208–2535 MHz SM clocks across setup and execution. These ranges
include idle periods; they are not kernel-only average power. Memory clocks
and power limits were unavailable. The continuous trace uses BST (UTC+01:00);
command boundaries are UTC and benchmark telemetry uses Unix milliseconds.

Clocks were automatic, desktop graphics processes were present, and host-side
analysis helpers ran during the sweep without launching GPU kernels. No power,
clock or fan settings were changed. This single session does not establish
thermal equilibrium or variability across independent sessions. The raw archive
contains exact commands, manifests, all trials, source/lockfile snapshots,
binary hash, telemetry, independent Rust audits and decoded algorithm attributes.
The metadata helper's initial C ABI build/type errors and their verified fixes
are preserved in the external mixed-precision journal; no benchmark fix or GPU
rerun was required. Evidence locations are listed below.

## FP32 theoretical follow-up, 2026-10-07

A CPU-only analysis derived candidate shapes; that analysis itself established
no new GPU measurement or performance winner. Its subsequent GPU comparison is
recorded below. Assuming the observed 128×256 output tile,
one tile per block, split-K=1 and `r` resident blocks/SM, the nominal tile count
is `B=ceil(M/128)*ceil(N/256)` and wave efficiency is
`B/(48*r*ceil(B/(48*r)))`. Actual residency and block scheduling remain unknown.

**4096×4608×4096** is a useful first rectangular candidate: its 576 tiles give
full modeled waves for `r=1,2,3,4`, while retaining the baseline M and K.
**4096×3840×4096** gives 480 tiles and full waves for `r=1,2`. For a square-only
search at `r=1`, aligned dimensions `S=3072,6144,9216,...` have full waves;
**3072³** was proposed as an unmeasured candidate. These conclusions depend on using the
assumed kernel configuration, which shape selection alone cannot force through
the current heuristic-based CLI. **4096³ remains the measured FP32 winner among
the previously tested square sizes.**

At `r=1`, the 4096³ baseline already has 96.97% modeled wave efficiency, so
eliminating its tail would improve throughput only 3.125% if all other
efficiencies stayed fixed. Full waves cannot explain or remove all kernel
inefficiency. The full derivation also distinguishes ideal whole-GEMM reuse
from reuse within a tile, accounts for the 24 MiB L2 limit, and separates
clock-dependent FMA capacity from measured throughput. Cache behavior, K-depth,
split-K reduction, kernel selection and clocks prevent a unique optimum from
being inferred from CUDA core or SM counts. Calculations and assumptions are
archived under the evidence locations below; the detailed note is FP32 RUN-0004.

## FP32 candidate-shape measurements, 2026-10-07

**Both rectangular candidates improved throughput over a fresh 4096³ baseline
in all four rounds.** The highest pooled mean was 4096×4608×4096 at +2.13%,
but its 0.11% advantage over 4096×3840×4096 does not establish a clear winner
between the rectangles: their order reversed in the last two rounds. The
square candidate 3072³ was slower in every round. Values are means ± sample
standard deviation across 20 trials per shape, including between-round variation.

| Shape M×N×K | Full FP32 TFLOPS | Change from this session's 4096³ | Selected output tile; split-K |
| --- | ---: | ---: | --- |
| 4096×4096×4096 | 15.71 ± 0.31 | baseline | 128×256; 1 |
| 4096×4608×4096 | **16.05 ± 0.26** | **+2.13%** | 128×256; 1 |
| 4096×3840×4096 | 16.03 ± 0.21 | +2.02% | 128×256; 1 |
| 3072×3072×3072 | 13.62 ± 0.07 | −13.30% | 256×128; 1 |

Per-round gains were 1.31–3.05% for 4096×4608×4096 and 0.84–2.78% for
4096×3840×4096. Both rectangles retained the baseline's selected algorithm ID
20, 128×256 tile, stage ID 26, split-K=1, custom option/swizzle 0 and zero
workspace use. This is consistent with the conditional wave argument, but
does not isolate scheduling from cache reuse or clocks. The 3072³ kernel
instead selected a 256×128 tile, still with 288 nominal output tiles and
complete waves under the one-block/SM assumption. Its lower throughput again
shows that complete waves alone do not identify an optimum. Actual residency
and cache traffic were not profiled.

A read-only follow-up of the saved trials found that 3072³ took **4.256 ms**
per GEMM versus **8.750 ms** for 4096³: it finishes sooner, but performs only
42.19% as much arithmetic in 48.65% as much time. Its lower rate is therefore
a throughput-efficiency loss, not a longer latency. At 3072³, the tuner also
tried unsplit 128×256 in every round; its median tuning times were
4.267/4.286/4.275/4.259 ms versus 4.238/4.253/4.273/4.253 ms for selected
256×128. Changing tile orientation alone is not supported as a remedy.
Mean post-trial SM-clock snapshots were higher for 3072³ (2337 MHz) than
4096³ (2243 MHz); these are snapshots, not in-kernel clock averages, and do
not support a simple lower-clock explanation. Shorter K (3072 versus 4096)
can amortize per-tile setup/finalization less effectively, and changed matrix
dimensions/leading dimensions can change cache reuse; neither contribution
has been isolated. These CPU-only findings are preserved in FP32 RUN-0011.

The predeclared protocol used four rounds of five trials per shape, rotating
the four shapes ABCD/BCDA/CDAB/DABC in the table's order. Each shape/round
independently tuned the eight returned candidates (32 requested). All other
benchmark settings matched the Oct 6 FP32 protocol: PEDANTIC full FP32 output
and arithmetic, seed 42, 64 MiB workspace limit, graph timing, 10 candidate
warmups, an untimed tuning graph replay and three 20-GEMM tuning trials,
then 100 final warmups, an untimed 300-GEMM graph replay and five measured
300-GEMM batches. CUDA-event throughput counts `2*M*N*K`; setup, tuning,
warmup, validation and telemetry remain outside timing. Operands/allocations
were reused without a cache flush. All **16 shape/round results, 80 trials and
128 candidate validations** passed, including all-output finiteness scans and
256 CPU FP64 reference samples per validation. No benchmark source or
dependency changes were required; no tests were added.

Execution ran **22:13:15–22:19:08 UTC on 2026-10-07** at revision
`6e58a5c7997cbfe56df59da7768fd3682ba910f6`, on the same GB10, driver 580.173.02,
CUDA runtime 13.0.96, cuBLASLt 13.1.1.3 and Rust/Cargo 1.98.1 environment.
Compilation finished before GPU measurements. Per-trial snapshots and 353
approximately one-second UTC telemetry samples recorded 35–83 °C, 0–96%
utilization, 4.79–97.51 W and 208–2489 MHz SM clocks across setup/execution;
memory clocks and power limits were unavailable. These include idle/setup
periods, not kernel-only average power. Automatic clocks and desktop graphics
remained active; no power, clock or fan settings changed. The baseline's round
means varied from 15.46 to 16.22 TFLOPS, so this session neither establishes
thermal equilibrium nor ranks the rectangles across independent sessions.
Different workloads are being compared for throughput, not identical-workload
latency. The prior 4096³ result is not pooled into this cohort.

The sandbox's initial `nvidia-smi` discovery failure was resolved by host GPU
access and recorded in FP32 RUN-0005. All four benchmark commands and the Rust
result/algorithm audits succeeded without retry. Exact commands, build logs,
source/lockfiles, environment, raw results and telemetry are in the external
archive below; FP32 RUN-0006–RUN-0009 record the rounds and RUN-0010 the analysis.

## Full FP32 versus TF32 shape measurements, 2026-10-08 UTC

`--precision tf32` now requests cuBLASLt `CUBLAS_COMPUTE_32F_FAST_TF32` with
FP32 input/output storage and FP32 accumulation. Full FP32 remains PEDANTIC.
Both modes generate exactly the same original FP32 inputs for a matching
shape/seed, without host rounding. TF32 candidates must advertise Tensor Core
arithmetic, TF32 inputs and FP32 accumulation; other candidates are recorded
and excluded. The selected flags were `0x40202` for TF32 and `0x80201` for
full FP32: respectively HMMA/TF32-input/FP32-accumulator and
FMA/FP32-input/FP32-accumulator. These are library algorithm descriptors;
no profiler was attached to these measurements. See the
[implemented mode and validation details](benchmarking.md#arithmetic-and-validation).

Across the bounded search of **17 distinct TF32 shapes**, the best tested
repeated-GEMM shapes were **1536×1024×1024 and 1024×1536×1024**, both near
48 TFLOPS and about 3× their matched full-FP32 rates. Their difference is
smaller than the observed variation; neither is a demonstrated unique optimum.
The smaller-shape follow-up below has separate timing settings and is not pooled
with the larger-shape results.

The larger-shape comparison used **three rounds with five trials per
shape/mode/round**, each trial timing 100 GEMMs. The table reports the mean
and sample standard deviation over all 15 trials. Mode order alternated within
pairs and shape order rotated between rounds. Rates use useful `2*M*N*K`
FLOPs per GEMM and CUDA-event elapsed time. Each pair has matched dimensions,
input values, seed 42, graph timing and warmup; different shapes compare
throughput on different workloads. The 12288³ extension ran TF32 only.

| Shape, M×N×K | Full FP32 TFLOPS | TF32 TFLOPS | TF32 / FP32 |
| --- | ---: | ---: | ---: |
| 3072³ | 13.66 ± 0.30 | 42.16 ± 0.92 | 3.09× |
| 4096³ | 15.69 ± 0.39 | 40.52 ± 0.34 | 2.58× |
| 4096×3840×4096 | **16.03 ± 0.34** | 41.32 ± 0.48 | 2.58× |
| 4096×4608×4096 | 16.02 ± 0.24 | 42.22 ± 0.78 | 2.64× |
| 6144³ | 13.46 ± 0.06 | 42.85 ± 1.22 | 3.18× |
| 8192³ | 14.97 ± 0.09 | 41.58 ± 0.67 | 2.78× |
| 12288³ | Not measured | **43.33 ± 0.14** | — |

12288³ had the highest TF32 average in this cohort, but did not win every
round: 3072³ led round 1 and 6144³ led round 3. The predeclared condition for
extending to 16384³ was a 12288³ win in all three rounds, so that extension
was not run. The two FP32 rectangles are effectively tied at this variability.
TF32 gains of 2.58–3.18× are matched-shape ratios of means, not an assertion
that the arithmetic has equivalent accuracy.

All cases requested 32 heuristic candidates with a 64 MiB workspace cap and
tuned the returned candidates. Candidate timing followed 10 warmup GEMMs
and an untimed graph replay, then three batches of 20 GEMMs. Final timing
followed 100 warmup GEMMs and one untimed replay of the measurement graph.
Compilation, initialization, allocation, transfers, tuning, graph construction,
validation and telemetry were outside the CUDA-event timing window. Operands
and allocations were reused with no L2 flush. Clocks were automatic and
desktop graphics remained active; no clock, power or fan setting changed.

The selected TF32 kernels used split-K 1. Their tile descriptors varied between
128×128, 128×256 and 256×128. Full FP32 used split-K 1 on the smaller members
of this cohort and split-K 2 at 6144³ and 8192³. This directly establishes
different library algorithm choices; it does not establish the cause of each
timing difference. Matching a dimension to the CUDA-core count still does not
identify the best shape.

The larger cohort ran **23:02:31–23:27:00 UTC**, at revision
`6e58a5c7997cbfe56df59da7768fd3682ba910f6` plus the archived implementation
patch/source snapshot. The device was GB10, SM12.1, 48 SMs, 24 MiB L2,
driver 580.173.02, CUDA runtime 13.0.96, cuBLASLt 13.1.1.3, Rust/Cargo 1.98.1.
Its 1,466 approximately one-second telemetry samples spanned 35–85 °C,
0–96% utilization, 4.95–96.79 W and 208–2502 MHz SM clocks, including idle
and setup periods. Memory clocks and power limits were unavailable.

### Smaller-shape follow-up

Because the large-shape results plateaued near 40–43 TFLOPS, a separately
declared follow-up compared eleven smaller shapes in both modes. It retained
three rounds and five trials per round, but increased each measured graph to
**1000 GEMMs** to lengthen the small cases' timing windows. All other numerical,
tuning and warmup settings above were retained; shape order rotated by four
positions per round and mode order alternated. Each entry again reports the
mean ± sample standard deviation of 15 trials.

| Shape, M×N×K | Full FP32 TFLOPS | TF32 TFLOPS | TF32 / FP32 |
| --- | ---: | ---: | ---: |
| 768³ | 12.17 ± 0.23 | 35.88 ± 0.36 | 2.95× |
| 1024³ | 13.97 ± 0.17 | 35.22 ± 0.38 | 2.52× |
| 1152³ | 12.62 ± 0.23 | 42.32 ± 0.78 | 3.35× |
| 1280³ | 11.73 ± 0.15 | 33.97 ± 0.36 | 2.90× |
| 1536³ | 13.19 ± 0.12 | 43.01 ± 0.60 | 3.26× |
| 2048³ | 14.33 ± 0.20 | 34.83 ± 0.55 | 2.43× |
| 2304³ | 13.10 ± 0.05 | 36.67 ± 0.35 | 2.80× |
| 3072³ | 13.56 ± 0.04 | 42.77 ± 0.58 | 3.16× |
| 1024×1536×1024 | 16.03 ± 0.06 | **47.86 ± 0.81** | 2.98× |
| 1536×1024×1024 | **16.05 ± 0.04** | **47.95 ± 0.65** | 2.99× |
| 1536×1536×1024 | 14.59 ± 0.05 | 43.40 ± 0.55 | 2.97× |

1536×1024×1024 had the highest TF32 mean, winning rounds 1 and 2; the swapped
M/N shape won round 3. The 0.10 TFLOPS difference between their overall means
does not support preferring one reliably. Both selected a 128×256 tile and
split-K 1 in all rounds. Each has 48 output tiles at that tile size and a
16 MiB combined A+B+D footprint, below the device's 24 MiB L2 capacity.
That is consistent with the cache/tile-wave motivation, but cache residency,
occupancy and the exact performance bottleneck were not profiled. These are
**warm repeated-GEMM rates**, not measurements of streaming matrices from DRAM.
No global optimum or stable ranking across independent sessions is established.

This follow-up ran **23:30:22–23:36:00 UTC** with the same benchmark binary.
Its 338 device-wide telemetry samples recorded 44–83 °C, 0–96% utilization,
5.11–99.72 W and 208–2535 MHz SM clocks, including setup/idle periods;
memory clocks and power limits remained unavailable. The two cohorts cover
17 distinct TF32 shapes and 16 full-FP32 shapes, with **105 performance results
and 525 measured trials**. All 789 returned performance candidates and all
105 selected post-measurement results passed numerical validation; no TF32
fallback candidates were returned. Timing/FLOP arithmetic, matching settings,
three rounds per shape/mode, compute modes, flags and the common binary hash
passed the saved Rust audit.

TF32 post-measurement relative RMSE ranged from **2.37e-4 to 2.89e-4**
(about 0.024–0.029%) against original FP32 inputs, versus **3.17e-7 to 1.17e-6**
for full FP32. These are 256 sampled reference outputs per performance case,
plus a finiteness check of every output; they are not universal error bounds.
Eight small FP32/TF32 correctness cases also checked every output in graph and
stream timing. Six additional BF16/FP8/NVFP4 results passed complete-output
checks. Two BF16 algorithm-23 candidates failed the existing error threshold
and were excluded before selection; the selected alternatives passed. Their
diagnostics are retained, and no tolerance was relaxed. The expected cuTile
TF32 rejection was also checked.

The release build, optional cuTile all-target check and formatting checks passed.
All GPU comparison commands completed successfully. The large driver then
exited 101 in its host audit because it treated `round-*.log` files as result
directories. An entry-type check fixed the helper; the recovered audit passed
without rerunning GPU measurements. TF32 RUN-0006/RUN-0007 preserve the failed
attempt and resolution. Exact commands, dependencies, source patches, timing
boundaries, validations and telemetry are retained in the archives below;
the performance tables do not include the short correctness-check timings.

## GB10-GEMM-SHAPES-001 execution, 2026-10-10

The experiment-only Rust harness under
[`experiments/gb10-gemm-shapes/`](../experiments/gb10-gemm-shapes/README.md)
started the hardware-to-shape study. Package APIs and defaults are unchanged.
The [capability registry](../experiments/gb10-gemm-shapes/capabilities.json)
keeps native support, library exposure, validated GEMM and unimplemented modes
separate. The all-mode scope is not complete.

The device query reconfirmed 48 SMs, CC 12.1 and 24 MiB L2, and reported
1,536 resident threads, 24 blocks, 65,536 registers and 100 KiB shared memory
per SM; opt-in shared memory per block was 99 KiB. These GB10 values should
take precedence over generic resource assumptions for other Blackwell chips.
Tensor Cores per SM were not independently established.

**Conditional Tensor Core count: 48 SMs × 4 Tensor Cores/SM = 192.**
The 48 SMs are queried on this GB10. The four-per-SM assumption comes from
NVIDIA's [RTX Blackwell architecture whitepaper, SM Architecture, p. 10](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=10),
which describes GB202. NVIDIA's [DGX Spark hardware specification](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)
identifies fifth-generation Tensor Cores but does not state their count.
Thus 192 is an architecture-based estimate conditional on GB10 sharing that
per-SM organization, not a directly confirmed GB10 specification or device
measurement. This count alone supplies neither per-format instruction
throughput nor an optimal GEMM shape; scheduling assumptions still concern
the 48 SMs and the selected kernel's tiles and residency.

The cuBLASLt inventory made 526 descriptor/shape checks (263 configurations
at two shapes); 64 returned candidates. Four exhaustive small-matrix checks
passed for each of 14 selected rows. The frozen measurement binary repeated
all 56 checks successfully before timing: **112 small correctness cases total**.
Twelve rows had nonzero Tensor Core instruction counters in separate Nsight
captures: TF32; BF16; FP16 with FP32 or native FP16 accumulation; E4M3×E4M3,
E4M3×E5M2 and E5M2×E4M3 with scalar or MX block-32 scaling; NVFP4; and signed
INT8. Full FP32 was retained as the CUDA-core control. Floating output was
FP32 except native FP16 accumulation/output; INT8 used INT32 output.

The FP64 probe passed correctness but reported zero on the generic Tensor
Core instruction/activity counters. Its descriptor advertises DMMA and its
saved disassembly contains `DMMA.8x8x4`. It was initially excluded from the
first Tensor Core sweep pending attribution. Follow-up Nsight collection
resolved this: `sm__inst_executed_pipe_fp64_op_dmma.sum` records **16,384 DMMA
instructions** and FP64 pipeline activity is 28.11%, while the generic Tensor
Core counter remains zero. Native FP64 matrix execution is confirmed for this
captured kernel; the specific FP64 counter is required. Each native-path
capture tests one selected kernel, not every algorithm for that arithmetic mode.

[Predictions](../experiments/gb10-gemm-shapes/predictions.json) were frozen
before new performance tuning. The conditional model assumes aligned tiles,
one resident block per SM, split-K=1, full waves across 48 SMs and an encoded
working set within approximately 75% of L2. It proposes 1536³ for BF16/FP16;
1024×1536×4096 and its M/N swap for FP8/MXFP8/NVFP4/INT8; and 1536×1024×1024
and its M/N swap for TF32/full FP32. Prior FP32/TF32 findings informed their
controls. These are hypotheses; none is a newly verified winner.

The planned discovery sweep had 858 cases / 4,290 trials. The attempt ran
from **11:15:29 to 11:19:38 UTC**, including its fresh correctness pass, and
completed **64 performance cases / 320 trials**, all in round 1. Every
completed case passed its post-measurement check; 322 candidate validations
in those cases passed. The next case, **FP16 inputs with FP32 accumulation
and output at 6144³**, rejected all three returned candidates during numerical
validation, before performance timing. The runner stopped with exit 1.

All three rejected candidates used split-K=1, produced finite outputs and
reported the same relative RMSE, **7.1798e-6**, below its 1e-5 limit. Their
maximum normalized per-output error was **1.25039**, above the acceptance
limit of 1.0. This check divides absolute error by
`1e-5*abs(reference) + 5e-6*reference_RMS`. No tolerance was relaxed, and no
retry was used to select a passing performance result. The precise accumulation
rounding sequence remains unresolved; the follow-up below isolates reduction
length as a factor. [NVIDIA's MMA semantics](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)
leave accumulation order, rounding and subnormal handling unspecified; that
prevents treating this discrepancy alone as proof
of a library bug or silently accepting it as harmless rounding.

There is **no complete ranking, prediction confirmation or new best shape**
from this stopped attempt. The saved Rust audit verified the ordered prefix,
five trials per completed case, timing settings, numerical acceptance,
`2MNK`/time arithmetic and stopping at the first failed case. The 218 continuous
telemetry samples spanned 37–75 °C, 0–96% utilization, 13.18–95.51 W and
2132–2554 MHz SM clocks, including setup/idle gaps. Memory-clock and power-limit
readings were unavailable. Automatic clocks and desktop graphics remained;
no power, clock or fan settings changed. Profiler runs were separate from
performance timing. That stopped attempt did not reach confirmation or
large-shape diagnostic profiling; the follow-up below preserves it as a
separate failed cohort.

The environment retained driver 580.173.02, CUDA runtime 13.0.96, cuBLASLt
13.1.1.3 and Rust/Cargo 1.98.1. Revision `6ad81f142dfb966163277839cf7f030e5ff9075a`
plus the archived source tar/diff identifies the experiment harness; the sweep
archive also preserves its binary/hash, lockfiles, frozen protocol/predictions,
ordered commands, per-case boundaries, failed validations and telemetry.
Two initial Rust compilation errors (platform `c_char` signedness and closure
error-type inference) were corrected before GPU validation and are retained
with the successful rebuild logs. Evidence is under
`/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes/`:

- `runs/2026-10-10T11-04-00Z-inventory/`: device, library probes and build diagnostics.
- `runs/2026-10-10T11-07-57Z-correctness/`: initial exhaustive correctness checks.
- `runs/2026-10-10T11-10-00Z-native-probes/`: native-path counters and FP64 disassembly.
- `runs/2026-10-10T11-15-29Z-shape-sweep/`: frozen source/binary, repeated correctness,
  partial performance results, failure and `partial-audit.json`.
- `journals/dgx-spark/mixed/`: append-only preparation and failure records.

### Numerical follow-up and revised search

The follow-up exercised 411 compatible configurations at eight shapes, with
three untimed replays each (**1,233 numerical launches**). Inputs, reference
coordinates and tolerances were unchanged. Compensated FP64 summation exactly
agreed with the original reference on every sampled output. The original
6144³ FP16 algorithms reproduced their failure on all three replays. A
PEDANTIC FP32 GPU control on exactly decoded FP16 operands passed, as did
nine FP16 split-K variants. For the same cuBLASLt algorithm 21:

| Split-K | Relative RMSE | Maximum normalized error | Original criterion |
| ---: | ---: | ---: | --- |
| 1 | 7.1798e-6 | 1.25039 | Fail |
| 2 | 3.4038e-6 | 0.66137 | Pass |
| 4 | 1.7672e-6 | 0.64057 | Pass |
| 8 | 9.5738e-7 | 0.18560 | Pass |

Separate Nsight captures show the same `HMMA.16816.F32` kernel and the same
113,246,208 Tensor Core instructions at split-K 1/2/8, with grids
(192,6,1)/(192,6,2)/(192,6,8), respectively. This controlled change supports
accumulation-length sensitivity and verifies a Tensor Core remedy under the
original acceptance rule. It is not evidence of the exact hardware rounding
sequence, nor a declaration that the original kernel violates its arithmetic
contract. Shorter CPU FP32 partial sums also reduced error.

A subsequent BF16/FP32-output preflight at 6144³ found the analogous failure
(relative RMSE 6.1057e-6, normalized error 1.04089) and stopped before timing.
The next fresh cohort expands every floating row's original heuristics with
legal split-K 2/4/8 in-place reductions within the existing 64 MiB workspace
cap. INT8 retains its original search. All **56 exhaustive small checks and
39 sampled large/rectangular checks passed** before that cohort's timing.
No tolerance changed, and no stopped-prefix results are pooled into it.

Follow-up evidence under the same external experiment root:

- `runs/2026-10-10T11-40-10Z-numerical-followup/`: reference summaries,
  individual sampled outputs, three-replay validations and offline analysis.
- `runs/2026-10-10T11-41-46Z-numerical-profiles/`: four Nsight captures,
  decoded counters and SASS for FP16 split-K and FP64 DMMA.
- `runs/2026-10-10T11-43-30Z-expanded-fp16-sweep/`: successful small checks and
  preserved BF16 preflight failure, with no throughput measurements.
- `runs/2026-10-10T11-44-53Z-expanded-float-sweep/`: fresh source/binary,
  original predictions, successful small/large preflight and user-stopped sweep.

### Arithmetic-intensity revision, 2026-10-10

The user excluded further large full-FP32, TF32 and FP64 cases and requested
compute/data-movement theory to guide selection. The expanded sweep stopped
at 13:56 UTC after **712 completed child results / 3,560 trials**. All 12 Tensor
Core rows have two rounds at all 22 shapes; 184 of the 264 mode/shape groups
have a third round. The full FP32 phase never started. These are descriptive
observations from an incomplete cohort, without its planned confirmation.
The last FP16 child finished while its scheduler was suspended: child status,
result and OS exit status were preserved; only 711 parent exit records exist.
The dependent large-case queues were cancelled before GPU execution.

The revised model uses `I = 2MNK / bytes` and the conditional roofline
`min(compute FLOP/s, bandwidth bytes/s × I)`. At an assumed 2.4 GHz, 6,144 CUDA
cores with one FP32 FMA per core per cycle give 29.4912 TFLOPS. With the
[published 273 GB/s memory bandwidth](https://docs.nvidia.com/dgx/dgx-spark/hardware.html),
the ridge is about **108 FLOPs/byte**. For FP32 storage/output and beta=0,
the optimistic single-read/write model gives `I = S/6` for S³; 1024³ already
gives 170.7 FLOPs/byte. This does not predict that 1024³ reaches the compute
ceiling: kernel tiling, reuse, residency and instruction overhead remain.
It removes the justification for increasing size solely to raise this nominal
intensity. Tensor modes need separate compute-rate assumptions.

Actual L2 requests can exceed the compulsory byte count because output tiles
reload inputs. Conversely, warm operand reuse can avoid DRAM transfers across
GEMMs. The current measurements do not flush cache, so the compulsory-DRAM
estimate is not a warm-cache performance bound. L2 capacity is 24 MiB;
supported Nsight L2 bytes/hit-rate counters are used separately from the
unavailable DRAM traffic counters. See the
[revised specification](../experiments/gb10-gemm-shapes/spec.md#hardware-based-shape-proposal)
and [bounded control plan](../experiments/gb10-gemm-shapes/plan.md#bounded-rooflinewave-control-declared-before-execution).

The resulting bounded comparison completed **24 cases / 120 trials** with
unchanged correctness limits. Values below are mean ± sample standard deviation
across three rounds of five trials. All dimensions are at most 2048; the same
100-warmup, 1000-GEMM graph timing applies throughout. Rates count 2MNK useful
operations and exclude tuning, encoding, transfers and validation.

| M×N×K | Nominal FLOPs/byte | Full FP32 TFLOPS | TF32 TFLOPS |
| --- | ---: | ---: | ---: |
| 1024×1280×1024 | 182.9 | 13.84 ± 0.38 | 42.39 ± 0.53 |
| 1024×1536×1024 | 192.0 | **16.20 ± 0.11** | **48.63 ± 0.71** |
| 1024×1792×1024 | 199.1 | 13.09 ± 0.14 | 36.09 ± 0.46 |
| 2048³ | 341.3 | 14.12 ± 0.17 | 36.37 ± 0.75 |

The middle rectangle led each mode in all three rounds, reproducing earlier
small-shape findings. It is best among these four shapes, not a global optimum
or confirmation of the stopped all-mode sweep. The increased nominal intensity
at N=1792 and 2048³ did not increase throughput. Selected descriptors varied
across rounds; eight round-1 Nsight captures describe those saved choices.
At N=1792, full FP32 selected split-K=3, while TF32 selected a smaller output
tile. Thus the tuned comparison combines shape and algorithm effects.

A follow-up held each mode's round-1 middle-rectangle descriptor fixed across
the three rectangles: **18 cases / 90 trials**, three rounds of five, no
retuning. All compatibility and numerical checks passed. Six separate captures
confirmed 128×256 output tiles, split-K=1, 256 threads/block and a one-block-per-SM
resource limit from registers and shared memory. The actual grids contained
40, 48 and 56 blocks across the queried 48 SMs.

| Output blocks | Conditional wave efficiency | Fixed full FP32 TFLOPS | Fixed TF32 TFLOPS |
| ---: | ---: | ---: | ---: |
| 40 | 83.3% | 14.05 ± 0.13 | 42.65 ± 0.23 |
| 48 | 100% | **16.19 ± 0.18** | **48.25 ± 0.48** |
| 56 | 58.3% | 10.10 ± 0.03 | 29.26 ± 0.23 |

The 56-block case achieved 62.4% of the middle FP32 rate and 60.6% of its TF32
rate, near the conditional 58.3% wave estimate. This supports a partial-wave
penalty under these fixed kernels. The model is approximate: scheduling,
clocks and cache behavior also affect timing. Library retuning partly recovers
the deficit, so the fixed-algorithm results must not replace the tuned ranking.

Nsight measured roughly 68–69, 82 and 96 MB of L2 requests per GEMM for the
fixed rectangles, yielding **about 39 FLOPs per L2 byte for all three**—far
below their 183–199 nominal compulsory intensities. This closely matches the
128×256 tiled-load model, about 39.38 FLOPs/byte. Their L2 hit rates were
97.65–99.77%. The profiled 2048³ controls requested about 420 MB per GEMM and
had 81.79–82.64% L2 hit rates. These support the roles of repeated tile loads
and cache footprint; they do not directly measure DRAM bytes or establish
a sustainable L2 bandwidth ceiling. Profile durations remain diagnostic and
are excluded from the tables above. Full FP32 captures had zero Tensor Core
instructions; TF32 captures used `HMMA.1688` Tensor Core kernels.

Automatic clocks remained enabled; sampled SM clocks included idle 208 MHz
and reached 2509 MHz in the tuned run, 2450 MHz in the fixed run. Temperatures
were 45–79°C and 47–70°C respectively. Power and utilization were collected;
memory-clock and power-limit readings were unavailable. Neither the assumed
2.4 GHz model nor the measurements imply locked clocks.

Evidence under the external experiment root:

- `runs/2026-10-10T13-58-25Z-small-roofline-control/`: frozen theory/jobs,
  source/binary, stopped-prefix audit, 120 trials, eight captures and joined analysis.
- `runs/2026-10-10T14-01-30Z-small-fixed-wave-control/`: fixed-descriptor
  hypothesis/jobs, 90 trials, six captures and joined analysis.

### Tensor Core-only comparison, 2026-10-10

The user's clarified setup compares only modes whose GEMM multiply-accumulate
uses Tensor Cores. Full FP32 PEDANTIC is excluded; its earlier tables above
are separate CUDA-core diagnostic controls. TF32 remains eligible with FP32
storage. FP32 accumulation/output in a BF16, FP16 or low-bit row does **not**
mean its multiplication ran on CUDA cores. Ordinary addressing, conversions,
output stores and reductions can coexist with Tensor Core matrix arithmetic.
This scope does not require proving utilization of every physical Tensor Core.

The bounded common setup completed **108 cases / 540 trials**, all passing the
unchanged numerical checks: 12 modes × three shapes × three rounds × five
trials. All use cuBLASLt, M=K=1024, N=1280/1536/1792, deterministic inputs
(the shared floating source or bounded integers), beta=0, 64 MiB workspace,
100 warmups, an untimed graph replay
and 1000 GEMMs per trial. Tuning, encoding and validation are outside timing;
no historical trials are pooled. Mode and shape order rotate between rounds.
The runner rejects unapproved modes or a changed queue before GPU work; a
deliberately inserted full-FP32 compute mode was rejected in an offline check.

Mean ± sample standard deviation over 15 trials, counting 2MNK useful
operations. Floating rows use **TFLOPS**; the INT8 row uses **TOPS**. FP32
accumulation/output is used except where the row explicitly says otherwise.
Quantization and accumulator precision differ; these are throughput comparisons,
not equivalent-accuracy claims.

| Tensor Core arithmetic | N=1280 | N=1536 | N=1792 |
| --- | ---: | ---: | ---: |
| TF32 | 42.03 ± 0.26 | 49.16 ± 0.81 | 36.64 ± 0.74 |
| BF16 | 77.97 ± 1.06 | 89.18 ± 0.66 | 68.68 ± 0.57 |
| FP16, FP32 accumulation/output | 76.34 ± 1.90 | 88.18 ± 1.49 | 68.08 ± 1.00 |
| FP16, native FP16 accumulation/output | 78.48 ± 0.61 | 91.52 ± 0.91 | 72.05 ± 0.64 |
| FP8 E4M3×E4M3, scalar scales | 106.00 ± 5.41 | 105.69 ± 7.10 | 89.75 ± 3.89 |
| FP8 E4M3×E5M2, scalar scales | 109.32 ± 2.15 | 107.99 ± 7.46 | 93.39 ± 6.15 |
| FP8 E5M2×E4M3, scalar scales | 104.59 ± 4.87 | 106.16 ± 7.17 | 92.41 ± 1.98 |
| MXFP8 E4M3×E4M3 | 119.68 ± 1.27 | 134.98 ± 1.26 | 117.18 ± 1.23 |
| MXFP8 E4M3×E5M2 | 119.86 ± 0.91 | 134.38 ± 1.69 | 114.76 ± 2.45 |
| MXFP8 E5M2×E4M3 | 119.70 ± 1.14 | 134.92 ± 1.83 | 117.08 ± 1.37 |
| NVFP4 E2M1×E2M1 | 182.92 ± 2.05 | 202.93 ± 2.80 | 186.05 ± 1.87 |
| Signed INT8, INT32 accumulation/output, TOPS | 101.73 ± 1.25 | 110.14 ± 1.17 | 108.64 ± 0.98 |

The predeclared conditional wave model predicted N=1536. It led TF32, BF16,
both FP16 rows, all three MXFP8 rows and NVFP4 in every round. Scalar FP8
has a leading pair N=1280/1536: their means differ by less than 2% and the
order reverses between rounds. INT8's N=1536/1792 means also differ by less
than 2%, so retain both as a local leading group. This applies the experiment's
practical tie rule descriptively; it is not the cancelled discovery/confirmation
procedure or a statistical confidence interval. Selected algorithms vary, so
these tuned results alone do not isolate scheduling-wave effects.

All **102 distinct (mode, shape, opaque descriptor) variants** selected during
timing were replayed separately in Nsight, three single-GEMM launches each.
Every replay passed validation and recorded positive Tensor Core instructions;
the audit matched every timed variant to its capture. These are 102 saved
configurations, not necessarily 102 different kernel implementations. Supporting
FMA instructions and reduction kernels are permitted; **zero full-FP32 cases**
entered this cohort. Profiler durations are excluded from the throughput table.

At N=1536, the actual grids contained 48 blocks for TF32, BF16 and FP16/FP32;
96 for MXFP8 and NVFP4; 88 for scalar FP8; and 192 for INT8. All these examples
had a one-block-per-SM shared-memory limit. Scalar FP8 selected a kernel named
`128x144x128`, outside the predeclared 128×128/128×256 tile assumptions. Thus
the same 48 SMs do not imply the same scheduling waves or best shape for every
Tensor Core datatype. The saved traffic analysis also distinguishes compulsory
bytes from actual L2 requests: at the middle shape BF16 has about 279 nominal
FLOPs/byte versus 72.8 per measured L2 byte. Nominal intensity is not a measured
memory-traffic bound for this warm repeated workload.

The 128 measurement-period telemetry samples span 35–65°C, 4.92–82.06 W,
0–96% utilization and 214–2554 MHz SM clocks, including idle periods. Automatic
clocks remained enabled; memory-clock and power-limit readings were unavailable.
No new build, execution or numerical failure occurred during the measured
cohort or its profiler replays. Preparation failures and their fixes are
preserved in the external journal.

This is a local three-shape comparison, not a new global-optimum search or
complete coverage of every supported mode. Native FP64's different timing
companion remains unexecuted; FP6, additional FP4/MX and integer pairs and
sparse GEMM still have complete-GEMM implementation or coverage gaps. The
earlier 712-case sweep already contained only Tensor Core rows, but remains
incomplete and separate from this batch.

Evidence: external experiment directory
`runs/2026-10-10T20-40-39Z-tensor-only-comparison/` contains the frozen setup,
conditional predictions, source/binary hashes, exact driver, 108 validated
results, per-round rankings, 102 captures, `tensor-audit.json` and
`traffic-audit.json`. Mixed-precision journals RUN-0012/RUN-0013 record
preparation and execution. The versioned
[plan](../experiments/gb10-gemm-shapes/plan.md#current-comparison-setup-tensor-core-gemm-only)
and [harness](../experiments/gb10-gemm-shapes/harness/README.md) define the guarded
comparison and separate native-path profiling.

### Theoretical calculations alongside GEMM, 2026-10-10

The experiment now has a versioned
[theory model](../experiments/gb10-gemm-shapes/theory-model.json) and an offline
`tensor-theory` analyzer. Future `tensor-plan` output freezes calculations for
every candidate alongside its assumptions. Applying the analyzer to the
completed Tensor Core-only cohort covered all **36 mode/shape groups and
540 existing trials**, with no GPU rerun. Original predictions and raw evidence
were preserved; this is retrospective interpretation of those measurements.

The Tensor Core compute formula is `P = 48 * R * f`, where `R` is operations
per cycle per SM for the exact arithmetic/accumulator mode and `f` is SM clock
in Hz. The separate CUDA-core context is `6144 * 2 * f`; at an assumed 2.4 GHz
it is 29.4912 TFLOPS and does not supply the Tensor Core ceiling. The analyzer
also calculates 2MNK work, encoded bytes, arithmetic intensity, nominal L2
capacity ratio, tile/padding/wave factors, ideal compute time, and a conditional
single-fetch memory roofline. It joins the saved-algorithm L2 evidence separately.

No GB10 per-mode `R` ceiling is established by this addition. Default per-mode
capacities remain unresolved; sensitivity scenarios are explicitly assumptions,
not precision-specific hardware specifications. At 48 SMs and an assumed
2.4 GHz, the scenarios are:

| Assumed dense operations/cycle/SM | Conditional teraops/s |
| ---: | ---: |
| 256 | 29.4912 |
| 512 | 58.9824 |
| 1024 | 117.9648 |
| 2048 | 235.9296 |
| 4096 | 471.8592 |

For a worked BF16 example at **1024×1536×1024**, useful work is
3,221,225,472 operations, nominal encoded storage including scalar descriptors
is 11,534,344 bytes, and intensity is **279.2725 FLOPs/byte**. Choosing the
illustrative R=1024 scenario gives 117.9648 TFLOPS, 27.3067 µs ideal compute
time and a memory ridge of 432.1055 FLOPs/byte at the advertised 273 GB/s.
The 128×256, one-block-per-SM model gives 48 blocks and one full wave;
128×128 gives 96 blocks and two full waves. Both are conditional tile models.

Measured BF16 throughput was **89.18 ± 0.66 TFLOPS**, about 75.6% of that
assumed compute rate, not a measured hardware-utilization percentage. The
nominal single-fetch DRAM scenario gives only 76.24 TFLOPS, below measurement,
because it is not an upper bound on the warm repeated-operand workload.
Separate Nsight evidence gives about 72.8 operations per L2 byte; sustainable
L2 bandwidth remains unmeasured, so no L2 roofline is asserted.

The release build, offline analysis, future-plan generation and explicit-rate
override checks passed. Invalid zero bandwidth was rejected before output.
Evidence is archived under
`runs/2026-10-10T20-58-07Z-tensor-theory-analysis/`, with the model, source/binary
hashes, exact driver, original user-provided note, per-group `theory.json`,
prepared future plan and verification records. Journal RUN-0014 records this
analysis; no new throughput or hardware-peak measurement is claimed.

### Paired BF16/FP32 outputs and shape confirmation, 2026-10-10

This follow-up addresses the output-format gap in the earlier summary: its
common-shape rows used FP32 output, whereas the Oct 6 square results used
BF16 output. The new cohort measures both outputs with matched inputs,
accumulation, scaling, shape and timing rules. It is part of
`GB10-GEMM-SHAPES-001`; historical rates remain separate.

**Coverage and preparation.** The harness probed 22 arithmetic/output rows at
two shapes each. Twenty rows passed four exhaustive small correctness cases
each and a separate native Tensor Core capture: eight BF16/FP32-output pairs,
TF32/FP32 output, FP16/FP32 accumulation/output, native FP16 accumulation/output
and signed INT8/INT32 output. All eight output pairs accumulate in FP32.
FP32 output is storage precision, not full-FP32 multiplication.

The first preparation stopped before performance timing. It had completed
72 small correctness cases when TF32/BF16-output execution rejected all 22
candidate variants for nonfinite results. Descriptor heuristics had exposed
that combination despite its being outside the documented cuBLASLt contract.
FP16 inputs with FP32 accumulation/BF16 output also lack that contract and
returned no route. The corrected harness checks the documented combinations
before execution, preserves both exclusions, and keeps all numerical
thresholds unchanged. A focused regression test and an injected full-FP32
queue rejection passed. The fresh preparation then passed all **80 exhaustive
checks and 20 native captures**. This does not establish a library defect for
a supported combination or prohibit a separate conversion kernel.

**Frozen search and confirmation.** Discovery compared eight shapes for each
of 19 lower-precision rows: 1024×N×1024 with N=1280/1536/1792, 1536³,
1024×1536×4096, 4096³, 6144³ and 8192³. TF32 used only the three small
rectangles. This produced **155 groups, 465 cases and 2325 trials**. Confirmation
used the union of each paired output's top two discovery shapes and its frozen
prediction, testing both outputs at that union. The four companion rows used
their own top two plus prediction. Its **51 groups, 153 cases and 765 trials**
are fresh measurements with fresh tuning; they are not pooled with discovery.
All performance cases passed validation. The top summary reports confirmation
means and retains all shapes within 2% of the highest mean plus any round
winners. No unrestricted best-shape or equal-accuracy claim follows.

Both phases use three rounds of five trials, deterministic signed source
inputs for floating rows and bounded [-7,7] integers, alpha=1/beta=0,
64 MiB workspace, 32 requested library heuristics and the existing legal
split-K candidates. Each case has 100 warmups and an untimed CUDA graph replay.
Trials contain 1000 GEMMs when every dimension is at most 3072 and 100 otherwise.
Thus graph batch length differs across shape classes, but matches within each
output pair. CUDA event timing includes GEMM workspace/reductions; encoding,
allocation, tuning, validation and profiling are excluded. Cache is not flushed.
Family/output order rotates. The three-step shape rotation leaves the order
unchanged for three-shape confirmation lists; exact queues are archived.
Large cases check 256 reference outputs and finiteness of every output;
small preflight cases use exhaustive references. Different output formats and
arithmetic rows retain their existing numerical criteria.
Across discovery and confirmation, tuning recorded 6816 accepted and 111
rejected candidate attempts (repeated attempts, not distinct algorithms).
The rejected outputs were finite: 48 BF16/BF16-output, 24 BF16/FP32-output and
39 FP16/FP32-output attempts exceeded the unchanged numerical criteria.
All 618 selected configurations passed before and after timing. Rejected
candidates remain in the raw records and do not contribute ranking trials.
Another 285 candidate attempts were excluded before launch because their
nonzero descriptor flags lacked the required Tensor Core bits. This flag filter
does not replace the separate native-counter verification of selected kernels.

**Effect of output format at matched shapes.** The confirmation contains
20 matched shape/output pairs. The ratios below compare means for the same
inputs, scaling and shape; they are descriptive, not significance tests.

| Inputs/scaling and matched shape | BF16-output mean relative to FP32-output mean |
| --- | ---: |
| BF16, 1024×1536×4096 | +11.35% |
| Scalar FP8, 8192³, range across three ordered input pairs | +4.39% to +5.29% |
| MXFP8, 1024×1536×4096, range across three ordered input pairs | +3.68% to +4.70% |
| NVFP4, 1024×1536×4096 | +6.56% |
| NVFP4, 8192³ | +13.72% |
| Scalar FP8, 1024×1536×4096, range across three ordered input pairs | −3.18% to −1.72% |

Smaller output storage does not guarantee higher throughput. Each output is
tuned independently; available algorithms, tiles, reductions, cache behavior
and numerical acceptance can change. The measurements do not isolate a pure
store-bandwidth effect. The BF16/FP32-output, NVFP4/BF16-output and
FP16/FP32-output leading groups also retain round reversals, as listed in the
summary. Automatic clocks and observed variability limit small-difference claims.

**What the theoretical proposal predicted.** Before timing, the plan froze
work, nominal bytes, intensity and conditional tile/rate scenarios for all
155 candidates. The retained full-wave/18-MiB hypothesis predicts 1536³ for
BF16 and both FP16 rows, 1024×1536×4096 for FP8/MXFP8/NVFP4/INT8, and
1024×1536×1024 for TF32. It assumes 128×256 TF32 tiles or 128×128 otherwise,
one block per SM, then chooses the largest useful work fitting its storage
filter. Prior results informed the candidate list; this is not a blind model.

The prediction has the highest confirmation mean in **9 of 20 rows**:
TF32, six MXFP8 rows and two NVFP4 rows, including NVFP4/BF16's tie. It fails
for BF16 (predicted 1536³ is 9.51–10.02% below the best mean), FP16
(3.38–7.67% below), scalar FP8 (5.29–12.91% below), and INT8 (7.72% below).
These failures are preserved, rather than revising the prediction after timing.

For example, BF16 at 1024×1536×4096 performs **12,884,901,888 useful FLOPs**.
Its nominal footprint is 23 MiB+8 bytes with BF16 output or 26 MiB+8 with
FP32 output; the latter gives **472.62 FLOPs/byte**. Both fail the 18-MiB
selection filter but lead their pooled BF16 rankings. A rigid cache-fit cutoff
therefore misses useful candidates. As in the earlier worked example, these
are nominal storage calculations, not actual traffic or cache-residency proof.
The 48 SMs constrain possible scheduling waves; actual selected kernels and
memory behavior are required to explain a ranking. GB10 per-mode Tensor Core
issue rates and sustained L2 bandwidth remain unresolved, so no verified
per-mode compute ceiling or utilization percentage is asserted.

**Native-path verification.** The driver selected 593 distinct
(mode, shape, opaque descriptor) configurations across discovery and
confirmation for separate three-launch Nsight replays. All 593 passed replay
validation and recorded positive Tensor Core counters. The final audit matched
every timed configuration to its saved descriptor and native evidence; it also
verified all 155 discovery groups, 51 confirmation groups and 20 matched output
pairs. There were zero full-FP32 cases. These are distinct saved configurations,
not necessarily distinct kernel implementations. Supporting FMA/address/store
or reduction instructions remain allowed. Profiler durations do not enter the
throughput rankings.

The six BF16/FP32-output captures at 1024×1536×4096 contain 48- or 96-block
grids, depending on the selected variant, with a shared-memory limit of one
block per SM. They record **157.54–170.18 MB of L2 requests per GEMM**, or
**75.71–81.79 useful FLOPs per L2 byte**, versus the nominal 472.62 above.
Reported L2 hit rates span 90.91–92.47%. This illustrates both algorithm-dependent
scheduling and the difference between matrix storage and actual traffic.
The diagnostic values include all captured kernels and normalized displayed
counter units; they are not a sustainable L2 bandwidth or a DRAM-byte estimate.
The traffic file joins captures to discovery groups; confirmation-only
descriptors can have no matching discovery round. Confirmation rates remain
in the separate output audit and are never inferred from profiler timing.

The complete driver exited **0 at 2026-10-10 23:29:17 UTC**. The release build,
focused output-contract regression, original 108-case cohort re-audit, invalid
queue rejection, final numerical/native/traffic audits and documentation checks
passed. No new execution failure occurred after corrected preparation;
candidate exclusions are recorded above.

**Environment and telemetry.** The frozen source is commit `e5760c0` plus the
archived experiment-harness changes, built with Rust/Cargo 1.98.1, CUDA runtime
13.0.96 and cuBLASLt 13.1.1.3 on driver 580.173.02. The queried GB10 has 48 SMs,
compute capability 12.1 and 24 MiB L2. Discovery collected 2744 telemetry samples
spanning 38–84°C, 4.98–99.53 W, 0–96% utilization and 208–2554 MHz SM clocks.
Confirmation collected 1170 samples spanning 58–82°C, 13.30–98.37 W,
0–96% utilization and 2041–2515 MHz. These ranges include initialization/idle
periods and are not per-kernel clocks. Automatic clocks and desktop graphics
remained enabled. Memory clock and power limit were unavailable, not zero.

Evidence under the external experiment root:

- `runs/2026-10-10T21-26-33Z-paired-outputs-shapes/`: stopped preparation,
  including invalid-contract descriptor exposure and rejected candidates.
- `runs/2026-10-10T21-29-35Z-paired-outputs-shapes/`: corrected source/binary
  hashes, tool versions, exact drivers, preparation, frozen design/predictions,
  raw discovery/confirmation, separate analyses, telemetry, all 593 captures,
  exported counters/SASS, `output-audit.json`, `traffic-audit.json`, and exit 0.
- Mixed-precision journals RUN-0015/RUN-0016/RUN-0017 preserve the failure,
  verified preparation and completed comparison. The versioned
  [follow-up plan](../experiments/gb10-gemm-shapes/plan.md#bf16fp32-output-and-shape-gap-declared-2026-10-10)
  and [harness](../experiments/gb10-gemm-shapes/harness/README.md) define the run.

This fills the matched BF16/FP32-output gap for eight implemented families and
adds bounded confirmation for 20 rows. It does not resume large high-precision
sweeps or complete missing FP6/additional FP4/MX/integer/sparse GEMM coverage.

### Native-format and rounding diagnostics, 2026-10-10

All **61 compiled register instruction forms passed 549 exact checks**
(three finite input patterns, three launches each, all 128 output values).
SASS plus executed Tensor Core counters establish direct requested-format
instructions for 55 forms: the 25 ordered E4M3/E5M2/E3M2/E2M3/E2M1 pairs,
their 25 MX block-32 forms, packed MXFP4 and four INT8 signedness pairs.
The four INT4 signedness pairs and binary AND/XOR forms passed through
compiler-generated INT8 IMMA sequences. They do **not** establish native
INT4 or binary instruction execution. These controls validate finite register
behavior, not arbitrary inputs, matrix loading or complete GEMM shape coverage.

The first runtime attempt stopped at E4M3×E2M1 because the probe's host encoder
put FP4 in the wrong bits of each byte. The
[PTX instruction layout](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)
requires padded E2M1 in bits 5:2 for the mixed-width forms. Correcting that
probe-only encoding, with a passing CPU regression check, made the fresh
61-form run pass unchanged exact acceptance rules. The failed attempt is
preserved and is not classified as absent hardware support.

A separate FP16 MMA rounding diagnostic used one nonzero product per dot
product, normal exactly represented FP16 operands and FP32 C=±1.5. Two
fragment-placement controls passed; all eight ±0.25/±0.75-ULP cases matched
round-toward-zero across three launches and 128 outputs each. Four cases
distinguish that result from nearest-even rounding. Nsight captured one
`HMMA.16816.F32` instruction. This is evidence for these finite cases and
supports accumulation sensitivity as a numerical concern; it does not prove
the exact reduction sequence of every cuBLAS kernel or a general rounding
contract. PTX leaves this mode's accumulation order and rounding unspecified.

Evidence: `runs/2026-10-10T11-49-24Z-native-coverage/` preserves the failed
padding attempt; `runs/2026-10-10T14-06-06Z-native-padding-corrected/` contains
all exact checks, native counter/SASS audit and the corrected source;
`runs/2026-10-10T14-07-10Z-mma-rounding-executed/` contains the rounding
inputs, output bits and separate capture. All paths are under the experiment's
external evidence root; append-only journals link the attempts chronologically.

## Nsight measurements

Both profilers worked in temporary containers on Sep 28. Systems required
`--cap-add=PERFMON` for GPU metrics; Compute required `--cap-add=SYS_ADMIN`.
Host policy stayed at `RmProfilingAdminOnly=1`. Containers used `--gpus all`,
networking disabled, read-only CUDA/Nsight mounts and writable artifact output.
All temporary containers stopped after the runs. Profiling remains optional.

Each Compute capture contains three measured kernels, with nine replay passes
per NVFP4 kernel and ten per FP32 kernel. These percentages describe the separate
Compute executions, not the executions behind the TFLOPS table above.

| Workload | Tensor pipeline activity | FMA pipeline activity | Achieved occupancy |
| --- | ---: | ---: | ---: |
| NVFP4 registers | 98.627 ± 0.005% | Not collected | 37.64% |
| NVFP4 cuBLASLt 4096³ | 57.134 ± 0.736% | Not collected | 22.35% |
| FP32 registers | 0% | 95.090 ± 0.004% | 50.22% |
| FP32 cuBLASLt 4096³ | 0% | 56.683 ± 0.161% | 16.17% |

Activity metrics are `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`
and `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed`. Occupancy uses
`sm__warps_active.avg.pct_of_peak_sustained_active`. High activity is not directly
a percentage of advertised TFLOPS or proof of the remaining performance headroom.
These September captures did not cover BF16/FP8. The October experiment's
native-path probes provide separate instruction evidence for those modes.

Systems sampled device-wide GPU metrics at 1,000 Hz and traced 900 arithmetic
kernels per workload. Its sample means include gaps between trials:

| Workload | GPU window | Sampled Tensor Active | Sampled SMs Active |
| --- | ---: | ---: | ---: |
| NVFP4 registers | 0.515 s | 98.89% | 99.84% |
| NVFP4 cuBLASLt | 0.433 s | 62.87% | 86.52% |
| FP32 registers | 0.964 s | 0.00% | 99.02% |
| FP32 cuBLASLt | 8.209 s | 0.00% | 98.81% |

All four Systems reports contain **"Not all CUDA events might have been
collected."** The expected kernel counts are present, but complete event coverage
remains unresolved. Unified Memory tracing is unsupported in this configuration.
cuBLASLt metric samples have occasional intervals up to about 2.57 ms, so sample
means are not exact time-weighted utilization. GPU metrics are device-wide;
desktop graphics processes were present. The initial analyzer did not inspect
these diagnostics; the later audit corrected that omission.

FP32 cuBLASLt also has 900 workspace-sized 2 KiB clears, one per GEMM. Accounting
for them resolved an initial offline analysis assertion; no GPU rerun was needed.
Other captures have no memcpy/memset activity in the measured window.

An earlier four-round paired comparison tested Systems CUDA tracing without
GPU metrics sampling: NVFP4 dense registers measured 487.397 ± 3.726 TFLOPS
with no profiler attached and 487.384 ± 3.734 with Systems attached. For 4096³
cuBLASLt the values were 327.757 ± 3.936 and 326.620 ± 2.613. The largest GEMMs
had mixed timing-change signs across pairs. These observations do not establish
the overhead of Compute replay or Systems GPU metrics sampling.

## FLOP counting and correctness

GEMM counts `2*M*N*K` useful FLOPs. Register tensor work counts
`warps * iterations * accumulators * 2*16*8*K`; scalar FP32 counts
`threads * iterations * accumulators * 2`. TFLOPS divides the count by measured
device milliseconds times `1e9`. Sparse register rates use dense-equivalent K.

Hardware counters independently confirmed:

- NVFP4 registers: **281,857,228,800 operations/launch**, exactly the formula.
- NVFP4 4096³ GEMM: **137,438,953,472 operations**, exactly `2*4096³`.
- FP32 registers: **15,728,640,000 thread FFMA instructions**, yielding
  **31,457,280,000 benchmark FLOPs**. Another 786,432 FADDs implement the checksum
  and are excluded from the arithmetic-loop FLOP count.
- FP32 cuBLASLt: **137,556,393,984 executed FP32 operations**, slightly above
  useful GEMM work because of additional arithmetic instructions.

All three selected kernels per workload agree on counts. All target correctness
checks passed. GEMM checks every output for finiteness and samples numerical
agreement with CPU FP64 reference sums; this is not exhaustive large-matrix
validation. Registers check every thread's checksum for uniform inputs, including
signed/scaled probes. Changing B from 1 to 2 preserved the FLOP count and produced
the predicted checksums 2,869,216 and 5,736,416. Some widely separated scale and
initialization magnitudes fail the strict reference due to MMA rounding; the API
rejects those cases instead of accepting a throughput result.

## Power, temperature and reliability

Each result retains timestamped temperature, utilization, power and SM-clock
snapshots. GEMM samples before setup and after each trial; registers sample
before warmup and after measurement/validation. Memory-clock readings were
unavailable, not zero. Sep 28 measurements with no profiler attached recorded:

| Workload | Temperature snapshot range | Power snapshot range |
| --- | ---: | ---: |
| NVFP4 registers | 36–44 °C | 5.00–11.58 W |
| NVFP4 cuBLASLt | 37–51 °C | 5.26–39.50 W |
| FP32 registers | 40–51 °C | 13.37–49.54 W |
| FP32 cuBLASLt | 41–63 °C | 16.26–95.94 W |

These snapshots can miss short workloads and do not establish average load
power, peak temperature or TFLOPS/W. Clocks were automatic; three trials in one
session do not measure independent-run variability or thermal equilibrium.
Sep 28 NVFP4 measurements total only about 0.4–0.5 seconds of timed work per
workload. Small sample SD is not an accuracy bound.

NVFP4 cuBLASLt averaged 0.411294 ms/GEMM with no profiler attached, versus
0.498795 ms/kernel under Compute. Launch mode, timing scope, replay, caches and
clocks differ, so the roughly 21.3% difference is not a controlled estimate of
profiler overhead. Compilation, allocation, input preparation, warmup, tuning
and validation are outside event timing. Warm operands are reused without
explicit cache flushing. Register and GEMM timings include different work.

## Build and correctness follow-up, 2026-10-03

Fetching the locked Cargo dependencies resolved the earlier offline cuTile
check failure (`aho-corasick v1.1.5` was absent from the cache). With the
documented GCC include path, the all-target cuTile Cargo check and release
binary build passed. No benchmark source or dependency versions were changed.

GPU validation on GB10 passed all 16 GEMM cases: BF16, FP8, NVFP4 and FP32,
each using cuBLASLt and cuTile in both stream and graph timing. Every case used
M=N=128, K=256 and checked all 16,384 outputs against the CPU reference.
All 32 candidate validations passed. Each case used two tuning candidates,
two warmups and three three-GEMM tuning trials per candidate, followed by three
warmups and three five-GEMM measurement trials. Graph mode additionally replayed
its graph once before measurement.

All nine register modes also passed: dense and sparse BF16, FP8, NVFP4 and
MXFP4, plus dense FP32. Each used default unit operands/scales and initialization,
384 blocks, 128 threads/block, 16 chains, 700 iterations, three warmup launches
and three trials of three launches. All four checksum checks per mode passed
for every one of the 49,152 threads; no local or shared memory was reported.
This was one short correctness sweep. Its rates are preliminary and do not
extend the performance comparisons above. Temperature, utilization, power and
SM clocks were recorded; memory clocks remained unavailable. GPU access required
execution outside the sandbox. Git metadata remained empty outside the sandbox
as well, so change-specific review and branch membership remain unverified.

## Environment, reproduction and evidence

The latest cohorts used DGX Spark / NVIDIA GB10, SM12.1, 48 SMs, 24 MiB L2,
driver 580.173.02, CUDA runtime 13.0.96, cuBLASLt 13.1.1.3, Rust/Cargo 1.98.1,
Nsight Systems 2025.3.2 and Compute 2025.3.1. Register PTX 9.0/sm_121a is loaded
through CUDA Driver JIT. cuTile is pinned to
`cc720f182f38bf46527753caa340e78d6d5fa3cc`, using isolated tileiras/ptxas 13.4.92.
Earlier runs retain their specific toolchains in the archived manifests.
The September and Oct 3 runs had no usable Git revision; source snapshots,
Cargo.lock and binary SHA-256 hashes identify those measured builds. The Oct 6
shape comparison records its Git revision above as well as the source and binary
evidence.

See [GEMM usage](benchmarking.md), [register usage](register-ceiling.md) and
[profiler commands](profiling.md). Exact historical commands, UTC timestamps,
exit states, inputs, launch settings, raw trials and diagnostics remain in:

| Evidence | External archive |
| --- | --- |
| Oct 9 UTC PR #1 validation: release/cuTile build checks, 14 exhaustive GPU correctness cases and expected cuTile rejection; 42 short trials are not performance rankings (mixed RUN-0009) | `/home/coral/inference-artifacts/flops-ceiling/2026-10-09T22-33-17Z-pr-merge-validation` |
| PR review follow-up: report-data audits, documentation checks and squash-merge records | `/home/coral/inference-artifacts/flops-ceiling/2026-10-09T23-29-24Z-pr-squash-merge-followup` |
| Oct 8 UTC explicit TF32 implementation, small correctness checks, large-shape comparison, recovered host audit and raw telemetry | `/home/coral/inference-artifacts/flops-ceiling/2026-10-08T23-01-58Z-tf32-comparison` |
| Oct 8 UTC smaller FP32/TF32 shapes, separately declared 1000-GEMM batches and raw telemetry | `/home/coral/inference-artifacts/flops-ceiling/2026-10-08T23-30-22Z-tf32-small-shapes` |
| TF32 implementation, protocols, rounds, failures/recovery and result analysis journals | `/home/coral/inference-artifacts/flops-ceiling/journals/dgx-spark/tf32` |
| Oct 7 CPU-only analysis of the 3072³ deficit: saved candidate tuning times, latency and post-trial clocks, RUN-0011 | `/home/coral/inference-artifacts/flops-ceiling/2026-10-07T22-28-46Z-fp32-3072-explanation` |
| Oct 7 FP32 candidate-shape measurements: predeclared protocol, commands, 80 trials, telemetry, Rust audit and decoded algorithms | `/home/coral/inference-artifacts/flops-ceiling/2026-10-07T22-13-14Z-fp32-candidate-shapes` |
| Oct 7 FP32 protocol, four rounds and measured analysis, RUN-0005–RUN-0010 | `/home/coral/inference-artifacts/flops-ceiling/journals/dgx-spark/fp32` |
| Oct 7 FP32 theoretical shape analysis: reproducible Rust calculator, model output and environment; no new GPU run | `/home/coral/inference-artifacts/flops-ceiling/2026-10-07T21-48-23Z-fp32-shape-theory` |
| Oct 7 detailed theoretical derivation and assumptions, FP32 RUN-0004 | `/home/coral/inference-artifacts/flops-ceiling/journals/dgx-spark/fp32/2026-10-07T21-48-23Z-fp32-shape-theory.md` |
| Oct 6 cuBLASLt shape comparison: protocol, exact commands, source snapshot, raw results, telemetry and Rust analysis | `/home/coral/inference-artifacts/flops-ceiling/2026-10-06T00-30-20Z-cublaslt-shape-sweep` |
| Oct 6 per-precision round journals, each RUN-0001–RUN-0003 | `/home/coral/inference-artifacts/flops-ceiling/journals/dgx-spark/{bf16,fp8,nvfp4,fp32}` |
| Oct 3 build recovery and GPU correctness sweep: commands, logs, source snapshot and raw results | `/home/coral/inference-artifacts/flops-ceiling/2026-10-03T18-19-45Z-review-recovery` |
| Review follow-ups and Oct 6 protocol, metadata-helper recovery and analysis journals | `/home/coral/inference-artifacts/flops-ceiling/journals/dgx-spark/mixed` |
| Archived journals, imported reports, research notes and repository-local output | `/home/coral/inference-artifacts/flops-ceiling/2026-09-29T21-59-16Z-report-consolidation` |
| Sep 28 counter captures, baselines and raw reports | `/home/coral/inference-artifacts/flops-ceiling/2026-09-28T22-02-50Z-container-nsight` |
| BF16/FP8/FP32 extension and cuTile follow-up | `/home/coral/inference-artifacts/flops-ceiling/2026-09-27T23-26-46Z-dtype-extension` |
| Paired Systems tracing comparison | `/home/coral/inference-artifacts/flops-ceiling/2026-09-27T23-02-33Z-nsight-comparison` |
| Longer NVFP4 register rerun | `/home/coral/inference-artifacts/flops-ceiling/2026-09-27T22-55-59Z-nvfp4-rerun` |
| Initial cuTile and cuBLASLt library comparisons | `/home/coral/inference-artifacts/flops-ceiling/2026-09-27T19-25-39Z-rust-library` |

The consolidation archive preserves original paths and checksums in
`migration-manifest.json`; no GPU experiments were rerun to prepare this report.
Imported inference estimates are historical references, not this library's TFLOPS
measurements. Update this report as conclusions change and retain detailed attempts outside Git.

The register methodology credits [secYOUre/nvfp4bench](https://github.com/secYOUre/nvfp4bench),
particularly its [peak MMA kernel](https://github.com/secYOUre/nvfp4bench/blob/main/src/peak_mma.cu).
Related packed-FP4 UE8M0 results must not be silently equated with our NVFP4
UE4M3 scaling. Attribution remains in [the specification](SPEC.md).
Metric interpretation follows NVIDIA's [Compute guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
and [Systems GPU metrics guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics).

## Shared package extraction verification (2026-10-11)

`GB10-GEMM-SHAPES-001` now consumes the public `flops_ceiling::gemm` API through
Cargo. The package CLI and experiment use one execution engine. Backward
compatibility was not required; the former GEMM API and duplicate implementations
were removed. Historical performance cohorts above retain their frozen source.
This verification does **not** establish new performance winners.

- All 20 paired-output arithmetic rows passed 80 exhaustive small correctness
  cases: 128×128×256 and 128×256×512, ordinary and edge inputs. Encoded A/B bytes,
  scales, decoded values, quantization errors and sampled/exhaustive CPU references
  matched the frozen generator in all 80 cases. The migrated experiment driver
  independently completed its corresponding 80-case preparation.
- The API passed 20 saved-descriptor replays and 20 diagnostic graph measurements
  (three trials each), and rejected 20 deliberately mismatched library identities.
  Numerical inspection, explicit shape transfer and one small FP64 correctness
  case also passed.
- Full FP32 and TF32 passed graph and stream CLI checks. BF16, FP32, FP8 and
  NVFP4 cuTile presets passed bounded checks. A final NVFP4 check verified the
  resource-drop ordering adjustment. The owned cubin execution API completed
  the existing 30-launch rounding diagnostic.
- A one-shape BF16 integration cohort passed the experiment's three-round,
  five-trial audit. Shared theory processed 36 historical mode/shape groups.
  Nsight saved replay succeeded across container library mount paths; the three
  captured BF16 launches each recorded 2,048 Tensor Core instructions, and the
  shared CSV exporter retained all three kernels.
- Default and cuTile builds, existing regression checks, Rust documentation and
  changed Markdown link checks passed. Initial compile failures from the removed
  example API and remaining output-inventory internals were fixed. The optional
  cuTile dependency's `stddef.h` lookup failure was resolved with the documented
  compiler include override. No GPU execution or numerical validation failed.

Evidence, commands, source snapshots, build failures and successful checks are
preserved at
[the extraction verification run](/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes/runs/2026-10-11T09-15-16Z-package-extraction/).
Hardware/software remained GB10, driver 580.173.02, CUDA runtime 13.0.96,
cuBLASLt 13.1.1.3 and Rust 1.98.1. No large high-precision sweep was run.

## Shared workflow verification (2026-10-11)

`GB10-GEMM-SHAPES-001` now uses package APIs for process/telemetry ownership,
Nsight capture/export, cohort auditing, saved-selection evidence coverage,
statistics and encoded storage calculations. Study policies remain in the
experiment. See the [implemented boundary](reusable-gemm-design.md#shared-workflow).

- Re-audited all 618 paired-output cases (3,090 trials, 593 profiled selections)
  and the 108-case Tensor Core cohort (540 trials, 102 profiled selections).
  Paired-output numerical report fields and rankings match the frozen report
  within floating-point comparison tolerance, allowing ordering and the earlier
  generic wording change from “GB10 peak” to “hardware peak”.
- Shared footprint calculations match all 80 archived small preparation cases;
  current encoder allocation lengths agree. One BF16 128×128×256 cohort passed
  three rounds/five trials, numerical validation and the shared timing audit.
- One saved BF16 selection passed a three-launch Nsight capture, details/SASS
  export and positive Tensor Core counter coverage. The existing rounding
  diagnostic compiled and completed its 30 launches through shared tool execution.
  Expected failure controls verified tool spawn/nonzero-exit recording, invalid
  rate/counter rejection and unsupported/overflowing storage rejection. Telemetry
  controls verified missing values remain unavailable and monitors are reaped.
- Default, optional cuTile and harness builds, the existing Cargo doctest and
  formatting checks passed. Two API-integration compile errors were fixed. An
  initial report comparison rejected the known wording change above; the corrected
  verifier retained comparison of every numerical field. No GPU run failed.

This verifies consolidation, not new best-shape results. Exact commands, source,
failures and results are preserved in the
[workflow verification run](/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes/runs/2026-10-11T20-00-10Z-workflow-consolidation/).
The hardware/software versions match the extraction verification above.
