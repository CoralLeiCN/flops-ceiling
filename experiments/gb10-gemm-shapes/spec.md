# Experiment specification: GB10 GEMM shapes

Experiment ID: `GB10-GEMM-SHAPES-001`.
Maintained design and coverage requirements; execution status is in the plan.
Purpose: answer the questions in [intent.md](intent.md) through one experiment.
The measurement procedure is maintained in [plan.md](plan.md).

This specification develops the technical approach to the user's stated intent.
Agent-proposed hypotheses and controls develop that purpose; they are not
additional user goals. The plan records which have run or remain proposals.

## Required answers and evidence

| Question | Required evidence |
| --- | --- |
| What hardware does GB10 provide? | Sourced SM/CUDA-core counts and Tensor Core capabilities; queried device/cache/resource properties; calculations labeled as derived |
| Which shape does the hardware model predict will perform best? | Per-mode shape proposal recorded before performance tuning/measurement, with derivation, assumptions and comparison against measured rankings |
| How does output shape use the SMs? | Actual algorithm/tile/grid information, fixed-K M/N comparisons, residency/scheduling observations where available |
| How does K affect performance? | Fixed-output K comparisons, split-K choices, latency and memory/pipeline evidence |
| Does aspect ratio matter at equal useful work? | Equal M×N and K with different M/N ratios, matched arithmetic and timing conditions |
| Which shapes perform best, and why? | Repeated per-mode rankings, confirmation and diagnostic evidence; remaining causal uncertainty stated explicitly |

## Hardware-based shape proposal

The current approach must use arithmetic intensity and compute-to-bandwidth
balance to guide measurements. The user excluded further large-shape sweeps
for full FP32, TF32 and FP64 on 2026-10-10. Existing large-case evidence remains
valid within its recorded scope. The earlier wave/cache-only prediction below
is retained as a historical hypothesis, not the current selection rule.

For dense GEMM with beta=0, useful work is `F = 2MNK`. A first, optimistic
traffic estimate is `Q_min = s_A MK + s_B KN + s_D MN + Q_scales`, where `s`
is encoded bytes per element and scale storage includes padding. This assumes
each input is fetched once and the output written once. It excludes redundant
tile loads, workspace/reductions, write policies and cache effects. Arithmetic
intensity is `I = F/Q` in FLOPs/byte (operations/byte for integer rows). Compare
it with the hardware balance `I_ridge = P/B`, using FLOP/s and bytes/s in
consistent units. The simple roofline is `min(P, B*I)`. TFLOPS divided by GB/s
must be multiplied by 1000 to obtain FLOPs/byte.

NVIDIA publishes [273 GB/s of memory bandwidth](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).
That is an advertised memory ceiling, not a measured sustainable bandwidth or
an L2 bandwidth. Separate the optimistic compulsory-memory model from a tiled
L2-traffic model and actual profiler bytes. Warm repeated operands can remain
in the queried 24 MiB L2; therefore `B_DRAM * F/Q_min` is not an upper bound
for the existing warm-cache workload. L2 traffic and hit rate are available
on this host; unexposed DRAM counters remain unavailable. Use measured traffic
at the named hierarchy level, and sum any reduction kernels before interpreting
intensity. The allocated 64 MiB workspace cap is not automatically traffic.

### Calculations accompanying each GEMM test

[theory-model.json](theory-model.json) supplies the harness's explicit assumptions.
Shape plans freeze the model and per-candidate calculations before timing;
`tensor-theory` joins them to existing validated results.
Applying a model after measurement is labeled retrospective interpretation,
not a replacement for the original prediction.

For arithmetic mode `d`, use `P_d = S * R_d * f`, where `S=48` SMs,
`R_d` is dense useful arithmetic operations per cycle per SM for the exact input,
accumulator and scaling mode, and `f` is SM clock in Hz. An FMA counts as two
operations. In convenient units, `P_d[teraops/s] = 48 * R_d * f[GHz] / 1000`.
An MMA instruction's tile gives operations **per instruction**, not its issue
rate; it cannot establish `R_d` without throughput evidence. The conditional
192 Tensor Core count likewise does not establish `R_d`. Full FP32's
`6144 * 2 * f` calculation is explanatory context outside the Tensor Core rows.

The default clock is explicitly assumed to be 2.4 GHz. No per-mode GB10
`R_d` ceiling has been established here, so the default leaves it unresolved.
It evaluates illustrative rates 256/512/1024/2048/4096 operations/cycle/SM
without assigning them to precisions. These imply 29.4912/58.9824/117.9648/
235.9296/471.8592 teraops/s at that clock. An exact mode-name override must
record its rate and source/assumption basis; its result remains conditional.
Do not transfer accumulator-dependent RTX GB202 rates to GB10 or substitute
the Spark specification's sparse FP4 marketing peak for a dense per-mode peak.

For each shape record `F=2MNK`, encoded/padded bytes `Q`, `I=F/Q`, `Q/L2`,
ideal compute time `F/P_d`, single-fetch memory time `Q/B`, ridge `P_d/B`, and
the conditional cold single-fetch roofline `min(P_d, B*I)`. Use measured L2
requests for a separate `I_L2`; L2 bandwidth is unresolved, so no L2 roofline
is asserted. The warm repeated-operand benchmark may exceed the single-fetch
DRAM scenario. Measured/assumed-compute ratios are labeled scenario ratios,
not hardware utilization, and are never clamped to 100%.

For a conventional split-K=1 kernel with assumed tile `T_M×T_N×T_K`, let
`B_tiles=ceil(M/T_M)*ceil(N/T_N)` and `W=ceil(B_tiles/(48*r))` for `r` resident
blocks/SM. Record wave efficiency `B_tiles/(48*r*W)`, output-tile efficiency
`MN/(ceil(M/T_M)*T_M*ceil(N/T_N)*T_N)`, and K efficiency
`K/(ceil(K/T_K)*T_K)`. Their product is a conditional useful-compute fraction
under uniform full-tile work, not measured occupancy or a complete predictor.
Actual grid, residency, split-K, padding and cache evidence must check those
assumptions before explaining a ranking. The default two tile scenarios
retain the earlier 128×256 and 128×128 proposals, with K tile 32 and r=1.

This extends the [NVIDIA tiling/wave model](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
with the queried GB10 resources and the
[published Spark bandwidth](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).
It does not turn the generic pasted example or another chip's specifications
into a GB10 capability measurement.

### Shape selection and preserved predictions

The revised selection proposal is to find the smallest aligned shapes near a
compute/memory knee that also provide enough output tiles for 48 SMs. Compare
nearby wave boundaries and cache footprints, then test the assumptions with
saved-algorithm Nsight captures. A ridge crossing predicts a change in likely
bottleneck, not a unique optimum. A larger K can improve intensity while also
lengthening accumulation or causing extra traffic. Report latency separately
from throughput; larger work does not imply lower TFLOPS.

For each arithmetic mode, nominate a best M×N×K within the declared search
bounds before new performance tuning or measurement. Show how the 48 SMs and
the relevant execution resources inform that choice. State assumed tile
geometry, resident blocks per SM, split-K, alignment, K-depth and memory
footprint. If those assumptions leave candidates tied, record a tied set and
the unresolved factor rather than inventing a unique prediction.

Keep the original prediction and any historical results used to form it visible.
Compare it with the best measured shape and confirmation results, including
the throughput gap and whether the assumed kernel configuration occurred.
A revised explanation after measurement is not a successful prior prediction.

The initial execution used the following **conditional model proposal**, frozen
in [predictions.json](predictions.json) before performance tuning. Assume one
resident block per SM, split-K=1, and output tiles of 128×256 for full FP32/TF32
or 128×128 for the other eligible modes. Require exact tile multiples and a
block count divisible by 48. Among candidates whose encoded A+B+D+scale storage
fits within 18 MiB (75% of the queried 24 MiB L2, plus scalar descriptors),
choose the greatest useful work `2MNK`; retain ties. The 75% margin and tile
choices are modeling assumptions, not measured residency or cache guarantees.
Workspace is excluded from that filter and must be assessed after selection.

This proposes 1536³ for BF16 and FP16; 1024×1536×4096 and its M/N swap for
FP8, MXFP8, NVFP4 and INT8; and 1536×1024×1024 and its M/N swap for TF32 and
full FP32. The existing TF32/FP32 results influenced the small rectangular
controls; these are not blind predictions. The model does not forecast an
absolute rate. CUDA-core count constrains the full FP32 compute bound, while
Tensor Core instruction rates remain separate. This tests whether wave alignment
and warm-cache reuse suffice to predict the winner; failure is a valid outcome.

## Coverage

### BF16 and FP32 output comparison

Report BF16 and FP32 output separately for the same Tensor Core input/scaling
mode with FP32 accumulation. This extends the comparison's output coverage;
FP32 output does not authorize a full-FP32 CUDA-core row. Query both outputs
for the ten existing FP32-accumulating floating modes, recording unsupported
library configurations explicitly. Keep native FP16-accumulation/FP16-output
and signed INT8/INT32-output as named companion rows.

Eligibility also enforces the CUDA 13.0
[cuBLASLt datatype contract](https://docs.nvidia.com/cuda/archive/13.0.2/cublas/index.html#cublasltmatmul).
FAST_TF32 requires FP32 C/D; FP16 inputs with FP32 accumulation permit FP16
or FP32 C/D, not BF16. Record the BF16-output alternatives as unsupported
library contracts even if heuristics return candidates. Check this contract
before execution. Numerical thresholds are unchanged.

The bounded search in the plan compares nearby scheduling waves, cache footprints,
a longer-K rectangle and the earlier square controls.
Changing output size changes traffic, cache footprint and available algorithms;
do not describe a tuned output comparison as an isolated store-bandwidth effect.
Generate theory for every candidate before timing. Keep the conditional
full-wave/18-MiB prediction as a testable hypothesis and preserve its failures.
Use fresh matched trials for both outputs, not pooled historical timings.

The target is this host's DGX Spark / GB10. The comparison setup includes only
data types whose GEMM multiply-accumulate uses Tensor Cores, including integer
and scaled variants. This is the user's meaning of “all the Tensor Cores”; it
does not add a requirement to prove simultaneous utilization of every physical
Tensor Core. Full FP32 PEDANTIC uses CUDA-core arithmetic and is excluded from
this setup. Preserve its existing diagnostic evidence separately; do not append
a full-FP32 phase to new Tensor Core comparisons. TF32 remains eligible despite
using FP32 storage, because its matrix arithmetic uses Tensor Cores.

Eligibility concerns the matrix arithmetic. Address calculations, loads/stores,
conversions, epilogues and split-K reductions may use ordinary GPU instructions.
Their presence does not make a Tensor Core GEMM a full-FP32 CUDA-core GEMM.
Require validated complete GEMM plus native instruction/counter evidence;
neither the storage datatype nor `compute != FP32_PEDANTIC` proves eligibility.
Keep accumulator, output, scaling, sparsity and backend explicit. Compare shapes
within each row and compare datatype throughput only at matched shapes/settings,
without treating different numerical precision as identical accuracy. Integer
rates remain TOPS, floating rates TFLOPS. Dense, structured-sparse, binary and
different-backend comparisons remain distinct result groups within the experiment.

The following is a capability checklist, **not a support claim**. Enumerate
legal A/B pairs, accumulator variants, scale formats/block sizes and sparsity
against the installed toolchain and device. A native instruction must be
distinguished from emulation, scalar execution and unsupported library layouts.

| Family | Variants requiring coverage evidence |
| --- | --- |
| TF32 | FP32 storage, TF32 multiplication, FP32 accumulation |
| FP16 / BF16 | Supported accumulator/output combinations, including native FP16 accumulation |
| FP8 | E4M3/E5M2, legal ordered A/B pairs and accumulator variants |
| FP6 / unscaled FP4 | E2M3/E3M2/E2M1 and legal mixed low-bit pairs |
| Scaled floating point | MXFP8/MXFP6/MXFP4/NVFP4; distinct scale/block layouts and legal pairs |
| INT8 / UINT8 | Signed, unsigned and mixed pairs with INT32 accumulation |
| INT4 / UINT4 | Direct native width versus compiler widening |
| Binary | AND/XOR-popcount semantics and native versus lowered execution |
| FP64 | Specific DMMA attribution plus separately validated complete-GEMM timing |

Current observations are maintained in [capabilities.json](capabilities.json)
and the [results report](../../docs/final-report.md#hardware-inventory-and-native-arithmetic);
package implementation status is defined in [SPEC.md](../../docs/SPEC.md).

Each registry entry records hardware evidence, library exposure, backend/layout,
implementation status and probe outcome. Classify unsupported modes with
evidence, and keep implementation gaps or unresolved support separate. A
failed cuBLAS heuristic search does not prove absence of hardware support.
The experiment cannot claim all-mode measurement coverage while supported
rows lack a validated complete GEMM implementation.

## Measurement contract

- Compare shapes within a fixed arithmetic/scale/output/backend/sparsity row.
  Use common shape and timing rules across rows; disclose necessary differences.
- Validate correctness before tuning and after measurement. Use exact integer
  references, numerical floating-point references, and format-specific scale
  and sparse-metadata checks. No silent datatype substitution or fallback.
- Separate setup, encoding, transfers, allocation, tuning, graph construction
  and validation from timed GEMM. Record warmup and repetition boundaries.
- Record useful operations, latency, variability and supported telemetry.
  Floating rates use TFLOPS, integer rates TOPS; sparse dense-equivalent and
  binary conventions must be explicitly labeled.
- Preserve source/toolchain, exact commands, run order, failed attempts and raw
  evidence. Record cache conditions and hardware settings. Profile separately
  from the runs used for performance rankings.

The plan sets the bounded shape matrix, repetition counts, confirmation rule
and diagnostic selection. Capability discovery freezes the eligible row list
and run count before timing; it does not create a second experiment.

## Boundary with the reusable package

The harness consumes public `flops-ceiling` APIs through Cargo. The
[shared design](../../docs/reusable-gemm-design.md) defines ownership of execution,
encoding, timing, replay, process/profiler handling and shared analysis. The study
owns research questions, cohorts, shapes, numerical/timing policy, confirmation
rules and interpretation; its protocol is not a package default.

Use current package records for saved replay and preserve historical artifacts
with their frozen implementation. Backward compatibility was not required.
Version study documents/source here and package behavior under `docs/`.

## Completion and outputs

Produce one synthesis answering the intent's questions: hardware inventory,
mode coverage, hardware-based shape predictions versus best tested
square/rectangular shapes with variability, and an explanation supported by
kernel/profiler evidence. Explicitly list unresolved
support or causal questions rather than claiming they were answered.

Consolidate comparisons that test the same question under one description of
their shared setup. Keep any different arithmetic, output, backend, timing,
cache conditions and repetitions explicit, and retain original evidence links.
A shared description does not authorize pooling trials or treating a cancelled
queue as executed. Future expansion remains a proposal until incorporated into
the plan before execution.

Publish findings only in the [maintained results report](../../docs/final-report.md).
The [workspace index](README.md) identifies the external archive; [AGENTS.md](AGENTS.md)
defines provenance and append-only journal requirements.
