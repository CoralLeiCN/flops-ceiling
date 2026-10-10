# Experiment specification: GB10 GEMM shapes

Experiment ID: `GB10-GEMM-SHAPES-001`.
Status: prospective requirements; not a description of implemented package APIs.
Purpose: answer the questions in [intent.md](intent.md) through one experiment.
The measurement procedure is maintained in [plan.md](plan.md).

This specification develops the technical approach to the user's stated intent.
The diagnostic questions and controls below are design proposals, not additional
user-stated goals. Keep technical elaboration here and execution steps in the plan.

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

For full FP32, the conditional compute bound is `6144 * 2 * SM_clock_Hz`
for one FMA per CUDA core per cycle. Tensor Core and FP64 rates require their
own native instruction evidence and rate assumptions. Historical register
throughput can calibrate a provisional roofline, with its date, workload,
precision and clock limitations stated; it is not a published hardware peak.
Do not infer every precision's rate from the conditional 192 Tensor Core count
or from the advertised sparse FP4 rate.

The revised selection proposal is to find the smallest aligned shapes near a
compute/memory knee that also provide enough output tiles for 48 SMs. Compare
nearby wave boundaries and cache footprints, then test the assumptions with
saved-algorithm Nsight captures. A ridge crossing predicts a change in likely
bottleneck, not a unique optimum. A larger K can improve intensity while also
lengthening accumulation or causing extra traffic. Report latency separately
from throughput; larger work does not imply lower TFLOPS.

Proposing a best-performing shape from GB10's SM and CUDA-core specifications,
then checking that proposal with measurements, is part of the user's intent.
The following modeling method is a design proposal.

For each arithmetic mode, nominate a best M×N×K within the declared search
bounds before new performance tuning or measurement. Show how the 48 SMs and
the relevant execution resources inform that choice. State assumed tile
geometry, resident blocks per SM, split-K, alignment, K-depth and memory
footprint. If those assumptions leave candidates tied, record a tied set and
the unresolved factor rather than inventing a unique prediction.

SM count informs work distribution; CUDA-core count informs the full FP32
compute model. Tensor Core modes need their own instruction throughput and
resource model, not a rate inferred from CUDA-core count. Counts alone do not
determine the kernel's tile size or the best K. Use the
[NVIDIA GEMM model](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
for tiling/wave reasoning, with GB10-specific assumptions made explicit.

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

| Family to resolve | Variants to inventory | Package capability at design time |
| --- | --- | --- |
| TF32 | FP32 storage, TF32 multiplication, FP32 accumulation | cuBLASLt GEMM implemented |
| FP16 | FP32 and native FP16 accumulation where supported | GEMM missing |
| BF16 | Supported accumulator/output combinations | FP32 accumulation/BF16 output implemented |
| FP8 | E4M3, E5M2, legal ordered A/B pairs and accumulator variants | E4M3×E4M3, FP32 accumulation/BF16 output implemented |
| FP6 | E2M3, E3M2 and legal mixed low-bit pairs | Missing; device/library route requires verification |
| FP4 | Unscaled E2M1 where supported | Unscaled GEMM missing |
| Scaled floating point | MXFP8, MXFP6, MXFP4, NVFP4; legal pairs and distinct scale/block layouts | NVFP4 GEMM implemented; MXFP4 register probe only |
| INT8 / UINT8 | Signed, unsigned and legal mixed pairs, INT32 accumulation | GEMM missing |
| INT4 / UINT4 | Native signed/unsigned and mixed pairs if supported | Missing; capability unresolved |
| Binary operations | Native AND/XOR-popcount forms if supported | Missing; separate operation semantics |
| FP64 Tensor Core arithmetic | Native GB10 support must be established | Unresolved; scalar/emulated FP64 does not qualify |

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

The package supplies reusable Rust APIs, CLI commands and kernels. This
experiment owns its research questions, mode registry, shape selection,
ordering, measurement driver, analysis and conclusions.

Version experiment-specific code and requirements in this workspace. If a required
capability is useful in the package, implement it as a separately identifiable
package change and document only its implemented behavior in the package spec.
For capabilities better served by a dedicated harness, use this experiment's
Rust/Cargo driver. Neither route changes the package's general purpose.

Do not represent this specification as an already supported package API or
automatically broaden package defaults because the experiment needs a mode.

## Completion and outputs

Produce one synthesis answering the intent's questions: hardware inventory,
mode coverage, hardware-based shape predictions versus best tested
square/rectangular shapes with variability, and an explanation supported by
kernel/profiler evidence. Explicitly list unresolved
support or causal questions rather than claiming they were answered.

Complete the planned phases under the same experiment ID. Preserve repeated
runs and diagnostic captures as evidence within that experiment. Close the
bounded study with its findings and limitations; any suggested expansion is
an unexecuted recommendation until incorporated into its documented scope.

Keep raw measurements, generated analysis, profiler captures and journals in
the external archive identified in [README.md](README.md). Consolidate verified
conclusions into the existing [package results report](../../docs/final-report.md),
with the experiment ID and evidence location. Do not create a competing results
report in the package. Existing benchmark results retain their original identity.
