# Experiment plan: GB10 GEMM shapes

Experiment ID: `GB10-GEMM-SHAPES-001`.
Designed on 2026-10-09; revised on 2026-10-11 (Europe/London).
**Status: the expanded sweep stopped at the user's direction after 712 cases.
The revised small roofline/wave controls, native register probes and rounding
diagnostic completed. The bounded Tensor Core-only setup also completed its
108 cases and 102 saved-configuration captures. The paired BF16/FP32-output
follow-up completed 465 discovery and 153 confirmation cases; all 593 selected
configuration replays and the final numerical/native/traffic audits passed.
Broader mode/shape coverage remains
incomplete; no
further large full-FP32, TF32 or FP64 cases are authorized by this plan.**
This is the proposed procedure for one experiment with the purpose in
[intent.md](intent.md) and technical design in [spec.md](spec.md). The following
phases belong to that experiment; batches, confirmation rounds and profiler
captures are not separate experiments. Proposed implementation prerequisites
have not been fulfilled by writing this plan.

The first measured cohort is frozen in [eligible-modes.json](eligible-modes.json):
12 validated cuBLASLt Tensor Core modes plus the full FP32 control, for **858
planned discovery results / 4,290 trials** over the 22 shapes. Completing this
cohort would fill the common-shape gap for these modes, but would not close
all-mode coverage. Other native formats,
sparse GEMM and unavailable library routes remain explicit implementation or
capability gaps. See [protocol.md](protocol.md) for encoding, validation and
native-path eligibility. The frozen [predictions](predictions.json) must be
retained even when they lose. No historical trial is pooled into this cohort.
The stopped attempt completed 64 cases / 320 trials, all in round 1. Do not
declare winners or proceed to confirmation from this prefix. Preserve the
failed candidate validations and resolve their discrepancy before resuming;
do not change tolerances to admit the rejected algorithms. See the
[maintained results report](../../docs/final-report.md#gb10-gemm-shapes-001-execution-2026-10-10).

## Questions and controlled comparisons

### Shared GEMM engine integration, implemented 2026-10-11

Both consumers now use the package's public Cargo API and one GEMM engine.
The [implementation boundary](../../docs/reusable-gemm-design.md) assigns mode
selection, shape lists, hypotheses, seeds, scale patterns, tolerances and
repetition rules to this experiment. Backward compatibility is not required.

Workflow consolidation is implemented through the package's
[shared APIs](../../docs/reusable-gemm-design.md#shared-workflow). Process and
telemetry ownership, profiler invocation/export, cohort checks, selection-evidence
matching, storage math and statistics come from the package. Shape selection,
cohorts, hypotheses, acceptance thresholds and interpretation remain here.

Workflow verification: re-audit the frozen 618-case paired-output cohort and
108-case Tensor Core cohort, compare report statistics/rankings and 80 encoded
footprints, then run one BF16 128×128×256 setup with three rounds/five trials,
one saved-algorithm profile with three launches, and the existing rounding probe.
Exercise tool-failure and unavailable-telemetry handling. These are integration
checks, not additional best-shape evidence.

Migration verification is separate from the completed performance cohort:
compare all 20 implemented rows at 128×128×256 and 128×256×512 with ordinary
and edge inputs; compare bytes, scales and references with the frozen source;
then check saved replay, bounded timing, diagnostics and profiler integration.
Keep the historical binaries and artifacts intact. Do not rerun the full shape
search or enlarge high-precision sweeps for this refactor. Verification evidence
and any observed failures belong in the maintained results report and external
journal, not new performance-winner tables.

### BF16/FP32 output and shape gap, declared 2026-10-10

This follow-up extends the completed three-shape setup within the same
experiment. It supersedes that setup's fixed 108-case bound for this follow-up
only. Do not resume the stopped 22-shape queue. Preserve the restriction on
large full-FP32, TF32 and FP64 work; FP32 **output** from lower-precision
Tensor Core arithmetic remains eligible.

1. Probe BF16 and FP32 output for each of the ten existing floating modes
   with FP32 accumulation at 128×128×256 and 4096³ (TF32: 1024×1536×1024
   instead of 4096³). Retain existing native FP16 and INT8 companions.
   Enforce the documented datatype contract before GEMM execution, even if
   heuristics return candidates. TF32/BF16 and FP16/BF16 output are excluded
   from execution under that contract and retained in the coverage record.
   Expected unsupported descriptor combinations are coverage outcomes; any
   unexpected numerical/execution failure stops the driver. For each supported
   row run four exhaustive small correctness cases using the unchanged input
   and numerical rules, then a separate saved-algorithm native-counter capture.
2. For lower-precision rows compare eight shapes: 1024×N×1024 for
   N=1280/1536/1792, 1536³, 1024×1536×4096, 4096³, 6144³ and 8192³.
   TF32 uses only the three small rectangles. The squares bracket known
   lower-precision rates; the rectangle tests greater intensity at a full wave.
   The small shapes test cache reuse and wave boundaries. No 12288³ extension.
3. Freeze eligible rows, exact jobs, counts, theory and predictions before
   performance tuning. Use the original conditional prediction rule: exact
   output-tile multiples, full waves over 48 SMs, nominal storage <=18 MiB+8,
   then greatest useful work; 128×256 for TF32, 128×128 otherwise, one block/SM.
   Rates remain assumptions. Historical findings informed these candidates;
   this is not a blind prediction or a complete analytical peak model.
4. Discovery: three rotated rounds of five trials per mode/shape. Retain
   100 warmups, untimed graph replay, 1000 GEMMs/trial when every dimension
   is <=3072 and 100 otherwise; all other settings follow the current protocol.
   Alternate the BF16/FP32 output order by round and shape, with matched inputs,
   scaling, accumulation and timing. Tune both outputs independently.
5. Freeze confirmation as the union of the top two shapes for each output
   within a paired arithmetic family, plus each row's predicted shape. Include
   both outputs at the union so shape and output comparisons remain matched.
   Companion rows use their own top two plus prediction. Repeat three rotated
   rounds of five trials with the same binary/settings. Retain all confirmation
   shapes within 2% of the best as a leading group; if the best is not first
   every round, also retain round winners and state the reversal.
6. Profile every distinct selected mode/shape/opaque descriptor from discovery
   and confirmation, separately from throughput timing. Require passing replay
   validation and positive Tensor Core counters before reporting this as a
   Tensor Core comparison. Audit all jobs/trials; report discovery and
   confirmation separately, per-output best tested shapes, variability,
   matched-shape output ratios, numerical limits, unsupported combinations
   and remaining GEMM coverage gaps in the single maintained report.

### Theoretical calculations accompanying the comparisons

Use the versioned [theory model](theory-model.json) and the
[per-test calculations](spec.md#calculations-accompanying-each-gemm-test).
Before future timing, `tensor-plan` freezes per-shape work, bytes, intensity,
tile/wave/padding factors, clock and rate assumptions. Keep mode-specific
Tensor Core rates unresolved until their basis is established; numeric
sensitivity scenarios are not precision-specific GB10 peaks.

For the completed Tensor Core-only cohort, run `tensor-theory RUN_ROOT
MODEL_JSON OUTPUT_JSON` offline. Recheck the recorded shape/timing contract
and device resources, retain rate variability, and join saved-algorithm L2
evidence. Archive this as a new analysis record under the same experiment,
with source/model hashes and exact command. Preserve the original frozen
predictions and raw trials. This addition does not require new GPU timing,
larger high-precision cases or a full-FP32 comparison row.

### Current comparison setup: Tensor Core GEMM only

This scope supersedes instructions below that append full FP32 to a Tensor
Core sweep. Preserve those frozen manifests and the separate FP32 diagnostics
as historical evidence. The user's clarification concerns which arithmetic
modes share the setup, not proving utilization of every physical Tensor Core.

Use `tensor-plan` and `tensor-run` for a bounded common-shape comparison of the
12 validated complete-GEMM Tensor Core rows. The planner requires their native
counter and correctness evidence. The runner checks the exact mode definitions,
shapes, rounds and phase before starting a child; full FP32 and unverified
rows are rejected. FP64 has native DMMA evidence but is not included in this
common cohort: its existing harness uses different timing boundaries and its
small-shape performance comparison remains separately unexecuted. Register-only
FP6/FP4/unsigned-integer probes do not become GEMM rows by relabeling them.

**Bounded verification, declared before execution:** M=K=1024, N=1280, 1536,
1792 for all 12 rows; three rotated rounds, five trials per case: **108 cases /
540 trials**. Retain seed 42, the existing encodings/acceptance limits, beta=0,
64 MiB workspace, validated heuristic/split-K search, 100 warmups, an untimed
graph replay and 1000 GEMMs per trial. Rotate shape order by round and mode
order by round plus shape position. Stop on the first failed case. Do not
automatically extend shapes or append another execution path.

This is a setup verification and a local scheduling/intensity comparison,
informed by earlier results, not a new global-optimum search. For each format,
freeze encoded compulsory bytes and FLOPs/byte. The largest FP32-storage case
uses 18 MiB, below the queried 24 MiB L2; lower-bit rows use less. Under the
conditional 128×256 tile, split-K=1, one-block-per-SM model, 40/48/56 blocks
predict the middle rectangle leads despite monotonically increasing nominal
intensity. With 128×128 tiles the block counts are 80/96/112 and the same
middle-shape prediction follows. This is conditional, not a claim that the
library uses either tile or that every datatype has the same compute ceiling.

Profile every distinct measured (mode, shape, opaque algorithm) separately,
three single-GEMM launches per capture, then audit that every measured variant
has positive Tensor Core instruction evidence and passing replay validation.
Keep profiler timings out of the ranking. Report all three shapes per row with
variation and round means, and preserve reversals/ties. Original large-shape
observations and predictions remain separate; this cohort cannot establish
the best shape across the earlier search or close all-mode implementation gaps.

### Current execution rule: theory before further sizes

This rule supersedes the unexecuted portions of the earlier common 22-shape
sweep, confirmation, large full-FP32 profiles and FP64 companion below.
Preserve their frozen job lists, predictions and completed measurements as
historical evidence. Cancel the waiting controllers; let the already-running
FP16 case finish, then stop its scheduler. Record the user-directed stop
separately from a numerical or runtime failure. Do not mark the 858-case cohort
complete or manufacture missing parent exit records.

First audit completed cases and report coverage by mode, shape and round.
Compute compulsory bytes, arithmetic intensity and conditional memory/compute
limits using the [revised model](spec.md#hardware-based-shape-proposal).
Separate complete three-round groups from preliminary groups. Retain original
predictions unchanged; any theory-guided revision is explicitly a new proposal
informed by the evidence already collected.

Before further timing, freeze a small set that tests a model uncertainty, with
the hypothesis, predicted outcome, exact shapes, repetitions and stopping rule.
For full FP32, TF32 and FP64, use small bounded controls only; no automatic
4096³ confirmation baseline or larger extension. Prefer existing evidence when
it answers the question. Profiling remains separate from ranking and replays
the exact saved algorithm. Small native-mode and rounding diagnostics remain
in scope but must use an explicit sequential queue, not the cancelled chain.

#### Bounded roofline/wave control, declared before execution

Run full FP32 and TF32 at `1024×N×1024`, N=1280, 1536, 1792, plus 2048³:
24 cases / 120 trials, three rotated rounds of five trials. All dimensions
are at most 2048. Retain the expanded valid-algorithm search and main timing
rules (100 warmups, untimed graph replay, 1000 GEMMs per trial). Rotate shape
order by the round index and alternate mode order by round and shape position.
No automatic larger baseline or size extension. Stop on any unsuccessful case.

At an explicitly assumed 2.4 GHz, full FP32's conditional FMA bound is
29.4912 TFLOPS; dividing by the advertised 273 GB/s gives 108.026 FLOPs/byte.
The rectangles' optimistic compulsory intensities are already above that
value. Assuming 128×256 tiles, split-K=1 and one resident block per SM, their
40/48/56 blocks predict the middle rectangle will lead. Their A+B+D footprints
are 14/16/18 MiB; 2048³ uses 48 MiB, above L2. This tests why intensity alone
does not predict performance once wave/cache/kernel effects intervene.
The middle rectangle was observed previously: this is a mechanistic
reproduction, not a blind prediction. TF32 has no independently measured
compute ceiling in this model; do not substitute the FP32 rate.

Freeze the generated jobs and model (`roofline-plan`) with source/binary hashes.
Audit the stopped cohort independently (`audit-stopped`). Profile each of the
eight round-1 saved algorithms after timing; capture grid/block, occupancy,
Tensor/FMA activity, L2 bytes/hit rate and diagnostic duration, including any
reduction kernels. Compare descriptors across rounds before generalizing a
capture to the full group. Profiler rates do not enter the unprofiled ranking.
The model is corroborated only conditionally if actual tiling/residency match;
retuning changes and missing DRAM counters limit causal interpretation.

The tuned controls changed the algorithm at N=1792. Before new timing, declare
a fixed-algorithm follow-up: use each mode's round-1 1024×1536×1024 saved
descriptor at all three rectangles, with compatibility and numerical checks,
no retuning and no substitution on failure. Three rotated rounds of five
trials give 18 cases / 90 trials, with the same small-shape warmup and timing.
The conditional wave model predicts relative throughput 5/6, 1, 7/12 for
40/48/56 blocks. Capture the six round-1 fixed configurations separately,
three single-GEMM diagnostic launches per capture. This isolates the algorithm
choice while leaving clocks and measured cache behavior visible.

### Numerical diagnostic follow-up (predeclared 2026-10-10)

Test whether the FP16/FP32 discrepancy comes from input/reference handling or
long Tensor Core accumulation chains. Use the same encoded random operands,
CPU FP64 reference, and unchanged acceptance rule. At M=N=256, sweep K through
512, 1024, 2048, 4096, 6144, 8192 and 12288; also reproduce 6144³. Check the
original 256 reference coordinates, preserve individual errors, compare CPU
FP32 sequential and eight-way partial sums, and replay each configuration
three times without throughput ranking. Compare a PEDANTIC FP32 GPU control
using the exactly decoded FP16 operands. Try split-K 2, 4 and 8 with supported
FP32 reduction configurations at each shape to shorten accumulation chains.
Record rejected algorithm configurations as probe outcomes. Profile the
failing and passing Tensor Core choices separately with Nsight; capture SASS
and supported Tensor/FMA/FP64 pipeline counters. Do not loosen acceptance
limits. A validated algorithm-search extension requires a fresh full cohort,
not mixing the stopped prefix with new measurements. If no configuration
passes, keep that row uncovered and continue other validated rows under an
explicitly frozen reduced cohort. Additional hypotheses will be predeclared
here before their diagnostic measurements.

The diagnostic follow-up found passing split-K 2/4/8 configurations at 6144³
under the original tolerance. The subsequent preflight found the analogous
BF16/FP32-output failure at 6144³, before any new performance timing. Test the
same remedy across **all floating-point rows**: expand candidates with split-K
2, 4 and 8 and in-place output-type reduction, validating each with
`cublasLtMatmulAlgoCheck` and the same numerical check. Output type remains fixed
within each row; FP16 accumulation/output remains a separate row. Keep the
64 MiB workspace cap and original heuristics. INT8 keeps its original search.
Before timing, repeat the exhaustive small
validation and sample-check 6144³, 12288³ and 1024×1280×4096 for each eligible
row. Freeze source/binary anew and rerun all 858 cases; preserve original
predictions and the failed attempt. This tests best shape under the revised
valid-algorithm search, not the original heuristics alone.

### Native-mode coverage probes (predeclared 2026-10-10)

Test whether cuBLASLt's missing formats are available through native MMA:
all 25 ordered pairs of E4M3/E5M2/E3M2/E2M3/E2M1 with FP32 accumulation,
both unscaled and MX block-32 scaled; a separate packed MXFP4 block-32 form;
four signed/unsigned INT8 pairs, four INT4 pairs, and binary AND/XOR-popcount.
These 61 instruction forms use Rust-generated PTX targeting sm_121a, compiled
before execution. For each accepted form, check every output of one 16×8 tile
against exact finite positive, sign/scale and zero controls, three launches
per input case. Preserve compiler rejections and runtime failures separately.
Use Nsight for one launch per accepted form to establish native instruction
execution. No throughput ranking or complete-GEMM coverage is claimed by these
register-operand probes; successful forms remain complete-GEMM implementation
gaps until a matrix-loading kernel is prepared and validated. Run GPU probes
after the performance cohort, never concurrently with it.
Inspect SASS as well as counters: compiler acceptance and a nonzero Tensor
Core count do not establish native execution at the requested input width.
For example, the compiled mixed-INT4 probe widens to two INT8 MMA instructions;
keep such paths distinct from direct FP6 QMMA and other native-format paths.

The first runtime attempt stopped at E4M3×E2M1 after four forms passed. The
host probe packed padded E2M1 into bits 3:0 instead of the PTX-specified bits
5:2 of each byte. Preserve that failed attempt. Correct only this probe
container encoding, check positive/negative/zero and packed-nibble regression
cases on the CPU, then rerun all 61 forms in a fresh output root with the same
exact controls and stop-on-failure rule. Reuse the unchanged compiled PTX
artifacts with explicit provenance. This is a harness correction, not evidence
that GB10 lacks the mixed format; complete GEMM encoding is a separate path.

### FP64 companion comparison (predeclared 2026-10-10)

The specific Nsight DMMA counter confirmed native FP64 matrix execution.
Measure a separate bounded FP64 row: squares 128, 256, 384, 512, 768, 1024,
1536, 2048, 3072 and 4096; plus all six permutations of 512×768×1024.
Predict **768³** before tuning: under an assumed 32×32 tile (observed in the
small native probe), one block/SM, split-K=1 and the same 18 MiB footprint
filter, it has 576 blocks (12 waves), 13.5 MiB A+B+D storage and the greatest
useful work among eligible candidates. This remains conditional; actual
performance kernels may differ.

Use three rotated rounds and five trials, but one GEMM per timed graph replay
and two warmup GEMMs for tuning and final timing, plus one untimed graph replay
before each measured series. Keep three tuning trials, the same numerical
rules, 64 MiB workspace cap and floating-point split-K candidate search. These
shorter batches and 4096 dimension bound reflect the much lower FP64 execution
rate; do not pool this row with the main cohort or call it an equal-work
cross-datatype comparison. Confirm the top two, 768³ and 4096³ with three
additional rounds of five trials, deduplicated. Profile the predicted shape,
best square, best rectangle and 4096³ afterward. This does not change the
already frozen main-cohort predictions.

### Fixed-algorithm scheduling comparison (predeclared 2026-10-10)

For BF16, scalar E4M3 FP8, NVFP4, TF32 and full FP32, take the saved round-1
algorithm at 1024×1536×4096. Replay its identical opaque configuration at
N=1280/1536/1792 with M=1024 and K=4096, after the library compatibility check
and unchanged numerical validation. Use three rotated rounds of five trials
with the main final timing rules, without retuning. Freeze these 45 jobs before
execution. An incompatible neighboring shape is a recorded limitation, not
permission to substitute an algorithm. Profile the legal fixed configurations
to check actual block count, tile, occupancy and cache behavior. This tests
shape effects under a fixed algorithm; it does not assume a 128×256 tile or one
resident block unless the captures support those assumptions. Also include
both discovery leaders in the selected-kernel profile set so that a winner
reversal during confirmation remains covered.

Before attributing a confirmed leading shape to one kernel, compare its three
confirmation descriptors with the saved discovery descriptors used for the
profiles. If they differ, capture the unprofiled confirmed variants separately
(deduplicated by mode, shape and opaque algorithm). Preserve these as additional
diagnostic captures, outside throughput ranking. Include the specific FP64
pipeline activity metric as well as the DMMA instruction count when explaining
the FP64 companion; add a focused capture if the broader profile omitted it.
Also capture the full-FP32 3072³ discovery algorithm alongside the already
selected 4096³ baseline, even when 3072³ is not a leader. This targets the
earlier unresolved 3072³ deficit; interpret differences in kernel choice,
occupancy and cache behavior together before proposing a causal follow-up.

### Direct FP16 MMA rounding probe (predeclared 2026-10-10)

Distinguish round-to-nearest from truncation without an ambiguous reduction
order. Generate one 16×8×16 FP16 MMA tile with only k=0 nonzero in each dot
product, FP32 accumulation and normal FP16 operands. First require exact
agreement for C=0 and products ±2 to verify fragment placement. Then use
C=±1.5 and products ±0.25/±0.75 FP32 ULP at 1.5, comparing every output with
exact FP64 arithmetic rounded to nearest-even and toward zero. Repeat each of
the ten cases three times; capture one threshold case in Nsight. Neither
model matching is a valid outcome, and no general rounding contract is inferred
from these finite cases. This is a diagnostic under the same experiment, not
a throughput result or a tolerance change.

Propose the best GEMM shapes per arithmetic mode from a hardware model, then
measure whether those predictions hold and explain how performance relates to
GB10's SM organization, kernel tiling and memory system.

| Question | Comparison | Evidence needed |
| --- | --- | --- |
| What hardware are we scheduling work onto? | Published specifications versus device queries | SM/core inventory, Tensor Core capabilities, cache and resource limits |
| Can hardware specifications predict the best shape? | Predeclared per-mode prediction versus measured rankings and confirmation | Derivation, assumptions, observed kernel configuration and throughput gap |
| When is there enough parallel work? | Change M or N while holding K fixed | Output tile count, actual grid, residency, partial waves |
| How much does reduction length matter? | Change K with M=N fixed | Kernel duration, pipeline activity, traffic and split-K changes |
| Does aspect ratio matter beyond total work? | Same M×N and K, different M/N ratios | Same useful operation count, different tiling and access patterns |
| Which shape is fastest for each mode? | Common square and rectangular search | Repeated throughput and latency, correctness, clocks |

## 1. Establish the hardware and mode inventory

Before timing, archive the revision, source diff, Cargo.lock, binary hash,
driver, CUDA toolkit/runtime, loaded cuBLASLt and Rust versions. Query this
device again. The existing records report **48 SMs, compute capability 12.1
and 24 MiB L2**; NVIDIA publishes **6,144 CUDA cores**, giving 128 cores/SM.
Keep queried, published and calculated values distinct. Source Tensor Cores
per SM/total specifically for GB10 or mark them unresolved. Do not import B200
or another Blackwell chip's resource counts into the GB10 model.

Also record supported warp/block limits, shared memory and registers per SM,
memory capacity/bandwidth information, and current SM clocks. The CUDA-core
count alone does not supply a Tensor Core throughput formula. Any theoretical
Tensor Core rate needs the operation's format, instruction work/rate, clock
and dense/sparse convention, with sources and assumptions.

Build a machine-readable capability registry from the
[coverage checklist](spec.md#coverage). Each entry identifies A/B encodings,
accumulation/output type, scale format and block size, sparsity, backend/layout,
hardware evidence, library exposure, implementation status, probe command and
validation outcome. The checklist is not a claim of support for every mode.

Enumerate the supported instruction and library combinations against the
**installed** versions, including supported structured-sparse variants. A generic
Blackwell feature list or a PTX instruction accepting a target is insufficient
evidence of native Tensor Core execution. Use algorithm descriptors plus a
small validated device probe and native-instruction/profiler evidence where
needed. A cuBLASLt heuristic returning no candidates establishes failure of
that library configuration, not absence of the datatype in hardware.

Every entry must finish as supported and validated, unsupported with evidence,
or unresolved/implementation missing. Keep supported gaps visible until they
have a complete GEMM path. Do not label a four-format run as all-mode coverage.
Include legal mixed A/B and accumulator variants as separate registry rows;
kernel instruction shapes and tuning choices are configurations within a row.

Use cuBLASLt wherever it exposes the mode. A missing library path may require
a Rust/cuTile or Rust-generated PTX GEMM, reported as a separate backend cohort.
A register-only probe can establish instruction behavior but cannot replace
complete GEMM shape measurements. Do not rank backend differences as isolated
datatype effects.

## 2. Prepare and validate the required implementation

The current CLI implements only `tf32`, `bf16`, `fp8` (E4M3) and `nvfp4` for
Tensor Core GEMM. Prepare the missing registry rows before claiming complete
coverage, using this experiment's Rust/Cargo harness and reusable package
extensions where appropriate. Requirements include independent A/B formats,
accumulator and output choices, scaling descriptors/encoders, integer reference
checks and required layouts. These are experiment requirements, not existing
CLI flags or a redefinition of the package's scope.

Generate floating operands from one deterministic signed-uniform FP32 source
in [-1, 1] for matching shape/seed, then encode each mode. Supply this through
the experiment's input path; do not silently change package defaults. Specify
and freeze
rounding, scale selection and block layout in the registry before execution;
record decoded values and quantization error. Use bounded signed values [-7, 7]
and unsigned values [0, 15] for integer families, with deterministic bit values
for binary modes. Different arithmetic families are separate numerical workloads.

For the main floating-point comparison, use FP32 accumulation and FP32 output
where the hardware/library combination supports them. Provide explicit output
selection for this experiment instead of changing package defaults. Keep native
FP16-accumulation/output cases and
any required alternative outputs in separate, explicitly named groups. Use
INT32 accumulation/output for arithmetic integer modes. Keep output and scale
choices fixed within every shape comparison; changing them starts a new row.

Require Tensor Core implementation evidence for every timed row. Generalize
the existing TF32 capability check to the other modes in the harness or a reusable
package extension, with format-appropriate checks; do not assume the current
CUDA header has a unique flag for every
low-bit format. Preserve rejected candidates and prohibit silent conversion
to another input format or scalar fallback in a Tensor Core result.

Before performance runs, validate 128×128×256 and 128×256×512, checking every
output. Include signed/zero inputs, varied finite scales and format-specific
edge cases. For floating point, compare with CPU reference sums of the decoded
encoded/scaled operands and separately report error from the original source
values where quantization is involved. Retain the TF32 check against original
FP32 inputs. For integer modes, use INT64 reference sums and inputs bounded so
INT32 cannot overflow; require exact agreement. Binary operations need an exact
bitwise/popcount reference. Freeze each new mode's numerical acceptance rules
before throughput measurement; do not relax them to admit a faster kernel.

For sparse rows, validate the sparsity metadata and compare with a reference
using the same pruned matrix. Packing, quantization, scale construction and
sparsification are outside GEMM timing and must be recorded as such.

## 3. Common shape matrix

### Predict before performance tuning and measurement

After inventory and correctness preparation, record a proposed best M×N×K
(or an explicitly tied set) for each mode using the
[hardware-based model](spec.md#hardware-based-shape-proposal). Version the
derivation and predictions in this experiment workspace before collecting
performance tuning or ranking timings. Disclose historical results used;
repeating an already observed winner checks reproducibility, not an unseen
prediction. Do not use the new timing results to rewrite the original proposal.

For a conventional kernel with one output tile per block and split-K=1, use
`B = ceil(M/T_M) * ceil(N/T_N)` output blocks and the conditional wave factor
`B / (48*r*ceil(B/(48*r)))`, where `r` is the assumed resident blocks per SM.
Document plausible tile/residency alternatives, edge-tile waste, K-depth,
encoded footprints and the arithmetic execution path. This factor describes
scheduling under the assumptions; it is not a complete throughput prediction.
Persistent, clustered or split-K kernels require a matching scheduling model.

Nominate candidates from the bounded matrix below and explain their predicted
advantage over the 4096³ control. If the model calls for an additional shape,
revise the matrix, ordering and run counts before timing.

### Measurement candidates

Run these **22 distinct M×N×K shapes** for every supported, validated Tensor Core
registry row, followed by the full FP32 control on the same shape matrix.
Order below defines the initial case list; remove overlaps between groups.
This list supplies the controls and alternatives against which to test the
predeclared predictions; inclusion alone is not a prediction of winning.

| Group | Shapes | Why these shapes |
| --- | --- | --- |
| Square size sweep (8) | S³ for S = 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288 | Parallelism and footprint across sizes; includes historical controls and a larger bound |
| Fixed-K scheduling sweep (6) | 1024×N×4096 for N = 1280, 1536, 1792; plus M×1024×4096 for M = 1280, 1536, 1792 | Change one output dimension and bracket an illustrative 48-SM wave |
| Fixed-output K sweep (4 additional) | 4096×4096×K for K = 1024, 2048, 8192, 12288; reuse 4096³ | Isolate reduction length at fixed output area |
| Equal-work aspect ratios (2 additional) | 2048×8192×4096 and 8192×2048×4096; reuse 4096³ | Same M×N, K and useful operations with different aspect ratios |
| Small rectangular controls (2) | 1536×1024×1024 and 1024×1536×1024 | Recheck earlier TF32 candidates across all modes and footprints |

For illustration, 128×256 logical output tiles give **40, 48 and 56 tiles**
in each fixed-K sweep. With one active tile per SM, that brackets a wave across
48 SMs. Actual kernels may use different tiles, multiple resident blocks,
split-K, clusters or persistent scheduling. Decode the selected configuration
and map library tile coordinates to logical M/N before applying this model.
If selection changes, the comparison also measures the library's response to
shape; it does not isolate wave occupancy by itself.

Record actual allocated A/B/D bytes, padded scale bytes and workspace alongside
L2 capacity. Equal dimensions have different footprints across formats; fitting
the nominal matrices in L2 does not prove residency. The primary workload reuses
operands without a cache flush. Cold-cache/streaming behavior is outside this
protocol and must not be inferred from these results. If it becomes necessary
to answer the agreed question, revise this experiment's scope and predeclare
an additional control phase under the same experiment ID before running it.

## 4. Timing, ordering and confirmation

- Compile and initialize before timing. Use device 0, seed 42, alpha=1, beta=0,
  graph timing, a 64 MiB workspace cap and up to 32 requested cuBLASLt heuristic
  candidates. Record actual counts. Disclose a different backend's tuning set.
- Tune each case/round: 10 warmup GEMMs, one untimed 20-GEMM graph replay and
  three measured batches of 20. Select only numerically valid candidates.
- Final timing: 100 warmup GEMMs plus one untimed replay of the measurement
  graph, followed by five measured trials. Use 1000 GEMMs/trial when all three
  dimensions are <=3072; use 100 otherwise. Keep this rule identical across
  modes and rounds. Report per-GEMM time as well as throughput.
- Run three rounds sequentially, with no competing GPU benchmark. Rotate the
  22-shape list by 0, 7 and 14 positions. For each shape position j in round r
  (both zero-based), cycle the frozen, documented registry order starting at
  (j+r) modulo the row count. Apply this rotation to the Tensor Core rows, then
  run the full FP32 control phase with the same three shape-order rotations.
  Do not pool the later FP32 control with earlier measurements or treat its
  different thermal period as an isolated datatype effect.
- Record temperature, utilization, power and SM clocks approximately every
  second and at trial boundaries; mark unavailable readings explicitly. Keep
  clock/power/fan settings fixed and record other GPU users. Archive failures;
  do not silently discard slow trials or retry into a winning result.
- Final validation uses 256 CPU reference outputs plus all-output finiteness
  checks for floating point; use corresponding exact checks for integer/bit
  operations. Preserve tuning and post-measurement validation separately.

For P validated Tensor Core registry rows plus one full FP32 control row,
discovery is **66(P+1) results and 330(P+1) trials**. Freeze the row list and
resulting run count after capability inventory and
before measurements. Rows awaiting implementation remain explicitly uncovered.
Historical results motivate controls but are not pooled with this cohort.

Select the two shapes with highest mean throughput per row, the predeclared
predicted best shape(s), and 4096³
(deduplicated), for three further rounds of five trials with the same settings.
Rotate their order and the mode order within their cohorts. This confirmation
phase adds 15 trials per selected shape per row. With one predicted shape per
row it adds at most 60(P+1) trials; freeze the count for any tied prediction set
before confirmation. Report
discovery and confirmation separately, with mean, sample standard deviation
and individual round means. Report the top two as a leading group if their
confirmation means differ by less than 2%, or if the leading shape does not win
all three confirmation rounds. The 2% rule is a practical tie threshold for this
experiment, not a statistical confidence interval. A larger gap also needs
scrutiny against observed variability. Complete the defined phases and report
their findings. Any necessary extension is a documented scope/protocol revision
within this experiment before execution, not an automatic new experiment.

Count dense arithmetic as 2MNK useful operations: floating point in TFLOPS,
integer in TOPS. For 2:4 sparse rows report both executed-nonzero operations
and dense-equivalent rates, separately from dense GEMM. Report binary operations
under their explicitly defined bit-operation convention, not floating TFLOPS.
Sparse and binary rows are companion comparisons, not pooled into a dense
floating-point ranking.

## 5. Explain the result with selected-kernel evidence

For each row, decode algorithm ID/configuration, tile geometry, split-K,
workspace and numerical implementation metadata. Profile, in separate runs,
4096³, the predicted best shape(s), the best square, the best rectangle and the
largest adjacent throughput change in the fixed-K sweep (both sides);
deduplicate repeated shapes.
Collect actual grid/block geometry, registers/shared memory, achieved occupancy,
Tensor Core activity, L2/DRAM traffic and kernel durations where supported.
Unavailable counters stay unresolved. Include workspace/reduction kernels.

The current CLI retunes at each invocation. A saved-algorithm replay path is
therefore a prerequisite for profiling the exact measured cuBLASLt choice.
Validate the saved configuration with the matching library/shape before replay.
For causal shape comparisons, also hold an algorithm/tile fixed across adjacent
shapes wherever it is valid. Otherwise label the shape and kernel changes
together. Profiler timings are diagnostic and do not enter the unprofiled
throughput ranking.

The explanatory output should relate observed work distribution to the 48 SMs,
and actual cache/traffic behavior to the encoded footprints. Include the full
FP32 CUDA-core control in the explanation; matching a dimension to 6,144 cannot
substitute for these measurements.

## 6. Synthesize one experiment's answers

Answer every question in [intent.md](intent.md), marking unresolved evidence
explicitly. Summarize the sourced hardware inventory, coverage matrix,
predicted best and best tested shapes, variation and explanations under
`GB10-GEMM-SHAPES-001` in the
[package's existing results report](../../docs/final-report.md).
For every prediction, report the measured throughput gap to the confirmed
leading shape/group and whether the tile/residency assumptions held or remain
unverified. Preserve unsuccessful predictions and explain discrepancies using
the diagnostic evidence; do not present a post-measurement choice as a prediction.
Version the maintained registry, protocol and driver/analysis source in this
experiment workspace. Archive each run's exact commands, probe failures,
registry/source/toolchain snapshot, raw trials, telemetry and profiler captures
in the external evidence directory identified in [README.md](README.md), following
[AGENTS.md](AGENTS.md). This plan is not a results report or evidence of a run.

Primary references for inventory and interpretation:

- [DGX Spark hardware specifications](https://docs.nvidia.com/dgx/dgx-spark/hardware.html): published GB10/Spark specifications.
- [CUDA 13.0 cuBLAS reference](https://docs.nvidia.com/cuda/archive/13.0.2/cublas/index.html): datatype/layout/scaling combinations and algorithm capabilities; verify against the loaded library.
- [PTX ISA 9.0](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html): matrix instruction forms and target restrictions; instruction listing is not a measured GEMM result.
- [NVIDIA GEMM performance guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html): tiling, reduction length and scheduling-wave models; its examples are not GB10 measurements.
