# Experiment plan: GB10 GEMM shapes

`GB10-GEMM-SHAPES-001` · Designed 2026-10-09; reviewed 2026-10-17 (Europe/London).

One experiment answers the questions in [intent.md](intent.md). Its comparisons
are organized below by purpose. [spec.md](spec.md) defines the models, coverage
requirements and interpretation; the [experiment manual](protocol.md) owns the
execution walkthrough and common measurement rules. Results and detailed run histories
belong in the [maintained report](../../docs/final-report.md) and external journals.

## Execution status and bounds

| Comparison or diagnostic | Purpose | Status |
| --- | --- | --- |
| Hardware/library inventory and native probes | Establish which arithmetic paths are exposed and execute natively | Completed for the implemented cohort; broader coverage remains incomplete |
| Original 22-shape discovery | Compare size, K and aspect ratio across the eligible rows | First attempt stopped at numerical validation; expanded search stopped at user direction after 712 cases; no complete confirmation |
| Small FP32/TF32 controls | Separate intensity, scheduling and algorithm-selection effects | Tuned and fixed-algorithm comparisons completed |
| Common three-shape Tensor Core setup | Compare validated Tensor Core rows under the same workload rules | Completed |
| Paired BF16/FP32 outputs | Fill output-format gaps and confirm bounded shape rankings | Discovery, confirmation and selected-algorithm profiling completed |
| Numerical and native-format diagnostics | Explain validation failures and distinguish native execution from compiler lowering | Declared probes completed; complete-GEMM coverage gaps remain |
| FP64 companion and larger fixed-algorithm queue | Extend shape explanations | Cancelled before execution; frozen proposals retained |
| Package integration checks | Verify the shared implementation against frozen evidence | Completed; no new performance ranking |

The 22-shape sweep remains stopped. Do not resume its controllers, automatic
4096³ confirmation baseline, larger FP32/TF32 profiles or FP64 queue. Further
large full-FP32, TF32 and FP64 cases are excluded. New measurements must first
identify a remaining uncertainty, freeze a bounded hypothesis/control and apply
the common protocol. Small diagnostics remain within this experiment.

The manual documents how to reproduce the completed comparisons. Its addition
does not schedule a rerun or change the bounds above.

## Declaring a follow-up

Before a new measurement, add a bounded comparison here using these fields.
Reuse an existing definition for a reproduction, stating why a fresh run is
needed and any changed environment. Label new hypotheses as proposals until
their design and executable queue are frozen; do not present them as user intent.

| Field | Declare before execution |
| --- | --- |
| Learning question | Which [specification question](spec.md#required-answers-and-evidence) and remaining uncertainty does this address? |
| Hypothesis and prediction | Proposed shape or leading set, derivation, assumptions, prior evidence and outcomes that would support or contradict the explanation |
| Comparison | Exact arithmetic/output/backend rows and M×N×K candidates; changed variable, matched controls and necessary differences |
| Method | Common manual policy plus explicit deviations, ordering, repetitions, confirmation selection and stop condition |
| Diagnostic evidence | Saved variants/counters or numerical controls needed to check the explanation; how unavailable evidence limits the answer |
| Execution | Driver commands, guarded queue changes if needed, source/model freeze and expected case/trial counts |
| Reporting | Required audit, prediction-versus-measurement comparison and bounded claim to be evaluated |

These declarations stay in the versioned plan. Exact commands, timestamps,
environment and outcomes belong in the unique external attempt and its journal.

## Preparation and model

Follow the [manual](protocol.md#prepare-the-host-and-evidence-directory) for the
source/build freeze, validation, native evidence, measurement, confirmation,
profiling and audit. Maintain [capabilities.json](capabilities.json) against the
[coverage checklist](spec.md#coverage), distinguishing hardware evidence,
library exposure and complete-GEMM implementation gaps.

Use [theory-model.json](theory-model.json) for the
[specified calculations](spec.md#calculations-accompanying-each-gemm-test).
The current generators preserve the declared wave/cache predictions below;
roofline-guided selection for a new comparison requires an explicit proposal.
Retrospective `tensor-theory` analysis preserves the original prediction and
joins existing traffic evidence without new GPU timing.

## Shape and output comparisons

### BF16/FP32 output and shape gap, declared 2026-10-10

The paired comparison extends the original three-shape setup; it does not resume
the stopped sweep. It uses these controls in addition to the common protocol:

| Step | Frozen choices |
| --- | --- |
| Eligibility | Probe BF16/FP32 output for ten FP32-accumulating floating modes at 128×128×256 and 4096³; TF32 uses 1024×1536×1024 instead of 4096³. Retain native FP16 and signed INT8 companions. Apply the documented datatype contract before execution. |
| Lower-precision shapes | 1024×N×1024 for N=1280/1536/1792; 1536³; 1024×1536×4096; 4096³; 6144³; 8192³. No 12288³ extension. |
| TF32 shapes | Only the three small rectangles above. |
| Prediction | Preserve the full-wave/18-MiB hypothesis: 128×256 tiles for TF32, 128×128 otherwise, one block/SM; among exact tiles/full waves fitting 18 MiB+8, choose greatest useful work. |
| Discovery order | Three rounds; alternate BF16/FP32 output order by round and shape, with matched source inputs, scaling, accumulation and timing. Tune each output independently. |
| Confirmation selection | Union of both outputs' top two discovery shapes and their predicted shapes; test both outputs at that union. Each companion row uses its own top two plus prediction. |
| Confirmation and reporting | Three fresh rounds with the same binary/settings. Keep all shapes within 2% of the highest mean and every round winner. Report both phases separately and matched-shape output ratios. |
| Native attribution | Profile every distinct selected mode/shape/opaque descriptor from both phases; require valid replay and positive Tensor Core counters. |

The shapes test nearby scheduling waves, cache footprints and increased K.
Changing output type also changes available kernels and numerical acceptance;
its measured effect is not an isolated store-bandwidth comparison. Historical
findings informed the candidate list. See the [coverage contract](spec.md#bf16-and-fp32-output-comparison)
for excluded output combinations.

### Current comparison setup: Tensor Core GEMM only

This is the arithmetic boundary for shape comparisons. The original common
setup used `tensor-plan`/`tensor-run`: 12 validated rows, M=K=1024 and
N=1280/1536/1792, three rounds of five trials (**108 cases / 540 trials**).
It rotated shape order by round and mode order by round plus shape position.
The guarded runner rejects changes to the approved modes, shapes, rounds or
phase before GPU work. Full FP32 controls remain separate.

The conditional prediction is N=1536: 128×256 tiles yield 40/48/56 blocks;
128×128 yields 80/96/112. At one resident block per SM, the middle shape fills
waves across 48 SMs despite increasing nominal intensity with N. Profiling must
check actual tiling and residency. All dimensions use the protocol's small-case
batch length. Each selected descriptor receives three profiled single-GEMM
launches; report variability and the descriptive leading group for this local
comparison. It has no independent confirmation phase.

### Bounded roofline/wave control, declared before execution

These separate full-FP32/TF32 diagnostics test whether nominal intensity or
scheduling explains the small-shape ranking:

| Control | Shapes and repetitions | Algorithm and profiling policy |
| --- | --- | --- |
| Tuned | 1024×N×1024, N=1280/1536/1792, plus 2048³; three rounds of five trials per mode (**24 cases / 120 trials**) | Expanded validated search; rotate shapes by round and alternate mode order. Profile all eight round-1 choices. |
| Fixed descriptor | The three rectangles, same repetitions (**18 cases / 90 trials**) | Replay each mode's round-1 middle-rectangle descriptor without retuning or fallback; profile the six round-1 configurations. |

Use `roofline-plan` and `roofline-fixed-plan` to freeze jobs. The rectangles'
14/16/18 MiB footprints fit nominally within 24 MiB L2; 2048³ uses 48 MiB.
Their compulsory intensity already exceeds the illustrative full-FP32 ridge
at 2.4 GHz and 273 GB/s. Under 128×256 tiles, split-K=1 and one block/SM,
the fixed control predicts relative rates 5/6, 1 and 7/12. The middle rectangle
was already observed: this checks an explanation, not an unseen prediction.
Capture actual grids, residency, Tensor/FMA activity, L2 requests/hit rate and
all reduction kernels. Missing DRAM counters and changing clocks limit attribution.

## Numerical validity and native-format diagnostics

All diagnostics use the common input/acceptance rules and separate profiler
runs. They do not contribute throughput-ranking trials.

| Question | Declared control and repetition |
| --- | --- |
| Input/reference error or accumulation-length sensitivity? | M=N=256, K=512/1024/2048/4096/6144/8192/12288, plus 6144³. Preserve the 256 reference coordinates; compare CPU FP32 sequential/eight-way sums, FP64 reference and PEDANTIC FP32 GPU computation on decoded FP16 inputs. Try legal split-K 2/4/8 reductions; replay each configuration three times. |
| Does the split-K remedy generalize? | Retain original heuristics and legal split-K 2/4/8 in-place output-type reductions for all floating rows, checked with AlgoCheck and the existing 64 MiB cap. INT8 retains its original search. Repeat exhaustive small checks and sampled 6144³/12288³/1024×1280×4096 preflight before the fresh expanded cohort. This large preflight is historical, not a new queue. |
| Are missing library formats native instructions? | Compile 61 sm_121a PTX forms: 25 ordered E4M3/E5M2/E3M2/E2M3/E2M1 pairs unscaled and 25 MX block-32 pairs; packed MXFP4; four INT8 and four INT4 signedness pairs; binary AND/XOR. Check all 128 tile outputs for three finite positive/sign-scale/zero cases, three launches each. Capture one launch per accepted form and inspect SASS for lowering. |
| What rounding occurs in a controlled FP16 MMA? | One 16×8×16 tile with only k=0 nonzero, normal exact FP16 operands and FP32 accumulation. Require C=0/products ±2 placement controls, then C=±1.5 with ±0.25/±0.75 ULP products. Compare every output with nearest-even and toward-zero FP64-derived models, three launches per case; capture one threshold case. If neither model matches, record that outcome. |

Keep compiler rejection, runtime failure and validation failure distinct.
A failed candidate cannot be admitted by weakening its tolerance. Diagnostic
fixes require a fresh attempt with unchanged acceptance rules. Native counters
must be interpreted with disassembly: widening INT4/binary to INT8 does not
establish direct requested-width execution. The
[results report](../../docs/final-report.md#native-format-and-rounding-diagnostics-2026-10-10)
records the probe-encoding correction and observed behavior.

## Historical queues retained for provenance

These declarations explain archived jobs and predictions. They are not active
instructions; the current bounds above supersede their unexecuted portions.
Frozen source/manifests and Git history preserve exact original ordering.

| Queue | Original design | Disposition |
| --- | --- | --- |
| 22-shape discovery | Eight squares S³, S=1024/1536/2048/3072/4096/6144/8192/12288; six 1024×N×4096 and M×1024×4096 rectangles with varying dimension 1280/1536/1792; four additional 4096×4096×K cases, K=1024/2048/8192/12288; two equal-work aspect ratios 2048×8192×4096 and its swap; two 1024×1536×1024 controls with swapped M/N. Twelve Tensor Core rows followed by full FP32: 858 planned results / 4,290 trials. Shape rotations 0/7/14, mode offset (shape position+round). | First attempt stopped after 64 results; expanded search stopped after 712. Full-FP32 phase never started. |
| Original confirmation | Top two, predicted shapes and 4096³ per row, deduplicated; three additional rounds of five trials. | Cancelled; incomplete discovery is not confirmation. |
| Original fixed-algorithm queue | BF16, scalar E4M3, NVFP4, TF32 and full FP32; saved 1024×1536×4096 descriptor at N=1280/1536/1792; 45 cases, no retuning. Included planned 3072³/4096³ FP32 diagnostic attribution. | Cancelled; the executed small fixed control above is a distinct cohort. |
| FP64 companion | Squares 128–4096 at 128/256/384/512/768/1024/1536/2048/3072/4096 and six permutations of 512×768×1024; predicted 768³ with 32×32 tiles, 576 blocks and 13.5 MiB storage. Three rounds/five trials, two warmups and one GEMM per graph batch for tuning/final timing; top-two/prediction/4096³ confirmation. | Unexecuted; [fp64-predictions.json](fp64-predictions.json) remains a conditional proposal. Native DMMA evidence alone does not supply a performance ranking. |

The original [eligible modes](eligible-modes.json) and [predictions](predictions.json)
remain unchanged. Audit stopped prefixes independently, distinguishing complete
three-round groups, partial groups and missing parent exit evidence. Do not pool
their trials into later cohorts.

## Package integration and synthesis

Execution and workflow now use the [shared package APIs](../../docs/reusable-gemm-design.md).
The completed migration checks cover encoded inputs/references, small GEMM
validation, saved replay, timing, diagnostics, profiling and offline report
agreement. Their bounded verification and source snapshots are recorded in the
[package verification results](../../docs/final-report.md#package-integration-verification).
Historical measurements retain their frozen implementation.

Synthesize one account around hardware inventory, predicted versus best tested
shapes, output effects and supported explanations. Consolidate repeated setups
under the question they answer; retain differing cohorts, settings, failed
attempts and evidence locations. Report unresolved modes and causal questions
explicitly. Preserve raw measurements and append-only journals under the external
root in [README.md](README.md); update the single results report rather than
adding competing summaries to usage guides.
