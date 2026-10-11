# Experiment harness

Rust/Cargo driver for `GB10-GEMM-SHAPES-001`. It consumes `flops-ceiling` through a Cargo path dependency and public APIs.
The package owns GEMM execution, encoding, validation, timing, replay and shared
analysis; this driver owns study policy, jobs, diagnostics and interpretation.
Saved replay requires records from the current package API; historical evidence
retains its frozen implementation. Build from the repository root:

```sh
cargo build --release --offline --locked --manifest-path experiments/gb10-gemm-shapes/harness/Cargo.toml
```

Invoke subcommands through the same `cargo run --release --offline --locked
--manifest-path ... --` prefix. All output directories must be unique external
artifact locations. Paths below are arguments, not literal output names.

| Subcommand | Purpose |
| --- | --- |
| `inventory OUTPUT` | Device queries and cuBLASLt descriptor/heuristic inventory; no GEMM timing |
| `validate INVENTORY OUTPUT` | Four exhaustive small correctness cases per candidate arithmetic row; inspect `failed-modes.json` before continuing |
| `native VALIDATION OUTPUT` | Saved-algorithm correctness probes under the pinned, network-disabled Nsight container |
| `summarize-native VALIDATION NATIVE OUTPUT` | Offline counter export and eligibility list; zero counters leave native support unresolved |
| `predict ELIGIBLE OUTPUT_JSON` | Reproduce the conditional model in the experiment spec; run before new performance tuning |
| `sweep ELIGIBLE OUTPUT` | Frozen 22-shape/three-round/five-trial sweep; stop on the first unsuccessful case |
| `case JOB_JSON OUTPUT` | Internal single-case worker; saved descriptor replay verifies mode, shape, device/library and algorithm compatibility |
| `audit-partial ATTEMPT_ROOT OUTPUT_JSON` | Audit the saved stopped sweep, its ordered prefix, failure and telemetry |
| `audit-stopped ATTEMPT_ROOT OUTPUT_JSON` | Audit a documented user-stopped prefix, distinguish missing parent exit evidence, and report per-shape round coverage and nominal intensity |
| `roofline-plan ELIGIBLE OUTPUT` | Freeze the 24 small FP32/TF32 cases and qualified compulsory/tiled traffic model; no GPU work |
| `roofline-fixed-plan COHORT OUTPUT` | Freeze 18 small neighboring-shape cases using the saved middle-rectangle algorithms; no retuning or fallback |
| `roofline-analyze RUN_ROOT OUTPUT_JSON` | Audit three-round rates and saved-algorithm captures, normalize profiler units, and join nominal bytes, measured L2 requests and telemetry |
| `summarize COHORT PREDICTIONS OUTPUT` | Require a complete three-round cohort, audit rates and write rankings |
| `confirm DISCOVERY PREDICTIONS FROZEN_BINARY OUTPUT` | Select top two, predicted shapes and baseline, deduplicate, then run three confirmation rounds with the frozen benchmark binary |
| `preflight ELIGIBLE OUTPUT` | Sampled validation at 6144³, 12288³ and 1024×1280×4096 before throughput timing |
| `diagnose-fp16 OUTPUT` | Eight-shape numerical comparison of FP16 split-K and decoded-input FP32 control; three untimed replays |
| `analyze-numerical DIAGNOSTIC OUTPUT_JSON` | Compare recorded GPU outputs and CPU reduction references |
| `diagnostic-profile ALGORITHM_JSON OUTPUT` | Capture the specified numerical diagnostic, including an expected validation failure |
| `profile-selection DISCOVERY PREDICTIONS OUTPUT_JSON` | Select saved algorithms for the plan's shape diagnostics |
| `profile-jobs JOBS OUTPUT` | Run explicit saved-algorithm Nsight jobs sequentially in the pinned container |
| `export-profiles PROFILES OUTPUT` | Export per-kernel counters and SASS offline |
| `compare DISCOVERY CONFIRMATION PREDICTIONS OUTPUT_JSON` | Audit both cohorts and apply the declared leading-group rule |
| `compile-native OUTPUT` | Compile 61 PTX MMA forms without GPU execution; inspect SASS to distinguish direct formats from compiler lowering |
| `execute-native COMPILED OUTPUT` | Nine exact register-operand checks per compiled form; profiler ranges mark one launch per form |
| `audit-native RUN_ROOT OUTPUT_JSON` | Audit all recorded controls and join the exported counters with compiled SASS; report widening to INT8 separately |
| `fp64-plan OUTPUT` | Freeze the separate FP64 shape jobs and 768³ prediction |
| `jobs JOBS OUTPUT` | Execute an explicit ordered companion cohort, stopping on the first unsuccessful case |
| `tensor-plan NATIVE_SUMMARY OUTPUT` | Freeze the bounded 12-mode Tensor Core-only setup, requiring existing native complete-GEMM evidence |
| `tensor-run SETUP_JSON OUTPUT` | Check the exact Tensor Core mode/shape/round queue before GPU work, then execute 108 cases; no full-FP32 phase |
| `tensor-profile-plan SETUP_JSON COHORT OUTPUT_JSON` | Select every distinct measured mode/shape/opaque algorithm for separate profiling |
| `tensor-audit RUN_ROOT OUTPUT_JSON` | Check all 540 trials and require a validated native Tensor Core replay for every measured algorithm variant |
| `tensor-theory RUN_ROOT MODEL_JSON OUTPUT_JSON` | Offline per-mode/shape work, bytes, arithmetic intensity, conditional compute/roofline scenarios, tile/wave factors and measured-rate comparison; joins existing L2 evidence |
| `outputs-prepare OUTPUT` | Probe BF16/FP32 outputs and check the documented cuBLASLt contract before four exhaustive correctness cases per eligible row; retain native FP16/INT8 companions |
| `outputs-plan NATIVE_SUMMARY OUTPUT` | Require per-output native GEMM evidence; freeze bounded shape jobs, theoretical calculations and predictions |
| `outputs-run SETUP_JSON OUTPUT` | Guard the exact discovery queue and run three rounds of five trials per row/shape |
| `outputs-confirm-plan RUN_ROOT OUTPUT_JSON` | Freeze the union of paired outputs' top-two and predicted shapes for matched confirmation |
| `outputs-profile-plan RUN_ROOT OUTPUT_JSON` | Select every distinct discovery/confirmation descriptor for separate native attribution |
| `outputs-audit RUN_ROOT OUTPUT_JSON` | Verify both complete cohorts and all selected native replays; report leading groups, per-output theory and matched-shape ratios |
| `fixed-plan DISCOVERY OUTPUT_JSON` | Freeze 45 neighboring-shape jobs using five saved algorithms without retuning |
| `rounding-compile OUTPUT` | Compile the single-product FP16 MMA rounding diagnostic |
| `rounding-execute COMPILED OUTPUT` | Verify fragment placement, then compare eight rounding cases with nearest-even and toward-zero models; three replays per case |

The first attempt stopped at FP16/FP32-output 6144³ numerical validation.
Inventory, small validation, native probes, prediction generation, sweep
stop behavior, partial audit, numerical diagnosis and four saved-algorithm
Nsight captures were exercised. Split-K variants pass the original FP16
criterion; the revised floating-point search also passed the large preflight.
The expanded sweep was stopped at the user's direction after 712 cases;
the complete-cohort confirmation queue was cancelled. The revised small
roofline controls use explicit `jobs`, not the older `sweep`/`confirm`/`fp64-plan`
commands, which retain their original large-shape behavior. The two small
cohorts and 14 saved-algorithm profiles completed and were audited. All 61
instruction forms passed their exact controls after correcting E2M1 byte
padding; six lower to INT8. The rounding diagnostic also completed. These
register probes do not replace complete-GEMM shape coverage.
Use `tensor-plan`/`tensor-run` for the original bounded three-shape comparison;
the paired-output follow-up uses the `outputs-*` flow below.
The generic `jobs` command and historical control planners remain diagnostic
tools; they do not enforce the current comparison's arithmetic-mode boundary.
The Tensor Core planner reads the original native-summary artifact and checks
the corresponding validated GEMM results/captures. Its setup and prediction
files belong in the external run directory, frozen before timing.
New plans embed [theory-model.json](../theory-model.json) and per-candidate
calculations. The default 2.4 GHz clock and operation-rate scenarios are
explicit assumptions; unresolved per-mode GB10 rates are not hardware peaks.
`tensor-theory` uses the model file named on the command line and existing
`measurement/` and `traffic-audit.json` evidence, without GPU execution.
Custom `tensor_rate_assumptions` entries use exact mode names and require a
positive `ops_per_cycle_per_sm` and a nonempty `basis`. They remain conditional.
The bounded setup completed all 108 cases / 540 trials, and `tensor-audit`
verified native Tensor Core execution for all 102 selected configuration
variants. `roofline-analyze` joined their separate traffic and occupancy captures.
Do not use preliminary results as a complete ranking or silently rerun the
failed case with weaker acceptance rules.

Source, binary, protocol and prediction snapshots accompany the raw attempt.
The paired-output follow-up uses `outputs-prepare`, the existing `native` and
`summarize-native` commands, then `outputs-plan`/`outputs-run`. Execute the
frozen confirmation jobs with `jobs`; summarize each cohort separately and
use `profile-jobs`/`export-profiles` before `outputs-audit`. Its lower-precision
shape list has eight candidates; TF32 retains three small rectangles. No
full-FP32 CUDA-core or FP64 row is added. See the
[declared output comparison](../plan.md#bf16fp32-output-and-shape-gap-declared-2026-10-10).
Later analysis-driver additions do not replace that frozen measured binary.
See the [protocol](../protocol.md) for numerical limits and input encodings and
the [single maintained report](../../../docs/final-report.md#gb10-gemm-shapes-001-execution-2026-10-10)
for observations and external evidence. No raw measurements belong in Git.
