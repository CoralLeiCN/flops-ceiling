# Experiment harness

Rust/Cargo driver for `GB10-GEMM-SHAPES-001`. It consumes `flops-ceiling` through a Cargo path dependency and public APIs.
The package owns GEMM execution, encoding, validation, timing, replay and shared
analysis; this driver owns study policy, jobs, diagnostics and interpretation.
Saved replay requires records from the current package API; historical evidence
retains its frozen implementation. For the ordered procedure, exact artifact
paths, frozen build and checks between stages, use the
[experiment manual](../protocol.md). For a development build from the repository root:

```sh
cargo build --release --offline --locked --manifest-path experiments/gb10-gemm-shapes/harness/Cargo.toml
```

For development, invoke subcommands through `cargo run --release --offline
--locked --manifest-path experiments/gb10-gemm-shapes/harness/Cargo.toml --`.
For a recorded comparison, use the manual's frozen Cargo-built executable
throughout. All output directories must be unique external artifact locations.
Paths below are arguments, not literal output names. The CLI uses positional
arguments; provide every argument shown in the table.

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

## Scope and interpretation

The manual provides the [paired-output walkthrough](../protocol.md#run-the-paired-output-comparison)
and [three-shape alternative](../protocol.md#alternative-the-common-three-shape-comparison).
Separate small FP32/TF32 controls use the
[bounded diagnostic plan](../plan.md#bounded-rooflinewave-control-declared-before-execution);
they are not a phase of either Tensor Core comparison.

The [plan](../plan.md) owns shape lists, ordering and queue status. Historical
`sweep`, `confirm`, `preflight`, `fixed-plan` and `fp64-plan` commands retain
large-case behavior and are not current execution queues. Generic `jobs` does
not enforce the Tensor Core arithmetic boundary; use the guarded setup runners
for that comparison.

Plans embed [theory-model.json](../theory-model.json) and candidate calculations.
`tensor-theory RUN_ROOT MODEL_JSON OUTPUT_JSON` audits existing `measurement/`
and `traffic-audit.json` evidence without GPU execution. Exact mode-name rate
overrides require a positive `ops_per_cycle_per_sm` and nonempty `basis`; the
[specification](../spec.md#calculations-accompanying-each-gemm-test) explains their
conditional meaning.

Refer to the manual for numerical/timing rules
and the [results report](../../../docs/final-report.md) for measured findings
and external evidence. Driver additions do not relabel historical measurements.
