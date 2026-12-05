# Experiment manual: GB10 GEMM shapes

`GB10-GEMM-SHAPES-001` · Reviewed 2026-10-17 (Europe/London).

Use this manual to prepare, execute, check and report a comparison. The
[specification](spec.md#required-answers-and-evidence) defines what we want to
learn; the [plan](plan.md#execution-status-and-bounds) selects the comparisons
and records which are completed, stopped or proposed. The walkthrough below
uses the implemented paired-output comparison, with a smaller Tensor Core-only
alternative. These are reproduction procedures, not newly scheduled runs.

Read the [numerical rules](#inputs-and-numerical-acceptance) and
[timing rules](#tuning-and-measurement) before executing. The
[command reference](harness/README.md) covers additional diagnostics. Historical
artifacts retain their original protocol, source and binary; current saved
replay requires records produced by the current package API.

## Choose the question and freeze the comparison

Start from a remaining uncertainty or a stated reproduction purpose. Record the
question, hypothesis, prediction, controlled variables, shape/mode bounds,
repetitions, confirmation selection and expected evidence in the
[plan](plan.md#declaring-a-follow-up). Use the specification's calculations to
justify the candidate set before tuning. Keep model assumptions separate from
device observations and disclose historical results that informed a prediction.

The current drivers have fixed candidate lists and wave/cache predictions;
they also emit conditional roofline calculations. They do not implement an
automatic roofline-based shape search. A new candidate set needs a matching
driver and plan change before freezing the source. Do not edit generated jobs
to bypass a guarded runner. The stopped broad sweep and the cancelled FP64
queue remain outside the current execution plan.

## Prepare the host and evidence directory

The implemented capture workflow targets this DGX Spark host. It requires:

- Rust/Cargo compatible with the package's Rust 1.89 minimum and cached locked
  dependencies for `--offline`; CUDA runtime/cuBLASLt and the NVIDIA driver.
- CUDA libraries at `/usr/local/cuda-13.0` and Nsight Compute at
  `/opt/nvidia/nsight-compute/2025.3.1/ncu`, matching the harness's container mounts.
- Docker with GPU access, profiler counter permissions and the already installed
  image `sha256:110ad45e7872397f337ea5714e6c97c400852938a9b8f258bcc27cab07182b0c`.
  The harness launches it with networking disabled and `SYS_ADMIN` for profiling.
- Write access to the external evidence root below, sufficient storage for raw
  profiles and exclusive use of the GPU for benchmark/profiler work. Record
  background graphics activity and automatic clocks; preserve clock/power/fan
  settings throughout the comparison.

These paths are study configuration in [run.rs](harness/src/run.rs). Moving to
another host requires updating and recording that configuration before freezing
the build. Do not silently substitute libraries or the profiler image.

Commit the intended source, lockfiles, specification and plan first: the recipe
builds the committed snapshot. Review untracked files for any required source
that would otherwise be omitted. Run the following blocks from the repository
root in one Bash session or a script, stopping at each review point. Select one
measurement route per attempt directory. All paths passed to the harness are
absolute because saved replay and container mounts depend on them.

```sh
set -euo pipefail
study_repo="$(git rev-parse --show-toplevel)"
cd "$study_repo"
study_archive=/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes
study_run="$study_archive/runs/$(date -u +%Y-%m-%dT%H-%M-%SZ)-paired-outputs"
mkdir -p "$study_archive/runs"
mkdir "$study_run"
mkdir "$study_run/commands" "$study_run/source"

run_step() {
    local label="$1"
    shift
    local record="$study_run/commands/$label"
    local rc
    test ! -e "$record.command"
    printf '%q ' "$@" > "$record.command"
    printf '\n' >> "$record.command"
    date -u +%Y-%m-%dT%H:%M:%SZ > "$record.started"
    if "$@" > "$record.stdout" 2> "$record.stderr"; then
        rc=0
    else
        rc=$?
    fi
    date -u +%Y-%m-%dT%H:%M:%SZ > "$record.finished"
    printf '%s\n' "$rc" > "$record.exit"
    if [ "$rc" -ne 0 ]; then
        cat "$record.stderr" >&2
        return "$rc"
    fi
}

export CUDA_HOME=/usr/local/cuda-13.0
export CUBLAS_LIB_DIR="$CUDA_HOME/lib64"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
printf 'CUDA_HOME=%s\nCUBLAS_LIB_DIR=%s\nLD_LIBRARY_PATH=%s\n' \
    "$CUDA_HOME" "$CUBLAS_LIB_DIR" "$LD_LIBRARY_PATH" > "$study_run/library-environment.txt"
run_step source-status git status --short --untracked-files=all
run_step source-clean git diff --quiet HEAD --
run_step revision git rev-parse HEAD
run_step source-archive git archive --format=tar --output="$study_run/source.tar" HEAD
run_step source-extract tar -xf "$study_run/source.tar" -C "$study_run/source"
run_step host uname -a
run_step rust rustc -Vv
run_step cargo cargo -V
run_step cuda "$CUDA_HOME/bin/nvcc" --version
run_step gpu nvidia-smi -q
run_step profiler /opt/nvidia/nsight-compute/2025.3.1/ncu --version
run_step docker docker version
run_step image docker image inspect \
    sha256:110ad45e7872397f337ea5714e6c97c400852938a9b8f258bcc27cab07182b0c
```

The helper records the exact argument vector in shell-quoted form, stdout,
stderr, UTC boundaries and exit status. It does not stream progress; inspect
the current stage's stdout file from another terminal. Use a new label for
each command. Stop on a failure and follow [failure handling](#stop-and-preserve-failures).
Save a short `declaration.md` in the attempt directory naming the experiment,
question, planned route and the frozen plan section. Record any relevant
environment overrides explicitly; do not dump credentials or the full environment.

### Build and freeze the executable

```sh
study_source="$study_run/source"
run_step build cargo build --release --offline --locked \
    --manifest-path "$study_source/experiments/gb10-gemm-shapes/harness/Cargo.toml" \
    --target-dir "$study_run/build"
cp "$study_run/build/release/gb10-gemm-shapes" "$study_run/gb10-gemm-shapes"
study_bin="$study_run/gb10-gemm-shapes"
run_step binary-libraries ldd "$study_bin"
run_step source-hashes sha256sum "$study_run/source.tar" "$study_bin" \
    "$study_source/Cargo.lock" \
    "$study_source/experiments/gb10-gemm-shapes/harness/Cargo.lock"
```

Check the build exit and library paths before GPU execution. The source archive
contains the model, plan and policy adapter; every stage below uses this same
Cargo-built executable, including child jobs and container captures. Do not
rebuild between discovery and confirmation. Each GPU case records queried
device properties and loaded CUDA/cuBLASLt identity in `device.json`.

For a fresh hardware/library inventory, run the following before preparation.
It writes `device.json` and `library-probes.jsonl`; descriptor availability
does not establish correct or native GEMM execution.

```sh
run_step inventory "$study_bin" inventory "$study_run/inventory"
```

## Prepare and establish native GEMM eligibility

The paired-output preparation can also supply native evidence for the smaller
12-row comparison. It probes the existing floating families with BF16/FP32
outputs and keeps the native FP16 and signed INT8 companions.

```sh
run_step prepare "$study_bin" outputs-prepare "$study_run/preparation"
```

Review `preparation/coverage.json`, `device.json` and
`validation/validated-modes.json`. Each admitted row must have all four small
correctness cases under `validation/`; each case has `result.json`,
`status.json`, `exit.json` and `process.log`. Contract or descriptor rejection
is a coverage outcome; an execution/numerical failure stops preparation. Record
missing planned rows explicitly before deciding whether the declared comparison
can proceed. Never silently reduce coverage or relax acceptance thresholds.

```sh
run_step native "$study_bin" native \
    "$study_run/preparation/validation" "$study_run/native"
run_step native-summary "$study_bin" summarize-native \
    "$study_run/preparation/validation" "$study_run/native" "$study_run/native-analysis"
```

Check `native/summary.json`, each `native.ncu-rep`, validated `target/result.json`
and `native-analysis/native-summary.json`. Eligible Tensor Core rows require
positive Tensor Core instruction counts. A successful command alone is not the
eligibility decision. These initial captures cover one small selected kernel
per row; the later profiles attribute every selected performance variant.

## Run the paired-output comparison

This route addresses best tested shapes and output effects. Its exact candidate
shapes, ordering and confirmation selection are in the
[paired-output plan](plan.md#bf16fp32-output-and-shape-gap-declared-2026-10-10).
Do not pre-create the command-owned output directories below.

### Freeze the design and run discovery

```sh
run_step design "$study_bin" outputs-plan \
    "$study_run/native-analysis/native-summary.json" "$study_run/design"
run_step design-hashes sha256sum \
    "$study_run/design/setup.json" "$study_run/design/predictions.json"
```

Before continuing, inspect `design/setup.json`: eligible modes, exact jobs,
case/trial counts, embedded theoretical calculations and scope must match the
declared comparison. Inspect `design/predictions.json` for the preserved
wave/cache hypothesis. No full-FP32 or FP64 jobs belong here; TF32 stays within
its small rectangles. Record this review in the attempt's declaration.

```sh
run_step discovery "$study_bin" outputs-run \
    "$study_run/design/setup.json" "$study_run/measurement"
```

Check `measurement/completed.json` against the setup counts, the parent command
exit, case validation/exit records and `measurement/telemetry.csv`. The runner
also saves the exact queue in `measurement/ordered-jobs.json`. An absent
completion marker or missing case is an incomplete run, not a partial ranking.

### Select and run independent confirmation

```sh
run_step confirmation-plan "$study_bin" outputs-confirm-plan \
    "$study_run" "$study_run/confirmation-jobs.json"
run_step confirmation-hash sha256sum "$study_run/confirmation-jobs.json"
```

The planner audits discovery before selecting the paired union of leaders and
predictions. Review the generated jobs and printed case/trial counts before
execution. Keep the same executable, inputs, policy and hardware settings.
The generic `jobs` runner does not enforce Tensor Core eligibility itself; here
its input is specifically the output of `outputs-confirm-plan`.

```sh
run_step confirmation "$study_bin" jobs \
    "$study_run/confirmation-jobs.json" "$study_run/confirmation"
```

Check `confirmation/completed.json`, case records and telemetry as for
discovery. Keep the two phases' rates separate.

### Profile selected algorithms and audit

```sh
run_step profile-plan "$study_bin" outputs-profile-plan \
    "$study_run" "$study_run/profile-jobs.json"
run_step profile-hash sha256sum "$study_run/profile-jobs.json"
```

Review the job count before launching profiles. The planner selects every
distinct measured mode/shape/algorithm from both phases.

```sh
run_step profiles "$study_bin" profile-jobs \
    "$study_run/profile-jobs.json" "$study_run/profiles"
run_step profile-export "$study_bin" export-profiles \
    "$study_run/profiles" "$study_run/profile-analysis"
run_step audit "$study_bin" outputs-audit "$study_run" "$study_run/audit.json"
```

Each capture uses three single-GEMM replays of the saved selection, with no retuning. Exports
include per-kernel counters and SASS. The final audit requires complete cohorts
and matching validated native replays, then writes confirmation rankings,
leading groups, prediction comparisons and matched-output ratios to `audit.json`.

These relative names are consumed by the audit and must be retained:

```text
RUN_ROOT/
  design/setup.json, predictions.json
  measurement/ordered-jobs.json, completed.json, telemetry.csv, case-*/
  confirmation-jobs.json
  confirmation/ordered-jobs.json, completed.json, telemetry.csv, case-*/
  profile-jobs.json
  profiles/profile-*/capture.ncu-rep, target/, exit.json
  profile-analysis/summary.json, exported CSV and SASS
  audit.json
```

## Alternative: the common three-shape comparison

For the original 12-row Tensor Core setup, use a fresh attempt directory and
the same build/preparation/native steps. Replace the paired-output route with
the commands below. This comparison has no independent confirmation phase;
its local rankings and descriptive leading-group rule apply only to its three
declared shapes.

```sh
run_step design "$study_bin" tensor-plan \
    "$study_run/native-analysis/native-summary.json" "$study_run/design"
run_step design-hashes sha256sum \
    "$study_run/design/setup.json" "$study_run/design/predictions.json"
```

Review the frozen setup before proceeding: it must contain 12 approved Tensor
Core rows, 108 cases and 540 trials, with no full-FP32 phase.

```sh
run_step measurement "$study_bin" tensor-run \
    "$study_run/design/setup.json" "$study_run/measurement"
```

Check completion counts, case validation/exits and telemetry before selecting
profiles. The profile planner also audits the measured queue.

```sh
run_step profile-plan "$study_bin" tensor-profile-plan \
    "$study_run/design/setup.json" "$study_run/measurement" "$study_run/profile-jobs.json"
run_step profile-hash sha256sum "$study_run/profile-jobs.json"
```

Review the selected job count, then capture, export and audit:

```sh
run_step profiles "$study_bin" profile-jobs \
    "$study_run/profile-jobs.json" "$study_run/profiles"
run_step profile-export "$study_bin" export-profiles \
    "$study_run/profiles" "$study_run/profile-analysis"
run_step audit "$study_bin" tensor-audit "$study_run" "$study_run/audit.json"
run_step rankings "$study_bin" summarize \
    "$study_run/measurement" "$study_run/design/predictions.json" "$study_run/rankings"
run_step traffic "$study_bin" roofline-analyze "$study_run" "$study_run/traffic-audit.json"
run_step theory "$study_bin" tensor-theory "$study_run" \
    "$study_source/experiments/gb10-gemm-shapes/theory-model.json" "$study_run/theory.json"
```

`tensor-audit` checks eligibility/coverage; `rankings/summary.json`
contains statistics and round means. Apply the declared leading-group rule
when interpreting those rankings. `roofline-analyze` joins exported L2 traffic
and telemetry; `tensor-theory` requires that `traffic-audit.json` and uses the
frozen model. These analysis commands add no GPU measurements. Profiler-derived
traffic remains diagnostic, and an unavailable required metric leaves that
analysis unresolved rather than supplying a zero.

## Audit and report

Before adding a conclusion to the [single results report](../../docs/final-report.md),
check the following against the specification's learning question:

| Check | Evidence to retain |
| --- | --- |
| Declared comparison completed | Frozen source/binary/model hashes, exact jobs, parent exits, completed counts and successful cohort audit |
| Numerical and native eligibility | Per-case validation and matching saved-selection profiler evidence; excluded/unsupported rows listed separately |
| Performance conclusion | Per-row latency and useful rate, round means/sample variability, discovery and confirmation separately, search bounds and leading groups |
| Prediction evaluated | Original predicted shapes, measured gap, whether the assumed tile/residency/traffic occurred, and supported/contradicted/unresolved outcome |
| Explanation justified | Controlled comparisons plus actual kernel/counter evidence; remaining confounders and missing metrics stated |
| Reproducible record | Exact commands, UTC times, device/library/toolchain identity, telemetry, settings, raw paths and indexed journal entry |

Use audited unprofiled rates for rankings. Preserve output/accumulator/scaling
distinctions and use matched shapes for output ratios. Present confirmed
leaders as best tested within the declared bounds; retain failed predictions
and incomplete coverage. Summarize by question, linking each conclusion to its
evidence instead of repeating a run diary. Update plan status and the external
journal index following [AGENTS.md](AGENTS.md). Do not copy result tables into
this manual or the command reference.

## Stop and preserve failures

Stop a measurement queue at its first unsuccessful case. Inspect the parent
command logs, case `exit.json`, `status.json` and `process.log`; early failures
can leave some records absent. A successful profiler export is not a complete
coverage check: the final audit must account for every required saved selection.
Neither successful sibling cases nor a profiler duration can replace a missing
measurement.

Preserve the attempt and record the command, error, environment, diagnosis,
attempted fix and verification state in a new indexed external journal entry
before ending the session. Inventory rejections remain capability observations;
execution, validation and capture failures remain failures. Do not resume into
an existing directory or weaken numerical rules. After a fix, freeze the changed
source/plan as needed and create a new UTC-stamped attempt linked to the failed
one. Historical `audit-partial`/`audit-stopped` commands expect their original
broad-sweep layouts; they are not generic recovery commands for these routes.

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
