//! A bounded Tensor Core-only cohort, separate from historical CUDA-core controls.
use super::*;

const PHASE: &str = "tensor-only-small-shape-comparison";

fn modes() -> Result<Vec<Value>> {
    let old: Vec<Value> = serde_json::from_str(include_str!("../../eligible-modes.json"))
        .map_err(|e| e.to_string())?;
    // This historical manifest already has native GEMM evidence. Do not infer
    // support for arbitrary new modes from a non-PEDANTIC compute enum.
    Ok(old.into_iter().filter(|m| m["compute"] != 69).collect())
}

fn jobs(modes: &[Value]) -> Vec<Value> {
    let mut jobs = vec![];
    for round in 0..3 {
        for si in 0..3 {
            for mi in 0..modes.len() {
                jobs.push(json!({"mode":modes[(mi+round+si)%modes.len()],
                    "shape":{"m":1024,"n":([1280,1536,1792][(si+round)%3]),"k":1024},
                    "round":round+1,"phase":PHASE,"correctness":false,"profile":false}));
            }
        }
    }
    jobs
}

fn check_setup(setup: &Value) -> Result<()> {
    let approved = modes()?;
    if approved.len() != 12
        || setup["execution_path"] != "tensor_core"
        || setup["modes"] != json!(approved)
        || setup["jobs"] != json!(jobs(&approved))
    {
        return Err("Tensor Core setup mismatch: unapproved mode, shape, order or phase".into());
    }
    let evidence = setup["native_evidence"]
        .as_array()
        .ok_or("native evidence missing")?;
    if evidence.len() != approved.len() {
        return Err("native evidence count mismatch".into());
    }
    for (mode, proof) in approved.iter().zip(evidence) {
        if proof["mode"] != *mode
            || proof["eligible"] != true
            || !proof["metrics"]["sm__inst_executed_pipe_tensor.sum"]
                .as_f64()
                .is_some_and(|n| n.is_finite() && n > 0.)
        {
            return Err("Tensor Core GEMM evidence missing or mismatched".into());
        }
    }
    Ok(())
}

pub fn plan(native: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("refusing to overwrite Tensor Core plan".into());
    }
    let modes = modes()?;
    let source = run::read(native)?;
    let source = source.as_array().ok_or("native evidence array")?;
    let mut evidence = vec![];
    let mut predictions = vec![];
    let mut candidates = vec![];
    let theory_model = theory::Model::defaults()?;
    for m in &modes {
        let proof = source
            .iter()
            .find(|p| p["mode"] == *m)
            .ok_or("missing native row")?;
        let dir = Path::new(proof["evidence"].as_str().ok_or("native evidence path")?);
        let result = run::read(&dir.join("target/result.json"))?;
        if result["mode"] != *m
            || result["selected"]["validation"]["passed"] != true
            || result["selected"]["validation"]["samples"].as_u64()
                != Some(
                    result["shape"]["m"].as_u64().ok_or("native M")?
                        * result["shape"]["n"].as_u64().ok_or("native N")?,
                )
            || run::read(&dir.join("target/status.json"))?["success"] != true
            || !dir.join("native.ncu-rep").is_file()
        {
            return Err("native complete-GEMM validation/capture missing".into());
        }
        evidence.push(proof.clone());
        predictions.push(json!({"mode":m,"predictions":[{"shape":{"m":1024,"n":1536,"k":1024}}]}));
        for n in [1280_usize, 1536, 1792] {
            let mode: Mode = serde_json::from_value(m.clone()).map_err(|e| e.to_string())?;
            let q = mode
                .gemm()?
                .footprint(Shape {
                    m: 1024,
                    n,
                    k: 1024,
                })?
                .total;
            candidates.push(json!({"mode":m,"shape":{"m":1024,"n":n,"k":1024},
                "nominal_bytes_including_scalar_scale_storage":q,
                "compulsory_ops_per_byte":2.0*1024.0*n as f64*1024.0/q as f64,
                "theory":theory::evaluate(&theory_model, &serde_json::from_value(m.clone()).map_err(|e|e.to_string())?, Shape{m:1024,n,k:1024},q as u64,None)?,
                "blocks_if_128x256":8*n/256,"blocks_if_128x128":8*n/128}));
        }
    }
    let setup = json!({"experiment":"GB10-GEMM-SHAPES-001","created_ms":now(),
        "execution_path":"tensor_core","phase":PHASE,"modes":modes,
        "native_evidence_source":native,"native_evidence":evidence,"jobs":jobs(&modes),
        "cases":108,"trials":540,"nominal_model":candidates,"theory_model":theory_model,
        "hypothesis":"The middle rectangle leads conditionally on 128x256 or 128x128 tiles, split-K=1 and one block per SM. All encoded operands/output fit within 24 MiB nominally; increasing compulsory intensity alone does not imply increasing throughput. Different chosen kernels or residency can invalidate the wave prediction.",
        "prior_evidence":"Earlier small TF32 controls and the stopped 712-case Tensor Core sweep; local reproduction, not a blind global prediction.",
        "scope":"Twelve implemented native GEMM modes only. Full FP32 excluded. FP64 timing companion, register-only modes and sparse implementations remain outside this cohort. No physical-core saturation claim.",
        "stopping_rule":"Stop on first failure; fixed 108 cases; no automatic shape extension or CUDA-core phase."});
    check_setup(&setup)?;
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    run::write(&out.join("setup.json"), &setup)?;
    run::write(
        &out.join("predictions.json"),
        &json!({"experiment":"GB10-GEMM-SHAPES-001","rows":predictions}),
    )?;
    println!("Frozen 12 Tensor Core modes, 108 cases / 540 trials; full FP32 excluded");
    Ok(())
}

pub fn execute(setup: &Path, out: &Path) -> Result<()> {
    let setup = run::read(setup)?;
    check_setup(&setup)?; // Check the entire queue before telemetry or CUDA access.
    let jobs_file = out.with_extension("tensor-jobs.json");
    if jobs_file.exists() || out.exists() {
        return Err("Tensor Core run output exists".into());
    }
    run::write(&jobs_file, &setup["jobs"])?;
    run::jobs(&jobs_file, out)
}

pub(crate) fn collect(setup: &Path, cohort: &Path) -> Result<Vec<analysis::Group>> {
    let setup = run::read(setup)?;
    check_setup(&setup)?;
    if run::read(&cohort.join("ordered-jobs.json"))? != setup["jobs"] {
        return Err("measured queue differs from Tensor Core setup".into());
    }
    for (i, job) in setup["jobs"].as_array().unwrap().iter().enumerate() {
        let dir = cohort.join(format!("case-{i:04}"));
        let result = run::read(&dir.join("result.json"))?;
        if run::read(&dir.join("job.json"))? != *job
            || result["mode"] != job["mode"]
            || result["shape"] != job["shape"]
            || result["selected"]["validation"]["passed"] != true
        {
            return Err("Tensor Core job/result mismatch".into());
        }
    }
    analysis::collect(cohort)
}

pub fn profiles(setup: &Path, cohort: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("profile job output exists".into());
    }
    let groups = collect(setup, cohort)?;
    profile_groups(groups, out)
}

pub(crate) fn profile_groups(groups: Vec<analysis::Group>, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("profile job output exists".into());
    }
    let selected =
        flops_ceiling::profiling::distinct_selections(groups.into_iter().flat_map(|g| g.files))?;
    let jobs = selected.into_iter().map(|(file, r)| {
        json!({"mode":r["mode"],"shape":r["shape"],"replay":file,
            "profile":true,"correctness":false,"phase":"tensor-only-attribution",
            "metrics":"sm__inst_executed_pipe_tensor.sum,sm__inst_executed_pipe_fma.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,gpu__time_duration.sum"})
    }).collect::<Vec<_>>();
    run::write(out, &json!(jobs))?;
    println!("Frozen {} distinct selected-algorithm captures", jobs.len());
    Ok(())
}

pub fn audit(root: &Path, out: &Path) -> Result<()> {
    let groups = collect(&root.join("design/setup.json"), &root.join("measurement"))?;
    let verified = verify_profiles(&root.join("profile-analysis/summary.json"), &groups)?;
    run::write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","source":root,
        "modes":12,"groups":groups.len(),"cases":108,"trials":540,
        "selected_variants_with_native_counter_evidence":verified,
        "full_fp32_cases":0,"audit":"Exact Tensor Core-only setup, all 3x5 trials and validations checked; every selected variant replayed with positive Tensor Core counters. Supporting CUDA-core instructions are permitted. Local three-shape comparison, not an all-mode or global-optimum claim."}),
    )?;
    println!("PASS: 108 Tensor Core cases, 540 trials, {verified} native selected variants");
    Ok(())
}

pub(crate) fn verify_profiles(source: &Path, groups: &[analysis::Group]) -> Result<usize> {
    flops_ceiling::profiling::verify_coverage(
        source,
        groups.iter().flat_map(|g| g.files.iter().cloned()),
        &flops_ceiling::profiling::EvidencePolicy {
            counter: "sm__inst_executed_pipe_tensor.sum",
            measured_launches: 3,
            minimum_positive_launches: 3,
            positive_launch_multiple: 3,
            require_sass: true,
        },
    )
}
