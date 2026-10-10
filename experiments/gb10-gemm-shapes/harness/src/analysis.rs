use super::*;
use std::collections::BTreeMap;

#[derive(Clone)]
pub struct Group {
    pub mode: Mode,
    pub shape: Shape,
    pub rates: Vec<f64>,
    pub rounds: Vec<Value>,
    pub files: Vec<std::path::PathBuf>,
}
fn stats(x: &[f64]) -> Value {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt();
    json!({"mean":mean,"sample_sd":sd,"n":x.len(),"min":x.iter().copied().reduce(f64::min),"max":x.iter().copied().reduce(f64::max)})
}
fn mean(g: &Group) -> f64 {
    g.rates.iter().sum::<f64>() / g.rates.len() as f64
}
pub fn partial(root: &Path, out: &Path) -> Result<()> {
    let jobs = run::read(&root.join("discovery/ordered-jobs.json"))?;
    let planned = jobs.as_array().ok_or("ordered jobs missing")?.len();
    let mut dirs = fs::read_dir(root.join("discovery"))
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_dir())
        .collect::<Vec<_>>();
    dirs.sort();
    let (mut completed, mut trials, mut candidate_passed, mut candidate_failed) = (0, 0, 0, 0);
    let mut failure = None;
    for (i, dir) in dirs.iter().enumerate() {
        let job = run::read(&dir.join("job.json"))?;
        if job != jobs[i] {
            return Err("job order mismatch".into());
        }
        let exit = run::read(&dir.join("exit.json"))?;
        let status = run::read(&dir.join("status.json"))?;
        if !exit["success"].as_bool().unwrap_or(false) {
            if i + 1 != dirs.len() || status["success"] != false {
                return Err("continued after failure".into());
            }
            let error = status["error"].as_str().ok_or("missing error")?;
            let candidates: Value = serde_json::from_str(
                error
                    .strip_prefix("no validated candidate: ")
                    .ok_or("unexpected failure")?,
            )
            .map_err(|e| e.to_string())?;
            failure =
                Some(json!({"directory":dir,"job":job,"status":status,"candidates":candidates}));
            continue;
        }
        let r = run::read(&dir.join("result.json"))?;
        if r["validation_after"]["passed"] != true
            || r["profile"] != false
            || r["saved_algorithm_replay"] != false
        {
            return Err("invalid ranking result".into());
        }
        let s: Shape = serde_json::from_value(r["shape"].clone()).map_err(|e| e.to_string())?;
        let work = 2.0 * s.m as f64 * s.n as f64 * s.k as f64;
        let rates = r["rates"].as_array().ok_or("missing rates")?;
        let ms = r["gpu_ms"].as_array().ok_or("missing times")?;
        if rates.len() != 5 || ms.len() != 5 {
            return Err("trial count mismatch".into());
        }
        for (rate, t) in rates.iter().zip(ms) {
            let t = t.as_f64().ok_or("invalid time")?;
            let rate = rate.as_f64().ok_or("invalid rate")?;
            if t <= 0. || !rate.is_finite() || (rate - work / t / 1e9).abs() > 1e-7 {
                return Err("FLOP/timing audit failed".into());
            }
        }
        let expected = if s.m <= 3072 && s.n <= 3072 && s.k <= 3072 {
            1000
        } else {
            100
        };
        if r["iterations"] != expected
            || r["warmup"] != 100
            || r["tune_iterations"] != 20
            || r["tune_trials"] != 3
            || r["tune_warmup"] != 10
            || job["round"] != 1
        {
            return Err("timing/round contract mismatch".into());
        }
        for c in r["candidates"].as_array().ok_or("candidates missing")? {
            if c["validation"]["passed"] == true {
                candidate_passed += 1;
            } else if c["validation"]["passed"] == false {
                candidate_failed += 1;
            }
        }
        completed += 1;
        trials += rates.len();
    }
    let mut telemetry = serde_json::Map::new();
    let text =
        fs::read_to_string(root.join("discovery/telemetry.csv")).map_err(|e| e.to_string())?;
    let rows = text
        .lines()
        .skip(1)
        .map(run::csv)
        .filter(|v| v.len() == 9)
        .collect::<Vec<_>>();
    for (idx, key) in [
        (3, "temperature_c"),
        (4, "utilization_percent"),
        (5, "power_w"),
        (6, "sm_clock_mhz"),
        (7, "memory_clock_mhz"),
        (8, "power_limit_w"),
    ] {
        let values = rows
            .iter()
            .filter_map(|row| {
                row[idx]
                    .trim()
                    .split_whitespace()
                    .next()?
                    .parse::<f64>()
                    .ok()
            })
            .collect::<Vec<_>>();
        telemetry.insert(key.into(),json!({"available_samples":values.len(),"unavailable_samples":rows.len()-values.len(),"min":values.iter().copied().reduce(f64::min),"max":values.iter().copied().reduce(f64::max)}));
    }
    if failure.is_none() || root.join("discovery/completed.json").exists() {
        return Err("expected stopped incomplete cohort".into());
    }
    run::write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","planned_results":planned,"completed_results":completed,"measured_trials":trials,"passed_candidate_validations_completed_cases":candidate_passed,"failed_candidate_validations_completed_cases":candidate_failed,"failure":failure,"telemetry_samples":rows.len(),"telemetry":telemetry,"audit":"ordered prefix only, stopped at first failed case, five valid trials per completed case, FLOP/timing contract checked; no winner or confirmation claim"}),
    )?;
    println!(
        "PASS partial-cohort audit: {completed}/{planned} results, {trials} trials; failure preserved; no winner"
    );
    Ok(())
}
pub fn collect(root: &Path) -> Result<Vec<Group>> {
    let jobs = run::read(&root.join("ordered-jobs.json"))?;
    let jobs = jobs.as_array().ok_or("missing ordered jobs")?;
    let completed = run::read(&root.join("completed.json"))?;
    if completed["results"].as_u64() != Some(jobs.len() as u64) {
        return Err("incomplete cohort".into());
    }
    let mut groups: BTreeMap<(String, String), Group> = BTreeMap::new();
    let mut total = 0;
    for e in fs::read_dir(root).map_err(|e| e.to_string())? {
        let dir = e.map_err(|e| e.to_string())?.path();
        if !dir.is_dir() || !dir.join("result.json").exists() {
            continue;
        }
        let r = run::read(&dir.join("result.json"))?;
        let job = run::read(&dir.join("job.json"))?;
        if r["profile"] != false
            || r["validation_after"]["passed"] != true
            || run::read(&dir.join("exit.json"))?["success"] != true
        {
            return Err(format!("invalid result {}", dir.display()));
        }
        let mode: Mode = serde_json::from_value(r["mode"].clone()).map_err(|e| e.to_string())?;
        let shape: Shape = serde_json::from_value(r["shape"].clone()).map_err(|e| e.to_string())?;
        let rates: Vec<f64> =
            serde_json::from_value(r["rates"].clone()).map_err(|e| e.to_string())?;
        let ms: Vec<f64> =
            serde_json::from_value(r["gpu_ms"].clone()).map_err(|e| e.to_string())?;
        if rates.len() != 5
            || ms.len() != 5
            || r["warmup"] != if mode.compute == 70 { 2 } else { 100 }
            || r["tune_trials"]
                != if r["saved_algorithm_replay"] == true {
                    0
                } else {
                    3
                }
            || r["tune_iterations"]
                != if r["saved_algorithm_replay"] == true {
                    0
                } else if mode.compute == 70 {
                    1
                } else {
                    20
                }
            || r["tune_warmup"]
                != if r["saved_algorithm_replay"] == true {
                    0
                } else if mode.compute == 70 {
                    2
                } else {
                    10
                }
        {
            return Err("timing contract mismatch".into());
        }
        let expected_iterations = if mode.compute == 70 {
            1
        } else if shape.m <= 3072 && shape.n <= 3072 && shape.k <= 3072 {
            1000
        } else {
            100
        };
        if r["iterations"] != expected_iterations {
            return Err("iteration count mismatch".into());
        }
        let work = 2.0 * shape.m as f64 * shape.n as f64 * shape.k as f64;
        for (rate, ms) in rates.iter().zip(ms.iter()) {
            if !rate.is_finite() || *ms <= 0. || (*rate - work / ms / 1e9).abs() > 1e-7 {
                return Err("operation/timing audit failed".into());
            }
        }
        let g = groups
            .entry((mode.name.clone(), shape.name()))
            .or_insert_with(|| Group {
                mode,
                shape,
                rates: vec![],
                rounds: vec![],
                files: vec![],
            });
        g.rates.extend(rates);
        g.rounds.push(json!({"round":job["round"],"mean":r["mean_rate"],"selected":r["selected"],"footprints":r["footprints"],"validation":r["validation_after"]}));
        g.files.push(dir.join("result.json"));
        total += 1;
    }
    if total != jobs.len()
        || groups
            .values()
            .any(|g| g.rates.len() != 15 || g.rounds.len() != 3)
    {
        return Err(format!(
            "expected 3x5 trials per group; results {total}/{}",
            jobs.len()
        ));
    }
    for g in groups.values() {
        let mut rounds = g
            .rounds
            .iter()
            .filter_map(|v| v["round"].as_u64())
            .collect::<Vec<_>>();
        rounds.sort();
        if rounds != [1, 2, 3] {
            return Err("round coverage mismatch".into());
        }
    }
    Ok(groups.into_values().collect())
}
pub fn summarize(root: &Path, predictions: &Path, out: &Path) -> Result<()> {
    let groups = collect(root)?;
    let pred = run::read(predictions)?;
    let mut modes: BTreeMap<String, Vec<Group>> = BTreeMap::new();
    for g in groups {
        modes.entry(g.mode.name.clone()).or_default().push(g);
    }
    let mut rows = vec![];
    for (mode, mut gs) in modes {
        gs.sort_by(|a, b| mean(b).total_cmp(&mean(a)));
        let row = pred["rows"]
            .as_array()
            .ok_or("prediction rows")?
            .iter()
            .find(|p| p["mode"]["name"] == mode)
            .ok_or("prediction missing")?;
        let best = mean(&gs[0]);
        let mut entries = vec![];
        for (rank, g) in gs.iter().enumerate() {
            let s = json!(g.shape);
            let predicted = row["predictions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p["shape"] == s);
            entries.push(json!({"rank":rank+1,"shape":g.shape,"stats":stats(&g.rates),"rounds":g.rounds,"predicted":predicted,"percent_below_best":(1.0-mean(g)/best)*100.0,"source_files":g.files}));
        }
        rows.push(json!({"mode":gs[0].mode,"rankings":entries}));
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    run::write(
        &out.join("summary.json"),
        &json!({"experiment":"GB10-GEMM-SHAPES-001","source":root,"created_ms":now(),"rows":rows}),
    )?;
    println!("Audited {} modes; saved {}", rows.len(), out.display());
    Ok(())
}
pub fn confirm(discovery: &Path, predictions: &Path, binary: &Path, out: &Path) -> Result<()> {
    let groups = collect(discovery)?;
    let pred = run::read(predictions)?;
    let mut modes: BTreeMap<String, Vec<Group>> = BTreeMap::new();
    for g in groups {
        modes.entry(g.mode.name.clone()).or_default().push(g);
    }
    let mut selections = vec![];
    for (name, mut gs) in modes {
        gs.sort_by(|a, b| mean(b).total_cmp(&mean(a)));
        let mut shapes = vec![
            gs[0].shape,
            gs[1].shape,
            Shape {
                m: 4096,
                n: 4096,
                k: 4096,
            },
        ];
        let p = pred["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["mode"]["name"] == name)
            .ok_or("prediction missing")?;
        for s in p["predictions"].as_array().unwrap() {
            shapes.push(
                serde_json::from_value::<Shape>(s["shape"].clone()).map_err(|e| e.to_string())?,
            );
        }
        let mut seen = std::collections::BTreeSet::new();
        shapes.retain(|s| seen.insert(s.name()));
        selections.push((gs[0].mode.clone(), shapes));
    }
    let mut jobs = vec![];
    for tensor in [true, false] {
        let group = selections
            .iter()
            .filter(|(m, _)| m.tensor() == tensor)
            .collect::<Vec<_>>();
        for round in 0..3 {
            for mi in 0..group.len() {
                let (m, shapes) = group[(mi + round) % group.len()];
                for si in 0..shapes.len() {
                    let s = shapes[(si + round) % shapes.len()];
                    jobs.push(json!({"mode":m,"shape":s,"round":round+1,"phase":"confirmation","correctness":false,"profile":false,"benchmark_binary":binary}));
                }
            }
        }
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    run::write(&out.join("ordered-jobs.json"), &json!(jobs))?;
    let _telemetry = run::telemetry(out)?;
    for (i, job) in jobs.iter().enumerate() {
        let dir = out.join(format!("case-{i:04}"));
        if !run::child(job, &dir)? {
            return Err(format!("confirmation failed at {}; stopped", dir.display()));
        }
        println!(
            "confirmation {}/{} {} {} mean={}",
            i + 1,
            jobs.len(),
            job["mode"]["name"],
            job["shape"],
            run::read(&dir.join("result.json"))?["mean_rate"]
        );
    }
    run::write(
        &out.join("completed.json"),
        &json!({"results":jobs.len(),"trials":jobs.len()*5,"finished_ms":now()}),
    )?;
    Ok(())
}

pub fn numerical(root: &Path, out: &Path) -> Result<()> {
    let mut rows = vec![];
    for entry in fs::read_dir(root).map_err(|e| e.to_string())? {
        let dir = entry.map_err(|e| e.to_string())?.path();
        if !dir.join("records.json").exists() {
            continue;
        }
        let records = run::read(&dir.join("records.json"))?;
        let refs = run::read(&dir.join("reference.json"))?;
        let refs = refs.as_array().ok_or("reference array")?;
        let norm = refs
            .iter()
            .map(|r| r["reference_f64"].as_f64().unwrap().powi(2))
            .sum::<f64>();
        let rms = (norm / refs.len() as f64).sqrt();
        let mut cpu = serde_json::Map::new();
        for key in ["compensated_f64", "sequential_f32", "eight_way_f32"] {
            let mut err2 = 0.;
            let mut max_scaled = 0_f64;
            for r in refs {
                let expected = r["reference_f64"].as_f64().unwrap();
                let e = (r[key].as_f64().unwrap() - expected).abs();
                err2 += e * e;
                max_scaled = max_scaled.max(e / (1e-5 * expected.abs() + 5e-6 * rms).max(1e-12));
            }
            cpu.insert(
                key.into(),
                json!({"relative_rmse":(err2/norm).sqrt(),"max_scaled_error":max_scaled}),
            );
        }
        let algorithms=records.as_array().unwrap().iter().filter(|r|r["repeats"].is_array()).map(|r|{
            let reps=r["repeats"].as_array().unwrap();
            json!({"control":r["control"],"config":r["selected"]["config"],"all_three_pass":reps.iter().all(|v|v["validation"]["passed"]==true),"repeat_outputs_identical":reps.iter().all(|v|v["outputs"]==reps[0]["outputs"]),"validation":reps[0]["validation"]})
        }).collect::<Vec<_>>();
        rows.push(json!({"shape":dir.file_name().unwrap().to_string_lossy(),"executed_configurations":algorithms.len(),"cpu":cpu,"algorithms":algorithms}));
    }
    rows.sort_by_key(|r| r["shape"].as_str().unwrap().to_owned());
    run::write(out, &json!({"rows":rows,"created_ms":now(),"source":root}))
}

pub fn export_profiles(root: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut dirs = fs::read_dir(root)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|v| v.path()))
        .filter(|p| p.join("capture.ncu-rep").exists())
        .collect::<Vec<_>>();
    dirs.sort();
    let mut profiles = vec![];
    for dir in dirs {
        let name = dir.file_name().unwrap().to_string_lossy();
        let result = std::process::Command::new("/opt/nvidia/nsight-compute/2025.3.1/ncu")
            .arg("--import")
            .arg(dir.join("capture.ncu-rep"))
            .args(["--page", "details", "--csv"])
            .output()
            .map_err(|e| e.to_string())?;
        if !result.status.success() {
            return Err("profile export failed".into());
        }
        fs::write(out.join(format!("{name}.csv")), &result.stdout).map_err(|e| e.to_string())?;
        let mut kernels: BTreeMap<String, Value> = BTreeMap::new();
        for line in String::from_utf8_lossy(&result.stdout).lines().skip(1) {
            let f = run::csv(line);
            if f.len() < 15 {
                continue;
            }
            let r = kernels
                .entry(f[0].clone())
                .or_insert_with(|| json!({"kernel":f[4],"block":f[7],"grid":f[8],"metrics":{}}));
            r["metrics"][&f[12]] = json!({"unit":f[13],"value":f[14],"number":f[14].replace(',',"").parse::<f64>().ok()});
        }
        let sass = std::process::Command::new("/opt/nvidia/nsight-compute/2025.3.1/ncu")
            .arg("--import")
            .arg(dir.join("capture.ncu-rep"))
            .args(["--page", "source", "--print-source", "sass"])
            .output()
            .map_err(|e| e.to_string())?;
        fs::write(out.join(format!("{name}-sass.txt")), &sass.stdout).map_err(|e| e.to_string())?;
        fs::write(out.join(format!("{name}-sass.stderr")), &sass.stderr)
            .map_err(|e| e.to_string())?;
        profiles.push(json!({"source":dir,"job":run::read(&dir.join("job.json"))?,"kernels":kernels,"sass_export_exit":sass.status.code()}));
    }
    run::write(&out.join("summary.json"), &json!(profiles))
}

pub fn profile_selection(discovery: &Path, predictions: &Path, out: &Path) -> Result<()> {
    let groups = collect(discovery)?;
    let pred = run::read(predictions)?;
    let mut modes: BTreeMap<String, Vec<Group>> = BTreeMap::new();
    for g in groups {
        modes.entry(g.mode.name.clone()).or_default().push(g);
    }
    let mut jobs = vec![];
    for (name, gs) in modes {
        let mut shapes = std::collections::BTreeSet::new();
        shapes.insert("4096x4096x4096".to_owned());
        let mut leaders = gs.iter().collect::<Vec<_>>();
        leaders.sort_by(|a, b| mean(b).total_cmp(&mean(a)));
        for g in leaders.into_iter().take(2) {
            shapes.insert(g.shape.name());
        }
        for square in [true, false] {
            if let Some(g) = gs
                .iter()
                .filter(|g| (g.shape.m == g.shape.n && g.shape.n == g.shape.k) == square)
                .max_by(|a, b| mean(a).total_cmp(&mean(b)))
            {
                shapes.insert(g.shape.name());
            }
        }
        let prediction = pred["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["mode"]["name"] == name)
            .ok_or("prediction")?;
        for p in prediction["predictions"].as_array().unwrap() {
            let s: Shape = serde_json::from_value(p["shape"].clone()).map_err(|e| e.to_string())?;
            shapes.insert(s.name());
        }
        for transpose in [false, true] {
            let mut sweep = gs
                .iter()
                .filter(|g| {
                    g.shape.k == 4096
                        && if transpose {
                            g.shape.n == 1024 && [1280, 1536, 1792].contains(&g.shape.m)
                        } else {
                            g.shape.m == 1024 && [1280, 1536, 1792].contains(&g.shape.n)
                        }
                })
                .collect::<Vec<_>>();
            sweep.sort_by_key(|g| if transpose { g.shape.m } else { g.shape.n });
            if let Some(pair) = sweep.windows(2).max_by(|a, b| {
                ((mean(a[1]) / mean(a[0])).ln().abs())
                    .total_cmp(&((mean(b[1]) / mean(b[0])).ln().abs()))
            }) {
                shapes.insert(pair[0].shape.name());
                shapes.insert(pair[1].shape.name());
            }
        }
        for shape in shapes {
            let g = gs
                .iter()
                .find(|g| g.shape.name() == shape)
                .ok_or("profile shape")?;
            jobs.push(json!({"mode":g.mode,"shape":g.shape,"replay":g.files[0],"profile":true,"correctness":false,"metrics":"sm__inst_executed_pipe_tensor.sum,sm__inst_executed_pipe_fp64_op_dmma.sum,sm__inst_executed_pipe_fma.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__cycles_elapsed.avg.per_second,smsp__warps_eligible.avg.per_cycle_active"}));
        }
    }
    run::write(out, &json!(jobs))?;
    println!("Selected {} saved-algorithm profiling cases", jobs.len());
    Ok(())
}

pub fn compare(
    discovery: &Path,
    confirmation: &Path,
    predictions: &Path,
    out: &Path,
) -> Result<()> {
    let dg = collect(discovery)?;
    let cg = collect(confirmation)?;
    let pred = run::read(predictions)?;
    let mut modes: BTreeMap<String, Vec<Group>> = BTreeMap::new();
    for g in cg {
        modes.entry(g.mode.name.clone()).or_default().push(g);
    }
    let mut rows = vec![];
    for (name, mut groups) in modes {
        groups.sort_by(|a, b| mean(b).total_cmp(&mean(a)));
        if groups.len() < 2 {
            return Err("need at least two confirmation shapes".into());
        }
        let top = &groups[0];
        let runner = &groups[1];
        let round_mean = |g: &Group, r: u64| {
            g.rounds.iter().find(|x| x["round"] == r).unwrap()["mean"]
                .as_f64()
                .unwrap()
        };
        let wins=(1..=3).map(|r|json!({"round":r,"top_mean":round_mean(top,r),"runner_mean":round_mean(runner,r),"top_wins":round_mean(top,r)>round_mean(runner,r)})).collect::<Vec<_>>();
        let gap = (mean(top) / mean(runner) - 1.) * 100.;
        let tied = gap < 2. || !wins.iter().all(|r| r["top_wins"] == true);
        let proposal = pred["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["mode"]["name"] == name)
            .ok_or("missing proposal")?;
        let prediction_comparison=proposal["predictions"].as_array().unwrap().iter().map(|p|{
            let shape:Shape=serde_json::from_value(p["shape"].clone()).unwrap();let g=groups.iter().find(|g|g.shape.name()==shape.name()).expect("predicted shape must be confirmed");
            json!({"shape":shape,"stats":stats(&g.rates),"percent_below_best":(1.-mean(g)/mean(top))*100.})
        }).collect::<Vec<_>>();
        let discovery_shapes = dg.iter().filter(|g| g.mode.name == name).count();
        rows.push(json!({"mode":top.mode,"discovery_shapes":discovery_shapes,"best_confirmed_shape":top.shape,"best_stats":stats(&top.rates),"runner_shape":runner.shape,"runner_stats":stats(&runner.rates),"gap_percent":gap,"leading_group":if tied{vec![top.shape,runner.shape]}else{vec![top.shape]},"round_comparison":wins,"prediction_comparison":prediction_comparison,"confirmation_shapes":groups.len(),"confirmation_source_files":groups.iter().flat_map(|g|g.files.iter()).collect::<Vec<_>>()}));
    }
    run::write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","created_ms":now(),"discovery":discovery,"confirmation":confirmation,"rows":rows,"tie_rule":"top two leading group when gap <2% or top does not win all three confirmation rounds; not a confidence interval"}),
    )
}

pub fn fixed_plan(discovery: &Path, out: &Path) -> Result<()> {
    let groups = collect(discovery)?;
    let mut jobs = vec![];
    let mut selected = groups
        .iter()
        .filter(|g| {
            g.shape.m == 1024
                && g.shape.n == 1536
                && g.shape.k == 4096
                && (g.mode.compute == 69
                    || g.mode.compute == 77
                    || g.mode.a == 14
                    || g.mode.a == 33
                    || (g.mode.a == 28 && g.mode.b == 28 && g.mode.scale_a == 0))
        })
        .collect::<Vec<_>>();
    selected.sort_by_key(|g| g.mode.name.clone());
    if selected.len() != 5 {
        return Err("expected five fixed-algorithm modes".into());
    }
    for round in 0..3 {
        for (mi, _) in selected.iter().enumerate() {
            let g = selected[(mi + round) % selected.len()];
            let mut files = g.files.clone();
            files.sort();
            let replay = files
                .iter()
                .find(|p| run::read(&p.parent().unwrap().join("job.json")).unwrap()["round"] == 1)
                .unwrap();
            for ni in 0..3 {
                let n = [1280, 1536, 1792][(ni + round) % 3];
                jobs.push(json!({"mode":g.mode,"shape":{"m":1024,"n":n,"k":4096},"round":round+1,"phase":"fixed-algorithm","replay":replay,"allow_shape_transfer":true,"correctness":false,"profile":false}));
            }
        }
    }
    run::write(out, &json!(jobs))?;
    println!("Frozen {} fixed-algorithm jobs", jobs.len());
    Ok(())
}
