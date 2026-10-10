//! Offline audit and explicitly qualified traffic models for the revised study.
use super::*;
use std::collections::BTreeMap;

fn summary(xs: &[f64]) -> Value {
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let sd = (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (xs.len() - 1) as f64).sqrt();
    json!({"mean":mean,"sample_sd":sd,"n":xs.len()})
}

/// Preserve incomplete coverage explicitly; never manufacture a completed cohort.
pub fn stopped(root: &Path, out: &Path) -> Result<()> {
    if !root.join("user-stop.txt").is_file() || root.join("discovery/completed.json").exists() {
        return Err("expected a documented user-stopped cohort".into());
    }
    let discovery = root.join("discovery");
    let jobs = run::read(&discovery.join("ordered-jobs.json"))?;
    let jobs = jobs.as_array().ok_or("ordered jobs missing")?;
    let mut dirs = fs::read_dir(&discovery)
        .map_err(|e| e.to_string())?
        .map(|e| e.map(|e| e.path()).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>>>()?;
    dirs.retain(|p| {
        p.is_dir()
            && p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("case-")
    });
    dirs.sort();
    let mut groups: BTreeMap<(String, String), Vec<Value>> = BTreeMap::new();
    let mut parent_exits = 0;
    for (i, dir) in dirs.iter().enumerate() {
        let job = run::read(&dir.join("job.json"))?;
        let r = run::read(&dir.join("result.json"))?;
        let status = run::read(&dir.join("status.json"))?;
        if jobs.get(i) != Some(&job)
            || r["mode"] != job["mode"]
            || r["shape"] != job["shape"]
            || status["job"] != job
            || status["success"] != true
            || r["profile"] != false
            || r["saved_algorithm_replay"] != false
            || r["validation_after"]["passed"] != true
            || r["selected"]["validation"]["passed"] != true
        {
            return Err(format!("invalid stopped result {}", dir.display()));
        }
        let parent_exit = dir.join("exit.json");
        if parent_exit.exists() {
            if run::read(&parent_exit)?["success"] != true {
                return Err("unsuccessful parent exit in stopped prefix".into());
            }
            parent_exits += 1;
        } else {
            // Only the last child was allowed to finish while its scheduler was stopped.
            let stat = fs::read_to_string(root.join("final-child-proc-stat.txt"))
                .map_err(|e| e.to_string())?;
            let fields: Vec<_> = stat.split_whitespace().collect();
            if i + 1 != dirs.len() || fields.get(2) != Some(&"Z") || fields.get(51) != Some(&"0") {
                return Err("missing final child exit evidence".into());
            }
        }
        let s: Shape = serde_json::from_value(r["shape"].clone()).map_err(|e| e.to_string())?;
        let rates: Vec<f64> =
            serde_json::from_value(r["rates"].clone()).map_err(|e| e.to_string())?;
        let ms: Vec<f64> =
            serde_json::from_value(r["gpu_ms"].clone()).map_err(|e| e.to_string())?;
        let work = 2.0 * s.m as f64 * s.n as f64 * s.k as f64;
        let iterations = if s.m <= 3072 && s.n <= 3072 && s.k <= 3072 {
            1000
        } else {
            100
        };
        if rates.len() != 5
            || ms.len() != 5
            || r["iterations"] != iterations
            || r["warmup"] != 100
            || r["tune_warmup"] != 10
            || r["tune_trials"] != 3
            || r["tune_iterations"] != 20
            || rates.iter().zip(&ms).any(|(p, t)| {
                !p.is_finite() || !t.is_finite() || *t <= 0.0 || (*p - work / t / 1e9).abs() > 1e-7
            })
        {
            return Err(format!("timing audit failed {}", dir.display()));
        }
        let q = ["a", "b", "output", "a_scales", "b_scales"]
            .iter()
            .map(|key| {
                r["footprints"][key]
                    .as_u64()
                    .ok_or("missing byte footprint")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?
            .iter()
            .sum::<u64>();
        let name = job["mode"]["name"].as_str().ok_or("mode name")?.to_string();
        groups.entry((name, s.name())).or_default().push(json!({
            "mode":job["mode"],"shape":s,"round":job["round"],"rates":rates,"gpu_ms":ms,
            "nominal_bytes":q,"compulsory_intensity_ops_per_byte":work/q as f64,
            "selected":r["selected"],"source":dir.join("result.json"),
            "parent_exit_available":parent_exit.exists()
        }));
    }
    let mut rows: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut complete = 0;
    for ((name, _), cases) in groups {
        let mut rounds = cases
            .iter()
            .map(|c| c["round"].as_u64().ok_or("round"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rounds.sort();
        if rounds.windows(2).any(|w| w[0] == w[1]) || rounds.iter().any(|r| !(1..=3).contains(r)) {
            return Err("duplicate or invalid round".into());
        }
        let all = rounds == [1, 2, 3];
        complete += usize::from(all);
        let rates = cases
            .iter()
            .flat_map(|c| c["rates"].as_array().unwrap())
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>();
        let times = cases
            .iter()
            .flat_map(|c| c["gpu_ms"].as_array().unwrap())
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>();
        rows.entry(name)
            .or_default()
            .push(json!({"shape":cases[0]["shape"],
            "three_rounds_complete":all,"rounds":rounds,"rates":summary(&rates),
            "gpu_ms":summary(&times),"nominal_bytes":cases[0]["nominal_bytes"],
            "compulsory_intensity_ops_per_byte":cases[0]["compulsory_intensity_ops_per_byte"],
            "cases":cases}));
    }
    run::write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","source":root,
        "created_ms":now(),"planned_cases":jobs.len(),"completed_child_results":dirs.len(),
        "parent_exit_records":parent_exits,"trials":dirs.len()*5,
        "three_round_groups":complete,"rows":rows,
        "limitation":"User-stopped prefix; descriptive groups only, no complete-cohort or confirmed-winner claim. Nominal footprint is not measured DRAM traffic."}),
    )?;
    println!(
        "Audited {} child results, {} parent exits, {} complete three-round groups",
        dirs.len(),
        parent_exits,
        complete
    );
    Ok(())
}

/// Emit the new small FP32/TF32 diagnostic jobs and their a-priori model.
pub fn design(eligible: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("refusing to overwrite frozen design".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let modes: Vec<Mode> =
        serde_json::from_value(run::read(eligible)?).map_err(|e| e.to_string())?;
    let modes = modes
        .into_iter()
        .filter(|m| [69, 77].contains(&m.compute))
        .collect::<Vec<_>>();
    if modes.len() != 2 {
        return Err("expected full FP32 and TF32".into());
    }
    let shapes = [
        Shape {
            m: 1024,
            n: 1280,
            k: 1024,
        },
        Shape {
            m: 1024,
            n: 1536,
            k: 1024,
        },
        Shape {
            m: 1024,
            n: 1792,
            k: 1024,
        },
        Shape {
            m: 2048,
            n: 2048,
            k: 2048,
        },
    ];
    let candidates = shapes
        .iter()
        .map(|s| {
            let work = 2.0 * s.m as f64 * s.n as f64 * s.k as f64;
            let q = 4 * (s.m * s.k + s.n * s.k + s.m * s.n);
            let blocks = s.m.div_ceil(128) * s.n.div_ceil(256);
            let tile_bytes =
                4 * (s.m * s.k * s.n.div_ceil(256) + s.n * s.k * s.m.div_ceil(128) + s.m * s.n);
            json!({"shape":s,"useful_flops":work,"nominal_bytes":q,
            "compulsory_intensity_flops_per_byte":work/q as f64,
            "compulsory_273GBps_rate_tflops":273e9*work/q as f64/1e12,
            "conditional_output_blocks":blocks,"conditional_waves_r1":blocks.div_ceil(48),
            "conditional_wave_efficiency_r1":blocks as f64/(48*blocks.div_ceil(48)) as f64,
            "conditional_128x256_tiled_bytes":tile_bytes,
            "conditional_tiled_intensity_flops_per_byte":work/tile_bytes as f64})
        })
        .collect::<Vec<_>>();
    let mut jobs = vec![];
    for round in 0..3 {
        for si in 0..shapes.len() {
            for mi in 0..modes.len() {
                jobs.push(json!({"mode":modes[(mi+round+si)%modes.len()],
            "shape":shapes[(si+round)%shapes.len()],"round":round+1,
            "phase":"small-roofline-wave-control","correctness":false,"profile":false}));
            }
        }
    }
    run::write(&out.join("jobs.json"), &json!(jobs))?;
    run::write(
        &out.join("model.json"),
        &json!({"experiment":"GB10-GEMM-SHAPES-001",
        "created_ms":now(),"memory_bandwidth_GBps_advertised":273,
        "fp32_conditional_clock_GHz":2.4,"fp32_conditional_compute_TFLOPS":6144.0*2.0*2.4/1000.0,
        "fp32_conditional_memory_ridge_flops_per_byte":6144.0*2.0*2.4/273.0,
        "tensor_compute_ceiling":"No independent TF32 ceiling measured; do not infer it from CUDA-core count.",
        "hypothesis":"With a 128x256 tile, split-K=1 and one resident block per SM, the 48-block middle rectangle should outperform 40 and 56 blocks despite increasing nominal intensity. 2048 cubed tests a footprint beyond L2; intensity alone need not improve throughput. Library retuning is part of this comparison, so a changed algorithm is a confound to report.",
        "prediction":{"m":1024,"n":1536,"k":1024},
        "prior_evidence":"Oct 8 small-shape measurements and Oct 10 stopped sweep already observed the middle rectangle. This is a mechanistic reproduction, not a blind prediction.",
        "traffic_caveat":"Compulsory DRAM model is optimistic and not a warm-cache upper bound. Tiled estimate assumes every block reads its inputs once, no split-K or inter-block reuse in L1/shared memory. Measure L2 requests separately.",
        "candidates":candidates,"cases":jobs.len(),"trials":jobs.len()*5,
        "stopping_rule":"Fixed 24 cases; no size extension. Stop on failure. Profile saved algorithms separately."}),
    )?;
    println!(
        "Frozen {} small cases / {} trials",
        jobs.len(),
        jobs.len() * 5
    );
    Ok(())
}

/// Hold the middle rectangle's measured algorithm fixed across its neighbors.
pub fn fixed(source: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("refusing to overwrite fixed-plan design".into());
    }
    let groups = analysis::collect(source)?;
    let seeds = groups
        .iter()
        .filter(|g| {
            [69, 77].contains(&g.mode.compute)
                && g.shape.m == 1024
                && g.shape.n == 1536
                && g.shape.k == 1024
        })
        .collect::<Vec<_>>();
    if seeds.len() != 2 {
        return Err("expected two middle-rectangle groups".into());
    }
    let mut jobs = vec![];
    for round in 0..3 {
        for si in 0..3 {
            for mi in 0..2 {
                let g = seeds[(mi + si + round) % 2];
                let i = g
                    .rounds
                    .iter()
                    .position(|r| r["round"] == 1)
                    .ok_or("round 1")?;
                let n = [1280, 1536, 1792][(si + round) % 3];
                jobs.push(json!({"mode":g.mode,"shape":{"m":1024,"n":n,"k":1024},
            "round":round+1,"phase":"small-fixed-algorithm-wave-control",
            "correctness":false,"profile":false,"allow_shape_transfer":true,
            "replay":g.files[i]}));
            }
        }
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    run::write(&out.join("jobs.json"), &json!(jobs))?;
    run::write(
        &out.join("hypothesis.json"),
        &json!({"experiment":"GB10-GEMM-SHAPES-001",
        "created_ms":now(),"source":source,"cases":18,"trials":90,
        "hypothesis":"The middle shape leads under a fixed 128x256, split-K=1 algorithm. At 40/48/56 output blocks and one resident block per SM, ideal relative throughput is 5/6, 1, 7/12. The original tuned comparison changed algorithms at N=1792, so it did not isolate scheduling waves.",
        "rule":"Replay each mode's round-1 middle algorithm at all three shapes, with AlgoCheck and unchanged validation. Three rotated rounds, five trials, main small-shape timing, no retuning. Stop on any failure; no substitution. Profile the six round-1 configurations separately."}),
    )?;
    println!("Frozen 18 fixed-algorithm small cases / 90 trials");
    Ok(())
}

fn metric_si(m: &Value, name: &str) -> Result<f64> {
    let v = &m[name];
    let scale = match v["unit"].as_str().ok_or("metric unit missing")? {
        "byte" | "s" | "%" | "inst" | "block" | "" => 1.0,
        "Kbyte" => 1e3,
        "Mbyte" => 1e6,
        "Gbyte" => 1e9,
        "ns" => 1e-9,
        "us" => 1e-6,
        "ms" => 1e-3,
        unit => return Err(format!("unhandled metric unit {unit}")),
    };
    Ok(v["number"].as_f64().ok_or("numeric metric missing")? * scale)
}

/// Join audited unprofiled rates with separately captured traffic, preserving scope.
pub fn analyze(root: &Path, out: &Path) -> Result<()> {
    let groups = analysis::collect(&root.join("measurement"))?;
    let profiles = run::read(&root.join("profile-analysis/summary.json"))?;
    let mut rows = vec![];
    for p in profiles.as_array().ok_or("profile array")? {
        let s: Shape =
            serde_json::from_value(p["job"]["shape"].clone()).map_err(|e| e.to_string())?;
        let g = groups
            .iter()
            .find(|g| {
                g.mode.name == p["job"]["mode"]["name"].as_str().unwrap_or("")
                    && g.shape.name() == s.name()
            })
            .ok_or("profile group missing")?;
        let source = Path::new(p["source"].as_str().ok_or("profile source")?);
        let captured = run::read(&source.join("target/result.json"))?;
        let saved = run::read(Path::new(
            p["job"]["replay"].as_str().ok_or("replay source")?,
        ))?;
        if captured["profile"] != true
            || captured["validation_after"]["passed"] != true
            || captured["selected"]["opaque"] != saved["selected"]["opaque"]
            || captured["gpu_ms"].as_array().map(Vec::len) != Some(3)
            || run::read(&source.join("exit.json"))?["success"] != true
            || p["sass_export_exit"] != 0
        {
            return Err("profile replay/validation audit failed".into());
        }
        let kernels = p["kernels"].as_object().ok_or("kernels missing")?;
        if kernels.is_empty() || kernels.len() % 3 != 0 {
            return Err("expected three complete diagnostic launches".into());
        }
        let mut bytes = 0.0;
        let mut seconds = 0.0;
        let mut details = vec![];
        for k in kernels.values() {
            let m = &k["metrics"];
            bytes += metric_si(m, "lts__t_bytes.sum")?;
            seconds += metric_si(m, "gpu__time_duration.sum")?;
            details.push(
                json!({"kernel":k["kernel"],"grid":k["grid"],"block":k["block"],
                "l2_hit_percent":metric_si(m,"lts__t_sector_hit_rate.pct")?,
                "register_block_limit":metric_si(m,"Block Limit Registers")?,
                "shared_memory_block_limit":metric_si(m,"Block Limit Shared Mem")?,
                "tensor_instructions":metric_si(m,"sm__inst_executed_pipe_tensor.sum")?,
                "fma_instructions":metric_si(m,"sm__inst_executed_pipe_fma.sum")?}),
            );
        }
        let q = ["a", "b", "output", "a_scales", "b_scales"]
            .iter()
            .map(|key| saved["footprints"][key].as_u64().ok_or("byte footprint"))
            .collect::<std::result::Result<Vec<_>, _>>()?
            .iter()
            .sum::<u64>();
        let work = 2.0 * s.m as f64 * s.n as f64 * s.k as f64;
        rows.push(json!({"mode":g.mode,"shape":s,"unprofiled_rates":summary(&g.rates),
            "unprofiled_rounds":g.rounds,"nominal_bytes":q,
            "compulsory_intensity_flops_per_byte":work/q as f64,
            "l2_bytes_per_gemm_profiled":bytes/3.0,"l2_intensity_flops_per_byte_profiled":work/(bytes/3.0),
            "diagnostic_seconds_per_gemm":seconds/3.0,
            "diagnostic_achieved_l2_GBps":bytes/seconds/1e9,
            "rounds_matching_captured_algorithm":g.rounds.iter().filter(|r|r["selected"]["opaque"]==saved["selected"]["opaque"]).map(|r|r["round"].clone()).collect::<Vec<_>>(),
            "profiles":details}));
    }
    let mut telemetry = serde_json::Map::new();
    let text =
        fs::read_to_string(root.join("measurement/telemetry.csv")).map_err(|e| e.to_string())?;
    let samples = text
        .lines()
        .skip(1)
        .map(run::csv)
        .filter(|r| r.len() == 9)
        .collect::<Vec<_>>();
    for (i, key) in [
        (3, "temperature_c"),
        (4, "utilization_percent"),
        (5, "power_w"),
        (6, "sm_clock_mhz"),
        (7, "memory_clock_mhz"),
        (8, "power_limit_w"),
    ] {
        let values = samples
            .iter()
            .filter_map(|r| r[i].split_whitespace().next()?.parse::<f64>().ok())
            .collect::<Vec<_>>();
        telemetry.insert(key.into(),json!({"available":values.len(),"unavailable":samples.len()-values.len(),
            "min":values.iter().copied().reduce(f64::min),"max":values.iter().copied().reduce(f64::max)}));
    }
    run::write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","source":root,"created_ms":now(),
        "rows":rows,"telemetry":telemetry,
        "scope":"Three profiled single-GEMM invocations per saved algorithm, including all captured kernels. CSV display units normalized to SI; displayed counters are rounded. Profiling timing/achieved bandwidth is diagnostic, not a sustainable ceiling or an unprofiled ranking. No DRAM bytes are inferred from hit percentage."}),
    )?;
    println!("Audited and joined {} groups with profiles", groups.len());
    Ok(())
}
