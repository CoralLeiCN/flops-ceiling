use super::*;
use flops_ceiling::{
    profiling,
    workflow::{self, CommandSpec, Logs, Monitor},
};
pub(crate) const NCU: &str = "/opt/nvidia/nsight-compute/2025.3.1/ncu";

pub use flops_ceiling::analysis::csv;

pub fn predictions(eligible: &Path, out: &Path) -> Result<()> {
    let modes: Vec<Mode> = serde_json::from_value(read(eligible)?).map_err(|e| e.to_string())?;
    let mut rows = vec![];
    for mode in modes {
        let (tm, tn) = if mode.a == 0 { (128, 256) } else { (128, 128) };
        let mut candidates = vec![];
        for s in shapes() {
            let footprint = mode.gemm()?.footprint(s)?.total;
            let blocks = s.m.div_ceil(tm) * s.n.div_ceil(tn);
            if footprint <= 18 * 1024 * 1024 + 8
                && s.m % tm == 0
                && s.n % tn == 0
                && blocks % 48 == 0
            {
                candidates.push(json!({"shape":s,"blocks":blocks,"waves_r1":blocks/48,"footprint_bytes":footprint,"useful_ops":2*s.m*s.n*s.k}));
            }
        }
        let max = candidates
            .iter()
            .filter_map(|v| v["useful_ops"].as_u64())
            .max()
            .ok_or("no modeled candidate")?;
        let predictions = candidates
            .iter()
            .filter(|v| v["useful_ops"].as_u64() == Some(max))
            .cloned()
            .collect::<Vec<_>>();
        rows.push(json!({"mode":mode,"tile_assumption":[tm,tn],"resident_blocks_per_sm_assumption":1,"split_k_assumption":1,"predictions":predictions,"eligible_model_candidates":candidates}));
    }
    write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","created_ms":now(),"model":"Exact tile multiples, whole waves over 48 SMs at r=1, encoded A+B+D+scales <=18 MiB (75% of queried L2), then greatest useful work; ties retained. Conditional warm-reuse hypothesis, not an analytical guarantee.","rows":rows}),
    )
}

pub fn summarize_native(validation: &Path, native: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let modes: Vec<Mode> = serde_json::from_value(read(&validation.join("validated-modes.json"))?)
        .map_err(|e| e.to_string())?;
    let mut eligible = vec![];
    let mut summary = vec![];
    for m in modes {
        let dir = native.join(&m.name);
        let kernels = profiling::details(
            Path::new(NCU),
            &dir.join("native.ncu-rep"),
            &out.join(format!("{}.csv", m.name)),
        )?;
        if kernels.len() != 1 {
            return Err("expected one native probe launch".into());
        }
        let launch = kernels.values().next().unwrap();
        let kernel = &launch["kernel"];
        let metrics = launch["metrics"]
            .as_object()
            .ok_or("missing metrics")?
            .iter()
            .map(|(name, value)| (name.clone(), value["number"].clone()))
            .collect::<serde_json::Map<_, _>>();
        let count = metrics
            .get("sm__inst_executed_pipe_tensor.sum")
            .and_then(Value::as_f64)
            .ok_or("missing Tensor Core instruction metric")?;
        let accepted = if m.tensor() {
            count > 0.0
        } else {
            count == 0.0
        };
        if accepted {
            eligible.push(m.clone());
        }
        summary.push(json!({"mode":m,"kernel":kernel,"metrics":metrics,"eligible":accepted,"evidence":dir,"note":if accepted{"validated complete GEMM and matching pipeline counter"}else{"validated output but zero Tensor Core instructions; excluded from native Tensor Core sweep"}}));
        println!(
            "{}: tensor instructions {count}, eligible={accepted}",
            m.name
        );
    }
    write(&out.join("native-summary.json"), &json!(summary))?;
    write(&out.join("eligible-modes.json"), &json!(eligible))?;
    Ok(())
}
pub use flops_ceiling::workflow::{read_json as read, write};
pub fn case(job: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let j = read(job)?;
    let started = now();
    let dev = device()?;
    let m: Mode = serde_json::from_value(j["mode"].clone()).map_err(|e| e.to_string())?;
    let s: Shape = serde_json::from_value(j["shape"].clone()).map_err(|e| e.to_string())?;
    write(&out.join("job.json"), &j)?;
    write(&out.join("device.json"), &dev)?;
    let replay = if let Some(p) = j["replay"].as_str() {
        Some(read(Path::new(p))?)
    } else {
        None
    };
    let result = engine::benchmark(
        &m,
        s,
        j["correctness"] == true,
        j["edge"] == true,
        replay.as_ref(),
        j["profile"] == true,
        j["validation_only"] == true,
        j["allow_shape_transfer"] == true,
    );
    write(
        &out.join("status.json"),
        &json!({"started_ms":started,"finished_ms":now(),"success":result.is_ok(),"error":result.as_ref().err(),"job":j,"experiment":"GB10-GEMM-SHAPES-001"}),
    )?;
    let r = result?;
    write(&out.join("result.json"), &r)?;
    println!("{} {} {}", m.name, s.name(), r["mean_rate"]);
    Ok(())
}
pub(crate) fn child(job: &Value, out: &Path) -> Result<bool> {
    if out.exists() {
        return Err(format!("refusing to overwrite {}", out.display()));
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let path = out.join("requested-job.json");
    write(&path, job)?;
    let executable = if let Some(p) = job["benchmark_binary"].as_str() {
        std::path::PathBuf::from(p)
    } else {
        std::env::current_exe().map_err(|e| e.to_string())?
    };
    let command = CommandSpec::new(
        executable,
        vec![
            "case".into(),
            path.to_string_lossy().into_owned(),
            out.to_string_lossy().into_owned(),
        ],
    );
    Ok(workflow::run(
        &command,
        &Logs {
            stdout: out.join("process.log"),
            stderr: out.join("process.log"),
            record: out.join("exit.json"),
        },
    )?
    .success)
}

pub fn shapes() -> Vec<Shape> {
    let mut v = [1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288]
        .map(|s| Shape { m: s, n: s, k: s })
        .to_vec();
    for n in [1280, 1536, 1792] {
        v.push(Shape {
            m: 1024,
            n,
            k: 4096,
        });
    }
    for m in [1280, 1536, 1792] {
        v.push(Shape {
            m,
            n: 1024,
            k: 4096,
        });
    }
    for k in [1024, 2048, 8192, 12288] {
        v.push(Shape {
            m: 4096,
            n: 4096,
            k,
        });
    }
    v.extend([
        Shape {
            m: 2048,
            n: 8192,
            k: 4096,
        },
        Shape {
            m: 8192,
            n: 2048,
            k: 4096,
        },
        Shape {
            m: 1536,
            n: 1024,
            k: 1024,
        },
        Shape {
            m: 1024,
            n: 1536,
            k: 1024,
        },
    ]);
    v
}
pub(crate) fn telemetry(out: &Path) -> Result<Monitor> {
    let mut command = CommandSpec::new("nvidia-smi", ["--query-gpu=timestamp,name,uuid,temperature.gpu,utilization.gpu,power.draw,clocks.sm,clocks.mem,power.limit","--format=csv","--loop=1"].map(str::to_owned).to_vec());
    command.env.insert("TZ".into(), "UTC".into());
    Monitor::start(
        &command,
        &Logs {
            stdout: out.join("telemetry.csv"),
            stderr: out.join("telemetry.stderr"),
            record: out.join("telemetry-exit.json"),
        },
    )
}
pub fn sweep(eligible: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let modes: Vec<Mode> = serde_json::from_value(read(eligible)?).map_err(|e| e.to_string())?;
    let tensors = modes.iter().filter(|m| m.tensor()).collect::<Vec<_>>();
    let controls = modes.iter().filter(|m| !m.tensor()).collect::<Vec<_>>();
    let shapes = shapes();
    let mut jobs = vec![];
    for group in [tensors, controls] {
        if group.is_empty() {
            continue;
        }
        for round in 0..3 {
            for j in 0..shapes.len() {
                let s = shapes[(j + round * 7) % shapes.len()];
                for p in 0..group.len() {
                    let m = group[(j + round + p) % group.len()];
                    jobs.push(json!({"mode":m,"shape":s,"round":round+1,"phase":"discovery","correctness":false,"profile":false}));
                }
            }
        }
    }
    write(&out.join("ordered-jobs.json"), &json!(jobs))?;
    let _telemetry = telemetry(out)?;
    for (i, j) in jobs.iter().enumerate() {
        let name = format!(
            "case-{i:04}-r{}-{}-{}",
            j["round"],
            j["mode"]["name"].as_str().unwrap(),
            serde_json::from_value::<Shape>(j["shape"].clone())
                .unwrap()
                .name()
        );
        let dir = out.join(name);
        let start = now();
        let ok = child(j, &dir)?;
        println!(
            "{}/{} {} {} mean={} elapsed={:.1}s",
            i + 1,
            jobs.len(),
            j["mode"]["name"],
            serde_json::from_value::<Shape>(j["shape"].clone())
                .unwrap()
                .name(),
            if ok {
                read(&dir.join("result.json"))?["mean_rate"].to_string()
            } else {
                "FAILED".into()
            },
            (now() - start) as f64 / 1000.0
        );
        if !ok {
            return Err(format!(
                "measurement failed at {}; sweep stopped",
                dir.display()
            ));
        }
    }
    write(
        &out.join("completed.json"),
        &json!({"results":jobs.len(),"trials":jobs.len()*5,"finished_ms":now()}),
    )?;
    Ok(())
}
pub fn validate(inventory: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let lines =
        fs::read_to_string(inventory.join("library-probes.jsonl")).map_err(|e| e.to_string())?;
    let mut selected = std::collections::BTreeMap::new();
    for line in lines.lines() {
        let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
        if v["result"]["Ok"].as_array().is_none_or(|a| a.is_empty()) {
            continue;
        }
        let m: Mode = serde_json::from_value(v["mode"].clone()).map_err(|e| e.to_string())?;
        if m.output == 0 || m.compute == 64 || m.compute == 72 || m.compute == 70 {
            selected.insert(m.name.clone(), m);
        }
    }
    let mut ready = vec![];
    let mut failed = vec![];
    for m in selected.values() {
        let mut ok = true;
        for s in [
            Shape {
                m: 128,
                n: 128,
                k: 256,
            },
            Shape {
                m: 128,
                n: 256,
                k: 512,
            },
        ] {
            for edge in [false, true] {
                let dir = out.join(format!("{}-{}-edge{}", m.name, s.name(), edge));
                let pass = child(
                    &json!({"mode":m,"shape":s,"correctness":true,"edge":edge}),
                    &dir,
                )?;
                ok &= pass;
                println!(
                    "{} {} edge={edge}: {}",
                    m.name,
                    s.name(),
                    if pass { "PASS" } else { "FAILED (saved)" }
                );
            }
        }
        if ok {
            ready.push(m.clone());
        } else {
            failed.push(m.clone());
        }
    }
    write(&out.join("validated-modes.json"), &json!(ready))?;
    write(&out.join("failed-modes.json"), &json!(failed))?;
    println!(
        "Validated {} modes; {} failed execution/numerics (not proof of hardware absence)",
        ready.len(),
        failed.len()
    );
    Ok(())
}

fn capture(
    out: &Path,
    metrics: &str,
    sections: &[&str],
    launch_count: Option<usize>,
) -> Result<profiling::Capture> {
    let binary = std::env::current_exe().map_err(|e| e.to_string())?;
    let archive = "/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes";
    let args = vec![
        "run".into(),
        "--rm".into(),
        "--network".into(),
        "none".into(),
        "--gpus".into(),
        "all".into(),
        "--cap-add=SYS_ADMIN".into(),
        "--mount".into(),
        format!("type=bind,src={archive},dst={archive},readonly"),
        "--mount".into(),
        format!("type=bind,src={},dst={}", out.display(), out.display()),
        "--mount".into(),
        format!(
            "type=bind,src={},dst=/work/gb10-harness,readonly",
            binary.display()
        ),
        "--mount".into(),
        "type=bind,src=/opt/nvidia/nsight-compute,dst=/opt/nvidia/nsight-compute,readonly".into(),
        "--mount".into(),
        "type=bind,src=/usr/local/cuda-13.0,dst=/opt/flops-cuda,readonly".into(),
        "-e".into(),
        "LD_LIBRARY_PATH=/opt/flops-cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
            .into(),
        "--entrypoint".into(),
        "/opt/nvidia/nsight-compute/2025.3.1/ncu".into(),
        "sha256:110ad45e7872397f337ea5714e6c97c400852938a9b8f258bcc27cab07182b0c".into(),
    ];
    Ok(profiling::Capture {
        launcher: CommandSpec::new("docker", args),
        profile_from_start: false,
        replay_mode: "kernel".into(),
        cache_control: "none".into(),
        clock_control: "none".into(),
        pipeline_boost_state: "dynamic".into(),
        metrics: metrics.split(',').map(str::to_owned).collect(),
        sections: sections.iter().map(|s| s.to_string()).collect(),
        launch_count,
    })
}

pub fn native(validation: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let modes: Vec<Mode> = serde_json::from_value(read(&validation.join("validated-modes.json"))?)
        .map_err(|e| e.to_string())?;
    let mut summaries = vec![];
    for m in modes {
        let dir = out.join(&m.name);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let s = Shape {
            m: 128,
            n: 128,
            k: 256,
        };
        let prior = validation
            .join(format!("{}-{}-edgefalse", m.name, s.name()))
            .join("result.json");
        let job = dir.join("job.json");
        write(
            &job,
            &json!({"mode":m,"shape":s,"correctness":true,"edge":false,"profile":true,"replay":prior}),
        )?;
        let target = CommandSpec::new(
            "/work/gb10-harness",
            vec![
                "case".into(),
                job.to_string_lossy().into_owned(),
                dir.join("target").to_string_lossy().into_owned(),
            ],
        );
        let command = capture(out, "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__inst_executed_pipe_tensor.sum", &[], Some(1))?
            .command(&dir.join("native"), &target)?;
        let result = workflow::run(
            &command,
            &Logs {
                stdout: dir.join("ncu.stdout"),
                stderr: dir.join("ncu.stderr"),
                record: dir.join("command.json"),
            },
        )?;
        let mut record = serde_json::to_value(&result).map_err(|e| e.to_string())?;
        record["mode"] = json!(m);
        summaries.push(record);
        println!("native probe {}: success={}", m.name, result.success);
        if !result.success {
            write(&out.join("summary.json"), &json!(summaries))?;
            return Err(format!("profiler failed for {}; stopped", m.name));
        }
    }
    write(&out.join("summary.json"), &json!(summaries))?;
    Ok(())
}

/// Profile explicit saved algorithms; timings are diagnostic, never rankings.
pub fn profile_jobs(jobs: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("profile output already exists".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let jobs = read(jobs)?;
    write(&out.join("ordered-jobs.json"), &jobs)?;
    let _telemetry = telemetry(out)?;
    for (i, j) in jobs.as_array().ok_or("jobs array")?.iter().enumerate() {
        let dir = out.join(format!("profile-{i:03}"));
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        write(&dir.join("job.json"), j)?;
        let mut args = vec![];
        if let Some(source) = j["diagnostic_source"].as_str() {
            args.extend(["diagnostic-profile".into(), source.into()]);
        } else {
            args.extend([
                "case".into(),
                dir.join("job.json").to_string_lossy().into_owned(),
            ]);
        }
        args.push(dir.join("target").to_string_lossy().into_owned());
        let target = CommandSpec::new("/work/gb10-harness", args);
        let command = capture(out, j["metrics"].as_str().unwrap_or("sm__inst_executed_pipe_tensor.sum,sm__inst_executed_pipe_fp64_op_dmma.sum,sm__inst_executed_pipe_fma.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum"), &["LaunchStats", "Occupancy"], None)?
            .command(&dir.join("capture"), &target)?;
        write(&dir.join("command.json"), &command)?;
        let output = workflow::run(
            &command,
            &Logs {
                stdout: dir.join("ncu.stdout"),
                stderr: dir.join("ncu.stderr"),
                record: dir.join("exit.json"),
            },
        )?;
        println!("profile {i}: success={}", output.success);
        if !output.success {
            return Err(format!("profile failed at {}", dir.display()));
        }
    }
    write(
        &out.join("completed.json"),
        &json!({"results":jobs.as_array().unwrap().len(),"finished_ms":now()}),
    )
}

pub fn preflight(eligible: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("preflight output exists".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let modes: Vec<Mode> = serde_json::from_value(read(eligible)?).map_err(|e| e.to_string())?;
    let _telemetry = telemetry(out)?;
    let mut jobs = vec![];
    for m in modes {
        for s in [
            Shape {
                m: 6144,
                n: 6144,
                k: 6144,
            },
            Shape {
                m: 12288,
                n: 12288,
                k: 12288,
            },
            Shape {
                m: 1024,
                n: 1280,
                k: 4096,
            },
        ] {
            jobs.push(json!({"mode":m,"shape":s,"validation_only":true,"correctness":false,"profile":false}));
        }
    }
    write(&out.join("ordered-jobs.json"), &json!(jobs))?;
    for (i, j) in jobs.iter().enumerate() {
        let dir = out.join(format!("case-{i:03}"));
        if !child(j, &dir)? {
            return Err(format!("preflight failed at {}", dir.display()));
        }
        println!(
            "preflight {}/{} {} {}",
            i + 1,
            jobs.len(),
            j["mode"]["name"],
            j["shape"]
        );
    }
    write(
        &out.join("completed.json"),
        &json!({"results":jobs.len(),"finished_ms":now()}),
    )
}

pub fn fp64_plan(out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mode = Mode {
        name: "fp64-fp64-s-1--1-c70-outfp64".into(),
        a: 1,
        b: 1,
        output: 1,
        compute: 70,
        scale_a: -1,
        scale_b: -1,
    };
    let mut shapes = [128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
        .map(|n| Shape { m: n, n, k: n })
        .to_vec();
    for (m, n, k) in [
        (512, 768, 1024),
        (512, 1024, 768),
        (768, 512, 1024),
        (768, 1024, 512),
        (1024, 512, 768),
        (1024, 768, 512),
    ] {
        shapes.push(Shape { m, n, k });
    }
    let mut jobs = vec![];
    for round in 0..3 {
        for j in 0..shapes.len() {
            jobs.push(json!({"mode":mode,"shape":shapes[(j+round*5)%shapes.len()],"round":round+1,"phase":"fp64-discovery","correctness":false,"profile":false}));
        }
    }
    write(&out.join("jobs.json"), &json!(jobs))?;
    write(
        &out.join("predictions.json"),
        &json!({"experiment":"GB10-GEMM-SHAPES-001","created_ms":now(),"model":"32x32 tile from native small probe, 48 SMs, one resident block, whole waves, <=18 MiB A+B+D, greatest useful work; FP64-only bounded companion","rows":[{"mode":mode,"predictions":[{"shape":{"m":768,"n":768,"k":768},"blocks":576,"waves":12,"matrix_bytes":14155776}]}]}),
    )
}
pub fn jobs(path: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("jobs output exists".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let jobs = read(path)?;
    let jobs = jobs.as_array().ok_or("jobs array")?;
    write(&out.join("ordered-jobs.json"), &json!(jobs))?;
    let _telemetry = telemetry(out)?;
    for (i, j) in jobs.iter().enumerate() {
        let dir = out.join(format!("case-{i:04}"));
        if !child(j, &dir)? {
            return Err(format!("case failed at {}", dir.display()));
        }
        println!(
            "jobs {}/{} {} mean={}",
            i + 1,
            jobs.len(),
            j["shape"],
            read(&dir.join("result.json"))?["mean_rate"]
        );
    }
    write(
        &out.join("completed.json"),
        &json!({"results":jobs.len(),"trials":jobs.len()*5,"finished_ms":now()}),
    )
}
