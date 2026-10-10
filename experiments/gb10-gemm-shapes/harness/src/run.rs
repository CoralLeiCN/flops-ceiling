use super::*;
use std::process::{Command, Stdio};

pub fn csv(line: &str) -> Vec<String> {
    let mut fields = vec![];
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if quoted && chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    quoted = !quoted;
                }
            }
            ',' if !quoted => {
                fields.push(std::mem::take(&mut field));
            }
            _ => field.push(c),
        }
    }
    fields.push(field);
    fields
}

pub fn predictions(eligible: &Path, out: &Path) -> Result<()> {
    let modes: Vec<Mode> = serde_json::from_value(read(eligible)?).map_err(|e| e.to_string())?;
    let mut rows = vec![];
    for mode in modes {
        let (tm, tn) = if mode.a == 0 { (128, 256) } else { (128, 128) };
        let mut candidates = vec![];
        for s in shapes() {
            let bytes = |t: i32, n: usize| match t {
                0 | 10 => n * 4,
                2 | 14 => n * 2,
                33 => n / 2,
                _ => n,
            };
            let scale_bytes = |v: i32, rows: usize| {
                if v > 0 {
                    let block = if v == 1 { 16 } else { 32 };
                    rows.div_ceil(128) * (s.k / block).div_ceil(4) * 512
                } else {
                    4
                }
            };
            let footprint = bytes(mode.a, s.m * s.k)
                + bytes(mode.b, s.n * s.k)
                + bytes(mode.output, s.m * s.n)
                + scale_bytes(mode.scale_a, s.m)
                + scale_bytes(mode.scale_b, s.n);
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
        let result = Command::new("/opt/nvidia/nsight-compute/2025.3.1/ncu")
            .args(["--import"])
            .arg(dir.join("native.ncu-rep"))
            .args(["--page", "details", "--csv"])
            .output()
            .map_err(|e| e.to_string())?;
        if !result.status.success() {
            return Err("ncu import failed".into());
        }
        fs::write(out.join(format!("{}.csv", m.name)), &result.stdout)
            .map_err(|e| e.to_string())?;
        let text = String::from_utf8_lossy(&result.stdout);
        let mut metrics = serde_json::Map::new();
        let mut kernel = String::new();
        for line in text.lines().skip(1) {
            let f = csv(line);
            if f.len() == 15 {
                kernel = f[4].clone();
                metrics.insert(
                    f[12].clone(),
                    json!(
                        f[14]
                            .replace(',', "")
                            .parse::<f64>()
                            .map_err(|e| e.to_string())?
                    ),
                );
            }
        }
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
pub fn write(p: &Path, v: &Value) -> Result<()> {
    fs::write(p, serde_json::to_vec_pretty(v).unwrap()).map_err(|e| e.to_string())
}
pub fn read(p: &Path) -> Result<Value> {
    serde_json::from_str(&fs::read_to_string(p).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}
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
        let v = read(Path::new(p))?;
        if v["mode"] != j["mode"] || (v["shape"] != j["shape"] && j["allow_shape_transfer"] != true)
        {
            return Err("replay shape/mode mismatch".into());
        }
        let old = read(&Path::new(p).parent().unwrap().join("device.json"))?;
        if old["cublasLt"] != dev["cublasLt"]
            || old["driver_api"] != dev["driver_api"]
            || old["properties"] != dev["properties"]
        {
            return Err("saved algorithm device/library mismatch".into());
        }
        Some(v)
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
    let log = fs::File::create(out.join("process.log")).map_err(|e| e.to_string())?;
    let start = now();
    let executable = if let Some(p) = job["benchmark_binary"].as_str() {
        std::path::PathBuf::from(p)
    } else {
        std::env::current_exe().map_err(|e| e.to_string())?
    };
    let command = json!([
        executable.to_string_lossy(),
        "case",
        path.to_string_lossy(),
        out.to_string_lossy()
    ]);
    let s = Command::new(executable)
        .arg("case")
        .arg(&path)
        .arg(out)
        .stdout(Stdio::from(log.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log))
        .status()
        .map_err(|e| e.to_string())?;
    write(
        &out.join("exit.json"),
        &json!({"command":command,"started_ms":start,"finished_ms":now(),"exit_code":s.code(),"success":s.success()}),
    )?;
    Ok(s.success())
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
pub(crate) struct TelemetryProcess(std::process::Child);
impl Drop for TelemetryProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
pub(crate) fn telemetry(out: &Path) -> Result<TelemetryProcess> {
    let file = fs::File::create(out.join("telemetry.csv")).map_err(|e| e.to_string())?;
    let p=Command::new("nvidia-smi").env("TZ","UTC").args(["--query-gpu=timestamp,name,uuid,temperature.gpu,utilization.gpu,power.draw,clocks.sm,clocks.mem,power.limit","--format=csv","--loop=1"]).stdout(Stdio::from(file)).stderr(Stdio::from(fs::File::create(out.join("telemetry.stderr")).map_err(|e|e.to_string())?)).spawn().map_err(|e|e.to_string())?;
    Ok(TelemetryProcess(p))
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

pub fn native(validation: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let modes: Vec<Mode> = serde_json::from_value(read(&validation.join("validated-modes.json"))?)
        .map_err(|e| e.to_string())?;
    let binary = std::env::current_exe().map_err(|e| e.to_string())?;
    let archive = "/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes";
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
        let mut args = vec![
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
            "type=bind,src=/opt/nvidia/nsight-compute,dst=/opt/nvidia/nsight-compute,readonly"
                .into(),
            "--mount".into(),
            "type=bind,src=/usr/local/cuda-13.0,dst=/opt/flops-cuda,readonly".into(),
            "-e".into(),
            "LD_LIBRARY_PATH=/opt/flops-cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
                .into(),
            "--entrypoint".into(),
            "/opt/nvidia/nsight-compute/2025.3.1/ncu".into(),
            "sha256:110ad45e7872397f337ea5714e6c97c400852938a9b8f258bcc27cab07182b0c".into(),
        ];
        args.extend(["--profile-from-start","off","--replay-mode","kernel","--launch-count","1","--cache-control","none","--clock-control","none","--pipeline-boost-state","dynamic","--metrics","sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__inst_executed_pipe_tensor.sum","--csv","--export"].map(str::to_owned));
        args.extend([
            dir.join("native").to_string_lossy().into_owned(),
            "/work/gb10-harness".into(),
            "case".into(),
            job.to_string_lossy().into_owned(),
            dir.join("target").to_string_lossy().into_owned(),
        ]);
        let start = now();
        let result = Command::new("docker")
            .args(&args)
            .output()
            .map_err(|e| e.to_string())?;
        fs::write(dir.join("ncu.stdout"), &result.stdout).map_err(|e| e.to_string())?;
        fs::write(dir.join("ncu.stderr"), &result.stderr).map_err(|e| e.to_string())?;
        let record = json!({"mode":m,"command":args,"started_ms":start,"finished_ms":now(),"exit_code":result.status.code(),"success":result.status.success()});
        write(&dir.join("command.json"), &record)?;
        summaries.push(record);
        println!("native probe {}: {}", m.name, result.status);
        if !result.status.success() {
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
    let binary = std::env::current_exe().map_err(|e| e.to_string())?;
    let archive = "/home/coral/inference-artifacts/flops-ceiling/experiments/gb10-gemm-shapes";
    for (i, j) in jobs.as_array().ok_or("jobs array")?.iter().enumerate() {
        let dir = out.join(format!("profile-{i:03}"));
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        write(&dir.join("job.json"), j)?;
        let mut args = vec![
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
            "type=bind,src=/opt/nvidia/nsight-compute,dst=/opt/nvidia/nsight-compute,readonly"
                .into(),
            "--mount".into(),
            "type=bind,src=/usr/local/cuda-13.0,dst=/opt/flops-cuda,readonly".into(),
            "-e".into(),
            "LD_LIBRARY_PATH=/opt/flops-cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
                .into(),
            "--entrypoint".into(),
            "/opt/nvidia/nsight-compute/2025.3.1/ncu".into(),
            "sha256:110ad45e7872397f337ea5714e6c97c400852938a9b8f258bcc27cab07182b0c".into(),
        ];
        args.extend(
            [
                "--profile-from-start",
                "off",
                "--replay-mode",
                "kernel",
                "--cache-control",
                "none",
                "--clock-control",
                "none",
                "--pipeline-boost-state",
                "dynamic",
                "--metrics",
            ]
            .map(str::to_owned),
        );
        args.push(j["metrics"].as_str().unwrap_or("sm__inst_executed_pipe_tensor.sum,sm__inst_executed_pipe_fp64_op_dmma.sum,sm__inst_executed_pipe_fma.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum").into());
        args.extend(
            [
                "--section",
                "LaunchStats",
                "--section",
                "Occupancy",
                "--csv",
                "--export",
            ]
            .map(str::to_owned),
        );
        args.push(dir.join("capture").to_string_lossy().into_owned());
        args.push("/work/gb10-harness".into());
        if let Some(source) = j["diagnostic_source"].as_str() {
            args.extend(["diagnostic-profile".into(), source.into()]);
        } else {
            args.extend([
                "case".into(),
                dir.join("job.json").to_string_lossy().into_owned(),
            ]);
        }
        args.push(dir.join("target").to_string_lossy().into_owned());
        write(
            &dir.join("command.json"),
            &json!({"program":"docker","args":args,"started_ms":now()}),
        )?;
        let output = Command::new("docker")
            .args(&args)
            .output()
            .map_err(|e| e.to_string())?;
        fs::write(dir.join("ncu.stdout"), &output.stdout).map_err(|e| e.to_string())?;
        fs::write(dir.join("ncu.stderr"), &output.stderr).map_err(|e| e.to_string())?;
        write(
            &dir.join("exit.json"),
            &json!({"exit_code":output.status.code(),"success":output.status.success(),"finished_ms":now()}),
        )?;
        println!("profile {i}: {}", output.status);
        if !output.status.success() {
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
