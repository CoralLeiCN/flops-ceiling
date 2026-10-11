//! GB10 study protocol consuming flops-ceiling through Cargo.
#![allow(dead_code)]
mod analysis;
mod diagnostic;
mod engine;
mod native;
mod outputs;
mod roofline;
mod run;
mod tensor;
mod theory;
use flops_ceiling::Shape;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path};
type Result<T> = std::result::Result<T, String>;
fn now() -> u128 {
    flops_ceiling::unix_ms()
}
fn device() -> Result<Value> {
    flops_ceiling::gemm::device_info(0)
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Mode {
    name: String,
    a: i32,
    b: i32,
    output: i32,
    compute: i32,
    scale_a: i32,
    scale_b: i32,
}
impl Mode {
    fn gemm(&self) -> Result<flops_ceiling::gemm::Mode> {
        flops_ceiling::gemm::Mode::from_codes(
            self.name.clone(),
            self.a,
            self.b,
            self.output,
            self.compute,
            self.scale_a,
            self.scale_b,
        )
    }

    fn scalar_type(&self) -> i32 {
        match self.compute {
            64 => 2,
            72 => 10,
            70 => 1,
            _ => 0,
        }
    }
    fn tensor(&self) -> bool {
        self.compute != 69
    }
}
fn dtype(t: i32) -> &'static str {
    match t {
        0 => "fp32",
        1 => "fp64",
        2 => "fp16",
        14 => "bf16",
        28 => "e4m3",
        29 => "e5m2",
        31 => "e2m3",
        32 => "e3m2",
        33 => "e2m1",
        3 => "i8",
        8 => "u8",
        16 => "i4",
        18 => "u4",
        10 => "i32",
        _ => "unknown",
    }
}
fn modes() -> Vec<Mode> {
    let mut out = vec![];
    let mut add = |a, b, output, compute, scale_a, scale_b| {
        out.push(Mode {
            name: format!(
                "{}-{}-s{}-{}-c{}-out{}",
                dtype(a),
                dtype(b),
                scale_a,
                scale_b,
                compute,
                dtype(output)
            ),
            a,
            b,
            output,
            compute,
            scale_a,
            scale_b,
        })
    };
    add(0, 0, 0, 77, -1, -1);
    add(0, 0, 0, 69, -1, -1);
    for t in [2, 14] {
        for o in [0, t] {
            add(t, t, o, 68, -1, -1);
        }
    }
    add(2, 2, 2, 64, -1, -1);
    add(1, 1, 1, 70, -1, -1);
    for a in [3, 8, 16, 18] {
        for b in [3, 8, 16, 18] {
            if (a < 16) == (b < 16) {
                add(a, b, 10, 72, -1, -1);
            }
        }
    }
    for a in [28, 29, 31, 32, 33] {
        for b in [28, 29, 31, 32, 33] {
            for s in [0, 1, 2] {
                for o in [0, 14, 2] {
                    add(a, b, o, 68, s, s);
                }
            }
        }
    }
    // Library-specific FP8 scaling controls and mixed FP4/FP8 block layouts.
    for a in [28, 29] {
        for b in [28, 29] {
            for (sa, sb) in [(3, 3), (4, 4), (4, 5), (5, 4)] {
                add(a, b, 0, 68, sa, sb);
            }
        }
    }
    for a in [28, 29, 33] {
        for b in [28, 29, 33] {
            if a != b {
                add(
                    a,
                    b,
                    14,
                    68,
                    if a == 33 { 1 } else { 2 },
                    if b == 33 { 1 } else { 2 },
                );
            }
        }
    }
    out
}
fn inventory(out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    fs::write(
        out.join("device.json"),
        serde_json::to_vec_pretty(&device()?).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    let mut file = fs::File::create(out.join("library-probes.jsonl")).map_err(|e| e.to_string())?;
    let mut counts = (0, 0);
    for mode in modes() {
        for shape in [
            Shape {
                m: 128,
                n: 128,
                k: 256,
            },
            Shape {
                m: 4096,
                n: 4096,
                k: 4096,
            },
        ] {
            let result = mode
                .gemm()
                .and_then(|mode| flops_ceiling::gemm::probe(&mode, shape, 0, 64 * 1024 * 1024, 32));
            counts.0 += 1;
            if result.as_ref().is_ok_and(|cs| !cs.is_empty()) {
                counts.1 += 1;
            }
            writeln!(file,"{}",json!({"experiment":"GB10-GEMM-SHAPES-001","unix_ms":now(),"mode":mode,"shape":shape,"result":result,"scope":"descriptor/heuristic only; no GEMM executed"})).map_err(|e|e.to_string())?;
        }
    }
    println!(
        "Inventory: {} configurations, {} returned candidates; no execution claim",
        counts.0, counts.1
    );
    Ok(())
}
fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let result=match args.get(1).map(String::as_str){
        Some("inventory")=>inventory(Path::new(&args[2])),
        Some("case")=>run::case(Path::new(&args[2]),Path::new(&args[3])),
        Some("validate")=>run::validate(Path::new(&args[2]),Path::new(&args[3])),
        Some("native")=>run::native(Path::new(&args[2]),Path::new(&args[3])),
        Some("summarize-native")=>run::summarize_native(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("sweep")=>run::sweep(Path::new(&args[2]),Path::new(&args[3])),
        Some("predict")=>run::predictions(Path::new(&args[2]),Path::new(&args[3])),
        Some("summarize")=>analysis::summarize(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("confirm")=>analysis::confirm(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5])),
        Some("audit-partial")=>analysis::partial(Path::new(&args[2]),Path::new(&args[3])),
        Some("audit-stopped")=>roofline::stopped(Path::new(&args[2]),Path::new(&args[3])),
        Some("roofline-plan")=>roofline::design(Path::new(&args[2]),Path::new(&args[3])),
        Some("roofline-fixed-plan")=>roofline::fixed(Path::new(&args[2]),Path::new(&args[3])),
        Some("roofline-analyze")=>roofline::analyze(Path::new(&args[2]),Path::new(&args[3])),
        Some("diagnose-fp16")=>diagnostic::run(Path::new(&args[2])),
        Some("preflight")=>run::preflight(Path::new(&args[2]),Path::new(&args[3])),
        Some("analyze-numerical")=>analysis::numerical(Path::new(&args[2]),Path::new(&args[3])),
        Some("export-profiles")=>analysis::export_profiles(Path::new(&args[2]),Path::new(&args[3])),
        Some("profile-selection")=>analysis::profile_selection(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("compile-native")=>native::compile(Path::new(&args[2])),
        Some("audit-native")=>native::audit(Path::new(&args[2]),Path::new(&args[3])),
        Some("execute-native")=>native::execute(Path::new(&args[2]),Path::new(&args[3])),
        Some("fp64-plan")=>run::fp64_plan(Path::new(&args[2])),
        Some("jobs")=>run::jobs(Path::new(&args[2]),Path::new(&args[3])),
        Some("tensor-plan")=>tensor::plan(Path::new(&args[2]),Path::new(&args[3])),
        Some("tensor-run")=>tensor::execute(Path::new(&args[2]),Path::new(&args[3])),
        Some("tensor-profile-plan")=>tensor::profiles(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("tensor-audit")=>tensor::audit(Path::new(&args[2]),Path::new(&args[3])),
        Some("tensor-theory")=>theory::analyze(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("outputs-prepare")=>outputs::prepare(Path::new(&args[2])),
        Some("outputs-plan")=>outputs::plan(Path::new(&args[2]),Path::new(&args[3])),
        Some("outputs-run")=>outputs::execute(Path::new(&args[2]),Path::new(&args[3])),
        Some("outputs-confirm-plan")=>outputs::confirmation(Path::new(&args[2]),Path::new(&args[3])),
        Some("outputs-profile-plan")=>outputs::profiles(Path::new(&args[2]),Path::new(&args[3])),
        Some("outputs-audit")=>outputs::audit(Path::new(&args[2]),Path::new(&args[3])),
        Some("compare")=>analysis::compare(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5])),
        Some("fixed-plan")=>analysis::fixed_plan(Path::new(&args[2]),Path::new(&args[3])),
        Some("rounding-compile")=>native::rounding_compile(Path::new(&args[2])),
        Some("rounding-execute")=>native::rounding_execute(Path::new(&args[2]),Path::new(&args[3])),
        Some("diagnostic-profile")=>diagnostic::profile(Path::new(&args[2]),Path::new(&args[3])),
        Some("profile-jobs")=>run::profile_jobs(Path::new(&args[2]),Path::new(&args[3])),
        _=>Err("usage: inventory OUTPUT | validate INVENTORY OUTPUT | native VALIDATION OUTPUT | summarize-native VALIDATION NATIVE OUTPUT | sweep ELIGIBLE OUTPUT | case JOB OUTPUT".into())};
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
