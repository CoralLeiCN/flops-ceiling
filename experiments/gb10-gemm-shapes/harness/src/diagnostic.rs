use super::*;
use flops_ceiling::gemm::{
    diagnostic::Session,
    inputs::{self, Operand},
};
fn generate(rows: usize, k: usize, t: i32, scale: i32, seed: u64, edge: bool) -> Result<Operand> {
    inputs::generate(
        rows,
        k,
        t.try_into()?,
        scale.try_into()?,
        seed,
        &flops_ceiling::gemm::InputPolicy {
            seed_a: seed,
            seed_b: seed,
            edge_values: edge,
            nvfp4_scale_codes: [0x28, 0x30, 0x38, 0x40],
            mxfp8_scale_codes: [119, 120, 121, 122],
        },
    )
}
fn reference(s: Shape, a: &Operand, b: &Operand, _full: bool) -> Result<Vec<(usize, f64)>> {
    inputs::reference(s, a, b, &flops_ceiling::gemm::Samples::Count(256))
}

pub fn profile(saved: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let r = run::read(saved)?;
    let mode: Mode = serde_json::from_value(r["mode"].clone()).map_err(|e| e.to_string())?;
    let s: Shape = serde_json::from_value(r["shape"].clone()).map_err(|e| e.to_string())?;
    if r["control"] != false {
        return Err("diagnostic profile requires FP16 tensor input".into());
    }
    let dev = device()?;
    let previous = run::read(&saved.parent().unwrap().join("device.json"))?;
    if dev["cublasLt"] != previous["cublasLt"] || dev["properties"] != previous["properties"] {
        return Err("diagnostic replay device/library mismatch".into());
    }
    let a = generate(s.m, s.k, mode.a, mode.scale_a, 42, false)?;
    let b = generate(s.n, s.k, mode.b, mode.scale_b, 137, false)?;
    let expected = reference(s, &a, &b, false)?;
    let c = engine::config(&mode, s, false, false, false, true)?;
    let p = Session::new(&c, &a, &b)?;
    let result = p.inspect(
        serde_json::from_value(r["selected"]["opaque"].clone()).map_err(|e| e.to_string())?,
        &expected,
        100,
        true,
    )?;
    run::write(
        &out.join("result.json"),
        &json!({"diagnostic_only":true,"source":saved,"device":dev,"validation":result["validation"],"selected":r["selected"],"warmup":100,"profiled_gemms":1,"finished_ms":now()}),
    )
}

fn decoded_control(a: &Operand) -> Operand {
    Operand {
        bytes: a.decoded.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        scales: 1_f32.to_ne_bytes().to_vec(),
        decoded: a.decoded.clone(),
        quantization_rmse: 0.0,
    }
}
fn references(s: Shape, a: &Operand, b: &Operand, expected: &[(usize, f64)]) -> Vec<Value> {
    expected.iter().map(|&(i, reference)| {
        let (row,col) = (i%s.m,i/s.m);
        let (mut sequential,mut partial,mut compensated,mut correction,mut sum_abs) = (0_f32,[0_f32;8],0_f64,0_f64,0_f64);
        for k in 0..s.k {
            let (x,y)=(a.decoded[row*s.k+k],b.decoded[col*s.k+k]);
            sequential=x.mul_add(y,sequential);
            partial[k%8]=x.mul_add(y,partial[k%8]);
            let product=x as f64*y as f64;
            sum_abs+=product.abs();
            let z=product-correction;
            let t=compensated+z;
            correction=(t-compensated)-z;
            compensated=t;
        }
        json!({"index":i,"row":row,"column":col,"reference_f64":reference,"compensated_f64":compensated,"sequential_f32":sequential,"eight_way_f32":partial.iter().sum::<f32>(),"sum_abs_products":sum_abs})
    }).collect()
}
pub fn run(out: &Path) -> Result<()> {
    if out.exists() {
        return Err("diagnostic output exists".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    run::write(&out.join("device.json"), &device()?)?;
    let _telemetry = run::telemetry(out)?;
    let mut shapes = vec![];
    for k in [512, 1024, 2048, 4096, 6144, 8192, 12288] {
        shapes.push(Shape { m: 256, n: 256, k });
    }
    shapes.push(Shape {
        m: 6144,
        n: 6144,
        k: 6144,
    });
    run::write(
        &out.join("protocol.json"),
        &json!({"shapes":shapes,"repetitions":3,"performance_ranking":false,"split_k":[2,4,8],"reduction_schemes":[1,2,4],"reference":"original 256 coordinates plus CPU sequential and eight-way FP32 and compensated FP64"}),
    )?;
    for s in shapes {
        let dir = out.join(s.name());
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        run::write(&dir.join("device.json"), &device()?)?;
        let a = generate(s.m, s.k, 2, -1, 42, false)?;
        let b = generate(s.n, s.k, 2, -1, 137, false)?;
        let expected = reference(s, &a, &b, false)?;
        run::write(
            &dir.join("reference.json"),
            &json!(references(s, &a, &b, &expected)),
        )?;
        let mut records = vec![];
        for control in [false, true] {
            let mode = Mode {
                name: if control {
                    "decoded-fp16-pedantic-fp32"
                } else {
                    "fp16-fp16-s-1--1-c68-outfp32"
                }
                .into(),
                a: if control { 0 } else { 2 },
                b: if control { 0 } else { 2 },
                output: 0,
                compute: if control { 69 } else { 68 },
                scale_a: -1,
                scale_b: -1,
            };
            let mut c = engine::config(&mode, s, false, false, false, true)?;
            if control {
                c.tuning.candidates = 1;
            }
            let p = if control {
                Session::new(&c, &decoded_control(&a), &decoded_control(&b))?
            } else {
                Session::new(&c, &a, &b)?
            };
            let algorithms = p.algorithms(if control { &[] } else { &[2, 4, 8] }, &[1, 2, 4])?;
            for selected in algorithms {
                let mut r = json!({"control":control,"mode":mode,"shape":s,"selected":selected,"split_requested":selected["split_requested"],"reduction_requested":selected["reduction_requested"],"check_status":selected["check_status"],"state":selected["state"]});
                if selected["accepted"] == true {
                    let opaque = serde_json::from_value(selected["opaque"].clone())
                        .map_err(|e| e.to_string())?;
                    let mut repeats = vec![];
                    for _ in 0..3 {
                        repeats.push(p.inspect(opaque, &expected, 0, false)?);
                    }
                    r["repeats"] = json!(repeats);
                    run::write(
                        &dir.join(format!("algorithm-{:03}.json", records.len())),
                        &r,
                    )?;
                }
                records.push(r);
            }
        }
        let executed = records.iter().filter(|r| r["repeats"].is_array()).count();
        let pass = records
            .iter()
            .filter(|r| r["repeats"][0]["validation"]["passed"] == true)
            .count();
        run::write(&dir.join("records.json"), &json!(records))?;
        println!(
            "diagnostic {}: {executed} configurations executed three times, {pass} pass original criterion",
            s.name()
        );
    }
    run::write(
        &out.join("completed.json"),
        &json!({"finished_ms":now(),"success":true}),
    )
}
