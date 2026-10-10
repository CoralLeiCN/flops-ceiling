use super::*;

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
    let expected = reference(s, &a, &b, false);
    let p = Plan::new(&mode, s, &a, &b)?;
    let algo = Algo {
        data: serde_json::from_value(r["selected"]["opaque"].clone()).map_err(|e| e.to_string())?,
    };
    let mut h = Heuristic::default();
    check(
        unsafe {
            cublasLtMatmulAlgoCheck(
                p.d.lt.ptr, p.d.op.ptr, p.d.ad.ptr, p.d.bd.ptr, p.d.cd.ptr, p.d.cd.ptr, &algo,
                &mut h,
            )
        },
        "diagnostic replay check",
    )?;
    check(h.state, "diagnostic replay state")?;
    if h.workspace_size > p.workspace.len {
        return Err("workspace cap".into());
    }
    for _ in 0..100 {
        p.launch(&algo)?;
    }
    p.sync()?;
    check(unsafe { cudaProfilerStart() }, "profile start")?;
    let launched = p.launch(&algo).and_then(|_| p.sync());
    check(unsafe { cudaProfilerStop() }, "profile stop")?;
    launched?;
    run::write(
        &out.join("result.json"),
        &json!({"diagnostic_only":true,"source":saved,"device":dev,"validation":p.validation(&expected)?,"selected":r["selected"],"warmup":100,"profiled_gemms":1,"finished_ms":now()}),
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
fn samples(p: &Plan, expected: &[(usize, f64)]) -> Result<Vec<f32>> {
    p.sync()?;
    let mut output = vec![0_f32; p.output.len / 4];
    check(
        unsafe { cudaMemcpy(output.as_mut_ptr().cast(), p.output.ptr, p.output.len, 2) },
        "diagnostic download",
    )?;
    Ok(expected.iter().map(|(i, _)| output[*i]).collect())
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
        let expected = reference(s, &a, &b, false);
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
            let p = if control {
                Plan::new(&mode, s, &decoded_control(&a), &decoded_control(&b))?
            } else {
                Plan::new(&mode, s, &a, &b)?
            };
            let original = p.d.heuristics()?;
            let mut algorithms = vec![];
            for h in original.iter().take(if control { 1 } else { 32 }) {
                algorithms.push((h.algo, 0, 0));
                if !control {
                    for split in [2_i32, 4, 8] {
                        for reduction in [1_i32, 2, 4] {
                            let mut algo = h.algo;
                            let a = unsafe {
                                cublasLtMatmulAlgoConfigSetAttribute(
                                    &mut algo,
                                    2,
                                    (&split as *const i32).cast(),
                                    4,
                                )
                            };
                            let b = unsafe {
                                cublasLtMatmulAlgoConfigSetAttribute(
                                    &mut algo,
                                    3,
                                    (&reduction as *const i32).cast(),
                                    4,
                                )
                            };
                            if a == 0 && b == 0 {
                                algorithms.push((algo, split, reduction));
                            } else {
                                records.push(json!({"control":control,"split_requested":split,"reduction_requested":reduction,"config_set_status":[a,b]}));
                            }
                        }
                    }
                }
            }
            let mut seen = std::collections::BTreeSet::new();
            for (algo, split, reduction) in algorithms {
                if !seen.insert(algo.data) {
                    continue;
                }
                let mut h = Heuristic::default();
                let checked = unsafe {
                    cublasLtMatmulAlgoCheck(
                        p.d.lt.ptr, p.d.op.ptr, p.d.ad.ptr, p.d.bd.ptr, p.d.cd.ptr, p.d.cd.ptr,
                        &algo, &mut h,
                    )
                };
                let mut r = json!({"control":control,"mode":mode,"shape":s,"selected":{"opaque":algo.data,"workspace":h.workspace_size,"flags":flags(&algo)?,"config":config(&algo)},"split_requested":split,"reduction_requested":reduction,"check_status":checked,"state":h.state});
                if checked == 0 && h.state == 0 && h.workspace_size <= p.workspace.len {
                    let mut repeats = vec![];
                    for _ in 0..3 {
                        p.poison()?;
                        p.sync()?;
                        p.launch(&algo)?;
                        p.sync()?;
                        repeats.push(json!({"validation":p.validation(&expected)?,"outputs":samples(&p,&expected)?}));
                    }
                    r["repeats"] = json!(repeats);
                    let index = records.len();
                    run::write(&dir.join(format!("algorithm-{index:03}.json")), &r)?;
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
