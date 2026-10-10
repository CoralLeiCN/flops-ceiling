use super::*;
use crate::inputs::*;
pub mod diagnostic;
struct Plan {
    d: Descriptors,
    a: Buffer,
    b: Buffer,
    output: Buffer,
    workspace: Buffer,
    sa: Buffer,
    sb: Buffer,
    stream: Object,
    mode: Mode,
}
impl Drop for Plan {
    fn drop(&mut self) {
        unsafe {
            cudaStreamSynchronize(self.stream.ptr);
        }
    }
}
impl Plan {
    fn new(mode: &Mode, s: Shape, a: &Operand, b: &Operand) -> Result<Self> {
        unsafe {
            let stream = Object::new(
                |p| cudaStreamCreateWithFlags(p, 1),
                cudaStreamDestroy,
                "stream",
            )?;
            let sa = Buffer::upload(&a.scales)?;
            let sb = Buffer::upload(&b.scales)?;
            let d = Descriptors::new(mode, s, sa.ptr, sb.ptr)?;
            Ok(Self {
                d,
                a: Buffer::upload(&a.bytes)?,
                b: Buffer::upload(&b.bytes)?,
                output: Buffer::new(
                    s.m * s.n
                        * match mode.output {
                            0 | 10 => 4,
                            1 => 8,
                            _ => 2,
                        },
                )?,
                workspace: Buffer::new(64 * 1024 * 1024)?,
                sa,
                sb,
                stream,
                mode: mode.clone(),
            })
        }
    }
    fn sync(&self) -> Result<()> {
        check(
            unsafe { cudaStreamSynchronize(self.stream.ptr) },
            "synchronize",
        )
    }
    fn launch(&self, a: &Algo) -> Result<()> {
        let one = match self.mode.scalar_type() {
            2 => 0x3c00_u64,
            10 => 1,
            1 => 1_f64.to_bits(),
            _ => 1_f32.to_bits() as u64,
        };
        let zero = 0_u64;
        check(
            unsafe {
                cublasLtMatmul(
                    self.d.lt.ptr,
                    self.d.op.ptr,
                    (&one as *const u64).cast(),
                    self.a.ptr,
                    self.d.ad.ptr,
                    self.b.ptr,
                    self.d.bd.ptr,
                    (&zero as *const u64).cast(),
                    self.output.ptr,
                    self.d.cd.ptr,
                    self.output.ptr,
                    self.d.cd.ptr,
                    a,
                    self.workspace.ptr,
                    self.workspace.len,
                    self.stream.ptr,
                )
            },
            "matmul",
        )
    }
    fn poison(&self) -> Result<()> {
        check(
            unsafe { cudaMemsetAsync(self.output.ptr, 255, self.output.len, self.stream.ptr) },
            "poison",
        )
    }
    fn validation(&self, reference: &[(usize, f64)]) -> Result<Value> {
        self.sync()?;
        let mut bytes = vec![0_u8; self.output.len];
        check(
            unsafe { cudaMemcpy(bytes.as_mut_ptr().cast(), self.output.ptr, bytes.len(), 2) },
            "download",
        )?;
        let t = self.mode.output;
        let size = match t {
            0 | 10 => 4,
            1 => 8,
            _ => 2,
        };
        let read = |b: &[u8]| -> f64 {
            match t {
                0 => f32::from_ne_bytes(b.try_into().unwrap()) as f64,
                1 => f64::from_ne_bytes(b.try_into().unwrap()),
                10 => i32::from_ne_bytes(b.try_into().unwrap()) as f64,
                14 => {
                    f32::from_bits((u16::from_ne_bytes(b.try_into().unwrap()) as u32) << 16) as f64
                }
                2 => half(u16::from_ne_bytes(b.try_into().unwrap())) as f64,
                _ => unreachable!(),
            }
        };
        let finite = bytes.chunks_exact(size).all(|b| read(b).is_finite());
        let norm = reference.iter().map(|(_, v)| v * v).sum::<f64>();
        let rms = (norm / reference.len() as f64).sqrt();
        // Limits are frozen before first correctness probe (protocol.md).
        let (rel, abs) = if self.mode.compute == 64 {
            (0.08, 0.08)
        } else if self.mode.compute == 77 {
            (0.001, 0.002)
        } else if t == 14 {
            (0.01, 0.005)
        } else if t == 2 {
            (0.002, 0.001)
        } else if t == 1 {
            (1e-11, 1e-12)
        } else {
            (1e-5, 5e-6)
        };
        let (mut err2, mut max_scaled, mut exact) = (0.0, 0.0_f64, true);
        for &(i, v) in reference {
            let got = read(&bytes[i * size..(i + 1) * size]);
            let err = (got - v).abs();
            exact &= got == v;
            err2 += err * err;
            max_scaled = max_scaled.max(err / (rel * v.abs() + abs * rms).max(1e-12));
        }
        let rr = (err2 / norm.max(1e-30)).sqrt();
        let passed = finite
            && if t == 10 {
                exact
            } else {
                rr < rel && max_scaled <= 1.0
            };
        Ok(
            json!({"samples":reference.len(),"all_outputs_finite":finite,"relative_rmse":rr,"max_scaled_error":max_scaled,"integer_exact":if t==10{Some(exact)}else{None},"passed":passed,"relative_limit":rel,"rms_limit":abs}),
        )
    }
}
fn graph(p: &Plan, a: &Algo, n: usize) -> Result<Object> {
    unsafe {
        check(cudaStreamBeginCapture(p.stream.ptr, 0), "capture begin")?;
        let launches = (0..n).try_for_each(|_| p.launch(a));
        let mut raw = null_mut();
        let status = cudaStreamEndCapture(p.stream.ptr, &mut raw);
        let graph = (!raw.is_null()).then_some(Object {
            ptr: raw,
            destroy: cudaGraphDestroy,
        });
        launches?;
        check(status, "capture end")?;
        let graph = graph.ok_or("empty graph")?;
        Object::new(
            |e| cudaGraphInstantiateWithFlags(e, graph.ptr, 0),
            cudaGraphExecDestroy,
            "instantiate",
        )
    }
}
fn replay(p: &Plan, g: &Object) -> Result<()> {
    check(
        unsafe { cudaGraphLaunch(g.ptr, p.stream.ptr) },
        "graph launch",
    )
}
fn measure(p: &Plan, g: &Object, count: usize) -> Result<f64> {
    unsafe {
        let start = Object::new(|e| cudaEventCreate(e), cudaEventDestroy, "event")?;
        let end = Object::new(|e| cudaEventCreate(e), cudaEventDestroy, "event")?;
        check(cudaEventRecord(start.ptr, p.stream.ptr), "event record")?;
        replay(p, g)?;
        check(cudaEventRecord(end.ptr, p.stream.ptr), "event record")?;
        check(cudaEventSynchronize(end.ptr), "event sync")?;
        let mut ms = 0.;
        check(cudaEventElapsedTime(&mut ms, start.ptr, end.ptr), "elapsed")?;
        if ms <= 0. || !ms.is_finite() {
            return Err("invalid elapsed".into());
        }
        Ok(ms as f64 / count as f64)
    }
}
pub fn benchmark(
    mode: &Mode,
    s: Shape,
    correctness: bool,
    edge: bool,
    replay_result: Option<&Value>,
    profile: bool,
    validation_only: bool,
) -> Result<Value> {
    crate::outputs::output_contract(mode)?;
    let start = now();
    let tune_warmup = if replay_result.is_some() {
        0
    } else if mode.compute == 70 {
        2
    } else {
        10
    };
    let tune_iterations = if replay_result.is_some() {
        0
    } else if mode.compute == 70 {
        1
    } else {
        20
    };
    let final_warmup = if mode.compute == 70 { 2 } else { 100 };
    let a = generate(s.m, s.k, mode.a, mode.scale_a, 42, edge)?;
    let b = generate(s.n, s.k, mode.b, mode.scale_b, 137, edge)?;
    let expected = reference(s, &a, &b, correctness);
    let p = Plan::new(mode, s, &a, &b)?;
    let footprints = json!({"a":a.bytes.len(),"b":b.bytes.len(),"output":p.output.len,"a_scales":a.scales.len(),"b_scales":b.scales.len(),"workspace_cap":p.workspace.len,"quantization_rmse_a":a.quantization_rmse,"quantization_rmse_b":b.quantization_rmse});
    let mut hs = if let Some(r) = replay_result {
        vec![Heuristic {
            algo: Algo {
                data: serde_json::from_value(r["selected"]["opaque"].clone())
                    .map_err(|e| e.to_string())?,
            },
            workspace_size: r["selected"]["workspace"]
                .as_u64()
                .ok_or("missing workspace")? as usize,
            ..Heuristic::default()
        }]
    } else {
        p.d.heuristics()?
    };
    let mut search_checks = vec![];
    if replay_result.is_none() && mode.compute != 72 {
        let original = hs.clone();
        let mut seen = hs
            .iter()
            .map(|h| h.algo.data)
            .collect::<std::collections::BTreeSet<_>>();
        for h in original {
            for split in [2_i32, 4, 8] {
                let mut algo = h.algo;
                let reduction = 1_i32;
                let set_split = unsafe {
                    cublasLtMatmulAlgoConfigSetAttribute(
                        &mut algo,
                        2,
                        (&split as *const i32).cast(),
                        4,
                    )
                };
                let set_reduce = unsafe {
                    cublasLtMatmulAlgoConfigSetAttribute(
                        &mut algo,
                        3,
                        (&reduction as *const i32).cast(),
                        4,
                    )
                };
                if !seen.insert(algo.data) {
                    continue;
                }
                let mut checked = Heuristic::default();
                let status = if set_split == 0 && set_reduce == 0 {
                    unsafe {
                        cublasLtMatmulAlgoCheck(
                            p.d.lt.ptr,
                            p.d.op.ptr,
                            p.d.ad.ptr,
                            p.d.bd.ptr,
                            p.d.cd.ptr,
                            p.d.cd.ptr,
                            &algo,
                            &mut checked,
                        )
                    }
                } else {
                    -1
                };
                let accepted =
                    status == 0 && checked.state == 0 && checked.workspace_size <= p.workspace.len;
                search_checks.push(json!({"config":config(&algo),"set_status":[set_split,set_reduce],"check_status":status,"state":checked.state,"workspace":checked.workspace_size,"accepted":accepted}));
                if accepted {
                    checked.algo = algo;
                    hs.push(checked);
                }
            }
        }
    }
    if replay_result.is_some() {
        let mut h = Heuristic::default();
        check(
            unsafe {
                cublasLtMatmulAlgoCheck(
                    p.d.lt.ptr,
                    p.d.op.ptr,
                    p.d.ad.ptr,
                    p.d.bd.ptr,
                    p.d.cd.ptr,
                    p.d.cd.ptr,
                    &hs[0].algo,
                    &mut h,
                )
            },
            "saved algorithm check",
        )?;
        check(h.state, "saved algorithm state")?;
        if h.workspace_size > p.workspace.len {
            return Err("saved algorithm workspace exceeds cap".into());
        }
        // Shape transfer can change the required workspace and wave estimate.
        // Preserve the opaque algorithm, but report the checked current shape.
        hs[0].workspace_size = h.workspace_size;
        hs[0].waves = h.waves;
    }
    let mut records = vec![];
    let mut selected = None;
    let mut best = f64::INFINITY;
    for (i, h) in hs.iter().enumerate() {
        let f = flags(&h.algo)?;
        let mut rec = json!({"index":i,"opaque":h.algo.data,"workspace":h.workspace_size,"flags":f,"config":config(&h.algo),"waves":h.waves});
        let attempt = (|| -> Result<f64> {
            check(h.state, "heuristic state")?;
            if h.workspace_size > p.workspace.len {
                return Err("workspace exceeds cap".into());
            }
            // Zero flags on block-scaled kernels require separate profiler evidence.
            if mode.tensor() && f != 0 && f & 0xfe == 0 {
                return Err("non-tensor candidate excluded".into());
            }
            if mode.compute == 77 && (f & 0x40200 != 0x40200) {
                return Err("non-TF32 candidate excluded".into());
            }
            if mode.compute == 69 && f & 0xfe != 0 {
                return Err("tensor fallback in full FP32".into());
            }
            p.poison()?;
            p.sync()?;
            if correctness && profile {
                check(unsafe { cudaProfilerStart() }, "profiler start")?;
            }
            let launched = p.launch(&h.algo).and_then(|_| p.sync());
            if correctness && profile {
                check(unsafe { cudaProfilerStop() }, "profiler stop")?;
            }
            launched?;
            let v = p.validation(&expected)?;
            let pass = v["passed"] == true;
            rec["validation"] = v;
            if !pass {
                return Err("candidate numerical validation failed".into());
            }
            if correctness || validation_only || replay_result.is_some() {
                return Ok(0.);
            }
            for _ in 0..tune_warmup {
                p.launch(&h.algo)?;
            }
            p.sync()?;
            let g = graph(&p, &h.algo, tune_iterations)?;
            replay(&p, &g)?;
            p.sync()?;
            let mut times = vec![];
            for _ in 0..3 {
                times.push(measure(&p, &g, tune_iterations)?);
            }
            rec["tuning_ms"] = json!(times);
            times.sort_by(f64::total_cmp);
            Ok(times[1])
        })();
        match attempt {
            Ok(ms) => {
                if ms < best {
                    best = ms;
                    selected = Some(i);
                }
            }
            Err(e) => {
                rec["error"] = json!(e);
                p.sync()?;
            }
        }
        records.push(rec);
    }
    let Some(i) = selected else {
        return Err(format!("no validated candidate: {}", json!(records)));
    };
    let chosen = records[i].clone();
    if correctness || validation_only {
        return Ok(
            json!({"mode":mode,"shape":s,"edge_inputs":edge,"started_ms":start,"finished_ms":now(),"candidates":records,"selected":chosen,"footprints":footprints,"correctness_only":true,"exhaustive":correctness,"candidate_search_checks":search_checks}),
        );
    }
    let algo = &hs[i].algo;
    let warmup_started = now();
    for _ in 0..final_warmup {
        p.launch(algo)?;
    }
    p.sync()?;
    let count = if profile || mode.compute == 70 {
        1
    } else if s.m <= 3072 && s.n <= 3072 && s.k <= 3072 {
        1000
    } else {
        100
    };
    let g = graph(&p, algo, count)?;
    replay(&p, &g)?;
    p.sync()?;
    let measurement_started = now();
    if profile {
        check(unsafe { cudaProfilerStart() }, "profiler start")?;
    }
    let mut times = vec![];
    let mut trial_boundaries = vec![];
    let result = (|| {
        for _ in 0..if profile { 3 } else { 5 } {
            let started = now();
            times.push(measure(&p, &g, count)?);
            let finished = now();
            let telemetry = if profile {
                json!(null)
            } else {
                match std::process::Command::new("nvidia-smi").args(["--query-gpu=timestamp,temperature.gpu,utilization.gpu,power.draw,clocks.sm,clocks.mem","--format=csv,noheader"]).output(){
                    Ok(o) if o.status.success()=>json!({"csv":String::from_utf8_lossy(&o.stdout).trim(),"unix_ms":now()}),
                    Ok(o)=>json!({"unavailable":String::from_utf8_lossy(&o.stderr),"unix_ms":now()}),
                    Err(e)=>json!({"unavailable":e.to_string(),"unix_ms":now()}),
                }
            };
            trial_boundaries.push(
                json!({"started_ms":started,"finished_ms":finished,"telemetry_after":telemetry}),
            );
        }
        Ok::<_, String>(())
    })();
    if profile {
        check(unsafe { cudaProfilerStop() }, "profiler stop")?;
    }
    result?;
    let measurement_finished = now();
    let validation = p.validation(&expected)?;
    if validation["passed"] != true {
        return Err(format!("post-measurement validation failed: {validation}"));
    }
    let work = 2.0 * s.m as f64 * s.n as f64 * s.k as f64;
    let rates = times.iter().map(|ms| work / ms / 1e9).collect::<Vec<_>>();
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    Ok(
        json!({"experiment":"GB10-GEMM-SHAPES-001","mode":mode,"shape":s,"started_ms":start,"warmup_started_ms":warmup_started,"measurement_started_ms":measurement_started,"measurement_finished_ms":measurement_finished,"finished_ms":now(),"candidates":records,"selected":chosen,"validation_after":validation,"footprints":footprints,"useful_ops":work,"unit":if mode.compute==72{"TOPS"}else{"TFLOPS"},"iterations":count,"warmup":final_warmup,"tune_warmup":tune_warmup,"tune_trials":if replay_result.is_some(){0}else{3},"tune_iterations":tune_iterations,"candidate_search_checks":search_checks,"gpu_ms":times,"trial_boundaries":trial_boundaries,"rates":rates,"mean_rate":mean,"profile":profile,"saved_algorithm_replay":replay_result.is_some()}),
    )
}
