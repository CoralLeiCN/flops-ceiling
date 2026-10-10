//! Matched BF16/FP32 outputs and bounded shape confirmation for Tensor Core GEMM.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_outputs_despite_possible_heuristic_exposure() {
        let modes = candidates().unwrap();
        let rejected = modes
            .iter()
            .filter(|m| output_contract(m).is_err())
            .map(|m| m.name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            rejected,
            [
                "fp16-fp16-s-1--1-c68-outbf16",
                "fp32-fp32-s-1--1-c77-outbf16"
            ]
        );
        assert!(
            modes
                .iter()
                .filter(|m| m.output == 0)
                .all(|m| output_contract(m).is_ok())
        );
        assert!(
            modes
                .iter()
                .filter(|m| m.output == 14 && m.a != 0 && m.a != 2)
                .all(|m| output_contract(m).is_ok())
        );
    }
}

pub(crate) fn output_contract(m: &Mode) -> Result<()> {
    // CUDA 13.0 cuBLASLt table 1: FAST_TF32 uses FP32 A/B/C/D;
    // FP16 A/B with FP32 compute permits FP16 or FP32 C/D, not BF16.
    // Heuristic availability did not reject the invalid TF32/BF16 row.
    if (m.compute == 77 && (m.a != 0 || m.b != 0 || m.output != 0))
        || (m.compute == 68 && m.a == 2 && m.b == 2 && m.output == 14)
    {
        return Err("output combination outside documented cuBLASLt datatype contract".into());
    }
    Ok(())
}

fn candidates() -> Result<Vec<Mode>> {
    let old: Vec<Mode> = serde_json::from_str(include_str!("../../eligible-modes.json"))
        .map_err(|e| e.to_string())?;
    let mut rows = vec![];
    for m in old.into_iter().filter(|m| m.compute != 69) {
        if m.output == 0 && matches!(m.compute, 68 | 77) {
            let mut bf = m.clone();
            bf.output = 14;
            bf.name = m.name.replace("outfp32", "outbf16");
            rows.push(bf);
        }
        rows.push(m);
    }
    rows.sort_by_key(|m| m.name.clone());
    Ok(rows)
}

fn shapes(m: &Mode) -> Vec<Shape> {
    let mut s = [1280, 1536, 1792]
        .map(|n| Shape {
            m: 1024,
            n,
            k: 1024,
        })
        .to_vec();
    if m.compute != 77 {
        s.push(Shape {
            m: 1536,
            n: 1536,
            k: 1536,
        });
        s.push(Shape {
            m: 1024,
            n: 1536,
            k: 4096,
        });
        s.extend([4096, 6144, 8192].map(|n| Shape { m: n, n, k: n }));
    }
    s
}

fn bytes(m: &Mode, s: Shape) -> u64 {
    let data = |t, n| match t {
        0 | 10 => n * 4,
        2 | 14 => n * 2,
        33 => n / 2,
        _ => n,
    };
    let scale = |t, rows: usize| {
        if t > 0 {
            rows.div_ceil(128) * (s.k / if t == 1 { 16 } else { 32 }).div_ceil(4) * 512
        } else {
            4
        }
    };
    (data(m.a, s.m * s.k)
        + data(m.b, s.n * s.k)
        + data(m.output, s.m * s.n)
        + scale(m.scale_a, s.m)
        + scale(m.scale_b, s.n)) as u64
}

fn family(m: &Mode) -> String {
    m.name.rsplit_once("-out").unwrap().0.to_owned()
}

pub fn prepare(out: &Path) -> Result<()> {
    if out.exists() {
        return Err("output preparation exists".into());
    }
    fs::create_dir_all(out.join("validation")).map_err(|e| e.to_string())?;
    run::write(&out.join("device.json"), &device()?)?;
    let _telemetry = run::telemetry(out)?;
    let scale = Buffer::upload(&vec![127; 1024 * 1024])?;
    let mut coverage = vec![];
    let mut ready = vec![];
    for m in candidates()? {
        let mut probes = vec![];
        for s in [
            Shape {
                m: 128,
                n: 128,
                k: 256,
            },
            if m.compute == 77 {
                Shape {
                    m: 1024,
                    n: 1536,
                    k: 1024,
                }
            } else {
                Shape {
                    m: 4096,
                    n: 4096,
                    k: 4096,
                }
            },
        ] {
            let result = Descriptors::new(&m,s,scale.ptr,scale.ptr).and_then(|d| d.heuristics())
                .map(|hs| hs.iter().map(|h| json!({"state":h.state,"flags":flags(&h.algo).ok(),"config":config(&h.algo)})).collect::<Vec<_>>());
            probes.push(json!({"shape":s,"result":result}));
        }
        let exposed = probes
            .iter()
            .all(|p| p["result"]["Ok"].as_array().is_some_and(|a| !a.is_empty()));
        let contract = output_contract(&m);
        let supported = exposed && contract.is_ok();
        coverage.push(json!({"mode":m,"probes":probes,"library_candidates_at_both_shapes":exposed,
            "documented_output_contract":contract,"eligible_for_validation":supported,
            "contract_source":"https://docs.nvidia.com/cuda/archive/13.0.2/cublas/index.html#cublasltmatmul",
            "scope":"Descriptor exposure only; no candidates does not prove absent hardware support. A heuristic cannot override the documented datatype contract."}));
        run::write(&out.join("coverage.json"), &json!(coverage))?;
        if !supported {
            println!("{}: no paired-shape library route", m.name);
            continue;
        }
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
                let dir =
                    out.join("validation")
                        .join(format!("{}-{}-edge{}", m.name, s.name(), edge));
                if !run::child(
                    &json!({"mode":m,"shape":s,"correctness":true,"edge":edge}),
                    &dir,
                )? {
                    return Err(format!(
                        "output validation failed at {}; stopped",
                        dir.display()
                    ));
                }
            }
        }
        println!("{}: four exhaustive correctness cases passed", m.name);
        ready.push(m);
    }
    run::write(&out.join("validation/validated-modes.json"), &json!(ready))?;
    println!("{} validated output modes", ready.len());
    Ok(())
}

fn jobs(selections: &[(Mode, Vec<Shape>)], phase: &str) -> Vec<Value> {
    let mut families: BTreeMap<String, Vec<&(Mode, Vec<Shape>)>> = BTreeMap::new();
    for row in selections {
        families.entry(family(&row.0)).or_default().push(row);
    }
    let families = families.values().collect::<Vec<_>>();
    let max_shapes = selections.iter().map(|r| r.1.len()).max().unwrap();
    let mut jobs = vec![];
    for round in 0..3 {
        for si in 0..max_shapes {
            for fi in 0..families.len() {
                let rows = families[(fi + round + si) % families.len()];
                for oi in 0..rows.len() {
                    let (m, ss) = rows[(oi + round + si) % rows.len()];
                    if si >= ss.len() {
                        continue;
                    }
                    let s = ss[(si + round * 3) % ss.len()];
                    jobs.push(json!({"mode":m,"shape":s,"round":round+1,"phase":phase,"correctness":false,"profile":false}));
                }
            }
        }
    }
    jobs
}

fn read_modes(setup: &Value) -> Result<Vec<Mode>> {
    let modes: Vec<Mode> =
        serde_json::from_value(setup["modes"].clone()).map_err(|e| e.to_string())?;
    let allowed = candidates()?;
    let mut seen = BTreeSet::new();
    for m in &modes {
        output_contract(m)?;
        if !allowed.iter().any(|a| json!(a) == json!(m)) || !seen.insert(m.name.clone()) {
            return Err("unapproved or duplicate output mode".into());
        }
    }
    if modes.is_empty() {
        return Err("empty output cohort".into());
    }
    Ok(modes)
}

pub fn plan(native: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("output plan exists".into());
    }
    let evidence = run::read(native)?;
    let mut modes = vec![];
    for p in evidence.as_array().ok_or("native rows")? {
        if p["eligible"] != true
            || !p["metrics"]["sm__inst_executed_pipe_tensor.sum"]
                .as_f64()
                .is_some_and(|v| v > 0.)
        {
            return Err("missing output-mode Tensor Core evidence".into());
        }
        let dir = Path::new(p["evidence"].as_str().ok_or("native path")?);
        let r = run::read(&dir.join("target/result.json"))?;
        if r["mode"] != p["mode"]
            || r["selected"]["validation"]["passed"] != true
            || r["exhaustive"] != true
            || !dir.join("native.ncu-rep").exists()
        {
            return Err("native output-mode validation missing".into());
        }
        modes.push(serde_json::from_value::<Mode>(p["mode"].clone()).map_err(|e| e.to_string())?);
    }
    let model = theory::Model::defaults()?;
    let mut predictions = vec![];
    let mut candidates = vec![];
    for m in &modes {
        let mut proposed = vec![];
        for s in shapes(m) {
            let q = bytes(m, s);
            let (tm, tn) = if m.compute == 77 {
                (128, 256)
            } else {
                (128, 128)
            };
            if s.m % tm == 0
                && s.n % tn == 0
                && (s.m / tm) * (s.n / tn) % 48 == 0
                && q <= 18 * 1024 * 1024 + 8
            {
                proposed.push(s);
            }
            candidates
                .push(json!({"mode":m,"shape":s,"theory":theory::evaluate(&model,m,s,q,None)?}));
        }
        let max = proposed
            .iter()
            .map(|s| s.m * s.n * s.k)
            .max()
            .ok_or("no prediction")?;
        predictions.push(json!({"mode":m,"predictions":proposed.into_iter().filter(|s|s.m*s.n*s.k==max).map(|s|json!({"shape":s})).collect::<Vec<_>>()}));
    }
    let selections = modes
        .iter()
        .map(|m| (m.clone(), shapes(m)))
        .collect::<Vec<_>>();
    let jobs = jobs(&selections, "output-shape-discovery");
    let setup = json!({"experiment":"GB10-GEMM-SHAPES-001","created_ms":now(),"modes":modes,
        "native_source":native,"native_evidence":evidence,"jobs":jobs,"cases":jobs.len(),"trials":jobs.len()*5,
        "theory_model":model,"candidates":candidates,
        "scope":"Tensor Core GEMM: paired BF16/FP32 outputs where exposed, native FP16 and INT8 companions. TF32 small rectangles only. No full FP32 or FP64.",
        "prediction_basis":"Conditional full-wave/18-MiB hypothesis: 128x256 TF32, 128x128 otherwise, one resident block per SM, largest useful work fitting the rule. Historical results informed candidates; not blind or guaranteed. Per-mode compute ceilings unresolved.",
        "confirmation":"Union of each paired output's top two and predicted shapes; 3x5 new trials; all within 2% of best plus any round winners retained. Companion rows independent."});
    read_modes(&setup)?;
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    run::write(&out.join("setup.json"), &setup)?;
    run::write(
        &out.join("predictions.json"),
        &json!({"experiment":"GB10-GEMM-SHAPES-001","rows":predictions}),
    )?;
    println!(
        "Frozen {} modes, {} cases / {} trials",
        modes.len(),
        jobs.len(),
        jobs.len() * 5
    );
    Ok(())
}

pub fn execute(setup: &Path, out: &Path) -> Result<()> {
    let v = run::read(setup)?;
    let modes = read_modes(&v)?;
    let expected = jobs(
        &modes
            .into_iter()
            .map(|m| {
                let ss = shapes(&m);
                (m, ss)
            })
            .collect::<Vec<_>>(),
        "output-shape-discovery",
    );
    if v["jobs"] != json!(expected) {
        return Err("output discovery queue mismatch".into());
    }
    let path = out.with_extension("jobs.json");
    if path.exists() || out.exists() {
        return Err("output discovery exists".into());
    }
    run::write(&path, &json!(expected))?;
    run::jobs(&path, out)
}

fn checked(root: &Path, phase: &str) -> Result<Vec<analysis::Group>> {
    let v = run::read(&root.join("design/setup.json"))?;
    let modes = read_modes(&v)?;
    let expected = if phase == "measurement" {
        v["jobs"].clone()
    } else {
        run::read(&root.join("confirmation-jobs.json"))?
    };
    let cohort = root.join(phase);
    if run::read(&cohort.join("ordered-jobs.json"))? != expected {
        return Err("ordered output queue mismatch".into());
    }
    for (i, j) in expected.as_array().ok_or("jobs")?.iter().enumerate() {
        let dir = cohort.join(format!("case-{i:04}"));
        let r = run::read(&dir.join("result.json"))?;
        let m = modes
            .iter()
            .find(|m| json!(m) == j["mode"])
            .ok_or("unapproved measured mode")?;
        if !shapes(m).iter().any(|s| json!(s) == j["shape"])
            || run::read(&dir.join("job.json"))? != *j
            || r["mode"] != j["mode"]
            || r["shape"] != j["shape"]
            || r["saved_algorithm_replay"] != false
        {
            return Err("output job/result mismatch".into());
        }
    }
    analysis::collect(&cohort)
}

pub fn confirmation(root: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("confirmation jobs exist".into());
    }
    let groups = checked(root, "measurement")?;
    let setup = run::read(&root.join("design/setup.json"))?;
    let predictions = run::read(&root.join("design/predictions.json"))?;
    let modes = read_modes(&setup)?;
    let mut selected: BTreeMap<String, BTreeMap<String, Shape>> = BTreeMap::new();
    for m in &modes {
        let mut gs = groups
            .iter()
            .filter(|g| g.mode.name == m.name)
            .collect::<Vec<_>>();
        gs.sort_by(|a, b| mean(b).total_cmp(&mean(a)));
        let family = selected.entry(family(m)).or_default();
        for g in gs.iter().take(2) {
            family.insert(g.shape.name(), g.shape);
        }
        let pred = predictions["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["mode"]["name"] == m.name)
            .ok_or("prediction")?;
        for p in pred["predictions"].as_array().unwrap() {
            let s: Shape = serde_json::from_value(p["shape"].clone()).map_err(|e| e.to_string())?;
            family.insert(s.name(), s);
        }
    }
    let rows = modes
        .into_iter()
        .map(|m| {
            let ss = selected[&family(&m)].values().copied().collect();
            (m, ss)
        })
        .collect::<Vec<_>>();
    let jobs = jobs(&rows, "output-shape-confirmation");
    run::write(out, &json!(jobs))?;
    println!(
        "Frozen confirmation: {} cases / {} trials",
        jobs.len(),
        jobs.len() * 5
    );
    Ok(())
}

fn mean(g: &analysis::Group) -> f64 {
    g.rates.iter().sum::<f64>() / g.rates.len() as f64
}
fn stats(g: &analysis::Group) -> Value {
    let m = mean(g);
    json!({"mean":m,"sample_sd":(g.rates.iter().map(|v|(v-m).powi(2)).sum::<f64>()/(g.rates.len()-1) as f64).sqrt(),"n":g.rates.len()})
}

pub fn profiles(root: &Path, out: &Path) -> Result<()> {
    let mut gs = checked(root, "measurement")?;
    gs.extend(checked(root, "confirmation")?);
    tensor::profile_groups(gs, out)
}

pub fn audit(root: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("output audit exists".into());
    }
    let dg = checked(root, "measurement")?;
    let cg = checked(root, "confirmation")?;
    let mut all = dg.clone();
    all.extend(cg.clone());
    let verified = tensor::verify_profiles(&root.join("profile-analysis/summary.json"), &all)?;
    let setup = run::read(&root.join("design/setup.json"))?;
    let predictions = run::read(&root.join("design/predictions.json"))?;
    let model = theory::Model::defaults()?;
    let mut rows = vec![];
    let mut pairs = vec![];
    for m in read_modes(&setup)? {
        let mut gs = cg
            .iter()
            .filter(|g| g.mode.name == m.name)
            .collect::<Vec<_>>();
        gs.sort_by(|a, b| mean(b).total_cmp(&mean(a)));
        let best = gs[0];
        let mut leading = BTreeSet::new();
        for g in &gs {
            if (mean(best) / mean(g) - 1.) * 100. < 2. {
                leading.insert(g.shape.name());
            }
        }
        let mut winners = vec![];
        for round in 1..=3 {
            let rate = |g: &&analysis::Group| {
                g.rounds.iter().find(|r| r["round"] == round).unwrap()["mean"]
                    .as_f64()
                    .unwrap()
            };
            let winner = gs
                .iter()
                .max_by(|a, b| rate(a).total_cmp(&rate(b)))
                .unwrap();
            leading.insert(winner.shape.name());
            winners.push(json!({"round":round,"shape":winner.shape,"mean":rate(winner)}));
        }
        let rankings=gs.iter().map(|g|Ok(json!({"shape":g.shape,"stats":stats(g),"leading":leading.contains(&g.shape.name()),"rounds":g.rounds,
            "theory":theory::evaluate(&model,&m,g.shape,bytes(&m,g.shape),Some(mean(g)))?}))).collect::<Result<Vec<_>>>()?;
        let pred = predictions["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["mode"]["name"] == m.name)
            .unwrap();
        let predicted=pred["predictions"].as_array().unwrap().iter().map(|p|{
            let g=gs.iter().find(|g|json!(g.shape)==p["shape"]).unwrap();
            json!({"shape":g.shape,"percent_below_best":(1.-mean(g)/mean(best))*100.,"stats":stats(g)})
        }).collect::<Vec<_>>();
        rows.push(json!({"mode":m,"discovery_shapes":dg.iter().filter(|g|g.mode.name==m.name).count(),"confirmation_shapes":gs.len(),
            "rankings":rankings,"round_winners":winners,"prediction_comparison":predicted}));
        if m.output == 14 {
            for g in &gs {
                if let Some(other) = cg.iter().find(|h| {
                    family(&h.mode) == family(&m)
                        && h.mode.output == 0
                        && h.shape.name() == g.shape.name()
                }) {
                    pairs.push(json!({"family":family(&m),"shape":g.shape,"bf16_output":stats(g),"fp32_output":stats(other),"bf16_over_fp32":mean(g)/mean(other)}));
                }
            }
        }
    }
    run::write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","created_ms":now(),"source":root,
        "discovery_cases":dg.len()*3,"discovery_trials":dg.len()*15,"confirmation_cases":cg.len()*3,"confirmation_trials":cg.len()*15,
        "native_variants":verified,"rows":rows,"matched_output_pairs":pairs,"full_fp32_cases":0,
        "scope":"Separate three-round discovery/confirmation; leading group is all shapes within 2% of highest confirmation mean plus round winners. Bounded warm GEMM, not global optimum or equal numerical accuracy."}),
    )?;
    println!(
        "PASS: {} discovery and {} confirmation groups, {verified} native variants",
        dg.len(),
        cg.len()
    );
    Ok(())
}
