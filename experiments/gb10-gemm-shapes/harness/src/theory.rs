//! Explicit theoretical assumptions, kept separate from measured GEMM rates.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    experiment: String,
    sm_count: usize,
    cuda_cores: usize,
    l2_bytes: u64,
    assumed_sm_clock_ghz: f64,
    advertised_memory_bandwidth_gbps: f64,
    tensor_rate_assumptions: BTreeMap<String, Rate>,
    illustrative_dense_ops_per_cycle_per_sm: Vec<f64>,
    tile_assumptions: Vec<Tile>,
    provenance: Value,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rate {
    ops_per_cycle_per_sm: f64,
    basis: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Tile {
    m: usize,
    n: usize,
    k: usize,
    resident_blocks_per_sm: usize,
}

impl Model {
    pub fn defaults() -> Result<Self> {
        let m: Self = serde_json::from_str(include_str!("../../theory-model.json"))
            .map_err(|e| e.to_string())?;
        m.validate()?;
        Ok(m)
    }

    fn validate(&self) -> Result<()> {
        let positive = |v: f64| v.is_finite() && v > 0.;
        if self.experiment != "GB10-GEMM-SHAPES-001"
            || self.sm_count == 0
            || self.cuda_cores == 0
            || self.l2_bytes == 0
            || !positive(self.assumed_sm_clock_ghz)
            || !positive(self.advertised_memory_bandwidth_gbps)
            || self
                .illustrative_dense_ops_per_cycle_per_sm
                .iter()
                .any(|v| !positive(*v))
            || self
                .tensor_rate_assumptions
                .values()
                .any(|r| !positive(r.ops_per_cycle_per_sm) || r.basis.trim().is_empty())
            || self.tile_assumptions.is_empty()
            || self
                .tile_assumptions
                .iter()
                .any(|t| t.m == 0 || t.n == 0 || t.k == 0 || t.resident_blocks_per_sm == 0)
        {
            return Err("invalid theory model: positive finite rates, clocks, bandwidth and dimensions, and an explicit rate basis are required".into());
        }
        Ok(())
    }
}

fn capacity(
    model: &Model,
    ops_per_cycle: f64,
    work: f64,
    bytes: u64,
    measured: Option<f64>,
) -> Result<Value> {
    let p = model.sm_count as f64 * ops_per_cycle * model.assumed_sm_clock_ghz / 1000.;
    if !p.is_finite() || p <= 0. {
        return Err("invalid calculated compute capacity".into());
    }
    let bandwidth = model.advertised_memory_bandwidth_gbps;
    let intensity = work / bytes as f64;
    let memory_rate = bandwidth * intensity / 1000.;
    Ok(
        json!({"assumed_ops_per_cycle_per_sm":ops_per_cycle,"conditional_compute_teraops_per_s":p,
        "ideal_compute_time_ms":work/(p*1e9),
        "nominal_memory_ridge_ops_per_byte":p*1000./bandwidth,
        "cold_single_fetch_roofline_teraops_per_s":p.min(memory_rate),
        "cold_single_fetch_time_ms":(work/(p*1e9)).max(bytes as f64/(bandwidth*1e6)),
        "measured_fraction_of_assumed_compute":measured.map(|v|v/p),
        "scope":"Dense illustrative/explicit rate at an assumed clock; not a verified GB10 peak. Cold single-fetch memory scenario is not a bound on the measured warm-cache workload. Ratios may exceed one; never clamp or label as hardware utilization."}),
    )
}

pub fn evaluate(
    model: &Model,
    mode: &Mode,
    s: Shape,
    bytes: u64,
    measured: Option<f64>,
) -> Result<Value> {
    model.validate()?;
    if mode.compute == 69
        || s.m == 0
        || s.n == 0
        || s.k == 0
        || bytes == 0
        || measured.is_some_and(|v| !v.is_finite() || v <= 0.)
    {
        return Err("Tensor Core theory requires a non-FP32-control mode, nonzero GEMM/bytes and a finite positive measured rate".into());
    }
    let work = 2. * s.m as f64 * s.n as f64 * s.k as f64;
    let mut tiles = vec![];
    for t in &model.tile_assumptions {
        let mt = s.m.div_ceil(t.m) as f64;
        let nt = s.n.div_ceil(t.n) as f64;
        let kt = s.k.div_ceil(t.k) as f64;
        let blocks = mt * nt;
        let slots = model.sm_count as f64 * t.resident_blocks_per_sm as f64;
        let waves = (blocks / slots).ceil();
        let tile_eff = s.m as f64 * s.n as f64 / (mt * t.m as f64 * nt * t.n as f64);
        let k_eff = s.k as f64 / (kt * t.k as f64);
        let wave_eff = blocks / (slots * waves);
        tiles.push(json!({"assumption":t,"output_blocks":blocks,"wave_capacity_blocks":slots,
            "scheduling_waves":waves,"wave_efficiency":wave_eff,
            "output_tile_efficiency":tile_eff,"k_padding_efficiency":k_eff,
            "conditional_useful_compute_fraction":tile_eff*k_eff*wave_eff,
            "scope":"Conventional equal-duration blocks, split-K=1, full padded tile math, assumed residency. Not an occupancy measurement or a complete performance prediction."}));
    }
    let explicit = model
        .tensor_rate_assumptions
        .get(&mode.name)
        .map(|r| {
            capacity(model, r.ops_per_cycle_per_sm, work, bytes, measured)
                .map(|v| json!({"basis":r.basis,"calculation":v}))
        })
        .transpose()?;
    let scenarios = model
        .illustrative_dense_ops_per_cycle_per_sm
        .iter()
        .map(|r| capacity(model, *r, work, bytes, measured))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"mode":mode,"shape":s,"execution_path":"tensor_core",
        "rate_unit":if mode.compute==72 {"TOPS"} else {"TFLOPS"},
        "useful_operations":work,"nominal_encoded_bytes":bytes,
        "nominal_ops_per_byte":work/bytes as f64,
        "nominal_bytes_over_l2_capacity":bytes as f64/model.l2_bytes as f64,
        "cold_single_fetch_memory_time_ms":bytes as f64/(model.advertised_memory_bandwidth_gbps*1e6),
        "compute_formula":"P_teraops = SM_count * R_ops_per_cycle_per_SM * clock_GHz / 1000",
        "capacity_status":if explicit.is_some(){"explicit conditional rate assumption"}else{"per-mode GB10 rate unresolved"},
        "explicit_capacity":explicit,"illustrative_rate_scenarios":scenarios,"tile_scenarios":tiles,
        "measured_teraops_per_s":measured,
        "effective_useful_ops_per_sm_cycle_at_assumed_clock":measured.map(|v|v*1000./(model.sm_count as f64*model.assumed_sm_clock_ghz)),
        "effective_rate_scope":"Useful GEMM work normalized by the assumed clock, not a measured instruction issue rate or hardware capacity."}))
}

/// Add theory to existing evidence without changing the frozen predictions or trials.
pub fn analyze(root: &Path, model_path: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("refusing to overwrite theory analysis".into());
    }
    let model: Model = serde_json::from_value(run::read(model_path)?).map_err(|e| e.to_string())?;
    model.validate()?;
    let groups = tensor::collect(&root.join("design/setup.json"), &root.join("measurement"))?;
    let names = groups
        .iter()
        .map(|g| g.mode.name.as_str())
        .collect::<BTreeSet<_>>();
    if model
        .tensor_rate_assumptions
        .keys()
        .any(|name| !names.contains(name.as_str()))
    {
        return Err("rate assumption names a mode outside this Tensor Core cohort".into());
    }
    let traffic = run::read(&root.join("traffic-audit.json"))?;
    let traffic_rows = traffic["rows"].as_array().ok_or("traffic rows missing")?;
    let mut rows = vec![];
    for group in groups {
        let first = run::read(&group.files[0])?;
        let dev = run::read(&group.files[0].parent().unwrap().join("device.json"))?;
        if dev["properties"]["sm_count"]["value"] != model.sm_count
            || dev["properties"]["l2_bytes"]["value"] != model.l2_bytes
        {
            return Err("theory hardware does not match recorded device".into());
        }
        let q = ["a", "b", "output", "a_scales", "b_scales"]
            .iter()
            .map(|key| {
                first["footprints"][key]
                    .as_u64()
                    .ok_or("encoded byte count missing")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?
            .iter()
            .sum::<u64>();
        let mean = group.rates.iter().sum::<f64>() / group.rates.len() as f64;
        let sd = (group.rates.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
            / (group.rates.len() - 1) as f64)
            .sqrt();
        let mut entry = evaluate(&model, &group.mode, group.shape, q, Some(mean))?;
        entry["measured_sample_sd"] = json!(sd);
        entry["source_files"] = json!(group.files);
        entry["profiled_l2_evidence"] = json!(
            traffic_rows
                .iter()
                .filter(|r| r["mode"] == json!(group.mode) && r["shape"] == json!(group.shape))
                .map(
                    |r| json!({"l2_bytes_per_gemm":r["l2_bytes_per_gemm_profiled"],
            "ops_per_l2_byte":r["l2_intensity_flops_per_byte_profiled"],
            "matching_rounds":r["rounds_matching_captured_algorithm"],
            "kernels":r["profiles"]})
                )
                .collect::<Vec<_>>()
        );
        if entry["profiled_l2_evidence"].as_array().unwrap().is_empty() {
            return Err("no saved-algorithm L2 evidence for theoretical comparison".into());
        }
        println!(
            "{} {} work={:.0} bytes={} I={:.3} measured={:.3} +/- {:.3} {}",
            group.mode.name,
            group.shape.name(),
            entry["useful_operations"].as_f64().unwrap(),
            q,
            entry["nominal_ops_per_byte"].as_f64().unwrap(),
            mean,
            sd,
            entry["rate_unit"].as_str().unwrap()
        );
        rows.push(entry);
    }
    let fp32_context = model.cuda_cores as f64 * 2. * model.assumed_sm_clock_ghz / 1000.;
    run::write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","created_ms":now(),
        "source":root,"model_source":model_path,"model":model,"rows":rows,
        "cuda_core_context":{"formula":"CUDA_cores * 2 * clock_GHz / 1000",
            "conditional_full_fp32_TFLOPS":fp32_context,
            "scope":"Explanatory context only; not the Tensor Core ceiling and not a measured comparison row."},
        "scope":"Offline theoretical interpretation of existing audited measurements. Original predictions/results remain unchanged. No new GPU runs. Per-mode hardware peaks are unresolved unless separately established; supplied rates are explicitly conditional. L2 evidence is profiler-derived and cannot be combined with DRAM bandwidth to claim a warm-cache roofline."}),
    )?;
    println!(
        "Theory report: {} mode/shape groups; no GPU execution",
        rows.len()
    );
    Ok(())
}
