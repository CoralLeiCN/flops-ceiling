//! Conditional work, bandwidth and scheduling models with caller-supplied assumptions.
use crate::Shape;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
pub struct Capacity {
    pub sm_count: usize,
    pub assumed_sm_clock_ghz: f64,
    pub advertised_memory_bandwidth_gbps: f64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tile {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub resident_blocks_per_sm: usize,
}

pub fn capacity(
    model: &Capacity,
    ops_per_cycle: f64,
    work: f64,
    bytes: u64,
    measured: Option<f64>,
) -> Result<Value, String> {
    if model.sm_count == 0
        || ![
            ops_per_cycle,
            work,
            model.assumed_sm_clock_ghz,
            model.advertised_memory_bandwidth_gbps,
        ]
        .iter()
        .all(|v| v.is_finite() && *v > 0.)
        || bytes == 0
        || measured.is_some_and(|v| !v.is_finite() || v <= 0.)
    {
        return Err("invalid capacity inputs".into());
    }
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
        "scope":"Dense illustrative/explicit rate at an assumed clock; not a verified hardware peak. Cold single-fetch memory scenario is not a bound on the measured warm-cache workload. Ratios may exceed one; never clamp or label as hardware utilization."}),
    )
}

pub fn tiles(s: Shape, t: &Tile, sm_count: usize) -> Result<Value, String> {
    if [
        s.m,
        s.n,
        s.k,
        t.m,
        t.n,
        t.k,
        t.resident_blocks_per_sm,
        sm_count,
    ]
    .contains(&0)
    {
        return Err("zero scheduling dimension".into());
    }
    let mt = s.m.div_ceil(t.m) as f64;
    let nt = s.n.div_ceil(t.n) as f64;
    let kt = s.k.div_ceil(t.k) as f64;
    let blocks = mt * nt;
    let slots = sm_count as f64 * t.resident_blocks_per_sm as f64;
    let waves = (blocks / slots).ceil();
    let tile_eff = s.m as f64 * s.n as f64 / (mt * t.m as f64 * nt * t.n as f64);
    let k_eff = s.k as f64 / (kt * t.k as f64);
    let wave_eff = blocks / (slots * waves);
    Ok(
        json!({"assumption":t,"output_blocks":blocks,"wave_capacity_blocks":slots,
            "scheduling_waves":waves,"wave_efficiency":wave_eff,
            "output_tile_efficiency":tile_eff,"k_padding_efficiency":k_eff,
            "conditional_useful_compute_fraction":tile_eff*k_eff*wave_eff,
            "scope":"Conventional equal-duration blocks, split-K=1, full padded tile math, assumed residency. Not an occupancy measurement or a complete performance prediction."}),
    )
}
