//! Auditing and grouping file-backed GEMM cohorts under an explicit timing protocol.
use crate::{
    Shape, Timing,
    workflow::{self, Result},
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone)]
pub struct Group<M> {
    pub mode: M,
    pub shape: Shape,
    pub rates: Vec<f64>,
    pub rounds: Vec<Value>,
    pub files: Vec<PathBuf>,
}
pub struct TimingContract {
    pub kind: Timing,
    /// Caller-verified timing for archival records with no schema or configuration.
    pub legacy_unversioned_kind: Option<Timing>,
    pub trials: usize,
    pub warmup: usize,
    pub iterations: usize,
    pub tune_trials: usize,
    pub tune_warmup: usize,
    pub tune_iterations: usize,
    pub rate_absolute_tolerance: f64,
}
/// Validate a measured record against 2*M*N*K and per-GEMM CUDA-event milliseconds.
pub fn audit_rates(record: &Value, trials: usize, tolerance: f64) -> Result<Vec<f64>> {
    if trials == 0 || !tolerance.is_finite() || tolerance < 0. {
        return Err("invalid rate audit policy".into());
    }
    let shape: Shape =
        serde_json::from_value(record["shape"].clone()).map_err(|e| e.to_string())?;
    if [shape.m, shape.n, shape.k].contains(&0) {
        return Err("zero GEMM dimension".into());
    }
    let rates: Vec<f64> =
        serde_json::from_value(record["rates"].clone()).map_err(|e| e.to_string())?;
    let ms: Vec<f64> =
        serde_json::from_value(record["gpu_ms"].clone()).map_err(|e| e.to_string())?;
    if rates.len() != trials || ms.len() != trials {
        return Err("trial count mismatch".into());
    }
    let work = 2. * shape.m as f64 * shape.n as f64 * shape.k as f64;
    if rates.iter().zip(ms).any(|(r, t)| {
        !r.is_finite() || !t.is_finite() || t <= 0. || (*r - work / t / 1e9).abs() > tolerance
    }) {
        return Err("operation/timing audit failed".into());
    }
    Ok(rates)
}
pub fn audit_record(record: &Value, contract: &TimingContract) -> Result<Vec<f64>> {
    if record["profile"] != false || record["validation_after"]["passed"] != true {
        return Err("profiled or invalid measurement".into());
    }
    let kind = if record.get("configuration").is_none() && record.get("schema_version").is_none() {
        contract.legacy_unversioned_kind
    } else {
        serde_json::from_value(record["configuration"]["timing"]["kind"].clone()).ok()
    };
    if kind != Some(contract.kind) {
        return Err("timing contract mismatch: missing or unexpected timing kind".into());
    }
    for (key, n) in [
        ("warmup", contract.warmup),
        ("iterations", contract.iterations),
        ("tune_trials", contract.tune_trials),
        ("tune_warmup", contract.tune_warmup),
        ("tune_iterations", contract.tune_iterations),
    ] {
        if record[key].as_u64() != Some(n as u64) {
            return Err(format!("timing contract mismatch: {key}"));
        }
    }
    audit_rates(record, contract.trials, contract.rate_absolute_tolerance)
}

/// Directory schema: ordered-jobs.json, completed.json, and case directories
/// containing job.json/result.json/exit.json. Job round IDs and all timing
/// requirements are caller-supplied; complete job multiset coverage is checked.
pub fn collect<M: DeserializeOwned>(
    root: &Path,
    rounds: &[u64],
    contract: impl Fn(&Value) -> Result<TimingContract>,
) -> Result<Vec<Group<M>>> {
    let mut expected_rounds = rounds.to_vec();
    expected_rounds.sort_unstable();
    if rounds.is_empty() || expected_rounds.windows(2).any(|r| r[0] == r[1]) {
        return Err("empty or duplicate expected rounds".into());
    }
    let jobs: Vec<Value> = workflow::read(&root.join("ordered-jobs.json"))?;
    let completed: Value = workflow::read(&root.join("completed.json"))?;
    if jobs.is_empty() || completed["results"].as_u64() != Some(jobs.len() as u64) {
        return Err("incomplete or empty cohort".into());
    }
    let mut remaining: BTreeMap<String, usize> = BTreeMap::new();
    for job in &jobs {
        *remaining.entry(job.to_string()).or_default() += 1;
    }
    let mut groups: BTreeMap<(String, String), Group<M>> = BTreeMap::new();
    let mut dirs = fs::read_dir(root)
        .map_err(|e| e.to_string())?
        .map(|e| e.map(|e| e.path()).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>>>()?;
    dirs.sort();
    for dir in dirs {
        if !dir.is_dir() || !dir.join("result.json").exists() {
            continue;
        }
        let r: Value = workflow::read(&dir.join("result.json"))?;
        let job: Value = workflow::read(&dir.join("job.json"))?;
        let exit: Value = workflow::read(&dir.join("exit.json"))?;
        if exit["success"] != true || job["mode"] != r["mode"] || job["shape"] != r["shape"] {
            return Err(format!("invalid job/result at {}", dir.display()));
        }
        let count = remaining.get_mut(&job.to_string()).ok_or("unplanned job")?;
        *count = count.checked_sub(1).ok_or("duplicate job")?;
        let rates =
            audit_record(&r, &contract(&r)?).map_err(|e| format!("{}: {e}", dir.display()))?;
        let shape: Shape = serde_json::from_value(r["shape"].clone()).map_err(|e| e.to_string())?;
        let key = (r["mode"].to_string(), shape.name());
        if !groups.contains_key(&key) {
            let mode = serde_json::from_value(r["mode"].clone()).map_err(|e| e.to_string())?;
            groups.insert(
                key.clone(),
                Group {
                    mode,
                    shape,
                    rates: vec![],
                    rounds: vec![],
                    files: vec![],
                },
            );
        }
        let group = groups.get_mut(&key).unwrap();
        group.rates.extend(&rates);
        group.rounds.push(json!({"round":job["round"],"mean":crate::Statistics::of(&rates).mean,"selected":r["selected"],"footprints":r["footprints"],"validation":r["validation_after"]}));
        group.files.push(dir.join("result.json"));
    }
    if remaining.values().any(|n| *n != 0) {
        return Err("missing planned jobs".into());
    }
    for g in groups.values() {
        let mut actual = g
            .rounds
            .iter()
            .map(|r| r["round"].as_u64().ok_or("missing round ID".to_owned()))
            .collect::<Result<Vec<_>>>()?;
        actual.sort_unstable();
        if actual != expected_rounds {
            return Err("round coverage mismatch".into());
        }
    }
    Ok(groups.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audits_timing_kind_with_an_explicit_legacy_policy() {
        let mut contract = TimingContract {
            kind: Timing::Graph,
            legacy_unversioned_kind: None,
            trials: 1,
            warmup: 10,
            iterations: 20,
            tune_trials: 0,
            tune_warmup: 0,
            tune_iterations: 0,
            rate_absolute_tolerance: 1e-7,
        };
        let legacy = json!({
            "shape": {"m": 16, "n": 16, "k": 32},
            "profile": false, "validation_after": {"passed": true},
            "warmup": 10, "iterations": 20, "tune_trials": 0,
            "tune_warmup": 0, "tune_iterations": 0,
            "gpu_ms": [1.0], "rates": [0.000016384],
        });
        let mut current = legacy.clone();
        current["schema_version"] = json!(2);
        current["configuration"] = json!({"timing": {"kind": "graph"}});
        assert!(audit_record(&current, &contract).is_ok());
        assert!(audit_record(&legacy, &contract).is_err());

        contract.legacy_unversioned_kind = Some(Timing::Graph);
        assert!(audit_record(&legacy, &contract).is_ok());

        current["configuration"]["timing"]["kind"] = json!("stream");
        assert!(audit_record(&current, &contract).is_err());
        contract.kind = Timing::Stream;
        assert!(audit_record(&current, &contract).is_ok());
        assert!(audit_record(&legacy, &contract).is_err());

        contract.kind = Timing::Graph;
        current.as_object_mut().unwrap().remove("configuration");
        assert!(audit_record(&current, &contract).is_err());
    }
}
