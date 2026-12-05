//! Nsight command construction, exports and saved-selection evidence coverage.
//! Tool/container locations, counters and required capture counts belong to callers.
use crate::{
    analysis::ncu_details,
    workflow::{self, CommandSpec, Logs, Result},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Capture {
    /// Direct ncu command, or a container launcher ending in the ncu entry point/image.
    pub launcher: CommandSpec,
    pub profile_from_start: bool,
    pub replay_mode: String,
    pub cache_control: String,
    pub clock_control: String,
    pub pipeline_boost_state: String,
    pub metrics: Vec<String>,
    pub sections: Vec<String>,
    pub launch_count: Option<usize>,
}
impl Capture {
    pub fn command(&self, export: &Path, target: &CommandSpec) -> Result<CommandSpec> {
        if self.launch_count == Some(0) || !target.env.is_empty() || target.cwd.is_some() {
            return Err("capture needs a positive launch count and target environment/cwd set on the launcher".into());
        }
        let mut c = self.launcher.clone();
        c.args.extend(
            [
                "--profile-from-start",
                if self.profile_from_start { "on" } else { "off" },
                "--replay-mode",
                &self.replay_mode,
                "--cache-control",
                &self.cache_control,
                "--clock-control",
                &self.clock_control,
                "--pipeline-boost-state",
                &self.pipeline_boost_state,
            ]
            .map(str::to_owned),
        );
        if let Some(n) = self.launch_count {
            c.args.extend(["--launch-count".into(), n.to_string()]);
        }
        if !self.metrics.is_empty() {
            c.args.extend(["--metrics".into(), self.metrics.join(",")]);
        }
        for section in &self.sections {
            c.args.extend(["--section".into(), section.clone()]);
        }
        c.args.extend([
            "--csv".into(),
            "--export".into(),
            export.to_string_lossy().into_owned(),
            target.program.to_string_lossy().into_owned(),
        ]);
        c.args.extend(target.args.clone());
        Ok(c)
    }
}

/// Export the details page, preserving stderr and exit evidence before parsing CSV.
pub fn details(tool: &Path, report: &Path, csv: &Path) -> Result<BTreeMap<String, Value>> {
    let c = CommandSpec::new(
        tool,
        vec![
            "--import".into(),
            report.to_string_lossy().into_owned(),
            "--page".into(),
            "details".into(),
            "--csv".into(),
        ],
    );
    workflow::run(
        &c,
        &Logs {
            stdout: csv.into(),
            stderr: csv.with_extension("stderr"),
            record: csv.with_extension("exit.json"),
        },
    )?
    .require_success()?;
    Ok(ncu_details(
        &fs::read_to_string(csv).map_err(|e| e.to_string())?,
    ))
}
pub fn export(tool: &Path, report: &Path, out: &Path, name: &str) -> Result<Value> {
    let kernels = details(tool, report, &out.join(format!("{name}.csv")))?;
    let c = CommandSpec::new(
        tool,
        vec![
            "--import".into(),
            report.to_string_lossy().into_owned(),
            "--page".into(),
            "source".into(),
            "--print-source".into(),
            "sass".into(),
        ],
    );
    let sass = workflow::run(
        &c,
        &Logs {
            stdout: out.join(format!("{name}-sass.txt")),
            stderr: out.join(format!("{name}-sass.stderr")),
            record: out.join(format!("{name}-sass-exit.json")),
        },
    )?;
    Ok(json!({"kernels":kernels,"sass_export_exit":sass.exit_code,"sass_export_error":sass.error}))
}

/// Identity of a measured algorithm within a mode/shape comparison.
/// This is evidence matching, not permission to replay across device/library versions.
pub fn selection_key(record: &Value) -> Result<String> {
    let opaque = record["selected"]["opaque"]
        .as_array()
        .ok_or("missing opaque algorithm")?;
    if !record["mode"].is_object()
        || !record["shape"].is_object()
        || opaque.len() != 8
        || opaque.iter().any(|v| v.as_u64().is_none())
    {
        return Err("invalid selection identity".into());
    }
    Ok(json!([record["mode"], record["shape"], opaque]).to_string())
}
pub fn distinct_selections(
    files: impl IntoIterator<Item = PathBuf>,
) -> Result<Vec<(PathBuf, Value)>> {
    let mut seen = BTreeSet::new();
    let mut selected = vec![];
    for file in files {
        let r = workflow::read(&file)?;
        if seen.insert(selection_key(&r)?) {
            selected.push((file, r));
        }
    }
    Ok(selected)
}

pub struct EvidencePolicy<'a> {
    pub counter: &'a str,
    pub measured_launches: usize,
    pub minimum_positive_launches: usize,
    pub positive_launch_multiple: usize,
    pub require_sass: bool,
}

/// Check successful saved replay and its export independently of any arithmetic counter.
pub fn verify_replay(p: &Value, launches: usize, require_sass: bool) -> Result<(Value, Value)> {
    if launches == 0 {
        return Err("zero expected profile launches".into());
    }
    let dir = Path::new(p["source"].as_str().ok_or("profile path")?);
    let r: Value = workflow::read(&dir.join("target/result.json"))?;
    let saved: Value = workflow::read(Path::new(
        p["job"]["replay"].as_str().ok_or("saved result path")?,
    ))?;
    let exit: Value = workflow::read(&dir.join("exit.json"))?;
    let kernels = p["kernels"].as_object().ok_or("profile kernels")?;
    if selection_key(&r)? != selection_key(&saved)?
        || r["profile"] != true
        || r["validation_after"]["passed"] != true
        || r["gpu_ms"].as_array().map(Vec::len) != Some(launches)
        || exit["success"] != true
        || (require_sass && p["sass_export_exit"] != 0)
        || kernels.is_empty()
        || kernels.len() % launches != 0
    {
        return Err(format!(
            "profile replay/validation audit failed at {}",
            dir.display()
        ));
    }
    Ok((r, saved))
}
/// Verify exports of successful, numerically valid saved replays, then require
/// coverage of every measured selection. Counter evidence is never inferred from dtype.
pub fn verify_coverage(
    source: &Path,
    files: impl IntoIterator<Item = PathBuf>,
    policy: &EvidencePolicy<'_>,
) -> Result<usize> {
    if policy.measured_launches == 0
        || policy.minimum_positive_launches == 0
        || policy.positive_launch_multiple == 0
    {
        return Err("invalid profile evidence policy".into());
    }
    let profiles: Vec<Value> = workflow::read(source)?;
    let mut verified = BTreeSet::new();
    for p in profiles {
        let (r, _) = verify_replay(&p, policy.measured_launches, policy.require_sass)?;
        let kernels = p["kernels"].as_object().ok_or("profile kernels")?;
        let positive = kernels
            .values()
            .filter(|k| {
                k["metrics"][policy.counter]["number"]
                    .as_f64()
                    .is_some_and(|v| v.is_finite() && v > 0.)
            })
            .count();
        let key = selection_key(&r)?;
        if positive < policy.minimum_positive_launches
            || positive % policy.positive_launch_multiple != 0
        {
            return Err(format!("native counter evidence failed at {}", p["source"]));
        }
        verified.insert(key);
    }
    for file in files {
        if !verified.contains(&selection_key(&workflow::read(&file)?)?) {
            return Err(format!(
                "measured variant lacks native evidence: {}",
                file.display()
            ));
        }
    }
    Ok(verified.len())
}
