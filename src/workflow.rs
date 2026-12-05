//! File-backed tool execution. Callers supply commands, paths and failure policy.
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

pub type Result<T> = std::result::Result<T, String>;

pub fn read_json(path: &Path) -> Result<serde_json::Value> {
    read(path)
}

pub fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| format!("{}: {e}", path.display()))
}
pub fn write(path: &Path, value: &impl Serialize) -> Result<()> {
    fs::write(
        path,
        serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CommandSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub cwd: Option<PathBuf>,
}
impl CommandSpec {
    pub fn new(program: impl Into<PathBuf>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
            env: BTreeMap::new(),
            cwd: None,
        }
    }
    fn command(&self) -> Command {
        let mut c = Command::new(&self.program);
        c.args(&self.args).envs(&self.env).stdin(Stdio::null());
        if let Some(dir) = &self.cwd {
            c.current_dir(dir);
        }
        c
    }
}

/// Equal stdout/stderr paths merge both streams into one file.
#[derive(Clone, Debug)]
pub struct Logs {
    pub stdout: PathBuf,
    pub stderr: PathBuf,
    pub record: PathBuf,
}
impl Logs {
    fn attach(&self, command: &mut Command) -> Result<()> {
        let stdout = fs::File::create(&self.stdout).map_err(|e| e.to_string())?;
        let stderr = if self.stdout == self.stderr {
            stdout.try_clone()
        } else {
            fs::File::create(&self.stderr)
        }
        .map_err(|e| e.to_string())?;
        command.stdout(stdout).stderr(stderr);
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub command: CommandSpec,
    pub started_ms: u128,
    pub finished_ms: u128,
    pub exit_code: Option<i32>,
    pub success: bool,
    pub error: Option<String>,
    pub stopped_by_owner: bool,
}
impl Outcome {
    pub fn require_success(&self) -> Result<()> {
        if self.success {
            Ok(())
        } else {
            Err(format!(
                "{} failed: exit {:?}, {:?}",
                self.command.program.display(),
                self.exit_code,
                self.error
            ))
        }
    }
}

/// Nonzero exits and spawn failures are recorded outcomes, not lost errors.
/// Failure to create logs or persist the record returns an error.
pub fn run(spec: &CommandSpec, logs: &Logs) -> Result<Outcome> {
    let started_ms = crate::unix_ms();
    let mut command = spec.command();
    logs.attach(&mut command)?;
    let status = command.status();
    let outcome = Outcome {
        command: spec.clone(),
        started_ms,
        finished_ms: crate::unix_ms(),
        exit_code: status.as_ref().ok().and_then(|s| s.code()),
        success: status.as_ref().is_ok_and(|s| s.success()),
        error: status.err().map(|e| e.to_string()),
        stopped_by_owner: false,
    };
    write(&logs.record, &outcome)?;
    Ok(outcome)
}

/// Owned background tool (for example a telemetry sampler). Drop kills and reaps it.
/// Call `stop` to propagate shutdown/record-write errors explicitly.
pub struct Monitor {
    child: Option<Child>,
    record: PathBuf,
    outcome: Outcome,
}
impl Monitor {
    pub fn start(spec: &CommandSpec, logs: &Logs) -> Result<Self> {
        let mut command = spec.command();
        logs.attach(&mut command)?;
        let mut outcome = Outcome {
            command: spec.clone(),
            started_ms: crate::unix_ms(),
            finished_ms: 0,
            exit_code: None,
            success: false,
            error: None,
            stopped_by_owner: false,
        };
        match command.spawn() {
            Ok(child) => Ok(Self {
                child: Some(child),
                record: logs.record.clone(),
                outcome,
            }),
            Err(e) => {
                outcome.finished_ms = crate::unix_ms();
                outcome.error = Some(e.to_string());
                write(&logs.record, &outcome)?;
                Err(e.to_string())
            }
        }
    }
    fn finish(&mut self) -> Result<Outcome> {
        if let Some(mut child) = self.child.take() {
            let status = match child.try_wait() {
                Ok(Some(status)) => Ok(status),
                _ => {
                    self.outcome.stopped_by_owner = true;
                    let _ = child.kill();
                    child.wait()
                }
            };
            self.outcome.finished_ms = crate::unix_ms();
            self.outcome.exit_code = status.as_ref().ok().and_then(|s| s.code());
            self.outcome.success = status.as_ref().is_ok_and(|s| s.success());
            self.outcome.error = status.err().map(|e| e.to_string());
            write(&self.record, &self.outcome)?;
        }
        Ok(self.outcome.clone())
    }
    pub fn stop(mut self) -> Result<Outcome> {
        self.finish()
    }
}
impl Drop for Monitor {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            eprintln!("background tool shutdown: {e}");
        }
    }
}
