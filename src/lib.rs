//! Shared GEMM execution, diagnostic probes and register arithmetic benchmarks.
pub mod analysis;
mod ffi;
pub mod gemm;
pub mod probe;
pub mod profiling;
pub mod registers;
pub mod theory;
#[cfg(feature = "cutile")]
mod tile;
pub mod workflow;
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    process::Command,
    str::FromStr,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Debug)]
pub struct Error(pub String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// Full IEEE FP32 inputs, accumulation and output; no TF32 substitution.
    Fp32,
    /// FP32 storage with TF32 Tensor Core multiplication and FP32 accumulation.
    /// Supported by cuBLASLt only.
    Tf32,
    Bf16,
    Fp8,
    Nvfp4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Timing {
    Stream,
    Graph,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Selection {
    Heuristic,
    Tune,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum Backend {
    #[default]
    Cublaslt,
    Cutile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}
impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}x{}", self.m, self.n, self.k)
    }
}
impl FromStr for Shape {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        let dims: std::result::Result<Vec<usize>, _> = s.split('x').map(str::parse).collect();
        match dims {
            Ok(d) if d.len() == 3 => Ok(Self {
                m: d[0],
                n: d[1],
                k: d[2],
            }),
            _ => Err(Error(
                "shape must be MxNxK, for example 4096x4096x4096".into(),
            )),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Statistics {
    pub mean: f64,
    pub sample_stddev: Option<f64>,
    pub min: f64,
    pub max: f64,
}
impl Statistics {
    pub fn of(values: &[f64]) -> Self {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        Self {
            mean,
            sample_stddev: (values.len() > 1).then(|| {
                (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64)
                    .sqrt()
            }),
            min: values.iter().copied().fold(f64::INFINITY, f64::min),
            max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Telemetry {
    pub unix_ms: u128,
    pub csv: Option<String>,
    pub unavailable_reason: Option<String>,
}
pub fn telemetry(pci_bus: &str) -> Telemetry {
    let output = Command::new("nvidia-smi").args(["-i",pci_bus,"--query-gpu=name,uuid,pci.bus_id,driver_version,temperature.gpu,utilization.gpu,power.draw,clocks.sm,clocks.mem","--format=csv,noheader"]).output();
    let (csv, reason) = match output {
        Ok(o) if o.status.success() => (
            Some(String::from_utf8_lossy(&o.stdout).trim().to_owned()),
            None,
        ),
        Ok(o) => (
            None,
            Some(String::from_utf8_lossy(&o.stderr).trim().to_owned()),
        ),
        Err(e) => (None, Some(e.to_string())),
    };
    Telemetry {
        unix_ms: unix_ms(),
        csv,
        unavailable_reason: reason,
    }
}
pub fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

impl Shape {
    pub fn name(self) -> String {
        self.to_string()
    }
    pub fn validate(self) -> std::result::Result<(), String> {
        if self.m == 0
            || self.n == 0
            || self.k == 0
            || !self.m.is_multiple_of(16)
            || !self.n.is_multiple_of(16)
            || !self.k.is_multiple_of(32)
            || [self.m, self.n, self.k]
                .iter()
                .any(|d| *d > i32::MAX as usize)
        {
            return Err(
                "positive M/N multiples of 16 and K multiple of 32 within i32 range required"
                    .into(),
            );
        }
        for (a, b) in [(self.m, self.n), (self.m, self.k), (self.n, self.k)] {
            a.checked_mul(b)
                .and_then(|n| n.checked_mul(8))
                .filter(|n| *n <= isize::MAX as usize)
                .ok_or("matrix byte size overflow")?;
        }
        Ok(())
    }
}
