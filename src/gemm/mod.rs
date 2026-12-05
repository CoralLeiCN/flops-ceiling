//! Configurable, validated dense GEMM. Layout is column-major TN, alpha=1, beta=0.
//! Configuration selects arithmetic; native Tensor Core execution still requires profiling.
pub(crate) mod core;
pub mod diagnostic;
mod footprint;
pub mod inputs;
use crate::{Backend, Precision, Selection, Shape, Timing};
pub use footprint::Footprint;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub type Result<T> = std::result::Result<T, String>;
macro_rules! codes {
    ($name:ident { $($variant:ident = $code:expr),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all="snake_case")]
        #[repr(i32)]
        pub enum $name { $($variant = $code),+ }
        impl TryFrom<i32> for $name {
            type Error = String;
            fn try_from(code:i32)->Result<Self> { match code { $($code=>Ok(Self::$variant),)+ _=>Err(format!("unknown {} code {code}",stringify!($name))) } }
        }
    }
}
codes!(DataType { Fp32=0, Fp64=1, Fp16=2, Int8=3, Uint8=8, Int32=10, Bf16=14, Int4=16, Uint4=18, E4m3=28, E5m2=29, E2m3=31, E3m2=32, E2m1=33 });
codes!(Compute { Fp16=64, Fp32=68, PedanticFp32=69, Fp64=70, Int32=72, Tf32=77 });
codes!(ScaleMode { None=-1, ScalarFp32=0, Vec16E4m3=1, Vec32E8m0=2, OuterVec32=3, Vec128=4, Block128=5 });

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mode {
    pub name: String,
    pub a: DataType,
    pub b: DataType,
    pub output: DataType,
    pub compute: Compute,
    pub scale_a: ScaleMode,
    pub scale_b: ScaleMode,
}
impl Mode {
    /// Decode inventory codes without exposing CUDA pointers or ABI structures.
    pub fn from_codes(
        name: String,
        a: i32,
        b: i32,
        output: i32,
        compute: i32,
        scale_a: i32,
        scale_b: i32,
    ) -> Result<Self> {
        Ok(Self {
            name,
            a: a.try_into()?,
            b: b.try_into()?,
            output: output.try_into()?,
            compute: compute.try_into()?,
            scale_a: scale_a.try_into()?,
            scale_b: scale_b.try_into()?,
        })
    }
    pub fn preset(p: Precision) -> Self {
        let (t, o, c, s) = match p {
            Precision::Fp32 => (0, 0, 69, -1),
            Precision::Tf32 => (0, 0, 77, -1),
            Precision::Bf16 => (14, 14, 68, -1),
            Precision::Fp8 => (28, 14, 68, 0),
            Precision::Nvfp4 => (33, 14, 68, 1),
        };
        Self::from_codes(format!("{p:?}"), t, t, o, c, s, s).unwrap()
    }
    /// Descriptor legality is separate from encoder and execution availability.
    pub fn validate_contract(&self) -> Result<()> {
        use DataType::*;
        if (self.compute == Compute::Tf32
            && (self.a != Fp32 || self.b != Fp32 || self.output != Fp32))
            || (self.compute == Compute::Fp32
                && self.a == Fp16
                && self.b == Fp16
                && self.output == Bf16)
        {
            return Err("output combination outside documented cuBLASLt datatype contract".into());
        }
        Ok(())
    }
    fn cutile_precision(&self) -> Result<Precision> {
        for p in [
            Precision::Fp32,
            Precision::Bf16,
            Precision::Fp8,
            Precision::Nvfp4,
        ] {
            let mut preset = Self::preset(p);
            preset.name = self.name.clone();
            if &preset == self {
                return Ok(p);
            }
        }
        Err("cuTile supports full FP32 and BF16/E4M3/NVFP4 with BF16 output only".into())
    }
}
#[derive(Clone, Serialize)]
struct RawMode {
    name: String,
    a: i32,
    b: i32,
    output: i32,
    compute: i32,
    scale_a: i32,
    scale_b: i32,
}
impl From<&Mode> for RawMode {
    fn from(m: &Mode) -> Self {
        Self {
            name: m.name.clone(),
            a: m.a as i32,
            b: m.b as i32,
            output: m.output as i32,
            compute: m.compute as i32,
            scale_a: m.scale_a as i32,
            scale_b: m.scale_b as i32,
        }
    }
}
impl RawMode {
    fn scalar_type(&self) -> i32 {
        match self.compute {
            64 => 2,
            72 => 10,
            70 => 1,
            _ => 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputPolicy {
    pub seed_a: u64,
    pub seed_b: u64,
    pub edge_values: bool,
    /// Four positive scale encodings selected deterministically per block.
    pub nvfp4_scale_codes: [u8; 4],
    pub mxfp8_scale_codes: [u8; 4],
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Samples {
    Exhaustive,
    Count(usize),
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValidationPolicy {
    pub samples: Samples,
    pub relative_limit: f64,
    pub rms_limit: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimingPolicy {
    pub kind: Timing,
    pub warmup: usize,
    pub iterations: usize,
    pub trials: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TuningPolicy {
    pub workspace_bytes: usize,
    pub candidates: usize,
    pub split_k: Vec<i32>,
    pub selection: Selection,
    pub warmup: usize,
    pub iterations: usize,
    pub trials: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Execution {
    Validate,
    Measure,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub mode: Mode,
    pub shape: Shape,
    pub device: i32,
    pub backend: Backend,
    pub inputs: InputPolicy,
    pub validation: ValidationPolicy,
    pub timing: TimingPolicy,
    pub tuning: TuningPolicy,
    pub execution: Execution,
    pub profile: bool,
    /// Native execution is not proven by candidate flags. Zero flags need profiling.
    pub require_tensor_candidate: bool,
    pub replay: Option<SavedAlgorithm>,
    pub allow_shape_transfer: bool,
}
impl Config {
    pub fn validate(&self) -> Result<()> {
        self.shape.validate()?;
        self.mode.validate_contract()?;
        if self.device < 0
            || self.tuning.candidates == 0
            || self.tuning.candidates > 1024
            || self.timing.iterations == 0
            || self.timing.trials == 0
            || self.tuning.iterations == 0
            || self.tuning.trials == 0
            || self.tuning.workspace_bytes > isize::MAX as usize
            || self.tuning.split_k.iter().any(|s| *s < 2)
            || matches!(self.validation.samples, Samples::Count(0))
            || !self.validation.relative_limit.is_finite()
            || self.validation.relative_limit <= 0.
            || !self.validation.rms_limit.is_finite()
            || self.validation.rms_limit <= 0.
        {
            return Err("invalid device, tuning, timing or validation configuration".into());
        }
        if !matches!(
            self.mode.output,
            DataType::Fp32 | DataType::Fp64 | DataType::Fp16 | DataType::Bf16 | DataType::Int32
        ) {
            return Err("unsupported output encoder".into());
        }
        if self.backend == Backend::Cutile {
            if !cfg!(feature = "cutile") {
                return Err("rebuild with --features cutile".into());
            }
            self.mode.cutile_precision()?;
        }
        if self.require_tensor_candidate && self.mode.compute == Compute::PedanticFp32 {
            return Err("full FP32 cannot require a Tensor Core candidate".into());
        }
        Ok(())
    }
}

/// Backend-specific opaque descriptor with the configuration and device identity
/// that produced it. Only `execute` records are supported; descriptors are not portable.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedAlgorithm {
    pub schema_version: u32,
    pub opaque: [u64; 8],
    pub workspace: usize,
    pub mode: Mode,
    pub shape: Shape,
    pub backend: Backend,
    pub device: Value,
}
impl SavedAlgorithm {
    fn new(c: &Config, device: &Value, opaque: [u64; 8], workspace: usize) -> Self {
        Self {
            schema_version: 1,
            opaque,
            workspace,
            mode: c.mode.clone(),
            shape: c.shape,
            backend: c.backend,
            device: device.clone(),
        }
    }
    fn validate(&self, c: &Config, device: &Value) -> Result<()> {
        let mut saved_mode = self.mode.clone();
        saved_mode.name = c.mode.name.clone();
        if self.schema_version != 1
            || saved_mode != c.mode
            || self.backend != c.backend
            || (!c.allow_shape_transfer && self.shape != c.shape)
            || ["runtime", "driver_api", "cublasLt", "pci_bus", "properties"]
                .iter()
                .any(|k| self.device[*k] != device[*k])
        {
            return Err("saved algorithm configuration/device/library mismatch".into());
        }
        // Container bind mounts can rename the same CUDA libraries. Compare
        // versioned basenames as well as the queried runtime/library versions.
        let builds = |v: &Value| -> Result<Vec<String>> {
            let mut names = v["libraries"]
                .as_array()
                .ok_or("missing library identity")?
                .iter()
                .map(|p| {
                    let name = std::path::Path::new(p.as_str().ok_or("invalid library path")?)
                        .file_name()
                        .ok_or("missing library basename")?;
                    Ok(name.to_string_lossy().into_owned())
                })
                .collect::<Result<Vec<_>>>()?;
            names.sort();
            names.dedup();
            Ok(names)
        };
        if builds(&self.device)? != builds(device)? {
            return Err("saved algorithm library build mismatch".into());
        }
        if c.backend == Backend::Cutile && !core::valid_tile(c, self.opaque) {
            return Err("saved cuTile tile is not a supported kernel specialization".into());
        }
        Ok(())
    }
}

/// Execute on the calling thread and restore its original device. Configuration,
/// candidates, rejection reasons, timing boundaries, validation, telemetry and
/// saved replay identity are returned as a versioned JSON record. No study ID is added.
pub fn execute(config: &Config) -> Result<Value> {
    core::execute(config)
}
pub fn device_info(device: i32) -> Result<Value> {
    core::device(device)
}
/// Inventory only: available heuristics are not evidence of valid/native GEMM.
pub fn probe(
    mode: &Mode,
    shape: Shape,
    device: i32,
    workspace: usize,
    candidates: usize,
) -> Result<Vec<Value>> {
    shape.validate()?;
    mode.validate_contract()?;
    if candidates == 0 || candidates > 1024 {
        return Err("invalid heuristic count".into());
    }
    core::probe(mode, shape, device, workspace, candidates)
}
