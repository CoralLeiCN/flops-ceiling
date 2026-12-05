//! The study's frozen protocol, expressed as package configuration.
use super::*;
use flops_ceiling::{
    Backend, Selection, Timing,
    gemm::{
        self, Config, Execution, InputPolicy, Samples, TimingPolicy, TuningPolicy, ValidationPolicy,
    },
};
pub fn config(
    mode: &Mode,
    s: Shape,
    correctness: bool,
    edge: bool,
    profile: bool,
    validation_only: bool,
) -> Result<Config> {
    let (rel, abs) = if mode.compute == 64 {
        (0.08, 0.08)
    } else if mode.compute == 77 {
        (0.001, 0.002)
    } else {
        match mode.output {
            14 => (0.01, 0.005),
            2 => (0.002, 0.001),
            1 => (1e-11, 1e-12),
            _ => (1e-5, 5e-6),
        }
    };
    Ok(Config {
        mode: mode.gemm()?,
        shape: s,
        device: 0,
        backend: Backend::Cublaslt,
        inputs: InputPolicy {
            seed_a: 42,
            seed_b: 137,
            edge_values: edge,
            nvfp4_scale_codes: [0x28, 0x30, 0x38, 0x40],
            mxfp8_scale_codes: [119, 120, 121, 122],
        },
        validation: ValidationPolicy {
            samples: if correctness {
                Samples::Exhaustive
            } else {
                Samples::Count(256)
            },
            relative_limit: rel,
            rms_limit: abs,
        },
        timing: TimingPolicy {
            kind: Timing::Graph,
            warmup: if mode.compute == 70 { 2 } else { 100 },
            iterations: if profile || mode.compute == 70 {
                1
            } else if s.m <= 3072 && s.n <= 3072 && s.k <= 3072 {
                1000
            } else {
                100
            },
            trials: if profile { 3 } else { 5 },
        },
        tuning: TuningPolicy {
            workspace_bytes: 64 * 1024 * 1024,
            candidates: 32,
            split_k: vec![2, 4, 8],
            selection: Selection::Tune,
            warmup: if mode.compute == 70 { 2 } else { 10 },
            iterations: if mode.compute == 70 { 1 } else { 20 },
            trials: 3,
        },
        execution: if correctness || validation_only {
            Execution::Validate
        } else {
            Execution::Measure
        },
        profile,
        require_tensor_candidate: mode.tensor(),
        replay: None,
        allow_shape_transfer: false,
    })
}
pub fn benchmark(
    mode: &Mode,
    s: Shape,
    correctness: bool,
    edge: bool,
    replay: Option<&Value>,
    profile: bool,
    validation_only: bool,
    allow_shape_transfer: bool,
) -> Result<Value> {
    let mut c = config(mode, s, correctness, edge, profile, validation_only)?;
    c.replay = replay
        .map(|r| serde_json::from_value(r["saved_algorithm"].clone()).map_err(|e| e.to_string()))
        .transpose()?;
    c.allow_shape_transfer = allow_shape_transfer;
    let mut result = gemm::execute(&c)?;
    result["experiment"] = json!("GB10-GEMM-SHAPES-001");
    Ok(result)
}
