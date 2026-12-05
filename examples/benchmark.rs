use flops_ceiling::{Backend, Precision, Selection, Shape, Timing, gemm::*};
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let result = execute(&Config {
        mode: Mode::preset(Precision::Nvfp4),
        shape: Shape {
            m: 4096,
            n: 4096,
            k: 4096,
        },
        device: 0,
        backend: Backend::Cublaslt,
        inputs: InputPolicy {
            seed_a: 42,
            seed_b: 137,
            edge_values: false,
            nvfp4_scale_codes: [0x28, 0x30, 0x38, 0x40],
            mxfp8_scale_codes: [119, 120, 121, 122],
        },
        validation: ValidationPolicy {
            samples: Samples::Count(256),
            relative_limit: 0.01,
            rms_limit: 0.005,
        },
        timing: TimingPolicy {
            kind: Timing::Graph,
            warmup: 10,
            iterations: 100,
            trials: 5,
        },
        tuning: TuningPolicy {
            workspace_bytes: 64 * 1024 * 1024,
            candidates: 32,
            split_k: vec![2, 4, 8],
            selection: Selection::Tune,
            warmup: 5,
            iterations: 20,
            trials: 3,
        },
        execution: Execution::Measure,
        profile: false,
        require_tensor_candidate: true,
        replay: None,
        allow_shape_transfer: false,
    })?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
