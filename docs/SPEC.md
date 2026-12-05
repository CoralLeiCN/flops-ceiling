# Package specification

This package uses Rust to measure NVIDIA GPU TFLOPS, initially targeting DGX
Spark with BF16, FP32, FP8, and FP4 benchmarks. This document describes the
reusable package's implemented behavior. Experiment-specific intent,
specifications and plans are versioned separately in
[experiment workspaces](../experiments/gb10-gemm-shapes/README.md) within this
repository. Raw measurements and journals remain in the external artifact archive.

The [shared GEMM design](reusable-gemm-design.md) describes the implemented
package/experiment boundary. There is one GEMM engine, used through public Cargo
APIs by both the package CLI and the experiment. Backward compatibility with the
previous GEMM Rust API and result schema is not provided.

## Benchmark scope

- `gemm::Config` independently selects input encodings, compute mode, output,
  scaling, seeds, scale patterns, validation limits, tuning and timing counts.
  Complete GEMM uses column-major TN views, alpha=1, beta=0 and useful work
  `2*M*N*K`. Floating-point rates are TFLOPS; integer rates are TOPS.
- The cuBLASLt execution/encoding path covers full FP32, TF32, FP64, FP16,
  BF16, FP8 E4M3/E5M2, mixed FP8 operands, NVFP4, mixed FP4/FP8 block scales,
  and bounded INT8/INT32. FP32, FP16, BF16, FP64 and INT32 outputs are represented
  independently; valid combinations depend on the backend. The invalid
  TF32/BF16-output and FP16/BF16-output combinations are rejected before launch.
  Inventory-only datatype/scale enum values do not imply implemented encoders
  or hardware support.
- cuTile supports full FP32 with FP32 output and BF16/E4M3/NVFP4 with BF16
  output. It shares the GEMM engine's resources, encoding, validation and timing.
  Unsupported cuTile combinations return an error.
- Full FP32 uses pedantic cuBLASLt computation; TF32 is a distinct compute mode
  with FP32 storage/accumulation/output and checked algorithm flags. Flags are
  candidate filters, not profiler evidence of native Tensor Core execution.
- Tuning retains heuristic and legal split-K candidates, validates before
  timing, and selects the minimum median. Checked saved replay never retunes;
  shape transfer requires an explicit option. Graph and stream measurement,
  correctness-only execution, telemetry and profiler ranges are shared.
- References sum decoded inputs in FP64; INT32 output requires exact sampled
  agreement. FP64 source values are generated from FP32, so these checks do not
  establish numerical behavior over the entire FP64 range. Raw rates exclude
  input generation, quantization, transfers and validation.
- Public diagnostics inspect saved GEMM outputs and execute caller-authored
  instruction probes with owned GPU resources. Statistics, Nsight CSV decoding,
  unit conversion, conditional roofline and tile/wave calculations are reusable;
  callers supply hardware assumptions and interpret the evidence.
- Shared workflow APIs own tool logs/exit records, background process lifetime,
  explicit Nsight capture/export, saved-selection evidence coverage and cohort
  auditing against caller-supplied timing/round requirements. Encoded footprint
  calculations share storage rules with the engine. Study queues, thresholds,
  tool/container paths and hardware hypotheses remain outside the package.
- The separate register API measures repeated BF16, FP8 E4M3 and FP4 tensor
  instructions, plus full FP32 scalar FMA on CUDA cores. Tensor modes support
  dense and structured 2:4 sparsity; FP32 supports dense only. NVFP4 UE4M3
  and MXFP4 UE8M0 block scaling remain specific to FP4. Uniform A/B values,
  block scales, accumulator initialization, launch geometry and timing counts
  are configurable through Rust and the CLI.
- Sparse instruction throughput uses dense-equivalent FLOP counts. Register-only
  results are reported separately from full GEMM throughput.

## Prior work and attribution

The register-only benchmark credits
**[secYOUre/nvfp4bench](https://github.com/secYOUre/nvfp4bench)** for its measurement
approach and instruction-level reference implementation, particularly
[`src/peak_mma.cu`](https://github.com/secYOUre/nvfp4bench/blob/main/src/peak_mma.cu).
That work demonstrates repeated register-resident FP4 MMA instructions with
independent accumulators to measure dense and sparse tensor-core throughput.

Our implementation follows that approach through a separate Rust API that
generates PTX and launches it through the CUDA Driver API. It includes NVFP4
UE4M3 scaling, checksum validation, configurable repetitions, and structured
result records. The original register-only methodology is credited to
`secYOUre/nvfp4bench`.

See [GEMM methodology](benchmarking.md),
[register-only API and methodology](register-ceiling.md), and the
[final performance report](final-report.md)
for implementation details and measured results.
