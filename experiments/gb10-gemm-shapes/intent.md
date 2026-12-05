# Experiment intent

`GB10-GEMM-SHAPES-001` · Reviewed 2026-10-26 (Europe/London).

Use one experiment with related comparisons, versioned in this repository and
separate from the `flops-ceiling` package, to answer:

1. How many streaming multiprocessors (SMs) and CUDA cores does GB10 have?
2. How do those hardware specifications relate to matrix shape and GEMM performance?
3. What best-performing GEMM shape can we propose from the SM and CUDA-core
   specifications, and do measurements support that proposal?

Document what we want to learn in the experiment specification and how to run
it in a practical experiment manual.

Consolidate reusable execution and workflow mechanisms in `flops-ceiling` and
execute this experiment through its public APIs; keep the study's research choices here.
Start with all GB10-supported Tensor Core modes, including integer and scaled variants.
In one comparison setup, compare only data types whose GEMM uses Tensor Cores;
keep full-FP32 CUDA-core measurements outside that comparison.
Report both BF16 and FP32 GEMM outputs where supported, and run matched
measurements to fill the output-format and best-shape comparison gaps.
Resolve uncertainties through additional hypothesis-driven measurements within
this experiment, using Nsight profiling where useful.
Include theoretical hardware/throughput calculations alongside the GEMM tests,
and use compute throughput relative to data movement to guide shape selection;
do not extend the large-shape sweeps for full FP32, TF32 or FP64.
