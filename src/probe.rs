//! Execute caller-authored one-warp instruction probes with owned GPU resources.
use std::path::Path;
/// Load a cubin and call a single-warp entry with an output pointer followed by
/// 32-bit scalar parameters. Initialization and download are outside capture.
///
/// # Safety
/// The cubin must use exactly this parameter ABI, write at most `output_words`
/// u32 words, and perform no other invalid accesses or unsafe device operations.
/// This function cannot validate arbitrary caller-authored GPU machine code.
pub unsafe fn run_u32(
    device: i32,
    cubin: &Path,
    entry: &str,
    output_words: usize,
    parameters: &[u32],
    profile: bool,
) -> Result<Vec<u32>, String> {
    unsafe { crate::gemm::core::run_probe(device, cubin, entry, output_words, parameters, profile) }
}
