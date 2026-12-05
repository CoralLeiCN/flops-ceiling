//! Encoded storage used by the GEMM engine; excludes workspace and host references.
use super::*;

impl DataType {
    pub fn storage_bytes(self, elements: usize) -> Result<usize> {
        let (numerator, denominator) = match self {
            Self::Fp64 => (8, 1),
            Self::Fp32 | Self::Int32 => (4, 1),
            Self::Fp16 | Self::Bf16 => (2, 1),
            Self::Int8 | Self::Uint8 | Self::E4m3 | Self::E5m2 => (1, 1),
            Self::Int4 | Self::Uint4 | Self::E2m1 => (1, 2),
            Self::E2m3 | Self::E3m2 => return Err("FP6 storage layout is not implemented".into()),
        };
        elements
            .checked_mul(numerator)
            .map(|n| n.div_ceil(denominator))
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or("storage size overflow".into())
    }
}
impl ScaleMode {
    /// None/scalar modes reserve one f32, matching the engine's scale buffers.
    pub fn storage_bytes(self, rows: usize, k: usize) -> Result<usize> {
        let block = match self {
            Self::None | Self::ScalarFp32 => return Ok(4),
            Self::Vec16E4m3 => 16,
            Self::Vec32E8m0 => 32,
            _ => return Err("scale storage layout is not implemented".into()),
        };
        if rows == 0 || k == 0 || !k.is_multiple_of(block) {
            return Err("invalid block scale dimensions".into());
        }
        rows.div_ceil(128)
            .checked_mul((k / block).div_ceil(4))
            .and_then(|n| n.checked_mul(512))
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or("scale size overflow".into())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Footprint {
    pub a: usize,
    pub b: usize,
    pub output: usize,
    pub a_scales: usize,
    pub b_scales: usize,
    pub total: usize,
}
impl Mode {
    pub fn footprint(&self, s: Shape) -> Result<Footprint> {
        if [s.m, s.n, s.k].contains(&0) {
            return Err("zero footprint dimension".into());
        }
        let product =
            |a: usize, b: usize| a.checked_mul(b).ok_or("matrix size overflow".to_owned());
        let a = self.a.storage_bytes(product(s.m, s.k)?)?;
        let b = self.b.storage_bytes(product(s.n, s.k)?)?;
        let output = self.output.storage_bytes(product(s.m, s.n)?)?;
        let a_scales = self.scale_a.storage_bytes(s.m, s.k)?;
        let b_scales = self.scale_b.storage_bytes(s.n, s.k)?;
        let total = [a, b, output, a_scales, b_scales]
            .into_iter()
            .try_fold(0usize, |sum, n| {
                sum.checked_add(n).ok_or("footprint overflow")
            })?;
        Ok(Footprint {
            a,
            b,
            output,
            a_scales,
            b_scales,
            total,
        })
    }
}
