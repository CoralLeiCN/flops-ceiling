use super::*;
pub struct Operand {
    pub bytes: Vec<u8>,
    pub scales: Vec<u8>,
    pub decoded: Vec<f32>,
    pub quantization_rmse: f64,
}
pub fn hash(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub fn source(i: usize, seed: u64) -> f32 {
    let v = (hash(seed.wrapping_add(i as u64)) >> 32) as u32;
    (v as f64 / u32::MAX as f64 * 2.0 - 1.0) as f32
}
pub fn half(v: u16) -> f32 {
    let s = if v & 0x8000 == 0 { 1.0 } else { -1.0 };
    let e = (v >> 10) & 31;
    let m = v & 1023;
    if e == 0 {
        s * m as f32 * 2_f32.powi(-24)
    } else if e == 31 {
        if m == 0 { s * f32::INFINITY } else { f32::NAN }
    } else {
        s * (1.0 + m as f32 / 1024.0) * 2_f32.powi(e as i32 - 15)
    }
}
pub fn to_half(v: f32) -> u16 {
    let raw = v.to_bits();
    let sign = ((raw >> 16) & 0x8000) as u16;
    let e = ((raw >> 23) & 255) as i32 - 127 + 15;
    let m = raw & 0x7fffff;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e < -10 {
        return sign;
    }
    if e <= 0 {
        let mant = m | 0x800000;
        let shift = (14 - e) as u32;
        let q = mant >> shift;
        let rem = mant & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        return sign | (q + u32::from(rem > half || (rem == half && q & 1 != 0))) as u16;
    }
    let q = ((e as u32) << 10) | (m >> 13);
    let rem = m & 8191;
    sign | (q + u32::from(rem > 4096 || (rem == 4096 && q & 1 != 0))) as u16
}
pub(crate) fn decode8(code: u8, t: i32) -> f32 {
    let (mb, bias) = if t == 28 { (3, 7) } else { (2, 15) };
    let exp = (code & 127) >> mb;
    let mant = code & ((1 << mb) - 1);
    let v = if exp == 0 {
        mant as f32 * 2_f32.powi(1 - bias - mb)
    } else {
        (1.0 + mant as f32 / (1 << mb) as f32) * 2_f32.powi(exp as i32 - bias)
    };
    if code & 128 != 0 { -v } else { v }
}
fn nearest(v: f32, table: &[f32]) -> usize {
    let hi = table.partition_point(|x| *x < v);
    if hi == 0 {
        return 0;
    }
    if hi == table.len() {
        return hi - 1;
    }
    let lo = hi - 1;
    let dl = v - table[lo];
    let dh = table[hi] - v;
    if dl < dh || (dl == dh && lo % 2 == 0) {
        lo
    } else {
        hi
    }
}
pub(crate) fn offset(row: usize, col: usize, cols: usize) -> usize {
    ((row / 128) * cols.div_ceil(4) + col / 4) * 512
        + (row % 32) * 16
        + ((row % 128) / 32) * 4
        + col % 4
}
pub fn generate(
    rows: usize,
    k: usize,
    dtype: DataType,
    scaling: ScaleMode,
    seed: u64,
    policy: &InputPolicy,
) -> Result<Operand> {
    let edge = policy.edge_values;
    if policy
        .nvfp4_scale_codes
        .iter()
        .any(|c| *c == 0 || *c >= 127)
        || policy
            .mxfp8_scale_codes
            .iter()
            .any(|c| *c == 0 || *c >= 254)
    {
        return Err("scale codes must decode to positive finite values".into());
    }
    let t = dtype as i32;
    let scale_mode = scaling as i32;
    if rows == 0 || k == 0 || !k.is_multiple_of(32) {
        return Err("encoding requires positive rows and K multiple of 32".into());
    }
    rows.checked_mul(k)
        .and_then(|n| n.checked_mul(8))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or("operand size overflow")?;
    if ![0, 1, 2, 14, 28, 29, 33, 3].contains(&t) {
        return Err(format!("encoder missing for {dtype:?}"));
    }
    if ![-1, 0, 1, 2].contains(&scale_mode) {
        return Err(format!("encoder missing for scale {scale_mode}"));
    }
    let count = rows * k;
    let size = match t {
        0 => 4,
        1 => 8,
        2 | 14 => 2,
        _ => 1,
    };
    let mut bytes = vec![0; if t == 33 { count / 2 } else { count * size }];
    let mut decoded = vec![0.0; count];
    let block = if scale_mode == 1 { 16 } else { 32 };
    let cols = k / block;
    let mut scales = if scale_mode > 0 {
        vec![0; rows.div_ceil(128) * cols.div_ceil(4) * 512]
    } else {
        1_f32.to_ne_bytes().to_vec()
    };
    let table = match t {
        28 => (0..127).map(|c| decode8(c, 28)).collect::<Vec<_>>(),
        29 => (0..124).map(|c| decode8(c, 29)).collect::<Vec<_>>(),
        33 => vec![0., 0.5, 1., 1.5, 2., 3., 4., 6.],
        _ => vec![],
    };
    let mut err2 = 0.0;
    let mut norm = 0.0;
    for row in 0..rows {
        for group in 0..k / block {
            let selector = (hash(seed ^ ((row * cols + group) as u64)) & 3) as usize;
            let scale = match scale_mode {
                1 => decode8(policy.nvfp4_scale_codes[selector], 28),
                2 => 2_f32.powi(policy.mxfp8_scale_codes[selector] as i32 - 127),
                _ => 1.0,
            };
            if scale_mode == 1 {
                scales[offset(row, group, cols)] = policy.nvfp4_scale_codes[selector];
            }
            if scale_mode == 2 {
                scales[offset(row, group, cols)] = policy.mxfp8_scale_codes[selector];
            }
            for lane in 0..block {
                let i = row * k + group * block + lane;
                let mut v = source(i, seed);
                if edge {
                    v = [0., -0., 1., -1., 0.5, -0.5, 0.001, -0.001][i % 8];
                }
                let q = match t {
                    0 => {
                        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
                        v
                    }
                    1 => {
                        bytes[i * 8..i * 8 + 8].copy_from_slice(&(v as f64).to_ne_bytes());
                        v
                    }
                    14 => {
                        let b = v.to_bits();
                        let q = ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16;
                        bytes[i * 2..i * 2 + 2].copy_from_slice(&q.to_ne_bytes());
                        f32::from_bits((q as u32) << 16)
                    }
                    2 => {
                        let q = to_half(v);
                        bytes[i * 2..i * 2 + 2].copy_from_slice(&q.to_ne_bytes());
                        half(q)
                    }
                    3 => {
                        let q = if edge {
                            [-7, 0, 7, 1, -1][i % 5]
                        } else {
                            ((hash(seed.wrapping_add(i as u64)) >> 32) % 15) as i8 - 7
                        };
                        v = q as f32;
                        bytes[i] = q as u8;
                        v
                    }
                    _ => {
                        let c = nearest(v.abs() / scale, &table) as u8;
                        let c = c | if v.is_sign_negative() {
                            if t == 33 { 8 } else { 128 }
                        } else {
                            0
                        };
                        if t == 33 {
                            bytes[i / 2] |= c << ((i % 2) * 4);
                        } else {
                            bytes[i] = c;
                        }
                        let q = table[(c & if t == 33 { 7 } else { 127 }) as usize] * scale;
                        if v.is_sign_negative() { -q } else { q }
                    }
                };
                decoded[i] = q;
                err2 += (q as f64 - v as f64).powi(2);
                norm += (v as f64).powi(2);
            }
        }
    }
    Ok(Operand {
        bytes,
        scales,
        decoded,
        quantization_rmse: (err2 / norm.max(1e-30)).sqrt(),
    })
}
pub fn reference(
    s: Shape,
    a: &Operand,
    b: &Operand,
    sampling: &Samples,
) -> Result<Vec<(usize, f64)>> {
    s.validate()?;
    if a.decoded.len() != s.m * s.k || b.decoded.len() != s.n * s.k {
        return Err("reference operand size mismatch".into());
    }
    let requested = match sampling {
        Samples::Exhaustive => s.m * s.n,
        Samples::Count(n) => *n,
    };
    if requested == 0 {
        return Err("zero reference samples".into());
    }
    let indices = if requested >= s.m * s.n {
        (0..s.m * s.n).collect::<Vec<_>>()
    } else {
        let mut ids = std::collections::BTreeSet::new();
        for row in [0, 31, 32, 63, 64, 127, 128, s.m - 1] {
            for col in [0, 31, 32, 63, 64, 127, 128, s.n - 1] {
                if row < s.m && col < s.n {
                    ids.insert(col * s.m + row);
                }
            }
        }
        let mut i = 0;
        while ids.len() < requested {
            ids.insert(hash(i) as usize % (s.m * s.n));
            i += 1;
        }
        ids.into_iter().take(requested).collect()
    };
    Ok(indices
        .into_iter()
        .map(|i| {
            let row = i % s.m;
            let col = i / s.m;
            let sum = (0..s.k)
                .map(|k| a.decoded[row * s.k + k] as f64 * b.decoded[col * s.k + k] as f64)
                .sum();
            (i, sum)
        })
        .collect())
}
