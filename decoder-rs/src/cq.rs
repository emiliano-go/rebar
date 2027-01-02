//! Cactus-compatible Codebook Quantization (CQ) with Walsh-Hadamard rotation.
//!
//! Format and math match `cactus/model/quantize.py`:
//! - Rows are partitioned into groups of `CQ_GROUP_SIZE = 128` (zero-padded).
//! - Each group is rotated by the normalized Walsh-Hadamard matrix `H`
//!   (`H = H^T = H^{-1}`).
//! - Group L2 norm is stored as IEEE-754 FP16; the unit vector is quantized
//!   against the Lloyd-Max Gaussian codebook (2-bit, 3-bit, or 4-bit).
//! - Because `H` is orthogonal and symmetric, `<q H, x> = <q, x H>`:
//!   `matvec` and `matmul` rotate the input activations ONCE per group and dot
//!   directly against the packed codebook indices without materializing FP32
//!   weights.

pub const CQ_GROUP_SIZE: usize = 128;
const INV_SQRT_128: f32 = 0.08838834764831845; // 1.0 / sqrt(128.0)

/// Exact Lloyd-Max Gaussian codebooks (unscaled, N(0, 1)), matching
/// `cactus/model/quantize.py::_lloyd_max_gaussian(bits, iters=200, samples=400000, seed=0)`.
const CB_2_UNIT: [f32; 4] = [-1.5066708, -0.4514406, 0.4529475, 1.5099326];
const CB_3_UNIT: [f32; 8] = [
    -2.1412479, -1.3337165, -0.7483983, -0.2377402, 0.2500446, 0.7555868, 1.3379826, 2.1476363,
];
const CB_4_UNIT: [f32; 16] = [
    -2.7099900, -2.0444556, -1.5947570, -1.2333362, -0.9222140, -0.6395374, -0.3726639,
    -0.1144507, 0.1438063, 0.4039890, 0.6726934, 0.9614053, 1.2755258, 1.6370588, 2.0844264,
    2.7410141,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CqBits {
    Two = 2,
    Three = 3,
    Four = 4,
}

impl CqBits {
    #[inline]
    pub const fn bits(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn packed_group_bytes(self) -> usize {
        match self {
            CqBits::Two => CQ_GROUP_SIZE / 4,         // 32 bytes
            CqBits::Three => (CQ_GROUP_SIZE * 3) / 8, // 48 bytes
            CqBits::Four => CQ_GROUP_SIZE / 2,        // 64 bytes
        }
    }

    #[inline]
    pub fn scaled_codebook_128(self) -> &'static [f32] {
        // Scaled by 1 / sqrt(128) for unit vectors in R^128.
        const CB2: [f32; 4] = [
            CB_2_UNIT[0] * INV_SQRT_128,
            CB_2_UNIT[1] * INV_SQRT_128,
            CB_2_UNIT[2] * INV_SQRT_128,
            CB_2_UNIT[3] * INV_SQRT_128,
        ];
        const CB3: [f32; 8] = [
            CB_3_UNIT[0] * INV_SQRT_128,
            CB_3_UNIT[1] * INV_SQRT_128,
            CB_3_UNIT[2] * INV_SQRT_128,
            CB_3_UNIT[3] * INV_SQRT_128,
            CB_3_UNIT[4] * INV_SQRT_128,
            CB_3_UNIT[5] * INV_SQRT_128,
            CB_3_UNIT[6] * INV_SQRT_128,
            CB_3_UNIT[7] * INV_SQRT_128,
        ];
        const CB4: [f32; 16] = [
            CB_4_UNIT[0] * INV_SQRT_128,
            CB_4_UNIT[1] * INV_SQRT_128,
            CB_4_UNIT[2] * INV_SQRT_128,
            CB_4_UNIT[3] * INV_SQRT_128,
            CB_4_UNIT[4] * INV_SQRT_128,
            CB_4_UNIT[5] * INV_SQRT_128,
            CB_4_UNIT[6] * INV_SQRT_128,
            CB_4_UNIT[7] * INV_SQRT_128,
            CB_4_UNIT[8] * INV_SQRT_128,
            CB_4_UNIT[9] * INV_SQRT_128,
            CB_4_UNIT[10] * INV_SQRT_128,
            CB_4_UNIT[11] * INV_SQRT_128,
            CB_4_UNIT[12] * INV_SQRT_128,
            CB_4_UNIT[13] * INV_SQRT_128,
            CB_4_UNIT[14] * INV_SQRT_128,
            CB_4_UNIT[15] * INV_SQRT_128,
        ];
        match self {
            CqBits::Two => &CB2,
            CqBits::Three => &CB3,
            CqBits::Four => &CB4,
        }
    }
}

/// In-place normalized Walsh-Hadamard transform for a 128-element slice.
#[inline]
pub fn fwht_128(v: &mut [f32; CQ_GROUP_SIZE]) {
    let mut len = 1usize;
    while len < CQ_GROUP_SIZE {
        let step = len << 1;
        let mut i = 0usize;
        while i < CQ_GROUP_SIZE {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
    for x in v.iter_mut() {
        *x *= INV_SQRT_128;
    }
}

/// IEEE-754 binary32 -> binary16 (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        let round = (m + 0x0000_1000 + ((m >> 13) & 1)) >> 13;
        return sign | (round as u16);
    }
    let round = mant + 0x0000_0fff + ((mant >> 13) & 1);
    if (round & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((round >> 13) as u16)
}

/// IEEE-754 binary16 -> binary32.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn nearest_index(val: f32, cb: &[f32]) -> u8 {
    let mut best = 0usize;
    let mut best_d = (val - cb[0]).abs();
    for (i, &c) in cb.iter().enumerate().skip(1) {
        let d = (val - c).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best as u8
}

/// Packed CQ weight matrix of logical shape `[rows, cols]`.
#[derive(Debug, Clone)]
pub struct CqMatrix {
    pub rows: usize,
    pub cols: usize,
    pub groups_per_row: usize,
    pub bits: CqBits,
    /// FP16 L2 norm per group, length `rows * groups_per_row`.
    pub norms: Vec<u16>,
    /// Packed codebook indices, `groups_per_row * bits.packed_group_bytes()` per row.
    pub packed: Vec<u8>,
}

impl CqMatrix {
    /// Quantize a row-major FP32 matrix `[rows, cols]` into CQ format.
    pub fn quantize(weights: &[f32], rows: usize, cols: usize, bits: CqBits) -> Self {
        assert_eq!(weights.len(), rows * cols, "weight length mismatch");
        let groups_per_row = cols.div_ceil(CQ_GROUP_SIZE);
        let group_bytes = bits.packed_group_bytes();
        let cb = bits.scaled_codebook_128();

        let mut norms = Vec::with_capacity(rows * groups_per_row);
        let mut packed = Vec::with_capacity(rows * groups_per_row * group_bytes);
        let mut buf = [0.0f32; CQ_GROUP_SIZE];
        let mut idx = [0u8; CQ_GROUP_SIZE];

        for r in 0..rows {
            let row = &weights[r * cols..(r + 1) * cols];
            for g in 0..groups_per_row {
                let start = g * CQ_GROUP_SIZE;
                let end = (start + CQ_GROUP_SIZE).min(cols);
                let n = end - start;
                buf[..n].copy_from_slice(&row[start..end]);
                for x in &mut buf[n..] {
                    *x = 0.0;
                }

                fwht_128(&mut buf);

                let mut sq = 0.0f32;
                for &v in &buf {
                    sq += v * v;
                }
                let norm = sq.sqrt();
                let inv_norm = if norm > 1e-12 { 1.0 / norm } else { 0.0 };
                norms.push(f32_to_f16(norm));

                for i in 0..CQ_GROUP_SIZE {
                    idx[i] = nearest_index(buf[i] * inv_norm, cb);
                }

                match bits {
                    CqBits::Two => {
                        for chunk in idx.chunks_exact(4) {
                            packed.push(
                                (chunk[0] & 0x03)
                                    | ((chunk[1] & 0x03) << 2)
                                    | ((chunk[2] & 0x03) << 4)
                                    | ((chunk[3] & 0x03) << 6),
                            );
                        }
                    }
                    CqBits::Three => {
                        // Pack 8 x 3-bit indices into 3 bytes (24 bits).
                        for chunk in idx.chunks_exact(8) {
                            let v: u32 = (chunk[0] as u32 & 0x7)
                                | ((chunk[1] as u32 & 0x7) << 3)
                                | ((chunk[2] as u32 & 0x7) << 6)
                                | ((chunk[3] as u32 & 0x7) << 9)
                                | ((chunk[4] as u32 & 0x7) << 12)
                                | ((chunk[5] as u32 & 0x7) << 15)
                                | ((chunk[6] as u32 & 0x7) << 18)
                                | ((chunk[7] as u32 & 0x7) << 21);
                            packed.push((v & 0xff) as u8);
                            packed.push(((v >> 8) & 0xff) as u8);
                            packed.push(((v >> 16) & 0xff) as u8);
                        }
                    }
                    CqBits::Four => {
                        for chunk in idx.chunks_exact(2) {
                            packed.push((chunk[0] & 0x0f) | ((chunk[1] & 0x0f) << 4));
                        }
                    }
                }
            }
        }

        Self {
            rows,
            cols,
            groups_per_row,
            bits,
            norms,
            packed,
        }
    }

    /// Total storage size in bytes (norms + packed indices).
    pub fn byte_size(&self) -> usize {
        self.norms.len() * 2 + self.packed.len()
    }

    /// Effective bits per logical weight.
    pub fn effective_bpw(&self) -> f32 {
        (self.byte_size() as f32 * 8.0) / (self.rows * self.cols) as f32
    }

    /// Dequantize a single row `r` directly into `out[..self.cols]` (fast embedding lookup).
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        assert!(r < self.rows, "row index out of bounds");
        assert_eq!(out.len(), self.cols, "output row length mismatch");
        let cb = self.bits.scaled_codebook_128();
        let group_bytes = self.bits.packed_group_bytes();
        let mut buf = [0.0f32; CQ_GROUP_SIZE];
        for g in 0..self.groups_per_row {
            let gi = r * self.groups_per_row + g;
            let norm = f16_to_f32(self.norms[gi]);
            let bytes = &self.packed[gi * group_bytes..(gi + 1) * group_bytes];
            unpack_group(bytes, self.bits, cb, norm, &mut buf);
            fwht_128(&mut buf);
            let start = g * CQ_GROUP_SIZE;
            let end = (start + CQ_GROUP_SIZE).min(self.cols);
            out[start..end].copy_from_slice(&buf[..end - start]);
        }
    }

    /// Materialize FP32 dequantized weights `[rows, cols]` (for testing/parity).
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequantize_row(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }

    /// Rotate an input activation vector `x` (`len == self.cols`) into Hadamard space.
    pub fn rotate_input(&self, x: &[f32], x_rot: &mut Vec<f32>) {
        assert_eq!(x.len(), self.cols, "input vector length mismatch");
        let padded_cols = self.groups_per_row * CQ_GROUP_SIZE;
        x_rot.resize(padded_cols, 0.0);
        let mut buf = [0.0f32; CQ_GROUP_SIZE];
        for g in 0..self.groups_per_row {
            let start = g * CQ_GROUP_SIZE;
            let end = (start + CQ_GROUP_SIZE).min(self.cols);
            let n = end - start;
            buf[..n].copy_from_slice(&x[start..end]);
            for v in &mut buf[n..] {
                *v = 0.0;
            }
            fwht_128(&mut buf);
            x_rot[start..start + CQ_GROUP_SIZE].copy_from_slice(&buf);
        }
    }

    /// Compute `out = W @ x` using activation-side Hadamard rotation: `<q H, x> = <q, x H>`.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(out.len(), self.rows, "output vector length mismatch");
        let mut x_rot = Vec::new();
        self.rotate_input(x, &mut x_rot);
        self.matvec_prerotated(&x_rot, out);
    }

    /// Compute `out = W @ x` when `x_rot` is already in group-128 Hadamard space.
    /// Useful when multiple projections (Q, K, V or gate/up) share the same input `x`.
    /// Automatically shards rows across the shared persistent thread pool for large matrices
    /// when not already executing inside a pool worker.
    pub fn matvec_prerotated(&self, x_rot: &[f32], out: &mut [f32]) {
        assert_eq!(out.len(), self.rows, "output vector length mismatch");
        assert_eq!(
            x_rot.len(),
            self.groups_per_row * CQ_GROUP_SIZE,
            "prerotated input length mismatch"
        );
        if self.rows >= 128
            && self.rows * self.groups_per_row >= 512
            && !crate::cq_encoder::ThreadPool::in_worker()
        {
            self.matvec_prerotated_parallel(x_rot, out, crate::cq_encoder::global_pool());
            return;
        }
        self.matvec_prerotated_range(x_rot, out, 0);
    }

    /// Parallel `matvec` over row chunks using the shared persistent pool.
    pub(crate) fn matvec_prerotated_parallel(
        &self,
        x_rot: &[f32],
        out: &mut [f32],
        pool: &crate::cq_encoder::ThreadPool,
    ) {
        assert_eq!(out.len(), self.rows, "output vector length mismatch");
        assert_eq!(
            x_rot.len(),
            self.groups_per_row * CQ_GROUP_SIZE,
            "prerotated input length mismatch"
        );
        let n_threads = pool.num_threads().max(1);
        // Keep chunks big enough that pool dispatch is amortized.
        let chunk = ((self.rows + n_threads - 1) / n_threads).max(32);
        let n_chunks = (self.rows + chunk - 1) / chunk;
        if n_chunks <= 1 {
            self.matvec_prerotated_range(x_rot, out, 0);
            return;
        }
        struct OutPtr(*mut f32);
        // SAFETY: each chunk writes a strictly disjoint row range.
        unsafe impl Send for OutPtr {}
        unsafe impl Sync for OutPtr {}
        impl OutPtr {
            #[inline]
            #[allow(dead_code)]
            fn get(&self) -> *mut f32 {
                self.0
            }
        }
        let ptr = OutPtr(out.as_mut_ptr());
        let ptr_ref = &ptr;
        pool.parallel_for(n_chunks, move |ci| {
            let start = ci * chunk;
            let count = chunk.min(self.rows - start);
            // SAFETY: chunks are disjoint and stay in bounds; pool waits for all tasks.
            let chunk_out = unsafe {
                std::slice::from_raw_parts_mut(ptr_ref.get().add(start), count)
            };
            self.matvec_prerotated_range(x_rot, chunk_out, start);
        });
    }

    pub(crate) fn matvec_prerotated_range(&self, x_rot: &[f32], out: &mut [f32], row_offset: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe {
                    self.matvec_prerotated_avx2_range(x_rot, out, row_offset);
                }
                return;
            }
        }
        self.matvec_prerotated_scalar_range(x_rot, out, row_offset);
    }

    #[cfg(test)]
    fn matvec_prerotated_scalar(&self, x_rot: &[f32], out: &mut [f32]) {
        self.matvec_prerotated_scalar_range(x_rot, out, 0);
    }

    fn matvec_prerotated_scalar_range(
        &self,
        x_rot: &[f32],
        out: &mut [f32],
        row_offset: usize,
    ) {
        let cb = self.bits.scaled_codebook_128();
        let group_bytes = self.bits.packed_group_bytes();

        for (rr, out_val) in out.iter_mut().enumerate() {
            let r = row_offset + rr;
            let mut acc = 0.0f32;
            let row_g0 = r * self.groups_per_row;
            for g in 0..self.groups_per_row {
                let gi = row_g0 + g;
                let norm = f16_to_f32(self.norms[gi]);
                let bytes = &self.packed[gi * group_bytes..(gi + 1) * group_bytes];
                let xg = &x_rot[g * CQ_GROUP_SIZE..(g + 1) * CQ_GROUP_SIZE];
                acc += norm * dot_packed_group(bytes, self.bits, cb, xg);
            }
            *out_val = acc;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn matvec_prerotated_avx2_range(
        &self,
        x_rot: &[f32],
        out: &mut [f32],
        row_offset: usize,
    ) {
        use std::arch::x86_64::*;

        let cb = self.bits.scaled_codebook_128();
        let group_bytes = self.bits.packed_group_bytes();
        let gpr = self.groups_per_row;

        match self.bits {
            CqBits::Two => {
                let cb_dup: [f32; 8] = [cb[0], cb[1], cb[2], cb[3], cb[0], cb[1], cb[2], cb[3]];
                let vcb = _mm256_loadu_ps(cb_dup.as_ptr());
                let shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
                let mask = _mm256_set1_epi32(0x3);
                for (rr, out_val) in out.iter_mut().enumerate() {
                    let r = row_offset + rr;
                    let mut acc = 0.0f32;
                    let row_g0 = r * gpr;
                    for g in 0..gpr {
                        let gi = row_g0 + g;
                        let norm = f16_to_f32(*self.norms.get_unchecked(gi));
                        let bptr = self.packed.as_ptr().add(gi * group_bytes);
                        let xptr = x_rot.as_ptr().add(g * CQ_GROUP_SIZE);
                        let mut sum0 = _mm256_setzero_ps();
                        let mut sum1 = _mm256_setzero_ps();
                        for ci in 0..8 {
                            let b0 = *bptr.add(ci * 4) as u32 | ((*bptr.add(ci * 4 + 1) as u32) << 8);
                            let idx0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(b0 as i32), shifts), mask);
                            let w0 = _mm256_permutevar8x32_ps(vcb, idx0);
                            let x0 = _mm256_loadu_ps(xptr.add(ci * 16));
                            sum0 = _mm256_fmadd_ps(w0, x0, sum0);

                            let b1 = *bptr.add(ci * 4 + 2) as u32 | ((*bptr.add(ci * 4 + 3) as u32) << 8);
                            let idx1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(b1 as i32), shifts), mask);
                            let w1 = _mm256_permutevar8x32_ps(vcb, idx1);
                            let x1 = _mm256_loadu_ps(xptr.add(ci * 16 + 8));
                            sum1 = _mm256_fmadd_ps(w1, x1, sum1);
                        }
                        acc += norm * hsum256_ps(_mm256_add_ps(sum0, sum1));
                    }
                    *out_val = acc;
                }
            }
            CqBits::Three => {
                let vcb = _mm256_loadu_ps(cb.as_ptr());
                let shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
                let n_out = out.len();
                for (rr, out_val) in out.iter_mut().enumerate() {
                    let r = row_offset + rr;
                    let mut acc = _mm256_setzero_ps();
                    let row_g0 = r * gpr;
                    if rr + 1 < n_out {
                        let next_ptr = self.packed.as_ptr().add((row_g0 + gpr) * group_bytes) as *const i8;
                        _mm_prefetch(next_ptr, _MM_HINT_T0);
                    }
                    for g in 0..gpr {
                        let gi = row_g0 + g;
                        let norm = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                            *self.norms.get_unchecked(gi) as i32,
                        ))));
                        let bptr = self.packed.as_ptr().add(gi * group_bytes);
                        let xptr = x_rot.as_ptr().add(g * CQ_GROUP_SIZE);
                        let mut sum0 = _mm256_setzero_ps();
                        let mut sum1 = _mm256_setzero_ps();
                        for ci in 0..7 {
                            let off0 = ci * 6;
                            let v0 = (bptr.add(off0) as *const u32).read_unaligned();
                            // `_mm256_permutevar8x32_ps` only reads the low 3 bits of each lane.
                            let idx0 = _mm256_srlv_epi32(_mm256_set1_epi32(v0 as i32), shifts);
                            let w0 = _mm256_permutevar8x32_ps(vcb, idx0);
                            let x0 = _mm256_loadu_ps(xptr.add(ci * 16));
                            sum0 = _mm256_fmadd_ps(w0, x0, sum0);

                            let v1 = (bptr.add(off0 + 3) as *const u32).read_unaligned();
                            let idx1 = _mm256_srlv_epi32(_mm256_set1_epi32(v1 as i32), shifts);
                            let w1 = _mm256_permutevar8x32_ps(vcb, idx1);
                            let x1 = _mm256_loadu_ps(xptr.add(ci * 16 + 8));
                            sum1 = _mm256_fmadd_ps(w1, x1, sum1);
                        }
                        // Last chunk (ci = 7, off0 = 42): v1 ends at byte 48, so load 3 bytes safely.
                        {
                            let v0 = (bptr.add(42) as *const u32).read_unaligned();
                            let idx0 = _mm256_srlv_epi32(_mm256_set1_epi32(v0 as i32), shifts);
                            let w0 = _mm256_permutevar8x32_ps(vcb, idx0);
                            let x0 = _mm256_loadu_ps(xptr.add(112));
                            sum0 = _mm256_fmadd_ps(w0, x0, sum0);

                            let v1 = (*bptr.add(45) as u32)
                                | ((*bptr.add(46) as u32) << 8)
                                | ((*bptr.add(47) as u32) << 16);
                            let idx1 = _mm256_srlv_epi32(_mm256_set1_epi32(v1 as i32), shifts);
                            let w1 = _mm256_permutevar8x32_ps(vcb, idx1);
                            let x1 = _mm256_loadu_ps(xptr.add(120));
                            sum1 = _mm256_fmadd_ps(w1, x1, sum1);
                        }
                        acc = _mm256_fmadd_ps(norm, _mm256_add_ps(sum0, sum1), acc);
                    }
                    *out_val = hsum256_ps(acc);
                }
            }
            CqBits::Four => {
                let vcb_lo = _mm256_loadu_ps(cb.as_ptr());
                let vcb_hi = _mm256_loadu_ps(cb.as_ptr().add(8));
                let shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
                let mask = _mm256_set1_epi32(0xf);
                for (rr, out_val) in out.iter_mut().enumerate() {
                    let r = row_offset + rr;
                    let mut acc = 0.0f32;
                    let row_g0 = r * gpr;
                    for g in 0..gpr {
                        let gi = row_g0 + g;
                        let norm = f16_to_f32(*self.norms.get_unchecked(gi));
                        let bptr = self.packed.as_ptr().add(gi * group_bytes);
                        let xptr = x_rot.as_ptr().add(g * CQ_GROUP_SIZE);
                        let mut sum0 = _mm256_setzero_ps();
                        let mut sum1 = _mm256_setzero_ps();
                        for ci in 0..8 {
                            let off0 = ci * 8;
                            let v0 = u32::from_le_bytes([
                                *bptr.add(off0),
                                *bptr.add(off0 + 1),
                                *bptr.add(off0 + 2),
                                *bptr.add(off0 + 3),
                            ]);
                            let idx0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(v0 as i32), shifts), mask);
                            let w0_lo = _mm256_permutevar8x32_ps(vcb_lo, idx0);
                            let w0_hi = _mm256_permutevar8x32_ps(vcb_hi, idx0);
                            let m0 = _mm256_castsi256_ps(_mm256_slli_epi32(idx0, 28));
                            let w0 = _mm256_blendv_ps(w0_lo, w0_hi, m0);
                            let x0 = _mm256_loadu_ps(xptr.add(ci * 16));
                            sum0 = _mm256_fmadd_ps(w0, x0, sum0);

                            let v1 = u32::from_le_bytes([
                                *bptr.add(off0 + 4),
                                *bptr.add(off0 + 5),
                                *bptr.add(off0 + 6),
                                *bptr.add(off0 + 7),
                            ]);
                            let idx1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(v1 as i32), shifts), mask);
                            let w1_lo = _mm256_permutevar8x32_ps(vcb_lo, idx1);
                            let w1_hi = _mm256_permutevar8x32_ps(vcb_hi, idx1);
                            let m1 = _mm256_castsi256_ps(_mm256_slli_epi32(idx1, 28));
                            let w1 = _mm256_blendv_ps(w1_lo, w1_hi, m1);
                            let x1 = _mm256_loadu_ps(xptr.add(ci * 16 + 8));
                            sum1 = _mm256_fmadd_ps(w1, x1, sum1);
                        }
                        acc += norm * hsum256_ps(_mm256_add_ps(sum0, sum1));
                    }
                    *out_val = acc;
                }
            }
        }
    }

    /// Batched K=4 matvec: reads each quantized weight row ONCE from RAM and computes
    /// 4 outputs simultaneously (for speculative verification & prefill).
    pub(crate) fn matvec_prerotated_batch4_range(
        &self,
        x_rots: [&[f32]; 4],
        outs: [&mut [f32]; 4],
        row_offset: usize,
    ) {
        let n_out = outs[0].len();
        #[cfg(target_arch = "x86_64")]
        {
            if self.bits == CqBits::Three
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
            {
                unsafe {
                    self.matvec_prerotated_batch4_avx2_q3(x_rots, outs, row_offset);
                }
                return;
            }
        }
        for b in 0..4 {
            self.matvec_prerotated_range(x_rots[b], outs[b], row_offset);
        }
        let _ = n_out;
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn matvec_prerotated_batch4_avx2_q3(
        &self,
        x_rots: [&[f32]; 4],
        outs: [&mut [f32]; 4],
        row_offset: usize,
    ) {
        use std::arch::x86_64::*;

        let cb = self.bits.scaled_codebook_128();
        let group_bytes = self.bits.packed_group_bytes();
        let gpr = self.groups_per_row;
        let vcb = _mm256_loadu_ps(cb.as_ptr());
        let shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        let n_out = outs[0].len();

        for rr in 0..n_out {
            let r = row_offset + rr;
            let row_g0 = r * gpr;
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            if rr + 1 < n_out {
                let next_ptr = self.packed.as_ptr().add((row_g0 + gpr) * group_bytes) as *const i8;
                _mm_prefetch(next_ptr, _MM_HINT_T0);
            }
            for g in 0..gpr {
                let gi = row_g0 + g;
                let norm = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    *self.norms.get_unchecked(gi) as i32,
                ))));
                let bptr = self.packed.as_ptr().add(gi * group_bytes);
                let xp0 = x_rots[0].as_ptr().add(g * CQ_GROUP_SIZE);
                let xp1 = x_rots[1].as_ptr().add(g * CQ_GROUP_SIZE);
                let xp2 = x_rots[2].as_ptr().add(g * CQ_GROUP_SIZE);
                let xp3 = x_rots[3].as_ptr().add(g * CQ_GROUP_SIZE);
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut s2 = _mm256_setzero_ps();
                let mut s3 = _mm256_setzero_ps();
                for ci in 0..16 {
                    let off = ci * 3;
                    let v = if ci < 15 {
                        (bptr.add(off) as *const u32).read_unaligned()
                    } else {
                        (*bptr.add(45) as u32)
                            | ((*bptr.add(46) as u32) << 8)
                            | ((*bptr.add(47) as u32) << 16)
                    };
                    let idx = _mm256_srlv_epi32(_mm256_set1_epi32(v as i32), shifts);
                    let w = _mm256_permutevar8x32_ps(vcb, idx);
                    let xoff = ci * 8;
                    s0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp0.add(xoff)), s0);
                    s1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp1.add(xoff)), s1);
                    s2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp2.add(xoff)), s2);
                    s3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp3.add(xoff)), s3);
                }
                acc0 = _mm256_fmadd_ps(norm, s0, acc0);
                acc1 = _mm256_fmadd_ps(norm, s1, acc1);
                acc2 = _mm256_fmadd_ps(norm, s2, acc2);
                acc3 = _mm256_fmadd_ps(norm, s3, acc3);
            }
            *outs[0].get_unchecked_mut(rr) = hsum256_ps(acc0);
            *outs[1].get_unchecked_mut(rr) = hsum256_ps(acc1);
            *outs[2].get_unchecked_mut(rr) = hsum256_ps(acc2);
            *outs[3].get_unchecked_mut(rr) = hsum256_ps(acc3);
        }
    }

    /// Parallel batched K=4 matvec across the global spin-wait thread pool.
    pub fn matvec_prerotated_batch4(&self, x_rots: [&[f32]; 4], outs: [&mut [f32]; 4]) {
        let rows = self.rows;
        if rows < 128 || crate::cq_encoder::ThreadPool::in_worker() {
            self.matvec_prerotated_batch4_range(x_rots, outs, 0);
            return;
        }
        let pool = crate::cq_encoder::global_pool();
        let n_threads = pool.num_threads().max(1);
        let chunk = ((rows + n_threads - 1) / n_threads).max(32);
        let n_chunks = (rows + chunk - 1) / chunk;
        if n_chunks <= 1 {
            self.matvec_prerotated_batch4_range(x_rots, outs, 0);
            return;
        }
        #[derive(Copy, Clone)]
        struct SendPtr(*mut f32);
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}
        impl SendPtr {
            #[inline]
            unsafe fn slice_mut(self, start: usize, count: usize) -> &'static mut [f32] {
                std::slice::from_raw_parts_mut(self.0.add(start), count)
            }
        }
        let p0 = SendPtr(outs[0].as_mut_ptr());
        let p1 = SendPtr(outs[1].as_mut_ptr());
        let p2 = SendPtr(outs[2].as_mut_ptr());
        let p3 = SendPtr(outs[3].as_mut_ptr());
        pool.parallel_for(n_chunks, move |ci| {
            let start = ci * chunk;
            let count = chunk.min(rows - start);
            unsafe {
                let s0 = p0.slice_mut(start, count);
                let s1 = p1.slice_mut(start, count);
                let s2 = p2.slice_mut(start, count);
                let s3 = p3.slice_mut(start, count);
                self.matvec_prerotated_batch4_range(x_rots, [s0, s1, s2, s3], start);
            }
        });
    }

    /// Batched `out[b] = W @ x_batch[b]` for `x_batch` of shape `[batch, cols]`.
    pub fn matmul(&self, x_batch: &[f32], batch: usize, out: &mut [f32]) {
        assert_eq!(x_batch.len(), batch * self.cols);
        assert_eq!(out.len(), batch * self.rows);
        let mut x_rot = Vec::new();
        for b in 0..batch {
            let x = &x_batch[b * self.cols..(b + 1) * self.cols];
            let y = &mut out[b * self.rows..(b + 1) * self.rows];
            self.rotate_input(x, &mut x_rot);
            self.matvec_prerotated(&x_rot, y);
        }
    }
}

#[inline]
fn unpack_group(bytes: &[u8], bits: CqBits, cb: &[f32], norm: f32, out: &mut [f32; CQ_GROUP_SIZE]) {
    match bits {
        CqBits::Two => {
            for (ci, &b) in bytes.iter().enumerate() {
                let base = ci * 4;
                out[base] = cb[(b & 0x03) as usize] * norm;
                out[base + 1] = cb[((b >> 2) & 0x03) as usize] * norm;
                out[base + 2] = cb[((b >> 4) & 0x03) as usize] * norm;
                out[base + 3] = cb[((b >> 6) & 0x03) as usize] * norm;
            }
        }
        CqBits::Three => {
            for (ci, chunk) in bytes.chunks_exact(3).enumerate() {
                let v = (chunk[0] as u32) | ((chunk[1] as u32) << 8) | ((chunk[2] as u32) << 16);
                let base = ci * 8;
                out[base] = cb[(v & 0x7) as usize] * norm;
                out[base + 1] = cb[((v >> 3) & 0x7) as usize] * norm;
                out[base + 2] = cb[((v >> 6) & 0x7) as usize] * norm;
                out[base + 3] = cb[((v >> 9) & 0x7) as usize] * norm;
                out[base + 4] = cb[((v >> 12) & 0x7) as usize] * norm;
                out[base + 5] = cb[((v >> 15) & 0x7) as usize] * norm;
                out[base + 6] = cb[((v >> 18) & 0x7) as usize] * norm;
                out[base + 7] = cb[((v >> 21) & 0x7) as usize] * norm;
            }
        }
        CqBits::Four => {
            for (ci, &b) in bytes.iter().enumerate() {
                let base = ci * 2;
                out[base] = cb[(b & 0x0f) as usize] * norm;
                out[base + 1] = cb[((b >> 4) & 0x0f) as usize] * norm;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let vlow = _mm256_castps256_ps128(v);
    let vhigh = _mm256_extractf128_ps(v, 1);
    let sum128 = _mm_add_ps(vlow, vhigh);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

#[inline]
fn dot_packed_group(bytes: &[u8], bits: CqBits, cb: &[f32], xg: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    match bits {
        CqBits::Two => {
            for (ci, &b) in bytes.iter().enumerate() {
                let base = ci * 4;
                s0 += cb[(b & 0x03) as usize] * xg[base];
                s1 += cb[((b >> 2) & 0x03) as usize] * xg[base + 1];
                s2 += cb[((b >> 4) & 0x03) as usize] * xg[base + 2];
                s3 += cb[((b >> 6) & 0x03) as usize] * xg[base + 3];
            }
        }
        CqBits::Three => {
            for (ci, chunk) in bytes.chunks_exact(3).enumerate() {
                let v = (chunk[0] as u32) | ((chunk[1] as u32) << 8) | ((chunk[2] as u32) << 16);
                let base = ci * 8;
                s0 += cb[(v & 0x7) as usize] * xg[base]
                    + cb[((v >> 12) & 0x7) as usize] * xg[base + 4];
                s1 += cb[((v >> 3) & 0x7) as usize] * xg[base + 1]
                    + cb[((v >> 15) & 0x7) as usize] * xg[base + 5];
                s2 += cb[((v >> 6) & 0x7) as usize] * xg[base + 2]
                    + cb[((v >> 18) & 0x7) as usize] * xg[base + 6];
                s3 += cb[((v >> 9) & 0x7) as usize] * xg[base + 3]
                    + cb[((v >> 21) & 0x7) as usize] * xg[base + 7];
            }
        }
        CqBits::Four => {
            for (ci, &b) in bytes.iter().enumerate() {
                let base = ci * 2;
                s0 += cb[(b & 0x0f) as usize] * xg[base];
                s1 += cb[((b >> 4) & 0x0f) as usize] * xg[base + 1];
            }
        }
    }
    (s0 + s1) + (s2 + s3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_gaussian(n: usize, seed: u64) -> Vec<f32> {
        // Deterministic Box-Muller via splitmix64.
        let mut s = seed;
        let mut next_u = || -> f32 {
            s = s.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            ((z >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)
        };
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let u1 = next_u().max(1e-7);
            let u2 = next_u();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f32::consts::PI * u2;
            out.push(r * theta.cos());
            if out.len() < n {
                out.push(r * theta.sin());
            }
        }
        out
    }

    #[test]
    fn fwht_is_involution() {
        let orig_vec = pseudo_gaussian(CQ_GROUP_SIZE, 42);
        let mut v = [0.0f32; CQ_GROUP_SIZE];
        v.copy_from_slice(&orig_vec);
        fwht_128(&mut v);
        fwht_128(&mut v);
        for (a, b) in orig_vec.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5, "fwht involution mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn f16_roundtrip_normal_values() {
        for &x in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 3.140625, 128.0, 0.0009765625] {
            let y = f16_to_f32(f32_to_f16(x));
            assert!((x - y).abs() <= 1e-3, "f16 roundtrip failed for {x}: got {y}");
        }
    }

    #[test]
    fn cq_matvec_matches_dequantize_all_bitwidths() {
        // Test non-multiple-of-128 columns too (300 cols -> 3 groups).
        let rows = 64;
        let cols = 300;
        let w = pseudo_gaussian(rows * cols, 7);
        let x = pseudo_gaussian(cols, 99);

        for bits in [CqBits::Two, CqBits::Three, CqBits::Four] {
            let cq = CqMatrix::quantize(&w, rows, cols, bits);
            let deq = cq.dequantize();

            let mut ref_y = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += deq[r * cols + c] * x[c];
                }
                ref_y[r] = acc;
            }

            let mut fast_y = vec![0.0f32; rows];
            cq.matvec(&x, &mut fast_y);

            for r in 0..rows {
                let diff = (ref_y[r] - fast_y[r]).abs();
                assert!(
                    diff < 1e-3,
                    "bits={bits:?} row={r}: ref={} fast={} diff={diff}",
                    ref_y[r],
                    fast_y[r]
                );
            }
        }
    }

    #[test]
    fn cq_reconstruction_error_and_compression_match_spec() {
        let rows = 256;
        let cols = 512;
        let w = pseudo_gaussian(rows * cols, 1234);
        let w_norm: f32 = w.iter().map(|v| v * v).sum::<f32>().sqrt();

        let cases = [
            (CqBits::Two, 2.125f32, 0.37f32),
            (CqBits::Three, 3.125f32, 0.20f32),
            (CqBits::Four, 4.125f32, 0.12f32),
        ];
        for (bits, want_bpw, max_rel_err) in cases {
            let cq = CqMatrix::quantize(&w, rows, cols, bits);
            assert!(
                (cq.effective_bpw() - want_bpw).abs() < 1e-4,
                "bits={bits:?} bpw={}",
                cq.effective_bpw()
            );
            let deq = cq.dequantize();
            let err: f32 = w
                .iter()
                .zip(deq.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt()
                / w_norm;
            assert!(
                err < max_rel_err,
                "bits={bits:?} rel_err={err:.4} exceeded {max_rel_err}"
            );
        }
    }

    #[test]
    fn cq_simd_matches_scalar_all_bitwidths() {
        let rows = 64;
        let cols = 384;
        let w = pseudo_gaussian(rows * cols, 42);
        let x = pseudo_gaussian(cols, 1337);

        for bits in [CqBits::Two, CqBits::Three, CqBits::Four] {
            let cq = CqMatrix::quantize(&w, rows, cols, bits);
            let mut x_rot = Vec::new();
            cq.rotate_input(&x, &mut x_rot);

            let mut scalar_y = vec![0.0f32; rows];
            let mut simd_y = vec![0.0f32; rows];
            cq.matvec_prerotated_scalar(&x_rot, &mut scalar_y);
            cq.matvec_prerotated(&x_rot, &mut simd_y);

            for r in 0..rows {
                let diff = (scalar_y[r] - simd_y[r]).abs();
                let tol = 1e-5 * (1.0 + scalar_y[r].abs());
                assert!(
                    diff < tol,
                    "SIMD vs scalar mismatch bits={bits:?} row={r}: scalar={} simd={} diff={diff} tol={tol}",
                    scalar_y[r],
                    simd_y[r]
                );
            }
        }
    }

    #[test]
    fn cq_batch4_matches_single_and_bench() {
        let rows = 3584;
        let cols = 1024;
        let w = pseudo_gaussian(rows * cols, 77);
        let cq = CqMatrix::quantize(&w, rows, cols, CqBits::Three);
        let mut xr0 = Vec::new();
        let mut xr1 = Vec::new();
        let mut xr2 = Vec::new();
        let mut xr3 = Vec::new();
        cq.rotate_input(&pseudo_gaussian(cols, 1), &mut xr0);
        cq.rotate_input(&pseudo_gaussian(cols, 2), &mut xr1);
        cq.rotate_input(&pseudo_gaussian(cols, 3), &mut xr2);
        cq.rotate_input(&pseudo_gaussian(cols, 4), &mut xr3);

        let mut s0 = vec![0.0f32; rows];
        let mut s1 = vec![0.0f32; rows];
        let mut s2 = vec![0.0f32; rows];
        let mut s3 = vec![0.0f32; rows];
        cq.matvec_prerotated(&xr0, &mut s0);
        cq.matvec_prerotated(&xr1, &mut s1);
        cq.matvec_prerotated(&xr2, &mut s2);
        cq.matvec_prerotated(&xr3, &mut s3);

        let mut b0 = vec![0.0f32; rows];
        let mut b1 = vec![0.0f32; rows];
        let mut b2 = vec![0.0f32; rows];
        let mut b3 = vec![0.0f32; rows];
        cq.matvec_prerotated_batch4([&xr0, &xr1, &xr2, &xr3], [&mut b0, &mut b1, &mut b2, &mut b3]);

        for r in 0..rows {
            assert!((s0[r] - b0[r]).abs() < 1e-3);
            assert!((s1[r] - b1[r]).abs() < 1e-3);
            assert!((s2[r] - b2[r]).abs() < 1e-3);
            assert!((s3[r] - b3[r]).abs() < 1e-3);
        }

        let iters = 20usize;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            cq.matvec_prerotated(&xr0, &mut s0);
        }
        let us_single = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t4 = std::time::Instant::now();
        for _ in 0..iters {
            cq.matvec_prerotated_batch4([&xr0, &xr1, &xr2, &xr3], [&mut b0, &mut b1, &mut b2, &mut b3]);
        }
        let us_batch4 = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let us_per_tok_b4 = us_batch4 / 4.0;
        println!(
            "[cq_batch4 3584x1024 Q3] single={us_single:.1}us | batch4={us_batch4:.1}us ({us_per_tok_b4:.1}us/tok, {:.2}x speedup)",
            us_single / us_per_tok_b4
        );
    }
}
