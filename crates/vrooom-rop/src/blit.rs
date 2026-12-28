// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Portable `fearless_simd` row-level image blit helpers (RGBA8 <-> BGRA8 swizzle and
//! 2×2 UNORM8 box downsampling).
//!
//! External row pointers are always loaded/stored through byte slices (`S::u8s::from_slice` /
//! `store_slice` + `.bitcast()`) so arbitrary unaligned pitch offsets are UB-free.

use fearless_simd::prelude::*;

#[inline(always)]
fn swap_rb_row_u32_simd<S: Simd>(simd: S, src: *const u8, dst: *mut u8, count_px: usize) {
    let total_bytes = count_px * 4;
    let src_bytes = unsafe { core::slice::from_raw_parts(src, total_bytes) };
    let dst_bytes = unsafe { core::slice::from_raw_parts_mut(dst, total_bytes) };

    let lanes = S::u32s::LEN;
    let chunk_bytes = lanes * 4;
    let mask_ga = S::u32s::splat(simd, 0xFF00_FF00);
    let mask_r = S::u32s::splat(simd, 0x0000_00FF);
    let mask_b = S::u32s::splat(simd, 0x00FF_0000);

    let mut off = 0usize;
    while off + chunk_bytes <= total_bytes {
        let px = S::u8s::from_slice(simd, &src_bytes[off..off + chunk_bytes]).bitcast::<S::u32s>();
        let swz = (px & mask_ga) | ((px & mask_b) >> 16) | ((px & mask_r) << 16);
        swz.bitcast::<S::u8s>()
            .store_slice(&mut dst_bytes[off..off + chunk_bytes]);
        off += chunk_bytes;
    }

    while off + 4 <= total_bytes {
        let px = u32::from_ne_bytes([
            src_bytes[off],
            src_bytes[off + 1],
            src_bytes[off + 2],
            src_bytes[off + 3],
        ]);
        let swz = (px & 0xFF00_FF00) | ((px & 0x00FF_0000) >> 16) | ((px & 0x0000_00FF) << 16);
        dst_bytes[off..off + 4].copy_from_slice(&swz.to_ne_bytes());
        off += 4;
    }
}

crate::define_simd_dispatch! {
    /// Fast RGBA8 <-> BGRA8 row swizzle using portable `fearless_simd` (AVX-512 / AVX2 / SSE /
    /// NEON) with unaligned-safe byte loads/stores.
    ///
    /// # Safety
    /// `src` must be valid for reads of `count_px * 4` bytes, `dst` must be valid for writes
    /// of `count_px * 4` bytes, and the regions must not overlap.
    pub unsafe fn swap_rb_row_u32(
        src: *const u8,
        dst: *mut u8,
        count_px: usize,
    ) => swap_rb_row_u32_simd
}

#[inline(always)]
fn downsample_2x2_row_unorm8_simd<S: Simd, const SWAP_RB: bool>(
    simd: S,
    r0: *const u8,
    r1: *const u8,
    dst: *mut u8,
    count: usize,
) {
    let src_bytes = count * 8;
    let dst_bytes_len = count * 4;
    let r0_b = unsafe { core::slice::from_raw_parts(r0, src_bytes) };
    let r1_b = unsafe { core::slice::from_raw_parts(r1, src_bytes) };
    let dst_b = unsafe { core::slice::from_raw_parts_mut(dst, dst_bytes_len) };

    let lanes = S::u32s::LEN;
    let dst_chunk = lanes * 4;
    let src_half = dst_chunk;
    let src_chunk = dst_chunk * 2;

    let mask_rb = S::u32s::splat(simd, 0x00FF_00FF);
    let round2 = S::u32s::splat(simd, 0x0002_0002);
    let mask_ga = S::u32s::splat(simd, 0xFF00_FF00);
    let mask_r = S::u32s::splat(simd, 0x0000_00FF);
    let mask_b = S::u32s::splat(simd, 0x00FF_0000);

    let mut x = 0usize;
    while x + lanes <= count {
        let s_off = x * 8;
        let d_off = x * 4;
        let a0 = S::u8s::from_slice(simd, &r0_b[s_off..s_off + src_half]).bitcast::<S::u32s>();
        let a1 = S::u8s::from_slice(simd, &r0_b[s_off + src_half..s_off + src_chunk])
            .bitcast::<S::u32s>();
        let b0 = S::u8s::from_slice(simd, &r1_b[s_off..s_off + src_half]).bitcast::<S::u32s>();
        let b1 = S::u8s::from_slice(simd, &r1_b[s_off + src_half..s_off + src_chunk])
            .bitcast::<S::u32s>();

        let p00 = a0.unzip_low(a1);
        let p10 = a0.unzip_high(a1);
        let p01 = b0.unzip_low(b1);
        let p11 = b0.unzip_high(b1);

        let rb =
            ((p00 & mask_rb) + (p10 & mask_rb) + (p01 & mask_rb) + (p11 & mask_rb) + round2) >> 2;
        let ga = (((p00 >> 8) & mask_rb)
            + ((p10 >> 8) & mask_rb)
            + ((p01 >> 8) & mask_rb)
            + ((p11 >> 8) & mask_rb)
            + round2)
            >> 2;
        let mut out = (rb & mask_rb) | ((ga & mask_rb) << 8);
        if SWAP_RB {
            out = (out & mask_ga) | ((out & mask_b) >> 16) | ((out & mask_r) << 16);
        }
        out.bitcast::<S::u8s>()
            .store_slice(&mut dst_b[d_off..d_off + dst_chunk]);
        x += lanes;
    }

    while x < count {
        let s_off = x * 8;
        let d_off = x * 4;
        let p00 = u32::from_ne_bytes(r0_b[s_off..s_off + 4].try_into().unwrap());
        let p10 = u32::from_ne_bytes(r0_b[s_off + 4..s_off + 8].try_into().unwrap());
        let p01 = u32::from_ne_bytes(r1_b[s_off..s_off + 4].try_into().unwrap());
        let p11 = u32::from_ne_bytes(r1_b[s_off + 4..s_off + 8].try_into().unwrap());
        let rb = ((p00 & 0x00FF_00FF)
            + (p10 & 0x00FF_00FF)
            + (p01 & 0x00FF_00FF)
            + (p11 & 0x00FF_00FF)
            + 0x0002_0002)
            >> 2;
        let ga = (((p00 >> 8) & 0x00FF_00FF)
            + ((p10 >> 8) & 0x00FF_00FF)
            + ((p01 >> 8) & 0x00FF_00FF)
            + ((p11 >> 8) & 0x00FF_00FF)
            + 0x0002_0002)
            >> 2;
        let mut px = (rb & 0x00FF_00FF) | ((ga & 0x00FF_00FF) << 8);
        if SWAP_RB {
            px = (px & 0xFF00_FF00) | ((px & 0x00FF_0000) >> 16) | ((px & 0x0000_00FF) << 16);
        }
        dst_b[d_off..d_off + 4].copy_from_slice(&px.to_ne_bytes());
        x += 1;
    }
}

crate::define_simd_dispatch! {
    unsafe fn downsample_2x2_row_unorm8_dispatch<const SWAP_RB: bool>(
        r0: *const u8,
        r1: *const u8,
        dst: *mut u8,
        count: usize,
    ) => downsample_2x2_row_unorm8_simd
}

/// Exact 2×2 box linear downsample for RGBA8/BGRA8 UNORM rows using portable `fearless_simd`
/// with unaligned-safe byte loads/stores and optional R/B channel swizzle.
///
/// # Safety
/// `r0` and `r1` must each be valid for reads of `count * 8` bytes, `dst` must be valid for
/// writes of `count * 4` bytes, and `dst` must not overlap `r0` or `r1`.
#[inline]
pub unsafe fn downsample_2x2_row_unorm8(
    r0: *const u8,
    r1: *const u8,
    dst: *mut u8,
    count: usize,
    swap_rb: bool,
) {
    if swap_rb {
        downsample_2x2_row_unorm8_dispatch::<true>(r0, r1, dst, count);
    } else {
        downsample_2x2_row_unorm8_dispatch::<false>(r0, r1, dst, count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swap_rb_row_u32_exact_and_unaligned() {
        for &count in &[0usize, 1, 3, 4, 7, 8, 15, 16, 17, 33] {
            // Deliberately misalign by +1 byte so any aligned-slice assumption would panic/UB.
            let mut src_buf = vec![0u8; count * 4 + 3];
            let mut dst_buf = vec![0xAAu8; count * 4 + 3];
            for i in 0..count {
                let b = 1 + i * 4;
                src_buf[b] = (i * 17 + 3) as u8;
                src_buf[b + 1] = (i * 29 + 11) as u8;
                src_buf[b + 2] = (i * 43 + 23) as u8;
                src_buf[b + 3] = (i * 61 + 7) as u8;
            }
            unsafe {
                swap_rb_row_u32(src_buf.as_ptr().add(1), dst_buf.as_mut_ptr().add(1), count);
            }
            assert_eq!(dst_buf[0], 0xAA);
            assert_eq!(dst_buf[1 + count * 4], 0xAA);
            for i in 0..count {
                let b = 1 + i * 4;
                assert_eq!(dst_buf[b], src_buf[b + 2]);
                assert_eq!(dst_buf[b + 1], src_buf[b + 1]);
                assert_eq!(dst_buf[b + 2], src_buf[b]);
                assert_eq!(dst_buf[b + 3], src_buf[b + 3]);
            }
        }
    }

    #[test]
    fn downsample_2x2_row_unorm8_exact_and_unaligned() {
        for swap_rb in [false, true] {
            for &count in &[0usize, 1, 3, 4, 7, 8, 15, 16, 19, 33] {
                let mut r0_buf = vec![0u8; count * 8 + 5];
                let mut r1_buf = vec![0u8; count * 8 + 5];
                let mut dst_buf = vec![0x55u8; count * 4 + 5];
                for i in 0..(count * 8) {
                    r0_buf[1 + i] = ((i * 37 + 13) & 0xFF) as u8;
                    r1_buf[3 + i] = ((i * 53 + 29) & 0xFF) as u8;
                }
                unsafe {
                    downsample_2x2_row_unorm8(
                        r0_buf.as_ptr().add(1),
                        r1_buf.as_ptr().add(3),
                        dst_buf.as_mut_ptr().add(2),
                        count,
                        swap_rb,
                    );
                }
                assert_eq!(dst_buf[1], 0x55);
                assert_eq!(dst_buf[2 + count * 4], 0x55);
                for x in 0..count {
                    let mut exp = [0u8; 4];
                    for c in 0..4 {
                        let s = r0_buf[1 + x * 8 + c] as u32
                            + r0_buf[1 + x * 8 + 4 + c] as u32
                            + r1_buf[3 + x * 8 + c] as u32
                            + r1_buf[3 + x * 8 + 4 + c] as u32;
                        exp[c] = ((s + 2) >> 2) as u8;
                    }
                    if swap_rb {
                        exp.swap(0, 2);
                    }
                    assert_eq!(
                        &dst_buf[2 + x * 4..2 + x * 4 + 4],
                        &exp,
                        "mismatch swap_rb={swap_rb} count={count} x={x}"
                    );
                }
            }
        }
    }
}
