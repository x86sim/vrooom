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

#[inline(always)]
fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    i.saturating_sub((x < (i as f32)) as i32)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blit_scaled_linear_row_unorm8_simd<S: Simd, const SWAP_RB: bool>(
    simd: S,
    s_row0: *const u8,
    s_row1: *const u8,
    sw: usize,
    dst: *mut u8,
    d_min_x: i32,
    count: usize,
    dx0: f32,
    sx0: f32,
    inv_dx: f32,
    fy: u32,
) {
    if count == 0 || sw == 0 {
        return;
    }
    let src_bytes = sw * 4;
    let dst_bytes_len = count * 4;
    let r0_b = unsafe { core::slice::from_raw_parts(s_row0, src_bytes) };
    let r1_b = unsafe { core::slice::from_raw_parts(s_row1, src_bytes) };
    let dst_b = unsafe { core::slice::from_raw_parts_mut(dst, dst_bytes_len) };

    let max_sx = (sw - 1) as i32;
    let fy = fy.min(256);
    let ify = 256 - fy;
    let lanes = S::u32s::LEN;
    let dst_chunk = lanes * 4;

    let fy_v = S::u32s::splat(simd, fy);
    let ify_v = S::u32s::splat(simd, ify);
    let c256_v = S::u32s::splat(simd, 256);
    let mask_ff = S::u32s::splat(simd, 0xFF);
    let round_half = S::u32s::splat(simd, 0x8000);
    let ramp = S::f32s::from_slice(
        simd,
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        ][..lanes],
    );
    let sx0_v = S::f32s::splat(simd, sx0);
    let dx0_v = S::f32s::splat(simd, dx0);
    let inv_dx_v = S::f32s::splat(simd, inv_dx);
    let half_f = S::f32s::splat(simd, 0.5);
    let zero_f = S::f32s::splat(simd, 0.0);
    let neg_one_f = S::f32s::splat(simd, -1.0);
    let one_f = S::f32s::splat(simd, 1.0);
    let max_sx_f = S::f32s::splat(simd, (max_sx as f32).min(2_147_483_520.0));
    let c256_f = S::f32s::splat(simd, 256.0);
    let zero_i = S::i32s::splat(simd, 0);
    let one_i = S::i32s::splat(simd, 1);
    let max_sx_v = S::i32s::splat(simd, max_sx);

    let mut x = 0usize;
    let mut p00_a = [0u32; 16];
    let mut p10_a = [0u32; 16];
    let mut p01_a = [0u32; 16];
    let mut p11_a = [0u32; 16];
    let mut ix0_a = [0i32; 16];
    let mut ix1_a = [0i32; 16];

    while x + lanes <= count {
        let dx_v = S::f32s::splat(simd, (d_min_x + x as i32) as f32) + ramp;
        let u_v = sx0_v + ((dx_v + half_f) - dx0_v) * inv_dx_v - half_f;
        let fl_v = u_v.floor();
        let diff = u_v - fl_v;
        // Canonicalize NaN -> 0.0 and clamp with `max_precise`/`min_precise` (AGENTS.md Rule 1)
        // and clamp `fl_v` into `[-1, min(max_sx, 2^31-128)]` BEFORE `f32 -> i32` truncation
        // so x86 `cvttps2dq` never yields `i32::MIN` and AArch64 `fcvtzs + 1` never wraps.
        let fx_f = diff
            .simd_eq(diff)
            .select(diff, zero_f)
            .max_precise(zero_f)
            .min_precise(one_f);
        let fx_v = S::i32s::truncate_from(fx_f * c256_f + half_f).bitcast::<S::u32s>();
        let fl_safe = fl_v
            .simd_eq(fl_v)
            .select(fl_v, zero_f)
            .max_precise(neg_one_f)
            .min_precise(max_sx_f);
        let x0_i = S::i32s::truncate_from(fl_safe);
        let x0_c = x0_i.max(zero_i).min(max_sx_v);
        let x1_c = (x0_i + one_i).max(zero_i).min(max_sx_v);
        let adj = (x0_c + one_i).simd_eq(x1_c).all_true();
        x0_c.store_slice(&mut ix0_a[..lanes]);
        if adj {
            for k in 0..lanes {
                let b_off = (ix0_a[k] as usize) * 4;
                let pair0 = unsafe { core::ptr::read_unaligned(s_row0.add(b_off) as *const u64) };
                let pair1 = unsafe { core::ptr::read_unaligned(s_row1.add(b_off) as *const u64) };
                p00_a[k] = pair0 as u32;
                p10_a[k] = (pair0 >> 32) as u32;
                p01_a[k] = pair1 as u32;
                p11_a[k] = (pair1 >> 32) as u32;
            }
        } else {
            x1_c.store_slice(&mut ix1_a[..lanes]);
            for k in 0..lanes {
                let o0 = (ix0_a[k] as usize) * 4;
                let o1 = (ix1_a[k] as usize) * 4;
                p00_a[k] = u32::from_ne_bytes(r0_b[o0..o0 + 4].try_into().unwrap());
                p10_a[k] = u32::from_ne_bytes(r0_b[o1..o1 + 4].try_into().unwrap());
                p01_a[k] = u32::from_ne_bytes(r1_b[o0..o0 + 4].try_into().unwrap());
                p11_a[k] = u32::from_ne_bytes(r1_b[o1..o1 + 4].try_into().unwrap());
            }
        }
        let ifx_v = c256_v - fx_v;
        let w00 = ifx_v * ify_v;
        let w10 = fx_v * ify_v;
        let w01 = ifx_v * fy_v;
        let w11 = fx_v * fy_v;

        let p00 = S::u32s::from_slice(simd, &p00_a[..lanes]);
        let p10 = S::u32s::from_slice(simd, &p10_a[..lanes]);
        let p01 = S::u32s::from_slice(simd, &p01_a[..lanes]);
        let p11 = S::u32s::from_slice(simd, &p11_a[..lanes]);

        // Max per-channel sum = 255 * 65536 + 32768 = 16_744_448 << u32::MAX (exact, no overflow).
        let r = ((p00 & mask_ff) * w00
            + (p10 & mask_ff) * w10
            + (p01 & mask_ff) * w01
            + (p11 & mask_ff) * w11
            + round_half)
            >> 16;
        let g = (((p00 >> 8) & mask_ff) * w00
            + ((p10 >> 8) & mask_ff) * w10
            + ((p01 >> 8) & mask_ff) * w01
            + ((p11 >> 8) & mask_ff) * w11
            + round_half)
            >> 16;
        let b = (((p00 >> 16) & mask_ff) * w00
            + ((p10 >> 16) & mask_ff) * w10
            + ((p01 >> 16) & mask_ff) * w01
            + ((p11 >> 16) & mask_ff) * w11
            + round_half)
            >> 16;
        let a = ((p00 >> 24) * w00
            + (p10 >> 24) * w10
            + (p01 >> 24) * w01
            + (p11 >> 24) * w11
            + round_half)
            >> 16;

        let out = if SWAP_RB {
            b | (g << 8) | (r << 16) | (a << 24)
        } else {
            r | (g << 8) | (b << 16) | (a << 24)
        };
        let d_off = x * 4;
        out.bitcast::<S::u8s>()
            .store_slice(&mut dst_b[d_off..d_off + dst_chunk]);
        x += lanes;
    }

    while x < count {
        let dx = d_min_x + x as i32;
        let u = sx0 + ((dx as f32 + 0.5) - dx0) * inv_dx - 0.5;
        let x0_i = fast_floor_i32(u);
        let fx = ((u - x0_i as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
        let ifx = 256 - fx;
        let ix0 = (x0_i.clamp(0, max_sx) as usize) * 4;
        let ix1 = (x0_i.saturating_add(1).clamp(0, max_sx) as usize) * 4;
        let p00 = u32::from_ne_bytes(r0_b[ix0..ix0 + 4].try_into().unwrap());
        let p10 = u32::from_ne_bytes(r0_b[ix1..ix1 + 4].try_into().unwrap());
        let p01 = u32::from_ne_bytes(r1_b[ix0..ix0 + 4].try_into().unwrap());
        let p11 = u32::from_ne_bytes(r1_b[ix1..ix1 + 4].try_into().unwrap());
        let w00 = ifx * ify;
        let w10 = fx * ify;
        let w01 = ifx * fy;
        let w11 = fx * fy;
        let r = ((p00 & 0xFF) * w00
            + (p10 & 0xFF) * w10
            + (p01 & 0xFF) * w01
            + (p11 & 0xFF) * w11
            + 0x8000)
            >> 16;
        let g = (((p00 >> 8) & 0xFF) * w00
            + ((p10 >> 8) & 0xFF) * w10
            + ((p01 >> 8) & 0xFF) * w01
            + ((p11 >> 8) & 0xFF) * w11
            + 0x8000)
            >> 16;
        let b = (((p00 >> 16) & 0xFF) * w00
            + ((p10 >> 16) & 0xFF) * w10
            + ((p01 >> 16) & 0xFF) * w01
            + ((p11 >> 16) & 0xFF) * w11
            + 0x8000)
            >> 16;
        let a = ((p00 >> 24) * w00
            + (p10 >> 24) * w10
            + (p01 >> 24) * w01
            + (p11 >> 24) * w11
            + 0x8000)
            >> 16;
        let px = if SWAP_RB {
            b | (g << 8) | (r << 16) | (a << 24)
        } else {
            r | (g << 8) | (b << 16) | (a << 24)
        };
        let d_off = x * 4;
        dst_b[d_off..d_off + 4].copy_from_slice(&px.to_ne_bytes());
        x += 1;
    }
}

crate::define_simd_dispatch! {
    unsafe fn blit_scaled_linear_row_unorm8_dispatch<const SWAP_RB: bool>(
        s_row0: *const u8,
        s_row1: *const u8,
        sw: usize,
        dst: *mut u8,
        d_min_x: i32,
        count: usize,
        dx0: f32,
        sx0: f32,
        inv_dx: f32,
        fy: u32,
    ) => blit_scaled_linear_row_unorm8_simd
}

/// Scaled bilinear UNORM8 row blit using portable `fearless_simd` with unaligned-safe byte
/// loads/stores and optional R/B channel swizzle.
///
/// # Safety
/// `s_row0` and `s_row1` must each be valid for reads of `sw * 4` bytes, `dst` must be valid
/// for writes of `count * 4` bytes, and `dst` must not overlap `s_row0` or `s_row1`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn blit_scaled_linear_row_unorm8(
    s_row0: *const u8,
    s_row1: *const u8,
    sw: usize,
    dst: *mut u8,
    d_min_x: i32,
    count: usize,
    dx0: f32,
    sx0: f32,
    inv_dx: f32,
    fy: u32,
    swap_rb: bool,
) {
    if swap_rb {
        blit_scaled_linear_row_unorm8_dispatch::<true>(
            s_row0, s_row1, sw, dst, d_min_x, count, dx0, sx0, inv_dx, fy,
        );
    } else {
        blit_scaled_linear_row_unorm8_dispatch::<false>(
            s_row0, s_row1, sw, dst, d_min_x, count, dx0, sx0, inv_dx, fy,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blit_scaled_nearest_row_unorm8_simd<S: Simd, const SWAP_RB: bool>(
    simd: S,
    s_row: *const u8,
    sw: usize,
    dst: *mut u8,
    d_min_x: i32,
    count: usize,
    dx0: f32,
    sx0: f32,
    inv_dx: f32,
) {
    if count == 0 || sw == 0 {
        return;
    }
    let src_bytes = sw * 4;
    let dst_bytes_len = count * 4;
    let s_b = unsafe { core::slice::from_raw_parts(s_row, src_bytes) };
    let dst_b = unsafe { core::slice::from_raw_parts_mut(dst, dst_bytes_len) };

    let max_sx = (sw - 1) as i32;
    let lanes = S::u32s::LEN;
    let dst_chunk = lanes * 4;
    let mask_ga = S::u32s::splat(simd, 0xFF00_FF00);
    let mask_r = S::u32s::splat(simd, 0x0000_00FF);
    let mask_b = S::u32s::splat(simd, 0x00FF_0000);
    let ramp = S::f32s::from_slice(
        simd,
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        ][..lanes],
    );
    let sx0_v = S::f32s::splat(simd, sx0);
    let dx0_v = S::f32s::splat(simd, dx0);
    let inv_dx_v = S::f32s::splat(simd, inv_dx);
    let half_f = S::f32s::splat(simd, 0.5);
    let zero_f = S::f32s::splat(simd, 0.0);
    let max_sx_f = S::f32s::splat(simd, (max_sx as f32).min(2_147_483_520.0));
    let zero_i = S::i32s::splat(simd, 0);
    let max_sx_v = S::i32s::splat(simd, max_sx);

    let mut x = 0usize;
    let mut px_a = [0u32; 16];
    let mut sx_a = [0i32; 16];
    while x + lanes <= count {
        let dx_v = S::f32s::splat(simd, (d_min_x + x as i32) as f32) + ramp;
        let sx_f = sx0_v + ((dx_v + half_f) - dx0_v) * inv_dx_v;
        let fl_v = sx_f.floor();
        let fl_safe = fl_v
            .simd_eq(fl_v)
            .select(fl_v, zero_f)
            .max_precise(zero_f)
            .min_precise(max_sx_f);
        let sx_i = S::i32s::truncate_from(fl_safe).max(zero_i).min(max_sx_v);
        sx_i.store_slice(&mut sx_a[..lanes]);
        for k in 0..lanes {
            let sx = (sx_a[k] as usize) * 4;
            px_a[k] = u32::from_ne_bytes(s_b[sx..sx + 4].try_into().unwrap());
        }
        let mut px = S::u32s::from_slice(simd, &px_a[..lanes]);
        if SWAP_RB {
            px = (px & mask_ga) | ((px & mask_b) >> 16) | ((px & mask_r) << 16);
        }
        let d_off = x * 4;
        px.bitcast::<S::u8s>()
            .store_slice(&mut dst_b[d_off..d_off + dst_chunk]);
        x += lanes;
    }

    while x < count {
        let dx = d_min_x + x as i32;
        let sx_f = sx0 + ((dx as f32 + 0.5) - dx0) * inv_dx;
        let sx = (fast_floor_i32(sx_f).clamp(0, max_sx) as usize) * 4;
        let mut px = u32::from_ne_bytes(s_b[sx..sx + 4].try_into().unwrap());
        if SWAP_RB {
            px = (px & 0xFF00_FF00) | ((px & 0x00FF_0000) >> 16) | ((px & 0x0000_00FF) << 16);
        }
        let d_off = x * 4;
        dst_b[d_off..d_off + 4].copy_from_slice(&px.to_ne_bytes());
        x += 1;
    }
}

crate::define_simd_dispatch! {
    unsafe fn blit_scaled_nearest_row_unorm8_dispatch<const SWAP_RB: bool>(
        s_row: *const u8,
        sw: usize,
        dst: *mut u8,
        d_min_x: i32,
        count: usize,
        dx0: f32,
        sx0: f32,
        inv_dx: f32,
    ) => blit_scaled_nearest_row_unorm8_simd
}

/// Scaled nearest-neighbor UNORM8 row blit using portable `fearless_simd` with unaligned-safe
/// byte loads/stores and optional R/B channel swizzle.
///
/// # Safety
/// `s_row` must be valid for reads of `sw * 4` bytes, `dst` must be valid for writes of
/// `count * 4` bytes, and `dst` must not overlap `s_row`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn blit_scaled_nearest_row_unorm8(
    s_row: *const u8,
    sw: usize,
    dst: *mut u8,
    d_min_x: i32,
    count: usize,
    dx0: f32,
    sx0: f32,
    inv_dx: f32,
    swap_rb: bool,
) {
    if swap_rb {
        blit_scaled_nearest_row_unorm8_dispatch::<true>(
            s_row, sw, dst, d_min_x, count, dx0, sx0, inv_dx,
        );
    } else {
        blit_scaled_nearest_row_unorm8_dispatch::<false>(
            s_row, sw, dst, d_min_x, count, dx0, sx0, inv_dx,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blit_scaled_unorm8_rows_match_scalar_reference_and_unaligned() {
        for swap_rb in [false, true] {
            for &(sw, count, inv_dx, fy) in &[
                (1usize, 1usize, 1.0f32, 0u32),
                (5, 7, 5.0 / 7.0, 64),
                (13, 19, 13.0 / 19.0, 128),
                (23, 17, 23.0 / 17.0, 256),
                (31, 35, -31.0 / 35.0, 193),
            ] {
                let mut r0_buf = vec![0u8; sw * 4 + 5];
                let mut r1_buf = vec![0u8; sw * 4 + 5];
                let mut dst_lin = vec![0xA5u8; count * 4 + 5];
                let mut dst_near = vec![0x5Au8; count * 4 + 5];
                for i in 0..(sw * 4) {
                    r0_buf[1 + i] = ((i * 41 + 17) & 0xFF) as u8;
                    r1_buf[3 + i] = ((i * 67 + 29) & 0xFF) as u8;
                }
                let sx0 = if inv_dx < 0.0 { sw as f32 } else { 0.0 };
                let d_min_x = 2i32;
                let dx0 = 2.0f32;
                unsafe {
                    blit_scaled_linear_row_unorm8(
                        r0_buf.as_ptr().add(1),
                        r1_buf.as_ptr().add(3),
                        sw,
                        dst_lin.as_mut_ptr().add(2),
                        d_min_x,
                        count,
                        dx0,
                        sx0,
                        inv_dx,
                        fy,
                        swap_rb,
                    );
                    blit_scaled_nearest_row_unorm8(
                        r0_buf.as_ptr().add(1),
                        sw,
                        dst_near.as_mut_ptr().add(2),
                        d_min_x,
                        count,
                        dx0,
                        sx0,
                        inv_dx,
                        swap_rb,
                    );
                }
                assert_eq!(dst_lin[1], 0xA5);
                assert_eq!(dst_lin[2 + count * 4], 0xA5);
                assert_eq!(dst_near[1], 0x5A);
                assert_eq!(dst_near[2 + count * 4], 0x5A);

                let max_sx = (sw - 1) as i32;
                let ify = 256 - fy;
                for x in 0..count {
                    let dx = d_min_x + x as i32;
                    // Linear scalar reference (64-bit SWAR formula from transfer.rs)
                    let u = sx0 + ((dx as f32 + 0.5) - dx0) * inv_dx - 0.5;
                    let x0_i = fast_floor_i32(u);
                    let fx = ((u - x0_i as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
                    let ifx = 256 - fx;
                    let ix0 = (x0_i.clamp(0, max_sx) as usize) * 4;
                    let ix1 = (x0_i.saturating_add(1).clamp(0, max_sx) as usize) * 4;
                    let p00 = u32::from_ne_bytes(r0_buf[1 + ix0..5 + ix0].try_into().unwrap());
                    let p10 = u32::from_ne_bytes(r0_buf[1 + ix1..5 + ix1].try_into().unwrap());
                    let p01 = u32::from_ne_bytes(r1_buf[3 + ix0..7 + ix0].try_into().unwrap());
                    let p11 = u32::from_ne_bytes(r1_buf[3 + ix1..7 + ix1].try_into().unwrap());
                    let w00 = (ifx * ify) as u64;
                    let w10 = (fx * ify) as u64;
                    let w01 = (ifx * fy) as u64;
                    let w11 = (fx * fy) as u64;
                    let unpack_rb =
                        |p: u32| ((p & 0xFF) as u64) | ((((p >> 16) & 0xFF) as u64) << 32);
                    let unpack_ga =
                        |p: u32| (((p >> 8) & 0xFF) as u64) | (((p >> 24) as u64) << 32);
                    let rb = (unpack_rb(p00) * w00
                        + unpack_rb(p10) * w10
                        + unpack_rb(p01) * w01
                        + unpack_rb(p11) * w11
                        + 0x0000_8000_0000_8000)
                        >> 16;
                    let ga = (unpack_ga(p00) * w00
                        + unpack_ga(p10) * w10
                        + unpack_ga(p01) * w01
                        + unpack_ga(p11) * w11
                        + 0x0000_8000_0000_8000)
                        >> 16;
                    let mut exp_lin = (rb as u32 & 0xFF)
                        | ((ga as u32 & 0xFF) << 8)
                        | (((rb >> 32) as u32 & 0xFF) << 16)
                        | (((ga >> 32) as u32 & 0xFF) << 24);
                    if swap_rb {
                        exp_lin = (exp_lin & 0xFF00_FF00)
                            | ((exp_lin & 0x00FF_0000) >> 16)
                            | ((exp_lin & 0x0000_00FF) << 16);
                    }
                    let got_lin =
                        u32::from_ne_bytes(dst_lin[2 + x * 4..6 + x * 4].try_into().unwrap());
                    assert_eq!(
                        got_lin, exp_lin,
                        "linear mismatch swap_rb={swap_rb} sw={sw} count={count} x={x}"
                    );

                    // Nearest scalar reference
                    let sx_f = sx0 + ((dx as f32 + 0.5) - dx0) * inv_dx;
                    let sx = (fast_floor_i32(sx_f).clamp(0, max_sx) as usize) * 4;
                    let mut exp_near =
                        u32::from_ne_bytes(r0_buf[1 + sx..5 + sx].try_into().unwrap());
                    if swap_rb {
                        exp_near = (exp_near & 0xFF00_FF00)
                            | ((exp_near & 0x00FF_0000) >> 16)
                            | ((exp_near & 0x0000_00FF) << 16);
                    }
                    let got_near =
                        u32::from_ne_bytes(dst_near[2 + x * 4..6 + x * 4].try_into().unwrap());
                    assert_eq!(
                        got_near, exp_near,
                        "nearest mismatch swap_rb={swap_rb} sw={sw} count={count} x={x}"
                    );
                }
            }
        }
    }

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

    #[test]
    fn blit_scaled_unorm8_extreme_overflow_nan_inf_clamps_without_wrap() {
        // P1 #18: Extreme coordinates (`>= 2^31`, `<= -2^31`, `±Inf`, `NaN`) must saturate cleanly
        // to the expected edge pixel without x86 `cvttps2dq` -> `i32::MIN` flip or AArch64
        // `i32::MAX + 1` wraparound.
        let sw = 8usize;
        let mut r0 = [0u8; 8 * 4];
        let mut r1 = [0u8; 8 * 4];
        for i in 0..8usize {
            let px0 = [
                (i * 30 + 1) as u8,
                (i * 20 + 2) as u8,
                (i * 15 + 3) as u8,
                255,
            ];
            let px1 = [
                (i * 30 + 5) as u8,
                (i * 20 + 6) as u8,
                (i * 15 + 7) as u8,
                255,
            ];
            r0[i * 4..i * 4 + 4].copy_from_slice(&px0);
            r1[i * 4..i * 4 + 4].copy_from_slice(&px1);
        }
        let left_px = &r0[0..4];
        let right_px = &r0[7 * 4..8 * 4];
        let count = 17usize;

        for (label, sx0, inv_dx, expected_px) in [
            ("huge_pos", 3.0e9f32, 1.0f32, right_px),
            ("pos_inf", f32::INFINITY, 0.0f32, right_px),
            ("huge_neg", -3.0e9f32, 1.0f32, left_px),
            ("neg_inf", f32::NEG_INFINITY, 0.0f32, left_px),
            ("nan", f32::NAN, 1.0f32, left_px),
        ] {
            let mut dst_lin = vec![0u8; count * 4];
            let mut dst_near = vec![0u8; count * 4];
            unsafe {
                blit_scaled_linear_row_unorm8(
                    r0.as_ptr(),
                    r1.as_ptr(),
                    sw,
                    dst_lin.as_mut_ptr(),
                    0,
                    count,
                    0.0,
                    sx0,
                    inv_dx,
                    0, // fy = 0 -> row0 only
                    false,
                );
                blit_scaled_nearest_row_unorm8(
                    r0.as_ptr(),
                    sw,
                    dst_near.as_mut_ptr(),
                    0,
                    count,
                    0.0,
                    sx0,
                    inv_dx,
                    false,
                );
            }
            for x in 0..count {
                assert_eq!(
                    &dst_lin[x * 4..x * 4 + 4],
                    expected_px,
                    "linear extreme case {label} x={x}"
                );
                assert_eq!(
                    &dst_near[x * 4..x * 4 + 4],
                    expected_px,
                    "nearest extreme case {label} x={x}"
                );
            }
        }
    }
}
