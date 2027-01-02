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

//! Const-generic wave & cached-tile ROP writers (`RtWaveFn`, `RtTileFn`) with portable
//! `fearless_simd` fast paths for RGBA8/BGRA8/sRGB/A2B10G10R10/RGBA32F.

use fearless_simd::prelude::*;
use vrooom_rast::Z_ORDER_QUAD_OFFSETS;
use vrooom_vk::{linear_to_srgb_lut, linear_to_srgb_u8, sys, SRGB_TO_LINEAR_TABLE};

use crate::types::{ActiveAttachment, ColorBlendState};

use super::formats::*;
use super::msaa_resolve::is_integer_color_format;
use super::tile::*;

// ============================================================================
// Const-Generic Wave-Level Color Render Target Accessors (FMT × FastBlendMode)
// ============================================================================

pub(super) const MODE_OPAQUE_FULL: u8 = 0;
pub(super) const MODE_OPAQUE_MASKED: u8 = 1;
pub(super) const MODE_ALPHA_OVER: u8 = 2;
pub(super) const MODE_PREMUL_OVER: u8 = 3;
pub(super) const MODE_ADDITIVE: u8 = 4;
pub(super) const MODE_GENERIC_BLEND: u8 = 5;
pub(super) const MODE_LOGIC_OP: u8 = 6;
pub(super) const MODE_ALPHA_OVER_SAME: u8 = 7;
pub(super) const MODE_ALPHA_OVER_RGB: u8 = 8;
pub(super) const MODE_MODULATE: u8 = 9;
pub(super) const MODE_MODULATE_2X: u8 = 10;
pub(super) const MODE_SRC_ALPHA_ADD: u8 = 11;
pub(super) const MODE_ONE_SRC_ALPHA: u8 = 12;
pub(super) const MODE_INV_SRC_COLOR: u8 = 13;

const fn build_z_axis_prefix_masks() -> ([u64; 9], [u64; 9]) {
    let mut x_pref = [0u64; 9];
    let mut y_pref = [0u64; 9];
    let mut lane = 0usize;
    while lane < 64 {
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
        let lx = (qx as usize) + (lane & 1);
        let ly = (qy as usize) + ((lane >> 1) & 1);
        let bit = 1u64 << lane;
        let mut k = lx + 1;
        while k <= 8 {
            x_pref[k] |= bit;
            k += 1;
        }
        let mut m = ly + 1;
        while m <= 8 {
            y_pref[m] |= bit;
            m += 1;
        }
        lane += 1;
    }
    (x_pref, y_pref)
}

const Z_AXIS_PREFIX_MASKS: ([u64; 9], [u64; 9]) = build_z_axis_prefix_masks();
const X_PREFIX_ZMASK: [u64; 9] = Z_AXIS_PREFIX_MASKS.0;
const Y_PREFIX_ZMASK: [u64; 9] = Z_AXIS_PREFIX_MASKS.1;

/// O(1) 64-lane Z-order validity mask for an 8×8 tile at `(tile_px_x, tile_px_y)` against
/// render-target bounds `[0..width) × [0..height)`. Allows non-interior border tiles to stay
/// on masked whole-tile SIMD paths instead of falling back to scalar loops.
#[inline(always)]
pub fn tile_bounds_zmask(tile_px_x: i32, tile_px_y: i32, width: u32, height: u32) -> u64 {
    let x0 = (-tile_px_x as i64).clamp(0, 8) as usize;
    let x1 = ((width as i64) - (tile_px_x as i64)).clamp(0, 8) as usize;
    if x0 >= x1 {
        return 0;
    }
    let y0 = (-tile_px_y as i64).clamp(0, 8) as usize;
    let y1 = ((height as i64) - (tile_px_y as i64)).clamp(0, 8) as usize;
    if y0 >= y1 {
        return 0;
    }
    (X_PREFIX_ZMASK[x1] ^ X_PREFIX_ZMASK[x0]) & (Y_PREFIX_ZMASK[y1] ^ Y_PREFIX_ZMASK[y0])
}

/// Fast pre-fetch check: returns `true` when every surviving lane in `soa` produces an exact
/// identity no-op color blend (`src_alpha == 0` under `SRC_ALPHA / ONE_MINUS_SRC_ALPHA`, or
/// `src_alpha <= 0` for UNORM formats clamped to `[0, 1]`), allowing the caller to skip fetching,
/// blending, and dirtying the tile altogether.
#[inline(always)]
fn all_256_le_zero_simd<S: Simd, const FULL: bool>(
    simd: S,
    soa: &[f32; 256],
    surviving_mask: u64,
) -> bool {
    let zero = S::f32s::splat(simd, 0.0);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    // Check alpha plane [192..256] first so visible waves reject early.
    for &start in &[192usize, 0, 64, 128] {
        let mut i = 0usize;
        while i < 64 {
            let mc = if FULL {
                chunk_bits
            } else {
                (surviving_mask >> i) & chunk_bits
            };
            if FULL || mc != 0 {
                let le = S::f32s::from_slice(simd, &soa[start + i..start + i + w]).simd_le(zero);
                if FULL || mc == chunk_bits {
                    if !le.all_true() {
                        return false;
                    }
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    if (!le & lm).any_true() {
                        return false;
                    }
                }
            }
            i += w;
        }
    }
    true
}

#[inline(always)]
fn alpha_64_le_zero_simd<S: Simd, const FULL: bool>(
    simd: S,
    soa: &[f32; 256],
    surviving_mask: u64,
) -> bool {
    let zero = S::f32s::splat(simd, 0.0);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut i = 0usize;
    while i < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> i) & chunk_bits
        };
        if FULL || mc != 0 {
            let le = S::f32s::from_slice(simd, &soa[192 + i..192 + i + w]).simd_le(zero);
            if FULL || mc == chunk_bits {
                if !le.all_true() {
                    return false;
                }
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                if (!le & lm).any_true() {
                    return false;
                }
            }
        }
        i += w;
    }
    true
}

#[inline(always)]
fn alpha_64_zero_rgb_finite_simd<S: Simd, const FULL: bool>(
    simd: S,
    soa: &[f32; 256],
    surviving_mask: u64,
) -> bool {
    let abs_mask = S::i32s::splat(simd, 0x7FFF_FFFF_i32);
    let zero_i = S::i32s::splat(simd, 0);
    let inf_bits = S::i32s::splat(simd, 0x7F80_0000_i32);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    // Check alpha plane [192..256] first so visible waves reject early without loading RGB.
    let mut i = 0usize;
    while i < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> i) & chunk_bits
        };
        if FULL || mc != 0 {
            let a_abs = S::f32s::from_slice(simd, &soa[192 + i..192 + i + w]).bitcast::<S::i32s>()
                & abs_mask;
            let eq = a_abs.simd_eq(zero_i);
            if FULL || mc == chunk_bits {
                if !eq.all_true() {
                    return false;
                }
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                if (!eq & lm).any_true() {
                    return false;
                }
            }
        }
        i += w;
    }
    // Verify RGB planes [0..192] are finite (abs bits < 0x7F80_0000) on surviving lanes.
    for &start in &[0usize, 64, 128] {
        let mut j = 0usize;
        while j < 64 {
            let mc = if FULL {
                chunk_bits
            } else {
                (surviving_mask >> j) & chunk_bits
            };
            if FULL || mc != 0 {
                let v_abs = S::f32s::from_slice(simd, &soa[start + j..start + j + w])
                    .bitcast::<S::i32s>()
                    & abs_mask;
                let fin = v_abs.simd_lt(inf_bits);
                if FULL || mc == chunk_bits {
                    if !fin.all_true() {
                        return false;
                    }
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    if (!fin & lm).any_true() {
                        return false;
                    }
                }
            }
            j += w;
        }
    }
    true
}

#[inline(always)]
fn all_256_zero_simd<S: Simd, const FULL: bool>(
    simd: S,
    soa: &[f32; 256],
    surviving_mask: u64,
) -> bool {
    let abs_mask = S::i32s::splat(simd, 0x7FFF_FFFF_i32);
    let zero_i = S::i32s::splat(simd, 0);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    // Check alpha plane [192..256] first so visible waves reject early.
    for &start in &[192usize, 0, 64, 128] {
        let mut i = 0usize;
        while i < 64 {
            let mc = if FULL {
                chunk_bits
            } else {
                (surviving_mask >> i) & chunk_bits
            };
            if FULL || mc != 0 {
                let v_abs = S::f32s::from_slice(simd, &soa[start + i..start + i + w])
                    .bitcast::<S::i32s>()
                    & abs_mask;
                let eq = v_abs.simd_eq(zero_i);
                if FULL || mc == chunk_bits {
                    if !eq.all_true() {
                        return false;
                    }
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    if (!eq & lm).any_true() {
                        return false;
                    }
                }
            }
            i += w;
        }
    }
    true
}

crate::define_simd_dispatch! {
    unsafe fn all_256_le_zero_dispatch<const FULL: bool>(soa: &[f32; 256], surviving_mask: u64) -> bool => all_256_le_zero_simd
}

crate::define_simd_dispatch! {
    unsafe fn alpha_64_le_zero_dispatch<const FULL: bool>(soa: &[f32; 256], surviving_mask: u64) -> bool => alpha_64_le_zero_simd
}

crate::define_simd_dispatch! {
    unsafe fn alpha_64_zero_rgb_finite_dispatch<const FULL: bool>(soa: &[f32; 256], surviving_mask: u64) -> bool => alpha_64_zero_rgb_finite_simd
}

crate::define_simd_dispatch! {
    unsafe fn all_256_zero_dispatch<const FULL: bool>(soa: &[f32; 256], surviving_mask: u64) -> bool => all_256_zero_simd
}

/// Fast wave-level transparent no-op skip for `ALPHA_OVER` / `PREMUL_OVER` blends.
/// When all surviving pixels have zero contribution (`alpha <= 0` for straight alpha, or
/// `r,g,b,a <= 0` for premultiplied alpha on clamped UNORM targets), the blend leaves the
/// destination bit-exact unchanged so we skip tile-cache fetch, ROP writeback, and dirtying.
#[inline]
pub fn is_noop_alpha_over_wave(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
    surviving_mask: u64,
    soa: &[f32; 256],
    alpha_to_one: bool,
) -> bool {
    if alpha_to_one || surviving_mask == 0 {
        return false;
    }
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let clamped_unorm = is_cached_color_32_format(format);
    let first = surviving_mask.trailing_zeros() as usize;
    if mode == MODE_PREMUL_OVER {
        if clamped_unorm {
            if !(soa[192 + first] <= 0.0) {
                return false;
            }
            return unsafe {
                if surviving_mask == u64::MAX {
                    all_256_le_zero_dispatch::<true>(soa, u64::MAX)
                } else {
                    all_256_le_zero_dispatch::<false>(soa, surviving_mask)
                }
            };
        }
        if soa[192 + first] != 0.0 {
            return false;
        }
        return unsafe {
            if surviving_mask == u64::MAX {
                all_256_zero_dispatch::<true>(soa, u64::MAX)
            } else {
                all_256_zero_dispatch::<false>(soa, surviving_mask)
            }
        };
    }
    if !matches!(
        mode,
        MODE_ALPHA_OVER | MODE_ALPHA_OVER_SAME | MODE_ALPHA_OVER_RGB
    ) {
        return false;
    }
    if clamped_unorm {
        if !(soa[192 + first] <= 0.0) {
            return false;
        }
        return unsafe {
            if surviving_mask == u64::MAX {
                alpha_64_le_zero_dispatch::<true>(soa, u64::MAX)
            } else {
                alpha_64_le_zero_dispatch::<false>(soa, surviving_mask)
            }
        };
    }
    // For unclamped float formats, `Inf * 0.0` or `NaN * 0.0` yields `NaN` in IEEE-754
    // blending, so only skip when alpha is exact 0.0 AND RGB are all finite.
    if soa[192 + first] != 0.0 {
        return false;
    }
    unsafe {
        if surviving_mask == u64::MAX {
            alpha_64_zero_rgb_finite_dispatch::<true>(soa, u64::MAX)
        } else {
            alpha_64_zero_rgb_finite_dispatch::<false>(soa, surviving_mask)
        }
    }
}

/// Pre-resolved wave-level Color RT writeback function stored per active attachment
/// on `GraphicsDrawState` and invoked ONCE per wave in ROP.
pub type RtWaveFn = unsafe fn(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    surviving_mask: u64,
    rt_color_soa: &[f32; 256], // R[64], G[64], B[64], A[64]
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
);

unsafe fn rt_wave_impl<const FMT: u32, const MODE: u8>(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    surviving_mask: u64,
    rt_color_soa: &[f32; 256],
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    if surviving_mask == 0 || att.ptr.is_null() {
        return;
    }
    let bpp = rt_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;
    let write_mask = blend.write_mask;

    // Fast portable SIMD path for interior RGBA8/BGRA8 tiles via the shared tile-ROP
    // kernels + sequential 32-byte scanline gather/scatter.
    if quad_base == 0
        && tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
        && (FMT == sys::VK_FORMAT_R8G8B8A8_UNORM || FMT == sys::VK_FORMAT_B8G8R8A8_UNORM)
        && matches!(
            MODE,
            MODE_OPAQUE_FULL
                | MODE_ALPHA_OVER
                | MODE_ALPHA_OVER_SAME
                | MODE_ALPHA_OVER_RGB
                | MODE_PREMUL_OVER
                | MODE_ADDITIVE
        )
    {
        let mut tmp = TileU32([0u32; 64]);
        let full = surviving_mask == u64::MAX;
        if !(MODE == MODE_OPAQUE_FULL && full) {
            fetch_tile_32(att, tile_px_x, tile_px_y, true, &mut tmp);
        }
        if FMT == sys::VK_FORMAT_B8G8R8A8_UNORM {
            write_rt_tile_unorm8::<true>(
                &mut tmp,
                tile_px_x,
                tile_px_y,
                w,
                h,
                true,
                0,
                surviving_mask,
                rt_color_soa,
                src1_color_soa,
                blend,
                blend_constants,
                MODE,
                logic_op,
            );
        } else {
            write_rt_tile_unorm8::<false>(
                &mut tmp,
                tile_px_x,
                tile_px_y,
                w,
                h,
                true,
                0,
                surviving_mask,
                rt_color_soa,
                src1_color_soa,
                blend,
                blend_constants,
                MODE,
                logic_op,
            );
        }
        flush_tile_32(att, tile_px_x, tile_px_y, true, &tmp);
        return;
    }

    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let z_quad = (quad_base as usize) + (lane >> 2);
        if z_quad >= 16 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[z_quad];
        let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
        if px < 0 || py < 0 {
            continue;
        }
        let (ux, uy) = (px as u32, py as u32);
        if ux >= w || uy >= h {
            continue;
        }
        let dst_ptr = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
        let src = [
            rt_color_soa[lane],
            rt_color_soa[64 + lane],
            rt_color_soa[128 + lane],
            rt_color_soa[192 + lane],
        ];
        apply_rt_pixel_const::<FMT, MODE>(
            dst_ptr,
            src,
            src1_color_soa,
            lane,
            blend,
            blend_constants,
            logic_op,
            write_mask,
        );
    }
}

/// Shared const-generic single-pixel ROP writer for linear (`rt_wave_impl`) and quad-linear
/// cached tile (`rt_tile_const_impl`) targets.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_rt_pixel_const<const FMT: u32, const MODE: u8>(
    dst_ptr: *mut u8,
    src: [f32; 4],
    src1_color_soa: *const f32,
    lane: usize,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: u32,
    write_mask: u32,
) {
    match MODE {
        MODE_OPAQUE_FULL => {
            write_rt_const::<FMT>(dst_ptr, src);
        }
        MODE_OPAQUE_MASKED => {
            let dst = read_rt_const::<FMT>(dst_ptr);
            let out = [
                if (write_mask & 1) != 0 {
                    src[0]
                } else {
                    dst[0]
                },
                if (write_mask & 2) != 0 {
                    src[1]
                } else {
                    dst[1]
                },
                if (write_mask & 4) != 0 {
                    src[2]
                } else {
                    dst[2]
                },
                if (write_mask & 8) != 0 {
                    src[3]
                } else {
                    dst[3]
                },
            ];
            write_rt_const_masked::<FMT>(dst_ptr, out, write_mask);
        }
        MODE_ALPHA_OVER => {
            let src = clamp_blend_rgba::<FMT>(src);
            let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
            let sa = src[3];
            let inv_sa = 1.0 - sa;
            let out = [
                src[0] * sa + dst[0] * inv_sa,
                src[1] * sa + dst[1] * inv_sa,
                src[2] * sa + dst[2] * inv_sa,
                sa + dst[3] * inv_sa,
            ];
            write_rt_const::<FMT>(dst_ptr, out);
        }
        MODE_PREMUL_OVER => {
            let src = clamp_blend_rgba::<FMT>(src);
            let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
            let inv_sa = 1.0 - src[3];
            let out = [
                src[0] + dst[0] * inv_sa,
                src[1] + dst[1] * inv_sa,
                src[2] + dst[2] * inv_sa,
                src[3] + dst[3] * inv_sa,
            ];
            write_rt_const::<FMT>(dst_ptr, out);
        }
        MODE_ADDITIVE => {
            let src = clamp_blend_rgba::<FMT>(src);
            let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
            let out = [
                src[0] + dst[0],
                src[1] + dst[1],
                src[2] + dst[2],
                src[3] + dst[3],
            ];
            write_rt_const::<FMT>(dst_ptr, out);
        }
        MODE_GENERIC_BLEND => {
            let dst = read_rt_const::<FMT>(dst_ptr);
            let mut out = if rt_fmt_is_integer::<FMT>() {
                src
            } else {
                let src1 = load_src1_lane(src1_color_soa, lane, blend);
                blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants)
            };
            if (write_mask & 1) == 0 {
                out[0] = dst[0];
            }
            if (write_mask & 2) == 0 {
                out[1] = dst[1];
            }
            if (write_mask & 4) == 0 {
                out[2] = dst[2];
            }
            if (write_mask & 8) == 0 {
                out[3] = dst[3];
            }
            write_rt_const_masked::<FMT>(dst_ptr, out, write_mask);
        }
        MODE_LOGIC_OP => {
            apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask);
        }
        _ => unreachable!(),
    }
}

macro_rules! dispatch_rt_mode {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_wave_impl::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_wave_impl::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_wave_impl::<$fmt, MODE_ALPHA_OVER>,
            MODE_PREMUL_OVER => rt_wave_impl::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_wave_impl::<$fmt, MODE_ADDITIVE>,
            MODE_GENERIC_BLEND => rt_wave_impl::<$fmt, MODE_GENERIC_BLEND>,
            MODE_LOGIC_OP => rt_wave_impl::<$fmt, MODE_LOGIC_OP>,
            _ => rt_wave_impl::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

/// Classify a per-attachment blend/logic-op state into one of the monomorphized ROP modes.
/// Vulkan spec §27.13: blending is NOT performed on integer color formats even if `blend.enable`.
#[inline]
pub fn classify_rop_mode(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> u8 {
    // Vulkan spec §27.14: when logicOpEnable is VK_TRUE, blending is disabled for all attachments.
    if logic_op_enable {
        return MODE_LOGIC_OP;
    }
    if !blend.enable || is_integer_color_format(format) {
        return if blend.write_mask == 0xF {
            MODE_OPAQUE_FULL
        } else {
            MODE_OPAQUE_MASKED
        };
    }
    if blend.write_mask == 0xF
        && blend.color_op == sys::VK_BLEND_OP_ADD
        && blend.alpha_op == sys::VK_BLEND_OP_ADD
    {
        if blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_ALPHA_OVER;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_ALPHA_OVER_SAME;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_PREMUL_OVER;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE
        {
            return MODE_ADDITIVE;
        }
        let col_mod = (blend.src_color == sys::VK_BLEND_FACTOR_DST_COLOR
            && blend.dst_color == sys::VK_BLEND_FACTOR_ZERO)
            || (blend.src_color == sys::VK_BLEND_FACTOR_ZERO
                && blend.dst_color == sys::VK_BLEND_FACTOR_SRC_COLOR);
        let alpha_mod = ((blend.src_alpha == sys::VK_BLEND_FACTOR_DST_COLOR
            || blend.src_alpha == sys::VK_BLEND_FACTOR_DST_ALPHA)
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ZERO)
            || (blend.src_alpha == sys::VK_BLEND_FACTOR_ZERO
                && (blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_COLOR
                    || blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA));
        if col_mod && alpha_mod {
            return MODE_MODULATE;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_DST_COLOR
            && blend.dst_color == sys::VK_BLEND_FACTOR_SRC_COLOR
            && (blend.src_alpha == sys::VK_BLEND_FACTOR_DST_COLOR
                || blend.src_alpha == sys::VK_BLEND_FACTOR_DST_ALPHA)
            && (blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_COLOR
                || blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA)
        {
            return MODE_MODULATE_2X;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE
            && blend.src_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE
        {
            return MODE_SRC_ALPHA_ADD;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA
        {
            return MODE_ONE_SRC_ALPHA;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ZERO
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ZERO
            && (blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR
                || blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA)
        {
            return MODE_INV_SRC_COLOR;
        }
    }
    if blend.write_mask == 0x7
        && blend.color_op == sys::VK_BLEND_OP_ADD
        && blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
        && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
    {
        return MODE_ALPHA_OVER_RGB;
    }
    MODE_GENERIC_BLEND
}

/// Resolve the monomorphized Color RT wave function once per draw for a single attachment.
pub fn resolve_rt_wave_fn(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> RtWaveFn {
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    match format {
        sys::VK_FORMAT_R8_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8_UNORM }, mode),
        sys::VK_FORMAT_R8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SRGB }, mode),
        sys::VK_FORMAT_R8G8_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_UNORM }, mode),
        sys::VK_FORMAT_R8G8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SRGB }, mode),
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_SRGB }, mode),
        sys::VK_FORMAT_R8_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SNORM }, mode),
        sys::VK_FORMAT_R8G8_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SNORM }, mode),
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A8_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }, mode)
        }
        sys::VK_FORMAT_R16_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16_UNORM }, mode),
        sys::VK_FORMAT_R16G16_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_UNORM }, mode),
        sys::VK_FORMAT_R16G16B16A16_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SNORM }, mode),
        sys::VK_FORMAT_R16G16_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SNORM }, mode),
        sys::VK_FORMAT_R16G16B16A16_SNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R8_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8_UINT }, mode),
        sys::VK_FORMAT_R8_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SINT }, mode),
        sys::VK_FORMAT_R8G8_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_UINT }, mode),
        sys::VK_FORMAT_R8G8_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SINT }, mode),
        sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UINT }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SINT }, mode)
        }
        sys::VK_FORMAT_R16_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_UINT }, mode),
        sys::VK_FORMAT_R16_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SINT }, mode),
        sys::VK_FORMAT_R16G16_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_UINT }, mode),
        sys::VK_FORMAT_R16G16_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SINT }, mode),
        sys::VK_FORMAT_R16G16B16A16_UINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_UINT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SINT }, mode)
        }
        sys::VK_FORMAT_R32_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_UINT }, mode),
        sys::VK_FORMAT_R32_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_SINT }, mode),
        sys::VK_FORMAT_R32G32_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_UINT }, mode),
        sys::VK_FORMAT_R32G32_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_SINT }, mode),
        sys::VK_FORMAT_R32G32B32A32_UINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_UINT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_SINT }, mode)
        }
        _ => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UNORM }, mode),
    }
}

#[inline(always)]
pub(super) fn pack_unorm8_rgba_u32<const IS_BGRA: bool>(r: u32, g: u32, b: u32, a: u32) -> u32 {
    if IS_BGRA {
        b | (g << 8) | (r << 16) | (a << 24)
    } else {
        r | (g << 8) | (b << 16) | (a << 24)
    }
}

/// Scalar f32-FMA alpha-over blend for linear UNORM8 targets
/// (bit-identical to `rt_tile_alpha_over_simd` so partial edge tiles match interiors).
#[inline(always)]
pub(super) fn blend_alpha_over_u32_fx16<const IS_BGRA: bool, const SAME_ALPHA: bool>(
    src: [f32; 4],
    dst_px: u32,
) -> u32 {
    let sr = clamp_unit_scalar(src[0]);
    let sg = clamp_unit_scalar(src[1]);
    let sb = clamp_unit_scalar(src[2]);
    let sa = clamp_unit_scalar(src[3]);
    let inv_a = 1.0 - sa;
    let sa255 = sa * 255.0;

    let c0 = (dst_px & 0xFF) as f32;
    let dg = ((dst_px >> 8) & 0xFF) as f32;
    let c2 = ((dst_px >> 16) & 0xFF) as f32;
    let da = (dst_px >> 24) as f32;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };

    let or = sr.mul_add(sa255, dr.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let og = sg.mul_add(sa255, dg.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let ob = sb.mul_add(sa255, db.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let oa = if SAME_ALPHA {
        sa.mul_add(sa255, da.mul_add(inv_a, 0.5)).min(255.5) as u32
    } else {
        (sa255 + da.mul_add(inv_a, 0.5)).min(255.5) as u32
    };
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[inline(always)]
pub(super) fn blend_premul_over_u32_fx16<const IS_BGRA: bool>(src: [f32; 4], dst_px: u32) -> u32 {
    let sr = clamp_unit_scalar(src[0]);
    let sg = clamp_unit_scalar(src[1]);
    let sb = clamp_unit_scalar(src[2]);
    let sa = clamp_unit_scalar(src[3]);
    let inv_a = 1.0 - sa;

    let c0 = (dst_px & 0xFF) as f32;
    let dg = ((dst_px >> 8) & 0xFF) as f32;
    let c2 = ((dst_px >> 16) & 0xFF) as f32;
    let da = (dst_px >> 24) as f32;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };

    let or = sr.mul_add(255.0, dr.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let og = sg.mul_add(255.0, dg.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let ob = sb.mul_add(255.0, db.mul_add(inv_a, 0.5)).min(255.5) as u32;
    let oa = sa.mul_add(255.0, da.mul_add(inv_a, 0.5)).min(255.5) as u32;
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[inline(always)]
pub(super) fn blend_additive_u32_fx8<const IS_BGRA: bool>(src: [f32; 4], dst_px: u32) -> u32 {
    let sr = f32_to_u8_unorm(src[0]);
    let sg = f32_to_u8_unorm(src[1]);
    let sb = f32_to_u8_unorm(src[2]);
    let sa = f32_to_u8_unorm(src[3]);
    let [c0, dg, c2, da] = dst_px.to_le_bytes();
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };
    pack_unorm8_rgba_u32::<IS_BGRA>(
        sr.saturating_add(dr) as u32,
        sg.saturating_add(dg) as u32,
        sb.saturating_add(db) as u32,
        sa.saturating_add(da) as u32,
    )
}

#[inline(always)]
pub(super) fn blend_modulate_u32_fx16<const IS_BGRA: bool, const DOUBLE: bool>(
    src: [f32; 4],
    dst_px: u32,
) -> u32 {
    let sr = clamp_unit_scalar(src[0]);
    let sg = clamp_unit_scalar(src[1]);
    let sb = clamp_unit_scalar(src[2]);
    let sa = clamp_unit_scalar(src[3]);
    let scale = if DOUBLE { 2.0 } else { 1.0 };

    let c0 = (dst_px & 0xFF) as f32;
    let dg = ((dst_px >> 8) & 0xFF) as f32;
    let c2 = ((dst_px >> 16) & 0xFF) as f32;
    let da = (dst_px >> 24) as f32;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };

    let or = (sr * scale).mul_add(dr, 0.5).min(255.5) as u32;
    let og = (sg * scale).mul_add(dg, 0.5).min(255.5) as u32;
    let ob = (sb * scale).mul_add(db, 0.5).min(255.5) as u32;
    let oa = (sa * scale).mul_add(da, 0.5).min(255.5) as u32;
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[inline(always)]
pub(super) fn pack_unorm8_vec<S: Simd, const IS_BGRA: bool>(
    r: S::u32s,
    g: S::u32s,
    b: S::u32s,
    a: S::u32s,
) -> S::u32s {
    if IS_BGRA {
        (b | (g << 8)) | ((r << 16) | (a << 24))
    } else {
        (r | (g << 8)) | ((b << 16) | (a << 24))
    }
}

/// Clamp a float SIMD vector to `[0, 1]` with Vulkan NaN -> 0 semantics on all backends.
#[inline(always)]
pub(super) fn clamp_unit_f32<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let zero = S::f32s::splat(simd, 0.0);
    let one = S::f32s::splat(simd, 1.0);
    #[cfg(target_arch = "x86_64")]
    {
        // All x86_64 SIMD backends implement max/min with `MAXPS`/`MINPS`, which return
        // the second operand when a lane is NaN, so with non-NaN bounds `x.max(0).min(1)`
        // maps NaN (including sNaN) and -Inf to 0.0 and +Inf to 1.0.
        x.max(zero).min(one)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // On AArch64 NEON, `FMAXNM(sNaN, 0.0)` quiets `sNaN` to `qNaN`, after which
        // `FMINNM(qNaN, 1.0)` would return `1.0`. Canonicalize NaN lanes to `0.0` first
        // so both qNaN and sNaN map to `0.0` identically to scalar and x86_64.
        let x_n = x.simd_eq(x).select(x, zero);
        x_n.max(zero).min(one)
    }
}

/// Byte mask for a Vulkan color write mask in packed RGBA8/BGRA8 order.
#[inline]
fn write_mask_byte_mask<const IS_BGRA: bool>(write_mask: u32) -> u32 {
    let mut px_mask = 0u32;
    if write_mask & 1 != 0 {
        px_mask |= if IS_BGRA { 0x00FF_0000 } else { 0x0000_00FF };
    }
    if write_mask & 2 != 0 {
        px_mask |= 0x0000_FF00;
    }
    if write_mask & 4 != 0 {
        px_mask |= if IS_BGRA { 0x0000_00FF } else { 0x00FF_0000 };
    }
    if write_mask & 8 != 0 {
        px_mask |= 0xFF00_0000;
    }
    px_mask
}

/// Exact half-up rounding for non-negative `f32` SIMD lanes in `[0.0, 65535.0]`
/// (100% bit-exact with `f32::round() as u32` across every half-integer boundary `k + 0.5`
/// and `pred(k + 0.5)`, avoiding the `pred(0.5) + 0.5 -> 1.0` double-rounding bug in 2 ops).
/// NOTE: Callers must NOT fuse `v * scale + bias` into an FMA!
#[inline(always)]
pub(crate) fn round_nonneg_to_u32_simd<S: Simd>(simd: S, x: S::f32s, _half: S::f32s) -> S::u32s {
    let bias = S::f32s::splat(simd, const { f32::next_down(0.5) });
    S::i32s::truncate_from(x + bias).bitcast::<S::u32s>()
}

#[inline(always)]
fn rt_tile_opaque_simd<S: Simd, const IS_BGRA: bool, const FULL: bool, const MASKED: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
    byte_mask: u32,
) {
    let c255 = S::f32s::splat(simd, 255.0);
    let half = S::f32s::splat(simd, 0.5);
    let bm = S::u32s::splat(simd, byte_mask);
    let nbm = S::u32s::splat(simd, !byte_mask);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let r = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let g = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            );
            let b = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            );
            let a = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            let ri = round_nonneg_to_u32_simd::<S>(simd, r * c255, half);
            let gi = round_nonneg_to_u32_simd::<S>(simd, g * c255, half);
            let bi = round_nonneg_to_u32_simd::<S>(simd, b * c255, half);
            let ai = round_nonneg_to_u32_simd::<S>(simd, a * c255, half);
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if MASKED {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let merged = (packed & bm) | (d & nbm);
                if FULL || mc == chunk_bits {
                    merged.store_slice(&mut tile.0[lane..lane + w]);
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    lm.select(merged, d)
                        .store_slice(&mut tile.0[lane..lane + w]);
                }
            } else if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

/// Native-width portable SIMD f32-FMA alpha-over blend operating directly on quad-linear `TileU32`.
/// When `PRESERVE_ALPHA == true` (`MODE_ALPHA_OVER_RGB`, `write_mask == 0x7`), the destination
/// alpha byte is preserved verbatim.
#[inline(always)]
fn rt_tile_alpha_over_simd<
    S: Simd,
    const IS_BGRA: bool,
    const SAME_ALPHA: bool,
    const PRESERVE_ALPHA: bool,
    const FULL: bool,
>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let one = S::f32s::splat(simd, 1.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let sg = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            );
            let sb = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            );
            let sa = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            let inv_a = one - sa;
            let sa255 = sa * c255;

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

            let or = sr.mul_add(sa255, dr.mul_add(inv_a, half)).min(c255_5);
            let og = sg.mul_add(sa255, dg.mul_add(inv_a, half)).min(c255_5);
            let ob = sb.mul_add(sa255, db.mul_add(inv_a, half)).min(c255_5);

            let ri = S::i32s::truncate_from(or).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(og).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(ob).bitcast::<S::u32s>();
            let ai = if PRESERVE_ALPHA {
                d >> 24
            } else {
                let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
                let oa = if SAME_ALPHA {
                    sa.mul_add(sa255, da.mul_add(inv_a, half)).min(c255_5)
                } else {
                    (sa255 + da.mul_add(inv_a, half)).min(c255_5)
                };
                S::i32s::truncate_from(oa).bitcast::<S::u32s>()
            };
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_premul_over_simd<S: Simd, const IS_BGRA: bool, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let one = S::f32s::splat(simd, 1.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let sg = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            );
            let sb = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            );
            let sa = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            let inv_a = one - sa;

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

            let or = sr.mul_add(c255, dr.mul_add(inv_a, half)).min(c255_5);
            let og = sg.mul_add(c255, dg.mul_add(inv_a, half)).min(c255_5);
            let ob = sb.mul_add(c255, db.mul_add(inv_a, half)).min(c255_5);
            let oa = sa.mul_add(c255, da.mul_add(inv_a, half)).min(c255_5);

            let ri = S::i32s::truncate_from(or).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(og).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(ob).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(oa).bitcast::<S::u32s>();
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_additive_simd<S: Simd, const IS_BGRA: bool, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let c255 = S::f32s::splat(simd, 255.0);
    let half = S::f32s::splat(simd, 0.5);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let r = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let g = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            );
            let b = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            );
            let a = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            let ri = round_nonneg_to_u32_simd::<S>(simd, r * c255, half);
            let gi = round_nonneg_to_u32_simd::<S>(simd, g * c255, half);
            let bi = round_nonneg_to_u32_simd::<S>(simd, b * c255, half);
            let ai = round_nonneg_to_u32_simd::<S>(simd, a * c255, half);
            let src_p = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai).bitcast::<S::u8s>();
            let dst_u = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let packed = src_p
                .saturating_add(dst_u.bitcast::<S::u8s>())
                .bitcast::<S::u32s>();
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, dst_u)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_modulate_simd<S: Simd, const IS_BGRA: bool, const DOUBLE: bool, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let scale = S::f32s::splat(simd, if DOUBLE { 2.0 } else { 1.0 });
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w])) * scale;
            let sg = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            ) * scale;
            let sb = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            ) * scale;
            let sa = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            ) * scale;

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

            let ri = S::i32s::truncate_from(sr.mul_add(dr, half).min(c255_5)).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(sg.mul_add(dg, half).min(c255_5)).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(sb.mul_add(db, half).min(c255_5)).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(sa.mul_add(da, half).min(c255_5)).bitcast::<S::u32s>();
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

/// `SRC_ALPHA, ONE` (`src * sa + dst`), `ONE, SRC_ALPHA` (`src + dst * sa`), and
/// `ZERO, ONE_MINUS_SRC_COLOR` (`dst * (1 - src)`) native-width SIMD tile blends.
#[inline(always)]
fn rt_tile_extra_blend_simd<S: Simd, const IS_BGRA: bool, const KIND: u8, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let one = S::f32s::splat(simd, 1.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let sg = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            );
            let sb = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            );
            let sa = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

            let (or, og, ob, oa) = match KIND {
                MODE_SRC_ALPHA_ADD => {
                    let sa255 = sa * c255;
                    (
                        sr.mul_add(sa255, dr + half).min(c255_5),
                        sg.mul_add(sa255, dg + half).min(c255_5),
                        sb.mul_add(sa255, db + half).min(c255_5),
                        sa.mul_add(sa255, da + half).min(c255_5),
                    )
                }
                MODE_ONE_SRC_ALPHA => (
                    sr.mul_add(c255, dr.mul_add(sa, half)).min(c255_5),
                    sg.mul_add(c255, dg.mul_add(sa, half)).min(c255_5),
                    sb.mul_add(c255, db.mul_add(sa, half)).min(c255_5),
                    sa.mul_add(c255, da.mul_add(sa, half)).min(c255_5),
                ),
                _ => (
                    (one - sr).mul_add(dr, half).min(c255_5),
                    (one - sg).mul_add(dg, half).min(c255_5),
                    (one - sb).mul_add(db, half).min(c255_5),
                    (one - sa).mul_add(da, half).min(c255_5),
                ),
            };

            let ri = S::i32s::truncate_from(or).bitcast::<S::u32s>();
            let gi = S::i32s::truncate_from(og).bitcast::<S::u32s>();
            let bi = S::i32s::truncate_from(ob).bitcast::<S::u32s>();
            let ai = S::i32s::truncate_from(oa).bitcast::<S::u32s>();
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_opaque_fast<const IS_BGRA: bool, const FULL: bool, const MASKED: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256], byte_mask: u32) => rt_tile_opaque_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_alpha_over_fast<const IS_BGRA: bool, const SAME_ALPHA: bool, const PRESERVE_ALPHA: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_alpha_over_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_premul_over_fast<const IS_BGRA: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_premul_over_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_additive_fast<const IS_BGRA: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_additive_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_modulate_fast<const IS_BGRA: bool, const DOUBLE: bool, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_modulate_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_extra_blend_fast<const IS_BGRA: bool, const KIND: u8, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_extra_blend_simd
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn write_rt_tile_unorm8_scalar<const IS_BGRA: bool>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        let slot = &mut tile.0[tlane];
        match mode {
            MODE_OPAQUE_FULL => {
                *slot = pack_unorm8_rgba_u32::<IS_BGRA>(
                    f32_to_u8_unorm(src[0]) as u32,
                    f32_to_u8_unorm(src[1]) as u32,
                    f32_to_u8_unorm(src[2]) as u32,
                    f32_to_u8_unorm(src[3]) as u32,
                );
            }
            MODE_ALPHA_OVER => {
                *slot = blend_alpha_over_u32_fx16::<IS_BGRA, false>(src, *slot);
            }
            MODE_ALPHA_OVER_SAME => {
                *slot = blend_alpha_over_u32_fx16::<IS_BGRA, true>(src, *slot);
            }
            MODE_ALPHA_OVER_RGB => {
                if src[3] > 0.0 {
                    let prev = *slot;
                    let blended = blend_alpha_over_u32_fx16::<IS_BGRA, false>(src, prev);
                    *slot = (blended & 0x00FF_FFFF) | (prev & 0xFF00_0000);
                }
            }
            MODE_PREMUL_OVER => {
                *slot = blend_premul_over_u32_fx16::<IS_BGRA>(src, *slot);
            }
            MODE_ADDITIVE => {
                *slot = blend_additive_u32_fx8::<IS_BGRA>(src, *slot);
            }
            MODE_MODULATE => {
                *slot = blend_modulate_u32_fx16::<IS_BGRA, false>(src, *slot);
            }
            MODE_MODULATE_2X => {
                *slot = blend_modulate_u32_fx16::<IS_BGRA, true>(src, *slot);
            }
            MODE_OPAQUE_MASKED => {
                let px_mask = write_mask_byte_mask::<IS_BGRA>(write_mask);
                if px_mask != 0 {
                    let sp = pack_unorm8_rgba_u32::<IS_BGRA>(
                        f32_to_u8_unorm(src[0]) as u32,
                        f32_to_u8_unorm(src[1]) as u32,
                        f32_to_u8_unorm(src[2]) as u32,
                        f32_to_u8_unorm(src[3]) as u32,
                    );
                    *slot = (*slot & !px_mask) | (sp & px_mask);
                }
            }
            MODE_LOGIC_OP => {
                let dst_ptr = (slot as *mut u32) as *mut u8;
                if IS_BGRA {
                    apply_logic_op_pixel_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(
                        dst_ptr, src, logic_op, write_mask,
                    );
                } else {
                    apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                        dst_ptr, src, logic_op, write_mask,
                    );
                }
            }
            _ => {
                let dst_ptr = (slot as *mut u32) as *mut u8;
                let src1 = load_src1_lane(src1_soa, lane, blend);
                if IS_BGRA {
                    let dst = read_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(dst_ptr);
                    let mut out = blend_rgba_full::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(
                        src,
                        src1,
                        dst,
                        blend,
                        blend_constants,
                    );
                    for c in 0..4 {
                        if (write_mask & (1 << c)) == 0 {
                            out[c] = dst[c];
                        }
                    }
                    write_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(dst_ptr, out);
                } else {
                    let dst = read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(dst_ptr);
                    let mut out = blend_rgba_full::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                        src,
                        src1,
                        dst,
                        blend,
                        blend_constants,
                    );
                    for c in 0..4 {
                        if (write_mask & (1 << c)) == 0 {
                            out[c] = dst[c];
                        }
                    }
                    write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(dst_ptr, out);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_unorm8<const IS_BGRA: bool>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    if quad_base == 0 {
        let eff_mask = if interior {
            surviving_mask
        } else {
            surviving_mask & tile_bounds_zmask(tile_px_x, tile_px_y, width, height)
        };
        if eff_mask == 0 {
            return;
        }
        if eff_mask == u64::MAX {
            match mode {
                MODE_OPAQUE_FULL => {
                    rt_tile_opaque_fast::<IS_BGRA, true, false>(tile, eff_mask, soa, 0);
                    return;
                }
                MODE_OPAQUE_MASKED => {
                    let byte_mask = write_mask_byte_mask::<IS_BGRA>(blend.write_mask);
                    if byte_mask != 0 {
                        rt_tile_opaque_fast::<IS_BGRA, true, true>(tile, eff_mask, soa, byte_mask);
                    }
                    return;
                }
                MODE_ALPHA_OVER => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, false, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER_SAME => {
                    rt_tile_alpha_over_fast::<IS_BGRA, true, false, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER_RGB => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, true, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_PREMUL_OVER => {
                    rt_tile_premul_over_fast::<IS_BGRA, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_ADDITIVE => {
                    rt_tile_additive_fast::<IS_BGRA, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_MODULATE => {
                    rt_tile_modulate_fast::<IS_BGRA, false, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_MODULATE_2X => {
                    rt_tile_modulate_fast::<IS_BGRA, true, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_SRC_ALPHA_ADD => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_SRC_ALPHA_ADD, true>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                MODE_ONE_SRC_ALPHA => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_ONE_SRC_ALPHA, true>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                MODE_INV_SRC_COLOR => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_INV_SRC_COLOR, true>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                _ => {}
            }
        } else {
            match mode {
                MODE_OPAQUE_FULL => {
                    rt_tile_opaque_fast::<IS_BGRA, false, false>(tile, eff_mask, soa, 0);
                    return;
                }
                MODE_OPAQUE_MASKED => {
                    let byte_mask = write_mask_byte_mask::<IS_BGRA>(blend.write_mask);
                    if byte_mask != 0 {
                        rt_tile_opaque_fast::<IS_BGRA, false, true>(tile, eff_mask, soa, byte_mask);
                    }
                    return;
                }
                MODE_ALPHA_OVER => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, false, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER_SAME => {
                    rt_tile_alpha_over_fast::<IS_BGRA, true, false, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER_RGB => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, true, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_PREMUL_OVER => {
                    rt_tile_premul_over_fast::<IS_BGRA, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_ADDITIVE => {
                    rt_tile_additive_fast::<IS_BGRA, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_MODULATE => {
                    rt_tile_modulate_fast::<IS_BGRA, false, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_MODULATE_2X => {
                    rt_tile_modulate_fast::<IS_BGRA, true, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_SRC_ALPHA_ADD => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_SRC_ALPHA_ADD, false>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                MODE_ONE_SRC_ALPHA => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_ONE_SRC_ALPHA, false>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                MODE_INV_SRC_COLOR => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_INV_SRC_COLOR, false>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    write_rt_tile_unorm8_scalar::<IS_BGRA>(
        tile,
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        mode,
        logic_op,
    )
}

/// Bit-exact portable SIMD linear-to-sRGB encoder matching `vrooom_vk::linear_to_srgb_u8`
/// across all finite, NaN, out-of-range, and sub-threshold values.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn linear_to_srgb_u8_simd<S: Simd>(
    simd: S,
    v: S::f32s,
    lut: &[u8; 16384],
    thresh: S::f32s,
    low_scale: S::f32s,
    c16383: S::f32s,
    half: S::f32s,
) -> S::u32s {
    let w = S::f32s::LEN;
    let c = clamp_unit_f32(simd, v);
    let low_mask = c.simd_le(thresh);
    let low_u32 = round_nonneg_to_u32_simd::<S>(simd, c * low_scale, half);
    let idx_u32 = round_nonneg_to_u32_simd::<S>(simd, c * c16383, half);
    let mut idx_arr = [0u32; 16];
    idx_u32.store_slice(&mut idx_arr[..w]);
    let mut lut_arr = [0u32; 16];
    for i in 0..w {
        lut_arr[i] = lut[(idx_arr[i] as usize).min(16383)] as u32;
    }
    let lut_u32 = S::u32s::from_slice(simd, &lut_arr[..w]);
    low_mask.select(low_u32, lut_u32)
}

/// Native-width portable SIMD opaque sRGB tile write (`RGBA8_SRGB` / `BGRA8_SRGB`), full or
/// write-masked, bit-exact with `write_rt_const::<FMT>`.
#[inline(always)]
fn rt_tile_srgb_opaque_simd<S: Simd, const IS_BGRA: bool, const FULL: bool, const MASKED: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
    byte_mask: u32,
) {
    let lut = linear_to_srgb_lut();
    let thresh = S::f32s::splat(simd, 0.0031308);
    let low_scale = S::f32s::splat(simd, 12.92 * 255.0);
    let c16383 = S::f32s::splat(simd, 16383.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let half = S::f32s::splat(simd, 0.5);
    let bm = S::u32s::splat(simd, byte_mask);
    let nbm = S::u32s::splat(simd, !byte_mask);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let r = S::f32s::from_slice(simd, &soa[lane..lane + w]);
            let g = S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]);
            let b = S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]);
            let a = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            let ri = linear_to_srgb_u8_simd::<S>(simd, r, lut, thresh, low_scale, c16383, half);
            let gi = linear_to_srgb_u8_simd::<S>(simd, g, lut, thresh, low_scale, c16383, half);
            let bi = linear_to_srgb_u8_simd::<S>(simd, b, lut, thresh, low_scale, c16383, half);
            let ai = round_nonneg_to_u32_simd::<S>(simd, a * c255, half);
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if MASKED {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let merged = (packed & bm) | (d & nbm);
                if FULL || mc == chunk_bits {
                    merged.store_slice(&mut tile.0[lane..lane + w]);
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    lm.select(merged, d)
                        .store_slice(&mut tile.0[lane..lane + w]);
                }
            } else if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

/// Native-width portable SIMD sRGB tile blend (`ALPHA_OVER`, `ALPHA_OVER_SAME`,
/// `ALPHA_OVER_RGB`, `PREMUL_OVER`, `ADDITIVE`), bit-exact with scalar `write_rt_tile_srgb`.
#[inline(always)]
fn rt_tile_srgb_blend_simd<S: Simd, const IS_BGRA: bool, const MODE: u8, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let lut = linear_to_srgb_lut();
    let one = S::f32s::splat(simd, 1.0);
    let thresh = S::f32s::splat(simd, 0.0031308);
    let low_scale = S::f32s::splat(simd, 12.92 * 255.0);
    let c16383 = S::f32s::splat(simd, 16383.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let half = S::f32s::splat(simd, 0.5);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let sg = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            );
            let sb = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            );
            let sa = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );

            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let mut dr_arr = [0.0f32; 16];
            let mut dg_arr = [0.0f32; 16];
            let mut db_arr = [0.0f32; 16];
            for i in 0..w {
                let p = tile.0[lane + i];
                let c0 = (p & 0xFF) as usize;
                let g = ((p >> 8) & 0xFF) as usize;
                let c2 = ((p >> 16) & 0xFF) as usize;
                let (r_i, b_i) = if IS_BGRA { (c2, c0) } else { (c0, c2) };
                dr_arr[i] = SRGB_TO_LINEAR_TABLE[r_i];
                dg_arr[i] = SRGB_TO_LINEAR_TABLE[g];
                db_arr[i] = SRGB_TO_LINEAR_TABLE[b_i];
            }
            let dr = S::f32s::from_slice(simd, &dr_arr[..w]);
            let dg = S::f32s::from_slice(simd, &dg_arr[..w]);
            let db = S::f32s::from_slice(simd, &db_arr[..w]);

            let (or, og, ob, ai) = match MODE {
                MODE_ALPHA_OVER => {
                    let inv_sa = one - sa;
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, sa + da * inv_sa);
                    (
                        sr * sa + dr * inv_sa,
                        sg * sa + dg * inv_sa,
                        sb * sa + db * inv_sa,
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
                MODE_ALPHA_OVER_SAME => {
                    let inv_sa = one - sa;
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, sa * sa + da * inv_sa);
                    (
                        sr * sa + dr * inv_sa,
                        sg * sa + dg * inv_sa,
                        sb * sa + db * inv_sa,
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
                MODE_ALPHA_OVER_RGB => {
                    let inv_sa = one - sa;
                    (
                        sr * sa + dr * inv_sa,
                        sg * sa + dg * inv_sa,
                        sb * sa + db * inv_sa,
                        d >> 24,
                    )
                }
                MODE_PREMUL_OVER => {
                    let inv_sa = one - sa;
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, sa + da * inv_sa);
                    (
                        sr + dr * inv_sa,
                        sg + dg * inv_sa,
                        sb + db * inv_sa,
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
                MODE_MODULATE => {
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, sa * da);
                    (
                        sr * dr,
                        sg * dg,
                        sb * db,
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
                MODE_MODULATE_2X => {
                    let two = S::f32s::splat(simd, 2.0);
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, sa * da * two);
                    (
                        sr * dr * two,
                        sg * dg * two,
                        sb * db * two,
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
                MODE_SRC_ALPHA_ADD => {
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, sa * sa + da);
                    (
                        sr * sa + dr,
                        sg * sa + dg,
                        sb * sa + db,
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
                MODE_ONE_SRC_ALPHA => {
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, sa + da * sa);
                    (
                        sr + dr * sa,
                        sg + dg * sa,
                        sb + db * sa,
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
                MODE_INV_SRC_COLOR => {
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, da * (one - sa));
                    (
                        dr * (one - sr),
                        dg * (one - sg),
                        db * (one - sb),
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
                _ => {
                    // MODE_ADDITIVE
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>()) / c255;
                    let oa = clamp_unit_f32(simd, sa + da);
                    (
                        sr + dr,
                        sg + dg,
                        sb + db,
                        round_nonneg_to_u32_simd::<S>(simd, oa * c255, half),
                    )
                }
            };

            let ri = linear_to_srgb_u8_simd::<S>(simd, or, lut, thresh, low_scale, c16383, half);
            let gi = linear_to_srgb_u8_simd::<S>(simd, og, lut, thresh, low_scale, c16383, half);
            let bi = linear_to_srgb_u8_simd::<S>(simd, ob, lut, thresh, low_scale, c16383, half);
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_srgb_opaque_fast<const IS_BGRA: bool, const FULL: bool, const MASKED: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256], byte_mask: u32) => rt_tile_srgb_opaque_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_srgb_blend_fast<const IS_BGRA: bool, const MODE: u8, const FULL: bool>(tile: &mut TileU32, surviving_mask: u64, soa: &[f32; 256]) => rt_tile_srgb_blend_simd
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_srgb<const FMT: u32>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    macro_rules! dispatch_srgb_tile {
        ($is_bgra:literal, $eff:expr) => {
            if $eff == u64::MAX {
                match mode {
                    MODE_OPAQUE_FULL => {
                        rt_tile_srgb_opaque_fast::<$is_bgra, true, false>(tile, $eff, soa, 0);
                        return;
                    }
                    MODE_OPAQUE_MASKED => {
                        let byte_mask = write_mask_byte_mask::<$is_bgra>(blend.write_mask);
                        if byte_mask != 0 {
                            rt_tile_srgb_opaque_fast::<$is_bgra, true, true>(
                                tile, $eff, soa, byte_mask,
                            );
                        }
                        return;
                    }
                    MODE_ALPHA_OVER => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER, true>(tile, $eff, soa);
                        return;
                    }
                    MODE_ALPHA_OVER_SAME => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER_SAME, true>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_ALPHA_OVER_RGB => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER_RGB, true>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_PREMUL_OVER => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_PREMUL_OVER, true>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_ADDITIVE => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ADDITIVE, true>(tile, $eff, soa);
                        return;
                    }
                    MODE_MODULATE => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_MODULATE, true>(tile, $eff, soa);
                        return;
                    }
                    MODE_MODULATE_2X => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_MODULATE_2X, true>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_SRC_ALPHA_ADD => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_SRC_ALPHA_ADD, true>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_ONE_SRC_ALPHA => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ONE_SRC_ALPHA, true>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_INV_SRC_COLOR => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_INV_SRC_COLOR, true>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    _ => {}
                }
            } else {
                match mode {
                    MODE_OPAQUE_FULL => {
                        rt_tile_srgb_opaque_fast::<$is_bgra, false, false>(tile, $eff, soa, 0);
                        return;
                    }
                    MODE_OPAQUE_MASKED => {
                        let byte_mask = write_mask_byte_mask::<$is_bgra>(blend.write_mask);
                        if byte_mask != 0 {
                            rt_tile_srgb_opaque_fast::<$is_bgra, false, true>(
                                tile, $eff, soa, byte_mask,
                            );
                        }
                        return;
                    }
                    MODE_ALPHA_OVER => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER, false>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_ALPHA_OVER_SAME => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER_SAME, false>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_ALPHA_OVER_RGB => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER_RGB, false>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_PREMUL_OVER => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_PREMUL_OVER, false>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_ADDITIVE => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ADDITIVE, false>(tile, $eff, soa);
                        return;
                    }
                    MODE_MODULATE => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_MODULATE, false>(tile, $eff, soa);
                        return;
                    }
                    MODE_MODULATE_2X => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_MODULATE_2X, false>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_SRC_ALPHA_ADD => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_SRC_ALPHA_ADD, false>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_ONE_SRC_ALPHA => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ONE_SRC_ALPHA, false>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    MODE_INV_SRC_COLOR => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_INV_SRC_COLOR, false>(
                            tile, $eff, soa,
                        );
                        return;
                    }
                    _ => {}
                }
            }
        };
    }
    if quad_base == 0 {
        let eff_mask = if interior {
            surviving_mask
        } else {
            surviving_mask & tile_bounds_zmask(tile_px_x, tile_px_y, width, height)
        };
        if eff_mask == 0 {
            return;
        }
        if FMT == sys::VK_FORMAT_B8G8R8A8_SRGB {
            dispatch_srgb_tile!(true, eff_mask);
        } else {
            dispatch_srgb_tile!(false, eff_mask);
        }
    }

    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let dst_ptr = (&mut tile.0[tlane] as *mut u32) as *mut u8;
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        match mode {
            MODE_OPAQUE_FULL => write_rt_const::<FMT>(dst_ptr, src),
            MODE_OPAQUE_MASKED => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let out = [
                    if (write_mask & 1) != 0 {
                        src[0]
                    } else {
                        dst[0]
                    },
                    if (write_mask & 2) != 0 {
                        src[1]
                    } else {
                        dst[1]
                    },
                    if (write_mask & 4) != 0 {
                        src[2]
                    } else {
                        dst[2]
                    },
                    if (write_mask & 8) != 0 {
                        src[3]
                    } else {
                        dst[3]
                    },
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ALPHA_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ALPHA_OVER_SAME => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa * sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ALPHA_OVER_RGB => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        dst[3],
                    ],
                );
            }
            MODE_PREMUL_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let inv_sa = 1.0 - src[3];
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] + dst[0] * inv_sa,
                        src[1] + dst[1] * inv_sa,
                        src[2] + dst[2] * inv_sa,
                        src[3] + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ADDITIVE => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] + dst[0],
                        src[1] + dst[1],
                        src[2] + dst[2],
                        src[3] + dst[3],
                    ],
                );
            }
            MODE_LOGIC_OP => apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask),
            _ => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let src1 = load_src1_lane(src1_soa, lane, blend);
                let mut out = blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants);
                for c in 0..4 {
                    if (write_mask & (1 << c)) == 0 {
                        out[c] = dst[c];
                    }
                }
                write_rt_const::<FMT>(dst_ptr, out);
            }
        }
    }
}

#[inline]
fn write_mask_a2b10_bits(write_mask: u32) -> u32 {
    let mut m = 0u32;
    if write_mask & 1 != 0 {
        m |= 0x0000_03FF;
    }
    if write_mask & 2 != 0 {
        m |= 0x000F_FC00;
    }
    if write_mask & 4 != 0 {
        m |= 0x3FF0_0000;
    }
    if write_mask & 8 != 0 {
        m |= 0xC000_0000;
    }
    m
}

#[inline(always)]
fn rt_tile_a2b10g10r10_opaque_simd<S: Simd, const FULL: bool, const MASKED: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
    bit_mask: u32,
) {
    let c1023 = S::f32s::splat(simd, 1023.0);
    let c3 = S::f32s::splat(simd, 3.0);
    let half = S::f32s::splat(simd, 0.5);
    let bm = S::u32s::splat(simd, bit_mask);
    let nbm = S::u32s::splat(simd, !bit_mask);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let r = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let g = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            );
            let b = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            );
            let a = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            let ri = round_nonneg_to_u32_simd::<S>(simd, r * c1023, half);
            let gi = round_nonneg_to_u32_simd::<S>(simd, g * c1023, half);
            let bi = round_nonneg_to_u32_simd::<S>(simd, b * c1023, half);
            let ai = round_nonneg_to_u32_simd::<S>(simd, a * c3, half);
            let packed = (ri | (gi << 10)) | ((bi << 20) | (ai << 30));
            if MASKED {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let merged = (packed & bm) | (d & nbm);
                if FULL || mc == chunk_bits {
                    merged.store_slice(&mut tile.0[lane..lane + w]);
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    lm.select(merged, d)
                        .store_slice(&mut tile.0[lane..lane + w]);
                }
            } else if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_a2b10g10r10_blend_simd<S: Simd, const MODE: u8, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let one = S::f32s::splat(simd, 1.0);
    let c1023 = S::f32s::splat(simd, 1023.0);
    let c3 = S::f32s::splat(simd, 3.0);
    let inv1023 = S::f32s::splat(simd, 1.0 / 1023.0);
    let inv3 = S::f32s::splat(simd, 1.0 / 3.0);
    let half = S::f32s::splat(simd, 0.5);
    let m3ff = S::u32s::splat(simd, 0x3FF);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
            let sg = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
            );
            let sb = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
            );
            let sa = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dr = S::f32s::float_from((d & m3ff).bitcast::<S::i32s>()) * inv1023;
            let dg = S::f32s::float_from(((d >> 10) & m3ff).bitcast::<S::i32s>()) * inv1023;
            let db = S::f32s::float_from(((d >> 20) & m3ff).bitcast::<S::i32s>()) * inv1023;
            let da = S::f32s::float_from((d >> 30).bitcast::<S::i32s>()) * inv3;

            let (or_, og, ob, oa) = match MODE {
                MODE_ALPHA_OVER => {
                    let inv_sa = one - sa;
                    (
                        sr.mul_add(sa, dr * inv_sa),
                        sg.mul_add(sa, dg * inv_sa),
                        sb.mul_add(sa, db * inv_sa),
                        da.mul_add(inv_sa, sa),
                    )
                }
                MODE_ALPHA_OVER_SAME => {
                    let inv_sa = one - sa;
                    (
                        sr.mul_add(sa, dr * inv_sa),
                        sg.mul_add(sa, dg * inv_sa),
                        sb.mul_add(sa, db * inv_sa),
                        sa.mul_add(sa, da * inv_sa),
                    )
                }
                MODE_ALPHA_OVER_RGB => {
                    let inv_sa = one - sa;
                    (
                        sr.mul_add(sa, dr * inv_sa),
                        sg.mul_add(sa, dg * inv_sa),
                        sb.mul_add(sa, db * inv_sa),
                        da,
                    )
                }
                MODE_PREMUL_OVER => {
                    let inv_sa = one - sa;
                    (
                        dr.mul_add(inv_sa, sr),
                        dg.mul_add(inv_sa, sg),
                        db.mul_add(inv_sa, sb),
                        da.mul_add(inv_sa, sa),
                    )
                }
                _ => (sr + dr, sg + dg, sb + db, sa + da),
            };
            let ri = round_nonneg_to_u32_simd::<S>(simd, clamp_unit_f32(simd, or_) * c1023, half);
            let gi = round_nonneg_to_u32_simd::<S>(simd, clamp_unit_f32(simd, og) * c1023, half);
            let bi = round_nonneg_to_u32_simd::<S>(simd, clamp_unit_f32(simd, ob) * c1023, half);
            let ai = if MODE == MODE_ALPHA_OVER_RGB {
                d >> 30
            } else {
                round_nonneg_to_u32_simd::<S>(simd, clamp_unit_f32(simd, oa) * c3, half)
            };
            let packed = (ri | (gi << 10)) | ((bi << 20) | (ai << 30));
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_a2b10g10r10_opaque_fast<const FULL: bool, const MASKED: bool>(
        tile: &mut TileU32,
        surviving_mask: u64,
        soa: &[f32; 256],
        bit_mask: u32,
    ) => rt_tile_a2b10g10r10_opaque_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_a2b10g10r10_blend_fast<const MODE: u8, const FULL: bool>(
        tile: &mut TileU32,
        surviving_mask: u64,
        soa: &[f32; 256],
    ) => rt_tile_a2b10g10r10_blend_simd
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_a2b10g10r10(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    const FMT: u32 = sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    if quad_base == 0 {
        let eff_mask = if interior {
            surviving_mask
        } else {
            surviving_mask & tile_bounds_zmask(tile_px_x, tile_px_y, width, height)
        };
        if eff_mask == 0 {
            return;
        }
        if eff_mask == u64::MAX {
            match mode {
                MODE_OPAQUE_FULL => {
                    rt_tile_a2b10g10r10_opaque_fast::<true, false>(tile, eff_mask, soa, 0);
                    return;
                }
                MODE_OPAQUE_MASKED => {
                    let bm = write_mask_a2b10_bits(blend.write_mask);
                    if bm != 0 {
                        rt_tile_a2b10g10r10_opaque_fast::<true, true>(tile, eff_mask, soa, bm);
                    }
                    return;
                }
                MODE_ALPHA_OVER => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER_SAME => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER_SAME, true>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                MODE_ALPHA_OVER_RGB => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER_RGB, true>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                MODE_PREMUL_OVER => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_PREMUL_OVER, true>(tile, eff_mask, soa);
                    return;
                }
                MODE_ADDITIVE => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_ADDITIVE, true>(tile, eff_mask, soa);
                    return;
                }
                _ => {}
            }
        } else {
            match mode {
                MODE_OPAQUE_FULL => {
                    rt_tile_a2b10g10r10_opaque_fast::<false, false>(tile, eff_mask, soa, 0);
                    return;
                }
                MODE_OPAQUE_MASKED => {
                    let bm = write_mask_a2b10_bits(blend.write_mask);
                    if bm != 0 {
                        rt_tile_a2b10g10r10_opaque_fast::<false, true>(tile, eff_mask, soa, bm);
                    }
                    return;
                }
                MODE_ALPHA_OVER => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_ALPHA_OVER_SAME => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER_SAME, false>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                MODE_ALPHA_OVER_RGB => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER_RGB, false>(
                        tile, eff_mask, soa,
                    );
                    return;
                }
                MODE_PREMUL_OVER => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_PREMUL_OVER, false>(tile, eff_mask, soa);
                    return;
                }
                MODE_ADDITIVE => {
                    rt_tile_a2b10g10r10_blend_fast::<MODE_ADDITIVE, false>(tile, eff_mask, soa);
                    return;
                }
                _ => {}
            }
        }
    }

    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let dst_ptr = (&mut tile.0[tlane] as *mut u32) as *mut u8;
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        match mode {
            MODE_OPAQUE_FULL => write_rt_const::<FMT>(dst_ptr, src),
            MODE_OPAQUE_MASKED => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let out = [
                    if (write_mask & 1) != 0 {
                        src[0]
                    } else {
                        dst[0]
                    },
                    if (write_mask & 2) != 0 {
                        src[1]
                    } else {
                        dst[1]
                    },
                    if (write_mask & 4) != 0 {
                        src[2]
                    } else {
                        dst[2]
                    },
                    if (write_mask & 8) != 0 {
                        src[3]
                    } else {
                        dst[3]
                    },
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ALPHA_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ALPHA_OVER_SAME => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa * sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ALPHA_OVER_RGB => {
                if src[3] > 0.0 {
                    let prev = tile.0[tlane];
                    let sa = clamp_unit_scalar(src[3]);
                    let inv_sa = 1.0 - sa;
                    let sr = clamp_unit_scalar(src[0]);
                    let sg = clamp_unit_scalar(src[1]);
                    let sb = clamp_unit_scalar(src[2]);
                    let dr = (prev & 0x3FF) as f32 * (1.0 / 1023.0);
                    let dg = ((prev >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                    let db = ((prev >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                    let ri = (clamp_unit_scalar(sr * sa + dr * inv_sa) * 1023.0).round() as u32;
                    let gi = (clamp_unit_scalar(sg * sa + dg * inv_sa) * 1023.0).round() as u32;
                    let bi = (clamp_unit_scalar(sb * sa + db * inv_sa) * 1023.0).round() as u32;
                    tile.0[tlane] = (prev & 0xC000_0000) | ri | (gi << 10) | (bi << 20);
                }
            }
            MODE_PREMUL_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let inv_sa = 1.0 - src[3];
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] + dst[0] * inv_sa,
                        src[1] + dst[1] * inv_sa,
                        src[2] + dst[2] * inv_sa,
                        src[3] + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ADDITIVE => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] + dst[0],
                        src[1] + dst[1],
                        src[2] + dst[2],
                        src[3] + dst[3],
                    ],
                );
            }
            MODE_LOGIC_OP => {
                apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask);
            }
            _ => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let src1 = load_src1_lane(src1_soa, lane, blend);
                let mut out = blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants);
                for c in 0..4 {
                    if (write_mask & (1 << c)) == 0 {
                        out[c] = dst[c];
                    }
                }
                write_rt_const::<FMT>(dst_ptr, out);
            }
        }
    }
}

/// Write a fragment wave directly into an L1-resident quad-linear 8×8 `TileU32`.
/// Uses AVX2 0.16 fixed-point blending for linear UNORM8 targets and linear FP for sRGB.
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(test)]
pub unsafe fn write_rt_tile_u32(
    tile: &mut TileU32,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op_enable: bool,
    logic_op: sys::VkLogicOp,
) {
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    match format {
        sys::VK_FORMAT_B8G8R8A8_UNORM => write_rt_tile_unorm8::<true>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            write_rt_tile_srgb::<{ sys::VK_FORMAT_R8G8B8A8_SRGB }>(
                tile,
                tile_px_x,
                tile_px_y,
                width,
                height,
                interior,
                quad_base,
                surviving_mask,
                soa,
                core::ptr::null(),
                blend,
                blend_constants,
                mode,
                logic_op,
            )
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => write_rt_tile_srgb::<{ sys::VK_FORMAT_B8G8R8A8_SRGB }>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => write_rt_tile_a2b10g10r10(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        _ => write_rt_tile_unorm8::<false>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
    }
}

// ============================================================================
// Monomorphized Unified-Tile Color ROP Backend (`RtTileFn`: 1B/2B/4B/8B/16B)
// ============================================================================

/// Pre-resolved per-draw Color RT ROP operating directly on an L1/L2-resident quad-linear
/// 8×8 tile (`tile_ptr`: `64 * bpp` bytes, 64B aligned) inside `SuperTileCache`.
pub type RtTileFn = unsafe fn(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
);

// ============================================================================
// Portable Bit-Exact IEEE-754 f16 <-> f32 SIMD Helpers (Zero core::arch)
// ============================================================================

/// Portable native-width IEEE-754 half-float (`u16` zero-extended in `S::u32s`) to `f32`
/// conversion, bit-exact with `vrooom_vk::f16_to_f32_bits` across all 65,536 `u16` bit patterns.
#[inline(always)]
pub(crate) fn f16_to_f32_simd<S: Simd>(simd: S, h: S::u32s) -> S::f32s {
    let sign = (h & S::u32s::splat(simd, 0x8000)) << 16;
    let abs_u = h & S::u32s::splat(simd, 0x7FFF);
    let abs_i = abs_u.bitcast::<S::i32s>();
    let bias = S::u32s::splat(simd, 0x3800_0000);
    let norm = (abs_u << 13) + bias;
    let is_inf_nan = abs_i.simd_ge(S::i32s::splat(simd, 0x7C00));
    let non_sub = is_inf_nan.select(norm + bias, norm);
    let sub_scale = S::f32s::splat(simd, f32::from_bits(0x3380_0000)); // 2^-24
    let sub_bits = (S::f32s::float_from(abs_i) * sub_scale).bitcast::<S::u32s>();
    let is_zero_sub = abs_i.simd_lt(S::i32s::splat(simd, 0x0400));
    (sign | is_zero_sub.select(sub_bits, non_sub)).bitcast::<S::f32s>()
}

/// Portable native-width IEEE-754 `f32` to half-float (round-to-nearest-even, returned in
/// low 16 bits of `S::u32s`), bit-exact with `vrooom_vk::f32_to_f16_bits`.
#[inline(always)]
pub(crate) fn f32_to_f16_rte_simd<S: Simd>(simd: S, v: S::f32s) -> S::u32s {
    let bits = v.bitcast::<S::u32s>();
    let sign = (bits >> 16) & S::u32s::splat(simd, 0x8000);
    let abs_u = bits & S::u32s::splat(simd, 0x7FFF_FFFF);
    let abs_i = abs_u.bitcast::<S::i32s>();

    // Normal range: |v| >= 2^-14 (0x3880_0000).
    let norm_raw = abs_u - S::u32s::splat(simd, 0x3800_0000);
    let round_bias = S::u32s::splat(simd, 0x0FFF) + ((norm_raw >> 13) & S::u32s::splat(simd, 1));
    let norm_h = (norm_raw + round_bias) >> 13;

    // Subnormal / zero range: |v| < 2^-14 -> adding 0.5 (ULP = 2^-24) performs exact RTE!
    let magic_bits = S::u32s::splat(simd, 0x3F00_0000);
    let sub_h = (abs_u.bitcast::<S::f32s>() + magic_bits.bitcast::<S::f32s>()).bitcast::<S::u32s>()
        - magic_bits;

    let is_sub = abs_i.simd_lt(S::i32s::splat(simd, 0x3880_0000));
    let is_ovf = abs_i.simd_ge(S::i32s::splat(simd, 0x4780_0000));
    let is_nan = abs_i.simd_gt(S::i32s::splat(simd, 0x7F80_0000));

    let nan_h = S::u32s::splat(simd, 0x7E00) | ((abs_u >> 13) & S::u32s::splat(simd, 0x03FF));
    let inf_h = S::u32s::splat(simd, 0x7C00);

    let finite_h = is_sub.select(sub_h, norm_h);
    let mag_h = is_nan.select(nan_h, is_ovf.select(inf_h, finite_h));
    sign | mag_h
}

// ============================================================================
// Native-Width SIMD Tile ROPs: RGBA32F, RGBA16F, R8_UNORM / A8_UNORM
// ============================================================================

#[inline(always)]
unsafe fn store_rgba32f_soa_chunk<S: Simd>(
    dst_bytes: &mut [u8],
    r: S::f32s,
    g: S::f32s,
    b: S::f32s,
    a: S::f32s,
) {
    let wb = S::f32s::LEN * 4;
    let (rg_lo, rg_hi) = r.interleave(g);
    let (ba_lo, ba_hi) = b.interleave(a);
    let (p0, p1) = rg_lo
        .bitcast::<S::u64s>()
        .interleave(ba_lo.bitcast::<S::u64s>());
    let (p2, p3) = rg_hi
        .bitcast::<S::u64s>()
        .interleave(ba_hi.bitcast::<S::u64s>());
    p0.bitcast::<S::u8s>().store_slice(&mut dst_bytes[0..wb]);
    p1.bitcast::<S::u8s>()
        .store_slice(&mut dst_bytes[wb..2 * wb]);
    p2.bitcast::<S::u8s>()
        .store_slice(&mut dst_bytes[2 * wb..3 * wb]);
    p3.bitcast::<S::u8s>()
        .store_slice(&mut dst_bytes[3 * wb..4 * wb]);
}

#[inline(always)]
unsafe fn load_rgba32f_soa_chunk<S: Simd>(
    simd: S,
    src_bytes: &[u8],
) -> (S::f32s, S::f32s, S::f32s, S::f32s) {
    let wb = S::f32s::LEN * 4;
    let p0 = S::u8s::from_slice(simd, &src_bytes[0..wb]).bitcast::<S::u64s>();
    let p1 = S::u8s::from_slice(simd, &src_bytes[wb..2 * wb]).bitcast::<S::u64s>();
    let p2 = S::u8s::from_slice(simd, &src_bytes[2 * wb..3 * wb]).bitcast::<S::u64s>();
    let p3 = S::u8s::from_slice(simd, &src_bytes[3 * wb..4 * wb]).bitcast::<S::u64s>();
    let (rg_lo, ba_lo) = p0.deinterleave(p1);
    let (rg_hi, ba_hi) = p2.deinterleave(p3);
    let (r, g) = rg_lo
        .bitcast::<S::f32s>()
        .deinterleave(rg_hi.bitcast::<S::f32s>());
    let (b, a) = ba_lo
        .bitcast::<S::f32s>()
        .deinterleave(ba_hi.bitcast::<S::f32s>());
    (r, g, b, a)
}

#[inline(always)]
unsafe fn rt_tile_rgba32f_simd<S: Simd, const MODE: u8, const FULL: bool>(
    simd: S,
    tile_ptr: *mut u8,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let dst = core::slice::from_raw_parts_mut(tile_ptr, 64 * 16);
    let one = S::f32s::splat(simd, 1.0);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = S::f32s::from_slice(simd, &soa[lane..lane + w]);
            let sg = S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]);
            let sb = S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]);
            let sa = S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]);
            let dslice = &mut dst[lane * 16..lane * 16 + w * 16];
            if MODE == MODE_OPAQUE_FULL {
                if FULL || mc == chunk_bits {
                    store_rgba32f_soa_chunk::<S>(dslice, sr, sg, sb, sa);
                } else {
                    let (dr, dg, db, da) = load_rgba32f_soa_chunk(simd, dslice);
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    store_rgba32f_soa_chunk::<S>(
                        dslice,
                        lm.select(sr, dr),
                        lm.select(sg, dg),
                        lm.select(sb, db),
                        lm.select(sa, da),
                    );
                }
            } else {
                let (dr, dg, db, da) = load_rgba32f_soa_chunk(simd, dslice);
                let (or_, og, ob, oa) = match MODE {
                    MODE_ALPHA_OVER => {
                        let inv_sa = one - sa;
                        (
                            sr * sa + dr * inv_sa,
                            sg * sa + dg * inv_sa,
                            sb * sa + db * inv_sa,
                            sa + da * inv_sa,
                        )
                    }
                    MODE_PREMUL_OVER => {
                        let inv_sa = one - sa;
                        (
                            sr + dr * inv_sa,
                            sg + dg * inv_sa,
                            sb + db * inv_sa,
                            sa + da * inv_sa,
                        )
                    }
                    _ => (sr + dr, sg + dg, sb + db, sa + da),
                };
                if FULL || mc == chunk_bits {
                    store_rgba32f_soa_chunk::<S>(dslice, or_, og, ob, oa);
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    store_rgba32f_soa_chunk::<S>(
                        dslice,
                        lm.select(or_, dr),
                        lm.select(og, dg),
                        lm.select(ob, db),
                        lm.select(oa, da),
                    );
                }
            }
        }
        lane += w;
    }
}

#[inline(always)]
unsafe fn rt_tile_rgba16f_simd<S: Simd, const MODE: u8, const FULL: bool>(
    simd: S,
    tile_ptr: *mut u8,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let dst = core::slice::from_raw_parts_mut(tile_ptr, 64 * 8);
    let one = S::f32s::splat(simd, 1.0);
    let m16 = S::u32s::splat(simd, 0xFFFF);
    let w = S::f32s::LEN;
    let wb = w * 4;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sr = S::f32s::from_slice(simd, &soa[lane..lane + w]);
            let sg = S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]);
            let sb = S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]);
            let sa = S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]);
            let dslice = &mut dst[lane * 8..lane * 8 + w * 8];
            if MODE == MODE_OPAQUE_FULL {
                let rg = f32_to_f16_rte_simd(simd, sr) | (f32_to_f16_rte_simd(simd, sg) << 16);
                let ba = f32_to_f16_rte_simd(simd, sb) | (f32_to_f16_rte_simd(simd, sa) << 16);
                if FULL || mc == chunk_bits {
                    let (lo, hi) = rg.interleave(ba);
                    lo.bitcast::<S::u8s>().store_slice(&mut dslice[0..wb]);
                    hi.bitcast::<S::u8s>().store_slice(&mut dslice[wb..2 * wb]);
                } else {
                    let d_lo = S::u8s::from_slice(simd, &dslice[0..wb]).bitcast::<S::u32s>();
                    let d_hi = S::u8s::from_slice(simd, &dslice[wb..2 * wb]).bitcast::<S::u32s>();
                    let (old_rg, old_ba) = d_lo.deinterleave(d_hi);
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    let (lo, hi) = lm.select(rg, old_rg).interleave(lm.select(ba, old_ba));
                    lo.bitcast::<S::u8s>().store_slice(&mut dslice[0..wb]);
                    hi.bitcast::<S::u8s>().store_slice(&mut dslice[wb..2 * wb]);
                }
            } else {
                let d_lo = S::u8s::from_slice(simd, &dslice[0..wb]).bitcast::<S::u32s>();
                let d_hi = S::u8s::from_slice(simd, &dslice[wb..2 * wb]).bitcast::<S::u32s>();
                let (old_rg, old_ba) = d_lo.deinterleave(d_hi);
                let dr = f16_to_f32_simd(simd, old_rg & m16);
                let dg = f16_to_f32_simd(simd, old_rg >> 16);
                let db = f16_to_f32_simd(simd, old_ba & m16);
                let da = f16_to_f32_simd(simd, old_ba >> 16);
                let (or_, og, ob, oa) = match MODE {
                    MODE_ALPHA_OVER => {
                        let inv_sa = one - sa;
                        (
                            sr * sa + dr * inv_sa,
                            sg * sa + dg * inv_sa,
                            sb * sa + db * inv_sa,
                            sa + da * inv_sa,
                        )
                    }
                    MODE_PREMUL_OVER => {
                        let inv_sa = one - sa;
                        (
                            sr + dr * inv_sa,
                            sg + dg * inv_sa,
                            sb + db * inv_sa,
                            sa + da * inv_sa,
                        )
                    }
                    _ => (sr + dr, sg + dg, sb + db, sa + da),
                };
                let rg = f32_to_f16_rte_simd(simd, or_) | (f32_to_f16_rte_simd(simd, og) << 16);
                let ba = f32_to_f16_rte_simd(simd, ob) | (f32_to_f16_rte_simd(simd, oa) << 16);
                let (lo, hi) = if FULL || mc == chunk_bits {
                    rg.interleave(ba)
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    lm.select(rg, old_rg).interleave(lm.select(ba, old_ba))
                };
                lo.bitcast::<S::u8s>().store_slice(&mut dslice[0..wb]);
                hi.bitcast::<S::u8s>().store_slice(&mut dslice[wb..2 * wb]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
unsafe fn rt_tile_u8_1ch_simd<S: Simd, const IS_ALPHA: bool, const MODE: u8, const FULL: bool>(
    simd: S,
    tile_ptr: *mut u8,
    surviving_mask: u64,
    soa: &[f32; 256],
) {
    let dst = core::slice::from_raw_parts_mut(tile_ptr, 64);
    let c255 = S::f32s::splat(simd, 255.0);
    let inv255 = S::f32s::splat(simd, 1.0 / 255.0);
    let one = S::f32s::splat(simd, 1.0);
    let half = S::f32s::splat(simd, 0.5);
    let ch_off = if IS_ALPHA { 192usize } else { 0usize };
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let sc = clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[ch_off + lane..ch_off + lane + w]),
            );
            let out_u32 = if MODE == MODE_OPAQUE_FULL {
                round_nonneg_to_u32_simd::<S>(simd, sc * c255, half)
            } else {
                let mut d_arr = [0i32; 16];
                for i in 0..w {
                    d_arr[i] = dst[lane + i] as i32;
                }
                let dc = S::f32s::float_from(S::i32s::from_slice(simd, &d_arr[..w])) * inv255;
                let sa = if IS_ALPHA {
                    sc
                } else {
                    clamp_unit_f32(
                        simd,
                        S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
                    )
                };
                let oc = match MODE {
                    MODE_ALPHA_OVER => {
                        let inv_sa = one - sa;
                        if IS_ALPHA {
                            sa + dc * inv_sa
                        } else {
                            sc * sa + dc * inv_sa
                        }
                    }
                    MODE_PREMUL_OVER => sc + dc * (one - sa),
                    _ => sc + dc,
                };
                round_nonneg_to_u32_simd::<S>(simd, clamp_unit_f32(simd, oc) * c255, half)
            };
            let mut out_arr = [0u32; 16];
            out_u32.store_slice(&mut out_arr[..w]);
            if FULL || mc == chunk_bits {
                for i in 0..w {
                    dst[lane + i] = out_arr[i] as u8;
                }
            } else {
                for i in 0..w {
                    if ((mc >> i) & 1) != 0 {
                        dst[lane + i] = out_arr[i] as u8;
                    }
                }
            }
        }
        lane += w;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_rgba32f_fast<const MODE: u8, const FULL: bool>(
        tile_ptr: *mut u8,
        surviving_mask: u64,
        soa: &[f32; 256],
    ) => rt_tile_rgba32f_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_rgba16f_fast<const MODE: u8, const FULL: bool>(
        tile_ptr: *mut u8,
        surviving_mask: u64,
        soa: &[f32; 256],
    ) => rt_tile_rgba16f_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_u8_1ch_fast<const IS_ALPHA: bool, const MODE: u8, const FULL: bool>(
        tile_ptr: *mut u8,
        surviving_mask: u64,
        soa: &[f32; 256],
    ) => rt_tile_u8_1ch_simd
}

// ============================================================================
// Direct Solid-Color & Fused Passthrough-Varying (Gouraud) Native-SIMD Tile ROPs
// ============================================================================

const fn build_z_lane_f32_offsets() -> ([f32; 64], [f32; 64]) {
    let mut dx = [0.0f32; 64];
    let mut dy = [0.0f32; 64];
    let mut q = 0usize;
    while q < 16 {
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[q];
        let base = q * 4;
        dx[base] = qx as f32;
        dy[base] = qy as f32;
        dx[base + 1] = (qx + 1) as f32;
        dy[base + 1] = qy as f32;
        dx[base + 2] = qx as f32;
        dy[base + 2] = (qy + 1) as f32;
        dx[base + 3] = (qx + 1) as f32;
        dy[base + 3] = (qy + 1) as f32;
        q += 1;
    }
    (dx, dy)
}

const Z_LANE_F32_XY: ([f32; 64], [f32; 64]) = build_z_lane_f32_offsets();
const Z_LANE_F32_DX: [f32; 64] = Z_LANE_F32_XY.0;
const Z_LANE_F32_DY: [f32; 64] = Z_LANE_F32_XY.1;

/// Triangle-constant plane equation for fused passthrough-varying (`outColor = vCol`)
/// fragment interpolation + native-width SIMD tile ROP bypass.
#[derive(Copy, Clone, Debug)]
pub struct GouraudPlane {
    pub x0: f32,
    pub y0: f32,
    pub db1_dx: f32,
    pub db1_dy: f32,
    pub db2_dx: f32,
    pub db2_dy: f32,
    pub q0: f32,
    pub q1: f32,
    pub q2: f32,
    pub is_affine: bool,
    /// Per-channel `[v0, dv10, dv20]` (for flat/constant channels, `dv10 == 0 && dv20 == 0`).
    pub ch: [[f32; 3]; 4],
    /// Bitmask of channels (0..4) using `NoPerspective` interpolation.
    pub nopersp_mask: u8,
}

#[inline(always)]
fn rt_tile_solid_opaque_u32_simd<S: Simd, const FULL: bool, const MASKED: bool>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    packed_px: u32,
    bit_mask: u32,
) {
    let px_v = S::u32s::splat(simd, packed_px);
    let bm = S::u32s::splat(simd, bit_mask);
    let nbm = S::u32s::splat(simd, !bit_mask);
    let px_masked = px_v & bm;
    let w = S::u32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            if MASKED {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let merged = px_masked | (d & nbm);
                if FULL || mc == chunk_bits {
                    merged.store_slice(&mut tile.0[lane..lane + w]);
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    lm.select(merged, d)
                        .store_slice(&mut tile.0[lane..lane + w]);
                }
            } else if FULL || mc == chunk_bits {
                px_v.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(px_v, d).store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_solid_blend_unorm8_simd<
    S: Simd,
    const IS_BGRA: bool,
    const MODE: u8,
    const FULL: bool,
>(
    simd: S,
    tile: &mut TileU32,
    surviving_mask: u64,
    rgba: [f32; 4],
) {
    let sr_s = clamp_unit_scalar(rgba[0]);
    let sg_s = clamp_unit_scalar(rgba[1]);
    let sb_s = clamp_unit_scalar(rgba[2]);
    let sa_s = clamp_unit_scalar(rgba[3]);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    if MODE == MODE_ADDITIVE {
        let px = pack_unorm8_rgba_u32::<IS_BGRA>(
            f32_to_u8_unorm(sr_s) as u32,
            f32_to_u8_unorm(sg_s) as u32,
            f32_to_u8_unorm(sb_s) as u32,
            f32_to_u8_unorm(sa_s) as u32,
        );
        let src_p = S::u32s::splat(simd, px).bitcast::<S::u8s>();
        let mut lane = 0usize;
        while lane < 64 {
            let mc = if FULL {
                chunk_bits
            } else {
                (surviving_mask >> lane) & chunk_bits
            };
            if FULL || mc != 0 {
                let dst_u = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                let packed = src_p
                    .saturating_add(dst_u.bitcast::<S::u8s>())
                    .bitcast::<S::u32s>();
                if FULL || mc == chunk_bits {
                    packed.store_slice(&mut tile.0[lane..lane + w]);
                } else {
                    let lm = S::mask32s::from_bitmask(simd, mc);
                    lm.select(packed, dst_u)
                        .store_slice(&mut tile.0[lane..lane + w]);
                }
            }
            lane += w;
        }
        return;
    }

    let inv_a = S::f32s::splat(simd, 1.0 - sa_s);
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let (add_r, add_g, add_b, add_a) = match MODE {
        MODE_ALPHA_OVER | MODE_ALPHA_OVER_SAME | MODE_ALPHA_OVER_RGB => {
            let sa255 = sa_s * 255.0;
            let a_term = if MODE == MODE_ALPHA_OVER_SAME {
                sa_s * sa255 + 0.5
            } else {
                sa255 + 0.5
            };
            (
                S::f32s::splat(simd, sr_s * sa255 + 0.5),
                S::f32s::splat(simd, sg_s * sa255 + 0.5),
                S::f32s::splat(simd, sb_s * sa255 + 0.5),
                S::f32s::splat(simd, a_term),
            )
        }
        MODE_PREMUL_OVER => (
            S::f32s::splat(simd, sr_s * 255.0 + 0.5),
            S::f32s::splat(simd, sg_s * 255.0 + 0.5),
            S::f32s::splat(simd, sb_s * 255.0 + 0.5),
            S::f32s::splat(simd, sa_s * 255.0 + 0.5),
        ),
        _ => {
            // MODE_MODULATE / MODE_MODULATE_2X
            let scale = if MODE == MODE_MODULATE_2X { 2.0 } else { 1.0 };
            (
                S::f32s::splat(simd, sr_s * scale),
                S::f32s::splat(simd, sg_s * scale),
                S::f32s::splat(simd, sb_s * scale),
                S::f32s::splat(simd, sa_s * scale),
            )
        }
    };

    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
            let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
            let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
            let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
            let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };
            let (ri, gi, bi, ai) = match MODE {
                MODE_MODULATE | MODE_MODULATE_2X => {
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
                    (
                        S::i32s::truncate_from(add_r.mul_add(dr, half).min(c255_5))
                            .bitcast::<S::u32s>(),
                        S::i32s::truncate_from(add_g.mul_add(dg, half).min(c255_5))
                            .bitcast::<S::u32s>(),
                        S::i32s::truncate_from(add_b.mul_add(db, half).min(c255_5))
                            .bitcast::<S::u32s>(),
                        S::i32s::truncate_from(add_a.mul_add(da, half).min(c255_5))
                            .bitcast::<S::u32s>(),
                    )
                }
                MODE_ALPHA_OVER_RGB => (
                    S::i32s::truncate_from(dr.mul_add(inv_a, add_r).min(c255_5))
                        .bitcast::<S::u32s>(),
                    S::i32s::truncate_from(dg.mul_add(inv_a, add_g).min(c255_5))
                        .bitcast::<S::u32s>(),
                    S::i32s::truncate_from(db.mul_add(inv_a, add_b).min(c255_5))
                        .bitcast::<S::u32s>(),
                    d >> 24,
                ),
                _ => {
                    let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
                    (
                        S::i32s::truncate_from(dr.mul_add(inv_a, add_r).min(c255_5))
                            .bitcast::<S::u32s>(),
                        S::i32s::truncate_from(dg.mul_add(inv_a, add_g).min(c255_5))
                            .bitcast::<S::u32s>(),
                        S::i32s::truncate_from(db.mul_add(inv_a, add_b).min(c255_5))
                            .bitcast::<S::u32s>(),
                        S::i32s::truncate_from(da.mul_add(inv_a, add_a).min(c255_5))
                            .bitcast::<S::u32s>(),
                    )
                }
            };
            let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
            if FULL || mc == chunk_bits {
                packed.store_slice(&mut tile.0[lane..lane + w]);
            } else {
                let lm = S::mask32s::from_bitmask(simd, mc);
                lm.select(packed, d)
                    .store_slice(&mut tile.0[lane..lane + w]);
            }
        }
        lane += w;
    }
}

#[inline(always)]
fn eval_gouraud_channel<S: Simd>(
    simd: S,
    ch: [f32; 3],
    b1: S::f32s,
    b2: S::f32s,
    pi: S::f32s,
    pj: S::f32s,
    nopersp: bool,
) -> S::f32s {
    if ch[1] == 0.0 && ch[2] == 0.0 {
        S::f32s::splat(simd, ch[0])
    } else if nopersp {
        b2.mul_add(
            S::f32s::splat(simd, ch[2]),
            b1.mul_add(S::f32s::splat(simd, ch[1]), S::f32s::splat(simd, ch[0])),
        )
    } else {
        pj.mul_add(
            S::f32s::splat(simd, ch[2]),
            pi.mul_add(S::f32s::splat(simd, ch[1]), S::f32s::splat(simd, ch[0])),
        )
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rt_tile_gouraud_unorm8_simd<S: Simd, const IS_BGRA: bool, const MODE: u8, const FULL: bool>(
    simd: S,
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    surviving_mask: u64,
    plane: &GouraudPlane,
    byte_mask: u32,
) {
    let dx_org_v = S::f32s::splat(simd, ((tile_px_x as f32) + 0.5) - plane.x0);
    let dy_org_v = S::f32s::splat(simd, ((tile_px_y as f32) + 0.5) - plane.y0);
    let db1_dx_v = S::f32s::splat(simd, plane.db1_dx);
    let db1_dy_v = S::f32s::splat(simd, plane.db1_dy);
    let db2_dx_v = S::f32s::splat(simd, plane.db2_dx);
    let db2_dy_v = S::f32s::splat(simd, plane.db2_dy);
    let q0_v = S::f32s::splat(simd, plane.q0);
    let q1_v = S::f32s::splat(simd, plane.q1);
    let q2_v = S::f32s::splat(simd, plane.q2);
    let dq10_v = S::f32s::splat(simd, plane.q1 - plane.q0);
    let dq20_v = S::f32s::splat(simd, plane.q2 - plane.q0);
    let eps_v = S::f32s::splat(simd, 1e-20);
    let one = S::f32s::splat(simd, 1.0);
    let c255 = S::f32s::splat(simd, 255.0);
    let c255_5 = S::f32s::splat(simd, 255.5);
    let half = S::f32s::splat(simd, 0.5);
    let ff = S::u32s::splat(simd, 0xFF);
    let bm = S::u32s::splat(simd, byte_mask);
    let nbm = S::u32s::splat(simd, !byte_mask);

    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let is_affine = plane.is_affine;
    let np = plane.nopersp_mask;
    let mut lane = 0usize;
    while lane < 64 {
        let mc = if FULL {
            chunk_bits
        } else {
            (surviving_mask >> lane) & chunk_bits
        };
        if FULL || mc != 0 {
            let lx = S::f32s::from_slice(simd, &Z_LANE_F32_DX[lane..lane + w]);
            let ly = S::f32s::from_slice(simd, &Z_LANE_F32_DY[lane..lane + w]);
            let dx = dx_org_v + lx;
            let dy = dy_org_v + ly;
            let b1 = dy.mul_add(db1_dy_v, dx * db1_dx_v);
            let b2 = dy.mul_add(db2_dy_v, dx * db2_dx_v);
            let (pi, pj) = if is_affine {
                (b1, b2)
            } else {
                let q = b2.mul_add(dq20_v, b1.mul_add(dq10_v, q0_v));
                let tiny = q.abs().simd_lt(eps_v);
                let inv_q = one / tiny.select(one, q);
                ((b1 * q1_v) * inv_q, (b2 * q2_v) * inv_q)
            };
            let sr = clamp_unit_f32(
                simd,
                eval_gouraud_channel(simd, plane.ch[0], b1, b2, pi, pj, (np & 1) != 0),
            );
            let sg = clamp_unit_f32(
                simd,
                eval_gouraud_channel(simd, plane.ch[1], b1, b2, pi, pj, (np & 2) != 0),
            );
            let sb = clamp_unit_f32(
                simd,
                eval_gouraud_channel(simd, plane.ch[2], b1, b2, pi, pj, (np & 4) != 0),
            );
            let sa = clamp_unit_f32(
                simd,
                eval_gouraud_channel(simd, plane.ch[3], b1, b2, pi, pj, (np & 8) != 0),
            );

            match MODE {
                MODE_OPAQUE_FULL => {
                    let ri = round_nonneg_to_u32_simd::<S>(simd, sr * c255, half);
                    let gi = round_nonneg_to_u32_simd::<S>(simd, sg * c255, half);
                    let bi = round_nonneg_to_u32_simd::<S>(simd, sb * c255, half);
                    let ai = round_nonneg_to_u32_simd::<S>(simd, sa * c255, half);
                    let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
                    if FULL || mc == chunk_bits {
                        packed.store_slice(&mut tile.0[lane..lane + w]);
                    } else {
                        let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                        let lm = S::mask32s::from_bitmask(simd, mc);
                        lm.select(packed, d)
                            .store_slice(&mut tile.0[lane..lane + w]);
                    }
                }
                MODE_OPAQUE_MASKED => {
                    let ri = round_nonneg_to_u32_simd::<S>(simd, sr * c255, half);
                    let gi = round_nonneg_to_u32_simd::<S>(simd, sg * c255, half);
                    let bi = round_nonneg_to_u32_simd::<S>(simd, sb * c255, half);
                    let ai = round_nonneg_to_u32_simd::<S>(simd, sa * c255, half);
                    let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
                    let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                    let merged = (packed & bm) | (d & nbm);
                    if FULL || mc == chunk_bits {
                        merged.store_slice(&mut tile.0[lane..lane + w]);
                    } else {
                        let lm = S::mask32s::from_bitmask(simd, mc);
                        lm.select(merged, d)
                            .store_slice(&mut tile.0[lane..lane + w]);
                    }
                }
                MODE_ADDITIVE => {
                    let ri = round_nonneg_to_u32_simd::<S>(simd, sr * c255, half);
                    let gi = round_nonneg_to_u32_simd::<S>(simd, sg * c255, half);
                    let bi = round_nonneg_to_u32_simd::<S>(simd, sb * c255, half);
                    let ai = round_nonneg_to_u32_simd::<S>(simd, sa * c255, half);
                    let src_p = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai).bitcast::<S::u8s>();
                    let dst_u = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                    let packed = src_p
                        .saturating_add(dst_u.bitcast::<S::u8s>())
                        .bitcast::<S::u32s>();
                    if FULL || mc == chunk_bits {
                        packed.store_slice(&mut tile.0[lane..lane + w]);
                    } else {
                        let lm = S::mask32s::from_bitmask(simd, mc);
                        lm.select(packed, dst_u)
                            .store_slice(&mut tile.0[lane..lane + w]);
                    }
                }
                _ => {
                    let d = S::u32s::from_slice(simd, &tile.0[lane..lane + w]);
                    let dc0 = S::f32s::float_from((d & ff).bitcast::<S::i32s>());
                    let dg = S::f32s::float_from(((d >> 8) & ff).bitcast::<S::i32s>());
                    let dc2 = S::f32s::float_from(((d >> 16) & ff).bitcast::<S::i32s>());
                    let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };
                    let (ri, gi, bi, ai) = match MODE {
                        MODE_ALPHA_OVER | MODE_ALPHA_OVER_SAME | MODE_ALPHA_OVER_RGB => {
                            let inv_a = one - sa;
                            let sa255 = sa * c255;
                            let or = sr.mul_add(sa255, dr.mul_add(inv_a, half)).min(c255_5);
                            let og = sg.mul_add(sa255, dg.mul_add(inv_a, half)).min(c255_5);
                            let ob = sb.mul_add(sa255, db.mul_add(inv_a, half)).min(c255_5);
                            let ai = if MODE == MODE_ALPHA_OVER_RGB {
                                d >> 24
                            } else {
                                let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
                                let oa = if MODE == MODE_ALPHA_OVER_SAME {
                                    sa.mul_add(sa255, da.mul_add(inv_a, half)).min(c255_5)
                                } else {
                                    da.mul_add(inv_a, sa255 + half).min(c255_5)
                                };
                                S::i32s::truncate_from(oa).bitcast::<S::u32s>()
                            };
                            (
                                S::i32s::truncate_from(or).bitcast::<S::u32s>(),
                                S::i32s::truncate_from(og).bitcast::<S::u32s>(),
                                S::i32s::truncate_from(ob).bitcast::<S::u32s>(),
                                ai,
                            )
                        }
                        MODE_PREMUL_OVER => {
                            let inv_a = one - sa;
                            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
                            (
                                S::i32s::truncate_from(
                                    sr.mul_add(c255, dr.mul_add(inv_a, half)).min(c255_5),
                                )
                                .bitcast::<S::u32s>(),
                                S::i32s::truncate_from(
                                    sg.mul_add(c255, dg.mul_add(inv_a, half)).min(c255_5),
                                )
                                .bitcast::<S::u32s>(),
                                S::i32s::truncate_from(
                                    sb.mul_add(c255, db.mul_add(inv_a, half)).min(c255_5),
                                )
                                .bitcast::<S::u32s>(),
                                S::i32s::truncate_from(
                                    sa.mul_add(c255, da.mul_add(inv_a, half)).min(c255_5),
                                )
                                .bitcast::<S::u32s>(),
                            )
                        }
                        _ => {
                            let scale = S::f32s::splat(
                                simd,
                                if MODE == MODE_MODULATE_2X { 2.0 } else { 1.0 },
                            );
                            let da = S::f32s::float_from((d >> 24).bitcast::<S::i32s>());
                            (
                                S::i32s::truncate_from((sr * scale).mul_add(dr, half).min(c255_5))
                                    .bitcast::<S::u32s>(),
                                S::i32s::truncate_from((sg * scale).mul_add(dg, half).min(c255_5))
                                    .bitcast::<S::u32s>(),
                                S::i32s::truncate_from((sb * scale).mul_add(db, half).min(c255_5))
                                    .bitcast::<S::u32s>(),
                                S::i32s::truncate_from((sa * scale).mul_add(da, half).min(c255_5))
                                    .bitcast::<S::u32s>(),
                            )
                        }
                    };
                    let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
                    if FULL || mc == chunk_bits {
                        packed.store_slice(&mut tile.0[lane..lane + w]);
                    } else {
                        let lm = S::mask32s::from_bitmask(simd, mc);
                        lm.select(packed, d)
                            .store_slice(&mut tile.0[lane..lane + w]);
                    }
                }
            }
        }
        lane += w;
    }
}

crate::define_simd_dispatch! {
    unsafe fn rt_tile_solid_opaque_u32_fast<const FULL: bool, const MASKED: bool>(
        tile: &mut TileU32,
        surviving_mask: u64,
        packed_px: u32,
        bit_mask: u32,
    ) => rt_tile_solid_opaque_u32_simd
}
crate::define_simd_dispatch! {
    unsafe fn rt_tile_solid_blend_unorm8_fast<const IS_BGRA: bool, const MODE: u8, const FULL: bool>(
        tile: &mut TileU32,
        surviving_mask: u64,
        rgba: [f32; 4],
    ) => rt_tile_solid_blend_unorm8_simd
}
crate::define_simd_dispatch! {
    #[allow(clippy::too_many_arguments)]
    unsafe fn rt_tile_gouraud_unorm8_fast<const IS_BGRA: bool, const MODE: u8, const FULL: bool>(
        tile: &mut TileU32,
        tile_px_x: i32,
        tile_px_y: i32,
        surviving_mask: u64,
        plane: &GouraudPlane,
        byte_mask: u32,
    ) => rt_tile_gouraud_unorm8_simd
}

/// Fast-path check for whether a solid-color draw produces a bit-exact no-op on a cached 32-bit
/// UNORM/sRGB/A2B10 target (allowing the caller to skip fetching and dirtying the tile).
#[inline]
pub fn is_noop_solid_color(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
    rgba: [f32; 4],
    alpha_to_one: bool,
) -> bool {
    if alpha_to_one || !is_cached_color_32_format(format) {
        return false;
    }
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    match mode {
        MODE_ALPHA_OVER | MODE_ALPHA_OVER_SAME | MODE_ALPHA_OVER_RGB => rgba[3] <= 0.0,
        MODE_PREMUL_OVER => rgba[0] <= 0.0 && rgba[1] <= 0.0 && rgba[2] <= 0.0 && rgba[3] <= 0.0,
        _ => false,
    }
}

/// Direct native-width SIMD solid-color tile ROP for `TileU32` formats (`RGBA8`/`BGRA8`
/// UNORM & sRGB, `A2B10G10R10_UNORM`), bypassing the fragment shader and 1 KiB color scratch.
/// Returns `true` if handled; returns `false` if the format/mode should fall back to general ROP.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn rt_tile_solid_u32(
    tile: &mut TileU32,
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    surviving_mask: u64,
    rgba: [f32; 4],
) -> bool {
    let eff_mask = if interior {
        surviving_mask
    } else {
        surviving_mask & tile_bounds_zmask(tile_px_x, tile_px_y, width, height)
    };
    if eff_mask == 0 {
        return true;
    }
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let full = eff_mask == u64::MAX;

    // Opaque full/masked path shared across all 5 TileU32 formats (1 scalar encode + wide splat).
    if mode == MODE_OPAQUE_FULL || mode == MODE_OPAQUE_MASKED {
        let (px, bit_mask) = match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => (
                pack_unorm8_rgba_u32::<false>(
                    f32_to_u8_unorm(rgba[0]) as u32,
                    f32_to_u8_unorm(rgba[1]) as u32,
                    f32_to_u8_unorm(rgba[2]) as u32,
                    f32_to_u8_unorm(rgba[3]) as u32,
                ),
                write_mask_byte_mask::<false>(blend.write_mask),
            ),
            sys::VK_FORMAT_B8G8R8A8_UNORM => (
                pack_unorm8_rgba_u32::<true>(
                    f32_to_u8_unorm(rgba[0]) as u32,
                    f32_to_u8_unorm(rgba[1]) as u32,
                    f32_to_u8_unorm(rgba[2]) as u32,
                    f32_to_u8_unorm(rgba[3]) as u32,
                ),
                write_mask_byte_mask::<true>(blend.write_mask),
            ),
            sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => (
                pack_unorm8_rgba_u32::<false>(
                    linear_to_srgb_u8(rgba[0]) as u32,
                    linear_to_srgb_u8(rgba[1]) as u32,
                    linear_to_srgb_u8(rgba[2]) as u32,
                    f32_to_u8_unorm(rgba[3]) as u32,
                ),
                write_mask_byte_mask::<false>(blend.write_mask),
            ),
            sys::VK_FORMAT_B8G8R8A8_SRGB => (
                pack_unorm8_rgba_u32::<true>(
                    linear_to_srgb_u8(rgba[0]) as u32,
                    linear_to_srgb_u8(rgba[1]) as u32,
                    linear_to_srgb_u8(rgba[2]) as u32,
                    f32_to_u8_unorm(rgba[3]) as u32,
                ),
                write_mask_byte_mask::<true>(blend.write_mask),
            ),
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                let r = (clamp_unit_scalar(rgba[0]) * 1023.0).round() as u32;
                let g = (clamp_unit_scalar(rgba[1]) * 1023.0).round() as u32;
                let b = (clamp_unit_scalar(rgba[2]) * 1023.0).round() as u32;
                let a = (clamp_unit_scalar(rgba[3]) * 3.0).round() as u32;
                (
                    (r | (g << 10)) | ((b << 20) | (a << 30)),
                    write_mask_a2b10_bits(blend.write_mask),
                )
            }
            _ => return false,
        };
        if mode == MODE_OPAQUE_FULL {
            if full {
                rt_tile_solid_opaque_u32_fast::<true, false>(tile, eff_mask, px, 0);
            } else {
                rt_tile_solid_opaque_u32_fast::<false, false>(tile, eff_mask, px, 0);
            }
        } else if bit_mask != 0 {
            if full {
                rt_tile_solid_opaque_u32_fast::<true, true>(tile, eff_mask, px, bit_mask);
            } else {
                rt_tile_solid_opaque_u32_fast::<false, true>(tile, eff_mask, px, bit_mask);
            }
        }
        return true;
    }

    // Blended UNORM8 solid-color fast path.
    let is_bgra = match format {
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => false,
        sys::VK_FORMAT_B8G8R8A8_UNORM => true,
        _ => return false,
    };
    macro_rules! dispatch_solid_blend {
        ($bgra:literal) => {
            match (mode, full) {
                (MODE_ALPHA_OVER, true) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_ALPHA_OVER, true>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_ALPHA_OVER, false) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_ALPHA_OVER, false>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_ALPHA_OVER_SAME, true) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_ALPHA_OVER_SAME, true>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_ALPHA_OVER_SAME, false) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_ALPHA_OVER_SAME, false>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_ALPHA_OVER_RGB, true) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_ALPHA_OVER_RGB, true>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_ALPHA_OVER_RGB, false) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_ALPHA_OVER_RGB, false>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_PREMUL_OVER, true) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_PREMUL_OVER, true>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_PREMUL_OVER, false) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_PREMUL_OVER, false>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_ADDITIVE, true) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_ADDITIVE, true>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_ADDITIVE, false) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_ADDITIVE, false>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_MODULATE, true) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_MODULATE, true>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_MODULATE, false) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_MODULATE, false>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_MODULATE_2X, true) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_MODULATE_2X, true>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                (MODE_MODULATE_2X, false) => {
                    rt_tile_solid_blend_unorm8_fast::<$bgra, MODE_MODULATE_2X, false>(
                        tile, eff_mask, rgba,
                    );
                    true
                }
                _ => false,
            }
        };
    }
    if is_bgra {
        dispatch_solid_blend!(true)
    } else {
        dispatch_solid_blend!(false)
    }
}

/// Fused native-width SIMD Gouraud (passthrough varying) interpolation + tile ROP bypass for
/// `RGBA8`/`BGRA8` UNORM `TileU32` targets. Returns `true` if handled.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn rt_tile_gouraud_u32(
    tile: &mut TileU32,
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    surviving_mask: u64,
    plane: &GouraudPlane,
) -> bool {
    let eff_mask = if interior {
        surviving_mask
    } else {
        surviving_mask & tile_bounds_zmask(tile_px_x, tile_px_y, width, height)
    };
    if eff_mask == 0 {
        return true;
    }
    let is_bgra = match format {
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => false,
        sys::VK_FORMAT_B8G8R8A8_UNORM => true,
        _ => return false,
    };
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let full = eff_mask == u64::MAX;
    let byte_mask = if mode == MODE_OPAQUE_MASKED {
        let bm = if is_bgra {
            write_mask_byte_mask::<true>(blend.write_mask)
        } else {
            write_mask_byte_mask::<false>(blend.write_mask)
        };
        if bm == 0 {
            return true;
        }
        bm
    } else {
        0
    };

    macro_rules! dispatch_gouraud {
        ($bgra:literal) => {
            match (mode, full) {
                (MODE_OPAQUE_FULL, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_OPAQUE_FULL, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_OPAQUE_FULL, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_OPAQUE_FULL, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_OPAQUE_MASKED, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_OPAQUE_MASKED, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, byte_mask,
                    );
                    true
                }
                (MODE_OPAQUE_MASKED, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_OPAQUE_MASKED, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, byte_mask,
                    );
                    true
                }
                (MODE_ALPHA_OVER, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_ALPHA_OVER, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_ALPHA_OVER, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_ALPHA_OVER, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_ALPHA_OVER_SAME, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_ALPHA_OVER_SAME, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_ALPHA_OVER_SAME, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_ALPHA_OVER_SAME, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_ALPHA_OVER_RGB, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_ALPHA_OVER_RGB, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_ALPHA_OVER_RGB, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_ALPHA_OVER_RGB, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_PREMUL_OVER, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_PREMUL_OVER, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_PREMUL_OVER, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_PREMUL_OVER, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_ADDITIVE, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_ADDITIVE, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_ADDITIVE, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_ADDITIVE, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_MODULATE, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_MODULATE, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_MODULATE, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_MODULATE, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_MODULATE_2X, true) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_MODULATE_2X, true>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                (MODE_MODULATE_2X, false) => {
                    rt_tile_gouraud_unorm8_fast::<$bgra, MODE_MODULATE_2X, false>(
                        tile, tile_px_x, tile_px_y, eff_mask, plane, 0,
                    );
                    true
                }
                _ => false,
            }
        };
    }
    if is_bgra {
        dispatch_gouraud!(true)
    } else {
        dispatch_gouraud!(false)
    }
}

unsafe fn rt_tile_fast_unorm8<const IS_BGRA: bool, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_unorm8::<IS_BGRA>(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_fast_srgb<const FMT: u32, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_srgb::<FMT>(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_fast_a2b10g10r10<const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_a2b10g10r10(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_const_impl<const FMT: u32, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    if surviving_mask == 0 {
        return;
    }
    let write_mask = blend.write_mask;
    if MODE != MODE_OPAQUE_FULL && write_mask == 0 {
        return;
    }

    if quad_base == 0
        && matches!(
            MODE,
            MODE_OPAQUE_FULL | MODE_ALPHA_OVER | MODE_PREMUL_OVER | MODE_ADDITIVE
        )
    {
        let eff_mask = if interior {
            surviving_mask
        } else {
            surviving_mask & tile_bounds_zmask(tile_px_x, tile_px_y, width, height)
        };
        if eff_mask == 0 {
            return;
        }
        if FMT == sys::VK_FORMAT_R32G32B32A32_SFLOAT {
            if eff_mask == u64::MAX {
                rt_tile_rgba32f_fast::<MODE, true>(tile_ptr, eff_mask, soa);
            } else {
                rt_tile_rgba32f_fast::<MODE, false>(tile_ptr, eff_mask, soa);
            }
            return;
        }
        if FMT == sys::VK_FORMAT_R16G16B16A16_SFLOAT {
            if eff_mask == u64::MAX {
                rt_tile_rgba16f_fast::<MODE, true>(tile_ptr, eff_mask, soa);
            } else {
                rt_tile_rgba16f_fast::<MODE, false>(tile_ptr, eff_mask, soa);
            }
            return;
        }
        if FMT == sys::VK_FORMAT_R8_UNORM {
            if eff_mask == u64::MAX {
                rt_tile_u8_1ch_fast::<false, MODE, true>(tile_ptr, eff_mask, soa);
            } else {
                rt_tile_u8_1ch_fast::<false, MODE, false>(tile_ptr, eff_mask, soa);
            }
            return;
        }
        if FMT == sys::VK_FORMAT_A8_UNORM {
            if eff_mask == u64::MAX {
                rt_tile_u8_1ch_fast::<true, MODE, true>(tile_ptr, eff_mask, soa);
            } else {
                rt_tile_u8_1ch_fast::<true, MODE, false>(tile_ptr, eff_mask, soa);
            }
            return;
        }
    }

    let bpp = rt_fmt_bpp::<FMT>();
    let base_lane = (quad_base as usize) * 4;
    let mut m = surviving_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if !interior {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                continue;
            }
        }
        let dst_ptr = tile_ptr.add(tlane * bpp);
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        apply_rt_pixel_const::<FMT, MODE>(
            dst_ptr,
            src,
            src1_color_soa,
            lane,
            blend,
            blend_constants,
            logic_op,
            write_mask,
        );
    }
}

macro_rules! dispatch_rt_tile_mode {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_const_impl::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_const_impl::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_const_impl::<$fmt, MODE_ALPHA_OVER>,
            MODE_PREMUL_OVER => rt_tile_const_impl::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_const_impl::<$fmt, MODE_ADDITIVE>,
            MODE_LOGIC_OP => rt_tile_const_impl::<$fmt, MODE_LOGIC_OP>,
            _ => rt_tile_const_impl::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_unorm8 {
    ($is_bgra:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_unorm8::<$is_bgra, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_unorm8::<$is_bgra, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER_SAME>,
            MODE_ALPHA_OVER_RGB => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER_RGB>,
            MODE_PREMUL_OVER => rt_tile_fast_unorm8::<$is_bgra, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_unorm8::<$is_bgra, MODE_ADDITIVE>,
            MODE_MODULATE => rt_tile_fast_unorm8::<$is_bgra, MODE_MODULATE>,
            MODE_MODULATE_2X => rt_tile_fast_unorm8::<$is_bgra, MODE_MODULATE_2X>,
            MODE_SRC_ALPHA_ADD => rt_tile_fast_unorm8::<$is_bgra, MODE_SRC_ALPHA_ADD>,
            MODE_ONE_SRC_ALPHA => rt_tile_fast_unorm8::<$is_bgra, MODE_ONE_SRC_ALPHA>,
            MODE_INV_SRC_COLOR => rt_tile_fast_unorm8::<$is_bgra, MODE_INV_SRC_COLOR>,
            MODE_LOGIC_OP => rt_tile_fast_unorm8::<$is_bgra, MODE_LOGIC_OP>,
            _ => rt_tile_fast_unorm8::<$is_bgra, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_srgb {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_srgb::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_srgb::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_srgb::<$fmt, MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_srgb::<$fmt, MODE_ALPHA_OVER_SAME>,
            MODE_ALPHA_OVER_RGB => rt_tile_fast_srgb::<$fmt, MODE_ALPHA_OVER_RGB>,
            MODE_PREMUL_OVER => rt_tile_fast_srgb::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_srgb::<$fmt, MODE_ADDITIVE>,
            MODE_MODULATE => rt_tile_fast_srgb::<$fmt, MODE_MODULATE>,
            MODE_MODULATE_2X => rt_tile_fast_srgb::<$fmt, MODE_MODULATE_2X>,
            MODE_SRC_ALPHA_ADD => rt_tile_fast_srgb::<$fmt, MODE_SRC_ALPHA_ADD>,
            MODE_ONE_SRC_ALPHA => rt_tile_fast_srgb::<$fmt, MODE_ONE_SRC_ALPHA>,
            MODE_INV_SRC_COLOR => rt_tile_fast_srgb::<$fmt, MODE_INV_SRC_COLOR>,
            MODE_LOGIC_OP => rt_tile_fast_srgb::<$fmt, MODE_LOGIC_OP>,
            _ => rt_tile_fast_srgb::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_a2b10 {
    ($mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_a2b10g10r10::<MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_a2b10g10r10::<MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER_SAME>,
            MODE_ALPHA_OVER_RGB => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER_RGB>,
            MODE_PREMUL_OVER => rt_tile_fast_a2b10g10r10::<MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_a2b10g10r10::<MODE_ADDITIVE>,
            MODE_LOGIC_OP => rt_tile_fast_a2b10g10r10::<MODE_LOGIC_OP>,
            _ => rt_tile_fast_a2b10g10r10::<MODE_GENERIC_BLEND>,
        }
    };
}

/// Resolve the monomorphized tile-cache Color RT wave function once per draw for a single
/// 1× attachment cached in `SuperTileCache`.
pub fn resolve_rt_tile_fn(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> Option<RtTileFn> {
    cached_color_tile_layout(format, 1)?;
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let f: RtTileFn = match format {
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            dispatch_rt_tile_fast_unorm8!(false, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM => dispatch_rt_tile_fast_unorm8!(true, mode),
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            dispatch_rt_tile_fast_srgb!({ sys::VK_FORMAT_R8G8B8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => {
            dispatch_rt_tile_fast_srgb!({ sys::VK_FORMAT_B8G8R8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => dispatch_rt_tile_fast_a2b10!(mode),
        sys::VK_FORMAT_R8_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_UNORM }, mode),
        sys::VK_FORMAT_R8_SRGB => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SRGB }, mode),
        sys::VK_FORMAT_R8G8_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_UNORM }, mode),
        sys::VK_FORMAT_R8G8_SRGB => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SRGB }, mode),
        sys::VK_FORMAT_R8_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SNORM }, mode),
        sys::VK_FORMAT_R8G8_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SNORM }, mode),
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B8G8R8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A8_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }, mode)
        }
        sys::VK_FORMAT_R16_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_UNORM }, mode),
        sys::VK_FORMAT_R16G16_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SNORM }, mode),
        sys::VK_FORMAT_R16G16_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16_SFLOAT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32_SFLOAT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R8_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_UINT }, mode),
        sys::VK_FORMAT_R8_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SINT }, mode),
        sys::VK_FORMAT_R8G8_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_UINT }, mode),
        sys::VK_FORMAT_R8G8_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SINT }, mode),
        sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_UINT }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_SINT }, mode)
        }
        sys::VK_FORMAT_R16_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_UINT }, mode),
        sys::VK_FORMAT_R16_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SINT }, mode),
        sys::VK_FORMAT_R16G16_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_UINT }, mode),
        sys::VK_FORMAT_R16G16_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SINT }, mode),
        sys::VK_FORMAT_R16G16B16A16_UINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_UINT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SINT }, mode)
        }
        sys::VK_FORMAT_R32_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_UINT }, mode),
        sys::VK_FORMAT_R32_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_SINT }, mode),
        sys::VK_FORMAT_R32G32_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_UINT }, mode),
        sys::VK_FORMAT_R32G32_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_SINT }, mode),
        sys::VK_FORMAT_R32G32B32A32_UINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_UINT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_SINT }, mode)
        }
        _ => return None,
    };
    Some(f)
}

#[cfg(test)]
mod tests {
    use fearless_simd::{prelude::*, Level};

    const CLAMP_INPUTS: [f32; 11] = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7F80_0001), // +sNaN
        f32::from_bits(0xFF80_0001), // -sNaN
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        -0.5,
        0.5,
        1.5,
    ];
    const CLAMP_EXPECTED: [f32; 11] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0];

    fn check_clamp_unit_simd<S: Simd>(simd: S) {
        let w = S::f32s::LEN;
        let mut padded = [0.0f32; 64];
        padded[..CLAMP_INPUTS.len()].copy_from_slice(&CLAMP_INPUTS);
        let mut out = [0.0f32; 64];
        let mut lane = 0usize;
        while lane < CLAMP_INPUTS.len() {
            let clamped =
                super::clamp_unit_f32(simd, S::f32s::from_slice(simd, &padded[lane..lane + w]));
            clamped.store_slice(&mut out[lane..lane + w]);
            lane += w;
        }
        for (i, &expected) in CLAMP_EXPECTED.iter().enumerate() {
            let got = out[i];
            assert!(!got.is_nan(), "clamp_unit_f32 produced NaN for input {i}");
            assert_eq!(got, expected, "clamp_unit_f32 mismatch for input {i}");
        }
    }

    #[test]
    fn clamp_unit_f32_matches_vulkan_nan_and_range_semantics() {
        for (&x, &expected) in CLAMP_INPUTS.iter().zip(CLAMP_EXPECTED.iter()) {
            let scalar = super::clamp_unit_scalar(core::hint::black_box(x));
            assert!(!scalar.is_nan(), "clamp_unit_scalar produced NaN for {x}");
            assert_eq!(scalar, expected, "clamp_unit_scalar mismatch for {x}");
        }

        let level = Level::new();
        fearless_simd::dispatch!(level, simd => check_clamp_unit_simd(simd));
    }

    fn all_host_levels() -> Vec<Level> {
        let mut levels = Vec::new();
        #[cfg(target_arch = "x86_64")]
        {
            let cur = Level::new();
            if let Some(l) = cur.as_sse2() {
                levels.push(Level::Sse2(l));
            }
            if let Some(l) = cur.as_sse4_2() {
                levels.push(Level::Sse4_2(l));
            }
            if let Some(l) = cur.as_avx2() {
                levels.push(Level::Avx2(l));
            }
            if let Some(l) = cur.as_avx512() {
                levels.push(Level::Avx512(l));
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if let Some(l) = Level::new().as_neon() {
                levels.push(Level::Neon(l));
            }
        }
        if levels.is_empty() {
            levels.push(Level::new());
        }
        levels
    }

    #[test]
    fn round_nonneg_to_u32_simd_exhaustive_boundaries_all_levels() {
        let mut vals = Vec::with_capacity(65_536 * 5 + 16);
        for k in 0u32..=65_535 {
            let kf = k as f32;
            let half = kf + 0.5;
            vals.push(kf);
            vals.push(half.next_down());
            vals.push(half);
            vals.push(half.next_up());
            vals.push((kf + 1.0).next_down());
        }
        vals.extend_from_slice(&[0.0, -0.0, f32::MIN_POSITIVE, 1e-42]);
        while !vals.len().is_multiple_of(16) {
            vals.push(0.0);
        }
        fn check<S: Simd>(simd: S, vals: &[f32], label: &str) {
            let w = S::f32s::LEN;
            let half = S::f32s::splat(simd, 0.5);
            let mut out = [0u32; 16];
            for chunk in vals.chunks_exact(w) {
                let r = super::round_nonneg_to_u32_simd::<S>(
                    simd,
                    S::f32s::from_slice(simd, chunk),
                    half,
                );
                r.store_slice(&mut out[..w]);
                for i in 0..w {
                    let exp = chunk[i].round() as u32;
                    assert_eq!(
                        out[i],
                        exp,
                        "round mismatch on {label} for x={} ({:#010x})",
                        chunk[i],
                        chunk[i].to_bits()
                    );
                }
            }
        }
        for lvl in all_host_levels() {
            let label = format!("{lvl:?}");
            fearless_simd::dispatch!(lvl, simd => check(simd, &vals, &label));
        }
    }

    #[test]
    fn tile_bounds_zmask_exhaustive() {
        for width in [0u32, 1, 2, 5, 8, 13, 17] {
            for height in [0u32, 1, 2, 5, 8, 13, 17] {
                for tx in -9..=18 {
                    for ty in -9..=18 {
                        let got = super::tile_bounds_zmask(tx, ty, width, height);
                        let mut exp = 0u64;
                        for lane in 0..64usize {
                            let (qx, qy) = super::Z_ORDER_QUAD_OFFSETS[lane >> 2];
                            let px = tx + (qx as i32) + ((lane & 1) as i32);
                            let py = ty + (qy as i32) + (((lane >> 1) & 1) as i32);
                            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                                exp |= 1u64 << lane;
                            }
                        }
                        assert_eq!(
                            got, exp,
                            "zmask mismatch tx={tx} ty={ty} w={width} h={height}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn f16_f32_simd_bit_exact_all_65536_and_boundaries() {
        let mut h_vals = Vec::with_capacity(65_536);
        for h in 0u32..=65_535 {
            h_vals.push(h);
        }
        let mut f_vals: Vec<f32> = (0u16..=65_535).map(vrooom_vk::f16_to_f32_bits).collect();
        // Critical subnormal/normal/overflow/NaN boundaries (positive & negative).
        for base in [
            0x32FF_FFF8u32..=0x3300_0008, // 2^-25 subnormal tie boundary
            0x337F_FFF8..=0x3380_0008,    // 2^-24 min subnormal
            0x387F_EFF8..=0x3880_0008,    // subnormal -> min normal crossover
            0x477F_DFF8..=0x4780_0008,    // max finite -> Inf RTE boundary (65520.0)
            0x7F7F_FFF8..=0x7F80_0008,    // f32 max / Inf / sNaN
            0x7FFF_FFF8..=0x7FFF_FFFF,    // qNaN payloads
        ] {
            for b in base {
                f_vals.push(f32::from_bits(b));
                f_vals.push(f32::from_bits(b | 0x8000_0000));
            }
        }
        f_vals.extend_from_slice(&[0.0, -0.0, 1e-42, -1e-42, 0.33333334, -123.456]);
        while !f_vals.len().is_multiple_of(16) {
            f_vals.push(0.0);
        }

        fn check<S: Simd>(simd: S, h_vals: &[u32], f_vals: &[f32], label: &str) {
            let w = S::f32s::LEN;
            let mut f_out = [0.0f32; 16];
            for chunk in h_vals.chunks_exact(w) {
                let fv = super::f16_to_f32_simd(simd, S::u32s::from_slice(simd, chunk));
                fv.store_slice(&mut f_out[..w]);
                for i in 0..w {
                    let exp = vrooom_vk::f16_to_f32_bits(chunk[i] as u16);
                    assert_eq!(
                        f_out[i].to_bits(),
                        exp.to_bits(),
                        "f16->f32 mismatch on {label} h={:#06x}",
                        chunk[i]
                    );
                }
            }
            let mut h_out = [0u32; 16];
            for chunk in f_vals.chunks_exact(w) {
                let hv = super::f32_to_f16_rte_simd(simd, S::f32s::from_slice(simd, chunk));
                hv.store_slice(&mut h_out[..w]);
                for i in 0..w {
                    let exp = vrooom_vk::f32_to_f16_bits(chunk[i]) as u32;
                    assert_eq!(
                        h_out[i],
                        exp,
                        "f32->f16 mismatch on {label} v={:#010x} ({})",
                        chunk[i].to_bits(),
                        chunk[i]
                    );
                }
            }
        }
        for lvl in all_host_levels() {
            let label = format!("{lvl:?}");
            fearless_simd::dispatch!(lvl, simd => check(simd, &h_vals, &f_vals, &label));
        }
    }

    #[test]
    fn new_simd_tile_rops_solid_gouraud_and_noop_match_scalar() {
        use super::super::formats::rt_fmt_bpp;
        use super::*;

        // Build deterministic SOA color buffer with edge values + NaN + sNaN + Inf + negative + >1.
        let mut soa = [0.0f32; 256];
        for lane in 0..64usize {
            soa[lane] = (lane as f32) / 63.0;
            soa[64 + lane] = 1.0 - (lane as f32) / 63.0;
            soa[128 + lane] = ((lane * 17) & 63) as f32 / 63.0;
            soa[192 + lane] = ((lane * 7 + 3) & 63) as f32 / 63.0;
        }
        soa[192 + 5] = 0.0;
        soa[192 + 11] = 1.0;
        // Edge-case lanes: negative, >1.0, +/-Inf, qNaN, sNaN.
        soa[2] = -0.5;
        soa[64 + 2] = 1.75;
        soa[128 + 2] = -0.0;
        soa[192 + 2] = 1.5;
        soa[3] = f32::INFINITY;
        soa[64 + 3] = f32::NEG_INFINITY;
        soa[128 + 3] = f32::NAN;
        soa[192 + 3] = f32::from_bits(0x7F80_0001); // +sNaN
        soa[4] = f32::from_bits(0xFF80_0001); // -sNaN
        soa[192 + 4] = f32::NAN;

        let blends = [
            ColorBlendState::default(),
            ColorBlendState {
                enable: true,
                src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
                dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                color_op: sys::VK_BLEND_OP_ADD,
                src_alpha: sys::VK_BLEND_FACTOR_ONE,
                dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                alpha_op: sys::VK_BLEND_OP_ADD,
                write_mask: 0xF,
            },
            ColorBlendState {
                enable: true,
                src_color: sys::VK_BLEND_FACTOR_ONE,
                dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                color_op: sys::VK_BLEND_OP_ADD,
                src_alpha: sys::VK_BLEND_FACTOR_ONE,
                dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                alpha_op: sys::VK_BLEND_OP_ADD,
                write_mask: 0xF,
            },
            ColorBlendState {
                enable: true,
                src_color: sys::VK_BLEND_FACTOR_ONE,
                dst_color: sys::VK_BLEND_FACTOR_ONE,
                color_op: sys::VK_BLEND_OP_ADD,
                src_alpha: sys::VK_BLEND_FACTOR_ONE,
                dst_alpha: sys::VK_BLEND_FACTOR_ONE,
                alpha_op: sys::VK_BLEND_OP_ADD,
                write_mask: 0xF,
            },
        ];

        // 1. Verify RGBA16F, RGBA32F, R8_UNORM, A8_UNORM across full, partial, and border tiles!
        for &(fmt, bpp) in &[
            (sys::VK_FORMAT_R16G16B16A16_SFLOAT, 8usize),
            (sys::VK_FORMAT_R32G32B32A32_SFLOAT, 16usize),
            (sys::VK_FORMAT_R8_UNORM, 1usize),
            (sys::VK_FORMAT_A8_UNORM, 1usize),
        ] {
            for blend in &blends {
                let tile_fn = resolve_rt_tile_fn(fmt, blend, false).unwrap();
                let mode = classify_rop_mode(fmt, blend, false);
                for &(mask, interior, w, h) in &[
                    (u64::MAX, true, 16u32, 16u32),
                    (0x0F0F_55AA_1234_8001u64, true, 16, 16),
                    (u64::MAX, false, 5, 6),
                    (0xFFFF_00FF_AAAA_5555u64, false, 7, 3),
                ] {
                    // Deliberately use a 1-byte misaligned buffer slice (`[1..]`) to prove zero
                    // alignment UB on `*mut u8` tile pointers, and seed lane 63 with an untouched
                    // sNaN payload for float formats when masked off.
                    let mut simd_backing = vec![0u8; 64 * bpp + 1];
                    let mut ref_backing = vec![0u8; 64 * bpp + 1];
                    let simd_buf = &mut simd_backing[1..];
                    let ref_buf = &mut ref_backing[1..];
                    for lane in 0..64usize {
                        let c = if lane == 63 {
                            [
                                f32::from_bits(0x7F80_0001),
                                0.25,
                                0.75,
                                f32::from_bits(0xFF80_0001),
                            ]
                        } else {
                            [
                                (lane as f32) * 0.01,
                                0.25,
                                0.75 - (lane as f32) * 0.005,
                                0.5,
                            ]
                        };
                        unsafe {
                            match fmt {
                                sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
                                    if lane == 63 {
                                        let snan_h: [u16; 4] = [0x7C01, 0x3400, 0x3A00, 0xFC01];
                                        for (ci, &h) in snan_h.iter().enumerate() {
                                            simd_buf[lane * bpp + ci * 2..lane * bpp + ci * 2 + 2]
                                                .copy_from_slice(&h.to_ne_bytes());
                                        }
                                    } else {
                                        write_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_SFLOAT }>(
                                            simd_buf.as_mut_ptr().add(lane * bpp),
                                            c,
                                        );
                                    }
                                }
                                sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                                    write_rt_const::<{ sys::VK_FORMAT_R32G32B32A32_SFLOAT }>(
                                        simd_buf.as_mut_ptr().add(lane * bpp),
                                        c,
                                    );
                                }
                                sys::VK_FORMAT_R8_UNORM => {
                                    write_rt_const::<{ sys::VK_FORMAT_R8_UNORM }>(
                                        simd_buf.as_mut_ptr().add(lane * bpp),
                                        c,
                                    );
                                }
                                _ => {
                                    write_rt_const::<{ sys::VK_FORMAT_A8_UNORM }>(
                                        simd_buf.as_mut_ptr().add(lane * bpp),
                                        c,
                                    );
                                }
                            }
                        }
                    }
                    ref_buf.copy_from_slice(simd_buf);
                    unsafe {
                        tile_fn(
                            simd_buf.as_mut_ptr(),
                            0,
                            0,
                            w,
                            h,
                            interior,
                            0,
                            mask,
                            &soa,
                            core::ptr::null(),
                            blend,
                            [0.0; 4],
                            sys::VK_LOGIC_OP_COPY,
                        );
                        // Scalar reference loop.
                        let mut m = mask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if !interior {
                                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
                                let px = (qx as u32) + ((lane & 1) as u32);
                                let py = (qy as u32) + (((lane >> 1) & 1) as u32);
                                if px >= w || py >= h {
                                    continue;
                                }
                            }
                            let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
                            let dst_ptr = ref_buf.as_mut_ptr().add(lane * bpp);
                            macro_rules! scalar_apply {
                                ($f:expr) => {
                                    match mode {
                                        MODE_OPAQUE_FULL => {
                                            apply_rt_pixel_const::<$f, MODE_OPAQUE_FULL>(
                                                dst_ptr,
                                                src,
                                                core::ptr::null(),
                                                lane,
                                                blend,
                                                [0.0; 4],
                                                sys::VK_LOGIC_OP_COPY,
                                                blend.write_mask,
                                            )
                                        }
                                        MODE_ALPHA_OVER => {
                                            apply_rt_pixel_const::<$f, MODE_ALPHA_OVER>(
                                                dst_ptr,
                                                src,
                                                core::ptr::null(),
                                                lane,
                                                blend,
                                                [0.0; 4],
                                                sys::VK_LOGIC_OP_COPY,
                                                blend.write_mask,
                                            )
                                        }
                                        MODE_PREMUL_OVER => {
                                            apply_rt_pixel_const::<$f, MODE_PREMUL_OVER>(
                                                dst_ptr,
                                                src,
                                                core::ptr::null(),
                                                lane,
                                                blend,
                                                [0.0; 4],
                                                sys::VK_LOGIC_OP_COPY,
                                                blend.write_mask,
                                            )
                                        }
                                        _ => apply_rt_pixel_const::<$f, MODE_ADDITIVE>(
                                            dst_ptr,
                                            src,
                                            core::ptr::null(),
                                            lane,
                                            blend,
                                            [0.0; 4],
                                            sys::VK_LOGIC_OP_COPY,
                                            blend.write_mask,
                                        ),
                                    }
                                };
                            }
                            match fmt {
                                sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
                                    scalar_apply!({ sys::VK_FORMAT_R16G16B16A16_SFLOAT });
                                }
                                sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                                    scalar_apply!({ sys::VK_FORMAT_R32G32B32A32_SFLOAT });
                                }
                                sys::VK_FORMAT_R8_UNORM => {
                                    scalar_apply!({ sys::VK_FORMAT_R8_UNORM });
                                }
                                _ => {
                                    scalar_apply!({ sys::VK_FORMAT_A8_UNORM });
                                }
                            }
                        }
                    }
                    match fmt {
                        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                            for i in 0..(64 * 4) {
                                let g = f32::from_ne_bytes(
                                    simd_buf[i * 4..i * 4 + 4].try_into().unwrap(),
                                );
                                let r = f32::from_ne_bytes(
                                    ref_buf[i * 4..i * 4 + 4].try_into().unwrap(),
                                );
                                if g.is_nan() && r.is_nan() {
                                    // Inactive lane 63 must preserve the exact sNaN bit pattern.
                                    let lane = i / 4;
                                    let active = ((mask >> lane) & 1) != 0
                                        && (interior
                                            || ((Z_ORDER_QUAD_OFFSETS[lane >> 2].0 as u32
                                                + ((lane & 1) as u32))
                                                < w
                                                && (Z_ORDER_QUAD_OFFSETS[lane >> 2].1 as u32
                                                    + (((lane >> 1) & 1) as u32))
                                                    < h));
                                    if !active {
                                        assert_eq!(
                                            g.to_bits(),
                                            r.to_bits(),
                                            "inactive float lane sNaN clobbered fmt={fmt} mode={mode}"
                                        );
                                    }
                                } else {
                                    assert_eq!(
                                        g.to_bits(),
                                        r.to_bits(),
                                        "RGBA32F tile ROP mismatch ch={i} mode={mode} mask={mask:#x}"
                                    );
                                }
                            }
                        }
                        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
                            for i in 0..(64 * 4) {
                                let gh = u16::from_ne_bytes(
                                    simd_buf[i * 2..i * 2 + 2].try_into().unwrap(),
                                );
                                let rh = u16::from_ne_bytes(
                                    ref_buf[i * 2..i * 2 + 2].try_into().unwrap(),
                                );
                                let g_nan = (gh & 0x7FFF) > 0x7C00;
                                let r_nan = (rh & 0x7FFF) > 0x7C00;
                                if g_nan && r_nan {
                                    let lane = i / 4;
                                    let active = ((mask >> lane) & 1) != 0
                                        && (interior
                                            || ((Z_ORDER_QUAD_OFFSETS[lane >> 2].0 as u32
                                                + ((lane & 1) as u32))
                                                < w
                                                && (Z_ORDER_QUAD_OFFSETS[lane >> 2].1 as u32
                                                    + (((lane >> 1) & 1) as u32))
                                                    < h));
                                    if !active {
                                        assert_eq!(
                                            gh, rh,
                                            "inactive f16 lane sNaN clobbered mode={mode}"
                                        );
                                    }
                                } else {
                                    assert_eq!(
                                        gh, rh,
                                        "RGBA16F tile ROP mismatch ch={i} mode={mode} mask={mask:#x}"
                                    );
                                }
                            }
                        }
                        _ => {
                            assert_eq!(
                                simd_buf, ref_buf,
                                "tile ROP mismatch fmt={fmt} mode={mode} mask={mask:#x} interior={interior}"
                            );
                        }
                    }
                    let _ = rt_fmt_bpp::<{ sys::VK_FORMAT_R8_UNORM }>();
                }
            }
        }

        // 2. Verify rt_tile_solid_u32 & rt_tile_gouraud_u32 against write_rt_tile_u32!
        let rgba = [0.73f32, 0.21, 0.91, 0.42];
        let mut solid_soa = [0.0f32; 256];
        for lane in 0..64 {
            solid_soa[lane] = rgba[0];
            solid_soa[64 + lane] = rgba[1];
            solid_soa[128 + lane] = rgba[2];
            solid_soa[192 + lane] = rgba[3];
        }
        for &fmt in &[
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            sys::VK_FORMAT_B8G8R8A8_UNORM,
            sys::VK_FORMAT_R8G8B8A8_SRGB,
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        ] {
            for blend in &blends {
                for &(mask, interior, w, h) in &[
                    (u64::MAX, true, 16u32, 16u32),
                    (0x00FF_55AA_1234_000Fu64, false, 6, 5),
                ] {
                    let mut t_fast = TileU32([0x4080_C020u32; 64]);
                    let mut t_ref = t_fast;
                    let handled = unsafe {
                        rt_tile_solid_u32(
                            &mut t_fast,
                            fmt,
                            blend,
                            false,
                            0,
                            0,
                            w,
                            h,
                            interior,
                            mask,
                            rgba,
                        )
                    };
                    if handled {
                        unsafe {
                            write_rt_tile_u32(
                                &mut t_ref,
                                fmt,
                                0,
                                0,
                                w,
                                h,
                                interior,
                                0,
                                mask,
                                &solid_soa,
                                blend,
                                [0.0; 4],
                                false,
                                sys::VK_LOGIC_OP_COPY,
                            );
                        }
                        for lane in 0..64 {
                            let a = t_fast.0[lane];
                            let b = t_ref.0[lane];
                            for shift in [0u32, 8, 16, 24] {
                                let ca = ((a >> shift) & 0xFF) as i32;
                                let cb = ((b >> shift) & 0xFF) as i32;
                                assert!(
                                    (ca - cb).abs() <= 1,
                                    "solid mismatch fmt={fmt} lane={lane} fast={a:#x} ref={b:#x}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 3. Verify partial-mask is_noop_alpha_over_wave (active vs inactive lanes + NaN).
        let mut a_soa = [0.0f32; 256];
        a_soa[192 + 7] = 0.5; // non-zero alpha ONLY on lane 7
        assert!(is_noop_alpha_over_wave(
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            &blends[1],
            false,
            !(1u64 << 7),
            &a_soa,
            false
        ));
        assert!(!is_noop_alpha_over_wave(
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            &blends[1],
            false,
            1u64 << 7,
            &a_soa,
            false
        ));
        a_soa[192 + 7] = f32::NAN;
        assert!(is_noop_alpha_over_wave(
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            &blends[1],
            false,
            !(1u64 << 7),
            &a_soa,
            false
        ));
        assert!(!is_noop_alpha_over_wave(
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            &blends[1],
            false,
            1u64 << 7,
            &a_soa,
            false
        ));
    }
}

#[cfg(test)]
mod masked_channel_tests {
    use super::super::msaa_resolve::{apply_rop_pixel_generic, write_rt_attachment_msaa4_generic};
    use super::*;

    /// Masked-out channels of SNORM attachments must keep their original bytes.
    /// Byte 0x80 (-128) decodes to -1.0 and re-encodes to 0x81 (-127), so a
    /// decode/re-encode round trip corrupts it.
    fn run<const FMT: u32, const MODE: u8>(
        init: &[u8],
        src: [f32; 4],
        blend: ColorBlendState,
        write_mask: u32,
    ) -> Vec<u8> {
        let mut px = init.to_vec();
        let soa = [0.0f32; 256];
        unsafe {
            apply_rt_pixel_const::<FMT, MODE>(
                px.as_mut_ptr(),
                src,
                soa.as_ptr(),
                0,
                &blend,
                [0.0; 4],
                sys::VK_LOGIC_OP_COPY,
                write_mask,
            );
        }
        px
    }

    fn blend_pass_through(write_mask: u32) -> ColorBlendState {
        ColorBlendState {
            enable: true,
            src_color: sys::VK_BLEND_FACTOR_ONE,
            dst_color: sys::VK_BLEND_FACTOR_ZERO,
            color_op: sys::VK_BLEND_OP_ADD,
            src_alpha: sys::VK_BLEND_FACTOR_ONE,
            dst_alpha: sys::VK_BLEND_FACTOR_ZERO,
            alpha_op: sys::VK_BLEND_OP_ADD,
            write_mask,
        }
    }

    #[test]
    fn snorm8_rgba_masked_keeps_unmasked_bytes() {
        let src = [0.3f32, -0.5, 0.25, 0.9];
        let enc = |v: f32| f32_to_i8_snorm(v);
        let expect = vec![0x80, enc(-0.5), enc(0.25), 0x80];
        let got = run::<{ sys::VK_FORMAT_R8G8B8A8_SNORM }, MODE_OPAQUE_MASKED>(
            &[0x80; 4],
            src,
            ColorBlendState::default(),
            0x6,
        );
        assert_eq!(got, expect, "R8G8B8A8_SNORM opaque masked 0x6");
        let got = run::<{ sys::VK_FORMAT_R8G8B8A8_SNORM }, MODE_GENERIC_BLEND>(
            &[0x80; 4],
            src,
            blend_pass_through(0x6),
            0x6,
        );
        assert_eq!(got, expect, "R8G8B8A8_SNORM generic blend mask 0x6");
    }

    #[test]
    fn snorm8_rg_masked_keeps_unmasked_bytes() {
        let got = run::<{ sys::VK_FORMAT_R8G8_SNORM }, MODE_OPAQUE_MASKED>(
            &[0x80; 2],
            [0.3, -0.5, 0.0, 1.0],
            ColorBlendState::default(),
            0x2,
        );
        assert_eq!(
            got,
            vec![0x80, f32_to_i8_snorm(-0.5)],
            "R8G8_SNORM mask 0x2"
        );
    }

    #[test]
    fn snorm16_rg_masked_keeps_unmasked_bytes() {
        let got = run::<{ sys::VK_FORMAT_R16G16_SNORM }, MODE_OPAQUE_MASKED>(
            &[0x00, 0x80, 0x00, 0x80],
            [0.3, -0.5, 0.0, 1.0],
            ColorBlendState::default(),
            0x2,
        );
        let g = f32_to_i16_snorm(-0.5).to_le_bytes();
        assert_eq!(got, vec![0x00, 0x80, g[0], g[1]], "R16G16_SNORM mask 0x2");
    }

    #[test]
    fn snorm_single_channel_fully_masked_keeps_bytes() {
        let got = run::<{ sys::VK_FORMAT_R16_SNORM }, MODE_OPAQUE_MASKED>(
            &[0x00, 0x80],
            [0.3, 0.0, 0.0, 1.0],
            ColorBlendState::default(),
            0x0,
        );
        assert_eq!(got, vec![0x00, 0x80], "R16_SNORM mask 0x0");
        let got = run::<{ sys::VK_FORMAT_R8_SNORM }, MODE_GENERIC_BLEND>(
            &[0x80],
            [0.3, 0.0, 0.0, 1.0],
            blend_pass_through(0x0),
            0x0,
        );
        assert_eq!(got, vec![0x80], "R8_SNORM generic blend mask 0x0");
    }

    /// Independent description of each SNORM layout, so the tests do not reuse the table under test.
    struct Layout {
        format: sys::VkFormat,
        /// Channel slot in memory for R, G, B, A.
        slots: [usize; 4],
        channels: usize,
        /// Bytes per channel.
        width: usize,
    }

    #[rustfmt::skip]
    const LAYOUTS: [Layout; 8] = [
        Layout { format: sys::VK_FORMAT_R8_SNORM, slots: [0, 0, 0, 0], channels: 1, width: 1 },
        Layout { format: sys::VK_FORMAT_R8G8_SNORM, slots: [0, 1, 0, 0], channels: 2, width: 1 },
        Layout { format: sys::VK_FORMAT_R8G8B8A8_SNORM, slots: [0, 1, 2, 3], channels: 4, width: 1 },
        Layout { format: sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32, slots: [0, 1, 2, 3], channels: 4, width: 1 },
        Layout { format: sys::VK_FORMAT_B8G8R8A8_SNORM, slots: [2, 1, 0, 3], channels: 4, width: 1 },
        Layout { format: sys::VK_FORMAT_R16_SNORM, slots: [0, 0, 0, 0], channels: 1, width: 2 },
        Layout { format: sys::VK_FORMAT_R16G16_SNORM, slots: [0, 1, 0, 0], channels: 2, width: 2 },
        Layout { format: sys::VK_FORMAT_R16G16B16A16_SNORM, slots: [0, 1, 2, 3], channels: 4, width: 2 },
    ];

    const SRC: [f32; 4] = [0.3, -0.5, 0.25, 1.0];
    const GUARD: u8 = 0xA5;

    impl Layout {
        fn bytes(&self) -> usize {
            self.channels * self.width
        }

        /// Every channel holds the non-canonical -1.0 (`0x80` / `0x8000`).
        fn init(&self) -> Vec<u8> {
            let channel: &[u8] = if self.width == 1 {
                &[0x80]
            } else {
                &[0x00, 0x80]
            };
            channel.repeat(self.channels)
        }

        fn expected(&self, write_mask: u32) -> Vec<u8> {
            let mut px = self.init();
            for (c, &slot) in self.slots.iter().enumerate().take(self.channels) {
                if (write_mask & (1 << c)) == 0 {
                    continue;
                }
                let off = slot * self.width;
                if self.width == 1 {
                    px[off] = f32_to_i8_snorm(SRC[c]);
                } else {
                    px[off..off + 2].copy_from_slice(&f32_to_i16_snorm(SRC[c]).to_le_bytes());
                }
            }
            px
        }
    }

    /// Blend states whose output equals the source (`SRC` alpha is 1.0), so `Layout::expected`
    /// applies. `None` is the unblended masked write.
    fn pass_through_states(write_mask: u32) -> [(&'static str, Option<ColorBlendState>); 3] {
        let mut alpha_over = blend_pass_through(write_mask);
        alpha_over.src_color = sys::VK_BLEND_FACTOR_SRC_ALPHA;
        alpha_over.dst_color = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        [
            ("masked", None),
            ("blend one/zero", Some(blend_pass_through(write_mask))),
            ("blend src-alpha-over", Some(alpha_over)),
        ]
    }

    #[test]
    fn masked_half_channels_keep_signaling_nan_bits() {
        fn check<const FMT: u32>(channels: usize) {
            let initial = [0x7c01u16, 0xfd55, 0x7dff, 0xfc02];
            let bytes: Vec<_> = initial[..channels]
                .iter()
                .flat_map(|x| x.to_ne_bytes())
                .collect();
            for mask in 0..(1 << channels) {
                let mut bytes = bytes.clone();
                let mut expected = bytes.clone();
                for (i, &v) in SRC.iter().take(channels).enumerate() {
                    if mask & (1 << i) != 0 {
                        bytes[2 * i..2 * i + 2].fill(0);
                        expected[2 * i..2 * i + 2]
                            .copy_from_slice(&vrooom_vk::f32_to_f16_bits(v).to_ne_bytes());
                    }
                }
                for blend in [None, Some(blend_pass_through(mask))] {
                    let got = if let Some(state) = blend {
                        run::<FMT, MODE_GENERIC_BLEND>(&bytes, SRC, state, mask)
                    } else {
                        run::<FMT, MODE_OPAQUE_MASKED>(&bytes, SRC, unblended(mask), mask)
                    };
                    assert_eq!(got, expected, "specialized format {FMT}, mask {mask}");
                    let mut generic = bytes.clone();
                    unsafe { run_generic(FMT, generic.as_mut_ptr(), blend, mask) };
                    assert_eq!(generic, expected, "generic format {FMT}, mask {mask}");
                }
                let got = run::<FMT, MODE_LOGIC_OP>(&bytes, SRC, unblended(mask), mask);
                assert_eq!(got, expected, "logic op format {FMT}, mask {mask}");
            }
        }
        check::<{ sys::VK_FORMAT_R16_SFLOAT }>(1);
        check::<{ sys::VK_FORMAT_R16G16_SFLOAT }>(2);
        check::<{ sys::VK_FORMAT_R16G16B16A16_SFLOAT }>(4);
    }

    fn unblended(write_mask: u32) -> ColorBlendState {
        ColorBlendState {
            write_mask,
            ..ColorBlendState::default()
        }
    }

    /// 1x const-generic path, with the same format canonicalization as `resolve_rt_wave_fn`.
    unsafe fn run_const(
        format: sys::VkFormat,
        dst: *mut u8,
        state: Option<ColorBlendState>,
        write_mask: u32,
    ) {
        let soa = [0.0f32; 256];
        let blend = state.unwrap_or_else(|| unblended(write_mask));
        macro_rules! go {
            ($fmt:ident) => {
                if state.is_some() {
                    apply_rt_pixel_const::<{ sys::$fmt }, MODE_GENERIC_BLEND>(
                        dst,
                        SRC,
                        soa.as_ptr(),
                        0,
                        &blend,
                        [0.0; 4],
                        sys::VK_LOGIC_OP_COPY,
                        write_mask,
                    )
                } else {
                    apply_rt_pixel_const::<{ sys::$fmt }, MODE_OPAQUE_MASKED>(
                        dst,
                        SRC,
                        soa.as_ptr(),
                        0,
                        &blend,
                        [0.0; 4],
                        sys::VK_LOGIC_OP_COPY,
                        write_mask,
                    )
                }
            };
        }
        match format {
            sys::VK_FORMAT_R8_SNORM => go!(VK_FORMAT_R8_SNORM),
            sys::VK_FORMAT_R8G8_SNORM => go!(VK_FORMAT_R8G8_SNORM),
            sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
                go!(VK_FORMAT_R8G8B8A8_SNORM)
            }
            sys::VK_FORMAT_B8G8R8A8_SNORM => go!(VK_FORMAT_B8G8R8A8_SNORM),
            sys::VK_FORMAT_R16_SNORM => go!(VK_FORMAT_R16_SNORM),
            sys::VK_FORMAT_R16G16_SNORM => go!(VK_FORMAT_R16G16_SNORM),
            sys::VK_FORMAT_R16G16B16A16_SNORM => go!(VK_FORMAT_R16G16B16A16_SNORM),
            _ => unreachable!(),
        }
    }

    /// Generic fallback used by MSAA; receives the raw attachment format.
    unsafe fn run_generic(
        format: sys::VkFormat,
        dst: *mut u8,
        state: Option<ColorBlendState>,
        write_mask: u32,
    ) {
        let mode = if state.is_some() {
            MODE_GENERIC_BLEND
        } else {
            MODE_OPAQUE_MASKED
        };
        apply_rop_pixel_generic(
            dst,
            format,
            mode,
            SRC,
            [0.0; 4],
            &state.unwrap_or_else(|| unblended(write_mask)),
            [0.0; 4],
            sys::VK_LOGIC_OP_COPY,
        );
    }

    /// Runs `write` on a 1-byte misaligned pixel with guard bytes on both sides.
    fn on_misaligned_pixel(layout: &Layout, write: impl FnOnce(*mut u8)) -> Vec<u8> {
        #[repr(align(16))]
        struct Aligned([u8; 32]);
        let mut buf = Aligned([GUARD; 32]);
        let n = layout.bytes();
        buf.0[1..1 + n].copy_from_slice(&layout.init());
        write(buf.0.as_mut_ptr().wrapping_add(1));
        assert_eq!(buf.0[0], GUARD, "format {} wrote before", layout.format);
        assert!(
            buf.0[1 + n..].iter().all(|&b| b == GUARD),
            "format {} wrote past the pixel",
            layout.format
        );
        buf.0[1..1 + n].to_vec()
    }

    type PixelRop = unsafe fn(sys::VkFormat, *mut u8, Option<ColorBlendState>, u32);

    fn check_all_layouts_and_masks(path: &str, rop: PixelRop) {
        for layout in &LAYOUTS {
            // 0x0..=0xF includes masks that only enable channels the format does not have
            // (e.g. 0xE on R8 / R16).
            for write_mask in 0..=0xF {
                for (name, state) in pass_through_states(write_mask) {
                    let got = on_misaligned_pixel(layout, |p| unsafe {
                        rop(layout.format, p, state, write_mask)
                    });
                    assert_eq!(
                        got,
                        layout.expected(write_mask),
                        "{path}: format {} mask {write_mask:#x} {name}",
                        layout.format
                    );
                }
            }
        }
    }

    #[test]
    fn snorm_const_path_masked_all_formats_and_masks() {
        check_all_layouts_and_masks("const", run_const);
    }

    #[test]
    fn snorm_generic_path_masked_all_formats_and_masks() {
        check_all_layouts_and_masks("generic", run_generic);
    }

    #[test]
    fn snorm_generic_path_matches_const_path_when_blending_with_dst() {
        for layout in &LAYOUTS {
            for write_mask in 0..=0xF {
                let mut additive = blend_pass_through(write_mask);
                additive.dst_color = sys::VK_BLEND_FACTOR_ONE;
                additive.dst_alpha = sys::VK_BLEND_FACTOR_ONE;
                let scalar = on_misaligned_pixel(layout, |p| unsafe {
                    run_const(layout.format, p, Some(additive), write_mask)
                });
                let generic = on_misaligned_pixel(layout, |p| unsafe {
                    run_generic(layout.format, p, Some(additive), write_mask)
                });
                assert_eq!(
                    generic, scalar,
                    "format {} mask {write_mask:#x}",
                    layout.format
                );
            }
        }
    }

    /// 2x / 4x attachment writeback through `write_rt_attachment_msaa4_generic`.
    #[test]
    fn snorm_msaa_attachment_masked_keeps_unmasked_bytes() {
        const WIDTH: usize = 2;
        const HEIGHT: usize = 2;
        const PLANES: usize = 4;
        let mut soa = [0.0f32; 256];
        for (c, &v) in SRC.iter().enumerate() {
            soa[c * 64] = v;
        }
        let mut sample_cov = [0u8; 64];
        sample_cov[0] = 0xF;
        for layout in &LAYOUTS {
            let bpp = layout.bytes();
            let plane = WIDTH * HEIGHT * bpp;
            for samples in [2usize, 4] {
                for write_mask in 0..=0xF {
                    for (name, state) in pass_through_states(write_mask) {
                        let init = layout.init().repeat(WIDTH * HEIGHT * PLANES);
                        let mut buf = vec![GUARD; init.len() + 2];
                        buf[1..1 + init.len()].copy_from_slice(&init);
                        let att = ActiveAttachment {
                            ptr: buf.as_mut_ptr().wrapping_add(1),
                            width: WIDTH as u32,
                            height: HEIGHT as u32,
                            row_stride: (WIDTH * bpp) as u32,
                            bpp: bpp as u32,
                            format: layout.format,
                            samples: samples as u32,
                            sample_stride: plane as u64,
                            ..ActiveAttachment::default()
                        };
                        unsafe {
                            write_rt_attachment_msaa4_generic(
                                &att,
                                0,
                                0,
                                0,
                                1,
                                &sample_cov,
                                &soa,
                                core::ptr::null(),
                                &state.unwrap_or_else(|| unblended(write_mask)),
                                [0.0; 4],
                                false,
                                sys::VK_LOGIC_OP_COPY,
                                false,
                            );
                        }
                        let mut expected = init.clone();
                        for s in 0..samples {
                            expected[s * plane..s * plane + bpp]
                                .copy_from_slice(&layout.expected(write_mask));
                        }
                        assert_eq!(
                            buf[1..1 + init.len()],
                            expected[..],
                            "format {} {samples}x mask {write_mask:#x} {name}",
                            layout.format
                        );
                        assert_eq!((buf[0], buf[init.len() + 1]), (GUARD, GUARD));
                    }
                }
            }
        }
    }

    /// Exercise full `resolve_rt_wave_fn` and `resolve_rt_tile_fn` dispatch across
    /// `MODE_OPAQUE_MASKED`, `MODE_GENERIC_BLEND`, `MODE_ALPHA_OVER_RGB` (`write_mask = 0x7`),
    /// and `MODE_LOGIC_OP` (`write_mask = 0x5`) for all 8 SNORM layouts.
    #[test]
    fn snorm_dispatch_wave_and_tile_masked_keeps_unmasked_bytes() {
        let mut soa = [0.0f32; 256];
        for (c, &v) in SRC.iter().enumerate() {
            soa[c * 64] = v;
        }
        for layout in &LAYOUTS {
            let bpp = layout.bytes();
            let mut alpha_over_rgb = blend_pass_through(0x7);
            alpha_over_rgb.src_color = sys::VK_BLEND_FACTOR_SRC_ALPHA;
            alpha_over_rgb.dst_color = sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            for (name, blend, logic_op_enable, logic_op, expected_opt) in [
                (
                    "opaque_0x5",
                    unblended(0x5),
                    false,
                    sys::VK_LOGIC_OP_COPY,
                    Some(layout.expected(0x5)),
                ),
                (
                    "blend_0x6",
                    blend_pass_through(0x6),
                    false,
                    sys::VK_LOGIC_OP_COPY,
                    Some(layout.expected(0x6)),
                ),
                (
                    "alpha_over_rgb_0x7",
                    alpha_over_rgb,
                    false,
                    sys::VK_LOGIC_OP_COPY,
                    Some(layout.expected(0x7)),
                ),
                (
                    "logic_set_0x5",
                    unblended(0x5),
                    true,
                    sys::VK_LOGIC_OP_SET,
                    None,
                ),
            ] {
                let wave_fn = resolve_rt_wave_fn(layout.format, &blend, logic_op_enable);
                let init = layout.init();
                let mut fb = vec![GUARD; bpp + 2];
                fb[1..1 + bpp].copy_from_slice(&init);
                let att = ActiveAttachment {
                    ptr: fb.as_mut_ptr().wrapping_add(1),
                    width: 1,
                    height: 1,
                    row_stride: bpp as u32,
                    bpp: bpp as u32,
                    format: layout.format,
                    samples: 1,
                    ..ActiveAttachment::default()
                };
                unsafe {
                    wave_fn(
                        &att,
                        0,
                        0,
                        0,
                        1,
                        &soa,
                        core::ptr::null(),
                        &blend,
                        [0.0; 4],
                        logic_op,
                    );
                }
                if let Some(ref exp) = expected_opt {
                    assert_eq!(
                        &fb[1..1 + bpp],
                        exp.as_slice(),
                        "wave fmt={} {name}",
                        layout.format
                    );
                } else {
                    for (c, &slot) in layout.slots.iter().enumerate().take(layout.channels) {
                        let off = 1 + slot * layout.width;
                        let expect_byte = if (0x5 & (1 << c)) != 0 { 0xFF } else { 0x80 };
                        if layout.width == 1 {
                            assert_eq!(
                                fb[off], expect_byte,
                                "wave logic fmt={} ch={c}",
                                layout.format
                            );
                        } else {
                            let want = if (0x5 & (1 << c)) != 0 {
                                [0xFF, 0xFF]
                            } else {
                                [0x00, 0x80]
                            };
                            assert_eq!(
                                &fb[off..off + 2],
                                &want,
                                "wave logic fmt={} ch={c}",
                                layout.format
                            );
                        }
                    }
                }
                assert_eq!((fb[0], fb[1 + bpp]), (GUARD, GUARD));

                if let Some(tile_fn) = resolve_rt_tile_fn(layout.format, &blend, logic_op_enable) {
                    let mut tile = vec![0u8; 64 * bpp];
                    for px in 0..64 {
                        tile[px * bpp..(px + 1) * bpp].copy_from_slice(&init);
                    }
                    unsafe {
                        tile_fn(
                            tile.as_mut_ptr(),
                            0,
                            0,
                            8,
                            8,
                            true,
                            0,
                            1,
                            &soa,
                            core::ptr::null(),
                            &blend,
                            [0.0; 4],
                            logic_op,
                        );
                    }
                    assert_eq!(
                        &tile[0..bpp],
                        &fb[1..1 + bpp],
                        "tile vs wave mismatch fmt={} {name}",
                        layout.format
                    );
                }
            }
        }
    }
}
