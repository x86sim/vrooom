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

use fearless_simd::{f32x4, prelude::*};
use vrooom_rast::Z_ORDER_QUAD_OFFSETS;
use vrooom_vk::{linear_to_srgb_lut, sys, SRGB_TO_LINEAR_TABLE};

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

/// Fast pre-fetch check: returns `true` when every surviving lane in `soa` produces an exact
/// identity no-op color blend (`src_alpha == 0` under `SRC_ALPHA / ONE_MINUS_SRC_ALPHA`, or
/// `src_alpha <= 0` for UNORM formats clamped to `[0, 1]`), allowing the caller to skip fetching,
/// blending, and dirtying the tile altogether.
#[inline(always)]
fn all_256_le_zero_simd<S: Simd>(simd: S, soa: &[f32; 256]) -> bool {
    let zero = S::f32s::splat(simd, 0.0);
    let w = S::f32s::LEN;
    // Check alpha plane [192..256] first so visible waves reject early.
    for &start in &[192usize, 0, 64, 128] {
        let mut i = 0usize;
        while i < 64 {
            if !S::f32s::from_slice(simd, &soa[start + i..start + i + w])
                .simd_le(zero)
                .all_true()
            {
                return false;
            }
            i += w;
        }
    }
    true
}

#[inline(always)]
fn alpha_64_le_zero_simd<S: Simd>(simd: S, soa: &[f32; 256]) -> bool {
    let zero = S::f32s::splat(simd, 0.0);
    let w = S::f32s::LEN;
    let mut i = 0usize;
    while i < 64 {
        if !S::f32s::from_slice(simd, &soa[192 + i..192 + i + w])
            .simd_le(zero)
            .all_true()
        {
            return false;
        }
        i += w;
    }
    true
}

#[inline(always)]
fn alpha_64_zero_rgb_finite_simd<S: Simd>(simd: S, soa: &[f32; 256]) -> bool {
    let abs_mask = S::i32s::splat(simd, 0x7FFF_FFFF_i32);
    let zero_i = S::i32s::splat(simd, 0);
    let inf_bits = S::i32s::splat(simd, 0x7F80_0000_i32);
    let w = S::f32s::LEN;
    // Check alpha plane [192..256] first so visible waves reject early without loading RGB.
    let mut i = 0usize;
    while i < 64 {
        let a_abs =
            S::f32s::from_slice(simd, &soa[192 + i..192 + i + w]).bitcast::<S::i32s>() & abs_mask;
        if !a_abs.simd_eq(zero_i).all_true() {
            return false;
        }
        i += w;
    }
    // Verify contiguous RGB planes [0..192] are all finite (abs bits < 0x7F80_0000).
    let mut j = 0usize;
    while j < 192 {
        let v_abs = S::f32s::from_slice(simd, &soa[j..j + w]).bitcast::<S::i32s>() & abs_mask;
        if !v_abs.simd_lt(inf_bits).all_true() {
            return false;
        }
        j += w;
    }
    true
}

#[inline(always)]
fn all_256_zero_simd<S: Simd>(simd: S, soa: &[f32; 256]) -> bool {
    let abs_mask = S::i32s::splat(simd, 0x7FFF_FFFF_i32);
    let zero_i = S::i32s::splat(simd, 0);
    let w = S::f32s::LEN;
    // Check alpha plane [192..256] first so visible waves reject early.
    let mut i = 0usize;
    while i < 64 {
        let a_abs =
            S::f32s::from_slice(simd, &soa[192 + i..192 + i + w]).bitcast::<S::i32s>() & abs_mask;
        if !a_abs.simd_eq(zero_i).all_true() {
            return false;
        }
        i += w;
    }
    // Check contiguous RGB planes [0..192] for exact +/-0.0.
    let mut j = 0usize;
    while j < 192 {
        let v_abs = S::f32s::from_slice(simd, &soa[j..j + w]).bitcast::<S::i32s>() & abs_mask;
        if !v_abs.simd_eq(zero_i).all_true() {
            return false;
        }
        j += w;
    }
    true
}

crate::define_simd_dispatch! {
    unsafe fn all_256_le_zero_dispatch(soa: &[f32; 256]) -> bool => all_256_le_zero_simd
}

crate::define_simd_dispatch! {
    unsafe fn alpha_64_le_zero_dispatch(soa: &[f32; 256]) -> bool => alpha_64_le_zero_simd
}

crate::define_simd_dispatch! {
    unsafe fn alpha_64_zero_rgb_finite_dispatch(soa: &[f32; 256]) -> bool => alpha_64_zero_rgb_finite_simd
}

crate::define_simd_dispatch! {
    unsafe fn all_256_zero_dispatch(soa: &[f32; 256]) -> bool => all_256_zero_simd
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
    if mode == MODE_PREMUL_OVER {
        if surviving_mask == u64::MAX {
            if clamped_unorm {
                return unsafe { all_256_le_zero_dispatch(soa) };
            }
            if soa[192] != 0.0 {
                return false;
            }
            return unsafe { all_256_zero_dispatch(soa) };
        }
        let mut m = surviving_mask;
        if clamped_unorm {
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if !(soa[lane] <= 0.0
                    && soa[64 + lane] <= 0.0
                    && soa[128 + lane] <= 0.0
                    && soa[192 + lane] <= 0.0)
                {
                    return false;
                }
            }
        } else {
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if soa[lane] != 0.0
                    || soa[64 + lane] != 0.0
                    || soa[128 + lane] != 0.0
                    || soa[192 + lane] != 0.0
                {
                    return false;
                }
            }
        }
        return true;
    }
    if !matches!(
        mode,
        MODE_ALPHA_OVER | MODE_ALPHA_OVER_SAME | MODE_ALPHA_OVER_RGB
    ) {
        return false;
    }
    if surviving_mask == u64::MAX {
        if clamped_unorm {
            if !(soa[192] <= 0.0) {
                return false;
            }
            return unsafe { alpha_64_le_zero_dispatch(soa) };
        }
        // For unclamped float formats, `Inf * 0.0` or `NaN * 0.0` yields `NaN` in IEEE-754
        // blending, so only skip when alpha is exact 0.0 AND RGB are all finite.
        if soa[192] != 0.0 {
            return false;
        }
        return unsafe { alpha_64_zero_rgb_finite_dispatch(soa) };
    }
    let mut m = surviving_mask;
    if clamped_unorm {
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            if !(soa[192 + lane] <= 0.0) {
                return false;
            }
        }
    } else {
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            if soa[192 + lane] != 0.0
                || !soa[lane].is_finite()
                || !soa[64 + lane].is_finite()
                || !soa[128 + lane].is_finite()
            {
                return false;
            }
        }
    }
    true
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

    // Fast portable SIMD path for full 8×8 interior RGBA8/BGRA8 tiles via the shared
    // tile-ROP kernels + sequential 32-byte scanline gather/scatter.
    if surviving_mask == u64::MAX
        && quad_base == 0
        && tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
        && (FMT == sys::VK_FORMAT_R8G8B8A8_UNORM || FMT == sys::VK_FORMAT_B8G8R8A8_UNORM)
        && (MODE == MODE_OPAQUE_FULL || MODE == MODE_ALPHA_OVER)
    {
        let mut tmp = TileU32([0u32; 64]);
        if MODE == MODE_OPAQUE_FULL {
            if FMT == sys::VK_FORMAT_B8G8R8A8_UNORM {
                rt_tile_opaque_fast::<true, true, false>(&mut tmp, u64::MAX, rt_color_soa, 0);
            } else {
                rt_tile_opaque_fast::<false, true, false>(&mut tmp, u64::MAX, rt_color_soa, 0);
            }
        } else {
            fetch_tile_32(att, tile_px_x, tile_px_y, true, &mut tmp);
            if FMT == sys::VK_FORMAT_B8G8R8A8_UNORM {
                rt_tile_alpha_over_fast::<true, false, false, true>(
                    &mut tmp,
                    u64::MAX,
                    rt_color_soa,
                );
            } else {
                rt_tile_alpha_over_fast::<false, false, false, true>(
                    &mut tmp,
                    u64::MAX,
                    rt_color_soa,
                );
            }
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

/// Opaque UNORM8 write (full or partial color write mask via `const MASKED`).
/// When `MASKED == false`, LLVM constant-folds away the destination read and byte blend
/// on full-coverage chunks (`FULL || mc == chunk_bits`).
/// Exact half-up rounding for non-negative `f32` SIMD lanes (bit-exact with `f32::round()`,
/// avoiding IEEE-754 double-rounding on `pred(0.5) + 0.5 -> 1.0` even on non-FMA CPUs).
#[inline(always)]
fn round_nonneg_to_u32_simd<S: Simd>(simd: S, x: S::f32s, half: S::f32s) -> S::u32s {
    let one = S::f32s::splat(simd, 1.0);
    let fl = x.floor();
    let up = (x - fl).simd_ge(half);
    S::i32s::truncate_from(up.select(fl + one, fl)).bitcast::<S::u32s>()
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
    if quad_base == 0 && interior {
        if surviving_mask == u64::MAX {
            match mode {
                MODE_OPAQUE_FULL => {
                    rt_tile_opaque_fast::<IS_BGRA, true, false>(tile, surviving_mask, soa, 0);
                    return;
                }
                MODE_OPAQUE_MASKED => {
                    let byte_mask = write_mask_byte_mask::<IS_BGRA>(blend.write_mask);
                    if byte_mask != 0 {
                        rt_tile_opaque_fast::<IS_BGRA, true, true>(
                            tile,
                            surviving_mask,
                            soa,
                            byte_mask,
                        );
                    }
                    return;
                }
                MODE_ALPHA_OVER => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, false, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_ALPHA_OVER_SAME => {
                    rt_tile_alpha_over_fast::<IS_BGRA, true, false, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_ALPHA_OVER_RGB => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, true, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_PREMUL_OVER => {
                    rt_tile_premul_over_fast::<IS_BGRA, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_ADDITIVE => {
                    rt_tile_additive_fast::<IS_BGRA, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_MODULATE => {
                    rt_tile_modulate_fast::<IS_BGRA, false, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_MODULATE_2X => {
                    rt_tile_modulate_fast::<IS_BGRA, true, true>(tile, surviving_mask, soa);
                    return;
                }
                MODE_SRC_ALPHA_ADD => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_SRC_ALPHA_ADD, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_ONE_SRC_ALPHA => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_ONE_SRC_ALPHA, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_INV_SRC_COLOR => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_INV_SRC_COLOR, true>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                _ => {}
            }
        } else if surviving_mask != 0 {
            match mode {
                MODE_OPAQUE_FULL => {
                    rt_tile_opaque_fast::<IS_BGRA, false, false>(tile, surviving_mask, soa, 0);
                    return;
                }
                MODE_OPAQUE_MASKED => {
                    let byte_mask = write_mask_byte_mask::<IS_BGRA>(blend.write_mask);
                    if byte_mask != 0 {
                        rt_tile_opaque_fast::<IS_BGRA, false, true>(
                            tile,
                            surviving_mask,
                            soa,
                            byte_mask,
                        );
                    }
                    return;
                }
                MODE_ALPHA_OVER => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, false, false>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_ALPHA_OVER_SAME => {
                    rt_tile_alpha_over_fast::<IS_BGRA, true, false, false>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_ALPHA_OVER_RGB => {
                    rt_tile_alpha_over_fast::<IS_BGRA, false, true, false>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_PREMUL_OVER => {
                    rt_tile_premul_over_fast::<IS_BGRA, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_ADDITIVE => {
                    rt_tile_additive_fast::<IS_BGRA, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_MODULATE => {
                    rt_tile_modulate_fast::<IS_BGRA, false, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_MODULATE_2X => {
                    rt_tile_modulate_fast::<IS_BGRA, true, false>(tile, surviving_mask, soa);
                    return;
                }
                MODE_SRC_ALPHA_ADD => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_SRC_ALPHA_ADD, false>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_ONE_SRC_ALPHA => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_ONE_SRC_ALPHA, false>(
                        tile,
                        surviving_mask,
                        soa,
                    );
                    return;
                }
                MODE_INV_SRC_COLOR => {
                    rt_tile_extra_blend_fast::<IS_BGRA, MODE_INV_SRC_COLOR, false>(
                        tile,
                        surviving_mask,
                        soa,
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
    macro_rules! dispatch_srgb_interior {
        ($is_bgra:literal) => {
            if surviving_mask == u64::MAX {
                match mode {
                    MODE_OPAQUE_FULL => {
                        rt_tile_srgb_opaque_fast::<$is_bgra, true, false>(
                            tile,
                            surviving_mask,
                            soa,
                            0,
                        );
                        return;
                    }
                    MODE_OPAQUE_MASKED => {
                        let byte_mask = write_mask_byte_mask::<$is_bgra>(blend.write_mask);
                        if byte_mask != 0 {
                            rt_tile_srgb_opaque_fast::<$is_bgra, true, true>(
                                tile,
                                surviving_mask,
                                soa,
                                byte_mask,
                            );
                        }
                        return;
                    }
                    MODE_ALPHA_OVER => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER, true>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    MODE_ALPHA_OVER_SAME => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER_SAME, true>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    MODE_ALPHA_OVER_RGB => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER_RGB, true>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    MODE_PREMUL_OVER => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_PREMUL_OVER, true>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    MODE_ADDITIVE => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ADDITIVE, true>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    _ => {}
                }
            } else if surviving_mask != 0 {
                match mode {
                    MODE_OPAQUE_FULL => {
                        rt_tile_srgb_opaque_fast::<$is_bgra, false, false>(
                            tile,
                            surviving_mask,
                            soa,
                            0,
                        );
                        return;
                    }
                    MODE_OPAQUE_MASKED => {
                        let byte_mask = write_mask_byte_mask::<$is_bgra>(blend.write_mask);
                        if byte_mask != 0 {
                            rt_tile_srgb_opaque_fast::<$is_bgra, false, true>(
                                tile,
                                surviving_mask,
                                soa,
                                byte_mask,
                            );
                        }
                        return;
                    }
                    MODE_ALPHA_OVER => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER, false>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    MODE_ALPHA_OVER_SAME => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER_SAME, false>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    MODE_ALPHA_OVER_RGB => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ALPHA_OVER_RGB, false>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    MODE_PREMUL_OVER => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_PREMUL_OVER, false>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    MODE_ADDITIVE => {
                        rt_tile_srgb_blend_fast::<$is_bgra, MODE_ADDITIVE, false>(
                            tile,
                            surviving_mask,
                            soa,
                        );
                        return;
                    }
                    _ => {}
                }
            }
        };
    }
    if quad_base == 0 && interior {
        if FMT == sys::VK_FORMAT_B8G8R8A8_SRGB {
            dispatch_srgb_interior!(true);
        } else {
            dispatch_srgb_interior!(false);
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

#[inline(always)]
fn rt_tile_a2b10g10r10_opaque_simd<S: Simd>(simd: S, tile: &mut TileU32, soa: &[f32; 256]) {
    let c1023 = S::f32s::splat(simd, 1023.0);
    let c3 = S::f32s::splat(simd, 3.0);
    let half = S::f32s::splat(simd, 0.5);
    let w = S::f32s::LEN;
    let mut lane = 0usize;
    while lane < 64 {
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
        packed.store_slice(&mut tile.0[lane..lane + w]);
        lane += w;
    }
}

#[inline(always)]
fn rt_tile_a2b10g10r10_blend_simd<S: Simd, const MODE: u8>(
    simd: S,
    tile: &mut TileU32,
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
    let mut lane = 0usize;
    while lane < 64 {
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
        let ri = S::i32s::truncate_from(clamp_unit_f32(simd, or_).mul_add(c1023, half))
            .bitcast::<S::u32s>();
        let gi = S::i32s::truncate_from(clamp_unit_f32(simd, og).mul_add(c1023, half))
            .bitcast::<S::u32s>();
        let bi = S::i32s::truncate_from(clamp_unit_f32(simd, ob).mul_add(c1023, half))
            .bitcast::<S::u32s>();
        let ai =
            S::i32s::truncate_from(clamp_unit_f32(simd, oa).mul_add(c3, half)).bitcast::<S::u32s>();
        let packed = (ri | (gi << 10)) | ((bi << 20) | (ai << 30));
        packed.store_slice(&mut tile.0[lane..lane + w]);
        lane += w;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_a2b10g10r10_opaque_fast(tile: &mut TileU32, soa: &[f32; 256]) => rt_tile_a2b10g10r10_opaque_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_a2b10g10r10_blend_fast<const MODE: u8>(tile: &mut TileU32, soa: &[f32; 256]) => rt_tile_a2b10g10r10_blend_simd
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
    if surviving_mask == u64::MAX && quad_base == 0 && interior {
        match mode {
            MODE_OPAQUE_FULL => {
                rt_tile_a2b10g10r10_opaque_fast(tile, soa);
                return;
            }
            MODE_ALPHA_OVER => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_SAME => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER_SAME>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_RGB => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_ALPHA_OVER_RGB>(tile, soa);
                return;
            }
            MODE_PREMUL_OVER => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_PREMUL_OVER>(tile, soa);
                return;
            }
            MODE_ADDITIVE => {
                rt_tile_a2b10g10r10_blend_fast::<MODE_ADDITIVE>(tile, soa);
                return;
            }
            _ => {}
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

#[inline(always)]
unsafe fn rt_tile_rgba32f_opaque_full_simd<S: Simd>(simd: S, tile_ptr: *mut u8, soa: &[f32; 256]) {
    let dst = core::slice::from_raw_parts_mut(tile_ptr as *mut f32, 256);
    let mut lane = 0usize;
    while lane < 64 {
        let r = f32x4::from_slice(simd, &soa[lane..lane + 4]);
        let g = f32x4::from_slice(simd, &soa[64 + lane..68 + lane]);
        let b = f32x4::from_slice(simd, &soa[128 + lane..132 + lane]);
        let a = f32x4::from_slice(simd, &soa[192 + lane..196 + lane]);
        f32x4::store_four_interleaved([r, g, b, a], &mut dst[lane * 4..lane * 4 + 16]);
        lane += 4;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_rgba32f_opaque_full_fast(tile_ptr: *mut u8, soa: &[f32; 256]) => rt_tile_rgba32f_opaque_full_simd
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

    if FMT == sys::VK_FORMAT_R32G32B32A32_SFLOAT
        && MODE == MODE_OPAQUE_FULL
        && interior
        && quad_base == 0
        && surviving_mask == u64::MAX
    {
        rt_tile_rgba32f_opaque_full_fast(tile_ptr, soa);
        return;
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
