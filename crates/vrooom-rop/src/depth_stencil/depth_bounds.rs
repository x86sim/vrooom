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

//! Vulkan depth bounds test: discard samples whose *stored* depth is outside
//! `[minDepthBounds, maxDepthBounds]` (Vulkan §28.8). Runs before stencil/depth.

use fearless_simd::prelude::*;
use vrooom_rast::Z_ORDER_QUAD_OFFSETS;
use vrooom_vk::sys;

use crate::rop::{tile_bounds_zmask, TileMsaa4};
use crate::types::ActiveAttachment;

use super::scalar::{
    d24_to_f32, format_has_depth, read_depth_stencil_sample, D16_INV, D24_INV_F64,
};

/// Pipeline / dynamic depth-bounds state consumed by the ROP.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DepthBounds {
    pub enable: bool,
    pub min: f32,
    pub max: f32,
}

impl DepthBounds {
    pub const DISABLED: Self = Self {
        enable: false,
        min: 0.0,
        max: 1.0,
    };

    /// Inclusive `[min, max]` against stored depth. Disabled bounds always pass.
    /// NaN stored depth fails an enabled test (`NaN` comparisons are false).
    #[inline(always)]
    pub fn contains(self, z: f32) -> bool {
        if !self.enable {
            return true;
        }
        z >= self.min && z <= self.max
    }
}

impl Default for DepthBounds {
    fn default() -> Self {
        Self::DISABLED
    }
}

#[inline(always)]
unsafe fn read_depth_tile_1x(tile_ptr: *const u8, format: sys::VkFormat, tlane: usize) -> f32 {
    match format {
        sys::VK_FORMAT_D32_SFLOAT => f32::from_bits(core::ptr::read_unaligned(
            tile_ptr.add(tlane * 4) as *const u32,
        )),
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => d24_to_f32(
            core::ptr::read_unaligned(tile_ptr.add(tlane * 4) as *const u32),
        ),
        sys::VK_FORMAT_D16_UNORM => {
            (core::ptr::read_unaligned(tile_ptr.add(tlane * 2) as *const u16) as f32) * D16_INV
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            core::ptr::read_unaligned(tile_ptr.add(tlane * 8) as *const f32)
        }
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            ((core::ptr::read_unaligned(tile_ptr.add(tlane * 4) as *const u32) & 0xFFFF) as f32)
                * D16_INV
        }
        _ => 1.0,
    }
}

#[inline(always)]
fn pixel_in_bounds(
    interior: bool,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    tlane: usize,
) -> Option<(i32, i32)> {
    let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
    let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
    let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
    if !interior && (px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height) {
        return None;
    }
    Some((px, py))
}

#[inline(always)]
unsafe fn apply_depth_bounds_tile_1x_simd<S: Simd>(
    simd: S,
    tile_ptr: *const u8,
    format: sys::VkFormat,
    eff_mask: u64,
    min_b: f32,
    max_b: f32,
) -> u64 {
    let min_v = S::f32s::splat(simd, min_b);
    let max_v = S::f32s::splat(simd, max_b);
    let w = S::f32s::LEN;
    let chunk_bits = (1u64 << w) - 1;
    let wb = w * 4;
    let mut surviving = 0u64;
    let mut lane = 0usize;
    match format {
        sys::VK_FORMAT_D32_SFLOAT => {
            let tile = core::slice::from_raw_parts(tile_ptr, 64 * 4);
            while lane < 64 {
                let mc = (eff_mask >> lane) & chunk_bits;
                if mc != 0 {
                    let b = lane * 4;
                    let z = S::u8s::from_slice(simd, &tile[b..b + wb]).bitcast::<S::f32s>();
                    let pass = z.simd_ge(min_v) & z.simd_le(max_v);
                    surviving |= (pass.to_bitmask() & mc) << lane;
                }
                lane += w;
            }
        }
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            let tile = core::slice::from_raw_parts(tile_ptr, 64 * 4);
            let d24_mask = S::u32s::splat(simd, 0x00FF_FFFF);
            let inv64 = S::f64s::splat(simd, D24_INV_F64);
            while lane < 64 {
                let mc = (eff_mask >> lane) & chunk_bits;
                if mc != 0 {
                    let b = lane * 4;
                    let raw =
                        S::u8s::from_slice(simd, &tile[b..b + wb]).bitcast::<S::u32s>() & d24_mask;
                    let (z_lo, z_hi) = S::f32s::float_from(raw.bitcast::<S::i32s>()).widen();
                    let z = (z_lo * inv64).narrow(z_hi * inv64);
                    let pass = z.simd_ge(min_v) & z.simd_le(max_v);
                    surviving |= (pass.to_bitmask() & mc) << lane;
                }
                lane += w;
            }
        }
        sys::VK_FORMAT_D16_UNORM => {
            let tile = core::slice::from_raw_parts(tile_ptr, 64 * 2);
            let inv = S::f32s::splat(simd, D16_INV);
            while lane < 64 {
                let mc = (eff_mask >> lane) & chunk_bits;
                if mc != 0 {
                    let mut tmp = [0i32; 16];
                    for i in 0..w {
                        let o = (lane + i) * 2;
                        tmp[i] = u16::from_ne_bytes([tile[o], tile[o + 1]]) as i32;
                    }
                    let z = S::f32s::float_from(S::i32s::from_slice(simd, &tmp[..w])) * inv;
                    let pass = z.simd_ge(min_v) & z.simd_le(max_v);
                    surviving |= (pass.to_bitmask() & mc) << lane;
                }
                lane += w;
            }
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
            let tile = core::slice::from_raw_parts(tile_ptr, 64 * 8);
            while lane < 64 {
                let mc = (eff_mask >> lane) & chunk_bits;
                if mc != 0 {
                    let b = lane * 8;
                    let lo = S::u8s::from_slice(simd, &tile[b..b + wb]).bitcast::<S::u32s>();
                    let hi =
                        S::u8s::from_slice(simd, &tile[b + wb..b + 2 * wb]).bitcast::<S::u32s>();
                    let (z_u, _) = lo.deinterleave(hi);
                    let z = z_u.bitcast::<S::f32s>();
                    let pass = z.simd_ge(min_v) & z.simd_le(max_v);
                    surviving |= (pass.to_bitmask() & mc) << lane;
                }
                lane += w;
            }
        }
        _ => unreachable!("caller guards supported depth_bounds formats"),
    }
    surviving
}

crate::define_simd_dispatch! {
    unsafe fn apply_depth_bounds_tile_1x_fast(
        tile_ptr: *const u8,
        format: sys::VkFormat,
        eff_mask: u64,
        min_b: f32,
        max_b: f32,
    ) -> u64 => apply_depth_bounds_tile_1x_simd
}

/// Filter a 1× wave live mask against stored depth in an L1-resident depth tile.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn apply_depth_bounds_tile_1x(
    tile_ptr: *const u8,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    bounds: DepthBounds,
) -> u64 {
    if !bounds.enable || !format_has_depth(format) || live_mask == 0 {
        return live_mask;
    }
    let fast_fmt = matches!(
        format,
        sys::VK_FORMAT_D32_SFLOAT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_X8_D24_UNORM_PACK32
            | sys::VK_FORMAT_D16_UNORM
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    );
    if quad_base == 0 && fast_fmt {
        let eff_mask = if interior {
            live_mask
        } else {
            live_mask & tile_bounds_zmask(tile_px_x, tile_px_y, width, height)
        };
        if eff_mask == 0 {
            return 0;
        }
        return apply_depth_bounds_tile_1x_fast(tile_ptr, format, eff_mask, bounds.min, bounds.max);
    }
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if pixel_in_bounds(interior, tile_px_x, tile_px_y, width, height, tlane).is_none() {
            continue;
        }
        let za = read_depth_tile_1x(tile_ptr, format, tlane);
        if bounds.contains(za) {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

/// Filter a 1× wave live mask against stored depth in a linear attachment.
#[inline]
pub unsafe fn apply_depth_bounds_attachment_1x(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    bounds: DepthBounds,
) -> u64 {
    if !bounds.enable || !format_has_depth(att.format) || live_mask == 0 || att.ptr.is_null() {
        return live_mask;
    }
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let Some((px, py)) =
            pixel_in_bounds(false, tile_px_x, tile_px_y, att.width, att.height, tlane)
        else {
            continue;
        };
        let (za, _) = read_depth_stencil_sample(att, px as u32, py as u32, 0);
        if bounds.contains(za) {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

#[inline(always)]
fn msaa_depth_from_u32(format: sys::VkFormat, raw: u32) -> f32 {
    if format == sys::VK_FORMAT_D32_SFLOAT || format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT {
        f32::from_bits(raw)
    } else {
        d24_to_f32(raw)
    }
}

/// Filter 4× MSAA sample coverage against stored per-sample depth in an L1 `TileMsaa4`.
/// Updates `sample_cov` in place and returns the surviving pixel live mask.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn apply_depth_bounds_tile_msaa4(
    tile: &TileMsaa4,
    packed: u64,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
    bounds: DepthBounds,
) -> u64 {
    if !bounds.enable || !format_has_depth(format) || live_mask == 0 {
        return live_mask;
    }
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        if pixel_in_bounds(interior, tile_px_x, tile_px_y, width, height, tlane).is_none() {
            sample_cov[tlane] = 0;
            continue;
        }
        let cov = sample_cov[tlane] & 0xF;
        if cov == 0 {
            continue;
        }
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let is_packed = (packed & (1u64 << tlane)) != 0;
        if is_packed {
            let za = msaa_depth_from_u32(format, tile.0[s0_idx]);
            if bounds.contains(za) {
                surviving |= 1u64 << lane;
            } else {
                sample_cov[tlane] = 0;
            }
            continue;
        }
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let za = msaa_depth_from_u32(format, tile.0[s0_idx + (s << 2)]);
            if bounds.contains(za) {
                pass_cov |= 1u8 << s;
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

/// Filter 4× MSAA sample coverage against stored depth in a linear attachment.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn apply_depth_bounds_attachment_msaa4(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
    bounds: DepthBounds,
) -> u64 {
    if !bounds.enable || !format_has_depth(att.format) || live_mask == 0 || att.ptr.is_null() {
        return live_mask;
    }
    let valid_sample_mask = (1u8 << att.samples.clamp(1, 4)) - 1;
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let Some((px, py)) =
            pixel_in_bounds(false, tile_px_x, tile_px_y, att.width, att.height, tlane)
        else {
            sample_cov[tlane] = 0;
            continue;
        };
        let cov = sample_cov[tlane] & valid_sample_mask;
        if cov == 0 {
            continue;
        }
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let (za, _) = read_depth_stencil_sample(att, px as u32, py as u32, s);
            if bounds.contains(za) {
                pass_cov |= 1u8 << s;
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_bounds_tile_1x_d16s8_filters_and_all_formats_handle_unaligned_and_nan() {
        let bounds = DepthBounds {
            enable: true,
            min: 0.25,
            max: 0.75,
        };
        let formats = [
            (sys::VK_FORMAT_D32_SFLOAT, 4usize),
            (sys::VK_FORMAT_D24_UNORM_S8_UINT, 4usize),
            (sys::VK_FORMAT_D16_UNORM, 2usize),
            (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, 8usize),
            (sys::VK_FORMAT_D16_UNORM_S8_UINT, 4usize),
        ];
        for (fmt, stride) in formats {
            // Deliberately misalign by +1 byte to verify zero alignment UB.
            let mut backing = vec![0xA5u8; 64 * stride + 3];
            let ptr = unsafe { backing.as_mut_ptr().add(1) };
            let mut expected_mask = 0u64;
            for lane in 0..64usize {
                let z_in = if lane == 13
                    && matches!(
                        fmt,
                        sys::VK_FORMAT_D32_SFLOAT | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
                    ) {
                    f32::NAN
                } else {
                    (lane as f32) / 63.0
                };
                unsafe {
                    match fmt {
                        sys::VK_FORMAT_D32_SFLOAT => {
                            core::ptr::write_unaligned(
                                ptr.add(lane * 4) as *mut u32,
                                z_in.to_bits(),
                            );
                        }
                        sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                            let d24 = ((z_in * 16_777_215.0).round() as u32) & 0x00FF_FFFF;
                            core::ptr::write_unaligned(
                                ptr.add(lane * 4) as *mut u32,
                                d24 | ((lane as u32) << 24),
                            );
                        }
                        sys::VK_FORMAT_D16_UNORM => {
                            let d16 = (z_in * 65535.0).round() as u16;
                            core::ptr::write_unaligned(ptr.add(lane * 2) as *mut u16, d16);
                        }
                        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                            core::ptr::write_unaligned(ptr.add(lane * 8) as *mut f32, z_in);
                            core::ptr::write_unaligned(
                                ptr.add(lane * 8 + 4) as *mut u32,
                                lane as u32,
                            );
                        }
                        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
                            let d16 = (z_in * 65535.0).round() as u32;
                            core::ptr::write_unaligned(
                                ptr.add(lane * 4) as *mut u32,
                                d16 | ((lane as u32) << 16),
                            );
                        }
                        _ => unreachable!(),
                    }
                    let decoded = read_depth_tile_1x(ptr, fmt, lane);
                    if bounds.contains(decoded) {
                        expected_mask |= 1u64 << lane;
                    }
                }
            }
            assert_ne!(expected_mask, 0);
            assert_ne!(expected_mask, u64::MAX);
            let got = unsafe {
                apply_depth_bounds_tile_1x(ptr, fmt, 0, 0, 64, 64, true, 0, u64::MAX, bounds)
            };
            assert_eq!(got, expected_mask, "depth bounds mismatch for format {fmt}");
        }
    }
}
