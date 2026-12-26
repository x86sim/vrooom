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

use vrooom_rast::Z_ORDER_QUAD_OFFSETS;
use vrooom_vk::sys;

use crate::rop::{TileMsaa4, TileU32};
use crate::types::ActiveAttachment;

use super::scalar::{
    d24_to_f32, format_has_depth, read_depth_stencil_sample, D16_INV,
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
        sys::VK_FORMAT_D32_SFLOAT => {
            f32::from_bits((*(tile_ptr as *const TileU32)).0[tlane])
        }
        sys::VK_FORMAT_D24_UNORM_S8_UINT | sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
            d24_to_f32((*(tile_ptr as *const TileU32)).0[tlane])
        }
        sys::VK_FORMAT_D16_UNORM => {
            (*(tile_ptr.add(tlane * 2) as *const u16) as f32) * D16_INV
        }
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => *(tile_ptr.add(tlane * 8) as *const f32),
        sys::VK_FORMAT_D16_UNORM_S8_UINT => {
            ((*(tile_ptr.add(tlane * 4) as *const u32) & 0xFFFF) as f32) * D16_INV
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
        let Some((px, py)) = pixel_in_bounds(
            false,
            tile_px_x,
            tile_px_y,
            att.width,
            att.height,
            tlane,
        ) else {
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
        let Some((px, py)) = pixel_in_bounds(
            false,
            tile_px_x,
            tile_px_y,
            att.width,
            att.height,
            tlane,
        ) else {
            sample_cov[tlane] = 0;
            continue;
        };
        let cov = sample_cov[tlane] & 0xF;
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
