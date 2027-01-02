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

//! Const-generic wave-level Color Render Target ROP accessors, fast sRGB LUTs,
//! full Vulkan blending (including `blendConstants` and `SRC_ALPHA_SATURATE`),
//! all 16 `VkLogicOp` operations, 4× MSAA tile ROP & resolve, and fast color clears.
//!
//! ## Module Map
//! - [`tile`]: `TileU32`, `TileMsaa4`, `TileMsaa4S8`, format tile layout queries,
//!   and sequential scanline linear↔quad-linear fetch/flush helpers.
//! - [`formats`]: Packed color format read/write (`read_rt_const`, `write_rt_const`,
//!   `read_color_pixel_fast`, `write_color_pixel_fast`), logic ops, and full Vulkan blend math.
//! - [`wave`]: Wave & cached-tile ROP writers (`RtWaveFn`, `RtTileFn`) and portable
//!   `fearless_simd` 1× tile blend kernels.
//! - [`msaa_resolve`]: 4× MSAA tile/generic ROP writers, portable `fearless_simd` MSAA4
//!   resolves, and `clear_color_attachment_fast`.

mod formats;
mod msaa_resolve;
mod tile;
mod wave;

#[cfg(test)]
mod tests;

pub use vrooom_vk::{linear_to_srgb_u8, srgb_u8_to_linear};

pub use formats::{
    apply_logic_op, blend_uses_src1, combine_resolve_min_max, format_integer_kind,
    read_color_pixel_fast, write_color_pixel_fast,
};
pub use msaa_resolve::{
    clear_color_attachment_fast, is_byte_unorm_resolve_format, is_integer_color_format,
    resolve_color_attachment_msaa4, resolve_image_region_msaa4, resolve_tile_msaa4_to_dst,
    resolve_tile_msaa4_to_u32, write_rt_attachment_msaa4_generic, write_rt_tile_msaa4_u32,
    write_rt_tile_msaa4_u8,
};
pub use tile::{
    all_sample_cov_full, cached_color_tile_layout, fetch_tile_1x, fetch_tile_32, fetch_tile_msaa4,
    fetch_tile_msaa4_d32s8, fetch_tile_msaa4_u8, flush_supertile_row_32, flush_supertile_row_64,
    flush_tile_1x, flush_tile_32, flush_tile_msaa4, flush_tile_msaa4_d32s8, flush_tile_msaa4_u8,
    is_cached_color_32_format, is_opaque_full_blend, TileMsaa4, TileMsaa4S8, TileU32,
};
#[cfg(test)]
pub use wave::write_rt_tile_u32;
pub use wave::{
    classify_rop_mode, is_noop_alpha_over_wave, is_noop_solid_color, resolve_rt_tile_fn,
    resolve_rt_wave_fn, rt_tile_gouraud_u32, rt_tile_solid_u32, tile_bounds_zmask, GouraudPlane,
    RtTileFn, RtWaveFn,
};
