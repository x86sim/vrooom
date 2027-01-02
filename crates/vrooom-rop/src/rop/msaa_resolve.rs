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

//! 4× MSAA tile/generic ROP writers, portable `fearless_simd` MSAA4 resolves, and fast color clears.

use fearless_simd::{prelude::*, u32x8, u8x32};
use vrooom_rast::{PixelRect, Z_ORDER_QUAD_OFFSETS};
use vrooom_sched::morton_tile_idx;
use vrooom_vk::sys;
use vrooom_vk::{f16_to_f32_bits, f32_to_f16_bits, linear_to_srgb_u8, srgb_u8_to_linear};

use crate::types::{ActiveAttachment, ColorBlendState, FastClearPlane, MsaaPackedTable};

use super::formats::*;
use super::tile::*;
use super::wave::*;

/// Encode a single 32bpp cached-format RGBA pixel to `u32` (for opaque fast-path writes).
#[inline(always)]
pub(super) unsafe fn encode_word_32(format: sys::VkFormat, src: [f32; 4]) -> u32 {
    let mut w = 0u32;
    let p = (&mut w as *mut u32) as *mut u8;
    match format {
        sys::VK_FORMAT_B8G8R8A8_UNORM => pack_unorm8_rgba_u32::<true>(
            f32_to_u8_unorm(src[0]) as u32,
            f32_to_u8_unorm(src[1]) as u32,
            f32_to_u8_unorm(src[2]) as u32,
            f32_to_u8_unorm(src[3]) as u32,
        ),
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            pack_unorm8_rgba_u32::<false>(
                f32_to_u8_unorm(src[0]) as u32,
                f32_to_u8_unorm(src[1]) as u32,
                f32_to_u8_unorm(src[2]) as u32,
                f32_to_u8_unorm(src[3]) as u32,
            )
        }
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_SRGB }>(p, src);
            w
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => {
            write_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_SRGB }>(p, src);
            w
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            write_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(p, src);
            w
        }
        _ => {
            write_color_pixel_fast(p, format, src);
            w
        }
    }
}

/// Apply full Vulkan ROP (opaque, blend, write mask, or logic op) to a single 32bpp sample word.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn apply_rop_word_32(
    dst_word: &mut u32,
    format: sys::VkFormat,
    mode: u8,
    src: [f32; 4],
    src1: [f32; 4],
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    if mode == MODE_OPAQUE_FULL {
        *dst_word = encode_word_32(format, src);
        return;
    }
    match format {
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => match mode {
            MODE_ALPHA_OVER => {
                *dst_word = blend_alpha_over_u32_fx16::<false, false>(src, *dst_word);
                return;
            }
            MODE_ALPHA_OVER_SAME => {
                *dst_word = blend_alpha_over_u32_fx16::<false, true>(src, *dst_word);
                return;
            }
            MODE_ALPHA_OVER_RGB => {
                let prev = *dst_word;
                let blended = blend_alpha_over_u32_fx16::<false, false>(src, prev);
                *dst_word = (blended & 0x00FF_FFFF) | (prev & 0xFF00_0000);
                return;
            }
            MODE_PREMUL_OVER => {
                *dst_word = blend_premul_over_u32_fx16::<false>(src, *dst_word);
                return;
            }
            MODE_ADDITIVE => {
                *dst_word = blend_additive_u32_fx8::<false>(src, *dst_word);
                return;
            }
            MODE_MODULATE => {
                *dst_word = blend_modulate_u32_fx16::<false, false>(src, *dst_word);
                return;
            }
            MODE_MODULATE_2X => {
                *dst_word = blend_modulate_u32_fx16::<false, true>(src, *dst_word);
                return;
            }
            _ => {}
        },
        sys::VK_FORMAT_B8G8R8A8_UNORM => match mode {
            MODE_ALPHA_OVER => {
                *dst_word = blend_alpha_over_u32_fx16::<true, false>(src, *dst_word);
                return;
            }
            MODE_ALPHA_OVER_SAME => {
                *dst_word = blend_alpha_over_u32_fx16::<true, true>(src, *dst_word);
                return;
            }
            MODE_ALPHA_OVER_RGB => {
                let prev = *dst_word;
                let blended = blend_alpha_over_u32_fx16::<true, false>(src, prev);
                *dst_word = (blended & 0x00FF_FFFF) | (prev & 0xFF00_0000);
                return;
            }
            MODE_PREMUL_OVER => {
                *dst_word = blend_premul_over_u32_fx16::<true>(src, *dst_word);
                return;
            }
            MODE_ADDITIVE => {
                *dst_word = blend_additive_u32_fx8::<true>(src, *dst_word);
                return;
            }
            MODE_MODULATE => {
                *dst_word = blend_modulate_u32_fx16::<true, false>(src, *dst_word);
                return;
            }
            MODE_MODULATE_2X => {
                *dst_word = blend_modulate_u32_fx16::<true, true>(src, *dst_word);
                return;
            }
            _ => {}
        },
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => match mode {
            MODE_ALPHA_OVER | MODE_ALPHA_OVER_SAME | MODE_ALPHA_OVER_RGB => {
                let prev = *dst_word;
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
                let ai_bits = if mode == MODE_ALPHA_OVER_RGB {
                    prev & 0xC000_0000
                } else {
                    let da = (prev >> 30) as f32 * (1.0 / 3.0);
                    let oa = if mode == MODE_ALPHA_OVER {
                        sa + da * inv_sa
                    } else {
                        sa * sa + da * inv_sa
                    };
                    (((clamp_unit_scalar(oa) * 3.0).round() as u32) & 3) << 30
                };
                *dst_word = ri | (gi << 10) | (bi << 20) | ai_bits;
                return;
            }
            MODE_PREMUL_OVER => {
                let prev = *dst_word;
                let sa = clamp_unit_scalar(src[3]);
                let inv_sa = 1.0 - sa;
                let sr = clamp_unit_scalar(src[0]);
                let sg = clamp_unit_scalar(src[1]);
                let sb = clamp_unit_scalar(src[2]);
                let dr = (prev & 0x3FF) as f32 * (1.0 / 1023.0);
                let dg = ((prev >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                let db = ((prev >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                let da = (prev >> 30) as f32 * (1.0 / 3.0);
                let ri = (clamp_unit_scalar(sr + dr * inv_sa) * 1023.0).round() as u32;
                let gi = (clamp_unit_scalar(sg + dg * inv_sa) * 1023.0).round() as u32;
                let bi = (clamp_unit_scalar(sb + db * inv_sa) * 1023.0).round() as u32;
                let ai = ((clamp_unit_scalar(sa + da * inv_sa) * 3.0).round() as u32) & 3;
                *dst_word = ri | (gi << 10) | (bi << 20) | (ai << 30);
                return;
            }
            MODE_ADDITIVE => {
                let prev = *dst_word;
                let sr = clamp_unit_scalar(src[0]);
                let sg = clamp_unit_scalar(src[1]);
                let sb = clamp_unit_scalar(src[2]);
                let sa = clamp_unit_scalar(src[3]);
                let dr = (prev & 0x3FF) as f32 * (1.0 / 1023.0);
                let dg = ((prev >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                let db = ((prev >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                let da = (prev >> 30) as f32 * (1.0 / 3.0);
                let ri = (clamp_unit_scalar(sr + dr) * 1023.0).round() as u32;
                let gi = (clamp_unit_scalar(sg + dg) * 1023.0).round() as u32;
                let bi = (clamp_unit_scalar(sb + db) * 1023.0).round() as u32;
                let ai = ((clamp_unit_scalar(sa + da) * 3.0).round() as u32) & 3;
                *dst_word = ri | (gi << 10) | (bi << 20) | (ai << 30);
                return;
            }
            _ => {}
        },
        _ => {}
    }
    let dst_ptr = (dst_word as *mut u32) as *mut u8;
    apply_rop_pixel_generic(
        dst_ptr,
        format,
        mode,
        src,
        src1,
        blend,
        blend_constants,
        logic_op,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn apply_rop_pixel_generic(
    dst_ptr: *mut u8,
    format: sys::VkFormat,
    mode: u8,
    src: [f32; 4],
    src1: [f32; 4],
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    let write_mask = blend.write_mask;
    if write_mask == 0 {
        return;
    }
    match mode {
        MODE_OPAQUE_FULL => {
            write_color_pixel_fast(dst_ptr, format, src);
        }
        MODE_OPAQUE_MASKED => {
            let dst = read_color_pixel_fast(dst_ptr, format);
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
            write_color_pixel_fast_masked(dst_ptr, format, out, write_mask);
        }
        MODE_LOGIC_OP => match format {
            sys::VK_FORMAT_R8_UNORM => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8_UNORM }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_A8_UNORM => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A8_UNORM }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R8_SNORM => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8_SNORM }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R8_UINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8_UINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R8_SINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8_SINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R8G8_UNORM => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8_UNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R8G8_SNORM => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8_SNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R8G8_UINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8_UINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R8G8_SINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8_SINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_SNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_B8G8R8A8_UNORM => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_B8G8R8A8_UNORM },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_B8G8R8A8_SNORM => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_B8G8R8A8_SNORM },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_UINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_SINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R5G6B5_UNORM_PACK16 },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_B5G6R5_UNORM_PACK16 },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R16_UNORM => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16_UNORM }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R16_SNORM => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16_SNORM }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R16_UINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16_UINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R16_SINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16_SINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R16G16_UNORM => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R16G16_UNORM },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R16G16_SNORM => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R16G16_SNORM },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R16G16_UINT => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R16G16_UINT },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R16G16_SINT => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R16G16_SINT },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R16G16B16A16_UNORM => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R16G16B16A16_UNORM },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R16G16B16A16_SNORM => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R16G16B16A16_SNORM },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R16G16B16A16_UINT => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R16G16B16A16_UINT },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R16G16B16A16_SINT => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R16G16B16A16_SINT },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R32_UINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R32_UINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R32_SINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R32_SINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R32G32_UINT => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R32G32_UINT },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R32G32_SINT => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R32G32_SINT },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R32G32B32A32_UINT => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R32G32B32A32_UINT },
            >(dst_ptr, src, logic_op, write_mask),
            sys::VK_FORMAT_R32G32B32A32_SINT => apply_logic_op_pixel_const::<
                { sys::VK_FORMAT_R32G32B32A32_SINT },
            >(dst_ptr, src, logic_op, write_mask),
            _ => {
                let dst = read_color_pixel_fast(dst_ptr, format);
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
                write_color_pixel_fast_masked(dst_ptr, format, out, write_mask);
            }
        },
        _ => {
            let dst = read_color_pixel_fast(dst_ptr, format);
            let mut out = if is_integer_color_format(format) {
                src
            } else if is_snorm_color_format(format) {
                blend_rgba_full::<{ sys::VK_FORMAT_R8G8B8A8_SNORM }>(
                    src,
                    src1,
                    dst,
                    blend,
                    blend_constants,
                )
            } else if is_float_color_format(format) {
                blend_rgba_full::<{ sys::VK_FORMAT_R32G32B32A32_SFLOAT }>(
                    src,
                    src1,
                    dst,
                    blend,
                    blend_constants,
                )
            } else {
                blend_rgba_full::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                    src,
                    src1,
                    dst,
                    blend,
                    blend_constants,
                )
            };
            for c in 0..4 {
                if (write_mask & (1 << c)) == 0 {
                    out[c] = dst[c];
                }
            }
            write_color_pixel_fast_masked(dst_ptr, format, out, write_mask);
        }
    }
}

#[inline(always)]
const fn is_float_color_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R16_SFLOAT
            | sys::VK_FORMAT_R16G16_SFLOAT
            | sys::VK_FORMAT_R16G16B16A16_SFLOAT
            | sys::VK_FORMAT_R32_SFLOAT
            | sys::VK_FORMAT_R32G32_SFLOAT
            | sys::VK_FORMAT_R32G32B32A32_SFLOAT
            | sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32
    )
}

#[inline(always)]
const fn is_snorm_color_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R8_SNORM
            | sys::VK_FORMAT_R8G8_SNORM
            | sys::VK_FORMAT_R8G8B8A8_SNORM
            | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_SNORM
            | sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM
    )
}

#[inline(always)]
pub const fn is_integer_color_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16B16A16_UINT
            | sys::VK_FORMAT_R16G16B16A16_SINT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32B32A32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
    )
}

#[inline(always)]
fn rt_tile_msaa4_opaque_unorm8_simd<S: Simd, const IS_BGRA: bool>(
    simd: S,
    tile: &mut TileMsaa4,
    soa: &[f32; 256],
    alpha_to_one: bool,
) {
    let c255 = S::f32s::splat(simd, 255.0);
    let half = S::f32s::splat(simd, 0.5);
    let a_one = S::u32s::splat(simd, 255);
    let w = S::f32s::LEN;
    let mut lane = 0usize;
    let mut q = 0usize;
    while lane < 64 {
        let r = super::wave::clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
        let g = super::wave::clamp_unit_f32(
            simd,
            S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
        );
        let b = super::wave::clamp_unit_f32(
            simd,
            S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
        );
        let ri = S::i32s::truncate_from(r.mul_add(c255, half)).bitcast::<S::u32s>();
        let gi = S::i32s::truncate_from(g.mul_add(c255, half)).bitcast::<S::u32s>();
        let bi = S::i32s::truncate_from(b.mul_add(c255, half)).bitcast::<S::u32s>();
        let ai = if alpha_to_one {
            a_one
        } else {
            let a = super::wave::clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            S::i32s::truncate_from(a.mul_add(c255, half)).bitcast::<S::u32s>()
        };
        let packed = pack_unorm8_vec::<S, IS_BGRA>(ri, gi, bi, ai);
        let sl = packed.as_slice();
        let nq = w / 4;
        for k in 0..nq {
            tile.0[(q + k) * 16..(q + k) * 16 + 4].copy_from_slice(&sl[k * 4..k * 4 + 4]);
        }
        lane += w;
        q += nq;
    }
}

#[inline(always)]
fn rt_tile_msaa4_opaque_a2b10_simd<S: Simd>(
    simd: S,
    tile: &mut TileMsaa4,
    soa: &[f32; 256],
    alpha_to_one: bool,
) {
    let c1023 = S::f32s::splat(simd, 1023.0);
    let c3 = S::f32s::splat(simd, 3.0);
    let half = S::f32s::splat(simd, 0.5);
    let a_one = S::u32s::splat(simd, 3);
    let w = S::f32s::LEN;
    let mut lane = 0usize;
    let mut q = 0usize;
    while lane < 64 {
        let r = super::wave::clamp_unit_f32(simd, S::f32s::from_slice(simd, &soa[lane..lane + w]));
        let g = super::wave::clamp_unit_f32(
            simd,
            S::f32s::from_slice(simd, &soa[64 + lane..64 + lane + w]),
        );
        let b = super::wave::clamp_unit_f32(
            simd,
            S::f32s::from_slice(simd, &soa[128 + lane..128 + lane + w]),
        );
        let ri = S::i32s::truncate_from(r.mul_add(c1023, half)).bitcast::<S::u32s>();
        let gi = S::i32s::truncate_from(g.mul_add(c1023, half)).bitcast::<S::u32s>();
        let bi = S::i32s::truncate_from(b.mul_add(c1023, half)).bitcast::<S::u32s>();
        let ai = if alpha_to_one {
            a_one
        } else {
            let a = super::wave::clamp_unit_f32(
                simd,
                S::f32s::from_slice(simd, &soa[192 + lane..192 + lane + w]),
            );
            S::i32s::truncate_from(a.mul_add(c3, half)).bitcast::<S::u32s>()
        };
        let packed = (ri | (gi << 10)) | ((bi << 20) | (ai << 30));
        let sl = packed.as_slice();
        let nq = w / 4;
        for k in 0..nq {
            tile.0[(q + k) * 16..(q + k) * 16 + 4].copy_from_slice(&sl[k * 4..k * 4 + 4]);
        }
        lane += w;
        q += nq;
    }
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_msaa4_opaque_unorm8_fast<const IS_BGRA: bool>(
        tile: &mut TileMsaa4,
        soa: &[f32; 256],
        alpha_to_one: bool,
    ) => rt_tile_msaa4_opaque_unorm8_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn rt_tile_msaa4_opaque_a2b10_fast(
        tile: &mut TileMsaa4,
        soa: &[f32; 256],
        alpha_to_one: bool,
    ) => rt_tile_msaa4_opaque_a2b10_simd
}

/// Write a fragment wave directly into an L1-resident quad-cache-line 8×8 4× MSAA `TileMsaa4`,
/// maintaining the per-pixel single-sample packed bitmask (`packed: &mut u64`):
/// - Full-pixel opaque overwrite (`cov == 0xF`, `MODE_OPAQUE_FULL`): writes ONLY `s0` (via AVX2
///   when full-tile interior) and **sets** `*packed |= bit`, re-packing split edge pixels!
/// - Full-pixel blend against an already-packed pixel: blends ONLY `s0` and preserves the packed bit!
/// - Zero-alpha no-op blend skip (`MODE_ALPHA_OVER`/`MODE_ALPHA_OVER_SAME`/`MODE_PREMUL_OVER`/
///   `MODE_ADDITIVE`): skips without unpacking, keeping interior pixels packed across transparent
///   fullscreen passes (e.g. OIT/SSAO resolves)!
/// - Returns `true` iff at least one sample slot was modified.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn write_rt_tile_msaa4_u32(
    tile: &mut TileMsaa4,
    packed: &mut u64,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    sample_cov: &[u8; 64],
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op_enable: bool,
    logic_op: sys::VkLogicOp,
    alpha_to_one: bool,
) -> bool {
    if surviving_mask == 0 {
        return false;
    }
    let alpha_to_one = alpha_to_one && !is_integer_color_format(format);
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    if mode != MODE_OPAQUE_FULL && blend.write_mask == 0 {
        return false;
    }

    // Fast portable SIMD packed-s0 full-interior opaque overwrite.
    if interior
        && quad_base == 0
        && surviving_mask == u64::MAX
        && mode == MODE_OPAQUE_FULL
        && all_sample_cov_full(sample_cov)
    {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                rt_tile_msaa4_opaque_unorm8_fast::<false>(tile, soa, alpha_to_one);
                *packed = u64::MAX;
                return true;
            }
            sys::VK_FORMAT_B8G8R8A8_UNORM => {
                rt_tile_msaa4_opaque_unorm8_fast::<true>(tile, soa, alpha_to_one);
                *packed = u64::MAX;
                return true;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                rt_tile_msaa4_opaque_a2b10_fast(tile, soa, alpha_to_one);
                *packed = u64::MAX;
                return true;
            }
            _ => {}
        }
    }

    let base_lane = (quad_base as usize) * 4;
    let mut modified = false;
    let mut m = surviving_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let cov = sample_cov[tlane] & 0xF;
        if cov == 0 {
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
        let src_a = if alpha_to_one { 1.0 } else { soa[192 + lane] };
        // Exact identity no-op blend skip (preserves single-sample packing on transparent passes!).
        if (mode == MODE_ALPHA_OVER || mode == MODE_ALPHA_OVER_SAME || mode == MODE_ALPHA_OVER_RGB)
            && src_a <= 0.0
        {
            continue;
        }
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], src_a];
        if (mode == MODE_PREMUL_OVER || mode == MODE_ADDITIVE)
            && src[0] <= 0.0
            && src[1] <= 0.0
            && src[2] <= 0.0
            && src[3] <= 0.0
        {
            continue;
        }
        modified = true;
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let bit = 1u64 << tlane;

        if cov == 0xF {
            if mode == MODE_OPAQUE_FULL {
                // Full-coverage opaque write -> pack single-sample into s0!
                tile.0[s0_idx] = encode_word_32(format, src);
                *packed |= bit;
            } else if (*packed & bit) != 0 {
                // Already packed -> blend/mask only s0 and stay packed!
                let src1 = if mode == MODE_GENERIC_BLEND {
                    load_src1_lane(src1_soa, lane, blend)
                } else {
                    [0.0; 4]
                };
                apply_rop_word_32(
                    &mut tile.0[s0_idx],
                    format,
                    mode,
                    src,
                    src1,
                    blend,
                    blend_constants,
                    logic_op,
                );
            } else {
                // Unpacked pixel with full coverage -> blend all 4 samples in the same cache line!
                let src1 = if mode == MODE_GENERIC_BLEND {
                    load_src1_lane(src1_soa, lane, blend)
                } else {
                    [0.0; 4]
                };
                for s in 0..4usize {
                    apply_rop_word_32(
                        &mut tile.0[s0_idx + (s << 2)],
                        format,
                        mode,
                        src,
                        src1,
                        blend,
                        blend_constants,
                        logic_op,
                    );
                }
            }
        } else {
            // Partial sample coverage (edge pixel or per-sample shading pass): unpack first if packed.
            if (*packed & bit) != 0 {
                tile.unpack_pixel(tlane);
                *packed &= !bit;
            }
            if mode == MODE_OPAQUE_FULL {
                let word = encode_word_32(format, src);
                let mut cm = cov;
                while cm != 0 {
                    let s = cm.trailing_zeros() as usize;
                    cm &= cm - 1;
                    tile.0[s0_idx + (s << 2)] = word;
                }
            } else {
                let src1 = if mode == MODE_GENERIC_BLEND {
                    load_src1_lane(src1_soa, lane, blend)
                } else {
                    [0.0; 4]
                };
                let mut cm = cov;
                while cm != 0 {
                    let s = cm.trailing_zeros() as usize;
                    cm &= cm - 1;
                    apply_rop_word_32(
                        &mut tile.0[s0_idx + (s << 2)],
                        format,
                        mode,
                        src,
                        src1,
                        blend,
                        blend_constants,
                        logic_op,
                    );
                }
            }
        }
    }
    modified
}

/// Write a fragment wave directly into an L1-resident 8×8 4× MSAA 1-byte color tile
/// (`VK_FORMAT_R8_UNORM` / `VK_FORMAT_A8_UNORM`, 256 B `TileMsaa4S8` = 1 cache quarter),
/// maintaining the per-pixel single-sample packed bitmask (`packed: &mut u64`).
/// Returns `true` iff at least one sample slot was modified.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn write_rt_tile_msaa4_u8(
    tile: &mut TileMsaa4S8,
    packed: &mut u64,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    sample_cov: &[u8; 64],
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op_enable: bool,
    logic_op: sys::VkLogicOp,
    alpha_to_one: bool,
) -> bool {
    let is_a8 = format == sys::VK_FORMAT_A8_UNORM;
    let ch_bit = if is_a8 { 0x8 } else { 0x1 };
    if (blend.write_mask & ch_bit) == 0 {
        return false;
    }
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let base_lane = (quad_base as usize) * 4;
    let mut modified = false;

    if mode == MODE_OPAQUE_FULL {
        let mut m = surviving_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane >= 64 {
                continue;
            }
            let cov = sample_cov[tlane] & 0xF;
            if cov == 0 {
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
            let ch_val = if is_a8 {
                if alpha_to_one {
                    1.0
                } else {
                    soa[192 + lane]
                }
            } else {
                soa[lane]
            };
            let v = f32_to_u8_unorm(ch_val);
            let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
            let bit = 1u64 << tlane;
            if cov == 0xF {
                tile.0[s0_idx] = v;
                *packed |= bit;
            } else {
                if (*packed & bit) != 0 {
                    tile.unpack_pixel(tlane);
                    *packed &= !bit;
                }
                let mut cm = cov;
                while cm != 0 {
                    let s = cm.trailing_zeros() as usize;
                    cm &= cm - 1;
                    tile.0[s0_idx + (s << 2)] = v;
                }
            }
            modified = true;
        }
        return modified;
    }

    let mut m = surviving_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let cov = sample_cov[tlane] & 0xF;
        if cov == 0 {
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
        let src = [
            soa[lane],
            soa[64 + lane],
            soa[128 + lane],
            if alpha_to_one { 1.0 } else { soa[192 + lane] },
        ];
        let src1 = if mode == MODE_GENERIC_BLEND {
            load_src1_lane(src1_soa, lane, blend)
        } else {
            [0.0; 4]
        };
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let bit = 1u64 << tlane;
        let is_packed = (*packed & bit) != 0;
        if cov == 0xF && is_packed {
            apply_rop_pixel_generic(
                &mut tile.0[s0_idx] as *mut u8,
                format,
                mode,
                src,
                src1,
                blend,
                blend_constants,
                logic_op,
            );
            modified = true;
            continue;
        }
        if is_packed {
            tile.unpack_pixel(tlane);
            *packed &= !bit;
        }
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            apply_rop_pixel_generic(
                &mut tile.0[s0_idx + (s << 2)] as *mut u8,
                format,
                mode,
                src,
                src1,
                blend,
                blend_constants,
                logic_op,
            );
        }
        modified = true;
    }
    modified
}

/// Generic 4× MSAA color attachment writeback for any format (RGBA16F, RGBA32F, integer, MRT >= 1).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn write_rt_attachment_msaa4_generic(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    surviving_mask: u64,
    sample_cov: &[u8; 64],
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op_enable: bool,
    logic_op: sys::VkLogicOp,
    alpha_to_one: bool,
) {
    if att.ptr.is_null() {
        return;
    }
    let alpha_to_one = alpha_to_one && !is_integer_color_format(att.format);
    let mode = classify_rop_mode(att.format, blend, logic_op_enable);
    let base_lane = (quad_base as usize) * 4;
    let row_stride = att.row_stride as usize;
    let bpp = att.bpp as usize;
    let sample_stride = att.sample_stride as usize;
    let max_samples = att.samples.clamp(1, 4) as usize;
    let mut m = surviving_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let cov = sample_cov[tlane] & ((1u8 << max_samples) - 1);
        if cov == 0 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if px < 0 || py < 0 || (px as u32) >= att.width || (py as u32) >= att.height {
            continue;
        }
        let src = [
            soa[lane],
            soa[64 + lane],
            soa[128 + lane],
            if alpha_to_one { 1.0 } else { soa[192 + lane] },
        ];
        let src1 = if mode == MODE_GENERIC_BLEND {
            load_src1_lane(src1_soa, lane, blend)
        } else {
            [0.0; 4]
        };
        let pix_off = (py as usize) * row_stride + (px as usize) * bpp;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let dst_ptr = att.ptr.add(s * sample_stride + pix_off);
            apply_rop_pixel_generic(
                dst_ptr,
                att.format,
                mode,
                src,
                src1,
                blend,
                blend_constants,
                logic_op,
            );
        }
    }
}

/// Resolve a single 32bpp 4× MSAA pixel `(p0, p1, p2, p3)` according to `format`.
#[inline(always)]
pub(super) fn resolve_word_32(format: sys::VkFormat, p0: u32, p1: u32, p2: u32, p3: u32) -> u32 {
    match format {
        sys::VK_FORMAT_R8G8B8A8_UNORM
        | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
        | sys::VK_FORMAT_B8G8R8A8_UNORM => {
            let c0 = ((p0 & 0xFF) + (p1 & 0xFF) + (p2 & 0xFF) + (p3 & 0xFF) + 2) >> 2;
            let c1 = (((p0 >> 8) & 0xFF)
                + ((p1 >> 8) & 0xFF)
                + ((p2 >> 8) & 0xFF)
                + ((p3 >> 8) & 0xFF)
                + 2)
                >> 2;
            let c2 = (((p0 >> 16) & 0xFF)
                + ((p1 >> 16) & 0xFF)
                + ((p2 >> 16) & 0xFF)
                + ((p3 >> 16) & 0xFF)
                + 2)
                >> 2;
            let c3 = ((p0 >> 24) + (p1 >> 24) + (p2 >> 24) + (p3 >> 24) + 2) >> 2;
            c0 | (c1 << 8) | (c2 << 16) | (c3 << 24)
        }
        sys::VK_FORMAT_R8G8B8A8_SRGB
        | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
        | sys::VK_FORMAT_B8G8R8A8_SRGB => {
            // Vulkan §20.5: sRGB RGB channels are converted to linear, averaged, and re-encoded to sRGB.
            let c0 = linear_to_srgb_u8(
                0.25 * (srgb_u8_to_linear((p0 & 0xFF) as u8)
                    + srgb_u8_to_linear((p1 & 0xFF) as u8)
                    + srgb_u8_to_linear((p2 & 0xFF) as u8)
                    + srgb_u8_to_linear((p3 & 0xFF) as u8)),
            ) as u32;
            let c1 = linear_to_srgb_u8(
                0.25 * (srgb_u8_to_linear(((p0 >> 8) & 0xFF) as u8)
                    + srgb_u8_to_linear(((p1 >> 8) & 0xFF) as u8)
                    + srgb_u8_to_linear(((p2 >> 8) & 0xFF) as u8)
                    + srgb_u8_to_linear(((p3 >> 8) & 0xFF) as u8)),
            ) as u32;
            let c2 = linear_to_srgb_u8(
                0.25 * (srgb_u8_to_linear(((p0 >> 16) & 0xFF) as u8)
                    + srgb_u8_to_linear(((p1 >> 16) & 0xFF) as u8)
                    + srgb_u8_to_linear(((p2 >> 16) & 0xFF) as u8)
                    + srgb_u8_to_linear(((p3 >> 16) & 0xFF) as u8)),
            ) as u32;
            let a = ((p0 >> 24) + (p1 >> 24) + (p2 >> 24) + (p3 >> 24) + 2) >> 2;
            c0 | (c1 << 8) | (c2 << 16) | (a << 24)
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            let r = ((p0 & 0x3FF) + (p1 & 0x3FF) + (p2 & 0x3FF) + (p3 & 0x3FF) + 2) >> 2;
            let g = (((p0 >> 10) & 0x3FF)
                + ((p1 >> 10) & 0x3FF)
                + ((p2 >> 10) & 0x3FF)
                + ((p3 >> 10) & 0x3FF)
                + 2)
                >> 2;
            let b = (((p0 >> 20) & 0x3FF)
                + ((p1 >> 20) & 0x3FF)
                + ((p2 >> 20) & 0x3FF)
                + ((p3 >> 20) & 0x3FF)
                + 2)
                >> 2;
            let a = ((p0 >> 30) + (p1 >> 30) + (p2 >> 30) + (p3 >> 30) + 2) >> 2;
            r | (g << 10) | (b << 20) | (a << 30)
        }
        _ => p0,
    }
}

#[inline(always)]
unsafe fn resolve_bytes_unorm8_simd<S: Simd>(
    simd: S,
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    bytes: usize,
) {
    let two = S::u16s::splat(simd, 2);
    let w = S::u8s::LEN;
    let mut i = 0usize;
    while i + w <= bytes {
        let (l0, h0) = S::u8s::from_slice(simd, core::slice::from_raw_parts(s0.add(i), w)).widen();
        let (l1, h1) = S::u8s::from_slice(simd, core::slice::from_raw_parts(s1.add(i), w)).widen();
        let (l2, h2) = S::u8s::from_slice(simd, core::slice::from_raw_parts(s2.add(i), w)).widen();
        let (l3, h3) = S::u8s::from_slice(simd, core::slice::from_raw_parts(s3.add(i), w)).widen();
        let lo = (((l0 + l1) + (l2 + l3)) + two) >> 2;
        let hi = (((h0 + h1) + (h2 + h3)) + two) >> 2;
        lo.relaxed_narrow(hi)
            .store_slice(core::slice::from_raw_parts_mut(d.add(i), w));
        i += w;
    }
    while i < bytes {
        let sum =
            (*s0.add(i) as u32) + (*s1.add(i) as u32) + (*s2.add(i) as u32) + (*s3.add(i) as u32);
        *d.add(i) = ((sum + 2) >> 2) as u8;
        i += 1;
    }
}

crate::define_simd_dispatch! {
    unsafe fn resolve_bytes_unorm8_dispatch(
        s0: *const u8,
        s1: *const u8,
        s2: *const u8,
        s3: *const u8,
        d: *mut u8,
        bytes: usize,
    ) => resolve_bytes_unorm8_simd
}

#[inline(always)]
fn byte_ranges_overlap(a: *const u8, b: *const u8, len: usize) -> bool {
    let al = a as usize;
    let ah = al.saturating_add(len);
    let bl = b as usize;
    let bh = bl.saturating_add(len);
    al < bh && bl < ah
}

#[inline(always)]
fn any_sample_overlaps_dst(
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *const u8,
    bytes: usize,
) -> bool {
    byte_ranges_overlap(s0, d, bytes)
        || byte_ranges_overlap(s1, d, bytes)
        || byte_ranges_overlap(s2, d, bytes)
        || byte_ranges_overlap(s3, d, bytes)
}

/// Fast exact 4× MSAA resolve for arbitrary byte-aligned UNORM8 streams (`R8_UNORM`, `A8_UNORM`,
/// `R8G8_UNORM`, `R8G8B8_UNORM`, `RGBA8_UNORM`, `BGRA8_UNORM`).
#[inline(always)]
pub(super) unsafe fn resolve_bytes_unorm8_fast(
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    bytes: usize,
) {
    if bytes >= 16 && !any_sample_overlaps_dst(s0, s1, s2, s3, d as *const u8, bytes) {
        resolve_bytes_unorm8_dispatch(s0, s1, s2, s3, d, bytes);
        return;
    }
    for i in 0..bytes {
        let sum =
            (*s0.add(i) as u32) + (*s1.add(i) as u32) + (*s2.add(i) as u32) + (*s3.add(i) as u32);
        *d.add(i) = ((sum + 2) >> 2) as u8;
    }
}

#[inline(always)]
pub const fn is_byte_unorm_resolve_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_A8_UNORM
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8B8_UNORM
            | sys::VK_FORMAT_B8G8R8_UNORM
    )
}

#[inline(always)]
const fn is_f16_resolve_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R16_SFLOAT
            | sys::VK_FORMAT_R16G16_SFLOAT
            | sys::VK_FORMAT_R16G16B16A16_SFLOAT
    )
}

#[inline(always)]
pub(super) unsafe fn resolve_f16_channels_fast(
    s0: *const u16,
    s1: *const u16,
    s2: *const u16,
    s3: *const u16,
    d: *mut u16,
    count: usize,
) {
    for i in 0..count {
        let avg = 0.25
            * (f16_to_f32_bits(s0.add(i).read_unaligned())
                + f16_to_f32_bits(s1.add(i).read_unaligned())
                + f16_to_f32_bits(s2.add(i).read_unaligned())
                + f16_to_f32_bits(s3.add(i).read_unaligned()));
        d.add(i).write_unaligned(f32_to_f16_bits(avg));
    }
}

#[inline(always)]
unsafe fn resolve_row_a2b10_simd<S: Simd>(
    simd: S,
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    count: usize,
) {
    let m10 = S::u32s::splat(simd, 0x3FF);
    let two = S::u32s::splat(simd, 2);
    let w = S::u32s::LEN;
    let wb = w * 4;
    let b0 = s0 as *const u8;
    let b1 = s1 as *const u8;
    let b2 = s2 as *const u8;
    let b3 = s3 as *const u8;
    let bd = d as *mut u8;
    let mut i = 0usize;
    while i + w <= count {
        let off = i * 4;
        let v0 = S::u8s::from_slice(simd, core::slice::from_raw_parts(b0.add(off), wb))
            .bitcast::<S::u32s>();
        let v1 = S::u8s::from_slice(simd, core::slice::from_raw_parts(b1.add(off), wb))
            .bitcast::<S::u32s>();
        let v2 = S::u8s::from_slice(simd, core::slice::from_raw_parts(b2.add(off), wb))
            .bitcast::<S::u32s>();
        let v3 = S::u8s::from_slice(simd, core::slice::from_raw_parts(b3.add(off), wb))
            .bitcast::<S::u32s>();
        let r = ((((v0 & m10) + (v1 & m10)) + ((v2 & m10) + (v3 & m10))) + two) >> 2;
        let g = (((((v0 >> 10) & m10) + ((v1 >> 10) & m10))
            + (((v2 >> 10) & m10) + ((v3 >> 10) & m10)))
            + two)
            >> 2;
        let b = (((((v0 >> 20) & m10) + ((v1 >> 20) & m10))
            + (((v2 >> 20) & m10) + ((v3 >> 20) & m10)))
            + two)
            >> 2;
        let a = ((((v0 >> 30) + (v1 >> 30)) + ((v2 >> 30) + (v3 >> 30))) + two) >> 2;
        let out = (r | (g << 10)) | ((b << 20) | (a << 30));
        out.bitcast::<S::u8s>()
            .store_slice(core::slice::from_raw_parts_mut(bd.add(off), wb));
        i += w;
    }
    while i < count {
        d.add(i).write_unaligned(resolve_word_32(
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
            s0.add(i).read_unaligned(),
            s1.add(i).read_unaligned(),
            s2.add(i).read_unaligned(),
            s3.add(i).read_unaligned(),
        ));
        i += 1;
    }
}

#[inline(always)]
pub(super) fn packed_row_mask(packed: u64, ry: usize) -> u8 {
    let half = ((packed >> ((ry & 4) * 8)) >> ((ry & 2) * 4 + (ry & 1) * 2)) as u32;
    ((half & 0x3) | ((half >> 2) & 0xC) | ((half >> 12) & 0x30) | ((half >> 14) & 0xC0)) as u8
}

#[inline(always)]
unsafe fn resolve_row8_unorm8_masked_simd<S: Simd>(
    simd: S,
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    row_packed: u8,
) {
    let two = fearless_simd::u16x16::splat(simd, 2);
    let v0 = u8x32::from_slice(simd, core::slice::from_raw_parts(s0 as *const u8, 32));
    let v0_u32 = v0.bitcast::<u32x8<S>>();
    let v1 = u8x32::from_slice(simd, core::slice::from_raw_parts(s1 as *const u8, 32));
    let v2 = u8x32::from_slice(simd, core::slice::from_raw_parts(s2 as *const u8, 32));
    let v3 = u8x32::from_slice(simd, core::slice::from_raw_parts(s3 as *const u8, 32));
    let (l0, h0) = v0.widen();
    let (l1, h1) = v1.widen();
    let (l2, h2) = v2.widen();
    let (l3, h3) = v3.widen();
    let lo = (((l0 + l1) + (l2 + l3)) + two) >> 2;
    let hi = (((h0 + h1) + (h2 + h3)) + two) >> 2;
    let resolved = lo.relaxed_narrow(hi).bitcast::<u32x8<S>>();
    let mask = fearless_simd::mask32x8::from_bitmask(simd, row_packed as u64);
    mask.select(v0_u32, resolved)
        .bitcast::<u8x32<S>>()
        .store_slice(core::slice::from_raw_parts_mut(d as *mut u8, 32));
}

#[inline(always)]
unsafe fn resolve_row8_a2b10_masked_simd<S: Simd>(
    simd: S,
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    row_packed: u8,
) {
    let m10 = u32x8::splat(simd, 0x3FF);
    let two = u32x8::splat(simd, 2);
    let v0 = u8x32::from_slice(simd, core::slice::from_raw_parts(s0 as *const u8, 32))
        .bitcast::<u32x8<S>>();
    let v1 = u8x32::from_slice(simd, core::slice::from_raw_parts(s1 as *const u8, 32))
        .bitcast::<u32x8<S>>();
    let v2 = u8x32::from_slice(simd, core::slice::from_raw_parts(s2 as *const u8, 32))
        .bitcast::<u32x8<S>>();
    let v3 = u8x32::from_slice(simd, core::slice::from_raw_parts(s3 as *const u8, 32))
        .bitcast::<u32x8<S>>();
    let r = ((((v0 & m10) + (v1 & m10)) + ((v2 & m10) + (v3 & m10))) + two) >> 2;
    let g = (((((v0 >> 10) & m10) + ((v1 >> 10) & m10))
        + (((v2 >> 10) & m10) + ((v3 >> 10) & m10)))
        + two)
        >> 2;
    let b = (((((v0 >> 20) & m10) + ((v1 >> 20) & m10))
        + (((v2 >> 20) & m10) + ((v3 >> 20) & m10)))
        + two)
        >> 2;
    let a = ((((v0 >> 30) + (v1 >> 30)) + ((v2 >> 30) + (v3 >> 30))) + two) >> 2;
    let resolved = (r | (g << 10)) | ((b << 20) | (a << 30));
    let mask = fearless_simd::mask32x8::from_bitmask(simd, row_packed as u64);
    mask.select(v0, resolved)
        .bitcast::<u8x32<S>>()
        .store_slice(core::slice::from_raw_parts_mut(d as *mut u8, 32));
}

crate::define_simd_dispatch! {
    pub(super) unsafe fn resolve_row_a2b10_dispatch(
        s0: *const u32,
        s1: *const u32,
        s2: *const u32,
        s3: *const u32,
        d: *mut u32,
        count: usize,
    ) => resolve_row_a2b10_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn resolve_row8_unorm8_masked_dispatch(
        s0: *const u32,
        s1: *const u32,
        s2: *const u32,
        s3: *const u32,
        d: *mut u32,
        row_packed: u8,
    ) => resolve_row8_unorm8_masked_simd
}
crate::define_simd_dispatch! {
    pub(super) unsafe fn resolve_row8_a2b10_masked_dispatch(
        s0: *const u32,
        s1: *const u32,
        s2: *const u32,
        s3: *const u32,
        d: *mut u32,
        row_packed: u8,
    ) => resolve_row8_a2b10_masked_simd
}

#[inline(always)]
pub(super) unsafe fn resolve_row_32_masked_fast(
    format: sys::VkFormat,
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    row_packed: u8,
) {
    if !any_sample_overlaps_dst(
        s0 as *const u8,
        s1 as *const u8,
        s2 as *const u8,
        s3 as *const u8,
        d as *const u8,
        32,
    ) {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_UNORM => {
                resolve_row8_unorm8_masked_dispatch(s0, s1, s2, s3, d, row_packed);
                return;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                resolve_row8_a2b10_masked_dispatch(s0, s1, s2, s3, d, row_packed);
                return;
            }
            _ => {}
        }
    }
    for i in 0..8usize {
        let v0 = s0.add(i).read_unaligned();
        if (row_packed & (1u8 << i)) != 0 {
            d.add(i).write_unaligned(v0);
        } else {
            d.add(i).write_unaligned(resolve_word_32(
                format,
                v0,
                s1.add(i).read_unaligned(),
                s2.add(i).read_unaligned(),
                s3.add(i).read_unaligned(),
            ));
        }
    }
}

#[inline(always)]
pub(super) unsafe fn resolve_row_32_fast(
    format: sys::VkFormat,
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    count: usize,
) {
    let row_bytes = count.saturating_mul(4);
    if count >= 4
        && !any_sample_overlaps_dst(
            s0 as *const u8,
            s1 as *const u8,
            s2 as *const u8,
            s3 as *const u8,
            d as *const u8,
            row_bytes,
        )
    {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_UNORM => {
                resolve_bytes_unorm8_dispatch(
                    s0 as *const u8,
                    s1 as *const u8,
                    s2 as *const u8,
                    s3 as *const u8,
                    d as *mut u8,
                    row_bytes,
                );
                return;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                resolve_row_a2b10_dispatch(s0, s1, s2, s3, d, count);
                return;
            }
            _ => {}
        }
    }
    for i in 0..count {
        let w = resolve_word_32(
            format,
            s0.add(i).read_unaligned(),
            s1.add(i).read_unaligned(),
            s2.add(i).read_unaligned(),
            s3.add(i).read_unaligned(),
        );
        d.add(i).write_unaligned(w);
    }
}

#[inline(always)]
fn resolve_tile_msaa4_unorm8_simd<S: Simd>(simd: S, packed: u64, src: &TileMsaa4) -> TileU32 {
    use fearless_simd::{mask32x4, u16x8, u32x4, u8x16};
    let mut out = TileU32([0u32; 64]);
    let two = u16x8::splat(simd, 2);
    for q in 0..16usize {
        let qp = (packed >> (q * 4)) & 0xF;
        let sbase = q * 16;
        let dbase = q * 4;
        if qp == 0xF {
            out.0[dbase] = src.0[sbase];
            out.0[dbase + 1] = src.0[sbase + 1];
            out.0[dbase + 2] = src.0[sbase + 2];
            out.0[dbase + 3] = src.0[sbase + 3];
        } else {
            // Load 4 pixels × 4 samples = 4 × u8x16, widen to u16x8, average (+2)>>2, narrow!
            let b0 = u32x4::from_slice(simd, &src.0[sbase..sbase + 4]).bitcast::<u8x16<S>>();
            let b1 = u32x4::from_slice(simd, &src.0[sbase + 4..sbase + 8]).bitcast::<u8x16<S>>();
            let b2 = u32x4::from_slice(simd, &src.0[sbase + 8..sbase + 12]).bitcast::<u8x16<S>>();
            let b3 = u32x4::from_slice(simd, &src.0[sbase + 12..sbase + 16]).bitcast::<u8x16<S>>();
            let (l0, h0) = b0.widen();
            let (l1, h1) = b1.widen();
            let (l2, h2) = b2.widen();
            let (l3, h3) = b3.widen();
            let avg_l = (l0 + l1 + l2 + l3 + two) >> 2;
            let avg_h = (h0 + h1 + h2 + h3 + two) >> 2;
            let avg = avg_l.relaxed_narrow(avg_h).bitcast::<u32x4<S>>();
            let res = if qp == 0 {
                avg
            } else {
                let pm = mask32x4::from_bitmask(simd, qp);
                pm.select(b0.bitcast::<u32x4<S>>(), avg)
            };
            res.store_slice(&mut out.0[dbase..dbase + 4]);
        }
    }
    out
}

crate::define_simd_dispatch! {
    unsafe fn resolve_tile_msaa4_unorm8_fast(packed: u64, src: &TileMsaa4) -> TileU32 => resolve_tile_msaa4_unorm8_simd
}

/// Resolve one 8×8 4× MSAA `TileMsaa4` in-cache into a quad-linear 1× `TileU32` (exploiting
/// `packed` so interior pixels copy sample 0 directly with zero averaging or sRGB conversion).
#[inline]
pub fn resolve_tile_msaa4_to_u32(format: sys::VkFormat, packed: u64, src: &TileMsaa4) -> TileU32 {
    if packed == u64::MAX {
        let mut out = TileU32([0u32; 64]);
        for q in 0..16usize {
            let sbase = q * 16;
            let dbase = q * 4;
            out.0[dbase] = src.0[sbase];
            out.0[dbase + 1] = src.0[sbase + 1];
            out.0[dbase + 2] = src.0[sbase + 2];
            out.0[dbase + 3] = src.0[sbase + 3];
        }
        return out;
    }
    if matches!(
        format,
        sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_B8G8R8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
    ) {
        return unsafe { resolve_tile_msaa4_unorm8_fast(packed, src) };
    }
    let mut out = TileU32([0u32; 64]);
    for q in 0..16usize {
        let qp = (packed >> (q * 4)) & 0xF;
        let sbase = q * 16;
        let dbase = q * 4;
        if qp == 0xF {
            out.0[dbase] = src.0[sbase];
            out.0[dbase + 1] = src.0[sbase + 1];
            out.0[dbase + 2] = src.0[sbase + 2];
            out.0[dbase + 3] = src.0[sbase + 3];
        } else {
            for sub in 0..4usize {
                let p = sbase + sub;
                out.0[dbase + sub] = if (qp & (1u64 << sub)) != 0 {
                    src.0[p]
                } else {
                    resolve_word_32(format, src.0[p], src.0[p + 4], src.0[p + 8], src.0[p + 12])
                };
            }
        }
    }
    out
}

/// Resolve one 8×8 4× MSAA `TileMsaa4` directly into a 1× 32bpp destination attachment `dst`,
/// clipped to `area` (zero reads/writes to the 4× MSAA backing DRAM buffer).
#[inline]
pub unsafe fn resolve_tile_msaa4_to_dst(
    dst: &ActiveAttachment,
    area: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    packed: u64,
    src: &TileMsaa4,
) {
    let resolved = resolve_tile_msaa4_to_u32(dst.format, packed, src);
    let bounds = area.intersect(PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: dst.width as i32,
        max_y: dst.height as i32,
    });
    if bounds.is_empty() {
        return;
    }
    if tile_px_x >= bounds.min_x
        && tile_px_y >= bounds.min_y
        && (tile_px_x + 8) <= bounds.max_x
        && (tile_px_y + 8) <= bounds.max_y
    {
        flush_tile_32(dst, tile_px_x, tile_px_y, true, &resolved);
        return;
    }
    let row_stride = dst.row_stride as usize;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base_lane = q * 4;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= bounds.min_x && py >= bounds.min_y && px < bounds.max_x && py < bounds.max_y {
                let p = dst.ptr.add((py as usize) * row_stride + (px as usize) * 4) as *mut u32;
                p.write_unaligned(resolved.0[base_lane + sub]);
            }
        }
    }
}

// A finite f32 average can overflow while summing the samples. Accumulate
// only full-width float formats in f64, including tiny values that would
// underflow if each sample were scaled down before addition.
#[inline]
unsafe fn average_color_samples(
    ptr: *const u8,
    stride: usize,
    format: sys::VkFormat,
    count: usize,
    inv_n: f32,
) -> [f32; 4] {
    if matches!(
        format,
        sys::VK_FORMAT_R32_SFLOAT
            | sys::VK_FORMAT_R32G32_SFLOAT
            | sys::VK_FORMAT_R32G32B32A32_SFLOAT
    ) {
        let mut sum = [0.0f64; 4];
        for s in 0..count {
            let c = read_color_pixel_fast(ptr.add(s * stride), format);
            for i in 0..4 {
                sum[i] += f64::from(c[i]);
            }
        }
        return sum.map(|v| (v * f64::from(inv_n)) as f32);
    }

    let mut sum = [0.0f32; 4];
    for s in 0..count {
        let c = read_color_pixel_fast(ptr.add(s * stride), format);
        for i in 0..4 {
            sum[i] += c[i];
        }
    }
    sum.map(|v| v * inv_n)
}

/// Resolve a 4× MSAA color attachment (`src`) into a 1× color attachment (`dst`) over `area`.
///
/// Exploits both `FastClearPlane` (untouched cleared 8×8 tiles fill `dst` directly with zero MSAA
/// reads!) and `MsaaPackedTable` (packed interior pixels copy sample 0 directly with zero averaging
/// or sRGB conversion; only unpacked edge pixels read & average all 4 samples!).
pub unsafe fn resolve_color_attachment_msaa4(
    src: &ActiveAttachment,
    dst: &ActiveAttachment,
    area: PixelRect,
    fast_clear: Option<&FastClearPlane>,
    packed_table: Option<&MsaaPackedTable>,
) {
    if src.ptr.is_null() || dst.ptr.is_null() {
        return;
    }
    let bounds = area.intersect(PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: src.width.min(dst.width) as i32,
        max_y: src.height.min(dst.height) as i32,
    });
    if bounds.is_empty() {
        return;
    }
    let src_stride = src.row_stride as usize;
    let dst_stride = dst.row_stride as usize;
    let src_s_stride = src.sample_stride as usize;
    let bpp = (src.bpp as usize).clamp(1, 16);
    let dst_bpp = (dst.bpp as usize).clamp(1, 16);

    // Integer or single-sample formats: direct sample-0 copy (or format-converting copy if
    // formats/bpps differ so mismatched attachments can never over-read or over-write).
    if src.samples <= 1 || src_s_stride == 0 || is_integer_color_format(src.format) {
        if src.format == dst.format && bpp == dst_bpp {
            let copy_bytes = ((bounds.max_x - bounds.min_x) as usize) * bpp;
            let x0 = bounds.min_x as usize;
            for py in bounds.min_y..bounds.max_y {
                let s_row = src.ptr.add((py as usize) * src_stride + x0 * bpp);
                let d_row = dst.ptr.add((py as usize) * dst_stride + x0 * dst_bpp);
                core::ptr::copy(s_row, d_row, copy_bytes);
            }
        } else {
            for py in bounds.min_y..bounds.max_y {
                for px in bounds.min_x..bounds.max_x {
                    let s_ptr = src
                        .ptr
                        .add((py as usize) * src_stride + (px as usize) * bpp);
                    let d_ptr = dst
                        .ptr
                        .add((py as usize) * dst_stride + (px as usize) * dst_bpp);
                    let c = read_color_pixel_fast(s_ptr, src.format);
                    write_color_pixel_fast(d_ptr, dst.format, c);
                }
            }
        }
        return;
    }

    // Fast tile-aware R8_UNORM 4× MSAA resolve (supports deferred FastClear!).
    if src.samples == 4
        && src.format == sys::VK_FORMAT_R8_UNORM
        && dst.format == sys::VK_FORMAT_R8_UNORM
    {
        let (tx0, ty0, tx1, ty1) = bounds.tile_bounds();
        let p1_base = src.ptr.add(src_s_stride);
        let p2_base = src.ptr.add(src_s_stride * 2);
        let p3_base = src.ptr.add(src_s_stride * 3);
        for ty in ty0..ty1 {
            let tile_y0 = ty * 8;
            let y_lo = tile_y0.max(bounds.min_y);
            let y_hi = (tile_y0 + 8).min(bounds.max_y);
            for tx in tx0..tx1 {
                let tile_x0 = tx * 8;
                let x_lo = tile_x0.max(bounds.min_x);
                let x_hi = (tile_x0 + 8).min(bounds.max_x);
                let rw = (x_hi - x_lo) as usize;
                if rw == 0 {
                    continue;
                }
                if let Some(fc) = fast_clear {
                    if let Some(clear_word) = fc.lookup_tile(tx as u32, ty as u32, src) {
                        let bval = clear_word as u8;
                        for py in y_lo..y_hi {
                            let d_row = dst.ptr.add((py as usize) * dst_stride + (x_lo as usize));
                            core::ptr::write_bytes(d_row, bval, rw);
                        }
                        continue;
                    }
                }
                for py in y_lo..y_hi {
                    let s_off = (py as usize) * src_stride + (x_lo as usize);
                    let d_row = dst.ptr.add((py as usize) * dst_stride + (x_lo as usize));
                    let s0 = src.ptr.add(s_off);
                    let s1 = p1_base.add(s_off);
                    let s2 = p2_base.add(s_off);
                    let s3 = p3_base.add(s_off);
                    for i in 0..rw {
                        let sum = (*s0.add(i) as u32)
                            + (*s1.add(i) as u32)
                            + (*s2.add(i) as u32)
                            + (*s3.add(i) as u32)
                            + 2;
                        *d_row.add(i) = (sum >> 2) as u8;
                    }
                }
            }
        }
        return;
    }

    // Fast 32bpp tile-aware packed resolve!
    if src.samples == 4 && is_cached_color_32_format(src.format) && src.format == dst.format {
        let (tx0, ty0, tx1, ty1) = bounds.tile_bounds();
        let p1_base = src.ptr.add(src_s_stride);
        let p2_base = src.ptr.add(src_s_stride * 2);
        let p3_base = src.ptr.add(src_s_stride * 3);
        for ty in ty0..ty1 {
            let tile_y0 = ty * 8;
            let y_lo = tile_y0.max(bounds.min_y);
            let y_hi = (tile_y0 + 8).min(bounds.max_y);
            for tx in tx0..tx1 {
                let tile_x0 = tx * 8;
                let x_lo = tile_x0.max(bounds.min_x);
                let x_hi = (tile_x0 + 8).min(bounds.max_x);
                let rw = (x_hi - x_lo) as usize;
                if rw == 0 {
                    continue;
                }
                // 1. Untouched FastClear tile -> fill `dst` directly with `clear_word` (0 MSAA reads!).
                if let Some(fc) = fast_clear {
                    if let Some(clear_word) = fc.lookup_tile(tx as u32, ty as u32, src) {
                        for py in y_lo..y_hi {
                            let d_row = dst
                                .ptr
                                .add((py as usize) * dst_stride + (x_lo as usize) * 4)
                                as *mut u32;
                            for i in 0..rw {
                                d_row.add(i).write_unaligned(clear_word);
                            }
                        }
                        continue;
                    }
                }
                // 2. Check per-pixel packed bitmask for this 8×8 tile.
                let packed = packed_table
                    .map(|pt| pt.get(morton_tile_idx(tx as u32, ty as u32)))
                    .unwrap_or(0);
                if packed == u64::MAX {
                    // Entire 8×8 tile is single-sample packed -> straight plane-0 copy (0 averaging!).
                    let copy_bytes = rw * 4;
                    for py in y_lo..y_hi {
                        let s_row = src
                            .ptr
                            .add((py as usize) * src_stride + (x_lo as usize) * 4);
                        let d_row = dst
                            .ptr
                            .add((py as usize) * dst_stride + (x_lo as usize) * 4);
                        core::ptr::copy(s_row, d_row, copy_bytes);
                    }
                    continue;
                }
                if packed == 0 {
                    // Fully unpacked tile -> average all 4 samples per pixel (AVX2 8-wide!).
                    for py in y_lo..y_hi {
                        let s_off = (py as usize) * src_stride + (x_lo as usize) * 4;
                        let d_off = (py as usize) * dst_stride + (x_lo as usize) * 4;
                        let s0 = src.ptr.add(s_off) as *const u32;
                        let s1 = p1_base.add(s_off) as *const u32;
                        let s2 = p2_base.add(s_off) as *const u32;
                        let s3 = p3_base.add(s_off) as *const u32;
                        let d = dst.ptr.add(d_off) as *mut u32;
                        resolve_row_32_fast(src.format, s0, s1, s2, s3, d, rw);
                    }
                    continue;
                }
                // 3. Mixed packed + unpacked tile: row-wise packed copy / AVX2 masked resolve!
                let is_linear_avx2 = matches!(
                    src.format,
                    sys::VK_FORMAT_R8G8B8A8_UNORM
                        | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
                        | sys::VK_FORMAT_B8G8R8A8_UNORM
                        | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
                );
                if is_linear_avx2 && x_lo == tile_x0 && rw == 8 {
                    for py in y_lo..y_hi {
                        let ry = (py - tile_y0) as usize;
                        let rmask = packed_row_mask(packed, ry);
                        let s_off = (py as usize) * src_stride + (x_lo as usize) * 4;
                        let d_off = (py as usize) * dst_stride + (x_lo as usize) * 4;
                        if rmask == 0xFF {
                            core::ptr::copy(src.ptr.add(s_off), dst.ptr.add(d_off), 32);
                        } else if rmask == 0 {
                            resolve_row_32_fast(
                                src.format,
                                src.ptr.add(s_off) as *const u32,
                                p1_base.add(s_off) as *const u32,
                                p2_base.add(s_off) as *const u32,
                                p3_base.add(s_off) as *const u32,
                                dst.ptr.add(d_off) as *mut u32,
                                8,
                            );
                        } else {
                            resolve_row_32_masked_fast(
                                src.format,
                                src.ptr.add(s_off) as *const u32,
                                p1_base.add(s_off) as *const u32,
                                p2_base.add(s_off) as *const u32,
                                p3_base.add(s_off) as *const u32,
                                dst.ptr.add(d_off) as *mut u32,
                                rmask,
                            );
                        }
                    }
                    continue;
                }
                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let nibble = ((packed >> (q * 4)) & 0xF) as u8;
                    for sub in 0..4usize {
                        let px = tile_x0 + (qx as i32) + ((sub & 1) as i32);
                        let py = tile_y0 + (qy as i32) + (((sub >> 1) & 1) as i32);
                        if px < x_lo || px >= x_hi || py < y_lo || py >= y_hi {
                            continue;
                        }
                        let s_off = (py as usize) * src_stride + (px as usize) * 4;
                        let d_ptr =
                            dst.ptr.add((py as usize) * dst_stride + (px as usize) * 4) as *mut u32;
                        let v0 = (src.ptr.add(s_off) as *const u32).read_unaligned();
                        if (nibble & (1u8 << sub)) != 0 {
                            d_ptr.write_unaligned(v0);
                        } else {
                            let v1 = (p1_base.add(s_off) as *const u32).read_unaligned();
                            let v2 = (p2_base.add(s_off) as *const u32).read_unaligned();
                            let v3 = (p3_base.add(s_off) as *const u32).read_unaligned();
                            d_ptr.write_unaligned(resolve_word_32(src.format, v0, v1, v2, v3));
                        }
                    }
                }
            }
        }
        return;
    }

    // Fast AVX2 byte-UNORM resolve (`R8_UNORM`, `A8_UNORM`, `R8G8_UNORM`, `R8G8B8_UNORM`).
    if src.samples == 4 && is_byte_unorm_resolve_format(src.format) && src.format == dst.format {
        let p1 = src.ptr.add(src_s_stride);
        let p2 = src.ptr.add(src_s_stride * 2);
        let p3 = src.ptr.add(src_s_stride * 3);
        let x0 = bounds.min_x as usize;
        let row_bytes = ((bounds.max_x - bounds.min_x) as usize) * bpp;
        for py in bounds.min_y..bounds.max_y {
            let s_off = (py as usize) * src_stride + x0 * bpp;
            let d_off = (py as usize) * dst_stride + x0 * bpp;
            resolve_bytes_unorm8_fast(
                src.ptr.add(s_off),
                p1.add(s_off),
                p2.add(s_off),
                p3.add(s_off),
                dst.ptr.add(d_off),
                row_bytes,
            );
        }
        return;
    }

    // Fast f16 channel resolve (`R16_SFLOAT`, `R16G16_SFLOAT`, `R16G16B16A16_SFLOAT`).
    if src.samples == 4 && is_f16_resolve_format(src.format) && src.format == dst.format {
        let p1 = src.ptr.add(src_s_stride);
        let p2 = src.ptr.add(src_s_stride * 2);
        let p3 = src.ptr.add(src_s_stride * 3);
        let x0 = bounds.min_x as usize;
        let ch_count = ((bounds.max_x - bounds.min_x) as usize) * (bpp / 2);
        for py in bounds.min_y..bounds.max_y {
            let s_off = (py as usize) * src_stride + x0 * bpp;
            let d_off = (py as usize) * dst_stride + x0 * bpp;
            resolve_f16_channels_fast(
                src.ptr.add(s_off) as *const u16,
                p1.add(s_off) as *const u16,
                p2.add(s_off) as *const u16,
                p3.add(s_off) as *const u16,
                dst.ptr.add(d_off) as *mut u16,
                ch_count,
            );
        }
        return;
    }

    // Generic format / non-4× sample count resolve (2× MSAA, RGBA32F, R16_UNORM, etc.).
    let n_samp = (src.samples as usize).clamp(2, 4);
    let inv_n = 1.0 / (n_samp as f32);
    for py in bounds.min_y..bounds.max_y {
        for px in bounds.min_x..bounds.max_x {
            let d_ptr = dst
                .ptr
                .add((py as usize) * dst_stride + (px as usize) * dst_bpp);
            let tx = (px as u32) >> 3;
            let ty = (py as u32) >> 3;
            if let Some(fc) = fast_clear {
                if let Some(clear_word) = fc.lookup_tile(tx, ty, src) {
                    if src.format == dst.format && bpp == 4 {
                        (d_ptr as *mut u32).write_unaligned(clear_word);
                    } else if src.format == dst.format && bpp == 1 {
                        *d_ptr = clear_word as u8;
                    } else {
                        let bytes = clear_word.to_ne_bytes();
                        let c = read_color_pixel_fast(bytes.as_ptr(), src.format);
                        write_color_pixel_fast(d_ptr, dst.format, c);
                    }
                    continue;
                }
            }
            let s_off = (py as usize) * src_stride + (px as usize) * bpp;
            let is_packed = packed_table.is_some_and(|pt| {
                let packed = pt.get(morton_tile_idx(tx, ty));
                if packed == 0 {
                    false
                } else {
                    (packed_row_mask(packed, (py as usize) & 7) & (1u8 << ((px as usize) & 7))) != 0
                }
            });
            if is_packed {
                let c = read_color_pixel_fast(src.ptr.add(s_off), src.format);
                write_color_pixel_fast(d_ptr, dst.format, c);
                continue;
            }
            let color =
                average_color_samples(src.ptr.add(s_off), src_s_stride, src.format, n_samp, inv_n);
            write_color_pixel_fast(d_ptr, dst.format, color);
        }
    }
}

/// Resolve a rectangular region from a 4× MSAA `src` plane into a 1× `dst` plane (`vkCmdResolveImage[2]`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn resolve_image_region_msaa4(
    src_ptr: *const u8,
    src_stride: usize,
    src_sample_stride: usize,
    src_samples: u32,
    src_format: sys::VkFormat,
    src_bpp: usize,
    src_x0: usize,
    src_y0: usize,
    dst_ptr: *mut u8,
    dst_stride: usize,
    dst_format: sys::VkFormat,
    dst_bpp: usize,
    dst_x0: usize,
    dst_y0: usize,
    width: usize,
    height: usize,
) {
    if src_ptr.is_null() || dst_ptr.is_null() || width == 0 || height == 0 {
        return;
    }
    if src_samples <= 1 || src_sample_stride == 0 || is_integer_color_format(src_format) {
        if src_format == dst_format && src_bpp == dst_bpp {
            let copy_bytes = width * src_bpp;
            for row in 0..height {
                let s_row = src_ptr.add((src_y0 + row) * src_stride + src_x0 * src_bpp);
                let d_row = dst_ptr.add((dst_y0 + row) * dst_stride + dst_x0 * dst_bpp);
                core::ptr::copy(s_row, d_row, copy_bytes);
            }
        } else {
            for row in 0..height {
                for x in 0..width {
                    let s_ptr = src_ptr.add((src_y0 + row) * src_stride + (src_x0 + x) * src_bpp);
                    let d_ptr = dst_ptr.add((dst_y0 + row) * dst_stride + (dst_x0 + x) * dst_bpp);
                    let c = read_color_pixel_fast(s_ptr, src_format);
                    write_color_pixel_fast(d_ptr, dst_format, c);
                }
            }
        }
        return;
    }
    if src_samples == 4 && is_cached_color_32_format(src_format) && src_format == dst_format {
        let p1 = src_ptr.add(src_sample_stride);
        let p2 = src_ptr.add(src_sample_stride * 2);
        let p3 = src_ptr.add(src_sample_stride * 3);
        for row in 0..height {
            let s_off = (src_y0 + row) * src_stride + src_x0 * 4;
            let d_off = (dst_y0 + row) * dst_stride + dst_x0 * 4;
            let s0 = src_ptr.add(s_off) as *const u32;
            let s1 = p1.add(s_off) as *const u32;
            let s2 = p2.add(s_off) as *const u32;
            let s3 = p3.add(s_off) as *const u32;
            let d = dst_ptr.add(d_off) as *mut u32;
            resolve_row_32_fast(src_format, s0, s1, s2, s3, d, width);
        }
        return;
    }
    if src_samples == 4 && is_byte_unorm_resolve_format(src_format) && src_format == dst_format {
        let p1 = src_ptr.add(src_sample_stride);
        let p2 = src_ptr.add(src_sample_stride * 2);
        let p3 = src_ptr.add(src_sample_stride * 3);
        let row_bytes = width * src_bpp;
        for row in 0..height {
            let s_off = (src_y0 + row) * src_stride + src_x0 * src_bpp;
            let d_off = (dst_y0 + row) * dst_stride + dst_x0 * dst_bpp;
            resolve_bytes_unorm8_fast(
                src_ptr.add(s_off),
                p1.add(s_off),
                p2.add(s_off),
                p3.add(s_off),
                dst_ptr.add(d_off),
                row_bytes,
            );
        }
        return;
    }
    if src_samples == 4 && is_f16_resolve_format(src_format) && src_format == dst_format {
        let p1 = src_ptr.add(src_sample_stride);
        let p2 = src_ptr.add(src_sample_stride * 2);
        let p3 = src_ptr.add(src_sample_stride * 3);
        let ch_count = width * (src_bpp / 2);
        for row in 0..height {
            let s_off = (src_y0 + row) * src_stride + src_x0 * src_bpp;
            let d_off = (dst_y0 + row) * dst_stride + dst_x0 * dst_bpp;
            resolve_f16_channels_fast(
                src_ptr.add(s_off) as *const u16,
                p1.add(s_off) as *const u16,
                p2.add(s_off) as *const u16,
                p3.add(s_off) as *const u16,
                dst_ptr.add(d_off) as *mut u16,
                ch_count,
            );
        }
        return;
    }
    let n_samp = (src_samples as usize).clamp(2, 4);
    let inv_n = 1.0 / (n_samp as f32);
    for row in 0..height {
        for x in 0..width {
            let s_off = (src_y0 + row) * src_stride + (src_x0 + x) * src_bpp;
            let d_ptr = dst_ptr.add((dst_y0 + row) * dst_stride + (dst_x0 + x) * dst_bpp);
            let color = average_color_samples(
                src_ptr.add(s_off),
                src_sample_stride,
                src_format,
                n_samp,
                inv_n,
            );
            write_color_pixel_fast(d_ptr, dst_format, color);
        }
    }
}

/// Fast attachment clear: pre-encodes the clear pixel ONCE outside the `(py, px)` loop!
/// Clears all `att.samples.max(1)` sample planes for MSAA attachments.
pub fn clear_color_attachment_fast(att: &ActiveAttachment, area: PixelRect, rgba: [f32; 4]) {
    if att.ptr.is_null() {
        return;
    }
    let bounds = area.intersect(PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: att.width as i32,
        max_y: att.height as i32,
    });
    if bounds.is_empty() {
        return;
    }
    let bpp = (att.bpp as usize).clamp(1, 16);
    let mut encoded = [0u8; 16];
    write_color_pixel_fast(encoded.as_mut_ptr(), att.format, rgba);
    let x0 = bounds.min_x as usize;
    let x1 = bounds.max_x as usize;
    let count = x1 - x0;
    let stride = att.row_stride as usize;
    let sample_count = att.samples.max(1) as usize;
    let sample_stride = att.sample_stride as usize;
    let uniform_byte = encoded[..bpp].iter().all(|&b| b == encoded[0]);
    let row_bytes = count * bpp;
    let full_rows = x0 == 0 && row_bytes == stride;
    let rows = (bounds.max_y - bounds.min_y) as usize;
    unsafe {
        for s in 0..sample_count {
            let base_ptr = att.ptr.add(s * sample_stride);
            if uniform_byte {
                let b = encoded[0];
                if full_rows {
                    let start = base_ptr.add((bounds.min_y as usize) * stride);
                    core::ptr::write_bytes(start, b, rows * stride);
                } else {
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0 * bpp);
                        core::ptr::write_bytes(row, b, row_bytes);
                    }
                }
                continue;
            }
            match bpp {
                1 => {
                    let b = encoded[0];
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0);
                        core::ptr::write_bytes(row, b, count);
                    }
                }
                2 => {
                    let w16 = u16::from_ne_bytes([encoded[0], encoded[1]]);
                    let w32 = (w16 as u32) | ((w16 as u32) << 16);
                    let w64 = (w32 as u64) | ((w32 as u64) << 32);
                    let quads = count >> 2;
                    let rem_start = quads << 2;
                    for py in bounds.min_y..bounds.max_y {
                        let row_b = base_ptr.add((py as usize) * stride + x0 * 2);
                        let row64 = row_b as *mut u64;
                        for i in 0..quads {
                            row64.add(i).write_unaligned(w64);
                        }
                        let row16 = row_b as *mut u16;
                        for i in rem_start..count {
                            row16.add(i).write_unaligned(w16);
                        }
                    }
                }
                4 => {
                    let word = u32::from_ne_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
                    let pair = (word as u64) | ((word as u64) << 32);
                    let pairs = count >> 1;
                    let rem = count & 1;
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0 * 4) as *mut u64;
                        for i in 0..pairs {
                            row.add(i).write_unaligned(pair);
                        }
                        if rem != 0 {
                            (row.add(pairs) as *mut u32).write_unaligned(word);
                        }
                    }
                }
                8 => {
                    let word = u64::from_ne_bytes([
                        encoded[0], encoded[1], encoded[2], encoded[3], encoded[4], encoded[5],
                        encoded[6], encoded[7],
                    ]);
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0 * 8) as *mut u64;
                        for i in 0..count {
                            row.add(i).write_unaligned(word);
                        }
                    }
                }
                _ => {
                    for py in bounds.min_y..bounds.max_y {
                        let row = base_ptr.add((py as usize) * stride + x0 * bpp);
                        for i in 0..count {
                            core::ptr::copy_nonoverlapping(encoded.as_ptr(), row.add(i * bpp), bpp);
                        }
                    }
                }
            }
        }
    }
}
