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

//! Color format pack/unpack, Vulkan logic-op evaluation, and full Vulkan blend math.

use vrooom_vk::sys;
use vrooom_vk::{f16_to_f32_bits, f32_to_f16_bits, linear_to_srgb_u8, srgb_u8_to_linear};

use crate::types::ColorBlendState;

// ============================================================================
// Packed Channel Helpers
// ============================================================================

#[inline(always)]
pub(super) fn f32_to_u8_unorm(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline(always)]
pub(super) fn f32_to_u16_unorm(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

#[inline(always)]
pub(super) fn f32_to_i8_snorm(v: f32) -> u8 {
    (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8
}

#[inline(always)]
pub(super) fn snorm8_to_f32(b: u8) -> f32 {
    ((b as i8) as f32 / 127.0).clamp(-1.0, 1.0)
}

#[inline(always)]
pub(super) fn f32_to_i16_snorm(v: f32) -> u16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16
}

#[inline(always)]
pub(super) fn snorm16_to_f32(h: u16) -> f32 {
    ((h as i16) as f32 / 32767.0).clamp(-1.0, 1.0)
}

#[inline(always)]
pub(super) fn decode_ufloat_11(v: u32) -> f32 {
    let exp = (v >> 6) & 0x1F;
    let mant = v & 0x3F;
    if exp == 0 {
        (mant as f32) * (1.0 / ((1u32 << 20) as f32))
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 17))
    }
}

#[inline(always)]
pub(super) fn decode_ufloat_10(v: u32) -> f32 {
    let exp = (v >> 5) & 0x1F;
    let mant = v & 0x1F;
    if exp == 0 {
        (mant as f32) * (1.0 / ((1u32 << 19) as f32))
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 18))
    }
}

#[inline(always)]
pub(super) fn encode_ufloat_n(v: f32, mant_bits: u32) -> u32 {
    if v.is_nan() {
        return (0x1F << mant_bits) | (1 << (mant_bits - 1));
    }
    if v <= 0.0 {
        return 0;
    }
    // Vulkan fp11/fp10: finite values above max finite saturate; +Inf remains +Inf.
    if v.is_finite() {
        let (max_value, max_bits) = if mant_bits == 6 {
            (65_024.0, 0x7BF)
        } else {
            (64_512.0, 0x3DF)
        };
        if v > max_value {
            return max_bits;
        }
    }
    let h = f32_to_f16_bits(v) as u32;
    if (h & 0x8000) != 0 {
        return 0;
    }
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;
    (exp << mant_bits) | (mant >> (10 - mant_bits))
}

#[inline(always)]
pub(super) fn encode_e5b9g9r9(r: f32, g: f32, b: f32) -> u32 {
    const MAX_VAL: f32 = 65408.0; // ((2^9 - 1) / 2^9) * 2^(31 - 15)
    let rc = if r.is_nan() || r <= 0.0 {
        0.0
    } else {
        r.min(MAX_VAL)
    };
    let gc = if g.is_nan() || g <= 0.0 {
        0.0
    } else {
        g.min(MAX_VAL)
    };
    let bc = if b.is_nan() || b <= 0.0 {
        0.0
    } else {
        b.min(MAX_VAL)
    };
    let max_c = rc.max(gc).max(bc);
    if max_c == 0.0 {
        return 0;
    }
    let exp_bits = ((max_c.to_bits() >> 23) & 0xFF) as i32;
    let mut exp_s = if exp_bits == 0 {
        0
    } else {
        (exp_bits - 127 + 16).clamp(0, 31)
    };
    let mut denom = f32::from_bits(((exp_s + 103) as u32) << 23);
    if (max_c / denom + 0.5).floor() >= 512.0 && exp_s < 31 {
        exp_s += 1;
        denom = f32::from_bits(((exp_s + 103) as u32) << 23);
    }
    // Adding 0.5 in f32 rounds the predecessor of 0.5 up to 1.0.
    // All channels are nonnegative, so round() also gives the required upward ties.
    let rm = ((rc / denom).round() as u32).min(511);
    let gm = ((gc / denom).round() as u32).min(511);
    let bm = ((bc / denom).round() as u32).min(511);
    ((exp_s as u32) << 27) | (bm << 18) | (gm << 9) | rm
}

#[inline(always)]
pub(super) const fn rt_fmt_bpp<const FMT: u32>() -> usize {
    match FMT {
        sys::VK_FORMAT_R8_UNORM
        | sys::VK_FORMAT_A8_UNORM
        | sys::VK_FORMAT_R8_SNORM
        | sys::VK_FORMAT_R8_UINT
        | sys::VK_FORMAT_R8_SINT
        | sys::VK_FORMAT_R8_SRGB => 1,
        sys::VK_FORMAT_R8G8_UNORM
        | sys::VK_FORMAT_R8G8_SNORM
        | sys::VK_FORMAT_R8G8_UINT
        | sys::VK_FORMAT_R8G8_SINT
        | sys::VK_FORMAT_R8G8_SRGB
        | sys::VK_FORMAT_R5G6B5_UNORM_PACK16
        | sys::VK_FORMAT_B5G6R5_UNORM_PACK16
        | sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16
        | sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16
        | sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16
        | sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16
        | sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16
        | sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16
        | sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16
        | sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16
        | sys::VK_FORMAT_R16_UNORM
        | sys::VK_FORMAT_R16_SNORM
        | sys::VK_FORMAT_R16_UINT
        | sys::VK_FORMAT_R16_SINT
        | sys::VK_FORMAT_R16_SFLOAT => 2,
        sys::VK_FORMAT_R16G16B16A16_UNORM
        | sys::VK_FORMAT_R16G16B16A16_SNORM
        | sys::VK_FORMAT_R16G16B16A16_UINT
        | sys::VK_FORMAT_R16G16B16A16_SINT
        | sys::VK_FORMAT_R16G16B16A16_SFLOAT
        | sys::VK_FORMAT_R32G32_UINT
        | sys::VK_FORMAT_R32G32_SINT
        | sys::VK_FORMAT_R32G32_SFLOAT => 8,
        sys::VK_FORMAT_R32G32B32A32_SFLOAT
        | sys::VK_FORMAT_R32G32B32A32_UINT
        | sys::VK_FORMAT_R32G32B32A32_SINT => 16,
        _ => 4,
    }
}

/// Per Vulkan spec §27.14, logical operations apply ONLY to signed/unsigned integer
/// and normalized fixed-point color attachments (never floating-point or sRGB).
#[inline(always)]
const fn rt_fmt_supports_logic_op<const FMT: u32>() -> bool {
    matches!(
        FMT,
        sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_R8_SNORM
            | sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8_SNORM
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_SNORM
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_B8G8R8A8_UNORM
            | sys::VK_FORMAT_B8G8R8A8_SNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_R5G6B5_UNORM_PACK16
            | sys::VK_FORMAT_B5G6R5_UNORM_PACK16
            | sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16
            | sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16
            | sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16
            | sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16
            | sys::VK_FORMAT_A8_UNORM
            | sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16
            | sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16
            | sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16
            | sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16
            | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
            | sys::VK_FORMAT_R16_UNORM
            | sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16G16_UNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16B16A16_UNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM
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
pub(super) const fn rt_fmt_is_integer<const FMT: u32>() -> bool {
    matches!(
        FMT,
        sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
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

/// Returns `1` for signed-integer (`SINT`) formats, `2` for unsigned-integer (`UINT`) formats,
/// and `0` for floating-point / normalized / sRGB formats.
#[inline]
pub const fn format_integer_kind(fmt: sys::VkFormat) -> u8 {
    match fmt {
        sys::VK_FORMAT_R8_SINT
        | sys::VK_FORMAT_R8G8_SINT
        | sys::VK_FORMAT_R8G8B8_SINT
        | sys::VK_FORMAT_B8G8R8_SINT
        | sys::VK_FORMAT_R8G8B8A8_SINT
        | sys::VK_FORMAT_B8G8R8A8_SINT
        | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
        | sys::VK_FORMAT_A2R10G10B10_SINT_PACK32
        | sys::VK_FORMAT_A2B10G10R10_SINT_PACK32
        | sys::VK_FORMAT_R16_SINT
        | sys::VK_FORMAT_R16G16_SINT
        | sys::VK_FORMAT_R16G16B16_SINT
        | sys::VK_FORMAT_R16G16B16A16_SINT
        | sys::VK_FORMAT_R32_SINT
        | sys::VK_FORMAT_R32G32_SINT
        | sys::VK_FORMAT_R32G32B32_SINT
        | sys::VK_FORMAT_R32G32B32A32_SINT => 1,
        sys::VK_FORMAT_R8_UINT
        | sys::VK_FORMAT_R8G8_UINT
        | sys::VK_FORMAT_R8G8B8_UINT
        | sys::VK_FORMAT_B8G8R8_UINT
        | sys::VK_FORMAT_R8G8B8A8_UINT
        | sys::VK_FORMAT_B8G8R8A8_UINT
        | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
        | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
        | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
        | sys::VK_FORMAT_R16_UINT
        | sys::VK_FORMAT_R16G16_UINT
        | sys::VK_FORMAT_R16G16B16_UINT
        | sys::VK_FORMAT_R16G16B16A16_UINT
        | sys::VK_FORMAT_R32_UINT
        | sys::VK_FORMAT_R32G32_UINT
        | sys::VK_FORMAT_R32G32B32_UINT
        | sys::VK_FORMAT_R32G32B32A32_UINT => 2,
        _ => 0,
    }
}

/// Combine two MSAA color samples using `VK_RESOLVE_MODE_MIN_BIT` or `VK_RESOLVE_MODE_MAX_BIT`
/// with exact integer comparison for `SINT`/`UINT` formats (which store raw 32-bit integer
/// bit patterns in `[f32; 4]` lanes).
#[inline]
pub fn combine_resolve_min_max(
    fmt: sys::VkFormat,
    mode: sys::VkResolveModeFlagBits,
    a: [f32; 4],
    b: [f32; 4],
) -> [f32; 4] {
    let is_min = mode == sys::VK_RESOLVE_MODE_MIN_BIT;
    let is_max = mode == sys::VK_RESOLVE_MODE_MAX_BIT;
    if !is_min && !is_max {
        return a;
    }
    let mut out = a;
    match format_integer_kind(fmt) {
        1 => {
            for k in 0..4 {
                let ia = a[k].to_bits() as i32;
                let ib = b[k].to_bits() as i32;
                let res = if is_min { ia.min(ib) } else { ia.max(ib) };
                out[k] = f32::from_bits(res as u32);
            }
        }
        2 => {
            for k in 0..4 {
                let ua = a[k].to_bits();
                let ub = b[k].to_bits();
                let res = if is_min { ua.min(ub) } else { ua.max(ub) };
                out[k] = f32::from_bits(res);
            }
        }
        _ => {
            for k in 0..4 {
                // Canonicalize signaling NaNs so AArch64 FMINNM/FMAXNM match x86-64 IEEE min/max.
                let ak = if a[k].is_nan() { f32::NAN } else { a[k] };
                let bk = if b[k].is_nan() { f32::NAN } else { b[k] };
                out[k] = if is_min { ak.min(bk) } else { ak.max(bk) };
            }
        }
    }
    out
}

#[inline(always)]
pub(super) unsafe fn read_rt_const<const FMT: u32>(ptr: *const u8) -> [f32; 4] {
    match FMT {
        sys::VK_FORMAT_R8_UNORM => [(*ptr) as f32 / 255.0, 0.0, 0.0, 1.0],
        sys::VK_FORMAT_R8_SRGB => [srgb_u8_to_linear(*ptr), 0.0, 0.0, 1.0],
        sys::VK_FORMAT_R8G8_UNORM => [
            (*ptr) as f32 / 255.0,
            (*ptr.add(1)) as f32 / 255.0,
            0.0,
            1.0,
        ],
        sys::VK_FORMAT_R8G8_SRGB => [
            srgb_u8_to_linear(*ptr),
            srgb_u8_to_linear(*ptr.add(1)),
            0.0,
            1.0,
        ],
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            let p = core::slice::from_raw_parts(ptr, 4);
            [
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
                p[3] as f32 / 255.0,
            ]
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM => {
            let p = core::slice::from_raw_parts(ptr, 4);
            [
                p[2] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[0] as f32 / 255.0,
                p[3] as f32 / 255.0,
            ]
        }
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            let p = core::slice::from_raw_parts(ptr, 4);
            [
                srgb_u8_to_linear(p[0]),
                srgb_u8_to_linear(p[1]),
                srgb_u8_to_linear(p[2]),
                p[3] as f32 / 255.0,
            ]
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => {
            let p = core::slice::from_raw_parts(ptr, 4);
            [
                srgb_u8_to_linear(p[2]),
                srgb_u8_to_linear(p[1]),
                srgb_u8_to_linear(p[0]),
                p[3] as f32 / 255.0,
            ]
        }
        sys::VK_FORMAT_R8_SNORM => [snorm8_to_f32(*ptr), 0.0, 0.0, 1.0],
        sys::VK_FORMAT_R8G8_SNORM => [snorm8_to_f32(*ptr), snorm8_to_f32(*ptr.add(1)), 0.0, 1.0],
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => [
            snorm8_to_f32(*ptr),
            snorm8_to_f32(*ptr.add(1)),
            snorm8_to_f32(*ptr.add(2)),
            snorm8_to_f32(*ptr.add(3)),
        ],
        sys::VK_FORMAT_B8G8R8A8_SNORM => [
            snorm8_to_f32(*ptr.add(2)),
            snorm8_to_f32(*ptr.add(1)),
            snorm8_to_f32(*ptr),
            snorm8_to_f32(*ptr.add(3)),
        ],
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                ((v >> 11) & 0x1F) as f32 / 31.0,
                ((v >> 5) & 0x3F) as f32 / 63.0,
                (v & 0x1F) as f32 / 31.0,
                1.0,
            ]
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                (v & 0x1F) as f32 / 31.0,
                ((v >> 5) & 0x3F) as f32 / 63.0,
                ((v >> 11) & 0x1F) as f32 / 31.0,
                1.0,
            ]
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                ((v >> 11) & 0x1F) as f32 / 31.0,
                ((v >> 6) & 0x1F) as f32 / 31.0,
                ((v >> 1) & 0x1F) as f32 / 31.0,
                (v & 1) as f32,
            ]
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                ((v >> 1) & 0x1F) as f32 / 31.0,
                ((v >> 6) & 0x1F) as f32 / 31.0,
                ((v >> 11) & 0x1F) as f32 / 31.0,
                (v & 1) as f32,
            ]
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                ((v >> 10) & 0x1F) as f32 / 31.0,
                ((v >> 5) & 0x1F) as f32 / 31.0,
                (v & 0x1F) as f32 / 31.0,
                ((v >> 15) & 1) as f32,
            ]
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                (v & 0x1F) as f32 / 31.0,
                ((v >> 5) & 0x1F) as f32 / 31.0,
                ((v >> 10) & 0x1F) as f32 / 31.0,
                ((v >> 15) & 1) as f32,
            ]
        }
        sys::VK_FORMAT_A8_UNORM => [0.0, 0.0, 0.0, *ptr as f32 / 255.0],
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                ((v >> 12) & 0xF) as f32 / 15.0,
                ((v >> 8) & 0xF) as f32 / 15.0,
                ((v >> 4) & 0xF) as f32 / 15.0,
                (v & 0xF) as f32 / 15.0,
            ]
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                ((v >> 4) & 0xF) as f32 / 15.0,
                ((v >> 8) & 0xF) as f32 / 15.0,
                ((v >> 12) & 0xF) as f32 / 15.0,
                (v & 0xF) as f32 / 15.0,
            ]
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                ((v >> 8) & 0xF) as f32 / 15.0,
                ((v >> 4) & 0xF) as f32 / 15.0,
                (v & 0xF) as f32 / 15.0,
                ((v >> 12) & 0xF) as f32 / 15.0,
            ]
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(ptr as *const u16) as u32;
            [
                (v & 0xF) as f32 / 15.0,
                ((v >> 4) & 0xF) as f32 / 15.0,
                ((v >> 8) & 0xF) as f32 / 15.0,
                ((v >> 12) & 0xF) as f32 / 15.0,
            ]
        }
        sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            let v = core::ptr::read_unaligned(ptr as *const u32);
            [
                f32::from_bits((v >> 20) & 0x3FF),
                f32::from_bits((v >> 10) & 0x3FF),
                f32::from_bits(v & 0x3FF),
                f32::from_bits((v >> 30) & 0x3),
            ]
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            let v = core::ptr::read_unaligned(ptr as *const u32);
            [
                f32::from_bits(v & 0x3FF),
                f32::from_bits((v >> 10) & 0x3FF),
                f32::from_bits((v >> 20) & 0x3FF),
                f32::from_bits((v >> 30) & 0x3),
            ]
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            let v = core::ptr::read_unaligned(ptr as *const u32);
            [
                (v & 0x3FF) as f32 / 1023.0,
                ((v >> 10) & 0x3FF) as f32 / 1023.0,
                ((v >> 20) & 0x3FF) as f32 / 1023.0,
                ((v >> 30) & 0x3) as f32 / 3.0,
            ]
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            let v = core::ptr::read_unaligned(ptr as *const u32);
            [
                ((v >> 20) & 0x3FF) as f32 / 1023.0,
                ((v >> 10) & 0x3FF) as f32 / 1023.0,
                (v & 0x3FF) as f32 / 1023.0,
                ((v >> 30) & 0x3) as f32 / 3.0,
            ]
        }
        sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            let v = core::ptr::read_unaligned(ptr as *const u32);
            [
                decode_ufloat_11(v & 0x7FF),
                decode_ufloat_11((v >> 11) & 0x7FF),
                decode_ufloat_10((v >> 22) & 0x3FF),
                1.0,
            ]
        }
        sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => {
            let v = core::ptr::read_unaligned(ptr as *const u32);
            let exp = ((v >> 27) & 0x1F) as i32 - 24;
            let scale = f32::from_bits(((exp + 127) as u32) << 23);
            [
                (v & 0x1FF) as f32 * scale,
                ((v >> 9) & 0x1FF) as f32 * scale,
                ((v >> 18) & 0x1FF) as f32 * scale,
                1.0,
            ]
        }
        sys::VK_FORMAT_R16_UNORM => [
            core::ptr::read_unaligned(ptr as *const u16) as f32 / 65535.0,
            0.0,
            0.0,
            1.0,
        ],
        sys::VK_FORMAT_R16G16_UNORM => {
            let h = ptr as *const u16;
            [
                core::ptr::read_unaligned(h) as f32 / 65535.0,
                core::ptr::read_unaligned(h.add(1)) as f32 / 65535.0,
                0.0,
                1.0,
            ]
        }
        sys::VK_FORMAT_R16G16B16A16_UNORM => {
            let h = ptr as *const u16;
            [
                core::ptr::read_unaligned(h) as f32 / 65535.0,
                core::ptr::read_unaligned(h.add(1)) as f32 / 65535.0,
                core::ptr::read_unaligned(h.add(2)) as f32 / 65535.0,
                core::ptr::read_unaligned(h.add(3)) as f32 / 65535.0,
            ]
        }
        sys::VK_FORMAT_R16_SNORM => [
            snorm16_to_f32(core::ptr::read_unaligned(ptr as *const u16)),
            0.0,
            0.0,
            1.0,
        ],
        sys::VK_FORMAT_R16G16_SNORM => {
            let h = ptr as *const u16;
            [
                snorm16_to_f32(core::ptr::read_unaligned(h)),
                snorm16_to_f32(core::ptr::read_unaligned(h.add(1))),
                0.0,
                1.0,
            ]
        }
        sys::VK_FORMAT_R16G16B16A16_SNORM => {
            let h = ptr as *const u16;
            [
                snorm16_to_f32(core::ptr::read_unaligned(h)),
                snorm16_to_f32(core::ptr::read_unaligned(h.add(1))),
                snorm16_to_f32(core::ptr::read_unaligned(h.add(2))),
                snorm16_to_f32(core::ptr::read_unaligned(h.add(3))),
            ]
        }
        sys::VK_FORMAT_R16_SFLOAT => [
            f16_to_f32_bits(core::ptr::read_unaligned(ptr as *const u16)),
            0.0,
            0.0,
            1.0,
        ],
        sys::VK_FORMAT_R16G16_SFLOAT => {
            let h = ptr as *const u16;
            [
                f16_to_f32_bits(core::ptr::read_unaligned(h)),
                f16_to_f32_bits(core::ptr::read_unaligned(h.add(1))),
                0.0,
                1.0,
            ]
        }
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            let h = ptr as *const u16;
            [
                f16_to_f32_bits(core::ptr::read_unaligned(h)),
                f16_to_f32_bits(core::ptr::read_unaligned(h.add(1))),
                f16_to_f32_bits(core::ptr::read_unaligned(h.add(2))),
                f16_to_f32_bits(core::ptr::read_unaligned(h.add(3))),
            ]
        }
        sys::VK_FORMAT_R32_SFLOAT => [core::ptr::read_unaligned(ptr as *const f32), 0.0, 0.0, 1.0],
        sys::VK_FORMAT_R32G32_SFLOAT => {
            let f = ptr as *const f32;
            [
                core::ptr::read_unaligned(f),
                core::ptr::read_unaligned(f.add(1)),
                0.0,
                1.0,
            ]
        }
        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
            let f = ptr as *const f32;
            [
                core::ptr::read_unaligned(f),
                core::ptr::read_unaligned(f.add(1)),
                core::ptr::read_unaligned(f.add(2)),
                core::ptr::read_unaligned(f.add(3)),
            ]
        }
        // Integer formats preserve exact raw u32/i32 bit payloads inside f32 lanes
        sys::VK_FORMAT_R8_UINT => [f32::from_bits((*ptr) as u32), 0.0, 0.0, f32::from_bits(1)],
        sys::VK_FORMAT_R8_SINT => [
            f32::from_bits(((*ptr) as i8 as i32) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        sys::VK_FORMAT_R8G8_UINT => [
            f32::from_bits((*ptr) as u32),
            f32::from_bits((*ptr.add(1)) as u32),
            0.0,
            f32::from_bits(1),
        ],
        sys::VK_FORMAT_R8G8_SINT => [
            f32::from_bits(((*ptr) as i8 as i32) as u32),
            f32::from_bits(((*ptr.add(1)) as i8 as i32) as u32),
            0.0,
            f32::from_bits(1),
        ],
        sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => [
            f32::from_bits((*ptr) as u32),
            f32::from_bits((*ptr.add(1)) as u32),
            f32::from_bits((*ptr.add(2)) as u32),
            f32::from_bits((*ptr.add(3)) as u32),
        ],
        sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => [
            f32::from_bits(((*ptr) as i8 as i32) as u32),
            f32::from_bits(((*ptr.add(1)) as i8 as i32) as u32),
            f32::from_bits(((*ptr.add(2)) as i8 as i32) as u32),
            f32::from_bits(((*ptr.add(3)) as i8 as i32) as u32),
        ],
        sys::VK_FORMAT_R16_UINT => [
            f32::from_bits(core::ptr::read_unaligned(ptr as *const u16) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        sys::VK_FORMAT_R16_SINT => [
            f32::from_bits((core::ptr::read_unaligned(ptr as *const i16) as i32) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        sys::VK_FORMAT_R16G16_UINT => {
            let h = ptr as *const u16;
            [
                f32::from_bits(core::ptr::read_unaligned(h) as u32),
                f32::from_bits(core::ptr::read_unaligned(h.add(1)) as u32),
                0.0,
                f32::from_bits(1),
            ]
        }
        sys::VK_FORMAT_R16G16_SINT => {
            let h = ptr as *const i16;
            [
                f32::from_bits((core::ptr::read_unaligned(h) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(h.add(1)) as i32) as u32),
                0.0,
                f32::from_bits(1),
            ]
        }
        sys::VK_FORMAT_R16G16B16A16_UINT => {
            let h = ptr as *const u16;
            [
                f32::from_bits(core::ptr::read_unaligned(h) as u32),
                f32::from_bits(core::ptr::read_unaligned(h.add(1)) as u32),
                f32::from_bits(core::ptr::read_unaligned(h.add(2)) as u32),
                f32::from_bits(core::ptr::read_unaligned(h.add(3)) as u32),
            ]
        }
        sys::VK_FORMAT_R16G16B16A16_SINT => {
            let h = ptr as *const i16;
            [
                f32::from_bits((core::ptr::read_unaligned(h) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(h.add(1)) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(h.add(2)) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(h.add(3)) as i32) as u32),
            ]
        }
        sys::VK_FORMAT_R32_UINT | sys::VK_FORMAT_R32_SINT => [
            f32::from_bits(core::ptr::read_unaligned(ptr as *const u32)),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        sys::VK_FORMAT_R32G32_UINT | sys::VK_FORMAT_R32G32_SINT => {
            let u = ptr as *const u32;
            [
                f32::from_bits(core::ptr::read_unaligned(u)),
                f32::from_bits(core::ptr::read_unaligned(u.add(1))),
                0.0,
                f32::from_bits(1),
            ]
        }
        sys::VK_FORMAT_R32G32B32A32_UINT | sys::VK_FORMAT_R32G32B32A32_SINT => {
            let u = ptr as *const u32;
            [
                f32::from_bits(core::ptr::read_unaligned(u)),
                f32::from_bits(core::ptr::read_unaligned(u.add(1))),
                f32::from_bits(core::ptr::read_unaligned(u.add(2))),
                f32::from_bits(core::ptr::read_unaligned(u.add(3))),
            ]
        }
        sys::VK_FORMAT_R10X6_UNORM_PACK16 => {
            let r = ((core::ptr::read_unaligned(ptr as *const u16) >> 6) as f32) / 1023.0;
            [r, 0.0, 0.0, 1.0]
        }
        sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => {
            let h = ptr as *const u16;
            let r = ((core::ptr::read_unaligned(h) >> 6) as f32) / 1023.0;
            let g = ((core::ptr::read_unaligned(h.add(1)) >> 6) as f32) / 1023.0;
            [r, g, 0.0, 1.0]
        }
        _ => [0.0, 0.0, 0.0, 0.0],
    }
}

/// Byte layout of formats requiring masked stores: (memory slot of each RGBA channel, channel count,
/// bytes per channel).
///
/// SNORM decode/encode is not an exact round trip (byte 0x80 -> -1.0 -> 0x81), so masked-out
/// channels must not be re-encoded from floats (Vulkan leaves them unmodified).
/// Converting a signaling half NaN to f32 and back also sets the quiet bit.
const fn masked_layout(format: sys::VkFormat) -> Option<([usize; 4], usize, usize)> {
    match format {
        sys::VK_FORMAT_R8_SNORM => Some(([0, 0, 0, 0], 1, 1)),
        sys::VK_FORMAT_R8G8_SNORM => Some(([0, 1, 0, 0], 2, 1)),
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            Some(([0, 1, 2, 3], 4, 1))
        }
        sys::VK_FORMAT_B8G8R8A8_SNORM => Some(([2, 1, 0, 3], 4, 1)),
        sys::VK_FORMAT_R16_SNORM | sys::VK_FORMAT_R16_SFLOAT => Some(([0, 0, 0, 0], 1, 2)),
        sys::VK_FORMAT_R16G16_SNORM | sys::VK_FORMAT_R16G16_SFLOAT => Some(([0, 1, 0, 0], 2, 2)),
        sys::VK_FORMAT_R16G16B16A16_SNORM | sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            Some(([0, 1, 2, 3], 4, 2))
        }
        _ => None,
    }
}

/// Returns the layout only when `write_mask` leaves at least one channel of a listed format
/// untouched. A full mask (or any other format) can take the plain whole-pixel write.
#[inline(always)]
const fn partial_write_layout(
    format: sys::VkFormat,
    write_mask: u32,
) -> Option<([usize; 4], usize, usize)> {
    match masked_layout(format) {
        Some(layout) if write_mask & ((1 << layout.1) - 1) != (1 << layout.1) - 1 => Some(layout),
        _ => None,
    }
}

/// Stores the channels enabled in `write_mask` from the `encoded` pixel. `dst` is never read,
/// and the bytes of masked-out channels are never written.
#[inline(always)]
unsafe fn store_enabled_channels(
    dst: *mut u8,
    encoded: &[u8; 8],
    (slots, channels, width): ([usize; 4], usize, usize),
    write_mask: u32,
) {
    for (c, &slot) in slots.iter().enumerate().take(channels) {
        if (write_mask & (1 << c)) != 0 {
            let off = slot * width;
            core::ptr::copy_nonoverlapping(encoded.as_ptr().add(off), dst.add(off), width);
        }
    }
}

/// Bit mask of the enabled 11/11/10-bit channels of `VK_FORMAT_B10G11R11_UFLOAT_PACK32`.
///
/// Masked-out channels must preserve their raw NaN/payload bits rather than round-tripping
/// through f32 and canonicalizing into a single quiet NaN payload.
#[inline(always)]
pub(super) const fn b10g11r11_write_bit_mask(write_mask: u32) -> u32 {
    let mut bits = 0u32;
    if (write_mask & 1) != 0 {
        bits |= 0x0000_07FF; // R: bits 0..11
    }
    if (write_mask & 2) != 0 {
        bits |= 0x003F_F800; // G: bits 11..22
    }
    if (write_mask & 4) != 0 {
        bits |= 0xFFC0_0000; // B: bits 22..32
    }
    bits
}

/// [`write_rt_const`] honoring `write_mask` on the raw bytes/bits of formats with lossy round
/// trips (SNORM, `R16*_SFLOAT`, and `B10G11R11_UFLOAT_PACK32`).
/// For other formats `rgba` must already hold the destination value of masked-out channels.
#[inline(always)]
pub(super) unsafe fn write_rt_const_masked<const FMT: u32>(
    ptr: *mut u8,
    rgba: [f32; 4],
    write_mask: u32,
) {
    if let Some(layout) = partial_write_layout(FMT, write_mask) {
        let mut encoded = [0u8; 8];
        write_rt_const::<FMT>(encoded.as_mut_ptr(), rgba);
        store_enabled_channels(ptr, &encoded, layout, write_mask);
    } else if FMT == sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 && (write_mask & 7) != 7 {
        let bit_mask = b10g11r11_write_bit_mask(write_mask);
        if bit_mask != 0 {
            let mut new_word = 0u32;
            write_rt_const::<FMT>((&mut new_word as *mut u32).cast(), rgba);
            let old_word = core::ptr::read_unaligned(ptr as *const u32);
            core::ptr::write_unaligned(
                ptr as *mut u32,
                (old_word & !bit_mask) | (new_word & bit_mask),
            );
        }
    } else {
        write_rt_const::<FMT>(ptr, rgba);
    }
}

/// Runtime-format counterpart of [`write_rt_const_masked`] for the generic ROP path.
/// `format` may be a packed alias such as `A8B8G8R8_SNORM_PACK32`.
#[inline(always)]
pub(super) unsafe fn write_color_pixel_fast_masked(
    ptr: *mut u8,
    format: sys::VkFormat,
    rgba: [f32; 4],
    write_mask: u32,
) {
    if let Some(layout) = partial_write_layout(format, write_mask) {
        let mut encoded = [0u8; 8];
        write_color_pixel_fast(encoded.as_mut_ptr(), format, rgba);
        store_enabled_channels(ptr, &encoded, layout, write_mask);
    } else if format == sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 && (write_mask & 7) != 7 {
        let bit_mask = b10g11r11_write_bit_mask(write_mask);
        if bit_mask != 0 {
            let mut new_word = 0u32;
            write_color_pixel_fast((&mut new_word as *mut u32).cast(), format, rgba);
            let old_word = core::ptr::read_unaligned(ptr as *const u32);
            core::ptr::write_unaligned(
                ptr as *mut u32,
                (old_word & !bit_mask) | (new_word & bit_mask),
            );
        }
    } else {
        write_color_pixel_fast(ptr, format, rgba);
    }
}

#[inline(always)]
pub(super) unsafe fn write_rt_const<const FMT: u32>(ptr: *mut u8, rgba: [f32; 4]) {
    match FMT {
        sys::VK_FORMAT_R8_UNORM => {
            *ptr = f32_to_u8_unorm(rgba[0]);
        }
        sys::VK_FORMAT_R8_SRGB => {
            *ptr = linear_to_srgb_u8(rgba[0]);
        }
        sys::VK_FORMAT_R8G8_UNORM => {
            *ptr = f32_to_u8_unorm(rgba[0]);
            *ptr.add(1) = f32_to_u8_unorm(rgba[1]);
        }
        sys::VK_FORMAT_R8G8_SRGB => {
            *ptr = linear_to_srgb_u8(rgba[0]);
            *ptr.add(1) = linear_to_srgb_u8(rgba[1]);
        }
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            let packed = (f32_to_u8_unorm(rgba[0]) as u32)
                | ((f32_to_u8_unorm(rgba[1]) as u32) << 8)
                | ((f32_to_u8_unorm(rgba[2]) as u32) << 16)
                | ((f32_to_u8_unorm(rgba[3]) as u32) << 24);
            core::ptr::write_unaligned(ptr as *mut u32, packed);
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM => {
            let packed = (f32_to_u8_unorm(rgba[2]) as u32)
                | ((f32_to_u8_unorm(rgba[1]) as u32) << 8)
                | ((f32_to_u8_unorm(rgba[0]) as u32) << 16)
                | ((f32_to_u8_unorm(rgba[3]) as u32) << 24);
            core::ptr::write_unaligned(ptr as *mut u32, packed);
        }
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            let packed = (linear_to_srgb_u8(rgba[0]) as u32)
                | ((linear_to_srgb_u8(rgba[1]) as u32) << 8)
                | ((linear_to_srgb_u8(rgba[2]) as u32) << 16)
                | ((f32_to_u8_unorm(rgba[3]) as u32) << 24);
            core::ptr::write_unaligned(ptr as *mut u32, packed);
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => {
            let packed = (linear_to_srgb_u8(rgba[2]) as u32)
                | ((linear_to_srgb_u8(rgba[1]) as u32) << 8)
                | ((linear_to_srgb_u8(rgba[0]) as u32) << 16)
                | ((f32_to_u8_unorm(rgba[3]) as u32) << 24);
            core::ptr::write_unaligned(ptr as *mut u32, packed);
        }
        sys::VK_FORMAT_R8_SNORM => {
            *ptr = f32_to_i8_snorm(rgba[0]);
        }
        sys::VK_FORMAT_R8G8_SNORM => {
            *ptr = f32_to_i8_snorm(rgba[0]);
            *ptr.add(1) = f32_to_i8_snorm(rgba[1]);
        }
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            let packed = (f32_to_i8_snorm(rgba[0]) as u32)
                | ((f32_to_i8_snorm(rgba[1]) as u32) << 8)
                | ((f32_to_i8_snorm(rgba[2]) as u32) << 16)
                | ((f32_to_i8_snorm(rgba[3]) as u32) << 24);
            core::ptr::write_unaligned(ptr as *mut u32, packed);
        }
        sys::VK_FORMAT_B8G8R8A8_SNORM => {
            let packed = (f32_to_i8_snorm(rgba[2]) as u32)
                | ((f32_to_i8_snorm(rgba[1]) as u32) << 8)
                | ((f32_to_i8_snorm(rgba[0]) as u32) << 16)
                | ((f32_to_i8_snorm(rgba[3]) as u32) << 24);
            core::ptr::write_unaligned(ptr as *mut u32, packed);
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 63.0).round() as u16 & 0x3F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            core::ptr::write_unaligned(ptr as *mut u16, (r << 11) | (g << 5) | b);
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 63.0).round() as u16 & 0x3F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            core::ptr::write_unaligned(ptr as *mut u16, (b << 11) | (g << 5) | r);
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let a = rgba[3].clamp(0.0, 1.0).round() as u16 & 0x1;
            core::ptr::write_unaligned(ptr as *mut u16, (r << 11) | (g << 6) | (b << 1) | a);
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let a = rgba[3].clamp(0.0, 1.0).round() as u16 & 0x1;
            core::ptr::write_unaligned(ptr as *mut u16, (b << 11) | (g << 6) | (r << 1) | a);
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let a = rgba[3].clamp(0.0, 1.0).round() as u16 & 0x1;
            core::ptr::write_unaligned(ptr as *mut u16, (a << 15) | (r << 10) | (g << 5) | b);
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0).round() as u16 & 0x1F;
            let a = rgba[3].clamp(0.0, 1.0).round() as u16 & 0x1;
            core::ptr::write_unaligned(ptr as *mut u16, (a << 15) | (b << 10) | (g << 5) | r);
        }
        sys::VK_FORMAT_A8_UNORM => {
            *ptr = f32_to_u8_unorm(rgba[3]);
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            core::ptr::write_unaligned(ptr as *mut u16, (r << 12) | (g << 8) | (b << 4) | a);
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            core::ptr::write_unaligned(ptr as *mut u16, (b << 12) | (g << 8) | (r << 4) | a);
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            core::ptr::write_unaligned(ptr as *mut u16, (a << 12) | (r << 8) | (g << 4) | b);
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0).round() as u16 & 0xF;
            core::ptr::write_unaligned(ptr as *mut u16, (a << 12) | (b << 8) | (g << 4) | r);
        }
        sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            let r = rgba[0].to_bits() & 0x3FF;
            let g = rgba[1].to_bits() & 0x3FF;
            let b = rgba[2].to_bits() & 0x3FF;
            let a = rgba[3].to_bits() & 0x3;
            core::ptr::write_unaligned(ptr as *mut u32, b | (g << 10) | (r << 20) | (a << 30));
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            let r = rgba[0].to_bits() & 0x3FF;
            let g = rgba[1].to_bits() & 0x3FF;
            let b = rgba[2].to_bits() & 0x3FF;
            let a = rgba[3].to_bits() & 0x3;
            core::ptr::write_unaligned(ptr as *mut u32, r | (g << 10) | (b << 20) | (a << 30));
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF;
            let g = (rgba[1].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF;
            let b = (rgba[2].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF;
            let a = (rgba[3].clamp(0.0, 1.0) * 3.0).round() as u32 & 0x3;
            core::ptr::write_unaligned(ptr as *mut u32, r | (g << 10) | (b << 20) | (a << 30));
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF;
            let g = (rgba[1].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF;
            let b = (rgba[2].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF;
            let a = (rgba[3].clamp(0.0, 1.0) * 3.0).round() as u32 & 0x3;
            core::ptr::write_unaligned(ptr as *mut u32, b | (g << 10) | (r << 20) | (a << 30));
        }
        sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            let r = encode_ufloat_n(rgba[0], 6) & 0x7FF;
            let g = encode_ufloat_n(rgba[1], 6) & 0x7FF;
            let b = encode_ufloat_n(rgba[2], 5) & 0x3FF;
            core::ptr::write_unaligned(ptr as *mut u32, r | (g << 11) | (b << 22));
        }
        sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => {
            core::ptr::write_unaligned(ptr as *mut u32, encode_e5b9g9r9(rgba[0], rgba[1], rgba[2]));
        }
        sys::VK_FORMAT_R16_UNORM => {
            core::ptr::write_unaligned(ptr as *mut u16, f32_to_u16_unorm(rgba[0]));
        }
        sys::VK_FORMAT_R16G16_UNORM => {
            let h = ptr as *mut u16;
            core::ptr::write_unaligned(h, f32_to_u16_unorm(rgba[0]));
            core::ptr::write_unaligned(h.add(1), f32_to_u16_unorm(rgba[1]));
        }
        sys::VK_FORMAT_R16G16B16A16_UNORM => {
            let h = ptr as *mut u16;
            core::ptr::write_unaligned(h, f32_to_u16_unorm(rgba[0]));
            core::ptr::write_unaligned(h.add(1), f32_to_u16_unorm(rgba[1]));
            core::ptr::write_unaligned(h.add(2), f32_to_u16_unorm(rgba[2]));
            core::ptr::write_unaligned(h.add(3), f32_to_u16_unorm(rgba[3]));
        }
        sys::VK_FORMAT_R16_SNORM => {
            core::ptr::write_unaligned(ptr as *mut u16, f32_to_i16_snorm(rgba[0]));
        }
        sys::VK_FORMAT_R16G16_SNORM => {
            let h = ptr as *mut u16;
            core::ptr::write_unaligned(h, f32_to_i16_snorm(rgba[0]));
            core::ptr::write_unaligned(h.add(1), f32_to_i16_snorm(rgba[1]));
        }
        sys::VK_FORMAT_R16G16B16A16_SNORM => {
            let h = ptr as *mut u16;
            core::ptr::write_unaligned(h, f32_to_i16_snorm(rgba[0]));
            core::ptr::write_unaligned(h.add(1), f32_to_i16_snorm(rgba[1]));
            core::ptr::write_unaligned(h.add(2), f32_to_i16_snorm(rgba[2]));
            core::ptr::write_unaligned(h.add(3), f32_to_i16_snorm(rgba[3]));
        }
        sys::VK_FORMAT_R16_SFLOAT => {
            core::ptr::write_unaligned(ptr as *mut u16, f32_to_f16_bits(rgba[0]));
        }
        sys::VK_FORMAT_R16G16_SFLOAT => {
            let h = ptr as *mut u16;
            core::ptr::write_unaligned(h, f32_to_f16_bits(rgba[0]));
            core::ptr::write_unaligned(h.add(1), f32_to_f16_bits(rgba[1]));
        }
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            let h = ptr as *mut u16;
            core::ptr::write_unaligned(h, f32_to_f16_bits(rgba[0]));
            core::ptr::write_unaligned(h.add(1), f32_to_f16_bits(rgba[1]));
            core::ptr::write_unaligned(h.add(2), f32_to_f16_bits(rgba[2]));
            core::ptr::write_unaligned(h.add(3), f32_to_f16_bits(rgba[3]));
        }
        sys::VK_FORMAT_R32_SFLOAT => {
            core::ptr::write_unaligned(ptr as *mut f32, rgba[0]);
        }
        sys::VK_FORMAT_R32G32_SFLOAT => {
            let f = ptr as *mut f32;
            core::ptr::write_unaligned(f, rgba[0]);
            core::ptr::write_unaligned(f.add(1), rgba[1]);
        }
        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
            let f = ptr as *mut f32;
            core::ptr::write_unaligned(f, rgba[0]);
            core::ptr::write_unaligned(f.add(1), rgba[1]);
            core::ptr::write_unaligned(f.add(2), rgba[2]);
            core::ptr::write_unaligned(f.add(3), rgba[3]);
        }
        sys::VK_FORMAT_R8_UINT | sys::VK_FORMAT_R8_SINT => {
            *ptr = rgba[0].to_bits() as u8;
        }
        sys::VK_FORMAT_R8G8_UINT | sys::VK_FORMAT_R8G8_SINT => {
            *ptr = rgba[0].to_bits() as u8;
            *ptr.add(1) = rgba[1].to_bits() as u8;
        }
        sys::VK_FORMAT_R8G8B8A8_UINT
        | sys::VK_FORMAT_R8G8B8A8_SINT
        | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
        | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            let packed = (rgba[0].to_bits() & 0xFF)
                | ((rgba[1].to_bits() & 0xFF) << 8)
                | ((rgba[2].to_bits() & 0xFF) << 16)
                | ((rgba[3].to_bits() & 0xFF) << 24);
            core::ptr::write_unaligned(ptr as *mut u32, packed);
        }
        sys::VK_FORMAT_R16_UINT | sys::VK_FORMAT_R16_SINT => {
            core::ptr::write_unaligned(ptr as *mut u16, rgba[0].to_bits() as u16);
        }
        sys::VK_FORMAT_R16G16_UINT | sys::VK_FORMAT_R16G16_SINT => {
            let h = ptr as *mut u16;
            core::ptr::write_unaligned(h, rgba[0].to_bits() as u16);
            core::ptr::write_unaligned(h.add(1), rgba[1].to_bits() as u16);
        }
        sys::VK_FORMAT_R16G16B16A16_UINT | sys::VK_FORMAT_R16G16B16A16_SINT => {
            let h = ptr as *mut u16;
            core::ptr::write_unaligned(h, rgba[0].to_bits() as u16);
            core::ptr::write_unaligned(h.add(1), rgba[1].to_bits() as u16);
            core::ptr::write_unaligned(h.add(2), rgba[2].to_bits() as u16);
            core::ptr::write_unaligned(h.add(3), rgba[3].to_bits() as u16);
        }
        sys::VK_FORMAT_R32_UINT | sys::VK_FORMAT_R32_SINT => {
            core::ptr::write_unaligned(ptr as *mut u32, rgba[0].to_bits());
        }
        sys::VK_FORMAT_R32G32_UINT | sys::VK_FORMAT_R32G32_SINT => {
            let u = ptr as *mut u32;
            core::ptr::write_unaligned(u, rgba[0].to_bits());
            core::ptr::write_unaligned(u.add(1), rgba[1].to_bits());
        }
        sys::VK_FORMAT_R32G32B32A32_UINT | sys::VK_FORMAT_R32G32B32A32_SINT => {
            let u = ptr as *mut u32;
            core::ptr::write_unaligned(u, rgba[0].to_bits());
            core::ptr::write_unaligned(u.add(1), rgba[1].to_bits());
            core::ptr::write_unaligned(u.add(2), rgba[2].to_bits());
            core::ptr::write_unaligned(u.add(3), rgba[3].to_bits());
        }
        sys::VK_FORMAT_R10X6_UNORM_PACK16 => {
            let v = if rgba[0].is_nan() {
                0u16
            } else {
                (rgba[0].clamp(0.0, 1.0) * 1023.0).round() as u16
            };
            core::ptr::write_unaligned(ptr as *mut u16, v << 6);
        }
        sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => {
            let h = ptr as *mut u16;
            let r = if rgba[0].is_nan() {
                0u16
            } else {
                (rgba[0].clamp(0.0, 1.0) * 1023.0).round() as u16
            };
            let g = if rgba[1].is_nan() {
                0u16
            } else {
                (rgba[1].clamp(0.0, 1.0) * 1023.0).round() as u16
            };
            core::ptr::write_unaligned(h, r << 6);
            core::ptr::write_unaligned(h.add(1), g << 6);
        }
        _ => {}
    }
}

// ============================================================================
// Vulkan Logic Ops (All 16 VkLogicOp on Packed Raw Channel Bits)
// ============================================================================

#[inline(always)]
pub fn apply_logic_op(op: sys::VkLogicOp, s: u32, d: u32) -> u32 {
    match op {
        sys::VK_LOGIC_OP_CLEAR => 0,
        sys::VK_LOGIC_OP_AND => s & d,
        sys::VK_LOGIC_OP_AND_REVERSE => s & !d,
        sys::VK_LOGIC_OP_COPY => s,
        sys::VK_LOGIC_OP_AND_INVERTED => !s & d,
        sys::VK_LOGIC_OP_NO_OP => d,
        sys::VK_LOGIC_OP_XOR => s ^ d,
        sys::VK_LOGIC_OP_OR => s | d,
        sys::VK_LOGIC_OP_NOR => !(s | d),
        sys::VK_LOGIC_OP_EQUIVALENT => !(s ^ d),
        sys::VK_LOGIC_OP_INVERT => !d,
        sys::VK_LOGIC_OP_OR_REVERSE => s | !d,
        sys::VK_LOGIC_OP_COPY_INVERTED => !s,
        sys::VK_LOGIC_OP_OR_INVERTED => !s | d,
        sys::VK_LOGIC_OP_NAND => !(s & d),
        sys::VK_LOGIC_OP_SET => u32::MAX,
        _ => s,
    }
}

/// Convert FS output into logical RGBA channel integer bit patterns for `FMT`.
#[inline(always)]
pub(super) fn encode_src_channels_const<const FMT: u32>(src: [f32; 4]) -> [u32; 4] {
    match FMT {
        sys::VK_FORMAT_R8_UNORM
        | sys::VK_FORMAT_A8_UNORM
        | sys::VK_FORMAT_R8G8_UNORM
        | sys::VK_FORMAT_R8G8B8A8_UNORM
        | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
        | sys::VK_FORMAT_B8G8R8A8_UNORM => [
            f32_to_u8_unorm(src[0]) as u32,
            f32_to_u8_unorm(src[1]) as u32,
            f32_to_u8_unorm(src[2]) as u32,
            f32_to_u8_unorm(src[3]) as u32,
        ],
        sys::VK_FORMAT_R8_SNORM
        | sys::VK_FORMAT_R8G8_SNORM
        | sys::VK_FORMAT_R8G8B8A8_SNORM
        | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32
        | sys::VK_FORMAT_B8G8R8A8_SNORM => [
            f32_to_i8_snorm(src[0]) as u32,
            f32_to_i8_snorm(src[1]) as u32,
            f32_to_i8_snorm(src[2]) as u32,
            f32_to_i8_snorm(src[3]) as u32,
        ],
        sys::VK_FORMAT_R16_SNORM
        | sys::VK_FORMAT_R16G16_SNORM
        | sys::VK_FORMAT_R16G16B16A16_SNORM => [
            f32_to_i16_snorm(src[0]) as u32,
            f32_to_i16_snorm(src[1]) as u32,
            f32_to_i16_snorm(src[2]) as u32,
            f32_to_i16_snorm(src[3]) as u32,
        ],
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 | sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => [
            (src[0].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF,
            (src[1].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF,
            (src[2].clamp(0.0, 1.0) * 1023.0).round() as u32 & 0x3FF,
            (src[3].clamp(0.0, 1.0) * 3.0).round() as u32 & 0x3,
        ],
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => [
            src[0].to_bits() & 0x3FF,
            src[1].to_bits() & 0x3FF,
            src[2].to_bits() & 0x3FF,
            src[3].to_bits() & 0x3,
        ],
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16
        | sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16
        | sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16
        | sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => [
            (src[0].clamp(0.0, 1.0) * 15.0).round() as u32 & 0xF,
            (src[1].clamp(0.0, 1.0) * 15.0).round() as u32 & 0xF,
            (src[2].clamp(0.0, 1.0) * 15.0).round() as u32 & 0xF,
            (src[3].clamp(0.0, 1.0) * 15.0).round() as u32 & 0xF,
        ],
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 | sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => [
            (src[0].clamp(0.0, 1.0) * 31.0).round() as u32 & 0x1F,
            (src[1].clamp(0.0, 1.0) * 63.0).round() as u32 & 0x3F,
            (src[2].clamp(0.0, 1.0) * 31.0).round() as u32 & 0x1F,
            0,
        ],
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16
        | sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16
        | sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16
        | sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => [
            (src[0].clamp(0.0, 1.0) * 31.0).round() as u32 & 0x1F,
            (src[1].clamp(0.0, 1.0) * 31.0).round() as u32 & 0x1F,
            (src[2].clamp(0.0, 1.0) * 31.0).round() as u32 & 0x1F,
            src[3].clamp(0.0, 1.0).round() as u32 & 0x1,
        ],
        sys::VK_FORMAT_R16_UNORM
        | sys::VK_FORMAT_R16G16_UNORM
        | sys::VK_FORMAT_R16G16B16A16_UNORM => [
            f32_to_u16_unorm(src[0]) as u32,
            f32_to_u16_unorm(src[1]) as u32,
            f32_to_u16_unorm(src[2]) as u32,
            f32_to_u16_unorm(src[3]) as u32,
        ],
        sys::VK_FORMAT_R8_UINT
        | sys::VK_FORMAT_R8_SINT
        | sys::VK_FORMAT_R8G8_UINT
        | sys::VK_FORMAT_R8G8_SINT
        | sys::VK_FORMAT_R8G8B8A8_UINT
        | sys::VK_FORMAT_R8G8B8A8_SINT
        | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
        | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => [
            src[0].to_bits() & 0xFF,
            src[1].to_bits() & 0xFF,
            src[2].to_bits() & 0xFF,
            src[3].to_bits() & 0xFF,
        ],
        sys::VK_FORMAT_R16_UINT
        | sys::VK_FORMAT_R16_SINT
        | sys::VK_FORMAT_R16G16_UINT
        | sys::VK_FORMAT_R16G16_SINT
        | sys::VK_FORMAT_R16G16B16A16_UINT
        | sys::VK_FORMAT_R16G16B16A16_SINT => [
            src[0].to_bits() & 0xFFFF,
            src[1].to_bits() & 0xFFFF,
            src[2].to_bits() & 0xFFFF,
            src[3].to_bits() & 0xFFFF,
        ],
        sys::VK_FORMAT_R32_UINT
        | sys::VK_FORMAT_R32_SINT
        | sys::VK_FORMAT_R32G32_UINT
        | sys::VK_FORMAT_R32G32_SINT
        | sys::VK_FORMAT_R32G32B32A32_UINT
        | sys::VK_FORMAT_R32G32B32A32_SINT => [
            src[0].to_bits(),
            src[1].to_bits(),
            src[2].to_bits(),
            src[3].to_bits(),
        ],
        _ => [0; 4],
    }
}

/// Apply `logic_op` with `write_mask` directly on raw packed memory bits for `FMT`.
#[inline(always)]
pub(super) unsafe fn apply_logic_op_pixel_const<const FMT: u32>(
    ptr: *mut u8,
    src: [f32; 4],
    op: sys::VkLogicOp,
    write_mask: u32,
) {
    if !rt_fmt_supports_logic_op::<FMT>() {
        // Vulkan spec §27.14: logic ops do not apply to float/sRGB formats (behave as unblended write).
        if write_mask == 0xF {
            write_rt_const::<FMT>(ptr, src);
        } else if write_mask != 0 {
            let dst = read_rt_const::<FMT>(ptr);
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
            write_rt_const_masked::<FMT>(ptr, out, write_mask);
        }
        return;
    }
    if write_mask == 0 {
        return;
    }
    let s = encode_src_channels_const::<FMT>(src);
    match FMT {
        sys::VK_FORMAT_R8_UNORM
        | sys::VK_FORMAT_R8_SNORM
        | sys::VK_FORMAT_R8_UINT
        | sys::VK_FORMAT_R8_SINT => {
            if (write_mask & 1) != 0 {
                let d = (*ptr) as u32;
                *ptr = (apply_logic_op(op, s[0], d) & 0xFF) as u8;
            }
        }
        sys::VK_FORMAT_R8G8_UNORM
        | sys::VK_FORMAT_R8G8_SNORM
        | sys::VK_FORMAT_R8G8_UINT
        | sys::VK_FORMAT_R8G8_SINT => {
            if (write_mask & 1) != 0 {
                *ptr = (apply_logic_op(op, s[0], (*ptr) as u32) & 0xFF) as u8;
            }
            if (write_mask & 2) != 0 {
                *ptr.add(1) = (apply_logic_op(op, s[1], (*ptr.add(1)) as u32) & 0xFF) as u8;
            }
        }
        sys::VK_FORMAT_R8G8B8A8_UNORM
        | sys::VK_FORMAT_R8G8B8A8_SNORM
        | sys::VK_FORMAT_R8G8B8A8_UINT
        | sys::VK_FORMAT_R8G8B8A8_SINT => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u32);
            let s_raw = s[0] | (s[1] << 8) | (s[2] << 16) | (s[3] << 24);
            let res = apply_logic_op(op, s_raw, d_raw);
            let bit_mask = (if (write_mask & 1) != 0 {
                0x0000_00FF
            } else {
                0
            }) | (if (write_mask & 2) != 0 {
                0x0000_FF00
            } else {
                0
            }) | (if (write_mask & 4) != 0 {
                0x00FF_0000
            } else {
                0
            }) | (if (write_mask & 8) != 0 {
                0xFF00_0000
            } else {
                0
            });
            core::ptr::write_unaligned(ptr as *mut u32, (d_raw & !bit_mask) | (res & bit_mask));
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM | sys::VK_FORMAT_B8G8R8A8_SNORM => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u32);
            let s_raw = s[2] | (s[1] << 8) | (s[0] << 16) | (s[3] << 24);
            let res = apply_logic_op(op, s_raw, d_raw);
            let bit_mask = (if (write_mask & 4) != 0 {
                0x0000_00FF
            } else {
                0
            }) | (if (write_mask & 2) != 0 {
                0x0000_FF00
            } else {
                0
            }) | (if (write_mask & 1) != 0 {
                0x00FF_0000
            } else {
                0
            }) | (if (write_mask & 8) != 0 {
                0xFF00_0000
            } else {
                0
            });
            core::ptr::write_unaligned(ptr as *mut u32, (d_raw & !bit_mask) | (res & bit_mask));
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u32);
            let s_raw = s[0] | (s[1] << 10) | (s[2] << 20) | (s[3] << 30);
            let res = apply_logic_op(op, s_raw, d_raw);
            let bit_mask = (if (write_mask & 1) != 0 {
                0x0000_03FF
            } else {
                0
            }) | (if (write_mask & 2) != 0 {
                0x000F_FC00
            } else {
                0
            }) | (if (write_mask & 4) != 0 {
                0x3FF0_0000
            } else {
                0
            }) | (if (write_mask & 8) != 0 {
                0xC000_0000
            } else {
                0
            });
            core::ptr::write_unaligned(ptr as *mut u32, (d_raw & !bit_mask) | (res & bit_mask));
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u32);
            let s_raw = s[2] | (s[1] << 10) | (s[0] << 20) | (s[3] << 30);
            let res = apply_logic_op(op, s_raw, d_raw);
            let bit_mask = (if (write_mask & 4) != 0 {
                0x0000_03FF
            } else {
                0
            }) | (if (write_mask & 2) != 0 {
                0x000F_FC00
            } else {
                0
            }) | (if (write_mask & 1) != 0 {
                0x3FF0_0000
            } else {
                0
            }) | (if (write_mask & 8) != 0 {
                0xC000_0000
            } else {
                0
            });
            core::ptr::write_unaligned(ptr as *mut u32, (d_raw & !bit_mask) | (res & bit_mask));
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[0] << 12) | (s[1] << 8) | (s[2] << 4) | s[3];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 1) != 0 { 0xF000 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x0F00 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x00F0 } else { 0 })
                | (if (write_mask & 8) != 0 { 0x000F } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[2] << 12) | (s[1] << 8) | (s[0] << 4) | s[3];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 4) != 0 { 0xF000 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x0F00 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x00F0 } else { 0 })
                | (if (write_mask & 8) != 0 { 0x000F } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[3] << 12) | (s[0] << 8) | (s[1] << 4) | s[2];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 8) != 0 { 0xF000 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x0F00 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x00F0 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x000F } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[3] << 12) | (s[2] << 8) | (s[1] << 4) | s[0];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 8) != 0 { 0xF000 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x0F00 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x00F0 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x000F } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[0] << 11) | (s[1] << 5) | s[2];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 1) != 0 { 0xF800 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x07E0 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x001F } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[2] << 11) | (s[1] << 5) | s[0];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 4) != 0 { 0xF800 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x07E0 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x001F } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[0] << 11) | (s[1] << 6) | (s[2] << 1) | s[3];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 1) != 0 { 0xF800 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x07C0 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x003E } else { 0 })
                | (if (write_mask & 8) != 0 { 0x0001 } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[2] << 11) | (s[1] << 6) | (s[0] << 1) | s[3];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 4) != 0 { 0xF800 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x07C0 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x003E } else { 0 })
                | (if (write_mask & 8) != 0 { 0x0001 } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[3] << 15) | (s[0] << 10) | (s[1] << 5) | s[2];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 8) != 0 { 0x8000 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x7C00 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x03E0 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x001F } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
            let s_raw = (s[3] << 15) | (s[2] << 10) | (s[1] << 5) | s[0];
            let res = apply_logic_op(op, s_raw, d_raw);
            let bm = (if (write_mask & 8) != 0 { 0x8000 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x7C00 } else { 0 })
                | (if (write_mask & 2) != 0 { 0x03E0 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x001F } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u16, ((d_raw & !bm) | (res & bm)) as u16);
        }
        sys::VK_FORMAT_A8_UNORM => {
            if (write_mask & 8) != 0 {
                *ptr = (apply_logic_op(op, s[3], (*ptr) as u32) & 0xFF) as u8;
            }
        }
        sys::VK_FORMAT_R16_UNORM
        | sys::VK_FORMAT_R16_SNORM
        | sys::VK_FORMAT_R16_UINT
        | sys::VK_FORMAT_R16_SINT => {
            if (write_mask & 1) != 0 {
                let d = core::ptr::read_unaligned(ptr as *const u16) as u32;
                core::ptr::write_unaligned(
                    ptr as *mut u16,
                    (apply_logic_op(op, s[0], d) & 0xFFFF) as u16,
                );
            }
        }
        sys::VK_FORMAT_R16G16_UNORM
        | sys::VK_FORMAT_R16G16_SNORM
        | sys::VK_FORMAT_R16G16_UINT
        | sys::VK_FORMAT_R16G16_SINT => {
            let h = ptr as *mut u16;
            for c in 0..2 {
                if (write_mask & (1 << c)) != 0 {
                    let d = core::ptr::read_unaligned(h.add(c)) as u32;
                    core::ptr::write_unaligned(
                        h.add(c),
                        (apply_logic_op(op, s[c], d) & 0xFFFF) as u16,
                    );
                }
            }
        }
        sys::VK_FORMAT_R16G16B16A16_UNORM
        | sys::VK_FORMAT_R16G16B16A16_SNORM
        | sys::VK_FORMAT_R16G16B16A16_UINT
        | sys::VK_FORMAT_R16G16B16A16_SINT => {
            let h = ptr as *mut u16;
            for c in 0..4 {
                if (write_mask & (1 << c)) != 0 {
                    let d = core::ptr::read_unaligned(h.add(c)) as u32;
                    core::ptr::write_unaligned(
                        h.add(c),
                        (apply_logic_op(op, s[c], d) & 0xFFFF) as u16,
                    );
                }
            }
        }
        sys::VK_FORMAT_R32_UINT | sys::VK_FORMAT_R32_SINT => {
            if (write_mask & 1) != 0 {
                let d = core::ptr::read_unaligned(ptr as *const u32);
                core::ptr::write_unaligned(ptr as *mut u32, apply_logic_op(op, s[0], d));
            }
        }
        sys::VK_FORMAT_R32G32_UINT | sys::VK_FORMAT_R32G32_SINT => {
            let u = ptr as *mut u32;
            for c in 0..2 {
                if (write_mask & (1 << c)) != 0 {
                    let d = core::ptr::read_unaligned(u.add(c));
                    core::ptr::write_unaligned(u.add(c), apply_logic_op(op, s[c], d));
                }
            }
        }
        sys::VK_FORMAT_R32G32B32A32_UINT | sys::VK_FORMAT_R32G32B32A32_SINT => {
            let u = ptr as *mut u32;
            for c in 0..4 {
                if (write_mask & (1 << c)) != 0 {
                    let d = core::ptr::read_unaligned(u.add(c));
                    core::ptr::write_unaligned(u.add(c), apply_logic_op(op, s[c], d));
                }
            }
        }
        _ => {}
    }
}

// ============================================================================
// Full Vulkan Blending (All Core + Dual-Source Blend Factors & Blend Constants)
// ============================================================================

#[inline(always)]
const fn factor_uses_src1(f: sys::VkBlendFactor) -> bool {
    matches!(
        f,
        sys::VK_BLEND_FACTOR_SRC1_COLOR
            | sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR
            | sys::VK_BLEND_FACTOR_SRC1_ALPHA
            | sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA
    )
}

/// Returns `true` if `b` has blending enabled and any color/alpha blend factor references `src1`.
#[inline(always)]
pub const fn blend_uses_src1(b: &ColorBlendState) -> bool {
    b.enable
        && (factor_uses_src1(b.src_color)
            || factor_uses_src1(b.dst_color)
            || factor_uses_src1(b.src_alpha)
            || factor_uses_src1(b.dst_alpha))
}

#[inline(always)]
pub(super) unsafe fn load_src1_lane(
    src1_soa: *const f32,
    lane: usize,
    blend: &ColorBlendState,
) -> [f32; 4] {
    if !src1_soa.is_null() && blend_uses_src1(blend) {
        [
            *src1_soa.add(lane),
            *src1_soa.add(64 + lane),
            *src1_soa.add(128 + lane),
            *src1_soa.add(192 + lane),
        ]
    } else {
        [0.0; 4]
    }
}

#[inline(always)]
pub(super) fn eval_blend_factor_rgb(
    factor: sys::VkBlendFactor,
    src: [f32; 4],
    src1: [f32; 4],
    dst: [f32; 4],
    bc: [f32; 4],
) -> [f32; 3] {
    match factor {
        sys::VK_BLEND_FACTOR_ZERO => [0.0; 3],
        sys::VK_BLEND_FACTOR_ONE => [1.0; 3],
        sys::VK_BLEND_FACTOR_SRC_COLOR => [src[0], src[1], src[2]],
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR => [1.0 - src[0], 1.0 - src[1], 1.0 - src[2]],
        sys::VK_BLEND_FACTOR_DST_COLOR => [dst[0], dst[1], dst[2]],
        sys::VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR => [1.0 - dst[0], 1.0 - dst[1], 1.0 - dst[2]],
        sys::VK_BLEND_FACTOR_SRC_ALPHA => [src[3]; 3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA => [1.0 - src[3]; 3],
        sys::VK_BLEND_FACTOR_DST_ALPHA => [dst[3]; 3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA => [1.0 - dst[3]; 3],
        sys::VK_BLEND_FACTOR_CONSTANT_COLOR => [bc[0], bc[1], bc[2]],
        sys::VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR => [1.0 - bc[0], 1.0 - bc[1], 1.0 - bc[2]],
        sys::VK_BLEND_FACTOR_CONSTANT_ALPHA => [bc[3]; 3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA => [1.0 - bc[3]; 3],
        sys::VK_BLEND_FACTOR_SRC_ALPHA_SATURATE => [min_nan_safe(src[3], 1.0 - dst[3]); 3],
        sys::VK_BLEND_FACTOR_SRC1_COLOR => [src1[0], src1[1], src1[2]],
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR => [1.0 - src1[0], 1.0 - src1[1], 1.0 - src1[2]],
        sys::VK_BLEND_FACTOR_SRC1_ALPHA => [src1[3]; 3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA => [1.0 - src1[3]; 3],
        _ => [1.0; 3],
    }
}

#[inline(always)]
pub(super) fn eval_blend_factor_a(
    factor: sys::VkBlendFactor,
    src: [f32; 4],
    src1: [f32; 4],
    dst: [f32; 4],
    bc: [f32; 4],
) -> f32 {
    match factor {
        sys::VK_BLEND_FACTOR_ZERO => 0.0,
        sys::VK_BLEND_FACTOR_ONE | sys::VK_BLEND_FACTOR_SRC_ALPHA_SATURATE => 1.0,
        sys::VK_BLEND_FACTOR_SRC_COLOR | sys::VK_BLEND_FACTOR_SRC_ALPHA => src[3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR | sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA => {
            1.0 - src[3]
        }
        sys::VK_BLEND_FACTOR_DST_COLOR | sys::VK_BLEND_FACTOR_DST_ALPHA => dst[3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR | sys::VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA => {
            1.0 - dst[3]
        }
        sys::VK_BLEND_FACTOR_CONSTANT_COLOR | sys::VK_BLEND_FACTOR_CONSTANT_ALPHA => bc[3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR
        | sys::VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA => 1.0 - bc[3],
        sys::VK_BLEND_FACTOR_SRC1_COLOR | sys::VK_BLEND_FACTOR_SRC1_ALPHA => src1[3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR | sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA => {
            1.0 - src1[3]
        }
        _ => 1.0,
    }
}

/// IEEE-754 minNum / maxNum safe for signaling NaNs on both x86-64 and AArch64 NEON
/// (where `f32::min`/`f32::max` lower to `FMINNM`/`FMAXNM` and quiet `sNaN` instead of
/// returning the non-NaN operand).
#[inline(always)]
fn min_nan_safe(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        if b.is_nan() {
            f32::NAN
        } else {
            b
        }
    } else if b.is_nan() || a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn max_nan_safe(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        if b.is_nan() {
            f32::NAN
        } else {
            b
        }
    } else if b.is_nan() || a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(super) fn apply_blend_op(op: sys::VkBlendOp, s: f32, d: f32) -> f32 {
    match op {
        sys::VK_BLEND_OP_ADD => s + d,
        sys::VK_BLEND_OP_SUBTRACT => s - d,
        sys::VK_BLEND_OP_REVERSE_SUBTRACT => d - s,
        sys::VK_BLEND_OP_MIN => min_nan_safe(s, d),
        sys::VK_BLEND_OP_MAX => max_nan_safe(s, d),
        _ => s + d,
    }
}

#[inline(always)]
const fn rt_fmt_is_unorm<const FMT: u32>() -> bool {
    matches!(
        FMT,
        sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_A8_UNORM
            | sys::VK_FORMAT_R8_SRGB
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8_SRGB
            | sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_SRGB
            | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
            | sys::VK_FORMAT_B8G8R8A8_SRGB
            | sys::VK_FORMAT_R5G6B5_UNORM_PACK16
            | sys::VK_FORMAT_B5G6R5_UNORM_PACK16
            | sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16
            | sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16
            | sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16
            | sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16
            | sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16
            | sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16
            | sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16
            | sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16
            | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32
            | sys::VK_FORMAT_R16_UNORM
            | sys::VK_FORMAT_R16G16_UNORM
            | sys::VK_FORMAT_R16G16B16A16_UNORM
    )
}

#[inline(always)]
const fn rt_fmt_is_snorm<const FMT: u32>() -> bool {
    matches!(
        FMT,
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

/// Scalar `[0.0, 1.0]` clamp that maps both quiet and signaling NaNs to `0.0` on all
/// architectures (on AArch64, `f32::max(sNaN, 0.0).min(1.0)` lowers to `FMAXNM` -> `qNaN`
/// followed by `FMINNM` -> `1.0`). Matches SIMD `clamp_unit_f32` bit-for-bit.
#[inline(always)]
pub(super) fn clamp_unit_scalar(x: f32) -> f32 {
    if x > 0.0 {
        if x < 1.0 {
            x
        } else {
            1.0
        }
    } else {
        0.0
    }
}

#[inline(always)]
pub(super) fn clamp_blend_rgba<const FMT: u32>(c: [f32; 4]) -> [f32; 4] {
    if rt_fmt_is_unorm::<FMT>() {
        // Match SIMD `clamp_unit_f32`: map both qNaN and sNaN to `0.0` so
        // `src.rgb = NaN, src.a = 0.0` preserves `dst` identically on edge/scalar tiles.
        [
            clamp_unit_scalar(c[0]),
            clamp_unit_scalar(c[1]),
            clamp_unit_scalar(c[2]),
            clamp_unit_scalar(c[3]),
        ]
    } else if rt_fmt_is_snorm::<FMT>() {
        [
            if c[0].is_nan() {
                0.0
            } else {
                c[0].clamp(-1.0, 1.0)
            },
            if c[1].is_nan() {
                0.0
            } else {
                c[1].clamp(-1.0, 1.0)
            },
            if c[2].is_nan() {
                0.0
            } else {
                c[2].clamp(-1.0, 1.0)
            },
            if c[3].is_nan() {
                0.0
            } else {
                c[3].clamp(-1.0, 1.0)
            },
        ]
    } else {
        c
    }
}

#[inline(always)]
pub(super) fn blend_rgba_full<const FMT: u32>(
    src: [f32; 4],
    src1: [f32; 4],
    dst: [f32; 4],
    b: &ColorBlendState,
    bc: [f32; 4],
) -> [f32; 4] {
    // Vulkan §27.1: clamp src, src1, dst, and blendConstants for fixed-point targets;
    // derived blend factors (e.g. 1.0 - src on SNORM where src < 0) are NOT clamped.
    let src = clamp_blend_rgba::<FMT>(src);
    let src1 = clamp_blend_rgba::<FMT>(src1);
    let dst = clamp_blend_rgba::<FMT>(dst);
    let bc = clamp_blend_rgba::<FMT>(bc);
    let color_is_minmax = b.color_op == sys::VK_BLEND_OP_MIN || b.color_op == sys::VK_BLEND_OP_MAX;
    let alpha_is_minmax = b.alpha_op == sys::VK_BLEND_OP_MIN || b.alpha_op == sys::VK_BLEND_OP_MAX;
    let (r, g, bl) = if color_is_minmax {
        (
            apply_blend_op(b.color_op, src[0], dst[0]),
            apply_blend_op(b.color_op, src[1], dst[1]),
            apply_blend_op(b.color_op, src[2], dst[2]),
        )
    } else {
        let sf = eval_blend_factor_rgb(b.src_color, src, src1, dst, bc);
        let df = eval_blend_factor_rgb(b.dst_color, src, src1, dst, bc);
        (
            apply_blend_op(b.color_op, src[0] * sf[0], dst[0] * df[0]),
            apply_blend_op(b.color_op, src[1] * sf[1], dst[1] * df[1]),
            apply_blend_op(b.color_op, src[2] * sf[2], dst[2] * df[2]),
        )
    };
    let a = if alpha_is_minmax {
        apply_blend_op(b.alpha_op, src[3], dst[3])
    } else {
        let sa = eval_blend_factor_a(b.src_alpha, src, src1, dst, bc);
        let da = eval_blend_factor_a(b.dst_alpha, src, src1, dst, bc);
        apply_blend_op(b.alpha_op, src[3] * sa, dst[3] * da)
    };
    [r, g, bl, a]
}

/// Fast single-pixel write using the LUT-backed format encoders (used by image clear/blit).
#[inline]
pub fn write_color_pixel_fast(ptr: *mut u8, format: sys::VkFormat, rgba: [f32; 4]) {
    unsafe {
        match format {
            sys::VK_FORMAT_R8_UNORM => write_rt_const::<{ sys::VK_FORMAT_R8_UNORM }>(ptr, rgba),
            sys::VK_FORMAT_R8_SRGB => write_rt_const::<{ sys::VK_FORMAT_R8_SRGB }>(ptr, rgba),
            sys::VK_FORMAT_R8G8_UNORM => write_rt_const::<{ sys::VK_FORMAT_R8G8_UNORM }>(ptr, rgba),
            sys::VK_FORMAT_R8G8_SRGB => write_rt_const::<{ sys::VK_FORMAT_R8G8_SRGB }>(ptr, rgba),
            sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_B8G8R8A8_UNORM => {
                write_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_SRGB }>(ptr, rgba)
            }
            sys::VK_FORMAT_B8G8R8A8_SRGB => {
                write_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_SRGB }>(ptr, rgba)
            }
            sys::VK_FORMAT_R8_SNORM => write_rt_const::<{ sys::VK_FORMAT_R8_SNORM }>(ptr, rgba),
            sys::VK_FORMAT_R8G8_SNORM => write_rt_const::<{ sys::VK_FORMAT_R8G8_SNORM }>(ptr, rgba),
            sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_SNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_B8G8R8A8_SNORM => {
                write_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_SNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A8_UNORM => write_rt_const::<{ sys::VK_FORMAT_A8_UNORM }>(ptr, rgba),
            sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }>(ptr, rgba)
            }
            sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }>(ptr, rgba)
            }
            sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }>(ptr, rgba)
            }
            sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16_UNORM => write_rt_const::<{ sys::VK_FORMAT_R16_UNORM }>(ptr, rgba),
            sys::VK_FORMAT_R16G16_UNORM => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16_UNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16G16B16A16_UNORM => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_UNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16_SNORM => write_rt_const::<{ sys::VK_FORMAT_R16_SNORM }>(ptr, rgba),
            sys::VK_FORMAT_R16G16_SNORM => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16_SNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16G16B16A16_SNORM => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_SNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16_SFLOAT => write_rt_const::<{ sys::VK_FORMAT_R16_SFLOAT }>(ptr, rgba),
            sys::VK_FORMAT_R16G16_SFLOAT => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16_SFLOAT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_SFLOAT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R32_SFLOAT => write_rt_const::<{ sys::VK_FORMAT_R32_SFLOAT }>(ptr, rgba),
            sys::VK_FORMAT_R32G32_SFLOAT => {
                write_rt_const::<{ sys::VK_FORMAT_R32G32_SFLOAT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                write_rt_const::<{ sys::VK_FORMAT_R32G32B32A32_SFLOAT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R8_UINT => write_rt_const::<{ sys::VK_FORMAT_R8_UINT }>(ptr, rgba),
            sys::VK_FORMAT_R8_SINT => write_rt_const::<{ sys::VK_FORMAT_R8_SINT }>(ptr, rgba),
            sys::VK_FORMAT_R8G8_UINT => write_rt_const::<{ sys::VK_FORMAT_R8G8_UINT }>(ptr, rgba),
            sys::VK_FORMAT_R8G8_SINT => write_rt_const::<{ sys::VK_FORMAT_R8G8_SINT }>(ptr, rgba),
            sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
                write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_SINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16_UINT => write_rt_const::<{ sys::VK_FORMAT_R16_UINT }>(ptr, rgba),
            sys::VK_FORMAT_R16_SINT => write_rt_const::<{ sys::VK_FORMAT_R16_SINT }>(ptr, rgba),
            sys::VK_FORMAT_R16G16_UINT => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16_UINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16G16_SINT => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16_SINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16G16B16A16_UINT => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_UINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16G16B16A16_SINT => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_SINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R32_UINT => write_rt_const::<{ sys::VK_FORMAT_R32_UINT }>(ptr, rgba),
            sys::VK_FORMAT_R32_SINT => write_rt_const::<{ sys::VK_FORMAT_R32_SINT }>(ptr, rgba),
            sys::VK_FORMAT_R32G32_UINT => {
                write_rt_const::<{ sys::VK_FORMAT_R32G32_UINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R32G32_SINT => {
                write_rt_const::<{ sys::VK_FORMAT_R32G32_SINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R32G32B32A32_UINT => {
                write_rt_const::<{ sys::VK_FORMAT_R32G32B32A32_UINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R32G32B32A32_SINT => {
                write_rt_const::<{ sys::VK_FORMAT_R32G32B32A32_SINT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R10X6_UNORM_PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_R10X6_UNORM_PACK16 }>(ptr, rgba)
            }
            sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => {
                write_rt_const::<{ sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16 }>(ptr, rgba)
            }
            _ => {}
        }
    }
}

/// Fast single-pixel read using the LUT-backed format decoders (used by image blit).
#[inline]
pub fn read_color_pixel_fast(ptr: *const u8, format: sys::VkFormat) -> [f32; 4] {
    unsafe {
        match format {
            sys::VK_FORMAT_R8_UNORM => read_rt_const::<{ sys::VK_FORMAT_R8_UNORM }>(ptr),
            sys::VK_FORMAT_R8_SRGB => read_rt_const::<{ sys::VK_FORMAT_R8_SRGB }>(ptr),
            sys::VK_FORMAT_R8G8_UNORM => read_rt_const::<{ sys::VK_FORMAT_R8G8_UNORM }>(ptr),
            sys::VK_FORMAT_R8G8_SRGB => read_rt_const::<{ sys::VK_FORMAT_R8G8_SRGB }>(ptr),
            sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(ptr)
            }
            sys::VK_FORMAT_B8G8R8A8_UNORM => {
                read_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(ptr)
            }
            sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_SRGB }>(ptr)
            }
            sys::VK_FORMAT_B8G8R8A8_SRGB => read_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_SRGB }>(ptr),
            sys::VK_FORMAT_R8_SNORM => read_rt_const::<{ sys::VK_FORMAT_R8_SNORM }>(ptr),
            sys::VK_FORMAT_R8G8_SNORM => read_rt_const::<{ sys::VK_FORMAT_R8G8_SNORM }>(ptr),
            sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_SNORM }>(ptr)
            }
            sys::VK_FORMAT_B8G8R8A8_SNORM => {
                read_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_SNORM }>(ptr)
            }
            sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_A8_UNORM => read_rt_const::<{ sys::VK_FORMAT_A8_UNORM }>(ptr),
            sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
                read_rt_const::<{ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }>(ptr)
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(ptr)
            }
            sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }>(ptr)
            }
            sys::VK_FORMAT_R16_SNORM => read_rt_const::<{ sys::VK_FORMAT_R16_SNORM }>(ptr),
            sys::VK_FORMAT_R16G16_SNORM => read_rt_const::<{ sys::VK_FORMAT_R16G16_SNORM }>(ptr),
            sys::VK_FORMAT_R16G16B16A16_SNORM => {
                read_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_SNORM }>(ptr)
            }
            sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }>(ptr)
            }
            sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }>(ptr)
            }
            sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }>(ptr)
            }
            sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 }>(ptr)
            }
            sys::VK_FORMAT_R16_UNORM => read_rt_const::<{ sys::VK_FORMAT_R16_UNORM }>(ptr),
            sys::VK_FORMAT_R16G16_UNORM => read_rt_const::<{ sys::VK_FORMAT_R16G16_UNORM }>(ptr),
            sys::VK_FORMAT_R16G16B16A16_UNORM => {
                read_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_UNORM }>(ptr)
            }
            sys::VK_FORMAT_R16_SFLOAT => read_rt_const::<{ sys::VK_FORMAT_R16_SFLOAT }>(ptr),
            sys::VK_FORMAT_R16G16_SFLOAT => read_rt_const::<{ sys::VK_FORMAT_R16G16_SFLOAT }>(ptr),
            sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
                read_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_SFLOAT }>(ptr)
            }
            sys::VK_FORMAT_R32_SFLOAT => read_rt_const::<{ sys::VK_FORMAT_R32_SFLOAT }>(ptr),
            sys::VK_FORMAT_R32G32_SFLOAT => read_rt_const::<{ sys::VK_FORMAT_R32G32_SFLOAT }>(ptr),
            sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                read_rt_const::<{ sys::VK_FORMAT_R32G32B32A32_SFLOAT }>(ptr)
            }
            sys::VK_FORMAT_R8_UINT => read_rt_const::<{ sys::VK_FORMAT_R8_UINT }>(ptr),
            sys::VK_FORMAT_R8_SINT => read_rt_const::<{ sys::VK_FORMAT_R8_SINT }>(ptr),
            sys::VK_FORMAT_R8G8_UINT => read_rt_const::<{ sys::VK_FORMAT_R8G8_UINT }>(ptr),
            sys::VK_FORMAT_R8G8_SINT => read_rt_const::<{ sys::VK_FORMAT_R8G8_SINT }>(ptr),
            sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UINT }>(ptr)
            }
            sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
                read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_SINT }>(ptr)
            }
            sys::VK_FORMAT_R16_UINT => read_rt_const::<{ sys::VK_FORMAT_R16_UINT }>(ptr),
            sys::VK_FORMAT_R16_SINT => read_rt_const::<{ sys::VK_FORMAT_R16_SINT }>(ptr),
            sys::VK_FORMAT_R16G16_UINT => read_rt_const::<{ sys::VK_FORMAT_R16G16_UINT }>(ptr),
            sys::VK_FORMAT_R16G16_SINT => read_rt_const::<{ sys::VK_FORMAT_R16G16_SINT }>(ptr),
            sys::VK_FORMAT_R16G16B16A16_UINT => {
                read_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_UINT }>(ptr)
            }
            sys::VK_FORMAT_R16G16B16A16_SINT => {
                read_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_SINT }>(ptr)
            }
            sys::VK_FORMAT_R32_UINT => read_rt_const::<{ sys::VK_FORMAT_R32_UINT }>(ptr),
            sys::VK_FORMAT_R32_SINT => read_rt_const::<{ sys::VK_FORMAT_R32_SINT }>(ptr),
            sys::VK_FORMAT_R32G32_UINT => read_rt_const::<{ sys::VK_FORMAT_R32G32_UINT }>(ptr),
            sys::VK_FORMAT_R32G32_SINT => read_rt_const::<{ sys::VK_FORMAT_R32G32_SINT }>(ptr),
            sys::VK_FORMAT_R32G32B32A32_UINT => {
                read_rt_const::<{ sys::VK_FORMAT_R32G32B32A32_UINT }>(ptr)
            }
            sys::VK_FORMAT_R32G32B32A32_SINT => {
                read_rt_const::<{ sys::VK_FORMAT_R32G32B32A32_SINT }>(ptr)
            }
            sys::VK_FORMAT_R10X6_UNORM_PACK16 => {
                let r = ((u16::from_le_bytes([*ptr, *ptr.add(1)]) >> 6) as f32) * (1.0 / 1023.0);
                [r, 0.0, 0.0, 1.0]
            }
            sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16 => {
                let r = ((u16::from_le_bytes([*ptr, *ptr.add(1)]) >> 6) as f32) * (1.0 / 1023.0);
                let g =
                    ((u16::from_le_bytes([*ptr.add(2), *ptr.add(3)]) >> 6) as f32) * (1.0 / 1023.0);
                [r, g, 0.0, 1.0]
            }
            _ => [0.0, 0.0, 0.0, 1.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::encode_ufloat_n;

    #[test]
    fn shared_exponent_rounds_each_channel_at_the_half_step() {
        for exponent in 0..=31 {
            let step = 2.0_f32.powi(exponent - 24);
            let half = step * 0.5;
            let below = f32::from_bits(half.to_bits() - 1);
            let above = f32::from_bits(half.to_bits() + 1);
            for value in [below, half, above] {
                let expected = (f64::from(value) / f64::from(step) + 0.5).floor() as u32;
                let mut rgb = [256.0 * step, value, value];
                let mut mantissas = [256, expected, expected];
                for _ in 0..3 {
                    let packed = super::encode_e5b9g9r9(rgb[0], rgb[1], rgb[2]);
                    assert_eq!(packed >> 27, exponent as u32);
                    assert_eq!(
                        [packed & 511, (packed >> 9) & 511, (packed >> 18) & 511],
                        mantissas
                    );
                    rgb.rotate_left(1);
                    mantissas.rotate_left(1);
                }
            }
        }
    }

    #[test]
    fn encode_ufloat_n_saturates_finite_overflow() {
        // 11-bit (6 mantissa bits): max finite is 65024.0 (0x7BF), +Inf is 0x7C0.
        // 10-bit (5 mantissa bits): max finite is 64512.0 (0x3DF), +Inf is 0x3E0.
        // Finite values above max finite must saturate instead of overflowing to +Inf.
        assert_eq!(encode_ufloat_n(65024.0, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(65519.0, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(65520.0, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(100000.0, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(1e30, 6), 0x7BF);
        assert_eq!(encode_ufloat_n(f32::INFINITY, 6), 0x7C0);
        assert_eq!(encode_ufloat_n(f32::NAN, 6), 0x7E0);
        assert_eq!(encode_ufloat_n(f32::from_bits(0xFFC0_0000), 6), 0x7E0);
        assert_eq!(encode_ufloat_n(-1.0, 6), 0);
        assert_eq!(encode_ufloat_n(f32::NEG_INFINITY, 6), 0);
        assert_eq!(encode_ufloat_n(-0.0, 6), 0);
        assert_eq!(encode_ufloat_n(0.0, 6), 0);
        assert_eq!(encode_ufloat_n(1.0, 6), 0x3C0);

        assert_eq!(encode_ufloat_n(64512.0, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(65519.0, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(65520.0, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(100000.0, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(1e30, 5), 0x3DF);
        assert_eq!(encode_ufloat_n(f32::INFINITY, 5), 0x3E0);
        assert_eq!(encode_ufloat_n(f32::NAN, 5), 0x3F0);
        assert_eq!(encode_ufloat_n(f32::from_bits(0xFFC0_0000), 5), 0x3F0);
        assert_eq!(encode_ufloat_n(-1.0, 5), 0);
        assert_eq!(encode_ufloat_n(f32::NEG_INFINITY, 5), 0);
        assert_eq!(encode_ufloat_n(1.0, 5), 0x1E0);
    }

    #[test]
    fn r10x6_roundtrip_half_step_rounding_and_snan_blend_ops() {
        use super::*;
        // P1-7: R10X6 & R10X6G10X6 clear/write round-trip.
        let mut buf = [0u8; 4];
        write_color_pixel_fast(
            buf.as_mut_ptr(),
            sys::VK_FORMAT_R10X6_UNORM_PACK16,
            [0.5, 0.25, 0.75, 1.0],
        );
        let r1 = read_color_pixel_fast(buf.as_ptr(), sys::VK_FORMAT_R10X6_UNORM_PACK16);
        assert!(
            (r1[0] - (512.0 / 1023.0)).abs() < 1e-4,
            "R10X6 got {:?}",
            r1
        );
        write_color_pixel_fast(
            buf.as_mut_ptr(),
            sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16,
            [0.25, 0.75, 0.0, 1.0],
        );
        let r2 = read_color_pixel_fast(buf.as_ptr(), sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16);
        assert!(
            (r2[0] - (256.0 / 1023.0)).abs() < 1e-4 && (r2[1] - (767.0 / 1023.0)).abs() < 1e-4,
            "R10X6G10X6 got {:?}",
            r2
        );

        // P1-8: Half-step predecessor values must not double-round up to 1.
        assert_eq!(f32_to_u8_unorm(f32::from_bits(0x3B00_8080)), 0);
        let mut a2b10 = [0u8; 4];
        write_color_pixel_fast(
            a2b10.as_mut_ptr(),
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
            [0.0, 0.0, 0.0, f32::from_bits(0x3E2A_AAAA)],
        );
        assert_eq!(u32::from_le_bytes(a2b10) >> 30, 0);

        // P1-10: sNaN-safe MIN/MAX and SRC_ALPHA_SATURATE on float RTs.
        let snan = f32::from_bits(0x7F80_0001);
        assert_eq!(apply_blend_op(sys::VK_BLEND_OP_MIN, snan, 0.5), 0.5);
        assert_eq!(apply_blend_op(sys::VK_BLEND_OP_MIN, 0.5, snan), 0.5);
        assert_eq!(apply_blend_op(sys::VK_BLEND_OP_MAX, snan, 0.5), 0.5);
        assert_eq!(apply_blend_op(sys::VK_BLEND_OP_MAX, 0.5, snan), 0.5);
        assert!(apply_blend_op(sys::VK_BLEND_OP_MIN, snan, snan).is_nan());
        let sat = eval_blend_factor_rgb(
            sys::VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
            [0.0, 0.0, 0.0, snan],
            [0.0; 4],
            [0.0, 0.0, 0.0, 0.25],
            [0.0; 4],
        );
        assert_eq!(sat, [0.75; 3]);
    }
}
