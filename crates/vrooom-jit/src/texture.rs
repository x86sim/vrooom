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

//! Zero-allocation software texture sampling (1D / 1DArray / 2D / 2DArray / 3D /
//! Cube / CubeArray / BufferView; NEAREST / BILINEAR / TRILINEAR with quad implicit
//! LOD, explicit LOD/Grad/MinLod, wrap/mirror/clamp/border addressing, shadow Dref
//! compare, Gather, QueryLod, VkComponentMapping swizzle, and full UNORM/SNORM/sRGB/
//! f16/f32/packed/int format decode), storage image load/store, and SSBO atomics.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::runtime::{
    DescriptorImageBinding, DescriptorSamplerBinding, DescriptorTable, TexWaveRequest, TexelReadFn,
    TexelWriteFn, IMG_CHROMA_UNCACHED_RO, IMG_LAYOUT_ASTC_LDR, IMG_LAYOUT_ETC2_EAC,
    IMG_LAYOUT_LINEAR, IMG_LAYOUT_YCBCR_MULTIPLANE, IMG_LAYOUT_YCBCR_PACKED422,
    MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS, MAX_MIP_LEVELS, VIEW_TYPE_BUFFER,
};
use crate::shared_cache::{tex_tile_shifts_for_bpp, SharedCachePool, TexTilePin};

// VkFormat numeric constants matching vulkan_core.h
const VK_FORMAT_R4G4B4A4_UNORM_PACK16: u32 = 2;
const VK_FORMAT_B4G4R4A4_UNORM_PACK16: u32 = 3;
const VK_FORMAT_R5G6B5_UNORM_PACK16: u32 = 4;
const VK_FORMAT_B5G6R5_UNORM_PACK16: u32 = 5;
const VK_FORMAT_R5G5B5A1_UNORM_PACK16: u32 = 6;
const VK_FORMAT_B5G5R5A1_UNORM_PACK16: u32 = 7;
const VK_FORMAT_A1R5G5B5_UNORM_PACK16: u32 = 8;
const VK_FORMAT_A1B5G5R5_UNORM_PACK16: u32 = 1000470000;
const VK_FORMAT_A8_UNORM: u32 = 1000470001;
const VK_FORMAT_R8_UNORM: u32 = 9;
const VK_FORMAT_R8_SNORM: u32 = 10;
const VK_FORMAT_R8_UINT: u32 = 13;
const VK_FORMAT_R8_SINT: u32 = 14;
const VK_FORMAT_R8_SRGB: u32 = 15;
const VK_FORMAT_R8G8_UNORM: u32 = 16;
const VK_FORMAT_R8G8_SNORM: u32 = 17;
const VK_FORMAT_R8G8_UINT: u32 = 20;
const VK_FORMAT_R8G8_SINT: u32 = 21;
const VK_FORMAT_R8G8_SRGB: u32 = 22;
const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
const VK_FORMAT_R8G8B8A8_SNORM: u32 = 38;
const VK_FORMAT_R8G8B8A8_UINT: u32 = 41;
const VK_FORMAT_R8G8B8A8_SINT: u32 = 42;
const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;
const VK_FORMAT_B8G8R8A8_UNORM: u32 = 44;
const VK_FORMAT_B8G8R8A8_SNORM: u32 = 45;
const VK_FORMAT_B8G8R8A8_SRGB: u32 = 50;
const VK_FORMAT_A8B8G8R8_UNORM_PACK32: u32 = 51;
const VK_FORMAT_A8B8G8R8_SNORM_PACK32: u32 = 52;
const VK_FORMAT_A8B8G8R8_UINT_PACK32: u32 = 55;
const VK_FORMAT_A8B8G8R8_SINT_PACK32: u32 = 56;
const VK_FORMAT_A8B8G8R8_SRGB_PACK32: u32 = 57;
const VK_FORMAT_A2R10G10B10_UNORM_PACK32: u32 = 58;
const VK_FORMAT_A2R10G10B10_UINT_PACK32: u32 = 62;
const VK_FORMAT_A2B10G10R10_UNORM_PACK32: u32 = 64;
const VK_FORMAT_A2B10G10R10_UINT_PACK32: u32 = 68;
const VK_FORMAT_R16_UNORM: u32 = 70;
const VK_FORMAT_R16_SNORM: u32 = 71;
const VK_FORMAT_R16_UINT: u32 = 74;
const VK_FORMAT_R16_SINT: u32 = 75;
const VK_FORMAT_R16_SFLOAT: u32 = 76;
const VK_FORMAT_R16G16_UNORM: u32 = 77;
const VK_FORMAT_R16G16_SNORM: u32 = 78;
const VK_FORMAT_R16G16_UINT: u32 = 81;
const VK_FORMAT_R16G16_SINT: u32 = 82;
const VK_FORMAT_R16G16_SFLOAT: u32 = 83;
const VK_FORMAT_R16G16B16A16_UNORM: u32 = 91;
const VK_FORMAT_R16G16B16A16_SNORM: u32 = 92;
const VK_FORMAT_R16G16B16A16_UINT: u32 = 95;
const VK_FORMAT_R16G16B16A16_SINT: u32 = 96;
const VK_FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
const VK_FORMAT_R32_UINT: u32 = 98;
const VK_FORMAT_R32_SINT: u32 = 99;
const VK_FORMAT_R32_SFLOAT: u32 = 100;
const VK_FORMAT_R32G32_UINT: u32 = 101;
const VK_FORMAT_R32G32_SINT: u32 = 102;
const VK_FORMAT_R32G32_SFLOAT: u32 = 103;
const VK_FORMAT_R32G32B32A32_UINT: u32 = 107;
const VK_FORMAT_R32G32B32A32_SINT: u32 = 108;
const VK_FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
const VK_FORMAT_B10G11R11_UFLOAT_PACK32: u32 = 122;
const VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: u32 = 123;
const VK_FORMAT_D16_UNORM: u32 = 124;
const VK_FORMAT_X8_D24_UNORM_PACK32: u32 = 125;
const VK_FORMAT_D32_SFLOAT: u32 = 126;
const VK_FORMAT_S8_UINT: u32 = 127;
const VK_FORMAT_D16_UNORM_S8_UINT: u32 = 128;
const VK_FORMAT_D24_UNORM_S8_UINT: u32 = 129;
const VK_FORMAT_D32_SFLOAT_S8_UINT: u32 = 130;
const VK_FORMAT_A4R4G4B4_UNORM_PACK16: u32 = 1_000_340_000;
const VK_FORMAT_A4B4G4R4_UNORM_PACK16: u32 = 1_000_340_001;

const VK_IMAGE_ASPECT_DEPTH_BIT: u32 = 0x0000_0002;
const VK_IMAGE_ASPECT_STENCIL_BIT: u32 = 0x0000_0004;

// VkImageViewType constants
const VK_IMAGE_VIEW_TYPE_1D: u32 = 0;
const VK_IMAGE_VIEW_TYPE_3D: u32 = 2;
const VK_IMAGE_VIEW_TYPE_CUBE: u32 = 3;
const VK_IMAGE_VIEW_TYPE_1D_ARRAY: u32 = 4;
const VK_IMAGE_VIEW_TYPE_2D_ARRAY: u32 = 5;
const VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: u32 = 6;

// VkFilter / VkSamplerMipmapMode
const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_LINEAR: u32 = 1;

// VkSamplerAddressMode
const VK_SAMPLER_ADDRESS_MODE_REPEAT: u32 = 0;
const VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: u32 = 1;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: u32 = 2;
const VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER: u32 = 3;
const VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: u32 = 4;

// Sample flags bitfield shared with compiler.rs
pub const SAMPLE_FLAG_EXPLICIT_LOD: u32 = 1 << 0;
pub const SAMPLE_FLAG_DREF: u32 = 1 << 1;
pub const SAMPLE_FLAG_BIAS: u32 = 1 << 2;
pub const SAMPLE_FLAG_CONST_OFFSET: u32 = 1 << 3;
pub const SAMPLE_FLAG_ARRAYED: u32 = 1 << 4;
pub const SAMPLE_FLAG_DIM_1D: u32 = 1 << 5;
pub const SAMPLE_FLAG_DIM_3D: u32 = 1 << 6;
pub const SAMPLE_FLAG_DIM_CUBE: u32 = 1 << 7;
pub const SAMPLE_FLAG_HAS_GRAD: u32 = 1 << 8;
pub const SAMPLE_FLAG_HAS_MIN_LOD: u32 = 1 << 9;
pub const SAMPLE_FLAG_DIM_BUFFER: u32 = 1 << 10;
/// When set on `TexWaveRequest.flags`, `req.lod_offset` holds a uniform scalar LOD / bias value
/// instead of reading 64 per-lane floats from `req.data[3]`.
pub const SAMPLE_FLAG_UNIFORM_LOD_OFFSET: u32 = 1 << 11;
/// When set on `vrooom_image_fetch_quad`, an explicit MSAA sample index is supplied (`OpImageFetch`/`OpImageRead` Sample operand).
pub const SAMPLE_FLAG_HAS_SAMPLE: u32 = 1 << 12;
/// Gather-extended flags (`vrooom_image_gather_quad` only):
/// - `DYN_COMP` (bit 11): `extra4` holds per-lane component index (`I32X4`).
/// - `DYN_OFFSET` (bit 14): `out_rgba4 + 32` = `ox: I32X4`, `out_rgba4 + 48` = `oy: I32X4`.
/// - `CONST_OFFSETS` (bit 15): `out_rgba4 + 32..64` = 4 `(ox, oy)` pairs (`[i32; 8]`).
pub const SAMPLE_FLAG_DYN_COMP: u32 = 1 << 11;
pub const SAMPLE_FLAG_DYN_OFFSET: u32 = 1 << 14;
pub const SAMPLE_FLAG_CONST_OFFSETS: u32 = 1 << 15;

// ============================================================================
// IEEE-754 Half-Float (f16) & Packed Format Conversions
// ============================================================================

/// Every f16's value, by its bits.
pub(crate) fn f16_table() -> &'static [f32; 65536] {
    static TABLE: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let values: Box<[f32]> = (0..=u16::MAX).map(f16_to_f32_bits).collect();
        values.try_into().unwrap()
    })
}

#[inline]
pub fn f16_to_f32_bits(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mant = (h as u32) & 0x03FF;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half-float -> normalized f32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Inf
    }
    if unbiased < -25 {
        return sign; // Underflow to signed zero
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32 + 13;
        let full_mant = mant | 0x0080_0000;
        let h_mant = (full_mant >> shift) as u16;
        let half = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        let round = u16::from(rem > half || (rem == half && (h_mant & 1) != 0));
        return sign | (h_mant + round);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0));
    sign | (h_exp + h_mant + round)
}

#[inline]
pub fn f32_to_f16_rtz_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7BFF; // RTZ clamps finite overflow to max finite f16
    }
    if unbiased < -24 {
        return sign; // Underflow to signed zero
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32 + 13;
        let h_mant = ((mant | 0x0080_0000) >> shift) as u16;
        return sign | h_mant;
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    sign | h_exp | h_mant
}

/// JIT-callable f16 -> f32 helper.
pub extern "C" fn vrooom_f16_to_f32(h: u32) -> f32 {
    f16_to_f32_bits(h as u16)
}

/// JIT-callable f32 -> f16 (RTE) helper.
pub extern "C" fn vrooom_f32_to_f16(v: f32) -> u32 {
    f32_to_f16_bits(v) as u32
}

/// JIT-callable f32 -> f16 (RTZ) helper.
pub extern "C" fn vrooom_f32_to_f16_rtz(v: f32) -> u32 {
    f32_to_f16_rtz_bits(v) as u32
}

#[inline]
fn decode_ufloat_11(v: u32) -> f32 {
    let exp = (v >> 6) & 0x1F;
    let mant = v & 0x3F;
    if exp == 0 {
        (mant as f32) * (1.0 / ((1u32 << 20) as f32))
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 17))
    }
}

#[inline]
fn decode_ufloat_10(v: u32) -> f32 {
    let exp = (v >> 5) & 0x1F;
    let mant = v & 0x1F;
    if exp == 0 {
        (mant as f32) * (1.0 / ((1u32 << 19) as f32))
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 18))
    }
}

#[inline]
fn encode_ufloat_n(v: f32, mant_bits: u32) -> u32 {
    if v.is_nan() {
        return (0x1F << mant_bits) | (1 << (mant_bits - 1));
    }
    if v <= 0.0 {
        return 0;
    }
    let h = f32_to_f16_bits(v) as u32;
    if (h & 0x8000) != 0 {
        return 0;
    }
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;
    (exp << mant_bits) | (mant >> (10 - mant_bits))
}

#[inline]
fn encode_e5b9g9r9(r: f32, g: f32, b: f32) -> u32 {
    const MAX_VAL: f32 = 65408.0; // ((2^9 - 1) / 2^9) * 2^(31 - 15)
    let rc = if r.is_nan() || r <= 0.0 { 0.0 } else { r.min(MAX_VAL) };
    let gc = if g.is_nan() || g <= 0.0 { 0.0 } else { g.min(MAX_VAL) };
    let bc = if b.is_nan() || b <= 0.0 { 0.0 } else { b.min(MAX_VAL) };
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
    let rm = ((rc / denom + 0.5).floor() as u32).min(511);
    let gm = ((gc / denom + 0.5).floor() as u32).min(511);
    let bm = ((bc / denom + 0.5).floor() as u32).min(511);
    ((exp_s as u32) << 27) | (bm << 18) | (gm << 9) | rm
}

// ============================================================================
// Exact L1-Resident sRGB Conversion LUTs (0 powf on hot sampling/ROP path)
// ============================================================================

/// Exact compile-time 256-entry sRGB u8 -> linear f32 LUT (1 KiB L1-resident, zero atomics).
pub const SRGB_TO_LINEAR_TABLE: [f32; 256] = [
    0.000000000e+00f32, 3.035269835e-04f32, 6.070539671e-04f32, 9.105809506e-04f32, 1.214107934e-03f32, 1.517634918e-03f32, 1.821161901e-03f32, 2.124688885e-03f32,
    2.428215868e-03f32, 2.731742852e-03f32, 3.035269835e-03f32, 3.346535764e-03f32, 3.676507324e-03f32, 4.024717018e-03f32, 4.391442037e-03f32, 4.776953481e-03f32,
    5.181516702e-03f32, 5.605391624e-03f32, 6.048833023e-03f32, 6.512090793e-03f32, 6.995410187e-03f32, 7.499032043e-03f32, 8.023192985e-03f32, 8.568125618e-03f32,
    9.134058702e-03f32, 9.721217320e-03f32, 1.032982303e-02f32, 1.096009401e-02f32, 1.161224518e-02f32, 1.228648836e-02f32, 1.298303234e-02f32, 1.370208305e-02f32,
    1.444384360e-02f32, 1.520851442e-02f32, 1.599629337e-02f32, 1.680737575e-02f32, 1.764195449e-02f32, 1.850022013e-02f32, 1.938236096e-02f32, 2.028856306e-02f32,
    2.121901038e-02f32, 2.217388479e-02f32, 2.315336618e-02f32, 2.415763245e-02f32, 2.518685963e-02f32, 2.624122189e-02f32, 2.732089164e-02f32, 2.842603950e-02f32,
    2.955683444e-02f32, 3.071344373e-02f32, 3.189603307e-02f32, 3.310476657e-02f32, 3.433980681e-02f32, 3.560131488e-02f32, 3.688945040e-02f32, 3.820437160e-02f32,
    3.954623528e-02f32, 4.091519691e-02f32, 4.231141062e-02f32, 4.373502926e-02f32, 4.518620439e-02f32, 4.666508634e-02f32, 4.817182423e-02f32, 4.970656598e-02f32,
    5.126945837e-02f32, 5.286064702e-02f32, 5.448027644e-02f32, 5.612849005e-02f32, 5.780543019e-02f32, 5.951123816e-02f32, 6.124605423e-02f32, 6.301001765e-02f32,
    6.480326669e-02f32, 6.662593864e-02f32, 6.847816984e-02f32, 7.036009570e-02f32, 7.227185068e-02f32, 7.421356838e-02f32, 7.618538148e-02f32, 7.818742181e-02f32,
    8.021982031e-02f32, 8.228270713e-02f32, 8.437621154e-02f32, 8.650046204e-02f32, 8.865558629e-02f32, 9.084171118e-02f32, 9.305896285e-02f32, 9.530746663e-02f32,
    9.758734714e-02f32, 9.989872825e-02f32, 1.022417331e-01f32, 1.046164841e-01f32, 1.070231030e-01f32, 1.094617108e-01f32, 1.119324278e-01f32, 1.144353738e-01f32,
    1.169706678e-01f32, 1.195384280e-01f32, 1.221387722e-01f32, 1.247718176e-01f32, 1.274376804e-01f32, 1.301364767e-01f32, 1.328683216e-01f32, 1.356333297e-01f32,
    1.384316150e-01f32, 1.412632911e-01f32, 1.441284709e-01f32, 1.470272665e-01f32, 1.499597898e-01f32, 1.529261520e-01f32, 1.559264637e-01f32, 1.589608351e-01f32,
    1.620293756e-01f32, 1.651321945e-01f32, 1.682694002e-01f32, 1.714411007e-01f32, 1.746474037e-01f32, 1.778884160e-01f32, 1.811642442e-01f32, 1.844749945e-01f32,
    1.878207723e-01f32, 1.912016827e-01f32, 1.946178304e-01f32, 1.980693196e-01f32, 2.015562538e-01f32, 2.050787364e-01f32, 2.086368701e-01f32, 2.122307574e-01f32,
    2.158605001e-01f32, 2.195261997e-01f32, 2.232279573e-01f32, 2.269658735e-01f32, 2.307400485e-01f32, 2.345505822e-01f32, 2.383975738e-01f32, 2.422811225e-01f32,
    2.462013267e-01f32, 2.501582847e-01f32, 2.541520943e-01f32, 2.581828529e-01f32, 2.622506575e-01f32, 2.663556048e-01f32, 2.704977910e-01f32, 2.746773121e-01f32,
    2.788942635e-01f32, 2.831487404e-01f32, 2.874408377e-01f32, 2.917706498e-01f32, 2.961382708e-01f32, 3.005437944e-01f32, 3.049873141e-01f32, 3.094689228e-01f32,
    3.139887134e-01f32, 3.185467781e-01f32, 3.231432091e-01f32, 3.277780981e-01f32, 3.324515363e-01f32, 3.371636150e-01f32, 3.419144249e-01f32, 3.467040564e-01f32,
    3.515325995e-01f32, 3.564001441e-01f32, 3.613067798e-01f32, 3.662525956e-01f32, 3.712376805e-01f32, 3.762621230e-01f32, 3.813260114e-01f32, 3.864294338e-01f32,
    3.915724777e-01f32, 3.967552307e-01f32, 4.019777798e-01f32, 4.072402119e-01f32, 4.125426135e-01f32, 4.178850708e-01f32, 4.232676700e-01f32, 4.286904966e-01f32,
    4.341536362e-01f32, 4.396571738e-01f32, 4.452011945e-01f32, 4.507857828e-01f32, 4.564110232e-01f32, 4.620769997e-01f32, 4.677837961e-01f32, 4.735314961e-01f32,
    4.793201831e-01f32, 4.851499401e-01f32, 4.910208498e-01f32, 4.969329951e-01f32, 5.028864580e-01f32, 5.088813209e-01f32, 5.149176654e-01f32, 5.209955732e-01f32,
    5.271151257e-01f32, 5.332764040e-01f32, 5.394794890e-01f32, 5.457244614e-01f32, 5.520114015e-01f32, 5.583403896e-01f32, 5.647115057e-01f32, 5.711248295e-01f32,
    5.775804404e-01f32, 5.840784179e-01f32, 5.906188409e-01f32, 5.972017884e-01f32, 6.038273389e-01f32, 6.104955708e-01f32, 6.172065624e-01f32, 6.239603917e-01f32,
    6.307571363e-01f32, 6.375968740e-01f32, 6.444796820e-01f32, 6.514056374e-01f32, 6.583748173e-01f32, 6.653872983e-01f32, 6.724431570e-01f32, 6.795424696e-01f32,
    6.866853124e-01f32, 6.938717613e-01f32, 7.011018919e-01f32, 7.083757799e-01f32, 7.156935005e-01f32, 7.230551289e-01f32, 7.304607401e-01f32, 7.379104088e-01f32,
    7.454042095e-01f32, 7.529422168e-01f32, 7.605245047e-01f32, 7.681511472e-01f32, 7.758222183e-01f32, 7.835377915e-01f32, 7.912979403e-01f32, 7.991027380e-01f32,
    8.069522577e-01f32, 8.148465722e-01f32, 8.227857544e-01f32, 8.307698768e-01f32, 8.387990117e-01f32, 8.468732315e-01f32, 8.549926081e-01f32, 8.631572135e-01f32,
    8.713671192e-01f32, 8.796223969e-01f32, 8.879231179e-01f32, 8.962693534e-01f32, 9.046611744e-01f32, 9.130986518e-01f32, 9.215818563e-01f32, 9.301108584e-01f32,
    9.386857285e-01f32, 9.473065367e-01f32, 9.559733532e-01f32, 9.646862479e-01f32, 9.734452904e-01f32, 9.822505503e-01f32, 9.911020971e-01f32, 1.000000000e+00f32,
];

static LINEAR_TO_SRGB_LUT: OnceLock<[u8; 16384]> = OnceLock::new();

fn init_linear_to_srgb() -> [u8; 16384] {
    let mut lut = [0u8; 16384];
    for i in 0..16384 {
        let c = (i as f64) / 16383.0;
        let s = if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        lut[i] = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    lut
}

#[inline(always)]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    SRGB_TO_LINEAR_TABLE[v as usize]
}

#[inline(always)]
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    // Linear segment (0..=0.0031308) is exact in 1 multiply with 0.0 ULP error.
    if c <= 0.0031308 {
        return (c * (12.92 * 255.0) + 0.5) as u8;
    }
    let idx = (c * 16383.0 + 0.5) as usize;
    LINEAR_TO_SRGB_LUT.get_or_init(init_linear_to_srgb)[idx.min(16383)]
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn f32_to_snorm8(v: f32) -> u8 {
    (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8
}

#[inline]
fn f32_to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[inline]
fn f32_to_snorm16(v: f32) -> u16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16
}

#[inline]
fn snorm8_to_f32(b: u8) -> f32 {
    ((b as i8) as f32 / 127.0).max(-1.0)
}

#[inline]
fn snorm16_to_f32(v: u16) -> f32 {
    ((v as i16) as f32 / 32767.0).max(-1.0)
}

#[inline]
fn is_stencil_aspect(fmt: u32, aspect_mask: u32) -> bool {
    fmt == VK_FORMAT_S8_UINT
        || ((aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0
            && (aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0)
}

#[inline]
fn is_integer_image(img: &DescriptorImageBinding) -> bool {
    is_integer_format(img.format) || is_stencil_aspect(img.format, img.aspect_mask)
}

#[inline]
fn is_integer_format(fmt: u32) -> bool {
    matches!(
        fmt,
        VK_FORMAT_R8_UINT
            | VK_FORMAT_R8_SINT
            | VK_FORMAT_R8G8_UINT
            | VK_FORMAT_R8G8_SINT
            | VK_FORMAT_R8G8B8A8_UINT
            | VK_FORMAT_R8G8B8A8_SINT
            | VK_FORMAT_A8B8G8R8_UINT_PACK32
            | VK_FORMAT_A8B8G8R8_SINT_PACK32
            | VK_FORMAT_A2R10G10B10_UINT_PACK32
            | VK_FORMAT_A2B10G10R10_UINT_PACK32
            | VK_FORMAT_R16_UINT
            | VK_FORMAT_R16_SINT
            | VK_FORMAT_R16G16_UINT
            | VK_FORMAT_R16G16_SINT
            | VK_FORMAT_R16G16B16A16_UINT
            | VK_FORMAT_R16G16B16A16_SINT
            | VK_FORMAT_R32_UINT
            | VK_FORMAT_R32_SINT
            | VK_FORMAT_R32G32_UINT
            | VK_FORMAT_R32G32_SINT
            | VK_FORMAT_R32G32B32A32_UINT
            | VK_FORMAT_R32G32B32A32_SINT
    )
}

#[inline(always)]
pub(crate) fn is_identity_swizzle(s: [u8; 4]) -> bool {
    (s[0] == 0 || s[0] == 3)
        && (s[1] == 0 || s[1] == 4)
        && (s[2] == 0 || s[2] == 5)
        && (s[3] == 0 || s[3] == 6)
}

#[inline]
fn apply_swizzle(c: [f32; 4], swiz: [u8; 4], int_fmt: bool) -> [f32; 4] {
    if is_identity_swizzle(swiz) {
        return c;
    }
    let zero = if int_fmt { f32::from_bits(0) } else { 0.0 };
    let one = if int_fmt { f32::from_bits(1) } else { 1.0 };
    let mut out = c;
    for i in 0..4 {
        out[i] = match swiz[i] {
            0 => c[i], // IDENTITY
            1 => zero, // ZERO
            2 => one,  // ONE
            3 => c[0], // R
            4 => c[1], // G
            5 => c[2], // B
            6 => c[3], // A
            _ => c[i],
        };
    }
    out
}

#[inline]
const fn format_channel_count(fmt: u32) -> usize {
    match fmt {
        VK_FORMAT_R8_UNORM
        | VK_FORMAT_R8_SNORM
        | VK_FORMAT_R8_UINT
        | VK_FORMAT_R8_SINT
        | VK_FORMAT_R8_SRGB
        | VK_FORMAT_R16_UNORM
        | VK_FORMAT_R16_SNORM
        | VK_FORMAT_R16_UINT
        | VK_FORMAT_R16_SINT
        | VK_FORMAT_R16_SFLOAT
        | VK_FORMAT_R32_UINT
        | VK_FORMAT_R32_SINT
        | VK_FORMAT_R32_SFLOAT
        | VK_FORMAT_D16_UNORM
        | VK_FORMAT_X8_D24_UNORM_PACK32
        | VK_FORMAT_D32_SFLOAT
        | VK_FORMAT_S8_UINT
        | VK_FORMAT_D16_UNORM_S8_UINT
        | VK_FORMAT_D24_UNORM_S8_UINT
        | VK_FORMAT_D32_SFLOAT_S8_UINT
        | VK_FORMAT_A8_UNORM
        | 153 // VK_FORMAT_EAC_R11_UNORM_BLOCK
        | 154 // VK_FORMAT_EAC_R11_SNORM_BLOCK
        => 1,
        VK_FORMAT_R8G8_UNORM
        | VK_FORMAT_R8G8_SNORM
        | VK_FORMAT_R8G8_UINT
        | VK_FORMAT_R8G8_SINT
        | VK_FORMAT_R8G8_SRGB
        | VK_FORMAT_R16G16_UNORM
        | VK_FORMAT_R16G16_SNORM
        | VK_FORMAT_R16G16_UINT
        | VK_FORMAT_R16G16_SINT
        | VK_FORMAT_R16G16_SFLOAT
        | VK_FORMAT_R32G32_UINT
        | VK_FORMAT_R32G32_SINT
        | VK_FORMAT_R32G32_SFLOAT
        | 155 // VK_FORMAT_EAC_R11G11_UNORM_BLOCK
        | 156 // VK_FORMAT_EAC_R11G11_SNORM_BLOCK
        => 2,
        VK_FORMAT_R5G6B5_UNORM_PACK16
        | VK_FORMAT_B5G6R5_UNORM_PACK16
        | VK_FORMAT_B10G11R11_UFLOAT_PACK32
        | VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
        | 147 // VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK
        | 148 // VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK
        => 3,
        _ => 4,
    }
}

#[cold]
#[inline(never)]
pub(crate) fn border_color_for_image(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
) -> [f32; 4] {
    const VK_BORDER_COLOR_FLOAT_CUSTOM_EXT: u32 = 1_000_287_003;
    const VK_BORDER_COLOR_INT_CUSTOM_EXT: u32 = 1_000_287_004;
    let is_int = is_integer_image(img);
    let raw = match samp.border_color {
        0 => [0.0, 0.0, 0.0, 0.0],   // FLOAT_TRANSPARENT_BLACK
        1 => [f32::from_bits(0); 4], // INT_TRANSPARENT_BLACK
        2 => [0.0, 0.0, 0.0, 1.0],   // FLOAT_OPAQUE_BLACK
        3 => [
            f32::from_bits(0),
            f32::from_bits(0),
            f32::from_bits(0),
            f32::from_bits(1),
        ], // INT_OPAQUE_BLACK
        4 => [1.0, 1.0, 1.0, 1.0],   // FLOAT_OPAQUE_WHITE
        5 => [f32::from_bits(1); 4], // INT_OPAQUE_WHITE
        VK_BORDER_COLOR_FLOAT_CUSTOM_EXT | VK_BORDER_COLOR_INT_CUSTOM_EXT => [
            f32::from_bits(samp.custom_border[0]),
            f32::from_bits(samp.custom_border[1]),
            f32::from_bits(samp.custom_border[2]),
            f32::from_bits(samp.custom_border[3]),
        ],
        _ => [0.0, 0.0, 0.0, 1.0],
    };
    // Vulkan §16.8.1: expand channels missing from the image format to (0, 0, 0, 1),
    // then apply the image view's component swizzle.
    let zero = if is_int { f32::from_bits(0) } else { 0.0 };
    let one = if is_int { f32::from_bits(1) } else { 1.0 };
    let mut expanded = [zero, zero, zero, one];
    if img.format == VK_FORMAT_A8_UNORM {
        // VK_FORMAT_A8_UNORM has only the Alpha channel; R/G/B are missing and default to 0.
        expanded[3] = raw[3];
    } else {
        let n = format_channel_count(img.format);
        for i in 0..n {
            expanded[i] = raw[i];
        }
    }
    apply_swizzle(expanded, img.swizzle, is_int)
}

#[inline]
fn compare_f32(op: u32, reference: f32, texel: f32) -> f32 {
    let pass = match op {
        0 => false,              // NEVER
        1 => reference < texel,  // LESS
        2 => reference == texel, // EQUAL
        3 => reference <= texel, // LESS_OR_EQUAL
        4 => reference > texel,  // GREATER
        5 => reference != texel, // NOT_EQUAL
        6 => reference >= texel, // GREATER_OR_EQUAL
        7 => true,               // ALWAYS
        _ => reference <= texel,
    };
    if pass { 1.0 } else { 0.0 }
}

#[inline]
pub(crate) fn wrap_texel_coord(i: i32, size: i32, mode: u32) -> Option<i32> {
    if size <= 0 {
        return None;
    }
    match mode {
        VK_SAMPLER_ADDRESS_MODE_REPEAT => Some(i.rem_euclid(size)),
        VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT => {
            let period = size * 2;
            let r = i.rem_euclid(period);
            Some(if r < size { r } else { period - 1 - r })
        }
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE => Some(i.clamp(0, size - 1)),
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER => {
            if i < 0 || i >= size {
                None
            } else {
                Some(i)
            }
        }
        VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE => {
            // Vulkan §16.7: mirror(i) = i if i >= 0 else -(1 + i), then clamp to [0, size - 1].
            let mirrored = if i >= 0 { i } else { -(1 + i) };
            Some(mirrored.clamp(0, size - 1))
        }
        _ => Some(i.clamp(0, size - 1)),
    }
}

#[inline]
pub(crate) fn mip_dim(base: u32, mip: u32) -> u32 {
    (base >> mip).max(1)
}

/// Exact Vulkan Spec Section 16.5.4 Cube Map face selection + normalized `(u, v)`.
#[inline]
fn cube_dir_to_face_uv(rx: f32, ry: f32, rz: f32) -> (u32, f32, f32) {
    let ax = rx.abs();
    let ay = ry.abs();
    let az = rz.abs();
    let (face, sc, tc, ma) = if ax >= ay && ax >= az {
        if rx >= 0.0 {
            (0u32, -rz, -ry, ax) // +X
        } else {
            (1u32, rz, -ry, ax) // -X
        }
    } else if ay >= ax && ay >= az {
        if ry >= 0.0 {
            (2u32, rx, rz, ay) // +Y
        } else {
            (3u32, rx, -rz, ay) // -Y
        }
    } else if rz >= 0.0 {
        (4u32, rx, -ry, az) // +Z
    } else {
        (5u32, -rx, -ry, az) // -Z
    };
    let inv_ma = if ma > 1e-20 { 0.5 / ma } else { 0.0 };
    (face, sc * inv_ma + 0.5, tc * inv_ma + 0.5)
}

/// Vulkan §16.5.4 / §16.9.2 seamless cube map edge coordinate remapping.
/// Given a face index (`0..6`: +X, -X, +Y, -Y, +Z, -Z), integer texel coordinates `(x, y)` on
/// that face, and face dimension `size` (`>= 1`), returns:
/// - `Some((remapped_face, remapped_x, remapped_y))` when at most one axis is out of bounds.
/// - `None` when BOTH axes are out of bounds (a cube corner: per spec, the 4th bilinear tap
///   is synthesized as the average of the 3 valid corner-adjacent texels).
#[inline(always)]
fn remap_cube_edge_coords(face: u32, x: i32, y: i32, size: i32) -> Option<(u32, i32, i32)> {
    let u_in = x >= 0 && x < size;
    let v_in = y >= 0 && y < size;
    if u_in && v_in {
        return Some((face, x, y));
    }
    if !u_in && !v_in {
        return None;
    }
    let cx = x.clamp(-1, size);
    let cy = y.clamp(-1, size);
    let s1 = size - 1;
    let (gx, gy, gz) = match face {
        0 => (s1, s1 - cy, s1 - cx), // +X
        1 => (0, s1 - cy, cx),       // -X
        2 => (cx, s1, cy),           // +Y
        3 => (cx, 0, s1 - cy),       // -Y
        4 => (cx, s1 - cy, s1),      // +Z
        _ => (s1 - cx, s1 - cy, 0),  // -Z
    };
    if gx == -1 {
        Some((1, gz, s1 - gy))
    } else if gx == size {
        Some((0, s1 - gz, s1 - gy))
    } else if gy == -1 {
        Some((3, gx, s1 - gz))
    } else if gy == size {
        Some((2, gx, gz))
    } else if gz == -1 {
        Some((5, s1 - gx, s1 - gy))
    } else {
        Some((4, gx, s1 - gy))
    }
}

/// Vulkan §16.7.1 continuous cube-map screen-space UV derivatives (scaled by `face_size`),
/// computed analytically via quotient rule on the 3D direction vector `R = (rx, ry, rz)` and
/// `dR = (drx, dry, drz)` so derivatives never explode across cube face seams.
#[inline(always)]
fn cube_uv_derivs_from_3d(
    face: u32,
    rx: f32,
    ry: f32,
    rz: f32,
    drx: f32,
    dry: f32,
    drz: f32,
    face_size: f32,
) -> (f32, f32) {
    let (sc, tc, ma, dsc, dtc, dma) = match face {
        0 => (-rz, -ry, rx, -drz, -dry, drx),   // +X
        1 => (rz, -ry, -rx, drz, -dry, -drx),   // -X
        2 => (rx, rz, ry, drx, drz, dry),       // +Y
        3 => (rx, -rz, -ry, drx, -drz, -dry),   // -Y
        4 => (rx, -ry, rz, drx, -dry, drz),     // +Z
        _ => (-rx, -ry, -rz, -drx, -dry, -drz), // -Z
    };
    let ma_sq = ma * ma;
    if ma_sq <= 1e-30 {
        return (0.0, 0.0);
    }
    let scale = (0.5 * face_size) / ma_sq;
    ((dsc * ma - sc * dma) * scale, (dtc * ma - tc * dma) * scale)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn cube_wave_all_interior(
    cu: *const f32,
    cv: *const f32,
    n_lanes: usize,
    qmask: u16,
    min_dim: i32,
) -> bool {
    if min_dim <= 1 {
        return false;
    }
    let margin = 0.5 / (min_dim as f32) + 1e-5;
    let hi = 1.0 - margin;
    let n_quads = n_lanes >> 2;
    let mut rem = qmask;
    for q in 0..n_quads {
        if (rem & 1) != 0 {
            let b = q * 4;
            for l in 0..4 {
                let u = *cu.add(b + l);
                let v = *cv.add(b + l);
                if !(u >= margin && u <= hi && v >= margin && v <= hi) {
                    return false;
                }
            }
        }
        rem >>= 1;
    }
    true
}

// ============================================================================
// Const-Generic Per-Format Texel Read / Write Accessors (0 format branches)
// ============================================================================

#[inline]
pub(crate) fn texel_byte_offset(
    img: &DescriptorImageBinding,
    mip: u32,
    layer: u32,
    x: i32,
    y: i32,
    z: i32,
) -> Option<usize> {
    texel_byte_offset_sample(img, mip, layer, 0, x, y, z)
}

#[inline]
fn texel_byte_offset_sample(
    img: &DescriptorImageBinding,
    mip: u32,
    layer: u32,
    sample: u32,
    x: i32,
    y: i32,
    z: i32,
) -> Option<usize> {
    if img.ptr.is_null() {
        return None;
    }
    let off = if img.view_type == VIEW_TYPE_BUFFER {
        if x < 0 || x >= img.width as i32 {
            return None;
        }
        (x as u64).saturating_mul(img.bpp as u64)
    } else {
        let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32) as usize;
        let mw = mip_dim(img.width, abs_mip as u32) as i32;
        let mh = mip_dim(img.height, abs_mip as u32) as i32;
        let md = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
            mip_dim(img.depth, abs_mip as u32) as i32
        } else {
            1
        };
        if x < 0 || y < 0 || z < 0 || x >= mw || y >= mh || z >= md {
            return None;
        }
        let stride = img.mip_strides[abs_mip] as u64;
        let slice_off = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
            (z as u64).saturating_mul(mh as u64).saturating_mul(stride)
        } else {
            let abs_layer = img.base_layer + layer;
            let s_idx = if img.samples > 1 {
                sample.min(img.samples - 1) as u64
            } else {
                0u64
            };
            (abs_layer as u64)
                .saturating_mul(img.layer_stride)
                .saturating_add(s_idx.saturating_mul(img.sample_stride))
        };
        slice_off
            .saturating_add(img.mip_offsets[abs_mip])
            .saturating_add((y as u64).saturating_mul(stride))
            .saturating_add((x as u64).saturating_mul(img.bpp as u64))
    };

    if off.saturating_add(img.bpp as u64) > img.size {
        return None;
    }
    Some(off as usize)
}

unsafe fn read_texel_fmt<const FMT: u32>(p: *const u8) -> [f32; 4] {
    match FMT {
        VK_FORMAT_R8_UNORM => [(*p) as f32 * (1.0 / 255.0), 0.0, 0.0, 1.0],
        VK_FORMAT_R8_SNORM => [snorm8_to_f32(*p), 0.0, 0.0, 1.0],
        VK_FORMAT_R8_UINT => [f32::from_bits((*p) as u32), 0.0, 0.0, f32::from_bits(1)],
        VK_FORMAT_R8_SINT => [
            f32::from_bits((*p as i8 as i32) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R8_SRGB => [srgb_u8_to_linear(*p), 0.0, 0.0, 1.0],
        VK_FORMAT_R8G8_UNORM => [
            (*p) as f32 * (1.0 / 255.0),
            (*p.add(1)) as f32 * (1.0 / 255.0),
            0.0,
            1.0,
        ],
        VK_FORMAT_R8G8_SNORM => [snorm8_to_f32(*p), snorm8_to_f32(*p.add(1)), 0.0, 1.0],
        VK_FORMAT_R8G8_UINT => [
            f32::from_bits((*p) as u32),
            f32::from_bits((*p.add(1)) as u32),
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R8G8_SINT => [
            f32::from_bits((*p as i8 as i32) as u32),
            f32::from_bits((*p.add(1) as i8 as i32) as u32),
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R8G8_SRGB => [srgb_u8_to_linear(*p), srgb_u8_to_linear(*p.add(1)), 0.0, 1.0],
        VK_FORMAT_R8G8B8A8_UNORM => [
            (*p) as f32 * (1.0 / 255.0),
            (*p.add(1)) as f32 * (1.0 / 255.0),
            (*p.add(2)) as f32 * (1.0 / 255.0),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
        VK_FORMAT_R8G8B8A8_SNORM => [
            snorm8_to_f32(*p),
            snorm8_to_f32(*p.add(1)),
            snorm8_to_f32(*p.add(2)),
            snorm8_to_f32(*p.add(3)),
        ],
        VK_FORMAT_R8G8B8A8_SRGB => [
            srgb_u8_to_linear(*p),
            srgb_u8_to_linear(*p.add(1)),
            srgb_u8_to_linear(*p.add(2)),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
        VK_FORMAT_B8G8R8A8_UNORM => [
            (*p.add(2)) as f32 * (1.0 / 255.0),
            (*p.add(1)) as f32 * (1.0 / 255.0),
            (*p) as f32 * (1.0 / 255.0),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
        VK_FORMAT_B8G8R8A8_SNORM => [
            snorm8_to_f32(*p.add(2)),
            snorm8_to_f32(*p.add(1)),
            snorm8_to_f32(*p),
            snorm8_to_f32(*p.add(3)),
        ],
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 12) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 8) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 4) & 0xF) as f32 * (1.0 / 15.0),
                (v & 0xF) as f32 * (1.0 / 15.0),
            ]
        }
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 4) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 8) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 12) & 0xF) as f32 * (1.0 / 15.0),
                (v & 0xF) as f32 * (1.0 / 15.0),
            ]
        }
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 8) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 4) & 0xF) as f32 * (1.0 / 15.0),
                (v & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 12) & 0xF) as f32 * (1.0 / 15.0),
            ]
        }
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                (v & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 4) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 8) & 0xF) as f32 * (1.0 / 15.0),
                ((v >> 12) & 0xF) as f32 * (1.0 / 15.0),
            ]
        }
        VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 11) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 5) & 0x3F) as f32 * (1.0 / 63.0),
                (v & 0x1F) as f32 * (1.0 / 31.0),
                1.0,
            ]
        }
        VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                (v & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 5) & 0x3F) as f32 * (1.0 / 63.0),
                ((v >> 11) & 0x1F) as f32 * (1.0 / 31.0),
                1.0,
            ]
        }
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 11) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 6) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 1) & 0x1F) as f32 * (1.0 / 31.0),
                (v & 1) as f32,
            ]
        }
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 1) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 6) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 11) & 0x1F) as f32 * (1.0 / 31.0),
                (v & 1) as f32,
            ]
        }
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                ((v >> 10) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 5) & 0x1F) as f32 * (1.0 / 31.0),
                (v & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 15) & 1) as f32,
            ]
        }
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            let v = core::ptr::read_unaligned(p as *const u16) as u32;
            [
                (v & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 5) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 10) & 0x1F) as f32 * (1.0 / 31.0),
                ((v >> 15) & 1) as f32,
            ]
        }
        VK_FORMAT_A8_UNORM => [0.0, 0.0, 0.0, (*p as f32) * (1.0 / 255.0)],
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                f32::from_bits((v >> 20) & 0x3FF),
                f32::from_bits((v >> 10) & 0x3FF),
                f32::from_bits(v & 0x3FF),
                f32::from_bits((v >> 30) & 0x3),
            ]
        }
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                f32::from_bits(v & 0x3FF),
                f32::from_bits((v >> 10) & 0x3FF),
                f32::from_bits((v >> 20) & 0x3FF),
                f32::from_bits((v >> 30) & 0x3),
            ]
        }
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            let exp = ((v >> 27) & 0x1F) as i32 - 24;
            let scale = f32::from_bits(((exp + 127).clamp(1, 254) as u32) << 23);
            [
                (v & 0x1FF) as f32 * scale,
                ((v >> 9) & 0x1FF) as f32 * scale,
                ((v >> 18) & 0x1FF) as f32 * scale,
                1.0,
            ]
        }
        VK_FORMAT_B8G8R8A8_SRGB => [
            srgb_u8_to_linear(*p.add(2)),
            srgb_u8_to_linear(*p.add(1)),
            srgb_u8_to_linear(*p),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
        VK_FORMAT_R8G8B8A8_UINT => [
            f32::from_bits((*p) as u32),
            f32::from_bits((*p.add(1)) as u32),
            f32::from_bits((*p.add(2)) as u32),
            f32::from_bits((*p.add(3)) as u32),
        ],
        VK_FORMAT_R8G8B8A8_SINT => [
            f32::from_bits((*p as i8 as i32) as u32),
            f32::from_bits((*p.add(1) as i8 as i32) as u32),
            f32::from_bits((*p.add(2) as i8 as i32) as u32),
            f32::from_bits((*p.add(3) as i8 as i32) as u32),
        ],
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                (v & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 10) & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 20) & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 30) & 0x3) as f32 * (1.0 / 3.0),
            ]
        }
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                ((v >> 20) & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 10) & 0x3FF) as f32 * (1.0 / 1023.0),
                (v & 0x3FF) as f32 * (1.0 / 1023.0),
                ((v >> 30) & 0x3) as f32 * (1.0 / 3.0),
            ]
        }
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [
                decode_ufloat_11(v & 0x7FF),
                decode_ufloat_11((v >> 11) & 0x7FF),
                decode_ufloat_10((v >> 22) & 0x3FF),
                1.0,
            ]
        }
        VK_FORMAT_R16_UNORM => [
            core::ptr::read_unaligned(p as *const u16) as f32 * (1.0 / 65535.0),
            0.0,
            0.0,
            1.0,
        ],
        VK_FORMAT_R16_SNORM => [
            snorm16_to_f32(core::ptr::read_unaligned(p as *const u16)),
            0.0,
            0.0,
            1.0,
        ],
        VK_FORMAT_R16_UINT => [
            f32::from_bits(core::ptr::read_unaligned(p as *const u16) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R16_SINT => [
            f32::from_bits((core::ptr::read_unaligned(p as *const i16) as i32) as u32),
            0.0,
            0.0,
            f32::from_bits(1),
        ],
        VK_FORMAT_R16_SFLOAT => [
            f16_to_f32_bits(core::ptr::read_unaligned(p as *const u16)),
            0.0,
            0.0,
            1.0,
        ],
        VK_FORMAT_R16G16_UNORM => {
            let q = p as *const u16;
            [
                core::ptr::read_unaligned(q) as f32 * (1.0 / 65535.0),
                core::ptr::read_unaligned(q.add(1)) as f32 * (1.0 / 65535.0),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R16G16_SNORM => {
            let q = p as *const u16;
            [
                snorm16_to_f32(core::ptr::read_unaligned(q)),
                snorm16_to_f32(core::ptr::read_unaligned(q.add(1))),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R16G16_UINT => {
            let q = p as *const u16;
            [
                f32::from_bits(core::ptr::read_unaligned(q) as u32),
                f32::from_bits(core::ptr::read_unaligned(q.add(1)) as u32),
                0.0,
                f32::from_bits(1),
            ]
        }
        VK_FORMAT_R16G16_SINT => {
            let q = p as *const i16;
            [
                f32::from_bits((core::ptr::read_unaligned(q) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(q.add(1)) as i32) as u32),
                0.0,
                f32::from_bits(1),
            ]
        }
        VK_FORMAT_R16G16_SFLOAT => {
            let q = p as *const u16;
            [
                f16_to_f32_bits(core::ptr::read_unaligned(q)),
                f16_to_f32_bits(core::ptr::read_unaligned(q.add(1))),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R16G16B16A16_UNORM => {
            let q = p as *const u16;
            [
                core::ptr::read_unaligned(q) as f32 * (1.0 / 65535.0),
                core::ptr::read_unaligned(q.add(1)) as f32 * (1.0 / 65535.0),
                core::ptr::read_unaligned(q.add(2)) as f32 * (1.0 / 65535.0),
                core::ptr::read_unaligned(q.add(3)) as f32 * (1.0 / 65535.0),
            ]
        }
        VK_FORMAT_R16G16B16A16_SNORM => {
            let q = p as *const u16;
            [
                snorm16_to_f32(core::ptr::read_unaligned(q)),
                snorm16_to_f32(core::ptr::read_unaligned(q.add(1))),
                snorm16_to_f32(core::ptr::read_unaligned(q.add(2))),
                snorm16_to_f32(core::ptr::read_unaligned(q.add(3))),
            ]
        }
        VK_FORMAT_R16G16B16A16_UINT => {
            let q = p as *const u16;
            [
                f32::from_bits(core::ptr::read_unaligned(q) as u32),
                f32::from_bits(core::ptr::read_unaligned(q.add(1)) as u32),
                f32::from_bits(core::ptr::read_unaligned(q.add(2)) as u32),
                f32::from_bits(core::ptr::read_unaligned(q.add(3)) as u32),
            ]
        }
        VK_FORMAT_R16G16B16A16_SINT => {
            let q = p as *const i16;
            [
                f32::from_bits((core::ptr::read_unaligned(q) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(q.add(1)) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(q.add(2)) as i32) as u32),
                f32::from_bits((core::ptr::read_unaligned(q.add(3)) as i32) as u32),
            ]
        }
        VK_FORMAT_R16G16B16A16_SFLOAT => {
            let q = p as *const u16;
            [
                f16_to_f32_bits(core::ptr::read_unaligned(q)),
                f16_to_f32_bits(core::ptr::read_unaligned(q.add(1))),
                f16_to_f32_bits(core::ptr::read_unaligned(q.add(2))),
                f16_to_f32_bits(core::ptr::read_unaligned(q.add(3))),
            ]
        }
        VK_FORMAT_R32_SFLOAT => [core::ptr::read_unaligned(p as *const f32), 0.0, 0.0, 1.0],
        VK_FORMAT_R32_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32);
            [f32::from_bits(v), 0.0, 0.0, f32::from_bits(1)]
        }
        VK_FORMAT_R32G32_SFLOAT => {
            let f = p as *const f32;
            [
                core::ptr::read_unaligned(f),
                core::ptr::read_unaligned(f.add(1)),
                0.0,
                1.0,
            ]
        }
        VK_FORMAT_R32G32_UINT => {
            let u = p as *const u32;
            [
                f32::from_bits(core::ptr::read_unaligned(u)),
                f32::from_bits(core::ptr::read_unaligned(u.add(1))),
                0.0,
                f32::from_bits(1),
            ]
        }
        VK_FORMAT_R32G32B32A32_SFLOAT => {
            let f = p as *const f32;
            [
                core::ptr::read_unaligned(f),
                core::ptr::read_unaligned(f.add(1)),
                core::ptr::read_unaligned(f.add(2)),
                core::ptr::read_unaligned(f.add(3)),
            ]
        }
        VK_FORMAT_R32G32B32A32_UINT => {
            let u = p as *const u32;
            [
                f32::from_bits(core::ptr::read_unaligned(u)),
                f32::from_bits(core::ptr::read_unaligned(u.add(1))),
                f32::from_bits(core::ptr::read_unaligned(u.add(2))),
                f32::from_bits(core::ptr::read_unaligned(u.add(3))),
            ]
        }
        VK_FORMAT_D32_SFLOAT => [core::ptr::read_unaligned(p as *const f32), 0.0, 0.0, 1.0],
        VK_FORMAT_D24_UNORM_S8_UINT => {
            let v = core::ptr::read_unaligned(p as *const u32) & 0x00FF_FFFF;
            [((v as f64) / 16_777_215.0) as f32, 0.0, 0.0, 1.0]
        }
        VK_FORMAT_D16_UNORM => {
            let v = core::ptr::read_unaligned(p as *const u16);
            [(v as f32) * (1.0 / 65_535.0), 0.0, 0.0, 1.0]
        }
        _ => [
            (*p) as f32 * (1.0 / 255.0),
            (*p.add(1)) as f32 * (1.0 / 255.0),
            (*p.add(2)) as f32 * (1.0 / 255.0),
            (*p.add(3)) as f32 * (1.0 / 255.0),
        ],
    }
}

unsafe fn read_texel_stencil_s8(p: *const u8) -> [f32; 4] {
    [f32::from_bits((*p) as u32), 0.0, 0.0, f32::from_bits(1)]
}

unsafe fn read_texel_stencil_d16s8(p: *const u8) -> [f32; 4] {
    // Read single stencil byte at offset +2 (avoid 4-byte read past 3-byte texel boundary).
    let s = (*p.add(2)) as u32;
    [f32::from_bits(s), 0.0, 0.0, f32::from_bits(1)]
}

unsafe fn read_texel_stencil_d24s8(p: *const u8) -> [f32; 4] {
    let s = core::ptr::read_unaligned(p as *const u32) >> 24;
    [f32::from_bits(s), 0.0, 0.0, f32::from_bits(1)]
}

unsafe fn read_texel_stencil_d32s8(p: *const u8) -> [f32; 4] {
    [f32::from_bits((*p.add(4)) as u32), 0.0, 0.0, f32::from_bits(1)]
}

/// Resolve the monomorphized const-generic texel decode function for `(fmt, aspect_mask)`.
pub fn resolve_texel_read_fn_with_aspect(fmt: u32, aspect_mask: u32) -> TexelReadFn {
    if is_stencil_aspect(fmt, aspect_mask) {
        return match fmt {
            VK_FORMAT_S8_UINT => read_texel_stencil_s8,
            VK_FORMAT_D16_UNORM_S8_UINT => read_texel_stencil_d16s8,
            VK_FORMAT_D24_UNORM_S8_UINT => read_texel_stencil_d24s8,
            VK_FORMAT_D32_SFLOAT_S8_UINT => read_texel_stencil_d32s8,
            _ => read_texel_stencil_s8,
        };
    }
    resolve_texel_read_fn(fmt)
}

/// Resolve the monomorphized const-generic texel decode function for `fmt`.
pub fn resolve_texel_read_fn(fmt: u32) -> TexelReadFn {
    match fmt {
        VK_FORMAT_R8_UNORM => read_texel_fmt::<VK_FORMAT_R8_UNORM>,
        VK_FORMAT_R8_SNORM => read_texel_fmt::<VK_FORMAT_R8_SNORM>,
        VK_FORMAT_R8_UINT => read_texel_fmt::<VK_FORMAT_R8_UINT>,
        VK_FORMAT_R8_SINT => read_texel_fmt::<VK_FORMAT_R8_SINT>,
        VK_FORMAT_R8_SRGB => read_texel_fmt::<VK_FORMAT_R8_SRGB>,
        VK_FORMAT_R8G8_UNORM => read_texel_fmt::<VK_FORMAT_R8G8_UNORM>,
        VK_FORMAT_R8G8_SNORM => read_texel_fmt::<VK_FORMAT_R8G8_SNORM>,
        VK_FORMAT_R8G8_UINT => read_texel_fmt::<VK_FORMAT_R8G8_UINT>,
        VK_FORMAT_R8G8_SINT => read_texel_fmt::<VK_FORMAT_R8G8_SINT>,
        VK_FORMAT_R8G8_SRGB => read_texel_fmt::<VK_FORMAT_R8G8_SRGB>,
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_UNORM>
        }
        VK_FORMAT_R8G8B8A8_SNORM | VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_SNORM>
        }
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_SRGB>
        }
        VK_FORMAT_B8G8R8A8_UNORM => read_texel_fmt::<VK_FORMAT_B8G8R8A8_UNORM>,
        VK_FORMAT_B8G8R8A8_SNORM => read_texel_fmt::<VK_FORMAT_B8G8R8A8_SNORM>,
        VK_FORMAT_B8G8R8A8_SRGB => read_texel_fmt::<VK_FORMAT_B8G8R8A8_SRGB>,
        VK_FORMAT_R8G8B8A8_UINT | VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_UINT>
        }
        VK_FORMAT_R8G8B8A8_SINT | VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            read_texel_fmt::<VK_FORMAT_R8G8B8A8_SINT>
        }
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_R4G4B4A4_UNORM_PACK16>,
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_B4G4R4A4_UNORM_PACK16>,
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_A4R4G4B4_UNORM_PACK16>,
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_A4B4G4R4_UNORM_PACK16>,
        VK_FORMAT_R5G6B5_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_R5G6B5_UNORM_PACK16>,
        VK_FORMAT_B5G6R5_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_B5G6R5_UNORM_PACK16>,
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_R5G5B5A1_UNORM_PACK16>,
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_B5G5R5A1_UNORM_PACK16>,
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_A1R5G5B5_UNORM_PACK16>,
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => read_texel_fmt::<VK_FORMAT_A1B5G5R5_UNORM_PACK16>,
        VK_FORMAT_A8_UNORM => read_texel_fmt::<VK_FORMAT_A8_UNORM>,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => read_texel_fmt::<VK_FORMAT_A2B10G10R10_UNORM_PACK32>,
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => read_texel_fmt::<VK_FORMAT_A2B10G10R10_UINT_PACK32>,
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => read_texel_fmt::<VK_FORMAT_A2R10G10B10_UNORM_PACK32>,
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => read_texel_fmt::<VK_FORMAT_A2R10G10B10_UINT_PACK32>,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => read_texel_fmt::<VK_FORMAT_B10G11R11_UFLOAT_PACK32>,
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => read_texel_fmt::<VK_FORMAT_E5B9G9R9_UFLOAT_PACK32>,
        VK_FORMAT_R16_UNORM => read_texel_fmt::<VK_FORMAT_R16_UNORM>,
        VK_FORMAT_R16_SNORM => read_texel_fmt::<VK_FORMAT_R16_SNORM>,
        VK_FORMAT_R16_UINT => read_texel_fmt::<VK_FORMAT_R16_UINT>,
        VK_FORMAT_R16_SINT => read_texel_fmt::<VK_FORMAT_R16_SINT>,
        VK_FORMAT_R16_SFLOAT => read_texel_fmt::<VK_FORMAT_R16_SFLOAT>,
        VK_FORMAT_R16G16_UNORM => read_texel_fmt::<VK_FORMAT_R16G16_UNORM>,
        VK_FORMAT_R16G16_SNORM => read_texel_fmt::<VK_FORMAT_R16G16_SNORM>,
        VK_FORMAT_R16G16_UINT => read_texel_fmt::<VK_FORMAT_R16G16_UINT>,
        VK_FORMAT_R16G16_SINT => read_texel_fmt::<VK_FORMAT_R16G16_SINT>,
        VK_FORMAT_R16G16_SFLOAT => read_texel_fmt::<VK_FORMAT_R16G16_SFLOAT>,
        VK_FORMAT_R16G16B16A16_UNORM => read_texel_fmt::<VK_FORMAT_R16G16B16A16_UNORM>,
        VK_FORMAT_R16G16B16A16_SNORM => read_texel_fmt::<VK_FORMAT_R16G16B16A16_SNORM>,
        VK_FORMAT_R16G16B16A16_UINT => read_texel_fmt::<VK_FORMAT_R16G16B16A16_UINT>,
        VK_FORMAT_R16G16B16A16_SINT => read_texel_fmt::<VK_FORMAT_R16G16B16A16_SINT>,
        VK_FORMAT_R16G16B16A16_SFLOAT => read_texel_fmt::<VK_FORMAT_R16G16B16A16_SFLOAT>,
        VK_FORMAT_R32_SFLOAT => read_texel_fmt::<VK_FORMAT_R32_SFLOAT>,
        VK_FORMAT_R32_UINT | VK_FORMAT_R32_SINT => read_texel_fmt::<VK_FORMAT_R32_UINT>,
        VK_FORMAT_R32G32_SFLOAT => read_texel_fmt::<VK_FORMAT_R32G32_SFLOAT>,
        VK_FORMAT_R32G32_UINT | VK_FORMAT_R32G32_SINT => read_texel_fmt::<VK_FORMAT_R32G32_UINT>,
        VK_FORMAT_R32G32B32A32_SFLOAT => read_texel_fmt::<VK_FORMAT_R32G32B32A32_SFLOAT>,
        VK_FORMAT_R32G32B32A32_UINT | VK_FORMAT_R32G32B32A32_SINT => {
            read_texel_fmt::<VK_FORMAT_R32G32B32A32_UINT>
        }
        VK_FORMAT_D32_SFLOAT | VK_FORMAT_D32_SFLOAT_S8_UINT => read_texel_fmt::<VK_FORMAT_D32_SFLOAT>,
        VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_X8_D24_UNORM_PACK32 => {
            read_texel_fmt::<VK_FORMAT_D24_UNORM_S8_UINT>
        }
        VK_FORMAT_D16_UNORM | VK_FORMAT_D16_UNORM_S8_UINT => read_texel_fmt::<VK_FORMAT_D16_UNORM>,
        VK_FORMAT_S8_UINT => read_texel_stencil_s8,
        _ => read_texel_fmt::<VK_FORMAT_R8G8B8A8_UNORM>,
    }
}

unsafe fn write_texel_fmt<const FMT: u32>(p: *mut u8, rgba: [f32; 4]) {
    match FMT {
        VK_FORMAT_R8_UNORM => *p = f32_to_u8(rgba[0]),
        VK_FORMAT_R8_SNORM => *p = f32_to_snorm8(rgba[0]),
        VK_FORMAT_R8_UINT => *p = rgba[0].to_bits() as u8,
        VK_FORMAT_R8_SRGB => *p = linear_to_srgb_u8(rgba[0]),
        VK_FORMAT_R8G8_UNORM => {
            *p = f32_to_u8(rgba[0]);
            *p.add(1) = f32_to_u8(rgba[1]);
        }
        VK_FORMAT_R8G8_SNORM => {
            *p = f32_to_snorm8(rgba[0]);
            *p.add(1) = f32_to_snorm8(rgba[1]);
        }
        VK_FORMAT_R8G8_UINT => {
            *p = rgba[0].to_bits() as u8;
            *p.add(1) = rgba[1].to_bits() as u8;
        }
        VK_FORMAT_R8G8_SRGB => {
            *p = linear_to_srgb_u8(rgba[0]);
            *p.add(1) = linear_to_srgb_u8(rgba[1]);
        }
        VK_FORMAT_R8G8B8A8_UNORM => {
            *p = f32_to_u8(rgba[0]);
            *p.add(1) = f32_to_u8(rgba[1]);
            *p.add(2) = f32_to_u8(rgba[2]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
        VK_FORMAT_R8G8B8A8_SNORM => {
            *p = f32_to_snorm8(rgba[0]);
            *p.add(1) = f32_to_snorm8(rgba[1]);
            *p.add(2) = f32_to_snorm8(rgba[2]);
            *p.add(3) = f32_to_snorm8(rgba[3]);
        }
        VK_FORMAT_R8G8B8A8_SRGB => {
            *p = linear_to_srgb_u8(rgba[0]);
            *p.add(1) = linear_to_srgb_u8(rgba[1]);
            *p.add(2) = linear_to_srgb_u8(rgba[2]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
        VK_FORMAT_B8G8R8A8_UNORM => {
            *p = f32_to_u8(rgba[2]);
            *p.add(1) = f32_to_u8(rgba[1]);
            *p.add(2) = f32_to_u8(rgba[0]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
        VK_FORMAT_B8G8R8A8_SNORM => {
            *p = f32_to_snorm8(rgba[2]);
            *p.add(1) = f32_to_snorm8(rgba[1]);
            *p.add(2) = f32_to_snorm8(rgba[0]);
            *p.add(3) = f32_to_snorm8(rgba[3]);
        }
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(p as *mut u16, (r << 12) | (g << 8) | (b << 4) | a);
        }
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(p as *mut u16, (b << 12) | (g << 8) | (r << 4) | a);
        }
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(p as *mut u16, (a << 12) | (r << 8) | (g << 4) | b);
        }
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(p as *mut u16, (a << 12) | (b << 8) | (g << 4) | r);
        }
        VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 63.0 + 0.5) as u16 & 0x3F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            core::ptr::write_unaligned(p as *mut u16, (r << 11) | (g << 5) | b);
        }
        VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 63.0 + 0.5) as u16 & 0x3F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            core::ptr::write_unaligned(p as *mut u16, (b << 11) | (g << 5) | r);
        }
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(p as *mut u16, (r << 11) | (g << 6) | (b << 1) | a);
        }
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(p as *mut u16, (b << 11) | (g << 6) | (r << 1) | a);
        }
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(p as *mut u16, (a << 15) | (r << 10) | (g << 5) | b);
        }
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(p as *mut u16, (a << 15) | (b << 10) | (g << 5) | r);
        }
        VK_FORMAT_A8_UNORM => {
            *p = (rgba[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            let r = rgba[0].to_bits() & 0x3FF;
            let g = rgba[1].to_bits() & 0x3FF;
            let b = rgba[2].to_bits() & 0x3FF;
            let a = rgba[3].to_bits() & 0x3;
            core::ptr::write_unaligned(p as *mut u32, b | (g << 10) | (r << 20) | (a << 30));
        }
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            let r = rgba[0].to_bits() & 0x3FF;
            let g = rgba[1].to_bits() & 0x3FF;
            let b = rgba[2].to_bits() & 0x3FF;
            let a = rgba[3].to_bits() & 0x3;
            core::ptr::write_unaligned(p as *mut u32, r | (g << 10) | (b << 20) | (a << 30));
        }
        VK_FORMAT_B8G8R8A8_SRGB => {
            *p = linear_to_srgb_u8(rgba[2]);
            *p.add(1) = linear_to_srgb_u8(rgba[1]);
            *p.add(2) = linear_to_srgb_u8(rgba[0]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
        VK_FORMAT_R8G8B8A8_UINT => {
            *p = rgba[0].to_bits() as u8;
            *p.add(1) = rgba[1].to_bits() as u8;
            *p.add(2) = rgba[2].to_bits() as u8;
            *p.add(3) = rgba[3].to_bits() as u8;
        }
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let g = (rgba[1].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let b = (rgba[2].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let a = (rgba[3].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3;
            core::ptr::write_unaligned(p as *mut u32, r | (g << 10) | (b << 20) | (a << 30));
        }
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let g = (rgba[1].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let b = (rgba[2].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let a = (rgba[3].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3;
            core::ptr::write_unaligned(p as *mut u32, b | (g << 10) | (r << 20) | (a << 30));
        }
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            let r = encode_ufloat_n(rgba[0], 6) & 0x7FF;
            let g = encode_ufloat_n(rgba[1], 6) & 0x7FF;
            let b = encode_ufloat_n(rgba[2], 5) & 0x3FF;
            core::ptr::write_unaligned(p as *mut u32, r | (g << 11) | (b << 22));
        }
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => {
            core::ptr::write_unaligned(p as *mut u32, encode_e5b9g9r9(rgba[0], rgba[1], rgba[2]));
        }
        VK_FORMAT_R16_UNORM => core::ptr::write_unaligned(p as *mut u16, f32_to_u16(rgba[0])),
        VK_FORMAT_R16_SNORM => core::ptr::write_unaligned(p as *mut u16, f32_to_snorm16(rgba[0])),
        VK_FORMAT_R16_UINT => core::ptr::write_unaligned(p as *mut u16, rgba[0].to_bits() as u16),
        VK_FORMAT_R16_SFLOAT => {
            core::ptr::write_unaligned(p as *mut u16, f32_to_f16_bits(rgba[0]))
        }
        VK_FORMAT_R16G16_UNORM => {
            let q = p as *mut u16;
            core::ptr::write_unaligned(q, f32_to_u16(rgba[0]));
            core::ptr::write_unaligned(q.add(1), f32_to_u16(rgba[1]));
        }
        VK_FORMAT_R16G16_SNORM => {
            let q = p as *mut u16;
            core::ptr::write_unaligned(q, f32_to_snorm16(rgba[0]));
            core::ptr::write_unaligned(q.add(1), f32_to_snorm16(rgba[1]));
        }
        VK_FORMAT_R16G16_UINT => {
            let q = p as *mut u16;
            core::ptr::write_unaligned(q, rgba[0].to_bits() as u16);
            core::ptr::write_unaligned(q.add(1), rgba[1].to_bits() as u16);
        }
        VK_FORMAT_R16G16_SFLOAT => {
            let q = p as *mut u16;
            core::ptr::write_unaligned(q, f32_to_f16_bits(rgba[0]));
            core::ptr::write_unaligned(q.add(1), f32_to_f16_bits(rgba[1]));
        }
        VK_FORMAT_R16G16B16A16_UNORM => {
            let q = p as *mut u16;
            for c in 0..4 {
                core::ptr::write_unaligned(q.add(c), f32_to_u16(rgba[c]));
            }
        }
        VK_FORMAT_R16G16B16A16_SNORM => {
            let q = p as *mut u16;
            for c in 0..4 {
                core::ptr::write_unaligned(q.add(c), f32_to_snorm16(rgba[c]));
            }
        }
        VK_FORMAT_R16G16B16A16_UINT => {
            let q = p as *mut u16;
            for c in 0..4 {
                core::ptr::write_unaligned(q.add(c), rgba[c].to_bits() as u16);
            }
        }
        VK_FORMAT_R16G16B16A16_SFLOAT => {
            let q = p as *mut u16;
            for c in 0..4 {
                core::ptr::write_unaligned(q.add(c), f32_to_f16_bits(rgba[c]));
            }
        }
        VK_FORMAT_R32_UINT => {
            core::ptr::write_unaligned(p as *mut u32, rgba[0].to_bits());
        }
        VK_FORMAT_R32G32_UINT => {
            let u = p as *mut u32;
            core::ptr::write_unaligned(u, rgba[0].to_bits());
            core::ptr::write_unaligned(u.add(1), rgba[1].to_bits());
        }
        VK_FORMAT_R32G32B32A32_UINT => {
            let u = p as *mut u32;
            for c in 0..4 {
                core::ptr::write_unaligned(u.add(c), rgba[c].to_bits());
            }
        }
        _ => {
            *p = f32_to_u8(rgba[0]);
            *p.add(1) = f32_to_u8(rgba[1]);
            *p.add(2) = f32_to_u8(rgba[2]);
            *p.add(3) = f32_to_u8(rgba[3]);
        }
    }
}

/// Resolve the monomorphized const-generic texel encode function for `fmt`.
pub fn resolve_texel_write_fn(fmt: u32) -> TexelWriteFn {
    match fmt {
        VK_FORMAT_R8_UNORM => write_texel_fmt::<VK_FORMAT_R8_UNORM>,
        VK_FORMAT_R8_SNORM => write_texel_fmt::<VK_FORMAT_R8_SNORM>,
        VK_FORMAT_R8_UINT | VK_FORMAT_R8_SINT => write_texel_fmt::<VK_FORMAT_R8_UINT>,
        VK_FORMAT_R8_SRGB => write_texel_fmt::<VK_FORMAT_R8_SRGB>,
        VK_FORMAT_R8G8_UNORM => write_texel_fmt::<VK_FORMAT_R8G8_UNORM>,
        VK_FORMAT_R8G8_SNORM => write_texel_fmt::<VK_FORMAT_R8G8_SNORM>,
        VK_FORMAT_R8G8_UINT | VK_FORMAT_R8G8_SINT => write_texel_fmt::<VK_FORMAT_R8G8_UINT>,
        VK_FORMAT_R8G8_SRGB => write_texel_fmt::<VK_FORMAT_R8G8_SRGB>,
        VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            write_texel_fmt::<VK_FORMAT_R8G8B8A8_UNORM>
        }
        VK_FORMAT_R8G8B8A8_SNORM | VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            write_texel_fmt::<VK_FORMAT_R8G8B8A8_SNORM>
        }
        VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            write_texel_fmt::<VK_FORMAT_R8G8B8A8_SRGB>
        }
        VK_FORMAT_B8G8R8A8_UNORM => write_texel_fmt::<VK_FORMAT_B8G8R8A8_UNORM>,
        VK_FORMAT_B8G8R8A8_SNORM => write_texel_fmt::<VK_FORMAT_B8G8R8A8_SNORM>,
        VK_FORMAT_B8G8R8A8_SRGB => write_texel_fmt::<VK_FORMAT_B8G8R8A8_SRGB>,
        VK_FORMAT_R8G8B8A8_UINT
        | VK_FORMAT_R8G8B8A8_SINT
        | VK_FORMAT_A8B8G8R8_UINT_PACK32
        | VK_FORMAT_A8B8G8R8_SINT_PACK32 => write_texel_fmt::<VK_FORMAT_R8G8B8A8_UINT>,
        VK_FORMAT_R4G4B4A4_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_R4G4B4A4_UNORM_PACK16>,
        VK_FORMAT_B4G4R4A4_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_B4G4R4A4_UNORM_PACK16>,
        VK_FORMAT_A4R4G4B4_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_A4R4G4B4_UNORM_PACK16>,
        VK_FORMAT_A4B4G4R4_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_A4B4G4R4_UNORM_PACK16>,
        VK_FORMAT_R5G6B5_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_R5G6B5_UNORM_PACK16>,
        VK_FORMAT_B5G6R5_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_B5G6R5_UNORM_PACK16>,
        VK_FORMAT_R5G5B5A1_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_R5G5B5A1_UNORM_PACK16>,
        VK_FORMAT_B5G5R5A1_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_B5G5R5A1_UNORM_PACK16>,
        VK_FORMAT_A1R5G5B5_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_A1R5G5B5_UNORM_PACK16>,
        VK_FORMAT_A1B5G5R5_UNORM_PACK16 => write_texel_fmt::<VK_FORMAT_A1B5G5R5_UNORM_PACK16>,
        VK_FORMAT_A8_UNORM => write_texel_fmt::<VK_FORMAT_A8_UNORM>,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            write_texel_fmt::<VK_FORMAT_A2B10G10R10_UNORM_PACK32>
        }
        VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            write_texel_fmt::<VK_FORMAT_A2B10G10R10_UINT_PACK32>
        }
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            write_texel_fmt::<VK_FORMAT_A2R10G10B10_UNORM_PACK32>
        }
        VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            write_texel_fmt::<VK_FORMAT_A2R10G10B10_UINT_PACK32>
        }
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => write_texel_fmt::<VK_FORMAT_B10G11R11_UFLOAT_PACK32>,
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => write_texel_fmt::<VK_FORMAT_E5B9G9R9_UFLOAT_PACK32>,
        VK_FORMAT_R16_UNORM => write_texel_fmt::<VK_FORMAT_R16_UNORM>,
        VK_FORMAT_R16_SNORM => write_texel_fmt::<VK_FORMAT_R16_SNORM>,
        VK_FORMAT_R16_UINT | VK_FORMAT_R16_SINT => write_texel_fmt::<VK_FORMAT_R16_UINT>,
        VK_FORMAT_R16_SFLOAT => write_texel_fmt::<VK_FORMAT_R16_SFLOAT>,
        VK_FORMAT_R16G16_UNORM => write_texel_fmt::<VK_FORMAT_R16G16_UNORM>,
        VK_FORMAT_R16G16_SNORM => write_texel_fmt::<VK_FORMAT_R16G16_SNORM>,
        VK_FORMAT_R16G16_UINT | VK_FORMAT_R16G16_SINT => write_texel_fmt::<VK_FORMAT_R16G16_UINT>,
        VK_FORMAT_R16G16_SFLOAT => write_texel_fmt::<VK_FORMAT_R16G16_SFLOAT>,
        VK_FORMAT_R16G16B16A16_UNORM => write_texel_fmt::<VK_FORMAT_R16G16B16A16_UNORM>,
        VK_FORMAT_R16G16B16A16_SNORM => write_texel_fmt::<VK_FORMAT_R16G16B16A16_SNORM>,
        VK_FORMAT_R16G16B16A16_UINT | VK_FORMAT_R16G16B16A16_SINT => {
            write_texel_fmt::<VK_FORMAT_R16G16B16A16_UINT>
        }
        VK_FORMAT_R16G16B16A16_SFLOAT => write_texel_fmt::<VK_FORMAT_R16G16B16A16_SFLOAT>,
        VK_FORMAT_R32_SFLOAT | VK_FORMAT_R32_UINT | VK_FORMAT_R32_SINT => {
            write_texel_fmt::<VK_FORMAT_R32_UINT>
        }
        VK_FORMAT_R32G32_SFLOAT | VK_FORMAT_R32G32_UINT | VK_FORMAT_R32G32_SINT => {
            write_texel_fmt::<VK_FORMAT_R32G32_UINT>
        }
        VK_FORMAT_R32G32B32A32_SFLOAT
        | VK_FORMAT_R32G32B32A32_UINT
        | VK_FORMAT_R32G32B32A32_SINT => write_texel_fmt::<VK_FORMAT_R32G32B32A32_UINT>,
        _ => write_texel_fmt::<VK_FORMAT_R8G8B8A8_UNORM>,
    }
}

#[inline(always)]
fn get_texel_read_fn(img: &DescriptorImageBinding) -> TexelReadFn {
    img.read_texel_fn
        .unwrap_or_else(|| resolve_texel_read_fn_with_aspect(img.format, img.aspect_mask))
}

#[inline(always)]
fn get_texel_write_fn(img: &DescriptorImageBinding) -> TexelWriteFn {
    img.write_texel_fn
        .unwrap_or_else(|| resolve_texel_write_fn(img.format))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn read_texel_with_fn_sample(
    img: &DescriptorImageBinding,
    read_fn: TexelReadFn,
    is_int: bool,
    mip: u32,
    layer: u32,
    sample: u32,
    x: i32,
    y: i32,
    z: i32,
) -> [f32; 4] {
    if img.layout_kind != IMG_LAYOUT_LINEAR {
        return read_special_layout_texel(img, is_int, mip, layer, x, y, z);
    }
    if (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) != 0
        && sample == 0
        && z == 0
        && img.samples <= 1
        && SharedCachePool::is_tex_cache_enabled()
    {
        if let Some(v) = read_uncached_texel_cached(img, read_fn, is_int, mip, layer, x, y) {
            return v;
        }
    }
    let Some(off) = texel_byte_offset_sample(img, mip, layer, sample, x, y, z) else {
        return if is_int {
            [0.0, 0.0, 0.0, f32::from_bits(1)]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };
    };
    let raw = read_fn(img.ptr.add(off));
    apply_swizzle(raw, img.swizzle, is_int)
}

/// Slow-path fallback texel read routed through the shared 64 KiB 2D RO texture tile cache
/// for non-RGBA8 / border-clamped / unnormalized / mipmapped uncached external images.
#[cold]
#[inline(never)]
unsafe fn read_uncached_texel_cached(
    img: &DescriptorImageBinding,
    read_fn: TexelReadFn,
    is_int: bool,
    mip: u32,
    layer: u32,
    x: i32,
    y: i32,
) -> Option<[f32; 4]> {
    if img.ptr.is_null() {
        return None;
    }
    let (w_shift, h_shift) = tex_tile_shifts_for_bpp(img.bpp)?;
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip);
    let mh = mip_dim(img.height, abs_mip);
    if x < 0 || y < 0 || (x as u32) >= mw || (y as u32) >= mh {
        return Some(if is_int {
            [0.0, 0.0, 0.0, f32::from_bits(1)]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        });
    }
    let abs_layer = img.base_layer.saturating_add(layer);
    let slice_off = (abs_layer as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]);
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let bpp_usize = img.bpp as usize;
    let min_bytes = ((mh as usize).saturating_sub(1))
        .saturating_mul(stride)
        .saturating_add((mw as usize).saturating_mul(bpp_usize));
    if stride < (mw as usize).saturating_mul(bpp_usize)
        || slice_off.saturating_add(min_bytes as u64) > img.size
    {
        return None;
    }
    let slice_base = img.ptr.add(slice_off as usize) as *const u8;
    let tx = (x as u32) >> w_shift;
    let ty = (y as u32) >> h_shift;
    let pin = SharedCachePool::global()
        .lookup_or_fill_tile(slice_base, mw, mh, stride, img.bpp, tx, ty)?;
    let lx = (x as u32) & ((1u32 << w_shift) - 1);
    let ly = (y as u32) & ((1u32 << h_shift) - 1);
    let local_off = (((ly << w_shift) + lx) as usize) * bpp_usize;
    let raw = read_fn(pin.ptr.add(local_off));
    Some(apply_swizzle(raw, img.swizzle, is_int))
}

#[cold]
#[inline(never)]
unsafe fn read_special_layout_texel(
    img: &DescriptorImageBinding,
    is_int: bool,
    mip: u32,
    layer: u32,
    x: i32,
    y: i32,
    z: i32,
) -> [f32; 4] {
    if img.ptr.is_null() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32) as usize;
    let mw = mip_dim(img.width, abs_mip as u32) as i32;
    let mh = mip_dim(img.height, abs_mip as u32) as i32;
    let md = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
        mip_dim(img.depth, abs_mip as u32) as i32
    } else {
        1
    };
    if x < 0 || y < 0 || z < 0 || x >= mw || y >= mh || z >= md {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let bw = (img.block_w as u32).max(1);
    let bh = (img.block_h as u32).max(1);
    let bx = (x as u32) / bw;
    let by = (y as u32) / bh;
    let lx = (x as u32) % bw;
    let ly = (y as u32) % bh;
    let stride = img.mip_strides[abs_mip] as u64;
    let blocks_y = (mh as u32).div_ceil(bh) as u64;
    let slice_off = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
        (z as u64).saturating_mul(blocks_y).saturating_mul(stride)
    } else {
        ((img.base_layer + layer) as u64).saturating_mul(img.layer_stride)
    };
    let block_bytes = img.bpp as u64;
    let off = slice_off
        .saturating_add(img.mip_offsets[abs_mip])
        .saturating_add((by as u64).saturating_mul(stride))
        .saturating_add((bx as u64).saturating_mul(block_bytes));
    if off.saturating_add(block_bytes) > img.size {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let ptr = img.ptr.add(off as usize);
    let raw = match img.layout_kind {
        IMG_LAYOUT_ETC2_EAC => crate::etc2::decode_etc2_eac_texel(img.format, ptr, lx, ly),
        IMG_LAYOUT_ASTC_LDR => crate::astc::decode_astc_ldr_texel(img.format, ptr, lx, ly),
        IMG_LAYOUT_YCBCR_PACKED422 => {
            if img.format == crate::ycbcr::VK_FORMAT_G8B8G8R8_422_UNORM {
                let g = if lx == 0 { *ptr } else { *ptr.add(2) };
                [(*ptr.add(3)) as f32 / 255.0, g as f32 / 255.0, (*ptr.add(1)) as f32 / 255.0, 1.0]
            } else {
                let g = if lx == 0 { *ptr.add(1) } else { *ptr.add(3) };
                [(*ptr.add(2)) as f32 / 255.0, g as f32 / 255.0, (*ptr) as f32 / 255.0, 1.0]
            }
        }
        _ => [0.0, 0.0, 0.0, 1.0],
    };
    apply_swizzle(raw, img.swizzle, is_int)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn write_texel_with_fn_sample(
    img: &DescriptorImageBinding,
    write_fn: TexelWriteFn,
    mip: u32,
    layer: u32,
    sample: u32,
    x: i32,
    y: i32,
    z: i32,
    rgba: [f32; 4],
) {
    let Some(off) = texel_byte_offset_sample(img, mip, layer, sample, x, y, z) else {
        return;
    };
    write_fn(img.ptr.add(off), rgba);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn read_texel_with_fn(
    img: &DescriptorImageBinding,
    read_fn: TexelReadFn,
    is_int: bool,
    mip: u32,
    layer: u32,
    x: i32,
    y: i32,
    z: i32,
) -> [f32; 4] {
    read_texel_with_fn_sample(img, read_fn, is_int, mip, layer, 0, x, y, z)
}

#[inline(always)]
fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    i - ((x < (i as f32)) as i32)
}

#[inline(always)]
fn fast_ceil_i32(x: f32) -> i32 {
    let i = x as i32;
    i + ((x > (i as f32)) as i32)
}

/// Fast IEEE-754 `log2(x)` for positive `x` (max error < 1e-4, ~6 cycles, zero libm FFI).
#[inline(always)]
fn fast_log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32 - 127) as f32;
    let t = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000) - 1.0;
    exp + t * (1.4384189 + t * (-0.6771900 + t * (0.3218538 - 0.0830827 * t)))
}

/// Fast wrap for `REPEAT` (power-of-two bitmask fast path) and `CLAMP_TO_EDGE` (returns `i32` in `0..size`).
#[inline(always)]
fn wrap_fast_2d(c: i32, size: i32, is_pow2: bool, mode: u32) -> i32 {
    if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT {
        if is_pow2 {
            c & (size - 1)
        } else {
            c.rem_euclid(size)
        }
    } else if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
        c.clamp(0, size - 1)
    } else {
        wrap_texel_coord(c, size, mode).unwrap_or(0)
    }
}

/// Fast single-pixel RGBA8/BGRA8 bilinear/nearest fetch from pre-resolved mip pointer.
/// Uses baseline SSE2 on x86_64 to unpack and blend all 4 channels in parallel.
#[inline(always)]
unsafe fn sample_rgba8_prepared<const BGRA: bool>(
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    pow2_w: bool,
    pow2_h: bool,
    addr_u: u32,
    addr_v: u32,
    u: f32,
    v: f32,
    linear: bool,
) -> [f32; 4] {
    let fu = u * (mw as f32);
    let fv = v * (mh as f32);
    const INV255: f32 = 1.0 / 255.0;

    if !linear {
        let x = wrap_fast_2d(fast_floor_i32(fu), mw, pow2_w, addr_u);
        let y = wrap_fast_2d(fast_floor_i32(fv), mh, pow2_h, addr_v);
        let p = core::ptr::read_unaligned(
            base_ptr.add((y as usize) * stride + (x as usize) * 4) as *const u32,
        );
        return if BGRA {
            [
                ((p >> 16) & 0xFF) as f32 * INV255,
                ((p >> 8) & 0xFF) as f32 * INV255,
                (p & 0xFF) as f32 * INV255,
                (p >> 24) as f32 * INV255,
            ]
        } else {
            [
                (p & 0xFF) as f32 * INV255,
                ((p >> 8) & 0xFF) as f32 * INV255,
                ((p >> 16) & 0xFF) as f32 * INV255,
                (p >> 24) as f32 * INV255,
            ]
        };
    }

    let su = fu - 0.5;
    let sv = fv - 0.5;
    let x0_raw = fast_floor_i32(su);
    let y0_raw = fast_floor_i32(sv);
    let fx = su - (x0_raw as f32);
    let fy = sv - (y0_raw as f32);
    let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, addr_u);
    let x1 = wrap_fast_2d(x0_raw + 1, mw, pow2_w, addr_u);
    let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, addr_v);
    let y1 = wrap_fast_2d(y0_raw + 1, mh, pow2_h, addr_v);

    let row0 = base_ptr.add((y0 as usize) * stride);
    let row1 = base_ptr.add((y1 as usize) * stride);
    let p00 = core::ptr::read_unaligned(row0.add((x0 as usize) * 4) as *const u32);
    let p10 = core::ptr::read_unaligned(row0.add((x1 as usize) * 4) as *const u32);
    let p01 = core::ptr::read_unaligned(row1.add((x0 as usize) * 4) as *const u32);
    let p11 = core::ptr::read_unaligned(row1.add((x1 as usize) * 4) as *const u32);

    let w00 = (1.0 - fx) * (1.0 - fy) * INV255;
    let w10 = fx * (1.0 - fy) * INV255;
    let w01 = (1.0 - fx) * fy * INV255;
    let w11 = fx * fy * INV255;

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        #[inline(always)]
        unsafe fn unpack_u32_ps(p: u32, zero: __m128i) -> __m128 {
            let v = _mm_cvtsi32_si128(p as i32);
            let v16 = _mm_unpacklo_epi8(v, zero);
            let v32 = _mm_unpacklo_epi16(v16, zero);
            _mm_cvtepi32_ps(v32)
        }
        let c00 = unpack_u32_ps(p00, zero);
        let c10 = unpack_u32_ps(p10, zero);
        let c01 = unpack_u32_ps(p01, zero);
        let c11 = unpack_u32_ps(p11, zero);
        let top = _mm_add_ps(_mm_mul_ps(c00, _mm_set1_ps(w00)), _mm_mul_ps(c10, _mm_set1_ps(w10)));
        let bot = _mm_add_ps(_mm_mul_ps(c01, _mm_set1_ps(w01)), _mm_mul_ps(c11, _mm_set1_ps(w11)));
        let sum = _mm_add_ps(top, bot);
        let mut out = [0.0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), sum);
        if BGRA {
            [out[2], out[1], out[0], out[3]]
        } else {
            out
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        #[inline(always)]
        unsafe fn unpack_u32_f32(p: u32) -> float32x4_t {
            let v8 = vreinterpret_u8_u32(vdup_n_u32(p));
            let v16 = vget_low_u16(vmovl_u8(v8));
            vcvtq_f32_u32(vmovl_u16(v16))
        }
        let c00 = unpack_u32_f32(p00);
        let c10 = unpack_u32_f32(p10);
        let c01 = unpack_u32_f32(p01);
        let c11 = unpack_u32_f32(p11);
        let top = vfmaq_n_f32(vmulq_n_f32(c00, w00), c10, w10);
        let bot = vfmaq_n_f32(vmulq_n_f32(c01, w01), c11, w11);
        let sum = vaddq_f32(top, bot);
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), sum);
        if BGRA {
            [out[2], out[1], out[0], out[3]]
        } else {
            out
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        #[inline(always)]
        fn unpack_scalar<const BGRA: bool>(p: u32) -> [f32; 4] {
            if BGRA {
                [((p >> 16) & 0xFF) as f32, ((p >> 8) & 0xFF) as f32, (p & 0xFF) as f32, (p >> 24) as f32]
            } else {
                [(p & 0xFF) as f32, ((p >> 8) & 0xFF) as f32, ((p >> 16) & 0xFF) as f32, (p >> 24) as f32]
            }
        }
        let c00 = unpack_scalar::<BGRA>(p00);
        let c10 = unpack_scalar::<BGRA>(p10);
        let c01 = unpack_scalar::<BGRA>(p01);
        let c11 = unpack_scalar::<BGRA>(p11);
        [
            c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
            c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
            c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
            c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
        ]
    }
}

/// Runtime-cached AVX2+FMA capability flag (1 relaxed load on hot path).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx2_fma() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    STATE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx2_fma_f16c() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    let ok = std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c");
    STATE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

/// True 4-lane SIMD SoA RGBA8/BGRA8 (UNORM & SRGB) quad level sampler (AVX2 + FMA).
/// Computes all 4 lanes' wrapped coordinates, fractional weights, and 4-channel bilinear
/// blend directly in SoA `[R0..R3, G0..G3, B0..B3, A0..A3]` layout with zero transpose!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sample_quad_rgba8_soa_avx2<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    addr_u: u32,
    addr_v: u32,
    u: &[f32; 4],
    v: &[f32; 4],
) -> [[f32; 4]; 4] {
    use core::arch::x86_64::*;

    const INV255: f32 = 1.0 / 255.0;
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let uv = _mm_loadu_ps(u.as_ptr());
    let vv = _mm_loadu_ps(v.as_ptr());
    let fu = _mm_mul_ps(uv, _mm_set1_ps(mw as f32));
    let fv = _mm_mul_ps(vv, _mm_set1_ps(mh as f32));

    let zero_i = _mm_setzero_si128();
    let max_w_i = _mm_set1_epi32(mw - 1);
    let max_h_i = _mm_set1_epi32(mh - 1);

    #[inline(always)]
    unsafe fn wrap_vec4(
        c: __m128i,
        size: i32,
        pow2: bool,
        mode: u32,
        zero_i: __m128i,
        max_i: __m128i,
    ) -> [i32; 4] {
        let mut out = [0i32; 4];
        if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT && pow2 {
            _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, _mm_and_si128(c, max_i));
        } else if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
            let clamped = _mm_min_epi32(_mm_max_epi32(c, zero_i), max_i);
            _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, clamped);
        } else {
            let mut raw = [0i32; 4];
            _mm_storeu_si128(raw.as_mut_ptr() as *mut __m128i, c);
            for l in 0..4 {
                out[l] = wrap_fast_2d(raw[l], size, pow2, mode);
            }
        }
        out
    }

    if !LINEAR {
        let ix = wrap_vec4(
            _mm_cvttps_epi32(_mm_floor_ps(fu)),
            mw,
            pow2_w,
            addr_u,
            zero_i,
            max_w_i,
        );
        let iy = wrap_vec4(
            _mm_cvttps_epi32(_mm_floor_ps(fv)),
            mh,
            pow2_h,
            addr_v,
            zero_i,
            max_h_i,
        );
        let p0 = core::ptr::read_unaligned(
            base_ptr.add((iy[0] as usize) * stride + (ix[0] as usize) * 4) as *const u32,
        );
        let p1 = core::ptr::read_unaligned(
            base_ptr.add((iy[1] as usize) * stride + (ix[1] as usize) * 4) as *const u32,
        );
        let p2 = core::ptr::read_unaligned(
            base_ptr.add((iy[2] as usize) * stride + (ix[2] as usize) * 4) as *const u32,
        );
        let p3 = core::ptr::read_unaligned(
            base_ptr.add((iy[3] as usize) * stride + (ix[3] as usize) * 4) as *const u32,
        );
        if SRGB {
            let ps = [p0, p1, p2, p3];
            let mut out = [[0.0f32; 4]; 4];
            for l in 0..4 {
                let p = ps[l];
                let b0 = (p & 0xFF) as usize;
                let b1 = ((p >> 8) & 0xFF) as usize;
                let b2 = ((p >> 16) & 0xFF) as usize;
                let b3 = (p >> 24) as f32 * INV255;
                if BGRA {
                    out[0][l] = SRGB_TO_LINEAR_TABLE[b2];
                    out[1][l] = SRGB_TO_LINEAR_TABLE[b1];
                    out[2][l] = SRGB_TO_LINEAR_TABLE[b0];
                    out[3][l] = b3;
                } else {
                    out[0][l] = SRGB_TO_LINEAR_TABLE[b0];
                    out[1][l] = SRGB_TO_LINEAR_TABLE[b1];
                    out[2][l] = SRGB_TO_LINEAR_TABLE[b2];
                    out[3][l] = b3;
                }
            }
            return out;
        }
        let pv = _mm_set_epi32(p3 as i32, p2 as i32, p1 as i32, p0 as i32);
        let ff = _mm_set1_epi32(0xFF);
        let inv = _mm_set1_ps(INV255);
        let c0 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(pv, ff)), inv);
        let c1 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(pv, 8), ff)), inv);
        let c2 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(pv, 16), ff)), inv);
        let c3 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32(pv, 24)), inv);
        let mut out = [[0.0f32; 4]; 4];
        if BGRA {
            _mm_storeu_ps(out[0].as_mut_ptr(), c2);
            _mm_storeu_ps(out[1].as_mut_ptr(), c1);
            _mm_storeu_ps(out[2].as_mut_ptr(), c0);
            _mm_storeu_ps(out[3].as_mut_ptr(), c3);
        } else {
            _mm_storeu_ps(out[0].as_mut_ptr(), c0);
            _mm_storeu_ps(out[1].as_mut_ptr(), c1);
            _mm_storeu_ps(out[2].as_mut_ptr(), c2);
            _mm_storeu_ps(out[3].as_mut_ptr(), c3);
        }
        return out;
    }

    // Vectorized 4-lane bilinear coordinate & weight calculation!
    let half = _mm_set1_ps(0.5);
    let one = _mm_set1_ps(1.0);
    let one_i = _mm_set1_epi32(1);
    let su = _mm_sub_ps(fu, half);
    let sv = _mm_sub_ps(fv, half);
    let flu = _mm_floor_ps(su);
    let flv = _mm_floor_ps(sv);
    let fx = _mm_sub_ps(su, flu);
    let fy = _mm_sub_ps(sv, flv);
    let ifx = _mm_sub_ps(one, fx);
    let ify = _mm_sub_ps(one, fy);

    let x0_raw = _mm_cvttps_epi32(flu);
    let y0_raw = _mm_cvttps_epi32(flv);
    let x1_raw = _mm_add_epi32(x0_raw, one_i);
    let y1_raw = _mm_add_epi32(y0_raw, one_i);

    let x0 = wrap_vec4(x0_raw, mw, pow2_w, addr_u, zero_i, max_w_i);
    let x1 = wrap_vec4(x1_raw, mw, pow2_w, addr_u, zero_i, max_w_i);
    let y0 = wrap_vec4(y0_raw, mh, pow2_h, addr_v, zero_i, max_h_i);
    let y1 = wrap_vec4(y1_raw, mh, pow2_h, addr_v, zero_i, max_h_i);

    let mut p00 = [0u32; 4];
    let mut p10 = [0u32; 4];
    let mut p01 = [0u32; 4];
    let mut p11 = [0u32; 4];
    for l in 0..4 {
        let r0 = base_ptr.add((y0[l] as usize) * stride);
        let r1 = base_ptr.add((y1[l] as usize) * stride);
        let xo0 = (x0[l] as usize) * 4;
        let xo1 = (x1[l] as usize) * 4;
        p00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
        p10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
        p01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
        p11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
    }

    let w00_raw = _mm_mul_ps(ifx, ify);
    let w10_raw = _mm_mul_ps(fx, ify);
    let w01_raw = _mm_mul_ps(ifx, fy);
    let w11_raw = _mm_mul_ps(fx, fy);
    let inv = _mm_set1_ps(INV255);

    if SRGB {
        #[inline(always)]
        unsafe fn srgb_ch4(ps: &[u32; 4], shift: u32) -> __m128 {
            _mm_set_ps(
                SRGB_TO_LINEAR_TABLE[((ps[3] >> shift) & 0xFF) as usize],
                SRGB_TO_LINEAR_TABLE[((ps[2] >> shift) & 0xFF) as usize],
                SRGB_TO_LINEAR_TABLE[((ps[1] >> shift) & 0xFF) as usize],
                SRGB_TO_LINEAR_TABLE[((ps[0] >> shift) & 0xFF) as usize],
            )
        }
        let (r_sh, b_sh) = if BGRA { (16u32, 0u32) } else { (0u32, 16u32) };
        let r = _mm_fmadd_ps(
            srgb_ch4(&p00, r_sh),
            w00_raw,
            _mm_fmadd_ps(
                srgb_ch4(&p10, r_sh),
                w10_raw,
                _mm_fmadd_ps(srgb_ch4(&p01, r_sh), w01_raw, _mm_mul_ps(srgb_ch4(&p11, r_sh), w11_raw)),
            ),
        );
        let g = _mm_fmadd_ps(
            srgb_ch4(&p00, 8),
            w00_raw,
            _mm_fmadd_ps(
                srgb_ch4(&p10, 8),
                w10_raw,
                _mm_fmadd_ps(srgb_ch4(&p01, 8), w01_raw, _mm_mul_ps(srgb_ch4(&p11, 8), w11_raw)),
            ),
        );
        let b = _mm_fmadd_ps(
            srgb_ch4(&p00, b_sh),
            w00_raw,
            _mm_fmadd_ps(
                srgb_ch4(&p10, b_sh),
                w10_raw,
                _mm_fmadd_ps(srgb_ch4(&p01, b_sh), w01_raw, _mm_mul_ps(srgb_ch4(&p11, b_sh), w11_raw)),
            ),
        );
        // Alpha is always linear UNORM8!
        let p00_v = _mm_loadu_si128(p00.as_ptr() as *const __m128i);
        let p10_v = _mm_loadu_si128(p10.as_ptr() as *const __m128i);
        let p01_v = _mm_loadu_si128(p01.as_ptr() as *const __m128i);
        let p11_v = _mm_loadu_si128(p11.as_ptr() as *const __m128i);
        let a = _mm_mul_ps(
            _mm_fmadd_ps(
                _mm_cvtepi32_ps(_mm_srli_epi32(p00_v, 24)),
                w00_raw,
                _mm_fmadd_ps(
                    _mm_cvtepi32_ps(_mm_srli_epi32(p10_v, 24)),
                    w10_raw,
                    _mm_fmadd_ps(
                        _mm_cvtepi32_ps(_mm_srli_epi32(p01_v, 24)),
                        w01_raw,
                        _mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32(p11_v, 24)), w11_raw),
                    ),
                ),
            ),
            inv,
        );
        let mut out = [[0.0f32; 4]; 4];
        _mm_storeu_ps(out[0].as_mut_ptr(), r);
        _mm_storeu_ps(out[1].as_mut_ptr(), g);
        _mm_storeu_ps(out[2].as_mut_ptr(), b);
        _mm_storeu_ps(out[3].as_mut_ptr(), a);
        return out;
    }

    let w00 = _mm_mul_ps(w00_raw, inv);
    let w10 = _mm_mul_ps(w10_raw, inv);
    let w01 = _mm_mul_ps(w01_raw, inv);
    let w11 = _mm_mul_ps(w11_raw, inv);

    let p00_v = _mm_loadu_si128(p00.as_ptr() as *const __m128i);
    let p10_v = _mm_loadu_si128(p10.as_ptr() as *const __m128i);
    let p01_v = _mm_loadu_si128(p01.as_ptr() as *const __m128i);
    let p11_v = _mm_loadu_si128(p11.as_ptr() as *const __m128i);
    let ff = _mm_set1_epi32(0xFF);

    let c0 = _mm_fmadd_ps(
        _mm_cvtepi32_ps(_mm_and_si128(p00_v, ff)),
        w00,
        _mm_fmadd_ps(
            _mm_cvtepi32_ps(_mm_and_si128(p10_v, ff)),
            w10,
            _mm_fmadd_ps(
                _mm_cvtepi32_ps(_mm_and_si128(p01_v, ff)),
                w01,
                _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(p11_v, ff)), w11),
            ),
        ),
    );
    let c1 = _mm_fmadd_ps(
        _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p00_v, 8), ff)),
        w00,
        _mm_fmadd_ps(
            _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p10_v, 8), ff)),
            w10,
            _mm_fmadd_ps(
                _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p01_v, 8), ff)),
                w01,
                _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p11_v, 8), ff)), w11),
            ),
        ),
    );
    let c2 = _mm_fmadd_ps(
        _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p00_v, 16), ff)),
        w00,
        _mm_fmadd_ps(
            _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p10_v, 16), ff)),
            w10,
            _mm_fmadd_ps(
                _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p01_v, 16), ff)),
                w01,
                _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p11_v, 16), ff)), w11),
            ),
        ),
    );
    let c3 = _mm_fmadd_ps(
        _mm_cvtepi32_ps(_mm_srli_epi32(p00_v, 24)),
        w00,
        _mm_fmadd_ps(
            _mm_cvtepi32_ps(_mm_srli_epi32(p10_v, 24)),
            w10,
            _mm_fmadd_ps(
                _mm_cvtepi32_ps(_mm_srli_epi32(p01_v, 24)),
                w01,
                _mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32(p11_v, 24)), w11),
            ),
        ),
    );
    let mut out = [[0.0f32; 4]; 4];
    if BGRA {
        _mm_storeu_ps(out[0].as_mut_ptr(), c2);
        _mm_storeu_ps(out[1].as_mut_ptr(), c1);
        _mm_storeu_ps(out[2].as_mut_ptr(), c0);
        _mm_storeu_ps(out[3].as_mut_ptr(), c3);
    } else {
        _mm_storeu_ps(out[0].as_mut_ptr(), c0);
        _mm_storeu_ps(out[1].as_mut_ptr(), c1);
        _mm_storeu_ps(out[2].as_mut_ptr(), c2);
        _mm_storeu_ps(out[3].as_mut_ptr(), c3);
    }
    out
}

/// True 4-lane SIMD SoA RGBA8/BGRA8 (UNORM & SRGB) quad level sampler (ARMv8.0-A NEON).
/// Computes all 4 lanes' wrapped coordinates, fractional weights, and 4-channel bilinear
/// blend directly in SoA `[R0..R3, G0..G3, B0..B3, A0..A3]` layout with zero transpose.
#[cfg(target_arch = "aarch64")]
unsafe fn sample_quad_rgba8_soa_neon<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    addr_u: u32,
    addr_v: u32,
    u: &[f32; 4],
    v: &[f32; 4],
) -> [[f32; 4]; 4] {
    use core::arch::aarch64::*;

    const INV255: f32 = 1.0 / 255.0;
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let uv = vld1q_f32(u.as_ptr());
    let vv = vld1q_f32(v.as_ptr());
    let fu = vmulq_n_f32(uv, mw as f32);
    let fv = vmulq_n_f32(vv, mh as f32);

    let zero_i = vdupq_n_s32(0);
    let max_w_i = vdupq_n_s32(mw - 1);
    let max_h_i = vdupq_n_s32(mh - 1);

    #[inline(always)]
    unsafe fn wrap_vec4(
        c: int32x4_t,
        size: i32,
        pow2: bool,
        mode: u32,
        zero_i: int32x4_t,
        max_i: int32x4_t,
    ) -> [i32; 4] {
        let mut out = [0i32; 4];
        if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT && pow2 {
            vst1q_s32(out.as_mut_ptr(), vandq_s32(c, max_i));
        } else if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
            let clamped = vminq_s32(vmaxq_s32(c, zero_i), max_i);
            vst1q_s32(out.as_mut_ptr(), clamped);
        } else {
            let mut raw = [0i32; 4];
            vst1q_s32(raw.as_mut_ptr(), c);
            for l in 0..4 {
                out[l] = wrap_fast_2d(raw[l], size, pow2, mode);
            }
        }
        out
    }

    if !LINEAR {
        let ix = wrap_vec4(
            vcvtq_s32_f32(vrndmq_f32(fu)),
            mw,
            pow2_w,
            addr_u,
            zero_i,
            max_w_i,
        );
        let iy = wrap_vec4(
            vcvtq_s32_f32(vrndmq_f32(fv)),
            mh,
            pow2_h,
            addr_v,
            zero_i,
            max_h_i,
        );
        let ps = [
            core::ptr::read_unaligned(
                base_ptr.add((iy[0] as usize) * stride + (ix[0] as usize) * 4) as *const u32,
            ),
            core::ptr::read_unaligned(
                base_ptr.add((iy[1] as usize) * stride + (ix[1] as usize) * 4) as *const u32,
            ),
            core::ptr::read_unaligned(
                base_ptr.add((iy[2] as usize) * stride + (ix[2] as usize) * 4) as *const u32,
            ),
            core::ptr::read_unaligned(
                base_ptr.add((iy[3] as usize) * stride + (ix[3] as usize) * 4) as *const u32,
            ),
        ];
        if SRGB {
            let mut out = [[0.0f32; 4]; 4];
            for l in 0..4 {
                let p = ps[l];
                let b0 = (p & 0xFF) as usize;
                let b1 = ((p >> 8) & 0xFF) as usize;
                let b2 = ((p >> 16) & 0xFF) as usize;
                let b3 = (p >> 24) as f32 * INV255;
                if BGRA {
                    out[0][l] = SRGB_TO_LINEAR_TABLE[b2];
                    out[1][l] = SRGB_TO_LINEAR_TABLE[b1];
                    out[2][l] = SRGB_TO_LINEAR_TABLE[b0];
                    out[3][l] = b3;
                } else {
                    out[0][l] = SRGB_TO_LINEAR_TABLE[b0];
                    out[1][l] = SRGB_TO_LINEAR_TABLE[b1];
                    out[2][l] = SRGB_TO_LINEAR_TABLE[b2];
                    out[3][l] = b3;
                }
            }
            return out;
        }
        let pv = vld1q_u32(ps.as_ptr());
        let ff = vdupq_n_u32(0xFF);
        let c0 = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(pv, ff)), INV255);
        let c1 = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<8>(pv), ff)), INV255);
        let c2 = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<16>(pv), ff)), INV255);
        let c3 = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(pv)), INV255);
        let mut out = [[0.0f32; 4]; 4];
        if BGRA {
            vst1q_f32(out[0].as_mut_ptr(), c2);
            vst1q_f32(out[1].as_mut_ptr(), c1);
            vst1q_f32(out[2].as_mut_ptr(), c0);
            vst1q_f32(out[3].as_mut_ptr(), c3);
        } else {
            vst1q_f32(out[0].as_mut_ptr(), c0);
            vst1q_f32(out[1].as_mut_ptr(), c1);
            vst1q_f32(out[2].as_mut_ptr(), c2);
            vst1q_f32(out[3].as_mut_ptr(), c3);
        }
        return out;
    }

    let half = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);
    let one_i = vdupq_n_s32(1);
    let su = vsubq_f32(fu, half);
    let sv = vsubq_f32(fv, half);
    let flu = vrndmq_f32(su);
    let flv = vrndmq_f32(sv);
    let fx = vsubq_f32(su, flu);
    let fy = vsubq_f32(sv, flv);
    let ifx = vsubq_f32(one, fx);
    let ify = vsubq_f32(one, fy);

    let x0_raw = vcvtq_s32_f32(flu);
    let y0_raw = vcvtq_s32_f32(flv);
    let x1_raw = vaddq_s32(x0_raw, one_i);
    let y1_raw = vaddq_s32(y0_raw, one_i);

    let x0 = wrap_vec4(x0_raw, mw, pow2_w, addr_u, zero_i, max_w_i);
    let x1 = wrap_vec4(x1_raw, mw, pow2_w, addr_u, zero_i, max_w_i);
    let y0 = wrap_vec4(y0_raw, mh, pow2_h, addr_v, zero_i, max_h_i);
    let y1 = wrap_vec4(y1_raw, mh, pow2_h, addr_v, zero_i, max_h_i);

    let mut p00 = [0u32; 4];
    let mut p10 = [0u32; 4];
    let mut p01 = [0u32; 4];
    let mut p11 = [0u32; 4];
    for l in 0..4 {
        let r0 = base_ptr.add((y0[l] as usize) * stride);
        let r1 = base_ptr.add((y1[l] as usize) * stride);
        let xo0 = (x0[l] as usize) * 4;
        let xo1 = (x1[l] as usize) * 4;
        p00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
        p10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
        p01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
        p11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
    }

    let w00_raw = vmulq_f32(ifx, ify);
    let w10_raw = vmulq_f32(fx, ify);
    let w01_raw = vmulq_f32(ifx, fy);
    let w11_raw = vmulq_f32(fx, fy);

    if SRGB {
        #[inline(always)]
        unsafe fn srgb_ch4_lut(ps: &[u32; 4], shift: u32) -> float32x4_t {
            let arr = [
                SRGB_TO_LINEAR_TABLE[((ps[0] >> shift) & 0xFF) as usize],
                SRGB_TO_LINEAR_TABLE[((ps[1] >> shift) & 0xFF) as usize],
                SRGB_TO_LINEAR_TABLE[((ps[2] >> shift) & 0xFF) as usize],
                SRGB_TO_LINEAR_TABLE[((ps[3] >> shift) & 0xFF) as usize],
            ];
            vld1q_f32(arr.as_ptr())
        }
        let (r_sh, b_sh) = if BGRA { (16u32, 0u32) } else { (0u32, 16u32) };
        let r = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vmulq_f32(srgb_ch4_lut(&p11, r_sh), w11_raw),
                    srgb_ch4_lut(&p01, r_sh),
                    w01_raw,
                ),
                srgb_ch4_lut(&p10, r_sh),
                w10_raw,
            ),
            srgb_ch4_lut(&p00, r_sh),
            w00_raw,
        );
        let g = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vmulq_f32(srgb_ch4_lut(&p11, 8), w11_raw),
                    srgb_ch4_lut(&p01, 8),
                    w01_raw,
                ),
                srgb_ch4_lut(&p10, 8),
                w10_raw,
            ),
            srgb_ch4_lut(&p00, 8),
            w00_raw,
        );
        let b = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vmulq_f32(srgb_ch4_lut(&p11, b_sh), w11_raw),
                    srgb_ch4_lut(&p01, b_sh),
                    w01_raw,
                ),
                srgb_ch4_lut(&p10, b_sh),
                w10_raw,
            ),
            srgb_ch4_lut(&p00, b_sh),
            w00_raw,
        );
        let p00_v = vld1q_u32(p00.as_ptr());
        let p10_v = vld1q_u32(p10.as_ptr());
        let p01_v = vld1q_u32(p01.as_ptr());
        let p11_v = vld1q_u32(p11.as_ptr());
        let a = vmulq_n_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(
                        vmulq_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(p11_v)), w11_raw),
                        vcvtq_f32_u32(vshrq_n_u32::<24>(p01_v)),
                        w01_raw,
                    ),
                    vcvtq_f32_u32(vshrq_n_u32::<24>(p10_v)),
                    w10_raw,
                ),
                vcvtq_f32_u32(vshrq_n_u32::<24>(p00_v)),
                w00_raw,
            ),
            INV255,
        );
        let mut out = [[0.0f32; 4]; 4];
        vst1q_f32(out[0].as_mut_ptr(), r);
        vst1q_f32(out[1].as_mut_ptr(), g);
        vst1q_f32(out[2].as_mut_ptr(), b);
        vst1q_f32(out[3].as_mut_ptr(), a);
        return out;
    }

    let w00 = vmulq_n_f32(w00_raw, INV255);
    let w10 = vmulq_n_f32(w10_raw, INV255);
    let w01 = vmulq_n_f32(w01_raw, INV255);
    let w11 = vmulq_n_f32(w11_raw, INV255);

    let p00_v = vld1q_u32(p00.as_ptr());
    let p10_v = vld1q_u32(p10.as_ptr());
    let p01_v = vld1q_u32(p01.as_ptr());
    let p11_v = vld1q_u32(p11.as_ptr());
    let ff = vdupq_n_u32(0xFF);

    let c0 = vfmaq_f32(
        vfmaq_f32(
            vfmaq_f32(
                vmulq_f32(vcvtq_f32_u32(vandq_u32(p11_v, ff)), w11),
                vcvtq_f32_u32(vandq_u32(p01_v, ff)),
                w01,
            ),
            vcvtq_f32_u32(vandq_u32(p10_v, ff)),
            w10,
        ),
        vcvtq_f32_u32(vandq_u32(p00_v, ff)),
        w00,
    );
    let c1 = vfmaq_f32(
        vfmaq_f32(
            vfmaq_f32(
                vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<8>(p11_v), ff)), w11),
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<8>(p01_v), ff)),
                w01,
            ),
            vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<8>(p10_v), ff)),
            w10,
        ),
        vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<8>(p00_v), ff)),
        w00,
    );
    let c2 = vfmaq_f32(
        vfmaq_f32(
            vfmaq_f32(
                vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<16>(p11_v), ff)), w11),
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<16>(p01_v), ff)),
                w01,
            ),
            vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<16>(p10_v), ff)),
            w10,
        ),
        vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<16>(p00_v), ff)),
        w00,
    );
    let c3 = vfmaq_f32(
        vfmaq_f32(
            vfmaq_f32(
                vmulq_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(p11_v)), w11),
                vcvtq_f32_u32(vshrq_n_u32::<24>(p01_v)),
                w01,
            ),
            vcvtq_f32_u32(vshrq_n_u32::<24>(p10_v)),
            w10,
        ),
        vcvtq_f32_u32(vshrq_n_u32::<24>(p00_v)),
        w00,
    );
    let mut out = [[0.0f32; 4]; 4];
    if BGRA {
        vst1q_f32(out[0].as_mut_ptr(), c2);
        vst1q_f32(out[1].as_mut_ptr(), c1);
        vst1q_f32(out[2].as_mut_ptr(), c0);
        vst1q_f32(out[3].as_mut_ptr(), c3);
    } else {
        vst1q_f32(out[0].as_mut_ptr(), c0);
        vst1q_f32(out[1].as_mut_ptr(), c1);
        vst1q_f32(out[2].as_mut_ptr(), c2);
        vst1q_f32(out[3].as_mut_ptr(), c3);
    }
    out
}

/// Quad-hoisted 2D/Cube-face level fetch returning SoA `[[f32; 4]; 4]` (`[R4, G4, B4, A4]`).
#[inline(always)]
unsafe fn sample_quad_rgba8_level_soa<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: &[f32; 4],
    v: &[f32; 4],
    linear: bool,
) -> [[f32; 4]; 4] {
    if (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) != 0 && SharedCachePool::is_tex_cache_enabled() {
        return sample_quad_rgba8_cached_soa::<BGRA, SRGB>(img, samp, mip, layer, u, v, linear);
    }
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let base_off = ((img.base_layer + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
    let base_ptr = img.ptr.add(base_off);
    let au = samp.address_u;
    let av = samp.address_v;

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return if linear {
                sample_quad_rgba8_soa_avx2::<BGRA, SRGB, true>(base_ptr, mw, mh, stride, au, av, u, v)
            } else {
                sample_quad_rgba8_soa_avx2::<BGRA, SRGB, false>(base_ptr, mw, mh, stride, au, av, u, v)
            };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        return if linear {
            sample_quad_rgba8_soa_neon::<BGRA, SRGB, true>(base_ptr, mw, mh, stride, au, av, u, v)
        } else {
            sample_quad_rgba8_soa_neon::<BGRA, SRGB, false>(base_ptr, mw, mh, stride, au, av, u, v)
        };
    }

    #[allow(unreachable_code)]
    {
        let pow2_w = (mw & (mw - 1)) == 0;
        let pow2_h = (mh & (mh - 1)) == 0;
        let mut out = [[0.0f32; 4]; 4];
        for lane in 0..4 {
            let px = if SRGB {
                sample_rgba8_srgb_prepared::<BGRA>(base_ptr, mw, mh, stride, pow2_w, pow2_h, au, av, u[lane], v[lane], linear)
            } else {
                sample_rgba8_prepared::<BGRA>(base_ptr, mw, mh, stride, pow2_w, pow2_h, au, av, u[lane], v[lane], linear)
            };
            out[0][lane] = px[0];
            out[1][lane] = px[1];
            out[2][lane] = px[2];
            out[3][lane] = px[3];
        }
        out
    }
}

#[inline(always)]
unsafe fn sample_rgba8_srgb_prepared<const BGRA: bool>(
    base_ptr: *const u8,
    mw: i32,
    mh: i32,
    stride: usize,
    pow2_w: bool,
    pow2_h: bool,
    addr_u: u32,
    addr_v: u32,
    u: f32,
    v: f32,
    linear: bool,
) -> [f32; 4] {
    const INV255: f32 = 1.0 / 255.0;
    let fu = u * (mw as f32);
    let fv = v * (mh as f32);
    let decode = |p: u32| -> [f32; 4] {
        let b0 = (p & 0xFF) as usize;
        let b1 = ((p >> 8) & 0xFF) as usize;
        let b2 = ((p >> 16) & 0xFF) as usize;
        let a = (p >> 24) as f32 * INV255;
        if BGRA {
            [SRGB_TO_LINEAR_TABLE[b2], SRGB_TO_LINEAR_TABLE[b1], SRGB_TO_LINEAR_TABLE[b0], a]
        } else {
            [SRGB_TO_LINEAR_TABLE[b0], SRGB_TO_LINEAR_TABLE[b1], SRGB_TO_LINEAR_TABLE[b2], a]
        }
    };
    if !linear {
        let x = wrap_fast_2d(fast_floor_i32(fu), mw, pow2_w, addr_u);
        let y = wrap_fast_2d(fast_floor_i32(fv), mh, pow2_h, addr_v);
        let p = core::ptr::read_unaligned(
            base_ptr.add((y as usize) * stride + (x as usize) * 4) as *const u32,
        );
        return decode(p);
    }
    let su = fu - 0.5;
    let sv = fv - 0.5;
    let x0_raw = fast_floor_i32(su);
    let y0_raw = fast_floor_i32(sv);
    let fx = su - (x0_raw as f32);
    let fy = sv - (y0_raw as f32);
    let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, addr_u);
    let x1 = wrap_fast_2d(x0_raw + 1, mw, pow2_w, addr_u);
    let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, addr_v);
    let y1 = wrap_fast_2d(y0_raw + 1, mh, pow2_h, addr_v);
    let row0 = base_ptr.add((y0 as usize) * stride);
    let row1 = base_ptr.add((y1 as usize) * stride);
    let c00 = decode(core::ptr::read_unaligned(row0.add((x0 as usize) * 4) as *const u32));
    let c10 = decode(core::ptr::read_unaligned(row0.add((x1 as usize) * 4) as *const u32));
    let c01 = decode(core::ptr::read_unaligned(row1.add((x0 as usize) * 4) as *const u32));
    let c11 = decode(core::ptr::read_unaligned(row1.add((x1 as usize) * 4) as *const u32));
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    [
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
    ]
}

/// Fast monomorphized single-mip 2D quad sampler entrypoint (`SpecializedSampleFn` ABI).
/// Bypasses LOD/log2/flags/dim checks completely and runs the vectorized AVX2+FMA quad kernel.
pub unsafe extern "C" fn vrooom_sample_2d_single_mip_fast<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    _extra4: *const f32,
    _flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    };
    if img.ptr.is_null() {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    }
    crate::hist::record_quad_sample(crate::hist::SamplePath::QuadSimd, img, samp, _flags);
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let soa = sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, 0, 0, u, v, LINEAR);
    core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
}

/// Fast 4-lane (2×2 quad) mipmapped & anisotropic 2D RGBA8/BGRA8 (UNORM/sRGB) sampler.
/// Handles implicit LOD, LOD bias, explicit LOD (ignoring anisotropy per Vulkan §16.9.1),
/// and 2×–16× anisotropic filtering via quad-centered derivatives + 4-lane AVX2/SSE2 taps.
pub unsafe extern "C" fn vrooom_sample_2d_mip_rgba8_fast<const BGRA: bool, const SRGB: bool>(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    };
    if img.ptr.is_null() {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    }
    crate::hist::record_quad_sample(crate::hist::SamplePath::QuadSimd, img, samp, flags);
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let is_explicit = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let max_mip_idx = img.mip_count.max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;

    if is_explicit {
        let e = if extra4.is_null() {
            [0.0f32; 4]
        } else {
            *(extra4 as *const [f32; 4])
        };
        let l0 = (e[0] + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
        let l1 = (e[1] + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
        let l2 = (e[2] + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
        let l3 = (e[3] + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
        if l0 == l1 && l1 == l2 && l2 == l3 {
            let use_lin = if l0 <= 0.0 { mag_lin } else { min_lin };
            let d = l0.clamp(0.0, max_mip_f);
            let q_soa = if max_mip_idx == 0 || !mip_lin {
                let m = ((fast_ceil_i32(d + 0.5) - 1).max(0) as u32).min(max_mip_idx);
                sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, m, 0, u, v, use_lin)
            } else {
                let m0 = (fast_floor_i32(d).max(0) as u32).min(max_mip_idx);
                let m1 = (m0 + 1).min(max_mip_idx);
                let frac = (d - m0 as f32).clamp(0.0, 1.0);
                if m0 == m1 || frac <= 1e-5 {
                    sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, m0, 0, u, v, use_lin)
                } else {
                    let c0 = sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, m0, 0, u, v, use_lin);
                    let c1 = sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, m1, 0, u, v, use_lin);
                    lerp_soa_quad(&c0, &c1, frac)
                }
            };
            store_soa_quad(out_rgba4, &q_soa);
            return;
        }
        let lods = [l0, l1, l2, l3];
        for lane in 0..4 {
            let lambda_prime = lods[lane];
            let use_lin = if lambda_prime <= 0.0 { mag_lin } else { min_lin };
            let lod = lambda_prime.clamp(0.0, max_mip_f);
            let rgba = sample_lane_rgba8_aniso_fast::<BGRA, SRGB>(
                img, samp, 0, u[lane], v[lane], 0.0, 0.0, 1, lod, use_lin, max_mip_idx,
            );
            *out_rgba4.add(0 * 4 + lane) = rgba[0];
            *out_rgba4.add(1 * 4 + lane) = rgba[1];
            *out_rgba4.add(2 * 4 + lane) = rgba[2];
            *out_rgba4.add(3 * 4 + lane) = rgba[3];
        }
        return;
    }

    let base_w = mip_dim(img.width, img.base_mip) as f32;
    let base_h = mip_dim(img.height, img.base_mip) as f32;
    let use_aniso = samp.anisotropy_enable != 0 && samp.max_anisotropy > 1.0;

    let (base_lambda, ax_u, ax_v, aniso_n) = if use_aniso {
        let inv_w = 1.0 / base_w.max(1.0);
        let inv_h = 1.0 / base_h.max(1.0);
        let max_aniso = samp.max_anisotropy.clamp(1.0, 16.0);
        let dudx = ((u[1] - u[0]) + (u[3] - u[2])) * (0.5 * base_w);
        let dvdx = ((v[1] - v[0]) + (v[3] - v[2])) * (0.5 * base_h);
        let dudy = ((u[2] - u[0]) + (u[3] - u[1])) * (0.5 * base_w);
        let dvdy = ((v[2] - v[0]) + (v[3] - v[1])) * (0.5 * base_h);
        let px = (dudx * dudx + dvdx * dvdx).sqrt();
        let py = (dudy * dudy + dvdy * dvdy).sqrt();
        let p_max = px.max(py);
        let p_min = px.min(py);
        let eta = if p_min <= 1e-20 {
            if p_max <= 1e-20 { 1.0 } else { max_aniso }
        } else {
            (p_max / p_min).min(max_aniso)
        };
        let n = (fast_ceil_i32(eta).max(1) as u32).min(16);
        let (au, av) = if n > 1 {
            if px >= py {
                (dudx * inv_w, dvdx * inv_h)
            } else {
                (dudy * inv_w, dvdy * inv_h)
            }
        } else {
            (0.0, 0.0)
        };
        let rho = p_max / eta.max(1.0);
        let bl = if rho <= 1e-20 { 0.0 } else { fast_log2_f32(rho) };
        (bl, au, av, n)
    } else {
        let dudx = ((u[1] - u[0]) + (u[3] - u[2])) * (0.5 * base_w);
        let dvdx = ((v[1] - v[0]) + (v[3] - v[2])) * (0.5 * base_h);
        let dudy = ((u[2] - u[0]) + (u[3] - u[1])) * (0.5 * base_w);
        let dvdy = ((v[2] - v[0]) + (v[3] - v[1])) * (0.5 * base_h);
        let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
        let bl = if rho_sq <= 1e-20 {
            0.0
        } else {
            0.5 * fast_log2_f32(rho_sq)
        };
        (bl, 0.0, 0.0, 1u32)
    };

    let bias_opt = if !has_bias || extra4.is_null() {
        Some(0.0f32)
    } else {
        let e = *(extra4 as *const [f32; 4]);
        if e[0] == e[1] && e[1] == e[2] && e[2] == e[3] {
            Some(e[0])
        } else {
            None
        }
    };

    if let Some(bias) = bias_opt {
        let lambda_prime = (base_lambda + samp.mip_lod_bias + bias).clamp(samp_min_lod, samp_max_lod);
        let use_lin = if lambda_prime <= 0.0 { mag_lin } else { min_lin };
        let lod = lambda_prime.clamp(0.0, max_mip_f);
        let q_soa = if max_mip_idx == 0 || !mip_lin {
            let m = ((fast_ceil_i32(lod + 0.5) - 1).max(0) as u32).min(max_mip_idx);
            sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                img, samp, m, 0, u, v, ax_u, ax_v, aniso_n, use_lin,
            )
        } else {
            let m0 = (fast_floor_i32(lod).max(0) as u32).min(max_mip_idx);
            let m1 = (m0 + 1).min(max_mip_idx);
            let frac = (lod - m0 as f32).clamp(0.0, 1.0);
            if m0 == m1 || frac <= 1e-5 {
                sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                    img, samp, m0, 0, u, v, ax_u, ax_v, aniso_n, use_lin,
                )
            } else {
                let c0 = sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                    img, samp, m0, 0, u, v, ax_u, ax_v, aniso_n, use_lin,
                );
                let c1 = sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                    img, samp, m1, 0, u, v, ax_u, ax_v, aniso_n, use_lin,
                );
                lerp_soa_quad(&c0, &c1, frac)
            }
        };
        store_soa_quad(out_rgba4, &q_soa);
    } else {
        let e = *(extra4 as *const [f32; 4]);
        for lane in 0..4 {
            let lambda_prime = (base_lambda + samp.mip_lod_bias + e[lane]).clamp(samp_min_lod, samp_max_lod);
            let use_lin = if lambda_prime <= 0.0 { mag_lin } else { min_lin };
            let lod = lambda_prime.clamp(0.0, max_mip_f);
            let rgba = sample_lane_rgba8_aniso_fast::<BGRA, SRGB>(
                img, samp, 0, u[lane], v[lane], ax_u, ax_v, aniso_n, lod, use_lin, max_mip_idx,
            );
            *out_rgba4.add(0 * 4 + lane) = rgba[0];
            *out_rgba4.add(1 * 4 + lane) = rgba[1];
            *out_rgba4.add(2 * 4 + lane) = rgba[2];
            *out_rgba4.add(3 * 4 + lane) = rgba[3];
        }
    }
}

#[inline(always)]
fn decode_rgba8_u32<const BGRA: bool, const SRGB: bool>(p: u32) -> [f32; 4] {
    const INV255: f32 = 1.0 / 255.0;
    let b0 = (p & 0xFF) as usize;
    let b1 = ((p >> 8) & 0xFF) as usize;
    let b2 = ((p >> 16) & 0xFF) as usize;
    let a = (p >> 24) as f32 * INV255;
    if SRGB {
        if BGRA {
            [
                SRGB_TO_LINEAR_TABLE[b2],
                SRGB_TO_LINEAR_TABLE[b1],
                SRGB_TO_LINEAR_TABLE[b0],
                a,
            ]
        } else {
            [
                SRGB_TO_LINEAR_TABLE[b0],
                SRGB_TO_LINEAR_TABLE[b1],
                SRGB_TO_LINEAR_TABLE[b2],
                a,
            ]
        }
    } else if BGRA {
        [b2 as f32 * INV255, b1 as f32 * INV255, b0 as f32 * INV255, a]
    } else {
        [b0 as f32 * INV255, b1 as f32 * INV255, b2 as f32 * INV255, a]
    }
}

/// Fetch one `u32` RGBA8/BGRA8 pixel through a rolling single-pin 64 KiB 2D tile (`128×128`),
/// swapping `cur_pin` only when `(tx, ty)` changes (zero deadlock, max 1 pin held at a time).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fetch_u32_rolling_tile<'a>(
    pool: &'a SharedCachePool,
    cur_pin: &mut Option<TexTilePin<'a>>,
    base_ptr: *const u8,
    mw: u32,
    mh: u32,
    stride: usize,
    x: i32,
    y: i32,
) -> u32 {
    let ux = x as u32;
    let uy = y as u32;
    let tx = ux >> 7;
    let ty = uy >> 7;
    let hit = matches!(cur_pin, Some(p) if p.tile_x == tx && p.tile_y == ty);
    if !hit {
        *cur_pin = None; // Drop old pin BEFORE acquiring new pin (max 1 pin/thread).
        *cur_pin = pool.lookup_or_fill_tile(base_ptr, mw, mh, stride, 4, tx, ty);
    }
    if let Some(ref p) = *cur_pin {
        let off = ((((uy & 127) << 7) | (ux & 127)) as usize) * 4;
        *(p.ptr.add(off) as *const u32)
    } else {
        core::ptr::read_unaligned(base_ptr.add((uy as usize) * stride + (ux as usize) * 4) as *const u32)
    }
}

/// Quad-coherent 64 KiB 2D-tile-cached RGBA8/BGRA8 sampler returning SoA `[[f32; 4]; 4]`.
unsafe fn sample_quad_rgba8_cached_soa<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: &[f32; 4],
    v: &[f32; 4],
    linear: bool,
) -> [[f32; 4]; 4] {
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let base_off = ((img.base_layer + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
    let min_bytes = ((mh as usize).saturating_sub(1))
        .saturating_mul(stride)
        .saturating_add((mw as usize).saturating_mul(4));
    if img.ptr.is_null()
        || mw <= 0
        || mh <= 0
        || stride < (mw as usize) * 4
        || (base_off as u64).saturating_add(min_bytes as u64) > img.size
    {
        return [[0.0; 4], [0.0; 4], [0.0; 4], [1.0; 4]];
    }
    let base_ptr = img.ptr.add(base_off) as *const u8;
    let au = samp.address_u;
    let av = samp.address_v;
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let mw_f = mw as f32;
    let mh_f = mh as f32;
    let pool = SharedCachePool::global();
    let mut out = [[0.0f32; 4]; 4];

    if !linear {
        let mut xs = [0i32; 4];
        let mut ys = [0i32; 4];
        let mut min_tx = u32::MAX;
        let mut max_tx = 0u32;
        let mut min_ty = u32::MAX;
        let mut max_ty = 0u32;
        for l in 0..4 {
            let x = wrap_fast_2d(fast_floor_i32(u[l] * mw_f), mw, pow2_w, au);
            let y = wrap_fast_2d(fast_floor_i32(v[l] * mh_f), mh, pow2_h, av);
            xs[l] = x;
            ys[l] = y;
            let tx = (x as u32) >> 7;
            let ty = (y as u32) >> 7;
            min_tx = min_tx.min(tx);
            max_tx = max_tx.max(tx);
            min_ty = min_ty.min(ty);
            max_ty = max_ty.max(ty);
        }
        if min_tx == max_tx && min_ty == max_ty {
            if let Some(pin) =
                pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
            {
                let p = pin.ptr as *const u32;
                for l in 0..4 {
                    let off = ((((ys[l] as u32) & 127) << 7) | ((xs[l] as u32) & 127)) as usize;
                    let c = decode_rgba8_u32::<BGRA, SRGB>(*p.add(off));
                    out[0][l] = c[0];
                    out[1][l] = c[1];
                    out[2][l] = c[2];
                    out[3][l] = c[3];
                }
                return out;
            }
        }
        let mut cur_pin: Option<TexTilePin<'_>> = None;
        for l in 0..4 {
            let raw = fetch_u32_rolling_tile(
                pool,
                &mut cur_pin,
                base_ptr,
                mw as u32,
                mh as u32,
                stride,
                xs[l],
                ys[l],
            );
            let c = decode_rgba8_u32::<BGRA, SRGB>(raw);
            out[0][l] = c[0];
            out[1][l] = c[1];
            out[2][l] = c[2];
            out[3][l] = c[3];
        }
        return out;
    }

    let mut x0s = [0i32; 4];
    let mut x1s = [0i32; 4];
    let mut y0s = [0i32; 4];
    let mut y1s = [0i32; 4];
    let mut fxs = [0.0f32; 4];
    let mut fys = [0.0f32; 4];
    let mut min_tx = u32::MAX;
    let mut max_tx = 0u32;
    let mut min_ty = u32::MAX;
    let mut max_ty = 0u32;
    for l in 0..4 {
        let su = u[l] * mw_f - 0.5;
        let sv = v[l] * mh_f - 0.5;
        let x0_raw = fast_floor_i32(su);
        let y0_raw = fast_floor_i32(sv);
        fxs[l] = su - (x0_raw as f32);
        fys[l] = sv - (y0_raw as f32);
        let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, au);
        let x1 = wrap_fast_2d(x0_raw + 1, mw, pow2_w, au);
        let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, av);
        let y1 = wrap_fast_2d(y0_raw + 1, mh, pow2_h, av);
        x0s[l] = x0;
        x1s[l] = x1;
        y0s[l] = y0;
        y1s[l] = y1;
        min_tx = min_tx.min((x0 as u32) >> 7).min((x1 as u32) >> 7);
        max_tx = max_tx.max((x0 as u32) >> 7).max((x1 as u32) >> 7);
        min_ty = min_ty.min((y0 as u32) >> 7).min((y1 as u32) >> 7);
        max_ty = max_ty.max((y0 as u32) >> 7).max((y1 as u32) >> 7);
    }
    if min_tx == max_tx && min_ty == max_ty {
        if let Some(pin) =
            pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
        {
            let p = pin.ptr as *const u32;
            for l in 0..4 {
                let lx0 = ((x0s[l] as u32) & 127) as usize;
                let lx1 = ((x1s[l] as u32) & 127) as usize;
                let ly0 = (((y0s[l] as u32) & 127) << 7) as usize;
                let ly1 = (((y1s[l] as u32) & 127) << 7) as usize;
                let c00 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly0 | lx0));
                let c10 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly0 | lx1));
                let c01 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly1 | lx0));
                let c11 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly1 | lx1));
                let fx = fxs[l];
                let fy = fys[l];
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                for c in 0..4 {
                    out[c][l] = c00[c] * w00 + c10[c] * w10 + c01[c] * w01 + c11[c] * w11;
                }
            }
            return out;
        }
    }
    let mut cur_pin: Option<TexTilePin<'_>> = None;
    for l in 0..4 {
        let p00 = fetch_u32_rolling_tile(
            pool,
            &mut cur_pin,
            base_ptr,
            mw as u32,
            mh as u32,
            stride,
            x0s[l],
            y0s[l],
        );
        let p10 = fetch_u32_rolling_tile(
            pool,
            &mut cur_pin,
            base_ptr,
            mw as u32,
            mh as u32,
            stride,
            x1s[l],
            y0s[l],
        );
        let p01 = fetch_u32_rolling_tile(
            pool,
            &mut cur_pin,
            base_ptr,
            mw as u32,
            mh as u32,
            stride,
            x0s[l],
            y1s[l],
        );
        let p11 = fetch_u32_rolling_tile(
            pool,
            &mut cur_pin,
            base_ptr,
            mw as u32,
            mh as u32,
            stride,
            x1s[l],
            y1s[l],
        );
        let c00 = decode_rgba8_u32::<BGRA, SRGB>(p00);
        let c10 = decode_rgba8_u32::<BGRA, SRGB>(p10);
        let c01 = decode_rgba8_u32::<BGRA, SRGB>(p01);
        let c11 = decode_rgba8_u32::<BGRA, SRGB>(p11);
        let fx = fxs[l];
        let fy = fys[l];
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        for c in 0..4 {
            out[c][l] = c00[c] * w00 + c10[c] * w10 + c01[c] * w01 + c11[c] * w11;
        }
    }
    out
}

/// Monomorphized single-mip 2D quad sampler for uncached external RGBA8/BGRA8 textures
/// backed by the shared 64 KiB 2D RO texture tile cache.
pub unsafe extern "C" fn vrooom_sample_2d_single_mip_cached<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    _extra4: *const f32,
    _flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    };
    if img.ptr.is_null() {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    }
    crate::hist::record_quad_sample(crate::hist::SamplePath::QuadSimd, img, samp, _flags);
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let soa = sample_quad_rgba8_cached_soa::<BGRA, SRGB>(img, samp, 0, 0, u, v, LINEAR);
    core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
}

/// 64-lane wave-batched single-mip 2D RGBA8/BGRA8 sampler backed by the shared 64 KiB 2D
/// read-only texture tile cache (`128×128` tiles, portable across ARM64 and x86_64).
///
/// Fast path: when all active lanes in the 8×8 wave (and their bilinear neighbors) fall inside
/// a single 128×128 tile (98%+ of UI / blur waves), acquires ONE `TexTilePin` for the entire
/// 64-lane wave and runs straight out of L1/L2 WB RAM.
pub unsafe extern "C" fn vrooom_sample_wave_cached_rgba8<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    req: *mut TexWaveRequest,
) {
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_default(req);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    let abs_mip = img.base_mip.min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let base_off = (img.base_layer as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
    let min_bytes = ((mh as usize).saturating_sub(1))
        .saturating_mul(stride)
        .saturating_add((mw as usize).saturating_mul(4));
    if img.ptr.is_null()
        || mw <= 0
        || mh <= 0
        || stride < (mw as usize) * 4
        || (base_off as u64).saturating_add(min_bytes as u64) > img.size
    {
        fill_wave_default(req);
        return;
    }

    let base_ptr = img.ptr.add(base_off) as *const u8;
    let au = samp.address_u;
    let av = samp.address_v;
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let mw_f = mw as f32;
    let mh_f = mh as f32;
    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    let qmask = r.active_quad_mask;
    if qmask == 0 || n_quads == 0 {
        return;
    }
    let pool = SharedCachePool::global();

    if !LINEAR {
        let mut xs = [0i32; 64];
        let mut ys = [0i32; 64];
        let mut min_tx = u32::MAX;
        let mut max_tx = 0u32;
        let mut min_ty = u32::MAX;
        let mut max_ty = 0u32;
        let mut qm = qmask;
        for q in 0..n_quads {
            if (qm & 1) != 0 {
                let base = q * 4;
                for l in base..base + 4 {
                    let x = wrap_fast_2d(fast_floor_i32(r.data[0][l] * mw_f), mw, pow2_w, au);
                    let y = wrap_fast_2d(fast_floor_i32(r.data[1][l] * mh_f), mh, pow2_h, av);
                    xs[l] = x;
                    ys[l] = y;
                    let tx = (x as u32) >> 7;
                    let ty = (y as u32) >> 7;
                    min_tx = min_tx.min(tx);
                    max_tx = max_tx.max(tx);
                    min_ty = min_ty.min(ty);
                    max_ty = max_ty.max(ty);
                }
            }
            qm >>= 1;
        }
        if min_tx == max_tx && min_ty == max_ty {
            if let Some(pin) =
                pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
            {
                let p = pin.ptr as *const u32;
                let mut qm = qmask;
                for q in 0..n_quads {
                    if (qm & 1) != 0 {
                        let base = q * 4;
                        for l in base..base + 4 {
                            let off = ((((ys[l] as u32) & 127) << 7) | ((xs[l] as u32) & 127))
                                as usize;
                            let c = decode_rgba8_u32::<BGRA, SRGB>(*p.add(off));
                            r.data[0][l] = c[0];
                            r.data[1][l] = c[1];
                            r.data[2][l] = c[2];
                            r.data[3][l] = c[3];
                        }
                    }
                    qm >>= 1;
                }
                return;
            }
        }
        let mut cur_pin: Option<TexTilePin<'_>> = None;
        let mut qm = qmask;
        for q in 0..n_quads {
            if (qm & 1) != 0 {
                let base = q * 4;
                for l in base..base + 4 {
                    let raw = fetch_u32_rolling_tile(
                        pool,
                        &mut cur_pin,
                        base_ptr,
                        mw as u32,
                        mh as u32,
                        stride,
                        xs[l],
                        ys[l],
                    );
                    let c = decode_rgba8_u32::<BGRA, SRGB>(raw);
                    r.data[0][l] = c[0];
                    r.data[1][l] = c[1];
                    r.data[2][l] = c[2];
                    r.data[3][l] = c[3];
                }
            }
            qm >>= 1;
        }
        return;
    }

    // LINEAR (bilinear) wave-batched 64 KiB tile-cached path.
    let mut x0s = [0i32; 64];
    let mut x1s = [0i32; 64];
    let mut y0s = [0i32; 64];
    let mut y1s = [0i32; 64];
    let mut fxs = [0.0f32; 64];
    let mut fys = [0.0f32; 64];
    let mut min_tx = u32::MAX;
    let mut max_tx = 0u32;
    let mut min_ty = u32::MAX;
    let mut max_ty = 0u32;
    let mut qm = qmask;
    for q in 0..n_quads {
        if (qm & 1) != 0 {
            let base = q * 4;
            for l in base..base + 4 {
                let su = r.data[0][l] * mw_f - 0.5;
                let sv = r.data[1][l] * mh_f - 0.5;
                let x0_raw = fast_floor_i32(su);
                let y0_raw = fast_floor_i32(sv);
                fxs[l] = su - (x0_raw as f32);
                fys[l] = sv - (y0_raw as f32);
                let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, au);
                let x1 = wrap_fast_2d(x0_raw + 1, mw, pow2_w, au);
                let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, av);
                let y1 = wrap_fast_2d(y0_raw + 1, mh, pow2_h, av);
                x0s[l] = x0;
                x1s[l] = x1;
                y0s[l] = y0;
                y1s[l] = y1;
                min_tx = min_tx.min((x0 as u32) >> 7).min((x1 as u32) >> 7);
                max_tx = max_tx.max((x0 as u32) >> 7).max((x1 as u32) >> 7);
                min_ty = min_ty.min((y0 as u32) >> 7).min((y1 as u32) >> 7);
                max_ty = max_ty.max((y0 as u32) >> 7).max((y1 as u32) >> 7);
            }
        }
        qm >>= 1;
    }

    if min_tx == max_tx && min_ty == max_ty {
        if let Some(pin) =
            pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
        {
            let p = pin.ptr as *const u32;
            let mut qm = qmask;
            for q in 0..n_quads {
                if (qm & 1) != 0 {
                    let base = q * 4;
                    for l in base..base + 4 {
                        let lx0 = ((x0s[l] as u32) & 127) as usize;
                        let lx1 = ((x1s[l] as u32) & 127) as usize;
                        let ly0 = (((y0s[l] as u32) & 127) << 7) as usize;
                        let ly1 = (((y1s[l] as u32) & 127) << 7) as usize;
                        let c00 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly0 | lx0));
                        let c10 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly0 | lx1));
                        let c01 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly1 | lx0));
                        let c11 = decode_rgba8_u32::<BGRA, SRGB>(*p.add(ly1 | lx1));
                        let fx = fxs[l];
                        let fy = fys[l];
                        let omx = 1.0 - fx;
                        let omy = 1.0 - fy;
                        let w00 = omx * omy;
                        let w10 = fx * omy;
                        let w01 = omx * fy;
                        let w11 = fx * fy;
                        r.data[0][l] = c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11;
                        r.data[1][l] = c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11;
                        r.data[2][l] = c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11;
                        r.data[3][l] = c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11;
                    }
                }
                qm >>= 1;
            }
            return;
        }
    }

    let mut cur_pin: Option<TexTilePin<'_>> = None;
    let mut qm = qmask;
    for q in 0..n_quads {
        if (qm & 1) != 0 {
            let base = q * 4;
            for l in base..base + 4 {
                let p00 = fetch_u32_rolling_tile(
                    pool,
                    &mut cur_pin,
                    base_ptr,
                    mw as u32,
                    mh as u32,
                    stride,
                    x0s[l],
                    y0s[l],
                );
                let p10 = fetch_u32_rolling_tile(
                    pool,
                    &mut cur_pin,
                    base_ptr,
                    mw as u32,
                    mh as u32,
                    stride,
                    x1s[l],
                    y0s[l],
                );
                let p01 = fetch_u32_rolling_tile(
                    pool,
                    &mut cur_pin,
                    base_ptr,
                    mw as u32,
                    mh as u32,
                    stride,
                    x0s[l],
                    y1s[l],
                );
                let p11 = fetch_u32_rolling_tile(
                    pool,
                    &mut cur_pin,
                    base_ptr,
                    mw as u32,
                    mh as u32,
                    stride,
                    x1s[l],
                    y1s[l],
                );
                let c00 = decode_rgba8_u32::<BGRA, SRGB>(p00);
                let c10 = decode_rgba8_u32::<BGRA, SRGB>(p10);
                let c01 = decode_rgba8_u32::<BGRA, SRGB>(p01);
                let c11 = decode_rgba8_u32::<BGRA, SRGB>(p11);
                let fx = fxs[l];
                let fy = fys[l];
                let omx = 1.0 - fx;
                let omy = 1.0 - fy;
                let w00 = omx * omy;
                let w10 = fx * omy;
                let w01 = omx * fy;
                let w11 = fx * fy;
                r.data[0][l] = c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11;
                r.data[1][l] = c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11;
                r.data[2][l] = c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11;
                r.data[3][l] = c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11;
            }
        }
        qm >>= 1;
    }
}

pub fn select_wave_cached_rgba8(
    bgra: bool,
    srgb: bool,
    linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    #[cfg(target_arch = "aarch64")]
    {
        use wave_neon::{sample_wave_cached_rgba8, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
        return match (bgra, srgb, linear, addr_mode) {
            (false, false, false, ADDR_REPEAT) => sample_wave_cached_rgba8::<false, false, false, ADDR_REPEAT>,
            (false, false, false, ADDR_CLAMP) => sample_wave_cached_rgba8::<false, false, false, ADDR_CLAMP>,
            (false, false, false, _) => sample_wave_cached_rgba8::<false, false, false, ADDR_GENERAL>,
            (false, false, true, ADDR_REPEAT) => sample_wave_cached_rgba8::<false, false, true, ADDR_REPEAT>,
            (false, false, true, ADDR_CLAMP) => sample_wave_cached_rgba8::<false, false, true, ADDR_CLAMP>,
            (false, false, true, _) => sample_wave_cached_rgba8::<false, false, true, ADDR_GENERAL>,
            (true, false, false, ADDR_REPEAT) => sample_wave_cached_rgba8::<true, false, false, ADDR_REPEAT>,
            (true, false, false, ADDR_CLAMP) => sample_wave_cached_rgba8::<true, false, false, ADDR_CLAMP>,
            (true, false, false, _) => sample_wave_cached_rgba8::<true, false, false, ADDR_GENERAL>,
            (true, false, true, ADDR_REPEAT) => sample_wave_cached_rgba8::<true, false, true, ADDR_REPEAT>,
            (true, false, true, ADDR_CLAMP) => sample_wave_cached_rgba8::<true, false, true, ADDR_CLAMP>,
            (true, false, true, _) => sample_wave_cached_rgba8::<true, false, true, ADDR_GENERAL>,
            (false, true, false, ADDR_REPEAT) => sample_wave_cached_rgba8::<false, true, false, ADDR_REPEAT>,
            (false, true, false, ADDR_CLAMP) => sample_wave_cached_rgba8::<false, true, false, ADDR_CLAMP>,
            (false, true, false, _) => sample_wave_cached_rgba8::<false, true, false, ADDR_GENERAL>,
            (false, true, true, ADDR_REPEAT) => sample_wave_cached_rgba8::<false, true, true, ADDR_REPEAT>,
            (false, true, true, ADDR_CLAMP) => sample_wave_cached_rgba8::<false, true, true, ADDR_CLAMP>,
            (false, true, true, _) => sample_wave_cached_rgba8::<false, true, true, ADDR_GENERAL>,
            (true, true, false, ADDR_REPEAT) => sample_wave_cached_rgba8::<true, true, false, ADDR_REPEAT>,
            (true, true, false, ADDR_CLAMP) => sample_wave_cached_rgba8::<true, true, false, ADDR_CLAMP>,
            (true, true, false, _) => sample_wave_cached_rgba8::<true, true, false, ADDR_GENERAL>,
            (true, true, true, ADDR_REPEAT) => sample_wave_cached_rgba8::<true, true, true, ADDR_REPEAT>,
            (true, true, true, ADDR_CLAMP) => sample_wave_cached_rgba8::<true, true, true, ADDR_CLAMP>,
            (true, true, true, _) => sample_wave_cached_rgba8::<true, true, true, ADDR_GENERAL>,
        };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        use wave_avx2::{sample_wave_cached_rgba8, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
        return match (bgra, srgb, linear, addr_mode) {
            (false, false, false, ADDR_REPEAT) => sample_wave_cached_rgba8::<false, false, false, ADDR_REPEAT>,
            (false, false, false, ADDR_CLAMP) => sample_wave_cached_rgba8::<false, false, false, ADDR_CLAMP>,
            (false, false, false, _) => sample_wave_cached_rgba8::<false, false, false, ADDR_GENERAL>,
            (false, false, true, ADDR_REPEAT) => sample_wave_cached_rgba8::<false, false, true, ADDR_REPEAT>,
            (false, false, true, ADDR_CLAMP) => sample_wave_cached_rgba8::<false, false, true, ADDR_CLAMP>,
            (false, false, true, _) => sample_wave_cached_rgba8::<false, false, true, ADDR_GENERAL>,
            (true, false, false, ADDR_REPEAT) => sample_wave_cached_rgba8::<true, false, false, ADDR_REPEAT>,
            (true, false, false, ADDR_CLAMP) => sample_wave_cached_rgba8::<true, false, false, ADDR_CLAMP>,
            (true, false, false, _) => sample_wave_cached_rgba8::<true, false, false, ADDR_GENERAL>,
            (true, false, true, ADDR_REPEAT) => sample_wave_cached_rgba8::<true, false, true, ADDR_REPEAT>,
            (true, false, true, ADDR_CLAMP) => sample_wave_cached_rgba8::<true, false, true, ADDR_CLAMP>,
            (true, false, true, _) => sample_wave_cached_rgba8::<true, false, true, ADDR_GENERAL>,
            (false, true, false, ADDR_REPEAT) => sample_wave_cached_rgba8::<false, true, false, ADDR_REPEAT>,
            (false, true, false, ADDR_CLAMP) => sample_wave_cached_rgba8::<false, true, false, ADDR_CLAMP>,
            (false, true, false, _) => sample_wave_cached_rgba8::<false, true, false, ADDR_GENERAL>,
            (false, true, true, ADDR_REPEAT) => sample_wave_cached_rgba8::<false, true, true, ADDR_REPEAT>,
            (false, true, true, ADDR_CLAMP) => sample_wave_cached_rgba8::<false, true, true, ADDR_CLAMP>,
            (false, true, true, _) => sample_wave_cached_rgba8::<false, true, true, ADDR_GENERAL>,
            (true, true, false, ADDR_REPEAT) => sample_wave_cached_rgba8::<true, true, false, ADDR_REPEAT>,
            (true, true, false, ADDR_CLAMP) => sample_wave_cached_rgba8::<true, true, false, ADDR_CLAMP>,
            (true, true, false, _) => sample_wave_cached_rgba8::<true, true, false, ADDR_GENERAL>,
            (true, true, true, ADDR_REPEAT) => sample_wave_cached_rgba8::<true, true, true, ADDR_REPEAT>,
            (true, true, true, ADDR_CLAMP) => sample_wave_cached_rgba8::<true, true, true, ADDR_CLAMP>,
            (true, true, true, _) => sample_wave_cached_rgba8::<true, true, true, ADDR_GENERAL>,
        };
    }
    #[allow(unreachable_code)]
    {
        let _ = addr_mode;
        match (bgra, srgb, linear) {
            (false, false, false) => vrooom_sample_wave_cached_rgba8::<false, false, false>,
            (false, false, true) => vrooom_sample_wave_cached_rgba8::<false, false, true>,
            (true, false, false) => vrooom_sample_wave_cached_rgba8::<true, false, false>,
            (true, false, true) => vrooom_sample_wave_cached_rgba8::<true, false, true>,
            (false, true, false) => vrooom_sample_wave_cached_rgba8::<false, true, false>,
            (false, true, true) => vrooom_sample_wave_cached_rgba8::<false, true, true>,
            (true, true, false) => vrooom_sample_wave_cached_rgba8::<true, true, false>,
            (true, true, true) => vrooom_sample_wave_cached_rgba8::<true, true, true>,
        }
    }
}

/// Direct `#[target_feature(enable = "avx2,fma")]` per-quad entrypoint (for non-wave-batched
/// samples inside loops/branches) eliminating the inner non-inlined call and feature check.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe extern "C" fn vrooom_sample_2d_single_mip_fast_avx2<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    _extra4: *const f32,
    _flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    };
    if img.ptr.is_null() {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    }
    crate::hist::record_quad_sample(crate::hist::SamplePath::QuadSimd, img, samp, _flags);
    let abs_mip = img.base_mip.min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let base_off = (img.base_layer as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
    let base_ptr = img.ptr.add(base_off);
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let soa = sample_quad_rgba8_soa_avx2::<BGRA, SRGB, LINEAR>(
        base_ptr,
        mw,
        mh,
        stride,
        samp.address_u,
        samp.address_v,
        u,
        v,
    );
    core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
}

/// Direct ARMv8.0-A NEON per-quad entrypoint (for non-wave-batched samples inside loops/branches).
#[cfg(target_arch = "aarch64")]
pub unsafe extern "C" fn vrooom_sample_2d_single_mip_fast_neon<
    const BGRA: bool,
    const SRGB: bool,
    const LINEAR: bool,
>(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    _extra4: *const f32,
    _flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    };
    if img.ptr.is_null() {
        for c in 0..4 {
            let fill = if c == 3 { 1.0 } else { 0.0 };
            for l in 0..4 {
                *out_rgba4.add(c * 4 + l) = fill;
            }
        }
        return;
    }
    crate::hist::record_quad_sample(crate::hist::SamplePath::QuadSimd, img, samp, _flags);
    let abs_mip = img.base_mip.min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let base_off = (img.base_layer as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
    let base_ptr = img.ptr.add(base_off);
    let u = &*(u4 as *const [f32; 4]);
    let v = &*(v4 as *const [f32; 4]);
    let soa = sample_quad_rgba8_soa_neon::<BGRA, SRGB, LINEAR>(
        base_ptr,
        mw,
        mh,
        stride,
        samp.address_u,
        samp.address_v,
        u,
        v,
    );
    core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
}

// ============================================================================
// Wave-Batched (64-lane) Single-Argument Texture Samplers (AVX2 / NEON + 0.16 fx16)
// ============================================================================

#[inline(always)]
unsafe fn fill_wave_rgba(req: *mut TexWaveRequest, r: f32, g: f32, b: f32, a: f32) {
    let n = ((*req).lane_count as usize).min(64);
    let d = &mut (*req).data;
    d[0][..n].fill(r);
    d[1][..n].fill(g);
    d[2][..n].fill(b);
    d[3][..n].fill(a);
}

#[cold]
#[inline(never)]
unsafe fn fill_wave_default(req: *mut TexWaveRequest) {
    fill_wave_rgba(req, 0.0, 0.0, 0.0, 1.0);
}

/// Stub wave sampler used when `VROOOM_KILL=tex` is active.
pub unsafe extern "C" fn vrooom_sample_wave_kill(req: *mut TexWaveRequest) {
    fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
}

/// Generic fallback wave sampler wrapping `sample_2d_quad_resolved` across active 2×2 quads.
pub unsafe extern "C" fn vrooom_sample_wave_fallback(req: *mut TexWaveRequest) {
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveFallbackUnsupported);
    sample_wave_fallback_inner(req);
}

#[inline]
unsafe fn sample_wave_fallback_nonuniform(req: *mut TexWaveRequest) {
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveFallbackNonUniform);
    sample_wave_fallback_inner(req);
}

unsafe fn sample_wave_fallback_inner(req: *mut TexWaveRequest) {
    if kill_tex_enabled() {
        fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
        return;
    }
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_rgba(req, 0.0, 0.0, 0.0, 1.0);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    let flags = r.flags;
    let raw_flags = flags & !SAMPLE_FLAG_UNIFORM_LOD_OFFSET;
    let has_w = (raw_flags & (SAMPLE_FLAG_ARRAYED | SAMPLE_FLAG_DIM_3D | SAMPLE_FLAG_DIM_CUBE))
        != 0;
    let uniform_lod = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    let mut qmask = r.active_quad_mask;
    for q in 0..n_quads {
        if (qmask & 1) != 0 {
            let base = q * 4;
            let u4 = [
                r.data[0][base],
                r.data[0][base + 1],
                r.data[0][base + 2],
                r.data[0][base + 3],
            ];
            let v4 = [
                r.data[1][base],
                r.data[1][base + 1],
                r.data[1][base + 2],
                r.data[1][base + 3],
            ];
            let extra4 = if uniform_lod {
                [r.lod_offset; 4]
            } else {
                [
                    r.data[3][base],
                    r.data[3][base + 1],
                    r.data[3][base + 2],
                    r.data[3][base + 3],
                ]
            };
            let mut out_buf = [0.0f32; 16];
            if has_w {
                out_buf[0] = r.data[2][base];
                out_buf[1] = r.data[2][base + 1];
                out_buf[2] = r.data[2][base + 2];
                out_buf[3] = r.data[2][base + 3];
            }
            sample_2d_quad_resolved::<false>(
                img,
                samp,
                u4.as_ptr(),
                v4.as_ptr(),
                extra4.as_ptr(),
                raw_flags,
                out_buf.as_mut_ptr(),
            );
            for c in 0..4 {
                r.data[c][base] = out_buf[c * 4];
                r.data[c][base + 1] = out_buf[c * 4 + 1];
                r.data[c][base + 2] = out_buf[c * 4 + 2];
                r.data[c][base + 3] = out_buf[c * 4 + 3];
            }
        }
        qmask >>= 1;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const WAVE_ADDR_REPEAT: u8 = 0;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const WAVE_ADDR_CLAMP: u8 = 1;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const WAVE_ADDR_GENERAL: u8 = 2;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const WAVE_ADDR_CLAMP_BORDER: u8 = 3;

/// Packed RGBA8/BGRA8 u32 representation of the 6 standard Vulkan border colors (`0..=5`).
/// Because `0x00` and `0xFF` are invariant under both R<->B swizzle and sRGB decode, this
/// single packed u32 is bit-exact for RGBA8/BGRA8 UNORM and SRGB.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn wave_border_u32_standard(border_color: u32) -> u32 {
    match border_color {
        2 | 3 => 0xFF00_0000, // OPAQUE_BLACK (float/int)
        4 | 5 => 0xFFFF_FFFF, // OPAQUE_WHITE (float/int)
        _ => 0x0000_0000,     // TRANSPARENT_BLACK (0 | 1)
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn wave_level_info(
    img: &DescriptorImageBinding,
    mip: u32,
    layer: u32,
) -> (*const u8, i32, i32, usize) {
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let base_off = ((img.base_layer + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
    (img.ptr.add(base_off), mw, mh, stride)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct WaveLodPlan {
    m0: [u32; 16],
    m1: [u32; 16],
    frac: [f32; 16],
    lin: [bool; 16],
    uniform: bool,
    any_blend: bool,
    u_m0: u32,
    u_m1: u32,
    u_lin: bool,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn resolve_wave_lod_for_req(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    flags: u32,
    lod_offset: f32,
    u_ptr: *const f32,
    v_ptr: *const f32,
    extra_ptr: *const f32,
    n_lanes: usize,
    qmask: u16,
    mip_lin: bool,
    mag_lin: bool,
    min_lin: bool,
) -> Result<Option<WaveLodPlan>, ()> {
    let n_quads = n_lanes >> 2;
    let valid_qmask = if n_quads >= 16 {
        qmask
    } else {
        qmask & ((1u16 << n_quads) - 1)
    };
    if valid_qmask == 0 {
        return Ok(None);
    }
    let max_mip_idx = img.mip_count.max(1) - 1;
    if max_mip_idx == 0 && mag_lin == min_lin {
        return Ok(Some(WaveLodPlan {
            m0: [0; 16],
            m1: [0; 16],
            frac: [0.0; 16],
            lin: [mag_lin; 16],
            uniform: true,
            any_blend: false,
            u_m0: 0,
            u_m1: 0,
            u_lin: mag_lin,
        }));
    }
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let max_mip_f = max_mip_idx as f32;
    let is_explicit = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let is_uniform_off = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;

    let lod_to_quad = |lambda_prime: f32| -> (u32, u32, f32, bool) {
        // Vulkan §16.7.1: magnification vs minification is determined by clamped lambda'
        // BEFORE clamping level-of-detail `d` to `[0, levelCount - 1]`.
        let use_lin = if lambda_prime <= 0.0 { mag_lin } else { min_lin };
        let lod = lambda_prime.clamp(0.0, max_mip_f);
        if !mip_lin || max_mip_idx == 0 {
            let m = ((fast_ceil_i32(lod + 0.5) - 1).max(0) as u32).min(max_mip_idx);
            (m, m, 0.0, use_lin)
        } else {
            let lo = (fast_floor_i32(lod).max(0) as u32).min(max_mip_idx);
            let hi = (lo + 1).min(max_mip_idx);
            let fr = (lod - lo as f32).clamp(0.0, 1.0);
            if lo == hi || fr <= 1e-5 {
                (lo, lo, 0.0, use_lin)
            } else {
                (lo, hi, fr, use_lin)
            }
        }
    };

    if is_explicit && is_uniform_off {
        let lod = (lod_offset + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
        let (m0, m1, fr, ul) = lod_to_quad(lod);
        return Ok(Some(WaveLodPlan {
            m0: [m0; 16],
            m1: [m1; 16],
            frac: [fr; 16],
            lin: [ul; 16],
            uniform: true,
            any_blend: m0 != m1,
            u_m0: m0,
            u_m1: m1,
            u_lin: ul,
        }));
    }

    let mut plan = WaveLodPlan {
        m0: [0; 16],
        m1: [0; 16],
        frac: [0.0; 16],
        lin: [false; 16],
        uniform: true,
        any_blend: false,
        u_m0: 0,
        u_m1: 0,
        u_lin: false,
    };
    let mut first = true;

    if is_explicit {
        for q in 0..n_quads {
            if (valid_qmask & (1u16 << q)) == 0 {
                continue;
            }
            let b = q * 4;
            let l0 = (*extra_ptr.add(b) + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
            let l1 = (*extra_ptr.add(b + 1) + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
            let l2 = (*extra_ptr.add(b + 2) + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
            let l3 = (*extra_ptr.add(b + 3) + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
            if l0 != l1 || l1 != l2 || l2 != l3 {
                return Err(());
            }
            let (m0, m1, frac, use_lin) = lod_to_quad(l0);
            if m0 != m1 {
                plan.any_blend = true;
            }
            plan.m0[q] = m0;
            plan.m1[q] = m1;
            plan.frac[q] = frac;
            plan.lin[q] = use_lin;
            if first {
                plan.u_m0 = m0;
                plan.u_m1 = m1;
                plan.u_lin = use_lin;
                first = false;
            } else if m0 != plan.u_m0 || m1 != plan.u_m1 || use_lin != plan.u_lin {
                plan.uniform = false;
            }
        }
        return Ok(if first { None } else { Some(plan) });
    }

    let base_w = mip_dim(img.width, img.base_mip) as f32;
    let base_h = mip_dim(img.height, img.base_mip) as f32;
    let const_bias = samp.mip_lod_bias + if is_uniform_off { lod_offset } else { 0.0 };
    let var_bias = has_bias && !is_uniform_off;

    for q in 0..n_quads {
        if (valid_qmask & (1u16 << q)) == 0 {
            continue;
        }
        let b = q * 4;
        let extra_b = if var_bias {
            let e0 = *extra_ptr.add(b);
            let e1 = *extra_ptr.add(b + 1);
            let e2 = *extra_ptr.add(b + 2);
            let e3 = *extra_ptr.add(b + 3);
            if e0 != e1 || e1 != e2 || e2 != e3 {
                return Err(());
            }
            e0
        } else {
            0.0
        };
        let u0 = *u_ptr.add(b);
        let u1 = *u_ptr.add(b + 1);
        let u2 = *u_ptr.add(b + 2);
        let v0 = *v_ptr.add(b);
        let v1 = *v_ptr.add(b + 1);
        let v2 = *v_ptr.add(b + 2);
        let dudx = (u1 - u0) * base_w;
        let dvdx = (v1 - v0) * base_h;
        let dudy = (u2 - u0) * base_w;
        let dvdy = (v2 - v0) * base_h;
        let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
        let base_lambda = if rho_sq <= 1e-20 {
            0.0
        } else {
            0.5 * fast_log2_f32(rho_sq)
        };
        let lod = (base_lambda + const_bias + extra_b).clamp(samp_min_lod, samp_max_lod);
        let (m0, m1, frac, use_lin) = lod_to_quad(lod);
        if m0 != m1 {
            plan.any_blend = true;
        }
        plan.m0[q] = m0;
        plan.m1[q] = m1;
        plan.frac[q] = frac;
        plan.lin[q] = use_lin;
        if first {
            plan.u_m0 = m0;
            plan.u_m1 = m1;
            plan.u_lin = use_lin;
            first = false;
        } else if m0 != plan.u_m0 || m1 != plan.u_m1 || use_lin != plan.u_lin {
            plan.uniform = false;
        }
    }
    Ok(if first { None } else { Some(plan) })
}

#[cfg(target_arch = "x86_64")]
mod wave_avx2 {
    use super::*;
    use core::arch::x86_64::*;

    pub const ADDR_REPEAT: u8 = WAVE_ADDR_REPEAT;
    pub const ADDR_CLAMP: u8 = WAVE_ADDR_CLAMP;
    pub const ADDR_GENERAL: u8 = WAVE_ADDR_GENERAL;
    pub const ADDR_CLAMP_BORDER: u8 = WAVE_ADDR_CLAMP_BORDER;

    #[inline(always)]
    unsafe fn resolve_border_axis_8(
        raw: __m256i,
        size: i32,
        mode: u32,
        zero_i: __m256i,
        max_i: __m256i,
    ) -> (__m256i, __m256i) {
        if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER {
            let oob = _mm256_or_si256(_mm256_cmpgt_epi32(zero_i, raw), _mm256_cmpgt_epi32(raw, max_i));
            let safe = _mm256_min_epi32(_mm256_max_epi32(raw, zero_i), max_i);
            (safe, oob)
        } else {
            (wrap_vec8::<ADDR_GENERAL, false>(raw, size, mode, zero_i, max_i), zero_i)
        }
    }

    #[inline(always)]
    unsafe fn load_uv_pair(u_ptr: *const f32, v_ptr: *const f32, base: usize, pair_bits: u16) -> (__m256, __m256) {
        if pair_bits == 0b11 {
            (_mm256_loadu_ps(u_ptr.add(base)), _mm256_loadu_ps(v_ptr.add(base)))
        } else if (pair_bits & 1) != 0 {
            let u0 = _mm_loadu_ps(u_ptr.add(base));
            let v0 = _mm_loadu_ps(v_ptr.add(base));
            (_mm256_set_m128(u0, u0), _mm256_set_m128(v0, v0))
        } else {
            let u1 = _mm_loadu_ps(u_ptr.add(base + 4));
            let v1 = _mm_loadu_ps(v_ptr.add(base + 4));
            (_mm256_set_m128(u1, u1), _mm256_set_m128(v1, v1))
        }
    }

    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn wrap_vec8_slow(c: __m256i, size: i32, mode: u32) -> __m256i {
        let pow2 = (size & (size - 1)) == 0;
        let mut raw = [0i32; 8];
        let mut out = [0i32; 8];
        _mm256_storeu_si256(raw.as_mut_ptr() as *mut __m256i, c);
        for l in 0..8 {
            out[l] = wrap_fast_2d(raw[l], size, pow2, mode);
        }
        _mm256_loadu_si256(out.as_ptr() as *const __m256i)
    }

    #[inline(always)]
    unsafe fn wrap_vec8<const ADDR: u8, const POW2: bool>(
        c: __m256i,
        size: i32,
        mode: u32,
        zero_i: __m256i,
        max_i: __m256i,
    ) -> __m256i {
        if ADDR == ADDR_REPEAT && POW2 {
            _mm256_and_si256(c, max_i)
        } else if ADDR == ADDR_CLAMP {
            _mm256_min_epi32(_mm256_max_epi32(c, zero_i), max_i)
        } else if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT && (size & (size - 1)) == 0 {
            _mm256_and_si256(c, max_i)
        } else if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
            _mm256_min_epi32(_mm256_max_epi32(c, zero_i), max_i)
        } else {
            wrap_vec8_slow(c, size, mode)
        }
    }

    #[inline(always)]
    unsafe fn deinterleave_mask<const BGRA: bool>() -> __m256i {
        if BGRA {
            _mm256_setr_epi8(
                2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12, 3, 7, 11, 15,
                2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12, 3, 7, 11, 15,
            )
        } else {
            _mm256_setr_epi8(
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
            )
        }
    }

    #[inline(always)]
    unsafe fn mul_u16_div65535(d: __m256i, w: __m256i) -> __m256i {
        let hi = _mm256_mulhi_epu16(d, w);
        let lo = _mm256_mullo_epi16(d, w);
        let carry = _mm256_srli_epi16(_mm256_adds_epu16(lo, hi), 15);
        _mm256_add_epi16(hi, carry)
    }

    #[inline(always)]
    unsafe fn lerp_u16_fx16(a: __m256i, b: __m256i, w: __m256i, _iw: __m256i) -> __m256i {
        // Exact at endpoints (`a == b`, `w == 0`, `w == 65535`) with zero downward bias
        // (guarantees pure white `255` -> `65535` -> exact `1.0`).
        let diff_pos = _mm256_subs_epu16(b, a);
        let diff_neg = _mm256_subs_epu16(a, b);
        let step_pos = mul_u16_div65535(diff_pos, w);
        let step_neg = mul_u16_div65535(diff_neg, w);
        _mm256_adds_epu16(_mm256_subs_epu16(a, step_neg), step_pos)
    }

    #[inline(always)]
    unsafe fn weights_f32x8_to_u16_dup(f: __m256, scale_65535: __m256, all_ff: __m256i) -> (__m256i, __m256i) {
        let wi = _mm256_cvtps_epi32(_mm256_mul_ps(f, scale_65535));
        let w = _mm256_packus_epi32(wi, wi);
        let iw = _mm256_xor_si256(w, all_ff);
        (w, iw)
    }

    #[inline(always)]
    unsafe fn store_fx16_8_to_soa(
        rg: __m256i,
        ba: __m256i,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) {
        let rg_p = _mm256_permute4x64_epi64(rg, 0b11_01_10_00);
        let ba_p = _mm256_permute4x64_epi64(ba, 0b11_01_10_00);
        let inv = _mm256_set1_ps(1.0 / 65535.0);
        _mm256_storeu_ps(
            out_r,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(rg_p))), inv),
        );
        _mm256_storeu_ps(
            out_g,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(rg_p, 1))), inv),
        );
        _mm256_storeu_ps(
            out_b,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(ba_p))), inv),
        );
        _mm256_storeu_ps(
            out_a,
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(ba_p, 1))), inv),
        );
    }

    #[inline(always)]
    unsafe fn store_u8_8_to_soa<const BGRA: bool>(
        pv: __m256i,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) {
        let ff = _mm256_set1_epi32(0xFF);
        let inv = _mm256_set1_ps(1.0 / 255.0);
        let c0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(pv, ff)), inv);
        let c1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(pv, 8), ff)), inv);
        let c2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(pv, 16), ff)), inv);
        let c3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(pv, 24)), inv);
        if BGRA {
            _mm256_storeu_ps(out_r, c2);
            _mm256_storeu_ps(out_g, c1);
            _mm256_storeu_ps(out_b, c0);
            _mm256_storeu_ps(out_a, c3);
        } else {
            _mm256_storeu_ps(out_r, c0);
            _mm256_storeu_ps(out_g, c1);
            _mm256_storeu_ps(out_b, c2);
            _mm256_storeu_ps(out_a, c3);
        }
    }

    #[inline(always)]
    unsafe fn gather_bilinear_8(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        x0_v: __m256i,
        x1_v: __m256i,
        y0_v: __m256i,
        y1_v: __m256i,
    ) -> (__m256i, __m256i, __m256i, __m256i) {
        let fits_i32 = (mh as u64)
            .saturating_mul(stride as u64)
            .saturating_add((mw as u64).saturating_mul(4))
            <= i32::MAX as u64;
        let adj = _mm256_cmpeq_epi32(_mm256_add_epi32(x0_v, _mm256_set1_epi32(1)), x1_v);
        if _mm256_movemask_epi8(adj) == -1 {
            let mut q0 = [0i64; 8];
            let mut q1 = [0i64; 8];
            if fits_i32 {
                let stride_v = _mm256_set1_epi32(stride as i32);
                let xo_v = _mm256_slli_epi32(x0_v, 2);
                let off0_v = _mm256_add_epi32(_mm256_mullo_epi32(y0_v, stride_v), xo_v);
                let off1_v = _mm256_add_epi32(_mm256_mullo_epi32(y1_v, stride_v), xo_v);
                let mut off0 = [0u32; 8];
                let mut off1 = [0u32; 8];
                _mm256_storeu_si256(off0.as_mut_ptr() as *mut __m256i, off0_v);
                _mm256_storeu_si256(off1.as_mut_ptr() as *mut __m256i, off1_v);
                for l in 0..8 {
                    q0[l] = core::ptr::read_unaligned(base_ptr.add(off0[l] as usize) as *const i64);
                    q1[l] = core::ptr::read_unaligned(base_ptr.add(off1[l] as usize) as *const i64);
                }
            } else {
                let mut x0 = [0i32; 8];
                let mut y0 = [0i32; 8];
                let mut y1 = [0i32; 8];
                _mm256_storeu_si256(x0.as_mut_ptr() as *mut __m256i, x0_v);
                _mm256_storeu_si256(y0.as_mut_ptr() as *mut __m256i, y0_v);
                _mm256_storeu_si256(y1.as_mut_ptr() as *mut __m256i, y1_v);
                for l in 0..8 {
                    let xo = (x0[l] as usize) * 4;
                    q0[l] = core::ptr::read_unaligned(base_ptr.add((y0[l] as usize) * stride + xo) as *const i64);
                    q1[l] = core::ptr::read_unaligned(base_ptr.add((y1[l] as usize) * stride + xo) as *const i64);
                }
            }
            let a0 = _mm256_castsi256_ps(_mm256_setr_epi64x(q0[0], q0[1], q0[4], q0[5]));
            let b0 = _mm256_castsi256_ps(_mm256_setr_epi64x(q0[2], q0[3], q0[6], q0[7]));
            let a1 = _mm256_castsi256_ps(_mm256_setr_epi64x(q1[0], q1[1], q1[4], q1[5]));
            let b1 = _mm256_castsi256_ps(_mm256_setr_epi64x(q1[2], q1[3], q1[6], q1[7]));
            return (
                _mm256_castps_si256(_mm256_shuffle_ps(a0, b0, 0b10_00_10_00)),
                _mm256_castps_si256(_mm256_shuffle_ps(a0, b0, 0b11_01_11_01)),
                _mm256_castps_si256(_mm256_shuffle_ps(a1, b1, 0b10_00_10_00)),
                _mm256_castps_si256(_mm256_shuffle_ps(a1, b1, 0b11_01_11_01)),
            );
        }

        let mut x0 = [0i32; 8];
        let mut x1 = [0i32; 8];
        _mm256_storeu_si256(x0.as_mut_ptr() as *mut __m256i, x0_v);
        _mm256_storeu_si256(x1.as_mut_ptr() as *mut __m256i, x1_v);
        let mut p00 = [0u32; 8];
        let mut p10 = [0u32; 8];
        let mut p01 = [0u32; 8];
        let mut p11 = [0u32; 8];
        if fits_i32 {
            let stride_v = _mm256_set1_epi32(stride as i32);
            let mut y0_off = [0u32; 8];
            let mut y1_off = [0u32; 8];
            _mm256_storeu_si256(y0_off.as_mut_ptr() as *mut __m256i, _mm256_mullo_epi32(y0_v, stride_v));
            _mm256_storeu_si256(y1_off.as_mut_ptr() as *mut __m256i, _mm256_mullo_epi32(y1_v, stride_v));
            for l in 0..8 {
                let r0 = base_ptr.add(y0_off[l] as usize);
                let r1 = base_ptr.add(y1_off[l] as usize);
                let xo0 = (x0[l] as usize) * 4;
                let xo1 = (x1[l] as usize) * 4;
                p00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
                p10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
                p01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
                p11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
            }
        } else {
            let mut y0 = [0i32; 8];
            let mut y1 = [0i32; 8];
            _mm256_storeu_si256(y0.as_mut_ptr() as *mut __m256i, y0_v);
            _mm256_storeu_si256(y1.as_mut_ptr() as *mut __m256i, y1_v);
            for l in 0..8 {
                let r0 = base_ptr.add((y0[l] as usize) * stride);
                let r1 = base_ptr.add((y1[l] as usize) * stride);
                let xo0 = (x0[l] as usize) * 4;
                let xo1 = (x1[l] as usize) * 4;
                p00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
                p10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
                p01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
                p11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
            }
        }
        (
            _mm256_loadu_si256(p00.as_ptr() as *const __m256i),
            _mm256_loadu_si256(p10.as_ptr() as *const __m256i),
            _mm256_loadu_si256(p01.as_ptr() as *const __m256i),
            _mm256_loadu_si256(p11.as_ptr() as *const __m256i),
        )
    }

    #[inline(always)]
    unsafe fn sample_level_8_nearest_packed<const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        border_u32: u32,
        uv: __m256,
        vv: __m256,
    ) -> __m256i {
        let zero_i = _mm256_setzero_si256();
        let max_w_i = _mm256_set1_epi32(mw - 1);
        let max_h_i = _mm256_set1_epi32(mh - 1);
        let fu = _mm256_mul_ps(uv, _mm256_set1_ps(mw as f32));
        let fv = _mm256_mul_ps(vv, _mm256_set1_ps(mh as f32));
        let ix_raw = _mm256_cvttps_epi32(_mm256_floor_ps(fu));
        let iy_raw = _mm256_cvttps_epi32(_mm256_floor_ps(fv));
        let (ix_v, iy_v, oob) = if ADDR == ADDR_CLAMP_BORDER {
            let (ix_s, oob_x) = resolve_border_axis_8(ix_raw, mw, au, zero_i, max_w_i);
            let (iy_s, oob_y) = resolve_border_axis_8(iy_raw, mh, av, zero_i, max_h_i);
            (ix_s, iy_s, _mm256_or_si256(oob_x, oob_y))
        } else {
            (
                wrap_vec8::<ADDR, POW2>(ix_raw, mw, au, zero_i, max_w_i),
                wrap_vec8::<ADDR, POW2>(iy_raw, mh, av, zero_i, max_h_i),
                zero_i,
            )
        };
        let mut ix = [0i32; 8];
        let mut iy = [0i32; 8];
        _mm256_storeu_si256(ix.as_mut_ptr() as *mut __m256i, ix_v);
        _mm256_storeu_si256(iy.as_mut_ptr() as *mut __m256i, iy_v);
        let mut p = [0u32; 8];
        for l in 0..8 {
            p[l] = core::ptr::read_unaligned(
                base_ptr.add((iy[l] as usize) * stride + (ix[l] as usize) * 4) as *const u32,
            );
        }
        let mut pv = _mm256_loadu_si256(p.as_ptr() as *const __m256i);
        if ADDR == ADDR_CLAMP_BORDER && _mm256_testz_si256(oob, oob) == 0 {
            pv = _mm256_blendv_epi8(pv, _mm256_set1_epi32(border_u32 as i32), oob);
        }
        pv
    }

    /// 8-wide unsigned 0.16 fixed-point bilinear filter returning `(rg16, ba16)`.
    #[inline(always)]
    unsafe fn sample_level_8_fx16<const BGRA: bool, const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        border_u32: u32,
        uv: __m256,
        vv: __m256,
    ) -> (__m256i, __m256i) {
        let shuf = deinterleave_mask::<BGRA>();
        if !LINEAR {
            let pv = sample_level_8_nearest_packed::<ADDR, POW2>(
                base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
            );
            let s = _mm256_shuffle_epi8(pv, shuf);
            return (_mm256_unpacklo_epi8(s, s), _mm256_unpackhi_epi8(s, s));
        }
        let zero_i = _mm256_setzero_si256();
        let one_i = _mm256_set1_epi32(1);
        let max_w_i = _mm256_set1_epi32(mw - 1);
        let max_h_i = _mm256_set1_epi32(mh - 1);
        let half = _mm256_set1_ps(0.5);
        let su = _mm256_sub_ps(_mm256_mul_ps(uv, _mm256_set1_ps(mw as f32)), half);
        let sv = _mm256_sub_ps(_mm256_mul_ps(vv, _mm256_set1_ps(mh as f32)), half);
        let flu = _mm256_floor_ps(su);
        let flv = _mm256_floor_ps(sv);
        let fx = _mm256_sub_ps(su, flu);
        let fy = _mm256_sub_ps(sv, flv);
        let x0_raw = _mm256_cvttps_epi32(flu);
        let y0_raw = _mm256_cvttps_epi32(flv);
        let x1_raw = _mm256_add_epi32(x0_raw, one_i);
        let y1_raw = _mm256_add_epi32(y0_raw, one_i);
        let (p00, p10, p01, p11) = if ADDR == ADDR_CLAMP_BORDER {
            let (x0_v, oob_x0) = resolve_border_axis_8(x0_raw, mw, au, zero_i, max_w_i);
            let (x1_v, oob_x1) = resolve_border_axis_8(x1_raw, mw, au, zero_i, max_w_i);
            let (y0_v, oob_y0) = resolve_border_axis_8(y0_raw, mh, av, zero_i, max_h_i);
            let (y1_v, oob_y1) = resolve_border_axis_8(y1_raw, mh, av, zero_i, max_h_i);
            let (mut q00, mut q10, mut q01, mut q11) =
                gather_bilinear_8(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
            let any_oob = _mm256_or_si256(
                _mm256_or_si256(oob_x0, oob_x1),
                _mm256_or_si256(oob_y0, oob_y1),
            );
            if _mm256_testz_si256(any_oob, any_oob) == 0 {
                let bv = _mm256_set1_epi32(border_u32 as i32);
                q00 = _mm256_blendv_epi8(q00, bv, _mm256_or_si256(oob_x0, oob_y0));
                q10 = _mm256_blendv_epi8(q10, bv, _mm256_or_si256(oob_x1, oob_y0));
                q01 = _mm256_blendv_epi8(q01, bv, _mm256_or_si256(oob_x0, oob_y1));
                q11 = _mm256_blendv_epi8(q11, bv, _mm256_or_si256(oob_x1, oob_y1));
            }
            (q00, q10, q01, q11)
        } else {
            let x0_v = wrap_vec8::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
            let x1_v = wrap_vec8::<ADDR, POW2>(x1_raw, mw, au, zero_i, max_w_i);
            let y0_v = wrap_vec8::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
            let y1_v = wrap_vec8::<ADDR, POW2>(y1_raw, mh, av, zero_i, max_h_i);
            gather_bilinear_8(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v)
        };
        let s00 = _mm256_shuffle_epi8(p00, shuf);
        let s10 = _mm256_shuffle_epi8(p10, shuf);
        let s01 = _mm256_shuffle_epi8(p01, shuf);
        let s11 = _mm256_shuffle_epi8(p11, shuf);

        let scale_65535 = _mm256_set1_ps(65535.0);
        let all_ff = _mm256_set1_epi16(-1);
        let (fxw, ifxw) = weights_f32x8_to_u16_dup(fx, scale_65535, all_ff);
        let (fyw, ifyw) = weights_f32x8_to_u16_dup(fy, scale_65535, all_ff);

        let rg_top = lerp_u16_fx16(_mm256_unpacklo_epi8(s00, s00), _mm256_unpacklo_epi8(s10, s10), fxw, ifxw);
        let rg_bot = lerp_u16_fx16(_mm256_unpacklo_epi8(s01, s01), _mm256_unpacklo_epi8(s11, s11), fxw, ifxw);
        let ba_top = lerp_u16_fx16(_mm256_unpackhi_epi8(s00, s00), _mm256_unpackhi_epi8(s10, s10), fxw, ifxw);
        let ba_bot = lerp_u16_fx16(_mm256_unpackhi_epi8(s01, s01), _mm256_unpackhi_epi8(s11, s11), fxw, ifxw);

        (lerp_u16_fx16(rg_top, rg_bot, fyw, ifyw), lerp_u16_fx16(ba_top, ba_bot, fyw, ifyw))
    }

    /// Pure-SIMD AVX2+FMA 8-wide sRGB u8 -> linear f32 decode directly from packed RGBA/BGRA
    /// `__m256i` lanes (zero stack stores, zero LUT gathers).
    ///
    /// Uses the exact IEC 61966-2-1 linear toe (`u <= 10`) and a weighted degree-4 minimax
    /// polynomial on `u in [11..=255]` pinned to exact endpoints `0 -> 0.0` and `255 -> 1.0`:
    /// max error `0.156` sRGB LSB (`3.16e-4` linear), `0/256` 8-bit roundtrip mismatches.
    #[inline(always)]
    unsafe fn srgb_ch8<const SHIFT: i32>(pv: __m256i) -> __m256 {
        let byte_i = if SHIFT == 0 {
            _mm256_and_si256(pv, _mm256_set1_epi32(0xFF))
        } else {
            _mm256_and_si256(_mm256_srli_epi32::<SHIFT>(pv), _mm256_set1_epi32(0xFF))
        };
        let x = _mm256_cvtepi32_ps(byte_i);
        let lin = _mm256_mul_ps(x, _mm256_set1_ps(1.0 / (12.92 * 255.0)));
        let p = _mm256_fmadd_ps(
            x,
            _mm256_set1_ps(-2.4067133702621035e-11),
            _mm256_set1_ps(3.012223359633026e-8),
        );
        let p = _mm256_fmadd_ps(x, p, _mm256_set1_ps(8.851636266626883e-6));
        let p = _mm256_fmadd_ps(x, p, _mm256_set1_ps(1.001241835183464e-4));
        let p = _mm256_fmadd_ps(x, p, _mm256_set1_ps(1.1845231056213379e-3));
        let is_pow = _mm256_castsi256_ps(_mm256_cmpgt_epi32(byte_i, _mm256_set1_epi32(10)));
        _mm256_blendv_ps(lin, p, is_pow)
    }

    #[inline(always)]
    unsafe fn srgb_r<const BGRA: bool>(pv: __m256i) -> __m256 {
        if BGRA {
            srgb_ch8::<16>(pv)
        } else {
            srgb_ch8::<0>(pv)
        }
    }

    #[inline(always)]
    unsafe fn srgb_b<const BGRA: bool>(pv: __m256i) -> __m256 {
        if BGRA {
            srgb_ch8::<0>(pv)
        } else {
            srgb_ch8::<16>(pv)
        }
    }

    #[inline(always)]
    unsafe fn sample_level_8_srgb<const BGRA: bool, const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        border_u32: u32,
        uv: __m256,
        vv: __m256,
    ) -> (__m256, __m256, __m256, __m256) {
        let inv = _mm256_set1_ps(1.0 / 255.0);
        if !LINEAR {
            let pv = sample_level_8_nearest_packed::<ADDR, POW2>(
                base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
            );
            let r = srgb_r::<BGRA>(pv);
            let g = srgb_ch8::<8>(pv);
            let b = srgb_b::<BGRA>(pv);
            let a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(pv)), inv);
            return (r, g, b, a);
        }
        let zero_i = _mm256_setzero_si256();
        let one_i = _mm256_set1_epi32(1);
        let max_w_i = _mm256_set1_epi32(mw - 1);
        let max_h_i = _mm256_set1_epi32(mh - 1);
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let su = _mm256_sub_ps(_mm256_mul_ps(uv, _mm256_set1_ps(mw as f32)), half);
        let sv = _mm256_sub_ps(_mm256_mul_ps(vv, _mm256_set1_ps(mh as f32)), half);
        let flu = _mm256_floor_ps(su);
        let flv = _mm256_floor_ps(sv);
        let fx = _mm256_sub_ps(su, flu);
        let fy = _mm256_sub_ps(sv, flv);
        let ifx = _mm256_sub_ps(one, fx);
        let ify = _mm256_sub_ps(one, fy);
        let x0_raw = _mm256_cvttps_epi32(flu);
        let y0_raw = _mm256_cvttps_epi32(flv);
        let x1_raw = _mm256_add_epi32(x0_raw, one_i);
        let y1_raw = _mm256_add_epi32(y0_raw, one_i);
        let (p00_v, p10_v, p01_v, p11_v) = if ADDR == ADDR_CLAMP_BORDER {
            let (x0_v, oob_x0) = resolve_border_axis_8(x0_raw, mw, au, zero_i, max_w_i);
            let (x1_v, oob_x1) = resolve_border_axis_8(x1_raw, mw, au, zero_i, max_w_i);
            let (y0_v, oob_y0) = resolve_border_axis_8(y0_raw, mh, av, zero_i, max_h_i);
            let (y1_v, oob_y1) = resolve_border_axis_8(y1_raw, mh, av, zero_i, max_h_i);
            let (mut q00, mut q10, mut q01, mut q11) =
                gather_bilinear_8(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
            let any_oob = _mm256_or_si256(
                _mm256_or_si256(oob_x0, oob_x1),
                _mm256_or_si256(oob_y0, oob_y1),
            );
            if _mm256_testz_si256(any_oob, any_oob) == 0 {
                let bv = _mm256_set1_epi32(border_u32 as i32);
                q00 = _mm256_blendv_epi8(q00, bv, _mm256_or_si256(oob_x0, oob_y0));
                q10 = _mm256_blendv_epi8(q10, bv, _mm256_or_si256(oob_x1, oob_y0));
                q01 = _mm256_blendv_epi8(q01, bv, _mm256_or_si256(oob_x0, oob_y1));
                q11 = _mm256_blendv_epi8(q11, bv, _mm256_or_si256(oob_x1, oob_y1));
            }
            (q00, q10, q01, q11)
        } else {
            let x0_v = wrap_vec8::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
            let x1_v = wrap_vec8::<ADDR, POW2>(x1_raw, mw, au, zero_i, max_w_i);
            let y0_v = wrap_vec8::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
            let y1_v = wrap_vec8::<ADDR, POW2>(y1_raw, mh, av, zero_i, max_h_i);
            gather_bilinear_8(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v)
        };
        let w00 = _mm256_mul_ps(ifx, ify);
        let w10 = _mm256_mul_ps(fx, ify);
        let w01 = _mm256_mul_ps(ifx, fy);
        let w11 = _mm256_mul_ps(fx, fy);
        let r = _mm256_fmadd_ps(
            srgb_r::<BGRA>(p00_v),
            w00,
            _mm256_fmadd_ps(
                srgb_r::<BGRA>(p10_v),
                w10,
                _mm256_fmadd_ps(
                    srgb_r::<BGRA>(p01_v),
                    w01,
                    _mm256_mul_ps(srgb_r::<BGRA>(p11_v), w11),
                ),
            ),
        );
        let g = _mm256_fmadd_ps(
            srgb_ch8::<8>(p00_v),
            w00,
            _mm256_fmadd_ps(
                srgb_ch8::<8>(p10_v),
                w10,
                _mm256_fmadd_ps(
                    srgb_ch8::<8>(p01_v),
                    w01,
                    _mm256_mul_ps(srgb_ch8::<8>(p11_v), w11),
                ),
            ),
        );
        let b = _mm256_fmadd_ps(
            srgb_b::<BGRA>(p00_v),
            w00,
            _mm256_fmadd_ps(
                srgb_b::<BGRA>(p10_v),
                w10,
                _mm256_fmadd_ps(
                    srgb_b::<BGRA>(p01_v),
                    w01,
                    _mm256_mul_ps(srgb_b::<BGRA>(p11_v), w11),
                ),
            ),
        );
        let a = _mm256_mul_ps(
            _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p00_v)),
                w00,
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p10_v)),
                    w10,
                    _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p01_v)),
                        w01,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p11_v)), w11),
                    ),
                ),
            ),
            inv,
        );
        (r, g, b, a)
    }

    /// 8-wide AVX2+FMA nearest/bilinear sampler for `VK_FORMAT_A2B10G10R10_UNORM_PACK32`
    /// (`[9:0]=R`, `[19:10]=G`, `[29:20]=B`, `[31:30]=A`).
    #[inline(always)]
    unsafe fn sample_level_8_a2b10g10r10<const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        uv: __m256,
        vv: __m256,
    ) -> (__m256, __m256, __m256, __m256) {
        let m3ff = _mm256_set1_epi32(0x3FF);
        let inv1023 = _mm256_set1_ps(1.0 / 1023.0);
        let inv3 = _mm256_set1_ps(1.0 / 3.0);
        if !LINEAR {
            let pv = sample_level_8_nearest_packed::<ADDR, POW2>(
                base_ptr, mw, mh, stride, au, av, 0, uv, vv,
            );
            let r = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(pv, m3ff)), inv1023);
            let g = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<10>(pv), m3ff)),
                inv1023,
            );
            let b = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<20>(pv), m3ff)),
                inv1023,
            );
            let a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<30>(pv)), inv3);
            return (r, g, b, a);
        }
        let zero_i = _mm256_setzero_si256();
        let one_i = _mm256_set1_epi32(1);
        let max_w_i = _mm256_set1_epi32(mw - 1);
        let max_h_i = _mm256_set1_epi32(mh - 1);
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let su = _mm256_sub_ps(_mm256_mul_ps(uv, _mm256_set1_ps(mw as f32)), half);
        let sv = _mm256_sub_ps(_mm256_mul_ps(vv, _mm256_set1_ps(mh as f32)), half);
        let flu = _mm256_floor_ps(su);
        let flv = _mm256_floor_ps(sv);
        let fx = _mm256_sub_ps(su, flu);
        let fy = _mm256_sub_ps(sv, flv);
        let ifx = _mm256_sub_ps(one, fx);
        let ify = _mm256_sub_ps(one, fy);
        let x0_raw = _mm256_cvttps_epi32(flu);
        let y0_raw = _mm256_cvttps_epi32(flv);
        let x0_v = wrap_vec8::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
        let x1_v = wrap_vec8::<ADDR, POW2>(_mm256_add_epi32(x0_raw, one_i), mw, au, zero_i, max_w_i);
        let y0_v = wrap_vec8::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
        let y1_v = wrap_vec8::<ADDR, POW2>(_mm256_add_epi32(y0_raw, one_i), mh, av, zero_i, max_h_i);

        let (p00, p10, p01, p11) =
            gather_bilinear_8(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
        let w00 = _mm256_mul_ps(ifx, ify);
        let w10 = _mm256_mul_ps(fx, ify);
        let w01 = _mm256_mul_ps(ifx, fy);
        let w11 = _mm256_mul_ps(fx, fy);

        let w00_10 = _mm256_mul_ps(w00, inv1023);
        let w10_10 = _mm256_mul_ps(w10, inv1023);
        let w01_10 = _mm256_mul_ps(w01, inv1023);
        let w11_10 = _mm256_mul_ps(w11, inv1023);

        let r = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_and_si256(p00, m3ff)),
            w00_10,
            _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(p10, m3ff)),
                w10_10,
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(p01, m3ff)),
                    w01_10,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(p11, m3ff)), w11_10),
                ),
            ),
        );
        let g = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<10>(p00), m3ff)),
            w00_10,
            _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<10>(p10), m3ff)),
                w10_10,
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<10>(p01), m3ff)),
                    w01_10,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<10>(p11), m3ff)),
                        w11_10,
                    ),
                ),
            ),
        );
        let b = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<20>(p00), m3ff)),
            w00_10,
            _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<20>(p10), m3ff)),
                w10_10,
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<20>(p01), m3ff)),
                    w01_10,
                    _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<20>(p11), m3ff)),
                        w11_10,
                    ),
                ),
            ),
        );
        let a = _mm256_mul_ps(
            _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_srli_epi32::<30>(p00)),
                w00,
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_srli_epi32::<30>(p10)),
                    w10,
                    _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_srli_epi32::<30>(p01)),
                        w01,
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<30>(p11)), w11),
                    ),
                ),
            ),
            inv3,
        );
        (r, g, b, a)
    }

    #[inline(always)]
    unsafe fn run_single_level_wave_a2b10g10r10<
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        u_ptr: *const f32,
        v_ptr: *const f32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            let pair_bits = rem_mask & 0b11;
            rem_mask >>= 2;
            if pair_bits != 0 {
                let (uv, vv) = load_uv_pair(u_ptr, v_ptr, base, pair_bits);
                let (r, g, b, a) = sample_level_8_a2b10g10r10::<LINEAR, ADDR, POW2>(
                    base_ptr, mw, mh, stride, au, av, uv, vv,
                );
                _mm256_storeu_ps(out_r.add(base), r);
                _mm256_storeu_ps(out_g.add(base), g);
                _mm256_storeu_ps(out_b.add(base), b);
                _mm256_storeu_ps(out_a.add(base), a);
            }
            base += 8;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sample_wave_2d_single_mip_a2b10g10r10<
        const LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let (base_ptr, mw, mh, stride) = level_info(img, 0, 0);
        let au = samp.address_u;
        let av = samp.address_v;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();
        if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
            run_single_level_wave_a2b10g10r10::<LINEAR, ADDR_REPEAT, true>(
                base_ptr, mw, mh, stride, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                qmask,
            );
        } else {
            run_single_level_wave_a2b10g10r10::<LINEAR, ADDR, false>(
                base_ptr, mw, mh, stride, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                qmask,
            );
        }
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sample_wave_2d_mip_a2b10g10r10<
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let au = samp.address_u;
        let av = samp.address_v;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();

        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            out_r,
            out_g,
            out_a,
            n_lanes,
            qmask,
            MIP_LINEAR,
            MAG_LINEAR,
            MIN_LINEAR,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };
        let uniform = plan.uniform;
        let any_blend = plan.any_blend;
        let u_m0 = plan.u_m0;
        let u_m1 = plan.u_m1;
        let u_lin = plan.u_lin;
        let frac_arr = plan.frac;

        if uniform && (!MIP_LINEAR || !any_blend) {
            let (bp, mw, mh, st) = level_info(img, u_m0, 0);
            let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
            match (u_lin, pow2) {
                (true, true) => run_single_level_wave_a2b10g10r10::<true, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (true, false) => run_single_level_wave_a2b10g10r10::<true, ADDR, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, true) => run_single_level_wave_a2b10g10r10::<false, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, false) => run_single_level_wave_a2b10g10r10::<false, ADDR, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        if uniform {
            let (bp0, mw0, mh0, st0) = level_info(img, u_m0, 0);
            let (bp1, mw1, mh1, st1) = level_info(img, u_m1, 0);
            let pow2 = ADDR == ADDR_REPEAT
                && (mw0 & (mw0 - 1)) == 0
                && (mh0 & (mh0 - 1)) == 0
                && (mw1 & (mw1 - 1)) == 0
                && (mh1 & (mh1 - 1)) == 0;
            macro_rules! tri_a2b10 {
                ($lin:expr, $addr:expr, $p2:expr) => {{
                    let mut base = 0usize;
                    let mut q = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        let pair_bits = rem_mask & 0b11;
                        rem_mask >>= 2;
                        if pair_bits != 0 {
                            let (uv, vv) = load_uv_pair(out_r, out_g, base, pair_bits);
                            let f0 = if (pair_bits & 1) != 0 { frac_arr[q] } else { frac_arr[q + 1] };
                            let f1 = if (pair_bits & 2) != 0 { frac_arr[q + 1] } else { f0 };
                            let (r0, g0, b0, a0) = sample_level_8_a2b10g10r10::<$lin, $addr, $p2>(
                                bp0, mw0, mh0, st0, au, av, uv, vv,
                            );
                            let (r1, g1, b1, a1) = sample_level_8_a2b10g10r10::<$lin, $addr, $p2>(
                                bp1, mw1, mh1, st1, au, av, uv, vv,
                            );
                            let tv = _mm256_set_m128(_mm_set1_ps(f1), _mm_set1_ps(f0));
                            _mm256_storeu_ps(out_r.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(r1, r0), r0));
                            _mm256_storeu_ps(out_g.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(g1, g0), g0));
                            _mm256_storeu_ps(out_b.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(b1, b0), b0));
                            _mm256_storeu_ps(out_a.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(a1, a0), a0));
                        }
                        base += 8;
                        q += 2;
                    }
                }};
            }
            match (u_lin, pow2) {
                (true, true) => tri_a2b10!(true, ADDR_REPEAT, true),
                (true, false) => tri_a2b10!(true, ADDR, false),
                (false, true) => tri_a2b10!(false, ADDR_REPEAT, true),
                (false, false) => tri_a2b10!(false, ADDR, false),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        sample_wave_fallback_nonuniform(req);
    }

    /// 8-wide AVX2+FMA nearest/bilinear single-channel sampler for `VK_FORMAT_R8_UNORM` and
    /// `VK_FORMAT_A8_UNORM` (1 byte/texel, zero OOB reads at texture borders).
    #[inline(always)]
    unsafe fn sample_level_8_r8_unorm<const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        uv: __m256,
        vv: __m256,
    ) -> __m256 {
        let zero_i = _mm256_setzero_si256();
        let max_w_i = _mm256_set1_epi32(mw - 1);
        let max_h_i = _mm256_set1_epi32(mh - 1);
        let inv255 = _mm256_set1_ps(1.0 / 255.0);
        if !LINEAR {
            let fu = _mm256_mul_ps(uv, _mm256_set1_ps(mw as f32));
            let fv = _mm256_mul_ps(vv, _mm256_set1_ps(mh as f32));
            let ix_v = wrap_vec8::<ADDR, POW2>(
                _mm256_cvttps_epi32(_mm256_floor_ps(fu)),
                mw,
                au,
                zero_i,
                max_w_i,
            );
            let iy_v = wrap_vec8::<ADDR, POW2>(
                _mm256_cvttps_epi32(_mm256_floor_ps(fv)),
                mh,
                av,
                zero_i,
                max_h_i,
            );
            let mut ix = [0i32; 8];
            let mut iy = [0i32; 8];
            _mm256_storeu_si256(ix.as_mut_ptr() as *mut __m256i, ix_v);
            _mm256_storeu_si256(iy.as_mut_ptr() as *mut __m256i, iy_v);
            let mut p = [0i32; 8];
            for l in 0..8 {
                p[l] = *base_ptr.add((iy[l] as usize) * stride + (ix[l] as usize)) as i32;
            }
            let pv = _mm256_loadu_si256(p.as_ptr() as *const __m256i);
            return _mm256_mul_ps(_mm256_cvtepi32_ps(pv), inv255);
        }
        let one_i = _mm256_set1_epi32(1);
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let su = _mm256_sub_ps(_mm256_mul_ps(uv, _mm256_set1_ps(mw as f32)), half);
        let sv = _mm256_sub_ps(_mm256_mul_ps(vv, _mm256_set1_ps(mh as f32)), half);
        let flu = _mm256_floor_ps(su);
        let flv = _mm256_floor_ps(sv);
        let fx = _mm256_sub_ps(su, flu);
        let fy = _mm256_sub_ps(sv, flv);
        let ifx = _mm256_sub_ps(one, fx);
        let ify = _mm256_sub_ps(one, fy);
        let x0_raw = _mm256_cvttps_epi32(flu);
        let y0_raw = _mm256_cvttps_epi32(flv);
        let x0_v = wrap_vec8::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
        let x1_v = wrap_vec8::<ADDR, POW2>(_mm256_add_epi32(x0_raw, one_i), mw, au, zero_i, max_w_i);
        let y0_v = wrap_vec8::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
        let y1_v = wrap_vec8::<ADDR, POW2>(_mm256_add_epi32(y0_raw, one_i), mh, av, zero_i, max_h_i);

        let mut x0 = [0i32; 8];
        let mut x1 = [0i32; 8];
        let mut y0 = [0i32; 8];
        let mut y1 = [0i32; 8];
        _mm256_storeu_si256(x0.as_mut_ptr() as *mut __m256i, x0_v);
        _mm256_storeu_si256(x1.as_mut_ptr() as *mut __m256i, x1_v);
        _mm256_storeu_si256(y0.as_mut_ptr() as *mut __m256i, y0_v);
        _mm256_storeu_si256(y1.as_mut_ptr() as *mut __m256i, y1_v);
        let mut a00 = [0i32; 8];
        let mut a10 = [0i32; 8];
        let mut a01 = [0i32; 8];
        let mut a11 = [0i32; 8];
        for l in 0..8 {
            let r0 = base_ptr.add((y0[l] as usize) * stride);
            let r1 = base_ptr.add((y1[l] as usize) * stride);
            let ix0 = x0[l] as usize;
            let ix1 = x1[l] as usize;
            a00[l] = *r0.add(ix0) as i32;
            a10[l] = *r0.add(ix1) as i32;
            a01[l] = *r1.add(ix0) as i32;
            a11[l] = *r1.add(ix1) as i32;
        }
        let p00 = _mm256_cvtepi32_ps(_mm256_loadu_si256(a00.as_ptr() as *const __m256i));
        let p10 = _mm256_cvtepi32_ps(_mm256_loadu_si256(a10.as_ptr() as *const __m256i));
        let p01 = _mm256_cvtepi32_ps(_mm256_loadu_si256(a01.as_ptr() as *const __m256i));
        let p11 = _mm256_cvtepi32_ps(_mm256_loadu_si256(a11.as_ptr() as *const __m256i));
        let top = _mm256_fmadd_ps(p10, fx, _mm256_mul_ps(p00, ifx));
        let bot = _mm256_fmadd_ps(p11, fx, _mm256_mul_ps(p01, ifx));
        _mm256_mul_ps(_mm256_fmadd_ps(bot, fy, _mm256_mul_ps(top, ify)), inv255)
    }

    #[inline(always)]
    unsafe fn run_single_level_wave_r8_unorm<
        const IS_ALPHA: bool,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        u_ptr: *const f32,
        v_ptr: *const f32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            let pair_bits = rem_mask & 0b11;
            rem_mask >>= 2;
            if pair_bits != 0 {
                let (uv, vv) = load_uv_pair(u_ptr, v_ptr, base, pair_bits);
                let ch = sample_level_8_r8_unorm::<LINEAR, ADDR, POW2>(
                    base_ptr, mw, mh, stride, au, av, uv, vv,
                );
                if IS_ALPHA {
                    _mm256_storeu_ps(out_r.add(base), zero);
                    _mm256_storeu_ps(out_g.add(base), zero);
                    _mm256_storeu_ps(out_b.add(base), zero);
                    _mm256_storeu_ps(out_a.add(base), ch);
                } else {
                    _mm256_storeu_ps(out_r.add(base), ch);
                    _mm256_storeu_ps(out_g.add(base), zero);
                    _mm256_storeu_ps(out_b.add(base), zero);
                    _mm256_storeu_ps(out_a.add(base), one);
                }
            }
            base += 8;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sample_wave_2d_single_mip_r8_unorm<
        const IS_ALPHA: bool,
        const LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let (base_ptr, mw, mh, stride) = level_info(img, 0, 0);
        let au = samp.address_u;
        let av = samp.address_v;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();
        if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
            run_single_level_wave_r8_unorm::<IS_ALPHA, LINEAR, ADDR_REPEAT, true>(
                base_ptr, mw, mh, stride, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                qmask,
            );
        } else {
            run_single_level_wave_r8_unorm::<IS_ALPHA, LINEAR, ADDR, false>(
                base_ptr, mw, mh, stride, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                qmask,
            );
        }
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sample_wave_2d_mip_r8_unorm<
        const IS_ALPHA: bool,
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let au = samp.address_u;
        let av = samp.address_v;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();

        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            out_r,
            out_g,
            out_a,
            n_lanes,
            qmask,
            MIP_LINEAR,
            MAG_LINEAR,
            MIN_LINEAR,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };
        let uniform = plan.uniform;
        let any_blend = plan.any_blend;
        let u_m0 = plan.u_m0;
        let u_m1 = plan.u_m1;
        let u_lin = plan.u_lin;
        let frac_arr = plan.frac;

        if uniform && (!MIP_LINEAR || !any_blend) {
            let (bp, mw, mh, st) = level_info(img, u_m0, 0);
            let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
            match (u_lin, pow2) {
                (true, true) => run_single_level_wave_r8_unorm::<IS_ALPHA, true, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (true, false) => run_single_level_wave_r8_unorm::<IS_ALPHA, true, ADDR, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, true) => {
                    run_single_level_wave_r8_unorm::<IS_ALPHA, false, ADDR_REPEAT, true>(
                        bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                        qmask,
                    )
                }
                (false, false) => run_single_level_wave_r8_unorm::<IS_ALPHA, false, ADDR, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        if uniform {
            let (bp0, mw0, mh0, st0) = level_info(img, u_m0, 0);
            let (bp1, mw1, mh1, st1) = level_info(img, u_m1, 0);
            let pow2 = ADDR == ADDR_REPEAT
                && (mw0 & (mw0 - 1)) == 0
                && (mh0 & (mh0 - 1)) == 0
                && (mw1 & (mw1 - 1)) == 0
                && (mh1 & (mh1 - 1)) == 0;
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            macro_rules! tri_r8 {
                ($lin:expr, $addr:expr, $p2:expr) => {{
                    let mut base = 0usize;
                    let mut q = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        let pair_bits = rem_mask & 0b11;
                        rem_mask >>= 2;
                        if pair_bits != 0 {
                            let (uv, vv) = load_uv_pair(out_r, out_g, base, pair_bits);
                            let f0 = if (pair_bits & 1) != 0 { frac_arr[q] } else { frac_arr[q + 1] };
                            let f1 = if (pair_bits & 2) != 0 { frac_arr[q + 1] } else { f0 };
                            let c0 = sample_level_8_r8_unorm::<$lin, $addr, $p2>(
                                bp0, mw0, mh0, st0, au, av, uv, vv,
                            );
                            let c1 = sample_level_8_r8_unorm::<$lin, $addr, $p2>(
                                bp1, mw1, mh1, st1, au, av, uv, vv,
                            );
                            let tv = _mm256_set_m128(_mm_set1_ps(f1), _mm_set1_ps(f0));
                            let ch = _mm256_fmadd_ps(tv, _mm256_sub_ps(c1, c0), c0);
                            if IS_ALPHA {
                                _mm256_storeu_ps(out_r.add(base), zero);
                                _mm256_storeu_ps(out_g.add(base), zero);
                                _mm256_storeu_ps(out_b.add(base), zero);
                                _mm256_storeu_ps(out_a.add(base), ch);
                            } else {
                                _mm256_storeu_ps(out_r.add(base), ch);
                                _mm256_storeu_ps(out_g.add(base), zero);
                                _mm256_storeu_ps(out_b.add(base), zero);
                                _mm256_storeu_ps(out_a.add(base), one);
                            }
                        }
                        base += 8;
                        q += 2;
                    }
                }};
            }
            match (u_lin, pow2) {
                (true, true) => tri_r8!(true, ADDR_REPEAT, true),
                (true, false) => tri_r8!(true, ADDR, false),
                (false, true) => tri_r8!(false, ADDR_REPEAT, true),
                (false, false) => tri_r8!(false, ADDR, false),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        sample_wave_fallback_nonuniform(req);
    }

    #[cfg(test)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn test_srgb_ch8_all_256(out: &mut [f32; 256]) {
        for base in (0..256).step_by(8) {
            let v = _mm256_setr_epi32(
                base as i32,
                (base + 1) as i32,
                (base + 2) as i32,
                (base + 3) as i32,
                (base + 4) as i32,
                (base + 5) as i32,
                (base + 6) as i32,
                (base + 7) as i32,
            );
            let lin = srgb_ch8::<0>(v);
            _mm256_storeu_ps(out.as_mut_ptr().add(base), lin);
        }
    }

    #[inline(always)]
    unsafe fn level_info(
        img: &DescriptorImageBinding,
        mip: u32,
        layer: u32,
    ) -> (*const u8, i32, i32, usize) {
        wave_level_info(img, mip, layer)
    }

    #[inline(always)]
    unsafe fn run_single_level_wave<const BGRA: bool, const SRGB: bool, const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        border_u32: u32,
        u_ptr: *const f32,
        v_ptr: *const f32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            let pair_bits = rem_mask & 0b11;
            rem_mask >>= 2;
            if pair_bits != 0 {
                let (uv, vv) = load_uv_pair(u_ptr, v_ptr, base, pair_bits);
                if SRGB {
                    let (r, g, b, a) = sample_level_8_srgb::<BGRA, LINEAR, ADDR, POW2>(
                        base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
                    );
                    _mm256_storeu_ps(out_r.add(base), r);
                    _mm256_storeu_ps(out_g.add(base), g);
                    _mm256_storeu_ps(out_b.add(base), b);
                    _mm256_storeu_ps(out_a.add(base), a);
                } else if !LINEAR {
                    let pv = sample_level_8_nearest_packed::<ADDR, POW2>(
                        base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
                    );
                    store_u8_8_to_soa::<BGRA>(pv, out_r.add(base), out_g.add(base), out_b.add(base), out_a.add(base));
                } else {
                    let (rg, ba) = sample_level_8_fx16::<BGRA, true, ADDR, POW2>(
                        base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
                    );
                    store_fx16_8_to_soa(rg, ba, out_r.add(base), out_g.add(base), out_b.add(base), out_a.add(base));
                }
            }
            base += 8;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sample_wave_2d_single_mip<
        const BGRA: bool,
        const SRGB: bool,
        const LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let (base_ptr, mw, mh, stride) = level_info(img, 0, 0);
        let au = samp.address_u;
        let av = samp.address_v;
        let border_u32 = if ADDR == ADDR_CLAMP_BORDER {
            wave_border_u32_standard(samp.border_color)
        } else {
            0
        };
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();
        if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
            run_single_level_wave::<BGRA, SRGB, LINEAR, ADDR_REPEAT, true>(
                base_ptr, mw, mh, stride, au, av, 0, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
            );
        } else {
            run_single_level_wave::<BGRA, SRGB, LINEAR, ADDR, false>(
                base_ptr, mw, mh, stride, au, av, border_u32, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask,
            );
        }
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    #[inline(always)]
    unsafe fn run_mipmapped_wave<
        const BGRA: bool,
        const SRGB: bool,
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
        const ADDR: u8,
    >(
        img: &DescriptorImageBinding,
        samp: &DescriptorSamplerBinding,
        layer: u32,
        u_ptr: *const f32,
        v_ptr: *const f32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
        plan: &WaveLodPlan,
    ) {
        let au = samp.address_u;
        let av = samp.address_v;
        let border_u32 = if ADDR == ADDR_CLAMP_BORDER {
            wave_border_u32_standard(samp.border_color)
        } else {
            0
        };
        let n_quads = n_lanes >> 2;
        let m0_arr = &plan.m0;
        let m1_arr = &plan.m1;
        let frac_arr = &plan.frac;
        let lin_arr = &plan.lin;
        let uniform = plan.uniform;
        let u_m0 = plan.u_m0;
        let u_m1 = plan.u_m1;
        let u_lin = plan.u_lin;
        let any_blend = plan.any_blend;

        if uniform && (!MIP_LINEAR || !any_blend) {
            let (bp, mw, mh, st) = level_info(img, u_m0, layer);
            let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
            match (u_lin, pow2) {
                (true, true) => run_single_level_wave::<BGRA, SRGB, true, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, 0, u_ptr, v_ptr, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (true, false) => run_single_level_wave::<BGRA, SRGB, true, ADDR, false>(
                    bp, mw, mh, st, au, av, border_u32, u_ptr, v_ptr, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, true) => run_single_level_wave::<BGRA, SRGB, false, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, 0, u_ptr, v_ptr, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, false) => run_single_level_wave::<BGRA, SRGB, false, ADDR, false>(
                    bp, mw, mh, st, au, av, border_u32, u_ptr, v_ptr, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
            }
            return;
        }

        if uniform {
            // Trilinear uniform mip pair (u_m0, u_m1): both levels sampled 8-wide in AVX2 0.16 fixed-point!
            let (bp0, mw0, mh0, st0) = level_info(img, u_m0, layer);
            let (bp1, mw1, mh1, st1) = level_info(img, u_m1, layer);
            let pow2 = ADDR == ADDR_REPEAT
                && (mw0 & (mw0 - 1)) == 0
                && (mh0 & (mh0 - 1)) == 0
                && (mw1 & (mw1 - 1)) == 0
                && (mh1 & (mh1 - 1)) == 0;
            macro_rules! trilinear_loop {
                ($lin:expr, $addr:expr, $p2:expr) => {{
                    let all_ff = _mm256_set1_epi16(-1);
                    let mut base = 0usize;
                    let mut q = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        let pair_bits = rem_mask & 0b11;
                        rem_mask >>= 2;
                        if pair_bits != 0 {
                            let (uv, vv) = load_uv_pair(u_ptr, v_ptr, base, pair_bits);
                            let f0 = if (pair_bits & 1) != 0 { frac_arr[q] } else { frac_arr[q + 1] };
                            let f1 = if (pair_bits & 2) != 0 { frac_arr[q + 1] } else { f0 };
                            if SRGB {
                                let (r0, g0, b0, a0) = sample_level_8_srgb::<BGRA, $lin, $addr, $p2>(
                                    bp0, mw0, mh0, st0, au, av, border_u32, uv, vv,
                                );
                                let (r1, g1, b1, a1) = sample_level_8_srgb::<BGRA, $lin, $addr, $p2>(
                                    bp1, mw1, mh1, st1, au, av, border_u32, uv, vv,
                                );
                                let tv = _mm256_set_m128(_mm_set1_ps(f1), _mm_set1_ps(f0));
                                _mm256_storeu_ps(out_r.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(r1, r0), r0));
                                _mm256_storeu_ps(out_g.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(g1, g0), g0));
                                _mm256_storeu_ps(out_b.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(b1, b0), b0));
                                _mm256_storeu_ps(out_a.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(a1, a0), a0));
                            } else {
                                let (rg0, ba0) = sample_level_8_fx16::<BGRA, $lin, $addr, $p2>(
                                    bp0, mw0, mh0, st0, au, av, border_u32, uv, vv,
                                );
                                let (rg1, ba1) = sample_level_8_fx16::<BGRA, $lin, $addr, $p2>(
                                    bp1, mw1, mh1, st1, au, av, border_u32, uv, vv,
                                );
                                let w0 = (f0 * 65535.0 + 0.5) as i32 as i16;
                                let w1 = (f1 * 65535.0 + 0.5) as i32 as i16;
                                let tw = _mm256_set_m128i(_mm_set1_epi16(w1), _mm_set1_epi16(w0));
                                let itw = _mm256_xor_si256(tw, all_ff);
                                let rg = lerp_u16_fx16(rg0, rg1, tw, itw);
                                let ba = lerp_u16_fx16(ba0, ba1, tw, itw);
                                store_fx16_8_to_soa(rg, ba, out_r.add(base), out_g.add(base), out_b.add(base), out_a.add(base));
                            }
                        }
                        base += 8;
                        q += 2;
                    }
                }};
            }
            match (u_lin, pow2) {
                (true, true) => trilinear_loop!(true, ADDR_REPEAT, true),
                (true, false) => trilinear_loop!(true, ADDR, false),
                (false, true) => trilinear_loop!(false, ADDR_REPEAT, true),
                (false, false) => trilinear_loop!(false, ADDR, false),
            }
            return;
        }

        // Divergent mip levels within the 8×8 tile: per-quad inlined AVX2 helper.
        for q in 0..n_quads {
            if (qmask & (1u16 << q)) == 0 {
                continue;
            }
            let b = q * 4;
            if ADDR == ADDR_CLAMP_BORDER {
                let u4 = _mm_loadu_ps(u_ptr.add(b));
                let v4 = _mm_loadu_ps(v_ptr.add(b));
                let uv = _mm256_set_m128(u4, u4);
                let vv = _mm256_set_m128(v4, v4);
                let mut r0_buf = [0.0f32; 8];
                let mut g0_buf = [0.0f32; 8];
                let mut b0_buf = [0.0f32; 8];
                let mut a0_buf = [0.0f32; 8];
                let sample_quad_border = |mip: u32, lin: bool, rb: *mut f32, gb: *mut f32, bb: *mut f32, ab: *mut f32| {
                    let (bp, mw, mh, st) = level_info(img, mip, layer);
                    if SRGB {
                        let (r, g, bl, a) = if lin {
                            sample_level_8_srgb::<BGRA, true, ADDR_CLAMP_BORDER, false>(bp, mw, mh, st, au, av, border_u32, uv, vv)
                        } else {
                            sample_level_8_srgb::<BGRA, false, ADDR_CLAMP_BORDER, false>(bp, mw, mh, st, au, av, border_u32, uv, vv)
                        };
                        _mm256_storeu_ps(rb, r);
                        _mm256_storeu_ps(gb, g);
                        _mm256_storeu_ps(bb, bl);
                        _mm256_storeu_ps(ab, a);
                    } else if lin {
                        let (rg, ba) = sample_level_8_fx16::<BGRA, true, ADDR_CLAMP_BORDER, false>(bp, mw, mh, st, au, av, border_u32, uv, vv);
                        store_fx16_8_to_soa(rg, ba, rb, gb, bb, ab);
                    } else {
                        let pv = sample_level_8_nearest_packed::<ADDR_CLAMP_BORDER, false>(bp, mw, mh, st, au, av, border_u32, uv, vv);
                        store_u8_8_to_soa::<BGRA>(pv, rb, gb, bb, ab);
                    }
                };
                sample_quad_border(m0_arr[q], lin_arr[q], r0_buf.as_mut_ptr(), g0_buf.as_mut_ptr(), b0_buf.as_mut_ptr(), a0_buf.as_mut_ptr());
                let c0 = [
                    [r0_buf[0], r0_buf[1], r0_buf[2], r0_buf[3]],
                    [g0_buf[0], g0_buf[1], g0_buf[2], g0_buf[3]],
                    [b0_buf[0], b0_buf[1], b0_buf[2], b0_buf[3]],
                    [a0_buf[0], a0_buf[1], a0_buf[2], a0_buf[3]],
                ];
                let res = if MIP_LINEAR && m0_arr[q] != m1_arr[q] {
                    let mut r1_buf = [0.0f32; 8];
                    let mut g1_buf = [0.0f32; 8];
                    let mut b1_buf = [0.0f32; 8];
                    let mut a1_buf = [0.0f32; 8];
                    sample_quad_border(m1_arr[q], lin_arr[q], r1_buf.as_mut_ptr(), g1_buf.as_mut_ptr(), b1_buf.as_mut_ptr(), a1_buf.as_mut_ptr());
                    let c1 = [
                        [r1_buf[0], r1_buf[1], r1_buf[2], r1_buf[3]],
                        [g1_buf[0], g1_buf[1], g1_buf[2], g1_buf[3]],
                        [b1_buf[0], b1_buf[1], b1_buf[2], b1_buf[3]],
                        [a1_buf[0], a1_buf[1], a1_buf[2], a1_buf[3]],
                    ];
                    lerp_soa_quad(&c0, &c1, frac_arr[q])
                } else {
                    c0
                };
                _mm_storeu_ps(out_r.add(b), _mm_loadu_ps(res[0].as_ptr()));
                _mm_storeu_ps(out_g.add(b), _mm_loadu_ps(res[1].as_ptr()));
                _mm_storeu_ps(out_b.add(b), _mm_loadu_ps(res[2].as_ptr()));
                _mm_storeu_ps(out_a.add(b), _mm_loadu_ps(res[3].as_ptr()));
                continue;
            }
            let u4 = [*u_ptr.add(b), *u_ptr.add(b + 1), *u_ptr.add(b + 2), *u_ptr.add(b + 3)];
            let v4 = [*v_ptr.add(b), *v_ptr.add(b + 1), *v_ptr.add(b + 2), *v_ptr.add(b + 3)];
            let (bp0, mw0, mh0, st0) = level_info(img, m0_arr[q], layer);
            let c0 = if lin_arr[q] {
                sample_quad_rgba8_soa_avx2::<BGRA, SRGB, true>(bp0, mw0, mh0, st0, au, av, &u4, &v4)
            } else {
                sample_quad_rgba8_soa_avx2::<BGRA, SRGB, false>(bp0, mw0, mh0, st0, au, av, &u4, &v4)
            };
            let res = if MIP_LINEAR && m0_arr[q] != m1_arr[q] {
                let (bp1, mw1, mh1, st1) = level_info(img, m1_arr[q], layer);
                let c1 = if lin_arr[q] {
                    sample_quad_rgba8_soa_avx2::<BGRA, SRGB, true>(bp1, mw1, mh1, st1, au, av, &u4, &v4)
                } else {
                    sample_quad_rgba8_soa_avx2::<BGRA, SRGB, false>(bp1, mw1, mh1, st1, au, av, &u4, &v4)
                };
                lerp_soa_quad(&c0, &c1, frac_arr[q])
            } else {
                c0
            };
            _mm_storeu_ps(out_r.add(b), _mm_loadu_ps(res[0].as_ptr()));
            _mm_storeu_ps(out_g.add(b), _mm_loadu_ps(res[1].as_ptr()));
            _mm_storeu_ps(out_b.add(b), _mm_loadu_ps(res[2].as_ptr()));
            _mm_storeu_ps(out_a.add(b), _mm_loadu_ps(res[3].as_ptr()));
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sample_wave_2d_mip<
        const BGRA: bool,
        const SRGB: bool,
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();
        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            out_r,
            out_g,
            out_a,
            n_lanes,
            qmask,
            MIP_LINEAR,
            MAG_LINEAR,
            MIN_LINEAR,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };
        run_mipmapped_wave::<BGRA, SRGB, MIP_LINEAR, MAG_LINEAR, MIN_LINEAR, ADDR>(
            img, samp, 0, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask, &plan,
        );
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    #[inline(always)]
    unsafe fn project_cube_wave_uniform_face(
        x_ptr: *const f32,
        y_ptr: *const f32,
        z_ptr: *const f32,
        n_lanes: usize,
        qmask: u16,
        max_layer: u32,
        cu: *mut f32,
        cv: *mut f32,
    ) -> Option<u32> {
        let sign_mask = _mm256_set1_ps(-0.0);
        let zero = _mm256_setzero_ps();
        let half = _mm256_set1_ps(0.5);
        let eps = _mm256_set1_ps(1e-20);
        let c0 = _mm256_setzero_si256();
        let c1 = _mm256_set1_epi32(1);
        let c2 = _mm256_set1_epi32(2);
        let c3 = _mm256_set1_epi32(3);
        let c4 = _mm256_set1_epi32(4);
        let c5 = _mm256_set1_epi32(5);
        let max_layer_v = _mm256_set1_epi32(max_layer as i32);

        let n_quads = n_lanes >> 2;
        let valid_qmask = if n_quads >= 16 {
            qmask
        } else {
            qmask & ((1u16 << n_quads) - 1)
        };
        let mut common_face = u32::MAX;
        let mut common_v = c0;
        let mut base = 0usize;
        let mut rem = valid_qmask;
        while base < n_lanes {
            let pair_bits = rem & 0b11;
            rem >>= 2;
            if pair_bits != 0 {
                let (rx, ry, rz) = if pair_bits == 0b11 {
                    (
                        _mm256_loadu_ps(x_ptr.add(base)),
                        _mm256_loadu_ps(y_ptr.add(base)),
                        _mm256_loadu_ps(z_ptr.add(base)),
                    )
                } else {
                    let off = if (pair_bits & 1) != 0 { base } else { base + 4 };
                    let x0 = _mm_loadu_ps(x_ptr.add(off));
                    let y0 = _mm_loadu_ps(y_ptr.add(off));
                    let z0 = _mm_loadu_ps(z_ptr.add(off));
                    (
                        _mm256_set_m128(x0, x0),
                        _mm256_set_m128(y0, y0),
                        _mm256_set_m128(z0, z0),
                    )
                };
                let ax = _mm256_andnot_ps(sign_mask, rx);
                let ay = _mm256_andnot_ps(sign_mask, ry);
                let az = _mm256_andnot_ps(sign_mask, rz);
                let nrx = _mm256_xor_ps(rx, sign_mask);
                let nry = _mm256_xor_ps(ry, sign_mask);
                let nrz = _mm256_xor_ps(rz, sign_mask);

                let is_x = _mm256_and_ps(
                    _mm256_cmp_ps(ax, ay, _CMP_GE_OQ),
                    _mm256_cmp_ps(ax, az, _CMP_GE_OQ),
                );
                let is_y = _mm256_andnot_ps(
                    is_x,
                    _mm256_and_ps(
                        _mm256_cmp_ps(ay, ax, _CMP_GE_OQ),
                        _mm256_cmp_ps(ay, az, _CMP_GE_OQ),
                    ),
                );
                let x_pos = _mm256_cmp_ps(rx, zero, _CMP_GE_OQ);
                let y_pos = _mm256_cmp_ps(ry, zero, _CMP_GE_OQ);
                let z_pos = _mm256_cmp_ps(rz, zero, _CMP_GE_OQ);

                let sc_x = _mm256_blendv_ps(rz, nrz, x_pos);
                let tc_y = _mm256_blendv_ps(nrz, rz, y_pos);
                let sc_z = _mm256_blendv_ps(nrx, rx, z_pos);

                let sc = _mm256_blendv_ps(_mm256_blendv_ps(sc_z, rx, is_y), sc_x, is_x);
                let tc = _mm256_blendv_ps(nry, tc_y, is_y);
                let ma = _mm256_blendv_ps(_mm256_blendv_ps(az, ay, is_y), ax, is_x);

                let fx = _mm256_blendv_epi8(c1, c0, _mm256_castps_si256(x_pos));
                let fy = _mm256_blendv_epi8(c3, c2, _mm256_castps_si256(y_pos));
                let fz = _mm256_blendv_epi8(c5, c4, _mm256_castps_si256(z_pos));
                let face = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(fz, fy, _mm256_castps_si256(is_y)),
                    fx,
                    _mm256_castps_si256(is_x),
                );
                let layer_v = _mm256_min_epu32(face, max_layer_v);
                if common_face == u32::MAX {
                    common_face = _mm256_cvtsi256_si32(layer_v) as u32;
                    common_v = _mm256_set1_epi32(common_face as i32);
                }
                if _mm256_movemask_epi8(_mm256_cmpeq_epi32(layer_v, common_v)) != -1 {
                    return None;
                }
                let valid_ma = _mm256_cmp_ps(ma, eps, _CMP_GT_OQ);
                let inv_ma = _mm256_and_ps(valid_ma, _mm256_div_ps(half, ma));
                _mm256_storeu_ps(cu.add(base), _mm256_fmadd_ps(sc, inv_ma, half));
                _mm256_storeu_ps(cv.add(base), _mm256_fmadd_ps(tc, inv_ma, half));
            }
            base += 8;
        }
        Some(common_face)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sample_wave_cube<
        const BGRA: bool,
        const SRGB: bool,
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let max_layer = img.layer_count.max(1) - 1;
        let mut cu = [0.0f32; 64];
        let mut cv = [0.0f32; 64];
        let Some(common_face) = project_cube_wave_uniform_face(
            r.data[0].as_ptr(),
            r.data[1].as_ptr(),
            r.data[2].as_ptr(),
            n_lanes,
            qmask,
            max_layer,
            cu.as_mut_ptr(),
            cv.as_mut_ptr(),
        ) else {
            sample_wave_fallback_nonuniform(req);
            return;
        };
        if common_face == u32::MAX {
            return;
        }
        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            cu.as_ptr(),
            cv.as_ptr(),
            r.data[3].as_ptr(),
            n_lanes,
            qmask,
            MIP_LINEAR,
            MAG_LINEAR,
            MIN_LINEAR,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };
        // Vulkan cubemaps ignore sampler address modes and require seamless cross-face/corner
        // filtering whenever a linear tap touches a face boundary (or any 1×1 mip). Keep the
        // fast AVX2 path for all interior uniform-face waves and fall back cleanly on edge waves.
        if !plan.uniform {
            sample_wave_fallback_nonuniform(req);
            return;
        }
        if plan.u_lin {
            let max_mip_used = if MIP_LINEAR && plan.any_blend {
                plan.u_m0.max(plan.u_m1)
            } else {
                plan.u_m0
            };
            let (_, mw, mh, _) = level_info(img, max_mip_used, common_face);
            if !cube_wave_all_interior(cu.as_ptr(), cv.as_ptr(), n_lanes, qmask, mw.min(mh)) {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        }
        run_mipmapped_wave::<BGRA, SRGB, MIP_LINEAR, MAG_LINEAR, MIN_LINEAR, ADDR_CLAMP>(
            img,
            samp,
            common_face,
            cu.as_ptr(),
            cv.as_ptr(),
            r.data[0].as_mut_ptr(),
            r.data[1].as_mut_ptr(),
            r.data[2].as_mut_ptr(),
            r.data[3].as_mut_ptr(),
            n_lanes,
            qmask,
            &plan,
        );
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    // =========================================================================
    // Reusable format-trait AVX2 8-wide 2D wave sampler engine
    // =========================================================================
    // Separates texel unpacking (`WaveTexelFormat`, ~15 lines per format) from
    // shared AVX2 coordinate scaling, wrapping, LOD, bilinear, and trilinear logic.

    trait WaveTexelFormat {
        const BPP: usize;
        /// Load and decode 8 texels at byte offsets `offs` from `base_ptr` into
        /// SoA `(r, g, b, a)` `__m256` vectors.
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256);
    }

    struct FmtR8G8Unorm;
    impl WaveTexelFormat for FmtR8G8Unorm {
        const BPP: usize = 2;
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut raw = [0i32; 8];
            for l in 0..8 {
                raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u16) as i32;
            }
            let pv = _mm256_loadu_si256(raw.as_ptr() as *const __m256i);
            let ff = _mm256_set1_epi32(0xFF);
            let inv = _mm256_set1_ps(1.0 / 255.0);
            let r = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(pv, ff)), inv);
            let g = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(pv, 8)), inv);
            (r, g, _mm256_setzero_ps(), _mm256_set1_ps(1.0))
        }
    }

    struct FmtR5G6B5Unorm;
    impl WaveTexelFormat for FmtR5G6B5Unorm {
        const BPP: usize = 2;
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut raw = [0i32; 8];
            for l in 0..8 {
                raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u16) as i32;
            }
            let pv = _mm256_loadu_si256(raw.as_ptr() as *const __m256i);
            let m5 = _mm256_set1_epi32(0x1F);
            let m6 = _mm256_set1_epi32(0x3F);
            let inv31 = _mm256_set1_ps(1.0 / 31.0);
            let inv63 = _mm256_set1_ps(1.0 / 63.0);
            let r = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(pv, 11), m5)), inv31);
            let g = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(pv, 5), m6)), inv63);
            let b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(pv, m5)), inv31);
            (r, g, b, _mm256_set1_ps(1.0))
        }
    }

    struct FmtB10G11R11Ufloat;
    impl WaveTexelFormat for FmtB10G11R11Ufloat {
        const BPP: usize = 4;
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut r = [0.0f32; 8];
            let mut g = [0.0f32; 8];
            let mut b = [0.0f32; 8];
            for l in 0..8 {
                let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
                r[l] = decode_ufloat_11(v & 0x7FF);
                g[l] = decode_ufloat_11((v >> 11) & 0x7FF);
                b[l] = decode_ufloat_10((v >> 22) & 0x3FF);
            }
            (
                _mm256_loadu_ps(r.as_ptr()),
                _mm256_loadu_ps(g.as_ptr()),
                _mm256_loadu_ps(b.as_ptr()),
                _mm256_set1_ps(1.0),
            )
        }
    }

    struct FmtR32Sfloat;
    impl WaveTexelFormat for FmtR32Sfloat {
        const BPP: usize = 4;
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut r = [0.0f32; 8];
            for l in 0..8 {
                r[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const f32);
            }
            (_mm256_loadu_ps(r.as_ptr()), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_set1_ps(1.0))
        }
    }

    struct FmtR32G32Sfloat;
    impl WaveTexelFormat for FmtR32G32Sfloat {
        const BPP: usize = 8;
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut r = [0.0f32; 8];
            let mut g = [0.0f32; 8];
            for l in 0..8 {
                let p = base_ptr.add(offs[l]) as *const f32;
                r[l] = core::ptr::read_unaligned(p);
                g[l] = core::ptr::read_unaligned(p.add(1));
            }
            (_mm256_loadu_ps(r.as_ptr()), _mm256_loadu_ps(g.as_ptr()), _mm256_setzero_ps(), _mm256_set1_ps(1.0))
        }
    }

    struct FmtR32G32B32A32Sfloat;
    impl WaveTexelFormat for FmtR32G32B32A32Sfloat {
        const BPP: usize = 16;
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut r = [0.0f32; 8];
            let mut g = [0.0f32; 8];
            let mut b = [0.0f32; 8];
            let mut a = [0.0f32; 8];
            for l in 0..8 {
                let p = base_ptr.add(offs[l]) as *const f32;
                r[l] = core::ptr::read_unaligned(p);
                g[l] = core::ptr::read_unaligned(p.add(1));
                b[l] = core::ptr::read_unaligned(p.add(2));
                a[l] = core::ptr::read_unaligned(p.add(3));
            }
            (
                _mm256_loadu_ps(r.as_ptr()),
                _mm256_loadu_ps(g.as_ptr()),
                _mm256_loadu_ps(b.as_ptr()),
                _mm256_loadu_ps(a.as_ptr()),
            )
        }
    }

    struct FmtR16SfloatF16c;
    impl WaveTexelFormat for FmtR16SfloatF16c {
        const BPP: usize = 2;
        #[inline]
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut r = [0u16; 8];
            for l in 0..8 {
                r[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u16);
            }
            (
                _mm256_cvtph_ps(_mm_loadu_si128(r.as_ptr() as *const __m128i)),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_set1_ps(1.0),
            )
        }
    }

    struct FmtR16G16SfloatF16c;
    impl WaveTexelFormat for FmtR16G16SfloatF16c {
        const BPP: usize = 4;
        #[inline]
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut r = [0u16; 8];
            let mut g = [0u16; 8];
            for l in 0..8 {
                let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
                r[l] = v as u16;
                g[l] = (v >> 16) as u16;
            }
            (
                _mm256_cvtph_ps(_mm_loadu_si128(r.as_ptr() as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(g.as_ptr() as *const __m128i)),
                _mm256_setzero_ps(),
                _mm256_set1_ps(1.0),
            )
        }
    }

    struct FmtR16G16B16A16SfloatF16c;
    impl WaveTexelFormat for FmtR16G16B16A16SfloatF16c {
        const BPP: usize = 8;
        #[inline]
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn unpack8(base_ptr: *const u8, offs: [usize; 8]) -> (__m256, __m256, __m256, __m256) {
            let mut r = [0u16; 8];
            let mut g = [0u16; 8];
            let mut b = [0u16; 8];
            let mut a = [0u16; 8];
            for l in 0..8 {
                let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u64);
                r[l] = v as u16;
                g[l] = (v >> 16) as u16;
                b[l] = (v >> 32) as u16;
                a[l] = (v >> 48) as u16;
            }
            (
                _mm256_cvtph_ps(_mm_loadu_si128(r.as_ptr() as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(g.as_ptr() as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr() as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(a.as_ptr() as *const __m128i)),
            )
        }
    }

    #[inline(always)]
    unsafe fn sample_level_8_fmt<F: WaveTexelFormat, const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        uv: __m256,
        vv: __m256,
    ) -> (__m256, __m256, __m256, __m256) {
        let zero_i = _mm256_setzero_si256();
        let max_w_i = _mm256_set1_epi32(mw - 1);
        let max_h_i = _mm256_set1_epi32(mh - 1);
        if !LINEAR {
            let fu = _mm256_mul_ps(uv, _mm256_set1_ps(mw as f32));
            let fv = _mm256_mul_ps(vv, _mm256_set1_ps(mh as f32));
            let ix_v = wrap_vec8::<ADDR, POW2>(
                _mm256_cvttps_epi32(_mm256_floor_ps(fu)),
                mw,
                au,
                zero_i,
                max_w_i,
            );
            let iy_v = wrap_vec8::<ADDR, POW2>(
                _mm256_cvttps_epi32(_mm256_floor_ps(fv)),
                mh,
                av,
                zero_i,
                max_h_i,
            );
            let mut ix = [0i32; 8];
            let mut iy = [0i32; 8];
            _mm256_storeu_si256(ix.as_mut_ptr() as *mut __m256i, ix_v);
            _mm256_storeu_si256(iy.as_mut_ptr() as *mut __m256i, iy_v);
            let mut offs = [0usize; 8];
            for l in 0..8 {
                offs[l] = (iy[l] as usize) * stride + (ix[l] as usize) * F::BPP;
            }
            return F::unpack8(base_ptr, offs);
        }
        let one_i = _mm256_set1_epi32(1);
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let su = _mm256_sub_ps(_mm256_mul_ps(uv, _mm256_set1_ps(mw as f32)), half);
        let sv = _mm256_sub_ps(_mm256_mul_ps(vv, _mm256_set1_ps(mh as f32)), half);
        let flu = _mm256_floor_ps(su);
        let flv = _mm256_floor_ps(sv);
        let fx = _mm256_sub_ps(su, flu);
        let fy = _mm256_sub_ps(sv, flv);
        let ifx = _mm256_sub_ps(one, fx);
        let ify = _mm256_sub_ps(one, fy);
        let x0_raw = _mm256_cvttps_epi32(flu);
        let y0_raw = _mm256_cvttps_epi32(flv);
        let x0_v = wrap_vec8::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
        let x1_v = wrap_vec8::<ADDR, POW2>(_mm256_add_epi32(x0_raw, one_i), mw, au, zero_i, max_w_i);
        let y0_v = wrap_vec8::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
        let y1_v = wrap_vec8::<ADDR, POW2>(_mm256_add_epi32(y0_raw, one_i), mh, av, zero_i, max_h_i);
        let mut x0 = [0i32; 8];
        let mut x1 = [0i32; 8];
        let mut y0 = [0i32; 8];
        let mut y1 = [0i32; 8];
        _mm256_storeu_si256(x0.as_mut_ptr() as *mut __m256i, x0_v);
        _mm256_storeu_si256(x1.as_mut_ptr() as *mut __m256i, x1_v);
        _mm256_storeu_si256(y0.as_mut_ptr() as *mut __m256i, y0_v);
        _mm256_storeu_si256(y1.as_mut_ptr() as *mut __m256i, y1_v);
        let mut o00 = [0usize; 8];
        let mut o10 = [0usize; 8];
        let mut o01 = [0usize; 8];
        let mut o11 = [0usize; 8];
        for l in 0..8 {
            let r0 = (y0[l] as usize) * stride;
            let r1 = (y1[l] as usize) * stride;
            let c0 = (x0[l] as usize) * F::BPP;
            let c1 = (x1[l] as usize) * F::BPP;
            o00[l] = r0 + c0;
            o10[l] = r0 + c1;
            o01[l] = r1 + c0;
            o11[l] = r1 + c1;
        }
        let (r00, g00, b00, a00) = F::unpack8(base_ptr, o00);
        let (r10, g10, b10, a10) = F::unpack8(base_ptr, o10);
        let (r01, g01, b01, a01) = F::unpack8(base_ptr, o01);
        let (r11, g11, b11, a11) = F::unpack8(base_ptr, o11);
        let bilerp = |v00, v10, v01, v11| {
            let top = _mm256_fmadd_ps(v10, fx, _mm256_mul_ps(v00, ifx));
            let bot = _mm256_fmadd_ps(v11, fx, _mm256_mul_ps(v01, ifx));
            _mm256_fmadd_ps(bot, fy, _mm256_mul_ps(top, ify))
        };
        (
            bilerp(r00, r10, r01, r11),
            bilerp(g00, g10, g01, g11),
            bilerp(b00, b10, b01, b11),
            bilerp(a00, a10, a01, a11),
        )
    }

    #[inline(always)]
    unsafe fn run_single_level_wave_fmt<F: WaveTexelFormat, const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            let pair_bits = rem_mask & 0b11;
            rem_mask >>= 2;
            if pair_bits != 0 {
                let (uv, vv) = load_uv_pair(out_r, out_g, base, pair_bits);
                let (r, g, b, a) = sample_level_8_fmt::<F, LINEAR, ADDR, POW2>(
                    base_ptr, mw, mh, stride, au, av, uv, vv,
                );
                _mm256_storeu_ps(out_r.add(base), r);
                _mm256_storeu_ps(out_g.add(base), g);
                _mm256_storeu_ps(out_b.add(base), b);
                _mm256_storeu_ps(out_a.add(base), a);
            }
            base += 8;
        }
    }

    /// Unified 8-wide AVX2 wave sampler body for any `WaveTexelFormat`: handles single-mip &
    /// mipmapped, implicit & explicit LOD, nearest/bilinear/trilinear, and REPEAT/CLAMP/GENERAL.
    #[inline(always)]
    unsafe fn sample_wave_2d_fmt_inner<F: WaveTexelFormat>(req: *mut TexWaveRequest) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let au = samp.address_u;
        let av = samp.address_v;
        let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
        let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
        let min_lin = samp.min_filter == VK_FILTER_LINEAR;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();

        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            out_r,
            out_g,
            out_a,
            n_lanes,
            qmask,
            mip_lin,
            mag_lin,
            min_lin,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };

        let is_clamp = au == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
            && av == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        let is_repeat =
            au == VK_SAMPLER_ADDRESS_MODE_REPEAT && av == VK_SAMPLER_ADDRESS_MODE_REPEAT;

        if plan.uniform && (!mip_lin || !plan.any_blend) {
            let (bp, mw, mh, st) = level_info(img, plan.u_m0, 0);
            let pow2 = is_repeat && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
            match (plan.u_lin, is_clamp, pow2) {
                (false, true, _) => run_single_level_wave_fmt::<F, false, ADDR_CLAMP, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, false, true) => run_single_level_wave_fmt::<F, false, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, false, false) => run_single_level_wave_fmt::<F, false, ADDR_GENERAL, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (true, true, _) => run_single_level_wave_fmt::<F, true, ADDR_CLAMP, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (true, false, true) => run_single_level_wave_fmt::<F, true, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (true, false, false) => run_single_level_wave_fmt::<F, true, ADDR_GENERAL, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        if plan.uniform {
            let (bp0, mw0, mh0, st0) = level_info(img, plan.u_m0, 0);
            let (bp1, mw1, mh1, st1) = level_info(img, plan.u_m1, 0);
            macro_rules! tri_fmt {
                ($lin:expr, $addr:expr) => {{
                    let mut base = 0usize;
                    let mut q = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        let pair_bits = rem_mask & 0b11;
                        rem_mask >>= 2;
                        if pair_bits != 0 {
                            let (uv, vv) = load_uv_pair(out_r, out_g, base, pair_bits);
                            let f0 = if (pair_bits & 1) != 0 {
                                plan.frac[q]
                            } else {
                                plan.frac[q + 1]
                            };
                            let f1 = if (pair_bits & 2) != 0 {
                                plan.frac[q + 1]
                            } else {
                                f0
                            };
                            let (r0, g0, b0, a0) = sample_level_8_fmt::<F, $lin, $addr, false>(
                                bp0, mw0, mh0, st0, au, av, uv, vv,
                            );
                            let (r1, g1, b1, a1) = sample_level_8_fmt::<F, $lin, $addr, false>(
                                bp1, mw1, mh1, st1, au, av, uv, vv,
                            );
                            let tv = _mm256_set_m128(_mm_set1_ps(f1), _mm_set1_ps(f0));
                            _mm256_storeu_ps(out_r.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(r1, r0), r0));
                            _mm256_storeu_ps(out_g.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(g1, g0), g0));
                            _mm256_storeu_ps(out_b.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(b1, b0), b0));
                            _mm256_storeu_ps(out_a.add(base), _mm256_fmadd_ps(tv, _mm256_sub_ps(a1, a0), a0));
                        }
                        base += 8;
                        q += 2;
                    }
                }};
            }
            match (plan.u_lin, is_clamp) {
                (false, true) => tri_fmt!(false, ADDR_CLAMP),
                (false, false) => tri_fmt!(false, ADDR_GENERAL),
                (true, true) => tri_fmt!(true, ADDR_CLAMP),
                (true, false) => tri_fmt!(true, ADDR_GENERAL),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        sample_wave_fallback_nonuniform(req);
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe extern "C" fn sample_wave_2d_fmt<F: WaveTexelFormat>(req: *mut TexWaveRequest) {
        sample_wave_2d_fmt_inner::<F>(req);
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe extern "C" fn sample_wave_2d_fmt_f16c<F: WaveTexelFormat>(req: *mut TexWaveRequest) {
        sample_wave_2d_fmt_inner::<F>(req);
    }

    #[inline(always)]
    unsafe fn store_soa_pair(
        pair_bits: u16,
        base: usize,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        rv: __m256,
        gv: __m256,
        bv: __m256,
        av: __m256,
    ) {
        if pair_bits == 0b11 {
            _mm256_storeu_ps(out_r.add(base), rv);
            _mm256_storeu_ps(out_g.add(base), gv);
            _mm256_storeu_ps(out_b.add(base), bv);
            _mm256_storeu_ps(out_a.add(base), av);
        } else if (pair_bits & 1) != 0 {
            _mm_storeu_ps(out_r.add(base), _mm256_castps256_ps128(rv));
            _mm_storeu_ps(out_g.add(base), _mm256_castps256_ps128(gv));
            _mm_storeu_ps(out_b.add(base), _mm256_castps256_ps128(bv));
            _mm_storeu_ps(out_a.add(base), _mm256_castps256_ps128(av));
        } else {
            _mm_storeu_ps(out_r.add(base + 4), _mm256_extractf128_ps::<1>(rv));
            _mm_storeu_ps(out_g.add(base + 4), _mm256_extractf128_ps::<1>(gv));
            _mm_storeu_ps(out_b.add(base + 4), _mm256_extractf128_ps::<1>(bv));
            _mm_storeu_ps(out_a.add(base + 4), _mm256_extractf128_ps::<1>(av));
        }
    }

    #[inline(always)]
    unsafe fn decode_and_store_nearest_pair<const BGRA: bool, const SRGB: bool>(
        pair_bits: u16,
        base: usize,
        pv: __m256i,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) {
        let inv255 = _mm256_set1_ps(1.0 / 255.0);
        if SRGB {
            let rv = srgb_r::<BGRA>(pv);
            let gv = srgb_ch8::<8>(pv);
            let bv = srgb_b::<BGRA>(pv);
            let av = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(pv)), inv255);
            store_soa_pair(pair_bits, base, out_r, out_g, out_b, out_a, rv, gv, bv, av);
        } else if pair_bits == 0b11 {
            store_u8_8_to_soa::<BGRA>(
                pv,
                out_r.add(base),
                out_g.add(base),
                out_b.add(base),
                out_a.add(base),
            );
        } else {
            let ff = _mm256_set1_epi32(0xFF);
            let c0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(pv, ff)), inv255);
            let c1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<8>(pv), ff)), inv255);
            let c2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<16>(pv), ff)), inv255);
            let c3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(pv)), inv255);
            let (rv, bv) = if BGRA { (c2, c0) } else { (c0, c2) };
            store_soa_pair(pair_bits, base, out_r, out_g, out_b, out_a, rv, c1, bv, c3);
        }
    }

    #[inline(always)]
    unsafe fn filter_and_store_bilinear_pair<const BGRA: bool, const SRGB: bool>(
        pair_bits: u16,
        base: usize,
        p00: __m256i,
        p10: __m256i,
        p01: __m256i,
        p11: __m256i,
        fx: __m256,
        fy: __m256,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) {
        if !SRGB {
            let shuf = deinterleave_mask::<BGRA>();
            let s00 = _mm256_shuffle_epi8(p00, shuf);
            let s10 = _mm256_shuffle_epi8(p10, shuf);
            let s01 = _mm256_shuffle_epi8(p01, shuf);
            let s11 = _mm256_shuffle_epi8(p11, shuf);
            let scale_65535 = _mm256_set1_ps(65535.0);
            let all_ff = _mm256_set1_epi16(-1);
            let (fxw, ifxw) = weights_f32x8_to_u16_dup(fx, scale_65535, all_ff);
            let (fyw, ifyw) = weights_f32x8_to_u16_dup(fy, scale_65535, all_ff);
            let rg_top = lerp_u16_fx16(_mm256_unpacklo_epi8(s00, s00), _mm256_unpacklo_epi8(s10, s10), fxw, ifxw);
            let rg_bot = lerp_u16_fx16(_mm256_unpacklo_epi8(s01, s01), _mm256_unpacklo_epi8(s11, s11), fxw, ifxw);
            let ba_top = lerp_u16_fx16(_mm256_unpackhi_epi8(s00, s00), _mm256_unpackhi_epi8(s10, s10), fxw, ifxw);
            let ba_bot = lerp_u16_fx16(_mm256_unpackhi_epi8(s01, s01), _mm256_unpackhi_epi8(s11, s11), fxw, ifxw);
            let rg = lerp_u16_fx16(rg_top, rg_bot, fyw, ifyw);
            let ba = lerp_u16_fx16(ba_top, ba_bot, fyw, ifyw);
            if pair_bits == 0b11 {
                store_fx16_8_to_soa(
                    rg,
                    ba,
                    out_r.add(base),
                    out_g.add(base),
                    out_b.add(base),
                    out_a.add(base),
                );
            } else {
                let rg_p = _mm256_permute4x64_epi64::<0b11_01_10_00>(rg);
                let ba_p = _mm256_permute4x64_epi64::<0b11_01_10_00>(ba);
                let inv = _mm256_set1_ps(1.0 / 65535.0);
                let rv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(rg_p))), inv);
                let gv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(rg_p))), inv);
                let bv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(ba_p))), inv);
                let av = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(ba_p))), inv);
                store_soa_pair(pair_bits, base, out_r, out_g, out_b, out_a, rv, gv, bv, av);
            }
        } else {
            let one = _mm256_set1_ps(1.0);
            let inv255 = _mm256_set1_ps(1.0 / 255.0);
            let ifx = _mm256_sub_ps(one, fx);
            let ify = _mm256_sub_ps(one, fy);
            let w00 = _mm256_mul_ps(ifx, ify);
            let w10 = _mm256_mul_ps(fx, ify);
            let w01 = _mm256_mul_ps(ifx, fy);
            let w11 = _mm256_mul_ps(fx, fy);
            let rv = _mm256_fmadd_ps(
                srgb_r::<BGRA>(p00),
                w00,
                _mm256_fmadd_ps(
                    srgb_r::<BGRA>(p10),
                    w10,
                    _mm256_fmadd_ps(srgb_r::<BGRA>(p01), w01, _mm256_mul_ps(srgb_r::<BGRA>(p11), w11)),
                ),
            );
            let gv = _mm256_fmadd_ps(
                srgb_ch8::<8>(p00),
                w00,
                _mm256_fmadd_ps(
                    srgb_ch8::<8>(p10),
                    w10,
                    _mm256_fmadd_ps(srgb_ch8::<8>(p01), w01, _mm256_mul_ps(srgb_ch8::<8>(p11), w11)),
                ),
            );
            let bv = _mm256_fmadd_ps(
                srgb_b::<BGRA>(p00),
                w00,
                _mm256_fmadd_ps(
                    srgb_b::<BGRA>(p10),
                    w10,
                    _mm256_fmadd_ps(srgb_b::<BGRA>(p01), w01, _mm256_mul_ps(srgb_b::<BGRA>(p11), w11)),
                ),
            );
            let av = _mm256_mul_ps(
                _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p00)),
                    w00,
                    _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p10)),
                        w10,
                        _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p01)),
                            w01,
                            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<24>(p11)), w11),
                        ),
                    ),
                ),
                inv255,
            );
            store_soa_pair(pair_bits, base, out_r, out_g, out_b, out_a, rv, gv, bv, av);
        }
    }

    #[inline(always)]
    unsafe fn hmin_hmax_epu32(min_v: __m256i, max_v: __m256i) -> (u32, u32) {
        let mut mn = [0u32; 8];
        let mut mx = [0u32; 8];
        _mm256_storeu_si256(mn.as_mut_ptr() as *mut __m256i, min_v);
        _mm256_storeu_si256(mx.as_mut_ptr() as *mut __m256i, max_v);
        let mut lo = u32::MAX;
        let mut hi = 0u32;
        for i in 0..8 {
            lo = lo.min(mn[i]);
            hi = hi.max(mx[i]);
        }
        (lo, hi)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn sample_wave_cached_rgba8_inner<
        const BGRA: bool,
        const SRGB: bool,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        r: &mut TexWaveRequest,
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let pool = SharedCachePool::global();
        let zero_i = _mm256_setzero_si256();
        let one_i = _mm256_set1_epi32(1);
        let max_w_i = _mm256_set1_epi32(mw - 1);
        let max_h_i = _mm256_set1_epi32(mh - 1);
        let mw_v = _mm256_set1_ps(mw as f32);
        let mh_v = _mm256_set1_ps(mh as f32);
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();

        if !LINEAR {
            let mut xs = [0i32; 64];
            let mut ys = [0i32; 64];
            let mut min_tx_v = _mm256_set1_epi32(-1);
            let mut max_tx_v = _mm256_setzero_si256();
            let mut min_ty_v = _mm256_set1_epi32(-1);
            let mut max_ty_v = _mm256_setzero_si256();
            let mut base = 0usize;
            let mut rem_mask = qmask;
            while base < n_lanes {
                let pair_bits = rem_mask & 0b11;
                rem_mask >>= 2;
                if pair_bits != 0 {
                    let (uv, vv) = load_uv_pair(out_r, out_g, base, pair_bits);
                    let ix = wrap_vec8::<ADDR, POW2>(
                        _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(uv, mw_v))),
                        mw,
                        au,
                        zero_i,
                        max_w_i,
                    );
                    let iy = wrap_vec8::<ADDR, POW2>(
                        _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(vv, mh_v))),
                        mh,
                        av,
                        zero_i,
                        max_h_i,
                    );
                    _mm256_storeu_si256(xs.as_mut_ptr().add(base) as *mut __m256i, ix);
                    _mm256_storeu_si256(ys.as_mut_ptr().add(base) as *mut __m256i, iy);
                    let tx = _mm256_srli_epi32::<7>(ix);
                    let ty = _mm256_srli_epi32::<7>(iy);
                    min_tx_v = _mm256_min_epu32(min_tx_v, tx);
                    max_tx_v = _mm256_max_epu32(max_tx_v, tx);
                    min_ty_v = _mm256_min_epu32(min_ty_v, ty);
                    max_ty_v = _mm256_max_epu32(max_ty_v, ty);
                }
                base += 8;
            }
            let (min_tx, max_tx) = hmin_hmax_epu32(min_tx_v, max_tx_v);
            let (min_ty, max_ty) = hmin_hmax_epu32(min_ty_v, max_ty_v);
            if min_tx == max_tx && min_ty == max_ty {
                if let Some(pin) =
                    pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
                {
                    let p = pin.ptr as *const i32;
                    let m127 = _mm256_set1_epi32(127);
                    let mut base = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        let pair_bits = rem_mask & 0b11;
                        rem_mask >>= 2;
                        if pair_bits != 0 {
                            let lx = _mm256_and_si256(
                                _mm256_loadu_si256(xs.as_ptr().add(base) as *const __m256i),
                                m127,
                            );
                            let ly = _mm256_and_si256(
                                _mm256_loadu_si256(ys.as_ptr().add(base) as *const __m256i),
                                m127,
                            );
                            let off = _mm256_or_si256(_mm256_slli_epi32::<7>(ly), lx);
                            let pv = _mm256_i32gather_epi32::<4>(p, off);
                            decode_and_store_nearest_pair::<BGRA, SRGB>(
                                pair_bits, base, pv, out_r, out_g, out_b, out_a,
                            );
                        }
                        base += 8;
                    }
                    return;
                }
            }
            let mut cur_pin: Option<TexTilePin<'_>> = None;
            let mut base = 0usize;
            let mut rem_mask = qmask;
            while base < n_lanes {
                let pair_bits = rem_mask & 0b11;
                rem_mask >>= 2;
                if pair_bits != 0 {
                    let mut raw = [0u32; 8];
                    for l in 0..8 {
                        if ((l < 4) && (pair_bits & 1) != 0) || ((l >= 4) && (pair_bits & 2) != 0) {
                            raw[l] = fetch_u32_rolling_tile(
                                pool,
                                &mut cur_pin,
                                base_ptr,
                                mw as u32,
                                mh as u32,
                                stride,
                                xs[base + l],
                                ys[base + l],
                            );
                        }
                    }
                    let pv = _mm256_loadu_si256(raw.as_ptr() as *const __m256i);
                    decode_and_store_nearest_pair::<BGRA, SRGB>(
                        pair_bits, base, pv, out_r, out_g, out_b, out_a,
                    );
                }
                base += 8;
            }
            return;
        }

        // LINEAR (bilinear) 8-wide AVX2+FMA 64 KiB tile-cached path.
        let mut x0s = [0i32; 64];
        let mut x1s = [0i32; 64];
        let mut y0s = [0i32; 64];
        let mut y1s = [0i32; 64];
        let mut fxs = [0.0f32; 64];
        let mut fys = [0.0f32; 64];
        let half = _mm256_set1_ps(0.5);
        let mut min_tx_v = _mm256_set1_epi32(-1);
        let mut max_tx_v = _mm256_setzero_si256();
        let mut min_ty_v = _mm256_set1_epi32(-1);
        let mut max_ty_v = _mm256_setzero_si256();
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            let pair_bits = rem_mask & 0b11;
            rem_mask >>= 2;
            if pair_bits != 0 {
                let (uv, vv) = load_uv_pair(out_r, out_g, base, pair_bits);
                let su = _mm256_sub_ps(_mm256_mul_ps(uv, mw_v), half);
                let sv = _mm256_sub_ps(_mm256_mul_ps(vv, mh_v), half);
                let flu = _mm256_floor_ps(su);
                let flv = _mm256_floor_ps(sv);
                _mm256_storeu_ps(fxs.as_mut_ptr().add(base), _mm256_sub_ps(su, flu));
                _mm256_storeu_ps(fys.as_mut_ptr().add(base), _mm256_sub_ps(sv, flv));
                let x0_raw = _mm256_cvttps_epi32(flu);
                let y0_raw = _mm256_cvttps_epi32(flv);
                let x0_v = wrap_vec8::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
                let x1_v = wrap_vec8::<ADDR, POW2>(_mm256_add_epi32(x0_raw, one_i), mw, au, zero_i, max_w_i);
                let y0_v = wrap_vec8::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
                let y1_v = wrap_vec8::<ADDR, POW2>(_mm256_add_epi32(y0_raw, one_i), mh, av, zero_i, max_h_i);
                _mm256_storeu_si256(x0s.as_mut_ptr().add(base) as *mut __m256i, x0_v);
                _mm256_storeu_si256(x1s.as_mut_ptr().add(base) as *mut __m256i, x1_v);
                _mm256_storeu_si256(y0s.as_mut_ptr().add(base) as *mut __m256i, y0_v);
                _mm256_storeu_si256(y1s.as_mut_ptr().add(base) as *mut __m256i, y1_v);
                let tx0 = _mm256_srli_epi32::<7>(x0_v);
                let tx1 = _mm256_srli_epi32::<7>(x1_v);
                let ty0 = _mm256_srli_epi32::<7>(y0_v);
                let ty1 = _mm256_srli_epi32::<7>(y1_v);
                min_tx_v = _mm256_min_epu32(min_tx_v, _mm256_min_epu32(tx0, tx1));
                max_tx_v = _mm256_max_epu32(max_tx_v, _mm256_max_epu32(tx0, tx1));
                min_ty_v = _mm256_min_epu32(min_ty_v, _mm256_min_epu32(ty0, ty1));
                max_ty_v = _mm256_max_epu32(max_ty_v, _mm256_max_epu32(ty0, ty1));
            }
            base += 8;
        }
        let (min_tx, max_tx) = hmin_hmax_epu32(min_tx_v, max_tx_v);
        let (min_ty, max_ty) = hmin_hmax_epu32(min_ty_v, max_ty_v);
        if min_tx == max_tx && min_ty == max_ty {
            if let Some(pin) =
                pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
            {
                let p = pin.ptr as *const i32;
                let m127 = _mm256_set1_epi32(127);
                let mut base = 0usize;
                let mut rem_mask = qmask;
                while base < n_lanes {
                    let pair_bits = rem_mask & 0b11;
                    rem_mask >>= 2;
                    if pair_bits != 0 {
                        let lx0 = _mm256_and_si256(_mm256_loadu_si256(x0s.as_ptr().add(base) as *const __m256i), m127);
                        let lx1 = _mm256_and_si256(_mm256_loadu_si256(x1s.as_ptr().add(base) as *const __m256i), m127);
                        let ly0 = _mm256_slli_epi32::<7>(_mm256_and_si256(
                            _mm256_loadu_si256(y0s.as_ptr().add(base) as *const __m256i),
                            m127,
                        ));
                        let ly1 = _mm256_slli_epi32::<7>(_mm256_and_si256(
                            _mm256_loadu_si256(y1s.as_ptr().add(base) as *const __m256i),
                            m127,
                        ));
                        let p00 = _mm256_i32gather_epi32::<4>(p, _mm256_or_si256(ly0, lx0));
                        let p10 = _mm256_i32gather_epi32::<4>(p, _mm256_or_si256(ly0, lx1));
                        let p01 = _mm256_i32gather_epi32::<4>(p, _mm256_or_si256(ly1, lx0));
                        let p11 = _mm256_i32gather_epi32::<4>(p, _mm256_or_si256(ly1, lx1));
                        let fx = _mm256_loadu_ps(fxs.as_ptr().add(base));
                        let fy = _mm256_loadu_ps(fys.as_ptr().add(base));
                        filter_and_store_bilinear_pair::<BGRA, SRGB>(
                            pair_bits, base, p00, p10, p01, p11, fx, fy, out_r, out_g, out_b, out_a,
                        );
                    }
                    base += 8;
                }
                return;
            }
        }

        let mut cur_pin: Option<TexTilePin<'_>> = None;
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            let pair_bits = rem_mask & 0b11;
            rem_mask >>= 2;
            if pair_bits != 0 {
                let mut r00 = [0u32; 8];
                let mut r10 = [0u32; 8];
                let mut r01 = [0u32; 8];
                let mut r11 = [0u32; 8];
                for l in 0..8 {
                    if ((l < 4) && (pair_bits & 1) != 0) || ((l >= 4) && (pair_bits & 2) != 0) {
                        let i = base + l;
                        r00[l] = fetch_u32_rolling_tile(pool, &mut cur_pin, base_ptr, mw as u32, mh as u32, stride, x0s[i], y0s[i]);
                        r10[l] = fetch_u32_rolling_tile(pool, &mut cur_pin, base_ptr, mw as u32, mh as u32, stride, x1s[i], y0s[i]);
                        r01[l] = fetch_u32_rolling_tile(pool, &mut cur_pin, base_ptr, mw as u32, mh as u32, stride, x0s[i], y1s[i]);
                        r11[l] = fetch_u32_rolling_tile(pool, &mut cur_pin, base_ptr, mw as u32, mh as u32, stride, x1s[i], y1s[i]);
                    }
                }
                let p00 = _mm256_loadu_si256(r00.as_ptr() as *const __m256i);
                let p10 = _mm256_loadu_si256(r10.as_ptr() as *const __m256i);
                let p01 = _mm256_loadu_si256(r01.as_ptr() as *const __m256i);
                let p11 = _mm256_loadu_si256(r11.as_ptr() as *const __m256i);
                let fx = _mm256_loadu_ps(fxs.as_ptr().add(base));
                let fy = _mm256_loadu_ps(fys.as_ptr().add(base));
                filter_and_store_bilinear_pair::<BGRA, SRGB>(
                    pair_bits, base, p00, p10, p01, p11, fx, fy, out_r, out_g, out_b, out_a,
                );
            }
            base += 8;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe extern "C" fn sample_wave_cached_rgba8<
        const BGRA: bool,
        const SRGB: bool,
        const LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        let samp = &*r.samp;
        let abs_mip = img.base_mip.min((MAX_MIP_LEVELS - 1) as u32);
        let mw = mip_dim(img.width, abs_mip) as i32;
        let mh = mip_dim(img.height, abs_mip) as i32;
        let stride = img.mip_strides[abs_mip as usize] as usize;
        let base_off = (img.base_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
        let min_bytes = ((mh as usize).saturating_sub(1))
            .saturating_mul(stride)
            .saturating_add((mw as usize).saturating_mul(4));
        if img.ptr.is_null()
            || mw <= 0
            || mh <= 0
            || stride < (mw as usize) * 4
            || (base_off as u64).saturating_add(min_bytes as u64) > img.size
        {
            fill_wave_default(req);
            return;
        }
        let n_lanes = ((r.lane_count as usize).min(64)) & !3;
        let n_quads = n_lanes >> 2;
        let valid_qmask = if n_quads >= 16 {
            u16::MAX
        } else {
            (1u16 << n_quads) - 1
        };
        let qmask = r.active_quad_mask & valid_qmask;
        if qmask == 0 || n_lanes == 0 {
            return;
        }
        let base_ptr = img.ptr.add(base_off) as *const u8;
        let au = samp.address_u;
        let av = samp.address_v;
        if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
            sample_wave_cached_rgba8_inner::<BGRA, SRGB, LINEAR, ADDR_REPEAT, true>(
                r, base_ptr, mw, mh, stride, au, av, n_lanes, qmask,
            );
        } else {
            sample_wave_cached_rgba8_inner::<BGRA, SRGB, LINEAR, ADDR, false>(
                r, base_ptr, mw, mh, stride, au, av, n_lanes, qmask,
            );
        }
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    pub fn select_generic_fmt(fmt: u32, is_stencil: bool) -> Option<crate::runtime::WaveSampleFn> {
        match fmt {
            VK_FORMAT_R8G8_UNORM => Some(sample_wave_2d_fmt::<FmtR8G8Unorm>),
            VK_FORMAT_R5G6B5_UNORM_PACK16 => Some(sample_wave_2d_fmt::<FmtR5G6B5Unorm>),
            VK_FORMAT_B10G11R11_UFLOAT_PACK32 => Some(sample_wave_2d_fmt::<FmtB10G11R11Ufloat>),
            VK_FORMAT_R32_SFLOAT => Some(sample_wave_2d_fmt::<FmtR32Sfloat>),
            VK_FORMAT_D32_SFLOAT if !is_stencil => Some(sample_wave_2d_fmt::<FmtR32Sfloat>),
            VK_FORMAT_R32G32_SFLOAT => Some(sample_wave_2d_fmt::<FmtR32G32Sfloat>),
            VK_FORMAT_R32G32B32A32_SFLOAT => Some(sample_wave_2d_fmt::<FmtR32G32B32A32Sfloat>),
            VK_FORMAT_R16_SFLOAT if has_avx2_fma_f16c() => {
                Some(sample_wave_2d_fmt_f16c::<FmtR16SfloatF16c>)
            }
            VK_FORMAT_R16G16_SFLOAT if has_avx2_fma_f16c() => {
                Some(sample_wave_2d_fmt_f16c::<FmtR16G16SfloatF16c>)
            }
            VK_FORMAT_R16G16B16A16_SFLOAT if has_avx2_fma_f16c() => {
                Some(sample_wave_2d_fmt_f16c::<FmtR16G16B16A16SfloatF16c>)
            }
            _ => None,
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn select_wave_avx2_2d_generic_fmt(
    fmt: u32,
    is_stencil: bool,
) -> Option<crate::runtime::WaveSampleFn> {
    wave_avx2::select_generic_fmt(fmt, is_stencil)
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn select_wave_avx2_2d_single_r8(
    is_alpha: bool,
    linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_avx2::{sample_wave_2d_single_mip_r8_unorm, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
    if is_alpha {
        return match (linear, addr_mode) {
            (false, ADDR_REPEAT) => sample_wave_2d_single_mip_r8_unorm::<true, false, ADDR_REPEAT>,
            (false, ADDR_CLAMP) => sample_wave_2d_single_mip_r8_unorm::<true, false, ADDR_CLAMP>,
            (false, _) => sample_wave_2d_single_mip_r8_unorm::<true, false, ADDR_GENERAL>,
            (true, ADDR_REPEAT) => sample_wave_2d_single_mip_r8_unorm::<true, true, ADDR_REPEAT>,
            (true, ADDR_CLAMP) => sample_wave_2d_single_mip_r8_unorm::<true, true, ADDR_CLAMP>,
            (true, _) => sample_wave_2d_single_mip_r8_unorm::<true, true, ADDR_GENERAL>,
        };
    }
    match (linear, addr_mode) {
        (false, ADDR_REPEAT) => sample_wave_2d_single_mip_r8_unorm::<false, false, ADDR_REPEAT>,
        (false, ADDR_CLAMP) => sample_wave_2d_single_mip_r8_unorm::<false, false, ADDR_CLAMP>,
        (false, _) => sample_wave_2d_single_mip_r8_unorm::<false, false, ADDR_GENERAL>,
        (true, ADDR_REPEAT) => sample_wave_2d_single_mip_r8_unorm::<false, true, ADDR_REPEAT>,
        (true, ADDR_CLAMP) => sample_wave_2d_single_mip_r8_unorm::<false, true, ADDR_CLAMP>,
        (true, _) => sample_wave_2d_single_mip_r8_unorm::<false, true, ADDR_GENERAL>,
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn select_wave_avx2_2d_mip_r8(
    is_alpha: bool,
    mip_linear: bool,
    mag_linear: bool,
    min_linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_avx2::{sample_wave_2d_mip_r8_unorm, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
    if mag_linear && min_linear && mip_linear {
        return match (is_alpha, addr_mode) {
            (false, ADDR_REPEAT) => {
                sample_wave_2d_mip_r8_unorm::<false, true, true, true, ADDR_REPEAT>
            }
            (false, ADDR_CLAMP) => {
                sample_wave_2d_mip_r8_unorm::<false, true, true, true, ADDR_CLAMP>
            }
            (false, _) => sample_wave_2d_mip_r8_unorm::<false, true, true, true, ADDR_GENERAL>,
            (true, ADDR_REPEAT) => {
                sample_wave_2d_mip_r8_unorm::<true, true, true, true, ADDR_REPEAT>
            }
            (true, ADDR_CLAMP) => {
                sample_wave_2d_mip_r8_unorm::<true, true, true, true, ADDR_CLAMP>
            }
            (true, _) => sample_wave_2d_mip_r8_unorm::<true, true, true, true, ADDR_GENERAL>,
        };
    }
    macro_rules! dispatch {
        ($a:expr) => {
            match (mip_linear, mag_linear, min_linear) {
                (false, false, false) => {
                    sample_wave_2d_mip_r8_unorm::<$a, false, false, false, ADDR_GENERAL>
                }
                (false, false, true) => {
                    sample_wave_2d_mip_r8_unorm::<$a, false, false, true, ADDR_GENERAL>
                }
                (false, true, false) => {
                    sample_wave_2d_mip_r8_unorm::<$a, false, true, false, ADDR_GENERAL>
                }
                (false, true, true) => {
                    sample_wave_2d_mip_r8_unorm::<$a, false, true, true, ADDR_GENERAL>
                }
                (true, false, false) => {
                    sample_wave_2d_mip_r8_unorm::<$a, true, false, false, ADDR_GENERAL>
                }
                (true, false, true) => {
                    sample_wave_2d_mip_r8_unorm::<$a, true, false, true, ADDR_GENERAL>
                }
                (true, true, false) => {
                    sample_wave_2d_mip_r8_unorm::<$a, true, true, false, ADDR_GENERAL>
                }
                (true, true, true) => {
                    sample_wave_2d_mip_r8_unorm::<$a, true, true, true, ADDR_GENERAL>
                }
            }
        };
    }
    if is_alpha {
        dispatch!(true)
    } else {
        dispatch!(false)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn select_wave_avx2_2d_single_a2b10g10r10(
    linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_avx2::{sample_wave_2d_single_mip_a2b10g10r10, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
    match (linear, addr_mode) {
        (false, ADDR_REPEAT) => sample_wave_2d_single_mip_a2b10g10r10::<false, ADDR_REPEAT>,
        (false, ADDR_CLAMP) => sample_wave_2d_single_mip_a2b10g10r10::<false, ADDR_CLAMP>,
        (false, _) => sample_wave_2d_single_mip_a2b10g10r10::<false, ADDR_GENERAL>,
        (true, ADDR_REPEAT) => sample_wave_2d_single_mip_a2b10g10r10::<true, ADDR_REPEAT>,
        (true, ADDR_CLAMP) => sample_wave_2d_single_mip_a2b10g10r10::<true, ADDR_CLAMP>,
        (true, _) => sample_wave_2d_single_mip_a2b10g10r10::<true, ADDR_GENERAL>,
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn select_wave_avx2_2d_mip_a2b10g10r10(
    mip_linear: bool,
    mag_linear: bool,
    min_linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_avx2::{sample_wave_2d_mip_a2b10g10r10, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
    if mag_linear && min_linear && mip_linear {
        return match addr_mode {
            ADDR_REPEAT => sample_wave_2d_mip_a2b10g10r10::<true, true, true, ADDR_REPEAT>,
            ADDR_CLAMP => sample_wave_2d_mip_a2b10g10r10::<true, true, true, ADDR_CLAMP>,
            _ => sample_wave_2d_mip_a2b10g10r10::<true, true, true, ADDR_GENERAL>,
        };
    }
    match (mip_linear, mag_linear, min_linear) {
        (false, false, false) => sample_wave_2d_mip_a2b10g10r10::<false, false, false, ADDR_GENERAL>,
        (false, false, true) => sample_wave_2d_mip_a2b10g10r10::<false, false, true, ADDR_GENERAL>,
        (false, true, false) => sample_wave_2d_mip_a2b10g10r10::<false, true, false, ADDR_GENERAL>,
        (false, true, true) => sample_wave_2d_mip_a2b10g10r10::<false, true, true, ADDR_GENERAL>,
        (true, false, false) => sample_wave_2d_mip_a2b10g10r10::<true, false, false, ADDR_GENERAL>,
        (true, false, true) => sample_wave_2d_mip_a2b10g10r10::<true, false, true, ADDR_GENERAL>,
        (true, true, false) => sample_wave_2d_mip_a2b10g10r10::<true, true, false, ADDR_GENERAL>,
        (true, true, true) => sample_wave_2d_mip_a2b10g10r10::<true, true, true, ADDR_GENERAL>,
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn select_wave_avx2_2d_single(
    bgra: bool,
    srgb: bool,
    linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_avx2::{
        sample_wave_2d_single_mip, ADDR_CLAMP, ADDR_CLAMP_BORDER, ADDR_GENERAL, ADDR_REPEAT,
    };
    if srgb {
        return match (bgra, linear, addr_mode) {
            (false, false, ADDR_REPEAT) => sample_wave_2d_single_mip::<false, true, false, ADDR_REPEAT>,
            (false, false, ADDR_CLAMP) => sample_wave_2d_single_mip::<false, true, false, ADDR_CLAMP>,
            (false, false, ADDR_CLAMP_BORDER) => sample_wave_2d_single_mip::<false, true, false, ADDR_CLAMP_BORDER>,
            (false, false, _) => sample_wave_2d_single_mip::<false, true, false, ADDR_GENERAL>,
            (false, true, ADDR_REPEAT) => sample_wave_2d_single_mip::<false, true, true, ADDR_REPEAT>,
            (false, true, ADDR_CLAMP) => sample_wave_2d_single_mip::<false, true, true, ADDR_CLAMP>,
            (false, true, ADDR_CLAMP_BORDER) => sample_wave_2d_single_mip::<false, true, true, ADDR_CLAMP_BORDER>,
            (false, true, _) => sample_wave_2d_single_mip::<false, true, true, ADDR_GENERAL>,
            (true, false, ADDR_REPEAT) => sample_wave_2d_single_mip::<true, true, false, ADDR_REPEAT>,
            (true, false, ADDR_CLAMP) => sample_wave_2d_single_mip::<true, true, false, ADDR_CLAMP>,
            (true, false, ADDR_CLAMP_BORDER) => sample_wave_2d_single_mip::<true, true, false, ADDR_CLAMP_BORDER>,
            (true, false, _) => sample_wave_2d_single_mip::<true, true, false, ADDR_GENERAL>,
            (true, true, ADDR_REPEAT) => sample_wave_2d_single_mip::<true, true, true, ADDR_REPEAT>,
            (true, true, ADDR_CLAMP) => sample_wave_2d_single_mip::<true, true, true, ADDR_CLAMP>,
            (true, true, ADDR_CLAMP_BORDER) => sample_wave_2d_single_mip::<true, true, true, ADDR_CLAMP_BORDER>,
            (true, true, _) => sample_wave_2d_single_mip::<true, true, true, ADDR_GENERAL>,
        };
    }
    match (bgra, linear, addr_mode) {
        (false, false, ADDR_REPEAT) => sample_wave_2d_single_mip::<false, false, false, ADDR_REPEAT>,
        (false, false, ADDR_CLAMP) => sample_wave_2d_single_mip::<false, false, false, ADDR_CLAMP>,
        (false, false, ADDR_CLAMP_BORDER) => sample_wave_2d_single_mip::<false, false, false, ADDR_CLAMP_BORDER>,
        (false, false, _) => sample_wave_2d_single_mip::<false, false, false, ADDR_GENERAL>,
        (false, true, ADDR_REPEAT) => sample_wave_2d_single_mip::<false, false, true, ADDR_REPEAT>,
        (false, true, ADDR_CLAMP) => sample_wave_2d_single_mip::<false, false, true, ADDR_CLAMP>,
        (false, true, ADDR_CLAMP_BORDER) => sample_wave_2d_single_mip::<false, false, true, ADDR_CLAMP_BORDER>,
        (false, true, _) => sample_wave_2d_single_mip::<false, false, true, ADDR_GENERAL>,
        (true, false, ADDR_REPEAT) => sample_wave_2d_single_mip::<true, false, false, ADDR_REPEAT>,
        (true, false, ADDR_CLAMP) => sample_wave_2d_single_mip::<true, false, false, ADDR_CLAMP>,
        (true, false, ADDR_CLAMP_BORDER) => sample_wave_2d_single_mip::<true, false, false, ADDR_CLAMP_BORDER>,
        (true, false, _) => sample_wave_2d_single_mip::<true, false, false, ADDR_GENERAL>,
        (true, true, ADDR_REPEAT) => sample_wave_2d_single_mip::<true, false, true, ADDR_REPEAT>,
        (true, true, ADDR_CLAMP) => sample_wave_2d_single_mip::<true, false, true, ADDR_CLAMP>,
        (true, true, ADDR_CLAMP_BORDER) => sample_wave_2d_single_mip::<true, false, true, ADDR_CLAMP_BORDER>,
        (true, true, _) => sample_wave_2d_single_mip::<true, false, true, ADDR_GENERAL>,
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn select_wave_avx2_2d_mip(
    bgra: bool,
    srgb: bool,
    mip_linear: bool,
    mag_linear: bool,
    min_linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_avx2::{
        sample_wave_2d_mip, ADDR_CLAMP, ADDR_CLAMP_BORDER, ADDR_GENERAL, ADDR_REPEAT,
    };
    if mag_linear && min_linear && mip_linear {
        return match (bgra, srgb, addr_mode) {
            (false, false, ADDR_REPEAT) => sample_wave_2d_mip::<false, false, true, true, true, ADDR_REPEAT>,
            (false, false, ADDR_CLAMP) => sample_wave_2d_mip::<false, false, true, true, true, ADDR_CLAMP>,
            (false, false, ADDR_CLAMP_BORDER) => sample_wave_2d_mip::<false, false, true, true, true, ADDR_CLAMP_BORDER>,
            (false, false, _) => sample_wave_2d_mip::<false, false, true, true, true, ADDR_GENERAL>,
            (true, false, ADDR_REPEAT) => sample_wave_2d_mip::<true, false, true, true, true, ADDR_REPEAT>,
            (true, false, ADDR_CLAMP) => sample_wave_2d_mip::<true, false, true, true, true, ADDR_CLAMP>,
            (true, false, ADDR_CLAMP_BORDER) => sample_wave_2d_mip::<true, false, true, true, true, ADDR_CLAMP_BORDER>,
            (true, false, _) => sample_wave_2d_mip::<true, false, true, true, true, ADDR_GENERAL>,
            (false, true, ADDR_REPEAT) => sample_wave_2d_mip::<false, true, true, true, true, ADDR_REPEAT>,
            (false, true, ADDR_CLAMP) => sample_wave_2d_mip::<false, true, true, true, true, ADDR_CLAMP>,
            (false, true, ADDR_CLAMP_BORDER) => sample_wave_2d_mip::<false, true, true, true, true, ADDR_CLAMP_BORDER>,
            (false, true, _) => sample_wave_2d_mip::<false, true, true, true, true, ADDR_GENERAL>,
            (true, true, ADDR_REPEAT) => sample_wave_2d_mip::<true, true, true, true, true, ADDR_REPEAT>,
            (true, true, ADDR_CLAMP) => sample_wave_2d_mip::<true, true, true, true, true, ADDR_CLAMP>,
            (true, true, ADDR_CLAMP_BORDER) => sample_wave_2d_mip::<true, true, true, true, true, ADDR_CLAMP_BORDER>,
            (true, true, _) => sample_wave_2d_mip::<true, true, true, true, true, ADDR_GENERAL>,
        };
    }
    macro_rules! dispatch {
        ($b:expr, $s:expr, $ml:expr, $mag:expr, $min:expr) => {
            if addr_mode == ADDR_CLAMP_BORDER {
                sample_wave_2d_mip::<$b, $s, $ml, $mag, $min, ADDR_CLAMP_BORDER>
            } else {
                sample_wave_2d_mip::<$b, $s, $ml, $mag, $min, ADDR_GENERAL>
            }
        };
    }
    match (bgra, srgb, mip_linear, mag_linear, min_linear) {
        (false, false, false, false, false) => dispatch!(false, false, false, false, false),
        (false, false, false, false, true) => dispatch!(false, false, false, false, true),
        (false, false, false, true, false) => dispatch!(false, false, false, true, false),
        (false, false, false, true, true) => dispatch!(false, false, false, true, true),
        (false, false, true, false, false) => dispatch!(false, false, true, false, false),
        (false, false, true, false, true) => dispatch!(false, false, true, false, true),
        (false, false, true, true, false) => dispatch!(false, false, true, true, false),
        (false, false, true, true, true) => dispatch!(false, false, true, true, true),
        (false, true, false, false, false) => dispatch!(false, true, false, false, false),
        (false, true, false, false, true) => dispatch!(false, true, false, false, true),
        (false, true, false, true, false) => dispatch!(false, true, false, true, false),
        (false, true, false, true, true) => dispatch!(false, true, false, true, true),
        (false, true, true, false, false) => dispatch!(false, true, true, false, false),
        (false, true, true, false, true) => dispatch!(false, true, true, false, true),
        (false, true, true, true, false) => dispatch!(false, true, true, true, false),
        (false, true, true, true, true) => dispatch!(false, true, true, true, true),
        (true, false, false, false, false) => dispatch!(true, false, false, false, false),
        (true, false, false, false, true) => dispatch!(true, false, false, false, true),
        (true, false, false, true, false) => dispatch!(true, false, false, true, false),
        (true, false, false, true, true) => dispatch!(true, false, false, true, true),
        (true, false, true, false, false) => dispatch!(true, false, true, false, false),
        (true, false, true, false, true) => dispatch!(true, false, true, false, true),
        (true, false, true, true, false) => dispatch!(true, false, true, true, false),
        (true, false, true, true, true) => dispatch!(true, false, true, true, true),
        (true, true, false, false, false) => dispatch!(true, true, false, false, false),
        (true, true, false, false, true) => dispatch!(true, true, false, false, true),
        (true, true, false, true, false) => dispatch!(true, true, false, true, false),
        (true, true, false, true, true) => dispatch!(true, true, false, true, true),
        (true, true, true, false, false) => dispatch!(true, true, true, false, false),
        (true, true, true, false, true) => dispatch!(true, true, true, false, true),
        (true, true, true, true, false) => dispatch!(true, true, true, true, false),
        (true, true, true, true, true) => dispatch!(true, true, true, true, true),
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn select_wave_avx2_cube(
    bgra: bool,
    srgb: bool,
    mip_linear: bool,
    mag_linear: bool,
    min_linear: bool,
) -> crate::runtime::WaveSampleFn {
    use wave_avx2::sample_wave_cube;
    match (bgra, srgb, mip_linear, mag_linear, min_linear) {
        (false, false, false, false, false) => sample_wave_cube::<false, false, false, false, false>,
        (false, false, false, true, true) => sample_wave_cube::<false, false, false, true, true>,
        (false, false, true, true, true) => sample_wave_cube::<false, false, true, true, true>,
        (false, true, false, true, true) => sample_wave_cube::<false, true, false, true, true>,
        (false, true, true, true, true) => sample_wave_cube::<false, true, true, true, true>,
        (true, false, false, true, true) => sample_wave_cube::<true, false, false, true, true>,
        (true, false, true, true, true) => sample_wave_cube::<true, false, true, true, true>,
        (true, true, false, true, true) => sample_wave_cube::<true, true, false, true, true>,
        (true, true, true, true, true) => sample_wave_cube::<true, true, true, true, true>,
        _ => vrooom_sample_wave_fallback,
    }
}

#[cfg(target_arch = "aarch64")]
mod wave_neon {
    use super::*;
    use core::arch::aarch64::*;

    pub const ADDR_REPEAT: u8 = WAVE_ADDR_REPEAT;
    pub const ADDR_CLAMP: u8 = WAVE_ADDR_CLAMP;
    pub const ADDR_GENERAL: u8 = WAVE_ADDR_GENERAL;
    pub const ADDR_CLAMP_BORDER: u8 = WAVE_ADDR_CLAMP_BORDER;

    #[inline(always)]
    unsafe fn resolve_border_axis_4(
        raw: int32x4_t,
        size: i32,
        mode: u32,
        zero_i: int32x4_t,
        max_i: int32x4_t,
    ) -> (int32x4_t, uint32x4_t) {
        if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER {
            let oob = vorrq_u32(vcltq_s32(raw, zero_i), vcgtq_s32(raw, max_i));
            let safe = vminq_s32(vmaxq_s32(raw, zero_i), max_i);
            (safe, oob)
        } else {
            (wrap_vec4::<ADDR_GENERAL, false>(raw, size, mode, zero_i, max_i), vdupq_n_u32(0))
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn wrap_vec4_slow(c: int32x4_t, size: i32, mode: u32) -> int32x4_t {
        let pow2 = (size & (size - 1)) == 0;
        let mut raw = [0i32; 4];
        let mut out = [0i32; 4];
        vst1q_s32(raw.as_mut_ptr(), c);
        for l in 0..4 {
            out[l] = wrap_fast_2d(raw[l], size, pow2, mode);
        }
        vld1q_s32(out.as_ptr())
    }

    #[inline(always)]
    unsafe fn wrap_vec4<const ADDR: u8, const POW2: bool>(
        c: int32x4_t,
        size: i32,
        mode: u32,
        zero_i: int32x4_t,
        max_i: int32x4_t,
    ) -> int32x4_t {
        if ADDR == ADDR_REPEAT && POW2 {
            vandq_s32(c, max_i)
        } else if ADDR == ADDR_CLAMP {
            vminq_s32(vmaxq_s32(c, zero_i), max_i)
        } else if mode == VK_SAMPLER_ADDRESS_MODE_REPEAT && (size & (size - 1)) == 0 {
            vandq_s32(c, max_i)
        } else if mode == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE {
            vminq_s32(vmaxq_s32(c, zero_i), max_i)
        } else {
            wrap_vec4_slow(c, size, mode)
        }
    }

    #[inline(always)]
    unsafe fn deinterleave_mask<const BGRA: bool>() -> uint8x16_t {
        const MASK_RGBA: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
        const MASK_BGRA: [u8; 16] = [2, 6, 10, 14, 1, 5, 9, 13, 0, 4, 8, 12, 3, 7, 11, 15];
        if BGRA {
            vld1q_u8(MASK_BGRA.as_ptr())
        } else {
            vld1q_u8(MASK_RGBA.as_ptr())
        }
    }

    /// Exact unsigned 0.16 fixed-point `round((a * (65535 - w) + b * w) / 65535)` with zero
    /// downward bias (`lerp(k, k, w) == k`, `lerp(a, b, 0) == a`, `lerp(a, b, 65535) == b` for
    /// all `a, b, w in 0..=65535`). Max intermediate `65535 * 65535 + 65534 = 0xFFFE_FFFF < u32::MAX`.
    #[inline(always)]
    unsafe fn lerp_u16_fx16(a: uint16x8_t, b: uint16x8_t, w: uint16x8_t) -> uint16x8_t {
        let iw = vmvnq_u16(w);
        let p_lo = vmlal_u16(
            vmull_u16(vget_low_u16(a), vget_low_u16(iw)),
            vget_low_u16(b),
            vget_low_u16(w),
        );
        let p_hi = vmlal_high_u16(vmull_high_u16(a, iw), b, w);
        let r_lo = vrshrn_n_u32::<16>(vsraq_n_u32::<16>(p_lo, p_lo));
        vrshrn_high_n_u32::<16>(r_lo, vsraq_n_u32::<16>(p_hi, p_hi))
    }

    #[inline(always)]
    unsafe fn weights_f32x4_to_u16_dup(f: float32x4_t) -> uint16x8_t {
        let wi = vcvtnq_u32_f32(vmulq_n_f32(f, 65535.0));
        let w4 = vmovn_u32(wi);
        vcombine_u16(w4, w4)
    }

    #[inline(always)]
    unsafe fn store_fx16_4_to_soa(
        rg: uint16x8_t,
        ba: uint16x8_t,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) {
        const INV65535: f32 = 1.0 / 65535.0;
        vst1q_f32(
            out_r,
            vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(rg))), INV65535),
        );
        vst1q_f32(
            out_g,
            vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(rg)), INV65535),
        );
        vst1q_f32(
            out_b,
            vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(ba))), INV65535),
        );
        vst1q_f32(
            out_a,
            vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(ba)), INV65535),
        );
    }

    #[inline(always)]
    unsafe fn store_u8_4_to_soa<const BGRA: bool>(
        pv: uint32x4_t,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) {
        const INV255: f32 = 1.0 / 255.0;
        let ff = vdupq_n_u32(0xFF);
        let c0 = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(pv, ff)), INV255);
        let c1 = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<8>(pv), ff)), INV255);
        let c2 = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<16>(pv), ff)), INV255);
        let c3 = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(pv)), INV255);
        if BGRA {
            vst1q_f32(out_r, c2);
            vst1q_f32(out_g, c1);
            vst1q_f32(out_b, c0);
            vst1q_f32(out_a, c3);
        } else {
            vst1q_f32(out_r, c0);
            vst1q_f32(out_g, c1);
            vst1q_f32(out_b, c2);
            vst1q_f32(out_a, c3);
        }
    }

    #[inline(always)]
    unsafe fn gather_bilinear_4(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        x0_v: int32x4_t,
        x1_v: int32x4_t,
        y0_v: int32x4_t,
        y1_v: int32x4_t,
    ) -> (uint32x4_t, uint32x4_t, uint32x4_t, uint32x4_t) {
        let fits_i32 = (mh as u64)
            .saturating_mul(stride as u64)
            .saturating_add((mw as u64).saturating_mul(4))
            <= i32::MAX as u64;
        let adj = vceqq_s32(vaddq_s32(x0_v, vdupq_n_s32(1)), x1_v);
        if vminvq_u32(adj) == u32::MAX {
            let (q00, q01, q02, q03, q10, q11, q12, q13) = if fits_i32 {
                let stride_v = vdupq_n_s32(stride as i32);
                let xo_v = vshlq_n_s32::<2>(x0_v);
                let o0 = vreinterpretq_u32_s32(vmlaq_s32(xo_v, y0_v, stride_v));
                let o1 = vreinterpretq_u32_s32(vmlaq_s32(xo_v, y1_v, stride_v));
                (
                    core::ptr::read_unaligned(base_ptr.add(vgetq_lane_u32::<0>(o0) as usize) as *const u64),
                    core::ptr::read_unaligned(base_ptr.add(vgetq_lane_u32::<1>(o0) as usize) as *const u64),
                    core::ptr::read_unaligned(base_ptr.add(vgetq_lane_u32::<2>(o0) as usize) as *const u64),
                    core::ptr::read_unaligned(base_ptr.add(vgetq_lane_u32::<3>(o0) as usize) as *const u64),
                    core::ptr::read_unaligned(base_ptr.add(vgetq_lane_u32::<0>(o1) as usize) as *const u64),
                    core::ptr::read_unaligned(base_ptr.add(vgetq_lane_u32::<1>(o1) as usize) as *const u64),
                    core::ptr::read_unaligned(base_ptr.add(vgetq_lane_u32::<2>(o1) as usize) as *const u64),
                    core::ptr::read_unaligned(base_ptr.add(vgetq_lane_u32::<3>(o1) as usize) as *const u64),
                )
            } else {
                let mut x0 = [0i32; 4];
                let mut y0 = [0i32; 4];
                let mut y1 = [0i32; 4];
                vst1q_s32(x0.as_mut_ptr(), x0_v);
                vst1q_s32(y0.as_mut_ptr(), y0_v);
                vst1q_s32(y1.as_mut_ptr(), y1_v);
                let mut q0 = [0u64; 4];
                let mut q1 = [0u64; 4];
                for l in 0..4 {
                    let xo = (x0[l] as usize) * 4;
                    q0[l] = core::ptr::read_unaligned(
                        base_ptr.add((y0[l] as usize) * stride + xo) as *const u64,
                    );
                    q1[l] = core::ptr::read_unaligned(
                        base_ptr.add((y1[l] as usize) * stride + xo) as *const u64,
                    );
                }
                (q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3])
            };
            let a0 = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q00), vcreate_u64(q01)));
            let b0 = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q02), vcreate_u64(q03)));
            let a1 = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q10), vcreate_u64(q11)));
            let b1 = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q12), vcreate_u64(q13)));
            return (
                vuzp1q_u32(a0, b0),
                vuzp2q_u32(a0, b0),
                vuzp1q_u32(a1, b1),
                vuzp2q_u32(a1, b1),
            );
        }

        let mut x0 = [0i32; 4];
        let mut x1 = [0i32; 4];
        vst1q_s32(x0.as_mut_ptr(), x0_v);
        vst1q_s32(x1.as_mut_ptr(), x1_v);
        let mut p00 = [0u32; 4];
        let mut p10 = [0u32; 4];
        let mut p01 = [0u32; 4];
        let mut p11 = [0u32; 4];
        if fits_i32 {
            let stride_v = vdupq_n_s32(stride as i32);
            let mut y0_off = [0u32; 4];
            let mut y1_off = [0u32; 4];
            vst1q_u32(
                y0_off.as_mut_ptr(),
                vreinterpretq_u32_s32(vmulq_s32(y0_v, stride_v)),
            );
            vst1q_u32(
                y1_off.as_mut_ptr(),
                vreinterpretq_u32_s32(vmulq_s32(y1_v, stride_v)),
            );
            for l in 0..4 {
                let r0 = base_ptr.add(y0_off[l] as usize);
                let r1 = base_ptr.add(y1_off[l] as usize);
                let xo0 = (x0[l] as usize) * 4;
                let xo1 = (x1[l] as usize) * 4;
                p00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
                p10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
                p01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
                p11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
            }
        } else {
            let mut y0 = [0i32; 4];
            let mut y1 = [0i32; 4];
            vst1q_s32(y0.as_mut_ptr(), y0_v);
            vst1q_s32(y1.as_mut_ptr(), y1_v);
            for l in 0..4 {
                let r0 = base_ptr.add((y0[l] as usize) * stride);
                let r1 = base_ptr.add((y1[l] as usize) * stride);
                let xo0 = (x0[l] as usize) * 4;
                let xo1 = (x1[l] as usize) * 4;
                p00[l] = core::ptr::read_unaligned(r0.add(xo0) as *const u32);
                p10[l] = core::ptr::read_unaligned(r0.add(xo1) as *const u32);
                p01[l] = core::ptr::read_unaligned(r1.add(xo0) as *const u32);
                p11[l] = core::ptr::read_unaligned(r1.add(xo1) as *const u32);
            }
        }
        (
            vld1q_u32(p00.as_ptr()),
            vld1q_u32(p10.as_ptr()),
            vld1q_u32(p01.as_ptr()),
            vld1q_u32(p11.as_ptr()),
        )
    }

    #[inline(always)]
    unsafe fn sample_level_4_nearest_packed<const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        border_u32: u32,
        uv: float32x4_t,
        vv: float32x4_t,
    ) -> uint32x4_t {
        let zero_i = vdupq_n_s32(0);
        let max_w_i = vdupq_n_s32(mw - 1);
        let max_h_i = vdupq_n_s32(mh - 1);
        let fu = vmulq_n_f32(uv, mw as f32);
        let fv = vmulq_n_f32(vv, mh as f32);
        let ix_raw = vcvtq_s32_f32(vrndmq_f32(fu));
        let iy_raw = vcvtq_s32_f32(vrndmq_f32(fv));
        let (ix_v, iy_v, oob) = if ADDR == ADDR_CLAMP_BORDER {
            let (ix_s, oob_x) = resolve_border_axis_4(ix_raw, mw, au, zero_i, max_w_i);
            let (iy_s, oob_y) = resolve_border_axis_4(iy_raw, mh, av, zero_i, max_h_i);
            (ix_s, iy_s, vorrq_u32(oob_x, oob_y))
        } else {
            (
                wrap_vec4::<ADDR, POW2>(ix_raw, mw, au, zero_i, max_w_i),
                wrap_vec4::<ADDR, POW2>(iy_raw, mh, av, zero_i, max_h_i),
                vdupq_n_u32(0),
            )
        };
        let mut ix = [0i32; 4];
        let mut iy = [0i32; 4];
        vst1q_s32(ix.as_mut_ptr(), ix_v);
        vst1q_s32(iy.as_mut_ptr(), iy_v);
        let mut p = [0u32; 4];
        for l in 0..4 {
            p[l] = core::ptr::read_unaligned(
                base_ptr.add((iy[l] as usize) * stride + (ix[l] as usize) * 4) as *const u32,
            );
        }
        let mut pv = vld1q_u32(p.as_ptr());
        if ADDR == ADDR_CLAMP_BORDER && vmaxvq_u32(oob) != 0 {
            pv = vbslq_u32(oob, vdupq_n_u32(border_u32), pv);
        }
        pv
    }

    /// 4-wide unsigned 0.16 fixed-point bilinear filter returning `(rg16, ba16)`.
    #[inline(always)]
    unsafe fn sample_level_4_fx16<
        const BGRA: bool,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        border_u32: u32,
        uv: float32x4_t,
        vv: float32x4_t,
    ) -> (uint16x8_t, uint16x8_t) {
        let shuf = deinterleave_mask::<BGRA>();
        if !LINEAR {
            let pv = sample_level_4_nearest_packed::<ADDR, POW2>(
                base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
            );
            let s = vqtbl1q_u8(vreinterpretq_u8_u32(pv), shuf);
            return (
                vreinterpretq_u16_u8(vzip1q_u8(s, s)),
                vreinterpretq_u16_u8(vzip2q_u8(s, s)),
            );
        }
        let zero_i = vdupq_n_s32(0);
        let one_i = vdupq_n_s32(1);
        let max_w_i = vdupq_n_s32(mw - 1);
        let max_h_i = vdupq_n_s32(mh - 1);
        let half = vdupq_n_f32(0.5);
        let su = vsubq_f32(vmulq_n_f32(uv, mw as f32), half);
        let sv = vsubq_f32(vmulq_n_f32(vv, mh as f32), half);
        let flu = vrndmq_f32(su);
        let flv = vrndmq_f32(sv);
        let fx = vsubq_f32(su, flu);
        let fy = vsubq_f32(sv, flv);
        let x0_raw = vcvtq_s32_f32(flu);
        let y0_raw = vcvtq_s32_f32(flv);
        let x1_raw = vqaddq_s32(x0_raw, one_i);
        let y1_raw = vqaddq_s32(y0_raw, one_i);
        let (p00, p10, p01, p11) = if ADDR == ADDR_CLAMP_BORDER {
            let (x0_v, oob_x0) = resolve_border_axis_4(x0_raw, mw, au, zero_i, max_w_i);
            let (x1_v, oob_x1) = resolve_border_axis_4(x1_raw, mw, au, zero_i, max_w_i);
            let (y0_v, oob_y0) = resolve_border_axis_4(y0_raw, mh, av, zero_i, max_h_i);
            let (y1_v, oob_y1) = resolve_border_axis_4(y1_raw, mh, av, zero_i, max_h_i);
            let (mut q00, mut q10, mut q01, mut q11) =
                gather_bilinear_4(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
            let any_oob = vorrq_u32(vorrq_u32(oob_x0, oob_x1), vorrq_u32(oob_y0, oob_y1));
            if vmaxvq_u32(any_oob) != 0 {
                let bv = vdupq_n_u32(border_u32);
                q00 = vbslq_u32(vorrq_u32(oob_x0, oob_y0), bv, q00);
                q10 = vbslq_u32(vorrq_u32(oob_x1, oob_y0), bv, q10);
                q01 = vbslq_u32(vorrq_u32(oob_x0, oob_y1), bv, q01);
                q11 = vbslq_u32(vorrq_u32(oob_x1, oob_y1), bv, q11);
            }
            (q00, q10, q01, q11)
        } else {
            let x0_v = wrap_vec4::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
            let x1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(x0_raw, one_i), mw, au, zero_i, max_w_i);
            let y0_v = wrap_vec4::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
            let y1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(y0_raw, one_i), mh, av, zero_i, max_h_i);
            gather_bilinear_4(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v)
        };
        let s00 = vqtbl1q_u8(vreinterpretq_u8_u32(p00), shuf);
        let s10 = vqtbl1q_u8(vreinterpretq_u8_u32(p10), shuf);
        let s01 = vqtbl1q_u8(vreinterpretq_u8_u32(p01), shuf);
        let s11 = vqtbl1q_u8(vreinterpretq_u8_u32(p11), shuf);

        let fxw = weights_f32x4_to_u16_dup(fx);
        let fyw = weights_f32x4_to_u16_dup(fy);

        let rg_top = lerp_u16_fx16(
            vreinterpretq_u16_u8(vzip1q_u8(s00, s00)),
            vreinterpretq_u16_u8(vzip1q_u8(s10, s10)),
            fxw,
        );
        let rg_bot = lerp_u16_fx16(
            vreinterpretq_u16_u8(vzip1q_u8(s01, s01)),
            vreinterpretq_u16_u8(vzip1q_u8(s11, s11)),
            fxw,
        );
        let ba_top = lerp_u16_fx16(
            vreinterpretq_u16_u8(vzip2q_u8(s00, s00)),
            vreinterpretq_u16_u8(vzip2q_u8(s10, s10)),
            fxw,
        );
        let ba_bot = lerp_u16_fx16(
            vreinterpretq_u16_u8(vzip2q_u8(s01, s01)),
            vreinterpretq_u16_u8(vzip2q_u8(s11, s11)),
            fxw,
        );

        (lerp_u16_fx16(rg_top, rg_bot, fyw), lerp_u16_fx16(ba_top, ba_bot, fyw))
    }

    /// Pure-SIMD NEON 4-wide sRGB u8 -> linear f32 decode matching `wave_avx2::srgb_ch8`
    /// (exact IEC 61966-2-1 toe `u <= 10` + degree-4 minimax polynomial, 0/256 8-bit roundtrip
    /// mismatches, exact `0 -> 0.0` and `255 -> 1.0`).
    #[inline(always)]
    unsafe fn srgb_ch4<const CH: usize>(pv: uint32x4_t) -> float32x4_t {
        let ff = vdupq_n_u32(0xFF);
        let byte_u = match CH {
            0 => vandq_u32(pv, ff),
            1 => vandq_u32(vshrq_n_u32::<8>(pv), ff),
            _ => vandq_u32(vshrq_n_u32::<16>(pv), ff),
        };
        let x = vcvtq_f32_u32(byte_u);
        let lin = vmulq_n_f32(x, 1.0 / (12.92 * 255.0));
        let p = vfmaq_f32(
            vdupq_n_f32(3.012223359633026e-8),
            x,
            vdupq_n_f32(-2.4067133702621035e-11),
        );
        let p = vfmaq_f32(vdupq_n_f32(8.851636266626883e-6), x, p);
        let p = vfmaq_f32(vdupq_n_f32(1.001241835183464e-4), x, p);
        let p = vfmaq_f32(vdupq_n_f32(1.1845231056213379e-3), x, p);
        let is_pow = vcgtq_u32(byte_u, vdupq_n_u32(10));
        vbslq_f32(is_pow, p, lin)
    }

    #[inline(always)]
    unsafe fn srgb_r<const BGRA: bool>(pv: uint32x4_t) -> float32x4_t {
        if BGRA {
            srgb_ch4::<2>(pv)
        } else {
            srgb_ch4::<0>(pv)
        }
    }

    #[inline(always)]
    unsafe fn srgb_b<const BGRA: bool>(pv: uint32x4_t) -> float32x4_t {
        if BGRA {
            srgb_ch4::<0>(pv)
        } else {
            srgb_ch4::<2>(pv)
        }
    }

    #[inline(always)]
    unsafe fn sample_level_4_srgb<
        const BGRA: bool,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        border_u32: u32,
        uv: float32x4_t,
        vv: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        const INV255: f32 = 1.0 / 255.0;
        if !LINEAR {
            let pv = sample_level_4_nearest_packed::<ADDR, POW2>(
                base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
            );
            let r = srgb_r::<BGRA>(pv);
            let g = srgb_ch4::<1>(pv);
            let b = srgb_b::<BGRA>(pv);
            let a = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(pv)), INV255);
            return (r, g, b, a);
        }
        let zero_i = vdupq_n_s32(0);
        let one_i = vdupq_n_s32(1);
        let max_w_i = vdupq_n_s32(mw - 1);
        let max_h_i = vdupq_n_s32(mh - 1);
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let su = vsubq_f32(vmulq_n_f32(uv, mw as f32), half);
        let sv = vsubq_f32(vmulq_n_f32(vv, mh as f32), half);
        let flu = vrndmq_f32(su);
        let flv = vrndmq_f32(sv);
        let fx = vsubq_f32(su, flu);
        let fy = vsubq_f32(sv, flv);
        let ifx = vsubq_f32(one, fx);
        let ify = vsubq_f32(one, fy);
        let x0_raw = vcvtq_s32_f32(flu);
        let y0_raw = vcvtq_s32_f32(flv);
        let x1_raw = vqaddq_s32(x0_raw, one_i);
        let y1_raw = vqaddq_s32(y0_raw, one_i);
        let (p00_v, p10_v, p01_v, p11_v) = if ADDR == ADDR_CLAMP_BORDER {
            let (x0_v, oob_x0) = resolve_border_axis_4(x0_raw, mw, au, zero_i, max_w_i);
            let (x1_v, oob_x1) = resolve_border_axis_4(x1_raw, mw, au, zero_i, max_w_i);
            let (y0_v, oob_y0) = resolve_border_axis_4(y0_raw, mh, av, zero_i, max_h_i);
            let (y1_v, oob_y1) = resolve_border_axis_4(y1_raw, mh, av, zero_i, max_h_i);
            let (mut q00, mut q10, mut q01, mut q11) =
                gather_bilinear_4(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
            let any_oob = vorrq_u32(vorrq_u32(oob_x0, oob_x1), vorrq_u32(oob_y0, oob_y1));
            if vmaxvq_u32(any_oob) != 0 {
                let bv = vdupq_n_u32(border_u32);
                q00 = vbslq_u32(vorrq_u32(oob_x0, oob_y0), bv, q00);
                q10 = vbslq_u32(vorrq_u32(oob_x1, oob_y0), bv, q10);
                q01 = vbslq_u32(vorrq_u32(oob_x0, oob_y1), bv, q01);
                q11 = vbslq_u32(vorrq_u32(oob_x1, oob_y1), bv, q11);
            }
            (q00, q10, q01, q11)
        } else {
            let x0_v = wrap_vec4::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
            let x1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(x0_raw, one_i), mw, au, zero_i, max_w_i);
            let y0_v = wrap_vec4::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
            let y1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(y0_raw, one_i), mh, av, zero_i, max_h_i);
            gather_bilinear_4(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v)
        };
        let w00 = vmulq_f32(ifx, ify);
        let w10 = vmulq_f32(fx, ify);
        let w01 = vmulq_f32(ifx, fy);
        let w11 = vmulq_f32(fx, fy);
        let r = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(srgb_r::<BGRA>(p11_v), w11), srgb_r::<BGRA>(p01_v), w01),
                srgb_r::<BGRA>(p10_v),
                w10,
            ),
            srgb_r::<BGRA>(p00_v),
            w00,
        );
        let g = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(srgb_ch4::<1>(p11_v), w11), srgb_ch4::<1>(p01_v), w01),
                srgb_ch4::<1>(p10_v),
                w10,
            ),
            srgb_ch4::<1>(p00_v),
            w00,
        );
        let b = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(vmulq_f32(srgb_b::<BGRA>(p11_v), w11), srgb_b::<BGRA>(p01_v), w01),
                srgb_b::<BGRA>(p10_v),
                w10,
            ),
            srgb_b::<BGRA>(p00_v),
            w00,
        );
        let a = vmulq_n_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(
                        vmulq_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(p11_v)), w11),
                        vcvtq_f32_u32(vshrq_n_u32::<24>(p01_v)),
                        w01,
                    ),
                    vcvtq_f32_u32(vshrq_n_u32::<24>(p10_v)),
                    w10,
                ),
                vcvtq_f32_u32(vshrq_n_u32::<24>(p00_v)),
                w00,
            ),
            INV255,
        );
        (r, g, b, a)
    }

    /// 4-wide NEON nearest/bilinear sampler for `VK_FORMAT_A2B10G10R10_UNORM_PACK32`.
    #[inline(always)]
    unsafe fn sample_level_4_a2b10g10r10<const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        uv: float32x4_t,
        vv: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        const INV1023: f32 = 1.0 / 1023.0;
        const INV3: f32 = 1.0 / 3.0;
        let m3ff = vdupq_n_u32(0x3FF);
        if !LINEAR {
            let pv = sample_level_4_nearest_packed::<ADDR, POW2>(
                base_ptr, mw, mh, stride, au, av, 0, uv, vv,
            );
            let r = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(pv, m3ff)), INV1023);
            let g = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<10>(pv), m3ff)), INV1023);
            let b = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<20>(pv), m3ff)), INV1023);
            let a = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<30>(pv)), INV3);
            return (r, g, b, a);
        }
        let zero_i = vdupq_n_s32(0);
        let one_i = vdupq_n_s32(1);
        let max_w_i = vdupq_n_s32(mw - 1);
        let max_h_i = vdupq_n_s32(mh - 1);
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let su = vsubq_f32(vmulq_n_f32(uv, mw as f32), half);
        let sv = vsubq_f32(vmulq_n_f32(vv, mh as f32), half);
        let flu = vrndmq_f32(su);
        let flv = vrndmq_f32(sv);
        let fx = vsubq_f32(su, flu);
        let fy = vsubq_f32(sv, flv);
        let ifx = vsubq_f32(one, fx);
        let ify = vsubq_f32(one, fy);
        let x0_raw = vcvtq_s32_f32(flu);
        let y0_raw = vcvtq_s32_f32(flv);
        let x0_v = wrap_vec4::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
        let x1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(x0_raw, one_i), mw, au, zero_i, max_w_i);
        let y0_v = wrap_vec4::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
        let y1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(y0_raw, one_i), mh, av, zero_i, max_h_i);

        let (p00, p10, p01, p11) =
            gather_bilinear_4(base_ptr, mw, mh, stride, x0_v, x1_v, y0_v, y1_v);
        let w00 = vmulq_f32(ifx, ify);
        let w10 = vmulq_f32(fx, ify);
        let w01 = vmulq_f32(ifx, fy);
        let w11 = vmulq_f32(fx, fy);

        let w00_10 = vmulq_n_f32(w00, INV1023);
        let w10_10 = vmulq_n_f32(w10, INV1023);
        let w01_10 = vmulq_n_f32(w01, INV1023);
        let w11_10 = vmulq_n_f32(w11, INV1023);

        let r = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vmulq_f32(vcvtq_f32_u32(vandq_u32(p11, m3ff)), w11_10),
                    vcvtq_f32_u32(vandq_u32(p01, m3ff)),
                    w01_10,
                ),
                vcvtq_f32_u32(vandq_u32(p10, m3ff)),
                w10_10,
            ),
            vcvtq_f32_u32(vandq_u32(p00, m3ff)),
            w00_10,
        );
        let g = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<10>(p11), m3ff)), w11_10),
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<10>(p01), m3ff)),
                    w01_10,
                ),
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<10>(p10), m3ff)),
                w10_10,
            ),
            vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<10>(p00), m3ff)),
            w00_10,
        );
        let b = vfmaq_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<20>(p11), m3ff)), w11_10),
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<20>(p01), m3ff)),
                    w01_10,
                ),
                vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<20>(p10), m3ff)),
                w10_10,
            ),
            vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<20>(p00), m3ff)),
            w00_10,
        );
        let a = vmulq_n_f32(
            vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(
                        vmulq_f32(vcvtq_f32_u32(vshrq_n_u32::<30>(p11)), w11),
                        vcvtq_f32_u32(vshrq_n_u32::<30>(p01)),
                        w01,
                    ),
                    vcvtq_f32_u32(vshrq_n_u32::<30>(p10)),
                    w10,
                ),
                vcvtq_f32_u32(vshrq_n_u32::<30>(p00)),
                w00,
            ),
            INV3,
        );
        (r, g, b, a)
    }

    #[inline(always)]
    unsafe fn run_single_level_wave_a2b10g10r10<
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        u_ptr: *const f32,
        v_ptr: *const f32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            if (rem_mask & 1) != 0 {
                let uv = vld1q_f32(u_ptr.add(base));
                let vv = vld1q_f32(v_ptr.add(base));
                let (r, g, b, a) = sample_level_4_a2b10g10r10::<LINEAR, ADDR, POW2>(
                    base_ptr, mw, mh, stride, au, av, uv, vv,
                );
                vst1q_f32(out_r.add(base), r);
                vst1q_f32(out_g.add(base), g);
                vst1q_f32(out_b.add(base), b);
                vst1q_f32(out_a.add(base), a);
            }
            rem_mask >>= 1;
            base += 4;
        }
    }

    pub unsafe extern "C" fn sample_wave_2d_single_mip_a2b10g10r10<
        const LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let (base_ptr, mw, mh, stride) = wave_level_info(img, 0, 0);
        let au = samp.address_u;
        let av = samp.address_v;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();
        if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
            run_single_level_wave_a2b10g10r10::<LINEAR, ADDR_REPEAT, true>(
                base_ptr, mw, mh, stride, au, av, out_r, out_g, out_r, out_g, out_b, out_a,
                n_lanes, qmask,
            );
        } else {
            run_single_level_wave_a2b10g10r10::<LINEAR, ADDR, false>(
                base_ptr, mw, mh, stride, au, av, out_r, out_g, out_r, out_g, out_b, out_a,
                n_lanes, qmask,
            );
        }
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    pub unsafe extern "C" fn sample_wave_2d_mip_a2b10g10r10<
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let au = samp.address_u;
        let av = samp.address_v;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();

        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            out_r,
            out_g,
            out_a,
            n_lanes,
            qmask,
            MIP_LINEAR,
            MAG_LINEAR,
            MIN_LINEAR,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };

        if plan.uniform && (!MIP_LINEAR || !plan.any_blend) {
            let (bp, mw, mh, st) = wave_level_info(img, plan.u_m0, 0);
            let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
            match (plan.u_lin, pow2) {
                (true, true) => run_single_level_wave_a2b10g10r10::<true, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                    qmask,
                ),
                (true, false) => run_single_level_wave_a2b10g10r10::<true, ADDR, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                    qmask,
                ),
                (false, true) => run_single_level_wave_a2b10g10r10::<false, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                    qmask,
                ),
                (false, false) => run_single_level_wave_a2b10g10r10::<false, ADDR, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                    qmask,
                ),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        if plan.uniform {
            let (bp0, mw0, mh0, st0) = wave_level_info(img, plan.u_m0, 0);
            let (bp1, mw1, mh1, st1) = wave_level_info(img, plan.u_m1, 0);
            let pow2 = ADDR == ADDR_REPEAT
                && (mw0 & (mw0 - 1)) == 0
                && (mh0 & (mh0 - 1)) == 0
                && (mw1 & (mw1 - 1)) == 0
                && (mh1 & (mh1 - 1)) == 0;
            let frac_arr = &plan.frac;
            macro_rules! tri_a2b10 {
                ($lin:expr, $addr:expr, $p2:expr) => {{
                    let mut base = 0usize;
                    let mut q = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        if (rem_mask & 1) != 0 {
                            let uv = vld1q_f32(out_r.add(base));
                            let vv = vld1q_f32(out_g.add(base));
                            let (r0, g0, b0, a0) = sample_level_4_a2b10g10r10::<$lin, $addr, $p2>(
                                bp0, mw0, mh0, st0, au, av, uv, vv,
                            );
                            let (r1, g1, b1, a1) = sample_level_4_a2b10g10r10::<$lin, $addr, $p2>(
                                bp1, mw1, mh1, st1, au, av, uv, vv,
                            );
                            let tv = vdupq_n_f32(frac_arr[q]);
                            vst1q_f32(out_r.add(base), vfmaq_f32(r0, tv, vsubq_f32(r1, r0)));
                            vst1q_f32(out_g.add(base), vfmaq_f32(g0, tv, vsubq_f32(g1, g0)));
                            vst1q_f32(out_b.add(base), vfmaq_f32(b0, tv, vsubq_f32(b1, b0)));
                            vst1q_f32(out_a.add(base), vfmaq_f32(a0, tv, vsubq_f32(a1, a0)));
                        }
                        rem_mask >>= 1;
                        base += 4;
                        q += 1;
                    }
                }};
            }
            match (plan.u_lin, pow2) {
                (true, true) => tri_a2b10!(true, ADDR_REPEAT, true),
                (true, false) => tri_a2b10!(true, ADDR, false),
                (false, true) => tri_a2b10!(false, ADDR_REPEAT, true),
                (false, false) => tri_a2b10!(false, ADDR, false),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        sample_wave_fallback_nonuniform(req);
    }

    /// 4-wide NEON nearest/bilinear single-channel sampler for `VK_FORMAT_R8_UNORM` and
    /// `VK_FORMAT_A8_UNORM` (1 byte/texel, zero OOB reads at texture borders).
    #[inline(always)]
    unsafe fn sample_level_4_r8_unorm<const LINEAR: bool, const ADDR: u8, const POW2: bool>(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        uv: float32x4_t,
        vv: float32x4_t,
    ) -> float32x4_t {
        const INV255: f32 = 1.0 / 255.0;
        let zero_i = vdupq_n_s32(0);
        let max_w_i = vdupq_n_s32(mw - 1);
        let max_h_i = vdupq_n_s32(mh - 1);
        if !LINEAR {
            let fu = vmulq_n_f32(uv, mw as f32);
            let fv = vmulq_n_f32(vv, mh as f32);
            let ix_v = wrap_vec4::<ADDR, POW2>(
                vcvtq_s32_f32(vrndmq_f32(fu)),
                mw,
                au,
                zero_i,
                max_w_i,
            );
            let iy_v = wrap_vec4::<ADDR, POW2>(
                vcvtq_s32_f32(vrndmq_f32(fv)),
                mh,
                av,
                zero_i,
                max_h_i,
            );
            let mut ix = [0i32; 4];
            let mut iy = [0i32; 4];
            vst1q_s32(ix.as_mut_ptr(), ix_v);
            vst1q_s32(iy.as_mut_ptr(), iy_v);
            let mut p = [0u32; 4];
            for l in 0..4 {
                p[l] = *base_ptr.add((iy[l] as usize) * stride + (ix[l] as usize)) as u32;
            }
            return vmulq_n_f32(vcvtq_f32_u32(vld1q_u32(p.as_ptr())), INV255);
        }
        let one_i = vdupq_n_s32(1);
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let su = vsubq_f32(vmulq_n_f32(uv, mw as f32), half);
        let sv = vsubq_f32(vmulq_n_f32(vv, mh as f32), half);
        let flu = vrndmq_f32(su);
        let flv = vrndmq_f32(sv);
        let fx = vsubq_f32(su, flu);
        let fy = vsubq_f32(sv, flv);
        let ifx = vsubq_f32(one, fx);
        let ify = vsubq_f32(one, fy);
        let x0_raw = vcvtq_s32_f32(flu);
        let y0_raw = vcvtq_s32_f32(flv);
        let x0_v = wrap_vec4::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
        let x1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(x0_raw, one_i), mw, au, zero_i, max_w_i);
        let y0_v = wrap_vec4::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
        let y1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(y0_raw, one_i), mh, av, zero_i, max_h_i);

        let mut x0 = [0i32; 4];
        let mut x1 = [0i32; 4];
        let mut y0 = [0i32; 4];
        let mut y1 = [0i32; 4];
        vst1q_s32(x0.as_mut_ptr(), x0_v);
        vst1q_s32(x1.as_mut_ptr(), x1_v);
        vst1q_s32(y0.as_mut_ptr(), y0_v);
        vst1q_s32(y1.as_mut_ptr(), y1_v);
        let mut a00 = [0u32; 4];
        let mut a10 = [0u32; 4];
        let mut a01 = [0u32; 4];
        let mut a11 = [0u32; 4];
        for l in 0..4 {
            let r0 = base_ptr.add((y0[l] as usize) * stride);
            let r1 = base_ptr.add((y1[l] as usize) * stride);
            let ix0 = x0[l] as usize;
            let ix1 = x1[l] as usize;
            a00[l] = *r0.add(ix0) as u32;
            a10[l] = *r0.add(ix1) as u32;
            a01[l] = *r1.add(ix0) as u32;
            a11[l] = *r1.add(ix1) as u32;
        }
        let p00 = vcvtq_f32_u32(vld1q_u32(a00.as_ptr()));
        let p10 = vcvtq_f32_u32(vld1q_u32(a10.as_ptr()));
        let p01 = vcvtq_f32_u32(vld1q_u32(a01.as_ptr()));
        let p11 = vcvtq_f32_u32(vld1q_u32(a11.as_ptr()));
        let top = vfmaq_f32(vmulq_f32(p00, ifx), p10, fx);
        let bot = vfmaq_f32(vmulq_f32(p01, ifx), p11, fx);
        vmulq_n_f32(vfmaq_f32(vmulq_f32(top, ify), bot, fy), INV255)
    }

    #[inline(always)]
    unsafe fn run_single_level_wave_r8_unorm<
        const IS_ALPHA: bool,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        u_ptr: *const f32,
        v_ptr: *const f32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            if (rem_mask & 1) != 0 {
                let uv = vld1q_f32(u_ptr.add(base));
                let vv = vld1q_f32(v_ptr.add(base));
                let ch = sample_level_4_r8_unorm::<LINEAR, ADDR, POW2>(
                    base_ptr, mw, mh, stride, au, av, uv, vv,
                );
                if IS_ALPHA {
                    vst1q_f32(out_r.add(base), zero);
                    vst1q_f32(out_g.add(base), zero);
                    vst1q_f32(out_b.add(base), zero);
                    vst1q_f32(out_a.add(base), ch);
                } else {
                    vst1q_f32(out_r.add(base), ch);
                    vst1q_f32(out_g.add(base), zero);
                    vst1q_f32(out_b.add(base), zero);
                    vst1q_f32(out_a.add(base), one);
                }
            }
            rem_mask >>= 1;
            base += 4;
        }
    }

    pub unsafe extern "C" fn sample_wave_2d_single_mip_r8_unorm<
        const IS_ALPHA: bool,
        const LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let (base_ptr, mw, mh, stride) = wave_level_info(img, 0, 0);
        let au = samp.address_u;
        let av = samp.address_v;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();
        if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
            run_single_level_wave_r8_unorm::<IS_ALPHA, LINEAR, ADDR_REPEAT, true>(
                base_ptr, mw, mh, stride, au, av, out_r, out_g, out_r, out_g, out_b, out_a,
                n_lanes, qmask,
            );
        } else {
            run_single_level_wave_r8_unorm::<IS_ALPHA, LINEAR, ADDR, false>(
                base_ptr, mw, mh, stride, au, av, out_r, out_g, out_r, out_g, out_b, out_a,
                n_lanes, qmask,
            );
        }
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    pub unsafe extern "C" fn sample_wave_2d_mip_r8_unorm<
        const IS_ALPHA: bool,
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let au = samp.address_u;
        let av = samp.address_v;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();

        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            out_r,
            out_g,
            out_a,
            n_lanes,
            qmask,
            MIP_LINEAR,
            MAG_LINEAR,
            MIN_LINEAR,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };

        if plan.uniform && (!MIP_LINEAR || !plan.any_blend) {
            let (bp, mw, mh, st) = wave_level_info(img, plan.u_m0, 0);
            let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
            match (plan.u_lin, pow2) {
                (true, true) => {
                    run_single_level_wave_r8_unorm::<IS_ALPHA, true, ADDR_REPEAT, true>(
                        bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                        qmask,
                    )
                }
                (true, false) => run_single_level_wave_r8_unorm::<IS_ALPHA, true, ADDR, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                    qmask,
                ),
                (false, true) => {
                    run_single_level_wave_r8_unorm::<IS_ALPHA, false, ADDR_REPEAT, true>(
                        bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                        qmask,
                    )
                }
                (false, false) => run_single_level_wave_r8_unorm::<IS_ALPHA, false, ADDR, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes,
                    qmask,
                ),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        if plan.uniform {
            let (bp0, mw0, mh0, st0) = wave_level_info(img, plan.u_m0, 0);
            let (bp1, mw1, mh1, st1) = wave_level_info(img, plan.u_m1, 0);
            let pow2 = ADDR == ADDR_REPEAT
                && (mw0 & (mw0 - 1)) == 0
                && (mh0 & (mh0 - 1)) == 0
                && (mw1 & (mw1 - 1)) == 0
                && (mh1 & (mh1 - 1)) == 0;
            let zero = vdupq_n_f32(0.0);
            let one = vdupq_n_f32(1.0);
            let frac_arr = &plan.frac;
            macro_rules! tri_r8 {
                ($lin:expr, $addr:expr, $p2:expr) => {{
                    let mut base = 0usize;
                    let mut q = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        if (rem_mask & 1) != 0 {
                            let uv = vld1q_f32(out_r.add(base));
                            let vv = vld1q_f32(out_g.add(base));
                            let c0 = sample_level_4_r8_unorm::<$lin, $addr, $p2>(
                                bp0, mw0, mh0, st0, au, av, uv, vv,
                            );
                            let c1 = sample_level_4_r8_unorm::<$lin, $addr, $p2>(
                                bp1, mw1, mh1, st1, au, av, uv, vv,
                            );
                            let tv = vdupq_n_f32(frac_arr[q]);
                            let ch = vfmaq_f32(c0, tv, vsubq_f32(c1, c0));
                            if IS_ALPHA {
                                vst1q_f32(out_r.add(base), zero);
                                vst1q_f32(out_g.add(base), zero);
                                vst1q_f32(out_b.add(base), zero);
                                vst1q_f32(out_a.add(base), ch);
                            } else {
                                vst1q_f32(out_r.add(base), ch);
                                vst1q_f32(out_g.add(base), zero);
                                vst1q_f32(out_b.add(base), zero);
                                vst1q_f32(out_a.add(base), one);
                            }
                        }
                        rem_mask >>= 1;
                        base += 4;
                        q += 1;
                    }
                }};
            }
            match (plan.u_lin, pow2) {
                (true, true) => tri_r8!(true, ADDR_REPEAT, true),
                (true, false) => tri_r8!(true, ADDR, false),
                (false, true) => tri_r8!(false, ADDR_REPEAT, true),
                (false, false) => tri_r8!(false, ADDR, false),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        sample_wave_fallback_nonuniform(req);
    }

    #[cfg(test)]
    pub(crate) unsafe fn test_srgb_ch4_all_256(out: &mut [f32; 256]) {
        for base in (0..256).step_by(4) {
            let arr = [base as u32, (base + 1) as u32, (base + 2) as u32, (base + 3) as u32];
            let lin = srgb_ch4::<0>(vld1q_u32(arr.as_ptr()));
            vst1q_f32(out.as_mut_ptr().add(base), lin);
        }
    }

    #[inline(always)]
    unsafe fn run_single_level_wave<
        const BGRA: bool,
        const SRGB: bool,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        border_u32: u32,
        u_ptr: *const f32,
        v_ptr: *const f32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            if (rem_mask & 1) != 0 {
                let uv = vld1q_f32(u_ptr.add(base));
                let vv = vld1q_f32(v_ptr.add(base));
                if SRGB {
                    let (r, g, b, a) = sample_level_4_srgb::<BGRA, LINEAR, ADDR, POW2>(
                        base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
                    );
                    vst1q_f32(out_r.add(base), r);
                    vst1q_f32(out_g.add(base), g);
                    vst1q_f32(out_b.add(base), b);
                    vst1q_f32(out_a.add(base), a);
                } else if !LINEAR {
                    let pv = sample_level_4_nearest_packed::<ADDR, POW2>(
                        base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
                    );
                    store_u8_4_to_soa::<BGRA>(
                        pv,
                        out_r.add(base),
                        out_g.add(base),
                        out_b.add(base),
                        out_a.add(base),
                    );
                } else {
                    let (rg, ba) = sample_level_4_fx16::<BGRA, true, ADDR, POW2>(
                        base_ptr, mw, mh, stride, au, av, border_u32, uv, vv,
                    );
                    store_fx16_4_to_soa(
                        rg,
                        ba,
                        out_r.add(base),
                        out_g.add(base),
                        out_b.add(base),
                        out_a.add(base),
                    );
                }
            }
            rem_mask >>= 1;
            base += 4;
        }
    }

    pub unsafe extern "C" fn sample_wave_2d_single_mip<
        const BGRA: bool,
        const SRGB: bool,
        const LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let (base_ptr, mw, mh, stride) = wave_level_info(img, 0, 0);
        let au = samp.address_u;
        let av = samp.address_v;
        let border_u32 = if ADDR == ADDR_CLAMP_BORDER {
            wave_border_u32_standard(samp.border_color)
        } else {
            0
        };
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();
        if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
            run_single_level_wave::<BGRA, SRGB, LINEAR, ADDR_REPEAT, true>(
                base_ptr, mw, mh, stride, au, av, 0, out_r, out_g, out_r, out_g, out_b, out_a,
                n_lanes, qmask,
            );
        } else {
            run_single_level_wave::<BGRA, SRGB, LINEAR, ADDR, false>(
                base_ptr, mw, mh, stride, au, av, border_u32, out_r, out_g, out_r, out_g, out_b,
                out_a, n_lanes, qmask,
            );
        }
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    #[inline(always)]
    unsafe fn run_mipmapped_wave<
        const BGRA: bool,
        const SRGB: bool,
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
        const ADDR: u8,
    >(
        img: &DescriptorImageBinding,
        samp: &DescriptorSamplerBinding,
        layer: u32,
        u_ptr: *const f32,
        v_ptr: *const f32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
        plan: &WaveLodPlan,
    ) {
        let au = samp.address_u;
        let av = samp.address_v;
        let border_u32 = if ADDR == ADDR_CLAMP_BORDER {
            wave_border_u32_standard(samp.border_color)
        } else {
            0
        };
        let n_quads = n_lanes >> 2;
        let m0_arr = &plan.m0;
        let m1_arr = &plan.m1;
        let frac_arr = &plan.frac;
        let lin_arr = &plan.lin;
        let uniform = plan.uniform;
        let u_m0 = plan.u_m0;
        let u_m1 = plan.u_m1;
        let u_lin = plan.u_lin;
        let any_blend = plan.any_blend;

        if uniform && (!MIP_LINEAR || !any_blend) {
            let (bp, mw, mh, st) = wave_level_info(img, u_m0, layer);
            let pow2 = ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
            match (u_lin, pow2) {
                (true, true) => run_single_level_wave::<BGRA, SRGB, true, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, 0, u_ptr, v_ptr, out_r, out_g, out_b, out_a, n_lanes,
                    qmask,
                ),
                (true, false) => run_single_level_wave::<BGRA, SRGB, true, ADDR, false>(
                    bp, mw, mh, st, au, av, border_u32, u_ptr, v_ptr, out_r, out_g, out_b, out_a,
                    n_lanes, qmask,
                ),
                (false, true) => run_single_level_wave::<BGRA, SRGB, false, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, 0, u_ptr, v_ptr, out_r, out_g, out_b, out_a, n_lanes,
                    qmask,
                ),
                (false, false) => run_single_level_wave::<BGRA, SRGB, false, ADDR, false>(
                    bp, mw, mh, st, au, av, border_u32, u_ptr, v_ptr, out_r, out_g, out_b, out_a,
                    n_lanes, qmask,
                ),
            }
            return;
        }

        if uniform {
            let (bp0, mw0, mh0, st0) = wave_level_info(img, u_m0, layer);
            let (bp1, mw1, mh1, st1) = wave_level_info(img, u_m1, layer);
            let pow2 = ADDR == ADDR_REPEAT
                && (mw0 & (mw0 - 1)) == 0
                && (mh0 & (mh0 - 1)) == 0
                && (mw1 & (mw1 - 1)) == 0
                && (mh1 & (mh1 - 1)) == 0;
            macro_rules! trilinear_loop {
                ($lin:expr, $addr:expr, $p2:expr) => {{
                    let mut base = 0usize;
                    let mut q = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        if (rem_mask & 1) != 0 {
                            let uv = vld1q_f32(u_ptr.add(base));
                            let vv = vld1q_f32(v_ptr.add(base));
                            let f0 = frac_arr[q];
                            if SRGB {
                                let (r0, g0, b0, a0) = sample_level_4_srgb::<BGRA, $lin, $addr, $p2>(
                                    bp0, mw0, mh0, st0, au, av, border_u32, uv, vv,
                                );
                                let (r1, g1, b1, a1) = sample_level_4_srgb::<BGRA, $lin, $addr, $p2>(
                                    bp1, mw1, mh1, st1, au, av, border_u32, uv, vv,
                                );
                                let tv = vdupq_n_f32(f0);
                                vst1q_f32(out_r.add(base), vfmaq_f32(r0, tv, vsubq_f32(r1, r0)));
                                vst1q_f32(out_g.add(base), vfmaq_f32(g0, tv, vsubq_f32(g1, g0)));
                                vst1q_f32(out_b.add(base), vfmaq_f32(b0, tv, vsubq_f32(b1, b0)));
                                vst1q_f32(out_a.add(base), vfmaq_f32(a0, tv, vsubq_f32(a1, a0)));
                            } else {
                                let (rg0, ba0) = sample_level_4_fx16::<BGRA, $lin, $addr, $p2>(
                                    bp0, mw0, mh0, st0, au, av, border_u32, uv, vv,
                                );
                                let (rg1, ba1) = sample_level_4_fx16::<BGRA, $lin, $addr, $p2>(
                                    bp1, mw1, mh1, st1, au, av, border_u32, uv, vv,
                                );
                                let w0 = (f0 * 65535.0 + 0.5) as u32 as u16;
                                let tw = vdupq_n_u16(w0);
                                let rg = lerp_u16_fx16(rg0, rg1, tw);
                                let ba = lerp_u16_fx16(ba0, ba1, tw);
                                store_fx16_4_to_soa(
                                    rg,
                                    ba,
                                    out_r.add(base),
                                    out_g.add(base),
                                    out_b.add(base),
                                    out_a.add(base),
                                );
                            }
                        }
                        rem_mask >>= 1;
                        base += 4;
                        q += 1;
                    }
                }};
            }
            match (u_lin, pow2) {
                (true, true) => trilinear_loop!(true, ADDR_REPEAT, true),
                (true, false) => trilinear_loop!(true, ADDR, false),
                (false, true) => trilinear_loop!(false, ADDR_REPEAT, true),
                (false, false) => trilinear_loop!(false, ADDR, false),
            }
            return;
        }

        // Divergent mip levels within the 8×8 tile: per-quad inlined NEON helper.
        for q in 0..n_quads {
            if (qmask & (1u16 << q)) == 0 {
                continue;
            }
            let b = q * 4;
            if ADDR == ADDR_CLAMP_BORDER {
                let uv = vld1q_f32(u_ptr.add(b));
                let vv = vld1q_f32(v_ptr.add(b));
                let sample_quad_border = |mip: u32, lin: bool, rb: *mut f32, gb: *mut f32, bb: *mut f32, ab: *mut f32| {
                    let (bp, mw, mh, st) = wave_level_info(img, mip, layer);
                    if SRGB {
                        let (r, g, bl, a) = if lin {
                            sample_level_4_srgb::<BGRA, true, ADDR_CLAMP_BORDER, false>(bp, mw, mh, st, au, av, border_u32, uv, vv)
                        } else {
                            sample_level_4_srgb::<BGRA, false, ADDR_CLAMP_BORDER, false>(bp, mw, mh, st, au, av, border_u32, uv, vv)
                        };
                        vst1q_f32(rb, r);
                        vst1q_f32(gb, g);
                        vst1q_f32(bb, bl);
                        vst1q_f32(ab, a);
                    } else if lin {
                        let (rg, ba) = sample_level_4_fx16::<BGRA, true, ADDR_CLAMP_BORDER, false>(bp, mw, mh, st, au, av, border_u32, uv, vv);
                        store_fx16_4_to_soa(rg, ba, rb, gb, bb, ab);
                    } else {
                        let pv = sample_level_4_nearest_packed::<ADDR_CLAMP_BORDER, false>(bp, mw, mh, st, au, av, border_u32, uv, vv);
                        store_u8_4_to_soa::<BGRA>(pv, rb, gb, bb, ab);
                    }
                };
                let mut c0 = [[0.0f32; 4]; 4];
                sample_quad_border(m0_arr[q], lin_arr[q], c0[0].as_mut_ptr(), c0[1].as_mut_ptr(), c0[2].as_mut_ptr(), c0[3].as_mut_ptr());
                let res = if MIP_LINEAR && m0_arr[q] != m1_arr[q] {
                    let mut c1 = [[0.0f32; 4]; 4];
                    sample_quad_border(m1_arr[q], lin_arr[q], c1[0].as_mut_ptr(), c1[1].as_mut_ptr(), c1[2].as_mut_ptr(), c1[3].as_mut_ptr());
                    lerp_soa_quad(&c0, &c1, frac_arr[q])
                } else {
                    c0
                };
                vst1q_f32(out_r.add(b), vld1q_f32(res[0].as_ptr()));
                vst1q_f32(out_g.add(b), vld1q_f32(res[1].as_ptr()));
                vst1q_f32(out_b.add(b), vld1q_f32(res[2].as_ptr()));
                vst1q_f32(out_a.add(b), vld1q_f32(res[3].as_ptr()));
                continue;
            }
            let u4 = [*u_ptr.add(b), *u_ptr.add(b + 1), *u_ptr.add(b + 2), *u_ptr.add(b + 3)];
            let v4 = [*v_ptr.add(b), *v_ptr.add(b + 1), *v_ptr.add(b + 2), *v_ptr.add(b + 3)];
            let (bp0, mw0, mh0, st0) = wave_level_info(img, m0_arr[q], layer);
            let c0 = if lin_arr[q] {
                sample_quad_rgba8_soa_neon::<BGRA, SRGB, true>(bp0, mw0, mh0, st0, au, av, &u4, &v4)
            } else {
                sample_quad_rgba8_soa_neon::<BGRA, SRGB, false>(
                    bp0, mw0, mh0, st0, au, av, &u4, &v4,
                )
            };
            let res = if MIP_LINEAR && m0_arr[q] != m1_arr[q] {
                let (bp1, mw1, mh1, st1) = wave_level_info(img, m1_arr[q], layer);
                let c1 = if lin_arr[q] {
                    sample_quad_rgba8_soa_neon::<BGRA, SRGB, true>(
                        bp1, mw1, mh1, st1, au, av, &u4, &v4,
                    )
                } else {
                    sample_quad_rgba8_soa_neon::<BGRA, SRGB, false>(
                        bp1, mw1, mh1, st1, au, av, &u4, &v4,
                    )
                };
                lerp_soa_quad(&c0, &c1, frac_arr[q])
            } else {
                c0
            };
            vst1q_f32(out_r.add(b), vld1q_f32(res[0].as_ptr()));
            vst1q_f32(out_g.add(b), vld1q_f32(res[1].as_ptr()));
            vst1q_f32(out_b.add(b), vld1q_f32(res[2].as_ptr()));
            vst1q_f32(out_a.add(b), vld1q_f32(res[3].as_ptr()));
        }
    }

    pub unsafe extern "C" fn sample_wave_2d_mip<
        const BGRA: bool,
        const SRGB: bool,
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();
        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            out_r,
            out_g,
            out_a,
            n_lanes,
            qmask,
            MIP_LINEAR,
            MAG_LINEAR,
            MIN_LINEAR,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };
        run_mipmapped_wave::<BGRA, SRGB, MIP_LINEAR, MAG_LINEAR, MIN_LINEAR, ADDR>(
            img, samp, 0, out_r, out_g, out_r, out_g, out_b, out_a, n_lanes, qmask, &plan,
        );
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    #[inline(always)]
    unsafe fn project_cube_wave_uniform_face(
        x_ptr: *const f32,
        y_ptr: *const f32,
        z_ptr: *const f32,
        n_lanes: usize,
        qmask: u16,
        max_layer: u32,
        cu: *mut f32,
        cv: *mut f32,
    ) -> Option<u32> {
        let zero = vdupq_n_f32(0.0);
        let half = vdupq_n_f32(0.5);
        let eps = vdupq_n_f32(1e-20);
        let c0 = vdupq_n_u32(0);
        let c1 = vdupq_n_u32(1);
        let c2 = vdupq_n_u32(2);
        let c3 = vdupq_n_u32(3);
        let c4 = vdupq_n_u32(4);
        let c5 = vdupq_n_u32(5);
        let max_layer_v = vdupq_n_u32(max_layer);

        let n_quads = n_lanes >> 2;
        let valid_qmask = if n_quads >= 16 {
            qmask
        } else {
            qmask & ((1u16 << n_quads) - 1)
        };
        let mut common_face = u32::MAX;
        let mut common_v = c0;
        let mut base = 0usize;
        let mut rem = valid_qmask;
        while base < n_lanes {
            if (rem & 1) != 0 {
                let rx = vld1q_f32(x_ptr.add(base));
                let ry = vld1q_f32(y_ptr.add(base));
                let rz = vld1q_f32(z_ptr.add(base));
                let ax = vabsq_f32(rx);
                let ay = vabsq_f32(ry);
                let az = vabsq_f32(rz);
                let nrx = vnegq_f32(rx);
                let nry = vnegq_f32(ry);
                let nrz = vnegq_f32(rz);

                let is_x = vandq_u32(vcgeq_f32(ax, ay), vcgeq_f32(ax, az));
                let is_y = vbicq_u32(vandq_u32(vcgeq_f32(ay, ax), vcgeq_f32(ay, az)), is_x);
                let x_pos = vcgeq_f32(rx, zero);
                let y_pos = vcgeq_f32(ry, zero);
                let z_pos = vcgeq_f32(rz, zero);

                let sc_x = vbslq_f32(x_pos, nrz, rz);
                let tc_y = vbslq_f32(y_pos, rz, nrz);
                let sc_z = vbslq_f32(z_pos, rx, nrx);

                let sc = vbslq_f32(is_x, sc_x, vbslq_f32(is_y, rx, sc_z));
                let tc = vbslq_f32(is_y, tc_y, nry);
                let ma = vbslq_f32(is_x, ax, vbslq_f32(is_y, ay, az));

                let fx = vbslq_u32(x_pos, c0, c1);
                let fy = vbslq_u32(y_pos, c2, c3);
                let fz = vbslq_u32(z_pos, c4, c5);
                let face = vbslq_u32(is_x, fx, vbslq_u32(is_y, fy, fz));
                let layer_v = vminq_u32(face, max_layer_v);
                if common_face == u32::MAX {
                    common_face = vgetq_lane_u32::<0>(layer_v);
                    common_v = vdupq_n_u32(common_face);
                }
                if vminvq_u32(vceqq_u32(layer_v, common_v)) != u32::MAX {
                    return None;
                }
                let valid_ma = vcgtq_f32(ma, eps);
                let inv_ma = vbslq_f32(valid_ma, vdivq_f32(half, ma), zero);
                vst1q_f32(cu.add(base), vfmaq_f32(half, sc, inv_ma));
                vst1q_f32(cv.add(base), vfmaq_f32(half, tc, inv_ma));
            }
            rem >>= 1;
            base += 4;
        }
        Some(common_face)
    }

    pub unsafe extern "C" fn sample_wave_cube<
        const BGRA: bool,
        const SRGB: bool,
        const MIP_LINEAR: bool,
        const MAG_LINEAR: bool,
        const MIN_LINEAR: bool,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let max_layer = img.layer_count.max(1) - 1;
        let mut cu = [0.0f32; 64];
        let mut cv = [0.0f32; 64];
        let Some(common_face) = project_cube_wave_uniform_face(
            r.data[0].as_ptr(),
            r.data[1].as_ptr(),
            r.data[2].as_ptr(),
            n_lanes,
            qmask,
            max_layer,
            cu.as_mut_ptr(),
            cv.as_mut_ptr(),
        ) else {
            sample_wave_fallback_nonuniform(req);
            return;
        };
        if common_face == u32::MAX {
            return;
        }
        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            cu.as_ptr(),
            cv.as_ptr(),
            r.data[3].as_ptr(),
            n_lanes,
            qmask,
            MIP_LINEAR,
            MAG_LINEAR,
            MIN_LINEAR,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };
        if !plan.uniform {
            sample_wave_fallback_nonuniform(req);
            return;
        }
        if plan.u_lin {
            let max_mip_used = if MIP_LINEAR && plan.any_blend {
                plan.u_m0.max(plan.u_m1)
            } else {
                plan.u_m0
            };
            let (_, mw, mh, _) = wave_level_info(img, max_mip_used, common_face);
            if !cube_wave_all_interior(cu.as_ptr(), cv.as_ptr(), n_lanes, qmask, mw.min(mh)) {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        }
        run_mipmapped_wave::<BGRA, SRGB, MIP_LINEAR, MAG_LINEAR, MIN_LINEAR, ADDR_CLAMP>(
            img,
            samp,
            common_face,
            cu.as_ptr(),
            cv.as_ptr(),
            r.data[0].as_mut_ptr(),
            r.data[1].as_mut_ptr(),
            r.data[2].as_mut_ptr(),
            r.data[3].as_mut_ptr(),
            n_lanes,
            qmask,
            &plan,
        );
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    // =========================================================================
    // Reusable format-trait NEON 4-wide 2D wave sampler engine
    // =========================================================================

    /// Mandatory ARMv8.0-A AdvSIMD IEEE-754 half-precision (`f16x4`) -> `f32x4` conversion.
    #[inline(always)]
    unsafe fn f16x4_to_f32x4(h: uint16x4_t) -> float32x4_t {
        let out: float32x4_t;
        core::arch::asm!(
            "fcvtl {out:v}.4s, {h:v}.4h",
            h = in(vreg) h,
            out = lateout(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
        out
    }

    trait WaveTexelFormatNeon {
        const BPP: usize;
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t);
    }

    struct FmtR8G8Unorm;
    impl WaveTexelFormatNeon for FmtR8G8Unorm {
        const BPP: usize = 2;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut raw = [0u32; 4];
            for l in 0..4 {
                raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u16) as u32;
            }
            let pv = vld1q_u32(raw.as_ptr());
            let ff = vdupq_n_u32(0xFF);
            const INV255: f32 = 1.0 / 255.0;
            let r = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(pv, ff)), INV255);
            let g = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<8>(pv)), INV255);
            (r, g, vdupq_n_f32(0.0), vdupq_n_f32(1.0))
        }
    }

    struct FmtR5G6B5Unorm;
    impl WaveTexelFormatNeon for FmtR5G6B5Unorm {
        const BPP: usize = 2;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut raw = [0u32; 4];
            for l in 0..4 {
                raw[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u16) as u32;
            }
            let pv = vld1q_u32(raw.as_ptr());
            let m5 = vdupq_n_u32(0x1F);
            let m6 = vdupq_n_u32(0x3F);
            let r = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<11>(pv), m5)), 1.0 / 31.0);
            let g = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<5>(pv), m6)), 1.0 / 63.0);
            let b = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(pv, m5)), 1.0 / 31.0);
            (r, g, b, vdupq_n_f32(1.0))
        }
    }

    struct FmtB10G11R11Ufloat;
    impl WaveTexelFormatNeon for FmtB10G11R11Ufloat {
        const BPP: usize = 4;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut r = [0.0f32; 4];
            let mut g = [0.0f32; 4];
            let mut b = [0.0f32; 4];
            for l in 0..4 {
                let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
                r[l] = decode_ufloat_11(v & 0x7FF);
                g[l] = decode_ufloat_11((v >> 11) & 0x7FF);
                b[l] = decode_ufloat_10((v >> 22) & 0x3FF);
            }
            (
                vld1q_f32(r.as_ptr()),
                vld1q_f32(g.as_ptr()),
                vld1q_f32(b.as_ptr()),
                vdupq_n_f32(1.0),
            )
        }
    }

    struct FmtR32Sfloat;
    impl WaveTexelFormatNeon for FmtR32Sfloat {
        const BPP: usize = 4;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut r = [0.0f32; 4];
            for l in 0..4 {
                r[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const f32);
            }
            (vld1q_f32(r.as_ptr()), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(1.0))
        }
    }

    struct FmtR32G32Sfloat;
    impl WaveTexelFormatNeon for FmtR32G32Sfloat {
        const BPP: usize = 8;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut r = [0.0f32; 4];
            let mut g = [0.0f32; 4];
            for l in 0..4 {
                let p = base_ptr.add(offs[l]) as *const f32;
                r[l] = core::ptr::read_unaligned(p);
                g[l] = core::ptr::read_unaligned(p.add(1));
            }
            (vld1q_f32(r.as_ptr()), vld1q_f32(g.as_ptr()), vdupq_n_f32(0.0), vdupq_n_f32(1.0))
        }
    }

    struct FmtR32G32B32A32Sfloat;
    impl WaveTexelFormatNeon for FmtR32G32B32A32Sfloat {
        const BPP: usize = 16;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut r = [0.0f32; 4];
            let mut g = [0.0f32; 4];
            let mut b = [0.0f32; 4];
            let mut a = [0.0f32; 4];
            for l in 0..4 {
                let p = base_ptr.add(offs[l]) as *const f32;
                r[l] = core::ptr::read_unaligned(p);
                g[l] = core::ptr::read_unaligned(p.add(1));
                b[l] = core::ptr::read_unaligned(p.add(2));
                a[l] = core::ptr::read_unaligned(p.add(3));
            }
            (
                vld1q_f32(r.as_ptr()),
                vld1q_f32(g.as_ptr()),
                vld1q_f32(b.as_ptr()),
                vld1q_f32(a.as_ptr()),
            )
        }
    }

    struct FmtR16Sfloat;
    impl WaveTexelFormatNeon for FmtR16Sfloat {
        const BPP: usize = 2;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut r = [0u16; 4];
            for l in 0..4 {
                r[l] = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u16);
            }
            (
                f16x4_to_f32x4(vld1_u16(r.as_ptr())),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(1.0),
            )
        }
    }

    struct FmtR16G16Sfloat;
    impl WaveTexelFormatNeon for FmtR16G16Sfloat {
        const BPP: usize = 4;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut r = [0u16; 4];
            let mut g = [0u16; 4];
            for l in 0..4 {
                let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u32);
                r[l] = v as u16;
                g[l] = (v >> 16) as u16;
            }
            (
                f16x4_to_f32x4(vld1_u16(r.as_ptr())),
                f16x4_to_f32x4(vld1_u16(g.as_ptr())),
                vdupq_n_f32(0.0),
                vdupq_n_f32(1.0),
            )
        }
    }

    struct FmtR16G16B16A16Sfloat;
    impl WaveTexelFormatNeon for FmtR16G16B16A16Sfloat {
        const BPP: usize = 8;
        #[inline(always)]
        unsafe fn unpack4(
            base_ptr: *const u8,
            offs: [usize; 4],
        ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
            let mut r = [0u16; 4];
            let mut g = [0u16; 4];
            let mut b = [0u16; 4];
            let mut a = [0u16; 4];
            for l in 0..4 {
                let v = core::ptr::read_unaligned(base_ptr.add(offs[l]) as *const u64);
                r[l] = v as u16;
                g[l] = (v >> 16) as u16;
                b[l] = (v >> 32) as u16;
                a[l] = (v >> 48) as u16;
            }
            (
                f16x4_to_f32x4(vld1_u16(r.as_ptr())),
                f16x4_to_f32x4(vld1_u16(g.as_ptr())),
                f16x4_to_f32x4(vld1_u16(b.as_ptr())),
                f16x4_to_f32x4(vld1_u16(a.as_ptr())),
            )
        }
    }

    #[inline(always)]
    unsafe fn sample_level_4_fmt<
        F: WaveTexelFormatNeon,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        uv: float32x4_t,
        vv: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        let zero_i = vdupq_n_s32(0);
        let max_w_i = vdupq_n_s32(mw - 1);
        let max_h_i = vdupq_n_s32(mh - 1);
        if !LINEAR {
            let fu = vmulq_n_f32(uv, mw as f32);
            let fv = vmulq_n_f32(vv, mh as f32);
            let ix_v = wrap_vec4::<ADDR, POW2>(
                vcvtq_s32_f32(vrndmq_f32(fu)),
                mw,
                au,
                zero_i,
                max_w_i,
            );
            let iy_v = wrap_vec4::<ADDR, POW2>(
                vcvtq_s32_f32(vrndmq_f32(fv)),
                mh,
                av,
                zero_i,
                max_h_i,
            );
            let mut ix = [0i32; 4];
            let mut iy = [0i32; 4];
            vst1q_s32(ix.as_mut_ptr(), ix_v);
            vst1q_s32(iy.as_mut_ptr(), iy_v);
            let mut offs = [0usize; 4];
            for l in 0..4 {
                offs[l] = (iy[l] as usize) * stride + (ix[l] as usize) * F::BPP;
            }
            return F::unpack4(base_ptr, offs);
        }
        let one_i = vdupq_n_s32(1);
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let su = vsubq_f32(vmulq_n_f32(uv, mw as f32), half);
        let sv = vsubq_f32(vmulq_n_f32(vv, mh as f32), half);
        let flu = vrndmq_f32(su);
        let flv = vrndmq_f32(sv);
        let fx = vsubq_f32(su, flu);
        let fy = vsubq_f32(sv, flv);
        let ifx = vsubq_f32(one, fx);
        let ify = vsubq_f32(one, fy);
        let x0_raw = vcvtq_s32_f32(flu);
        let y0_raw = vcvtq_s32_f32(flv);
        let x0_v = wrap_vec4::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
        let x1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(x0_raw, one_i), mw, au, zero_i, max_w_i);
        let y0_v = wrap_vec4::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
        let y1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(y0_raw, one_i), mh, av, zero_i, max_h_i);
        let mut x0 = [0i32; 4];
        let mut x1 = [0i32; 4];
        let mut y0 = [0i32; 4];
        let mut y1 = [0i32; 4];
        vst1q_s32(x0.as_mut_ptr(), x0_v);
        vst1q_s32(x1.as_mut_ptr(), x1_v);
        vst1q_s32(y0.as_mut_ptr(), y0_v);
        vst1q_s32(y1.as_mut_ptr(), y1_v);
        let mut o00 = [0usize; 4];
        let mut o10 = [0usize; 4];
        let mut o01 = [0usize; 4];
        let mut o11 = [0usize; 4];
        for l in 0..4 {
            let r0 = (y0[l] as usize) * stride;
            let r1 = (y1[l] as usize) * stride;
            let c0 = (x0[l] as usize) * F::BPP;
            let c1 = (x1[l] as usize) * F::BPP;
            o00[l] = r0 + c0;
            o10[l] = r0 + c1;
            o01[l] = r1 + c0;
            o11[l] = r1 + c1;
        }
        let (r00, g00, b00, a00) = F::unpack4(base_ptr, o00);
        let (r10, g10, b10, a10) = F::unpack4(base_ptr, o10);
        let (r01, g01, b01, a01) = F::unpack4(base_ptr, o01);
        let (r11, g11, b11, a11) = F::unpack4(base_ptr, o11);
        let bilerp = |v00, v10, v01, v11| {
            let top = vfmaq_f32(vmulq_f32(v00, ifx), v10, fx);
            let bot = vfmaq_f32(vmulq_f32(v01, ifx), v11, fx);
            vfmaq_f32(vmulq_f32(top, ify), bot, fy)
        };
        (
            bilerp(r00, r10, r01, r11),
            bilerp(g00, g10, g01, g11),
            bilerp(b00, b10, b01, b11),
            bilerp(a00, a10, a01, a11),
        )
    }

    #[inline(always)]
    unsafe fn run_single_level_wave_fmt<
        F: WaveTexelFormatNeon,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
        n_lanes: usize,
        qmask: u16,
    ) {
        let mut base = 0usize;
        let mut rem_mask = qmask;
        while base < n_lanes {
            if (rem_mask & 1) != 0 {
                let uv = vld1q_f32(out_r.add(base));
                let vv = vld1q_f32(out_g.add(base));
                let (r, g, b, a) = sample_level_4_fmt::<F, LINEAR, ADDR, POW2>(
                    base_ptr, mw, mh, stride, au, av, uv, vv,
                );
                vst1q_f32(out_r.add(base), r);
                vst1q_f32(out_g.add(base), g);
                vst1q_f32(out_b.add(base), b);
                vst1q_f32(out_a.add(base), a);
            }
            rem_mask >>= 1;
            base += 4;
        }
    }

    unsafe extern "C" fn sample_wave_2d_fmt<F: WaveTexelFormatNeon>(req: *mut TexWaveRequest) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        if img.ptr.is_null() {
            fill_wave_default(req);
            return;
        }
        let samp = &*r.samp;
        let au = samp.address_u;
        let av = samp.address_v;
        let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
        let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
        let min_lin = samp.min_filter == VK_FILTER_LINEAR;
        let n_lanes = (r.lane_count as usize).min(64);
        let qmask = r.active_quad_mask;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();

        let plan = match resolve_wave_lod_for_req(
            img,
            samp,
            r.flags,
            r.lod_offset,
            out_r,
            out_g,
            out_a,
            n_lanes,
            qmask,
            mip_lin,
            mag_lin,
            min_lin,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return,
            Err(()) => {
                sample_wave_fallback_nonuniform(req);
                return;
            }
        };

        let is_clamp = au == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
            && av == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        let is_repeat =
            au == VK_SAMPLER_ADDRESS_MODE_REPEAT && av == VK_SAMPLER_ADDRESS_MODE_REPEAT;

        if plan.uniform && (!mip_lin || !plan.any_blend) {
            let (bp, mw, mh, st) = wave_level_info(img, plan.u_m0, 0);
            let pow2 = is_repeat && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0;
            match (plan.u_lin, is_clamp, pow2) {
                (false, true, _) => run_single_level_wave_fmt::<F, false, ADDR_CLAMP, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, false, true) => run_single_level_wave_fmt::<F, false, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (false, false, false) => {
                    run_single_level_wave_fmt::<F, false, ADDR_GENERAL, false>(
                        bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                    )
                }
                (true, true, _) => run_single_level_wave_fmt::<F, true, ADDR_CLAMP, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (true, false, true) => run_single_level_wave_fmt::<F, true, ADDR_REPEAT, true>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
                (true, false, false) => run_single_level_wave_fmt::<F, true, ADDR_GENERAL, false>(
                    bp, mw, mh, st, au, av, out_r, out_g, out_b, out_a, n_lanes, qmask,
                ),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        if plan.uniform {
            let (bp0, mw0, mh0, st0) = wave_level_info(img, plan.u_m0, 0);
            let (bp1, mw1, mh1, st1) = wave_level_info(img, plan.u_m1, 0);
            let frac_arr = &plan.frac;
            macro_rules! tri_fmt {
                ($lin:expr, $addr:expr) => {{
                    let mut base = 0usize;
                    let mut q = 0usize;
                    let mut rem_mask = qmask;
                    while base < n_lanes {
                        if (rem_mask & 1) != 0 {
                            let uv = vld1q_f32(out_r.add(base));
                            let vv = vld1q_f32(out_g.add(base));
                            let (r0, g0, b0, a0) = sample_level_4_fmt::<F, $lin, $addr, false>(
                                bp0, mw0, mh0, st0, au, av, uv, vv,
                            );
                            let (r1, g1, b1, a1) = sample_level_4_fmt::<F, $lin, $addr, false>(
                                bp1, mw1, mh1, st1, au, av, uv, vv,
                            );
                            let tv = vdupq_n_f32(frac_arr[q]);
                            vst1q_f32(out_r.add(base), vfmaq_f32(r0, tv, vsubq_f32(r1, r0)));
                            vst1q_f32(out_g.add(base), vfmaq_f32(g0, tv, vsubq_f32(g1, g0)));
                            vst1q_f32(out_b.add(base), vfmaq_f32(b0, tv, vsubq_f32(b1, b0)));
                            vst1q_f32(out_a.add(base), vfmaq_f32(a0, tv, vsubq_f32(a1, a0)));
                        }
                        rem_mask >>= 1;
                        base += 4;
                        q += 1;
                    }
                }};
            }
            match (plan.u_lin, is_clamp) {
                (false, true) => tri_fmt!(false, ADDR_CLAMP),
                (false, false) => tri_fmt!(false, ADDR_GENERAL),
                (true, true) => tri_fmt!(true, ADDR_CLAMP),
                (true, false) => tri_fmt!(true, ADDR_GENERAL),
            }
            crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
            return;
        }

        sample_wave_fallback_nonuniform(req);
    }

    #[inline(always)]
    unsafe fn decode_and_store_nearest_4<const BGRA: bool, const SRGB: bool>(
        pv: uint32x4_t,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) {
        if SRGB {
            const INV255: f32 = 1.0 / 255.0;
            vst1q_f32(out_r, srgb_r::<BGRA>(pv));
            vst1q_f32(out_g, srgb_ch4::<1>(pv));
            vst1q_f32(out_b, srgb_b::<BGRA>(pv));
            vst1q_f32(
                out_a,
                vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(pv)), INV255),
            );
        } else {
            store_u8_4_to_soa::<BGRA>(pv, out_r, out_g, out_b, out_a);
        }
    }

    #[inline(always)]
    unsafe fn filter_and_store_bilinear_4<const BGRA: bool, const SRGB: bool>(
        p00: uint32x4_t,
        p10: uint32x4_t,
        p01: uint32x4_t,
        p11: uint32x4_t,
        fx: float32x4_t,
        fy: float32x4_t,
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) {
        if !SRGB {
            let shuf = deinterleave_mask::<BGRA>();
            let s00 = vqtbl1q_u8(vreinterpretq_u8_u32(p00), shuf);
            let s10 = vqtbl1q_u8(vreinterpretq_u8_u32(p10), shuf);
            let s01 = vqtbl1q_u8(vreinterpretq_u8_u32(p01), shuf);
            let s11 = vqtbl1q_u8(vreinterpretq_u8_u32(p11), shuf);
            let fxw = weights_f32x4_to_u16_dup(fx);
            let fyw = weights_f32x4_to_u16_dup(fy);
            let rg_top = lerp_u16_fx16(
                vreinterpretq_u16_u8(vzip1q_u8(s00, s00)),
                vreinterpretq_u16_u8(vzip1q_u8(s10, s10)),
                fxw,
            );
            let rg_bot = lerp_u16_fx16(
                vreinterpretq_u16_u8(vzip1q_u8(s01, s01)),
                vreinterpretq_u16_u8(vzip1q_u8(s11, s11)),
                fxw,
            );
            let ba_top = lerp_u16_fx16(
                vreinterpretq_u16_u8(vzip2q_u8(s00, s00)),
                vreinterpretq_u16_u8(vzip2q_u8(s10, s10)),
                fxw,
            );
            let ba_bot = lerp_u16_fx16(
                vreinterpretq_u16_u8(vzip2q_u8(s01, s01)),
                vreinterpretq_u16_u8(vzip2q_u8(s11, s11)),
                fxw,
            );
            let rg = lerp_u16_fx16(rg_top, rg_bot, fyw);
            let ba = lerp_u16_fx16(ba_top, ba_bot, fyw);
            store_fx16_4_to_soa(rg, ba, out_r, out_g, out_b, out_a);
        } else {
            const INV255: f32 = 1.0 / 255.0;
            let one = vdupq_n_f32(1.0);
            let ifx = vsubq_f32(one, fx);
            let ify = vsubq_f32(one, fy);
            let w00 = vmulq_f32(ifx, ify);
            let w10 = vmulq_f32(fx, ify);
            let w01 = vmulq_f32(ifx, fy);
            let w11 = vmulq_f32(fx, fy);
            let r = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vmulq_f32(srgb_r::<BGRA>(p11), w11), srgb_r::<BGRA>(p01), w01),
                    srgb_r::<BGRA>(p10),
                    w10,
                ),
                srgb_r::<BGRA>(p00),
                w00,
            );
            let g = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vmulq_f32(srgb_ch4::<1>(p11), w11), srgb_ch4::<1>(p01), w01),
                    srgb_ch4::<1>(p10),
                    w10,
                ),
                srgb_ch4::<1>(p00),
                w00,
            );
            let b = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vmulq_f32(srgb_b::<BGRA>(p11), w11), srgb_b::<BGRA>(p01), w01),
                    srgb_b::<BGRA>(p10),
                    w10,
                ),
                srgb_b::<BGRA>(p00),
                w00,
            );
            let a = vmulq_n_f32(
                vfmaq_f32(
                    vfmaq_f32(
                        vfmaq_f32(
                            vmulq_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(p11)), w11),
                            vcvtq_f32_u32(vshrq_n_u32::<24>(p01)),
                            w01,
                        ),
                        vcvtq_f32_u32(vshrq_n_u32::<24>(p10)),
                        w10,
                    ),
                    vcvtq_f32_u32(vshrq_n_u32::<24>(p00)),
                    w00,
                ),
                INV255,
            );
            vst1q_f32(out_r, r);
            vst1q_f32(out_g, g);
            vst1q_f32(out_b, b);
            vst1q_f32(out_a, a);
        }
    }

    /// Gather 4 bilinear texel quads from a pinned 128×128 RGBA8 `SharedCachePool` tile
    /// (`stride = 512`, `off = (ly << 9) | (lx << 2)`). Uses unaligned `u64` pair loads whenever
    /// all 4 lanes have `lx1 == lx0 + 1` (guaranteed in-bounds since `lx1 <= 127 => lx0 <= 126`).
    #[inline(always)]
    unsafe fn gather_bilinear_4_tile128(
        tile_ptr: *const u8,
        x0_v: int32x4_t,
        x1_v: int32x4_t,
        y0_v: int32x4_t,
        y1_v: int32x4_t,
    ) -> (uint32x4_t, uint32x4_t, uint32x4_t, uint32x4_t) {
        let m127 = vdupq_n_s32(127);
        let lx0 = vandq_s32(x0_v, m127);
        let lx1 = vandq_s32(x1_v, m127);
        let ly0 = vandq_s32(y0_v, m127);
        let ly1 = vandq_s32(y1_v, m127);
        let adj = vceqq_s32(vaddq_s32(lx0, vdupq_n_s32(1)), lx1);
        if vminvq_u32(adj) == u32::MAX {
            let xo = vshlq_n_s32::<2>(lx0);
            let o0 = vreinterpretq_u32_s32(vorrq_s32(vshlq_n_s32::<9>(ly0), xo));
            let o1 = vreinterpretq_u32_s32(vorrq_s32(vshlq_n_s32::<9>(ly1), xo));
            let q00 = core::ptr::read_unaligned(tile_ptr.add(vgetq_lane_u32::<0>(o0) as usize) as *const u64);
            let q01 = core::ptr::read_unaligned(tile_ptr.add(vgetq_lane_u32::<1>(o0) as usize) as *const u64);
            let q02 = core::ptr::read_unaligned(tile_ptr.add(vgetq_lane_u32::<2>(o0) as usize) as *const u64);
            let q03 = core::ptr::read_unaligned(tile_ptr.add(vgetq_lane_u32::<3>(o0) as usize) as *const u64);
            let q10 = core::ptr::read_unaligned(tile_ptr.add(vgetq_lane_u32::<0>(o1) as usize) as *const u64);
            let q11 = core::ptr::read_unaligned(tile_ptr.add(vgetq_lane_u32::<1>(o1) as usize) as *const u64);
            let q12 = core::ptr::read_unaligned(tile_ptr.add(vgetq_lane_u32::<2>(o1) as usize) as *const u64);
            let q13 = core::ptr::read_unaligned(tile_ptr.add(vgetq_lane_u32::<3>(o1) as usize) as *const u64);
            let a0 = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q00), vcreate_u64(q01)));
            let b0 = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q02), vcreate_u64(q03)));
            let a1 = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q10), vcreate_u64(q11)));
            let b1 = vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q12), vcreate_u64(q13)));
            return (
                vuzp1q_u32(a0, b0),
                vuzp2q_u32(a0, b0),
                vuzp1q_u32(a1, b1),
                vuzp2q_u32(a1, b1),
            );
        }
        let p = tile_ptr as *const u32;
        let ly0_sh = vshlq_n_s32::<7>(ly0);
        let ly1_sh = vshlq_n_s32::<7>(ly1);
        let mut o00 = [0u32; 4];
        let mut o10 = [0u32; 4];
        let mut o01 = [0u32; 4];
        let mut o11 = [0u32; 4];
        vst1q_u32(o00.as_mut_ptr(), vreinterpretq_u32_s32(vorrq_s32(ly0_sh, lx0)));
        vst1q_u32(o10.as_mut_ptr(), vreinterpretq_u32_s32(vorrq_s32(ly0_sh, lx1)));
        vst1q_u32(o01.as_mut_ptr(), vreinterpretq_u32_s32(vorrq_s32(ly1_sh, lx0)));
        vst1q_u32(o11.as_mut_ptr(), vreinterpretq_u32_s32(vorrq_s32(ly1_sh, lx1)));
        let mut p00 = [0u32; 4];
        let mut p10 = [0u32; 4];
        let mut p01 = [0u32; 4];
        let mut p11 = [0u32; 4];
        for l in 0..4 {
            p00[l] = *p.add(o00[l] as usize);
            p10[l] = *p.add(o10[l] as usize);
            p01[l] = *p.add(o01[l] as usize);
            p11[l] = *p.add(o11[l] as usize);
        }
        (
            vld1q_u32(p00.as_ptr()),
            vld1q_u32(p10.as_ptr()),
            vld1q_u32(p01.as_ptr()),
            vld1q_u32(p11.as_ptr()),
        )
    }

    unsafe fn sample_wave_cached_rgba8_inner<
        const BGRA: bool,
        const SRGB: bool,
        const LINEAR: bool,
        const ADDR: u8,
        const POW2: bool,
    >(
        r: &mut TexWaveRequest,
        base_ptr: *const u8,
        mw: i32,
        mh: i32,
        stride: usize,
        au: u32,
        av: u32,
        n_quads: usize,
        qmask: u16,
    ) {
        let pool = SharedCachePool::global();
        let zero_i = vdupq_n_s32(0);
        let one_i = vdupq_n_s32(1);
        let max_w_i = vdupq_n_s32(mw - 1);
        let max_h_i = vdupq_n_s32(mh - 1);
        let mw_f = mw as f32;
        let mh_f = mh as f32;
        let out_r = r.data[0].as_mut_ptr();
        let out_g = r.data[1].as_mut_ptr();
        let out_b = r.data[2].as_mut_ptr();
        let out_a = r.data[3].as_mut_ptr();

        if !LINEAR {
            let mut xs = [0i32; 64];
            let mut ys = [0i32; 64];
            let mut min_tx_v = vdupq_n_u32(u32::MAX);
            let mut max_tx_v = vdupq_n_u32(0);
            let mut min_ty_v = vdupq_n_u32(u32::MAX);
            let mut max_ty_v = vdupq_n_u32(0);
            let mut qm = qmask;
            for q in 0..n_quads {
                if (qm & 1) != 0 {
                    let base = q * 4;
                    let uv = vld1q_f32(out_r.add(base));
                    let vv = vld1q_f32(out_g.add(base));
                    let ix = wrap_vec4::<ADDR, POW2>(
                        vcvtq_s32_f32(vrndmq_f32(vmulq_n_f32(uv, mw_f))),
                        mw,
                        au,
                        zero_i,
                        max_w_i,
                    );
                    let iy = wrap_vec4::<ADDR, POW2>(
                        vcvtq_s32_f32(vrndmq_f32(vmulq_n_f32(vv, mh_f))),
                        mh,
                        av,
                        zero_i,
                        max_h_i,
                    );
                    vst1q_s32(xs.as_mut_ptr().add(base), ix);
                    vst1q_s32(ys.as_mut_ptr().add(base), iy);
                    let tx = vshrq_n_u32::<7>(vreinterpretq_u32_s32(ix));
                    let ty = vshrq_n_u32::<7>(vreinterpretq_u32_s32(iy));
                    min_tx_v = vminq_u32(min_tx_v, tx);
                    max_tx_v = vmaxq_u32(max_tx_v, tx);
                    min_ty_v = vminq_u32(min_ty_v, ty);
                    max_ty_v = vmaxq_u32(max_ty_v, ty);
                }
                qm >>= 1;
            }
            let min_tx = vminvq_u32(min_tx_v);
            let max_tx = vmaxvq_u32(max_tx_v);
            let min_ty = vminvq_u32(min_ty_v);
            let max_ty = vmaxvq_u32(max_ty_v);
            if min_tx == max_tx && min_ty == max_ty {
                if let Some(pin) =
                    pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
                {
                    let p = pin.ptr as *const u32;
                    let m127 = vdupq_n_s32(127);
                    let mut qm = qmask;
                    for q in 0..n_quads {
                        if (qm & 1) != 0 {
                            let base = q * 4;
                            let lx = vandq_s32(vld1q_s32(xs.as_ptr().add(base)), m127);
                            let ly = vandq_s32(vld1q_s32(ys.as_ptr().add(base)), m127);
                            let o = vreinterpretq_u32_s32(vorrq_s32(vshlq_n_s32::<7>(ly), lx));
                            let o0 = vgetq_lane_u32::<0>(o) as usize;
                            let o1 = vgetq_lane_u32::<1>(o) as usize;
                            let o2 = vgetq_lane_u32::<2>(o) as usize;
                            let o3 = vgetq_lane_u32::<3>(o) as usize;
                            let pv = if o1 == o0 + 1 && o3 == o2 + 1 {
                                let q0 = core::ptr::read_unaligned(p.add(o0) as *const u64);
                                let q1 = core::ptr::read_unaligned(p.add(o2) as *const u64);
                                vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(q0), vcreate_u64(q1)))
                            } else {
                                let lo = (*p.add(o0) as u64) | ((*p.add(o1) as u64) << 32);
                                let hi = (*p.add(o2) as u64) | ((*p.add(o3) as u64) << 32);
                                vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
                            };
                            decode_and_store_nearest_4::<BGRA, SRGB>(
                                pv,
                                out_r.add(base),
                                out_g.add(base),
                                out_b.add(base),
                                out_a.add(base),
                            );
                        }
                        qm >>= 1;
                    }
                    return;
                }
            }
            let mut cur_pin: Option<TexTilePin<'_>> = None;
            let mut qm = qmask;
            for q in 0..n_quads {
                if (qm & 1) != 0 {
                    let base = q * 4;
                    let mut raw = [0u32; 4];
                    for l in 0..4 {
                        raw[l] = fetch_u32_rolling_tile(
                            pool,
                            &mut cur_pin,
                            base_ptr,
                            mw as u32,
                            mh as u32,
                            stride,
                            xs[base + l],
                            ys[base + l],
                        );
                    }
                    let pv = vld1q_u32(raw.as_ptr());
                    decode_and_store_nearest_4::<BGRA, SRGB>(
                        pv,
                        out_r.add(base),
                        out_g.add(base),
                        out_b.add(base),
                        out_a.add(base),
                    );
                }
                qm >>= 1;
            }
            return;
        }

        // LINEAR (bilinear) 4-wide NEON 64 KiB tile-cached path.
        let mut x0s = [0i32; 64];
        let mut x1s = [0i32; 64];
        let mut y0s = [0i32; 64];
        let mut y1s = [0i32; 64];
        let mut fxs = [0.0f32; 64];
        let mut fys = [0.0f32; 64];
        let half = vdupq_n_f32(0.5);
        let mut min_tx_v = vdupq_n_u32(u32::MAX);
        let mut max_tx_v = vdupq_n_u32(0);
        let mut min_ty_v = vdupq_n_u32(u32::MAX);
        let mut max_ty_v = vdupq_n_u32(0);
        let mut qm = qmask;
        for q in 0..n_quads {
            if (qm & 1) != 0 {
                let base = q * 4;
                let uv = vld1q_f32(out_r.add(base));
                let vv = vld1q_f32(out_g.add(base));
                let su = vsubq_f32(vmulq_n_f32(uv, mw_f), half);
                let sv = vsubq_f32(vmulq_n_f32(vv, mh_f), half);
                let flu = vrndmq_f32(su);
                let flv = vrndmq_f32(sv);
                vst1q_f32(fxs.as_mut_ptr().add(base), vsubq_f32(su, flu));
                vst1q_f32(fys.as_mut_ptr().add(base), vsubq_f32(sv, flv));
                let x0_raw = vcvtq_s32_f32(flu);
                let y0_raw = vcvtq_s32_f32(flv);
                let x0_v = wrap_vec4::<ADDR, POW2>(x0_raw, mw, au, zero_i, max_w_i);
                let x1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(x0_raw, one_i), mw, au, zero_i, max_w_i);
                let y0_v = wrap_vec4::<ADDR, POW2>(y0_raw, mh, av, zero_i, max_h_i);
                let y1_v = wrap_vec4::<ADDR, POW2>(vaddq_s32(y0_raw, one_i), mh, av, zero_i, max_h_i);
                vst1q_s32(x0s.as_mut_ptr().add(base), x0_v);
                vst1q_s32(x1s.as_mut_ptr().add(base), x1_v);
                vst1q_s32(y0s.as_mut_ptr().add(base), y0_v);
                vst1q_s32(y1s.as_mut_ptr().add(base), y1_v);
                let tx0 = vshrq_n_u32::<7>(vreinterpretq_u32_s32(x0_v));
                let tx1 = vshrq_n_u32::<7>(vreinterpretq_u32_s32(x1_v));
                let ty0 = vshrq_n_u32::<7>(vreinterpretq_u32_s32(y0_v));
                let ty1 = vshrq_n_u32::<7>(vreinterpretq_u32_s32(y1_v));
                min_tx_v = vminq_u32(min_tx_v, vminq_u32(tx0, tx1));
                max_tx_v = vmaxq_u32(max_tx_v, vmaxq_u32(tx0, tx1));
                min_ty_v = vminq_u32(min_ty_v, vminq_u32(ty0, ty1));
                max_ty_v = vmaxq_u32(max_ty_v, vmaxq_u32(ty0, ty1));
            }
            qm >>= 1;
        }
        let min_tx = vminvq_u32(min_tx_v);
        let max_tx = vmaxvq_u32(max_tx_v);
        let min_ty = vminvq_u32(min_ty_v);
        let max_ty = vmaxvq_u32(max_ty_v);

        if min_tx == max_tx && min_ty == max_ty {
            if let Some(pin) =
                pool.lookup_or_fill_tile(base_ptr, mw as u32, mh as u32, stride, 4, min_tx, min_ty)
            {
                let mut qm = qmask;
                for q in 0..n_quads {
                    if (qm & 1) != 0 {
                        let base = q * 4;
                        let (p00, p10, p01, p11) = gather_bilinear_4_tile128(
                            pin.ptr,
                            vld1q_s32(x0s.as_ptr().add(base)),
                            vld1q_s32(x1s.as_ptr().add(base)),
                            vld1q_s32(y0s.as_ptr().add(base)),
                            vld1q_s32(y1s.as_ptr().add(base)),
                        );
                        let fx = vld1q_f32(fxs.as_ptr().add(base));
                        let fy = vld1q_f32(fys.as_ptr().add(base));
                        filter_and_store_bilinear_4::<BGRA, SRGB>(
                            p00,
                            p10,
                            p01,
                            p11,
                            fx,
                            fy,
                            out_r.add(base),
                            out_g.add(base),
                            out_b.add(base),
                            out_a.add(base),
                        );
                    }
                    qm >>= 1;
                }
                return;
            }
        }

        let mut cur_pin: Option<TexTilePin<'_>> = None;
        let mut qm = qmask;
        for q in 0..n_quads {
            if (qm & 1) != 0 {
                let base = q * 4;
                let mut r00 = [0u32; 4];
                let mut r10 = [0u32; 4];
                let mut r01 = [0u32; 4];
                let mut r11 = [0u32; 4];
                for l in 0..4 {
                    let i = base + l;
                    r00[l] = fetch_u32_rolling_tile(pool, &mut cur_pin, base_ptr, mw as u32, mh as u32, stride, x0s[i], y0s[i]);
                    r10[l] = fetch_u32_rolling_tile(pool, &mut cur_pin, base_ptr, mw as u32, mh as u32, stride, x1s[i], y0s[i]);
                    r01[l] = fetch_u32_rolling_tile(pool, &mut cur_pin, base_ptr, mw as u32, mh as u32, stride, x0s[i], y1s[i]);
                    r11[l] = fetch_u32_rolling_tile(pool, &mut cur_pin, base_ptr, mw as u32, mh as u32, stride, x1s[i], y1s[i]);
                }
                let fx = vld1q_f32(fxs.as_ptr().add(base));
                let fy = vld1q_f32(fys.as_ptr().add(base));
                filter_and_store_bilinear_4::<BGRA, SRGB>(
                    vld1q_u32(r00.as_ptr()),
                    vld1q_u32(r10.as_ptr()),
                    vld1q_u32(r01.as_ptr()),
                    vld1q_u32(r11.as_ptr()),
                    fx,
                    fy,
                    out_r.add(base),
                    out_g.add(base),
                    out_b.add(base),
                    out_a.add(base),
                );
            }
            qm >>= 1;
        }
    }

    pub unsafe extern "C" fn sample_wave_cached_rgba8<
        const BGRA: bool,
        const SRGB: bool,
        const LINEAR: bool,
        const ADDR: u8,
    >(
        req: *mut TexWaveRequest,
    ) {
        let r = &mut *req;
        if r.img.is_null() || r.samp.is_null() {
            fill_wave_default(req);
            return;
        }
        let img = &*r.img;
        let samp = &*r.samp;
        let abs_mip = img.base_mip.min((MAX_MIP_LEVELS - 1) as u32);
        let mw = mip_dim(img.width, abs_mip) as i32;
        let mh = mip_dim(img.height, abs_mip) as i32;
        let stride = img.mip_strides[abs_mip as usize] as usize;
        let base_off = (img.base_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
        let min_bytes = ((mh as usize).saturating_sub(1))
            .saturating_mul(stride)
            .saturating_add((mw as usize).saturating_mul(4));
        if img.ptr.is_null()
            || mw <= 0
            || mh <= 0
            || stride < (mw as usize) * 4
            || (base_off as u64).saturating_add(min_bytes as u64) > img.size
        {
            fill_wave_default(req);
            return;
        }
        let n_quads = ((r.lane_count as usize).min(64)) >> 2;
        let valid_qmask = if n_quads >= 16 {
            u16::MAX
        } else {
            (1u16 << n_quads) - 1
        };
        let qmask = r.active_quad_mask & valid_qmask;
        if qmask == 0 || n_quads == 0 {
            return;
        }
        let base_ptr = img.ptr.add(base_off) as *const u8;
        let au = samp.address_u;
        let av = samp.address_v;
        if ADDR == ADDR_REPEAT && (mw & (mw - 1)) == 0 && (mh & (mh - 1)) == 0 {
            sample_wave_cached_rgba8_inner::<BGRA, SRGB, LINEAR, ADDR_REPEAT, true>(
                r, base_ptr, mw, mh, stride, au, av, n_quads, qmask,
            );
        } else {
            sample_wave_cached_rgba8_inner::<BGRA, SRGB, LINEAR, ADDR, false>(
                r, base_ptr, mw, mh, stride, au, av, n_quads, qmask,
            );
        }
        crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveSimd);
    }

    pub fn select_generic_fmt(fmt: u32, is_stencil: bool) -> Option<crate::runtime::WaveSampleFn> {
        match fmt {
            VK_FORMAT_R8G8_UNORM => Some(sample_wave_2d_fmt::<FmtR8G8Unorm>),
            VK_FORMAT_R5G6B5_UNORM_PACK16 => Some(sample_wave_2d_fmt::<FmtR5G6B5Unorm>),
            VK_FORMAT_B10G11R11_UFLOAT_PACK32 => Some(sample_wave_2d_fmt::<FmtB10G11R11Ufloat>),
            VK_FORMAT_R32_SFLOAT => Some(sample_wave_2d_fmt::<FmtR32Sfloat>),
            VK_FORMAT_D32_SFLOAT if !is_stencil => Some(sample_wave_2d_fmt::<FmtR32Sfloat>),
            VK_FORMAT_R32G32_SFLOAT => Some(sample_wave_2d_fmt::<FmtR32G32Sfloat>),
            VK_FORMAT_R32G32B32A32_SFLOAT => Some(sample_wave_2d_fmt::<FmtR32G32B32A32Sfloat>),
            VK_FORMAT_R16_SFLOAT => Some(sample_wave_2d_fmt::<FmtR16Sfloat>),
            VK_FORMAT_R16G16_SFLOAT => Some(sample_wave_2d_fmt::<FmtR16G16Sfloat>),
            VK_FORMAT_R16G16B16A16_SFLOAT => Some(sample_wave_2d_fmt::<FmtR16G16B16A16Sfloat>),
            _ => None,
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn select_wave_neon_2d_generic_fmt(
    fmt: u32,
    is_stencil: bool,
) -> Option<crate::runtime::WaveSampleFn> {
    wave_neon::select_generic_fmt(fmt, is_stencil)
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn select_wave_neon_2d_single_r8(
    is_alpha: bool,
    linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_neon::{sample_wave_2d_single_mip_r8_unorm, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
    if is_alpha {
        return match (linear, addr_mode) {
            (false, ADDR_REPEAT) => sample_wave_2d_single_mip_r8_unorm::<true, false, ADDR_REPEAT>,
            (false, ADDR_CLAMP) => sample_wave_2d_single_mip_r8_unorm::<true, false, ADDR_CLAMP>,
            (false, _) => sample_wave_2d_single_mip_r8_unorm::<true, false, ADDR_GENERAL>,
            (true, ADDR_REPEAT) => sample_wave_2d_single_mip_r8_unorm::<true, true, ADDR_REPEAT>,
            (true, ADDR_CLAMP) => sample_wave_2d_single_mip_r8_unorm::<true, true, ADDR_CLAMP>,
            (true, _) => sample_wave_2d_single_mip_r8_unorm::<true, true, ADDR_GENERAL>,
        };
    }
    match (linear, addr_mode) {
        (false, ADDR_REPEAT) => sample_wave_2d_single_mip_r8_unorm::<false, false, ADDR_REPEAT>,
        (false, ADDR_CLAMP) => sample_wave_2d_single_mip_r8_unorm::<false, false, ADDR_CLAMP>,
        (false, _) => sample_wave_2d_single_mip_r8_unorm::<false, false, ADDR_GENERAL>,
        (true, ADDR_REPEAT) => sample_wave_2d_single_mip_r8_unorm::<false, true, ADDR_REPEAT>,
        (true, ADDR_CLAMP) => sample_wave_2d_single_mip_r8_unorm::<false, true, ADDR_CLAMP>,
        (true, _) => sample_wave_2d_single_mip_r8_unorm::<false, true, ADDR_GENERAL>,
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn select_wave_neon_2d_mip_r8(
    is_alpha: bool,
    mip_linear: bool,
    mag_linear: bool,
    min_linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_neon::{sample_wave_2d_mip_r8_unorm, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
    if mag_linear && min_linear && mip_linear {
        return match (is_alpha, addr_mode) {
            (false, ADDR_REPEAT) => {
                sample_wave_2d_mip_r8_unorm::<false, true, true, true, ADDR_REPEAT>
            }
            (false, ADDR_CLAMP) => {
                sample_wave_2d_mip_r8_unorm::<false, true, true, true, ADDR_CLAMP>
            }
            (false, _) => sample_wave_2d_mip_r8_unorm::<false, true, true, true, ADDR_GENERAL>,
            (true, ADDR_REPEAT) => {
                sample_wave_2d_mip_r8_unorm::<true, true, true, true, ADDR_REPEAT>
            }
            (true, ADDR_CLAMP) => {
                sample_wave_2d_mip_r8_unorm::<true, true, true, true, ADDR_CLAMP>
            }
            (true, _) => sample_wave_2d_mip_r8_unorm::<true, true, true, true, ADDR_GENERAL>,
        };
    }
    macro_rules! dispatch {
        ($a:expr) => {
            match (mip_linear, mag_linear, min_linear) {
                (false, false, false) => {
                    sample_wave_2d_mip_r8_unorm::<$a, false, false, false, ADDR_GENERAL>
                }
                (false, false, true) => {
                    sample_wave_2d_mip_r8_unorm::<$a, false, false, true, ADDR_GENERAL>
                }
                (false, true, false) => {
                    sample_wave_2d_mip_r8_unorm::<$a, false, true, false, ADDR_GENERAL>
                }
                (false, true, true) => {
                    sample_wave_2d_mip_r8_unorm::<$a, false, true, true, ADDR_GENERAL>
                }
                (true, false, false) => {
                    sample_wave_2d_mip_r8_unorm::<$a, true, false, false, ADDR_GENERAL>
                }
                (true, false, true) => {
                    sample_wave_2d_mip_r8_unorm::<$a, true, false, true, ADDR_GENERAL>
                }
                (true, true, false) => {
                    sample_wave_2d_mip_r8_unorm::<$a, true, true, false, ADDR_GENERAL>
                }
                (true, true, true) => {
                    sample_wave_2d_mip_r8_unorm::<$a, true, true, true, ADDR_GENERAL>
                }
            }
        };
    }
    if is_alpha {
        dispatch!(true)
    } else {
        dispatch!(false)
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn select_wave_neon_2d_single_a2b10g10r10(
    linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_neon::{sample_wave_2d_single_mip_a2b10g10r10, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
    match (linear, addr_mode) {
        (false, ADDR_REPEAT) => sample_wave_2d_single_mip_a2b10g10r10::<false, ADDR_REPEAT>,
        (false, ADDR_CLAMP) => sample_wave_2d_single_mip_a2b10g10r10::<false, ADDR_CLAMP>,
        (false, _) => sample_wave_2d_single_mip_a2b10g10r10::<false, ADDR_GENERAL>,
        (true, ADDR_REPEAT) => sample_wave_2d_single_mip_a2b10g10r10::<true, ADDR_REPEAT>,
        (true, ADDR_CLAMP) => sample_wave_2d_single_mip_a2b10g10r10::<true, ADDR_CLAMP>,
        (true, _) => sample_wave_2d_single_mip_a2b10g10r10::<true, ADDR_GENERAL>,
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn select_wave_neon_2d_mip_a2b10g10r10(
    mip_linear: bool,
    mag_linear: bool,
    min_linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_neon::{sample_wave_2d_mip_a2b10g10r10, ADDR_CLAMP, ADDR_GENERAL, ADDR_REPEAT};
    if mag_linear && min_linear && mip_linear {
        return match addr_mode {
            ADDR_REPEAT => sample_wave_2d_mip_a2b10g10r10::<true, true, true, ADDR_REPEAT>,
            ADDR_CLAMP => sample_wave_2d_mip_a2b10g10r10::<true, true, true, ADDR_CLAMP>,
            _ => sample_wave_2d_mip_a2b10g10r10::<true, true, true, ADDR_GENERAL>,
        };
    }
    match (mip_linear, mag_linear, min_linear) {
        (false, false, false) => sample_wave_2d_mip_a2b10g10r10::<false, false, false, ADDR_GENERAL>,
        (false, false, true) => sample_wave_2d_mip_a2b10g10r10::<false, false, true, ADDR_GENERAL>,
        (false, true, false) => sample_wave_2d_mip_a2b10g10r10::<false, true, false, ADDR_GENERAL>,
        (false, true, true) => sample_wave_2d_mip_a2b10g10r10::<false, true, true, ADDR_GENERAL>,
        (true, false, false) => sample_wave_2d_mip_a2b10g10r10::<true, false, false, ADDR_GENERAL>,
        (true, false, true) => sample_wave_2d_mip_a2b10g10r10::<true, false, true, ADDR_GENERAL>,
        (true, true, false) => sample_wave_2d_mip_a2b10g10r10::<true, true, false, ADDR_GENERAL>,
        (true, true, true) => sample_wave_2d_mip_a2b10g10r10::<true, true, true, ADDR_GENERAL>,
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn select_wave_neon_2d_single(
    bgra: bool,
    srgb: bool,
    linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_neon::{
        sample_wave_2d_single_mip, ADDR_CLAMP, ADDR_CLAMP_BORDER, ADDR_GENERAL, ADDR_REPEAT,
    };
    if srgb {
        return match (bgra, linear, addr_mode) {
            (false, false, ADDR_REPEAT) => {
                sample_wave_2d_single_mip::<false, true, false, ADDR_REPEAT>
            }
            (false, false, ADDR_CLAMP) => {
                sample_wave_2d_single_mip::<false, true, false, ADDR_CLAMP>
            }
            (false, false, ADDR_CLAMP_BORDER) => {
                sample_wave_2d_single_mip::<false, true, false, ADDR_CLAMP_BORDER>
            }
            (false, false, _) => sample_wave_2d_single_mip::<false, true, false, ADDR_GENERAL>,
            (false, true, ADDR_REPEAT) => {
                sample_wave_2d_single_mip::<false, true, true, ADDR_REPEAT>
            }
            (false, true, ADDR_CLAMP) => sample_wave_2d_single_mip::<false, true, true, ADDR_CLAMP>,
            (false, true, ADDR_CLAMP_BORDER) => {
                sample_wave_2d_single_mip::<false, true, true, ADDR_CLAMP_BORDER>
            }
            (false, true, _) => sample_wave_2d_single_mip::<false, true, true, ADDR_GENERAL>,
            (true, false, ADDR_REPEAT) => {
                sample_wave_2d_single_mip::<true, true, false, ADDR_REPEAT>
            }
            (true, false, ADDR_CLAMP) => sample_wave_2d_single_mip::<true, true, false, ADDR_CLAMP>,
            (true, false, ADDR_CLAMP_BORDER) => {
                sample_wave_2d_single_mip::<true, true, false, ADDR_CLAMP_BORDER>
            }
            (true, false, _) => sample_wave_2d_single_mip::<true, true, false, ADDR_GENERAL>,
            (true, true, ADDR_REPEAT) => sample_wave_2d_single_mip::<true, true, true, ADDR_REPEAT>,
            (true, true, ADDR_CLAMP) => sample_wave_2d_single_mip::<true, true, true, ADDR_CLAMP>,
            (true, true, ADDR_CLAMP_BORDER) => {
                sample_wave_2d_single_mip::<true, true, true, ADDR_CLAMP_BORDER>
            }
            (true, true, _) => sample_wave_2d_single_mip::<true, true, true, ADDR_GENERAL>,
        };
    }
    match (bgra, linear, addr_mode) {
        (false, false, ADDR_REPEAT) => {
            sample_wave_2d_single_mip::<false, false, false, ADDR_REPEAT>
        }
        (false, false, ADDR_CLAMP) => sample_wave_2d_single_mip::<false, false, false, ADDR_CLAMP>,
        (false, false, ADDR_CLAMP_BORDER) => {
            sample_wave_2d_single_mip::<false, false, false, ADDR_CLAMP_BORDER>
        }
        (false, false, _) => sample_wave_2d_single_mip::<false, false, false, ADDR_GENERAL>,
        (false, true, ADDR_REPEAT) => sample_wave_2d_single_mip::<false, false, true, ADDR_REPEAT>,
        (false, true, ADDR_CLAMP) => sample_wave_2d_single_mip::<false, false, true, ADDR_CLAMP>,
        (false, true, ADDR_CLAMP_BORDER) => {
            sample_wave_2d_single_mip::<false, false, true, ADDR_CLAMP_BORDER>
        }
        (false, true, _) => sample_wave_2d_single_mip::<false, false, true, ADDR_GENERAL>,
        (true, false, ADDR_REPEAT) => sample_wave_2d_single_mip::<true, false, false, ADDR_REPEAT>,
        (true, false, ADDR_CLAMP) => sample_wave_2d_single_mip::<true, false, false, ADDR_CLAMP>,
        (true, false, ADDR_CLAMP_BORDER) => {
            sample_wave_2d_single_mip::<true, false, false, ADDR_CLAMP_BORDER>
        }
        (true, false, _) => sample_wave_2d_single_mip::<true, false, false, ADDR_GENERAL>,
        (true, true, ADDR_REPEAT) => sample_wave_2d_single_mip::<true, false, true, ADDR_REPEAT>,
        (true, true, ADDR_CLAMP) => sample_wave_2d_single_mip::<true, false, true, ADDR_CLAMP>,
        (true, true, ADDR_CLAMP_BORDER) => {
            sample_wave_2d_single_mip::<true, false, true, ADDR_CLAMP_BORDER>
        }
        (true, true, _) => sample_wave_2d_single_mip::<true, false, true, ADDR_GENERAL>,
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn select_wave_neon_2d_mip(
    bgra: bool,
    srgb: bool,
    mip_linear: bool,
    mag_linear: bool,
    min_linear: bool,
    addr_mode: u8,
) -> crate::runtime::WaveSampleFn {
    use wave_neon::{
        sample_wave_2d_mip, ADDR_CLAMP, ADDR_CLAMP_BORDER, ADDR_GENERAL, ADDR_REPEAT,
    };
    if mag_linear && min_linear && mip_linear {
        return match (bgra, srgb, addr_mode) {
            (false, false, ADDR_REPEAT) => {
                sample_wave_2d_mip::<false, false, true, true, true, ADDR_REPEAT>
            }
            (false, false, ADDR_CLAMP) => {
                sample_wave_2d_mip::<false, false, true, true, true, ADDR_CLAMP>
            }
            (false, false, ADDR_CLAMP_BORDER) => {
                sample_wave_2d_mip::<false, false, true, true, true, ADDR_CLAMP_BORDER>
            }
            (false, false, _) => sample_wave_2d_mip::<false, false, true, true, true, ADDR_GENERAL>,
            (true, false, ADDR_REPEAT) => {
                sample_wave_2d_mip::<true, false, true, true, true, ADDR_REPEAT>
            }
            (true, false, ADDR_CLAMP) => {
                sample_wave_2d_mip::<true, false, true, true, true, ADDR_CLAMP>
            }
            (true, false, ADDR_CLAMP_BORDER) => {
                sample_wave_2d_mip::<true, false, true, true, true, ADDR_CLAMP_BORDER>
            }
            (true, false, _) => sample_wave_2d_mip::<true, false, true, true, true, ADDR_GENERAL>,
            (false, true, ADDR_REPEAT) => {
                sample_wave_2d_mip::<false, true, true, true, true, ADDR_REPEAT>
            }
            (false, true, ADDR_CLAMP) => {
                sample_wave_2d_mip::<false, true, true, true, true, ADDR_CLAMP>
            }
            (false, true, ADDR_CLAMP_BORDER) => {
                sample_wave_2d_mip::<false, true, true, true, true, ADDR_CLAMP_BORDER>
            }
            (false, true, _) => sample_wave_2d_mip::<false, true, true, true, true, ADDR_GENERAL>,
            (true, true, ADDR_REPEAT) => {
                sample_wave_2d_mip::<true, true, true, true, true, ADDR_REPEAT>
            }
            (true, true, ADDR_CLAMP) => {
                sample_wave_2d_mip::<true, true, true, true, true, ADDR_CLAMP>
            }
            (true, true, ADDR_CLAMP_BORDER) => {
                sample_wave_2d_mip::<true, true, true, true, true, ADDR_CLAMP_BORDER>
            }
            (true, true, _) => sample_wave_2d_mip::<true, true, true, true, true, ADDR_GENERAL>,
        };
    }
    macro_rules! dispatch {
        ($b:expr, $s:expr, $ml:expr, $mag:expr, $min:expr) => {
            if addr_mode == ADDR_CLAMP_BORDER {
                sample_wave_2d_mip::<$b, $s, $ml, $mag, $min, ADDR_CLAMP_BORDER>
            } else {
                sample_wave_2d_mip::<$b, $s, $ml, $mag, $min, ADDR_GENERAL>
            }
        };
    }
    match (bgra, srgb, mip_linear, mag_linear, min_linear) {
        (false, false, false, false, false) => dispatch!(false, false, false, false, false),
        (false, false, false, false, true) => dispatch!(false, false, false, false, true),
        (false, false, false, true, false) => dispatch!(false, false, false, true, false),
        (false, false, false, true, true) => dispatch!(false, false, false, true, true),
        (false, false, true, false, false) => dispatch!(false, false, true, false, false),
        (false, false, true, false, true) => dispatch!(false, false, true, false, true),
        (false, false, true, true, false) => dispatch!(false, false, true, true, false),
        (false, false, true, true, true) => dispatch!(false, false, true, true, true),
        (false, true, false, false, false) => dispatch!(false, true, false, false, false),
        (false, true, false, false, true) => dispatch!(false, true, false, false, true),
        (false, true, false, true, false) => dispatch!(false, true, false, true, false),
        (false, true, false, true, true) => dispatch!(false, true, false, true, true),
        (false, true, true, false, false) => dispatch!(false, true, true, false, false),
        (false, true, true, false, true) => dispatch!(false, true, true, false, true),
        (false, true, true, true, false) => dispatch!(false, true, true, true, false),
        (false, true, true, true, true) => dispatch!(false, true, true, true, true),
        (true, false, false, false, false) => dispatch!(true, false, false, false, false),
        (true, false, false, false, true) => dispatch!(true, false, false, false, true),
        (true, false, false, true, false) => dispatch!(true, false, false, true, false),
        (true, false, false, true, true) => dispatch!(true, false, false, true, true),
        (true, false, true, false, false) => dispatch!(true, false, true, false, false),
        (true, false, true, false, true) => dispatch!(true, false, true, false, true),
        (true, false, true, true, false) => dispatch!(true, false, true, true, false),
        (true, false, true, true, true) => dispatch!(true, false, true, true, true),
        (true, true, false, false, false) => dispatch!(true, true, false, false, false),
        (true, true, false, false, true) => dispatch!(true, true, false, false, true),
        (true, true, false, true, false) => dispatch!(true, true, false, true, false),
        (true, true, false, true, true) => dispatch!(true, true, false, true, true),
        (true, true, true, false, false) => dispatch!(true, true, true, false, false),
        (true, true, true, false, true) => dispatch!(true, true, true, false, true),
        (true, true, true, true, false) => dispatch!(true, true, true, true, false),
        (true, true, true, true, true) => dispatch!(true, true, true, true, true),
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn select_wave_neon_cube(
    bgra: bool,
    srgb: bool,
    mip_linear: bool,
    mag_linear: bool,
    min_linear: bool,
) -> crate::runtime::WaveSampleFn {
    use wave_neon::sample_wave_cube;
    match (bgra, srgb, mip_linear, mag_linear, min_linear) {
        (false, false, false, false, false) => sample_wave_cube::<false, false, false, false, false>,
        (false, false, false, true, true) => sample_wave_cube::<false, false, false, true, true>,
        (false, false, true, true, true) => sample_wave_cube::<false, false, true, true, true>,
        (false, true, false, true, true) => sample_wave_cube::<false, true, false, true, true>,
        (false, true, true, true, true) => sample_wave_cube::<false, true, true, true, true>,
        (true, false, false, true, true) => sample_wave_cube::<true, false, false, true, true>,
        (true, false, true, true, true) => sample_wave_cube::<true, false, true, true, true>,
        (true, true, false, true, true) => sample_wave_cube::<true, true, false, true, true>,
        (true, true, true, true, true) => sample_wave_cube::<true, true, true, true, true>,
        _ => vrooom_sample_wave_fallback,
    }
}

#[inline(always)]
fn store_soa_quad(out_rgba4: *mut f32, soa: &[[f32; 4]; 4]) {
    unsafe {
        core::ptr::copy_nonoverlapping(soa.as_ptr() as *const f32, out_rgba4, 16);
    }
}

#[inline(always)]
fn lerp_soa_quad(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4], t: f32) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for l in 0..4 {
            out[c][l] = a[c][l] + t * (b[c][l] - a[c][l]);
        }
    }
    out
}

/// Fast monomorphized 2D/Cube level fetch for `R8G8B8A8_UNORM` (`BGRA=false`) and
/// `B8G8R8A8_UNORM` (`BGRA=true`).
#[inline(always)]
unsafe fn sample_level_rgba8_fast<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    linear: bool,
) -> [f32; 4] {
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let abs_layer = (img.base_layer + layer) as u64;
    let base_off = abs_layer
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
    let base_ptr = img.ptr.add(base_off);
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    if SRGB {
        sample_rgba8_srgb_prepared::<BGRA>(
            base_ptr, mw, mh, stride, pow2_w, pow2_h, samp.address_u, samp.address_v, u, v, linear,
        )
    } else {
        sample_rgba8_prepared::<BGRA>(
            base_ptr, mw, mh, stride, pow2_w, pow2_h, samp.address_u, samp.address_v, u, v, linear,
        )
    }
}

/// Fast hoisted-mip anisotropic loop for 4-bpp linear RGBA8/BGRA8 (UNORM or sRGB) textures.
/// Resolves mip base pointers and strides ONCE per mip level instead of per anisotropic tap.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_mip_rgba8_aniso_loop<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    axis_u: f32,
    axis_v: f32,
    aniso_n: u32,
    linear: bool,
) -> [f32; 4] {
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let stride = img.mip_strides[abs_mip as usize] as usize;
    let abs_layer = (img.base_layer + layer) as u64;
    let base_off = abs_layer
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip as usize]) as usize;
    let base_ptr = img.ptr.add(base_off);
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let addr_u = samp.address_u;
    let addr_v = samp.address_v;

    if aniso_n <= 1 {
        return if SRGB {
            sample_rgba8_srgb_prepared::<BGRA>(
                base_ptr, mw, mh, stride, pow2_w, pow2_h, addr_u, addr_v, u, v, linear,
            )
        } else {
            sample_rgba8_prepared::<BGRA>(
                base_ptr, mw, mh, stride, pow2_w, pow2_h, addr_u, addr_v, u, v, linear,
            )
        };
    }

    let inv_n = 1.0 / (aniso_n as f32);
    let step_u = axis_u * inv_n;
    let step_v = axis_v * inv_n;
    let mut cur_u = u + (0.5 * inv_n - 0.5) * axis_u;
    let mut cur_v = v + (0.5 * inv_n - 0.5) * axis_v;
    let mut acc = [0.0f32; 4];
    for _ in 0..aniso_n {
        let s = if SRGB {
            sample_rgba8_srgb_prepared::<BGRA>(
                base_ptr, mw, mh, stride, pow2_w, pow2_h, addr_u, addr_v, cur_u, cur_v, linear,
            )
        } else {
            sample_rgba8_prepared::<BGRA>(
                base_ptr, mw, mh, stride, pow2_w, pow2_h, addr_u, addr_v, cur_u, cur_v, linear,
            )
        };
        acc[0] += s[0];
        acc[1] += s[1];
        acc[2] += s[2];
        acc[3] += s[3];
        cur_u += step_u;
        cur_v += step_v;
    }
    [
        acc[0] * inv_n,
        acc[1] * inv_n,
        acc[2] * inv_n,
        acc[3] * inv_n,
    ]
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_lane_rgba8_aniso_fast<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    layer: u32,
    u: f32,
    v: f32,
    axis_u: f32,
    axis_v: f32,
    aniso_n: u32,
    lod: f32,
    use_linear: bool,
    max_mip_idx: u32,
) -> [f32; 4] {
    if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
        let m = ((fast_ceil_i32(lod + 0.5) - 1).max(0) as u32).min(max_mip_idx);
        sample_mip_rgba8_aniso_loop::<BGRA, SRGB>(
            img, samp, m, layer, u, v, axis_u, axis_v, aniso_n, use_linear,
        )
    } else {
        let m0 = (fast_floor_i32(lod).max(0) as u32).min(max_mip_idx);
        let m1 = (m0 + 1).min(max_mip_idx);
        let frac = (lod - m0 as f32).clamp(0.0, 1.0);
        if m0 == m1 || frac <= 1e-5 {
            sample_mip_rgba8_aniso_loop::<BGRA, SRGB>(
                img, samp, m0, layer, u, v, axis_u, axis_v, aniso_n, use_linear,
            )
        } else {
            let c0 = sample_mip_rgba8_aniso_loop::<BGRA, SRGB>(
                img, samp, m0, layer, u, v, axis_u, axis_v, aniso_n, use_linear,
            );
            let c1 = sample_mip_rgba8_aniso_loop::<BGRA, SRGB>(
                img, samp, m1, layer, u, v, axis_u, axis_v, aniso_n, use_linear,
            );
            lerp4(c0, c1, frac)
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_quad_rgba8_aniso_level_soa<const BGRA: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: &[f32; 4],
    v: &[f32; 4],
    axis_u: f32,
    axis_v: f32,
    aniso_n: u32,
    linear: bool,
) -> [[f32; 4]; 4] {
    if aniso_n <= 1 {
        return sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, mip, layer, u, v, linear);
    }
    let inv_n = 1.0 / (aniso_n as f32);
    let step_u = axis_u * inv_n;
    let step_v = axis_v * inv_n;
    let start_off = 0.5 * inv_n - 0.5;
    let du0 = start_off * axis_u;
    let dv0 = start_off * axis_v;
    let mut cu = [u[0] + du0, u[1] + du0, u[2] + du0, u[3] + du0];
    let mut cv = [v[0] + dv0, v[1] + dv0, v[2] + dv0, v[3] + dv0];
    let mut acc = [[0.0f32; 4]; 4];
    for _ in 0..aniso_n {
        let tap = sample_quad_rgba8_level_soa::<BGRA, SRGB>(img, samp, mip, layer, &cu, &cv, linear);
        for c in 0..4 {
            acc[c][0] += tap[c][0];
            acc[c][1] += tap[c][1];
            acc[c][2] += tap[c][2];
            acc[c][3] += tap[c][3];
        }
        cu[0] += step_u;
        cu[1] += step_u;
        cu[2] += step_u;
        cu[3] += step_u;
        cv[0] += step_v;
        cv[1] += step_v;
        cv[2] += step_v;
        cv[3] += step_v;
    }
    for c in 0..4 {
        acc[c][0] *= inv_n;
        acc[c][1] *= inv_n;
        acc[c][2] *= inv_n;
        acc[c][3] *= inv_n;
    }
    acc
}

/// Fast wave sampler for anisotropic 2D RGBA8/BGRA8 (UNORM/sRGB) textures.
/// Uses quad-centered Vulkan §16.9.1 derivatives (1 `sqrt`/`log2` pair per 2×2 quad) and
/// runs the vectorized 4-lane AVX2/SSE2 `sample_quad_rgba8_level_soa` path across ALL quads
/// (both isotropic and 2×–16× anisotropic!).
pub unsafe extern "C" fn vrooom_sample_wave_rgba8_aniso<const BGRA: bool, const SRGB: bool>(
    req: *mut TexWaveRequest,
) {
    if kill_tex_enabled() {
        fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
        return;
    }
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_rgba(req, 0.0, 0.0, 0.0, 1.0);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    if img.ptr.is_null() {
        fill_wave_rgba(req, 0.0, 0.0, 0.0, 1.0);
        return;
    }
    let flags = r.flags;
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveAniso);
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let uniform_lod = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let base_w = mip_dim(img.width, img.base_mip) as f32;
    let base_h = mip_dim(img.height, img.base_mip) as f32;
    let inv_w = 1.0 / base_w.max(1.0);
    let inv_h = 1.0 / base_h.max(1.0);
    let max_mip_idx = img.mip_count.max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let max_aniso = samp.max_anisotropy.clamp(1.0, 16.0);
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;

    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    let mut qmask = r.active_quad_mask;
    for q in 0..n_quads {
        if (qmask & 1) != 0 {
            let base = q * 4;
            let u = [
                r.data[0][base],
                r.data[0][base + 1],
                r.data[0][base + 2],
                r.data[0][base + 3],
            ];
            let v = [
                r.data[1][base],
                r.data[1][base + 1],
                r.data[1][base + 2],
                r.data[1][base + 3],
            ];
            // Quad-centered derivatives: 2× sqrt + 1× log2 per 2×2 quad (4× less derivative math
            // and uniform aniso_n / mip across all 4 lanes -> full 4-lane AVX2 tap loop!).
            let dudx = ((u[1] - u[0]) + (u[3] - u[2])) * (0.5 * base_w);
            let dvdx = ((v[1] - v[0]) + (v[3] - v[2])) * (0.5 * base_h);
            let dudy = ((u[2] - u[0]) + (u[3] - u[1])) * (0.5 * base_w);
            let dvdy = ((v[2] - v[0]) + (v[3] - v[1])) * (0.5 * base_h);

            let px = (dudx * dudx + dvdx * dvdx).sqrt();
            let py = (dudy * dudy + dvdy * dvdy).sqrt();
            let p_max = px.max(py);
            let p_min = px.min(py);
            let eta = if p_min <= 1e-20 {
                if p_max <= 1e-20 { 1.0 } else { max_aniso }
            } else {
                (p_max / p_min).min(max_aniso)
            };
            let n = (fast_ceil_i32(eta).max(1) as u32).min(16);
            let (ax_u, ax_v) = if n > 1 {
                if px >= py {
                    (dudx * inv_w, dvdx * inv_h)
                } else {
                    (dudy * inv_w, dvdy * inv_h)
                }
            } else {
                (0.0, 0.0)
            };
            let rho = p_max / eta.max(1.0);
            let base_lambda = if rho <= 1e-20 { 0.0 } else { fast_log2_f32(rho) };

            if !has_bias || uniform_lod {
                let bias = if has_bias { r.lod_offset } else { 0.0 };
                let lambda_prime = (base_lambda + samp.mip_lod_bias + bias).clamp(samp_min_lod, samp_max_lod);
                let use_linear = if lambda_prime <= 0.0 { mag_lin } else { min_lin };
                let lod = lambda_prime.clamp(0.0, max_mip_f);
                let q_soa = if max_mip_idx == 0 || !mip_lin {
                    let m = ((fast_ceil_i32(lod + 0.5) - 1).max(0) as u32).min(max_mip_idx);
                    sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                        img, samp, m, 0, &u, &v, ax_u, ax_v, n, use_linear,
                    )
                } else {
                    let m0 = (fast_floor_i32(lod).max(0) as u32).min(max_mip_idx);
                    let m1 = (m0 + 1).min(max_mip_idx);
                    let frac = (lod - m0 as f32).clamp(0.0, 1.0);
                    if m0 == m1 || frac <= 1e-5 {
                        sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                            img, samp, m0, 0, &u, &v, ax_u, ax_v, n, use_linear,
                        )
                    } else {
                        let c0 = sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                            img, samp, m0, 0, &u, &v, ax_u, ax_v, n, use_linear,
                        );
                        let c1 = sample_quad_rgba8_aniso_level_soa::<BGRA, SRGB>(
                            img, samp, m1, 0, &u, &v, ax_u, ax_v, n, use_linear,
                        );
                        lerp_soa_quad(&c0, &c1, frac)
                    }
                };
                for c in 0..4 {
                    r.data[c][base] = q_soa[c][0];
                    r.data[c][base + 1] = q_soa[c][1];
                    r.data[c][base + 2] = q_soa[c][2];
                    r.data[c][base + 3] = q_soa[c][3];
                }
            } else {
                for l in 0..4 {
                    let lambda_prime = (base_lambda + samp.mip_lod_bias + r.data[3][base + l])
                        .clamp(samp_min_lod, samp_max_lod);
                    let use_linear = if lambda_prime <= 0.0 { mag_lin } else { min_lin };
                    let lod = lambda_prime.clamp(0.0, max_mip_f);
                    let rgba = sample_lane_rgba8_aniso_fast::<BGRA, SRGB>(
                        img, samp, 0, u[l], v[l], ax_u, ax_v, n, lod, use_linear, max_mip_idx,
                    );
                    r.data[0][base + l] = rgba[0];
                    r.data[1][base + l] = rgba[1];
                    r.data[2][base + l] = rgba[2];
                    r.data[3][base + l] = rgba[3];
                }
            }
        }
        qmask >>= 1;
    }
}

pub(crate) fn select_wave_rgba8_aniso(bgra: bool, srgb: bool) -> crate::runtime::WaveSampleFn {
    match (bgra, srgb) {
        (false, false) => vrooom_sample_wave_rgba8_aniso::<false, false>,
        (true, false) => vrooom_sample_wave_rgba8_aniso::<true, false>,
        (false, true) => vrooom_sample_wave_rgba8_aniso::<false, true>,
        (true, true) => vrooom_sample_wave_rgba8_aniso::<true, true>,
    }
}

/// Fast 4-lane (2x2 quad) compressed 8-bit block-cached mip level sampler for
/// ASTC LDR sRGB (`<= 8x8`, `IS_ASTC=true, SRGB=true`) and ETC2 8-bit (`IS_ASTC=false`,
/// both UNORM & SRGB). Caches `(cur_bx, cur_by, cur_blk)` across all 4 lanes / 16 bilinear
/// corners of the quad so same-block quads perform only 1 thread-local block lookup.
#[inline(always)]
unsafe fn sample_quad_compressed_8bit_soa<const IS_ASTC: bool, const SRGB: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u4: &[f32; 4],
    v4: &[f32; 4],
    linear: bool,
) -> [[f32; 4]; 4] {
    const INV255: f32 = 1.0 / 255.0;
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32) as usize;
    let mw = mip_dim(img.width, abs_mip as u32) as i32;
    let mh = mip_dim(img.height, abs_mip as u32) as i32;
    let bw = (img.block_w as u32).max(1);
    let bh = (img.block_h as u32).max(1);
    let stride = img.mip_strides[abs_mip] as usize;
    let block_bytes = img.bpp as usize;
    let blocks_x = (mw as u32).div_ceil(bw) as u64;
    let blocks_y = (mh as u32).div_ceil(bh) as u64;
    let base_off = ((img.base_layer + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip]);
    let plane_end = if blocks_x > 0 && blocks_y > 0 {
        base_off
            .saturating_add((blocks_y - 1).saturating_mul(stride as u64))
            .saturating_add(blocks_x.saturating_mul(block_bytes as u64))
    } else {
        base_off
    };
    if plane_end > img.size || img.ptr.is_null() {
        return [[0.0; 4], [0.0; 4], [0.0; 4], [1.0; 4]];
    }
    let base_ptr = img.ptr.add(base_off as usize);
    let fmt = img.format;
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let addr_u = samp.address_u;
    let addr_v = samp.address_v;
    let mw_f = mw as f32;
    let mh_f = mh as f32;

    // Tiny per-quad last-block pointer cache (safe: we read the u32 immediately before any next miss).
    let mut cur_bx = u32::MAX;
    let mut cur_by = u32::MAX;
    let mut cur_blk: *const u32 = core::ptr::null();

    let mut fetch_px = |x: i32, y: i32| -> u32 {
        let xu = x as u32;
        let yu = y as u32;
        let (bx, lx) = if IS_ASTC && bw == 8 {
            (xu >> 3, xu & 7)
        } else if !IS_ASTC || bw == 4 {
            (xu >> 2, xu & 3)
        } else {
            (xu / bw, xu % bw)
        };
        let (by, ly) = if IS_ASTC && bh == 8 {
            (yu >> 3, yu & 7)
        } else if !IS_ASTC || bh == 4 {
            (yu >> 2, yu & 3)
        } else {
            (yu / bh, yu % bh)
        };
        if bx != cur_bx || by != cur_by {
            let bptr = base_ptr.add((by as usize) * stride + (bx as usize) * block_bytes);
            cur_blk = if IS_ASTC {
                crate::astc::get_astc_srgb_le8_block(fmt, bptr)
            } else {
                crate::etc2::get_etc2_8bit_block(fmt, bptr)
            };
            cur_bx = bx;
            cur_by = by;
        }
        *cur_blk.add((ly * bw + lx) as usize)
    };

    let mut out = [[0.0f32; 4]; 4];
    if !linear {
        for l in 0..4 {
            let x = wrap_fast_2d(fast_floor_i32(u4[l] * mw_f), mw, pow2_w, addr_u);
            let y = wrap_fast_2d(fast_floor_i32(v4[l] * mh_f), mh, pow2_h, addr_v);
            let p = fetch_px(x, y);
            let r = (p & 0xFF) as usize;
            let g = ((p >> 8) & 0xFF) as usize;
            let b = ((p >> 16) & 0xFF) as usize;
            let a = (p >> 24) as f32 * INV255;
            if SRGB {
                out[0][l] = SRGB_TO_LINEAR_TABLE[r];
                out[1][l] = SRGB_TO_LINEAR_TABLE[g];
                out[2][l] = SRGB_TO_LINEAR_TABLE[b];
            } else {
                out[0][l] = r as f32 * INV255;
                out[1][l] = g as f32 * INV255;
                out[2][l] = b as f32 * INV255;
            }
            out[3][l] = a;
        }
        return out;
    }

    for l in 0..4 {
        let su = u4[l] * mw_f - 0.5;
        let sv = v4[l] * mh_f - 0.5;
        let x0_raw = fast_floor_i32(su);
        let y0_raw = fast_floor_i32(sv);
        let fx = su - (x0_raw as f32);
        let fy = sv - (y0_raw as f32);
        let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, addr_u);
        let x1 = wrap_fast_2d(x0_raw + 1, mw, pow2_w, addr_u);
        let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, addr_v);
        let y1 = wrap_fast_2d(y0_raw + 1, mh, pow2_h, addr_v);

        let p00 = fetch_px(x0, y0);
        let p10 = fetch_px(x1, y0);
        let p01 = fetch_px(x0, y1);
        let p11 = fetch_px(x1, y1);

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;

        if SRGB {
            out[0][l] = SRGB_TO_LINEAR_TABLE[(p00 & 0xFF) as usize] * w00
                + SRGB_TO_LINEAR_TABLE[(p10 & 0xFF) as usize] * w10
                + SRGB_TO_LINEAR_TABLE[(p01 & 0xFF) as usize] * w01
                + SRGB_TO_LINEAR_TABLE[(p11 & 0xFF) as usize] * w11;
            out[1][l] = SRGB_TO_LINEAR_TABLE[((p00 >> 8) & 0xFF) as usize] * w00
                + SRGB_TO_LINEAR_TABLE[((p10 >> 8) & 0xFF) as usize] * w10
                + SRGB_TO_LINEAR_TABLE[((p01 >> 8) & 0xFF) as usize] * w01
                + SRGB_TO_LINEAR_TABLE[((p11 >> 8) & 0xFF) as usize] * w11;
            out[2][l] = SRGB_TO_LINEAR_TABLE[((p00 >> 16) & 0xFF) as usize] * w00
                + SRGB_TO_LINEAR_TABLE[((p10 >> 16) & 0xFF) as usize] * w10
                + SRGB_TO_LINEAR_TABLE[((p01 >> 16) & 0xFF) as usize] * w01
                + SRGB_TO_LINEAR_TABLE[((p11 >> 16) & 0xFF) as usize] * w11;
            out[3][l] = ((p00 >> 24) as f32 * w00
                + (p10 >> 24) as f32 * w10
                + (p01 >> 24) as f32 * w01
                + (p11 >> 24) as f32 * w11)
                * INV255;
        } else {
            out[0][l] = ((p00 & 0xFF) as f32 * w00
                + (p10 & 0xFF) as f32 * w10
                + (p01 & 0xFF) as f32 * w01
                + (p11 & 0xFF) as f32 * w11)
                * INV255;
            out[1][l] = (((p00 >> 8) & 0xFF) as f32 * w00
                + ((p10 >> 8) & 0xFF) as f32 * w10
                + ((p01 >> 8) & 0xFF) as f32 * w01
                + ((p11 >> 8) & 0xFF) as f32 * w11)
                * INV255;
            out[2][l] = (((p00 >> 16) & 0xFF) as f32 * w00
                + ((p10 >> 16) & 0xFF) as f32 * w10
                + ((p01 >> 16) & 0xFF) as f32 * w01
                + ((p11 >> 16) & 0xFF) as f32 * w11)
                * INV255;
            out[3][l] = ((p00 >> 24) as f32 * w00
                + (p10 >> 24) as f32 * w10
                + (p01 >> 24) as f32 * w01
                + (p11 >> 24) as f32 * w11)
                * INV255;
        }
    }
    out
}

/// Fast wave sampler for 2D compressed ASTC sRGB (`<= 8x8`) and ETC2 8-bit textures.
pub unsafe extern "C" fn vrooom_sample_wave_compressed_8bit<const IS_ASTC: bool, const SRGB: bool>(
    req: *mut TexWaveRequest,
) {
    if kill_tex_enabled() {
        fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
        return;
    }
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_rgba(req, 0.0, 0.0, 0.0, 1.0);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    if img.ptr.is_null() {
        fill_wave_rgba(req, 0.0, 0.0, 0.0, 1.0);
        return;
    }
    let flags = r.flags;
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveCompressed);
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let uniform_lod = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let base_w = mip_dim(img.width, img.base_mip) as f32;
    let base_h = mip_dim(img.height, img.base_mip) as f32;
    let max_mip_idx = img.mip_count.max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;

    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    let mut qmask = r.active_quad_mask;
    for q in 0..n_quads {
        if (qmask & 1) != 0 {
            let base = q * 4;
            let u = [
                r.data[0][base],
                r.data[0][base + 1],
                r.data[0][base + 2],
                r.data[0][base + 3],
            ];
            let v = [
                r.data[1][base],
                r.data[1][base + 1],
                r.data[1][base + 2],
                r.data[1][base + 3],
            ];
            let (lod, use_linear) = if max_mip_idx == 0 && mag_lin == min_lin && !has_bias {
                (0.0f32, mag_lin)
            } else {
                let dudx = (u[1] - u[0]) * base_w;
                let dvdx = (v[1] - v[0]) * base_h;
                let dudy = (u[2] - u[0]) * base_w;
                let dvdy = (v[2] - v[0]) * base_h;
                let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
                let base_lambda = if rho_sq <= 1e-20 {
                    0.0
                } else {
                    0.5 * fast_log2_f32(rho_sq)
                };
                let bias = if has_bias {
                    if uniform_lod { r.lod_offset } else { r.data[3][base] }
                } else {
                    0.0
                };
                let lambda_prime = (base_lambda + samp.mip_lod_bias + bias).clamp(samp_min_lod, samp_max_lod);
                (lambda_prime.clamp(0.0, max_mip_f), if lambda_prime <= 0.0 { mag_lin } else { min_lin })
            };
            let q_soa = if max_mip_idx == 0 || !mip_lin {
                let m = ((lod + 0.5) as u32).min(max_mip_idx);
                sample_quad_compressed_8bit_soa::<IS_ASTC, SRGB>(img, samp, m, 0, &u, &v, use_linear)
            } else {
                let m0 = (lod as u32).min(max_mip_idx);
                let m1 = (m0 + 1).min(max_mip_idx);
                let frac = (lod - m0 as f32).clamp(0.0, 1.0);
                if m0 == m1 || frac <= 1e-5 {
                    sample_quad_compressed_8bit_soa::<IS_ASTC, SRGB>(
                        img, samp, m0, 0, &u, &v, use_linear,
                    )
                } else {
                    let c0 = sample_quad_compressed_8bit_soa::<IS_ASTC, SRGB>(
                        img, samp, m0, 0, &u, &v, use_linear,
                    );
                    let c1 = sample_quad_compressed_8bit_soa::<IS_ASTC, SRGB>(
                        img, samp, m1, 0, &u, &v, use_linear,
                    );
                    lerp_soa_quad(&c0, &c1, frac)
                }
            };
            for c in 0..4 {
                r.data[c][base] = q_soa[c][0];
                r.data[c][base + 1] = q_soa[c][1];
                r.data[c][base + 2] = q_soa[c][2];
                r.data[c][base + 3] = q_soa[c][3];
            }
        }
        qmask >>= 1;
    }
}

/// Fast 4-lane (2x2 quad) ASTC LDR UNORM block-cached mip level sampler.
#[inline(always)]
unsafe fn sample_quad_astc_unorm_soa(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u4: &[f32; 4],
    v4: &[f32; 4],
    linear: bool,
) -> [[f32; 4]; 4] {
    const INV65536: f32 = 1.0 / 65536.0;
    #[inline(always)]
    fn u16_to_unorm(c: u16) -> f32 {
        if c == 65535 { 1.0 } else { c as f32 * INV65536 }
    }
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32) as usize;
    let mw = mip_dim(img.width, abs_mip as u32) as i32;
    let mh = mip_dim(img.height, abs_mip as u32) as i32;
    let bw = (img.block_w as u32).max(1);
    let bh = (img.block_h as u32).max(1);
    let stride = img.mip_strides[abs_mip] as usize;
    let block_bytes = img.bpp as usize;
    let blocks_x = (mw as u32).div_ceil(bw) as u64;
    let blocks_y = (mh as u32).div_ceil(bh) as u64;
    let base_off = ((img.base_layer + layer) as u64)
        .saturating_mul(img.layer_stride)
        .saturating_add(img.mip_offsets[abs_mip]);
    let plane_end = if blocks_x > 0 && blocks_y > 0 {
        base_off
            .saturating_add((blocks_y - 1).saturating_mul(stride as u64))
            .saturating_add(blocks_x.saturating_mul(block_bytes as u64))
    } else {
        base_off
    };
    if plane_end > img.size || img.ptr.is_null() {
        return [[0.0; 4], [0.0; 4], [0.0; 4], [1.0; 4]];
    }
    let base_ptr = img.ptr.add(base_off as usize);
    let fmt = img.format;
    let pow2_w = (mw & (mw - 1)) == 0;
    let pow2_h = (mh & (mh - 1)) == 0;
    let addr_u = samp.address_u;
    let addr_v = samp.address_v;
    let mw_f = mw as f32;
    let mh_f = mh as f32;

    let mut cur_bx = u32::MAX;
    let mut cur_by = u32::MAX;
    let mut cur_blk: *const [u16; 4] = core::ptr::null();

    let mut fetch_px = |x: i32, y: i32| -> [u16; 4] {
        let xu = x as u32;
        let yu = y as u32;
        let (bx, lx) = if bw == 8 {
            (xu >> 3, xu & 7)
        } else if bw == 4 {
            (xu >> 2, xu & 3)
        } else {
            (xu / bw, xu % bw)
        };
        let (by, ly) = if bh == 8 {
            (yu >> 3, yu & 7)
        } else if bh == 4 {
            (yu >> 2, yu & 3)
        } else {
            (yu / bh, yu % bh)
        };
        if bx != cur_bx || by != cur_by {
            let bptr = base_ptr.add((by as usize) * stride + (bx as usize) * block_bytes);
            cur_blk = crate::astc::get_astc_gen16_block(fmt, bptr);
            cur_bx = bx;
            cur_by = by;
        }
        *cur_blk.add((ly * bw + lx) as usize)
    };

    let mut out = [[0.0f32; 4]; 4];
    if !linear {
        for l in 0..4 {
            let x = wrap_fast_2d(fast_floor_i32(u4[l] * mw_f), mw, pow2_w, addr_u);
            let y = wrap_fast_2d(fast_floor_i32(v4[l] * mh_f), mh, pow2_h, addr_v);
            let p = fetch_px(x, y);
            out[0][l] = u16_to_unorm(p[0]);
            out[1][l] = u16_to_unorm(p[1]);
            out[2][l] = u16_to_unorm(p[2]);
            out[3][l] = u16_to_unorm(p[3]);
        }
        return out;
    }

    for l in 0..4 {
        let su = u4[l] * mw_f - 0.5;
        let sv = v4[l] * mh_f - 0.5;
        let x0_raw = fast_floor_i32(su);
        let y0_raw = fast_floor_i32(sv);
        let fx = su - (x0_raw as f32);
        let fy = sv - (y0_raw as f32);
        let x0 = wrap_fast_2d(x0_raw, mw, pow2_w, addr_u);
        let x1 = wrap_fast_2d(x0_raw + 1, mw, pow2_w, addr_u);
        let y0 = wrap_fast_2d(y0_raw, mh, pow2_h, addr_v);
        let y1 = wrap_fast_2d(y0_raw + 1, mh, pow2_h, addr_v);

        let p00 = fetch_px(x0, y0);
        let p10 = fetch_px(x1, y0);
        let p01 = fetch_px(x0, y1);
        let p11 = fetch_px(x1, y1);

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        for c in 0..4 {
            out[c][l] = u16_to_unorm(p00[c]) * w00
                + u16_to_unorm(p10[c]) * w10
                + u16_to_unorm(p01[c]) * w01
                + u16_to_unorm(p11[c]) * w11;
        }
    }
    out
}

/// Fast wave sampler for 2D compressed ASTC UNORM textures (`4x4`..=`12x12`).
pub unsafe extern "C" fn vrooom_sample_wave_astc_unorm(req: *mut TexWaveRequest) {
    if kill_tex_enabled() {
        fill_wave_rgba(req, 0.5, 0.5, 0.5, 1.0);
        return;
    }
    let r = &mut *req;
    if r.img.is_null() || r.samp.is_null() {
        fill_wave_rgba(req, 0.0, 0.0, 0.0, 1.0);
        return;
    }
    let img = &*r.img;
    let samp = &*r.samp;
    if img.ptr.is_null() {
        fill_wave_rgba(req, 0.0, 0.0, 0.0, 1.0);
        return;
    }
    let flags = r.flags;
    crate::hist::record_wave_sample(req, crate::hist::SamplePath::WaveCompressed);
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let uniform_lod = (flags & SAMPLE_FLAG_UNIFORM_LOD_OFFSET) != 0;
    let base_w = mip_dim(img.width, img.base_mip) as f32;
    let base_h = mip_dim(img.height, img.base_mip) as f32;
    let max_mip_idx = img.mip_count.max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);
    let mag_lin = samp.mag_filter == VK_FILTER_LINEAR;
    let min_lin = samp.min_filter == VK_FILTER_LINEAR;
    let mip_lin = samp.mipmap_mode == VK_SAMPLER_MIPMAP_MODE_LINEAR;

    let n_quads = ((r.lane_count as usize).min(64)) >> 2;
    let mut qmask = r.active_quad_mask;
    for q in 0..n_quads {
        if (qmask & 1) != 0 {
            let base = q * 4;
            let u = [
                r.data[0][base],
                r.data[0][base + 1],
                r.data[0][base + 2],
                r.data[0][base + 3],
            ];
            let v = [
                r.data[1][base],
                r.data[1][base + 1],
                r.data[1][base + 2],
                r.data[1][base + 3],
            ];
            let (lod, use_linear) = if max_mip_idx == 0 && mag_lin == min_lin && !has_bias {
                (0.0f32, mag_lin)
            } else {
                let dudx = (u[1] - u[0]) * base_w;
                let dvdx = (v[1] - v[0]) * base_h;
                let dudy = (u[2] - u[0]) * base_w;
                let dvdy = (v[2] - v[0]) * base_h;
                let rho_sq = (dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy);
                let base_lambda = if rho_sq <= 1e-20 {
                    0.0
                } else {
                    0.5 * fast_log2_f32(rho_sq)
                };
                let bias = if has_bias {
                    if uniform_lod { r.lod_offset } else { r.data[3][base] }
                } else {
                    0.0
                };
                let lambda_prime = (base_lambda + samp.mip_lod_bias + bias).clamp(samp_min_lod, samp_max_lod);
                (lambda_prime.clamp(0.0, max_mip_f), if lambda_prime <= 0.0 { mag_lin } else { min_lin })
            };
            let q_soa = if max_mip_idx == 0 || !mip_lin {
                let m = ((lod + 0.5) as u32).min(max_mip_idx);
                sample_quad_astc_unorm_soa(img, samp, m, 0, &u, &v, use_linear)
            } else {
                let m0 = (lod as u32).min(max_mip_idx);
                let m1 = (m0 + 1).min(max_mip_idx);
                let frac = (lod - m0 as f32).clamp(0.0, 1.0);
                if m0 == m1 || frac <= 1e-5 {
                    sample_quad_astc_unorm_soa(img, samp, m0, 0, &u, &v, use_linear)
                } else {
                    let c0 = sample_quad_astc_unorm_soa(img, samp, m0, 0, &u, &v, use_linear);
                    let c1 = sample_quad_astc_unorm_soa(img, samp, m1, 0, &u, &v, use_linear);
                    lerp_soa_quad(&c0, &c1, frac)
                }
            };
            for c in 0..4 {
                r.data[c][base] = q_soa[c][0];
                r.data[c][base + 1] = q_soa[c][1];
                r.data[c][base + 2] = q_soa[c][2];
                r.data[c][base + 3] = q_soa[c][3];
            }
        }
        qmask >>= 1;
    }
}

pub(crate) fn select_wave_compressed_8bit(is_astc: bool, srgb: bool) -> crate::runtime::WaveSampleFn {
    match (is_astc, srgb) {
        (true, true) => vrooom_sample_wave_compressed_8bit::<true, true>,
        (true, false) => vrooom_sample_wave_astc_unorm,
        (false, false) => vrooom_sample_wave_compressed_8bit::<false, false>,
        (false, true) => vrooom_sample_wave_compressed_8bit::<false, true>,
    }
}

#[inline]
fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
        a[3] + t * (b[3] - a[3]),
    ]
}

/// One lane of `sample_level_2d` for the common linear-layout formats, with the texels decoded and
/// blended as vectors. None: only the general path does this image or sampler.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_level_2d_f16c(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    ox: i32,
    oy: i32,
    linear: bool,
) -> Option<[f32; 4]> {
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn decode(p: *const u8, format: u32) -> __m128 {
        let unorm8 = |raw: u32| {
            let i = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw as i32));
            _mm_mul_ps(_mm_cvtepi32_ps(i), _mm_set1_ps(1.0 / 255.0))
        };
        let half = |raw: __m128i| _mm_cvtph_ps(raw);
        let ones = _mm_set_ps(1.0, 0.0, 0.0, 0.0);
        match format {
            VK_FORMAT_B8G8R8A8_UNORM => {
                let c = unorm8(core::ptr::read_unaligned(p as *const u32));
                _mm_shuffle_ps::<0b11_00_01_10>(c, c)
            }
            VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                unorm8(core::ptr::read_unaligned(p as *const u32))
            }
            VK_FORMAT_R8_UNORM => _mm_blend_ps::<0b1000>(unorm8(*p as u32), ones),
            VK_FORMAT_R8G8_UNORM => {
                let raw = core::ptr::read_unaligned(p as *const u16);
                _mm_blend_ps::<0b1000>(unorm8(raw as u32), ones)
            }
            VK_FORMAT_R16_SFLOAT => {
                let raw = core::ptr::read_unaligned(p as *const u16);
                _mm_blend_ps::<0b1000>(half(_mm_cvtsi32_si128(raw as i32)), ones)
            }
            VK_FORMAT_R16G16_SFLOAT => {
                let raw = core::ptr::read_unaligned(p as *const i32);
                _mm_blend_ps::<0b1000>(half(_mm_cvtsi32_si128(raw)), ones)
            }
            // VK_FORMAT_R16G16B16A16_SFLOAT, the last the caller lets through
            _ => half(_mm_loadl_epi64(p as *const __m128i)),
        }
    }

    let bpp = match img.format {
        VK_FORMAT_R8_UNORM => 1usize,
        VK_FORMAT_R8G8_UNORM | VK_FORMAT_R16_SFLOAT => 2,
        VK_FORMAT_B8G8R8A8_UNORM
        | VK_FORMAT_R8G8B8A8_UNORM
        | VK_FORMAT_A8B8G8R8_UNORM_PACK32
        | VK_FORMAT_R16G16_SFLOAT => 4,
        VK_FORMAT_R16G16B16A16_SFLOAT => 8,
        _ => return None,
    };
    if img.layout_kind != IMG_LAYOUT_LINEAR
        || (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) != 0
        || img.samples > 1
        || img.view_type == VIEW_TYPE_BUFFER
        || img.bpp as usize != bpp
    {
        return None;
    }
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    // The level's last texel in bounds (and no null image) bounds every other.
    texel_byte_offset(img, mip, layer, mw - 1, mh - 1, 0)?;
    let base = img.ptr.add(texel_byte_offset(img, mip, layer, 0, 0, 0)?);
    let stride = img.mip_strides[abs_mip as usize] as usize;

    let (fu, fv) = if samp.unnormalized != 0 {
        (u + ox as f32, v + oy as f32)
    } else {
        (u * (mw as f32) + ox as f32, v * (mh as f32) + oy as f32)
    };
    // The border color comes swizzled already, so it can only be blended with unswizzled texels.
    let identity = is_identity_swizzle(img.swizzle);
    let texel = |x: Option<i32>, y: Option<i32>| -> Option<__m128> {
        match (x, y) {
            (Some(x), Some(y)) => {
                Some(decode(base.add(y as usize * stride + x as usize * bpp), img.format))
            }
            _ if identity => {
                let c = border_color_for_image(img, samp);
                Some(_mm_loadu_ps(c.as_ptr()))
            }
            _ => None,
        }
    };
    let c = if linear {
        let su = fu - 0.5;
        let sv = fv - 0.5;
        let flu = _mm_cvtss_f32(_mm_floor_ps(_mm_set_ss(su)));
        let flv = _mm_cvtss_f32(_mm_floor_ps(_mm_set_ss(sv)));
        let (x0, y0) = (flu as i32, flv as i32);
        let fx = _mm_set1_ps(su - x0 as f32);
        let fy = _mm_set1_ps(sv - y0 as f32);
        let xa = wrap_texel_coord(x0, mw, samp.address_u);
        let xb = wrap_texel_coord(x0.wrapping_add(1), mw, samp.address_u);
        let ya = wrap_texel_coord(y0, mh, samp.address_v);
        let yb = wrap_texel_coord(y0.wrapping_add(1), mh, samp.address_v);
        let (c00, c10) = (texel(xa, ya)?, texel(xb, ya)?);
        let (c01, c11) = (texel(xa, yb)?, texel(xb, yb)?);
        let top = _mm_fmadd_ps(fx, _mm_sub_ps(c10, c00), c00);
        let bot = _mm_fmadd_ps(fx, _mm_sub_ps(c11, c01), c01);
        _mm_fmadd_ps(fy, _mm_sub_ps(bot, top), top)
    } else {
        let flu = _mm_cvtss_f32(_mm_floor_ps(_mm_set_ss(fu)));
        let flv = _mm_cvtss_f32(_mm_floor_ps(_mm_set_ss(fv)));
        texel(
            wrap_texel_coord(flu as i32, mw, samp.address_u),
            wrap_texel_coord(flv as i32, mh, samp.address_v),
        )?
    };
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), c);
    Some(apply_swizzle(out, img.swizzle, false))
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_level_2d(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    ox: i32,
    oy: i32,
    linear: bool,
    dref: Option<f32>,
    is_1d: bool,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if dref.is_none() && !is_1d && has_avx2_fma_f16c() {
        if let Some(c) = sample_level_2d_f16c(img, samp, mip, layer, u, v, ox, oy, linear) {
            return c;
        }
    }
    sample_level_2d_general(img, samp, mip, layer, u, v, ox, oy, linear, dref, is_1d)
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_level_2d_general(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    ox: i32,
    oy: i32,
    linear: bool,
    dref: Option<f32>,
    is_1d: bool,
) -> [f32; 4] {
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = if is_1d {
        1
    } else {
        mip_dim(img.height, abs_mip) as i32
    };
    let (fu, fv) = if samp.unnormalized != 0 {
        (u + ox as f32, if is_1d { 0.5 } else { v + oy as f32 })
    } else {
        (
            u * (mw as f32) + ox as f32,
            if is_1d {
                0.5
            } else {
                v * (mh as f32) + oy as f32
            },
        )
    };

    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);
    let fetch_one = |ix: i32, iy: i32| -> [f32; 4] {
        let wx = wrap_texel_coord(ix, mw, samp.address_u);
        let wy = if is_1d {
            Some(0)
        } else {
            wrap_texel_coord(iy, mh, samp.address_v)
        };
        let c = match (wx, wy) {
            (Some(x), Some(y)) => read_texel_with_fn(img, read_fn, is_int, mip, layer, x, y, 0),
            _ => border_color_for_image(img, samp),
        };
        if let Some(ref_z) = dref {
            let cmp = if samp.compare_enable != 0 {
                compare_f32(samp.compare_op, ref_z, c[0])
            } else {
                compare_f32(3, ref_z, c[0])
            };
            [cmp, cmp, cmp, cmp]
        } else {
            c
        }
    };

    if !linear {
        let ix = fu.floor() as i32;
        let iy = fv.floor() as i32;
        return fetch_one(ix, iy);
    }

    if is_1d {
        let su = fu - 0.5;
        let x0 = su.floor() as i32;
        let fx = su - (x0 as f32);
        return lerp4(fetch_one(x0, 0), fetch_one(x0 + 1, 0), fx);
    }

    let su = fu - 0.5;
    let sv = fv - 0.5;
    let x0 = su.floor() as i32;
    let y0 = sv.floor() as i32;
    let fx = su - (x0 as f32);
    let fy = sv - (y0 as f32);

    let top = lerp4(fetch_one(x0, y0), fetch_one(x0 + 1, y0), fx);
    let bot = lerp4(fetch_one(x0, y0 + 1), fetch_one(x0 + 1, y0 + 1), fx);
    lerp4(top, bot, fy)
}

/// Vulkan §16.9.2 seamless cube map / cube-array level sampler supporting all formats,
/// depth-compare (`dref`), cross-face edge adjacency, and 3-tap corner averaging.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_level_cube_seamless(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    layer: u32,
    u: f32,
    v: f32,
    linear: bool,
    dref: Option<f32>,
) -> [f32; 4] {
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let size = mip_dim(img.width, abs_mip).min(mip_dim(img.height, abs_mip)) as i32;
    let fu = u * (size as f32);
    let fv = v * (size as f32);

    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);
    let max_layer = img.layer_count.max(1) - 1;
    let face = layer % 6;
    let cube_base_layer = layer - face;

    let fetch_face_xy = |f_idx: u32, x: i32, y: i32| -> [f32; 4] {
        let lyr = (cube_base_layer + f_idx).min(max_layer);
        let c = read_texel_with_fn(img, read_fn, is_int, mip, lyr, x, y, 0);
        if let Some(ref_z) = dref {
            let cmp = if samp.compare_enable != 0 {
                compare_f32(samp.compare_op, ref_z, c[0])
            } else {
                compare_f32(3, ref_z, c[0])
            };
            [cmp, cmp, cmp, cmp]
        } else {
            c
        }
    };

    if !linear {
        let ix = (fu.floor() as i32).clamp(0, size - 1);
        let iy = (fv.floor() as i32).clamp(0, size - 1);
        return fetch_face_xy(face, ix, iy);
    }

    let su = fu - 0.5;
    let sv = fv - 0.5;
    let x0 = su.floor() as i32;
    let y0 = sv.floor() as i32;
    let fx = su - (x0 as f32);
    let fy = sv - (y0 as f32);

    // Fast interior path: all 4 bilinear taps lie on `face`.
    if x0 >= 0 && x0 + 1 < size && y0 >= 0 && y0 + 1 < size {
        let c00 = fetch_face_xy(face, x0, y0);
        let c10 = fetch_face_xy(face, x0 + 1, y0);
        let c01 = fetch_face_xy(face, x0, y0 + 1);
        let c11 = fetch_face_xy(face, x0 + 1, y0 + 1);
        return lerp4(lerp4(c00, c10, fx), lerp4(c01, c11, fx), fy);
    }

    let coords = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
    let mut taps = [[0.0f32; 4]; 4];
    let mut corner_idx = usize::MAX;
    for (i, &(ix, iy)) in coords.iter().enumerate() {
        if let Some((rf, rx, ry)) = remap_cube_edge_coords(face, ix, iy, size) {
            taps[i] = fetch_face_xy(rf, rx, ry);
        } else {
            corner_idx = i;
        }
    }
    if corner_idx < 4 {
        let mut sum = [0.0f32; 4];
        for (i, t) in taps.iter().enumerate() {
            if i != corner_idx {
                sum[0] += t[0];
                sum[1] += t[1];
                sum[2] += t[2];
                sum[3] += t[3];
            }
        }
        const INV3: f32 = 1.0 / 3.0;
        taps[corner_idx] = [sum[0] * INV3, sum[1] * INV3, sum[2] * INV3, sum[3] * INV3];
    }
    lerp4(lerp4(taps[0], taps[1], fx), lerp4(taps[2], taps[3], fx), fy)
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_level_3d(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    mip: u32,
    u: f32,
    v: f32,
    w: f32,
    ox: i32,
    oy: i32,
    oz: i32,
    linear: bool,
) -> [f32; 4] {
    let abs_mip = (img.base_mip + mip).min((MAX_MIP_LEVELS - 1) as u32);
    let mw = mip_dim(img.width, abs_mip) as i32;
    let mh = mip_dim(img.height, abs_mip) as i32;
    let md = mip_dim(img.depth, abs_mip) as i32;

    let (fu, fv, fw) = if samp.unnormalized != 0 {
        (u + ox as f32, v + oy as f32, w + oz as f32)
    } else {
        (
            u * (mw as f32) + ox as f32,
            v * (mh as f32) + oy as f32,
            w * (md as f32) + oz as f32,
        )
    };

    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);
    let fetch_one = |ix: i32, iy: i32, iz: i32| -> [f32; 4] {
        let wx = wrap_texel_coord(ix, mw, samp.address_u);
        let wy = wrap_texel_coord(iy, mh, samp.address_v);
        let wz = wrap_texel_coord(iz, md, samp.address_w);
        match (wx, wy, wz) {
            (Some(x), Some(y), Some(z)) => {
                read_texel_with_fn(img, read_fn, is_int, mip, 0, x, y, z)
            }
            _ => border_color_for_image(img, samp),
        }
    };

    if !linear {
        return fetch_one(fu.floor() as i32, fv.floor() as i32, fw.floor() as i32);
    }

    let su = fu - 0.5;
    let sv = fv - 0.5;
    let sw = fw - 0.5;
    let x0 = su.floor() as i32;
    let y0 = sv.floor() as i32;
    let z0 = sw.floor() as i32;
    let fx = su - (x0 as f32);
    let fy = sv - (y0 as f32);
    let fz = sw - (z0 as f32);

    let slice0 = lerp4(
        lerp4(fetch_one(x0, y0, z0), fetch_one(x0 + 1, y0, z0), fx),
        lerp4(fetch_one(x0, y0 + 1, z0), fetch_one(x0 + 1, y0 + 1, z0), fx),
        fy,
    );
    let slice1 = lerp4(
        lerp4(fetch_one(x0, y0, z0 + 1), fetch_one(x0 + 1, y0, z0 + 1), fx),
        lerp4(
            fetch_one(x0, y0 + 1, z0 + 1),
            fetch_one(x0 + 1, y0 + 1, z0 + 1),
            fx,
        ),
        fy,
    );
    lerp4(slice0, slice1, fz)
}

static DEFAULT_SAMPLER_BINDING: DescriptorSamplerBinding = DescriptorSamplerBinding {
    mag_filter: 0,
    min_filter: 0,
    mipmap_mode: 0,
    address_u: 0,
    address_v: 0,
    address_w: 0,
    border_color: 0,
    unnormalized: 0,
    compare_enable: 0,
    compare_op: 0,
    mip_lod_bias: 0.0,
    min_lod: 0.0,
    max_lod: 1000.0,
    anisotropy_enable: 0,
    max_anisotropy: 1.0,
    ycbcr_enable: 0,
    ycbcr_model: 0,
    ycbcr_range: 0,
    ycbcr_x_chroma_offset: 0,
    ycbcr_y_chroma_offset: 0,
    ycbcr_chroma_filter: 0,
    ycbcr_force_explicit: 0,
    _ycbcr_pad: 0,
    ycbcr_components: [0; 4],
    custom_border: [0; 4],
};

#[inline(always)]
fn lookup_img_samp(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
) -> Option<(&'static DescriptorImageBinding, &'static DescriptorSamplerBinding)> {
    if desc.is_null() {
        return None;
    }
    let dt = unsafe { &*desc };
    let iset = ((img_sb >> 24) as usize).min(MAX_DESCRIPTOR_SETS - 1);
    let ibind = (img_sb & 0x00FF_FFFF) as usize;
    let sset = ((samp_sb >> 24) as usize).min(MAX_DESCRIPTOR_SETS - 1);
    let sbind = (samp_sb & 0x00FF_FFFF) as usize;

    let img_ext = &dt.set_ext[iset];
    let img: &'static DescriptorImageBinding = if img_ext.images_ptr.is_null() {
        if ibind < MAX_BINDINGS_PER_SET {
            &dt.images[iset][ibind]
        } else {
            return None;
        }
    } else if ibind < img_ext.images_len as usize {
        unsafe { &*img_ext.images_ptr.add(ibind) }
    } else {
        return None;
    };

    let samp_ext = &dt.set_ext[sset];
    let samp: &'static DescriptorSamplerBinding = if samp_ext.samplers_ptr.is_null() {
        if sbind < MAX_BINDINGS_PER_SET {
            &dt.samplers[sset][sbind]
        } else {
            &DEFAULT_SAMPLER_BINDING
        }
    } else if sbind < samp_ext.samplers_len as usize {
        unsafe { &*samp_ext.samplers_ptr.add(sbind) }
    } else {
        &DEFAULT_SAMPLER_BINDING
    };

    Some((img, samp))
}

static KILL_TEX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Returns `true` when `VROOOM_KILL=tex` ("infinitely fast texture unit") is set.
#[inline(always)]
pub fn kill_tex_enabled() -> bool {
    *KILL_TEX.get_or_init(|| {
        std::env::var("VROOOM_KILL")
            .ok()
            .map(|v| {
                let s = v.trim().to_ascii_lowercase();
                s == "tex" || s == "texture"
            })
            .unwrap_or(false)
    })
}

/// 4-lane (2×2 quad) unified texture sampler (`1D / 1DArray / 2D / 2DArray / 3D /
/// Cube / CubeArray`) callable from Cranelift JIT.
///
/// Output layout in `out_rgba4[0..16]`: `[R0..R3, G0..G3, B0..B3, A0..A3]`.
/// Optional pre-call inputs inside the caller's 256-byte scratch buffer (`out_rgba4`):
/// - `out_rgba4[0..4]`: 3rd coord (`layer` for 2DArray, `z` for 3D, `rz` for Cube/CubeArray)
/// - `out_rgba4[4..8]`: explicit Dref `lod` (if `DREF && EXPLICIT_LOD`), OR CubeArray `layer` (if `CUBE && ARRAYED`)
/// - `out_rgba4[8..12]`: `min_lod` (if `HAS_MIN_LOD`)
/// - `out_rgba4[16..32]`: explicit gradients `[dudx4, dvdx4, dudy4, dvdy4]` (if `HAS_GRAD`)
pub extern "C" fn vrooom_sample_2d_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if kill_tex_enabled() && !out_rgba4.is_null() {
        unsafe {
            for lane in 0..4 {
                *out_rgba4.add(0 * 4 + lane) = 0.5;
                *out_rgba4.add(1 * 4 + lane) = 0.5;
                *out_rgba4.add(2 * 4 + lane) = 0.5;
                *out_rgba4.add(3 * 4 + lane) = 1.0;
            }
        }
        return;
    }
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        unsafe {
            for c in 0..4 {
                let fill = if c == 3 { 1.0 } else { 0.0 };
                for l in 0..4 {
                    *out_rgba4.add(c * 4 + l) = fill;
                }
            }
        }
        return;
    };

    sample_2d_quad_resolved::<true>(img, samp, u4, v4, extra4, flags, out_rgba4);
}

#[inline]
pub(crate) fn sample_2d_quad_resolved<const RECORD_HIST: bool>(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let u_in = unsafe { core::slice::from_raw_parts(u4, 4) };
    let v_in = unsafe { core::slice::from_raw_parts(v4, 4) };
    let extra = if extra4.is_null() {
        &[0.0f32; 4][..]
    } else {
        unsafe { core::slice::from_raw_parts(extra4, 4) }
    };

    let is_explicit = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let is_dref = (flags & SAMPLE_FLAG_DREF) != 0;
    let has_bias = (flags & SAMPLE_FLAG_BIAS) != 0;
    let has_const_offset = (flags & SAMPLE_FLAG_CONST_OFFSET) != 0;
    let has_dyn_offset = (flags & SAMPLE_FLAG_DYN_OFFSET) != 0;
    let has_offset = has_const_offset || has_dyn_offset;
    let is_arrayed = (flags & SAMPLE_FLAG_ARRAYED) != 0;
    let is_1d = (flags & SAMPLE_FLAG_DIM_1D) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_3d = (flags & SAMPLE_FLAG_DIM_3D) != 0 || img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_cube = (flags & SAMPLE_FLAG_DIM_CUBE) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    let has_grad = (flags & SAMPLE_FLAG_HAS_GRAD) != 0;
    let has_min_lod = (flags & SAMPLE_FLAG_HAS_MIN_LOD) != 0;

    // Fast path for explicit-LOD NEAREST + CLAMP_TO_EDGE 2D R16G16_SFLOAT (XeGTAO SSAO depth pyramid!).
    if is_explicit
        && !is_dref
        && !has_offset
        && !is_arrayed
        && !is_1d
        && !is_3d
        && !is_cube
        && !has_grad
        && !has_min_lod
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0
        && img.format == VK_FORMAT_R16G16_SFLOAT
        && img.bpp == 4
        && samp.unnormalized == 0
        && samp.min_filter != VK_FILTER_LINEAR
        && samp.mag_filter != VK_FILTER_LINEAR
        && samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR
        && samp.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && samp.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
    {
        let max_mip_idx = img.mip_count.max(1) - 1;
        if RECORD_HIST {
            crate::hist::record_quad_sample(crate::hist::SamplePath::QuadFast, img, samp, flags);
        }
        let min_lod = samp.min_lod.max(0.0);
        let max_lod = samp.max_lod.min(max_mip_idx as f32).max(min_lod);
        let min_clamped = min_lod.min(max_lod);
        let layer_off = (img.base_layer as u64).saturating_mul(img.layer_stride);
        unsafe {
            for lane in 0..4 {
                let clamped = (extra[lane] + samp.mip_lod_bias).clamp(min_clamped, max_lod);
                let rel_mip = if clamped <= 0.5 {
                    0u32
                } else {
                    (fast_ceil_i32(clamped + 0.5) - 1).clamp(0, max_mip_idx as i32) as u32
                };
                let abs_mip = (img.base_mip + rel_mip).min((MAX_MIP_LEVELS - 1) as u32);
                let mw = mip_dim(img.width, abs_mip) as i32;
                let mh = mip_dim(img.height, abs_mip) as i32;
                let stride = img.mip_strides[abs_mip as usize] as usize;
                let ix = fast_floor_i32(u_in[lane] * (mw as f32));
                let iy = fast_floor_i32(v_in[lane] * (mh as f32));
                let cx = ix.clamp(0, mw - 1) as usize;
                let cy = iy.clamp(0, mh - 1) as usize;
                let off = layer_off
                    .saturating_add(img.mip_offsets[abs_mip as usize])
                    .saturating_add((cy as u64).saturating_mul(stride as u64))
                    .saturating_add((cx * 4) as u64);
                if off.checked_add(4).is_some_and(|e| e <= img.size) {
                    let bits = core::ptr::read_unaligned(img.ptr.add(off as usize) as *const u32);
                    *out_rgba4.add(0 * 4 + lane) = f16_to_f32_bits(bits as u16);
                    *out_rgba4.add(1 * 4 + lane) = f16_to_f32_bits((bits >> 16) as u16);
                } else {
                    *out_rgba4.add(0 * 4 + lane) = 0.0;
                    *out_rgba4.add(1 * 4 + lane) = 0.0;
                }
                *out_rgba4.add(2 * 4 + lane) = 0.0;
                *out_rgba4.add(3 * 4 + lane) = 1.0;
            }
        }
        return;
    }

    if RECORD_HIST {
        crate::hist::record_quad_sample(crate::hist::SamplePath::QuadGeneric, img, samp, flags);
    }
    let (const_ox, const_oy) = if has_const_offset {
        (
            ((flags >> 16) & 0xFF) as i8 as i32,
            ((flags >> 24) & 0xFF) as i8 as i32,
        )
    } else {
        (0, 0)
    };
    let mut ox4 = [const_ox; 4];
    let mut oy4 = [const_oy; 4];
    let mut oz4 = [0i32; 4];
    let mut dref_bias = [0.0f32; 4];

    let mut w_coord = [0.0f32; 4];
    let mut aux_lod_or_layer = [0.0f32; 4];
    let mut min_lod_op = [0.0f32; 4];
    let mut grad_dx_u = [0.0f32; 4];
    let mut grad_dx_v = [0.0f32; 4];
    let mut grad_dx_w = [0.0f32; 4];
    let mut grad_dy_u = [0.0f32; 4];
    let mut grad_dy_v = [0.0f32; 4];
    let mut grad_dy_w = [0.0f32; 4];
    unsafe {
        if is_arrayed || is_3d || is_cube {
            for l in 0..4 {
                w_coord[l] = *out_rgba4.add(l);
            }
        }
        if (is_dref && is_explicit) || (is_cube && is_arrayed) {
            for l in 0..4 {
                aux_lod_or_layer[l] = *out_rgba4.add(4 + l);
            }
        }
        if has_min_lod {
            for l in 0..4 {
                min_lod_op[l] = *out_rgba4.add(8 + l);
            }
        }
        if is_dref && has_bias {
            for l in 0..4 {
                dref_bias[l] = *out_rgba4.add(12 + l);
            }
        }
        if has_grad {
            for l in 0..4 {
                grad_dx_u[l] = *out_rgba4.add(16 + l);
                grad_dx_v[l] = *out_rgba4.add(20 + l);
                grad_dy_u[l] = *out_rgba4.add(24 + l);
                grad_dy_v[l] = *out_rgba4.add(28 + l);
                if is_cube || is_3d {
                    grad_dx_w[l] = *out_rgba4.add(44 + l);
                    grad_dy_w[l] = *out_rgba4.add(48 + l);
                }
            }
        }
        if has_dyn_offset {
            let i_ptr = out_rgba4 as *const i32;
            for l in 0..4 {
                ox4[l] = *i_ptr.add(52 + l);
                oy4[l] = *i_ptr.add(56 + l);
                oz4[l] = *i_ptr.add(60 + l);
            }
        }
    }

    let max_layer = img.layer_count.max(1) - 1;
    let mut u = [0.0f32; 4];
    let mut v = [0.0f32; 4];
    let mut layers = [0u32; 4];
    let mut cube_faces = [0u32; 4];
    let max_cube = (img.layer_count / 6).saturating_sub(1);
    for l in 0..4 {
        if is_cube {
            let (face, cu, cv) = cube_dir_to_face_uv(u_in[l], v_in[l], w_coord[l]);
            cube_faces[l] = face;
            u[l] = cu;
            v[l] = cv;
            let arr = if is_arrayed {
                (aux_lod_or_layer[l] + 0.5)
                    .floor()
                    .clamp(0.0, max_cube as f32) as u32
            } else {
                0
            };
            layers[l] = (arr.saturating_mul(6).saturating_add(face)).min(max_layer);
        } else if is_1d {
            u[l] = u_in[l];
            v[l] = 0.0;
            if is_arrayed {
                // For 1DArray, coord is vec2(u, layer) so v_in holds layer!
                layers[l] = v_in[l].round().clamp(0.0, max_layer as f32) as u32;
            }
        } else {
            u[l] = u_in[l];
            v[l] = v_in[l];
            if is_arrayed && !is_3d {
                layers[l] = w_coord[l].round().clamp(0.0, max_layer as f32) as u32;
            }
        }
    }

    let base_w = mip_dim(img.width, img.base_mip) as f32;
    let base_h = if is_1d {
        1.0
    } else {
        mip_dim(img.height, img.base_mip) as f32
    };
    let base_d = if is_3d {
        mip_dim(img.depth, img.base_mip) as f32
    } else {
        1.0
    };
    let max_mip_idx = img.mip_count.max(1) - 1;
    let max_mip_f = max_mip_idx as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);

    let (du_dx, dv_dx, dw_dx, du_dy, dv_dy, dw_dy) = if has_grad {
        let mut a = [0.0; 4];
        let mut b = [0.0; 4];
        let mut c = [0.0; 4];
        let mut d = [0.0; 4];
        let mut ew = [0.0; 4];
        let mut fw = [0.0; 4];
        if is_cube {
            let face_size = base_w.min(base_h);
            for l in 0..4 {
                let (ux, vx) = cube_uv_derivs_from_3d(
                    cube_faces[l],
                    u_in[l],
                    v_in[l],
                    w_coord[l],
                    grad_dx_u[l],
                    grad_dx_v[l],
                    grad_dx_w[l],
                    face_size,
                );
                let (uy, vy) = cube_uv_derivs_from_3d(
                    cube_faces[l],
                    u_in[l],
                    v_in[l],
                    w_coord[l],
                    grad_dy_u[l],
                    grad_dy_v[l],
                    grad_dy_w[l],
                    face_size,
                );
                a[l] = ux;
                b[l] = vx;
                c[l] = uy;
                d[l] = vy;
            }
        } else {
            for l in 0..4 {
                a[l] = grad_dx_u[l] * base_w;
                b[l] = grad_dx_v[l] * base_h;
                c[l] = grad_dy_u[l] * base_w;
                d[l] = grad_dy_v[l] * base_h;
                if is_3d {
                    ew[l] = grad_dx_w[l] * base_d;
                    fw[l] = grad_dy_w[l] * base_d;
                }
            }
        }
        (a, b, ew, c, d, fw)
    } else if !is_explicit {
        if is_cube {
            // Compute continuous 3D direction derivatives across the 2×2 quad and project via
            // quotient rule onto each lane's selected cube face (zero seam LOD spike).
            let face_size = base_w.min(base_h);
            let drx_dx = [
                u_in[1] - u_in[0],
                u_in[1] - u_in[0],
                u_in[3] - u_in[2],
                u_in[3] - u_in[2],
            ];
            let dry_dx = [
                v_in[1] - v_in[0],
                v_in[1] - v_in[0],
                v_in[3] - v_in[2],
                v_in[3] - v_in[2],
            ];
            let drz_dx = [
                w_coord[1] - w_coord[0],
                w_coord[1] - w_coord[0],
                w_coord[3] - w_coord[2],
                w_coord[3] - w_coord[2],
            ];
            let drx_dy = [
                u_in[2] - u_in[0],
                u_in[3] - u_in[1],
                u_in[2] - u_in[0],
                u_in[3] - u_in[1],
            ];
            let dry_dy = [
                v_in[2] - v_in[0],
                v_in[3] - v_in[1],
                v_in[2] - v_in[0],
                v_in[3] - v_in[1],
            ];
            let drz_dy = [
                w_coord[2] - w_coord[0],
                w_coord[3] - w_coord[1],
                w_coord[2] - w_coord[0],
                w_coord[3] - w_coord[1],
            ];
            let mut a = [0.0; 4];
            let mut b = [0.0; 4];
            let mut c = [0.0; 4];
            let mut d = [0.0; 4];
            for l in 0..4 {
                let (ux, vx) = cube_uv_derivs_from_3d(
                    cube_faces[l],
                    u_in[l],
                    v_in[l],
                    w_coord[l],
                    drx_dx[l],
                    dry_dx[l],
                    drz_dx[l],
                    face_size,
                );
                let (uy, vy) = cube_uv_derivs_from_3d(
                    cube_faces[l],
                    u_in[l],
                    v_in[l],
                    w_coord[l],
                    drx_dy[l],
                    dry_dy[l],
                    drz_dy[l],
                    face_size,
                );
                a[l] = ux;
                b[l] = vx;
                c[l] = uy;
                d[l] = vy;
            }
            (a, b, [0.0; 4], c, d, [0.0; 4])
        } else {
            let dudx0 = (u[1] - u[0]) * base_w;
            let dudx1 = (u[3] - u[2]) * base_w;
            let dvdx0 = (v[1] - v[0]) * base_h;
            let dvdx1 = (v[3] - v[2]) * base_h;
            let dwdx0 = if is_3d { (w_coord[1] - w_coord[0]) * base_d } else { 0.0 };
            let dwdx1 = if is_3d { (w_coord[3] - w_coord[2]) * base_d } else { 0.0 };
            let dudy0 = (u[2] - u[0]) * base_w;
            let dudy1 = (u[3] - u[1]) * base_w;
            let dvdy0 = (v[2] - v[0]) * base_h;
            let dvdy1 = (v[3] - v[1]) * base_h;
            let dwdy0 = if is_3d { (w_coord[2] - w_coord[0]) * base_d } else { 0.0 };
            let dwdy1 = if is_3d { (w_coord[3] - w_coord[1]) * base_d } else { 0.0 };
            (
                [dudx0, dudx0, dudx1, dudx1],
                [dvdx0, dvdx0, dvdx1, dvdx1],
                [dwdx0, dwdx0, dwdx1, dwdx1],
                [dudy0, dudy1, dudy0, dudy1],
                [dvdy0, dvdy1, dvdy0, dvdy1],
                [dwdy0, dwdy1, dwdy0, dwdy1],
            )
        }
    } else {
        ([0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4])
    };

    let fast_rgba8 = !is_3d
        && !is_1d
        && !is_cube
        && !is_dref
        && !has_offset
        && samp.unnormalized == 0
        && !(samp.anisotropy_enable != 0 && samp.max_anisotropy > 1.0)
        && samp.ycbcr_enable == 0
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && samp.address_u != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && samp.address_v != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
                | VK_FORMAT_R8G8B8A8_SRGB
                | VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | VK_FORMAT_B8G8R8A8_SRGB
        );

    if fast_rgba8 {
        let is_bgra = matches!(
            img.format,
            VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB
        );
        let is_srgb = matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_SRGB
                | VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | VK_FORMAT_B8G8R8A8_SRGB
        );

        // Ultra-fast vectorized quad-hoisted path for 2D AND same-face Cubemap/2DArray quads!
        let uniform_layer = !is_arrayed && (!is_cube || (layers[0] == layers[1] && layers[0] == layers[2] && layers[0] == layers[3]));
        if !is_explicit && !has_grad && !has_bias && !has_min_lod && uniform_layer {
            let qlayer = layers[0];
            let (lod, use_linear) = if max_mip_idx == 0 && samp.min_filter == samp.mag_filter {
                (0.0f32, samp.mag_filter == VK_FILTER_LINEAR)
            } else {
                let rho_x_sq = du_dx[0] * du_dx[0] + dv_dx[0] * dv_dx[0];
                let rho_y_sq = du_dy[0] * du_dy[0] + dv_dy[0] * dv_dy[0];
                let rho_sq = rho_x_sq.max(rho_y_sq);
                let base_lambda = if rho_sq <= 1e-20 {
                    0.0
                } else {
                    0.5 * fast_log2_f32(rho_sq)
                };
                let lambda_prime = (base_lambda + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
                let ul = if lambda_prime <= 0.0 {
                    samp.mag_filter == VK_FILTER_LINEAR
                } else {
                    samp.min_filter == VK_FILTER_LINEAR
                };
                let lod = lambda_prime.clamp(0.0, max_mip_f);
                (lod, ul)
            };

            let sample_q = |m: u32| -> [[f32; 4]; 4] {
                unsafe {
                    match (is_bgra, is_srgb) {
                        (false, false) => sample_quad_rgba8_level_soa::<false, false>(img, samp, m, qlayer, &u, &v, use_linear),
                        (true, false) => sample_quad_rgba8_level_soa::<true, false>(img, samp, m, qlayer, &u, &v, use_linear),
                        (false, true) => sample_quad_rgba8_level_soa::<false, true>(img, samp, m, qlayer, &u, &v, use_linear),
                        (true, true) => sample_quad_rgba8_level_soa::<true, true>(img, samp, m, qlayer, &u, &v, use_linear),
                    }
                }
            };

            let q_soa = if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
                let m = ((lod + 0.5) as u32).min(max_mip_idx);
                sample_q(m)
            } else {
                let m0 = (lod as u32).min(max_mip_idx);
                let m1 = (m0 + 1).min(max_mip_idx);
                let frac = (lod - m0 as f32).clamp(0.0, 1.0);
                if m0 == m1 || frac <= 1e-5 {
                    sample_q(m0)
                } else {
                    let c0 = sample_q(m0);
                    let c1 = sample_q(m1);
                    lerp_soa_quad(&c0, &c1, frac)
                }
            };
            store_soa_quad(out_rgba4, &q_soa);
            return;
        }

        if (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0 {
            let sample_one = |m: u32, layer: u32, lu: f32, lv: f32, ul: bool| -> [f32; 4] {
                unsafe {
                    match (is_bgra, is_srgb) {
                        (false, false) => sample_level_rgba8_fast::<false, false>(img, samp, m, layer, lu, lv, ul),
                        (true, false) => sample_level_rgba8_fast::<true, false>(img, samp, m, layer, lu, lv, ul),
                        (false, true) => sample_level_rgba8_fast::<false, true>(img, samp, m, layer, lu, lv, ul),
                        (true, true) => sample_level_rgba8_fast::<true, true>(img, samp, m, layer, lu, lv, ul),
                    }
                }
            };

            for lane in 0..4 {
                let raw_lod = if is_explicit && !has_grad {
                    extra[lane] + samp.mip_lod_bias
                } else {
                    let rho_x_sq = du_dx[lane] * du_dx[lane] + dv_dx[lane] * dv_dx[lane];
                    let rho_y_sq = du_dy[lane] * du_dy[lane] + dv_dy[lane] * dv_dy[lane];
                    let rho_sq = rho_x_sq.max(rho_y_sq);
                    let base_lambda = if rho_sq <= 1e-20 {
                        0.0
                    } else {
                        0.5 * fast_log2_f32(rho_sq)
                    };
                    let bias = if has_bias { extra[lane] } else { 0.0 };
                    base_lambda + samp.mip_lod_bias + bias
                };
                let eff_min_lod = if has_min_lod {
                    samp_min_lod.max(min_lod_op[lane])
                } else {
                    samp_min_lod
                };
                let eff_max_lod = samp_max_lod.max(eff_min_lod);
                let lambda_prime = raw_lod.clamp(eff_min_lod, eff_max_lod);
                let use_linear = if lambda_prime <= 0.0 {
                    samp.mag_filter == VK_FILTER_LINEAR
                } else {
                    samp.min_filter == VK_FILTER_LINEAR
                };
                let lod = lambda_prime.clamp(0.0, max_mip_f);
                let rgba = if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
                    let m = (((lod + 0.5).ceil() as i32 - 1).max(0) as u32).min(max_mip_idx);
                    sample_one(m, layers[lane], u[lane], v[lane], use_linear)
                } else {
                    let m0 = (lod.max(0.0) as u32).min(max_mip_idx);
                    let m1 = (m0 + 1).min(max_mip_idx);
                    let frac = (lod - m0 as f32).clamp(0.0, 1.0);
                    if m0 == m1 || frac <= 1e-5 {
                        sample_one(m0, layers[lane], u[lane], v[lane], use_linear)
                    } else {
                        let c0 = sample_one(m0, layers[lane], u[lane], v[lane], use_linear);
                        let c1 = sample_one(m1, layers[lane], u[lane], v[lane], use_linear);
                        lerp4(c0, c1, frac)
                    }
                };
                unsafe {
                    *out_rgba4.add(0 * 4 + lane) = rgba[0];
                    *out_rgba4.add(1 * 4 + lane) = rgba[1];
                    *out_rgba4.add(2 * 4 + lane) = rgba[2];
                    *out_rgba4.add(3 * 4 + lane) = rgba[3];
                }
            }
            return;
        }
    }

    let use_ycbcr = samp.ycbcr_enable != 0
        || img.layout_kind == IMG_LAYOUT_YCBCR_MULTIPLANE
        || img.layout_kind == IMG_LAYOUT_YCBCR_PACKED422;
    let use_aniso = samp.anisotropy_enable != 0
        && samp.max_anisotropy > 1.0
        && !is_1d
        && !is_3d
        && !is_cube
        && !use_ycbcr
        && (!is_explicit || has_grad);

    // Fast compressed 2D block-cached path for ASTC sRGB (<= 8x8) and ETC2 8-bit textures.
    let fast_compressed_8bit = !is_3d
        && !is_1d
        && !is_cube
        && !is_dref
        && !has_offset
        && !has_grad
        && !has_bias
        && !has_min_lod
        && !is_explicit
        && !use_aniso
        && !use_ycbcr
        && samp.unnormalized == 0
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && samp.address_u != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && samp.address_v != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && (!is_arrayed
            && (!is_cube
                || (layers[0] == layers[1] && layers[0] == layers[2] && layers[0] == layers[3])))
        && ((img.layout_kind == IMG_LAYOUT_ASTC_LDR
            && (crate::astc::is_astc_srgb_le8_format(img.format)
                || crate::astc::is_astc_unorm_format(img.format)))
            || (img.layout_kind == IMG_LAYOUT_ETC2_EAC
                && crate::etc2::is_etc2_8bit_format(img.format)));

    if fast_compressed_8bit {
        let is_astc = img.layout_kind == IMG_LAYOUT_ASTC_LDR;
        let is_srgb = if is_astc {
            crate::astc::is_astc_srgb_le8_format(img.format)
        } else {
            crate::etc2::is_etc2_srgb_format(img.format)
        };
        let qlayer = layers[0];
        let (lod, use_linear) = if max_mip_idx == 0 && samp.min_filter == samp.mag_filter {
            (0.0f32, samp.mag_filter == VK_FILTER_LINEAR)
        } else {
            let rho_x_sq = du_dx[0] * du_dx[0] + dv_dx[0] * dv_dx[0];
            let rho_y_sq = du_dy[0] * du_dy[0] + dv_dy[0] * dv_dy[0];
            let rho_sq = rho_x_sq.max(rho_y_sq);
            let base_lambda = if rho_sq <= 1e-20 {
                0.0
            } else {
                0.5 * fast_log2_f32(rho_sq)
            };
            let lambda_prime = (base_lambda + samp.mip_lod_bias).clamp(samp_min_lod, samp_max_lod);
            let ul = if lambda_prime <= 0.0 {
                samp.mag_filter == VK_FILTER_LINEAR
            } else {
                samp.min_filter == VK_FILTER_LINEAR
            };
            let lod = lambda_prime.clamp(0.0, max_mip_f);
            (lod, ul)
        };
        let sample_cq = |m: u32| -> [[f32; 4]; 4] {
            unsafe {
                match (is_astc, is_srgb) {
                    (true, true) => sample_quad_compressed_8bit_soa::<true, true>(
                        img, samp, m, qlayer, &u, &v, use_linear,
                    ),
                    (true, false) => sample_quad_astc_unorm_soa(
                        img, samp, m, qlayer, &u, &v, use_linear,
                    ),
                    (false, false) => sample_quad_compressed_8bit_soa::<false, false>(
                        img, samp, m, qlayer, &u, &v, use_linear,
                    ),
                    (false, true) => sample_quad_compressed_8bit_soa::<false, true>(
                        img, samp, m, qlayer, &u, &v, use_linear,
                    ),
                }
            }
        };
        let q_soa = if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
            let m = ((lod + 0.5) as u32).min(max_mip_idx);
            sample_cq(m)
        } else {
            let m0 = (lod as u32).min(max_mip_idx);
            let m1 = (m0 + 1).min(max_mip_idx);
            let frac = (lod - m0 as f32).clamp(0.0, 1.0);
            if m0 == m1 || frac <= 1e-5 {
                sample_cq(m0)
            } else {
                let c0 = sample_cq(m0);
                let c1 = sample_cq(m1);
                lerp_soa_quad(&c0, &c1, frac)
            }
        };
        store_soa_quad(out_rgba4, &q_soa);
        return;
    }

    // Fast anisotropic RGBA8/BGRA8 path (hoisted mip + SSE2 prepared bilinear loop).
    let fast_rgba8_aniso = use_aniso
        && !is_dref
        && !has_offset
        && samp.unnormalized == 0
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && samp.address_u != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && samp.address_v != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
        && matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
                | VK_FORMAT_R8G8B8A8_SRGB
                | VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | VK_FORMAT_B8G8R8A8_SRGB
        );

    if fast_rgba8_aniso {
        let is_bgra = matches!(
            img.format,
            VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB
        );
        let is_srgb = matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_SRGB
                | VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | VK_FORMAT_B8G8R8A8_SRGB
        );
        let max_aniso = samp.max_anisotropy.clamp(1.0, 16.0);
        let inv_w = 1.0 / base_w.max(1.0);
        let inv_h = 1.0 / base_h.max(1.0);
        for lane in 0..4 {
            let px = (du_dx[lane] * du_dx[lane] + dv_dx[lane] * dv_dx[lane]).sqrt();
            let py = (du_dy[lane] * du_dy[lane] + dv_dy[lane] * dv_dy[lane]).sqrt();
            let p_max = px.max(py);
            let p_min = px.min(py);
            let eta = if p_min <= 1e-20 {
                if p_max <= 1e-20 { 1.0 } else { max_aniso }
            } else {
                (p_max / p_min).min(max_aniso)
            };
            let aniso_n = (fast_ceil_i32(eta).max(1) as u32).min(16);
            let (ax_u, ax_v) = if px >= py {
                (du_dx[lane] * inv_w, dv_dx[lane] * inv_h)
            } else {
                (du_dy[lane] * inv_w, dv_dy[lane] * inv_h)
            };
            let rho = p_max / eta.max(1.0);
            let base_lambda = if rho <= 1e-20 { 0.0 } else { fast_log2_f32(rho) };
            let bias = if has_bias { extra[lane] } else { 0.0 };
            let raw_lod = base_lambda + samp.mip_lod_bias + bias;
            let eff_min_lod = if has_min_lod {
                samp_min_lod.max(min_lod_op[lane])
            } else {
                samp_min_lod
            };
            let eff_max_lod = samp_max_lod.max(eff_min_lod);
            let lambda_prime = raw_lod.clamp(eff_min_lod, eff_max_lod);
            let use_linear = if lambda_prime <= 0.0 {
                samp.mag_filter == VK_FILTER_LINEAR
            } else {
                samp.min_filter == VK_FILTER_LINEAR
            };
            let lod = lambda_prime.clamp(0.0, max_mip_f);
            let rgba = unsafe {
                match (is_bgra, is_srgb) {
                    (false, false) => sample_lane_rgba8_aniso_fast::<false, false>(
                        img, samp, layers[lane], u[lane], v[lane], ax_u, ax_v, aniso_n, lod,
                        use_linear, max_mip_idx,
                    ),
                    (true, false) => sample_lane_rgba8_aniso_fast::<true, false>(
                        img, samp, layers[lane], u[lane], v[lane], ax_u, ax_v, aniso_n, lod,
                        use_linear, max_mip_idx,
                    ),
                    (false, true) => sample_lane_rgba8_aniso_fast::<false, true>(
                        img, samp, layers[lane], u[lane], v[lane], ax_u, ax_v, aniso_n, lod,
                        use_linear, max_mip_idx,
                    ),
                    (true, true) => sample_lane_rgba8_aniso_fast::<true, true>(
                        img, samp, layers[lane], u[lane], v[lane], ax_u, ax_v, aniso_n, lod,
                        use_linear, max_mip_idx,
                    ),
                }
            };
            unsafe {
                *out_rgba4.add(0 * 4 + lane) = rgba[0];
                *out_rgba4.add(1 * 4 + lane) = rgba[1];
                *out_rgba4.add(2 * 4 + lane) = rgba[2];
                *out_rgba4.add(3 * 4 + lane) = rgba[3];
            }
        }
        return;
    }

    for lane in 0..4 {
        let (ox, oy, oz) = (ox4[lane], oy4[lane], oz4[lane]);
        let lane_bias = if has_bias {
            if is_dref {
                dref_bias[lane]
            } else {
                extra[lane]
            }
        } else {
            0.0
        };
        let mut aniso_n = 1u32;
        let mut aniso_axis = (0.0f32, 0.0f32);
        let raw_lod = if is_explicit && !has_grad {
            let explicit_lod = if is_dref {
                aux_lod_or_layer[lane]
            } else {
                extra[lane]
            };
            explicit_lod + samp.mip_lod_bias
        } else if use_aniso {
            let px = (du_dx[lane] * du_dx[lane] + dv_dx[lane] * dv_dx[lane]).sqrt();
            let py = (du_dy[lane] * du_dy[lane] + dv_dy[lane] * dv_dy[lane]).sqrt();
            let p_max = px.max(py);
            let p_min = px.min(py);
            let max_aniso = samp.max_anisotropy.clamp(1.0, 16.0);
            let eta = if p_min <= 1e-20 {
                if p_max <= 1e-20 { 1.0 } else { max_aniso }
            } else {
                (p_max / p_min).min(max_aniso)
            };
            aniso_n = (fast_ceil_i32(eta).max(1) as u32).min(16);
            aniso_axis = if px >= py {
                (du_dx[lane] / base_w, dv_dx[lane] / base_h)
            } else {
                (du_dy[lane] / base_w, dv_dy[lane] / base_h)
            };
            let rho = p_max / eta.max(1.0);
            let base_lambda = if rho <= 1e-20 { 0.0 } else { fast_log2_f32(rho) };
            base_lambda + samp.mip_lod_bias + lane_bias
        } else {
            let rho_x_sq =
                du_dx[lane] * du_dx[lane] + dv_dx[lane] * dv_dx[lane] + dw_dx[lane] * dw_dx[lane];
            let rho_y_sq =
                du_dy[lane] * du_dy[lane] + dv_dy[lane] * dv_dy[lane] + dw_dy[lane] * dw_dy[lane];
            let rho_sq = rho_x_sq.max(rho_y_sq);
            let base_lambda = if rho_sq <= 1e-20 {
                0.0
            } else {
                0.5 * fast_log2_f32(rho_sq)
            };
            base_lambda + samp.mip_lod_bias + lane_bias
        };
        let eff_min_lod = if has_min_lod {
            samp_min_lod.max(min_lod_op[lane])
        } else {
            samp_min_lod
        };
        let eff_max_lod = samp_max_lod.max(eff_min_lod);
        let lambda_prime = raw_lod.clamp(eff_min_lod, eff_max_lod);
        let dref = if is_dref { Some(extra[lane]) } else { None };
        let use_linear = if lambda_prime <= 0.0 {
            samp.mag_filter == VK_FILTER_LINEAR
        } else {
            samp.min_filter == VK_FILTER_LINEAR
        };
        let lod = lambda_prime.clamp(0.0, max_mip_f);

        let sample_mip_uv = |m: u32, lu: f32, lv: f32| -> [f32; 4] {
            unsafe {
                if use_ycbcr {
                    let read_fn = get_texel_read_fn(img);
                    let is_int = is_integer_image(img);
                    let abs_mip = (img.base_mip + m).min((MAX_MIP_LEVELS - 1) as u32);
                    let mw = mip_dim(img.width, abs_mip) as i32;
                    let mh = mip_dim(img.height, abs_mip) as i32;
                    crate::ycbcr::sample_ycbcr_2d(
                        img,
                        samp,
                        m,
                        layers[lane],
                        lu,
                        lv,
                        ox,
                        oy,
                        use_linear,
                        |ix, iy| {
                            let wx = wrap_texel_coord(ix, mw, samp.address_u);
                            let wy = wrap_texel_coord(iy, mh, samp.address_v);
                            match (wx, wy) {
                                (Some(x), Some(y)) => {
                                    read_texel_with_fn(img, read_fn, is_int, m, layers[lane], x, y, 0)
                                }
                                _ => border_color_for_image(img, samp),
                            }
                        },
                    )
                } else if is_3d {
                    sample_level_3d(
                        img,
                        samp,
                        m,
                        lu,
                        lv,
                        w_coord[lane],
                        ox,
                        oy,
                        oz,
                        use_linear,
                    )
                } else if is_cube {
                    sample_level_cube_seamless(
                        img,
                        samp,
                        m,
                        layers[lane],
                        lu,
                        lv,
                        use_linear,
                        dref,
                    )
                } else {
                    sample_level_2d(
                        img,
                        samp,
                        m,
                        layers[lane],
                        lu,
                        lv,
                        ox,
                        oy,
                        use_linear,
                        dref,
                        is_1d,
                    )
                }
            }
        };

        let sample_uv = |lu: f32, lv: f32| -> [f32; 4] {
            if max_mip_idx == 0 || samp.mipmap_mode != VK_SAMPLER_MIPMAP_MODE_LINEAR {
                let m = ((fast_ceil_i32(lod + 0.5) - 1).max(0) as u32).min(max_mip_idx);
                sample_mip_uv(m, lu, lv)
            } else {
                let m0 = (fast_floor_i32(lod).max(0) as u32).min(max_mip_idx);
                let m1 = (m0 + 1).min(max_mip_idx);
                let frac = (lod - m0 as f32).clamp(0.0, 1.0);
                if m0 == m1 || frac <= 1e-5 {
                    sample_mip_uv(m0, lu, lv)
                } else {
                    lerp4(sample_mip_uv(m0, lu, lv), sample_mip_uv(m1, lu, lv), frac)
                }
            }
        };

        let rgba = if aniso_n > 1 {
            let inv_n = 1.0 / (aniso_n as f32);
            let mut acc = [0.0f32; 4];
            for i in 0..aniso_n {
                let t = (i as f32 + 0.5) * inv_n - 0.5;
                let s = sample_uv(u[lane] + t * aniso_axis.0, v[lane] + t * aniso_axis.1);
                acc[0] += s[0];
                acc[1] += s[1];
                acc[2] += s[2];
                acc[3] += s[3];
            }
            [acc[0] * inv_n, acc[1] * inv_n, acc[2] * inv_n, acc[3] * inv_n]
        } else {
            sample_uv(u[lane], v[lane])
        };

        unsafe {
            *out_rgba4.add(0 * 4 + lane) = rgba[0];
            *out_rgba4.add(1 * 4 + lane) = rgba[1];
            *out_rgba4.add(2 * 4 + lane) = rgba[2];
            *out_rgba4.add(3 * 4 + lane) = rgba[3];
        }
    }
}

/// 4-lane `OpImageGather` / `OpImageDrefGather` returning `[c01, c11, c10, c00]`
/// for the requested component (`comp_or_dref` = component 0..3 or Dref compare).
pub extern "C" fn vrooom_image_gather_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        unsafe {
            for i in 0..16 {
                *out_rgba4.add(i) = 0.0;
            }
        }
        return;
    };
    let u_in = unsafe { core::slice::from_raw_parts(u4, 4) };
    let v_in = unsafe { core::slice::from_raw_parts(v4, 4) };
    let extra = if extra4.is_null() {
        &[0.0f32; 4][..]
    } else {
        unsafe { core::slice::from_raw_parts(extra4, 4) }
    };
    let is_dref = (flags & SAMPLE_FLAG_DREF) != 0;
    let is_arrayed = (flags & SAMPLE_FLAG_ARRAYED) != 0;
    let is_cube = (flags & SAMPLE_FLAG_DIM_CUBE) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    let has_offset = (flags & SAMPLE_FLAG_CONST_OFFSET) != 0;
    let has_dyn_offset = (flags & SAMPLE_FLAG_DYN_OFFSET) != 0;
    let has_const_offsets = (flags & SAMPLE_FLAG_CONST_OFFSETS) != 0;
    let has_dyn_comp = !is_dref && (flags & SAMPLE_FLAG_DYN_COMP) != 0;
    let (const_ox, const_oy) = if has_offset {
        (
            ((flags >> 16) & 0xFF) as i8 as i32,
            ((flags >> 24) & 0xFF) as i8 as i32,
        )
    } else {
        (0, 0)
    };
    // Component index is passed in bits 12..14 of flags when !is_dref && !has_dyn_comp
    let const_comp = ((flags >> 12) & 3) as usize;

    let mut w_coord = [0.0f32; 4];
    let mut arr_coord = [0.0f32; 4];
    let mut dyn_ox = [0i32; 4];
    let mut dyn_oy = [0i32; 4];
    let mut const_offsets = [(0i32, 0i32); 4];
    unsafe {
        if is_arrayed || is_cube {
            for l in 0..4 {
                w_coord[l] = *out_rgba4.add(l);
            }
        }
        if is_cube && is_arrayed {
            for l in 0..4 {
                arr_coord[l] = *out_rgba4.add(4 + l);
            }
        }
        if has_dyn_offset {
            let p_i32 = out_rgba4 as *const i32;
            for l in 0..4 {
                dyn_ox[l] = *p_i32.add(8 + l);
                dyn_oy[l] = *p_i32.add(12 + l);
            }
        } else if has_const_offsets {
            let p_i32 = out_rgba4 as *const i32;
            for k in 0..4 {
                const_offsets[k] = (*p_i32.add(8 + k * 2), *p_i32.add(8 + k * 2 + 1));
            }
        }
    }

    let max_layer = img.layer_count.max(1) - 1;
    let mw = mip_dim(img.width, img.base_mip) as i32;
    let mh = mip_dim(img.height, img.base_mip) as i32;

    // Fast path for linear 2D CLAMP_TO_EDGE gather on R8_UNORM / R16G16_SFLOAT / RGBA8 / BGRA8
    // (eliminates 16 indirect `read_fn` calls + wrap switches per quad in XeGTAO SSAO & filters!).
    if !is_cube
        && !is_arrayed
        && !is_dref
        && !has_const_offsets
        && !has_dyn_offset
        && !has_dyn_comp
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0
        && samp.unnormalized == 0
        && samp.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && samp.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && mw > 0
        && mh > 0
        && matches!(
            img.format,
            VK_FORMAT_R8_UNORM
                | VK_FORMAT_R16G16_SFLOAT
                | VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
        )
    {
        let abs_mip = img.base_mip.min((MAX_MIP_LEVELS - 1) as u32);
        let stride = img.mip_strides[abs_mip as usize] as usize;
        let bpp = img.bpp as usize;
        let base_off_u64 = (img.base_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offsets[abs_mip as usize]);
        let plane_end = base_off_u64
            .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
            .saturating_add((mw as u64).saturating_mul(bpp as u64));
        if plane_end <= img.size {
            crate::hist::record_img_op(
                crate::hist::ImgOpKind::Gather,
                crate::hist::ImgOpPath::QuadFast,
                img,
                false,
                4,
            );
            let base_ptr = unsafe { img.ptr.add(base_off_u64 as usize) };
            let mw_f = mw as f32;
            let mh_f = mh as f32;
            let max_x = mw - 1;
            let max_y = mh - 1;
            let ox = if has_offset { const_ox } else { 0 };
            let oy = if has_offset { const_oy } else { 0 };
            unsafe {
                match img.format {
                    VK_FORMAT_R8_UNORM if bpp == 1 => {
                        const INV255: f32 = 1.0 / 255.0;
                        if const_comp == 0 {
                            for lane in 0..4 {
                                let x0 = fast_floor_i32(u_in[lane] * mw_f - 0.5) + ox;
                                let y0 = fast_floor_i32(v_in[lane] * mh_f - 0.5) + oy;
                                let cx0 = x0.clamp(0, max_x) as usize;
                                let cx1 = (x0 + 1).clamp(0, max_x) as usize;
                                let cy0 = y0.clamp(0, max_y) as usize;
                                let cy1 = (y0 + 1).clamp(0, max_y) as usize;
                                let r0 = base_ptr.add(cy0 * stride);
                                let r1 = base_ptr.add(cy1 * stride);
                                *out_rgba4.add(0 * 4 + lane) = (*r1.add(cx0)) as f32 * INV255;
                                *out_rgba4.add(1 * 4 + lane) = (*r1.add(cx1)) as f32 * INV255;
                                *out_rgba4.add(2 * 4 + lane) = (*r0.add(cx1)) as f32 * INV255;
                                *out_rgba4.add(3 * 4 + lane) = (*r0.add(cx0)) as f32 * INV255;
                            }
                        } else {
                            let val = if const_comp == 3 { 1.0 } else { 0.0 };
                            for i in 0..16 {
                                *out_rgba4.add(i) = val;
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R16G16_SFLOAT if bpp == 4 => {
                        if const_comp <= 1 {
                            let byte_off = const_comp * 2;
                            for lane in 0..4 {
                                let x0 = fast_floor_i32(u_in[lane] * mw_f - 0.5) + ox;
                                let y0 = fast_floor_i32(v_in[lane] * mh_f - 0.5) + oy;
                                let cx0 = x0.clamp(0, max_x) as usize;
                                let cx1 = (x0 + 1).clamp(0, max_x) as usize;
                                let cy0 = y0.clamp(0, max_y) as usize;
                                let cy1 = (y0 + 1).clamp(0, max_y) as usize;
                                let r0 = base_ptr.add(cy0 * stride + byte_off);
                                let r1 = base_ptr.add(cy1 * stride + byte_off);
                                let h00 = core::ptr::read_unaligned(r1.add(cx0 * 4) as *const u16);
                                let h10 = core::ptr::read_unaligned(r1.add(cx1 * 4) as *const u16);
                                let h11 = core::ptr::read_unaligned(r0.add(cx1 * 4) as *const u16);
                                let h01 = core::ptr::read_unaligned(r0.add(cx0 * 4) as *const u16);
                                *out_rgba4.add(0 * 4 + lane) = f16_to_f32_bits(h00);
                                *out_rgba4.add(1 * 4 + lane) = f16_to_f32_bits(h10);
                                *out_rgba4.add(2 * 4 + lane) = f16_to_f32_bits(h11);
                                *out_rgba4.add(3 * 4 + lane) = f16_to_f32_bits(h01);
                            }
                        } else {
                            let val = if const_comp == 3 { 1.0 } else { 0.0 };
                            for i in 0..16 {
                                *out_rgba4.add(i) = val;
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R8G8B8A8_UNORM
                    | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                    | VK_FORMAT_B8G8R8A8_UNORM
                        if bpp == 4 =>
                    {
                        const INV255: f32 = 1.0 / 255.0;
                        let byte_off = if img.format == VK_FORMAT_B8G8R8A8_UNORM {
                            match const_comp {
                                0 => 2,
                                1 => 1,
                                2 => 0,
                                _ => 3,
                            }
                        } else {
                            const_comp
                        };
                        for lane in 0..4 {
                            let x0 = fast_floor_i32(u_in[lane] * mw_f - 0.5) + ox;
                            let y0 = fast_floor_i32(v_in[lane] * mh_f - 0.5) + oy;
                            let cx0 = x0.clamp(0, max_x) as usize;
                            let cx1 = (x0 + 1).clamp(0, max_x) as usize;
                            let cy0 = y0.clamp(0, max_y) as usize;
                            let cy1 = (y0 + 1).clamp(0, max_y) as usize;
                            let r0 = base_ptr.add(cy0 * stride + byte_off);
                            let r1 = base_ptr.add(cy1 * stride + byte_off);
                            *out_rgba4.add(0 * 4 + lane) = (*r1.add(cx0 * 4)) as f32 * INV255;
                            *out_rgba4.add(1 * 4 + lane) = (*r1.add(cx1 * 4)) as f32 * INV255;
                            *out_rgba4.add(2 * 4 + lane) = (*r0.add(cx1 * 4)) as f32 * INV255;
                            *out_rgba4.add(3 * 4 + lane) = (*r0.add(cx0 * 4)) as f32 * INV255;
                        }
                        return;
                    }
                    _ => {}
                }
            }
        }
    }

    crate::hist::record_img_op(
        crate::hist::ImgOpKind::Gather,
        crate::hist::ImgOpPath::Generic,
        img,
        false,
        4,
    );
    let border = border_color_for_image(img, samp);
    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);

    for lane in 0..4 {
        let comp = if has_dyn_comp {
            (extra[lane].to_bits() & 3) as usize
        } else {
            const_comp
        };
        let max_cube = (img.layer_count / 6).saturating_sub(1);
        let (u, v, layer) = if is_cube {
            let (face, cu, cv) = cube_dir_to_face_uv(u_in[lane], v_in[lane], w_coord[lane]);
            let arr = if is_arrayed {
                (arr_coord[lane] + 0.5)
                    .floor()
                    .clamp(0.0, max_cube as f32) as u32
            } else {
                0
            };
            (cu, cv, arr.saturating_mul(6).saturating_add(face).min(max_layer))
        } else {
            let lyr = if is_arrayed {
                w_coord[lane].round().clamp(0.0, max_layer as f32) as u32
            } else {
                0
            };
            (u_in[lane], v_in[lane], lyr)
        };

        let (ox, oy) = if has_dyn_offset {
            (dyn_ox[lane], dyn_oy[lane])
        } else if has_offset {
            (const_ox, const_oy)
        } else {
            (0, 0)
        };

        let fu = if samp.unnormalized != 0 {
            u
        } else {
            u * (mw as f32)
        };
        let fv = if samp.unnormalized != 0 {
            v
        } else {
            v * (mh as f32)
        };
        let x0 = (fu - 0.5).floor() as i32;
        let y0 = (fv - 0.5).floor() as i32;
        let addr_u = samp.address_u;
        let addr_v = samp.address_v;

        let eval_texel = |c: [f32; 4]| -> f32 {
            if is_dref {
                if samp.compare_enable != 0 {
                    compare_f32(samp.compare_op, extra[lane], c[0])
                } else {
                    compare_f32(3, extra[lane], c[0])
                }
            } else {
                c[comp]
            }
        };

        let tap = |ix: i32, iy: i32| -> f32 {
            let wx = wrap_texel_coord(ix, mw, addr_u);
            let wy = wrap_texel_coord(iy, mh, addr_v);
            let c = match (wx, wy) {
                (Some(x), Some(y)) => unsafe {
                    read_texel_with_fn(img, read_fn, is_int, 0, layer, x, y, 0)
                },
                _ => border,
            };
            eval_texel(c)
        };

        // Vulkan spec order:
        // - With ConstOffsets: R=(x0+off[0]), G=(x0+off[1]), B=(x0+off[2]), A=(x0+off[3])
        // - Otherwise:         R=(x0+ox,y0+oy+1), G=(x0+ox+1,y0+oy+1), B=(x0+ox+1,y0+oy), A=(x0+ox,y0+oy)
        unsafe {
            if is_cube {
                let face = layer % 6;
                let cube_base = layer - face;
                let size = mw.min(mh);
                let coords = if has_const_offsets {
                    [
                        (x0 + const_offsets[0].0, y0 + const_offsets[0].1),
                        (x0 + const_offsets[1].0, y0 + const_offsets[1].1),
                        (x0 + const_offsets[2].0, y0 + const_offsets[2].1),
                        (x0 + const_offsets[3].0, y0 + const_offsets[3].1),
                    ]
                } else {
                    [
                        (x0 + ox, y0 + oy + 1),
                        (x0 + ox + 1, y0 + oy + 1),
                        (x0 + ox + 1, y0 + oy),
                        (x0 + ox, y0 + oy),
                    ]
                };
                let mut vals = [0.0f32; 4];
                let mut corner_idx = usize::MAX;
                for (k, &(ix, iy)) in coords.iter().enumerate() {
                    if let Some((rf, rx, ry)) = remap_cube_edge_coords(face, ix, iy, size) {
                        let lyr = (cube_base + rf).min(max_layer);
                        let c = read_texel_with_fn(img, read_fn, is_int, 0, lyr, rx, ry, 0);
                        vals[k] = eval_texel(c);
                    } else {
                        corner_idx = k;
                    }
                }
                if corner_idx < 4 {
                    let mut sum = 0.0f32;
                    for (k, &v) in vals.iter().enumerate() {
                        if k != corner_idx {
                            sum += v;
                        }
                    }
                    vals[corner_idx] = sum * (1.0 / 3.0);
                }
                for k in 0..4 {
                    *out_rgba4.add(k * 4 + lane) = vals[k];
                }
            } else if has_const_offsets {
                *out_rgba4.add(0 * 4 + lane) = tap(x0 + const_offsets[0].0, y0 + const_offsets[0].1);
                *out_rgba4.add(1 * 4 + lane) = tap(x0 + const_offsets[1].0, y0 + const_offsets[1].1);
                *out_rgba4.add(2 * 4 + lane) = tap(x0 + const_offsets[2].0, y0 + const_offsets[2].1);
                *out_rgba4.add(3 * 4 + lane) = tap(x0 + const_offsets[3].0, y0 + const_offsets[3].1);
            } else {
                *out_rgba4.add(0 * 4 + lane) = tap(x0 + ox, y0 + oy + 1);
                *out_rgba4.add(1 * 4 + lane) = tap(x0 + ox + 1, y0 + oy + 1);
                *out_rgba4.add(2 * 4 + lane) = tap(x0 + ox + 1, y0 + oy);
                *out_rgba4.add(3 * 4 + lane) = tap(x0 + ox, y0 + oy);
            }
        }
    }
}

/// 4-lane `OpImageQueryLod`: writes `out[0..4] = clamped_lod`, `out[4..8] = raw_lambda`.
pub extern "C" fn vrooom_image_query_lod_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) else {
        unsafe {
            for i in 0..8 {
                *out_xy4.add(i) = 0.0;
            }
        }
        return;
    };
    let u = unsafe { core::slice::from_raw_parts(u4, 4) };
    let v = unsafe { core::slice::from_raw_parts(v4, 4) };
    let mut w = [0.0f32; 4];
    unsafe {
        for l in 0..4 {
            w[l] = *out_xy4.add(l);
        }
    }
    let is_1d = img.view_type == VK_IMAGE_VIEW_TYPE_1D
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_3d = img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_cube = img.view_type == VK_IMAGE_VIEW_TYPE_CUBE
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;

    let base_w = mip_dim(img.width, img.base_mip) as f32;
    let base_h = if is_1d {
        0.0
    } else {
        mip_dim(img.height, img.base_mip) as f32
    };
    let base_d = if is_3d {
        mip_dim(img.depth, img.base_mip) as f32
    } else {
        0.0
    };
    let max_mip = (img.mip_count.max(1) - 1) as f32;
    let samp_min_lod = samp.min_lod;
    let samp_max_lod = samp.max_lod.max(samp_min_lod);

    let (dudx, dvdx, dwdx, dudy, dvdy, dwdy) = if is_cube {
        let face_size = base_w.min(base_h);
        let drx_dx = [u[1] - u[0], u[1] - u[0], u[3] - u[2], u[3] - u[2]];
        let dry_dx = [v[1] - v[0], v[1] - v[0], v[3] - v[2], v[3] - v[2]];
        let drz_dx = [w[1] - w[0], w[1] - w[0], w[3] - w[2], w[3] - w[2]];
        let drx_dy = [u[2] - u[0], u[3] - u[1], u[2] - u[0], u[3] - u[1]];
        let dry_dy = [v[2] - v[0], v[3] - v[1], v[2] - v[0], v[3] - v[1]];
        let drz_dy = [w[2] - w[0], w[3] - w[1], w[2] - w[0], w[3] - w[1]];
        let mut a = [0.0f32; 4];
        let mut b = [0.0f32; 4];
        let mut c = [0.0f32; 4];
        let mut d = [0.0f32; 4];
        for l in 0..4 {
            let (face, _, _) = cube_dir_to_face_uv(u[l], v[l], w[l]);
            let (ux, vx) = cube_uv_derivs_from_3d(
                face, u[l], v[l], w[l], drx_dx[l], dry_dx[l], drz_dx[l], face_size,
            );
            let (uy, vy) = cube_uv_derivs_from_3d(
                face, u[l], v[l], w[l], drx_dy[l], dry_dy[l], drz_dy[l], face_size,
            );
            a[l] = ux;
            b[l] = vx;
            c[l] = uy;
            d[l] = vy;
        }
        (a, b, [0.0f32; 4], c, d, [0.0f32; 4])
    } else {
        (
            [
                (u[1] - u[0]) * base_w,
                (u[1] - u[0]) * base_w,
                (u[3] - u[2]) * base_w,
                (u[3] - u[2]) * base_w,
            ],
            [
                (v[1] - v[0]) * base_h,
                (v[1] - v[0]) * base_h,
                (v[3] - v[2]) * base_h,
                (v[3] - v[2]) * base_h,
            ],
            [
                (w[1] - w[0]) * base_d,
                (w[1] - w[0]) * base_d,
                (w[3] - w[2]) * base_d,
                (w[3] - w[2]) * base_d,
            ],
            [
                (u[2] - u[0]) * base_w,
                (u[3] - u[1]) * base_w,
                (u[2] - u[0]) * base_w,
                (u[3] - u[1]) * base_w,
            ],
            [
                (v[2] - v[0]) * base_h,
                (v[3] - v[1]) * base_h,
                (v[2] - v[0]) * base_h,
                (v[3] - v[1]) * base_h,
            ],
            [
                (w[2] - w[0]) * base_d,
                (w[3] - w[1]) * base_d,
                (w[2] - w[0]) * base_d,
                (w[3] - w[1]) * base_d,
            ],
        )
    };

    for lane in 0..4 {
        let rx = dudx[lane] * dudx[lane] + dvdx[lane] * dvdx[lane] + dwdx[lane] * dwdx[lane];
        let ry = dudy[lane] * dudy[lane] + dvdy[lane] * dvdy[lane] + dwdy[lane] * dwdy[lane];
        let rho_sq = rx.max(ry);
        let raw_lambda = if rho_sq <= 0.0 {
            f32::NEG_INFINITY
        } else {
            0.5 * rho_sq.log2() + samp.mip_lod_bias
        };
        let clamped = raw_lambda.clamp(samp_min_lod, samp_max_lod).clamp(0.0, max_mip);
        // Vulkan Spec §16.9.2: for VK_SAMPLER_MIPMAP_MODE_NEAREST, OpImageQueryLod.x returns
        // the integer mip level `d_l = clamp(ceil(lambda_prime + 0.5) - 1, 0, max_mip)`.
        let mip_sel = if samp.mipmap_mode == 0 {
            if clamped <= 0.5 {
                0.0
            } else {
                ((clamped + 0.5).ceil() - 1.0).clamp(0.0, max_mip)
            }
        } else {
            clamped
        };
        unsafe {
            *out_xy4.add(0 * 4 + lane) = mip_sel;
            *out_xy4.add(1 * 4 + lane) = raw_lambda;
        }
    }
}

/// 4-lane integer texel fetch (`OpImageFetch` / `OpImageRead` on 1D/2D/2DArray/3D/Buffer).
pub extern "C" fn vrooom_image_fetch_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        unsafe {
            for i in 0..16 {
                *out_rgba4.add(i) = 0.0;
            }
        }
        return;
    };
    let xs = unsafe { core::slice::from_raw_parts(x4, 4) };
    let ys = unsafe { core::slice::from_raw_parts(y4, 4) };
    let extra = if lod_or_layer4.is_null() {
        &[0i32; 4][..]
    } else {
        unsafe { core::slice::from_raw_parts(lod_or_layer4, 4) }
    };
    let has_lod = (flags & SAMPLE_FLAG_EXPLICIT_LOD) != 0;
    let has_sample = (flags & SAMPLE_FLAG_HAS_SAMPLE) != 0;
    let is_arrayed = (flags & SAMPLE_FLAG_ARRAYED) != 0;
    let is_3d = (flags & SAMPLE_FLAG_DIM_3D) != 0 || img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_1d = (flags & SAMPLE_FLAG_DIM_1D) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_buf = (flags & SAMPLE_FLAG_DIM_BUFFER) != 0 || img.view_type == VIEW_TYPE_BUFFER;

    // Fast path for 2D mip-0 `subpassLoad` / `texelFetch` (both non-arrayed and uniform-layer
    // arrayed/multiview `subpassLoad`, both 1× and uniform-sample MSAA) across common render-target,
    // OIT (`RGBA16F`, `R16F`, `R8`), and depth (`D32F`, `D32F_S8`) formats.
    let uniform_layer = if !is_arrayed {
        Some(0u32)
    } else if extra[0] >= 0
        && (extra[0] as u32) < img.layer_count.max(1)
        && extra[1] == extra[0]
        && extra[2] == extra[0]
        && extra[3] == extra[0]
    {
        Some(extra[0] as u32)
    } else {
        None
    };
    let sample_lanes = if has_sample {
        if is_arrayed {
            unsafe {
                [
                    (*out_rgba4).to_bits() as i32,
                    (*out_rgba4.add(1)).to_bits() as i32,
                    (*out_rgba4.add(2)).to_bits() as i32,
                    (*out_rgba4.add(3)).to_bits() as i32,
                ]
            }
        } else {
            [extra[0], extra[1], extra[2], extra[3]]
        }
    } else {
        [0i32; 4]
    };
    let msaa_uniform_sample = has_sample
        && img.samples > 1
        && sample_lanes[0] >= 0
        && (sample_lanes[0] as u32) < img.samples
        && sample_lanes[1] == sample_lanes[0]
        && sample_lanes[2] == sample_lanes[0]
        && sample_lanes[3] == sample_lanes[0];
    let uniform_lod = if !has_lod {
        Some(0u32)
    } else if !has_sample {
        let lod_lanes = if is_arrayed {
            unsafe {
                [
                    (*out_rgba4).to_bits() as i32,
                    (*out_rgba4.add(1)).to_bits() as i32,
                    (*out_rgba4.add(2)).to_bits() as i32,
                    (*out_rgba4.add(3)).to_bits() as i32,
                ]
            }
        } else {
            [extra[0], extra[1], extra[2], extra[3]]
        };
        if lod_lanes[0] >= 0
            && (lod_lanes[0] as u32) < img.mip_count.max(1)
            && lod_lanes[1] == lod_lanes[0]
            && lod_lanes[2] == lod_lanes[0]
            && lod_lanes[3] == lod_lanes[0]
        {
            Some(lod_lanes[0] as u32)
        } else {
            None
        }
    } else {
        None
    };
    let stencil_only = (img.aspect_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0
        && (img.aspect_mask & VK_IMAGE_ASPECT_DEPTH_BIT) == 0;
    if !is_buf
        && !is_1d
        && !is_3d
        && uniform_layer.is_some()
        && uniform_lod.is_some()
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && (img.chroma_flags & IMG_CHROMA_UNCACHED_RO) == 0
        && ((!has_sample && img.samples <= 1) || msaa_uniform_sample)
        && is_identity_swizzle(img.swizzle)
        && !img.ptr.is_null()
        && ((stencil_only
            && matches!(
                img.format,
                VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_D32_SFLOAT_S8_UINT | VK_FORMAT_S8_UINT
            ))
            || (!stencil_only
                && matches!(
                    img.format,
                    VK_FORMAT_A2B10G10R10_UNORM_PACK32
                        | VK_FORMAT_R8G8B8A8_UNORM
                        | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                        | VK_FORMAT_B8G8R8A8_UNORM
                        | VK_FORMAT_R16G16B16A16_SFLOAT
                        | VK_FORMAT_R16G16_SFLOAT
                        | VK_FORMAT_R16_SFLOAT
                        | VK_FORMAT_R16_UINT
                        | VK_FORMAT_R32_UINT
                        | VK_FORMAT_R8_UNORM
                        | VK_FORMAT_D32_SFLOAT
                        | VK_FORMAT_D32_SFLOAT_S8_UINT
                        | VK_FORMAT_D24_UNORM_S8_UINT
                        | VK_FORMAT_X8_D24_UNORM_PACK32
                )))
    {
        let layer_idx = uniform_layer.unwrap();
        let abs_mip = (img.base_mip + uniform_lod.unwrap()).min((MAX_MIP_LEVELS - 1) as u32);
        let mw = mip_dim(img.width, abs_mip) as i32;
        let mh = mip_dim(img.height, abs_mip) as i32;
        let stride = img.mip_strides[abs_mip as usize] as usize;
        let sample_off = if msaa_uniform_sample {
            (sample_lanes[0] as u64).saturating_mul(img.sample_stride)
        } else {
            0
        };
        let base_off_u64 = ((img.base_layer + layer_idx) as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(sample_off)
            .saturating_add(img.mip_offsets[abs_mip as usize]);
        let bpp = img.bpp as usize;
        let plane_end = if mw > 0 && mh > 0 {
            base_off_u64
                .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
                .saturating_add((mw as u64).saturating_mul(bpp as u64))
        } else {
            base_off_u64
        };
        if plane_end <= img.size {
            crate::hist::record_img_op(
                crate::hist::ImgOpKind::Fetch,
                crate::hist::ImgOpPath::QuadFast,
                img,
                has_lod,
                4,
            );
            let base_ptr = unsafe { img.ptr.add(base_off_u64 as usize) };
            unsafe {
                if stencil_only {
                    let s_off = match img.format {
                        VK_FORMAT_D16_UNORM_S8_UINT => 2usize,
                        VK_FORMAT_D24_UNORM_S8_UINT => 3usize,
                        VK_FORMAT_D32_SFLOAT_S8_UINT => 4usize,
                        _ => 0usize,
                    };
                    if bpp > s_off {
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            let sv = if x >= 0 && x < mw && y >= 0 && y < mh {
                                (*base_ptr.add((y as usize) * stride + (x as usize) * bpp + s_off))
                                    as u32
                            } else {
                                0u32
                            };
                            *out_rgba4.add(lane) = f32::from_bits(sv);
                            *out_rgba4.add(4 + lane) = 0.0;
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = f32::from_bits(1);
                        }
                        return;
                    }
                }
                match img.format {
                    VK_FORMAT_R16G16B16A16_SFLOAT if bpp == 8 => {
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 8);
                                let bits = core::ptr::read_unaligned(p as *const u64);
                                if bits == 0 {
                                    *out_rgba4.add(lane) = 0.0;
                                    *out_rgba4.add(4 + lane) = 0.0;
                                    *out_rgba4.add(8 + lane) = 0.0;
                                    *out_rgba4.add(12 + lane) = 0.0;
                                } else {
                                    *out_rgba4.add(lane) = f16_to_f32_bits(bits as u16);
                                    *out_rgba4.add(4 + lane) =
                                        f16_to_f32_bits((bits >> 16) as u16);
                                    *out_rgba4.add(8 + lane) =
                                        f16_to_f32_bits((bits >> 32) as u16);
                                    *out_rgba4.add(12 + lane) =
                                        f16_to_f32_bits((bits >> 48) as u16);
                                }
                            } else {
                                *out_rgba4.add(lane) = 0.0;
                                *out_rgba4.add(4 + lane) = 0.0;
                                *out_rgba4.add(8 + lane) = 0.0;
                                *out_rgba4.add(12 + lane) = 1.0;
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R16G16_SFLOAT if bpp == 4 => {
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let bits = core::ptr::read_unaligned(
                                    base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                        as *const u32,
                                );
                                *out_rgba4.add(lane) = f16_to_f32_bits(bits as u16);
                                *out_rgba4.add(4 + lane) = f16_to_f32_bits((bits >> 16) as u16);
                            } else {
                                *out_rgba4.add(lane) = 0.0;
                                *out_rgba4.add(4 + lane) = 0.0;
                            }
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = 1.0;
                        }
                        return;
                    }
                    VK_FORMAT_R16_UINT if bpp == 2 => {
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            let v = if x >= 0 && x < mw && y >= 0 && y < mh {
                                core::ptr::read_unaligned(
                                    base_ptr.add((y as usize) * stride + (x as usize) * 2)
                                        as *const u16,
                                ) as u32
                            } else {
                                0u32
                            };
                            *out_rgba4.add(lane) = f32::from_bits(v);
                            *out_rgba4.add(4 + lane) = 0.0;
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = f32::from_bits(1);
                        }
                        return;
                    }
                    VK_FORMAT_R32_UINT if bpp == 4 => {
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            let v = if x >= 0 && x < mw && y >= 0 && y < mh {
                                core::ptr::read_unaligned(
                                    base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                        as *const u32,
                                )
                            } else {
                                0u32
                            };
                            *out_rgba4.add(lane) = f32::from_bits(v);
                            *out_rgba4.add(4 + lane) = 0.0;
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = f32::from_bits(1);
                        }
                        return;
                    }
                    VK_FORMAT_D24_UNORM_S8_UINT | VK_FORMAT_X8_D24_UNORM_PACK32 if bpp == 4 => {
                        const INV_D24: f32 = 1.0 / 16_777_215.0;
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            let d = if x >= 0 && x < mw && y >= 0 && y < mh {
                                let v = core::ptr::read_unaligned(
                                    base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                        as *const u32,
                                ) & 0x00FF_FFFF;
                                (v as f32) * INV_D24
                            } else {
                                0.0
                            };
                            *out_rgba4.add(lane) = d;
                            *out_rgba4.add(4 + lane) = 0.0;
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = 1.0;
                        }
                        return;
                    }
                    VK_FORMAT_R16_SFLOAT if bpp == 2 => {
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            let r = if x >= 0 && x < mw && y >= 0 && y < mh {
                                let h = core::ptr::read_unaligned(
                                    base_ptr.add((y as usize) * stride + (x as usize) * 2)
                                        as *const u16,
                                );
                                if h == 0 {
                                    0.0
                                } else {
                                    f16_to_f32_bits(h)
                                }
                            } else {
                                0.0
                            };
                            *out_rgba4.add(lane) = r;
                            *out_rgba4.add(4 + lane) = 0.0;
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = 1.0;
                        }
                        return;
                    }
                    VK_FORMAT_R8_UNORM if bpp == 1 => {
                        const INV255: f32 = 1.0 / 255.0;
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            let r = if x >= 0 && x < mw && y >= 0 && y < mh {
                                (*base_ptr.add((y as usize) * stride + (x as usize))) as f32
                                    * INV255
                            } else {
                                0.0
                            };
                            *out_rgba4.add(lane) = r;
                            *out_rgba4.add(4 + lane) = 0.0;
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = 1.0;
                        }
                        return;
                    }
                    VK_FORMAT_D32_SFLOAT if bpp == 4 => {
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            let d = if x >= 0 && x < mw && y >= 0 && y < mh {
                                core::ptr::read_unaligned(
                                    base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                        as *const f32,
                                )
                            } else {
                                0.0
                            };
                            *out_rgba4.add(lane) = d;
                            *out_rgba4.add(4 + lane) = 0.0;
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = 1.0;
                        }
                        return;
                    }
                    VK_FORMAT_D32_SFLOAT_S8_UINT if bpp == 8 => {
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            let d = if x >= 0 && x < mw && y >= 0 && y < mh {
                                core::ptr::read_unaligned(
                                    base_ptr.add((y as usize) * stride + (x as usize) * 8)
                                        as *const f32,
                                )
                            } else {
                                0.0
                            };
                            *out_rgba4.add(lane) = d;
                            *out_rgba4.add(4 + lane) = 0.0;
                            *out_rgba4.add(8 + lane) = 0.0;
                            *out_rgba4.add(12 + lane) = 1.0;
                        }
                        return;
                    }
                    VK_FORMAT_A2B10G10R10_UNORM_PACK32
                    | VK_FORMAT_R8G8B8A8_UNORM
                    | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                    | VK_FORMAT_B8G8R8A8_UNORM
                        if bpp == 4 =>
                    {
                        let mut p = [0u32; 4];
                        let mut in_bounds = 0u8;
                        for lane in 0..4 {
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                in_bounds |= 1u8 << lane;
                                p[lane] = core::ptr::read_unaligned(
                                    base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                        as *const u32,
                                );
                            }
                        }
                        match img.format {
                            VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                                const INV1023: f32 = 1.0 / 1023.0;
                                const INV3: f32 = 1.0 / 3.0;
                                for lane in 0..4 {
                                    if (in_bounds & (1u8 << lane)) != 0 {
                                        let v = p[lane];
                                        *out_rgba4.add(lane) = (v & 0x3FF) as f32 * INV1023;
                                        *out_rgba4.add(4 + lane) =
                                            ((v >> 10) & 0x3FF) as f32 * INV1023;
                                        *out_rgba4.add(8 + lane) =
                                            ((v >> 20) & 0x3FF) as f32 * INV1023;
                                        *out_rgba4.add(12 + lane) = (v >> 30) as f32 * INV3;
                                    } else {
                                        *out_rgba4.add(lane) = 0.0;
                                        *out_rgba4.add(4 + lane) = 0.0;
                                        *out_rgba4.add(8 + lane) = 0.0;
                                        *out_rgba4.add(12 + lane) = 1.0;
                                    }
                                }
                            }
                            VK_FORMAT_B8G8R8A8_UNORM => {
                                const INV255: f32 = 1.0 / 255.0;
                                for lane in 0..4 {
                                    if (in_bounds & (1u8 << lane)) != 0 {
                                        let v = p[lane];
                                        *out_rgba4.add(lane) = ((v >> 16) & 0xFF) as f32 * INV255;
                                        *out_rgba4.add(4 + lane) =
                                            ((v >> 8) & 0xFF) as f32 * INV255;
                                        *out_rgba4.add(8 + lane) = (v & 0xFF) as f32 * INV255;
                                        *out_rgba4.add(12 + lane) = (v >> 24) as f32 * INV255;
                                    } else {
                                        *out_rgba4.add(lane) = 0.0;
                                        *out_rgba4.add(4 + lane) = 0.0;
                                        *out_rgba4.add(8 + lane) = 0.0;
                                        *out_rgba4.add(12 + lane) = 1.0;
                                    }
                                }
                            }
                            _ => {
                                const INV255: f32 = 1.0 / 255.0;
                                for lane in 0..4 {
                                    if (in_bounds & (1u8 << lane)) != 0 {
                                        let v = p[lane];
                                        *out_rgba4.add(lane) = (v & 0xFF) as f32 * INV255;
                                        *out_rgba4.add(4 + lane) =
                                            ((v >> 8) & 0xFF) as f32 * INV255;
                                        *out_rgba4.add(8 + lane) =
                                            ((v >> 16) & 0xFF) as f32 * INV255;
                                        *out_rgba4.add(12 + lane) = (v >> 24) as f32 * INV255;
                                    } else {
                                        *out_rgba4.add(lane) = 0.0;
                                        *out_rgba4.add(4 + lane) = 0.0;
                                        *out_rgba4.add(8 + lane) = 0.0;
                                        *out_rgba4.add(12 + lane) = 1.0;
                                    }
                                }
                            }
                        }
                        return;
                    }
                    _ => {}
                }
            }
        }
    }

    crate::hist::record_img_op(
        crate::hist::ImgOpKind::Fetch,
        crate::hist::ImgOpPath::Generic,
        img,
        has_lod,
        4,
    );
    // If BOTH 3D/arrayed AND (explicit lod or sample index), caller placed aux4 in out_rgba4[0..4] (as i32 bits) before call.
    let mut aux_val = [0i32; 4];
    if (has_lod || has_sample) && (is_3d || is_arrayed) {
        unsafe {
            for l in 0..4 {
                aux_val[l] = (*out_rgba4.add(l)).to_bits() as i32;
            }
        }
    }

    let read_fn = get_texel_read_fn(img);
    let is_int = is_integer_image(img);
    let oob_a = if is_int { f32::from_bits(1) } else { 1.0 };
    let mip_limit = img.mip_count.max(1);
    let layer_limit = img.layer_count.max(1);

    for lane in 0..4 {
        let mut oob = false;
        let mip = if is_buf || has_sample {
            0
        } else if has_lod && (is_3d || is_arrayed) {
            let raw = aux_val[lane];
            if raw < 0 || (raw as u32) >= mip_limit {
                oob = true;
                0
            } else {
                raw as u32
            }
        } else if has_lod {
            let raw = extra[lane];
            if raw < 0 || (raw as u32) >= mip_limit {
                oob = true;
                0
            } else {
                raw as u32
            }
        } else {
            0
        };
        let sample = if has_sample {
            let raw_s = if is_3d || is_arrayed {
                aux_val[lane]
            } else {
                extra[lane]
            };
            if raw_s < 0 || (raw_s as u32) >= img.samples.max(1) {
                oob = true;
                0
            } else {
                raw_s as u32
            }
        } else {
            0
        };
        let (y, layer, z) = if is_buf {
            (0, 0, 0)
        } else if is_1d {
            let lyr = if is_arrayed {
                let raw = ys[lane];
                if raw < 0 || (raw as u32) >= layer_limit {
                    oob = true;
                    0
                } else {
                    raw as u32
                }
            } else {
                0
            };
            (0, lyr, 0)
        } else if is_3d {
            (ys[lane], 0, extra[lane])
        } else {
            let lyr = if is_arrayed {
                let raw = extra[lane];
                if raw < 0 || (raw as u32) >= layer_limit {
                    oob = true;
                    0
                } else {
                    raw as u32
                }
            } else {
                0
            };
            (ys[lane], lyr, 0)
        };
        if oob {
            unsafe {
                *out_rgba4.add(0 * 4 + lane) = 0.0;
                *out_rgba4.add(1 * 4 + lane) = 0.0;
                *out_rgba4.add(2 * 4 + lane) = 0.0;
                *out_rgba4.add(3 * 4 + lane) = oob_a;
            }
            continue;
        }
        let c = unsafe {
            read_texel_with_fn_sample(img, read_fn, is_int, mip, layer, sample, xs[lane], y, z)
        };
        unsafe {
            *out_rgba4.add(0 * 4 + lane) = c[0];
            *out_rgba4.add(1 * 4 + lane) = c[1];
            *out_rgba4.add(2 * 4 + lane) = c[2];
            *out_rgba4.add(3 * 4 + lane) = c[3];
        }
    }
}

/// 4-lane masked storage image / storage texel buffer store (`OpImageWrite`), with optional MSAA `sample4`.
pub extern "C" fn vrooom_image_write_quad(
    desc: *const DescriptorTable,
    img_sb: u32,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        return;
    };
    let xs = unsafe { core::slice::from_raw_parts(x4, 4) };
    let ys = unsafe { core::slice::from_raw_parts(y4, 4) };
    let ms = unsafe { core::slice::from_raw_parts(mask4, 4) };
    let vals = unsafe { core::slice::from_raw_parts(rgba4, 16) };
    let layer_limit = img.layer_count.max(1);
    let is_3d = img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_1d_arr = img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_2d_arr = img.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE
        || img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;

    // Fast path for non-arrayed 2D linear storage image writes (`screen_effects.comp`, `ssao_*`!).
    if layer_or_z4.is_null()
        && sample4.is_null()
        && img.view_type != VIEW_TYPE_BUFFER
        && img.view_type != VK_IMAGE_VIEW_TYPE_1D
        && !is_1d_arr
        && !is_3d
        && !is_2d_arr
        && img.layout_kind == IMG_LAYOUT_LINEAR
        && !img.ptr.is_null()
        && matches!(
            img.format,
            VK_FORMAT_R8G8B8A8_UNORM
                | VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | VK_FORMAT_B8G8R8A8_UNORM
                | VK_FORMAT_A2B10G10R10_UNORM_PACK32
                | VK_FORMAT_R16G16_SFLOAT
                | VK_FORMAT_R8_UNORM
                | VK_FORMAT_R16G16B16A16_SFLOAT
                | VK_FORMAT_R32G32B32A32_SFLOAT
        )
    {
        let abs_mip = img.base_mip.min((MAX_MIP_LEVELS - 1) as u32);
        let mw = mip_dim(img.width, abs_mip) as i32;
        let mh = mip_dim(img.height, abs_mip) as i32;
        let stride = img.mip_strides[abs_mip as usize] as usize;
        let bpp = img.bpp as usize;
        let base_off_u64 = (img.base_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offsets[abs_mip as usize]);
        let plane_end = if mw > 0 && mh > 0 {
            base_off_u64
                .saturating_add(((mh - 1) as u64).saturating_mul(stride as u64))
                .saturating_add((mw as u64).saturating_mul(bpp as u64))
        } else {
            base_off_u64
        };
        if plane_end <= img.size {
            crate::hist::record_img_op(
                crate::hist::ImgOpKind::Write,
                crate::hist::ImgOpPath::QuadFast,
                img,
                false,
                4,
            );
            let base_ptr = unsafe { img.ptr.add(base_off_u64 as usize) };
            unsafe {
                match img.format {
                    VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_A8B8G8R8_UNORM_PACK32 if bpp == 4 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let r = f32_to_u8(vals[lane]) as u32;
                                let g = f32_to_u8(vals[4 + lane]) as u32;
                                let b = f32_to_u8(vals[8 + lane]) as u32;
                                let a = f32_to_u8(vals[12 + lane]) as u32;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                    as *mut u32;
                                core::ptr::write_unaligned(p, r | (g << 8) | (b << 16) | (a << 24));
                            }
                        }
                        return;
                    }
                    VK_FORMAT_B8G8R8A8_UNORM if bpp == 4 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let r = f32_to_u8(vals[lane]) as u32;
                                let g = f32_to_u8(vals[4 + lane]) as u32;
                                let b = f32_to_u8(vals[8 + lane]) as u32;
                                let a = f32_to_u8(vals[12 + lane]) as u32;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                    as *mut u32;
                                core::ptr::write_unaligned(p, b | (g << 8) | (r << 16) | (a << 24));
                            }
                        }
                        return;
                    }
                    VK_FORMAT_A2B10G10R10_UNORM_PACK32 if bpp == 4 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let r = (vals[lane].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
                                let g =
                                    (vals[4 + lane].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
                                let b =
                                    (vals[8 + lane].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
                                let a = (vals[12 + lane].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                    as *mut u32;
                                core::ptr::write_unaligned(
                                    p,
                                    r | (g << 10) | (b << 20) | (a << 30),
                                );
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R16G16_SFLOAT if bpp == 4 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let lo = f32_to_f16_bits(vals[lane]) as u32;
                                let hi = f32_to_f16_bits(vals[4 + lane]) as u32;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 4)
                                    as *mut u32;
                                core::ptr::write_unaligned(p, lo | (hi << 16));
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R8_UNORM if bpp == 1 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                *base_ptr.add((y as usize) * stride + (x as usize)) =
                                    f32_to_u8(vals[lane]);
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R16G16B16A16_SFLOAT if bpp == 8 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let w0 = f32_to_f16_bits(vals[lane]) as u64;
                                let w1 = f32_to_f16_bits(vals[4 + lane]) as u64;
                                let w2 = f32_to_f16_bits(vals[8 + lane]) as u64;
                                let w3 = f32_to_f16_bits(vals[12 + lane]) as u64;
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 8)
                                    as *mut u64;
                                core::ptr::write_unaligned(
                                    p,
                                    w0 | (w1 << 16) | (w2 << 32) | (w3 << 48),
                                );
                            }
                        }
                        return;
                    }
                    VK_FORMAT_R32G32B32A32_SFLOAT if bpp == 16 => {
                        for lane in 0..4 {
                            if ms[lane] == 0 {
                                continue;
                            }
                            let x = xs[lane];
                            let y = ys[lane];
                            if x >= 0 && x < mw && y >= 0 && y < mh {
                                let p = base_ptr.add((y as usize) * stride + (x as usize) * 16)
                                    as *mut f32;
                                core::ptr::write_unaligned(p, vals[lane]);
                                core::ptr::write_unaligned(p.add(1), vals[4 + lane]);
                                core::ptr::write_unaligned(p.add(2), vals[8 + lane]);
                                core::ptr::write_unaligned(p.add(3), vals[12 + lane]);
                            }
                        }
                        return;
                    }
                    _ => {}
                }
            }
        }
    }

    crate::hist::record_img_op(
        crate::hist::ImgOpKind::Write,
        crate::hist::ImgOpPath::Generic,
        img,
        false,
        4,
    );
    let write_fn = get_texel_write_fn(img);

    for lane in 0..4 {
        if ms[lane] == 0 {
            continue;
        }
        let sample = if sample4.is_null() {
            0u32
        } else {
            let s = unsafe { *sample4.add(lane) };
            if s < 0 || (s as u32) >= img.samples.max(1) {
                continue;
            }
            s as u32
        };
        let z_or_l = if layer_or_z4.is_null() {
            0
        } else {
            unsafe { *layer_or_z4.add(lane) }
        };
        let (y, layer, z) = if img.view_type == VIEW_TYPE_BUFFER
            || img.view_type == VK_IMAGE_VIEW_TYPE_1D
        {
            (0, 0, 0)
        } else if is_1d_arr {
            if ys[lane] < 0 || (ys[lane] as u32) >= layer_limit {
                continue;
            }
            (0, ys[lane] as u32, 0)
        } else if is_3d {
            (ys[lane], 0, z_or_l)
        } else if is_2d_arr {
            if z_or_l < 0 || (z_or_l as u32) >= layer_limit {
                continue;
            }
            (ys[lane], z_or_l as u32, 0)
        } else {
            (ys[lane], 0, 0)
        };
        let c = [
            vals[0 * 4 + lane],
            vals[1 * 4 + lane],
            vals[2 * 4 + lane],
            vals[3 * 4 + lane],
        ];
        unsafe {
            write_texel_with_fn_sample(img, write_fn, 0, layer, sample, xs[lane], y, z, c);
        }
    }
}

/// Query sample count for `OpImageQuerySamples` (`textureSamples` / `imageSamples`).
pub extern "C" fn vrooom_image_query_samples(desc: *const DescriptorTable, img_sb: u32) -> i32 {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        return 1;
    };
    img.samples.max(1) as i32
}

/// Query `[mip_width, mip_height, depth_or_layers, mip_count]` for `OpImageQuerySize[Lod]/Levels`.
pub extern "C" fn vrooom_image_query_size(
    desc: *const DescriptorTable,
    img_sb: u32,
    lod: i32,
    out_whdl: *mut i32,
) {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        unsafe {
            for i in 0..4 {
                *out_whdl.add(i) = 0;
            }
        }
        return;
    };
    let clamped_lod = (lod.max(0) as u32).min(img.mip_count.max(1) - 1);
    let abs_mip = img.base_mip + clamped_lod;
    let third = if img.view_type == VK_IMAGE_VIEW_TYPE_3D {
        mip_dim(img.depth, abs_mip) as i32
    } else if img.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY {
        (img.layer_count / 6).max(1) as i32
    } else {
        img.layer_count.max(1) as i32
    };
    let h_out = if img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY {
        img.layer_count.max(1) as i32
    } else {
        mip_dim(img.height, abs_mip) as i32
    };
    unsafe {
        *out_whdl.add(0) = mip_dim(img.width, abs_mip) as i32;
        *out_whdl.add(1) = h_out;
        *out_whdl.add(2) = third;
        *out_whdl.add(3) = img.mip_count.max(1) as i32;
    }
}

// Atomic opcode tags shared with compiler.rs
pub const ATOMIC_OP_LOAD: u32 = 0;
pub const ATOMIC_OP_STORE: u32 = 1;
pub const ATOMIC_OP_EXCHANGE: u32 = 2;
pub const ATOMIC_OP_COMPARE_EXCHANGE: u32 = 3;
pub const ATOMIC_OP_IADD: u32 = 4;
pub const ATOMIC_OP_ISUB: u32 = 5;
pub const ATOMIC_OP_SMIN: u32 = 6;
pub const ATOMIC_OP_UMIN: u32 = 7;
pub const ATOMIC_OP_SMAX: u32 = 8;
pub const ATOMIC_OP_UMAX: u32 = 9;
pub const ATOMIC_OP_AND: u32 = 10;
pub const ATOMIC_OP_OR: u32 = 11;
pub const ATOMIC_OP_XOR: u32 = 12;

/// Bounds-checked 32-bit SSBO atomic operation callable from Cranelift JIT.
pub extern "C" fn vrooom_atomic_u32(
    base_ptr: *mut u8,
    buf_size: u64,
    byte_off: u32,
    op_code: u32,
    val: u32,
    cmp: u32,
) -> u32 {
    if base_ptr.is_null() || (byte_off as u64).saturating_add(4) > buf_size {
        return 0;
    }
    let ptr = unsafe { base_ptr.add(byte_off as usize) };
    if ((ptr as usize) & 3) != 0 {
        return 0;
    }
    let atom = unsafe { &*(ptr as *const AtomicU32) };
    match op_code {
        ATOMIC_OP_LOAD => atom.load(Ordering::SeqCst),
        ATOMIC_OP_STORE => {
            atom.store(val, Ordering::SeqCst);
            0
        }
        ATOMIC_OP_EXCHANGE => atom.swap(val, Ordering::SeqCst),
        ATOMIC_OP_COMPARE_EXCHANGE => match atom.compare_exchange(
            cmp,
            val,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(prev) | Err(prev) => prev,
        },
        ATOMIC_OP_IADD => atom.fetch_add(val, Ordering::SeqCst),
        ATOMIC_OP_ISUB => atom.fetch_sub(val, Ordering::SeqCst),
        ATOMIC_OP_UMIN => atom.fetch_min(val, Ordering::SeqCst),
        ATOMIC_OP_UMAX => atom.fetch_max(val, Ordering::SeqCst),
        ATOMIC_OP_SMIN => {
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = ((cur as i32).min(val as i32)) as u32;
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_SMAX => {
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = ((cur as i32).max(val as i32)) as u32;
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_AND => atom.fetch_and(val, Ordering::SeqCst),
        ATOMIC_OP_OR => atom.fetch_or(val, Ordering::SeqCst),
        ATOMIC_OP_XOR => atom.fetch_xor(val, Ordering::SeqCst),
        _ => 0,
    }
}

/// Bounds-checked 64-bit SSBO / Workgroup / BDA / Image atomic operation callable from Cranelift JIT.
pub extern "C" fn vrooom_atomic_u64(
    base_ptr: *mut u8,
    buf_size: u64,
    byte_off: u32,
    op_code: u32,
    val: u64,
    cmp: u64,
) -> u64 {
    if base_ptr.is_null() || (byte_off as u64).saturating_add(8) > buf_size {
        return 0;
    }
    let ptr = unsafe { base_ptr.add(byte_off as usize) };
    if ((ptr as usize) & 7) != 0 {
        return 0;
    }
    let atom = unsafe { &*(ptr as *const AtomicU64) };
    match op_code {
        ATOMIC_OP_LOAD => atom.load(Ordering::SeqCst),
        ATOMIC_OP_STORE => {
            atom.store(val, Ordering::SeqCst);
            0
        }
        ATOMIC_OP_EXCHANGE => atom.swap(val, Ordering::SeqCst),
        ATOMIC_OP_COMPARE_EXCHANGE => match atom.compare_exchange(
            cmp,
            val,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(prev) | Err(prev) => prev,
        },
        ATOMIC_OP_IADD => atom.fetch_add(val, Ordering::SeqCst),
        ATOMIC_OP_ISUB => atom.fetch_sub(val, Ordering::SeqCst),
        ATOMIC_OP_UMIN => atom.fetch_min(val, Ordering::SeqCst),
        ATOMIC_OP_UMAX => atom.fetch_max(val, Ordering::SeqCst),
        ATOMIC_OP_SMIN => {
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = ((cur as i64).min(val as i64)) as u64;
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_SMAX => {
            let mut cur = atom.load(Ordering::SeqCst);
            loop {
                let next = ((cur as i64).max(val as i64)) as u64;
                match atom.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                    Ok(prev) => return prev,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        ATOMIC_OP_AND => atom.fetch_and(val, Ordering::SeqCst),
        ATOMIC_OP_OR => atom.fetch_or(val, Ordering::SeqCst),
        ATOMIC_OP_XOR => atom.fetch_xor(val, Ordering::SeqCst),
        _ => 0,
    }
}

/// Resolve raw `*mut u8` texel address for `OpImageTexelPointer` (`imageAtomic*`).
/// Returns null if out of bounds or unbound.
pub extern "C" fn vrooom_image_texel_ptr(
    desc: *const DescriptorTable,
    img_sb: u32,
    x: i32,
    y: i32,
    z_or_layer: i32,
    sample: i32,
    flags: u32,
) -> *mut u8 {
    let Some((img, _)) = lookup_img_samp(desc, img_sb, 0) else {
        return core::ptr::null_mut();
    };
    let is_buf = (flags & SAMPLE_FLAG_DIM_BUFFER) != 0 || img.view_type == VIEW_TYPE_BUFFER;
    let is_1d = (flags & SAMPLE_FLAG_DIM_1D) != 0
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D
        || img.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    let is_3d = (flags & SAMPLE_FLAG_DIM_3D) != 0 || img.view_type == VK_IMAGE_VIEW_TYPE_3D;
    let is_arrayed = (flags & SAMPLE_FLAG_ARRAYED) != 0;
    let has_sample = (flags & SAMPLE_FLAG_HAS_SAMPLE) != 0;
    let layer_limit = img.layer_count.max(1);

    let sample_idx = if has_sample || img.samples > 1 {
        if sample < 0 || (sample as u32) >= img.samples.max(1) {
            return core::ptr::null_mut();
        }
        sample as u32
    } else {
        0
    };

    let (ey, layer, ez) = if is_buf {
        (0, 0, 0)
    } else if is_1d {
        let lyr = if is_arrayed {
            if y < 0 || (y as u32) >= layer_limit {
                return core::ptr::null_mut();
            }
            y as u32
        } else {
            0
        };
        (0, lyr, 0)
    } else if is_3d {
        (y, 0, z_or_layer)
    } else {
        let lyr = if is_arrayed {
            if z_or_layer < 0 || (z_or_layer as u32) >= layer_limit {
                return core::ptr::null_mut();
            }
            z_or_layer as u32
        } else {
            0
        };
        (y, lyr, 0)
    };
    let Some(base_off) = texel_byte_offset(img, 0, layer, x, ey, ez) else {
        return core::ptr::null_mut();
    };
    let sample_off = (sample_idx as usize).saturating_mul(img.sample_stride as usize);
    let Some(off) = base_off.checked_add(sample_off) else {
        return core::ptr::null_mut();
    };
    if off.saturating_add(img.bpp.max(1) as usize) > img.size as usize {
        return core::ptr::null_mut();
    }
    unsafe { img.ptr.add(off) }
}

// ============================================================================
// Non-Uniform Descriptor Indexing 4-Lane Waterfall Helpers
// (`VK_EXT_descriptor_indexing`: preserves 2x2 quad derivatives for
// `quadDivergentImplicitLod = VK_TRUE` and skips inactive/partially-bound lanes)
// ============================================================================

/// `vrooom_sample_2d_quad` for an image and sampler of a descriptor array, the same for the quad.
pub extern "C" fn vrooom_sample_2d_quad_shared(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    // SAFETY: the compiler passes the four-lane arrays of its scratch slot.
    unsafe { sample_2d_quad_dynamic(desc, img_sb, samp_sb, u4, v4, extra4, flags, out_rgba4) }
}

/// `vrooom_sample_2d_quad_shared` with a plan the shader keeps for the quads of its wave. `scratch`
/// holds `u4`, `v4`, `extra4` and, at `TEX_SCRATCH_OUT`, the result.
#[cfg(target_arch = "x86_64")]
pub(crate) extern "C" fn vrooom_sample_2d_quad_planned(
    plan: *mut crate::quad_avx2::Plan,
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    flags: u32,
    scratch: *mut f32,
) {
    // SAFETY: the compiler passes its own stack slots, and plans only for a CPU with AVX2, FMA and
    // F16C.
    unsafe {
        let plan = &mut *plan;
        if !plan.is_for(img_sb, samp_sb, flags) {
            let found = lookup_img_samp(desc, img_sb, samp_sb);
            *plan = crate::quad_avx2::Plan::new(found, img_sb, samp_sb, flags);
        }
        let (u4, v4, extra4) = (scratch, scratch.add(4), scratch.add(8));
        let out = scratch.byte_add(TEX_SCRATCH_OUT);
        if !plan.sample(u4, v4, extra4, out) {
            sample_2d_quad_dynamic(desc, img_sb, samp_sb, u4, v4, extra4, flags, out);
        }
    }
}

/// Whether shaders may call `vrooom_sample_2d_quad_planned`.
pub(crate) fn has_quad_plans() -> bool {
    #[cfg(target_arch = "x86_64")]
    return has_avx2_fma_f16c() && !kill_tex_enabled();
    #[cfg(not(target_arch = "x86_64"))]
    return false;
}

/// A sampling plan's room on a shader's stack, and what its first word holds while it is empty.
#[cfg(target_arch = "x86_64")]
pub(crate) const TEX_PLAN_BYTES: usize = core::mem::size_of::<crate::quad_avx2::Plan>();
#[cfg(not(target_arch = "x86_64"))]
pub(crate) const TEX_PLAN_BYTES: usize = 0;
/// No sample has all flags.
pub(crate) const NO_TEX_PLAN: u32 = u32::MAX;

/// Where the result goes in the scratch memory the compiler passes to sampling helpers.
#[cfg(target_arch = "x86_64")]
pub(crate) const TEX_SCRATCH_OUT: usize = 64;

/// One quad whose image and sampler were picked at run time: the SIMD kernel for them where there is
/// one, else the general sampler.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn sample_2d_quad_dynamic(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if let Some((img, samp)) = lookup_img_samp(desc, img_sb, samp_sb) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma_f16c()
            && !kill_tex_enabled()
            && crate::quad_avx2::sample_quad(img, samp, u4, v4, extra4, flags, out_rgba4)
        {
            return;
        }
        if let Some(kernel) = crate::sampler_jit::dynamic_quad_kernel(img, samp, flags) {
            return kernel(desc, img_sb, samp_sb, u4, v4, extra4, flags, out_rgba4);
        }
    }
    vrooom_sample_2d_quad(desc, img_sb, samp_sb, u4, v4, extra4, flags, out_rgba4);
}

pub extern "C" fn vrooom_sample_2d_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    samp_sb4: *const u32,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if out_rgba4.is_null() || img_sb4.is_null() || samp_sb4.is_null() || mask4.is_null() {
        return;
    }
    unsafe {
        let isbs = *(img_sb4 as *const [u32; 4]);
        let ssbs = *(samp_sb4 as *const [u32; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        if isbs == [isbs[0]; 4] && ssbs == [ssbs[0]; 4] {
            if m4 != [0; 4] {
                sample_2d_quad_dynamic(desc, isbs[0], ssbs[0], u4, v4, extra4, flags, out_rgba4);
            }
            for l in (0..4).filter(|&l| m4[l] == 0) {
                for c in 0..4 {
                    *out_rgba4.add(c * 4 + l) = 0.0;
                }
            }
            return;
        }
        let mut saved_in = [0.0f32; 64];
        core::ptr::copy_nonoverlapping(out_rgba4, saved_in.as_mut_ptr(), 64);
        let mut acc = [0.0f32; 16];
        let mut done = 0u8;
        for l in 0..4usize {
            if m4[l] == 0 || (done & (1u8 << l)) != 0 {
                continue;
            }
            let isb = isbs[l];
            let ssb = ssbs[l];
            let mut sub = 0u8;
            for k in l..4usize {
                if m4[k] != 0 && isbs[k] == isb && ssbs[k] == ssb {
                    sub |= 1u8 << k;
                }
            }
            done |= sub;
            let mut tmp = saved_in;
            sample_2d_quad_dynamic(desc, isb, ssb, u4, v4, extra4, flags, tmp.as_mut_ptr());
            for k in 0..4usize {
                if (sub & (1u8 << k)) != 0 {
                    for c in 0..4usize {
                        acc[c * 4 + k] = tmp[c * 4 + k];
                    }
                }
            }
        }
        core::ptr::copy_nonoverlapping(acc.as_ptr(), out_rgba4, 16);
    }
}

pub extern "C" fn vrooom_image_gather_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    samp_sb4: *const u32,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if out_rgba4.is_null() || img_sb4.is_null() || samp_sb4.is_null() || mask4.is_null() {
        return;
    }
    unsafe {
        let mut saved_in = [0.0f32; 16];
        core::ptr::copy_nonoverlapping(out_rgba4, saved_in.as_mut_ptr(), 16);
        let isbs = *(img_sb4 as *const [u32; 4]);
        let ssbs = *(samp_sb4 as *const [u32; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut acc = [0.0f32; 16];
        let mut done = 0u8;
        for l in 0..4usize {
            if m4[l] == 0 || (done & (1u8 << l)) != 0 {
                continue;
            }
            let isb = isbs[l];
            let ssb = ssbs[l];
            let mut sub = 0u8;
            for k in l..4usize {
                if m4[k] != 0 && isbs[k] == isb && ssbs[k] == ssb {
                    sub |= 1u8 << k;
                }
            }
            done |= sub;
            let mut tmp = saved_in;
            vrooom_image_gather_quad(desc, isb, ssb, u4, v4, extra4, flags, tmp.as_mut_ptr());
            for k in 0..4usize {
                if (sub & (1u8 << k)) != 0 {
                    for c in 0..4usize {
                        acc[c * 4 + k] = tmp[c * 4 + k];
                    }
                }
            }
        }
        core::ptr::copy_nonoverlapping(acc.as_ptr(), out_rgba4, 16);
    }
}

pub extern "C" fn vrooom_image_query_lod_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    samp_sb4: *const u32,
    mask4: *const i32,
    u4: *const f32,
    v4: *const f32,
    out_xy4: *mut f32,
) {
    if out_xy4.is_null() || img_sb4.is_null() || samp_sb4.is_null() || mask4.is_null() {
        return;
    }
    unsafe {
        let mut saved_w = [0.0f32; 4];
        core::ptr::copy_nonoverlapping(out_xy4, saved_w.as_mut_ptr(), 4);
        let isbs = *(img_sb4 as *const [u32; 4]);
        let ssbs = *(samp_sb4 as *const [u32; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut acc = [0.0f32; 8];
        let mut done = 0u8;
        for l in 0..4usize {
            if m4[l] == 0 || (done & (1u8 << l)) != 0 {
                continue;
            }
            let isb = isbs[l];
            let ssb = ssbs[l];
            let mut sub = 0u8;
            for k in l..4usize {
                if m4[k] != 0 && isbs[k] == isb && ssbs[k] == ssb {
                    sub |= 1u8 << k;
                }
            }
            done |= sub;
            let mut tmp = [0.0f32; 8];
            tmp[0..4].copy_from_slice(&saved_w);
            vrooom_image_query_lod_quad(desc, isb, ssb, u4, v4, tmp.as_mut_ptr());
            for k in 0..4usize {
                if (sub & (1u8 << k)) != 0 {
                    acc[k] = tmp[k];
                    acc[4 + k] = tmp[4 + k];
                }
            }
        }
        core::ptr::copy_nonoverlapping(acc.as_ptr(), out_xy4, 8);
    }
}

pub extern "C" fn vrooom_image_fetch_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    mask4: *const i32,
    x4: *const i32,
    y4: *const i32,
    lod_or_layer4: *const i32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    if out_rgba4.is_null() || img_sb4.is_null() || mask4.is_null() {
        return;
    }
    unsafe {
        let mut saved_in = [0.0f32; 16];
        core::ptr::copy_nonoverlapping(out_rgba4, saved_in.as_mut_ptr(), 16);
        let isbs = *(img_sb4 as *const [u32; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut acc = [0.0f32; 16];
        let mut done = 0u8;
        for l in 0..4usize {
            if m4[l] == 0 || (done & (1u8 << l)) != 0 {
                continue;
            }
            let isb = isbs[l];
            let mut sub = 0u8;
            for k in l..4usize {
                if m4[k] != 0 && isbs[k] == isb {
                    sub |= 1u8 << k;
                }
            }
            done |= sub;
            let mut tmp = saved_in;
            vrooom_image_fetch_quad(desc, isb, x4, y4, lod_or_layer4, flags, tmp.as_mut_ptr());
            for k in 0..4usize {
                if (sub & (1u8 << k)) != 0 {
                    for c in 0..4usize {
                        acc[c * 4 + k] = tmp[c * 4 + k];
                    }
                }
            }
        }
        core::ptr::copy_nonoverlapping(acc.as_ptr(), out_rgba4, 16);
    }
}

pub extern "C" fn vrooom_image_write_quad_nu(
    desc: *const DescriptorTable,
    img_sb4: *const u32,
    x4: *const i32,
    y4: *const i32,
    mask4: *const i32,
    rgba4: *const f32,
    layer_or_z4: *const i32,
    sample4: *const i32,
) {
    if img_sb4.is_null() || mask4.is_null() {
        return;
    }
    unsafe {
        let isbs = *(img_sb4 as *const [u32; 4]);
        let m4 = *(mask4 as *const [i32; 4]);
        let mut done = 0u8;
        for l in 0..4usize {
            if m4[l] == 0 || (done & (1u8 << l)) != 0 {
                continue;
            }
            let isb = isbs[l];
            let mut sub_mask = [0i32; 4];
            for k in l..4usize {
                if m4[k] != 0 && isbs[k] == isb {
                    sub_mask[k] = -1;
                    done |= 1u8 << k;
                }
            }
            vrooom_image_write_quad(
                desc,
                isb,
                x4,
                y4,
                sub_mask.as_ptr(),
                rgba4,
                layer_or_z4,
                sample4,
            );
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// Every format, addressing mode, filter and swizzle of the vector path against the general one.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn level_2d_vector_path_matches_general() {
        if !has_avx2_fma_f16c() {
            return;
        }
        let mut seed = 0x1234_5678u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let (w, h) = (13u32, 7u32);
        let mut taken = 0;
        for (format, bpp) in [
            (VK_FORMAT_R8_UNORM, 1u32),
            (VK_FORMAT_R8G8_UNORM, 2),
            (VK_FORMAT_R16_SFLOAT, 2),
            (VK_FORMAT_B8G8R8A8_UNORM, 4),
            (VK_FORMAT_R8G8B8A8_UNORM, 4),
            (VK_FORMAT_R16G16_SFLOAT, 4),
            (VK_FORMAT_R16G16B16A16_SFLOAT, 8),
        ] {
            // Two levels; halves stay below the infinities (bit 14 clear).
            let stride = w * bpp + 5;
            let mut data: Vec<u8> = (0..stride * h * 2).map(|_| rnd() as u8).collect();
            if matches!(
                format,
                VK_FORMAT_R16_SFLOAT | VK_FORMAT_R16G16_SFLOAT | VK_FORMAT_R16G16B16A16_SFLOAT
            ) {
                for row in data.chunks_mut(stride as usize) {
                    for half in row.chunks_mut(2).filter(|c| c.len() == 2) {
                        half[1] &= 0xBF;
                    }
                }
            }
            let mut img = DescriptorImageBinding {
                ptr: data.as_mut_ptr(),
                size: data.len() as u64,
                width: w,
                height: h,
                depth: 1,
                format,
                bpp,
                mip_count: 2,
                layer_count: 1,
                view_type: 1,
                samples: 1,
                ..Default::default()
            };
            img.mip_strides[0] = stride;
            img.mip_strides[1] = stride;
            img.mip_offsets[1] = (stride * h) as u64;
            for case in 0..40_000u32 {
                img.swizzle = if case % 3 == 0 { [1, 2, 4, 3] } else { [0; 4] };
                let samp = DescriptorSamplerBinding {
                    address_u: rnd() % 5,
                    address_v: rnd() % 5,
                    border_color: [0, 2, 4][(rnd() % 3) as usize],
                    unnormalized: u32::from(rnd() % 8 == 0),
                    ..Default::default()
                };
                let scale = if samp.unnormalized != 0 { 20.0 } else { 3.0 };
                let mut coord = || (rnd() as f32 / u32::MAX as f32 - 0.4) * scale;
                let (u, v) = (coord(), coord());
                let (mip, linear) = (case & 1, case & 2 != 0);
                let (ox, oy) = ((case % 5) as i32 - 2, (case % 7) as i32 - 3);
                let (fast, slow) = unsafe {
                    (
                        sample_level_2d_f16c(&img, &samp, mip, 0, u, v, ox, oy, linear),
                        sample_level_2d_general(
                            &img, &samp, mip, 0, u, v, ox, oy, linear, None, false,
                        ),
                    )
                };
                let Some(fast) = fast else { continue };
                taken += 1;
                for c in 0..4 {
                    let tol = 1e-5 * slow[c].abs().max(1.0);
                    assert!(
                        (fast[c] - slow[c]).abs() <= tol,
                        "format {format} case {case} channel {c}: {fast:?} against {slow:?}"
                    );
                }
            }
        }
        assert!(taken > 200_000, "the vector path took {taken} cases only");
    }

    #[test]
    fn avx2_srgb_ch8_accuracy_and_roundtrip() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let mut out = [0.0f32; 256];
        unsafe { wave_avx2::test_srgb_ch8_all_256(&mut out) };
        assert_eq!(out[0], 0.0, "sRGB 0 must decode to exact 0.0");
        assert_eq!(out[255], 1.0, "sRGB 255 must decode to exact 1.0");
        let mut max_lin_err = 0.0f32;
        let mut max_srgb_lsb = 0.0f32;
        for i in 0..256usize {
            let v = out[i];
            let exact = SRGB_TO_LINEAR_TABLE[i];
            max_lin_err = max_lin_err.max((v - exact).abs());
            let l = v.clamp(0.0, 1.0);
            let srgb_f = if l <= 0.0031308 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            } * 255.0;
            max_srgb_lsb = max_srgb_lsb.max((srgb_f - i as f32).abs());
            assert_eq!(
                srgb_f.round() as usize,
                i,
                "sRGB roundtrip mismatch at {i}: decoded={v}, exact={exact}, reencoded={srgb_f}"
            );
        }
        assert!(max_lin_err < 3.5e-4, "max_lin_err={max_lin_err}");
        assert!(max_srgb_lsb < 0.2, "max_srgb_lsb={max_srgb_lsb}");
    }

    #[test]
    fn avx2_a2b10g10r10_wave_matches_scalar_reference() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        let w = 8u32;
        let h = 8u32;
        let mut texels = vec![0u32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 137 + y * 53) & 0x3FF) as u32;
                let g = ((x * 71 + y * 199) & 0x3FF) as u32;
                let b = ((x * 211 + y * 97) & 0x3FF) as u32;
                let a = ((x + y) & 0x3) as u32;
                texels[(y * w + x) as usize] = r | (g << 10) | (b << 20) | (a << 30);
            }
        }
        let mut img = DescriptorImageBinding::default();
        img.ptr = texels.as_ptr() as *mut u8;
        img.size = (w * h * 4) as u64;
        img.width = w;
        img.height = h;
        img.depth = 1;
        img.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        img.bpp = 4;
        img.mip_count = 1;
        img.layer_count = 1;
        img.view_type = 1; // VK_IMAGE_VIEW_TYPE_2D
        img.mip_strides[0] = w * 4;
        img.layer_stride = (w * h * 4) as u64;

        for linear in [false, true] {
            for addr in [VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE] {
                let mut samp = DescriptorSamplerBinding::default();
                samp.mag_filter = u32::from(linear);
                samp.min_filter = u32::from(linear);
                samp.address_u = addr;
                samp.address_v = addr;
                samp.max_lod = 0.0;

                let mut req_avx = crate::runtime::TexWaveRequest {
                    img: &img,
                    samp: &samp,
                    flags: 0,
                    lane_count: 16,
                    active_quad_mask: 0x000F,
                    lod_offset: 0.0,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: [[0.0; 64]; 4],
                };
                for lane in 0..16usize {
                    req_avx.data[0][lane] = (lane as f32) * 0.137 - 0.25;
                    req_avx.data[1][lane] = (lane as f32) * 0.193 - 0.15;
                }
                let mut req_ref = crate::runtime::TexWaveRequest {
                    img: req_avx.img,
                    samp: req_avx.samp,
                    flags: req_avx.flags,
                    lane_count: req_avx.lane_count,
                    active_quad_mask: req_avx.active_quad_mask,
                    lod_offset: req_avx.lod_offset,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: req_avx.data,
                };
                let addr_mode = if addr == VK_SAMPLER_ADDRESS_MODE_REPEAT { 0 } else { 1 };
                let f = select_wave_avx2_2d_single_a2b10g10r10(linear, addr_mode);
                unsafe {
                    f(&mut req_avx);
                    vrooom_sample_wave_fallback(&mut req_ref);
                }
                for lane in 0..16usize {
                    for c in 0..4usize {
                        let diff = (req_avx.data[c][lane] - req_ref.data[c][lane]).abs();
                        assert!(
                            diff <= 1e-5,
                            "A2B10G10R10 mismatch linear={linear} addr={addr} lane={lane} c={c}: avx={} ref={}",
                            req_avx.data[c][lane],
                            req_ref.data[c][lane]
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_r8_and_a8_wave_matches_scalar_reference() {
        if !has_avx2_fma() {
            return;
        }
        // Non-power-of-two dimensions to stress both general wrap & exact border safety.
        let w = 13u32;
        let h = 9u32;
        let mut texels = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                texels[(y * w + x) as usize] = ((x * 29 + y * 53 + 7) & 0xFF) as u8;
            }
        }
        for (fmt, is_alpha) in [(VK_FORMAT_R8_UNORM, false), (VK_FORMAT_A8_UNORM, true)] {
            let mut img = DescriptorImageBinding::default();
            img.ptr = texels.as_mut_ptr();
            img.size = (w * h) as u64;
            img.width = w;
            img.height = h;
            img.depth = 1;
            img.format = fmt;
            img.bpp = 1;
            img.view_type = 1;
            img.mip_count = 1;
            img.layer_count = 1;
            img.mip_strides[0] = w;
            img.layer_stride = (w * h) as u64;
            for linear in [false, true] {
                for (addr, addr_mode) in [
                    (VK_SAMPLER_ADDRESS_MODE_REPEAT, 0u8),
                    (VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1u8),
                    (VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, 2u8),
                ] {
                    let mut samp = DescriptorSamplerBinding::default();
                    samp.mag_filter = u32::from(linear);
                    samp.min_filter = u32::from(linear);
                    samp.address_u = addr;
                    samp.address_v = addr;
                    samp.max_lod = 0.0;
                    let mut req_avx = crate::runtime::TexWaveRequest {
                        img: &img,
                        samp: &samp,
                        flags: 0,
                        lane_count: 64,
                        active_quad_mask: 0xFFFF,
                        lod_offset: 0.0,
                        _pad0: 0,
                        _pad: [0; 8],
                        data: [[0.0; 64]; 4],
                    };
                    for lane in 0..64usize {
                        req_avx.data[0][lane] = (lane as f32) * 0.041 - 0.35;
                        req_avx.data[1][lane] = (lane as f32) * 0.037 - 0.25;
                    }
                    // Include exact boundary coordinates (0.0, 1.0, -0.0, 2.0) to verify no OOB read.
                    req_avx.data[0][0] = 0.0;
                    req_avx.data[1][0] = 0.0;
                    req_avx.data[0][1] = 1.0;
                    req_avx.data[1][1] = 1.0;
                    req_avx.data[0][2] = 0.99999;
                    req_avx.data[1][2] = 0.99999;
                    let mut req_ref = crate::runtime::TexWaveRequest {
                        img: req_avx.img,
                        samp: req_avx.samp,
                        flags: req_avx.flags,
                        lane_count: req_avx.lane_count,
                        active_quad_mask: req_avx.active_quad_mask,
                        lod_offset: req_avx.lod_offset,
                        _pad0: 0,
                        _pad: [0; 8],
                        data: req_avx.data,
                    };
                    let f = select_wave_avx2_2d_single_r8(is_alpha, linear, addr_mode);
                    unsafe {
                        f(&mut req_avx);
                        vrooom_sample_wave_fallback(&mut req_ref);
                    }
                    for lane in 0..64usize {
                        for c in 0..4usize {
                            let diff = (req_avx.data[c][lane] - req_ref.data[c][lane]).abs();
                            assert!(
                                diff <= 1e-5,
                                "R8/A8 mismatch fmt={fmt} linear={linear} addr={addr} lane={lane} c={c}: avx={} ref={}",
                                req_avx.data[c][lane],
                                req_ref.data[c][lane]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn linear_to_srgb_lut_half_ulp_and_d16s8_exact_stencil_bound() {
        // Verify 16384-entry LINEAR_TO_SRGB_LUT achieves <= 1 ULP (exact 8-bit rounded value) across [0, 1].
        let mut max_err = 0i32;
        for i in 0..=4096 {
            let x = (i as f32) / 4096.0;
            let exact = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            let expected_u8 = (exact.clamp(0.0, 1.0) * 255.0 + 0.5) as i32;
            let got_u8 = linear_to_srgb_u8(x) as i32;
            max_err = max_err.max((got_u8 - expected_u8).abs());
        }
        assert!(max_err <= 1, "sRGB LUT max 8-bit rounding error too high: {max_err}");

        // Verify read_texel_stencil_d16s8 reads ONLY byte p+2 on a tight 3-byte allocation.
        let buf = [0x11u8, 0x22, 0xA7];
        let out = unsafe { read_texel_stencil_d16s8(buf.as_ptr()) };
        assert_eq!(out[0].to_bits(), 0xA7);
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_tests {
    use super::*;

    #[test]
    fn neon_srgb_ch4_accuracy_and_roundtrip() {
        let mut out = [0.0f32; 256];
        unsafe { wave_neon::test_srgb_ch4_all_256(&mut out) };
        assert_eq!(out[0], 0.0, "sRGB 0 must decode to exact 0.0");
        assert_eq!(out[255], 1.0, "sRGB 255 must decode to exact 1.0");
        let mut max_lin_err = 0.0f32;
        let mut max_srgb_lsb = 0.0f32;
        for i in 0..256usize {
            let v = out[i];
            let exact = SRGB_TO_LINEAR_TABLE[i];
            max_lin_err = max_lin_err.max((v - exact).abs());
            let l = v.clamp(0.0, 1.0);
            let srgb_f = if l <= 0.0031308 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            } * 255.0;
            max_srgb_lsb = max_srgb_lsb.max((srgb_f - i as f32).abs());
            assert_eq!(
                srgb_f.round() as usize,
                i,
                "NEON sRGB roundtrip mismatch at {i}: decoded={v}, exact={exact}, reencoded={srgb_f}"
            );
        }
        assert!(max_lin_err < 3.5e-4, "max_lin_err={max_lin_err}");
        assert!(max_srgb_lsb < 0.2, "max_srgb_lsb={max_srgb_lsb}");
    }

    #[test]
    fn neon_rgba8_bgra8_srgb_and_cube_match_scalar() {
        let w = 8u32;
        let h = 8u32;
        let mut texels = vec![0u32; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 37 + y * 19 + 11) & 0xFF) as u32;
                let g = ((x * 73 + y * 41 + 23) & 0xFF) as u32;
                let b = ((x * 13 + y * 97 + 5) & 0xFF) as u32;
                let a = ((x * 59 + y * 29 + 128) & 0xFF) as u32;
                texels[(y * w + x) as usize] = r | (g << 8) | (b << 16) | (a << 24);
            }
        }
        for (fmt, bgra, srgb) in [
            (VK_FORMAT_R8G8B8A8_UNORM, false, false),
            (VK_FORMAT_B8G8R8A8_UNORM, true, false),
            (VK_FORMAT_R8G8B8A8_SRGB, false, true),
            (VK_FORMAT_B8G8R8A8_SRGB, true, true),
        ] {
            let mut img = DescriptorImageBinding::default();
            img.ptr = texels.as_ptr() as *mut u8;
            img.size = (w * h * 4) as u64;
            img.width = w;
            img.height = h;
            img.depth = 1;
            img.format = fmt;
            img.bpp = 4;
            img.mip_count = 1;
            img.layer_count = 1;
            img.view_type = 1;
            img.mip_strides[0] = w * 4;
            img.layer_stride = (w * h * 4) as u64;
            for linear in [false, true] {
                for (addr, addr_mode) in [
                    (VK_SAMPLER_ADDRESS_MODE_REPEAT, 0u8),
                    (VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1u8),
                    (VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, 2u8),
                ] {
                    let mut samp = DescriptorSamplerBinding::default();
                    samp.mag_filter = u32::from(linear);
                    samp.min_filter = u32::from(linear);
                    samp.address_u = addr;
                    samp.address_v = addr;
                    samp.max_lod = 0.0;
                    let mut req_neon = crate::runtime::TexWaveRequest {
                        img: &img,
                        samp: &samp,
                        flags: 0,
                        lane_count: 64,
                        active_quad_mask: 0xFFFF,
                        lod_offset: 0.0,
                        _pad0: 0,
                        _pad: [0; 8],
                        data: [[0.0; 64]; 4],
                    };
                    for lane in 0..64usize {
                        req_neon.data[0][lane] = (lane as f32) * 0.043 - 0.31;
                        req_neon.data[1][lane] = (lane as f32) * 0.039 - 0.27;
                    }
                    let mut req_ref = crate::runtime::TexWaveRequest {
                        img: req_neon.img,
                        samp: req_neon.samp,
                        flags: req_neon.flags,
                        lane_count: req_neon.lane_count,
                        active_quad_mask: req_neon.active_quad_mask,
                        lod_offset: req_neon.lod_offset,
                        _pad0: 0,
                        _pad: [0; 8],
                        data: req_neon.data,
                    };
                    let f = select_wave_neon_2d_single(bgra, srgb, linear, addr_mode);
                    unsafe {
                        f(&mut req_neon);
                        vrooom_sample_wave_fallback(&mut req_ref);
                    }
                    let tol = if srgb { 4e-4 } else { 2e-4 };
                    for lane in 0..64usize {
                        for c in 0..4usize {
                            let diff = (req_neon.data[c][lane] - req_ref.data[c][lane]).abs();
                            assert!(
                                diff <= tol,
                                "NEON RGBA8 mismatch fmt={fmt} linear={linear} addr={addr} lane={lane} c={c}: neon={} ref={}",
                                req_neon.data[c][lane],
                                req_ref.data[c][lane]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn neon_r8_a8_a2b10_and_f16_wave_match_scalar() {
        // R8 / A8 on non-power-of-two texture
        let w = 13u32;
        let h = 9u32;
        let mut r8 = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                r8[(y * w + x) as usize] = ((x * 29 + y * 53 + 7) & 0xFF) as u8;
            }
        }
        for (fmt, is_alpha) in [(VK_FORMAT_R8_UNORM, false), (VK_FORMAT_A8_UNORM, true)] {
            let mut img = DescriptorImageBinding::default();
            img.ptr = r8.as_mut_ptr();
            img.size = (w * h) as u64;
            img.width = w;
            img.height = h;
            img.depth = 1;
            img.format = fmt;
            img.bpp = 1;
            img.view_type = 1;
            img.mip_count = 1;
            img.layer_count = 1;
            img.mip_strides[0] = w;
            img.layer_stride = (w * h) as u64;
            for linear in [false, true] {
                let mut samp = DescriptorSamplerBinding::default();
                samp.mag_filter = u32::from(linear);
                samp.min_filter = u32::from(linear);
                samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                samp.address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                samp.max_lod = 0.0;
                let mut req_neon = crate::runtime::TexWaveRequest {
                    img: &img,
                    samp: &samp,
                    flags: 0,
                    lane_count: 16,
                    active_quad_mask: 0x000F,
                    lod_offset: 0.0,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: [[0.0; 64]; 4],
                };
                for lane in 0..16usize {
                    req_neon.data[0][lane] = (lane as f32) * 0.071 - 0.1;
                    req_neon.data[1][lane] = (lane as f32) * 0.067 - 0.05;
                }
                let mut req_ref = crate::runtime::TexWaveRequest {
                    img: req_neon.img,
                    samp: req_neon.samp,
                    flags: req_neon.flags,
                    lane_count: req_neon.lane_count,
                    active_quad_mask: req_neon.active_quad_mask,
                    lod_offset: req_neon.lod_offset,
                    _pad0: 0,
                    _pad: [0; 8],
                    data: req_neon.data,
                };
                let f = select_wave_neon_2d_single_r8(is_alpha, linear, 1);
                unsafe {
                    f(&mut req_neon);
                    vrooom_sample_wave_fallback(&mut req_ref);
                }
                for lane in 0..16usize {
                    for c in 0..4usize {
                        let diff = (req_neon.data[c][lane] - req_ref.data[c][lane]).abs();
                        assert!(
                            diff <= 1e-5,
                            "NEON R8/A8 mismatch fmt={fmt} linear={linear} lane={lane} c={c}: neon={} ref={}",
                            req_neon.data[c][lane],
                            req_ref.data[c][lane]
                        );
                    }
                }
            }
        }

        // RGBA16F (exercises hardware ARMv8.0-A `fcvtl` instruction!)
        let mut f16_tex = vec![0u16; (8 * 8 * 4) as usize];
        for i in 0..f16_tex.len() {
            // Mix positive, negative, subnormal, zero, and normal half-floats
            let v = match i % 7 {
                0 => 0x0000u16,        // +0.0
                1 => 0x3C00u16,        // 1.0
                2 => 0xBC00u16,        // -1.0
                3 => 0x3800u16,        // 0.5
                4 => 0x0001u16,        // smallest positive subnormal
                5 => 0x4200u16,        // 3.0
                _ => 0x3555u16,        // ~0.33325
            };
            f16_tex[i] = v;
        }
        let mut img_f16 = DescriptorImageBinding::default();
        img_f16.ptr = f16_tex.as_mut_ptr() as *mut u8;
        img_f16.size = (8 * 8 * 8) as u64;
        img_f16.width = 8;
        img_f16.height = 8;
        img_f16.depth = 1;
        img_f16.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        img_f16.bpp = 8;
        img_f16.view_type = 1;
        img_f16.mip_count = 1;
        img_f16.layer_count = 1;
        img_f16.mip_strides[0] = 8 * 8;
        img_f16.layer_stride = (8 * 8 * 8) as u64;
        let mut samp = DescriptorSamplerBinding::default();
        samp.mag_filter = VK_FILTER_LINEAR;
        samp.min_filter = VK_FILTER_LINEAR;
        samp.address_u = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samp.address_v = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        samp.max_lod = 0.0;
        let mut req_neon = crate::runtime::TexWaveRequest {
            img: &img_f16,
            samp: &samp,
            flags: 0,
            lane_count: 16,
            active_quad_mask: 0x000F,
            lod_offset: 0.0,
            _pad0: 0,
            _pad: [0; 8],
            data: [[0.0; 64]; 4],
        };
        for lane in 0..16usize {
            req_neon.data[0][lane] = (lane as f32) * 0.113 + 0.03;
            req_neon.data[1][lane] = (lane as f32) * 0.097 + 0.07;
        }
        let mut req_ref = crate::runtime::TexWaveRequest {
            img: req_neon.img,
            samp: req_neon.samp,
            flags: req_neon.flags,
            lane_count: req_neon.lane_count,
            active_quad_mask: req_neon.active_quad_mask,
            lod_offset: req_neon.lod_offset,
            _pad0: 0,
            _pad: [0; 8],
            data: req_neon.data,
        };
        let f = select_wave_neon_2d_generic_fmt(VK_FORMAT_R16G16B16A16_SFLOAT, false).unwrap();
        unsafe {
            f(&mut req_neon);
            vrooom_sample_wave_fallback(&mut req_ref);
        }
        for lane in 0..16usize {
            for c in 0..4usize {
                let diff = (req_neon.data[c][lane] - req_ref.data[c][lane]).abs();
                assert!(
                    diff <= 1e-5,
                    "NEON RGBA16F mismatch lane={lane} c={c}: neon={} ref={}",
                    req_neon.data[c][lane],
                    req_ref.data[c][lane]
                );
            }
        }
    }
}

#[cfg(test)]
mod cube_seamless_tests {
    use super::*;

    #[test]
    fn cube_edge_remap_symmetry_and_corners() {
        for size in [1i32, 4, 8] {
            for face in 0..6u32 {
                // Corners return None
                assert_eq!(remap_cube_edge_coords(face, -1, -1, size), None);
                assert_eq!(remap_cube_edge_coords(face, size, -1, size), None);
                assert_eq!(remap_cube_edge_coords(face, -1, size, size), None);
                assert_eq!(remap_cube_edge_coords(face, size, size, size), None);

                // Every edge step maps strictly onto a DIFFERENT face with valid in-bounds coords.
                for k in 0..size {
                    for (x, y) in [(-1, k), (size, k), (k, -1), (k, size)] {
                        let (rf, rx, ry) =
                            remap_cube_edge_coords(face, x, y, size).expect("edge must remap");
                        assert_ne!(rf, face, "edge must leave face {face} for ({x},{y})");
                        assert!(rx >= 0 && rx < size && ry >= 0 && ry < size);
                    }
                }
            }
        }
        // Check known Vulkan §16.5.4 seam: +X (0) left edge x=-1 meets +Z (4) right edge x=size-1
        assert_eq!(remap_cube_edge_coords(0, -1, 3, 8), Some((4, 7, 3)));
        // +X (0) right edge x=8 meets -Z (5) left edge x=0
        assert_eq!(remap_cube_edge_coords(0, 8, 3, 8), Some((5, 0, 3)));
        // +X (0) top edge y=-1 meets +Y (2) right edge x=7, y=7-cx
        assert_eq!(remap_cube_edge_coords(0, 2, -1, 8), Some((2, 7, 5)));
    }

    #[test]
    fn cube_seamless_linear_edge_corner_and_continuous_3d_derivs() {
        // 6 faces × 4×4 RGBA8: each face filled with a distinct constant color
        let size = 4u32;
        let face_colors: [[u8; 4]; 6] = [
            [255, 0, 0, 255],     // +X red
            [0, 255, 0, 255],     // -X green
            [0, 0, 255, 255],     // +Y blue
            [255, 255, 0, 255],   // -Y yellow
            [0, 255, 255, 255],   // +Z cyan
            [255, 0, 255, 255],   // -Z magenta
        ];
        let layer_bytes = (size * size * 4) as usize;
        let mut buf = vec![0u8; layer_bytes * 6];
        for f in 0..6usize {
            for px in 0..(size * size) as usize {
                let off = f * layer_bytes + px * 4;
                buf[off..off + 4].copy_from_slice(&face_colors[f]);
            }
        }
        let mut img = DescriptorImageBinding::default();
        img.ptr = buf.as_mut_ptr();
        img.size = buf.len() as u64;
        img.width = size;
        img.height = size;
        img.depth = 1;
        img.format = VK_FORMAT_R8G8B8A8_UNORM;
        img.bpp = 4;
        img.mip_count = 1;
        img.layer_count = 6;
        img.view_type = VK_IMAGE_VIEW_TYPE_CUBE;
        img.mip_strides[0] = size * 4;
        img.layer_stride = layer_bytes as u64;

        let mut samp = DescriptorSamplerBinding::default();
        samp.mag_filter = VK_FILTER_LINEAR;
        samp.min_filter = VK_FILTER_LINEAR;
        // Even with REPEAT / CLAMP_TO_BORDER, cubemap MUST ignore address mode and blend seamlessly!
        samp.address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        samp.address_v = VK_SAMPLER_ADDRESS_MODE_REPEAT;

        // 1. Mid-edge between +X (red) and +Z (cyan): exact 50/50 blend -> (0.5, 0.5, 0.5, 1.0)
        let edge_px = unsafe { sample_level_cube_seamless(&img, &samp, 0, 0, 0.0, 0.5, true, None) };
        assert!((edge_px[0] - 0.5).abs() < 1e-4, "edge_px={edge_px:?}");
        assert!((edge_px[1] - 0.5).abs() < 1e-4, "edge_px={edge_px:?}");
        assert!((edge_px[2] - 0.5).abs() < 1e-4, "edge_px={edge_px:?}");

        // 2. Corner (+X red, +Y blue, +Z cyan) at (u=0, v=0) on +X:
        // 3 valid taps = (+X, +Z, +Y), 4th corner tap = avg(+X,+Z,+Y) -> overall average = (1/3, 1/3, 2/3, 1.0)
        let corner_px = unsafe { sample_level_cube_seamless(&img, &samp, 0, 0, 0.0, 0.0, true, None) };
        assert!((corner_px[0] - 1.0 / 3.0).abs() < 1e-4, "corner_px={corner_px:?}");
        assert!((corner_px[1] - 1.0 / 3.0).abs() < 1e-4, "corner_px={corner_px:?}");
        assert!((corner_px[2] - 2.0 / 3.0).abs() < 1e-4, "corner_px={corner_px:?}");

        // 3. Continuous 3D derivatives across +X / +Z seam: no LOD spike!
        let (du0, dv0) = cube_uv_derivs_from_3d(0, 1.0, 0.0, 0.99, -0.02, 0.0, 0.02, 64.0);
        let (du1, dv1) = cube_uv_derivs_from_3d(4, 0.98, 0.0, 1.01, -0.02, 0.0, 0.02, 64.0);
        assert!(du0.abs() < 2.0 && du1.abs() < 2.0, "du0={du0} du1={du1}");
        assert!((du0.abs() - du1.abs()).abs() < 0.1, "seam deriv mismatch: du0={du0} du1={du1}");
        assert_eq!(dv0, 0.0);
        assert_eq!(dv1, 0.0);

        // 4. Single-mip (maxLevel = 0) minification must still select minFilter (LINEAR),
        //    not magFilter (NEAREST), so edge pixels blend seamlessly across cube faces.
        samp.mag_filter = 0; // VK_FILTER_NEAREST
        samp.min_filter = VK_FILTER_LINEAR;
        samp.min_lod = 0.0;
        samp.max_lod = 1000.0;
        // Large screen-space delta on +X right at the +X/+Z edge (u = 0, v = 0.5) => lambda' > 0.
        let u4 = [1.0f32, 1.0, 1.0, 1.0];
        let v4 = [0.0f32, 0.0, 0.5, 0.5];
        let mut out = [0.0f32; 16];
        out[0..4].copy_from_slice(&[1.0, 0.0, 1.0, 0.0]); // rz: lane0 at (+1,0,+1) seam, lane1 at (+1,0,0) => |du/dx| = 2 texels
        let extra4 = [0.0f32; 4];
        sample_2d_quad_resolved::<false>(
            &img,
            &samp,
            u4.as_ptr(),
            v4.as_ptr(),
            extra4.as_ptr(),
            SAMPLE_FLAG_DIM_CUBE,
            out.as_mut_ptr(),
        );
        // Lane 0 is on the +X (red) / +Z (cyan) seam with minFilter=LINEAR => (0.5, 0.5, 0.5, 1.0).
        assert!((out[0] - 0.5).abs() < 1e-4 && (out[4] - 0.5).abs() < 1e-4, "minFilter not selected on maxLevel=0: r={} g={}", out[0], out[4]);

        // 5. Cube-array out-of-range array layer must clamp cube index to (layer_count/6 - 1)
        //    WITHOUT corrupting the face index to face 5 (-Z).
        let mut arr_buf = vec![0u8; layer_bytes * 12]; // 2 cubes
        for c_idx in 0..2usize {
            for f in 0..6usize {
                let col = if c_idx == 1 && f == 0 {
                    [10, 20, 30, 255] // cube 1, +X face
                } else {
                    [200, 200, 200, 255]
                };
                for px in 0..(size * size) as usize {
                    let off = (c_idx * 6 + f) * layer_bytes + px * 4;
                    arr_buf[off..off + 4].copy_from_slice(&col);
                }
            }
        }
        let mut arr_img = img;
        arr_img.ptr = arr_buf.as_mut_ptr();
        arr_img.size = arr_buf.len() as u64;
        arr_img.layer_count = 12;
        arr_img.view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        samp.mag_filter = 0; // VK_FILTER_NEAREST
        samp.min_filter = 0; // VK_FILTER_NEAREST
        let u4 = [1.0f32; 4];
        let v4 = [0.0f32; 4];
        let mut out_arr = [0.0f32; 16];
        out_arr[0..4].copy_from_slice(&[0.0; 4]); // +X center
        out_arr[4..8].copy_from_slice(&[9.0; 4]); // way past max cube (1) -> must clamp to cube 1, face 0 (+X)
        sample_2d_quad_resolved::<false>(
            &arr_img,
            &samp,
            u4.as_ptr(),
            v4.as_ptr(),
            extra4.as_ptr(),
            SAMPLE_FLAG_DIM_CUBE | SAMPLE_FLAG_ARRAYED,
            out_arr.as_mut_ptr(),
        );
        assert!((out_arr[0] - 10.0 / 255.0).abs() < 1e-3, "cube_array clamp corrupted face: r={}", out_arr[0]);
        assert!((out_arr[4] - 20.0 / 255.0).abs() < 1e-3, "cube_array clamp corrupted face: g={}", out_arr[4]);
        assert!((out_arr[8] - 30.0 / 255.0).abs() < 1e-3, "cube_array clamp corrupted face: b={}", out_arr[8]);
    }

    #[test]
    fn wave_cached_rgba8_simd_matches_scalar_single_and_straddling_tiles() {
        let w = 256u32;
        let h = 256u32;
        let stride = (w as usize) * 4;
        let mut tex = vec![0u8; stride * (h as usize)];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = y * stride + x * 4;
                tex[off] = ((x * 7 + y * 3) & 0xFF) as u8;
                tex[off + 1] = ((x * 5 + y * 11 + 40) & 0xFF) as u8;
                tex[off + 2] = ((x * 13 + y * 17 + 90) & 0xFF) as u8;
                tex[off + 3] = ((x * 3 + y * 19 + 128) & 0xFF) as u8;
            }
        }
        let mut img = DescriptorImageBinding::default();
        img.ptr = tex.as_mut_ptr();
        img.size = tex.len() as u64;
        img.width = w;
        img.height = h;
        img.depth = 1;
        img.bpp = 4;
        img.mip_count = 1;
        img.layer_count = 1;
        img.view_type = 1; // VK_IMAGE_VIEW_TYPE_2D
        img.mip_strides[0] = stride as u32;
        img.chroma_flags = IMG_CHROMA_UNCACHED_RO;

        // 3 UV scenarios:
        // 0: strictly inside tile (0,0) (adjacent + interior)
        // 1: clamped at right/bottom edge (lx0 == lx1)
        // 2: straddling 128x128 tile boundary around (128, 128)
        let scenarios: [([f32; 64], [f32; 64], u16); 3] = [
            (
                core::array::from_fn(|i| (10.25 + (i % 8) as f32 * 1.37) / (w as f32)),
                core::array::from_fn(|i| (14.60 + (i / 8) as f32 * 1.19) / (h as f32)),
                0xFFFF,
            ),
            (
                core::array::from_fn(|i| (254.2 + (i % 8) as f32 * 0.45) / (w as f32)),
                core::array::from_fn(|i| (254.1 + (i / 8) as f32 * 0.45) / (h as f32)),
                0b0101_0010_1001_0110,
            ),
            (
                core::array::from_fn(|i| (124.3 + (i % 8) as f32 * 1.25) / (w as f32)),
                core::array::from_fn(|i| (124.7 + (i / 8) as f32 * 1.25) / (h as f32)),
                0b1011_1101_0110_1001,
            ),
        ];

        for &(addr_u, addr_v, addr_mode) in &[
            (VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT, 0u8),
            (VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1u8),
            (VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 2u8),
        ] {
            for bgra in [false, true] {
                for srgb in [false, true] {
                    for linear in [false, true] {
                        let mut samp = DescriptorSamplerBinding::default();
                        samp.mag_filter = if linear { VK_FILTER_LINEAR } else { 0 };
                        samp.min_filter = samp.mag_filter;
                        samp.address_u = addr_u;
                        samp.address_v = addr_v;
                        let simd_fn = select_wave_cached_rgba8(bgra, srgb, linear, addr_mode);
                        let scalar_fn: crate::runtime::WaveSampleFn = match (bgra, srgb, linear) {
                            (false, false, false) => vrooom_sample_wave_cached_rgba8::<false, false, false>,
                            (false, false, true) => vrooom_sample_wave_cached_rgba8::<false, false, true>,
                            (true, false, false) => vrooom_sample_wave_cached_rgba8::<true, false, false>,
                            (true, false, true) => vrooom_sample_wave_cached_rgba8::<true, false, true>,
                            (false, true, false) => vrooom_sample_wave_cached_rgba8::<false, true, false>,
                            (false, true, true) => vrooom_sample_wave_cached_rgba8::<false, true, true>,
                            (true, true, false) => vrooom_sample_wave_cached_rgba8::<true, true, false>,
                            (true, true, true) => vrooom_sample_wave_cached_rgba8::<true, true, true>,
                        };
                        let tol = if srgb { 4e-4 } else { 3.5e-5 };

                        for (sc_idx, (us, vs, qmask)) in scenarios.iter().enumerate() {
                            let mut req_simd = TexWaveRequest {
                                img: &img,
                                samp: &samp,
                                flags: 0,
                                lane_count: 64,
                                active_quad_mask: *qmask,
                                lod_offset: 0.0,
                                _pad0: 0,
                                _pad: [0; 8],
                                data: [*us, *vs, [7.5; 64], [-3.25; 64]],
                            };
                            let mut req_ref = TexWaveRequest {
                                img: req_simd.img,
                                samp: req_simd.samp,
                                flags: req_simd.flags,
                                lane_count: req_simd.lane_count,
                                active_quad_mask: req_simd.active_quad_mask,
                                lod_offset: req_simd.lod_offset,
                                _pad0: 0,
                                _pad: [0; 8],
                                data: req_simd.data,
                            };

                            unsafe {
                                simd_fn(&mut req_simd);
                                scalar_fn(&mut req_ref);
                            }

                            for q in 0..16usize {
                                let active = ((*qmask >> q) & 1) != 0;
                                for l in (q * 4)..(q * 4 + 4) {
                                    if active {
                                        for c in 0..4 {
                                            let got = req_simd.data[c][l];
                                            let exp = req_ref.data[c][l];
                                            assert!(
                                                (got - exp).abs() <= tol,
                                                "cached rgba8 mismatch sc={sc_idx} addr={addr_mode} bgra={bgra} srgb={srgb} lin={linear} lane={l} ch={c}: got={got} exp={exp}"
                                            );
                                        }
                                    } else {
                                        // Inactive quads must never be clobbered.
                                        assert_eq!(req_simd.data[2][l], 7.5, "inactive lane clobbered");
                                        assert_eq!(req_simd.data[3][l], -3.25, "inactive lane clobbered");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
