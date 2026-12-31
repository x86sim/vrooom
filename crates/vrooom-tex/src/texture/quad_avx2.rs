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

//! 2×2 quad sampler for images and samplers picked at run time (descriptor arrays), AVX2 + FMA +
//! F16C: the four lanes are addressed, fetched and filtered together, one vector per channel. It
//! follows the general sampler's rules (`sample_2d_quad_resolved`), each lane with its own LOD, and
//! leaves to it whatever `sample_quad` doesn't take.

use crate::abi::{
    DescriptorImageBinding, DescriptorSamplerBinding, IMG_CHROMA_UNCACHED_RO, IMG_LAYOUT_LINEAR,
    MAX_MIP_LEVELS, SAMPLER_REDUCTION_WEIGHTED_AVERAGE,
};
use super::formats::{border_color_for_image, is_identity_swizzle, mip_dim, wrap_texel_coord};
use super::{SAMPLE_FLAG_BIAS, SAMPLE_FLAG_EXPLICIT_LOD, VK_IMAGE_ASPECT_STENCIL_BIT};
use core::arch::x86_64::*;

const FILTER_LINEAR: u32 = 1;
const MIPMAP_MODE_LINEAR: u32 = 1;
const ADDRESS_REPEAT: u32 = 0;
const ADDRESS_CLAMP_TO_EDGE: u32 = 2;
const ADDRESS_CLAMP_TO_BORDER: u32 = 3;

#[derive(Copy, Clone, PartialEq)]
enum Texel {
    R8,
    Rg8,
    Rgba8,
    Bgra8,
    R16f,
    Rg16f,
    Rgba16f,
}

impl Texel {
    fn bytes(self) -> usize {
        match self {
            Texel::R8 => 1,
            Texel::Rg8 | Texel::R16f => 2,
            Texel::Rgba8 | Texel::Bgra8 | Texel::Rg16f => 4,
            Texel::Rgba16f => 8,
        }
    }

    fn channels(self) -> usize {
        match self {
            Texel::R8 | Texel::R16f => 1,
            Texel::Rg8 | Texel::Rg16f => 2,
            Texel::Rgba8 | Texel::Bgra8 | Texel::Rgba16f => 4,
        }
    }
}

/// A texel as a type: each format gets code of its own.
trait Format {
    const TEXEL: Texel;
}

macro_rules! formats {
    ($($t:ident),*) => {$(
        struct $t;
        impl Format for $t {
            const TEXEL: Texel = Texel::$t;
        }
    )*};
}
formats!(R8, Rg8, Rgba8, Bgra8, R16f, Rg16f, Rgba16f);

type Quad = [__m128; 4];

/// One axis of the four lanes: texel indices inside the level, and which lanes were inside it
/// before clamping (the others read the border).
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn wrap(c: __m128i, size: i32, mode: u8) -> (__m128i, __m128i) {
    let last = _mm_set1_epi32(size - 1);
    let clamped = _mm_min_epi32(_mm_max_epi32(c, _mm_setzero_si128()), last);
    let all = _mm_set1_epi32(-1);
    match mode as u32 {
        ADDRESS_CLAMP_TO_EDGE => (clamped, all),
        ADDRESS_CLAMP_TO_BORDER => (clamped, _mm_cmpeq_epi32(clamped, c)),
        ADDRESS_REPEAT if size & (size - 1) == 0 => (_mm_and_si128(c, last), all),
        _ => {
            let mut i = [0i32; 4];
            _mm_storeu_si128(i.as_mut_ptr() as *mut __m128i, c);
            for x in &mut i {
                *x = wrap_texel_coord(*x, size, mode).unwrap_or(0);
            }
            (_mm_loadu_si128(i.as_ptr() as *const __m128i), all)
        }
    }
}

/// The four lanes' texels at `x`, `y`, channels missing from the format left at 0.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn fetch<F: Format>(base: *const u8, stride: usize, x: __m128i, y: __m128i) -> Quad {
    let (mut xs, mut ys) = ([0u32; 4], [0u32; 4]);
    _mm_storeu_si128(xs.as_mut_ptr() as *mut __m128i, x);
    _mm_storeu_si128(ys.as_mut_ptr() as *mut __m128i, y);
    let texel = F::TEXEL;
    let bytes = texel.bytes();
    let at = |l: usize| base.add(ys[l] as usize * stride + xs[l] as usize * bytes);
    let zero = _mm_setzero_ps();
    let unorm = |v: __m128i| _mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(1.0 / 255.0));
    let byte = _mm_set1_epi32(0xFF);
    let u16_at = |l: usize| core::ptr::read_unaligned(at(l) as *const u16) as i32;
    let i32_at = |l: usize| core::ptr::read_unaligned(at(l) as *const i32);
    match texel {
        Texel::R8 => {
            let raw = _mm_setr_epi32(*at(0) as i32, *at(1) as i32, *at(2) as i32, *at(3) as i32);
            [unorm(raw), zero, zero, zero]
        }
        Texel::Rg8 => {
            let raw = _mm_setr_epi32(u16_at(0), u16_at(1), u16_at(2), u16_at(3));
            [
                unorm(_mm_and_si128(raw, byte)),
                unorm(_mm_srli_epi32::<8>(raw)),
                zero,
                zero,
            ]
        }
        Texel::Rgba8 | Texel::Bgra8 => {
            let raw = _mm_setr_epi32(i32_at(0), i32_at(1), i32_at(2), i32_at(3));
            let c0 = unorm(_mm_and_si128(raw, byte));
            let c1 = unorm(_mm_and_si128(_mm_srli_epi32::<8>(raw), byte));
            let c2 = unorm(_mm_and_si128(_mm_srli_epi32::<16>(raw), byte));
            let c3 = unorm(_mm_srli_epi32::<24>(raw));
            if texel == Texel::Bgra8 {
                [c2, c1, c0, c3]
            } else {
                [c0, c1, c2, c3]
            }
        }
        Texel::R16f => {
            let raw = _mm_setr_epi32(u16_at(0), u16_at(1), u16_at(2), u16_at(3));
            [_mm_cvtph_ps(_mm_packus_epi32(raw, raw)), zero, zero, zero]
        }
        Texel::Rg16f => {
            let raw = _mm_setr_epi32(i32_at(0), i32_at(1), i32_at(2), i32_at(3));
            let r = _mm_and_si128(raw, _mm_set1_epi32(0xFFFF));
            let g = _mm_srli_epi32::<16>(raw);
            let rg = _mm_packus_epi32(r, g);
            [
                _mm_cvtph_ps(rg),
                _mm_cvtph_ps(_mm_srli_si128::<8>(rg)),
                zero,
                zero,
            ]
        }
        Texel::Rgba16f => {
            let lane = |l: usize| _mm_loadl_epi64(at(l) as *const __m128i);
            let even = _mm_unpacklo_epi16(lane(0), lane(2));
            let odd = _mm_unpacklo_epi16(lane(1), lane(3));
            let rg = _mm_unpacklo_epi16(even, odd);
            let ba = _mm_unpackhi_epi16(even, odd);
            [
                _mm_cvtph_ps(rg),
                _mm_cvtph_ps(_mm_srli_si128::<8>(rg)),
                _mm_cvtph_ps(ba),
                _mm_cvtph_ps(_mm_srli_si128::<8>(ba)),
            ]
        }
    }
}

/// A mip level in memory.
#[derive(Copy, Clone)]
struct Level {
    base: *const u8,
    stride: u32,
    w: i32,
    h: i32,
    /// From coordinates to texels.
    scale: [f32; 2],
}

impl Level {
    /// None: the level reaches past the image's memory, or past what 32-bit offsets hold.
    fn new(
        img: &DescriptorImageBinding,
        samp: &DescriptorSamplerBinding,
        texel: Texel,
        mip: u32,
    ) -> Option<Self> {
        let mip = (img.base_mip as u32 + mip).min((MAX_MIP_LEVELS - 1) as u32);
        let (w, h) = (mip_dim(img.width, mip), mip_dim(img.height, mip));
        let stride = img.mip_stride(mip);
        let start = (img.base_layer as u64)
            .saturating_mul(img.layer_stride)
            .saturating_add(img.mip_offset(mip));
        let used = (h as u64 - 1) * stride as u64 + w as u64 * texel.bytes() as u64;
        if img.ptr.is_null() || used > u32::MAX as u64 || start.saturating_add(used) > img.size {
            return None;
        }
        let scale = if samp.unnormalized == 0 { [w as f32, h as f32] } else { [1.0; 2] };
        // SAFETY: inside the image's memory, by the check above.
        let base = unsafe { img.ptr.add(start as usize) };
        Some(Self { base, stride, w: w as i32, h: h as i32, scale })
    }
}

/// What the quads of one image and sampler share, worked out once.
struct Setup<'a> {
    img: &'a DescriptorImageBinding,
    samp: &'a DescriptorSamplerBinding,
    flags: u32,
    top: Level,
    max_mip: u32,
    /// Coordinates clamp to the edges on both axes.
    clamps: bool,
    /// The border where a lane may read it.
    border: Option<[f32; 4]>,
    identity: bool,
}

impl<'a> Setup<'a> {
    /// None: samples for the general path.
    fn new(
        img: &'a DescriptorImageBinding,
        samp: &'a DescriptorSamplerBinding,
        flags: u32,
        texel: Texel,
    ) -> Option<Self> {
        let identity = is_identity_swizzle(img.swizzle);
        let bordered = samp.address_u as u32 == ADDRESS_CLAMP_TO_BORDER
            || samp.address_v as u32 == ADDRESS_CLAMP_TO_BORDER;
        if (flags & 0xFFFF) & !(SAMPLE_FLAG_EXPLICIT_LOD | SAMPLE_FLAG_BIAS) != 0
            || img.view_type != 1
            || img.layout_kind != IMG_LAYOUT_LINEAR
            || img.chroma_flags & IMG_CHROMA_UNCACHED_RO != 0
            || (img.aspect_mask as u32 & VK_IMAGE_ASPECT_STENCIL_BIT) != 0
            || img.samples > 1
            || img.bpp as usize != texel.bytes()
            || samp.ycbcr_enable != 0
            || (samp.anisotropy_enable != 0
                && samp.max_anisotropy > 1.0
                && flags & SAMPLE_FLAG_EXPLICIT_LOD == 0)
            || (!identity && bordered)
        {
            return None;
        }
        Some(Self {
            img,
            samp,
            flags,
            top: Level::new(img, samp, texel, 0)?,
            max_mip: (img.mip_count as u32).max(1) - 1,
            clamps: samp.address_u as u32 == ADDRESS_CLAMP_TO_EDGE
                && samp.address_v as u32 == ADDRESS_CLAMP_TO_EDGE,
            border: bordered.then(|| border_color_for_image(img, samp)),
            identity,
        })
    }
}

/// The lanes' four corner texels blended, each row's pair of texels read at once. All of them are
/// inside the level.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn blend_pairs<F: Format>(l: &Level, x: __m128i, y: __m128i, fx: __m128, fy: __m128) -> Quad {
    let texel = F::TEXEL;
    let at = _mm_add_epi32(
        _mm_mullo_epi32(y, _mm_set1_epi32(l.stride as i32)),
        _mm_mullo_epi32(x, _mm_set1_epi32(texel.bytes() as i32)),
    );
    let (lo, hi) = (_mm_cvtsi128_si64(at) as u64, _mm_extract_epi64::<1>(at) as u64);
    let top = [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32];
    let top = top.map(|o| l.base.add(o as usize));
    let bottom = top.map(|p| p.add(l.stride as usize));
    // Left and right weights as 16-bit pairs that add up to 1 << 14.
    let pair_weights = || {
        let r = _mm_cvtps_epi32(_mm_mul_ps(fx, _mm_set1_ps(16384.0)));
        _mm_add_epi32(_mm_sub_epi32(_mm_slli_epi32::<16>(r), r), _mm_set1_epi32(16384))
    };
    let zero = _mm_setzero_ps();
    match texel {
        Texel::R8 => {
            let pair = |p: *const u8| core::ptr::read_unaligned(p as *const u16) as i32;
            let mut raw = _mm_cvtsi32_si128(pair(top[0]));
            raw = _mm_insert_epi16::<1>(raw, pair(top[1]));
            raw = _mm_insert_epi16::<2>(raw, pair(top[2]));
            raw = _mm_insert_epi16::<3>(raw, pair(top[3]));
            raw = _mm_insert_epi16::<4>(raw, pair(bottom[0]));
            raw = _mm_insert_epi16::<5>(raw, pair(bottom[1]));
            raw = _mm_insert_epi16::<6>(raw, pair(bottom[2]));
            raw = _mm_insert_epi16::<7>(raw, pair(bottom[3]));
            let w = _mm256_broadcastsi128_si256(pair_weights());
            let rows = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_cvtepu8_epi16(raw), w));
            let (t, b) = (_mm256_castps256_ps128(rows), _mm256_extractf128_ps::<1>(rows));
            let v = _mm_fmadd_ps(fy, _mm_sub_ps(b, t), t);
            [_mm_mul_ps(v, _mm_set1_ps(1.0 / (255.0 * 16384.0))), zero, zero, zero]
        }
        Texel::Rgba8 | Texel::Bgra8 => {
            let w = _mm256_castsi128_si256(pair_weights());
            let fy = _mm256_castps128_ps256(fy);
            let halves = [
                _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
                _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3),
            ];
            let row = |a: *const u8, b: *const u8, w: __m256i| {
                let a = _mm_loadl_epi64(a as *const __m128i);
                let raw = _mm_insert_epi64::<1>(a, core::ptr::read_unaligned(b as *const i64));
                // Left and right of a channel next to each other.
                let raw = _mm_shuffle_epi8(
                    raw,
                    _mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15),
                );
                _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_cvtepu8_epi16(raw), w))
            };
            let lanes = |i: usize| {
                let w = _mm256_permutevar8x32_epi32(w, halves[i]);
                let fy = _mm256_permutevar8x32_ps(fy, halves[i]);
                let t = row(top[2 * i], top[2 * i + 1], w);
                let b = row(bottom[2 * i], bottom[2 * i + 1], w);
                let v = _mm256_fmadd_ps(fy, _mm256_sub_ps(b, t), t);
                _mm256_mul_ps(v, _mm256_set1_ps(1.0 / (255.0 * 16384.0)))
            };
            let (a, b) = (lanes(0), lanes(1));
            let (lo, hi) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            let (lo0, lo1) = (_mm256_castps256_ps128(lo), _mm256_extractf128_ps::<1>(lo));
            let (hi0, hi1) = (_mm256_castps256_ps128(hi), _mm256_extractf128_ps::<1>(hi));
            let c = [
                _mm_unpacklo_ps(lo0, lo1),
                _mm_unpackhi_ps(lo0, lo1),
                _mm_unpacklo_ps(hi0, hi1),
                _mm_unpackhi_ps(hi0, hi1),
            ];
            if texel == Texel::Bgra8 {
                [c[2], c[1], c[0], c[3]]
            } else {
                c
            }
        }
        Texel::Rgba16f => {
            let (mut fxs, mut fys) = ([0.0f32; 4], [0.0f32; 4]);
            _mm_storeu_ps(fxs.as_mut_ptr(), fx);
            _mm_storeu_ps(fys.as_mut_ptr(), fy);
            let lane = |i: usize| {
                let t = _mm256_cvtph_ps(_mm_loadu_si128(top[i] as *const __m128i));
                let b = _mm256_cvtph_ps(_mm_loadu_si128(bottom[i] as *const __m128i));
                let v = _mm256_fmadd_ps(_mm256_set1_ps(fys[i]), _mm256_sub_ps(b, t), t);
                let (l, r) = (_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
                _mm_fmadd_ps(_mm_set1_ps(fxs[i]), _mm_sub_ps(r, l), l)
            };
            let (a, b, c, d) = (lane(0), lane(1), lane(2), lane(3));
            let (ab, cd) = (_mm_unpacklo_ps(a, b), _mm_unpacklo_ps(c, d));
            let (ab_hi, cd_hi) = (_mm_unpackhi_ps(a, b), _mm_unpackhi_ps(c, d));
            [
                _mm_movelh_ps(ab, cd),
                _mm_movehl_ps(cd, ab),
                _mm_movelh_ps(ab_hi, cd_hi),
                _mm_movehl_ps(cd_hi, ab_hi),
            ]
        }
        Texel::Rg8 | Texel::R16f | Texel::Rg16f => {
            let one = _mm_set1_epi32(1);
            let (x1, y1) = (_mm_add_epi32(x, one), _mm_add_epi32(y, one));
            let at = |x, y| fetch::<F>(l.base, l.stride as usize, x, y);
            blend::<F>([at(x, y), at(x1, y), at(x, y1), at(x1, y1)], fx, fy)
        }
    }
}

/// Four corners (upper left and right, lower left and right) by their weights.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn blend<F: Format>([c00, c10, c01, c11]: [Quad; 4], fx: __m128, fy: __m128) -> Quad {
    let mut out = [_mm_setzero_ps(); 4];
    for i in 0..F::TEXEL.channels() {
        let top = _mm_fmadd_ps(fx, _mm_sub_ps(c10[i], c00[i]), c00[i]);
        let bot = _mm_fmadd_ps(fx, _mm_sub_ps(c11[i], c01[i]), c01[i]);
        out[i] = _mm_fmadd_ps(fy, _mm_sub_ps(bot, top), top);
    }
    out
}

/// All four lanes at one mip level, before the view's swizzle.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn level<F: Format>(s: &Setup, l: &Level, u: __m128, v: __m128, linear: bool) -> Quad {
    let half = _mm_set1_ps(if linear { 0.5 } else { 0.0 });
    let su = _mm_fmsub_ps(u, _mm_set1_ps(l.scale[0]), half);
    let sv = _mm_fmsub_ps(v, _mm_set1_ps(l.scale[1]), half);
    let (flu, flv) = (_mm_floor_ps(su), _mm_floor_ps(sv));
    if linear {
        let (x, y) = (_mm_cvttps_epi32(flu), _mm_cvttps_epi32(flv));
        let past_x = _mm_sub_epi32(_mm_set1_epi32(l.w - 2), x);
        let past_y = _mm_sub_epi32(_mm_set1_epi32(l.h - 2), y);
        // A coordinate out of an i32's range converts to its lowest value: outside.
        let outside = _mm_or_si128(_mm_or_si128(x, y), _mm_or_si128(past_x, past_y));
        if _mm_movemask_ps(_mm_castsi128_ps(outside)) == 0 {
            return blend_pairs::<F>(l, x, y, _mm_sub_ps(su, flu), _mm_sub_ps(sv, flv));
        }
        if s.clamps && l.w > 1 && l.h > 1 {
            // Past an edge both texels are the edge's: the pair beside it, all weight on that one.
            let axis = |c: __m128, floor: __m128, size: i32| {
                let last = _mm_set1_ps((size - 2) as f32);
                let zero = _mm_setzero_ps();
                let frac = _mm_sub_ps(c, floor);
                let frac = _mm_andnot_ps(_mm_cmplt_ps(floor, zero), frac);
                // A NaN goes to the last texel, as in `level_wrapped`.
                let past = _mm_cmpnle_ps(floor, last);
                let frac = _mm_blendv_ps(frac, _mm_set1_ps(1.0), past);
                (_mm_cvttps_epi32(_mm_max_ps(_mm_min_ps(floor, last), zero)), frac)
            };
            let ((x, fx), (y, fy)) = (axis(su, flu, l.w), axis(sv, flv, l.h));
            return blend_pairs::<F>(l, x, y, fx, fy);
        }
    }
    level_wrapped::<F>(s, l, [su, sv], [flu, flv], linear)
}

/// `level` where lanes reach past an edge, and for nearest filtering.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn level_wrapped<F: Format>(
    s: &Setup,
    l: &Level,
    [su, sv]: [__m128; 2],
    [flu, flv]: [__m128; 2],
    linear: bool,
) -> Quad {
    let (address_u, address_v) = (s.samp.address_u, s.samp.address_v);
    let corner = |x: (__m128i, __m128i), y: (__m128i, __m128i)| {
        let mut c = fetch::<F>(l.base, l.stride as usize, x.0, y.0);
        if let Some(border) = &s.border {
            let inside = _mm_castsi128_ps(_mm_and_si128(x.1, y.1));
            for i in 0..F::TEXEL.channels() {
                c[i] = _mm_blendv_ps(_mm_set1_ps(border[i]), c[i], inside);
            }
        }
        c
    };
    // Far outside what an i32 holds, a conversion would jump to the other edge.
    let limit = _mm_set1_ps(1.0e9);
    let to_i32 = |f: __m128| {
        _mm_cvttps_epi32(_mm_max_ps(_mm_min_ps(f, limit), _mm_sub_ps(_mm_setzero_ps(), limit)))
    };
    let (x0, y0) = (to_i32(flu), to_i32(flv));
    let (xa, ya) = (wrap(x0, l.w, address_u), wrap(y0, l.h, address_v));
    if !linear {
        return corner(xa, ya);
    }
    let one = _mm_set1_epi32(1);
    let xb = wrap(_mm_add_epi32(x0, one), l.w, address_u);
    let yb = wrap(_mm_add_epi32(y0, one), l.h, address_v);
    let corners = [corner(xa, ya), corner(xb, ya), corner(xa, yb), corner(xb, yb)];
    let bilinear_frac = |s: __m128, fl: __m128| {
        let f = _mm_sub_ps(s, fl);
        _mm_and_ps(f, _mm_cmpeq_ps(f, f))
    };
    blend::<F>(corners, bilinear_frac(su, flu), bilinear_frac(sv, flv))
}

/// `texture::fast_log2_f32` on four lanes, in its order of operations so that LODs agree.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn log2(x: __m128) -> __m128 {
    let bits = _mm_castps_si128(x);
    let exp = _mm_cvtepi32_ps(_mm_sub_epi32(_mm_srli_epi32::<23>(bits), _mm_set1_epi32(127)));
    let mantissa = _mm_or_si128(
        _mm_and_si128(bits, _mm_set1_epi32(0x007F_FFFF)),
        _mm_set1_epi32(0x3F80_0000),
    );
    let t = _mm_sub_ps(_mm_castsi128_ps(mantissa), _mm_set1_ps(1.0));
    let p = _mm_sub_ps(_mm_set1_ps(0.3218538), _mm_mul_ps(_mm_set1_ps(0.0830827), t));
    let p = _mm_add_ps(_mm_set1_ps(-0.6771900), _mm_mul_ps(t, p));
    let p = _mm_add_ps(_mm_set1_ps(1.4384189), _mm_mul_ps(t, p));
    _mm_add_ps(exp, _mm_mul_ps(t, p))
}

/// Sample one quad into `out_rgba4` (`[r; 4], [g; 4], [b; 4], [a; 4]`). False, with nothing written:
/// a sample for the general path.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn sample_quad(
    img: &DescriptorImageBinding,
    samp: &DescriptorSamplerBinding,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) -> bool {
    if extra4.is_null() && flags & (SAMPLE_FLAG_EXPLICIT_LOD | SAMPLE_FLAG_BIAS) != 0 {
        return false;
    }
    match kernel(img, samp, flags) {
        Some((setup, sample)) => sample(&setup, u4, v4, extra4, out_rgba4),
        None => false,
    }
}

/// Samples a quad as `sample_quad` does, from what its tile's quads share.
type Sample =
    unsafe fn(&Setup, *const f32, *const f32, *const f32, *mut f32) -> bool;

fn kernel<'a>(
    img: &'a DescriptorImageBinding,
    samp: &'a DescriptorSamplerBinding,
    flags: u32,
) -> Option<(Setup<'a>, Sample)> {
    fn of<F: Format>() -> (Texel, Sample) {
        (F::TEXEL, |s, u, v, extra, out| {
            // SAFETY: only reached through `Plan::new` and `sample_quad`, whose callers checked the
            // CPU.
            unsafe { sample_quad_of::<F>(s, u, v, extra, out) }
        })
    }
    // A plane view whose texels lie apart (`plane_pixel_strides`) takes the general sampler, as does
    // a filter that keeps the least or the greatest texel.
    if img.plane_pixel_stride(0) > img.bpp
        || samp.reduction_mode != SAMPLER_REDUCTION_WEIGHTED_AVERAGE
    {
        return None;
    }
    let (texel, sample) = match img.format {
        9 => of::<R8>(),
        16 => of::<Rg8>(),
        37 | 51 => of::<Rgba8>(),
        44 => of::<Bgra8>(),
        76 => of::<R16f>(),
        83 => of::<Rg16f>(),
        97 => of::<Rgba16f>(),
        _ => return None,
    };
    Some((Setup::new(img, samp, flags, texel)?, sample))
}

/// A sample instruction's image and sampler with their kernel, kept by a shader for the quads of
/// its wave. The shader sets `flags` to `NO_TEX_PLAN` when it starts.
#[repr(C)]
pub struct Plan {
    flags: u32,
    img_sb: u32,
    samp_sb: u32,
    kernel: Option<(Setup<'static>, Sample)>,
}

impl Plan {
    #[inline]
    pub fn is_for(&self, img_sb: u32, samp_sb: u32, flags: u32) -> bool {
        self.flags == flags && self.img_sb == img_sb && self.samp_sb == samp_sb
    }

    /// # Safety
    /// The CPU has AVX2, FMA and F16C.
    pub unsafe fn new(
        found: Option<(&'static DescriptorImageBinding, &'static DescriptorSamplerBinding)>,
        img_sb: u32,
        samp_sb: u32,
        flags: u32,
    ) -> Self {
        let kernel = found.and_then(|(img, samp)| kernel(img, samp, flags));
        Self { flags, img_sb, samp_sb, kernel }
    }

    /// `sample_quad` with this plan.
    #[inline]
    pub unsafe fn sample(
        &self,
        u4: *const f32,
        v4: *const f32,
        extra4: *const f32,
        out_rgba4: *mut f32,
    ) -> bool {
        match &self.kernel {
            Some((setup, sample)) => sample(setup, u4, v4, extra4, out_rgba4),
            None => false,
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn sample_quad_of<F: Format>(
    s: &Setup,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    out_rgba4: *mut f32,
) -> bool {
    let Setup { img, samp, flags, max_mip, .. } = *s;
    let u = _mm_loadu_ps(u4);
    let v = _mm_loadu_ps(v4);
    let mag_linear = samp.mag_filter as u32 == FILTER_LINEAR;
    let min_linear = samp.min_filter as u32 == FILTER_LINEAR;

    if max_mip != 0 || mag_linear != min_linear {
        let mut bias = _mm_set1_ps(samp.mip_lod_bias);
        if flags & (SAMPLE_FLAG_EXPLICIT_LOD | SAMPLE_FLAG_BIAS) != 0 {
            bias = _mm_add_ps(bias, _mm_loadu_ps(extra4));
        }
        let zero = _mm_setzero_ps();
        // The LOD without its logarithm: only its sign is needed at first.
        let explicit = flags & SAMPLE_FLAG_EXPLICIT_LOD != 0;
        if !explicit {
            // The sampler's and the shader's bias together, at most `maxSamplerLodBias`
            // (`clamp_lod_bias`).
            let most = _mm_set1_ps(super::MAX_SAMPLER_LOD_BIAS);
            bias = _mm_min_ps(_mm_max_ps(bias, _mm_sub_ps(zero, most)), most);
        }
        let rho_sq = if explicit {
            _mm_set1_ps(1.0)
        } else {
            let w = mip_dim(img.width, img.base_mip as u32) as f32;
            let h = mip_dim(img.height, img.base_mip as u32) as f32;
            // Coarse P0 derivatives across the quad, matching `sample_2d_quad_resolved`.
            let dudx = (*u4.add(1) - *u4) * w;
            let dvdx = (*v4.add(1) - *v4) * h;
            let dudy = (*u4.add(2) - *u4) * w;
            let dvdy = (*v4.add(2) - *v4) * h;
            _mm_set1_ps((dudx * dudx + dvdx * dvdx).max(dudy * dudy + dvdy * dvdy))
        };
        let magnified = _mm_and_ps(
            _mm_cmple_ps(rho_sq, _mm_set1_ps(1.0)),
            _mm_cmple_ps(bias, zero),
        );
        if samp.min_lod > 0.0 || _mm_movemask_ps(magnified) != 0xF {
            let lambda = if explicit {
                bias
            } else {
                let lambda = _mm_mul_ps(_mm_set1_ps(0.5), log2(rho_sq));
                // No footprint is magnified without end, whatever the bias (`footprint_log2`).
                let flat = _mm_cmple_ps(rho_sq, _mm_set1_ps(1e-20));
                _mm_blendv_ps(_mm_add_ps(lambda, bias), _mm_set1_ps(f32::NEG_INFINITY), flat)
            };
            return match minified::<F>(s, u, v, lambda) {
                Some(quad) => {
                    store::<F>(s, quad, out_rgba4);
                    true
                }
                None => false,
            };
        }
    }
    store::<F>(s, level::<F>(s, &s.top, u, v, mag_linear), out_rgba4);
    true
}

/// `quad` as the view swizzles it.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn store<F: Format>(s: &Setup, mut quad: Quad, out_rgba4: *mut f32) {
    let one = _mm_set1_ps(1.0);
    if F::TEXEL.channels() < 4 {
        quad[3] = one;
    }
    for c in 0..4 {
        let value = match s.img.swizzle[c] {
            _ if s.identity => quad[c],
            1 => _mm_setzero_ps(),
            2 => one,
            from @ 3..=6 => quad[from as usize - 3],
            _ => quad[c],
        };
        _mm_storeu_ps(out_rgba4.add(c * 4), value);
    }
}

/// All four lanes by their LODs. None: for the general path.
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn minified<F: Format>(s: &Setup, u: __m128, v: __m128, lambda: __m128) -> Option<Quad> {
    let Setup { img, samp, max_mip, .. } = *s;
    let texel = F::TEXEL;
    let mag_linear = samp.mag_filter as u32 == FILTER_LINEAR;
    let min_linear = samp.min_filter as u32 == FILTER_LINEAR;
    let min_lod = _mm_set1_ps(samp.min_lod);
    let max_lod = _mm_set1_ps(samp.max_lod.max(samp.min_lod));
    let lambda = _mm_min_ps(_mm_max_ps(lambda, min_lod), max_lod);
    let magnified = _mm_movemask_ps(_mm_cmple_ps(lambda, _mm_setzero_ps()));
    let linear = match magnified {
        _ if mag_linear == min_linear => mag_linear,
        0xF => mag_linear,
        0 => min_linear,
        _ => return None,
    };
    let top = _mm_set1_ps(max_mip as f32);
    let lod = _mm_min_ps(_mm_max_ps(lambda, _mm_setzero_ps()), top);
    let between = samp.mipmap_mode as u32 == MIPMAP_MODE_LINEAR;
    let mip = if between {
        _mm_floor_ps(lod)
    } else {
        let m = _mm_sub_ps(_mm_ceil_ps(_mm_add_ps(lod, _mm_set1_ps(0.5))), _mm_set1_ps(1.0));
        _mm_min_ps(_mm_max_ps(m, _mm_setzero_ps()), top)
    };
    let frac = if between {
        _mm_sub_ps(lod, mip)
    } else {
        _mm_setzero_ps()
    };
    // Usually one level for the quad, else one round per distinct level.
    let mut out = [_mm_setzero_ps(); 4];
    let mut left = 0xFi32;
    while left != 0 {
        let mut mips = [0.0f32; 4];
        _mm_storeu_ps(mips.as_mut_ptr(), mip);
        let m = mips[left.trailing_zeros() as usize];
        let here = _mm_cmpeq_ps(mip, _mm_set1_ps(m));
        let lanes = _mm_movemask_ps(here);
        let m = m as u32;
        let mut c = level::<F>(s, &Level::new(img, samp, texel, m)?, u, v, linear);
        let blend = _mm_movemask_ps(_mm_cmpgt_ps(frac, _mm_set1_ps(1e-5))) & lanes;
        if blend != 0 && m < max_mip {
            let next = level::<F>(s, &Level::new(img, samp, texel, m + 1)?, u, v, linear);
            for i in 0..texel.channels() {
                c[i] = _mm_fmadd_ps(frac, _mm_sub_ps(next[i], c[i]), c[i]);
            }
        }
        if lanes == 0xF {
            return Some(c);
        }
        for i in 0..texel.channels() {
            out[i] = _mm_blendv_ps(out[i], c[i], here);
        }
        // A NaN LOD equals no level: leave the quad to the general path.
        if lanes & left == 0 {
            return None;
        }
        left &= !lanes;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::scalar_ops::{has_avx2_fma_f16c, sample_2d_quad_resolved};

    struct Rng(u32);

    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }

        fn unit(&mut self) -> f32 {
            self.next() as f32 / u32::MAX as f32
        }
    }

    /// A 40×24 image of `format` with 4 levels of noise; halves stay finite.
    fn image(format: u32, bpp: u32, rng: &mut Rng) -> (Vec<u8>, DescriptorImageBinding) {
        let mut img = DescriptorImageBinding {
            width: 40,
            height: 24,
            depth: 1,
            format,
            bpp: bpp as u8,
            mip_count: 4,
            layer_count: 1,
            view_type: 1,
            samples: 1,
            ..Default::default()
        };
        img.mip0_stride = ((40 * bpp + 63) & !63).max(64);
        let mut size = 0u64;
        for m in 0..4u32 {
            if m > 0 {
                img.set_mip_offset(m, size);
            }
            size = (size + (img.mip_stride(m) * (24 >> m)) as u64 + 63) & !63;
        }
        let half = matches!(format, 76 | 83 | 97);
        let mut data: Vec<u8> = (0..size).map(|_| rng.next() as u8).collect();
        for b in data.iter_mut().skip(1).step_by(2).filter(|_| half) {
            *b &= 0xBB;
        }
        img.ptr = data.as_mut_ptr();
        img.size = size;
        (data, img)
    }

    const FORMATS: [(u32, u32); 7] = [(9, 1), (16, 2), (37, 4), (44, 4), (76, 2), (83, 4), (97, 8)];

    #[test]
    fn quads_match_the_general_sampler() {
        if !has_avx2_fma_f16c() {
            return;
        }
        let mut rng = Rng(0x9E37_79B9);
        let mut taken = 0;
        for (format, bpp) in FORMATS {
            let (_data, full) = image(format, bpp, &mut rng);
            for case in 0..60_000u32 {
                let mut img = full;
                img.mip_count = [1, 2, 4][(rng.next() % 3) as usize];
                img.base_mip = (rng.next() % (5 - img.mip_count as u32)) as u8;
                let border = rng.next() % 3 == 0;
                let mode = |r: u32| if border { 3u8 } else { [0u8, 1, 2, 4][(r % 4) as usize] };
                let samp = DescriptorSamplerBinding {
                    mag_filter: (rng.next() & 1) as u8,
                    min_filter: (rng.next() & 1) as u8,
                    mipmap_mode: (rng.next() & 1) as u8,
                    address_u: mode(rng.next()),
                    address_v: mode(rng.next()),
                    border_color: [0, 2, 4][(rng.next() % 3) as usize],
                    mip_lod_bias: [0.0, 0.0, -0.75][(rng.next() % 3) as usize],
                    min_lod: [0.0, 0.0, 0.5][(rng.next() % 3) as usize],
                    max_lod: [1000.0, 0.25, 2.0][(rng.next() % 3) as usize],
                    ..Default::default()
                };
                if !border && case % 4 == 0 {
                    img.swizzle = [1, 1, 1, 3];
                }
                let flags = [0, SAMPLE_FLAG_BIAS, SAMPLE_FLAG_EXPLICIT_LOD][(case % 3) as usize];
                let rgba8 = matches!(format, 37 | 44);
                if rgba8 && flags == 0 && !border {
                    // There the general sampler takes one LOD for the quad.
                    continue;
                }
                let step = [0.002, 0.05, 0.4][(rng.next() % 3) as usize];
                let (u0, v0) = (rng.unit() * 3.0 - 1.0, rng.unit() * 3.0 - 1.0);
                let mut lanes = [[0.0f32; 4]; 3];
                for l in 0..4 {
                    lanes[0][l] = u0 + (l & 1) as f32 * step + rng.unit() * 0.01;
                    lanes[1][l] = v0 + (l >> 1) as f32 * step + rng.unit() * 0.01;
                    lanes[2][l] = rng.unit() * 5.0 - 1.0;
                }
                let [u, v, extra] = lanes;
                let (mut fast, mut slow) = ([0.0f32; 16], [0.0f32; 52]);
                let (up, vp, ep) = (u.as_ptr(), v.as_ptr(), extra.as_ptr());
                if !unsafe { sample_quad(&img, &samp, up, vp, ep, flags, fast.as_mut_ptr()) } {
                    continue;
                }
                taken += 1;
                sample_2d_quad_resolved::<false>(&img, &samp, up, vp, ep, flags, slow.as_mut_ptr());
                for i in 0..16 {
                    let tol = 2e-4 * slow[i].abs().max(1.0);
                    assert!(
                        (fast[i] - slow[i]).abs() <= tol,
                        "format {format} case {case} value {i}: {} against {}\n{samp:?}\nflags \
                         {flags} mips {}+{} u {u:?} v {v:?} extra {extra:?}",
                        fast[i], slow[i], img.base_mip, img.mip_count
                    );
                }
            }
        }
        assert!(taken > 300_000, "{taken} quads only");
    }

    #[test]
    fn min_and_max_filters_take_the_general_sampler() {
        let (_data, img) = image(37, 4, &mut Rng(0x9E37_79B9));
        for (reduction_mode, taken) in [(0, true), (1, false), (2, false)] {
            let samp = DescriptorSamplerBinding { reduction_mode, ..Default::default() };
            assert_eq!(kernel(&img, &samp, 0).is_some(), taken, "mode {reduction_mode}");
        }
    }

    /// `cargo test --release -p vrooom-jit quad_cost -- --ignored --nocapture`: whole 8×8 tiles.
    #[test]
    #[ignore]
    fn quad_cost() {
        let mut rng = Rng(7);
        for (format, bpp) in FORMATS {
            for (mips, border, texels) in [(1, false, 0.9), (4, false, 0.9), (4, false, 1.4), (4, true, 0.9), (1, false, 3.1)] {
                let (_data, mut img) = image(format, bpp, &mut rng);
                img.mip_count = mips;
                let mode = if border { 3 } else { 2 };
                let samp = DescriptorSamplerBinding {
                    mag_filter: 1,
                    min_filter: 1,
                    mipmap_mode: 1,
                    address_u: mode,
                    address_v: mode,
                    max_lod: 1000.0,
                    ..Default::default()
                };
                // SAFETY: neither outlives this function's locals.
                let (img_static, samp_static) = unsafe { (&*(&raw const img), &*(&raw const samp)) };
                let (du, dv) = (texels / 40.0, texels / 24.0);
                let tiles: Vec<[[f32; 8]; 16]> = (0..512)
                    .map(|_| {
                        let (u, v) = (0.02 + rng.unit() * 0.6, 0.03 + rng.unit() * 0.4);
                        core::array::from_fn(|q| {
                            let (u, v) = (u + (q % 4 * 2) as f32 * du, v + (q / 4 * 2) as f32 * dv);
                            [u, u + du, u, u + du, v, v, v + dv, v + dv]
                        })
                    })
                    .collect();
                let mut out = [0.0f32; 52];
                let rounds = 40;
                let t = std::time::Instant::now();
                for _ in 0..rounds {
                    for tile in &tiles {
                        // SAFETY: the CPU has AVX2, FMA and F16C where this test is worth running.
                        unsafe {
                            let plan = Plan::new(Some((img_static, samp_static)), 0, 0, 0);
                            for q in tile {
                                let (u, v, e, o) = (q.as_ptr(), q[4..].as_ptr(), q.as_ptr(), out.as_mut_ptr());
                                assert!(plan.sample(u, v, e, o));
                            }
                        }
                    }
                }
                let ns = t.elapsed().as_nanos() as f64 / (rounds * tiles.len() * 16) as f64;
                println!("format {format:3} mips {mips} border {border:5} {texels} texels: {ns:6.1} ns");
            }
        }
    }
}
