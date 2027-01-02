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

//! Half-space edge equations, conservative super-tile coverage, and portable `fearless_simd`
//! 8×8 tile coverage evaluators (1×, subpixel, and 4× MSAA).

use fearless_simd::{i32x16, i32x8, Simd, SimdBase, SimdCombine, SimdMask};

use crate::{define_simd_dispatch, Fixed24_8, PixelRect, SampleLocations, Z_ORDER_QUAD_OFFSETS};

/// Half-space edge equation `E(x, y) = a * x + b * y + c + bias` in 24.8 subpixel space.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct EdgeEquation {
    pub a: i64,
    pub b: i64,
    pub c: i64,
    pub bias: i64,
}

#[cold]
#[inline(never)]
fn edge_c_i128_clamp(p0: i64, p1: i64) -> i64 {
    ((p0 as i128) - (p1 as i128)).clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

impl EdgeEquation {
    /// Positive inside CCW triangles in Vulkan Y-down screen space.
    #[inline]
    pub fn from_points(x0: Fixed24_8, y0: Fixed24_8, x1: Fixed24_8, y1: Fixed24_8) -> Self {
        let a = (y1.0 as i64) - (y0.0 as i64);
        let b = (x0.0 as i64) - (x1.0 as i64);
        // `i32 * i32` fits in `[-2^62, 2^62]`, so only the subtraction can overflow `i64`.
        let p0 = (x1.0 as i64) * (y0.0 as i64);
        let p1 = (x0.0 as i64) * (y1.0 as i64);
        let c = match p0.checked_sub(p1) {
            Some(v) => v,
            None => edge_c_i128_clamp(p0, p1),
        };
        // Vulkan Y-down top-left fill convention:
        // left edge goes down (a > 0), top edge is horizontal going left (a == 0 && b > 0).
        let is_top_left = a > 0 || (a == 0 && b > 0);
        let bias = if is_top_left { 0 } else { -1 };
        Self { a, b, c, bias }
    }

    #[inline(always)]
    pub fn eval_pixel_origin(&self, px: i32, py: i32) -> i64 {
        let sx = (px as i64) << Fixed24_8::SUBPIXEL_BITS;
        let sy = (py as i64) << Fixed24_8::SUBPIXEL_BITS;
        self.a * sx + self.b * sy + self.c + self.bias
    }

    #[inline(always)]
    pub fn eval_subpixel(&self, px: i32, py: i32, off_x_q8: i32, off_y_q8: i32) -> i64 {
        let sx = ((px as i64) << Fixed24_8::SUBPIXEL_BITS) + (off_x_q8 as i64);
        let sy = ((py as i64) << Fixed24_8::SUBPIXEL_BITS) + (off_y_q8 as i64);
        self.a * sx + self.b * sy + self.c + self.bias
    }

    #[inline(always)]
    pub fn eval_pixel_center(&self, px: i32, py: i32) -> i64 {
        self.eval_subpixel(px, py, Fixed24_8::HALF_PIXEL, Fixed24_8::HALF_PIXEL)
    }
}

/// Evaluate 2×2 quad coverage bits (lane 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)).
#[inline]
pub fn evaluate_quad_coverage(edges: &[EdgeEquation; 3], qx: i32, qy: i32) -> u8 {
    let coords = [(qx, qy), (qx + 1, qy), (qx, qy + 1), (qx + 1, qy + 1)];
    let mut mask = 0u8;
    for (lane, (px, py)) in coords.into_iter().enumerate() {
        if edges[0].eval_pixel_center(px, py) >= 0
            && edges[1].eval_pixel_center(px, py) >= 0
            && edges[2].eval_pixel_center(px, py) >= 0
        {
            mask |= 1 << lane;
        }
    }
    mask
}

/// Evaluate 2×2 quad coverage clamped to `clip_rect` (`viewport ∩ scissor`).
#[inline]
pub fn evaluate_quad_coverage_clamped(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    qx: i32,
    qy: i32,
) -> u8 {
    let coords = [(qx, qy), (qx + 1, qy), (qx, qy + 1), (qx + 1, qy + 1)];
    let mut mask = 0u8;
    for (lane, (px, py)) in coords.into_iter().enumerate() {
        if clip_rect.contains_pixel(px, py)
            && edges[0].eval_pixel_center(px, py) >= 0
            && edges[1].eval_pixel_center(px, py) >= 0
            && edges[2].eval_pixel_center(px, py) >= 0
        {
            mask |= 1 << lane;
        }
    }
    mask
}

/// Coverage classification of a triangle against a 64×64 pixel super-tile.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SuperTileCover {
    /// Entire 64×64 super-tile is strictly outside at least one triangle edge (skip all 64 tiles!).
    Reject,
    /// Triangle partially overlaps this 64×64 super-tile (evaluate overlapping 8×8 sub-tiles).
    Partial,
    /// All 4 corners of the 64×64 super-tile are inside all 3 edges AND `clip_rect`
    /// (every inner 8×8 sub-tile has full coverage — skip per-tile edge eval!).
    Full,
}

/// Bit-exact 4-corner coverage classification of a triangle against a 64×64 super-tile at
/// pixel origin `(st_px_x, st_px_y)` for pixel-center `(0.5, 0.5)` sampling.
#[inline]
pub fn evaluate_supertile_64x64(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
) -> SuperTileCover {
    evaluate_supertile_64x64_generic::<false>(
        edges,
        clip_rect,
        st_px_x,
        st_px_y,
        &SampleLocations::SINGLE_CENTER,
    )
}

/// Monomorphized bit-exact `ST_PX × ST_PX` (`32` or `64`) super-tile classifier supporting both
/// `MSAA = false` (1× standard or custom sample location) and `MSAA = true` (4× locations).
#[inline]
pub fn evaluate_supertile_generic<const MSAA: bool, const ST_PX: i32>(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
    samples: &SampleLocations,
) -> SuperTileCover {
    let span = (ST_PX - 1) as i64;
    let mut all_min_ge0 = true;
    for edge in edges {
        let e_orig = edge.eval_pixel_origin(st_px_x, st_px_y);
        let dx = edge.a << Fixed24_8::SUBPIXEL_BITS;
        let dy = edge.b << Fixed24_8::SUBPIXEL_BITS;
        let (s_min, s_max) = if MSAA {
            let mut lo = i64::MAX;
            let mut hi = i64::MIN;
            for &(sx, sy) in &samples.offsets_q8 {
                let off = edge.a * (sx as i64) + edge.b * (sy as i64);
                lo = lo.min(off);
                hi = hi.max(off);
            }
            (lo, hi)
        } else {
            let (sx, sy) = samples.offsets_q8[0];
            let off = edge.a * (sx as i64) + edge.b * (sy as i64);
            (off, off)
        };
        if e_orig + (dx * span).max(0) + (dy * span).max(0) + s_max < 0 {
            return SuperTileCover::Reject;
        }
        if e_orig + (dx * span).min(0) + (dy * span).min(0) + s_min < 0 {
            all_min_ge0 = false;
        }
    }

    let fully_in_clip = st_px_x >= clip_rect.min_x
        && st_px_x + ST_PX <= clip_rect.max_x
        && st_px_y >= clip_rect.min_y
        && st_px_y + ST_PX <= clip_rect.max_y;

    if fully_in_clip && all_min_ge0 {
        SuperTileCover::Full
    } else {
        SuperTileCover::Partial
    }
}

/// Monomorphized bit-exact 64×64 super-tile classifier supporting both `MSAA = false`
/// (1× standard or custom sample location) and `MSAA = true` (4× standard or custom locations).
#[inline(always)]
pub fn evaluate_supertile_64x64_generic<const MSAA: bool>(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
    samples: &SampleLocations,
) -> SuperTileCover {
    evaluate_supertile_generic::<MSAA, 64>(edges, clip_rect, st_px_x, st_px_y, samples)
}

/// Conservative `ST_PX × ST_PX` (`32` or `64`) super-tile rejection test spanning all possible
/// 8-bit sample positions `[0..=255] × [0..=255]` inside every pixel.
#[inline]
pub fn evaluate_supertile_conservative<const ST_PX: i32>(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
) -> SuperTileCover {
    let span = (ST_PX - 1) as i64;
    let mut all_min_ge0 = true;
    for edge in edges {
        let e_orig = edge.eval_pixel_origin(st_px_x, st_px_y);
        let dx = edge.a << Fixed24_8::SUBPIXEL_BITS;
        let dy = edge.b << Fixed24_8::SUBPIXEL_BITS;
        let s_max = (edge.a * 255).max(0) + (edge.b * 255).max(0);
        let s_min = (edge.a * 255).min(0) + (edge.b * 255).min(0);
        if e_orig + (dx * span).max(0) + (dy * span).max(0) + s_max < 0 {
            return SuperTileCover::Reject;
        }
        if e_orig + (dx * span).min(0) + (dy * span).min(0) + s_min < 0 {
            all_min_ge0 = false;
        }
    }

    let fully_in_clip = st_px_x >= clip_rect.min_x
        && st_px_x + ST_PX <= clip_rect.max_x
        && st_px_y >= clip_rect.min_y
        && st_px_y + ST_PX <= clip_rect.max_y;

    if fully_in_clip && all_min_ge0 {
        SuperTileCover::Full
    } else {
        SuperTileCover::Partial
    }
}

/// Conservative 64×64 super-tile rejection test spanning all possible 8-bit sample positions
/// `[0..=255] × [0..=255]` inside every pixel (safe for binner regardless of dynamic sample locations).
#[inline(always)]
pub fn evaluate_supertile_64x64_conservative(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    st_px_x: i32,
    st_px_y: i32,
) -> SuperTileCover {
    evaluate_supertile_conservative::<64>(edges, clip_rect, st_px_x, st_px_y)
}

/// Maps an 8-bit horizontal coverage mask for a single tile row (`bit x` for `x = 0..8`) into
/// the Morton Z-order quad positions for `y = 0` (`q = 0, 1, 4, 5`, top 2 bits of each nibble).
/// Rows `y = 1..8` shift this table by `[0, 2, 8, 10, 32, 34, 40, 42]`.
const ROW_BITS_TO_QUAD_EVEN: [u64; 256] = {
    let mut tbl = [0u64; 256];
    let mut r = 0usize;
    while r < 256 {
        let q0 = (r & 0x03) as u64;
        let q1 = ((r >> 2) & 0x03) as u64;
        let q4 = ((r >> 4) & 0x03) as u64;
        let q5 = ((r >> 6) & 0x03) as u64;
        tbl[r] = q0 | (q1 << 4) | (q4 << 16) | (q5 << 20);
        r += 1;
    }
    tbl
};

/// Expands the low 4 bits of `n` into bit 0 of four consecutive bytes (`bit i` -> byte `i`).
const NIBBLE_TO_BYTE_BITS: [u32; 16] = {
    let mut tbl = [0u32; 16];
    let mut n = 0usize;
    while n < 16 {
        let mut v = 0u32;
        let mut x = 0usize;
        while x < 4 {
            if (n >> x) & 1 != 0 {
                v |= 1u32 << (8 * x);
            }
            x += 1;
        }
        tbl[n] = v;
        n += 1;
    }
    tbl
};

/// Interleaves the 3-bit `(x, y)` coordinates of an 8×8 row-major bitboard into Morton
/// (Z-order) lane order (`x0, y0, x1, y1, x2, y2`) using three delta-swap bit permutations.
#[inline(always)]
fn morton_bits(mut x: u64) -> u64 {
    let t = ((x >> 12) ^ x) & 0x0000_F0F0_0000_F0F0;
    x ^= t ^ (t << 12);
    let t = ((x >> 6) ^ x) & 0x00CC_00CC_00CC_00CC;
    x ^= t ^ (t << 6);
    let t = ((x >> 4) ^ x) & 0x00F0_00F0_00F0_00F0;
    x ^= t ^ (t << 4);
    x
}

#[inline(always)]
fn rows_to_zorder_live(rows: [u8; 8]) -> u64 {
    ROW_BITS_TO_QUAD_EVEN[rows[0] as usize]
        | (ROW_BITS_TO_QUAD_EVEN[rows[1] as usize] << 2)
        | (ROW_BITS_TO_QUAD_EVEN[rows[2] as usize] << 8)
        | (ROW_BITS_TO_QUAD_EVEN[rows[3] as usize] << 10)
        | (ROW_BITS_TO_QUAD_EVEN[rows[4] as usize] << 32)
        | (ROW_BITS_TO_QUAD_EVEN[rows[5] as usize] << 34)
        | (ROW_BITS_TO_QUAD_EVEN[rows[6] as usize] << 40)
        | (ROW_BITS_TO_QUAD_EVEN[rows[7] as usize] << 42)
}

#[inline(always)]
pub(crate) fn rows_to_zorder_masks(rows: [u8; 8]) -> (u64, u64) {
    let live_mask = rows_to_zorder_live(rows);
    let t = (live_mask | (live_mask >> 1)) & 0x5555_5555_5555_5555;
    let any = (t | (t >> 2)) & 0x1111_1111_1111_1111;
    (any * 0xF, live_mask)
}

/// Packs 16 bits sitting at positions `4*q` (`q = 0..16`) of `x` into a contiguous `u16`.
#[inline(always)]
fn compress_nibble_bits(mut x: u64) -> u16 {
    x = (x | (x >> 3)) & 0x0303_0303_0303_0303;
    x = (x | (x >> 6)) & 0x000F_000F_000F_000F;
    x = (x | (x >> 12)) & 0x0000_00FF_0000_00FF;
    (x | (x >> 24)) as u16
}

/// Collapse a 64-bit Z-order pixel mask (4 bits per quad) into a 16-bit quad mask where
/// bit `q` is `1` iff all 4 pixels in quad `q` are set (`nibble == 0xF`).
#[inline(always)]
fn zorder_full_quad_mask(all_live: u64) -> u16 {
    let p2 = all_live & (all_live >> 1) & 0x5555_5555_5555_5555;
    let p4 = p2 & (p2 >> 2) & 0x1111_1111_1111_1111;
    // Sparse edge tiles usually have 0 or 1 full quad; dense tiles use the SWAR pack.
    if p4 & p4.wrapping_sub(1) == 0 {
        return if p4 == 0 {
            0
        } else {
            1u16 << (p4.trailing_zeros() >> 2)
        };
    }
    compress_nibble_bits(p4)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_rows_8x8_simd<S: Simd>(
    simd: S,
    e0: i32,
    dx0: i32,
    dy0: i32,
    e1: i32,
    dx1: i32,
    dy1: i32,
    e2: i32,
    dx2: i32,
    dy2: i32,
) -> [u8; 8] {
    if S::i32s::LEN >= 16 {
        let ramp = i32x16::from_slice(simd, &[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]);
        let zero = i32x16::splat(simd, 0);
        let dy0_2 = i32x16::splat(simd, dy0.wrapping_mul(2));
        let dy1_2 = i32x16::splat(simd, dy1.wrapping_mul(2));
        let dy2_2 = i32x16::splat(simd, dy2.wrapping_mul(2));
        let mut r0 = i32x8::splat(simd, e0).combine(i32x8::splat(simd, e0.wrapping_add(dy0)))
            + ramp * i32x16::splat(simd, dx0);
        let mut r1 = i32x8::splat(simd, e1).combine(i32x8::splat(simd, e1.wrapping_add(dy1)))
            + ramp * i32x16::splat(simd, dx1);
        let mut r2 = i32x8::splat(simd, e2).combine(i32x8::splat(simd, e2.wrapping_add(dy2)))
            + ramp * i32x16::splat(simd, dx2);
        let mut rows = [0u8; 8];
        for pair in 0..4usize {
            let inside = r0 | r1 | r2;
            let bits = (!inside.simd_lt(zero).to_bitmask()) as u16;
            rows[pair * 2] = bits as u8;
            rows[pair * 2 + 1] = (bits >> 8) as u8;
            r0 += dy0_2;
            r1 += dy1_2;
            r2 += dy2_2;
        }
        return rows;
    }
    let ramp = i32x8::from_slice(simd, &[0, 1, 2, 3, 4, 5, 6, 7]);
    let zero = i32x8::splat(simd, 0);
    let dy0_v = i32x8::splat(simd, dy0);
    let dy1_v = i32x8::splat(simd, dy1);
    let dy2_v = i32x8::splat(simd, dy2);
    let mut r0 = i32x8::splat(simd, e0) + ramp * i32x8::splat(simd, dx0);
    let mut r1 = i32x8::splat(simd, e1) + ramp * i32x8::splat(simd, dx1);
    let mut r2 = i32x8::splat(simd, e2) + ramp * i32x8::splat(simd, dx2);
    let mut rows = [0u8; 8];
    for row in &mut rows {
        let inside = r0 | r1 | r2;
        *row = (!inside.simd_lt(zero).to_bitmask()) as u8;
        r0 += dy0_v;
        r1 += dy1_v;
        r2 += dy2_v;
    }
    rows
}

define_simd_dispatch! {
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_rows_8x8_fast(
        e0: i32,
        dx0: i32,
        dy0: i32,
        e1: i32,
        dx1: i32,
        dy1: i32,
        e2: i32,
        dx2: i32,
        dy2: i32,
    ) -> [u8; 8] => eval_rows_8x8_simd
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_rows_8x8_msaa4_simd<S: Simd>(
    simd: S,
    e0: i32,
    dx0: i32,
    dy0: i32,
    s0_off: [i32; 4],
    e1: i32,
    dx1: i32,
    dy1: i32,
    s1_off: [i32; 4],
    e2: i32,
    dx2: i32,
    dy2: i32,
    s2_off: [i32; 4],
) -> [[u8; 8]; 4] {
    if S::i32s::LEN >= 16 {
        let ramp = i32x16::from_slice(simd, &[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]);
        let zero = i32x16::splat(simd, 0);
        let dy0_2 = i32x16::splat(simd, dy0.wrapping_mul(2));
        let dy1_2 = i32x16::splat(simd, dy1.wrapping_mul(2));
        let dy2_2 = i32x16::splat(simd, dy2.wrapping_mul(2));
        let base0 = ramp * i32x16::splat(simd, dx0);
        let base1 = ramp * i32x16::splat(simd, dx1);
        let base2 = ramp * i32x16::splat(simd, dx2);
        let mut rows = [[0u8; 8]; 4];
        for s in 0..4 {
            let b0 = e0.wrapping_add(s0_off[s]);
            let b1 = e1.wrapping_add(s1_off[s]);
            let b2 = e2.wrapping_add(s2_off[s]);
            let mut r0 =
                base0 + i32x8::splat(simd, b0).combine(i32x8::splat(simd, b0.wrapping_add(dy0)));
            let mut r1 =
                base1 + i32x8::splat(simd, b1).combine(i32x8::splat(simd, b1.wrapping_add(dy1)));
            let mut r2 =
                base2 + i32x8::splat(simd, b2).combine(i32x8::splat(simd, b2.wrapping_add(dy2)));
            for pair in 0..4usize {
                let inside = r0 | r1 | r2;
                let bits = (!inside.simd_lt(zero).to_bitmask()) as u16;
                rows[s][pair * 2] = bits as u8;
                rows[s][pair * 2 + 1] = (bits >> 8) as u8;
                r0 += dy0_2;
                r1 += dy1_2;
                r2 += dy2_2;
            }
        }
        return rows;
    }
    let ramp = i32x8::from_slice(simd, &[0, 1, 2, 3, 4, 5, 6, 7]);
    let zero = i32x8::splat(simd, 0);
    let dy0_v = i32x8::splat(simd, dy0);
    let dy1_v = i32x8::splat(simd, dy1);
    let dy2_v = i32x8::splat(simd, dy2);
    let base0 = ramp * i32x8::splat(simd, dx0);
    let base1 = ramp * i32x8::splat(simd, dx1);
    let base2 = ramp * i32x8::splat(simd, dx2);

    // Step one sample at a time to avoid keeping twelve broadcast offsets live.
    // Fold the offset into the origin with wrapping arithmetic (matches SIMD add).
    let mut rows = [[0u8; 8]; 4];
    for s in 0..4 {
        let mut r0 = base0 + i32x8::splat(simd, e0.wrapping_add(s0_off[s]));
        let mut r1 = base1 + i32x8::splat(simd, e1.wrapping_add(s1_off[s]));
        let mut r2 = base2 + i32x8::splat(simd, e2.wrapping_add(s2_off[s]));
        for row in &mut rows[s] {
            let inside = r0 | r1 | r2;
            *row = (!inside.simd_lt(zero).to_bitmask()) as u8;
            r0 += dy0_v;
            r1 += dy1_v;
            r2 += dy2_v;
        }
    }
    rows
}

define_simd_dispatch! {
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_rows_8x8_msaa4_fast(
        e0: i32,
        dx0: i32,
        dy0: i32,
        s0_off: [i32; 4],
        e1: i32,
        dx1: i32,
        dy1: i32,
        s1_off: [i32; 4],
        e2: i32,
        dx2: i32,
        dy2: i32,
        s2_off: [i32; 4],
    ) -> [[u8; 8]; 4] => eval_rows_8x8_msaa4_simd
}

#[inline(always)]
pub(crate) fn apply_clip_rows(
    rows: &mut [u8; 8],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
) {
    let cx0 = (clip_rect.min_x - tile_px_x).clamp(0, 8) as u32;
    let cx1 = (clip_rect.max_x - tile_px_x).clamp(0, 8) as u32;
    let clip_x_mask = if cx0 < cx1 {
        (((1u16 << (cx1 - cx0)) - 1) << cx0) as u8
    } else {
        0u8
    };
    let cy0 = (clip_rect.min_y - tile_px_y).clamp(0, 8) as u32;
    let cy1 = (clip_rect.max_y - tile_px_y).clamp(0, 8) as u32;
    let y_mask = if cy0 < cy1 {
        (u64::MAX >> ((8 - (cy1 - cy0)) * 8)) << (cy0 * 8)
    } else {
        0u64
    };
    let x_rep = u64::from_le_bytes([clip_x_mask; 8]);
    *rows = (u64::from_le_bytes(*rows) & x_rep & y_mask).to_le_bytes();
}

/// Evaluate all 16 Z-order 2×2 quads in an 8×8 tile at pixel origin `(tile_px_x, tile_px_y)`
/// for pixel-center `(0.5, 0.5)` single-sample coverage.
#[inline]
pub fn evaluate_tile_8x8(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
) -> (u64, u64) {
    evaluate_tile_8x8_subpixel(
        edges,
        clip_rect,
        tile_px_x,
        tile_px_y,
        Fixed24_8::HALF_PIXEL,
        Fixed24_8::HALF_PIXEL,
    )
}

/// Evaluate all 16 Z-order 2×2 quads in an 8×8 tile at arbitrary 8-bit subpixel offset
/// `(off_x_q8, off_y_q8)` (used by both standard 1× `(128, 128)` and `VK_EXT_sample_locations` 1×).
///
/// Uses bit-exact 4-corner trivial reject / trivial accept, trivially-inside edge clamping,
/// and SIMD 32-bit incremental edge stepping (AVX2 / SSE2 / NEON) with exact 64-bit fallback.
#[inline]
pub fn evaluate_tile_8x8_subpixel(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    off_x_q8: i32,
    off_y_q8: i32,
) -> (u64, u64) {
    let e0 = edges[0].eval_subpixel(tile_px_x, tile_px_y, off_x_q8, off_y_q8);
    let dx0 = edges[0].a << Fixed24_8::SUBPIXEL_BITS;
    let dy0 = edges[0].b << Fixed24_8::SUBPIXEL_BITS;
    let e0_max = e0 + (dx0 * 7).max(0) + (dy0 * 7).max(0);
    if e0_max < 0 {
        return (0, 0);
    }

    let e1 = edges[1].eval_subpixel(tile_px_x, tile_px_y, off_x_q8, off_y_q8);
    let dx1 = edges[1].a << Fixed24_8::SUBPIXEL_BITS;
    let dy1 = edges[1].b << Fixed24_8::SUBPIXEL_BITS;
    let e1_max = e1 + (dx1 * 7).max(0) + (dy1 * 7).max(0);
    if e1_max < 0 {
        return (0, 0);
    }

    let e2 = edges[2].eval_subpixel(tile_px_x, tile_px_y, off_x_q8, off_y_q8);
    let dx2 = edges[2].a << Fixed24_8::SUBPIXEL_BITS;
    let dy2 = edges[2].b << Fixed24_8::SUBPIXEL_BITS;
    let e2_max = e2 + (dx2 * 7).max(0) + (dy2 * 7).max(0);
    if e2_max < 0 {
        return (0, 0);
    }

    let fully_in_clip = tile_px_x >= clip_rect.min_x
        && tile_px_x + 8 <= clip_rect.max_x
        && tile_px_y >= clip_rect.min_y
        && tile_px_y + 8 <= clip_rect.max_y;

    let e0_min = e0 + (dx0 * 7).min(0) + (dy0 * 7).min(0);
    let e1_min = e1 + (dx1 * 7).min(0) + (dy1 * 7).min(0);
    let e2_min = e2 + (dx2 * 7).min(0) + (dy2 * 7).min(0);
    let all_inside_edges = e0_min >= 0 && e1_min >= 0 && e2_min >= 0;

    if all_inside_edges && fully_in_clip {
        return (u64::MAX, u64::MAX);
    }

    // Clamp trivially-inside edges (`eK_min >= 0`) to `(0, 0, 0)` so distant edges of giant
    // triangles never push the SIMD path into 64-bit fallback!
    let (se0, sdx0, sdy0, se0_min, se0_max) = if e0_min >= 0 {
        (0i64, 0i64, 0i64, 0i64, 0i64)
    } else {
        (e0, dx0, dy0, e0_min, e0_max)
    };
    let (se1, sdx1, sdy1, se1_min, se1_max) = if e1_min >= 0 {
        (0i64, 0i64, 0i64, 0i64, 0i64)
    } else {
        (e1, dx1, dy1, e1_min, e1_max)
    };
    let (se2, sdx2, sdy2, se2_min, se2_max) = if e2_min >= 0 {
        (0i64, 0i64, 0i64, 0i64, 0i64)
    } else {
        (e2, dx2, dy2, e2_min, e2_max)
    };

    const I32_LO: i64 = i32::MIN as i64;
    const I32_HI: i64 = i32::MAX as i64;
    const STEP_LIM: i64 = 268_435_455; // i32::MAX / 8 so `7 * dx` never overflows i32
    let fits_i32 = se0_min >= I32_LO
        && se0_max <= I32_HI
        && se1_min >= I32_LO
        && se1_max <= I32_HI
        && se2_min >= I32_LO
        && se2_max <= I32_HI
        && sdx0.abs() <= STEP_LIM
        && sdy0.abs() <= STEP_LIM
        && sdx1.abs() <= STEP_LIM
        && sdy1.abs() <= STEP_LIM
        && sdx2.abs() <= STEP_LIM
        && sdy2.abs() <= STEP_LIM;

    if fits_i32 {
        let mut rows = if all_inside_edges {
            [0xFFu8; 8]
        } else {
            unsafe {
                eval_rows_8x8_fast(
                    se0 as i32,
                    sdx0 as i32,
                    sdy0 as i32,
                    se1 as i32,
                    sdx1 as i32,
                    sdy1 as i32,
                    se2 as i32,
                    sdx2 as i32,
                    sdy2 as i32,
                )
            }
        };
        if !fully_in_clip {
            apply_clip_rows(&mut rows, clip_rect, tile_px_x, tile_px_y);
        }
        return rows_to_zorder_masks(rows);
    }

    evaluate_tile_8x8_i64_scalar(
        e0,
        dx0,
        dy0,
        e1,
        dx1,
        dy1,
        e2,
        dx2,
        dy2,
        clip_rect,
        tile_px_x,
        tile_px_y,
        fully_in_clip,
    )
}

/// Complete 8×8 tile coverage result for 4× MSAA.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TileEvalMsaa4 {
    /// 64-bit quad exec mask (all 4 lanes of quad `q` set iff any pixel in `q` has ≥1 covered sample).
    pub exec_mask: u64,
    /// 64-bit pixel live mask (bit `lane` set iff `sample_cov[lane] != 0`).
    pub live_mask: u64,
    /// 16-bit interior quad mask (bit `q` set iff all 4 pixels of quad `q` have `sample_cov == 0xF`).
    pub interior_quad_mask: u16,
    /// Per-pixel 4-bit sample coverage mask in Z-order quad-linear layout (`lane = q * 4 + sub`).
    pub sample_cov: [u8; 64],
}

impl TileEvalMsaa4 {
    pub const EMPTY: Self = Self {
        exec_mask: 0,
        live_mask: 0,
        interior_quad_mask: 0,
        sample_cov: [0u8; 64],
    };

    pub const FULL: Self = Self {
        exec_mask: u64::MAX,
        live_mask: u64::MAX,
        interior_quad_mask: 0xFFFF,
        sample_cov: [0xFu8; 64],
    };
}

/// Bit position of quad `q`'s top-left pixel in an 8×8 row-major bitboard (`8*y + x`).
const QUAD_POS: [u8; 16] = {
    let mut tbl = [0u8; 16];
    let mut q = 0usize;
    while q < 16 {
        tbl[q] = (((q & 1) << 1)
            | (((q >> 1) & 1) << 4)
            | (((q >> 2) & 1) << 2)
            | (((q >> 3) & 1) << 5)) as u8;
        q += 1;
    }
    tbl
};

/// Pack four row-major 8×8 sample coverage bitboards (`rows_s[s][y]` bit `x` = sample `s`
/// covers pixel `(x, y)`) into Z-order quad-linear `TileEvalMsaa4`, touching only active quads.
#[inline]
fn pack_msaa4_rows_to_eval(rows_s: [[u8; 8]; 4]) -> TileEvalMsaa4 {
    let p0 = u64::from_le_bytes(rows_s[0]);
    let p1 = u64::from_le_bytes(rows_s[1]);
    let p2 = u64::from_le_bytes(rows_s[2]);
    let p3 = u64::from_le_bytes(rows_s[3]);
    let any = p0 | p1 | p2 | p3;
    if any == 0 {
        return TileEvalMsaa4::EMPTY;
    }
    let all = p0 & p1 & p2 & p3;
    if all == u64::MAX {
        return TileEvalMsaa4::FULL;
    }
    let live_mask = morton_bits(any);
    let all_live = morton_bits(all);
    let t = (live_mask | (live_mask >> 1)) & 0x5555_5555_5555_5555;
    let anyq = (t | (t >> 2)) & 0x1111_1111_1111_1111;
    let exec_mask = anyq.wrapping_mul(0xF);
    let interior_quad_mask = zorder_full_quad_mask(all_live);
    let mut sample_cov = [0u8; 64];
    // `anyq` has a bit at position `4*q` for each active quad; visit only those quads.
    let mut active = anyq;
    while active != 0 {
        let q = ((active.trailing_zeros() >> 2) & 15) as usize;
        active &= active - 1;
        let base = q * 4;
        let quad = if (interior_quad_mask & (1u16 << q)) != 0 {
            0x0F0F_0F0Fu32
        } else {
            let pos = QUAD_POS[q] as u32;
            let mut quad = 0u32;
            // Each plane contributes a 2-bit top row and a 2-bit bottom row for this quad.
            let mut s = 0usize;
            while s < 4 {
                let p = [p0, p1, p2, p3][s];
                let bits = (((p >> pos) & 3) | (((p >> (pos + 8)) & 3) << 2)) as usize;
                quad |= NIBBLE_TO_BYTE_BITS[bits] << s;
                s += 1;
            }
            quad
        };
        sample_cov[base..base + 4].copy_from_slice(&quad.to_le_bytes());
    }
    TileEvalMsaa4 {
        exec_mask,
        live_mask,
        interior_quad_mask,
        sample_cov,
    }
}

/// Evaluate all 64 pixels × 4 samples in an 8×8 tile for 4× MSAA with programmable 8-bit
/// `SampleLocations`.
///
/// Classifies every 2×2 quad as interior (`interior_quad_mask` bit = 1, all 16 subsamples
/// covered) or edge (exact per-pixel 4-bit `sample_cov`), using SIMD 32-bit edge stepping
/// with bit-exact 64-bit fallback.
#[inline]
pub fn evaluate_tile_8x8_msaa4(
    edges: &[EdgeEquation; 3],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    samples: &SampleLocations,
) -> TileEvalMsaa4 {
    let mut e_orig = [0i64; 3];
    let mut dx = [0i64; 3];
    let mut dy = [0i64; 3];
    let mut s_off = [[0i64; 4]; 3];
    let mut e_min = [0i64; 3];
    let mut e_max = [0i64; 3];

    for k in 0..3 {
        let eo = edges[k].eval_pixel_origin(tile_px_x, tile_px_y);
        let dkx = edges[k].a << Fixed24_8::SUBPIXEL_BITS;
        let dky = edges[k].b << Fixed24_8::SUBPIXEL_BITS;
        let mut s_lo = i64::MAX;
        let mut s_hi = i64::MIN;
        for s in 0..4 {
            let (sx, sy) = samples.offsets_q8[s];
            let off = edges[k].a * (sx as i64) + edges[k].b * (sy as i64);
            s_off[k][s] = off;
            s_lo = s_lo.min(off);
            s_hi = s_hi.max(off);
        }
        let mx = eo + (dkx * 7).max(0) + (dky * 7).max(0) + s_hi;
        if mx < 0 {
            return TileEvalMsaa4::EMPTY;
        }
        let mn = eo + (dkx * 7).min(0) + (dky * 7).min(0) + s_lo;
        e_orig[k] = eo;
        dx[k] = dkx;
        dy[k] = dky;
        e_min[k] = mn;
        e_max[k] = mx;
    }

    let fully_in_clip = tile_px_x >= clip_rect.min_x
        && tile_px_x + 8 <= clip_rect.max_x
        && tile_px_y >= clip_rect.min_y
        && tile_px_y + 8 <= clip_rect.max_y;

    let all_inside_edges = e_min[0] >= 0 && e_min[1] >= 0 && e_min[2] >= 0;
    if all_inside_edges && fully_in_clip {
        return TileEvalMsaa4::FULL;
    }

    if all_inside_edges {
        let mut r = [0xFFu8; 8];
        apply_clip_rows(&mut r, clip_rect, tile_px_x, tile_px_y);
        return pack_msaa4_rows_to_eval([r, r, r, r]);
    }

    // Clamp trivially-inside edges so giant triangles stay on the 32-bit SIMD path.
    let mut se = [0i64; 3];
    let mut sdx = [0i64; 3];
    let mut sdy = [0i64; 3];
    let mut ss_off = [[0i32; 4]; 3];
    const I32_LO: i64 = i32::MIN as i64;
    const I32_HI: i64 = i32::MAX as i64;
    const STEP_LIM: i64 = 268_435_455;
    let mut fits_i32 = true;
    for k in 0..3 {
        if e_min[k] >= 0 {
            continue;
        }
        // Both base origin values `e_orig + x*dx + y*dy` AND shifted sample values must fit in i32!
        let base_lo = e_orig[k] + (dx[k] * 7).min(0) + (dy[k] * 7).min(0);
        let base_hi = e_orig[k] + (dx[k] * 7).max(0) + (dy[k] * 7).max(0);
        if base_lo < I32_LO
            || base_hi > I32_HI
            || e_min[k] < I32_LO
            || e_max[k] > I32_HI
            || dx[k].abs() > STEP_LIM
            || dy[k].abs() > STEP_LIM
        {
            fits_i32 = false;
            break;
        }
        se[k] = e_orig[k];
        sdx[k] = dx[k];
        sdy[k] = dy[k];
        for s in 0..4 {
            if s_off[k][s] < I32_LO || s_off[k][s] > I32_HI {
                fits_i32 = false;
                break;
            }
            ss_off[k][s] = s_off[k][s] as i32;
        }
        if !fits_i32 {
            break;
        }
    }

    if fits_i32 {
        let mut rows_s = unsafe {
            eval_rows_8x8_msaa4_fast(
                se[0] as i32,
                sdx[0] as i32,
                sdy[0] as i32,
                ss_off[0],
                se[1] as i32,
                sdx[1] as i32,
                sdy[1] as i32,
                ss_off[1],
                se[2] as i32,
                sdx[2] as i32,
                sdy[2] as i32,
                ss_off[2],
            )
        };
        if !fully_in_clip {
            for r in &mut rows_s {
                apply_clip_rows(r, clip_rect, tile_px_x, tile_px_y);
            }
        }
        return pack_msaa4_rows_to_eval(rows_s);
    }

    evaluate_tile_8x8_msaa4_i64_scalar(
        e_orig,
        dx,
        dy,
        s_off,
        clip_rect,
        tile_px_x,
        tile_px_y,
        fully_in_clip,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn evaluate_tile_8x8_msaa4_i64_scalar(
    e_orig: [i64; 3],
    dx: [i64; 3],
    dy: [i64; 3],
    s_off: [[i64; 4]; 3],
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    fully_in_clip: bool,
) -> TileEvalMsaa4 {
    let mut live_mask = 0u64;
    let mut exec_mask = 0u64;
    let mut interior_quad_mask = 0u16;
    let mut sample_cov = [0u8; 64];

    for (q, &(ox, oy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 4;
        let px0 = tile_px_x + (ox as i32);
        let py0 = tile_px_y + (oy as i32);
        if !fully_in_clip
            && (px0 + 1 < clip_rect.min_x
                || px0 >= clip_rect.max_x
                || py0 + 1 < clip_rect.min_y
                || py0 >= clip_rect.max_y)
        {
            continue;
        }
        let mut q_live = 0u64;
        let mut q_all_full = true;
        for sub in 0..4usize {
            let sx_i = (sub & 1) as i32;
            let sy_i = ((sub >> 1) & 1) as i32;
            let px = px0 + sx_i;
            let py = py0 + sy_i;
            if !fully_in_clip && !clip_rect.contains_pixel(px, py) {
                q_all_full = false;
                continue;
            }
            let ox64 = (ox as i64) + (sx_i as i64);
            let oy64 = (oy as i64) + (sy_i as i64);
            let p0 = e_orig[0] + ox64 * dx[0] + oy64 * dy[0];
            let p1 = e_orig[1] + ox64 * dx[1] + oy64 * dy[1];
            let p2 = e_orig[2] + ox64 * dx[2] + oy64 * dy[2];
            let mut cm = 0u8;
            for s in 0..4usize {
                if ((p0 + s_off[0][s]) | (p1 + s_off[1][s]) | (p2 + s_off[2][s])) >= 0 {
                    cm |= 1u8 << s;
                }
            }
            sample_cov[base + sub] = cm;
            if cm != 0 {
                q_live |= 1u64 << sub;
            }
            if cm != 0xF {
                q_all_full = false;
            }
        }
        if q_live != 0 {
            let shift = base as u32;
            live_mask |= q_live << shift;
            exec_mask |= 0xFu64 << shift;
            if q_all_full {
                interior_quad_mask |= 1u16 << q;
            }
        }
    }

    TileEvalMsaa4 {
        exec_mask,
        live_mask,
        interior_quad_mask,
        sample_cov,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn evaluate_tile_8x8_i64_scalar(
    e0: i64,
    dx0: i64,
    dy0: i64,
    e1: i64,
    dx1: i64,
    dy1: i64,
    e2: i64,
    dx2: i64,
    dy2: i64,
    clip_rect: PixelRect,
    tile_px_x: i32,
    tile_px_y: i32,
    fully_in_clip: bool,
) -> (u64, u64) {
    let mut live_mask = 0u64;
    let mut exec_mask = 0u64;
    if fully_in_clip {
        for (q, &(ox, oy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let ox64 = ox as i64;
            let oy64 = oy as i64;
            let q0 = e0 + ox64 * dx0 + oy64 * dy0;
            let q1 = e1 + ox64 * dx1 + oy64 * dy1;
            let q2 = e2 + ox64 * dx2 + oy64 * dy2;
            let mut m4 = 0u64;
            if (q0 | q1 | q2) >= 0 {
                m4 |= 1;
            }
            if ((q0 + dx0) | (q1 + dx1) | (q2 + dx2)) >= 0 {
                m4 |= 2;
            }
            if ((q0 + dy0) | (q1 + dy1) | (q2 + dy2)) >= 0 {
                m4 |= 4;
            }
            if ((q0 + dx0 + dy0) | (q1 + dx1 + dy1) | (q2 + dx2 + dy2)) >= 0 {
                m4 |= 8;
            }
            if m4 != 0 {
                let shift = (q as u32) * 4;
                live_mask |= m4 << shift;
                exec_mask |= 0xFu64 << shift;
            }
        }
    } else {
        for (q, &(ox, oy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let ox_i = ox as i32;
            let oy_i = oy as i32;
            let px = tile_px_x + ox_i;
            let py = tile_px_y + oy_i;
            if px + 1 < clip_rect.min_x
                || px >= clip_rect.max_x
                || py + 1 < clip_rect.min_y
                || py >= clip_rect.max_y
            {
                continue;
            }
            let ox64 = ox as i64;
            let oy64 = oy as i64;
            let q0 = e0 + ox64 * dx0 + oy64 * dy0;
            let q1 = e1 + ox64 * dx1 + oy64 * dy1;
            let q2 = e2 + ox64 * dx2 + oy64 * dy2;
            let mut m4 = 0u64;
            if clip_rect.contains_pixel(px, py) && (q0 | q1 | q2) >= 0 {
                m4 |= 1;
            }
            if clip_rect.contains_pixel(px + 1, py) && ((q0 + dx0) | (q1 + dx1) | (q2 + dx2)) >= 0 {
                m4 |= 2;
            }
            if clip_rect.contains_pixel(px, py + 1) && ((q0 + dy0) | (q1 + dy1) | (q2 + dy2)) >= 0 {
                m4 |= 4;
            }
            if clip_rect.contains_pixel(px + 1, py + 1)
                && ((q0 + dx0 + dy0) | (q1 + dx1 + dy1) | (q2 + dx2 + dy2)) >= 0
            {
                m4 |= 8;
            }
            if m4 != 0 {
                let shift = (q as u32) * 4;
                live_mask |= m4 << shift;
                exec_mask |= 0xFu64 << shift;
            }
        }
    }
    (exec_mask, live_mask)
}
