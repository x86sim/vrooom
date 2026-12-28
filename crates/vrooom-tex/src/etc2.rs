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

//! Software ETC2 / EAC 4x4 block texture decoders (Khronos Data Format Specification §15).
//!
//! Supports all 10 Vulkan ETC2/EAC formats required by Android Vulkan profiles:
//! - `VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK` (147) / `_SRGB_BLOCK` (148)
//! - `VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK` (149) / `_SRGB_BLOCK` (150)
//! - `VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK` (151) / `_SRGB_BLOCK` (152)
//! - `VK_FORMAT_EAC_R11_UNORM_BLOCK` (153) / `_SNORM_BLOCK` (154)
//! - `VK_FORMAT_EAC_R11G11_UNORM_BLOCK` (155) / `_SNORM_BLOCK` (156)

use std::cell::UnsafeCell;

use crate::texture::srgb_u8_to_linear;

pub const VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK: u32 = 147;
pub const VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK: u32 = 148;
pub const VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK: u32 = 149;
pub const VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK: u32 = 150;
pub const VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK: u32 = 151;
pub const VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK: u32 = 152;
pub const VK_FORMAT_EAC_R11_UNORM_BLOCK: u32 = 153;
pub const VK_FORMAT_EAC_R11_SNORM_BLOCK: u32 = 154;
pub const VK_FORMAT_EAC_R11G11_UNORM_BLOCK: u32 = 155;
pub const VK_FORMAT_EAC_R11G11_SNORM_BLOCK: u32 = 156;

#[inline]
pub const fn is_etc2_eac_format(fmt: u32) -> bool {
    fmt >= VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK && fmt <= VK_FORMAT_EAC_R11G11_SNORM_BLOCK
}

#[inline]
pub const fn etc2_eac_block_bytes(fmt: u32) -> u32 {
    match fmt {
        VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK
        | VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK
        | VK_FORMAT_EAC_R11G11_UNORM_BLOCK
        | VK_FORMAT_EAC_R11G11_SNORM_BLOCK => 16,
        _ => 8,
    }
}

/// ETC1/ETC2 opaque modifier tables indexed by `[table_idx][((msb << 1) | lsb)]`:
/// (msb=0, lsb=0) -> +small, (0,1) -> +large, (1,0) -> -small, (1,1) -> -large.
const ETC2_MODIFIER_TABLE: [[i32; 4]; 8] = [
    [2, 8, -2, -8],
    [5, 17, -5, -17],
    [9, 29, -9, -29],
    [13, 42, -13, -42],
    [18, 60, -18, -60],
    [24, 80, -24, -80],
    [33, 106, -33, -106],
    [47, 183, -47, -183],
];

/// ETC2 punchthrough (`opaque == 0`) modifier table for Differential mode:
/// (0,0) -> 0, (0,1) -> +large, (1,0) -> transparent, (1,1) -> -large.
const ETC2_PUNCHTHROUGH_MODIFIER_TABLE: [[i32; 4]; 8] = [
    [0, 8, 0, -8],
    [0, 17, 0, -17],
    [0, 29, 0, -29],
    [0, 42, 0, -42],
    [0, 60, 0, -60],
    [0, 80, 0, -80],
    [0, 106, 0, -106],
    [0, 183, 0, -183],
];

/// ETC2 T-mode and H-mode distance table.
const ETC2_DIST_TABLE: [i32; 8] = [3, 6, 11, 16, 23, 32, 41, 64];

/// EAC 16x8 modifier table (Khronos DFS §15.3 Table 15.10).
const EAC_MODIFIER_TABLE: [[i32; 8]; 16] = [
    [-3, -6, -9, -15, 2, 5, 8, 14],
    [-3, -7, -10, -13, 2, 6, 9, 12],
    [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11],
    [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10],
    [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9],
    [-2, -4, -8, -10, 1, 3, 7, 9],
    [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9],
    [-1, -2, -3, -10, 0, 1, 2, 9],
    [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
];

#[inline]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn sext3(v: u64) -> i32 {
    let v = (v & 7) as i32;
    if v >= 4 {
        v - 8
    } else {
        v
    }
}

#[inline]
fn expand4(v: u64) -> i32 {
    let c = (v & 0xF) as i32;
    (c << 4) | c
}

#[inline]
fn expand5(v: i32) -> i32 {
    let c = v & 0x1F;
    (c << 3) | (c >> 2)
}

#[inline]
fn expand6(v: u64) -> i32 {
    let c = (v & 0x3F) as i32;
    (c << 2) | (c >> 4)
}

#[inline]
fn expand7(v: u64) -> i32 {
    let c = (v & 0x7F) as i32;
    (c << 1) | (c >> 6)
}

#[cfg(test)]
#[inline]
fn decode_etc2_rgb_u8(w: u64, lx: u32, ly: u32, punchthrough: bool) -> [u8; 4] {
    // Column-major pixel index in 4x4 block.
    let pixel_idx = lx * 4 + ly;
    let lsb = ((w >> pixel_idx) & 1) as usize;
    let msb = ((w >> (pixel_idx + 16)) & 1) as usize;
    let p_code = (msb << 1) | lsb;

    let flip = ((w >> 32) & 1) != 0;
    let diff_or_opaque = ((w >> 33) & 1) != 0;

    let r5 = ((w >> 59) & 0x1F) as i32;
    let dr = sext3(w >> 56);
    let g5 = ((w >> 51) & 0x1F) as i32;
    let dg = sext3(w >> 48);
    let b5 = ((w >> 43) & 0x1F) as i32;
    let db = sext3(w >> 40);

    // Individual mode (only for non-punchthrough ETC2_RGB when diff == 0).
    if !punchthrough && !diff_or_opaque {
        let subblock = if flip { ly >= 2 } else { lx >= 2 };
        let (r, g, b, tbl) = if !subblock {
            (
                expand4(w >> 60),
                expand4(w >> 52),
                expand4(w >> 44),
                ((w >> 37) & 7) as usize,
            )
        } else {
            (
                expand4(w >> 56),
                expand4(w >> 48),
                expand4(w >> 40),
                ((w >> 34) & 7) as usize,
            )
        };
        let m = ETC2_MODIFIER_TABLE[tbl][p_code];
        return [clamp_u8(r + m), clamp_u8(g + m), clamp_u8(b + m), 255];
    }

    let r_sum = r5 + dr;
    let g_sum = g5 + dg;
    let b_sum = b5 + db;

    // T-mode: R + dR overflows [0, 31].
    if !(0..=31).contains(&r_sum) {
        if punchthrough && !diff_or_opaque && p_code == 2 {
            return [0, 0, 0, 0];
        }
        let r1 = expand4(((w >> 57) & 0xC) | ((w >> 56) & 0x3));
        let g1 = expand4(w >> 52);
        let b1 = expand4(w >> 48);
        let r2 = expand4(w >> 44);
        let g2 = expand4(w >> 40);
        let b2 = expand4(w >> 36);
        let da = (((w >> 33) & 0x6) | ((w >> 32) & 0x1)) as usize;
        let d = ETC2_DIST_TABLE[da];
        let (r, g, b) = match p_code {
            0 => (r1, g1, b1),
            1 => (r2 + d, g2 + d, b2 + d),
            2 => (r2, g2, b2),
            _ => (r2 - d, g2 - d, b2 - d),
        };
        return [clamp_u8(r), clamp_u8(g), clamp_u8(b), 255];
    }

    // H-mode: G + dG overflows [0, 31].
    if !(0..=31).contains(&g_sum) {
        if punchthrough && !diff_or_opaque && p_code == 2 {
            return [0, 0, 0, 0];
        }
        let r1 = expand4(w >> 59);
        let g1 = expand4(((w >> 55) & 0xE) | ((w >> 52) & 0x1));
        let b1 = expand4(((w >> 48) & 0x8) | ((w >> 47) & 0x7));
        let r2 = expand4(w >> 43);
        let g2 = expand4(w >> 39);
        let b2 = expand4(w >> 35);
        let c1 = (r1 << 16) | (g1 << 8) | b1;
        let c2 = (r2 << 16) | (g2 << 8) | b2;
        let da_hi = ((w >> 34) & 1) << 2;
        let da_mid = ((w >> 32) & 1) << 1;
        let da_lo = u64::from(c1 >= c2);
        let d = ETC2_DIST_TABLE[(da_hi | da_mid | da_lo) as usize];
        let (r, g, b) = match p_code {
            0 => (r1 + d, g1 + d, b1 + d),
            1 => (r1 - d, g1 - d, b1 - d),
            2 => (r2 + d, g2 + d, b2 + d),
            _ => (r2 - d, g2 - d, b2 - d),
        };
        return [clamp_u8(r), clamp_u8(g), clamp_u8(b), 255];
    }

    // Planar mode: B + dB overflows [0, 31].
    if !(0..=31).contains(&b_sum) {
        // Planar mode is always opaque even in punchthrough RGBA1 format.
        let ro = expand6(w >> 57);
        let go = expand7(((w >> 50) & 0x40) | ((w >> 49) & 0x3F));
        let bo = expand6(((w >> 43) & 0x20) | ((w >> 40) & 0x18) | ((w >> 39) & 0x7));
        let rh = expand6(((w >> 33) & 0x3E) | ((w >> 32) & 0x1));
        let gh = expand7(w >> 25);
        let bh = expand6(w >> 19);
        let rv = expand6(w >> 13);
        let gv = expand7(w >> 6);
        let bv = expand6(w);
        let x = lx as i32;
        let y = ly as i32;
        let r = (x * (rh - ro) + y * (rv - ro) + 4 * ro + 2) >> 2;
        let g = (x * (gh - go) + y * (gv - go) + 4 * go + 2) >> 2;
        let b = (x * (bh - bo) + y * (bv - bo) + 4 * bo + 2) >> 2;
        return [clamp_u8(r), clamp_u8(g), clamp_u8(b), 255];
    }

    // Differential mode.
    let subblock = if flip { ly >= 2 } else { lx >= 2 };
    let (r, g, b, tbl) = if !subblock {
        (
            expand5(r5),
            expand5(g5),
            expand5(b5),
            ((w >> 37) & 7) as usize,
        )
    } else {
        (
            expand5(r_sum),
            expand5(g_sum),
            expand5(b_sum),
            ((w >> 34) & 7) as usize,
        )
    };
    if punchthrough && !diff_or_opaque {
        if p_code == 2 {
            return [0, 0, 0, 0];
        }
        let m = ETC2_PUNCHTHROUGH_MODIFIER_TABLE[tbl][p_code];
        return [clamp_u8(r + m), clamp_u8(g + m), clamp_u8(b + m), 255];
    }
    let m = ETC2_MODIFIER_TABLE[tbl][p_code];
    [clamp_u8(r + m), clamp_u8(g + m), clamp_u8(b + m), 255]
}

#[cfg(test)]
#[inline]
fn decode_eac_alpha_u8(w: u64, lx: u32, ly: u32) -> u8 {
    let base = ((w >> 56) & 0xFF) as i32;
    let mult = ((w >> 52) & 0xF) as i32;
    let tbl = ((w >> 48) & 0xF) as usize;
    let pixel_idx = lx * 4 + ly;
    let mod_idx = ((w >> (45 - 3 * pixel_idx)) & 7) as usize;
    let m = EAC_MODIFIER_TABLE[tbl][mod_idx];
    clamp_u8(base + m * mult)
}

#[cfg(test)]
#[inline]
fn decode_eac_r11_unorm(w: u64, lx: u32, ly: u32) -> f32 {
    let base = ((w >> 56) & 0xFF) as i32;
    let mult = ((w >> 52) & 0xF) as i32;
    let tbl = ((w >> 48) & 0xF) as usize;
    let pixel_idx = lx * 4 + ly;
    let mod_idx = ((w >> (45 - 3 * pixel_idx)) & 7) as usize;
    let m = EAC_MODIFIER_TABLE[tbl][mod_idx];
    let val = if mult == 0 {
        (base * 8 + 4 + m).clamp(0, 2047)
    } else {
        (base * 8 + 4 + m * mult * 8).clamp(0, 2047)
    };
    (val as f32) / 2047.0
}

#[cfg(test)]
#[inline]
fn decode_eac_r11_snorm(w: u64, lx: u32, ly: u32) -> f32 {
    let mut base = ((w >> 56) as i8) as i32;
    if base == -128 {
        base = -127;
    }
    let mult = ((w >> 52) & 0xF) as i32;
    let tbl = ((w >> 48) & 0xF) as usize;
    let pixel_idx = lx * 4 + ly;
    let mod_idx = ((w >> (45 - 3 * pixel_idx)) & 7) as usize;
    let m = EAC_MODIFIER_TABLE[tbl][mod_idx];
    let val = if mult == 0 {
        (base * 8 + m).clamp(-1023, 1023)
    } else {
        (base * 8 + m * mult * 8).clamp(-1023, 1023)
    };
    (val as f32) / 1023.0
}

#[inline]
unsafe fn read_be_u64(ptr: *const u8) -> u64 {
    let mut b = [0u8; 8];
    core::ptr::copy_nonoverlapping(ptr, b.as_mut_ptr(), 8);
    u64::from_be_bytes(b)
}

#[inline(always)]
fn pack_rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

#[inline(always)]
pub const fn is_etc2_8bit_format(fmt: u32) -> bool {
    fmt >= VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK && fmt <= VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK
}

#[inline(always)]
pub const fn is_etc2_srgb_format(fmt: u32) -> bool {
    matches!(
        fmt,
        VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK
            | VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK
            | VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK
    )
}

#[inline(never)]
fn decode_etc2_rgb_block_u32(w: u64, punchthrough: bool, out: &mut [u32; 16]) {
    let flip = ((w >> 32) & 1) != 0;
    let diff_or_opaque = ((w >> 33) & 1) != 0;

    let r5 = ((w >> 59) & 0x1F) as i32;
    let dr = sext3(w >> 56);
    let g5 = ((w >> 51) & 0x1F) as i32;
    let dg = sext3(w >> 48);
    let b5 = ((w >> 43) & 0x1F) as i32;
    let db = sext3(w >> 40);

    // Individual mode.
    if !punchthrough && !diff_or_opaque {
        let r0 = expand4(w >> 60);
        let g0 = expand4(w >> 52);
        let b0 = expand4(w >> 44);
        let t0 = ((w >> 37) & 7) as usize;
        let r1 = expand4(w >> 56);
        let g1 = expand4(w >> 48);
        let b1 = expand4(w >> 40);
        let t1 = ((w >> 34) & 7) as usize;
        let mut pal = [[0u32; 4]; 2];
        for p in 0..4 {
            let m0 = ETC2_MODIFIER_TABLE[t0][p];
            pal[0][p] = pack_rgba8(clamp_u8(r0 + m0), clamp_u8(g0 + m0), clamp_u8(b0 + m0), 255);
            let m1 = ETC2_MODIFIER_TABLE[t1][p];
            pal[1][p] = pack_rgba8(clamp_u8(r1 + m1), clamp_u8(g1 + m1), clamp_u8(b1 + m1), 255);
        }
        for ly in 0..4u32 {
            for lx in 0..4u32 {
                let pixel_idx = lx * 4 + ly;
                let p_code =
                    ((((w >> (pixel_idx + 16)) & 1) << 1) | ((w >> pixel_idx) & 1)) as usize;
                let sb = usize::from(if flip { ly >= 2 } else { lx >= 2 });
                out[(ly * 4 + lx) as usize] = pal[sb][p_code];
            }
        }
        return;
    }

    let r_sum = r5 + dr;
    let g_sum = g5 + dg;
    let b_sum = b5 + db;

    // T-mode.
    if !(0..=31).contains(&r_sum) {
        let r1 = expand4(((w >> 57) & 0xC) | ((w >> 56) & 0x3));
        let g1 = expand4(w >> 52);
        let b1 = expand4(w >> 48);
        let r2 = expand4(w >> 44);
        let g2 = expand4(w >> 40);
        let b2 = expand4(w >> 36);
        let da = (((w >> 33) & 0x6) | ((w >> 32) & 0x1)) as usize;
        let d = ETC2_DIST_TABLE[da];
        let pal = [
            pack_rgba8(clamp_u8(r1), clamp_u8(g1), clamp_u8(b1), 255),
            pack_rgba8(clamp_u8(r2 + d), clamp_u8(g2 + d), clamp_u8(b2 + d), 255),
            if punchthrough && !diff_or_opaque {
                0
            } else {
                pack_rgba8(clamp_u8(r2), clamp_u8(g2), clamp_u8(b2), 255)
            },
            pack_rgba8(clamp_u8(r2 - d), clamp_u8(g2 - d), clamp_u8(b2 - d), 255),
        ];
        for ly in 0..4u32 {
            for lx in 0..4u32 {
                let pixel_idx = lx * 4 + ly;
                let p_code =
                    ((((w >> (pixel_idx + 16)) & 1) << 1) | ((w >> pixel_idx) & 1)) as usize;
                out[(ly * 4 + lx) as usize] = pal[p_code];
            }
        }
        return;
    }

    // H-mode.
    if !(0..=31).contains(&g_sum) {
        let r1 = expand4(w >> 59);
        let g1 = expand4(((w >> 55) & 0xE) | ((w >> 52) & 0x1));
        let b1 = expand4(((w >> 48) & 0x8) | ((w >> 47) & 0x7));
        let r2 = expand4(w >> 43);
        let g2 = expand4(w >> 39);
        let b2 = expand4(w >> 35);
        let c1 = (r1 << 16) | (g1 << 8) | b1;
        let c2 = (r2 << 16) | (g2 << 8) | b2;
        let da_hi = ((w >> 34) & 1) << 2;
        let da_mid = ((w >> 32) & 1) << 1;
        let da_lo = u64::from(c1 >= c2);
        let d = ETC2_DIST_TABLE[(da_hi | da_mid | da_lo) as usize];
        let pal = [
            pack_rgba8(clamp_u8(r1 + d), clamp_u8(g1 + d), clamp_u8(b1 + d), 255),
            pack_rgba8(clamp_u8(r1 - d), clamp_u8(g1 - d), clamp_u8(b1 - d), 255),
            if punchthrough && !diff_or_opaque {
                0
            } else {
                pack_rgba8(clamp_u8(r2 + d), clamp_u8(g2 + d), clamp_u8(b2 + d), 255)
            },
            pack_rgba8(clamp_u8(r2 - d), clamp_u8(g2 - d), clamp_u8(b2 - d), 255),
        ];
        for ly in 0..4u32 {
            for lx in 0..4u32 {
                let pixel_idx = lx * 4 + ly;
                let p_code =
                    ((((w >> (pixel_idx + 16)) & 1) << 1) | ((w >> pixel_idx) & 1)) as usize;
                out[(ly * 4 + lx) as usize] = pal[p_code];
            }
        }
        return;
    }

    // Planar mode.
    if !(0..=31).contains(&b_sum) {
        let ro = expand6(w >> 57);
        let go = expand7(((w >> 50) & 0x40) | ((w >> 49) & 0x3F));
        let bo = expand6(((w >> 43) & 0x20) | ((w >> 40) & 0x18) | ((w >> 39) & 0x7));
        let rh = expand6(((w >> 33) & 0x3E) | ((w >> 32) & 0x1));
        let gh = expand7(w >> 25);
        let bh = expand6(w >> 19);
        let rv = expand6(w >> 13);
        let gv = expand7(w >> 6);
        let bv = expand6(w);
        let drx = rh - ro;
        let dgx = gh - go;
        let dbx = bh - bo;
        let dry = rv - ro;
        let dgy = gv - go;
        let dby = bv - bo;
        for ly in 0..4i32 {
            let ry = ly * dry + 4 * ro + 2;
            let gy = ly * dgy + 4 * go + 2;
            let by = ly * dby + 4 * bo + 2;
            for lx in 0..4i32 {
                let r = (lx * drx + ry) >> 2;
                let g = (lx * dgx + gy) >> 2;
                let b = (lx * dbx + by) >> 2;
                out[(ly * 4 + lx) as usize] =
                    pack_rgba8(clamp_u8(r), clamp_u8(g), clamp_u8(b), 255);
            }
        }
        return;
    }

    // Differential mode.
    let r0 = expand5(r5);
    let g0 = expand5(g5);
    let b0 = expand5(b5);
    let t0 = ((w >> 37) & 7) as usize;
    let r1 = expand5(r_sum);
    let g1 = expand5(g_sum);
    let b1 = expand5(b_sum);
    let t1 = ((w >> 34) & 7) as usize;
    let pt_trans = punchthrough && !diff_or_opaque;
    let mut pal = [[0u32; 4]; 2];
    for p in 0..4 {
        if pt_trans && p == 2 {
            pal[0][p] = 0;
            pal[1][p] = 0;
        } else {
            let m0 = if pt_trans {
                ETC2_PUNCHTHROUGH_MODIFIER_TABLE[t0][p]
            } else {
                ETC2_MODIFIER_TABLE[t0][p]
            };
            let m1 = if pt_trans {
                ETC2_PUNCHTHROUGH_MODIFIER_TABLE[t1][p]
            } else {
                ETC2_MODIFIER_TABLE[t1][p]
            };
            pal[0][p] = pack_rgba8(clamp_u8(r0 + m0), clamp_u8(g0 + m0), clamp_u8(b0 + m0), 255);
            pal[1][p] = pack_rgba8(clamp_u8(r1 + m1), clamp_u8(g1 + m1), clamp_u8(b1 + m1), 255);
        }
    }
    for ly in 0..4u32 {
        for lx in 0..4u32 {
            let pixel_idx = lx * 4 + ly;
            let p_code = ((((w >> (pixel_idx + 16)) & 1) << 1) | ((w >> pixel_idx) & 1)) as usize;
            let sb = usize::from(if flip { ly >= 2 } else { lx >= 2 });
            out[(ly * 4 + lx) as usize] = pal[sb][p_code];
        }
    }
}

#[inline(never)]
fn apply_eac_alpha_block_u32(wa: u64, out: &mut [u32; 16]) {
    let base = ((wa >> 56) & 0xFF) as i32;
    let mult = ((wa >> 52) & 0xF) as i32;
    let tbl = &EAC_MODIFIER_TABLE[((wa >> 48) & 0xF) as usize];
    for lx in 0..4u32 {
        for ly in 0..4u32 {
            let pixel_idx = lx * 4 + ly;
            let mod_idx = ((wa >> (45 - 3 * pixel_idx)) & 7) as usize;
            let a = clamp_u8(base + tbl[mod_idx] * mult) as u32;
            let dst = &mut out[(ly * 4 + lx) as usize];
            *dst = (*dst & 0x00FF_FFFF) | (a << 24);
        }
    }
}

#[inline(never)]
fn decode_eac_11_channel_block(w: u64, signed: bool, out: &mut [f32; 16]) {
    let mult = ((w >> 52) & 0xF) as i32;
    let tbl = &EAC_MODIFIER_TABLE[((w >> 48) & 0xF) as usize];
    if signed {
        let mut base = ((w >> 56) as i8) as i32;
        if base == -128 {
            base = -127;
        }
        let b8 = base * 8;
        let m8 = mult * 8;
        for lx in 0..4u32 {
            for ly in 0..4u32 {
                let pixel_idx = lx * 4 + ly;
                let mod_idx = ((w >> (45 - 3 * pixel_idx)) & 7) as usize;
                let m = tbl[mod_idx];
                let val = if mult == 0 {
                    (b8 + m).clamp(-1023, 1023)
                } else {
                    (b8 + m * m8).clamp(-1023, 1023)
                };
                out[(ly * 4 + lx) as usize] = (val as f32) / 1023.0;
            }
        }
    } else {
        let base = ((w >> 56) & 0xFF) as i32;
        let b8 = base * 8 + 4;
        let m8 = mult * 8;
        for lx in 0..4u32 {
            for ly in 0..4u32 {
                let pixel_idx = lx * 4 + ly;
                let mod_idx = ((w >> (45 - 3 * pixel_idx)) & 7) as usize;
                let m = tbl[mod_idx];
                let val = if mult == 0 {
                    (b8 + m).clamp(0, 2047)
                } else {
                    (b8 + m * m8).clamp(0, 2047)
                };
                out[(ly * 4 + lx) as usize] = (val as f32) / 2047.0;
            }
        }
    }
}

#[inline(always)]
fn hash_etc2_key(lo: u64, hi: u64, fmt: u32) -> usize {
    let h = (lo ^ hi.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (fmt as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h ^ (h >> 32)) as usize
}

const ETC2_8BIT_SETS: usize = 128;
#[repr(C)]
struct Etc2Block8Entry {
    lo: u64,
    hi: u64,
    fmt: u32, // 0 = empty sentinel (valid ETC2 formats are 147..=152)
    _pad: u32,
    px: [u32; 16],
}

struct Etc2Block8Cache {
    entries: [Etc2Block8Entry; ETC2_8BIT_SETS * 2],
    victim: [u8; ETC2_8BIT_SETS],
}

impl Etc2Block8Cache {
    fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

const EAC_11_SETS: usize = 64;
#[repr(C)]
struct Eac11Entry {
    lo: u64,
    hi: u64,
    fmt: u32, // 0 = empty sentinel
    _pad: u32,
    r: [f32; 16],
    g: [f32; 16],
}

struct Eac11Cache {
    entries: [Eac11Entry; EAC_11_SETS * 2],
    victim: [u8; EAC_11_SETS],
}

impl Eac11Cache {
    fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

thread_local! {
    static ETC2_8BIT_CACHE: UnsafeCell<Option<Box<Etc2Block8Cache>>> = const { UnsafeCell::new(None) };
    static EAC_11_CACHE: UnsafeCell<Option<Box<Eac11Cache>>> = const { UnsafeCell::new(None) };
}

/// Looks up (or decodes and caches) a packed RGBA8 `[u32; 16]` 4x4 ETC2 block (`fmt` in `147..=152`).
/// Returned pointer remains valid until the next call to `get_etc2_8bit_block` on this thread.
///
/// # Safety
/// `block_ptr` must point to at least `etc2_eac_block_bytes(fmt)` readable bytes.
#[inline(always)]
pub unsafe fn get_etc2_8bit_block(fmt: u32, block_ptr: *const u8) -> *const u32 {
    let is_16b = matches!(
        fmt,
        VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK | VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK
    );
    let lo = read_be_u64(block_ptr);
    let hi = if is_16b {
        read_be_u64(block_ptr.add(8))
    } else {
        0
    };
    // Normalize cache key fmt between UNORM/SRGB pairs because decoded 8-bit values are identical.
    let key_fmt = match fmt {
        VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK => VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK => VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK => VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
        other => other,
    };
    let set = hash_etc2_key(lo, hi, key_fmt) & (ETC2_8BIT_SETS - 1);
    ETC2_8BIT_CACHE.with(|cell| {
        let opt = &mut *cell.get();
        let cache = opt.get_or_insert_with(Etc2Block8Cache::new_boxed);
        let base = set << 1;
        let e0 = &cache.entries[base];
        if e0.lo == lo && e0.hi == hi && e0.fmt == key_fmt {
            cache.victim[set] = 1;
            return e0.px.as_ptr();
        }
        let e1 = &cache.entries[base + 1];
        if e1.lo == lo && e1.hi == hi && e1.fmt == key_fmt {
            cache.victim[set] = 0;
            return e1.px.as_ptr();
        }
        let way = cache.victim[set] as usize;
        cache.victim[set] = (way ^ 1) as u8;
        let dst = &mut cache.entries[base + way];
        dst.lo = lo;
        dst.hi = hi;
        dst.fmt = key_fmt;
        if is_16b {
            decode_etc2_rgb_block_u32(hi, false, &mut dst.px);
            apply_eac_alpha_block_u32(lo, &mut dst.px);
        } else {
            let punchthrough = key_fmt == VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK;
            decode_etc2_rgb_block_u32(lo, punchthrough, &mut dst.px);
        }
        dst.px.as_ptr()
    })
}

/// Decodes a single texel `(lx, ly)` in `0..4 x 0..4` from an ETC2/EAC block using the
/// thread-local content-tagged decoded block cache.
///
/// # Safety
/// `block_ptr` must point to at least `etc2_eac_block_bytes(fmt)` readable bytes.
#[inline]
pub unsafe fn decode_etc2_eac_texel(fmt: u32, block_ptr: *const u8, lx: u32, ly: u32) -> [f32; 4] {
    let idx = ((ly & 3) * 4 + (lx & 3)) as usize;
    if is_etc2_8bit_format(fmt) {
        let p = *get_etc2_8bit_block(fmt, block_ptr).add(idx);
        const INV255: f32 = 1.0 / 255.0;
        let r = (p & 0xFF) as u8;
        let g = ((p >> 8) & 0xFF) as u8;
        let b = ((p >> 16) & 0xFF) as u8;
        let a = (p >> 24) as f32 * INV255;
        return if is_etc2_srgb_format(fmt) {
            [
                srgb_u8_to_linear(r),
                srgb_u8_to_linear(g),
                srgb_u8_to_linear(b),
                a,
            ]
        } else {
            [r as f32 * INV255, g as f32 * INV255, b as f32 * INV255, a]
        };
    }

    let is_rg = matches!(
        fmt,
        VK_FORMAT_EAC_R11G11_UNORM_BLOCK | VK_FORMAT_EAC_R11G11_SNORM_BLOCK
    );
    let is_signed = matches!(
        fmt,
        VK_FORMAT_EAC_R11_SNORM_BLOCK | VK_FORMAT_EAC_R11G11_SNORM_BLOCK
    );
    if !matches!(
        fmt,
        VK_FORMAT_EAC_R11_UNORM_BLOCK
            | VK_FORMAT_EAC_R11_SNORM_BLOCK
            | VK_FORMAT_EAC_R11G11_UNORM_BLOCK
            | VK_FORMAT_EAC_R11G11_SNORM_BLOCK
    ) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let lo = read_be_u64(block_ptr);
    let hi = if is_rg {
        read_be_u64(block_ptr.add(8))
    } else {
        0
    };
    let set = hash_etc2_key(lo, hi, fmt) & (EAC_11_SETS - 1);
    EAC_11_CACHE.with(|cell| {
        let opt = &mut *cell.get();
        let cache = opt.get_or_insert_with(Eac11Cache::new_boxed);
        let base = set << 1;
        let e0 = &cache.entries[base];
        if e0.lo == lo && e0.hi == hi && e0.fmt == fmt {
            cache.victim[set] = 1;
            return [e0.r[idx], e0.g[idx], 0.0, 1.0];
        }
        let e1 = &cache.entries[base + 1];
        if e1.lo == lo && e1.hi == hi && e1.fmt == fmt {
            cache.victim[set] = 0;
            return [e1.r[idx], e1.g[idx], 0.0, 1.0];
        }
        let way = cache.victim[set] as usize;
        cache.victim[set] = (way ^ 1) as u8;
        let dst = &mut cache.entries[base + way];
        dst.lo = lo;
        dst.hi = hi;
        dst.fmt = fmt;
        decode_eac_11_channel_block(lo, is_signed, &mut dst.r);
        if is_rg {
            decode_eac_11_channel_block(hi, is_signed, &mut dst.g);
        } else {
            dst.g = [0.0; 16];
        }
        [dst.r[idx], dst.g[idx], 0.0, 1.0]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn etc2_individual_and_punchthrough_basics() {
        // Individual mode (diff=0, flip=0): subblock 0 RGB=(15,0,0)->(255,0,0), table 0 (+2), p_code=0.
        let blk = (0xFu64 << 60).to_be_bytes();
        let px =
            unsafe { decode_etc2_eac_texel(VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, blk.as_ptr(), 0, 0) };
        assert!((px[0] - 1.0).abs() < 1e-6);
        assert!((px[1] - 2.0 / 255.0).abs() < 1e-6);
        assert!((px[2] - 2.0 / 255.0).abs() < 1e-6);
        assert!((px[3] - 1.0).abs() < 1e-6);

        // Punchthrough RGBA1 with opaque=0 and msb=1, lsb=0 on pixel (0,0) -> transparent [0,0,0,0].
        let pt_blk = (1u64 << 16).to_be_bytes();
        let pt = unsafe {
            decode_etc2_eac_texel(VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK, pt_blk.as_ptr(), 0, 0)
        };
        assert_eq!(pt, [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn eac_r11_unorm_and_snorm() {
        // mult=0, base=255, tbl=13 (mod[3]=-10, mod[7]=9), all pixel indices=7 -> clamp(255*8+4+9,0,2047)=2047 -> 1.0
        let w = (255u64 << 56) | (0u64 << 52) | (13u64 << 48) | ((1u64 << 48) - 1);
        let blk = w.to_be_bytes();
        let u = decode_eac_r11_unorm(u64::from_be_bytes(blk), 2, 3);
        assert!((u - 1.0).abs() < 1e-6);

        // SNORM base=-128 clamped to -127, mult=1, tbl=0, idx=3 (mod=-15) -> -127*8 - 15*8 = -1136 -> -1023 -> -1.0
        let ws = (0x80u64 << 56) | (1u64 << 52) | (0u64 << 48) | (3u64 << 45);
        let s = decode_eac_r11_snorm(ws, 0, 0);
        assert!((s + 1.0).abs() < 1e-6);
    }

    #[test]
    fn etc2_full_block_cache_matches_scalar_reference() {
        let blocks: [u64; 5] = [
            0xF000_0000_0000_1234, // Individual
            0xF800_0002_0000_5678, // T-mode
            0x00F8_0002_0000_9ABC, // H-mode
            0x0000_F802_1234_5678, // Planar
            0x8080_8002_3456_789A, // Differential
        ];
        for &w in &blocks {
            let mut blk = [0u8; 16];
            let wa = 0x8032_1234_5678_9ABCu64;
            blk[0..8].copy_from_slice(&wa.to_be_bytes());
            blk[8..16].copy_from_slice(&w.to_be_bytes());
            for ly in 0..4u32 {
                for lx in 0..4u32 {
                    let ref_rgb = decode_etc2_rgb_u8(w, lx, ly, false);
                    let ref_a = decode_eac_alpha_u8(wa, lx, ly);
                    let got = unsafe {
                        decode_etc2_eac_texel(
                            VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
                            blk.as_ptr(),
                            lx,
                            ly,
                        )
                    };
                    assert!((got[0] - ref_rgb[0] as f32 / 255.0).abs() < 1e-6);
                    assert!((got[1] - ref_rgb[1] as f32 / 255.0).abs() < 1e-6);
                    assert!((got[2] - ref_rgb[2] as f32 / 255.0).abs() < 1e-6);
                    assert!((got[3] - ref_a as f32 / 255.0).abs() < 1e-6);
                }
            }
        }
    }
}
