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

//! Software ASTC LDR 2D block texture decoder (Khronos Data Format Specification §23).
//!
//! Supports all 28 Vulkan ASTC LDR formats (`4x4` through `12x12`, UNORM and SRGB).

use std::cell::UnsafeCell;

use crate::texture::srgb_u8_to_linear;

pub const VK_FORMAT_ASTC_4X4_UNORM_BLOCK: u32 = 157;
pub const VK_FORMAT_ASTC_12X12_SRGB_BLOCK: u32 = 184;

#[inline]
pub const fn is_astc_ldr_format(fmt: u32) -> bool {
    fmt >= VK_FORMAT_ASTC_4X4_UNORM_BLOCK && fmt <= VK_FORMAT_ASTC_12X12_SRGB_BLOCK
}

/// Returns `(block_w, block_h, is_srgb)` for any Vulkan ASTC LDR format (157..=184).
#[inline]
pub const fn astc_ldr_info(fmt: u32) -> Option<(u32, u32, bool)> {
    if fmt < VK_FORMAT_ASTC_4X4_UNORM_BLOCK || fmt > VK_FORMAT_ASTC_12X12_SRGB_BLOCK {
        return None;
    }
    const DIMS: [(u32, u32); 14] = [
        (4, 4),
        (5, 4),
        (5, 5),
        (6, 5),
        (6, 6),
        (8, 5),
        (8, 6),
        (8, 8),
        (10, 5),
        (10, 6),
        (10, 8),
        (10, 10),
        (12, 10),
        (12, 12),
    ];
    let idx = (fmt - VK_FORMAT_ASTC_4X4_UNORM_BLOCK) as usize;
    let (bw, bh) = DIMS[idx >> 1];
    Some((bw, bh, (idx & 1) != 0))
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum IseMode {
    Trit,
    Quint,
    PlainBit,
}

#[derive(Copy, Clone)]
struct IseParams {
    mode: IseMode,
    num_bits: u32,
}

#[derive(Copy, Clone, Default)]
struct IseVal {
    m: u32,
    tq: u32,
    v: u32,
}

#[inline]
fn ise_num_bits(params: IseParams, count: u32) -> u32 {
    match params.mode {
        IseMode::Trit => (count * 8).div_ceil(5) + count * params.num_bits,
        IseMode::Quint => (count * 7).div_ceil(3) + count * params.num_bits,
        IseMode::PlainBit => count * params.num_bits,
    }
}

#[inline]
fn max_range_ise_params(avail_bits: u32, num_values: u32) -> IseParams {
    // All valid ASTC color endpoint BISE encodings ordered from highest range (255) down to lowest (5).
    const RANGES: [(IseMode, u32); 19] = [
        (IseMode::PlainBit, 8), // 255
        (IseMode::Trit, 6),     // 191
        (IseMode::Quint, 5),    // 159
        (IseMode::PlainBit, 7), // 127
        (IseMode::Trit, 5),     // 95
        (IseMode::Quint, 4),    // 79
        (IseMode::PlainBit, 6), // 63
        (IseMode::Trit, 4),     // 47
        (IseMode::Quint, 3),    // 39
        (IseMode::PlainBit, 5), // 31
        (IseMode::Trit, 3),     // 23
        (IseMode::Quint, 2),    // 19
        (IseMode::PlainBit, 4), // 15
        (IseMode::Trit, 2),     // 11
        (IseMode::Quint, 1),    // 9
        (IseMode::PlainBit, 3), // 7
        (IseMode::Trit, 1),     // 5
        (IseMode::Quint, 0),    // 4 (unused for endpoints, safe fallback)
        (IseMode::PlainBit, 2), // 3
    ];
    for &(mode, num_bits) in &RANGES {
        let p = IseParams { mode, num_bits };
        if ise_num_bits(p, num_values) <= avail_bits {
            return p;
        }
    }
    IseParams {
        mode: IseMode::PlainBit,
        num_bits: 1,
    }
}

#[inline]
fn get_bits_u128(w: u128, lo: u32, hi: u32) -> u32 {
    let n = hi - lo + 1;
    ((w >> lo) & ((1u128 << n) - 1)) as u32
}

struct BitReader {
    bits: u128,
    pos: u32,
    limit: u32,
}

impl BitReader {
    #[inline]
    fn new_forward(block: u128, start: u32, len: u32) -> Self {
        Self {
            bits: block >> start,
            pos: 0,
            limit: len,
        }
    }

    #[inline]
    fn new_reverse_from_top(block: u128, len: u32) -> Self {
        Self {
            bits: block.reverse_bits(),
            pos: 0,
            limit: len,
        }
    }

    #[inline]
    fn get_next(&mut self, n: u32) -> u32 {
        if n == 0 || self.pos >= self.limit {
            self.pos += n;
            return 0;
        }
        let avail = (self.limit - self.pos).min(n);
        let val = ((self.bits >> self.pos) & ((1u128 << avail) - 1)) as u32;
        self.pos += n;
        val
    }
}

/// Exact Khronos ASTC §23.12 trit decoding table (256 entries, verified 1:1 with spec).
#[rustfmt::skip]
const ASTC_TRITS: [[u8; 5]; 256] = [
    [0,0,0,0,0],[1,0,0,0,0],[2,0,0,0,0],[0,0,2,0,0],[0,1,0,0,0],[1,1,0,0,0],[2,1,0,0,0],[1,0,2,0,0],
    [0,2,0,0,0],[1,2,0,0,0],[2,2,0,0,0],[2,0,2,0,0],[0,2,2,0,0],[1,2,2,0,0],[2,2,2,0,0],[2,0,2,0,0],
    [0,0,1,0,0],[1,0,1,0,0],[2,0,1,0,0],[0,1,2,0,0],[0,1,1,0,0],[1,1,1,0,0],[2,1,1,0,0],[1,1,2,0,0],
    [0,2,1,0,0],[1,2,1,0,0],[2,2,1,0,0],[2,1,2,0,0],[0,0,0,2,2],[1,0,0,2,2],[2,0,0,2,2],[0,0,2,2,2],
    [0,0,0,1,0],[1,0,0,1,0],[2,0,0,1,0],[0,0,2,1,0],[0,1,0,1,0],[1,1,0,1,0],[2,1,0,1,0],[1,0,2,1,0],
    [0,2,0,1,0],[1,2,0,1,0],[2,2,0,1,0],[2,0,2,1,0],[0,2,2,1,0],[1,2,2,1,0],[2,2,2,1,0],[2,0,2,1,0],
    [0,0,1,1,0],[1,0,1,1,0],[2,0,1,1,0],[0,1,2,1,0],[0,1,1,1,0],[1,1,1,1,0],[2,1,1,1,0],[1,1,2,1,0],
    [0,2,1,1,0],[1,2,1,1,0],[2,2,1,1,0],[2,1,2,1,0],[0,1,0,2,2],[1,1,0,2,2],[2,1,0,2,2],[1,0,2,2,2],
    [0,0,0,2,0],[1,0,0,2,0],[2,0,0,2,0],[0,0,2,2,0],[0,1,0,2,0],[1,1,0,2,0],[2,1,0,2,0],[1,0,2,2,0],
    [0,2,0,2,0],[1,2,0,2,0],[2,2,0,2,0],[2,0,2,2,0],[0,2,2,2,0],[1,2,2,2,0],[2,2,2,2,0],[2,0,2,2,0],
    [0,0,1,2,0],[1,0,1,2,0],[2,0,1,2,0],[0,1,2,2,0],[0,1,1,2,0],[1,1,1,2,0],[2,1,1,2,0],[1,1,2,2,0],
    [0,2,1,2,0],[1,2,1,2,0],[2,2,1,2,0],[2,1,2,2,0],[0,2,0,2,2],[1,2,0,2,2],[2,2,0,2,2],[2,0,2,2,2],
    [0,0,0,0,2],[1,0,0,0,2],[2,0,0,0,2],[0,0,2,0,2],[0,1,0,0,2],[1,1,0,0,2],[2,1,0,0,2],[1,0,2,0,2],
    [0,2,0,0,2],[1,2,0,0,2],[2,2,0,0,2],[2,0,2,0,2],[0,2,2,0,2],[1,2,2,0,2],[2,2,2,0,2],[2,0,2,0,2],
    [0,0,1,0,2],[1,0,1,0,2],[2,0,1,0,2],[0,1,2,0,2],[0,1,1,0,2],[1,1,1,0,2],[2,1,1,0,2],[1,1,2,0,2],
    [0,2,1,0,2],[1,2,1,0,2],[2,2,1,0,2],[2,1,2,0,2],[0,2,2,2,2],[1,2,2,2,2],[2,2,2,2,2],[2,0,2,2,2],
    [0,0,0,0,1],[1,0,0,0,1],[2,0,0,0,1],[0,0,2,0,1],[0,1,0,0,1],[1,1,0,0,1],[2,1,0,0,1],[1,0,2,0,1],
    [0,2,0,0,1],[1,2,0,0,1],[2,2,0,0,1],[2,0,2,0,1],[0,2,2,0,1],[1,2,2,0,1],[2,2,2,0,1],[2,0,2,0,1],
    [0,0,1,0,1],[1,0,1,0,1],[2,0,1,0,1],[0,1,2,0,1],[0,1,1,0,1],[1,1,1,0,1],[2,1,1,0,1],[1,1,2,0,1],
    [0,2,1,0,1],[1,2,1,0,1],[2,2,1,0,1],[2,1,2,0,1],[0,0,1,2,2],[1,0,1,2,2],[2,0,1,2,2],[0,1,2,2,2],
    [0,0,0,1,1],[1,0,0,1,1],[2,0,0,1,1],[0,0,2,1,1],[0,1,0,1,1],[1,1,0,1,1],[2,1,0,1,1],[1,0,2,1,1],
    [0,2,0,1,1],[1,2,0,1,1],[2,2,0,1,1],[2,0,2,1,1],[0,2,2,1,1],[1,2,2,1,1],[2,2,2,1,1],[2,0,2,1,1],
    [0,0,1,1,1],[1,0,1,1,1],[2,0,1,1,1],[0,1,2,1,1],[0,1,1,1,1],[1,1,1,1,1],[2,1,1,1,1],[1,1,2,1,1],
    [0,2,1,1,1],[1,2,1,1,1],[2,2,1,1,1],[2,1,2,1,1],[0,1,1,2,2],[1,1,1,2,2],[2,1,1,2,2],[1,1,2,2,2],
    [0,0,0,2,1],[1,0,0,2,1],[2,0,0,2,1],[0,0,2,2,1],[0,1,0,2,1],[1,1,0,2,1],[2,1,0,2,1],[1,0,2,2,1],
    [0,2,0,2,1],[1,2,0,2,1],[2,2,0,2,1],[2,0,2,2,1],[0,2,2,2,1],[1,2,2,2,1],[2,2,2,2,1],[2,0,2,2,1],
    [0,0,1,2,1],[1,0,1,2,1],[2,0,1,2,1],[0,1,2,2,1],[0,1,1,2,1],[1,1,1,2,1],[2,1,1,2,1],[1,1,2,2,1],
    [0,2,1,2,1],[1,2,1,2,1],[2,2,1,2,1],[2,1,2,2,1],[0,2,1,2,2],[1,2,1,2,2],[2,2,1,2,2],[2,1,2,2,2],
    [0,0,0,1,2],[1,0,0,1,2],[2,0,0,1,2],[0,0,2,1,2],[0,1,0,1,2],[1,1,0,1,2],[2,1,0,1,2],[1,0,2,1,2],
    [0,2,0,1,2],[1,2,0,1,2],[2,2,0,1,2],[2,0,2,1,2],[0,2,2,1,2],[1,2,2,1,2],[2,2,2,1,2],[2,0,2,1,2],
    [0,0,1,1,2],[1,0,1,1,2],[2,0,1,1,2],[0,1,2,1,2],[0,1,1,1,2],[1,1,1,1,2],[2,1,1,1,2],[1,1,2,1,2],
    [0,2,1,1,2],[1,2,1,1,2],[2,2,1,1,2],[2,1,2,1,2],[0,2,2,2,2],[1,2,2,2,2],[2,2,2,2,2],[2,1,2,2,2],
];

/// Exact Khronos ASTC §23.12 quint decoding table (128 entries, verified 1:1 with spec).
#[rustfmt::skip]
const ASTC_QUINTS: [[u8; 3]; 128] = [
    [0,0,0],[1,0,0],[2,0,0],[3,0,0],[4,0,0],[0,4,0],[4,4,0],[4,4,4],
    [0,1,0],[1,1,0],[2,1,0],[3,1,0],[4,1,0],[1,4,0],[4,4,1],[4,4,4],
    [0,2,0],[1,2,0],[2,2,0],[3,2,0],[4,2,0],[2,4,0],[4,4,2],[4,4,4],
    [0,3,0],[1,3,0],[2,3,0],[3,3,0],[4,3,0],[3,4,0],[4,4,3],[4,4,4],
    [0,0,1],[1,0,1],[2,0,1],[3,0,1],[4,0,1],[0,4,1],[4,0,4],[0,4,4],
    [0,1,1],[1,1,1],[2,1,1],[3,1,1],[4,1,1],[1,4,1],[4,1,4],[1,4,4],
    [0,2,1],[1,2,1],[2,2,1],[3,2,1],[4,2,1],[2,4,1],[4,2,4],[2,4,4],
    [0,3,1],[1,3,1],[2,3,1],[3,3,1],[4,3,1],[3,4,1],[4,3,4],[3,4,4],
    [0,0,2],[1,0,2],[2,0,2],[3,0,2],[4,0,2],[0,4,2],[2,0,4],[3,0,4],
    [0,1,2],[1,1,2],[2,1,2],[3,1,2],[4,1,2],[1,4,2],[2,1,4],[3,1,4],
    [0,2,2],[1,2,2],[2,2,2],[3,2,2],[4,2,2],[2,4,2],[2,2,4],[3,2,4],
    [0,3,2],[1,3,2],[2,3,2],[3,3,2],[4,3,2],[3,4,2],[2,3,4],[3,3,4],
    [0,0,3],[1,0,3],[2,0,3],[3,0,3],[4,0,3],[0,4,3],[0,0,4],[1,0,4],
    [0,1,3],[1,1,3],[2,1,3],[3,1,3],[4,1,3],[1,4,3],[0,1,4],[1,1,4],
    [0,2,3],[1,2,3],[2,2,3],[3,2,3],[4,2,3],[2,4,3],[0,2,4],[1,2,4],
    [0,3,3],[1,3,3],[2,3,3],[3,3,3],[4,3,3],[3,4,3],[0,3,4],[1,3,4],
];

fn decode_ise(dst: &mut [IseVal], count: usize, r: &mut BitReader, params: IseParams) {
    let nb = params.num_bits;
    match params.mode {
        IseMode::Trit => {
            let mut idx = 0;
            while idx < count {
                let n = (count - idx).min(5);
                let mut m = [0u32; 5];
                m[0] = r.get_next(nb);
                let t01 = r.get_next(2);
                m[1] = r.get_next(nb);
                let mut t23 = r.get_next(2);
                m[2] = r.get_next(nb);
                let mut t4 = r.get_next(1);
                m[3] = r.get_next(nb);
                let mut t56 = r.get_next(2);
                m[4] = r.get_next(nb);
                let mut t7 = r.get_next(1);
                if n < 5 {
                    t7 = 0;
                }
                if n < 4 {
                    t56 = 0;
                }
                if n < 3 {
                    t4 = 0;
                }
                if n < 2 {
                    t23 = 0;
                }
                let t = (t7 << 7) | (t56 << 5) | (t4 << 4) | (t23 << 2) | t01;
                let trits = ASTC_TRITS[(t & 0xFF) as usize];
                for i in 0..n {
                    let tq = trits[i] as u32;
                    dst[idx + i] = IseVal {
                        m: m[i],
                        tq,
                        v: (tq << nb) + m[i],
                    };
                }
                idx += n;
            }
        }
        IseMode::Quint => {
            let mut idx = 0;
            while idx < count {
                let n = (count - idx).min(3);
                let mut m = [0u32; 3];
                m[0] = r.get_next(nb);
                let q012 = r.get_next(3);
                m[1] = r.get_next(nb);
                let mut q34 = r.get_next(2);
                m[2] = r.get_next(nb);
                let mut q56 = r.get_next(2);
                if n < 3 {
                    q56 = 0;
                }
                if n < 2 {
                    q34 = 0;
                }
                let q = (q56 << 5) | (q34 << 3) | q012;
                let quints = ASTC_QUINTS[(q & 0x7F) as usize];
                for i in 0..n {
                    let tq = quints[i] as u32;
                    dst[idx + i] = IseVal {
                        m: m[i],
                        tq,
                        v: (tq << nb) + m[i],
                    };
                }
                idx += n;
            }
        }
        IseMode::PlainBit => {
            for item in dst.iter_mut().take(count) {
                let m = r.get_next(nb);
                *item = IseVal { m, tq: 0, v: m };
            }
        }
    }
}

#[inline]
fn bit_replicate(v: u32, src_bits: u32, dst_bits: u32) -> u32 {
    if src_bits == 0 {
        return 0;
    }
    let mut res = 0u32;
    let mut rem = dst_bits;
    while rem > 0 {
        if rem >= src_bits {
            res = (res << src_bits) | v;
            rem -= src_bits;
        } else {
            res = (res << rem) | (v >> (src_bits - rem));
            rem = 0;
        }
    }
    res
}

fn unquantize_color_endpoints(
    dst: &mut [u32; 18],
    src: &[IseVal; 18],
    count: usize,
    params: IseParams,
) {
    match params.mode {
        IseMode::PlainBit => {
            for i in 0..count {
                dst[i] = bit_replicate(src[i].v, params.num_bits, 8);
            }
        }
        IseMode::Trit | IseMode::Quint => {
            let range_case = params.num_bits * 2 - if params.mode == IseMode::Trit { 2 } else { 1 };
            const CA: [u32; 11] = [204, 113, 93, 54, 44, 26, 22, 13, 11, 6, 5];
            let c_mul = CA[(range_case as usize).min(10)];
            for i in 0..count {
                let m = src[i].m;
                let a = m & 1;
                let b = (m >> 1) & 1;
                let c = (m >> 2) & 1;
                let d = (m >> 3) & 1;
                let e = (m >> 4) & 1;
                let f = (m >> 5) & 1;
                let aa = if a == 0 { 0 } else { 0x1FF };
                let bb = match range_case {
                    0 | 1 => 0,
                    2 => (b << 8) | (b << 4) | (b << 2) | (b << 1),
                    3 => (b << 8) | (b << 3) | (b << 2),
                    4 => (c << 8) | (b << 7) | (c << 3) | (b << 2) | (c << 1) | b,
                    5 => (c << 8) | (b << 7) | (c << 2) | (b << 1) | c,
                    6 => (d << 8) | (c << 7) | (b << 6) | (d << 2) | (c << 1) | b,
                    7 => (d << 8) | (c << 7) | (b << 6) | (d << 1) | c,
                    8 => (e << 8) | (d << 7) | (c << 6) | (b << 5) | (e << 1) | d,
                    9 => (e << 8) | (d << 7) | (c << 6) | (b << 5) | e,
                    _ => (f << 8) | (e << 7) | (d << 6) | (c << 5) | (b << 4) | f,
                };
                dst[i] = (((src[i].tq * c_mul + bb) ^ aa) >> 2) | (aa & 0x80);
            }
        }
    }
}

fn unquantize_weights(dst: &mut [u32; 64], src: &[IseVal; 64], count: usize, params: IseParams) {
    match params.mode {
        IseMode::PlainBit => {
            for i in 0..count {
                dst[i] = bit_replicate(src[i].v, params.num_bits, 6);
            }
        }
        IseMode::Trit | IseMode::Quint => {
            let range_case = params.num_bits * 2 + u32::from(params.mode == IseMode::Quint);
            if range_case == 0 {
                const MAP0: [u32; 3] = [0, 32, 63];
                for i in 0..count {
                    dst[i] = MAP0[(src[i].v as usize).min(2)];
                }
            } else if range_case == 1 {
                const MAP1: [u32; 5] = [0, 16, 32, 47, 63];
                for i in 0..count {
                    dst[i] = MAP1[(src[i].v as usize).min(4)];
                }
            } else {
                const CA: [u32; 5] = [50, 28, 23, 13, 11];
                let c_mul = CA[((range_case - 2) as usize).min(4)];
                for i in 0..count {
                    let m = src[i].m;
                    let a = m & 1;
                    let b = (m >> 1) & 1;
                    let c = (m >> 2) & 1;
                    let aa = if a == 0 { 0 } else { 0x7F };
                    let bb = match range_case {
                        2 | 3 => 0,
                        4 => (b << 6) | (b << 2) | b,
                        5 => (b << 6) | (b << 1),
                        _ => (c << 6) | (b << 5) | (c << 1) | b,
                    };
                    dst[i] = (((src[i].tq * c_mul + bb) ^ aa) >> 2) | (aa & 0x20);
                }
            }
        }
    }
    for item in dst.iter_mut().take(count) {
        if *item > 32 {
            *item += 1;
        }
    }
}

#[inline]
fn bit_transfer_signed(a: &mut i32, b: &mut i32) {
    *b >>= 1;
    *b |= *a & 0x80;
    *a >>= 1;
    *a &= 0x3F;
    if (*a & 0x20) != 0 {
        *a -= 0x40;
    }
}

#[inline]
fn clamp_rgba_u32(r: i32, g: i32, b: i32, a: i32) -> [u32; 4] {
    [
        r.clamp(0, 255) as u32,
        g.clamp(0, 255) as u32,
        b.clamp(0, 255) as u32,
        a.clamp(0, 255) as u32,
    ]
}

#[inline]
fn blue_contract(r: i32, g: i32, b: i32, a: i32) -> [u32; 4] {
    clamp_rgba_u32((r + b) >> 1, (g + b) >> 1, b, a)
}

#[inline]
fn is_hdr_cem(mode: u32) -> bool {
    matches!(mode, 2 | 3 | 7 | 11 | 14 | 15)
}

#[inline]
fn cem_value_count(mode: u32) -> usize {
    (((mode >> 2) + 1) * 2) as usize
}

/// Decodes a single LDR color endpoint pair `(e0, e1)` for `mode`.
/// Returns `None` if `mode` is an HDR CEM (which produces the error color in LDR profile).
fn decode_ldr_endpoint_pair(mode: u32, v: &[u32]) -> Option<([u32; 4], [u32; 4])> {
    if is_hdr_cem(mode) {
        return None;
    }
    let pair = match mode {
        0 => ([v[0], v[0], v[0], 0xFF], [v[1], v[1], v[1], 0xFF]),
        1 => {
            let l0 = (v[0] >> 2) | ((v[1] & 0xC0) << 0);
            let l1 = (l0 + (v[1] & 0x3F)).min(0xFF);
            ([l0, l0, l0, 0xFF], [l1, l1, l1, 0xFF])
        }
        4 => ([v[0], v[0], v[0], v[2]], [v[1], v[1], v[1], v[3]]),
        5 => {
            let (mut v0, mut v1, mut v2, mut v3) =
                (v[0] as i32, v[1] as i32, v[2] as i32, v[3] as i32);
            bit_transfer_signed(&mut v1, &mut v0);
            bit_transfer_signed(&mut v3, &mut v2);
            (
                clamp_rgba_u32(v0, v0, v0, v2),
                clamp_rgba_u32(v0 + v1, v0 + v1, v0 + v1, v2 + v3),
            )
        }
        6 => (
            [
                (v[0] * v[3]) >> 8,
                (v[1] * v[3]) >> 8,
                (v[2] * v[3]) >> 8,
                0xFF,
            ],
            [v[0], v[1], v[2], 0xFF],
        ),
        8 => {
            if v[1] + v[3] + v[5] >= v[0] + v[2] + v[4] {
                ([v[0], v[2], v[4], 0xFF], [v[1], v[3], v[5], 0xFF])
            } else {
                (
                    blue_contract(v[1] as i32, v[3] as i32, v[5] as i32, 0xFF),
                    blue_contract(v[0] as i32, v[2] as i32, v[4] as i32, 0xFF),
                )
            }
        }
        9 => {
            let mut vv = [
                v[0] as i32,
                v[1] as i32,
                v[2] as i32,
                v[3] as i32,
                v[4] as i32,
                v[5] as i32,
            ];
            let (mut a0, mut b0) = (vv[1], vv[0]);
            bit_transfer_signed(&mut a0, &mut b0);
            vv[1] = a0;
            vv[0] = b0;
            let (mut a1, mut b1) = (vv[3], vv[2]);
            bit_transfer_signed(&mut a1, &mut b1);
            vv[3] = a1;
            vv[2] = b1;
            let (mut a2, mut b2) = (vv[5], vv[4]);
            bit_transfer_signed(&mut a2, &mut b2);
            vv[5] = a2;
            vv[4] = b2;
            if vv[1] + vv[3] + vv[5] >= 0 {
                (
                    clamp_rgba_u32(vv[0], vv[2], vv[4], 0xFF),
                    clamp_rgba_u32(vv[0] + vv[1], vv[2] + vv[3], vv[4] + vv[5], 0xFF),
                )
            } else {
                (
                    blue_contract(vv[0] + vv[1], vv[2] + vv[3], vv[4] + vv[5], 0xFF),
                    blue_contract(vv[0], vv[2], vv[4], 0xFF),
                )
            }
        }
        10 => (
            [
                (v[0] * v[3]) >> 8,
                (v[1] * v[3]) >> 8,
                (v[2] * v[3]) >> 8,
                v[4],
            ],
            [v[0], v[1], v[2], v[5]],
        ),
        12 => {
            if v[1] + v[3] + v[5] >= v[0] + v[2] + v[4] {
                ([v[0], v[2], v[4], v[6]], [v[1], v[3], v[5], v[7]])
            } else {
                (
                    blue_contract(v[1] as i32, v[3] as i32, v[5] as i32, v[7] as i32),
                    blue_contract(v[0] as i32, v[2] as i32, v[4] as i32, v[6] as i32),
                )
            }
        }
        13 => {
            let mut vv = [
                v[0] as i32,
                v[1] as i32,
                v[2] as i32,
                v[3] as i32,
                v[4] as i32,
                v[5] as i32,
                v[6] as i32,
                v[7] as i32,
            ];
            for k in 0..4 {
                let (mut a, mut b) = (vv[2 * k + 1], vv[2 * k]);
                bit_transfer_signed(&mut a, &mut b);
                vv[2 * k + 1] = a;
                vv[2 * k] = b;
            }
            if vv[1] + vv[3] + vv[5] >= 0 {
                (
                    clamp_rgba_u32(vv[0], vv[2], vv[4], vv[6]),
                    clamp_rgba_u32(vv[0] + vv[1], vv[2] + vv[3], vv[4] + vv[5], vv[6] + vv[7]),
                )
            } else {
                (
                    blue_contract(vv[0] + vv[1], vv[2] + vv[3], vv[4] + vv[5], vv[6] + vv[7]),
                    blue_contract(vv[0], vv[2], vv[4], vv[6]),
                )
            }
        }
        _ => return None,
    };
    Some(pair)
}

#[inline]
fn hash52(mut p: u32) -> u32 {
    p ^= p >> 15;
    p = p.wrapping_sub(p << 17);
    p = p.wrapping_add(p << 7);
    p = p.wrapping_add(p << 4);
    p ^= p >> 5;
    p = p.wrapping_add(p << 16);
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    p
}

#[inline]
fn select_partition_2d(
    seed_in: u32,
    x_in: u32,
    y_in: u32,
    num_parts: u32,
    small_block: bool,
) -> usize {
    let x = if small_block { x_in << 1 } else { x_in };
    let y = if small_block { y_in << 1 } else { y_in };
    let seed = seed_in + 1024 * (num_parts - 1);
    let rnum = hash52(seed);
    let mut s = [0u32; 8];
    for i in 0..8 {
        let v = (rnum >> (i * 4)) & 0xF;
        s[i] = (v * v) & 0xFF;
    }
    let sh_a = if (seed & 2) != 0 { 4 } else { 5 };
    let sh_b = if num_parts == 3 { 6 } else { 5 };
    let sh1 = if (seed & 1) != 0 { sh_a } else { sh_b };
    let sh2 = if (seed & 1) != 0 { sh_b } else { sh_a };
    for i in 0..4 {
        s[2 * i] >>= sh1;
        s[2 * i + 1] >>= sh2;
    }
    let a = (s[0] * x + s[1] * y + (rnum >> 14)) & 0x3F;
    let b = (s[2] * x + s[3] * y + (rnum >> 10)) & 0x3F;
    let c = if num_parts >= 3 {
        (s[4] * x + s[5] * y + (rnum >> 6)) & 0x3F
    } else {
        0
    };
    let d = if num_parts >= 4 {
        (s[6] * x + s[7] * y + (rnum >> 2)) & 0x3F
    } else {
        0
    };
    if a >= b && a >= c && a >= d {
        0
    } else if b >= c && b >= d {
        1
    } else if c >= d {
        2
    } else {
        3
    }
}

struct BlockMode2D {
    is_void_extent: bool,
    is_dual_plane: bool,
    grid_w: u32,
    grid_h: u32,
    weight_ise: IseParams,
}

#[inline]
fn decode_block_mode_2d(bm: u32) -> Option<BlockMode2D> {
    if (bm & 0x1FF) == 0x1FC {
        return Some(BlockMode2D {
            is_void_extent: true,
            is_dual_plane: false,
            grid_w: 0,
            grid_h: 0,
            weight_ise: IseParams {
                mode: IseMode::PlainBit,
                num_bits: 0,
            },
        });
    }
    if ((bm & 3) == 0 && ((bm >> 6) & 7) == 7) || (bm & 0xF) == 0 {
        return None;
    }
    let (r, grid_w, grid_h) = if (bm & 3) == 0 {
        let r0 = (bm >> 4) & 1;
        let r1 = (bm >> 2) & 1;
        let r2 = (bm >> 3) & 1;
        let r = (r2 << 2) | (r1 << 1) | r0;
        let i78 = (bm >> 7) & 3;
        let (gw, gh) = if i78 == 3 {
            if ((bm >> 5) & 1) != 0 {
                (10, 6)
            } else {
                (6, 10)
            }
        } else {
            let a = (bm >> 5) & 3;
            match i78 {
                0 => (12, a + 2),
                1 => (a + 2, 12),
                _ => (a + 6, ((bm >> 9) & 3) + 6),
            }
        };
        (r, gw, gh)
    } else {
        let r0 = (bm >> 4) & 1;
        let r1 = bm & 1;
        let r2 = (bm >> 1) & 1;
        let r = (r2 << 2) | (r1 << 1) | r0;
        let i23 = (bm >> 2) & 3;
        let a = (bm >> 5) & 3;
        let (gw, gh) = if i23 == 3 {
            let b = (bm >> 7) & 1;
            if ((bm >> 8) & 1) != 0 {
                (b + 2, a + 2)
            } else {
                (a + 2, b + 6)
            }
        } else {
            let b = (bm >> 7) & 3;
            match i23 {
                0 => (b + 4, a + 2),
                1 => (b + 8, a + 2),
                _ => (a + 2, b + 8),
            }
        };
        (r, gw, gh)
    };
    let zero_dh = (bm & 3) == 0 && ((bm >> 7) & 3) == 2;
    let h = !zero_dh && ((bm >> 9) & 1) != 0;
    let is_dual_plane = !zero_dh && ((bm >> 10) & 1) != 0;
    let weight_ise = if h {
        match r {
            2 => IseParams {
                mode: IseMode::Quint,
                num_bits: 1,
            },
            3 => IseParams {
                mode: IseMode::Trit,
                num_bits: 2,
            },
            4 => IseParams {
                mode: IseMode::PlainBit,
                num_bits: 4,
            },
            5 => IseParams {
                mode: IseMode::Quint,
                num_bits: 2,
            },
            6 => IseParams {
                mode: IseMode::Trit,
                num_bits: 3,
            },
            7 => IseParams {
                mode: IseMode::PlainBit,
                num_bits: 5,
            },
            _ => return None,
        }
    } else {
        match r {
            2 => IseParams {
                mode: IseMode::PlainBit,
                num_bits: 1,
            },
            3 => IseParams {
                mode: IseMode::Trit,
                num_bits: 0,
            },
            4 => IseParams {
                mode: IseMode::PlainBit,
                num_bits: 2,
            },
            5 => IseParams {
                mode: IseMode::Quint,
                num_bits: 0,
            },
            6 => IseParams {
                mode: IseMode::Trit,
                num_bits: 1,
            },
            7 => IseParams {
                mode: IseMode::PlainBit,
                num_bits: 3,
            },
            _ => return None,
        }
    };
    Some(BlockMode2D {
        is_void_extent: false,
        is_dual_plane,
        grid_w,
        grid_h,
        weight_ise,
    })
}

#[inline]
fn error_color() -> [f32; 4] {
    [1.0, 0.0, 1.0, 1.0]
}

const ERR_RGBA8: u32 = 0xFF_FF_00_FF; // R=255, G=0, B=255, A=255
const ERR_RGBA16: [u16; 4] = [65535, 0, 65535, 65535];
const ERR_SRGB16: [u16; 4] = [255, 0, 255, 255];

#[inline(always)]
fn pack_rgba8(r: u8, g: u8, b: u8, a: u8) -> u32 {
    (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
}

#[inline(always)]
fn hash_astc_key(lo: u64, hi: u64, fmt: u32) -> usize {
    let h = (lo ^ hi.rotate_left(23)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (fmt as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h ^ (h >> 32)) as usize
}

/// Decodes an entire ASTC LDR 2D block into either packed RGBA8 `u32` (when `OUT_U32 == true`,
/// valid for `is_srgb && bw * bh <= 64`) or `[u16; 4]` (storing exact 16-bit UNORM values or
/// 8-bit sRGB bytes in `0..=255` for `is_srgb`).
#[inline(never)]
unsafe fn decode_astc_ldr_block_core<const OUT_U32: bool>(
    fmt: u32,
    block: u128,
    out_u32: *mut u32,
    out_u16: *mut [u16; 4],
) {
    let Some((bw, bh, is_srgb)) = astc_ldr_info(fmt) else {
        if OUT_U32 {
            for i in 0..64 {
                *out_u32.add(i) = ERR_RGBA8;
            }
        } else {
            for i in 0..144 {
                *out_u16.add(i) = ERR_RGBA16;
            }
        }
        return;
    };
    let n_texels = (bw * bh) as usize;
    let fill_err = |out_u32: *mut u32, out_u16: *mut [u16; 4]| {
        if OUT_U32 {
            for i in 0..n_texels {
                *out_u32.add(i) = ERR_RGBA8;
            }
        } else {
            let e = if is_srgb { ERR_SRGB16 } else { ERR_RGBA16 };
            for i in 0..n_texels {
                *out_u16.add(i) = e;
            }
        }
    };

    let Some(bm) = decode_block_mode_2d((block & 0x7FF) as u32) else {
        fill_err(out_u32, out_u16);
        return;
    };

    // Void-extent block: constant color across the entire block.
    if bm.is_void_extent {
        let is_hdr = ((block >> 9) & 1) != 0;
        let reserved = get_bits_u128(block, 10, 11);
        let min_s = get_bits_u128(block, 12, 24);
        let max_s = get_bits_u128(block, 25, 37);
        let min_t = get_bits_u128(block, 38, 50);
        let max_t = get_bits_u128(block, 51, 63);
        let all_ones = min_s == 0x1FFF && max_s == 0x1FFF && min_t == 0x1FFF && max_t == 0x1FFF;
        if is_hdr || reserved != 3 || (!all_ones && (min_s >= max_s || min_t >= max_t)) {
            fill_err(out_u32, out_u16);
            return;
        }
        let r = get_bits_u128(block, 64, 79);
        let g = get_bits_u128(block, 80, 95);
        let b = get_bits_u128(block, 96, 111);
        let a = get_bits_u128(block, 112, 127);
        if OUT_U32 {
            let p = pack_rgba8(
                (r >> 8) as u8,
                (g >> 8) as u8,
                (b >> 8) as u8,
                (a >> 8) as u8,
            );
            for i in 0..n_texels {
                *out_u32.add(i) = p;
            }
        } else {
            let px = if is_srgb {
                [
                    (r >> 8) as u16,
                    (g >> 8) as u16,
                    (b >> 8) as u16,
                    (a >> 8) as u16,
                ]
            } else {
                [r as u16, g as u16, b as u16, a as u16]
            };
            for i in 0..n_texels {
                *out_u16.add(i) = px;
            }
        }
        return;
    }

    let planes = if bm.is_dual_plane { 2u32 } else { 1u32 };
    let num_weights = bm.grid_w * bm.grid_h * planes;
    let weight_bits = ise_num_bits(bm.weight_ise, num_weights);
    let num_parts = get_bits_u128(block, 11, 12) + 1;

    if num_weights > 64
        || !(24..=96).contains(&weight_bits)
        || bm.grid_w > bw
        || bm.grid_h > bh
        || (num_parts == 4 && bm.is_dual_plane)
    {
        fill_err(out_u32, out_u16);
        return;
    }

    let is_single_cem = num_parts == 1 || get_bits_u128(block, 23, 24) == 0;
    let config_bits = (if num_parts == 1 {
        17
    } else if is_single_cem {
        29
    } else {
        25 + 3 * num_parts
    }) + if bm.is_dual_plane { 2 } else { 0 };
    let avail_ce_bits = 128i32 - (weight_bits as i32) - (config_bits as i32);
    if avail_ce_bits < 0 {
        fill_err(out_u32, out_u16);
        return;
    }
    let avail_ce_bits = avail_ce_bits as u32;

    let extra_cem_start: i32 = 127
        - (weight_bits as i32)
        - if is_single_cem {
            -1
        } else if num_parts == 4 {
            7
        } else if num_parts == 3 {
            4
        } else {
            1
        };

    let mut cems = [0u32; 4];
    if num_parts == 1 {
        cems[0] = get_bits_u128(block, 13, 16);
    } else {
        let hi_sel = get_bits_u128(block, 23, 24);
        if hi_sel == 0 {
            let m = get_bits_u128(block, 25, 28);
            for c in cems.iter_mut().take(num_parts as usize) {
                *c = m;
            }
        } else {
            for p in 0..num_parts {
                let cls = hi_sel - u32::from(((block >> (25 + p)) & 1) == 0);
                let lb0_idx = num_parts + 2 * p;
                let lb1_idx = lb0_idx + 1;
                let b0_pos = if lb0_idx < 4 {
                    25 + lb0_idx
                } else {
                    (extra_cem_start + (lb0_idx as i32) - 4) as u32
                };
                let b1_pos = if lb1_idx < 4 {
                    25 + lb1_idx
                } else {
                    (extra_cem_start + (lb1_idx as i32) - 4) as u32
                };
                let b0 = ((block >> b0_pos) & 1) as u32;
                let b1 = ((block >> b1_pos) & 1) as u32;
                cems[p as usize] = (cls << 2) | (b1 << 1) | b0;
            }
        }
    }

    let mut num_ce_vals = 0usize;
    for &cem in cems.iter().take(num_parts as usize) {
        num_ce_vals += cem_value_count(cem);
    }
    if num_ce_vals > 18 || avail_ce_bits < ((13 * num_ce_vals as u32).div_ceil(5)) {
        fill_err(out_u32, out_u16);
        return;
    }

    // Decode & unquantize color endpoint values ONCE for the whole block.
    let ce_ise = max_range_ise_params(avail_ce_bits, num_ce_vals as u32);
    let ce_start = if num_parts == 1 { 17 } else { 29 };
    let mut ce_raw = [IseVal::default(); 18];
    let mut ce_reader = BitReader::new_forward(block, ce_start, avail_ce_bits);
    decode_ise(&mut ce_raw, num_ce_vals, &mut ce_reader, ce_ise);
    let mut ce_unq = [0u32; 18];
    unquantize_color_endpoints(&mut ce_unq, &ce_raw, num_ce_vals, ce_ise);

    // Pre-decode all partition endpoint pairs ONCE and expand to 16-bit endpoint form `(e << 8) | low`.
    let mut part_c0 = [[0u32; 4]; 4];
    let mut part_c1 = [[0u32; 4]; 4];
    let mut part_ok = [false; 4];
    let mut ce_off = 0usize;
    for p in 0..(num_parts as usize) {
        let cem = cems[p];
        if !is_hdr_cem(cem) {
            if let Some((e0, e1)) = decode_ldr_endpoint_pair(cem, &ce_unq[ce_off..]) {
                for ch in 0..4 {
                    part_c0[p][ch] = (e0[ch] << 8) | if is_srgb { 0x80 } else { e0[ch] };
                    part_c1[p][ch] = (e1[ch] << 8) | if is_srgb { 0x80 } else { e1[ch] };
                }
                part_ok[p] = true;
            }
        }
        ce_off += cem_value_count(cem);
    }

    // Decode & unquantize weights ONCE for the whole block.
    let mut w_raw = [IseVal::default(); 64];
    let mut w_reader = BitReader::new_reverse_from_top(block, weight_bits);
    decode_ise(
        &mut w_raw,
        num_weights as usize,
        &mut w_reader,
        bm.weight_ise,
    );
    let mut w_unq = [0u32; 64];
    unquantize_weights(&mut w_unq, &w_raw, num_weights as usize, bm.weight_ise);

    let ccs: i32 = if bm.is_dual_plane {
        get_bits_u128(
            block,
            (extra_cem_start - 2) as u32,
            (extra_cem_start - 1) as u32,
        ) as i32
    } else {
        -1
    };

    // Precompute X infill terms (jx, fx) for 0..bw.
    let scale_x = (1024 + bw / 2) / (bw - 1);
    let scale_y = (1024 + bh / 2) / (bh - 1);
    let mut jx_arr = [0u32; 12];
    let mut fx_arr = [0u32; 12];
    let same_grid = bm.grid_w == bw && bm.grid_h == bh;
    if !same_grid {
        for lx in 0..bw {
            let gx = (scale_x * lx * (bm.grid_w - 1) + 32) >> 6;
            jx_arr[lx as usize] = gx >> 4;
            fx_arr[lx as usize] = gx & 0xF;
        }
    }

    // Fast specialization for the dominant case: single partition, single plane, valid endpoints.
    if num_parts == 1 && !bm.is_dual_plane && part_ok[0] {
        let c0 = part_c0[0];
        let c1 = part_c1[0];
        let mut dst_idx = 0usize;
        for ly in 0..bh {
            let (jy, fy) = if same_grid {
                (ly, 0)
            } else {
                let gy = (scale_y * ly * (bm.grid_h - 1) + 32) >> 6;
                (gy >> 4, gy & 0xF)
            };
            let row_base = jy * bm.grid_w;
            for lx in 0..bw {
                let w = if same_grid {
                    w_unq[((row_base + lx) & 0x3F) as usize]
                } else {
                    let jx = jx_arr[lx as usize];
                    let fx = fx_arr[lx as usize];
                    let w11 = (fx * fy + 8) >> 4;
                    let w10 = fy - w11;
                    let w01 = fx - w11;
                    let w00 = (16 + w11) - fx - fy;
                    let i00 = row_base + jx;
                    let i01 = i00 + 1;
                    let i10 = i00 + bm.grid_w;
                    let i11 = i10 + 1;
                    let p00 = w_unq[(i00 & 0x3F) as usize];
                    let p01 = w_unq[(i01 & 0x3F) as usize];
                    let p10 = w_unq[(i10 & 0x3F) as usize];
                    let p11 = w_unq[(i11 & 0x3F) as usize];
                    (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4
                };
                let iw = 64 - w;
                let r = (c0[0] * iw + c1[0] * w + 32) >> 6;
                let g = (c0[1] * iw + c1[1] * w + 32) >> 6;
                let b = (c0[2] * iw + c1[2] * w + 32) >> 6;
                let a = (c0[3] * iw + c1[3] * w + 32) >> 6;
                if OUT_U32 {
                    *out_u32.add(dst_idx) = pack_rgba8(
                        ((r >> 8) & 0xFF) as u8,
                        ((g >> 8) & 0xFF) as u8,
                        ((b >> 8) & 0xFF) as u8,
                        ((a >> 8) & 0xFF) as u8,
                    );
                } else if is_srgb {
                    *out_u16.add(dst_idx) = [
                        ((r >> 8) & 0xFF) as u16,
                        ((g >> 8) & 0xFF) as u16,
                        ((b >> 8) & 0xFF) as u16,
                        ((a >> 8) & 0xFF) as u16,
                    ];
                } else {
                    *out_u16.add(dst_idx) = [r as u16, g as u16, b as u16, a as u16];
                }
                dst_idx += 1;
            }
        }
        return;
    }

    // General multi-partition / dual-plane loop.
    let seed = if num_parts > 1 {
        get_bits_u128(block, 13, 22)
    } else {
        0
    };
    let small_block = bw * bh < 31;
    let err16 = if is_srgb { ERR_SRGB16 } else { ERR_RGBA16 };
    let mut dst_idx = 0usize;
    for ly in 0..bh {
        let (jy, fy) = if same_grid {
            (ly, 0)
        } else {
            let gy = (scale_y * ly * (bm.grid_h - 1) + 32) >> 6;
            (gy >> 4, gy & 0xF)
        };
        let row_base = jy * bm.grid_w;
        for lx in 0..bw {
            let part = if num_parts == 1 {
                0
            } else {
                select_partition_2d(seed, lx, ly, num_parts, small_block)
            };
            if !part_ok[part] {
                if OUT_U32 {
                    *out_u32.add(dst_idx) = ERR_RGBA8;
                } else {
                    *out_u16.add(dst_idx) = err16;
                }
                dst_idx += 1;
                continue;
            }
            let mut tw = [0u32; 2];
            if same_grid {
                let i00 = row_base + lx;
                for p in 0..(planes as usize) {
                    tw[p] = w_unq[((i00 * planes + p as u32) & 0x3F) as usize];
                }
            } else {
                let jx = jx_arr[lx as usize];
                let fx = fx_arr[lx as usize];
                let w11 = (fx * fy + 8) >> 4;
                let w10 = fy - w11;
                let w01 = fx - w11;
                let w00 = (16 + w11) - fx - fy;
                let i00 = row_base + jx;
                let i01 = i00 + 1;
                let i10 = i00 + bm.grid_w;
                let i11 = i10 + 1;
                for p in 0..(planes as usize) {
                    let p00 = w_unq[((i00 * planes + p as u32) & 0x3F) as usize];
                    let p01 = w_unq[((i01 * planes + p as u32) & 0x3F) as usize];
                    let p10 = w_unq[((i10 * planes + p as u32) & 0x3F) as usize];
                    let p11 = w_unq[((i11 * planes + p as u32) & 0x3F) as usize];
                    tw[p] = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4;
                }
            }
            let c0 = part_c0[part];
            let c1 = part_c1[part];
            let mut ch_val = [0u32; 4];
            for ch in 0..4usize {
                let w = tw[usize::from(ccs == ch as i32)];
                ch_val[ch] = (c0[ch] * (64 - w) + c1[ch] * w + 32) >> 6;
            }
            if OUT_U32 {
                *out_u32.add(dst_idx) = pack_rgba8(
                    ((ch_val[0] >> 8) & 0xFF) as u8,
                    ((ch_val[1] >> 8) & 0xFF) as u8,
                    ((ch_val[2] >> 8) & 0xFF) as u8,
                    ((ch_val[3] >> 8) & 0xFF) as u8,
                );
            } else if is_srgb {
                *out_u16.add(dst_idx) = [
                    ((ch_val[0] >> 8) & 0xFF) as u16,
                    ((ch_val[1] >> 8) & 0xFF) as u16,
                    ((ch_val[2] >> 8) & 0xFF) as u16,
                    ((ch_val[3] >> 8) & 0xFF) as u16,
                ];
            } else {
                *out_u16.add(dst_idx) = [
                    ch_val[0] as u16,
                    ch_val[1] as u16,
                    ch_val[2] as u16,
                    ch_val[3] as u16,
                ];
            }
            dst_idx += 1;
        }
    }
}

const ASTC_SRGB8_SETS: usize = 256;
#[repr(C)]
struct AstcSrgb8Entry {
    lo: u64,
    hi: u64,
    fmt: u32, // 0 = empty sentinel (valid ASTC formats are 157..=184)
    _pad: u32,
    px: [u32; 64],
}

struct AstcSrgb8Cache {
    entries: [AstcSrgb8Entry; ASTC_SRGB8_SETS * 2],
    victim: [u8; ASTC_SRGB8_SETS],
}

impl AstcSrgb8Cache {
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

const ASTC_GEN16_SETS: usize = 256;
#[repr(C)]
struct AstcGen16Entry {
    lo: u64,
    hi: u64,
    fmt: u32, // 0 = empty sentinel
    _pad: u32,
    px: [[u16; 4]; 144],
}

struct AstcGen16Cache {
    entries: [AstcGen16Entry; ASTC_GEN16_SETS * 2],
    victim: [u8; ASTC_GEN16_SETS],
}

impl AstcGen16Cache {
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
    static ASTC_SRGB8_CACHE: UnsafeCell<Option<Box<AstcSrgb8Cache>>> = const { UnsafeCell::new(None) };
    static ASTC_GEN16_CACHE: UnsafeCell<Option<Box<AstcGen16Cache>>> = const { UnsafeCell::new(None) };
}

/// Returns `true` if `fmt` is an ASTC LDR sRGB format with block size `<= 8x8` (64 texels),
/// supported by the fast packed-RGBA8 block cache.
#[inline(always)]
pub const fn is_astc_srgb_le8_format(fmt: u32) -> bool {
    match astc_ldr_info(fmt) {
        Some((bw, bh, true)) => bw * bh <= 64,
        _ => false,
    }
}

/// Returns `true` if `fmt` is any ASTC LDR UNORM format (`4x4`..=`12x12`).
#[inline(always)]
pub const fn is_astc_unorm_format(fmt: u32) -> bool {
    matches!(astc_ldr_info(fmt), Some((_, _, false)))
}

/// Looks up (or decodes and caches) a packed RGBA8 `[u32; 64]` ASTC LDR sRGB block (`bw*bh <= 64`).
/// Returned pointer remains valid until the next call to `get_astc_srgb_le8_block` on this thread.
///
/// # Safety
/// `block_ptr` must point to at least 16 readable bytes and `is_astc_srgb_le8_format(fmt)` must be true.
#[inline(always)]
pub unsafe fn get_astc_srgb_le8_block(fmt: u32, block_ptr: *const u8) -> *const u32 {
    let lo = core::ptr::read_unaligned(block_ptr as *const u64).to_le();
    let hi = core::ptr::read_unaligned(block_ptr.add(8) as *const u64).to_le();
    let set = hash_astc_key(lo, hi, fmt) & (ASTC_SRGB8_SETS - 1);
    ASTC_SRGB8_CACHE.with(|cell| {
        let opt = &mut *cell.get();
        let cache = opt.get_or_insert_with(AstcSrgb8Cache::new_boxed);
        let base = set << 1;
        let e0 = &cache.entries[base];
        if e0.lo == lo && e0.hi == hi && e0.fmt == fmt {
            cache.victim[set] = 1;
            return e0.px.as_ptr();
        }
        let e1 = &cache.entries[base + 1];
        if e1.lo == lo && e1.hi == hi && e1.fmt == fmt {
            cache.victim[set] = 0;
            return e1.px.as_ptr();
        }
        let way = cache.victim[set] as usize;
        cache.victim[set] = (way ^ 1) as u8;
        let dst = &mut cache.entries[base + way];
        dst.lo = lo;
        dst.hi = hi;
        dst.fmt = fmt;
        let block = ((hi as u128) << 64) | (lo as u128);
        decode_astc_ldr_block_core::<true>(fmt, block, dst.px.as_mut_ptr(), core::ptr::null_mut());
        dst.px.as_ptr()
    })
}

/// Looks up (or decodes and caches) a general `[u16; 4]` ASTC LDR block (`<= 12x12`).
/// Returned pointer remains valid until the next call to `get_astc_gen16_block` on this thread.
///
/// # Safety
/// `block_ptr` must point to at least 16 readable bytes.
#[inline(always)]
pub unsafe fn get_astc_gen16_block(fmt: u32, block_ptr: *const u8) -> *const [u16; 4] {
    let lo = core::ptr::read_unaligned(block_ptr as *const u64).to_le();
    let hi = core::ptr::read_unaligned(block_ptr.add(8) as *const u64).to_le();
    let set = hash_astc_key(lo, hi, fmt) & (ASTC_GEN16_SETS - 1);
    ASTC_GEN16_CACHE.with(|cell| {
        let opt = &mut *cell.get();
        let cache = opt.get_or_insert_with(AstcGen16Cache::new_boxed);
        let base = set << 1;
        let e0 = &cache.entries[base];
        if e0.lo == lo && e0.hi == hi && e0.fmt == fmt {
            cache.victim[set] = 1;
            return e0.px.as_ptr();
        }
        let e1 = &cache.entries[base + 1];
        if e1.lo == lo && e1.hi == hi && e1.fmt == fmt {
            cache.victim[set] = 0;
            return e1.px.as_ptr();
        }
        let way = cache.victim[set] as usize;
        cache.victim[set] = (way ^ 1) as u8;
        let dst = &mut cache.entries[base + way];
        dst.lo = lo;
        dst.hi = hi;
        dst.fmt = fmt;
        let block = ((hi as u128) << 64) | (lo as u128);
        decode_astc_ldr_block_core::<false>(fmt, block, core::ptr::null_mut(), dst.px.as_mut_ptr());
        dst.px.as_ptr()
    })
}

/// Decodes a single texel `(lx, ly)` in `0..bw x 0..bh` from a 16-byte ASTC LDR 2D block
/// using the thread-local content-tagged decoded block cache.
///
/// # Safety
/// `block_ptr` must point to at least 16 readable bytes.
#[inline]
pub unsafe fn decode_astc_ldr_texel(fmt: u32, block_ptr: *const u8, lx: u32, ly: u32) -> [f32; 4] {
    let Some((bw, bh, is_srgb)) = astc_ldr_info(fmt) else {
        return error_color();
    };
    let idx = (ly.min(bh - 1) * bw + lx.min(bw - 1)) as usize;
    if is_srgb && bw * bh <= 64 {
        let p = *get_astc_srgb_le8_block(fmt, block_ptr).add(idx);
        return [
            srgb_u8_to_linear((p & 0xFF) as u8),
            srgb_u8_to_linear(((p >> 8) & 0xFF) as u8),
            srgb_u8_to_linear(((p >> 16) & 0xFF) as u8),
            ((p >> 24) as f32) * (1.0 / 255.0),
        ];
    }
    let px = *get_astc_gen16_block(fmt, block_ptr).add(idx);
    if is_srgb {
        [
            srgb_u8_to_linear(px[0] as u8),
            srgb_u8_to_linear(px[1] as u8),
            srgb_u8_to_linear(px[2] as u8),
            (px[3] as f32) * (1.0 / 255.0),
        ]
    } else {
        const INV65536: f32 = 1.0 / 65536.0;
        [
            if px[0] == 65535 {
                1.0
            } else {
                px[0] as f32 * INV65536
            },
            if px[1] == 65535 {
                1.0
            } else {
                px[1] as f32 * INV65536
            },
            if px[2] == 65535 {
                1.0
            } else {
                px[2] as f32 * INV65536
            },
            if px[3] == 65535 {
                1.0
            } else {
                px[3] as f32 * INV65536
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn astc_void_extent_unorm_and_srgb() {
        // Valid 2D LDR void-extent: bits[0..8]=0x1FC, bit9=0 (LDR), bits[10..11]=3,
        // extents all-ones (0x1FFF each -> bits 12..63 all 1s), color = (0xFFFF, 0x8000, 0x0000, 0xFFFF).
        let lo: u64 = 0x1FC | (3u64 << 10) | (!0u64 << 12);
        let hi: u64 = 0xFFFFu64 | (0x8000u64 << 16) | (0x0000u64 << 32) | (0xFFFFu64 << 48);
        let blk = ((hi as u128) << 64) | (lo as u128);
        let bytes = blk.to_le_bytes();

        let px =
            unsafe { decode_astc_ldr_texel(VK_FORMAT_ASTC_4X4_UNORM_BLOCK, bytes.as_ptr(), 1, 2) };
        assert!((px[0] - 1.0).abs() < 1e-6);
        assert!((px[1] - 0.5).abs() < 1e-5);
        assert!((px[2] - 0.0).abs() < 1e-6);
        assert!((px[3] - 1.0).abs() < 1e-6);

        let srgb = unsafe {
            decode_astc_ldr_texel(VK_FORMAT_ASTC_4X4_UNORM_BLOCK + 1, bytes.as_ptr(), 3, 3)
        };
        assert!((srgb[0] - 1.0).abs() < 1e-6);
        assert!((srgb[1] - srgb_u8_to_linear(0x80)).abs() < 1e-6);
        assert!((srgb[2] - 0.0).abs() < 1e-6);
        assert!((srgb[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn astc_invalid_block_mode_returns_magenta() {
        let zero = [0u8; 16];
        let px =
            unsafe { decode_astc_ldr_texel(VK_FORMAT_ASTC_4X4_UNORM_BLOCK, zero.as_ptr(), 0, 0) };
        assert_eq!(px, [1.0, 0.0, 1.0, 1.0]);
    }
}
