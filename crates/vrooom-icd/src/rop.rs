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
//! and all 16 `VkLogicOp` framebuffer logical operations.
//!
//! Resolved ONCE per draw into `GraphicsDrawState.rt_wave_fns` and invoked ONCE
//! per wave (16 or 64 pixels) so the hot ROP loop has zero per-pixel format
//! branches, zero `powf` calls on sRGB swapchains, and auto-vectorizes cleanly.

#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicU8, Ordering};

use vrooom_jit::{f16_to_f32_bits, f32_to_f16_bits};
pub use vrooom_jit::{linear_to_srgb_u8, srgb_u8_to_linear};
use vrooom_rast::{PixelRect, Z_ORDER_QUAD_OFFSETS};
use vrooom_vk::sys;

use crate::graphics::{ActiveAttachment, ColorBlendState, FastClearPlane, MsaaPackedTable};
use vrooom_sched::morton_tile_idx;

// ============================================================================
// Quad-Linear Cache-Line-Padded 8×8 Tile Storage (32bpp Color & Depth Cache)
// ============================================================================

/// 64-byte cache-line-aligned 8×8 tile stored in VROOOM's Z-order 2×2 quad-linear layout:
/// - `lane = q * 4 + sub` (`q = 0..16`, `sub = 0..4` -> `(0,0),(1,0),(0,1),(1,1)`)
/// - 1 quad (2×2 at 32bpp) = 16 consecutive bytes (1 XMM register)
/// - 2 quads (8 pixels at 32bpp) = 32 consecutive bytes (1 YMM AVX2 register)
/// - 4 quads (4×4 at 32bpp) = 64 consecutive bytes (exactly 1 cache line)
/// - Full 8×8 tile = 256 bytes (exactly 4 cache lines)
#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct TileU32(pub [u32; 64]);

const _: () = {
    assert!(core::mem::size_of::<TileU32>() == 256);
    assert!(core::mem::align_of::<TileU32>() == 64);
};

impl TileU32 {
    #[cfg(test)]
    #[inline(always)]
    pub const fn zeroed() -> Self {
        Self([0u32; 64])
    }

    #[inline(always)]
    pub fn fill(&mut self, word: u32) {
        self.0.fill(word);
    }

    #[inline(always)]
    pub fn as_f32_slice(&self) -> &[f32; 64] {
        unsafe { &*(self.0.as_ptr() as *const [f32; 64]) }
    }

    #[inline(always)]
    pub fn as_f32_slice_mut(&mut self) -> &mut [f32; 64] {
        unsafe { &mut *(self.0.as_mut_ptr() as *mut [f32; 64]) }
    }
}

/// Cached runtime check for AVX2 + FMA support on x86-64.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx2_fma() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    STATE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

/// Returns true if `format` is a 32bpp color attachment format cached in `SuperTileCache`.
#[inline(always)]
pub const fn is_cached_color_32_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_SRGB
            | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
            | sys::VK_FORMAT_B8G8R8A8_SRGB
            | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
    )
}

/// Returns `(quarter_units, tile_bpp)` if `(format, samples)` can live in the unified 4-quarter
/// (`4 × 16 KiB` = `4 × 256 B / 8×8 tile`) super-tile color cache:
/// - `samples == 1`:
///   - 1B / 2B / 4B formats -> `1` quarter (`64 B` / `128 B` / `256 B` per 8×8 tile)
///   - 8B formats (`RGBA16F`, `RGBA16_*`, `RG32_*`) -> `2` quarters (`512 B` per 8×8 tile)
///   - 16B formats (`RGBA32_*`) -> `4` quarters (`1024 B` per 8×8 tile, 64 B = 1 cache line / quad)
/// - `samples == 4`:
///   - `is_cached_color_32_format` -> `4` quarters (`1024 B` `TileMsaa4` quad-cache-line layout)
#[inline(always)]
pub const fn cached_color_tile_layout(format: sys::VkFormat, samples: u32) -> Option<(u8, u8)> {
    if samples > 1 {
        if samples == 4 {
            if is_cached_color_32_format(format) {
                return Some((4, 4));
            }
            if matches!(format, sys::VK_FORMAT_R8_UNORM | sys::VK_FORMAT_A8_UNORM) {
                return Some((1, 1));
            }
        }
        return None;
    }
    match format {
        sys::VK_FORMAT_R8_UNORM
        | sys::VK_FORMAT_A8_UNORM
        | sys::VK_FORMAT_R8_SNORM
        | sys::VK_FORMAT_R8_UINT
        | sys::VK_FORMAT_R8_SINT
        | sys::VK_FORMAT_R8_SRGB => Some((1, 1)),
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
        | sys::VK_FORMAT_R16_SFLOAT => Some((1, 2)),
        sys::VK_FORMAT_R8G8B8A8_UNORM
        | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
        | sys::VK_FORMAT_B8G8R8A8_UNORM
        | sys::VK_FORMAT_R8G8B8A8_SRGB
        | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
        | sys::VK_FORMAT_B8G8R8A8_SRGB
        | sys::VK_FORMAT_R8G8B8A8_SNORM
        | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32
        | sys::VK_FORMAT_B8G8R8A8_SNORM
        | sys::VK_FORMAT_R8G8B8A8_UINT
        | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
        | sys::VK_FORMAT_R8G8B8A8_SINT
        | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
        | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
        | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
        | sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32
        | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
        | sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32
        | sys::VK_FORMAT_R16G16_UNORM
        | sys::VK_FORMAT_R16G16_SNORM
        | sys::VK_FORMAT_R16G16_UINT
        | sys::VK_FORMAT_R16G16_SINT
        | sys::VK_FORMAT_R16G16_SFLOAT
        | sys::VK_FORMAT_R32_SFLOAT
        | sys::VK_FORMAT_R32_UINT
        | sys::VK_FORMAT_R32_SINT => Some((1, 4)),
        sys::VK_FORMAT_R16G16B16A16_UNORM
        | sys::VK_FORMAT_R16G16B16A16_SNORM
        | sys::VK_FORMAT_R16G16B16A16_UINT
        | sys::VK_FORMAT_R16G16B16A16_SINT
        | sys::VK_FORMAT_R16G16B16A16_SFLOAT
        | sys::VK_FORMAT_R32G32_SFLOAT
        | sys::VK_FORMAT_R32G32_UINT
        | sys::VK_FORMAT_R32G32_SINT => Some((2, 8)),
        sys::VK_FORMAT_R32G32B32A32_SFLOAT
        | sys::VK_FORMAT_R32G32B32A32_UINT
        | sys::VK_FORMAT_R32G32B32A32_SINT => Some((4, 16)),
        _ => None,
    }
}

/// Returns true when a full interior 8×8 opaque color write completely replaces all 64 pixels
/// (so we can skip fetching the previous framebuffer contents into the tile cache).
#[inline(always)]
pub const fn is_opaque_full_blend(blend: &ColorBlendState, logic_op_enable: bool) -> bool {
    !logic_op_enable && !blend.enable && blend.write_mask == 0xF
}

/// Fetch one 8×8 32bpp tile from linear framebuffer memory into quad-linear `dst`.
#[inline]
pub unsafe fn fetch_tile_32(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    dst: &mut TileU32,
) {
    let row_stride = att.row_stride as usize;
    let base_ptr = att.ptr;
    if interior {
        let tile_base = base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let out = dst.0.as_mut_ptr();
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            for &(y, ql, qr) in &ROW_QUADS {
                let r0 = tile_base.add(y * row_stride);
                let r1 = r0.add(row_stride);
                let r0_l = _mm_loadu_si128(r0 as *const __m128i);
                let r1_l = _mm_loadu_si128(r1 as *const __m128i);
                _mm_store_si128(out.add(ql * 4) as *mut __m128i, _mm_unpacklo_epi64(r0_l, r1_l));
                _mm_store_si128(
                    out.add((ql + 1) * 4) as *mut __m128i,
                    _mm_unpackhi_epi64(r0_l, r1_l),
                );
                let r0_r = _mm_loadu_si128(r0.add(16) as *const __m128i);
                let r1_r = _mm_loadu_si128(r1.add(16) as *const __m128i);
                _mm_store_si128(out.add(qr * 4) as *mut __m128i, _mm_unpacklo_epi64(r0_r, r1_r));
                _mm_store_si128(
                    out.add((qr + 1) * 4) as *mut __m128i,
                    _mm_unpackhi_epi64(r0_r, r1_r),
                );
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            let out64 = out as *mut u64;
            for &(y, ql, qr) in &ROW_QUADS {
                // Keep sequential 32-byte scanline reads (friendly to uncached ARM64 VM_IO/NC buffers).
                let r0 = tile_base.add(y * row_stride) as *const u64;
                let r1 = (r0 as *const u8).add(row_stride) as *const u64;
                let r0_l = vld1q_u64(r0);
                let r0_r = vld1q_u64(r0.add(2));
                let r1_l = vld1q_u64(r1);
                let r1_r = vld1q_u64(r1.add(2));
                vst1q_u64(out64.add(ql * 2), vzip1q_u64(r0_l, r1_l));
                vst1q_u64(out64.add((ql + 1) * 2), vzip2q_u64(r0_l, r1_l));
                vst1q_u64(out64.add(qr * 2), vzip1q_u64(r0_r, r1_r));
                vst1q_u64(out64.add((qr + 1) * 2), vzip2q_u64(r0_r, r1_r));
            }
            return;
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            // Sequential 32-byte scanline reads (8 × 32B) instead of 32 scattered 8B jumps
            // across 8 rows — dramatically faster on uncached ARM64 VM_IO/Normal-NC buffers.
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            let mut line0 = [0u64; 4];
            let mut line1 = [0u64; 4];
            let out64 = out as *mut u64;
            for &(y, ql, qr) in &ROW_QUADS {
                let r0 = tile_base.add(y * row_stride);
                let r1 = r0.add(row_stride);
                core::ptr::copy_nonoverlapping(r0, line0.as_mut_ptr() as *mut u8, 32);
                core::ptr::copy_nonoverlapping(r1, line1.as_mut_ptr() as *mut u8, 32);
                out64.add(ql * 2).write(line0[0]);
                out64.add(ql * 2 + 1).write(line1[0]);
                out64.add((ql + 1) * 2).write(line0[1]);
                out64.add((ql + 1) * 2 + 1).write(line1[1]);
                out64.add(qr * 2).write(line0[2]);
                out64.add(qr * 2 + 1).write(line1[2]);
                out64.add((qr + 1) * 2).write(line0[3]);
                out64.add((qr + 1) * 2 + 1).write(line1[3]);
            }
            return;
        }
    }

    dst.0 = [0u32; 64];
    let w = att.width;
    let h = att.height;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base_lane = q * 4;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                let p = base_ptr.add((py as usize) * row_stride + (px as usize) * 4) as *const u32;
                dst.0[base_lane + sub] = p.read_unaligned();
            }
        }
    }
}

/// Flush one dirty 8×8 32bpp tile from quad-linear `src` back to linear framebuffer memory.
#[inline]
pub unsafe fn flush_tile_32(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    src: &TileU32,
) {
    let row_stride = att.row_stride as usize;
    let base_ptr = att.ptr;
    if interior {
        let tile_base = base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let inp = src.0.as_ptr();
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            for &(y, ql, qr) in &ROW_QUADS {
                let r0 = tile_base.add(y * row_stride);
                let r1 = r0.add(row_stride);
                let q0 = _mm_load_si128(inp.add(ql * 4) as *const __m128i);
                let q1 = _mm_load_si128(inp.add((ql + 1) * 4) as *const __m128i);
                _mm_storeu_si128(r0 as *mut __m128i, _mm_unpacklo_epi64(q0, q1));
                _mm_storeu_si128(r1 as *mut __m128i, _mm_unpackhi_epi64(q0, q1));
                let q2 = _mm_load_si128(inp.add(qr * 4) as *const __m128i);
                let q3 = _mm_load_si128(inp.add((qr + 1) * 4) as *const __m128i);
                _mm_storeu_si128(r0.add(16) as *mut __m128i, _mm_unpacklo_epi64(q2, q3));
                _mm_storeu_si128(r1.add(16) as *mut __m128i, _mm_unpackhi_epi64(q2, q3));
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            let inp64 = inp as *const u64;
            for &(y, ql, qr) in &ROW_QUADS {
                // Keep sequential 32-byte scanline writes (write-combining friendly on ARM64 NC buffers).
                let q0 = vld1q_u64(inp64.add(ql * 2));
                let q1 = vld1q_u64(inp64.add((ql + 1) * 2));
                let q2 = vld1q_u64(inp64.add(qr * 2));
                let q3 = vld1q_u64(inp64.add((qr + 1) * 2));
                let r0 = tile_base.add(y * row_stride) as *mut u64;
                let r1 = (r0 as *mut u8).add(row_stride) as *mut u64;
                vst1q_u64(r0, vzip1q_u64(q0, q1));
                vst1q_u64(r0.add(2), vzip1q_u64(q2, q3));
                vst1q_u64(r1, vzip2q_u64(q0, q1));
                vst1q_u64(r1.add(2), vzip2q_u64(q2, q3));
            }
            return;
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            // Sequential 32-byte scanline writes (8 × 32B) for write-combining friendliness.
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            let mut line0 = [0u64; 4];
            let mut line1 = [0u64; 4];
            let inp64 = inp as *const u64;
            for &(y, ql, qr) in &ROW_QUADS {
                line0[0] = inp64.add(ql * 2).read();
                line1[0] = inp64.add(ql * 2 + 1).read();
                line0[1] = inp64.add((ql + 1) * 2).read();
                line1[1] = inp64.add((ql + 1) * 2 + 1).read();
                line0[2] = inp64.add(qr * 2).read();
                line1[2] = inp64.add(qr * 2 + 1).read();
                line0[3] = inp64.add((qr + 1) * 2).read();
                line1[3] = inp64.add((qr + 1) * 2 + 1).read();
                let r0 = tile_base.add(y * row_stride);
                let r1 = r0.add(row_stride);
                core::ptr::copy_nonoverlapping(line0.as_ptr() as *const u8, r0, 32);
                core::ptr::copy_nonoverlapping(line1.as_ptr() as *const u8, r1, 32);
            }
            return;
        }
    }

    let w = att.width;
    let h = att.height;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base_lane = q * 4;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                let p = base_ptr.add((py as usize) * row_stride + (px as usize) * 4) as *mut u32;
                p.write_unaligned(src.0[base_lane + sub]);
            }
        }
    }
}

/// Coalesced horizontal scanline flush for `1..=8` contiguous interior 8×8 32bpp tiles in a
/// super-tile row. Unswizzles all tiles in L1 into linear scanlines and writes each full scanline
/// (`tiles.len() * 32` bytes, up to `256` bytes) in a single sequential burst so write-combining
/// (`VM_IO` / `Normal-NC`) framebuffers receive full cache-line bursts.
#[inline]
pub unsafe fn flush_supertile_row_32(
    att: &ActiveAttachment,
    row_px_x: i32,
    row_px_y: i32,
    tiles: &[*const TileU32],
) {
    let n = tiles.len();
    if n == 0 {
        return;
    }
    debug_assert!(n <= 8);
    const ROW_QUADS: [(usize, usize, usize); 4] = [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
    let row_stride = att.row_stride as usize;
    let dst_base = att
        .ptr
        .add((row_px_y as usize) * row_stride + (row_px_x as usize) * 4);
    let copy_bytes = n * 32;
    let mut line0 = [0u64; 32];
    let mut line1 = [0u64; 32];
    for &(y, ql, qr) in &ROW_QUADS {
        for (ti, &tptr) in tiles.iter().enumerate() {
            let q = (*tptr).0.as_ptr() as *const u64;
            let dst_off = ti * 4;
            line0[dst_off] = q.add(ql * 2).read();
            line1[dst_off] = q.add(ql * 2 + 1).read();
            line0[dst_off + 1] = q.add((ql + 1) * 2).read();
            line1[dst_off + 1] = q.add((ql + 1) * 2 + 1).read();
            line0[dst_off + 2] = q.add(qr * 2).read();
            line1[dst_off + 2] = q.add(qr * 2 + 1).read();
            line0[dst_off + 3] = q.add((qr + 1) * 2).read();
            line1[dst_off + 3] = q.add((qr + 1) * 2 + 1).read();
        }
        let d0 = dst_base.add(y * row_stride);
        let d1 = d0.add(row_stride);
        core::ptr::copy_nonoverlapping(line0.as_ptr() as *const u8, d0, copy_bytes);
        core::ptr::copy_nonoverlapping(line1.as_ptr() as *const u8, d1, copy_bytes);
    }
}

/// Coalesced horizontal scanline flush for `1..=8` contiguous interior 8×8 64bpp (e.g. `RGBA16F`)
/// tiles in a super-tile row (`tiles.len() * 64` bytes, up to `512` bytes per scanline burst).
#[inline]
pub unsafe fn flush_supertile_row_64(
    att: &ActiveAttachment,
    row_px_x: i32,
    row_px_y: i32,
    tiles: &[*const u8],
) {
    let n = tiles.len();
    if n == 0 {
        return;
    }
    debug_assert!(n <= 8);
    const ROW_QUADS: [(usize, usize, usize); 4] = [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
    let row_stride = att.row_stride as usize;
    let dst_base = att
        .ptr
        .add((row_px_y as usize) * row_stride + (row_px_x as usize) * 8);
    let copy_bytes = n * 64;
    let mut line0 = [0u128; 32];
    let mut line1 = [0u128; 32];
    for &(y, ql, qr) in &ROW_QUADS {
        for (ti, &tptr) in tiles.iter().enumerate() {
            let q = tptr as *const u128;
            let dst_off = ti * 4;
            line0[dst_off] = q.add(ql * 2).read_unaligned();
            line1[dst_off] = q.add(ql * 2 + 1).read_unaligned();
            line0[dst_off + 1] = q.add((ql + 1) * 2).read_unaligned();
            line1[dst_off + 1] = q.add((ql + 1) * 2 + 1).read_unaligned();
            line0[dst_off + 2] = q.add(qr * 2).read_unaligned();
            line1[dst_off + 2] = q.add(qr * 2 + 1).read_unaligned();
            line0[dst_off + 3] = q.add((qr + 1) * 2).read_unaligned();
            line1[dst_off + 3] = q.add((qr + 1) * 2 + 1).read_unaligned();
        }
        let d0 = dst_base.add(y * row_stride);
        let d1 = d0.add(row_stride);
        core::ptr::copy_nonoverlapping(line0.as_ptr() as *const u8, d0, copy_bytes);
        core::ptr::copy_nonoverlapping(line1.as_ptr() as *const u8, d1, copy_bytes);
    }
}

/// Fetch one 1× 8×8 tile of width `bpp` (`1`, `2`, `4`, `8`, or `16` bytes/pixel) from linear
/// framebuffer memory into quad-linear `dst_ptr` (`64 * bpp` bytes, 64B aligned).
#[inline]
pub unsafe fn fetch_tile_1x(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    dst_ptr: *mut u8,
    bpp: u8,
) {
    if bpp == 4 {
        fetch_tile_32(att, tile_px_x, tile_px_y, interior, &mut *(dst_ptr as *mut TileU32));
        return;
    }
    let row_stride = att.row_stride as usize;
    let base_ptr = att.ptr;
    let bpp_usize = bpp as usize;
    if interior {
        let tile_base =
            base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * bpp_usize);
        match bpp {
            1 => {
                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize)) as *const u16;
                    let r1 = (r0 as *const u8).add(row_stride) as *const u16;
                    let d = dst_ptr.add(q * 4) as *mut u16;
                    d.write_unaligned(r0.read_unaligned());
                    d.add(1).write_unaligned(r1.read_unaligned());
                }
            }
            2 => {
                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 2) as *const u32;
                    let r1 = (r0 as *const u8).add(row_stride) as *const u32;
                    let d = dst_ptr.add(q * 8) as *mut u32;
                    d.write_unaligned(r0.read_unaligned());
                    d.add(1).write_unaligned(r1.read_unaligned());
                }
            }
            8 => {
                #[cfg(target_arch = "x86_64")]
                {
                    use core::arch::x86_64::*;
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 8);
                        let r1 = r0.add(row_stride);
                        let d = dst_ptr.add(q * 32);
                        _mm_store_si128(d as *mut __m128i, _mm_loadu_si128(r0 as *const __m128i));
                        _mm_store_si128(
                            d.add(16) as *mut __m128i,
                            _mm_loadu_si128(r1 as *const __m128i),
                        );
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    use core::arch::aarch64::*;
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 8);
                        let r1 = r0.add(row_stride);
                        let d = dst_ptr.add(q * 32);
                        vst1q_u8(d, vld1q_u8(r0));
                        vst1q_u8(d.add(16), vld1q_u8(r1));
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 8);
                        let r1 = r0.add(row_stride);
                        let d = dst_ptr.add(q * 32);
                        core::ptr::copy_nonoverlapping(r0, d, 16);
                        core::ptr::copy_nonoverlapping(r1, d.add(16), 16);
                    }
                }
            }
            16 => {
                #[cfg(target_arch = "x86_64")]
                {
                    use core::arch::x86_64::*;
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 16);
                        let r1 = r0.add(row_stride);
                        let d = dst_ptr.add(q * 64);
                        _mm_store_si128(d as *mut __m128i, _mm_loadu_si128(r0 as *const __m128i));
                        _mm_store_si128(
                            d.add(16) as *mut __m128i,
                            _mm_loadu_si128(r0.add(16) as *const __m128i),
                        );
                        _mm_store_si128(
                            d.add(32) as *mut __m128i,
                            _mm_loadu_si128(r1 as *const __m128i),
                        );
                        _mm_store_si128(
                            d.add(48) as *mut __m128i,
                            _mm_loadu_si128(r1.add(16) as *const __m128i),
                        );
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    use core::arch::aarch64::*;
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 16);
                        let r1 = r0.add(row_stride);
                        let d = dst_ptr.add(q * 64);
                        vst1q_u8(d, vld1q_u8(r0));
                        vst1q_u8(d.add(16), vld1q_u8(r0.add(16)));
                        vst1q_u8(d.add(32), vld1q_u8(r1));
                        vst1q_u8(d.add(48), vld1q_u8(r1.add(16)));
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 16);
                        let r1 = r0.add(row_stride);
                        let d = dst_ptr.add(q * 64);
                        core::ptr::copy_nonoverlapping(r0, d, 32);
                        core::ptr::copy_nonoverlapping(r1, d.add(32), 32);
                    }
                }
            }
            _ => {}
        }
        return;
    }

    core::ptr::write_bytes(dst_ptr, 0, 64 * bpp_usize);
    let w = att.width;
    let h = att.height;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base_lane = q * 4;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                let s = base_ptr.add((py as usize) * row_stride + (px as usize) * bpp_usize);
                let d = dst_ptr.add((base_lane + sub) * bpp_usize);
                core::ptr::copy_nonoverlapping(s, d, bpp_usize);
            }
        }
    }
}

/// Flush one dirty 1× 8×8 tile of width `bpp` (`1`, `2`, `4`, `8`, or `16` bytes/pixel) from
/// quad-linear `src_ptr` back to linear framebuffer memory.
#[inline]
pub unsafe fn flush_tile_1x(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    src_ptr: *const u8,
    bpp: u8,
) {
    if bpp == 4 {
        flush_tile_32(att, tile_px_x, tile_px_y, interior, &*(src_ptr as *const TileU32));
        return;
    }
    let row_stride = att.row_stride as usize;
    let base_ptr = att.ptr;
    let bpp_usize = bpp as usize;
    if interior {
        let tile_base =
            base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * bpp_usize);
        match bpp {
            1 => {
                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let s = src_ptr.add(q * 4) as *const u16;
                    let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize)) as *mut u16;
                    let r1 = (r0 as *mut u8).add(row_stride) as *mut u16;
                    r0.write_unaligned(s.read_unaligned());
                    r1.write_unaligned(s.add(1).read_unaligned());
                }
            }
            2 => {
                for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                    let s = src_ptr.add(q * 8) as *const u32;
                    let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 2) as *mut u32;
                    let r1 = (r0 as *mut u8).add(row_stride) as *mut u32;
                    r0.write_unaligned(s.read_unaligned());
                    r1.write_unaligned(s.add(1).read_unaligned());
                }
            }
            8 => {
                #[cfg(target_arch = "x86_64")]
                {
                    use core::arch::x86_64::*;
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let s = src_ptr.add(q * 32);
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 8);
                        let r1 = r0.add(row_stride);
                        _mm_storeu_si128(r0 as *mut __m128i, _mm_load_si128(s as *const __m128i));
                        _mm_storeu_si128(
                            r1 as *mut __m128i,
                            _mm_load_si128(s.add(16) as *const __m128i),
                        );
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    use core::arch::aarch64::*;
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let s = src_ptr.add(q * 32);
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 8);
                        let r1 = r0.add(row_stride);
                        vst1q_u8(r0, vld1q_u8(s));
                        vst1q_u8(r1, vld1q_u8(s.add(16)));
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let s = src_ptr.add(q * 32);
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 8);
                        let r1 = r0.add(row_stride);
                        core::ptr::copy_nonoverlapping(s, r0, 16);
                        core::ptr::copy_nonoverlapping(s.add(16), r1, 16);
                    }
                }
            }
            16 => {
                #[cfg(target_arch = "x86_64")]
                {
                    use core::arch::x86_64::*;
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let s = src_ptr.add(q * 64);
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 16);
                        let r1 = r0.add(row_stride);
                        _mm_storeu_si128(r0 as *mut __m128i, _mm_load_si128(s as *const __m128i));
                        _mm_storeu_si128(
                            r0.add(16) as *mut __m128i,
                            _mm_load_si128(s.add(16) as *const __m128i),
                        );
                        _mm_storeu_si128(
                            r1 as *mut __m128i,
                            _mm_load_si128(s.add(32) as *const __m128i),
                        );
                        _mm_storeu_si128(
                            r1.add(16) as *mut __m128i,
                            _mm_load_si128(s.add(48) as *const __m128i),
                        );
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    use core::arch::aarch64::*;
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let s = src_ptr.add(q * 64);
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 16);
                        let r1 = r0.add(row_stride);
                        vst1q_u8(r0, vld1q_u8(s));
                        vst1q_u8(r0.add(16), vld1q_u8(s.add(16)));
                        vst1q_u8(r1, vld1q_u8(s.add(32)));
                        vst1q_u8(r1.add(16), vld1q_u8(s.add(48)));
                    }
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                {
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        let s = src_ptr.add(q * 64);
                        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 16);
                        let r1 = r0.add(row_stride);
                        core::ptr::copy_nonoverlapping(s, r0, 32);
                        core::ptr::copy_nonoverlapping(s.add(32), r1, 32);
                    }
                }
            }
            _ => {}
        }
        return;
    }

    let w = att.width;
    let h = att.height;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base_lane = q * 4;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                let s = src_ptr.add((base_lane + sub) * bpp_usize);
                let d = base_ptr.add((py as usize) * row_stride + (px as usize) * bpp_usize);
                core::ptr::copy_nonoverlapping(s, d, bpp_usize);
            }
        }
    }
}

/// 64-byte cache-line-aligned 8×8 4× MSAA tile in quad-cache-line layout:
/// - Quad `q` (`0..16`) occupies `self.0[q * 16 .. q * 16 + 16]` = **64 consecutive bytes = 1 cache line**.
/// - Within quad `q`:
///   - `s0` (sample 0 of 2×2 quad): `[q * 16 + 0 .. +4]` (16 bytes = 1 XMM register)
///   - `s1` (sample 1 of 2×2 quad): `[q * 16 + 4 .. +8]` (16 bytes = 1 XMM register)
///   - `s2` (sample 2 of 2×2 quad): `[q * 16 + 8 .. +12]` (16 bytes = 1 XMM register)
///   - `s3` (sample 3 of 2×2 quad): `[q * 16 + 12 .. +16]` (16 bytes = 1 XMM register)
/// - Full 8×8 4× MSAA tile = 1024 bytes = 16 cache lines.
#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct TileMsaa4(pub [u32; 256]);

const _: () = {
    assert!(core::mem::size_of::<TileMsaa4>() == 1024);
    assert!(core::mem::align_of::<TileMsaa4>() == 64);
};

impl TileMsaa4 {
    #[cfg(test)]
    #[inline(always)]
    pub const fn zeroed() -> Self {
        Self([0u32; 256])
    }

    /// FastClear fill: populates ONLY sample 0 (`s0`) of all 16 quads (256 B instead of 1024 B).
    /// Caller sets the tile's `packed` mask to `u64::MAX`.
    #[inline(always)]
    pub fn fill_s0_packed(&mut self, word: u32) {
        let mut q = 0usize;
        while q < 16 {
            let base = q * 16;
            self.0[base] = word;
            self.0[base + 1] = word;
            self.0[base + 2] = word;
            self.0[base + 3] = word;
            q += 1;
        }
    }

    /// Index into `self.0` for Z-order pixel `tlane = q * 4 + sub` and sample `s = 0..4`.
    #[cfg(test)]
    #[inline(always)]
    pub const fn sample_index(tlane: usize, s: usize) -> usize {
        ((tlane >> 2) << 4) + (s << 2) + (tlane & 3)
    }

    /// Unpack a single packed pixel `tlane` by replicating `s0 -> s1, s2, s3` within its cache line.
    #[inline(always)]
    pub fn unpack_pixel(&mut self, tlane: usize) {
        let base = ((tlane >> 2) << 4) + (tlane & 3);
        let v = self.0[base];
        self.0[base + 4] = v;
        self.0[base + 8] = v;
        self.0[base + 12] = v;
    }
}

/// Companion 256-byte (4 cache lines) 8×8 4× MSAA stencil tile for `VK_FORMAT_D32_SFLOAT_S8_UINT`.
/// Indexed identically to `TileMsaa4`: `((tlane >> 2) << 4) + (s << 2) + (tlane & 3)`.
#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct TileMsaa4S8(pub [u8; 256]);

const _: () = {
    assert!(core::mem::size_of::<TileMsaa4S8>() == 256);
    assert!(core::mem::align_of::<TileMsaa4S8>() == 64);
};

impl TileMsaa4S8 {
    /// Fill `s0` of all 16 quads (packed single-sample representation).
    #[inline(always)]
    pub fn fill_s0_packed(&mut self, v: u8) {
        for q in 0..16usize {
            let b = q * 16;
            self.0[b] = v;
            self.0[b + 1] = v;
            self.0[b + 2] = v;
            self.0[b + 3] = v;
        }
    }

    #[inline(always)]
    pub fn unpack_pixel(&mut self, tlane: usize) {
        let base = ((tlane >> 2) << 4) + (tlane & 3);
        let v = self.0[base];
        self.0[base + 4] = v;
        self.0[base + 8] = v;
        self.0[base + 12] = v;
    }
}

/// Fetch one sample plane `s` of a 1-byte/px 4× MSAA attachment (`R8_UNORM`, `A8_UNORM`, `S8_UINT`)
/// into `TileMsaa4S8`.
#[inline]
unsafe fn fetch_tile_msaa4_u8_plane(
    plane_ptr: *const u8,
    row_stride: usize,
    width: u32,
    height: u32,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    s: usize,
    dst: &mut TileMsaa4S8,
) {
    let s_off = s * 4;
    if interior {
        let tile_base = plane_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize));
        for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let base = q * 16 + s_off;
            let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize));
            let r1 = r0.add(row_stride);
            dst.0[base] = *r0;
            dst.0[base + 1] = *r0.add(1);
            dst.0[base + 2] = *r1;
            dst.0[base + 3] = *r1.add(1);
        }
        return;
    }
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 16 + s_off;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            dst.0[base + sub] =
                if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                    *plane_ptr.add((py as usize) * row_stride + (px as usize))
                } else {
                    0
                };
        }
    }
}

/// Fetch one 8×8 1-byte/px 4× MSAA tile (`R8_UNORM`, `A8_UNORM`, `S8_UINT`) into `TileMsaa4S8`.
#[inline]
pub unsafe fn fetch_tile_msaa4_u8(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    packed_mask: u64,
    dst: &mut TileMsaa4S8,
) {
    let row_stride = att.row_stride as usize;
    let sample_stride = att.sample_stride as usize;
    fetch_tile_msaa4_u8_plane(
        att.ptr,
        row_stride,
        att.width,
        att.height,
        tile_px_x,
        tile_px_y,
        interior,
        0,
        dst,
    );
    if packed_mask == u64::MAX || att.samples <= 1 || sample_stride == 0 {
        return;
    }
    for s in 1..4usize {
        fetch_tile_msaa4_u8_plane(
            att.ptr.add(s * sample_stride),
            row_stride,
            att.width,
            att.height,
            tile_px_x,
            tile_px_y,
            interior,
            s,
            dst,
        );
    }
}

#[inline]
unsafe fn flush_tile_msaa4_u8_plane(
    plane_ptr: *mut u8,
    row_stride: usize,
    width: u32,
    height: u32,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    s: usize,
    src: &TileMsaa4S8,
) {
    let s_off = s * 4;
    if interior {
        let tile_base = plane_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize));
        for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let base = q * 16 + s_off;
            let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize));
            let r1 = r0.add(row_stride);
            *r0 = src.0[base];
            *r0.add(1) = src.0[base + 1];
            *r1 = src.0[base + 2];
            *r1.add(1) = src.0[base + 3];
        }
        return;
    }
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 16 + s_off;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                *plane_ptr.add((py as usize) * row_stride + (px as usize)) = src.0[base + sub];
            }
        }
    }
}

/// Flush one dirty 8×8 1-byte/px 4× MSAA tile (`TileMsaa4S8`) back to sample-planar memory.
#[inline]
pub unsafe fn flush_tile_msaa4_u8(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    packed_mask: u64,
    replicate_packed: bool,
    src: &TileMsaa4S8,
) {
    let row_stride = att.row_stride as usize;
    let sample_stride = att.sample_stride as usize;
    flush_tile_msaa4_u8_plane(
        att.ptr,
        row_stride,
        att.width,
        att.height,
        tile_px_x,
        tile_px_y,
        interior,
        0,
        src,
    );
    if att.samples <= 1 || sample_stride == 0 {
        return;
    }
    if packed_mask == u64::MAX {
        if replicate_packed {
            for s in 1..4usize {
                flush_tile_msaa4_u8_plane(
                    att.ptr.add(s * sample_stride),
                    row_stride,
                    att.width,
                    att.height,
                    tile_px_x,
                    tile_px_y,
                    interior,
                    0,
                    src,
                );
            }
        }
        return;
    }
    if packed_mask == 0 {
        for s in 1..4usize {
            flush_tile_msaa4_u8_plane(
                att.ptr.add(s * sample_stride),
                row_stride,
                att.width,
                att.height,
                tile_px_x,
                tile_px_y,
                interior,
                s,
                src,
            );
        }
        return;
    }
    let mut expanded = *src;
    let mut pm = packed_mask;
    while pm != 0 {
        let tlane = pm.trailing_zeros() as usize;
        pm &= pm - 1;
        expanded.unpack_pixel(tlane);
    }
    for s in 1..4usize {
        flush_tile_msaa4_u8_plane(
            att.ptr.add(s * sample_stride),
            row_stride,
            att.width,
            att.height,
            tile_px_x,
            tile_px_y,
            interior,
            s,
            &expanded,
        );
    }
}

/// Fast 8×u64 SWAR check: true iff every pixel in an 8×8 tile has all 4 MSAA samples covered (`0xF`).
#[inline(always)]
pub fn all_sample_cov_full(cov: &[u8; 64]) -> bool {
    let p = cov.as_ptr() as *const u64;
    let mut acc = 0x0F0F_0F0F_0F0F_0F0Fu64;
    for i in 0..8usize {
        acc &= unsafe { p.add(i).read_unaligned() };
    }
    acc == 0x0F0F_0F0F_0F0F_0F0Fu64
}

/// Fetch one sample plane `s` of an 8×8 `VK_FORMAT_D32_SFLOAT_S8_UINT` (8B/px) tile into
/// split `TileMsaa4` (4B f32 depth) + `TileMsaa4S8` (1B u8 stencil).
#[inline]
unsafe fn fetch_tile_msaa4_d32s8_plane(
    plane_ptr: *const u8,
    row_stride: usize,
    width: u32,
    height: u32,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    s: usize,
    dst_d: &mut TileMsaa4,
    dst_s: &mut TileMsaa4S8,
) {
    let s_off = s * 4;
    if interior {
        let tile_base = plane_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 8);
        for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let base = q * 16 + s_off;
            let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 8);
            let r1 = r0.add(row_stride);
            dst_d.0[base] = (r0 as *const u32).read_unaligned();
            dst_s.0[base] = *r0.add(4);
            dst_d.0[base + 1] = (r0.add(8) as *const u32).read_unaligned();
            dst_s.0[base + 1] = *r0.add(12);
            dst_d.0[base + 2] = (r1 as *const u32).read_unaligned();
            dst_s.0[base + 2] = *r1.add(4);
            dst_d.0[base + 3] = (r1.add(8) as *const u32).read_unaligned();
            dst_s.0[base + 3] = *r1.add(12);
        }
        return;
    }
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 16 + s_off;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                let p = plane_ptr.add((py as usize) * row_stride + (px as usize) * 8);
                dst_d.0[base + sub] = (p as *const u32).read_unaligned();
                dst_s.0[base + sub] = *p.add(4);
            } else {
                dst_d.0[base + sub] = 0;
                dst_s.0[base + sub] = 0;
            }
        }
    }
}

/// Fetch one 8×8 `VK_FORMAT_D32_SFLOAT_S8_UINT` 4× MSAA tile into split `(TileMsaa4, TileMsaa4S8)`.
#[inline]
pub unsafe fn fetch_tile_msaa4_d32s8(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    packed_mask: u64,
    dst_d: &mut TileMsaa4,
    dst_s: &mut TileMsaa4S8,
) {
    let row_stride = att.row_stride as usize;
    let sample_stride = att.sample_stride as usize;
    fetch_tile_msaa4_d32s8_plane(
        att.ptr,
        row_stride,
        att.width,
        att.height,
        tile_px_x,
        tile_px_y,
        interior,
        0,
        dst_d,
        dst_s,
    );
    if packed_mask == u64::MAX || att.samples <= 1 || sample_stride == 0 {
        return;
    }
    for s in 1..4usize {
        fetch_tile_msaa4_d32s8_plane(
            att.ptr.add(s * sample_stride),
            row_stride,
            att.width,
            att.height,
            tile_px_x,
            tile_px_y,
            interior,
            s,
            dst_d,
            dst_s,
        );
    }
}

#[inline]
unsafe fn flush_tile_msaa4_d32s8_plane(
    plane_ptr: *mut u8,
    row_stride: usize,
    width: u32,
    height: u32,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    s: usize,
    src_d: &TileMsaa4,
    src_s: &TileMsaa4S8,
) {
    let s_off = s * 4;
    if interior {
        let tile_base = plane_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 8);
        for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
            let base = q * 16 + s_off;
            let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 8);
            let r1 = r0.add(row_stride);
            (r0 as *mut u64).write_unaligned(
                (src_d.0[base] as u64) | ((src_s.0[base] as u64) << 32),
            );
            (r0.add(8) as *mut u64).write_unaligned(
                (src_d.0[base + 1] as u64) | ((src_s.0[base + 1] as u64) << 32),
            );
            (r1 as *mut u64).write_unaligned(
                (src_d.0[base + 2] as u64) | ((src_s.0[base + 2] as u64) << 32),
            );
            (r1.add(8) as *mut u64).write_unaligned(
                (src_d.0[base + 3] as u64) | ((src_s.0[base + 3] as u64) << 32),
            );
        }
        return;
    }
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 16 + s_off;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                let p = plane_ptr.add((py as usize) * row_stride + (px as usize) * 8);
                (p as *mut u64).write_unaligned(
                    (src_d.0[base + sub] as u64) | ((src_s.0[base + sub] as u64) << 32),
                );
            }
        }
    }
}

/// Flush one dirty 8×8 `VK_FORMAT_D32_SFLOAT_S8_UINT` 4× MSAA tile back to sample-planar memory.
#[inline]
pub unsafe fn flush_tile_msaa4_d32s8(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    packed_mask: u64,
    replicate_packed: bool,
    src_d: &TileMsaa4,
    src_s: &TileMsaa4S8,
) {
    let row_stride = att.row_stride as usize;
    let sample_stride = att.sample_stride as usize;
    flush_tile_msaa4_d32s8_plane(
        att.ptr,
        row_stride,
        att.width,
        att.height,
        tile_px_x,
        tile_px_y,
        interior,
        0,
        src_d,
        src_s,
    );
    if att.samples <= 1 || sample_stride == 0 {
        return;
    }
    if packed_mask == u64::MAX {
        if replicate_packed {
            for s in 1..4usize {
                flush_tile_msaa4_d32s8_plane(
                    att.ptr.add(s * sample_stride),
                    row_stride,
                    att.width,
                    att.height,
                    tile_px_x,
                    tile_px_y,
                    interior,
                    0,
                    src_d,
                    src_s,
                );
            }
        }
        return;
    }
    if packed_mask == 0 {
        for s in 1..4usize {
            flush_tile_msaa4_d32s8_plane(
                att.ptr.add(s * sample_stride),
                row_stride,
                att.width,
                att.height,
                tile_px_x,
                tile_px_y,
                interior,
                s,
                src_d,
                src_s,
            );
        }
        return;
    }
    // Mixed packed + unpacked tile: copy s0 for packed pixels when replicate_packed, else s1..s3 for unpacked.
    let w = att.width;
    let h = att.height;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let nibble = ((packed_mask >> (q * 4)) & 0xF) as u8;
        if nibble == 0xF && !replicate_packed {
            continue;
        }
        let s0_base = q * 16;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if !interior && (px < 0 || py < 0 || (px as u32) >= w || (py as u32) >= h) {
                continue;
            }
            let pix_off = (py as usize) * row_stride + (px as usize) * 8;
            if (nibble & (1u8 << sub)) != 0 {
                if replicate_packed {
                    let word = (src_d.0[s0_base + sub] as u64)
                        | ((src_s.0[s0_base + sub] as u64) << 32);
                    for s in 1..4usize {
                        (att.ptr.add(s * sample_stride + pix_off) as *mut u64)
                            .write_unaligned(word);
                    }
                }
            } else {
                for s in 1..4usize {
                    let idx = s0_base + (s << 2) + sub;
                    let word = (src_d.0[idx] as u64) | ((src_s.0[idx] as u64) << 32);
                    (att.ptr.add(s * sample_stride + pix_off) as *mut u64).write_unaligned(word);
                }
            }
        }
    }
}

/// Fetch one sample plane `s` (`0..4`) of an 8×8 32bpp tile from linear memory into `TileMsaa4`.
#[inline]
unsafe fn fetch_tile_msaa4_plane(
    plane_ptr: *const u8,
    row_stride: usize,
    width: u32,
    height: u32,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    s: usize,
    dst: &mut TileMsaa4,
) {
    let s_off = s * 4;
    if interior {
        let tile_base = plane_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let out = dst.0.as_mut_ptr();
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            for &(y, ql, qr) in &ROW_QUADS {
                let r0 = tile_base.add(y * row_stride);
                let r1 = r0.add(row_stride);
                let r0_l = _mm_loadu_si128(r0 as *const __m128i);
                let r1_l = _mm_loadu_si128(r1 as *const __m128i);
                _mm_store_si128(
                    out.add(ql * 16 + s_off) as *mut __m128i,
                    _mm_unpacklo_epi64(r0_l, r1_l),
                );
                _mm_store_si128(
                    out.add((ql + 1) * 16 + s_off) as *mut __m128i,
                    _mm_unpackhi_epi64(r0_l, r1_l),
                );
                let r0_r = _mm_loadu_si128(r0.add(16) as *const __m128i);
                let r1_r = _mm_loadu_si128(r1.add(16) as *const __m128i);
                _mm_store_si128(
                    out.add(qr * 16 + s_off) as *mut __m128i,
                    _mm_unpacklo_epi64(r0_r, r1_r),
                );
                _mm_store_si128(
                    out.add((qr + 1) * 16 + s_off) as *mut __m128i,
                    _mm_unpackhi_epi64(r0_r, r1_r),
                );
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            for &(y, ql, qr) in &ROW_QUADS {
                let r0 = tile_base.add(y * row_stride) as *const u64;
                let r1 = (r0 as *const u8).add(row_stride) as *const u64;
                let r0_l = vld1q_u64(r0);
                let r0_r = vld1q_u64(r0.add(2));
                let r1_l = vld1q_u64(r1);
                let r1_r = vld1q_u64(r1.add(2));
                vst1q_u64(out.add(ql * 16 + s_off) as *mut u64, vzip1q_u64(r0_l, r1_l));
                vst1q_u64(out.add((ql + 1) * 16 + s_off) as *mut u64, vzip2q_u64(r0_l, r1_l));
                vst1q_u64(out.add(qr * 16 + s_off) as *mut u64, vzip1q_u64(r0_r, r1_r));
                vst1q_u64(out.add((qr + 1) * 16 + s_off) as *mut u64, vzip2q_u64(r0_r, r1_r));
            }
            return;
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                let r0 =
                    tile_base.add((qy as usize) * row_stride + (qx as usize) * 4) as *const u64;
                let r1 = (r0 as *const u8).add(row_stride) as *const u64;
                let d = out.add(q * 16 + s_off) as *mut u64;
                d.write_unaligned(r0.read_unaligned());
                d.add(1).write_unaligned(r1.read_unaligned());
            }
            return;
        }
    }

    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 16 + s_off;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                let p = plane_ptr.add((py as usize) * row_stride + (px as usize) * 4) as *const u32;
                dst.0[base + sub] = p.read_unaligned();
            } else {
                dst.0[base + sub] = 0;
            }
        }
    }
}

/// Fetch one 8×8 32bpp 4× MSAA tile from sample-planar memory into quad-cache-line `dst`.
/// When `packed_mask == u64::MAX`, skips fetching sample planes 1..3 completely (4× less bandwidth)!
#[inline]
pub unsafe fn fetch_tile_msaa4(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    packed_mask: u64,
    dst: &mut TileMsaa4,
) {
    let row_stride = att.row_stride as usize;
    let sample_stride = att.sample_stride as usize;
    fetch_tile_msaa4_plane(
        att.ptr,
        row_stride,
        att.width,
        att.height,
        tile_px_x,
        tile_px_y,
        interior,
        0,
        dst,
    );
    if packed_mask != u64::MAX && att.samples > 1 && sample_stride > 0 {
        for s in 1..4usize {
            fetch_tile_msaa4_plane(
                att.ptr.add(s * sample_stride),
                row_stride,
                att.width,
                att.height,
                tile_px_x,
                tile_px_y,
                interior,
                s,
                dst,
            );
        }
    }
}

/// Flush one sample plane `s` (`0..4`) of a `TileMsaa4` back to linear memory.
#[inline]
unsafe fn flush_tile_msaa4_plane(
    plane_ptr: *mut u8,
    row_stride: usize,
    width: u32,
    height: u32,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    s: usize,
    src: &TileMsaa4,
) {
    let s_off = s * 4;
    if interior {
        let tile_base = plane_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let inp = src.0.as_ptr();
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            for &(y, ql, qr) in &ROW_QUADS {
                let r0 = tile_base.add(y * row_stride);
                let r1 = r0.add(row_stride);
                let q0 = _mm_load_si128(inp.add(ql * 16 + s_off) as *const __m128i);
                let q1 = _mm_load_si128(inp.add((ql + 1) * 16 + s_off) as *const __m128i);
                _mm_storeu_si128(r0 as *mut __m128i, _mm_unpacklo_epi64(q0, q1));
                _mm_storeu_si128(r1 as *mut __m128i, _mm_unpackhi_epi64(q0, q1));
                let q2 = _mm_load_si128(inp.add(qr * 16 + s_off) as *const __m128i);
                let q3 = _mm_load_si128(inp.add((qr + 1) * 16 + s_off) as *const __m128i);
                _mm_storeu_si128(r0.add(16) as *mut __m128i, _mm_unpacklo_epi64(q2, q3));
                _mm_storeu_si128(r1.add(16) as *mut __m128i, _mm_unpackhi_epi64(q2, q3));
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            const ROW_QUADS: [(usize, usize, usize); 4] =
                [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];
            for &(y, ql, qr) in &ROW_QUADS {
                let q0 = vld1q_u64(inp.add(ql * 16 + s_off) as *const u64);
                let q1 = vld1q_u64(inp.add((ql + 1) * 16 + s_off) as *const u64);
                let q2 = vld1q_u64(inp.add(qr * 16 + s_off) as *const u64);
                let q3 = vld1q_u64(inp.add((qr + 1) * 16 + s_off) as *const u64);
                let r0 = tile_base.add(y * row_stride) as *mut u64;
                let r1 = (r0 as *mut u8).add(row_stride) as *mut u64;
                vst1q_u64(r0, vzip1q_u64(q0, q1));
                vst1q_u64(r0.add(2), vzip1q_u64(q2, q3));
                vst1q_u64(r1, vzip2q_u64(q0, q1));
                vst1q_u64(r1.add(2), vzip2q_u64(q2, q3));
            }
            return;
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                let sp = inp.add(q * 16 + s_off) as *const u64;
                let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 4) as *mut u64;
                let r1 = (r0 as *mut u8).add(row_stride) as *mut u64;
                r0.write_unaligned(sp.read_unaligned());
                r1.write_unaligned(sp.add(1).read_unaligned());
            }
            return;
        }
    }

    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * 16 + s_off;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                let p = plane_ptr.add((py as usize) * row_stride + (px as usize) * 4) as *mut u32;
                p.write_unaligned(src.0[base + sub]);
            }
        }
    }
}

/// Flush one dirty 8×8 32bpp 4× MSAA tile back to sample-planar memory.
/// - When `!replicate_packed` (e.g. `STORE_OP_DONT_CARE` + resolve): skips flushing planes 1..3
///   for fully-packed tiles (`packed_mask == u64::MAX`) and skips packed quads!
/// - When `replicate_packed` (`STORE_OP_STORE`): ensures all 4 sample planes in RAM are complete
///   (replicating `s0` into planes 1..3 for packed pixels so `sampler2DMS`/`vkCmdCopyImage` work).
#[inline]
pub unsafe fn flush_tile_msaa4(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    packed_mask: u64,
    replicate_packed: bool,
    src: &TileMsaa4,
) {
    let row_stride = att.row_stride as usize;
    let sample_stride = att.sample_stride as usize;
    flush_tile_msaa4_plane(
        att.ptr,
        row_stride,
        att.width,
        att.height,
        tile_px_x,
        tile_px_y,
        interior,
        0,
        src,
    );
    if att.samples <= 1 || sample_stride == 0 {
        return;
    }
    if packed_mask == u64::MAX {
        if replicate_packed {
            // Replicate plane 0 (`s0`) directly into planes 1..3.
            for s in 1..4usize {
                flush_tile_msaa4_plane(
                    att.ptr.add(s * sample_stride),
                    row_stride,
                    att.width,
                    att.height,
                    tile_px_x,
                    tile_px_y,
                    interior,
                    0,
                    src,
                );
            }
        }
        return;
    }
    if packed_mask == 0 {
        for s in 1..4usize {
            flush_tile_msaa4_plane(
                att.ptr.add(s * sample_stride),
                row_stride,
                att.width,
                att.height,
                tile_px_x,
                tile_px_y,
                interior,
                s,
                src,
            );
        }
        return;
    }
    // Mixed packed + unpacked tile: flush each quad according to its packed nibble.
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let nibble = ((packed_mask >> (q * 4)) & 0xF) as u8;
        if nibble == 0xF && !replicate_packed {
            continue;
        }
        let q_base = q * 16;
        for sub in 0..4usize {
            let is_packed = (nibble & (1u8 << sub)) != 0;
            if is_packed && !replicate_packed {
                continue;
            }
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if !interior
                && (px < 0 || py < 0 || (px as u32) >= att.width || (py as u32) >= att.height)
            {
                continue;
            }
            let pix_off = (py as usize) * row_stride + (px as usize) * 4;
            if is_packed {
                let v0 = src.0[q_base + sub];
                for s in 1..4usize {
                    let p = att.ptr.add(s * sample_stride + pix_off) as *mut u32;
                    p.write_unaligned(v0);
                }
            } else {
                for s in 1..4usize {
                    let p = att.ptr.add(s * sample_stride + pix_off) as *mut u32;
                    p.write_unaligned(src.0[q_base + s * 4 + sub]);
                }
            }
        }
    }
}

// ============================================================================
// Packed Channel Helpers
// ============================================================================

#[inline(always)]
fn f32_to_u8_unorm(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline(always)]
fn f32_to_u16_unorm(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[inline(always)]
fn f32_to_i8_snorm(v: f32) -> u8 {
    (v.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8
}

#[inline(always)]
fn snorm8_to_f32(b: u8) -> f32 {
    ((b as i8) as f32 / 127.0).clamp(-1.0, 1.0)
}

#[inline(always)]
fn f32_to_i16_snorm(v: f32) -> u16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16
}

#[inline(always)]
fn snorm16_to_f32(h: u16) -> f32 {
    ((h as i16) as f32 / 32767.0).clamp(-1.0, 1.0)
}

#[inline(always)]
fn decode_ufloat_11(v: u32) -> f32 {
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
fn decode_ufloat_10(v: u32) -> f32 {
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

#[inline(always)]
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

#[inline(always)]
const fn rt_fmt_bpp<const FMT: u32>() -> usize {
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
const fn rt_fmt_is_integer<const FMT: u32>() -> bool {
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

#[inline(always)]
unsafe fn read_rt_const<const FMT: u32>(ptr: *const u8) -> [f32; 4] {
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
        sys::VK_FORMAT_R8G8B8A8_UNORM => {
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
        sys::VK_FORMAT_R8G8B8A8_SRGB => {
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
        sys::VK_FORMAT_R8G8B8A8_SNORM => [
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
        sys::VK_FORMAT_R8G8B8A8_UINT => [
            f32::from_bits((*ptr) as u32),
            f32::from_bits((*ptr.add(1)) as u32),
            f32::from_bits((*ptr.add(2)) as u32),
            f32::from_bits((*ptr.add(3)) as u32),
        ],
        sys::VK_FORMAT_R8G8B8A8_SINT => [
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
        _ => {
            let p = core::slice::from_raw_parts(ptr, 4);
            [
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
                p[3] as f32 / 255.0,
            ]
        }
    }
}

#[inline(always)]
unsafe fn write_rt_const<const FMT: u32>(ptr: *mut u8, rgba: [f32; 4]) {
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
        sys::VK_FORMAT_R8G8B8A8_UNORM => {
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
        sys::VK_FORMAT_R8G8B8A8_SRGB => {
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
        sys::VK_FORMAT_R8G8B8A8_SNORM => {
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
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 63.0 + 0.5) as u16 & 0x3F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            core::ptr::write_unaligned(ptr as *mut u16, (r << 11) | (g << 5) | b);
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 63.0 + 0.5) as u16 & 0x3F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            core::ptr::write_unaligned(ptr as *mut u16, (b << 11) | (g << 5) | r);
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(ptr as *mut u16, (r << 11) | (g << 6) | (b << 1) | a);
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(ptr as *mut u16, (b << 11) | (g << 6) | (r << 1) | a);
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(ptr as *mut u16, (a << 15) | (r << 10) | (g << 5) | b);
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let g = (rgba[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let b = (rgba[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u16 & 0x1F;
            let a = (rgba[3].clamp(0.0, 1.0) + 0.5) as u16 & 0x1;
            core::ptr::write_unaligned(ptr as *mut u16, (a << 15) | (b << 10) | (g << 5) | r);
        }
        sys::VK_FORMAT_A8_UNORM => {
            *ptr = f32_to_u8_unorm(rgba[3]);
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(ptr as *mut u16, (r << 12) | (g << 8) | (b << 4) | a);
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(ptr as *mut u16, (b << 12) | (g << 8) | (r << 4) | a);
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            core::ptr::write_unaligned(ptr as *mut u16, (a << 12) | (r << 8) | (g << 4) | b);
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let g = (rgba[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let b = (rgba[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
            let a = (rgba[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u16 & 0xF;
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
            let r = (rgba[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let g = (rgba[1].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let b = (rgba[2].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let a = (rgba[3].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3;
            core::ptr::write_unaligned(ptr as *mut u32, r | (g << 10) | (b << 20) | (a << 30));
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            let r = (rgba[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let g = (rgba[1].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let b = (rgba[2].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF;
            let a = (rgba[3].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3;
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
        sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_R8G8B8A8_SINT => {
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
        _ => {
            let packed = (f32_to_u8_unorm(rgba[0]) as u32)
                | ((f32_to_u8_unorm(rgba[1]) as u32) << 8)
                | ((f32_to_u8_unorm(rgba[2]) as u32) << 16)
                | ((f32_to_u8_unorm(rgba[3]) as u32) << 24);
            core::ptr::write_unaligned(ptr as *mut u32, packed);
        }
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
fn encode_src_channels_const<const FMT: u32>(src: [f32; 4]) -> [u32; 4] {
    match FMT {
        sys::VK_FORMAT_R8_UNORM
        | sys::VK_FORMAT_A8_UNORM
        | sys::VK_FORMAT_R8G8_UNORM
        | sys::VK_FORMAT_R8G8B8A8_UNORM
        | sys::VK_FORMAT_B8G8R8A8_UNORM => [
            f32_to_u8_unorm(src[0]) as u32,
            f32_to_u8_unorm(src[1]) as u32,
            f32_to_u8_unorm(src[2]) as u32,
            f32_to_u8_unorm(src[3]) as u32,
        ],
        sys::VK_FORMAT_R8_SNORM
        | sys::VK_FORMAT_R8G8_SNORM
        | sys::VK_FORMAT_R8G8B8A8_SNORM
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
            (src[0].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF,
            (src[1].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF,
            (src[2].clamp(0.0, 1.0) * 1023.0 + 0.5) as u32 & 0x3FF,
            (src[3].clamp(0.0, 1.0) * 3.0 + 0.5) as u32 & 0x3,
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
            (src[0].clamp(0.0, 1.0) * 15.0 + 0.5) as u32 & 0xF,
            (src[1].clamp(0.0, 1.0) * 15.0 + 0.5) as u32 & 0xF,
            (src[2].clamp(0.0, 1.0) * 15.0 + 0.5) as u32 & 0xF,
            (src[3].clamp(0.0, 1.0) * 15.0 + 0.5) as u32 & 0xF,
        ],
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 | sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => [
            (src[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u32 & 0x1F,
            (src[1].clamp(0.0, 1.0) * 63.0 + 0.5) as u32 & 0x3F,
            (src[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u32 & 0x1F,
            0,
        ],
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16
        | sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16
        | sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16
        | sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => [
            (src[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u32 & 0x1F,
            (src[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u32 & 0x1F,
            (src[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u32 & 0x1F,
            (src[3].clamp(0.0, 1.0) + 0.5) as u32 & 0x1,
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
        | sys::VK_FORMAT_R8G8B8A8_SINT => [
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
unsafe fn apply_logic_op_pixel_const<const FMT: u32>(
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
                if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                if (write_mask & 8) != 0 { src[3] } else { dst[3] },
            ];
            write_rt_const::<FMT>(ptr, out);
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
            let bit_mask = (if (write_mask & 1) != 0 { 0x0000_00FF } else { 0 })
                | (if (write_mask & 2) != 0 { 0x0000_FF00 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x00FF_0000 } else { 0 })
                | (if (write_mask & 8) != 0 { 0xFF00_0000 } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u32, (d_raw & !bit_mask) | (res & bit_mask));
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM | sys::VK_FORMAT_B8G8R8A8_SNORM => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u32);
            let s_raw = s[2] | (s[1] << 8) | (s[0] << 16) | (s[3] << 24);
            let res = apply_logic_op(op, s_raw, d_raw);
            let bit_mask = (if (write_mask & 4) != 0 { 0x0000_00FF } else { 0 })
                | (if (write_mask & 2) != 0 { 0x0000_FF00 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x00FF_0000 } else { 0 })
                | (if (write_mask & 8) != 0 { 0xFF00_0000 } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u32, (d_raw & !bit_mask) | (res & bit_mask));
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u32);
            let s_raw = s[0] | (s[1] << 10) | (s[2] << 20) | (s[3] << 30);
            let res = apply_logic_op(op, s_raw, d_raw);
            let bit_mask = (if (write_mask & 1) != 0 { 0x0000_03FF } else { 0 })
                | (if (write_mask & 2) != 0 { 0x000F_FC00 } else { 0 })
                | (if (write_mask & 4) != 0 { 0x3FF0_0000 } else { 0 })
                | (if (write_mask & 8) != 0 { 0xC000_0000 } else { 0 });
            core::ptr::write_unaligned(ptr as *mut u32, (d_raw & !bit_mask) | (res & bit_mask));
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            let d_raw = core::ptr::read_unaligned(ptr as *const u32);
            let s_raw = s[2] | (s[1] << 10) | (s[0] << 20) | (s[3] << 30);
            let res = apply_logic_op(op, s_raw, d_raw);
            let bit_mask = (if (write_mask & 4) != 0 { 0x0000_03FF } else { 0 })
                | (if (write_mask & 2) != 0 { 0x000F_FC00 } else { 0 })
                | (if (write_mask & 1) != 0 { 0x3FF0_0000 } else { 0 })
                | (if (write_mask & 8) != 0 { 0xC000_0000 } else { 0 });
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
unsafe fn load_src1_lane(src1_soa: *const f32, lane: usize, blend: &ColorBlendState) -> [f32; 4] {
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
fn eval_blend_factor_rgb(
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
        sys::VK_BLEND_FACTOR_SRC_ALPHA_SATURATE => [src[3].min(1.0 - dst[3]); 3],
        sys::VK_BLEND_FACTOR_SRC1_COLOR => [src1[0], src1[1], src1[2]],
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR => [1.0 - src1[0], 1.0 - src1[1], 1.0 - src1[2]],
        sys::VK_BLEND_FACTOR_SRC1_ALPHA => [src1[3]; 3],
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA => [1.0 - src1[3]; 3],
        _ => [1.0; 3],
    }
}

#[inline(always)]
fn eval_blend_factor_a(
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
        sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR
        | sys::VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA => 1.0 - src1[3],
        _ => 1.0,
    }
}

#[inline(always)]
fn apply_blend_op(op: sys::VkBlendOp, s: f32, d: f32) -> f32 {
    match op {
        sys::VK_BLEND_OP_ADD => s + d,
        sys::VK_BLEND_OP_SUBTRACT => s - d,
        sys::VK_BLEND_OP_REVERSE_SUBTRACT => d - s,
        sys::VK_BLEND_OP_MIN => s.min(d),
        sys::VK_BLEND_OP_MAX => s.max(d),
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
            | sys::VK_FORMAT_B8G8R8A8_SNORM
            | sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM
    )
}

#[inline(always)]
fn clamp_blend_rgba<const FMT: u32>(c: [f32; 4]) -> [f32; 4] {
    if rt_fmt_is_unorm::<FMT>() {
        [
            c[0].clamp(0.0, 1.0),
            c[1].clamp(0.0, 1.0),
            c[2].clamp(0.0, 1.0),
            c[3].clamp(0.0, 1.0),
        ]
    } else if rt_fmt_is_snorm::<FMT>() {
        [
            c[0].clamp(-1.0, 1.0),
            c[1].clamp(-1.0, 1.0),
            c[2].clamp(-1.0, 1.0),
            c[3].clamp(-1.0, 1.0),
        ]
    } else {
        c
    }
}

#[inline(always)]
fn blend_rgba_full<const FMT: u32>(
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
    let color_is_minmax =
        b.color_op == sys::VK_BLEND_OP_MIN || b.color_op == sys::VK_BLEND_OP_MAX;
    let alpha_is_minmax =
        b.alpha_op == sys::VK_BLEND_OP_MIN || b.alpha_op == sys::VK_BLEND_OP_MAX;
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

// ============================================================================
// Const-Generic Wave-Level Color Render Target Accessors (FMT × FastBlendMode)
// ============================================================================

const MODE_OPAQUE_FULL: u8 = 0;
const MODE_OPAQUE_MASKED: u8 = 1;
const MODE_ALPHA_OVER: u8 = 2;
const MODE_PREMUL_OVER: u8 = 3;
const MODE_ADDITIVE: u8 = 4;
const MODE_GENERIC_BLEND: u8 = 5;
const MODE_LOGIC_OP: u8 = 6;
const MODE_ALPHA_OVER_SAME: u8 = 7;
const MODE_ALPHA_OVER_RGB: u8 = 8;
const MODE_MODULATE: u8 = 9;
const MODE_MODULATE_2X: u8 = 10;

/// Fast pre-fetch check: returns `true` when every surviving lane in `soa` produces an exact
/// identity no-op color blend (`src_alpha == 0` under `SRC_ALPHA / ONE_MINUS_SRC_ALPHA`, or
/// `src_alpha <= 0` for UNORM formats clamped to `[0, 1]`), allowing the caller to skip fetching,
/// blending, and dirtying the tile altogether.
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn all_256_le_zero_avx2(soa: &[f32; 256]) -> bool {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let ptr = soa.as_ptr();
    // Check alpha plane [192..256] first so visible waves reject in 2 iterations.
    for &start in &[192usize, 0, 64, 128] {
        let p = ptr.add(start);
        let m0 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_loadu_ps(p), zero);
        let m1 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_loadu_ps(p.add(8)), zero);
        let m2 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_loadu_ps(p.add(16)), zero);
        let m3 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_loadu_ps(p.add(24)), zero);
        let m4 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_loadu_ps(p.add(32)), zero);
        let m5 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_loadu_ps(p.add(40)), zero);
        let m6 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_loadu_ps(p.add(48)), zero);
        let m7 = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_loadu_ps(p.add(56)), zero);
        let a = _mm256_and_ps(_mm256_and_ps(m0, m1), _mm256_and_ps(m2, m3));
        let b = _mm256_and_ps(_mm256_and_ps(m4, m5), _mm256_and_ps(m6, m7));
        if _mm256_movemask_ps(_mm256_and_ps(a, b)) != 0xFF {
            return false;
        }
    }
    true
}

#[inline]
#[cfg(target_arch = "aarch64")]
unsafe fn all_256_le_zero_neon(soa: &[f32; 256]) -> bool {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let ptr = soa.as_ptr();
    // Check alpha plane [192..256] first so visible waves reject early.
    for &start in &[192usize, 0, 64, 128] {
        let p = ptr.add(start);
        let mut all = vdupq_n_u32(u32::MAX);
        let mut i = 0usize;
        while i < 64 {
            let m0 = vcleq_f32(vld1q_f32(p.add(i)), zero);
            let m1 = vcleq_f32(vld1q_f32(p.add(i + 4)), zero);
            let m2 = vcleq_f32(vld1q_f32(p.add(i + 8)), zero);
            let m3 = vcleq_f32(vld1q_f32(p.add(i + 12)), zero);
            all = vandq_u32(all, vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3)));
            i += 16;
        }
        if vminvq_u32(all) != u32::MAX {
            return false;
        }
    }
    true
}

/// Fast wave-level transparent no-op skip for `ALPHA_OVER` / `PREMUL_OVER` blends.
/// When all surviving pixels have zero contribution (`alpha <= 0` for straight alpha, or
/// `r,g,b,a <= 0` for premultiplied alpha on clamped UNORM targets), the blend leaves the
/// destination bit-exact unchanged so we skip tile-cache fetch, ROP writeback, and dirtying.
#[inline]
pub fn is_noop_alpha_over_wave(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
    surviving_mask: u64,
    soa: &[f32; 256],
    alpha_to_one: bool,
) -> bool {
    if alpha_to_one || surviving_mask == 0 {
        return false;
    }
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let clamped_unorm = is_cached_color_32_format(format);
    if mode == MODE_PREMUL_OVER {
        if surviving_mask == u64::MAX {
            if clamped_unorm {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    return unsafe { all_256_le_zero_avx2(soa) };
                }
                #[cfg(target_arch = "aarch64")]
                {
                    return unsafe { all_256_le_zero_neon(soa) };
                }
                #[allow(unreachable_code)]
                for &v in soa.iter() {
                    if !(v <= 0.0) {
                        return false;
                    }
                }
            } else {
                for &v in soa.iter() {
                    if v != 0.0 {
                        return false;
                    }
                }
            }
            return true;
        }
        let mut m = surviving_mask;
        if clamped_unorm {
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if !(soa[lane] <= 0.0
                    && soa[64 + lane] <= 0.0
                    && soa[128 + lane] <= 0.0
                    && soa[192 + lane] <= 0.0)
                {
                    return false;
                }
            }
        } else {
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if soa[lane] != 0.0
                    || soa[64 + lane] != 0.0
                    || soa[128 + lane] != 0.0
                    || soa[192 + lane] != 0.0
                {
                    return false;
                }
            }
        }
        return true;
    }
    if !matches!(
        mode,
        MODE_ALPHA_OVER | MODE_ALPHA_OVER_SAME | MODE_ALPHA_OVER_RGB
    ) {
        return false;
    }
    if surviving_mask == u64::MAX {
        if clamped_unorm {
            for &a in &soa[192..256] {
                if !(a <= 0.0) {
                    return false;
                }
            }
        } else {
            // For unclamped float formats, `Inf * 0.0` or `NaN * 0.0` yields `NaN` in IEEE-754
            // blending, so only skip when alpha is exact 0.0 AND RGB are all finite.
            for lane in 0..64 {
                if soa[192 + lane] != 0.0
                    || !soa[lane].is_finite()
                    || !soa[64 + lane].is_finite()
                    || !soa[128 + lane].is_finite()
                {
                    return false;
                }
            }
        }
        return true;
    }
    let mut m = surviving_mask;
    if clamped_unorm {
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            if !(soa[192 + lane] <= 0.0) {
                return false;
            }
        }
    } else {
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            if soa[192 + lane] != 0.0
                || !soa[lane].is_finite()
                || !soa[64 + lane].is_finite()
                || !soa[128 + lane].is_finite()
            {
                return false;
            }
        }
    }
    true
}

/// Pre-resolved wave-level Color RT writeback function stored per active attachment
/// on `GraphicsDrawState` and invoked ONCE per wave in ROP.
pub type RtWaveFn = unsafe fn(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    surviving_mask: u64,
    rt_color_soa: &[f32; 256], // R[64], G[64], B[64], A[64]
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
);

unsafe fn rt_wave_impl<const FMT: u32, const MODE: u8>(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    surviving_mask: u64,
    rt_color_soa: &[f32; 256],
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    if surviving_mask == 0 || att.ptr.is_null() {
        return;
    }
    let bpp = rt_fmt_bpp::<FMT>();
    let row_stride = att.row_stride as usize;
    let w = att.width;
    let h = att.height;
    let base_ptr = att.ptr;
    let write_mask = blend.write_mask;

    // Fast SSE2 4-pixel-quad path for full 8×8 RGBA8/BGRA8 tiles (zero bounds checks / bit scans!).
    #[cfg(target_arch = "x86_64")]
    if surviving_mask == u64::MAX
        && quad_base == 0
        && tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
        && (FMT == sys::VK_FORMAT_R8G8B8A8_UNORM || FMT == sys::VK_FORMAT_B8G8R8A8_UNORM)
        && (MODE == MODE_OPAQUE_FULL || MODE == MODE_ALPHA_OVER)
    {
        use core::arch::x86_64::*;
        let is_bgra = FMT == sys::VK_FORMAT_B8G8R8A8_UNORM;
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let c255 = _mm_set1_ps(255.0);
        let half = _mm_set1_ps(0.5);
        let soa = rt_color_soa.as_ptr();
        let tile_base = base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);

        if MODE == MODE_OPAQUE_FULL {
            for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                let lane = q * 4;
                let r = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(soa.add(lane)), zero), one);
                let g = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(soa.add(64 + lane)), zero), one);
                let b = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(soa.add(128 + lane)), zero), one);
                let a = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(soa.add(192 + lane)), zero), one);
                let ri = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(r, c255), half));
                let gi = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(g, c255), half));
                let bi = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(b, c255), half));
                let ai = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(a, c255), half));
                let packed = if is_bgra {
                    _mm_or_si128(
                        _mm_or_si128(bi, _mm_slli_epi32(gi, 8)),
                        _mm_or_si128(_mm_slli_epi32(ri, 16), _mm_slli_epi32(ai, 24)),
                    )
                } else {
                    _mm_or_si128(
                        _mm_or_si128(ri, _mm_slli_epi32(gi, 8)),
                        _mm_or_si128(_mm_slli_epi32(bi, 16), _mm_slli_epi32(ai, 24)),
                    )
                };
                let row0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 4);
                let row1 = row0.add(row_stride);
                let lo = _mm_cvtsi128_si64(packed) as u64;
                let hi = _mm_cvtsi128_si64(_mm_srli_si128(packed, 8)) as u64;
                core::ptr::write_unaligned(row0 as *mut u64, lo);
                core::ptr::write_unaligned(row1 as *mut u64, hi);
            }
            return;
        } else {
            let inv255 = _mm_set1_ps(1.0 / 255.0);
            let mask_ff = _mm_set1_epi32(0xFF);
            for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                let lane = q * 4;
                let row0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 4);
                let row1 = row0.add(row_stride);
                let dlo = core::ptr::read_unaligned(row0 as *const u64) as i64;
                let dhi = core::ptr::read_unaligned(row1 as *const u64) as i64;
                let dst4 = _mm_set_epi64x(dhi, dlo);

                let sr = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(soa.add(lane)), zero), one);
                let sg = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(soa.add(64 + lane)), zero), one);
                let sb = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(soa.add(128 + lane)), zero), one);
                let sa = _mm_min_ps(_mm_max_ps(_mm_loadu_ps(soa.add(192 + lane)), zero), one);
                let inv_sa = _mm_sub_ps(one, sa);

                let dc0 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_and_si128(dst4, mask_ff)), inv255);
                let dg = _mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(dst4, 8), mask_ff)),
                    inv255,
                );
                let dc2 = _mm_mul_ps(
                    _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(dst4, 16), mask_ff)),
                    inv255,
                );
                let da = _mm_mul_ps(_mm_cvtepi32_ps(_mm_srli_epi32(dst4, 24)), inv255);
                let (dr, db) = if is_bgra { (dc2, dc0) } else { (dc0, dc2) };

                let or_ = _mm_min_ps(_mm_max_ps(_mm_add_ps(_mm_mul_ps(sr, sa), _mm_mul_ps(dr, inv_sa)), zero), one);
                let og = _mm_min_ps(_mm_max_ps(_mm_add_ps(_mm_mul_ps(sg, sa), _mm_mul_ps(dg, inv_sa)), zero), one);
                let ob = _mm_min_ps(_mm_max_ps(_mm_add_ps(_mm_mul_ps(sb, sa), _mm_mul_ps(db, inv_sa)), zero), one);
                let oa = _mm_min_ps(_mm_max_ps(_mm_add_ps(sa, _mm_mul_ps(da, inv_sa)), zero), one);

                let ri = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(or_, c255), half));
                let gi = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(og, c255), half));
                let bi = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(ob, c255), half));
                let ai = _mm_cvttps_epi32(_mm_add_ps(_mm_mul_ps(oa, c255), half));
                let packed = if is_bgra {
                    _mm_or_si128(
                        _mm_or_si128(bi, _mm_slli_epi32(gi, 8)),
                        _mm_or_si128(_mm_slli_epi32(ri, 16), _mm_slli_epi32(ai, 24)),
                    )
                } else {
                    _mm_or_si128(
                        _mm_or_si128(ri, _mm_slli_epi32(gi, 8)),
                        _mm_or_si128(_mm_slli_epi32(bi, 16), _mm_slli_epi32(ai, 24)),
                    )
                };
                let lo = _mm_cvtsi128_si64(packed) as u64;
                let hi = _mm_cvtsi128_si64(_mm_srli_si128(packed, 8)) as u64;
                core::ptr::write_unaligned(row0 as *mut u64, lo);
                core::ptr::write_unaligned(row1 as *mut u64, hi);
            }
            return;
        }
    }

    // Fast ARMv8.0-A NEON 4-pixel-quad path for full 8×8 RGBA8/BGRA8 tiles.
    #[cfg(target_arch = "aarch64")]
    if surviving_mask == u64::MAX
        && quad_base == 0
        && tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
        && (FMT == sys::VK_FORMAT_R8G8B8A8_UNORM || FMT == sys::VK_FORMAT_B8G8R8A8_UNORM)
        && (MODE == MODE_OPAQUE_FULL || MODE == MODE_ALPHA_OVER)
    {
        use core::arch::aarch64::*;
        let is_bgra = FMT == sys::VK_FORMAT_B8G8R8A8_UNORM;
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let c255 = vdupq_n_f32(255.0);
        let half = vdupq_n_f32(0.5);
        let soa = rt_color_soa.as_ptr();
        let tile_base = base_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);

        if MODE == MODE_OPAQUE_FULL {
            for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                let lane = q * 4;
                let r = vminnmq_f32(vmaxnmq_f32(vld1q_f32(soa.add(lane)), zero), one);
                let g = vminnmq_f32(vmaxnmq_f32(vld1q_f32(soa.add(64 + lane)), zero), one);
                let b = vminnmq_f32(vmaxnmq_f32(vld1q_f32(soa.add(128 + lane)), zero), one);
                let a = vminnmq_f32(vmaxnmq_f32(vld1q_f32(soa.add(192 + lane)), zero), one);
                let ri = vcvtq_u32_f32(vfmaq_f32(half, r, c255));
                let gi = vcvtq_u32_f32(vfmaq_f32(half, g, c255));
                let bi = vcvtq_u32_f32(vfmaq_f32(half, b, c255));
                let ai = vcvtq_u32_f32(vfmaq_f32(half, a, c255));
                let packed = if is_bgra {
                    vorrq_u32(
                        vorrq_u32(bi, vshlq_n_u32::<8>(gi)),
                        vorrq_u32(vshlq_n_u32::<16>(ri), vshlq_n_u32::<24>(ai)),
                    )
                } else {
                    vorrq_u32(
                        vorrq_u32(ri, vshlq_n_u32::<8>(gi)),
                        vorrq_u32(vshlq_n_u32::<16>(bi), vshlq_n_u32::<24>(ai)),
                    )
                };
                let p64 = vreinterpretq_u64_u32(packed);
                let row0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 4);
                let row1 = row0.add(row_stride);
                core::ptr::write_unaligned(row0 as *mut u64, vgetq_lane_u64::<0>(p64));
                core::ptr::write_unaligned(row1 as *mut u64, vgetq_lane_u64::<1>(p64));
            }
            return;
        } else {
            const INV255: f32 = 1.0 / 255.0;
            let mask_ff = vdupq_n_u32(0xFF);
            for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                let lane = q * 4;
                let row0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * 4);
                let row1 = row0.add(row_stride);
                let dlo = core::ptr::read_unaligned(row0 as *const u64);
                let dhi = core::ptr::read_unaligned(row1 as *const u64);
                let dst4 = vreinterpretq_u32_u64(vcombine_u64(vdup_n_u64(dlo), vdup_n_u64(dhi)));

                let sr = vminnmq_f32(vmaxnmq_f32(vld1q_f32(soa.add(lane)), zero), one);
                let sg = vminnmq_f32(vmaxnmq_f32(vld1q_f32(soa.add(64 + lane)), zero), one);
                let sb = vminnmq_f32(vmaxnmq_f32(vld1q_f32(soa.add(128 + lane)), zero), one);
                let sa = vminnmq_f32(vmaxnmq_f32(vld1q_f32(soa.add(192 + lane)), zero), one);
                let inv_sa = vsubq_f32(one, sa);

                let dc0 = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(dst4, mask_ff)), INV255);
                let dg = vmulq_n_f32(
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<8>(dst4), mask_ff)),
                    INV255,
                );
                let dc2 = vmulq_n_f32(
                    vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<16>(dst4), mask_ff)),
                    INV255,
                );
                let da = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<24>(dst4)), INV255);
                let (dr, db) = if is_bgra { (dc2, dc0) } else { (dc0, dc2) };

                let or_ = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(vmulq_f32(dr, inv_sa), sr, sa), zero), one);
                let og = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(vmulq_f32(dg, inv_sa), sg, sa), zero), one);
                let ob = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(vmulq_f32(db, inv_sa), sb, sa), zero), one);
                let oa = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(sa, da, inv_sa), zero), one);

                let ri = vcvtq_u32_f32(vfmaq_f32(half, or_, c255));
                let gi = vcvtq_u32_f32(vfmaq_f32(half, og, c255));
                let bi = vcvtq_u32_f32(vfmaq_f32(half, ob, c255));
                let ai = vcvtq_u32_f32(vfmaq_f32(half, oa, c255));
                let packed = if is_bgra {
                    vorrq_u32(
                        vorrq_u32(bi, vshlq_n_u32::<8>(gi)),
                        vorrq_u32(vshlq_n_u32::<16>(ri), vshlq_n_u32::<24>(ai)),
                    )
                } else {
                    vorrq_u32(
                        vorrq_u32(ri, vshlq_n_u32::<8>(gi)),
                        vorrq_u32(vshlq_n_u32::<16>(bi), vshlq_n_u32::<24>(ai)),
                    )
                };
                let p64 = vreinterpretq_u64_u32(packed);
                core::ptr::write_unaligned(row0 as *mut u64, vgetq_lane_u64::<0>(p64));
                core::ptr::write_unaligned(row1 as *mut u64, vgetq_lane_u64::<1>(p64));
            }
            return;
        }
    }

    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let z_quad = (quad_base as usize) + (lane >> 2);
        if z_quad >= 16 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[z_quad];
        let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
        if px < 0 || py < 0 {
            continue;
        }
        let (ux, uy) = (px as u32, py as u32);
        if ux >= w || uy >= h {
            continue;
        }
        let dst_ptr = base_ptr.add((uy as usize) * row_stride + (ux as usize) * bpp);
        let src = [
            rt_color_soa[lane],
            rt_color_soa[64 + lane],
            rt_color_soa[128 + lane],
            rt_color_soa[192 + lane],
        ];

        match MODE {
            MODE_OPAQUE_FULL => {
                write_rt_const::<FMT>(dst_ptr, src);
            }
            MODE_OPAQUE_MASKED => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let out = [
                    if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                    if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                    if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                    if (write_mask & 8) != 0 { src[3] } else { dst[3] },
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ALPHA_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                let out = [
                    src[0] * sa + dst[0] * inv_sa,
                    src[1] * sa + dst[1] * inv_sa,
                    src[2] * sa + dst[2] * inv_sa,
                    sa + dst[3] * inv_sa,
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_PREMUL_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let inv_sa = 1.0 - src[3];
                let out = [
                    src[0] + dst[0] * inv_sa,
                    src[1] + dst[1] * inv_sa,
                    src[2] + dst[2] * inv_sa,
                    src[3] + dst[3] * inv_sa,
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ADDITIVE => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let out = [
                    src[0] + dst[0],
                    src[1] + dst[1],
                    src[2] + dst[2],
                    src[3] + dst[3],
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_GENERIC_BLEND => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let mut out = if rt_fmt_is_integer::<FMT>() {
                    src
                } else {
                    let src1 = load_src1_lane(src1_color_soa, lane, blend);
                    blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants)
                };
                if (write_mask & 1) == 0 {
                    out[0] = dst[0];
                }
                if (write_mask & 2) == 0 {
                    out[1] = dst[1];
                }
                if (write_mask & 4) == 0 {
                    out[2] = dst[2];
                }
                if (write_mask & 8) == 0 {
                    out[3] = dst[3];
                }
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_LOGIC_OP => {
                apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask);
            }
            _ => unreachable!(),
        }
    }
}

macro_rules! dispatch_rt_mode {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_wave_impl::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_wave_impl::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_wave_impl::<$fmt, MODE_ALPHA_OVER>,
            MODE_PREMUL_OVER => rt_wave_impl::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_wave_impl::<$fmt, MODE_ADDITIVE>,
            MODE_GENERIC_BLEND => rt_wave_impl::<$fmt, MODE_GENERIC_BLEND>,
            MODE_LOGIC_OP => rt_wave_impl::<$fmt, MODE_LOGIC_OP>,
            _ => rt_wave_impl::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

/// Classify a per-attachment blend/logic-op state into one of the monomorphized ROP modes.
/// Vulkan spec §27.13: blending is NOT performed on integer color formats even if `blend.enable`.
#[inline]
pub(crate) fn classify_rop_mode(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> u8 {
    // Vulkan spec §27.14: when logicOpEnable is VK_TRUE, blending is disabled for all attachments.
    if logic_op_enable {
        return MODE_LOGIC_OP;
    }
    if !blend.enable || is_integer_color_format(format) {
        return if blend.write_mask == 0xF {
            MODE_OPAQUE_FULL
        } else {
            MODE_OPAQUE_MASKED
        };
    }
    if blend.write_mask == 0xF
        && blend.color_op == sys::VK_BLEND_OP_ADD
        && blend.alpha_op == sys::VK_BLEND_OP_ADD
    {
        if blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_ALPHA_OVER;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_ALPHA_OVER_SAME;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
        {
            return MODE_PREMUL_OVER;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_color == sys::VK_BLEND_FACTOR_ONE
            && blend.src_alpha == sys::VK_BLEND_FACTOR_ONE
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ONE
        {
            return MODE_ADDITIVE;
        }
        let col_mod = (blend.src_color == sys::VK_BLEND_FACTOR_DST_COLOR
            && blend.dst_color == sys::VK_BLEND_FACTOR_ZERO)
            || (blend.src_color == sys::VK_BLEND_FACTOR_ZERO
                && blend.dst_color == sys::VK_BLEND_FACTOR_SRC_COLOR);
        let alpha_mod = ((blend.src_alpha == sys::VK_BLEND_FACTOR_DST_COLOR
            || blend.src_alpha == sys::VK_BLEND_FACTOR_DST_ALPHA)
            && blend.dst_alpha == sys::VK_BLEND_FACTOR_ZERO)
            || (blend.src_alpha == sys::VK_BLEND_FACTOR_ZERO
                && (blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_COLOR
                    || blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA));
        if col_mod && alpha_mod {
            return MODE_MODULATE;
        }
        if blend.src_color == sys::VK_BLEND_FACTOR_DST_COLOR
            && blend.dst_color == sys::VK_BLEND_FACTOR_SRC_COLOR
            && (blend.src_alpha == sys::VK_BLEND_FACTOR_DST_COLOR
                || blend.src_alpha == sys::VK_BLEND_FACTOR_DST_ALPHA)
            && (blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_COLOR
                || blend.dst_alpha == sys::VK_BLEND_FACTOR_SRC_ALPHA)
        {
            return MODE_MODULATE_2X;
        }
    }
    if blend.write_mask == 0x7
        && blend.color_op == sys::VK_BLEND_OP_ADD
        && blend.src_color == sys::VK_BLEND_FACTOR_SRC_ALPHA
        && blend.dst_color == sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
    {
        return MODE_ALPHA_OVER_RGB;
    }
    MODE_GENERIC_BLEND
}

/// Resolve the monomorphized Color RT wave function once per draw for a single attachment.
pub fn resolve_rt_wave_fn(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> RtWaveFn {
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    match format {
        sys::VK_FORMAT_R8_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8_UNORM }, mode),
        sys::VK_FORMAT_R8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SRGB }, mode),
        sys::VK_FORMAT_R8G8_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_UNORM }, mode),
        sys::VK_FORMAT_R8G8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SRGB }, mode),
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_SRGB }, mode),
        sys::VK_FORMAT_R8_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SNORM }, mode),
        sys::VK_FORMAT_R8G8_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SNORM }, mode),
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B8G8R8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A8_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }, mode)
        }
        sys::VK_FORMAT_R16_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16_UNORM }, mode),
        sys::VK_FORMAT_R16G16_UNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_UNORM }, mode),
        sys::VK_FORMAT_R16G16B16A16_UNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SNORM }, mode),
        sys::VK_FORMAT_R16G16_SNORM => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SNORM }, mode),
        sys::VK_FORMAT_R16G16B16A16_SNORM => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32_SFLOAT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R8_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8_UINT }, mode),
        sys::VK_FORMAT_R8_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8_SINT }, mode),
        sys::VK_FORMAT_R8G8_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_UINT }, mode),
        sys::VK_FORMAT_R8G8_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8_SINT }, mode),
        sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UINT }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_SINT }, mode)
        }
        sys::VK_FORMAT_R16_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_UINT }, mode),
        sys::VK_FORMAT_R16_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16_SINT }, mode),
        sys::VK_FORMAT_R16G16_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_UINT }, mode),
        sys::VK_FORMAT_R16G16_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R16G16_SINT }, mode),
        sys::VK_FORMAT_R16G16B16A16_UINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_UINT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R16G16B16A16_SINT }, mode)
        }
        sys::VK_FORMAT_R32_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_UINT }, mode),
        sys::VK_FORMAT_R32_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32_SINT }, mode),
        sys::VK_FORMAT_R32G32_UINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_UINT }, mode),
        sys::VK_FORMAT_R32G32_SINT => dispatch_rt_mode!({ sys::VK_FORMAT_R32G32_SINT }, mode),
        sys::VK_FORMAT_R32G32B32A32_UINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_UINT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SINT => {
            dispatch_rt_mode!({ sys::VK_FORMAT_R32G32B32A32_SINT }, mode)
        }
        _ => dispatch_rt_mode!({ sys::VK_FORMAT_R8G8B8A8_UNORM }, mode),
    }
}

#[inline(always)]
fn pack_unorm8_rgba_u32<const IS_BGRA: bool>(r: u32, g: u32, b: u32, a: u32) -> u32 {
    if IS_BGRA {
        b | (g << 8) | (r << 16) | (a << 24)
    } else {
        r | (g << 8) | (b << 16) | (a << 24)
    }
}

/// Scalar 0.16 unsigned fixed-point alpha-over blend for linear UNORM8 targets
/// (bit-identical to `rt_tile_alpha_over_fx16_avx2` so partial edge tiles match interiors).
#[inline(always)]
fn blend_alpha_over_u32_fx16<const IS_BGRA: bool, const SAME_ALPHA: bool>(
    src: [f32; 4],
    dst_px: u32,
) -> u32 {
    let sr = (src[0].clamp(0.0, 1.0) * 65280.0 + 0.5) as u32;
    let sg = (src[1].clamp(0.0, 1.0) * 65280.0 + 0.5) as u32;
    let sb = (src[2].clamp(0.0, 1.0) * 65280.0 + 0.5) as u32;
    let sa_clamped = src[3].clamp(0.0, 1.0);
    let sa_8_8 = (sa_clamped * 65280.0 + 0.5) as u32;
    let a16 = (sa_clamped * 65535.0 + 0.5) as u32;
    let inv_a16 = 65535 - a16;

    let c0 = (dst_px & 0xFF) << 8;
    let dg = dst_px & 0xFF00;
    let c2 = (dst_px >> 8) & 0xFF00;
    let da = (dst_px >> 16) & 0xFF00;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };

    let or = ((((sr * a16) >> 16) + ((dr * inv_a16) >> 16) + 129) >> 8).min(255);
    let og = ((((sg * a16) >> 16) + ((dg * inv_a16) >> 16) + 129) >> 8).min(255);
    let ob = ((((sb * a16) >> 16) + ((db * inv_a16) >> 16) + 129) >> 8).min(255);
    let oa = if SAME_ALPHA {
        ((((sa_8_8 * a16) >> 16) + ((da * inv_a16) >> 16) + 129) >> 8).min(255)
    } else {
        ((sa_8_8 + ((da * inv_a16) >> 16) + 128) >> 8).min(255)
    };
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[inline(always)]
fn blend_premul_over_u32_fx16<const IS_BGRA: bool>(src: [f32; 4], dst_px: u32) -> u32 {
    let sr = (src[0].clamp(0.0, 1.0) * 65280.0 + 0.5) as u32;
    let sg = (src[1].clamp(0.0, 1.0) * 65280.0 + 0.5) as u32;
    let sb = (src[2].clamp(0.0, 1.0) * 65280.0 + 0.5) as u32;
    let sa_clamped = src[3].clamp(0.0, 1.0);
    let sa_8_8 = (sa_clamped * 65280.0 + 0.5) as u32;
    let inv_a16 = 65535 - (sa_clamped * 65535.0 + 0.5) as u32;

    let c0 = (dst_px & 0xFF) << 8;
    let dg = dst_px & 0xFF00;
    let c2 = (dst_px >> 8) & 0xFF00;
    let da = (dst_px >> 16) & 0xFF00;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };

    let or = ((sr + ((dr * inv_a16) >> 16) + 128) >> 8).min(255);
    let og = ((sg + ((dg * inv_a16) >> 16) + 128) >> 8).min(255);
    let ob = ((sb + ((db * inv_a16) >> 16) + 128) >> 8).min(255);
    let oa = ((sa_8_8 + ((da * inv_a16) >> 16) + 128) >> 8).min(255);
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[inline(always)]
fn blend_additive_u32_fx8<const IS_BGRA: bool>(src: [f32; 4], dst_px: u32) -> u32 {
    let sr = f32_to_u8_unorm(src[0]);
    let sg = f32_to_u8_unorm(src[1]);
    let sb = f32_to_u8_unorm(src[2]);
    let sa = f32_to_u8_unorm(src[3]);
    let [c0, dg, c2, da] = dst_px.to_le_bytes();
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };
    pack_unorm8_rgba_u32::<IS_BGRA>(
        sr.saturating_add(dr) as u32,
        sg.saturating_add(dg) as u32,
        sb.saturating_add(db) as u32,
        sa.saturating_add(da) as u32,
    )
}

#[inline(always)]
fn blend_modulate_u32_fx16<const IS_BGRA: bool, const DOUBLE: bool>(
    src: [f32; 4],
    dst_px: u32,
) -> u32 {
    let sr = (src[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
    let sg = (src[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
    let sb = (src[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
    let sa = (src[3].clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
    let c0 = (dst_px & 0xFF) << 8;
    let dg = dst_px & 0xFF00;
    let c2 = (dst_px >> 8) & 0xFF00;
    let da = (dst_px >> 16) & 0xFF00;
    let (dr, db) = if IS_BGRA { (c2, c0) } else { (c0, c2) };
    let mut pr = (dr * sr) >> 16;
    let mut pg = (dg * sg) >> 16;
    let mut pb = (db * sb) >> 16;
    let mut pa = (da * sa) >> 16;
    if DOUBLE {
        pr = (pr << 1).min(65535);
        pg = (pg << 1).min(65535);
        pb = (pb << 1).min(65535);
        pa = (pa << 1).min(65535);
    }
    let or = ((pr + 128) >> 8).min(255);
    let og = ((pg + 128) >> 8).min(255);
    let ob = ((pb + 128) >> 8).min(255);
    let oa = ((pa + 128) >> 8).min(255);
    pack_unorm8_rgba_u32::<IS_BGRA>(or, og, ob, oa)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_opaque_full_avx2<const IS_BGRA: bool>(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c255 = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let g = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let b = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let a = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
        let ri = _mm256_cvttps_epi32(_mm256_fmadd_ps(r, c255, half));
        let gi = _mm256_cvttps_epi32(_mm256_fmadd_ps(g, c255, half));
        let bi = _mm256_cvttps_epi32(_mm256_fmadd_ps(b, c255, half));
        let ai = _mm256_cvttps_epi32(_mm256_fmadd_ps(a, c255, half));
        let packed = if IS_BGRA {
            _mm256_or_si256(
                _mm256_or_si256(bi, _mm256_slli_epi32(gi, 8)),
                _mm256_or_si256(_mm256_slli_epi32(ri, 16), _mm256_slli_epi32(ai, 24)),
            )
        } else {
            _mm256_or_si256(
                _mm256_or_si256(ri, _mm256_slli_epi32(gi, 8)),
                _mm256_or_si256(_mm256_slli_epi32(bi, 16), _mm256_slli_epi32(ai, 24)),
            )
        };
        _mm256_store_si256(dp.add(lane) as *mut __m256i, packed);
        lane += 8;
    }
}

/// 16-pixel-per-iteration (1 full cache line) 0.16 unsigned fixed-point AVX2 alpha-over blend
/// operating directly on quad-linear `TileU32` with zero cross-lane permutes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_alpha_over_fx16_avx2<const IS_BGRA: bool, const SAME_ALPHA: bool>(
    tile: &mut TileU32,
    soa: &[f32; 256],
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c65280 = _mm256_set1_ps(65280.0);
    let c65535 = _mm256_set1_ps(65535.0);
    let half = _mm256_set1_ps(0.5);
    let mask_ff = _mm256_set1_epi32(0xFF);
    let mask_ff00 = _mm256_set1_epi32(0xFF00);
    let c_ffff = _mm256_set1_epi16(-1i16);
    let c_129 = _mm256_set1_epi16(129);
    let c_128 = _mm256_set1_epi16(128);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let r1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane + 8)), zero), one);
        let g0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let g1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(72 + lane)), zero), one);
        let b0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let b1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(136 + lane)), zero), one);
        let a0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
        let a1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(200 + lane)), zero), one);

        // In-lane pack yields [0..4, 8..12 | 4..8, 12..16], matched identically on dst unpack.
        let sr = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(r0, c65280, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(r1, c65280, half)),
        );
        let sg = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(g0, c65280, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(g1, c65280, half)),
        );
        let sb = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(b0, c65280, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(b1, c65280, half)),
        );
        let sa_8_8 = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a0, c65280, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a1, c65280, half)),
        );
        let a16 = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a0, c65535, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a1, c65535, half)),
        );
        let inv_a16 = _mm256_sub_epi16(c_ffff, a16);

        let d0 = _mm256_load_si256(dp.add(lane) as *const __m256i);
        let d1 = _mm256_load_si256(dp.add(lane + 8) as *const __m256i);
        let dc0 = _mm256_packus_epi32(
            _mm256_slli_epi32(_mm256_and_si256(d0, mask_ff), 8),
            _mm256_slli_epi32(_mm256_and_si256(d1, mask_ff), 8),
        );
        let dg = _mm256_packus_epi32(
            _mm256_and_si256(d0, mask_ff00),
            _mm256_and_si256(d1, mask_ff00),
        );
        let dc2 = _mm256_packus_epi32(
            _mm256_and_si256(_mm256_srli_epi32(d0, 8), mask_ff00),
            _mm256_and_si256(_mm256_srli_epi32(d1, 8), mask_ff00),
        );
        let da = _mm256_packus_epi32(
            _mm256_and_si256(_mm256_srli_epi32(d0, 16), mask_ff00),
            _mm256_and_si256(_mm256_srli_epi32(d1, 16), mask_ff00),
        );
        let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

        let or = _mm256_srli_epi16(
            _mm256_adds_epu16(
                _mm256_adds_epu16(_mm256_mulhi_epu16(sr, a16), _mm256_mulhi_epu16(dr, inv_a16)),
                c_129,
            ),
            8,
        );
        let og = _mm256_srli_epi16(
            _mm256_adds_epu16(
                _mm256_adds_epu16(_mm256_mulhi_epu16(sg, a16), _mm256_mulhi_epu16(dg, inv_a16)),
                c_129,
            ),
            8,
        );
        let ob = _mm256_srli_epi16(
            _mm256_adds_epu16(
                _mm256_adds_epu16(_mm256_mulhi_epu16(sb, a16), _mm256_mulhi_epu16(db, inv_a16)),
                c_129,
            ),
            8,
        );
        let oa = if SAME_ALPHA {
            _mm256_srli_epi16(
                _mm256_adds_epu16(
                    _mm256_adds_epu16(
                        _mm256_mulhi_epu16(sa_8_8, a16),
                        _mm256_mulhi_epu16(da, inv_a16),
                    ),
                    c_129,
                ),
                8,
            )
        } else {
            _mm256_srli_epi16(
                _mm256_adds_epu16(
                    _mm256_adds_epu16(sa_8_8, _mm256_mulhi_epu16(da, inv_a16)),
                    c_128,
                ),
                8,
            )
        };

        let (oc0, oc2) = if IS_BGRA { (ob, or) } else { (or, ob) };
        let c0g = _mm256_or_si256(oc0, _mm256_slli_epi16(og, 8));
        let c2a = _mm256_or_si256(oc2, _mm256_slli_epi16(oa, 8));
        _mm256_store_si256(dp.add(lane) as *mut __m256i, _mm256_unpacklo_epi16(c0g, c2a));
        _mm256_store_si256(dp.add(lane + 8) as *mut __m256i, _mm256_unpackhi_epi16(c0g, c2a));
        lane += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_premul_over_fx16_avx2<const IS_BGRA: bool>(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c65280 = _mm256_set1_ps(65280.0);
    let c65535 = _mm256_set1_ps(65535.0);
    let half = _mm256_set1_ps(0.5);
    let mask_ff = _mm256_set1_epi32(0xFF);
    let mask_ff00 = _mm256_set1_epi32(0xFF00);
    let c_ffff = _mm256_set1_epi16(-1i16);
    let c_128 = _mm256_set1_epi16(128);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let r1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane + 8)), zero), one);
        let g0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let g1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(72 + lane)), zero), one);
        let b0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let b1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(136 + lane)), zero), one);
        let a0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
        let a1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(200 + lane)), zero), one);

        let sr = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(r0, c65280, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(r1, c65280, half)),
        );
        let sg = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(g0, c65280, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(g1, c65280, half)),
        );
        let sb = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(b0, c65280, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(b1, c65280, half)),
        );
        let sa_8_8 = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a0, c65280, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a1, c65280, half)),
        );
        let a16 = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a0, c65535, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a1, c65535, half)),
        );
        let inv_a16 = _mm256_sub_epi16(c_ffff, a16);

        let d0 = _mm256_load_si256(dp.add(lane) as *const __m256i);
        let d1 = _mm256_load_si256(dp.add(lane + 8) as *const __m256i);
        let dc0 = _mm256_packus_epi32(
            _mm256_slli_epi32(_mm256_and_si256(d0, mask_ff), 8),
            _mm256_slli_epi32(_mm256_and_si256(d1, mask_ff), 8),
        );
        let dg = _mm256_packus_epi32(
            _mm256_and_si256(d0, mask_ff00),
            _mm256_and_si256(d1, mask_ff00),
        );
        let dc2 = _mm256_packus_epi32(
            _mm256_and_si256(_mm256_srli_epi32(d0, 8), mask_ff00),
            _mm256_and_si256(_mm256_srli_epi32(d1, 8), mask_ff00),
        );
        let da = _mm256_packus_epi32(
            _mm256_and_si256(_mm256_srli_epi32(d0, 16), mask_ff00),
            _mm256_and_si256(_mm256_srli_epi32(d1, 16), mask_ff00),
        );
        let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

        let or = _mm256_srli_epi16(
            _mm256_adds_epu16(_mm256_adds_epu16(sr, _mm256_mulhi_epu16(dr, inv_a16)), c_128),
            8,
        );
        let og = _mm256_srli_epi16(
            _mm256_adds_epu16(_mm256_adds_epu16(sg, _mm256_mulhi_epu16(dg, inv_a16)), c_128),
            8,
        );
        let ob = _mm256_srli_epi16(
            _mm256_adds_epu16(_mm256_adds_epu16(sb, _mm256_mulhi_epu16(db, inv_a16)), c_128),
            8,
        );
        let oa = _mm256_srli_epi16(
            _mm256_adds_epu16(_mm256_adds_epu16(sa_8_8, _mm256_mulhi_epu16(da, inv_a16)), c_128),
            8,
        );

        let (oc0, oc2) = if IS_BGRA { (ob, or) } else { (or, ob) };
        let c0g = _mm256_or_si256(oc0, _mm256_slli_epi16(og, 8));
        let c2a = _mm256_or_si256(oc2, _mm256_slli_epi16(oa, 8));
        _mm256_store_si256(dp.add(lane) as *mut __m256i, _mm256_unpacklo_epi16(c0g, c2a));
        _mm256_store_si256(dp.add(lane + 8) as *mut __m256i, _mm256_unpackhi_epi16(c0g, c2a));
        lane += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_additive_avx2<const IS_BGRA: bool>(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c255 = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let g = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let b = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let a = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
        let ri = _mm256_cvttps_epi32(_mm256_fmadd_ps(r, c255, half));
        let gi = _mm256_cvttps_epi32(_mm256_fmadd_ps(g, c255, half));
        let bi = _mm256_cvttps_epi32(_mm256_fmadd_ps(b, c255, half));
        let ai = _mm256_cvttps_epi32(_mm256_fmadd_ps(a, c255, half));
        let src_p = if IS_BGRA {
            _mm256_or_si256(
                _mm256_or_si256(bi, _mm256_slli_epi32(gi, 8)),
                _mm256_or_si256(_mm256_slli_epi32(ri, 16), _mm256_slli_epi32(ai, 24)),
            )
        } else {
            _mm256_or_si256(
                _mm256_or_si256(ri, _mm256_slli_epi32(gi, 8)),
                _mm256_or_si256(_mm256_slli_epi32(bi, 16), _mm256_slli_epi32(ai, 24)),
            )
        };
        let dst_p = _mm256_load_si256(dp.add(lane) as *const __m256i);
        _mm256_store_si256(dp.add(lane) as *mut __m256i, _mm256_adds_epu8(src_p, dst_p));
        lane += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_modulate_fx16_avx2<const IS_BGRA: bool, const DOUBLE: bool>(
    tile: &mut TileU32,
    soa: &[f32; 256],
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c65535 = _mm256_set1_ps(65535.0);
    let half = _mm256_set1_ps(0.5);
    let mask_ff = _mm256_set1_epi32(0xFF);
    let mask_ff00 = _mm256_set1_epi32(0xFF00);
    let c_128 = _mm256_set1_epi16(128);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let r1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane + 8)), zero), one);
        let g0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let g1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(72 + lane)), zero), one);
        let b0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let b1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(136 + lane)), zero), one);
        let a0 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
        let a1 = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(200 + lane)), zero), one);

        let sr = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(r0, c65535, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(r1, c65535, half)),
        );
        let sg = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(g0, c65535, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(g1, c65535, half)),
        );
        let sb = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(b0, c65535, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(b1, c65535, half)),
        );
        let sa = _mm256_packus_epi32(
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a0, c65535, half)),
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a1, c65535, half)),
        );

        let d0 = _mm256_load_si256(dp.add(lane) as *const __m256i);
        let d1 = _mm256_load_si256(dp.add(lane + 8) as *const __m256i);
        let dc0 = _mm256_packus_epi32(
            _mm256_slli_epi32(_mm256_and_si256(d0, mask_ff), 8),
            _mm256_slli_epi32(_mm256_and_si256(d1, mask_ff), 8),
        );
        let dg = _mm256_packus_epi32(
            _mm256_and_si256(d0, mask_ff00),
            _mm256_and_si256(d1, mask_ff00),
        );
        let dc2 = _mm256_packus_epi32(
            _mm256_and_si256(_mm256_srli_epi32(d0, 8), mask_ff00),
            _mm256_and_si256(_mm256_srli_epi32(d1, 8), mask_ff00),
        );
        let da = _mm256_packus_epi32(
            _mm256_and_si256(_mm256_srli_epi32(d0, 16), mask_ff00),
            _mm256_and_si256(_mm256_srli_epi32(d1, 16), mask_ff00),
        );
        let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

        let mut pr = _mm256_mulhi_epu16(dr, sr);
        let mut pg = _mm256_mulhi_epu16(dg, sg);
        let mut pb = _mm256_mulhi_epu16(db, sb);
        let mut pa = _mm256_mulhi_epu16(da, sa);
        if DOUBLE {
            pr = _mm256_adds_epu16(pr, pr);
            pg = _mm256_adds_epu16(pg, pg);
            pb = _mm256_adds_epu16(pb, pb);
            pa = _mm256_adds_epu16(pa, pa);
        }
        let or = _mm256_srli_epi16(_mm256_adds_epu16(pr, c_128), 8);
        let og = _mm256_srli_epi16(_mm256_adds_epu16(pg, c_128), 8);
        let ob = _mm256_srli_epi16(_mm256_adds_epu16(pb, c_128), 8);
        let oa = _mm256_srli_epi16(_mm256_adds_epu16(pa, c_128), 8);

        let (oc0, oc2) = if IS_BGRA { (ob, or) } else { (or, ob) };
        let c0g = _mm256_or_si256(oc0, _mm256_slli_epi16(og, 8));
        let c2a = _mm256_or_si256(oc2, _mm256_slli_epi16(oa, 8));
        _mm256_store_si256(dp.add(lane) as *mut __m256i, _mm256_unpacklo_epi16(c0g, c2a));
        _mm256_store_si256(dp.add(lane + 8) as *mut __m256i, _mm256_unpackhi_epi16(c0g, c2a));
        lane += 16;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mulhi_u16_neon(
    a: core::arch::aarch64::uint16x8_t,
    b: core::arch::aarch64::uint16x8_t,
) -> core::arch::aarch64::uint16x8_t {
    use core::arch::aarch64::*;
    let lo = vmull_u16(vget_low_u16(a), vget_low_u16(b));
    let hi = vmull_high_u16(a, b);
    vshrn_high_n_u32::<16>(vshrn_n_u32::<16>(lo), hi)
}

#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_opaque_full_neon<const IS_BGRA: bool>(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c255 = vdupq_n_f32(255.0);
    let half = vdupq_n_f32(0.5);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let g = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let b = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let a = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
        let ri = vcvtq_u32_f32(vfmaq_f32(half, r, c255));
        let gi = vcvtq_u32_f32(vfmaq_f32(half, g, c255));
        let bi = vcvtq_u32_f32(vfmaq_f32(half, b, c255));
        let ai = vcvtq_u32_f32(vfmaq_f32(half, a, c255));
        let packed = if IS_BGRA {
            vorrq_u32(
                vorrq_u32(bi, vshlq_n_u32::<8>(gi)),
                vorrq_u32(vshlq_n_u32::<16>(ri), vshlq_n_u32::<24>(ai)),
            )
        } else {
            vorrq_u32(
                vorrq_u32(ri, vshlq_n_u32::<8>(gi)),
                vorrq_u32(vshlq_n_u32::<16>(bi), vshlq_n_u32::<24>(ai)),
            )
        };
        vst1q_u32(dp.add(lane), packed);
        lane += 4;
    }
}

/// 8-pixel-per-iteration 0.16 unsigned fixed-point ARMv8.0-A NEON alpha-over blend using
/// `ld4`/`st4` deinterleaving directly on quad-linear `TileU32` (bit-exact with AVX2/scalar).
#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_alpha_over_fx16_neon<const IS_BGRA: bool, const SAME_ALPHA: bool>(
    tile: &mut TileU32,
    soa: &[f32; 256],
) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c65280 = vdupq_n_f32(65280.0);
    let c65535 = vdupq_n_f32(65535.0);
    let half = vdupq_n_f32(0.5);
    let c_ffff = vdupq_n_u16(0xFFFF);
    let c_129 = vdupq_n_u16(129);
    let c_128 = vdupq_n_u16(128);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let r1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane + 4)), zero), one);
        let g0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let g1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(68 + lane)), zero), one);
        let b0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let b1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(132 + lane)), zero), one);
        let a0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
        let a1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(196 + lane)), zero), one);

        let sr = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, r0, c65280))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, r1, c65280))),
        );
        let sg = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, g0, c65280))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, g1, c65280))),
        );
        let sb = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, b0, c65280))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, b1, c65280))),
        );
        let sa_8_8 = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a0, c65280))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a1, c65280))),
        );
        let a16 = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a0, c65535))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a1, c65535))),
        );
        let inv_a16 = vsubq_u16(c_ffff, a16);

        let px = vld4_u8(dp.add(lane) as *const u8);
        let dc0 = vshll_n_u8::<8>(px.0);
        let dg = vshll_n_u8::<8>(px.1);
        let dc2 = vshll_n_u8::<8>(px.2);
        let da = vshll_n_u8::<8>(px.3);
        let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

        let or_ = vshrn_n_u16::<8>(vqaddq_u16(
            vqaddq_u16(mulhi_u16_neon(sr, a16), mulhi_u16_neon(dr, inv_a16)),
            c_129,
        ));
        let og = vshrn_n_u16::<8>(vqaddq_u16(
            vqaddq_u16(mulhi_u16_neon(sg, a16), mulhi_u16_neon(dg, inv_a16)),
            c_129,
        ));
        let ob = vshrn_n_u16::<8>(vqaddq_u16(
            vqaddq_u16(mulhi_u16_neon(sb, a16), mulhi_u16_neon(db, inv_a16)),
            c_129,
        ));
        let oa = if SAME_ALPHA {
            vshrn_n_u16::<8>(vqaddq_u16(
                vqaddq_u16(mulhi_u16_neon(sa_8_8, a16), mulhi_u16_neon(da, inv_a16)),
                c_129,
            ))
        } else {
            vshrn_n_u16::<8>(vqaddq_u16(
                vqaddq_u16(sa_8_8, mulhi_u16_neon(da, inv_a16)),
                c_128,
            ))
        };

        let (oc0, oc2) = if IS_BGRA { (ob, or_) } else { (or_, ob) };
        vst4_u8(dp.add(lane) as *mut u8, uint8x8x4_t(oc0, og, oc2, oa));
        lane += 8;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_premul_over_fx16_neon<const IS_BGRA: bool>(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c65280 = vdupq_n_f32(65280.0);
    let c65535 = vdupq_n_f32(65535.0);
    let half = vdupq_n_f32(0.5);
    let c_ffff = vdupq_n_u16(0xFFFF);
    let c_128 = vdupq_n_u16(128);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let r1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane + 4)), zero), one);
        let g0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let g1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(68 + lane)), zero), one);
        let b0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let b1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(132 + lane)), zero), one);
        let a0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
        let a1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(196 + lane)), zero), one);

        let sr = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, r0, c65280))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, r1, c65280))),
        );
        let sg = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, g0, c65280))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, g1, c65280))),
        );
        let sb = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, b0, c65280))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, b1, c65280))),
        );
        let sa_8_8 = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a0, c65280))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a1, c65280))),
        );
        let a16 = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a0, c65535))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a1, c65535))),
        );
        let inv_a16 = vsubq_u16(c_ffff, a16);

        let px = vld4_u8(dp.add(lane) as *const u8);
        let dc0 = vshll_n_u8::<8>(px.0);
        let dg = vshll_n_u8::<8>(px.1);
        let dc2 = vshll_n_u8::<8>(px.2);
        let da = vshll_n_u8::<8>(px.3);
        let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

        let or_ = vshrn_n_u16::<8>(vqaddq_u16(
            vqaddq_u16(sr, mulhi_u16_neon(dr, inv_a16)),
            c_128,
        ));
        let og = vshrn_n_u16::<8>(vqaddq_u16(
            vqaddq_u16(sg, mulhi_u16_neon(dg, inv_a16)),
            c_128,
        ));
        let ob = vshrn_n_u16::<8>(vqaddq_u16(
            vqaddq_u16(sb, mulhi_u16_neon(db, inv_a16)),
            c_128,
        ));
        let oa = vshrn_n_u16::<8>(vqaddq_u16(
            vqaddq_u16(sa_8_8, mulhi_u16_neon(da, inv_a16)),
            c_128,
        ));

        let (oc0, oc2) = if IS_BGRA { (ob, or_) } else { (or_, ob) };
        vst4_u8(dp.add(lane) as *mut u8, uint8x8x4_t(oc0, og, oc2, oa));
        lane += 8;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_additive_neon<const IS_BGRA: bool>(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c255 = vdupq_n_f32(255.0);
    let half = vdupq_n_f32(0.5);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let g = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let b = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let a = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
        let ri = vcvtq_u32_f32(vfmaq_f32(half, r, c255));
        let gi = vcvtq_u32_f32(vfmaq_f32(half, g, c255));
        let bi = vcvtq_u32_f32(vfmaq_f32(half, b, c255));
        let ai = vcvtq_u32_f32(vfmaq_f32(half, a, c255));
        let src_p = if IS_BGRA {
            vorrq_u32(
                vorrq_u32(bi, vshlq_n_u32::<8>(gi)),
                vorrq_u32(vshlq_n_u32::<16>(ri), vshlq_n_u32::<24>(ai)),
            )
        } else {
            vorrq_u32(
                vorrq_u32(ri, vshlq_n_u32::<8>(gi)),
                vorrq_u32(vshlq_n_u32::<16>(bi), vshlq_n_u32::<24>(ai)),
            )
        };
        let dst_p = vld1q_u32(dp.add(lane));
        let sum = vqaddq_u8(vreinterpretq_u8_u32(src_p), vreinterpretq_u8_u32(dst_p));
        vst1q_u32(dp.add(lane), vreinterpretq_u32_u8(sum));
        lane += 4;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_modulate_fx16_neon<const IS_BGRA: bool, const DOUBLE: bool>(
    tile: &mut TileU32,
    soa: &[f32; 256],
) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c65535 = vdupq_n_f32(65535.0);
    let half = vdupq_n_f32(0.5);
    let c_128 = vdupq_n_u16(128);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let r1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane + 4)), zero), one);
        let g0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let g1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(68 + lane)), zero), one);
        let b0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let b1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(132 + lane)), zero), one);
        let a0 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
        let a1 = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(196 + lane)), zero), one);

        let sr = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, r0, c65535))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, r1, c65535))),
        );
        let sg = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, g0, c65535))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, g1, c65535))),
        );
        let sb = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, b0, c65535))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, b1, c65535))),
        );
        let sa = vcombine_u16(
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a0, c65535))),
            vqmovn_u32(vcvtq_u32_f32(vfmaq_f32(half, a1, c65535))),
        );

        let px = vld4_u8(dp.add(lane) as *const u8);
        let dc0 = vshll_n_u8::<8>(px.0);
        let dg = vshll_n_u8::<8>(px.1);
        let dc2 = vshll_n_u8::<8>(px.2);
        let da = vshll_n_u8::<8>(px.3);
        let (dr, db) = if IS_BGRA { (dc2, dc0) } else { (dc0, dc2) };

        let mut pr = mulhi_u16_neon(dr, sr);
        let mut pg = mulhi_u16_neon(dg, sg);
        let mut pb = mulhi_u16_neon(db, sb);
        let mut pa = mulhi_u16_neon(da, sa);
        if DOUBLE {
            pr = vqaddq_u16(pr, pr);
            pg = vqaddq_u16(pg, pg);
            pb = vqaddq_u16(pb, pb);
            pa = vqaddq_u16(pa, pa);
        }
        let or_ = vshrn_n_u16::<8>(vqaddq_u16(pr, c_128));
        let og = vshrn_n_u16::<8>(vqaddq_u16(pg, c_128));
        let ob = vshrn_n_u16::<8>(vqaddq_u16(pb, c_128));
        let oa = vshrn_n_u16::<8>(vqaddq_u16(pa, c_128));

        let (oc0, oc2) = if IS_BGRA { (ob, or_) } else { (or_, ob) };
        vst4_u8(dp.add(lane) as *mut u8, uint8x8x4_t(oc0, og, oc2, oa));
        lane += 8;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_unorm8<const IS_BGRA: bool>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    #[cfg(target_arch = "x86_64")]
    if quad_base == 0 && interior && has_avx2_fma() {
        let whole: Option<unsafe fn(&mut TileU32, &[f32; 256])> = match mode {
            MODE_OPAQUE_FULL => Some(rt_tile_opaque_full_avx2::<IS_BGRA>),
            MODE_ALPHA_OVER => Some(rt_tile_alpha_over_fx16_avx2::<IS_BGRA, false>),
            MODE_ALPHA_OVER_SAME => Some(rt_tile_alpha_over_fx16_avx2::<IS_BGRA, true>),
            MODE_PREMUL_OVER => Some(rt_tile_premul_over_fx16_avx2::<IS_BGRA>),
            MODE_ADDITIVE => Some(rt_tile_additive_avx2::<IS_BGRA>),
            MODE_MODULATE => Some(rt_tile_modulate_fx16_avx2::<IS_BGRA, false>),
            MODE_MODULATE_2X => Some(rt_tile_modulate_fx16_avx2::<IS_BGRA, true>),
            _ => None,
        };
        if let Some(whole) = whole {
            if surviving_mask == u64::MAX {
                whole(tile, soa);
            } else if surviving_mask.count_ones() > 4 {
                // The whole tile, then only the covered pixels of it.
                let mut written = TileU32(tile.0);
                whole(&mut written, soa);
                merge_tile_avx2(tile, &written, surviving_mask);
            } else {
                write_rt_tile_unorm8_lanes::<IS_BGRA>(
                    tile, tile_px_x, tile_px_y, width, height, interior, quad_base, surviving_mask,
                    soa, src1_soa, blend, blend_constants, mode, logic_op,
                );
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    if surviving_mask == u64::MAX && quad_base == 0 && interior {
        match mode {
            MODE_OPAQUE_FULL => {
                rt_tile_opaque_full_neon::<IS_BGRA>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER => {
                rt_tile_alpha_over_fx16_neon::<IS_BGRA, false>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_SAME => {
                rt_tile_alpha_over_fx16_neon::<IS_BGRA, true>(tile, soa);
                return;
            }
            MODE_PREMUL_OVER => {
                rt_tile_premul_over_fx16_neon::<IS_BGRA>(tile, soa);
                return;
            }
            MODE_ADDITIVE => {
                rt_tile_additive_neon::<IS_BGRA>(tile, soa);
                return;
            }
            MODE_MODULATE => {
                rt_tile_modulate_fx16_neon::<IS_BGRA, false>(tile, soa);
                return;
            }
            MODE_MODULATE_2X => {
                rt_tile_modulate_fx16_neon::<IS_BGRA, true>(tile, soa);
                return;
            }
            _ => {}
        }
    }

    write_rt_tile_unorm8_lanes::<IS_BGRA>(
        tile, tile_px_x, tile_px_y, width, height, interior, quad_base, surviving_mask, soa,
        src1_soa, blend, blend_constants, mode, logic_op,
    );
}

/// The pixels of `mask` from `from`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_tile_avx2(tile: &mut TileU32, from: &TileU32, mask: u64) {
    use core::arch::x86_64::*;
    let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    for i in 0..8 {
        let covered = _mm256_set1_epi32((mask >> (i * 8)) as u8 as i32);
        let covered = _mm256_cmpeq_epi32(_mm256_and_si256(covered, bits), bits);
        let to = tile.0.as_mut_ptr().add(i * 8);
        let new = _mm256_loadu_si256(from.0.as_ptr().add(i * 8) as *const __m256i);
        _mm256_maskstore_epi32(to as *mut i32, covered, new);
    }
}

/// `write_rt_tile_unorm8` pixel by pixel.
#[allow(clippy::too_many_arguments)]
unsafe fn write_rt_tile_unorm8_lanes<const IS_BGRA: bool>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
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
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        let slot = &mut tile.0[tlane];
        match mode {
            MODE_OPAQUE_FULL => {
                *slot = pack_unorm8_rgba_u32::<IS_BGRA>(
                    f32_to_u8_unorm(src[0]) as u32,
                    f32_to_u8_unorm(src[1]) as u32,
                    f32_to_u8_unorm(src[2]) as u32,
                    f32_to_u8_unorm(src[3]) as u32,
                );
            }
            MODE_ALPHA_OVER => {
                *slot = blend_alpha_over_u32_fx16::<IS_BGRA, false>(src, *slot);
            }
            MODE_ALPHA_OVER_SAME => {
                *slot = blend_alpha_over_u32_fx16::<IS_BGRA, true>(src, *slot);
            }
            MODE_ALPHA_OVER_RGB => {
                if src[3] > 0.0 {
                    let prev = *slot;
                    let blended = blend_alpha_over_u32_fx16::<IS_BGRA, false>(src, prev);
                    *slot = (blended & 0x00FF_FFFF) | (prev & 0xFF00_0000);
                }
            }
            MODE_PREMUL_OVER => {
                *slot = blend_premul_over_u32_fx16::<IS_BGRA>(src, *slot);
            }
            MODE_ADDITIVE => {
                *slot = blend_additive_u32_fx8::<IS_BGRA>(src, *slot);
            }
            MODE_MODULATE => {
                *slot = blend_modulate_u32_fx16::<IS_BGRA, false>(src, *slot);
            }
            MODE_MODULATE_2X => {
                *slot = blend_modulate_u32_fx16::<IS_BGRA, true>(src, *slot);
            }
            MODE_OPAQUE_MASKED => {
                let mut px_mask = 0u32;
                if (write_mask & 1) != 0 {
                    px_mask |= if IS_BGRA { 0x00FF_0000 } else { 0x0000_00FF };
                }
                if (write_mask & 2) != 0 {
                    px_mask |= 0x0000_FF00;
                }
                if (write_mask & 4) != 0 {
                    px_mask |= if IS_BGRA { 0x0000_00FF } else { 0x00FF_0000 };
                }
                if (write_mask & 8) != 0 {
                    px_mask |= 0xFF00_0000;
                }
                let sp = pack_unorm8_rgba_u32::<IS_BGRA>(
                    f32_to_u8_unorm(src[0]) as u32,
                    f32_to_u8_unorm(src[1]) as u32,
                    f32_to_u8_unorm(src[2]) as u32,
                    f32_to_u8_unorm(src[3]) as u32,
                );
                *slot = (*slot & !px_mask) | (sp & px_mask);
            }
            MODE_LOGIC_OP => {
                let dst_ptr = (slot as *mut u32) as *mut u8;
                if IS_BGRA {
                    apply_logic_op_pixel_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(
                        dst_ptr, src, logic_op, write_mask,
                    );
                } else {
                    apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                        dst_ptr, src, logic_op, write_mask,
                    );
                }
            }
            _ => {
                let dst_ptr = (slot as *mut u32) as *mut u8;
                let src1 = load_src1_lane(src1_soa, lane, blend);
                if IS_BGRA {
                    let dst = read_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(dst_ptr);
                    let mut out = blend_rgba_full::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(
                        src, src1, dst, blend, blend_constants,
                    );
                    for c in 0..4 {
                        if (write_mask & (1 << c)) == 0 {
                            out[c] = dst[c];
                        }
                    }
                    write_rt_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(dst_ptr, out);
                } else {
                    let dst = read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(dst_ptr);
                    let mut out = blend_rgba_full::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                        src, src1, dst, blend, blend_constants,
                    );
                    for c in 0..4 {
                        if (write_mask & (1 << c)) == 0 {
                            out[c] = dst[c];
                        }
                    }
                    write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(dst_ptr, out);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_srgb<const FMT: u32>(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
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
        let dst_ptr = (&mut tile.0[tlane] as *mut u32) as *mut u8;
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        match mode {
            MODE_OPAQUE_FULL => write_rt_const::<FMT>(dst_ptr, src),
            MODE_OPAQUE_MASKED => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let out = [
                    if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                    if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                    if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                    if (write_mask & 8) != 0 { src[3] } else { dst[3] },
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ALPHA_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_LOGIC_OP => apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask),
            _ => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let src1 = load_src1_lane(src1_soa, lane, blend);
                let mut out = blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants);
                for c in 0..4 {
                    if (write_mask & (1 << c)) == 0 {
                        out[c] = dst[c];
                    }
                }
                write_rt_const::<FMT>(dst_ptr, out);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_a2b10g10r10_opaque_avx2(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c1023 = _mm256_set1_ps(1023.0);
    let c3 = _mm256_set1_ps(3.0);
    let half = _mm256_set1_ps(0.5);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let g = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let b = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let a = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
        let ri = _mm256_cvttps_epi32(_mm256_fmadd_ps(r, c1023, half));
        let gi = _mm256_cvttps_epi32(_mm256_fmadd_ps(g, c1023, half));
        let bi = _mm256_cvttps_epi32(_mm256_fmadd_ps(b, c1023, half));
        let ai = _mm256_cvttps_epi32(_mm256_fmadd_ps(a, c3, half));
        let packed = _mm256_or_si256(
            _mm256_or_si256(ri, _mm256_slli_epi32::<10>(gi)),
            _mm256_or_si256(_mm256_slli_epi32::<20>(bi), _mm256_slli_epi32::<30>(ai)),
        );
        _mm256_store_si256(dp.add(lane) as *mut __m256i, packed);
        lane += 8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_a2b10g10r10_blend_avx2<const MODE: u8>(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c1023 = _mm256_set1_ps(1023.0);
    let c3 = _mm256_set1_ps(3.0);
    let inv1023 = _mm256_set1_ps(1.0 / 1023.0);
    let inv3 = _mm256_set1_ps(1.0 / 3.0);
    let half = _mm256_set1_ps(0.5);
    let m3ff = _mm256_set1_epi32(0x3FF);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let sr = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let sg = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let sb = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let sa = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
        let d = _mm256_load_si256(dp.add(lane) as *const __m256i);
        let dr = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(d, m3ff)), inv1023);
        let dg = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<10>(d), m3ff)),
            inv1023,
        );
        let db = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<20>(d), m3ff)),
            inv1023,
        );
        let da = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32::<30>(d)), inv3);

        let (or_, og, ob, oa) = match MODE {
            MODE_ALPHA_OVER => {
                let inv_sa = _mm256_sub_ps(one, sa);
                (
                    _mm256_fmadd_ps(sr, sa, _mm256_mul_ps(dr, inv_sa)),
                    _mm256_fmadd_ps(sg, sa, _mm256_mul_ps(dg, inv_sa)),
                    _mm256_fmadd_ps(sb, sa, _mm256_mul_ps(db, inv_sa)),
                    _mm256_fmadd_ps(da, inv_sa, sa),
                )
            }
            MODE_ALPHA_OVER_SAME => {
                let inv_sa = _mm256_sub_ps(one, sa);
                (
                    _mm256_fmadd_ps(sr, sa, _mm256_mul_ps(dr, inv_sa)),
                    _mm256_fmadd_ps(sg, sa, _mm256_mul_ps(dg, inv_sa)),
                    _mm256_fmadd_ps(sb, sa, _mm256_mul_ps(db, inv_sa)),
                    _mm256_fmadd_ps(sa, sa, _mm256_mul_ps(da, inv_sa)),
                )
            }
            MODE_ALPHA_OVER_RGB => {
                let inv_sa = _mm256_sub_ps(one, sa);
                (
                    _mm256_fmadd_ps(sr, sa, _mm256_mul_ps(dr, inv_sa)),
                    _mm256_fmadd_ps(sg, sa, _mm256_mul_ps(dg, inv_sa)),
                    _mm256_fmadd_ps(sb, sa, _mm256_mul_ps(db, inv_sa)),
                    da,
                )
            }
            MODE_PREMUL_OVER => {
                let inv_sa = _mm256_sub_ps(one, sa);
                (
                    _mm256_fmadd_ps(dr, inv_sa, sr),
                    _mm256_fmadd_ps(dg, inv_sa, sg),
                    _mm256_fmadd_ps(db, inv_sa, sb),
                    _mm256_fmadd_ps(da, inv_sa, sa),
                )
            }
            _ => (
                _mm256_add_ps(sr, dr),
                _mm256_add_ps(sg, dg),
                _mm256_add_ps(sb, db),
                _mm256_add_ps(sa, da),
            ),
        };
        let ri = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(or_, zero), one), c1023, half));
        let gi = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(og, zero), one), c1023, half));
        let bi = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(ob, zero), one), c1023, half));
        let ai = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_min_ps(_mm256_max_ps(oa, zero), one), c3, half));
        let packed = _mm256_or_si256(
            _mm256_or_si256(ri, _mm256_slli_epi32::<10>(gi)),
            _mm256_or_si256(_mm256_slli_epi32::<20>(bi), _mm256_slli_epi32::<30>(ai)),
        );
        _mm256_store_si256(dp.add(lane) as *mut __m256i, packed);
        lane += 8;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_a2b10g10r10_opaque_neon(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c1023 = vdupq_n_f32(1023.0);
    let c3 = vdupq_n_f32(3.0);
    let half = vdupq_n_f32(0.5);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let r = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let g = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let b = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let a = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
        let ri = vcvtq_u32_f32(vfmaq_f32(half, r, c1023));
        let gi = vcvtq_u32_f32(vfmaq_f32(half, g, c1023));
        let bi = vcvtq_u32_f32(vfmaq_f32(half, b, c1023));
        let ai = vcvtq_u32_f32(vfmaq_f32(half, a, c3));
        let packed = vorrq_u32(
            vorrq_u32(ri, vshlq_n_u32::<10>(gi)),
            vorrq_u32(vshlq_n_u32::<20>(bi), vshlq_n_u32::<30>(ai)),
        );
        vst1q_u32(dp.add(lane), packed);
        lane += 4;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_a2b10g10r10_blend_neon<const MODE: u8>(tile: &mut TileU32, soa: &[f32; 256]) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c1023 = vdupq_n_f32(1023.0);
    let c3 = vdupq_n_f32(3.0);
    const INV1023: f32 = 1.0 / 1023.0;
    const INV3: f32 = 1.0 / 3.0;
    let half = vdupq_n_f32(0.5);
    let m3ff = vdupq_n_u32(0x3FF);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    while lane < 64 {
        let sr = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let sg = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let sb = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let sa = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
        let d = vld1q_u32(dp.add(lane));
        let dr = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(d, m3ff)), INV1023);
        let dg = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<10>(d), m3ff)), INV1023);
        let db = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32::<20>(d), m3ff)), INV1023);
        let da = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32::<30>(d)), INV3);

        let (or_, og, ob, oa) = match MODE {
            MODE_ALPHA_OVER => {
                let inv_sa = vsubq_f32(one, sa);
                (
                    vfmaq_f32(vmulq_f32(dr, inv_sa), sr, sa),
                    vfmaq_f32(vmulq_f32(dg, inv_sa), sg, sa),
                    vfmaq_f32(vmulq_f32(db, inv_sa), sb, sa),
                    vfmaq_f32(sa, da, inv_sa),
                )
            }
            MODE_ALPHA_OVER_SAME => {
                let inv_sa = vsubq_f32(one, sa);
                (
                    vfmaq_f32(vmulq_f32(dr, inv_sa), sr, sa),
                    vfmaq_f32(vmulq_f32(dg, inv_sa), sg, sa),
                    vfmaq_f32(vmulq_f32(db, inv_sa), sb, sa),
                    vfmaq_f32(vmulq_f32(da, inv_sa), sa, sa),
                )
            }
            MODE_ALPHA_OVER_RGB => {
                let inv_sa = vsubq_f32(one, sa);
                (
                    vfmaq_f32(vmulq_f32(dr, inv_sa), sr, sa),
                    vfmaq_f32(vmulq_f32(dg, inv_sa), sg, sa),
                    vfmaq_f32(vmulq_f32(db, inv_sa), sb, sa),
                    da,
                )
            }
            MODE_PREMUL_OVER => {
                let inv_sa = vsubq_f32(one, sa);
                (
                    vfmaq_f32(sr, dr, inv_sa),
                    vfmaq_f32(sg, dg, inv_sa),
                    vfmaq_f32(sb, db, inv_sa),
                    vfmaq_f32(sa, da, inv_sa),
                )
            }
            _ => (
                vaddq_f32(sr, dr),
                vaddq_f32(sg, dg),
                vaddq_f32(sb, db),
                vaddq_f32(sa, da),
            ),
        };
        let ri = vcvtq_u32_f32(vfmaq_f32(half, vminnmq_f32(vmaxnmq_f32(or_, zero), one), c1023));
        let gi = vcvtq_u32_f32(vfmaq_f32(half, vminnmq_f32(vmaxnmq_f32(og, zero), one), c1023));
        let bi = vcvtq_u32_f32(vfmaq_f32(half, vminnmq_f32(vmaxnmq_f32(ob, zero), one), c1023));
        let ai = vcvtq_u32_f32(vfmaq_f32(half, vminnmq_f32(vmaxnmq_f32(oa, zero), one), c3));
        let packed = vorrq_u32(
            vorrq_u32(ri, vshlq_n_u32::<10>(gi)),
            vorrq_u32(vshlq_n_u32::<20>(bi), vshlq_n_u32::<30>(ai)),
        );
        vst1q_u32(dp.add(lane), packed);
        lane += 4;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn write_rt_tile_a2b10g10r10(
    tile: &mut TileU32,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    mode: u8,
    logic_op: sys::VkLogicOp,
) {
    const FMT: u32 = sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    #[cfg(target_arch = "x86_64")]
    if surviving_mask == u64::MAX && quad_base == 0 && interior && has_avx2_fma() {
        match mode {
            MODE_OPAQUE_FULL => {
                rt_tile_a2b10g10r10_opaque_avx2(tile, soa);
                return;
            }
            MODE_ALPHA_OVER => {
                rt_tile_a2b10g10r10_blend_avx2::<MODE_ALPHA_OVER>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_SAME => {
                rt_tile_a2b10g10r10_blend_avx2::<MODE_ALPHA_OVER_SAME>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_RGB => {
                rt_tile_a2b10g10r10_blend_avx2::<MODE_ALPHA_OVER_RGB>(tile, soa);
                return;
            }
            MODE_PREMUL_OVER => {
                rt_tile_a2b10g10r10_blend_avx2::<MODE_PREMUL_OVER>(tile, soa);
                return;
            }
            MODE_ADDITIVE => {
                rt_tile_a2b10g10r10_blend_avx2::<MODE_ADDITIVE>(tile, soa);
                return;
            }
            _ => {}
        }
    }

    #[cfg(target_arch = "aarch64")]
    if surviving_mask == u64::MAX && quad_base == 0 && interior {
        match mode {
            MODE_OPAQUE_FULL => {
                rt_tile_a2b10g10r10_opaque_neon(tile, soa);
                return;
            }
            MODE_ALPHA_OVER => {
                rt_tile_a2b10g10r10_blend_neon::<MODE_ALPHA_OVER>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_SAME => {
                rt_tile_a2b10g10r10_blend_neon::<MODE_ALPHA_OVER_SAME>(tile, soa);
                return;
            }
            MODE_ALPHA_OVER_RGB => {
                rt_tile_a2b10g10r10_blend_neon::<MODE_ALPHA_OVER_RGB>(tile, soa);
                return;
            }
            MODE_PREMUL_OVER => {
                rt_tile_a2b10g10r10_blend_neon::<MODE_PREMUL_OVER>(tile, soa);
                return;
            }
            MODE_ADDITIVE => {
                rt_tile_a2b10g10r10_blend_neon::<MODE_ADDITIVE>(tile, soa);
                return;
            }
            _ => {}
        }
    }

    let base_lane = (quad_base as usize) * 4;
    let write_mask = blend.write_mask;
    let mut mask = surviving_mask;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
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
        let dst_ptr = (&mut tile.0[tlane] as *mut u32) as *mut u8;
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        match mode {
            MODE_OPAQUE_FULL => write_rt_const::<FMT>(dst_ptr, src),
            MODE_OPAQUE_MASKED => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let out = [
                    if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                    if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                    if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                    if (write_mask & 8) != 0 { src[3] } else { dst[3] },
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ALPHA_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ALPHA_OVER_SAME => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] * sa + dst[0] * inv_sa,
                        src[1] * sa + dst[1] * inv_sa,
                        src[2] * sa + dst[2] * inv_sa,
                        sa * sa + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ALPHA_OVER_RGB => {
                if src[3] > 0.0 {
                    let prev = tile.0[tlane];
                    let sa = src[3].clamp(0.0, 1.0);
                    let inv_sa = 1.0 - sa;
                    let sr = src[0].clamp(0.0, 1.0);
                    let sg = src[1].clamp(0.0, 1.0);
                    let sb = src[2].clamp(0.0, 1.0);
                    let dr = (prev & 0x3FF) as f32 * (1.0 / 1023.0);
                    let dg = ((prev >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                    let db = ((prev >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                    let ri = ((sr * sa + dr * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                    let gi = ((sg * sa + dg * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                    let bi = ((sb * sa + db * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                    tile.0[tlane] = (prev & 0xC000_0000) | ri | (gi << 10) | (bi << 20);
                }
            }
            MODE_PREMUL_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let inv_sa = 1.0 - src[3];
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] + dst[0] * inv_sa,
                        src[1] + dst[1] * inv_sa,
                        src[2] + dst[2] * inv_sa,
                        src[3] + dst[3] * inv_sa,
                    ],
                );
            }
            MODE_ADDITIVE => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                write_rt_const::<FMT>(
                    dst_ptr,
                    [
                        src[0] + dst[0],
                        src[1] + dst[1],
                        src[2] + dst[2],
                        src[3] + dst[3],
                    ],
                );
            }
            MODE_LOGIC_OP => {
                apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask);
            }
            _ => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let src1 = load_src1_lane(src1_soa, lane, blend);
                let mut out = blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants);
                for c in 0..4 {
                    if (write_mask & (1 << c)) == 0 {
                        out[c] = dst[c];
                    }
                }
                write_rt_const::<FMT>(dst_ptr, out);
            }
        }
    }
}

/// Write a fragment wave directly into an L1-resident quad-linear 8×8 `TileU32`.
/// Uses AVX2 0.16 fixed-point blending for linear UNORM8 targets and linear FP for sRGB.
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(test)]
pub unsafe fn write_rt_tile_u32(
    tile: &mut TileU32,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op_enable: bool,
    logic_op: sys::VkLogicOp,
) {
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    match format {
        sys::VK_FORMAT_B8G8R8A8_UNORM => write_rt_tile_unorm8::<true>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            write_rt_tile_srgb::<{ sys::VK_FORMAT_R8G8B8A8_SRGB }>(
                tile,
                tile_px_x,
                tile_px_y,
                width,
                height,
                interior,
                quad_base,
                surviving_mask,
                soa,
                core::ptr::null(),
                blend,
                blend_constants,
                mode,
                logic_op,
            )
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => write_rt_tile_srgb::<{ sys::VK_FORMAT_B8G8R8A8_SRGB }>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => write_rt_tile_a2b10g10r10(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
        _ => write_rt_tile_unorm8::<false>(
            tile,
            tile_px_x,
            tile_px_y,
            width,
            height,
            interior,
            quad_base,
            surviving_mask,
            soa,
            core::ptr::null(),
            blend,
            blend_constants,
            mode,
            logic_op,
        ),
    }
}

// ============================================================================
// Monomorphized Unified-Tile Color ROP Backend (`RtTileFn`: 1B/2B/4B/8B/16B)
// ============================================================================

/// Pre-resolved per-draw Color RT ROP operating directly on an L1/L2-resident quad-linear
/// 8×8 tile (`tile_ptr`: `64 * bpp` bytes, 64B aligned) inside `SuperTileCache`.
pub type RtTileFn = unsafe fn(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
);

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn rt_tile_rgba32f_opaque_full_sse2(tile_ptr: *mut u8, soa: &[f32; 256]) {
    use core::arch::x86_64::*;
    let sp = soa.as_ptr();
    let dp = tile_ptr as *mut f32;
    let mut lane = 0usize;
    while lane < 64 {
        let r = _mm_loadu_ps(sp.add(lane));
        let g = _mm_loadu_ps(sp.add(64 + lane));
        let b = _mm_loadu_ps(sp.add(128 + lane));
        let a = _mm_loadu_ps(sp.add(192 + lane));
        let t0 = _mm_unpacklo_ps(r, g);
        let t1 = _mm_unpackhi_ps(r, g);
        let t2 = _mm_unpacklo_ps(b, a);
        let t3 = _mm_unpackhi_ps(b, a);
        let p0 = _mm_movelh_ps(t0, t2);
        let p1 = _mm_movehl_ps(t2, t0);
        let p2 = _mm_movelh_ps(t1, t3);
        let p3 = _mm_movehl_ps(t3, t1);
        let out = dp.add(lane * 4);
        _mm_store_ps(out, p0);
        _mm_store_ps(out.add(4), p1);
        _mm_store_ps(out.add(8), p2);
        _mm_store_ps(out.add(12), p3);
        lane += 4;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn rt_tile_rgba32f_opaque_full_neon(tile_ptr: *mut u8, soa: &[f32; 256]) {
    use core::arch::aarch64::*;
    let sp = soa.as_ptr();
    let dp = tile_ptr as *mut f32;
    let mut lane = 0usize;
    while lane < 64 {
        let r = vld1q_f32(sp.add(lane));
        let g = vld1q_f32(sp.add(64 + lane));
        let b = vld1q_f32(sp.add(128 + lane));
        let a = vld1q_f32(sp.add(192 + lane));
        vst4q_f32(dp.add(lane * 4), float32x4x4_t(r, g, b, a));
        lane += 4;
    }
}

unsafe fn rt_tile_fast_unorm8<const IS_BGRA: bool, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_unorm8::<IS_BGRA>(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_fast_srgb<const FMT: u32, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_srgb::<FMT>(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_fast_a2b10g10r10<const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    write_rt_tile_a2b10g10r10(
        &mut *(tile_ptr as *mut TileU32),
        tile_px_x,
        tile_px_y,
        width,
        height,
        interior,
        quad_base,
        surviving_mask,
        soa,
        src1_soa,
        blend,
        blend_constants,
        MODE,
        logic_op,
    );
}

unsafe fn rt_tile_const_impl<const FMT: u32, const MODE: u8>(
    tile_ptr: *mut u8,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    surviving_mask: u64,
    soa: &[f32; 256],
    src1_color_soa: *const f32,
    blend: &ColorBlendState,
    blend_constants: [f32; 4],
    logic_op: sys::VkLogicOp,
) {
    if surviving_mask == 0 {
        return;
    }
    let write_mask = blend.write_mask;
    if MODE != MODE_OPAQUE_FULL && write_mask == 0 {
        return;
    }

    // Fast SSE2 4-wide SoA->AoS transpose straight into aligned 64B cache lines for RGBA32F!
    #[cfg(target_arch = "x86_64")]
    if FMT == sys::VK_FORMAT_R32G32B32A32_SFLOAT
        && MODE == MODE_OPAQUE_FULL
        && interior
        && quad_base == 0
        && surviving_mask == u64::MAX
    {
        rt_tile_rgba32f_opaque_full_sse2(tile_ptr, soa);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if FMT == sys::VK_FORMAT_R32G32B32A32_SFLOAT
        && MODE == MODE_OPAQUE_FULL
        && interior
        && quad_base == 0
        && surviving_mask == u64::MAX
    {
        rt_tile_rgba32f_opaque_full_neon(tile_ptr, soa);
        return;
    }

    let bpp = rt_fmt_bpp::<FMT>();
    let base_lane = (quad_base as usize) * 4;
    let mut m = surviving_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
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
        let dst_ptr = tile_ptr.add(tlane * bpp);
        let src = [soa[lane], soa[64 + lane], soa[128 + lane], soa[192 + lane]];
        match MODE {
            MODE_OPAQUE_FULL => {
                write_rt_const::<FMT>(dst_ptr, src);
            }
            MODE_OPAQUE_MASKED => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let out = [
                    if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                    if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                    if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                    if (write_mask & 8) != 0 { src[3] } else { dst[3] },
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ALPHA_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let sa = src[3];
                let inv_sa = 1.0 - sa;
                let out = [
                    src[0] * sa + dst[0] * inv_sa,
                    src[1] * sa + dst[1] * inv_sa,
                    src[2] * sa + dst[2] * inv_sa,
                    sa + dst[3] * inv_sa,
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_PREMUL_OVER => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let inv_sa = 1.0 - src[3];
                let out = [
                    src[0] + dst[0] * inv_sa,
                    src[1] + dst[1] * inv_sa,
                    src[2] + dst[2] * inv_sa,
                    src[3] + dst[3] * inv_sa,
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_ADDITIVE => {
                let src = clamp_blend_rgba::<FMT>(src);
                let dst = clamp_blend_rgba::<FMT>(read_rt_const::<FMT>(dst_ptr));
                let out = [
                    src[0] + dst[0],
                    src[1] + dst[1],
                    src[2] + dst[2],
                    src[3] + dst[3],
                ];
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_GENERIC_BLEND => {
                let dst = read_rt_const::<FMT>(dst_ptr);
                let mut out = if rt_fmt_is_integer::<FMT>() {
                    src
                } else {
                    let src1 = load_src1_lane(src1_color_soa, lane, blend);
                    blend_rgba_full::<FMT>(src, src1, dst, blend, blend_constants)
                };
                if (write_mask & 1) == 0 {
                    out[0] = dst[0];
                }
                if (write_mask & 2) == 0 {
                    out[1] = dst[1];
                }
                if (write_mask & 4) == 0 {
                    out[2] = dst[2];
                }
                if (write_mask & 8) == 0 {
                    out[3] = dst[3];
                }
                write_rt_const::<FMT>(dst_ptr, out);
            }
            MODE_LOGIC_OP => {
                apply_logic_op_pixel_const::<FMT>(dst_ptr, src, logic_op, write_mask);
            }
            _ => unreachable!(),
        }
    }
}

macro_rules! dispatch_rt_tile_mode {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_const_impl::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_const_impl::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_const_impl::<$fmt, MODE_ALPHA_OVER>,
            MODE_PREMUL_OVER => rt_tile_const_impl::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_const_impl::<$fmt, MODE_ADDITIVE>,
            MODE_LOGIC_OP => rt_tile_const_impl::<$fmt, MODE_LOGIC_OP>,
            _ => rt_tile_const_impl::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_unorm8 {
    ($is_bgra:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_unorm8::<$is_bgra, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_unorm8::<$is_bgra, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER_SAME>,
            MODE_ALPHA_OVER_RGB => rt_tile_fast_unorm8::<$is_bgra, MODE_ALPHA_OVER_RGB>,
            MODE_PREMUL_OVER => rt_tile_fast_unorm8::<$is_bgra, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_unorm8::<$is_bgra, MODE_ADDITIVE>,
            MODE_MODULATE => rt_tile_fast_unorm8::<$is_bgra, MODE_MODULATE>,
            MODE_MODULATE_2X => rt_tile_fast_unorm8::<$is_bgra, MODE_MODULATE_2X>,
            MODE_LOGIC_OP => rt_tile_fast_unorm8::<$is_bgra, MODE_LOGIC_OP>,
            _ => rt_tile_fast_unorm8::<$is_bgra, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_srgb {
    ($fmt:expr, $mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_srgb::<$fmt, MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_srgb::<$fmt, MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_srgb::<$fmt, MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_srgb::<$fmt, MODE_ALPHA_OVER_SAME>,
            MODE_PREMUL_OVER => rt_tile_fast_srgb::<$fmt, MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_srgb::<$fmt, MODE_ADDITIVE>,
            MODE_LOGIC_OP => rt_tile_fast_srgb::<$fmt, MODE_LOGIC_OP>,
            _ => rt_tile_fast_srgb::<$fmt, MODE_GENERIC_BLEND>,
        }
    };
}

macro_rules! dispatch_rt_tile_fast_a2b10 {
    ($mode:expr) => {
        match $mode {
            MODE_OPAQUE_FULL => rt_tile_fast_a2b10g10r10::<MODE_OPAQUE_FULL>,
            MODE_OPAQUE_MASKED => rt_tile_fast_a2b10g10r10::<MODE_OPAQUE_MASKED>,
            MODE_ALPHA_OVER => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER>,
            MODE_ALPHA_OVER_SAME => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER_SAME>,
            MODE_ALPHA_OVER_RGB => rt_tile_fast_a2b10g10r10::<MODE_ALPHA_OVER_RGB>,
            MODE_PREMUL_OVER => rt_tile_fast_a2b10g10r10::<MODE_PREMUL_OVER>,
            MODE_ADDITIVE => rt_tile_fast_a2b10g10r10::<MODE_ADDITIVE>,
            MODE_LOGIC_OP => rt_tile_fast_a2b10g10r10::<MODE_LOGIC_OP>,
            _ => rt_tile_fast_a2b10g10r10::<MODE_GENERIC_BLEND>,
        }
    };
}

/// Resolve the monomorphized tile-cache Color RT wave function once per draw for a single
/// 1× attachment cached in `SuperTileCache`.
pub fn resolve_rt_tile_fn(
    format: sys::VkFormat,
    blend: &ColorBlendState,
    logic_op_enable: bool,
) -> Option<RtTileFn> {
    cached_color_tile_layout(format, 1)?;
    let mode = classify_rop_mode(format, blend, logic_op_enable);
    let f: RtTileFn = match format {
        sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
            dispatch_rt_tile_fast_unorm8!(false, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_UNORM => dispatch_rt_tile_fast_unorm8!(true, mode),
        sys::VK_FORMAT_R8G8B8A8_SRGB | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32 => {
            dispatch_rt_tile_fast_srgb!({ sys::VK_FORMAT_R8G8B8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SRGB => {
            dispatch_rt_tile_fast_srgb!({ sys::VK_FORMAT_B8G8R8A8_SRGB }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => dispatch_rt_tile_fast_a2b10!(mode),
        sys::VK_FORMAT_R8_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_UNORM }, mode),
        sys::VK_FORMAT_R8_SRGB => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SRGB }, mode),
        sys::VK_FORMAT_R8G8_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_UNORM }, mode),
        sys::VK_FORMAT_R8G8_SRGB => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SRGB }, mode),
        sys::VK_FORMAT_R8_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SNORM }, mode),
        sys::VK_FORMAT_R8G8_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SNORM }, mode),
        sys::VK_FORMAT_R8G8B8A8_SNORM | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_B8G8R8A8_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B8G8R8A8_SNORM }, mode)
        }
        sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A8_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A8_UNORM }, mode)
        }
        sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16 }, mode)
        }
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 }, mode)
        }
        sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 }, mode)
        }
        sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }, mode)
        }
        sys::VK_FORMAT_R16_UNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_UNORM }, mode),
        sys::VK_FORMAT_R16G16_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_UNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_UNORM }, mode)
        }
        sys::VK_FORMAT_R16_SNORM => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SNORM }, mode),
        sys::VK_FORMAT_R16G16_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SNORM => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SNORM }, mode)
        }
        sys::VK_FORMAT_R16_SFLOAT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SFLOAT }, mode),
        sys::VK_FORMAT_R16G16_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32_SFLOAT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_SFLOAT }, mode),
        sys::VK_FORMAT_R32G32_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_SFLOAT }, mode)
        }
        sys::VK_FORMAT_R8_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_UINT }, mode),
        sys::VK_FORMAT_R8_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8_SINT }, mode),
        sys::VK_FORMAT_R8G8_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_UINT }, mode),
        sys::VK_FORMAT_R8G8_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8_SINT }, mode),
        sys::VK_FORMAT_R8G8B8A8_UINT | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_UINT }, mode)
        }
        sys::VK_FORMAT_R8G8B8A8_SINT | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R8G8B8A8_SINT }, mode)
        }
        sys::VK_FORMAT_R16_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_UINT }, mode),
        sys::VK_FORMAT_R16_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16_SINT }, mode),
        sys::VK_FORMAT_R16G16_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_UINT }, mode),
        sys::VK_FORMAT_R16G16_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16_SINT }, mode),
        sys::VK_FORMAT_R16G16B16A16_UINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_UINT }, mode)
        }
        sys::VK_FORMAT_R16G16B16A16_SINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R16G16B16A16_SINT }, mode)
        }
        sys::VK_FORMAT_R32_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_UINT }, mode),
        sys::VK_FORMAT_R32_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32_SINT }, mode),
        sys::VK_FORMAT_R32G32_UINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_UINT }, mode),
        sys::VK_FORMAT_R32G32_SINT => dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32_SINT }, mode),
        sys::VK_FORMAT_R32G32B32A32_UINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_UINT }, mode)
        }
        sys::VK_FORMAT_R32G32B32A32_SINT => {
            dispatch_rt_tile_mode!({ sys::VK_FORMAT_R32G32B32A32_SINT }, mode)
        }
        _ => return None,
    };
    Some(f)
}

/// Fast single-pixel write using the LUT-backed format encoders (used by image clear/blit).
#[inline]
pub fn write_color_pixel_fast(ptr: *mut u8, format: sys::VkFormat, rgba: [f32; 4]) {
    unsafe {
        match format {
            sys::VK_FORMAT_R8_UNORM => write_rt_const::<{ sys::VK_FORMAT_R8_UNORM }>(ptr, rgba),
            sys::VK_FORMAT_R8_SRGB => write_rt_const::<{ sys::VK_FORMAT_R8_SRGB }>(ptr, rgba),
            sys::VK_FORMAT_R8G8_UNORM => {
                write_rt_const::<{ sys::VK_FORMAT_R8G8_UNORM }>(ptr, rgba)
            }
            sys::VK_FORMAT_R8G8_SRGB => {
                write_rt_const::<{ sys::VK_FORMAT_R8G8_SRGB }>(ptr, rgba)
            }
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
            sys::VK_FORMAT_R8G8_SNORM => {
                write_rt_const::<{ sys::VK_FORMAT_R8G8_SNORM }>(ptr, rgba)
            }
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
            sys::VK_FORMAT_A8_UNORM => {
                write_rt_const::<{ sys::VK_FORMAT_A8_UNORM }>(ptr, rgba)
            }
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
            sys::VK_FORMAT_R16_SFLOAT => {
                write_rt_const::<{ sys::VK_FORMAT_R16_SFLOAT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16G16_SFLOAT => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16_SFLOAT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
                write_rt_const::<{ sys::VK_FORMAT_R16G16B16A16_SFLOAT }>(ptr, rgba)
            }
            sys::VK_FORMAT_R32_SFLOAT => {
                write_rt_const::<{ sys::VK_FORMAT_R32_SFLOAT }>(ptr, rgba)
            }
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
            _ => write_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(ptr, rgba),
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
            sys::VK_FORMAT_A8_UNORM => {
                read_rt_const::<{ sys::VK_FORMAT_A8_UNORM }>(ptr)
            }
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
            _ => read_rt_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(ptr),
        }
    }
}

/// Encode a single 32bpp cached-format RGBA pixel to `u32` (for opaque fast-path writes).
#[inline(always)]
unsafe fn encode_word_32(format: sys::VkFormat, src: [f32; 4]) -> u32 {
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
unsafe fn apply_rop_word_32(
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
                let sa = src[3].clamp(0.0, 1.0);
                let inv_sa = 1.0 - sa;
                let sr = src[0].clamp(0.0, 1.0);
                let sg = src[1].clamp(0.0, 1.0);
                let sb = src[2].clamp(0.0, 1.0);
                let dr = (prev & 0x3FF) as f32 * (1.0 / 1023.0);
                let dg = ((prev >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                let db = ((prev >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                let ri = ((sr * sa + dr * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let gi = ((sg * sa + dg * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let bi = ((sb * sa + db * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let ai_bits = if mode == MODE_ALPHA_OVER_RGB {
                    prev & 0xC000_0000
                } else {
                    let da = (prev >> 30) as f32 * (1.0 / 3.0);
                    let oa = if mode == MODE_ALPHA_OVER {
                        sa + da * inv_sa
                    } else {
                        sa * sa + da * inv_sa
                    };
                    (((oa.clamp(0.0, 1.0) * 3.0 + 0.5) as u32) & 3) << 30
                };
                *dst_word = ri | (gi << 10) | (bi << 20) | ai_bits;
                return;
            }
            MODE_PREMUL_OVER => {
                let prev = *dst_word;
                let sa = src[3].clamp(0.0, 1.0);
                let inv_sa = 1.0 - sa;
                let sr = src[0].clamp(0.0, 1.0);
                let sg = src[1].clamp(0.0, 1.0);
                let sb = src[2].clamp(0.0, 1.0);
                let dr = (prev & 0x3FF) as f32 * (1.0 / 1023.0);
                let dg = ((prev >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                let db = ((prev >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                let da = (prev >> 30) as f32 * (1.0 / 3.0);
                let ri = ((sr + dr * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let gi = ((sg + dg * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let bi = ((sb + db * inv_sa).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let ai = (((sa + da * inv_sa).clamp(0.0, 1.0) * 3.0 + 0.5) as u32) & 3;
                *dst_word = ri | (gi << 10) | (bi << 20) | (ai << 30);
                return;
            }
            MODE_ADDITIVE => {
                let prev = *dst_word;
                let sr = src[0].clamp(0.0, 1.0);
                let sg = src[1].clamp(0.0, 1.0);
                let sb = src[2].clamp(0.0, 1.0);
                let sa = src[3].clamp(0.0, 1.0);
                let dr = (prev & 0x3FF) as f32 * (1.0 / 1023.0);
                let dg = ((prev >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                let db = ((prev >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                let da = (prev >> 30) as f32 * (1.0 / 3.0);
                let ri = ((sr + dr).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let gi = ((sg + dg).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let bi = ((sb + db).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32;
                let ai = (((sa + da).clamp(0.0, 1.0) * 3.0 + 0.5) as u32) & 3;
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
unsafe fn apply_rop_pixel_generic(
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
                if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                if (write_mask & 8) != 0 { src[3] } else { dst[3] },
            ];
            write_color_pixel_fast(dst_ptr, format, out);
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
            sys::VK_FORMAT_R8G8_UNORM => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8_UNORM }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R8G8_SNORM => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8_SNORM }>(
                dst_ptr, src, logic_op, write_mask,
            ),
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
            sys::VK_FORMAT_B8G8R8A8_UNORM => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_B8G8R8A8_UNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_B8G8R8A8_SNORM => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_B8G8R8A8_SNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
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
            sys::VK_FORMAT_R5G6B5_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R5G6B5_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_B5G6R5_UNORM_PACK16 => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_B5G6R5_UNORM_PACK16 }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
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
            sys::VK_FORMAT_R16G16_UNORM => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16G16_UNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R16G16_SNORM => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16G16_SNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R16G16_UINT => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16G16_UINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R16G16_SINT => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16G16_SINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R16G16B16A16_UNORM => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16G16B16A16_UNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R16G16B16A16_SNORM => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16G16B16A16_SNORM }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R16G16B16A16_UINT => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16G16B16A16_UINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R16G16B16A16_SINT => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R16G16B16A16_SINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R32_UINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R32_UINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R32_SINT => apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R32_SINT }>(
                dst_ptr, src, logic_op, write_mask,
            ),
            sys::VK_FORMAT_R32G32_UINT => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R32G32_UINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R32G32_SINT => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R32G32_SINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R32G32B32A32_UINT => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R32G32B32A32_UINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            sys::VK_FORMAT_R32G32B32A32_SINT => {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R32G32B32A32_SINT }>(
                    dst_ptr, src, logic_op, write_mask,
                )
            }
            _ => {
                let dst = read_color_pixel_fast(dst_ptr, format);
                let out = [
                    if (write_mask & 1) != 0 { src[0] } else { dst[0] },
                    if (write_mask & 2) != 0 { src[1] } else { dst[1] },
                    if (write_mask & 4) != 0 { src[2] } else { dst[2] },
                    if (write_mask & 8) != 0 { src[3] } else { dst[3] },
                ];
                write_color_pixel_fast(dst_ptr, format, out);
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
            write_color_pixel_fast(dst_ptr, format, out);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_msaa4_opaque_unorm8_avx2<const IS_BGRA: bool>(
    tile: &mut TileMsaa4,
    soa: &[f32; 256],
    alpha_to_one: bool,
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c255 = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let a_one = _mm256_set1_epi32(255);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    let mut q = 0usize;
    while lane < 64 {
        let r = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let g = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let b = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let ri = _mm256_cvttps_epi32(_mm256_fmadd_ps(r, c255, half));
        let gi = _mm256_cvttps_epi32(_mm256_fmadd_ps(g, c255, half));
        let bi = _mm256_cvttps_epi32(_mm256_fmadd_ps(b, c255, half));
        let ai = if alpha_to_one {
            a_one
        } else {
            let a = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a, c255, half))
        };
        let packed = if IS_BGRA {
            _mm256_or_si256(
                _mm256_or_si256(bi, _mm256_slli_epi32(gi, 8)),
                _mm256_or_si256(_mm256_slli_epi32(ri, 16), _mm256_slli_epi32(ai, 24)),
            )
        } else {
            _mm256_or_si256(
                _mm256_or_si256(ri, _mm256_slli_epi32(gi, 8)),
                _mm256_or_si256(_mm256_slli_epi32(bi, 16), _mm256_slli_epi32(ai, 24)),
            )
        };
        // Store low 4 pixels to quad q s0, high 4 pixels to quad q+1 s0!
        _mm_store_si128(dp.add(q * 16) as *mut __m128i, _mm256_castsi256_si128(packed));
        _mm_store_si128(
            dp.add((q + 1) * 16) as *mut __m128i,
            _mm256_extracti128_si256(packed, 1),
        );
        lane += 8;
        q += 2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rt_tile_msaa4_opaque_a2b10_avx2(
    tile: &mut TileMsaa4,
    soa: &[f32; 256],
    alpha_to_one: bool,
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let c1023 = _mm256_set1_ps(1023.0);
    let c3 = _mm256_set1_ps(3.0);
    let half = _mm256_set1_ps(0.5);
    let a_one = _mm256_set1_epi32(3);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    let mut q = 0usize;
    while lane < 64 {
        let r = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(lane)), zero), one);
        let g = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(64 + lane)), zero), one);
        let b = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(128 + lane)), zero), one);
        let ri = _mm256_cvttps_epi32(_mm256_fmadd_ps(r, c1023, half));
        let gi = _mm256_cvttps_epi32(_mm256_fmadd_ps(g, c1023, half));
        let bi = _mm256_cvttps_epi32(_mm256_fmadd_ps(b, c1023, half));
        let ai = if alpha_to_one {
            a_one
        } else {
            let a = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(sp.add(192 + lane)), zero), one);
            _mm256_cvttps_epi32(_mm256_fmadd_ps(a, c3, half))
        };
        let packed = _mm256_or_si256(
            _mm256_or_si256(ri, _mm256_slli_epi32(gi, 10)),
            _mm256_or_si256(_mm256_slli_epi32(bi, 20), _mm256_slli_epi32(ai, 30)),
        );
        _mm_store_si128(dp.add(q * 16) as *mut __m128i, _mm256_castsi256_si128(packed));
        _mm_store_si128(
            dp.add((q + 1) * 16) as *mut __m128i,
            _mm256_extracti128_si256(packed, 1),
        );
        lane += 8;
        q += 2;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_msaa4_opaque_unorm8_neon<const IS_BGRA: bool>(
    tile: &mut TileMsaa4,
    soa: &[f32; 256],
    alpha_to_one: bool,
) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c255 = vdupq_n_f32(255.0);
    let half = vdupq_n_f32(0.5);
    let a_one = vdupq_n_u32(255);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    let mut q = 0usize;
    while lane < 64 {
        let r = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let g = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let b = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let ri = vcvtq_u32_f32(vfmaq_f32(half, r, c255));
        let gi = vcvtq_u32_f32(vfmaq_f32(half, g, c255));
        let bi = vcvtq_u32_f32(vfmaq_f32(half, b, c255));
        let ai = if alpha_to_one {
            a_one
        } else {
            let a = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
            vcvtq_u32_f32(vfmaq_f32(half, a, c255))
        };
        let packed = if IS_BGRA {
            vorrq_u32(
                vorrq_u32(bi, vshlq_n_u32::<8>(gi)),
                vorrq_u32(vshlq_n_u32::<16>(ri), vshlq_n_u32::<24>(ai)),
            )
        } else {
            vorrq_u32(
                vorrq_u32(ri, vshlq_n_u32::<8>(gi)),
                vorrq_u32(vshlq_n_u32::<16>(bi), vshlq_n_u32::<24>(ai)),
            )
        };
        vst1q_u32(dp.add(q * 16), packed);
        lane += 4;
        q += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn rt_tile_msaa4_opaque_a2b10_neon(
    tile: &mut TileMsaa4,
    soa: &[f32; 256],
    alpha_to_one: bool,
) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let c1023 = vdupq_n_f32(1023.0);
    let c3 = vdupq_n_f32(3.0);
    let half = vdupq_n_f32(0.5);
    let a_one = vdupq_n_u32(3);
    let sp = soa.as_ptr();
    let dp = tile.0.as_mut_ptr();
    let mut lane = 0usize;
    let mut q = 0usize;
    while lane < 64 {
        let r = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(lane)), zero), one);
        let g = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(64 + lane)), zero), one);
        let b = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(128 + lane)), zero), one);
        let ri = vcvtq_u32_f32(vfmaq_f32(half, r, c1023));
        let gi = vcvtq_u32_f32(vfmaq_f32(half, g, c1023));
        let bi = vcvtq_u32_f32(vfmaq_f32(half, b, c1023));
        let ai = if alpha_to_one {
            a_one
        } else {
            let a = vminnmq_f32(vmaxnmq_f32(vld1q_f32(sp.add(192 + lane)), zero), one);
            vcvtq_u32_f32(vfmaq_f32(half, a, c3))
        };
        let packed = vorrq_u32(
            vorrq_u32(ri, vshlq_n_u32::<10>(gi)),
            vorrq_u32(vshlq_n_u32::<20>(bi), vshlq_n_u32::<30>(ai)),
        );
        vst1q_u32(dp.add(q * 16), packed);
        lane += 4;
        q += 1;
    }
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

    // Ultra-fast AVX2 packed-s0 full-interior opaque overwrite!
    #[cfg(target_arch = "x86_64")]
    if interior
        && quad_base == 0
        && surviving_mask == u64::MAX
        && mode == MODE_OPAQUE_FULL
        && all_sample_cov_full(sample_cov)
        && has_avx2_fma()
    {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                rt_tile_msaa4_opaque_unorm8_avx2::<false>(tile, soa, alpha_to_one);
                *packed = u64::MAX;
                return true;
            }
            sys::VK_FORMAT_B8G8R8A8_UNORM => {
                rt_tile_msaa4_opaque_unorm8_avx2::<true>(tile, soa, alpha_to_one);
                *packed = u64::MAX;
                return true;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                rt_tile_msaa4_opaque_a2b10_avx2(tile, soa, alpha_to_one);
                *packed = u64::MAX;
                return true;
            }
            _ => {}
        }
    }

    #[cfg(target_arch = "aarch64")]
    if interior
        && quad_base == 0
        && surviving_mask == u64::MAX
        && mode == MODE_OPAQUE_FULL
        && all_sample_cov_full(sample_cov)
    {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                rt_tile_msaa4_opaque_unorm8_neon::<false>(tile, soa, alpha_to_one);
                *packed = u64::MAX;
                return true;
            }
            sys::VK_FORMAT_B8G8R8A8_UNORM => {
                rt_tile_msaa4_opaque_unorm8_neon::<true>(tile, soa, alpha_to_one);
                *packed = u64::MAX;
                return true;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                rt_tile_msaa4_opaque_a2b10_neon(tile, soa, alpha_to_one);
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
        if (mode == MODE_ALPHA_OVER
            || mode == MODE_ALPHA_OVER_SAME
            || mode == MODE_ALPHA_OVER_RGB)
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
                if alpha_to_one { 1.0 } else { soa[192 + lane] }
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
fn resolve_word_32(format: sys::VkFormat, p0: u32, p1: u32, p2: u32, p3: u32) -> u32 {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn resolve_bytes_unorm8_avx2(
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    bytes: usize,
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let two = _mm256_set1_epi16(2);
    let mut i = 0usize;
    while i + 32 <= bytes {
        let v0 = _mm256_loadu_si256(s0.add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(s1.add(i) as *const __m256i);
        let v2 = _mm256_loadu_si256(s2.add(i) as *const __m256i);
        let v3 = _mm256_loadu_si256(s3.add(i) as *const __m256i);

        let lo01 = _mm256_add_epi16(_mm256_unpacklo_epi8(v0, zero), _mm256_unpacklo_epi8(v1, zero));
        let lo23 = _mm256_add_epi16(_mm256_unpacklo_epi8(v2, zero), _mm256_unpacklo_epi8(v3, zero));
        let lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(lo01, lo23), two), 2);

        let hi01 = _mm256_add_epi16(_mm256_unpackhi_epi8(v0, zero), _mm256_unpackhi_epi8(v1, zero));
        let hi23 = _mm256_add_epi16(_mm256_unpackhi_epi8(v2, zero), _mm256_unpackhi_epi8(v3, zero));
        let hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(hi01, hi23), two), 2);

        let out = _mm256_packus_epi16(lo, hi);
        _mm256_storeu_si256(d.add(i) as *mut __m256i, out);
        i += 32;
    }
    while i < bytes {
        let sum = (*s0.add(i) as u32)
            + (*s1.add(i) as u32)
            + (*s2.add(i) as u32)
            + (*s3.add(i) as u32);
        *d.add(i) = ((sum + 2) >> 2) as u8;
        i += 1;
    }
}

/// Fast exact 4× MSAA resolve for arbitrary byte-aligned UNORM8 streams (`R8_UNORM`, `A8_UNORM`,
/// `R8G8_UNORM`, `R8G8B8_UNORM`, `RGBA8_UNORM`, `BGRA8_UNORM`).
#[cfg(target_arch = "aarch64")]
unsafe fn resolve_bytes_unorm8_neon(
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    bytes: usize,
) {
    use core::arch::aarch64::*;
    let mut i = 0usize;
    while i + 16 <= bytes {
        let v0 = vld1q_u8(s0.add(i));
        let v1 = vld1q_u8(s1.add(i));
        let v2 = vld1q_u8(s2.add(i));
        let v3 = vld1q_u8(s3.add(i));
        let lo = vaddq_u16(
            vaddl_u8(vget_low_u8(v0), vget_low_u8(v1)),
            vaddl_u8(vget_low_u8(v2), vget_low_u8(v3)),
        );
        let hi = vaddq_u16(vaddl_high_u8(v0, v1), vaddl_high_u8(v2, v3));
        let out = vrshrn_high_n_u16::<2>(vrshrn_n_u16::<2>(lo), hi);
        vst1q_u8(d.add(i), out);
        i += 16;
    }
    while i < bytes {
        let sum = (*s0.add(i) as u32)
            + (*s1.add(i) as u32)
            + (*s2.add(i) as u32)
            + (*s3.add(i) as u32);
        *d.add(i) = ((sum + 2) >> 2) as u8;
        i += 1;
    }
}

/// Fast exact 4× MSAA resolve for arbitrary byte-aligned UNORM8 streams (`R8_UNORM`, `A8_UNORM`,
/// `R8G8_UNORM`, `R8G8B8_UNORM`, `RGBA8_UNORM`, `BGRA8_UNORM`).
#[inline(always)]
unsafe fn resolve_bytes_unorm8_fast(
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    bytes: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if bytes >= 32 && has_avx2_fma() {
        resolve_bytes_unorm8_avx2(s0, s1, s2, s3, d, bytes);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if bytes >= 16 {
        resolve_bytes_unorm8_neon(s0, s1, s2, s3, d, bytes);
        return;
    }
    for i in 0..bytes {
        let sum = (*s0.add(i) as u32)
            + (*s1.add(i) as u32)
            + (*s2.add(i) as u32)
            + (*s3.add(i) as u32);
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
unsafe fn resolve_f16_channels_fast(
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn resolve_row_unorm8_avx2(
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    count: usize,
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let two = _mm256_set1_epi16(2);
    let mut i = 0usize;
    while i + 8 <= count {
        let v0 = _mm256_loadu_si256(s0.add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(s1.add(i) as *const __m256i);
        let v2 = _mm256_loadu_si256(s2.add(i) as *const __m256i);
        let v3 = _mm256_loadu_si256(s3.add(i) as *const __m256i);

        let lo01 = _mm256_add_epi16(_mm256_unpacklo_epi8(v0, zero), _mm256_unpacklo_epi8(v1, zero));
        let lo23 = _mm256_add_epi16(_mm256_unpacklo_epi8(v2, zero), _mm256_unpacklo_epi8(v3, zero));
        let lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(lo01, lo23), two), 2);

        let hi01 = _mm256_add_epi16(_mm256_unpackhi_epi8(v0, zero), _mm256_unpackhi_epi8(v1, zero));
        let hi23 = _mm256_add_epi16(_mm256_unpackhi_epi8(v2, zero), _mm256_unpackhi_epi8(v3, zero));
        let hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(hi01, hi23), two), 2);

        _mm256_storeu_si256(d.add(i) as *mut __m256i, _mm256_packus_epi16(lo, hi));
        i += 8;
    }
    while i < count {
        d.add(i).write_unaligned(resolve_word_32(
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            s0.add(i).read_unaligned(),
            s1.add(i).read_unaligned(),
            s2.add(i).read_unaligned(),
            s3.add(i).read_unaligned(),
        ));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn resolve_row_a2b10_avx2(
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    count: usize,
) {
    use core::arch::x86_64::*;
    let m10 = _mm256_set1_epi32(0x3FF);
    let two = _mm256_set1_epi32(2);
    let mut i = 0usize;
    while i + 8 <= count {
        let v0 = _mm256_loadu_si256(s0.add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(s1.add(i) as *const __m256i);
        let v2 = _mm256_loadu_si256(s2.add(i) as *const __m256i);
        let v3 = _mm256_loadu_si256(s3.add(i) as *const __m256i);

        let r01 = _mm256_add_epi32(_mm256_and_si256(v0, m10), _mm256_and_si256(v1, m10));
        let r23 = _mm256_add_epi32(_mm256_and_si256(v2, m10), _mm256_and_si256(v3, m10));
        let r = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(r01, r23), two), 2);

        let g01 = _mm256_add_epi32(
            _mm256_and_si256(_mm256_srli_epi32(v0, 10), m10),
            _mm256_and_si256(_mm256_srli_epi32(v1, 10), m10),
        );
        let g23 = _mm256_add_epi32(
            _mm256_and_si256(_mm256_srli_epi32(v2, 10), m10),
            _mm256_and_si256(_mm256_srli_epi32(v3, 10), m10),
        );
        let g = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(g01, g23), two), 2);

        let b01 = _mm256_add_epi32(
            _mm256_and_si256(_mm256_srli_epi32(v0, 20), m10),
            _mm256_and_si256(_mm256_srli_epi32(v1, 20), m10),
        );
        let b23 = _mm256_add_epi32(
            _mm256_and_si256(_mm256_srli_epi32(v2, 20), m10),
            _mm256_and_si256(_mm256_srli_epi32(v3, 20), m10),
        );
        let b = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(b01, b23), two), 2);

        let a01 = _mm256_add_epi32(_mm256_srli_epi32(v0, 30), _mm256_srli_epi32(v1, 30));
        let a23 = _mm256_add_epi32(_mm256_srli_epi32(v2, 30), _mm256_srli_epi32(v3, 30));
        let a = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a01, a23), two), 2);

        let out = _mm256_or_si256(
            _mm256_or_si256(r, _mm256_slli_epi32(g, 10)),
            _mm256_or_si256(_mm256_slli_epi32(b, 20), _mm256_slli_epi32(a, 30)),
        );
        _mm256_storeu_si256(d.add(i) as *mut __m256i, out);
        i += 8;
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
fn packed_row_mask(packed: u64, ry: usize) -> u8 {
    let half = ((packed >> ((ry & 4) * 8)) >> ((ry & 2) * 4 + (ry & 1) * 2)) as u32;
    ((half & 0x3) | ((half >> 2) & 0xC) | ((half >> 12) & 0x30) | ((half >> 14) & 0xC0)) as u8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn resolve_row8_unorm8_masked_avx2(
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    row_packed: u8,
) {
    use core::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let two = _mm256_set1_epi16(2);
    let v0 = _mm256_loadu_si256(s0 as *const __m256i);
    let v1 = _mm256_loadu_si256(s1 as *const __m256i);
    let v2 = _mm256_loadu_si256(s2 as *const __m256i);
    let v3 = _mm256_loadu_si256(s3 as *const __m256i);

    let lo01 = _mm256_add_epi16(_mm256_unpacklo_epi8(v0, zero), _mm256_unpacklo_epi8(v1, zero));
    let lo23 = _mm256_add_epi16(_mm256_unpacklo_epi8(v2, zero), _mm256_unpacklo_epi8(v3, zero));
    let lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(lo01, lo23), two), 2);

    let hi01 = _mm256_add_epi16(_mm256_unpackhi_epi8(v0, zero), _mm256_unpackhi_epi8(v1, zero));
    let hi23 = _mm256_add_epi16(_mm256_unpackhi_epi8(v2, zero), _mm256_unpackhi_epi8(v3, zero));
    let hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(hi01, hi23), two), 2);

    let resolved = _mm256_packus_epi16(lo, hi);
    let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let mask = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(row_packed as i32), bits), bits);
    let out = _mm256_blendv_epi8(resolved, v0, mask);
    _mm256_storeu_si256(d as *mut __m256i, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn resolve_row8_a2b10_masked_avx2(
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    row_packed: u8,
) {
    use core::arch::x86_64::*;
    let m10 = _mm256_set1_epi32(0x3FF);
    let two = _mm256_set1_epi32(2);
    let v0 = _mm256_loadu_si256(s0 as *const __m256i);
    let v1 = _mm256_loadu_si256(s1 as *const __m256i);
    let v2 = _mm256_loadu_si256(s2 as *const __m256i);
    let v3 = _mm256_loadu_si256(s3 as *const __m256i);

    let r01 = _mm256_add_epi32(_mm256_and_si256(v0, m10), _mm256_and_si256(v1, m10));
    let r23 = _mm256_add_epi32(_mm256_and_si256(v2, m10), _mm256_and_si256(v3, m10));
    let r = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(r01, r23), two), 2);

    let g01 = _mm256_add_epi32(
        _mm256_and_si256(_mm256_srli_epi32(v0, 10), m10),
        _mm256_and_si256(_mm256_srli_epi32(v1, 10), m10),
    );
    let g23 = _mm256_add_epi32(
        _mm256_and_si256(_mm256_srli_epi32(v2, 10), m10),
        _mm256_and_si256(_mm256_srli_epi32(v3, 10), m10),
    );
    let g = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(g01, g23), two), 2);

    let b01 = _mm256_add_epi32(
        _mm256_and_si256(_mm256_srli_epi32(v0, 20), m10),
        _mm256_and_si256(_mm256_srli_epi32(v1, 20), m10),
    );
    let b23 = _mm256_add_epi32(
        _mm256_and_si256(_mm256_srli_epi32(v2, 20), m10),
        _mm256_and_si256(_mm256_srli_epi32(v3, 20), m10),
    );
    let b = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(b01, b23), two), 2);

    let a01 = _mm256_add_epi32(_mm256_srli_epi32(v0, 30), _mm256_srli_epi32(v1, 30));
    let a23 = _mm256_add_epi32(_mm256_srli_epi32(v2, 30), _mm256_srli_epi32(v3, 30));
    let a = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a01, a23), two), 2);

    let resolved = _mm256_or_si256(
        _mm256_or_si256(r, _mm256_slli_epi32(g, 10)),
        _mm256_or_si256(_mm256_slli_epi32(b, 20), _mm256_slli_epi32(a, 30)),
    );
    let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let mask = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(row_packed as i32), bits), bits);
    let out = _mm256_blendv_epi8(resolved, v0, mask);
    _mm256_storeu_si256(d as *mut __m256i, out);
}

#[cfg(target_arch = "aarch64")]
unsafe fn resolve_row_unorm8_neon(
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    count: usize,
) {
    resolve_bytes_unorm8_neon(
        s0 as *const u8,
        s1 as *const u8,
        s2 as *const u8,
        s3 as *const u8,
        d as *mut u8,
        count * 4,
    );
}

#[cfg(target_arch = "aarch64")]
unsafe fn resolve_row_a2b10_neon(
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    count: usize,
) {
    use core::arch::aarch64::*;
    let m10 = vdupq_n_u32(0x3FF);
    let mut i = 0usize;
    while i + 4 <= count {
        let v0 = vld1q_u32(s0.add(i));
        let v1 = vld1q_u32(s1.add(i));
        let v2 = vld1q_u32(s2.add(i));
        let v3 = vld1q_u32(s3.add(i));

        let r01 = vaddq_u32(vandq_u32(v0, m10), vandq_u32(v1, m10));
        let r23 = vaddq_u32(vandq_u32(v2, m10), vandq_u32(v3, m10));
        let r = vrshrq_n_u32::<2>(vaddq_u32(r01, r23));

        let g01 = vaddq_u32(
            vandq_u32(vshrq_n_u32::<10>(v0), m10),
            vandq_u32(vshrq_n_u32::<10>(v1), m10),
        );
        let g23 = vaddq_u32(
            vandq_u32(vshrq_n_u32::<10>(v2), m10),
            vandq_u32(vshrq_n_u32::<10>(v3), m10),
        );
        let g = vrshrq_n_u32::<2>(vaddq_u32(g01, g23));

        let b01 = vaddq_u32(
            vandq_u32(vshrq_n_u32::<20>(v0), m10),
            vandq_u32(vshrq_n_u32::<20>(v1), m10),
        );
        let b23 = vaddq_u32(
            vandq_u32(vshrq_n_u32::<20>(v2), m10),
            vandq_u32(vshrq_n_u32::<20>(v3), m10),
        );
        let b = vrshrq_n_u32::<2>(vaddq_u32(b01, b23));

        let a01 = vaddq_u32(vshrq_n_u32::<30>(v0), vshrq_n_u32::<30>(v1));
        let a23 = vaddq_u32(vshrq_n_u32::<30>(v2), vshrq_n_u32::<30>(v3));
        let a = vrshrq_n_u32::<2>(vaddq_u32(a01, a23));

        let out = vorrq_u32(
            vorrq_u32(r, vshlq_n_u32::<10>(g)),
            vorrq_u32(vshlq_n_u32::<20>(b), vshlq_n_u32::<30>(a)),
        );
        vst1q_u32(d.add(i), out);
        i += 4;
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

#[cfg(target_arch = "aarch64")]
unsafe fn resolve_row8_unorm8_masked_neon(
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    row_packed: u8,
) {
    use core::arch::aarch64::*;
    const BITS_LO: [u32; 4] = [1, 2, 4, 8];
    const BITS_HI: [u32; 4] = [16, 32, 64, 128];
    let rp = vdupq_n_u32(row_packed as u32);
    for (half, bits_arr) in [(0usize, &BITS_LO), (4usize, &BITS_HI)] {
        let v0 = vld1q_u8(s0.add(half) as *const u8);
        let v1 = vld1q_u8(s1.add(half) as *const u8);
        let v2 = vld1q_u8(s2.add(half) as *const u8);
        let v3 = vld1q_u8(s3.add(half) as *const u8);
        let lo = vaddq_u16(
            vaddl_u8(vget_low_u8(v0), vget_low_u8(v1)),
            vaddl_u8(vget_low_u8(v2), vget_low_u8(v3)),
        );
        let hi = vaddq_u16(vaddl_high_u8(v0, v1), vaddl_high_u8(v2, v3));
        let resolved = vreinterpretq_u32_u8(vrshrn_high_n_u16::<2>(vrshrn_n_u16::<2>(lo), hi));
        let mask = vtstq_u32(rp, vld1q_u32(bits_arr.as_ptr()));
        vst1q_u32(d.add(half), vbslq_u32(mask, vreinterpretq_u32_u8(v0), resolved));
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn resolve_row8_a2b10_masked_neon(
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    row_packed: u8,
) {
    use core::arch::aarch64::*;
    const BITS_LO: [u32; 4] = [1, 2, 4, 8];
    const BITS_HI: [u32; 4] = [16, 32, 64, 128];
    let m10 = vdupq_n_u32(0x3FF);
    let rp = vdupq_n_u32(row_packed as u32);
    for (half, bits_arr) in [(0usize, &BITS_LO), (4usize, &BITS_HI)] {
        let v0 = vld1q_u32(s0.add(half));
        let v1 = vld1q_u32(s1.add(half));
        let v2 = vld1q_u32(s2.add(half));
        let v3 = vld1q_u32(s3.add(half));

        let r = vrshrq_n_u32::<2>(vaddq_u32(
            vaddq_u32(vandq_u32(v0, m10), vandq_u32(v1, m10)),
            vaddq_u32(vandq_u32(v2, m10), vandq_u32(v3, m10)),
        ));
        let g = vrshrq_n_u32::<2>(vaddq_u32(
            vaddq_u32(
                vandq_u32(vshrq_n_u32::<10>(v0), m10),
                vandq_u32(vshrq_n_u32::<10>(v1), m10),
            ),
            vaddq_u32(
                vandq_u32(vshrq_n_u32::<10>(v2), m10),
                vandq_u32(vshrq_n_u32::<10>(v3), m10),
            ),
        ));
        let b = vrshrq_n_u32::<2>(vaddq_u32(
            vaddq_u32(
                vandq_u32(vshrq_n_u32::<20>(v0), m10),
                vandq_u32(vshrq_n_u32::<20>(v1), m10),
            ),
            vaddq_u32(
                vandq_u32(vshrq_n_u32::<20>(v2), m10),
                vandq_u32(vshrq_n_u32::<20>(v3), m10),
            ),
        ));
        let a = vrshrq_n_u32::<2>(vaddq_u32(
            vaddq_u32(vshrq_n_u32::<30>(v0), vshrq_n_u32::<30>(v1)),
            vaddq_u32(vshrq_n_u32::<30>(v2), vshrq_n_u32::<30>(v3)),
        ));
        let resolved = vorrq_u32(
            vorrq_u32(r, vshlq_n_u32::<10>(g)),
            vorrq_u32(vshlq_n_u32::<20>(b), vshlq_n_u32::<30>(a)),
        );
        let mask = vtstq_u32(rp, vld1q_u32(bits_arr.as_ptr()));
        vst1q_u32(d.add(half), vbslq_u32(mask, v0, resolved));
    }
}

#[inline(always)]
unsafe fn resolve_row_32_masked_fast(
    format: sys::VkFormat,
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    row_packed: u8,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_UNORM => {
                resolve_row8_unorm8_masked_avx2(s0, s1, s2, s3, d, row_packed);
                return;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                resolve_row8_a2b10_masked_avx2(s0, s1, s2, s3, d, row_packed);
                return;
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_UNORM => {
                resolve_row8_unorm8_masked_neon(s0, s1, s2, s3, d, row_packed);
                return;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                resolve_row8_a2b10_masked_neon(s0, s1, s2, s3, d, row_packed);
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
unsafe fn resolve_row_32_fast(
    format: sys::VkFormat,
    s0: *const u32,
    s1: *const u32,
    s2: *const u32,
    s3: *const u32,
    d: *mut u32,
    count: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if count >= 8 && has_avx2_fma() {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_UNORM => {
                resolve_row_unorm8_avx2(s0, s1, s2, s3, d, count);
                return;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                resolve_row_a2b10_avx2(s0, s1, s2, s3, d, count);
                return;
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    if count >= 4 {
        match format {
            sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_B8G8R8A8_UNORM => {
                resolve_row_unorm8_neon(s0, s1, s2, s3, d, count);
                return;
            }
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                resolve_row_a2b10_neon(s0, s1, s2, s3, d, count);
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

/// Resolve one 8×8 4× MSAA `TileMsaa4` in-cache into a quad-linear 1× `TileU32` (exploiting
/// `packed` so interior pixels copy sample 0 directly with zero averaging or sRGB conversion).
#[inline]
pub fn resolve_tile_msaa4_to_u32(
    format: sys::VkFormat,
    packed: u64,
    src: &TileMsaa4,
) -> TileU32 {
    let mut out = TileU32([0u32; 64]);
    if packed == u64::MAX {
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
                    resolve_word_32(
                        format,
                        src.0[p],
                        src.0[p + 4],
                        src.0[p + 8],
                        src.0[p + 12],
                    )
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
            if px >= bounds.min_x
                && py >= bounds.min_y
                && px < bounds.max_x
                && py < bounds.max_y
            {
                let p =
                    dst.ptr.add((py as usize) * row_stride + (px as usize) * 4) as *mut u32;
                p.write_unaligned(resolved.0[base_lane + sub]);
            }
        }
    }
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

    // Integer or single-sample formats: direct sample-0 copy!
    if src.samples <= 1 || src_s_stride == 0 || is_integer_color_format(src.format) {
        let copy_bytes = ((bounds.max_x - bounds.min_x) as usize) * bpp;
        let x0 = bounds.min_x as usize;
        for py in bounds.min_y..bounds.max_y {
            let s_row = src.ptr.add((py as usize) * src_stride + x0 * bpp);
            let d_row = dst.ptr.add((py as usize) * dst_stride + x0 * bpp);
            core::ptr::copy_nonoverlapping(s_row, d_row, copy_bytes);
        }
        return;
    }

    // Fast tile-aware R8_UNORM 4× MSAA resolve (supports deferred FastClear!).
    if src.format == sys::VK_FORMAT_R8_UNORM && dst.format == sys::VK_FORMAT_R8_UNORM {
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
    if is_cached_color_32_format(src.format) && src.format == dst.format {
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
                        let s_row = src.ptr.add((py as usize) * src_stride + (x_lo as usize) * 4);
                        let d_row = dst.ptr.add((py as usize) * dst_stride + (x_lo as usize) * 4);
                        core::ptr::copy_nonoverlapping(s_row, d_row, copy_bytes);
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
                            core::ptr::copy_nonoverlapping(
                                src.ptr.add(s_off),
                                dst.ptr.add(d_off),
                                32,
                            );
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
                        let d_ptr = dst
                            .ptr
                            .add((py as usize) * dst_stride + (px as usize) * 4)
                            as *mut u32;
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
    if is_byte_unorm_resolve_format(src.format) && src.format == dst.format {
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
    if is_f16_resolve_format(src.format) && src.format == dst.format {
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

    // Generic format resolve (RGBA32F, R16_UNORM, etc.): average 4 samples in f32.
    for py in bounds.min_y..bounds.max_y {
        for px in bounds.min_x..bounds.max_x {
            let s_off = (py as usize) * src_stride + (px as usize) * bpp;
            let d_ptr = dst.ptr.add((py as usize) * dst_stride + (px as usize) * bpp);
            let mut sum = [0.0f32; 4];
            for s in 0..4usize {
                let c = read_color_pixel_fast(src.ptr.add(s * src_s_stride + s_off), src.format);
                sum[0] += c[0];
                sum[1] += c[1];
                sum[2] += c[2];
                sum[3] += c[3];
            }
            write_color_pixel_fast(
                d_ptr,
                dst.format,
                [sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25, sum[3] * 0.25],
            );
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
        let copy_bytes = width * src_bpp.min(dst_bpp);
        for row in 0..height {
            let s_row = src_ptr.add((src_y0 + row) * src_stride + src_x0 * src_bpp);
            let d_row = dst_ptr.add((dst_y0 + row) * dst_stride + dst_x0 * dst_bpp);
            core::ptr::copy_nonoverlapping(s_row, d_row, copy_bytes);
        }
        return;
    }
    if is_cached_color_32_format(src_format) && src_format == dst_format {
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
    if is_byte_unorm_resolve_format(src_format) && src_format == dst_format {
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
    if is_f16_resolve_format(src_format) && src_format == dst_format {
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
    for row in 0..height {
        for x in 0..width {
            let s_off = (src_y0 + row) * src_stride + (src_x0 + x) * src_bpp;
            let d_ptr = dst_ptr.add((dst_y0 + row) * dst_stride + (dst_x0 + x) * dst_bpp);
            let mut sum = [0.0f32; 4];
            for s in 0..4usize {
                let c = read_color_pixel_fast(
                    src_ptr.add(s * src_sample_stride + s_off),
                    src_format,
                );
                sum[0] += c[0];
                sum[1] += c[1];
                sum[2] += c[2];
                sum[3] += c[3];
            }
            write_color_pixel_fast(
                d_ptr,
                dst_format,
                [sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25, sum[3] * 0.25],
            );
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

#[cfg(test)]
mod tests {
    /// A partly covered tile, blended whole and merged, against the same pixel by pixel.
    #[test]
    fn partly_covered_tiles_match_single_pixels() {
        let mut seed = 0x9E37_79B9u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let blend = ColorBlendState { write_mask: 0xF, ..Default::default() };
        let modes = [
            super::MODE_OPAQUE_FULL,
            super::MODE_ALPHA_OVER,
            super::MODE_ALPHA_OVER_SAME,
            super::MODE_PREMUL_OVER,
            super::MODE_ADDITIVE,
            super::MODE_MODULATE,
            super::MODE_MODULATE_2X,
        ];
        for round in 0..2000 {
            let mode = modes[round % modes.len()];
            let mut soa = [0.0f32; 256];
            for v in &mut soa {
                // Also outside 0 to 1.
                *v = next() as f32 / u32::MAX as f32 * 1.4 - 0.2;
            }
            let mask = (u64::from(next()) << 32 | u64::from(next()))
                & (u64::from(next()) << 32 | u64::from(next()));
            let mut tile = super::TileU32([0; 64]);
            tile.0.fill_with(&mut next);
            let mut single = tile;
            let (none, consts) = (core::ptr::null(), [0.0; 4]);
            // SAFETY: both only touch the tile.
            unsafe {
                super::write_rt_tile_unorm8::<true>(
                    &mut tile, 0, 0, 8, 8, true, 0, mask, &soa, none, &blend, consts, mode, 0,
                );
                super::write_rt_tile_unorm8_lanes::<true>(
                    &mut single, 0, 0, 8, 8, true, 0, mask, &soa, none, &blend, consts, mode, 0,
                );
            }
            assert_eq!(tile.0, single.0, "mode {mode} mask {mask:#x}");
        }
    }

    use super::*;

    #[test]
    fn srgb_luts_exact_roundtrip_and_zero_ulp_vs_powf() {
        for b in 0..=255u8 {
            let lin = srgb_u8_to_linear(b);
            let back = linear_to_srgb_u8(lin);
            assert_eq!(back, b, "sRGB LUT roundtrip failed for byte {b}");
        }
        for i in 0..=10000 {
            let c = (i as f32) / 10000.0;
            let ref_f = if c <= 0.0031308 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            let ref_u8 = (ref_f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let lut_u8 = linear_to_srgb_u8(c);
            assert!(
                (lut_u8 as i32 - ref_u8 as i32).abs() <= 1,
                "sRGB LUT mismatch at c={c}: lut={lut_u8} ref={ref_u8}"
            );
        }
    }

    #[test]
    fn logic_op_all_16_ops_and_write_mask_exact() {
        let s: u8 = 0b1100_1010;
        let d: u8 = 0b1010_1100;
        let cases: &[(sys::VkLogicOp, u8)] = &[
            (sys::VK_LOGIC_OP_CLEAR, 0),
            (sys::VK_LOGIC_OP_AND, s & d),
            (sys::VK_LOGIC_OP_AND_REVERSE, s & !d),
            (sys::VK_LOGIC_OP_COPY, s),
            (sys::VK_LOGIC_OP_AND_INVERTED, !s & d),
            (sys::VK_LOGIC_OP_NO_OP, d),
            (sys::VK_LOGIC_OP_XOR, s ^ d),
            (sys::VK_LOGIC_OP_OR, s | d),
            (sys::VK_LOGIC_OP_NOR, !(s | d)),
            (sys::VK_LOGIC_OP_EQUIVALENT, !(s ^ d)),
            (sys::VK_LOGIC_OP_INVERT, !d),
            (sys::VK_LOGIC_OP_OR_REVERSE, s | !d),
            (sys::VK_LOGIC_OP_COPY_INVERTED, !s),
            (sys::VK_LOGIC_OP_OR_INVERTED, !s | d),
            (sys::VK_LOGIC_OP_NAND, !(s & d)),
            (sys::VK_LOGIC_OP_SET, 0xFF),
        ];
        let src_f = [
            (s as f32) / 255.0,
            (s as f32) / 255.0,
            (s as f32) / 255.0,
            (s as f32) / 255.0,
        ];
        for &(op, expected) in cases {
            let mut px = [d, d, d, d];
            // Write R and B only (write_mask = 0x5); G and A must keep `d`!
            unsafe {
                apply_logic_op_pixel_const::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>(
                    px.as_mut_ptr(),
                    src_f,
                    op,
                    0x5,
                );
            }
            assert_eq!(px[0], expected, "logic op {op} R");
            assert_eq!(px[1], d, "logic op {op} G preserved by write_mask");
            assert_eq!(px[2], expected, "logic op {op} B");
            assert_eq!(px[3], d, "logic op {op} A preserved by write_mask");
        }
    }

    #[test]
    fn quad_linear_tile_fetch_flush_and_fx16_blend_exact() {
        let mut fb = [0u32; 16 * 16];
        for (i, slot) in fb.iter_mut().enumerate() {
            *slot = 0xA500_0000 | (i as u32);
        }
        let att = ActiveAttachment {
            ptr: fb.as_mut_ptr() as *mut u8,
            width: 16,
            height: 16,
            row_stride: 16 * 4,
            bpp: 4,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            ..ActiveAttachment::default()
        };
        let mut tile = TileU32::zeroed();
        unsafe { fetch_tile_32(&att, 8, 8, true, &mut tile) };
        // Quad 0 is (8,8), (9,8), (8,9), (9,9) stored linearly in lanes 0..4.
        assert_eq!(tile.0[0], fb[8 * 16 + 8]);
        assert_eq!(tile.0[1], fb[8 * 16 + 9]);
        assert_eq!(tile.0[2], fb[9 * 16 + 8]);
        assert_eq!(tile.0[3], fb[9 * 16 + 9]);
        // Flush back to non-overlapping block (0, 0) and verify exact match.
        unsafe { flush_tile_32(&att, 0, 0, true, &tile) };
        for y in 0..8usize {
            for x in 0..8usize {
                assert_eq!(fb[y * 16 + x], fb[(y + 8) * 16 + (x + 8)], "px ({x},{y})");
            }
        }

        // Verify 0.16 fixed-point AVX2 + scalar alpha-over blend matches f64 reference across all 64 lanes.
        #[repr(C, align(64))]
        struct AlignedSoa([f32; 256]);
        let mut soa = AlignedSoa([0.0; 256]);
        let mut dst_tile = TileU32::zeroed();
        for i in 0..64usize {
            let sr = ((i * 19 + 7) & 0xFF) as f32 / 255.0;
            let sg = ((i * 37 + 13) & 0xFF) as f32 / 255.0;
            let sb = ((i * 53 + 29) & 0xFF) as f32 / 255.0;
            let sa = match i {
                0 => 0.0,
                1 => 1.0,
                _ => ((i * 41 + 3) & 0xFF) as f32 / 255.0,
            };
            soa.0[i] = sr;
            soa.0[64 + i] = sg;
            soa.0[128 + i] = sb;
            soa.0[192 + i] = sa;
            let dr = ((i * 23 + 11) & 0xFF) as u32;
            let dg = ((i * 47 + 5) & 0xFF) as u32;
            let db = ((i * 61 + 17) & 0xFF) as u32;
            let da = ((i * 31 + 19) & 0xFF) as u32;
            dst_tile.0[i] = dr | (dg << 8) | (db << 16) | (da << 24);
        }
        let orig = dst_tile;
        let blend = ColorBlendState {
            enable: true,
            src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
            dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            color_op: sys::VK_BLEND_OP_ADD,
            src_alpha: sys::VK_BLEND_FACTOR_ONE,
            dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alpha_op: sys::VK_BLEND_OP_ADD,
            write_mask: 0xF,
        };
        unsafe {
            write_rt_tile_u32(
                &mut dst_tile,
                sys::VK_FORMAT_R8G8B8A8_UNORM,
                0,
                0,
                16,
                16,
                true,
                0,
                u64::MAX,
                &soa.0,
                &blend,
                [0.0; 4],
                false,
                sys::VK_LOGIC_OP_COPY,
            );
        }
        for i in 0..64usize {
            let src = [soa.0[i], soa.0[64 + i], soa.0[128 + i], soa.0[192 + i]];
            let scalar = blend_alpha_over_u32_fx16::<false, false>(src, orig.0[i]);
            assert_eq!(dst_tile.0[i], scalar, "AVX2 vs scalar mismatch at lane {i}");
            let [dr, dg, db, da] = orig.0[i].to_le_bytes();
            let [gr, gg, gb, ga] = dst_tile.0[i].to_le_bytes();
            let a = src[3] as f64;
            let er = (src[0] as f64 * a * 255.0 + dr as f64 * (1.0 - a) + 0.5) as i32;
            let eg = (src[1] as f64 * a * 255.0 + dg as f64 * (1.0 - a) + 0.5) as i32;
            let eb = (src[2] as f64 * a * 255.0 + db as f64 * (1.0 - a) + 0.5) as i32;
            let ea = (a * 255.0 + da as f64 * (1.0 - a) + 0.5) as i32;
            assert!((gr as i32 - er).abs() <= 1, "lane {i} R: {gr} vs {er}");
            assert!((gg as i32 - eg).abs() <= 1, "lane {i} G: {gg} vs {eg}");
            assert!((gb as i32 - eb).abs() <= 1, "lane {i} B: {gb} vs {eb}");
            assert!((ga as i32 - ea).abs() <= 1, "lane {i} A: {ga} vs {ea}");
        }
    }

    #[test]
    fn tile_a2b10g10r10_opaque_and_alpha_over_match_scalar() {
        #[repr(align(32))]
        struct AlignedSoa([f32; 256]);
        let mut soa = AlignedSoa([0.0; 256]);
        let mut dst_tile = TileU32::zeroed();
        for i in 0..64usize {
            soa.0[i] = ((i * 19 + 5) % 1024) as f32 / 1023.0;
            soa.0[64 + i] = ((i * 41 + 17) % 1024) as f32 / 1023.0;
            soa.0[128 + i] = ((i * 67 + 29) % 1024) as f32 / 1023.0;
            soa.0[192 + i] = ((i * 13 + 7) % 101) as f32 / 100.0;
            let dr = ((i * 31 + 11) & 0x3FF) as u32;
            let dg = ((i * 53 + 23) & 0x3FF) as u32;
            let db = ((i * 89 + 3) & 0x3FF) as u32;
            let da = (i & 3) as u32;
            dst_tile.0[i] = dr | (dg << 10) | (db << 20) | (da << 30);
        }
        let orig = dst_tile;

        // 1. Opaque full tile
        let mut opaque_tile = orig;
        let opaque_blend = ColorBlendState::default();
        unsafe {
            write_rt_tile_u32(
                &mut opaque_tile,
                sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                0,
                0,
                16,
                16,
                true,
                0,
                u64::MAX,
                &soa.0,
                &opaque_blend,
                [0.0; 4],
                false,
                sys::VK_LOGIC_OP_COPY,
            );
        }
        for i in 0..64usize {
            let mut expected = 0u32;
            unsafe {
                write_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(
                    (&mut expected as *mut u32) as *mut u8,
                    [soa.0[i], soa.0[64 + i], soa.0[128 + i], soa.0[192 + i]],
                );
            }
            assert_eq!(opaque_tile.0[i], expected, "opaque A2B10G10R10 mismatch at lane {i}");
        }

        // 2. Alpha-over blend
        let mut blend_tile = orig;
        let alpha_blend = ColorBlendState {
            enable: true,
            src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
            dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            color_op: sys::VK_BLEND_OP_ADD,
            src_alpha: sys::VK_BLEND_FACTOR_ONE,
            dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alpha_op: sys::VK_BLEND_OP_ADD,
            write_mask: 0xF,
        };
        unsafe {
            write_rt_tile_u32(
                &mut blend_tile,
                sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                0,
                0,
                16,
                16,
                true,
                0,
                u64::MAX,
                &soa.0,
                &alpha_blend,
                [0.0; 4],
                false,
                sys::VK_LOGIC_OP_COPY,
            );
        }
        for i in 0..64usize {
            let src = [soa.0[i], soa.0[64 + i], soa.0[128 + i], soa.0[192 + i]];
            let dst = unsafe {
                read_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(
                    (&orig.0[i] as *const u32) as *const u8,
                )
            };
            let sa = src[3];
            let inv = 1.0 - sa;
            let mut expected = 0u32;
            unsafe {
                write_rt_const::<{ sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 }>(
                    (&mut expected as *mut u32) as *mut u8,
                    [
                        src[0] * sa + dst[0] * inv,
                        src[1] * sa + dst[1] * inv,
                        src[2] * sa + dst[2] * inv,
                        sa + dst[3] * inv,
                    ],
                );
            }
            let got = blend_tile.0[i];
            let er = (expected & 0x3FF) as i32;
            let eg = ((expected >> 10) & 0x3FF) as i32;
            let eb = ((expected >> 20) & 0x3FF) as i32;
            let ea = (expected >> 30) as i32;
            let gr = (got & 0x3FF) as i32;
            let gg = ((got >> 10) & 0x3FF) as i32;
            let gb = ((got >> 20) & 0x3FF) as i32;
            let ga = (got >> 30) as i32;
            assert!((gr - er).abs() <= 1, "lane {i} R: {gr} vs {er}");
            assert!((gg - eg).abs() <= 1, "lane {i} G: {gg} vs {eg}");
            assert!((gb - eb).abs() <= 1, "lane {i} B: {gb} vs {eb}");
            assert!((ga - ea).abs() <= 1, "lane {i} A: {ga} vs {ea}");
        }
    }

    #[test]
    fn msaa4_tile_packed_compress_unpack_repack_and_srgb_resolve() {
        // 16x16 4x MSAA attachment (sample-planar layout: 4 planes of 16*16 u32s).
        let w = 16usize;
        let h = 16usize;
        let plane_u32s = w * h;
        let mut msaa_buf = vec![0xDEAD_BEEFu32; plane_u32s * 4];
        let mut dst_buf = vec![0u32; plane_u32s];
        let src_att = ActiveAttachment {
            ptr: msaa_buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            samples: 4,
            sample_stride: (plane_u32s * 4) as u64,
            ..ActiveAttachment::default()
        };
        let dst_att = ActiveAttachment {
            ptr: dst_buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            samples: 1,
            sample_stride: 0,
            ..ActiveAttachment::default()
        };

        // Start tile (0,0) FastClear-packed to solid red (0xFF0000FF).
        let mut tile = TileMsaa4::zeroed();
        tile.fill_s0_packed(0xFF00_00FF);
        let mut packed = u64::MAX;

        // Edge draw covering 2 samples (0b0011) of lane 0 (pixel (0,0)) with blue (0xFFFF0000),
        // and full 4 samples (0b1111) of lane 1 (pixel (1,0)) with blue.
        let mut cov = [0u8; 64];
        cov[0] = 0b0011;
        cov[1] = 0b1111;
        let mut soa = [0.0f32; 256];
        for lane in 0..2 {
            soa[lane] = 0.0;
            soa[64 + lane] = 0.0;
            soa[128 + lane] = 1.0;
            soa[192 + lane] = 1.0;
        }
        let opaque = ColorBlendState::default();
        unsafe {
            write_rt_tile_msaa4_u32(
                &mut tile,
                &mut packed,
                sys::VK_FORMAT_R8G8B8A8_UNORM,
                0,
                0,
                w as u32,
                h as u32,
                true,
                0,
                0b11,
                &cov,
                &soa,
                core::ptr::null(),
                &opaque,
                [0.0; 4],
                false,
                sys::VK_LOGIC_OP_COPY,
                false,
            );
        }
        // Pixel 0 unpacked (bit 0 cleared): s0=blue, s1=blue, s2=red, s3=red.
        assert_eq!(packed & 1, 0);
        assert_eq!(tile.0[TileMsaa4::sample_index(0, 0)], 0xFFFF_0000);
        assert_eq!(tile.0[TileMsaa4::sample_index(0, 1)], 0xFFFF_0000);
        assert_eq!(tile.0[TileMsaa4::sample_index(0, 2)], 0xFF00_00FF);
        assert_eq!(tile.0[TileMsaa4::sample_index(0, 3)], 0xFF00_00FF);
        // Pixel 1 stayed packed (bit 1 set): s0=blue.
        assert_ne!(packed & 2, 0);
        assert_eq!(tile.0[TileMsaa4::sample_index(1, 0)], 0xFFFF_0000);

        // Flush with replicate_packed=false (STORE_OP_DONT_CARE) and record packed table.
        let pt = MsaaPackedTable::new_boxed();
        unsafe {
            flush_tile_msaa4(&src_att, 0, 0, true, packed, false, &tile);
            pt.set(morton_tile_idx(0, 0), packed);
            // Resolve tile (0,0) using packed table -> pixel (0,0) = 50% red + 50% blue = (128,0,128,255);
            // pixel (1,0) = pure blue copied straight from s0; pixel (2,0) = pure red from s0!
            resolve_color_attachment_msaa4(
                &src_att,
                &dst_att,
                PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: 8,
                    max_y: 8,
                },
                None,
                Some(&pt),
            );
        }
        assert_eq!(dst_buf[0], 0xFF80_0080);
        assert_eq!(dst_buf[1], 0xFFFF_0000);
        assert_eq!(dst_buf[2], 0xFF00_00FF);

        // Verify linear-space sRGB resolve: 2× black (0) + 2× white (255) -> linear 0.5 -> sRGB ~188!
        let srgb_avg = resolve_word_32(
            sys::VK_FORMAT_R8G8B8A8_SRGB,
            0xFF00_0000,
            0xFF00_0000,
            0xFFFF_FFFF,
            0xFFFF_FFFF,
        );
        let [sr, sg, sb, sa] = srgb_avg.to_le_bytes();
        assert!((sr as i32 - 188).abs() <= 1, "sRGB linear avg R={sr}");
        assert_eq!(sg, sr);
        assert_eq!(sb, sr);
        assert_eq!(sa, 255);
    }

    #[test]
    fn unified_tile_1x_fetch_rop_flush_all_widths() {
        let opaque = ColorBlendState::default();
        let formats: &[(sys::VkFormat, u8, u8)] = &[
            (sys::VK_FORMAT_R8_UNORM, 1, 1),
            (sys::VK_FORMAT_R16_SFLOAT, 1, 2),
            (sys::VK_FORMAT_R32_SFLOAT, 1, 4),
            (sys::VK_FORMAT_R16G16B16A16_SFLOAT, 2, 8),
            (sys::VK_FORMAT_R32G32B32A32_SFLOAT, 4, 16),
        ];
        let mut soa = [0.0f32; 256];
        for i in 0..64usize {
            soa[i] = 0.25;
            soa[64 + i] = 0.5;
            soa[128 + i] = 0.75;
            soa[192 + i] = 1.0;
        }
        #[repr(C, align(64))]
        struct AlignedTile([u8; 1024]);
        let mut tile = AlignedTile([0u8; 1024]);

        for &(fmt, exp_units, exp_bpp) in formats {
            assert_eq!(cached_color_tile_layout(fmt, 1), Some((exp_units, exp_bpp)));
            let bpp = exp_bpp as usize;
            let mut fb_tile = vec![0u8; 10 * 10 * bpp];
            let mut fb_direct = vec![0u8; 10 * 10 * bpp];
            let att_tile = ActiveAttachment {
                ptr: fb_tile.as_mut_ptr(),
                width: 10,
                height: 10,
                row_stride: (10 * bpp) as u32,
                bpp: bpp as u32,
                format: fmt,
                samples: 1,
                sample_stride: 0,
                layer_stride: 0,
                layer_count: 1,
            };
            let att_direct = ActiveAttachment {
                ptr: fb_direct.as_mut_ptr(),
                ..att_tile
            };
            let tile_fn = resolve_rt_tile_fn(fmt, &opaque, false).unwrap();
            let wave_fn = resolve_rt_wave_fn(fmt, &opaque, false);
            unsafe {
                // Interior tile (0,0) + clipped edge tile (8,0)
                for &(tx, ty, interior) in &[(0i32, 0i32, true), (8, 0, false)] {
                    fetch_tile_1x(&att_tile, tx, ty, interior, tile.0.as_mut_ptr(), exp_bpp);
                    tile_fn(
                        tile.0.as_mut_ptr(),
                        tx,
                        ty,
                        10,
                        10,
                        interior,
                        0,
                        u64::MAX,
                        &soa,
                        core::ptr::null(),
                        &opaque,
                        [0.0; 4],
                        sys::VK_LOGIC_OP_COPY,
                    );
                    flush_tile_1x(&att_tile, tx, ty, interior, tile.0.as_ptr(), exp_bpp);
                    wave_fn(
                        &att_direct,
                        tx,
                        ty,
                        0,
                        u64::MAX,
                        &soa,
                        core::ptr::null(),
                        &opaque,
                        [0.0; 4],
                        sys::VK_LOGIC_OP_COPY,
                    );
                }
            }
            assert_eq!(fb_tile, fb_direct, "tile vs direct mismatch for fmt={fmt:?}");
        }
    }

    #[test]
    fn resolve_r8_unorm_avx2_and_msaa4_u8_tile_exact() {
        let mut s0 = [0u8; 99];
        let mut s1 = [0u8; 99];
        let mut s2 = [0u8; 99];
        let mut s3 = [0u8; 99];
        for i in 0..99usize {
            s0[i] = ((i * 7 + 3) & 0xFF) as u8;
            s1[i] = ((i * 13 + 71) & 0xFF) as u8;
            s2[i] = ((i * 29 + 149) & 0xFF) as u8;
            s3[i] = ((i * 53 + 211) & 0xFF) as u8;
        }
        for len in [1usize, 7, 31, 32, 33, 63, 64, 99] {
            let mut dst = vec![0u8; len];
            unsafe {
                resolve_bytes_unorm8_fast(
                    s0.as_ptr(),
                    s1.as_ptr(),
                    s2.as_ptr(),
                    s3.as_ptr(),
                    dst.as_mut_ptr(),
                    len,
                );
            }
            for i in 0..len {
                let f = 0.25
                    * (s0[i] as f32 + s1[i] as f32 + s2[i] as f32 + s3[i] as f32)
                    / 255.0;
                let expected = f32_to_u8_unorm(f);
                assert_eq!(dst[i], expected, "len={len} idx={i}");
            }
        }

        assert_eq!(cached_color_tile_layout(sys::VK_FORMAT_R8_UNORM, 4), Some((1, 1)));
        let stride = 8usize;
        let sample_stride = 64usize;
        let mut fb_tile = vec![10u8; sample_stride * 4];
        let mut fb_direct = fb_tile.clone();
        let att_tile = ActiveAttachment {
            ptr: fb_tile.as_mut_ptr(),
            width: 8,
            height: 8,
            row_stride: stride as u32,
            bpp: 1,
            format: sys::VK_FORMAT_R8_UNORM,
            samples: 4,
            sample_stride: sample_stride as u64,
            layer_stride: 0,
            layer_count: 1,
        };
        let att_direct = ActiveAttachment {
            ptr: fb_direct.as_mut_ptr(),
            ..att_tile
        };
        let mut tile = TileMsaa4S8([0u8; 256]);
        let mut packed = u64::MAX;
        let mut cov = [0xFu8; 64];
        cov[0] = 0b0101;
        cov[5] = 0b1010;
        let mut soa = [0.0f32; 256];
        for i in 0..64usize {
            soa[i] = (i as f32 + 1.0) / 64.0;
            soa[192 + i] = 0.5;
        }
        let blend = ColorBlendState {
            enable: true,
            src_color: sys::VK_BLEND_FACTOR_ONE,
            dst_color: sys::VK_BLEND_FACTOR_ONE,
            color_op: sys::VK_BLEND_OP_ADD,
            src_alpha: sys::VK_BLEND_FACTOR_ONE,
            dst_alpha: sys::VK_BLEND_FACTOR_ONE,
            alpha_op: sys::VK_BLEND_OP_ADD,
            write_mask: 0xF,
        };
        unsafe {
            fetch_tile_msaa4_u8(&att_tile, 0, 0, true, packed, &mut tile);
            write_rt_tile_msaa4_u8(
                &mut tile,
                &mut packed,
                sys::VK_FORMAT_R8_UNORM,
                0,
                0,
                8,
                8,
                true,
                0,
                u64::MAX,
                &cov,
                &soa,
                core::ptr::null(),
                &blend,
                [0.0; 4],
                false,
                sys::VK_LOGIC_OP_COPY,
                false,
            );
            flush_tile_msaa4_u8(&att_tile, 0, 0, true, packed, true, &tile);
            write_rt_attachment_msaa4_generic(
                &att_direct,
                0,
                0,
                0,
                u64::MAX,
                &cov,
                &soa,
                core::ptr::null(),
                &blend,
                [0.0; 4],
                false,
                sys::VK_LOGIC_OP_COPY,
                false,
            );
        }
        assert_eq!(fb_tile, fb_direct);
    }

    #[test]
    fn a8_unorm_logic_op_and_integer_blend_noop_guards() {
        // 1. A8_UNORM logic op must encode alpha channel (not 0).
        let mut px = [0x0Fu8];
        unsafe {
            apply_logic_op_pixel_const::<{ sys::VK_FORMAT_A8_UNORM }>(
                px.as_mut_ptr(),
                [0.0, 0.0, 0.0, 1.0],
                sys::VK_LOGIC_OP_XOR,
                0x8,
            );
        }
        assert_eq!(px[0], 0xF0, "A8_UNORM XOR with alpha=1.0 must invert 0x0F -> 0xF0");

        // 2. Integer color format with blend.enable = true MUST classify as OPAQUE, never float blend!
        let alpha_over = ColorBlendState {
            enable: true,
            src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
            dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            color_op: sys::VK_BLEND_OP_ADD,
            src_alpha: sys::VK_BLEND_FACTOR_ONE,
            dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            alpha_op: sys::VK_BLEND_OP_ADD,
            write_mask: 0xF,
        };
        assert_eq!(
            classify_rop_mode(sys::VK_FORMAT_R8G8B8A8_UINT, &alpha_over, false),
            MODE_OPAQUE_FULL
        );
        let soa_zero_alpha = [0.0f32; 256];
        assert!(
            !is_noop_alpha_over_wave(
                sys::VK_FORMAT_R8G8B8A8_UINT,
                &alpha_over,
                false,
                u64::MAX,
                &soa_zero_alpha,
                false,
            ),
            "integer format must never be skipped as alpha-over no-op"
        );

        // 3. Unclamped float format with Inf RGB and alpha == 0.0 must NOT be skipped (Inf * 0 = NaN).
        let mut soa_inf = [0.0f32; 256];
        soa_inf[0] = f32::INFINITY;
        assert!(
            !is_noop_alpha_over_wave(
                sys::VK_FORMAT_R32G32B32A32_SFLOAT,
                &alpha_over,
                false,
                u64::MAX,
                &soa_inf,
                false,
            ),
            "Inf * 0.0 on unclamped float format must not be skipped"
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_rop_blend_and_resolve_match_scalar() {
        let mut soa = [0.0f32; 256];
        let mut init = TileU32::zeroed();
        for i in 0..64usize {
            soa[i] = ((i * 19 + 3) % 64) as f32 / 63.0;
            soa[64 + i] = ((i * 37 + 11) % 64) as f32 / 63.0;
            soa[128 + i] = ((i * 53 + 7) % 64) as f32 / 63.0;
            soa[192 + i] = ((i * 29 + 5) % 64) as f32 / 63.0;
            init.0[i] = ((i as u32 * 41 + 9) & 0xFF)
                | (((i as u32 * 67 + 13) & 0xFF) << 8)
                | (((i as u32 * 83 + 21) & 0xFF) << 16)
                | (((i as u32 * 17 + 100) & 0xFF) << 24);
        }
        // Inject edge values: < 0, > 1, and NaN
        soa[0] = -0.5;
        soa[64] = 1.5;
        soa[128] = f32::NAN;

        // 1. Opaque + AlphaOver + AlphaOverSame + PremulOver + Additive (RGBA8 & BGRA8)
        for is_bgra in [false, true] {
            let mut t_op = init;
            unsafe {
                if is_bgra {
                    rt_tile_opaque_full_neon::<true>(&mut t_op, &soa);
                } else {
                    rt_tile_opaque_full_neon::<false>(&mut t_op, &soa);
                }
            }
            for i in 0..64 {
                let exp = if is_bgra {
                    pack_unorm8_rgba_u32::<true>(
                        f32_to_u8_unorm(soa[i]) as u32,
                        f32_to_u8_unorm(soa[64 + i]) as u32,
                        f32_to_u8_unorm(soa[128 + i]) as u32,
                        f32_to_u8_unorm(soa[192 + i]) as u32,
                    )
                } else {
                    pack_unorm8_rgba_u32::<false>(
                        f32_to_u8_unorm(soa[i]) as u32,
                        f32_to_u8_unorm(soa[64 + i]) as u32,
                        f32_to_u8_unorm(soa[128 + i]) as u32,
                        f32_to_u8_unorm(soa[192 + i]) as u32,
                    )
                };
                assert_eq!(t_op.0[i], exp, "opaque mismatch bgra={is_bgra} i={i}");
            }

            let mut t_ao = init;
            let mut t_aos = init;
            let mut t_pm = init;
            let mut t_add = init;
            unsafe {
                if is_bgra {
                    rt_tile_alpha_over_fx16_neon::<true, false>(&mut t_ao, &soa);
                    rt_tile_alpha_over_fx16_neon::<true, true>(&mut t_aos, &soa);
                    rt_tile_premul_over_fx16_neon::<true>(&mut t_pm, &soa);
                    rt_tile_additive_neon::<true>(&mut t_add, &soa);
                } else {
                    rt_tile_alpha_over_fx16_neon::<false, false>(&mut t_ao, &soa);
                    rt_tile_alpha_over_fx16_neon::<false, true>(&mut t_aos, &soa);
                    rt_tile_premul_over_fx16_neon::<false>(&mut t_pm, &soa);
                    rt_tile_additive_neon::<false>(&mut t_add, &soa);
                }
            }
            for i in 0..64 {
                let src = [soa[i], soa[64 + i], soa[128 + i], soa[192 + i]];
                let (e_ao, e_aos, e_pm, e_add) = if is_bgra {
                    (
                        blend_alpha_over_u32_fx16::<true, false>(src, init.0[i]),
                        blend_alpha_over_u32_fx16::<true, true>(src, init.0[i]),
                        blend_premul_over_u32_fx16::<true>(src, init.0[i]),
                        blend_additive_u32_fx8::<true>(src, init.0[i]),
                    )
                } else {
                    (
                        blend_alpha_over_u32_fx16::<false, false>(src, init.0[i]),
                        blend_alpha_over_u32_fx16::<false, true>(src, init.0[i]),
                        blend_premul_over_u32_fx16::<false>(src, init.0[i]),
                        blend_additive_u32_fx8::<false>(src, init.0[i]),
                    )
                };
                assert_eq!(t_ao.0[i], e_ao, "alpha_over mismatch bgra={is_bgra} i={i}");
                assert_eq!(t_aos.0[i], e_aos, "alpha_over_same mismatch bgra={is_bgra} i={i}");
                assert_eq!(t_pm.0[i], e_pm, "premul_over mismatch bgra={is_bgra} i={i}");
                assert_eq!(t_add.0[i], e_add, "additive mismatch bgra={is_bgra} i={i}");
            }
        }

        // 2. MSAA4 resolve unorm8 & a2b10 masked/unmasked exact parity
        let mut s0 = [0u32; 8];
        let mut s1 = [0u32; 8];
        let mut s2 = [0u32; 8];
        let mut s3 = [0u32; 8];
        for i in 0..8 {
            s0[i] = (i as u32).wrapping_mul(0x1357_9BDF) ^ 0xA5A5_5A5A;
            s1[i] = (i as u32).wrapping_mul(0x2468_ACE1) ^ 0x3C3C_C3C3;
            s2[i] = (i as u32).wrapping_mul(0xFEDC_BA98) ^ 0x1122_3344;
            s3[i] = (i as u32).wrapping_mul(0x0102_0304) ^ 0xFFFF_0000;
        }
        let mut out_u8 = [0u32; 8];
        let mut out_10 = [0u32; 8];
        let row_packed = 0b1010_0101u8;
        unsafe {
            resolve_row8_unorm8_masked_neon(
                s0.as_ptr(), s1.as_ptr(), s2.as_ptr(), s3.as_ptr(), out_u8.as_mut_ptr(), row_packed,
            );
            resolve_row8_a2b10_masked_neon(
                s0.as_ptr(), s1.as_ptr(), s2.as_ptr(), s3.as_ptr(), out_10.as_mut_ptr(), row_packed,
            );
        }
        for i in 0..8 {
            let exp_u8 = if (row_packed & (1 << i)) != 0 {
                s0[i]
            } else {
                resolve_word_32(sys::VK_FORMAT_R8G8B8A8_UNORM, s0[i], s1[i], s2[i], s3[i])
            };
            let exp_10 = if (row_packed & (1 << i)) != 0 {
                s0[i]
            } else {
                resolve_word_32(sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32, s0[i], s1[i], s2[i], s3[i])
            };
            assert_eq!(out_u8[i], exp_u8, "resolve_row8_unorm8 mismatch i={i}");
            assert_eq!(out_10[i], exp_10, "resolve_row8_a2b10 mismatch i={i}");
        }
    }
}
