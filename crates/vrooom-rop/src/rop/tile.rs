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

//! Quad-linear 8×8 color & MSAA4 tile cache storage and linear↔tile fetch/flush helpers.

use vrooom_rast::Z_ORDER_QUAD_OFFSETS;
use vrooom_vk::sys;

use crate::types::ActiveAttachment;
use crate::types::ColorBlendState;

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

/// Row-pair to quad-index mapping for sequential 32-byte scanline gather/scatter on 8×8 tiles:
/// `(row_y, left_quad_idx, right_quad_idx)` where `left+1` and `right+1` are the adjacent quads.
const TILE_ROW_QUADS: [(usize, usize, usize); 4] =
    [(0, 0, 4), (2, 2, 6), (4, 8, 12), (6, 10, 14)];

/// Shared 32bpp plane fetcher for both 1× (`QUAD_U32_STRIDE = 4`, `s_off = 0`) and
/// 4× MSAA (`QUAD_U32_STRIDE = 16`, `s_off = s * 4`) quad-linear tiles.
/// Uses sequential 32-byte scanline reads (8 × 32B) on interior tiles so uncached ARM64
/// `VM_IO`/`Normal-NC` buffers and x86_64 prefetchers see full sequential bursts.
#[inline(always)]
unsafe fn fetch_tile_u32_plane<const QUAD_U32_STRIDE: usize>(
    plane_ptr: *const u8,
    row_stride: usize,
    width: u32,
    height: u32,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    s_off: usize,
    dst: *mut u32,
) {
    if interior {
        let tile_base =
            plane_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let mut line0 = [0u64; 4];
        let mut line1 = [0u64; 4];
        for &(y, ql, qr) in &TILE_ROW_QUADS {
            let r0 = tile_base.add(y * row_stride);
            let r1 = r0.add(row_stride);
            core::ptr::copy_nonoverlapping(r0, line0.as_mut_ptr() as *mut u8, 32);
            core::ptr::copy_nonoverlapping(r1, line1.as_mut_ptr() as *mut u8, 32);
            for &(q, k) in &[(ql, 0usize), (ql + 1, 1), (qr, 2), (qr + 1, 3)] {
                let d = dst.add(q * QUAD_U32_STRIDE + s_off) as *mut u64;
                d.write(line0[k]);
                d.add(1).write(line1[k]);
            }
        }
        return;
    }

    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * QUAD_U32_STRIDE + s_off;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            *dst.add(base + sub) =
                if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                    (plane_ptr.add((py as usize) * row_stride + (px as usize) * 4) as *const u32)
                        .read_unaligned()
                } else {
                    0
                };
        }
    }
}

/// Shared 32bpp plane flusher for both 1× (`QUAD_U32_STRIDE = 4`, `s_off = 0`) and
/// 4× MSAA (`QUAD_U32_STRIDE = 16`, `s_off = s * 4`) quad-linear tiles.
/// Uses sequential 32-byte scanline writes (8 × 32B) on interior tiles for write-combining.
#[inline(always)]
unsafe fn flush_tile_u32_plane<const QUAD_U32_STRIDE: usize>(
    plane_ptr: *mut u8,
    row_stride: usize,
    width: u32,
    height: u32,
    tile_px_x: i32,
    tile_px_y: i32,
    interior: bool,
    s_off: usize,
    src: *const u32,
) {
    if interior {
        let tile_base =
            plane_ptr.add((tile_px_y as usize) * row_stride + (tile_px_x as usize) * 4);
        let mut line0 = [0u64; 4];
        let mut line1 = [0u64; 4];
        for &(y, ql, qr) in &TILE_ROW_QUADS {
            for &(q, k) in &[(ql, 0usize), (ql + 1, 1), (qr, 2), (qr + 1, 3)] {
                let s = src.add(q * QUAD_U32_STRIDE + s_off) as *const u64;
                line0[k] = s.read();
                line1[k] = s.add(1).read();
            }
            let r0 = tile_base.add(y * row_stride);
            let r1 = r0.add(row_stride);
            core::ptr::copy_nonoverlapping(line0.as_ptr() as *const u8, r0, 32);
            core::ptr::copy_nonoverlapping(line1.as_ptr() as *const u8, r1, 32);
        }
        return;
    }

    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let base = q * QUAD_U32_STRIDE + s_off;
        for sub in 0..4usize {
            let px = tile_px_x + (qx as i32) + ((sub & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((sub >> 1) & 1) as i32);
            if px >= 0 && py >= 0 && (px as u32) < width && (py as u32) < height {
                let p = plane_ptr.add((py as usize) * row_stride + (px as usize) * 4) as *mut u32;
                p.write_unaligned(*src.add(base + sub));
            }
        }
    }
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
    fetch_tile_u32_plane::<4>(
        att.ptr,
        att.row_stride as usize,
        att.width,
        att.height,
        tile_px_x,
        tile_px_y,
        interior,
        0,
        dst.0.as_mut_ptr(),
    );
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
    flush_tile_u32_plane::<4>(
        att.ptr,
        att.row_stride as usize,
        att.width,
        att.height,
        tile_px_x,
        tile_px_y,
        interior,
        0,
        src.0.as_ptr(),
    );
}

#[inline(always)]
unsafe fn flush_supertile_row_words<W: Copy + Default, const BPP: usize>(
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
    let row_stride = att.row_stride as usize;
    let dst_base = att
        .ptr
        .add((row_px_y as usize) * row_stride + (row_px_x as usize) * BPP);
    let copy_bytes = n * (8 * BPP);
    let mut line0 = [W::default(); 32];
    let mut line1 = [W::default(); 32];
    for &(y, ql, qr) in &TILE_ROW_QUADS {
        for (ti, &tptr) in tiles.iter().enumerate() {
            let q = tptr as *const W;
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
    let raw = core::slice::from_raw_parts(tiles.as_ptr() as *const *const u8, tiles.len());
    flush_supertile_row_words::<u64, 4>(att, row_px_x, row_px_y, raw);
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
    flush_supertile_row_words::<u128, 8>(att, row_px_x, row_px_y, tiles);
}

#[inline(always)]
unsafe fn fetch_tile_1x_interior<const BPP: usize>(
    tile_base: *const u8,
    row_stride: usize,
    dst_ptr: *mut u8,
) {
    let half_quad = 2 * BPP;
    let quad_bytes = 4 * BPP;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * BPP);
        let r1 = r0.add(row_stride);
        let d = dst_ptr.add(q * quad_bytes);
        core::ptr::copy_nonoverlapping(r0, d, half_quad);
        core::ptr::copy_nonoverlapping(r1, d.add(half_quad), half_quad);
    }
}

#[inline(always)]
unsafe fn flush_tile_1x_interior<const BPP: usize>(
    tile_base: *mut u8,
    row_stride: usize,
    src_ptr: *const u8,
) {
    let half_quad = 2 * BPP;
    let quad_bytes = 4 * BPP;
    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
        let s = src_ptr.add(q * quad_bytes);
        let r0 = tile_base.add((qy as usize) * row_stride + (qx as usize) * BPP);
        let r1 = r0.add(row_stride);
        core::ptr::copy_nonoverlapping(s, r0, half_quad);
        core::ptr::copy_nonoverlapping(s.add(half_quad), r1, half_quad);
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
            1 => fetch_tile_1x_interior::<1>(tile_base, row_stride, dst_ptr),
            2 => fetch_tile_1x_interior::<2>(tile_base, row_stride, dst_ptr),
            8 => fetch_tile_1x_interior::<8>(tile_base, row_stride, dst_ptr),
            16 => fetch_tile_1x_interior::<16>(tile_base, row_stride, dst_ptr),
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
            1 => flush_tile_1x_interior::<1>(tile_base, row_stride, src_ptr),
            2 => flush_tile_1x_interior::<2>(tile_base, row_stride, src_ptr),
            8 => flush_tile_1x_interior::<8>(tile_base, row_stride, src_ptr),
            16 => flush_tile_1x_interior::<16>(tile_base, row_stride, src_ptr),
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
    fetch_tile_u32_plane::<16>(
        plane_ptr,
        row_stride,
        width,
        height,
        tile_px_x,
        tile_px_y,
        interior,
        s * 4,
        dst.0.as_mut_ptr(),
    );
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
    flush_tile_u32_plane::<16>(
        plane_ptr,
        row_stride,
        width,
        height,
        tile_px_x,
        tile_px_y,
        interior,
        s * 4,
        src.0.as_ptr(),
    );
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

