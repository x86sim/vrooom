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

//! Milestone 2 Software Graphics Pipeline Execution Engine:
//! - Vulkan graphics object states (`ImageState`, `ImageViewState`, `RenderPassState`,
//!   `FramebufferState`, `GraphicsPipelineState`)
//! - Fixed-size zero-alloc `GraphicsArena` hosting `TileRunScheduler<8192>` and
//!   `TriangleSetupPool<4096>`
//! - Single-threaded & super-tile-sharded parallel rasterizer (`VROOOM_RAST_THREADS`)
//! - Pull-model Cranelift Fragment Shader execution + ROP (depth test, alpha blend, format pack)
//! - Vertex input SOA gatherer + `vkCmdCopyImageToBuffer` + attachment clears.

use core::cell::{RefCell, UnsafeCell};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::sparse_slots::SparseSlots;
use std::thread;

use vrooom_cmd::{
    CmdBlitImagePayload, CmdClearColorImagePayload, CmdClearDepthStencilImagePayload,
    CmdCopyBufferToImagePayload, CmdCopyImagePayload, CmdCopyImageToBufferPayload,
};
use vrooom_jit::{
    astc, etc2, f16_to_f32_bits, resolve_texel_read_fn, resolve_texel_read_fn_with_aspect,
    resolve_texel_write_fn, ycbcr, CompiledFragmentShader, CompiledGeometryShader,
    CompiledVertexShader, DescriptorImageBinding, DescriptorTable, FragmentWaveContext,
    SharedCachePool, VertexWaveContext, FS_FLAG_SKIP_DEPTH, IMG_CHROMA_UNCACHED_RO,
    IMG_LAYOUT_ASTC_LDR, IMG_LAYOUT_ETC2_EAC, IMG_LAYOUT_LINEAR, IMG_LAYOUT_YCBCR_MULTIPLANE,
    IMG_LAYOUT_YCBCR_PACKED422, MAX_MIP_LEVELS, MAX_PUSH_CONSTANT_BYTES, VIEW_TYPE_BUFFER,
    Z_QUAD_F32_LUT,
};
use vrooom_rast::{
    clip_outcode_opts, clip_triangle_vulkan_guard_band, evaluate_supertile_conservative,
    evaluate_supertile_generic, evaluate_tile_8x8, evaluate_tile_8x8_msaa4,
    evaluate_tile_8x8_subpixel, precheck_triangle, precheck_triangle_from_wave,
    pretransform_wave_soa, ClipVertex, CullMode, FrontFace, PixelRect, PretransformedWave,
    RasterOptions, SampleLocations, SuperTileCover, TileEvalMsaa4, TriangleSetup,
    TriangleSetupPool, Viewport, MAX_VARYING_SCALARS, Z_ORDER_QUAD_OFFSETS,
};
use vrooom_sched::{
    box_zeroed_array, morton_st_idx, morton_st_xy, morton_tile_idx, BinTriRef, CachePadded,
    MagazineIndexPool, SuperTileScheduler, SuperTileSize, BIN_BLOCK_TRIS, CP_WORKER_ID,
    MAX_SUPER_TILES, MAX_TILES, NONE_IDX, ST_L1_WORDS, TILE_GRID_DIM,
};
use vrooom_vk::formats::format_info;
use vrooom_vk::{sys, GenHandle};

use crate::depth_stencil::{
    apply_stencil_op, cached_depth_tile_layout, clear_depth_stencil_attachment, depth_stencil_bpp,
    ds_wave_attachment_msaa4_generic, ds_wave_tile_1x, ds_wave_tile_msaa4, ds_wave_tile_msaa4_s8,
    early_z_tile_1x, early_z_tile_msaa4, format_has_depth, format_has_stencil,
    is_cached_depth_32_format, mask_stencil_write, quantize_d16, quantize_d24,
    resolve_depth_stencil_attachment_msaa4, stencil_compare,
    stencil_face_allows_early_z_reject, AttachmentTrackKey, DsWaveFn, EarlyZWaveFn, HiZResult,
    HiZTable, StencilFaceState,
};
use crate::device::BufferState;
use crate::rop::{
    all_sample_cov_full, blend_uses_src1, cached_color_tile_layout, clear_color_attachment_fast,
    fetch_tile_1x, fetch_tile_msaa4, fetch_tile_msaa4_d32s8, fetch_tile_msaa4_u8,
    flush_supertile_row_32, flush_supertile_row_64, flush_tile_1x, flush_tile_msaa4,
    flush_tile_msaa4_d32s8, flush_tile_msaa4_u8, is_cached_color_32_format,
    is_noop_alpha_over_wave, is_opaque_full_blend, read_color_pixel_fast,
    resolve_color_attachment_msaa4, resolve_image_region_msaa4, resolve_tile_msaa4_to_dst,
    resolve_tile_msaa4_to_u32, write_color_pixel_fast, write_rt_attachment_msaa4_generic,
    write_rt_tile_msaa4_u32, write_rt_tile_msaa4_u8, RtTileFn, RtWaveFn, TileMsaa4, TileMsaa4S8,
    TileU32,
};

pub const MAX_IMAGES: usize = 2048;
pub const MAX_RENDER_PASSES: usize = 256;
pub const MAX_FRAMEBUFFERS: usize = 1024;

pub const BIN_BLOCK_POOL_CAP: usize = 65536;
pub const TRI_POOL_CAP: usize = 65536;
pub const IN_BAND_CLEAR_POOL_CAP: usize = 2048;
/// Sentinel `BinTriRef::tri_idx` encoding an in-band per-supertile `vkCmdClearAttachments`
/// command (ordered strictly in FIFO submission order without a global worker drain barrier).
pub const IN_BAND_CLEAR_TRI_IDX: u32 = u32::MAX - 1;
pub const GRAPHICS_STATE_RING_CAP: usize = 1024;
pub const MAX_GEOM_SHARDS: usize = 64;
pub const GEOM_MACRO_CHUNK_TRIS: u32 = 8_192;
pub const NUM_BIN_BUCKETS: usize = 32;

/// Per-worker L1-resident quad-linear 64×64 super-tile cache (64 × 8×8 cache-line-aligned
/// `TileU32` blocks = 16 KiB color + 16 KiB depth).
///
/// Each 8×8 tile is 256 bytes (4 × 64-byte cache lines): 1 quad (2×2 @ 32bpp) = 16 consecutive
/// bytes and 4 quads = 1 cache line. Tiles are lazily fetched on demand (skipped entirely on
#[derive(Copy, Clone, Default)]
struct FastClearMeta {
    att: ActiveAttachment,
    clear_word: u32,
    clear_s8: u8,
    stx0: u32,
    sty0: u32,
    stx1: u32,
    sty1: u32,
}

#[inline]
unsafe fn fill_rect_u8(att: &ActiveAttachment, x0: usize, y0: usize, w: usize, h: usize, val: u8) {
    let stride = att.row_stride as usize;
    let sample_count = att.samples.max(1) as usize;
    let sample_stride = att.sample_stride as usize;
    for s in 0..sample_count {
        let base_ptr = att.ptr.add(s * sample_stride);
        if x0 == 0 && w == stride {
            core::ptr::write_bytes(base_ptr.add(y0 * stride), val, h * stride);
        } else {
            for py in y0..(y0 + h) {
                core::ptr::write_bytes(base_ptr.add(py * stride + x0), val, w);
            }
        }
    }
}

#[inline]
unsafe fn fill_rect_d32s8(
    att: &ActiveAttachment,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    word64: u64,
) {
    let stride = att.row_stride as usize;
    let sample_count = att.samples.max(1) as usize;
    let sample_stride = att.sample_stride as usize;
    for s in 0..sample_count {
        let base_ptr = att.ptr.add(s * sample_stride);
        if word64 == 0 {
            let row_bytes = w * 8;
            for py in y0..(y0 + h) {
                core::ptr::write_bytes(base_ptr.add(py * stride + x0 * 8), 0, row_bytes);
            }
        } else {
            for py in y0..(y0 + h) {
                let row = base_ptr.add(py * stride + x0 * 8) as *mut u64;
                for i in 0..w {
                    row.add(i).write_unaligned(word64);
                }
            }
        }
    }
}

#[inline]
unsafe fn fill_rect_u32(
    att: &ActiveAttachment,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    word: u32,
) {
    let stride = att.row_stride as usize;
    let pair = (word as u64) | ((word as u64) << 32);
    let pairs = w >> 1;
    let rem = w & 1;
    let sample_count = att.samples.max(1) as usize;
    let sample_stride = att.sample_stride as usize;
    for s in 0..sample_count {
        let base_ptr = att.ptr.add(s * sample_stride);
        for py in y0..(y0 + h) {
            let row = base_ptr.add(py * stride + x0 * 4) as *mut u64;
            for i in 0..pairs {
                row.add(i).write_unaligned(pair);
            }
            if rem != 0 {
                (row.add(pairs) as *mut u32).write_unaligned(word);
            }
        }
    }
}

/// Per-plane (RT0 color or depth/stencil) deferred 8×8 tile fast-clear bitmap covering up to
/// `4096 × 4096` (`MAX_SUPER_TILES` Morton-indexed `u64` masks = 32 KiB).
///
/// Bit `(ty - st_ty0) * 8 + (tx - st_tx0)` is `1` while that 8×8 tile's logical value is still
/// `clear_word` and has not yet been written back to the linear backing attachment.
/// Exclusive `TILE_OWNED` super-tile ownership makes worker reads/writes to `masks[st_idx]`
/// race-free without locks or atomics; `try_arm` and `resolve` run on the CP thread while idle.
pub struct FastClearPlane {
    active: AtomicBool,
    meta: UnsafeCell<FastClearMeta>,
    masks: Box<[CachePadded<UnsafeCell<u64>>; MAX_SUPER_TILES]>,
    st_size: SuperTileSize,
}

unsafe impl Send for FastClearPlane {}
unsafe impl Sync for FastClearPlane {}

impl FastClearPlane {
    fn new_boxed_with_size(st_size: SuperTileSize) -> Self {
        Self {
            active: AtomicBool::new(false),
            meta: UnsafeCell::new(FastClearMeta::default()),
            masks: unsafe { box_zeroed_array::<CachePadded<UnsafeCell<u64>>, MAX_SUPER_TILES>() },
            st_size,
        }
    }

    #[inline(always)]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Arm deferred fast-clear for an 8×8-aligned region within the 4096×4096 tile grid.
    /// Returns `false` if the caller should fall back to an eager linear clear.
    ///
    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    unsafe fn try_arm(&self, att: &ActiveAttachment, area: PixelRect, word: u32) -> bool {
        self.try_arm_with_s8(att, area, word, 0)
    }

    unsafe fn try_arm_with_s8(
        &self,
        att: &ActiveAttachment,
        area: PixelRect,
        word: u32,
        clear_s8: u8,
    ) -> bool {
        if att.ptr.is_null() {
            return true;
        }
        if self.active.load(Ordering::Relaxed) {
            return false;
        }
        let bounds = area.intersect(PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: att.width as i32,
            max_y: att.height as i32,
        });
        if bounds.is_empty() {
            return true;
        }
        let max_dim = (TILE_GRID_DIM as i32) * 8;
        if bounds.min_x < 0
            || bounds.min_y < 0
            || bounds.max_x > max_dim
            || bounds.max_y > max_dim
            || (bounds.min_x & 7) != 0
            || (bounds.min_y & 7) != 0
            || ((bounds.max_x & 7) != 0 && bounds.max_x != att.width as i32)
            || ((bounds.max_y & 7) != 0 && bounds.max_y != att.height as i32)
        {
            return false;
        }
        let tx0 = (bounds.min_x >> 3) as u32;
        let ty0 = (bounds.min_y >> 3) as u32;
        let tx1 = ((bounds.max_x + 7) >> 3) as u32;
        let ty1 = ((bounds.max_y + 7) >> 3) as u32;
        let tps = self.st_size.tiles_per_side();
        let tshift = self.st_size.tiles_shift();
        let stx0 = tx0 >> tshift;
        let sty0 = ty0 >> tshift;
        let stx1 = (tx1 + tps - 1) >> tshift;
        let sty1 = (ty1 + tps - 1) >> tshift;
        let full_mask = self.st_size.full_sub_mask();

        for sty in sty0..sty1 {
            let base_ty = sty * tps;
            let ly0 = ty0.saturating_sub(base_ty);
            let ly1 = ty1.saturating_sub(base_ty).min(tps);
            for stx in stx0..stx1 {
                let base_tx = stx * tps;
                let lx0 = tx0.saturating_sub(base_tx);
                let lx1 = tx1.saturating_sub(base_tx).min(tps);
                let mask = if lx0 == 0 && lx1 == tps && ly0 == 0 && ly1 == tps {
                    full_mask
                } else {
                    let row_bits = ((1u64 << (lx1 - lx0)) - 1) << lx0;
                    let mut m = 0u64;
                    for ly in ly0..ly1 {
                        m |= row_bits << (ly * tps);
                    }
                    m
                };
                *self.masks[morton_st_idx(stx, sty)].get() = mask;
            }
        }
        *self.meta.get() = FastClearMeta {
            att: *att,
            clear_word: word,
            clear_s8,
            stx0,
            sty0,
            stx1,
            sty1,
        };
        self.active.store(true, Ordering::Relaxed);
        true
    }

    /// Return `(mask_ptr, pending_mask, clear_word)` for `(st_idx, stx, sty)` if active and bound
    /// to `att`; otherwise `(null_mut(), 0, 0)`.
    ///
    /// # Safety
    /// Caller must hold exclusive `TILE_OWNED` ownership of `st_idx`.
    #[inline(always)]
    unsafe fn lookup_supertile(
        &self,
        st_idx: usize,
        stx: u32,
        sty: u32,
        att: &ActiveAttachment,
    ) -> (*mut u64, u64, u32) {
        if !self.active.load(Ordering::Relaxed) {
            return (core::ptr::null_mut(), 0, 0);
        }
        let meta = &*self.meta.get();
        if stx < meta.stx0
            || stx >= meta.stx1
            || sty < meta.sty0
            || sty >= meta.sty1
            || !att_matches(&meta.att, att)
        {
            return (core::ptr::null_mut(), 0, 0);
        }
        let ptr = self.masks[st_idx].get();
        (ptr, *ptr, meta.clear_word)
    }

    /// Return `(mask_ptr, pending_mask, clear_word, clear_s8)` for depth/stencil fast-clear.
    #[inline(always)]
    unsafe fn lookup_supertile_ds(
        &self,
        st_idx: usize,
        stx: u32,
        sty: u32,
        att: &ActiveAttachment,
    ) -> (*mut u64, u64, u32, u8) {
        if !self.active.load(Ordering::Relaxed) {
            return (core::ptr::null_mut(), 0, 0, 0);
        }
        let meta = &*self.meta.get();
        if stx < meta.stx0
            || stx >= meta.stx1
            || sty < meta.sty0
            || sty >= meta.sty1
            || !att_matches(&meta.att, att)
        {
            return (core::ptr::null_mut(), 0, 0, 0);
        }
        let ptr = self.masks[st_idx].get();
        (ptr, *ptr, meta.clear_word, meta.clear_s8)
    }

    /// Query whether 8×8 tile `(tx, ty)` of `att` is still untouched in this fast-clear plane,
    /// returning `Some(clear_word)` if so (used by MSAA resolve to bypass MSAA DRAM reads).
    ///
    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    #[inline]
    pub unsafe fn lookup_tile(&self, tx: u32, ty: u32, att: &ActiveAttachment) -> Option<u32> {
        if !self.active.load(Ordering::Relaxed) {
            return None;
        }
        let meta = &*self.meta.get();
        let tps = self.st_size.tiles_per_side();
        let tshift = self.st_size.tiles_shift();
        let tmask = tps - 1;
        let stx = tx >> tshift;
        let sty = ty >> tshift;
        if stx < meta.stx0
            || stx >= meta.stx1
            || sty < meta.sty0
            || sty >= meta.sty1
            || !att_matches(&meta.att, att)
        {
            return None;
        }
        let st_idx = morton_st_idx(stx, sty);
        let sub_idx = ((ty & tmask) * tps + (tx & tmask)) as usize;
        let mask = *self.masks[st_idx].get();
        if (mask & (1u64 << sub_idx)) != 0 {
            Some(meta.clear_word)
        } else {
            None
        }
    }

    /// Query whether 8×8 tile `(tx, ty)` of depth/stencil `att` is still untouched in this fast-clear
    /// plane, returning `Some((clear_word, clear_s8))`.
    #[inline]
    pub unsafe fn lookup_tile_ds(
        &self,
        tx: u32,
        ty: u32,
        att: &ActiveAttachment,
    ) -> Option<(u32, u8)> {
        if !self.active.load(Ordering::Relaxed) {
            return None;
        }
        let meta = &*self.meta.get();
        let tps = self.st_size.tiles_per_side();
        let tshift = self.st_size.tiles_shift();
        let tmask = tps - 1;
        let stx = tx >> tshift;
        let sty = ty >> tshift;
        if stx < meta.stx0
            || stx >= meta.stx1
            || sty < meta.sty0
            || sty >= meta.sty1
            || !att_matches(&meta.att, att)
        {
            return None;
        }
        let st_idx = morton_st_idx(stx, sty);
        let sub_idx = ((ty & tmask) * tps + (tx & tmask)) as usize;
        let mask = *self.masks[st_idx].get();
        if (mask & (1u64 << sub_idx)) != 0 {
            Some((meta.clear_word, meta.clear_s8))
        } else {
            None
        }
    }

    /// Disarm this fast-clear plane without materializing untouched tiles (used when
    /// `VkAttachmentStoreOp` is `DONT_CARE` or `NONE` at `vkCmdEndRenderPass`).
    ///
    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    pub unsafe fn discard(&self) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        self.active.store(false, Ordering::Relaxed);
        let meta = *self.meta.get();
        for sty in meta.sty0..meta.sty1 {
            for stx in meta.stx0..meta.stx1 {
                *self.masks[morton_st_idx(stx, sty)].get() = 0;
            }
        }
    }

    /// Materialize any still-untouched 8×8 cleared tiles to linear memory and disarm this plane.
    ///
    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    pub unsafe fn resolve(&self) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        self.active.store(false, Ordering::Relaxed);
        let meta = *self.meta.get();
        self.resolve_band(PixelRect {
            min_x: 0,
            min_y: (meta.sty0 as i32) * self.st_size.px(),
            max_x: meta.att.width as i32,
            max_y: ((meta.sty1 as i32) * self.st_size.px()).min(meta.att.height as i32),
        });
        for sty in meta.sty0..meta.sty1 {
            for stx in meta.stx0..meta.stx1 {
                *self.masks[morton_st_idx(stx, sty)].get() = 0;
            }
        }
    }

    /// Inspect pending untouched tiles for parallel resolve heuristics: returns
    /// `Some((area, estimated_bytes))` when active and at least one untouched tile remains.
    /// If active with zero untouched tiles left, disarms immediately and returns `None`.
    pub unsafe fn pending_resolve_work(&self) -> Option<(PixelRect, u64)> {
        if !self.active.load(Ordering::Relaxed) {
            return None;
        }
        let meta = *self.meta.get();
        let mut tiles = 0u64;
        for sty in meta.sty0..meta.sty1 {
            for stx in meta.stx0..meta.stx1 {
                tiles += (*self.masks[morton_st_idx(stx, sty)].get()).count_ones() as u64;
            }
        }
        if tiles == 0 {
            self.active.store(false, Ordering::Relaxed);
            return None;
        }
        let st_px = self.st_size.px();
        let area = PixelRect {
            min_x: (meta.stx0 as i32) * st_px,
            min_y: (meta.sty0 as i32) * st_px,
            max_x: ((meta.stx1 as i32) * st_px).min(meta.att.width as i32),
            max_y: ((meta.sty1 as i32) * st_px).min(meta.att.height as i32),
        };
        let bytes = tiles
            .saturating_mul(64)
            .saturating_mul(meta.att.bpp.max(1) as u64)
            .saturating_mul(meta.att.samples.max(1) as u64);
        Some((area, bytes))
    }

    /// Materialize untouched 8×8 cleared tiles strictly within `band` (read-only access to
    /// `self.masks`, safe to call concurrently from parallel worker threads on disjoint bands).
    pub unsafe fn resolve_band(&self, band: PixelRect) {
        let meta = *self.meta.get();
        let bounds = band.intersect(PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: meta.att.width as i32,
            max_y: meta.att.height as i32,
        });
        if bounds.is_empty() || meta.att.ptr.is_null() {
            return;
        }
        let word = meta.clear_word;
        let is_d32s8 = meta.att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
        let is_u8 = meta.att.format == sys::VK_FORMAT_S8_UINT
            || meta.att.format == sys::VK_FORMAT_R8_UNORM;
        let word64 = (word as u64) | ((meta.clear_s8 as u64) << 32);
        let fill_rect = |x0: usize, y0: usize, rw: usize, rh: usize| {
            if is_u8 {
                fill_rect_u8(&meta.att, x0, y0, rw, rh, meta.clear_s8);
            } else if is_d32s8 {
                fill_rect_d32s8(&meta.att, x0, y0, rw, rh, word64);
            } else {
                fill_rect_u32(&meta.att, x0, y0, rw, rh, word);
            }
        };
        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let tps = self.st_size.tiles_per_side() as usize;
        let full_mask = self.st_size.full_sub_mask();
        let full_row = ((1u64 << tps) - 1) as u8;
        let sty0 = ((bounds.min_y >> st_shift) as u32).max(meta.sty0);
        let sty1 = (((bounds.max_y + (st_px - 1)) >> st_shift) as u32).min(meta.sty1);
        for sty in sty0..sty1 {
            let st_px_y = (sty as i32) * st_px;
            let sy0 = st_px_y.max(bounds.min_y);
            let sy1 = (st_px_y + st_px).min(bounds.max_y);
            if sy0 >= sy1 {
                continue;
            }
            let mut stx = meta.stx0;
            while stx < meta.stx1 {
                let st_idx = morton_st_idx(stx, sty);
                let mask = *self.masks[st_idx].get();
                if mask == 0 {
                    stx += 1;
                    continue;
                }
                if mask == full_mask {
                    let run_start = (stx as i32) * st_px;
                    let mut stx_end = stx + 1;
                    while stx_end < meta.stx1
                        && *self.masks[morton_st_idx(stx_end, sty)].get() == full_mask
                    {
                        stx_end += 1;
                    }
                    let x0 = run_start.max(bounds.min_x);
                    let x1 = ((stx_end as i32) * st_px).min(bounds.max_x);
                    if x0 < x1 {
                        fill_rect(
                            x0 as usize,
                            sy0 as usize,
                            (x1 - x0) as usize,
                            (sy1 - sy0) as usize,
                        );
                    }
                    stx = stx_end;
                    continue;
                }
                let st_px_x = (stx as i32) * st_px;
                for ly in 0..tps {
                    let mut row_m = ((mask >> (ly * tps)) as u8) & full_row;
                    if row_m == 0 {
                        continue;
                    }
                    let ty_px = st_px_y + (ly as i32) * 8;
                    let y0 = ty_px.max(bounds.min_y);
                    let y1 = (ty_px + 8).min(bounds.max_y);
                    if y0 >= y1 {
                        continue;
                    }
                    if row_m == full_row {
                        let x0 = st_px_x.max(bounds.min_x);
                        let x1 = (st_px_x + st_px).min(bounds.max_x);
                        if x0 < x1 {
                            fill_rect(
                                x0 as usize,
                                y0 as usize,
                                (x1 - x0) as usize,
                                (y1 - y0) as usize,
                            );
                        }
                    } else {
                        while row_m != 0 {
                            let lx = row_m.trailing_zeros() as usize;
                            row_m &= row_m - 1;
                            let tx_px = st_px_x + (lx as i32) * 8;
                            let x0 = tx_px.max(bounds.min_x);
                            let x1 = (tx_px + 8).min(bounds.max_x);
                            if x0 < x1 {
                                fill_rect(
                                    x0 as usize,
                                    y0 as usize,
                                    (x1 - x0) as usize,
                                    (y1 - y0) as usize,
                                );
                            }
                        }
                    }
                }
                stx += 1;
            }
        }
    }

    /// Materialize any pending fast-cleared 8×8 tiles inside super-tile `st_idx` directly into
    /// `meta.att` and clear `self.masks[st_idx]` so fallback direct-framebuffer writes cannot be
    /// overwritten later by pass-end `resolve()`.
    ///
    /// # Safety
    /// Caller must hold exclusive super-tile ownership of `st_idx` while worker threads are active.
    pub unsafe fn resolve_supertile(
        &self,
        st_idx: usize,
        st_px_x: i32,
        st_px_y: i32,
        att: &ActiveAttachment,
    ) {
        if !self.active.load(Ordering::Relaxed) || att.ptr.is_null() {
            return;
        }
        let meta = *self.meta.get();
        if meta.att.ptr != att.ptr {
            return;
        }
        let cell = self.masks[st_idx].get();
        let mask = *cell;
        if mask == 0 {
            return;
        }
        *cell = 0;
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as usize;
        let full_mask = self.st_size.full_sub_mask();
        let full_row = ((1u64 << tps) - 1) as u8;
        let bounds = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: meta.att.width as i32,
            max_y: meta.att.height as i32,
        };
        let word = meta.clear_word;
        let is_d32s8 = meta.att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
        let is_u8 = meta.att.format == sys::VK_FORMAT_S8_UINT
            || meta.att.format == sys::VK_FORMAT_R8_UNORM;
        let word64 = (word as u64) | ((meta.clear_s8 as u64) << 32);
        let fill_rect = |x0: usize, y0: usize, rw: usize, rh: usize| {
            if is_u8 {
                fill_rect_u8(&meta.att, x0, y0, rw, rh, meta.clear_s8);
            } else if is_d32s8 {
                fill_rect_d32s8(&meta.att, x0, y0, rw, rh, word64);
            } else {
                fill_rect_u32(&meta.att, x0, y0, rw, rh, word);
            }
        };
        if mask == full_mask {
            let x0 = st_px_x.max(bounds.min_x);
            let y0 = st_px_y.max(bounds.min_y);
            let x1 = (st_px_x + st_px).min(bounds.max_x);
            let y1 = (st_px_y + st_px).min(bounds.max_y);
            if x0 < x1 && y0 < y1 {
                fill_rect(x0 as usize, y0 as usize, (x1 - x0) as usize, (y1 - y0) as usize);
            }
            return;
        }
        for ly in 0..tps {
            let mut row_m = ((mask >> (ly * tps)) as u8) & full_row;
            if row_m == 0 {
                continue;
            }
            let ty_px = st_px_y + (ly as i32) * 8;
            let y0 = ty_px.max(bounds.min_y);
            let y1 = (ty_px + 8).min(bounds.max_y);
            if y0 >= y1 {
                continue;
            }
            while row_m != 0 {
                let lx = row_m.trailing_zeros() as usize;
                row_m &= row_m - 1;
                let tx_px = st_px_x + (lx as i32) * 8;
                let x0 = tx_px.max(bounds.min_x);
                let x1 = (tx_px + 8).min(bounds.max_x);
                if x0 < x1 {
                    fill_rect(x0 as usize, y0 as usize, (x1 - x0) as usize, (y1 - y0) as usize);
                }
            }
        }
    }

    /// Materialize any still-untouched 8×8 cleared tiles directly into `dst` (e.g. a 1× MSAA
    /// resolve target after direct-from-cache 4× MSAA resolve), clipped to `area`, and disarm.
    ///
    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    pub unsafe fn resolve_to_attachment(&self, dst: &ActiveAttachment, area: PixelRect) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        self.active.store(false, Ordering::Relaxed);
        let meta = *self.meta.get();
        let bounds = area.intersect(PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: dst.width as i32,
            max_y: dst.height as i32,
        });
        let word = meta.clear_word;
        let is_u8 = dst.bpp == 1;
        let fill_dst = |x0: usize, y0: usize, rw: usize, rh: usize| {
            if is_u8 {
                fill_rect_u8(dst, x0, y0, rw, rh, meta.clear_s8);
            } else {
                fill_rect_u32(dst, x0, y0, rw, rh, word);
            }
        };
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as usize;
        let full_mask = self.st_size.full_sub_mask();
        let full_row = ((1u64 << tps) - 1) as u8;
        for sty in meta.sty0..meta.sty1 {
            let st_px_y = (sty as i32) * st_px;
            for stx in meta.stx0..meta.stx1 {
                let st_idx = morton_st_idx(stx, sty);
                let cell = self.masks[st_idx].get();
                let mask = *cell;
                if mask == 0 {
                    continue;
                }
                *cell = 0;
                if bounds.is_empty() || dst.ptr.is_null() {
                    continue;
                }
                let st_px_x = (stx as i32) * st_px;
                if mask == full_mask {
                    let x0 = st_px_x.max(bounds.min_x);
                    let y0 = st_px_y.max(bounds.min_y);
                    let x1 = (st_px_x + st_px).min(bounds.max_x);
                    let y1 = (st_px_y + st_px).min(bounds.max_y);
                    if x0 < x1 && y0 < y1 {
                        fill_dst(
                            x0 as usize,
                            y0 as usize,
                            (x1 - x0) as usize,
                            (y1 - y0) as usize,
                        );
                    }
                } else {
                    for ly in 0..tps {
                        let mut row_m = ((mask >> (ly * tps)) as u8) & full_row;
                        if row_m == 0 {
                            continue;
                        }
                        let ty_px = st_px_y + (ly as i32) * 8;
                        let y0 = ty_px.max(bounds.min_y);
                        let y1 = (ty_px + 8).min(bounds.max_y);
                        if y0 >= y1 {
                            continue;
                        }
                        if row_m == full_row {
                            let x0 = st_px_x.max(bounds.min_x);
                            let x1 = (st_px_x + st_px).min(bounds.max_x);
                            if x0 < x1 {
                                fill_dst(
                                    x0 as usize,
                                    y0 as usize,
                                    (x1 - x0) as usize,
                                    (y1 - y0) as usize,
                                );
                            }
                        } else {
                            while row_m != 0 {
                                let lx = row_m.trailing_zeros() as usize;
                                row_m &= row_m - 1;
                                let tx_px = st_px_x + (lx as i32) * 8;
                                let x0 = tx_px.max(bounds.min_x);
                                let x1 = (tx_px + 8).min(bounds.max_x);
                                if x0 < x1 {
                                    fill_dst(
                                        x0 as usize,
                                        y0 as usize,
                                        (x1 - x0) as usize,
                                        (y1 - y0) as usize,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Deferred per-8×8-tile fast-clear tracking for 32bpp cached RT0 color and depth/stencil.
pub struct FastClearTable {
    pub color: FastClearPlane,
    pub depth: FastClearPlane,
}

impl FastClearTable {
    #[cfg(test)]
    pub fn new_boxed() -> Self {
        Self::new_boxed_with_size(SuperTileSize::S64)
    }

    pub fn new_boxed_with_size(st_size: SuperTileSize) -> Self {
        Self {
            color: FastClearPlane::new_boxed_with_size(st_size),
            depth: FastClearPlane::new_boxed_with_size(st_size),
        }
    }

    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    pub unsafe fn try_arm_color(
        &self,
        att: &ActiveAttachment,
        area: PixelRect,
        rgba: [f32; 4],
    ) -> bool {
        if att.ptr.is_null() {
            return true;
        }
        if att.format == sys::VK_FORMAT_R8_UNORM {
            let mut encoded = [0u8; 4];
            write_color_pixel_fast(encoded.as_mut_ptr(), att.format, rgba);
            return self
                .color
                .try_arm_with_s8(att, area, encoded[0] as u32, encoded[0]);
        }
        if !is_cached_color_32_format(att.format) {
            return false;
        }
        let mut encoded = [0u8; 4];
        write_color_pixel_fast(encoded.as_mut_ptr(), att.format, rgba);
        let word = u32::from_ne_bytes(encoded);
        self.color.try_arm(att, area, word)
    }

    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    pub unsafe fn try_arm_depth(
        &self,
        att: &ActiveAttachment,
        area: PixelRect,
        clear_depth: bool,
        depth: f32,
        clear_stencil: bool,
        stencil: u32,
    ) -> bool {
        if att.ptr.is_null() || (!clear_depth && !clear_stencil) {
            return true;
        }
        let d_clamped = depth.clamp(0.0, 1.0);
        let word = match att.format {
            sys::VK_FORMAT_D32_SFLOAT => {
                if !clear_depth {
                    return true;
                }
                d_clamped.to_bits()
            }
            sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
                if !clear_depth {
                    return true;
                }
                crate::depth_stencil::quantize_d24(d_clamped)
            }
            sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                if !(clear_depth && clear_stencil) {
                    return false;
                }
                let d24 = crate::depth_stencil::quantize_d24(d_clamped);
                d24 | ((stencil & 0xFF) << 24)
            }
            sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                if !(clear_depth && clear_stencil) {
                    return false;
                }
                return self.depth.try_arm_with_s8(
                    att,
                    area,
                    d_clamped.to_bits(),
                    (stencil & 0xFF) as u8,
                );
            }
            sys::VK_FORMAT_S8_UINT => {
                if !clear_stencil {
                    return true;
                }
                return self
                    .depth
                    .try_arm_with_s8(att, area, 0, (stencil & 0xFF) as u8);
            }
            _ => return false,
        };
        self.depth.try_arm(att, area, word)
    }

    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    #[inline]
    pub unsafe fn resolve_all(&self) {
        self.color.resolve();
        self.depth.resolve();
    }
}

/// Per-8×8-tile single-sample packed-pixel bitmask table covering up to `4096 × 4096`
/// (`MAX_TILES` Morton-indexed `u64` masks = 2 MiB; 1 bit per pixel, 4 bits per Z-order quad).
///
/// Exclusive `TILE_OWNED` super-tile ownership makes worker reads/writes to `tiles[tile_idx]`
/// race-free without locks or atomics. Bit `tlane` is `1` iff all 4 samples of pixel `tlane`
/// are logically equal to sample 0 (`s0`).
pub struct MsaaPackedTable {
    tiles: Box<[UnsafeCell<u64>; MAX_TILES]>,
    owner: UnsafeCell<AttachmentTrackKey>,
}

unsafe impl Send for MsaaPackedTable {}
unsafe impl Sync for MsaaPackedTable {}

impl MsaaPackedTable {
    pub fn new_boxed() -> Self {
        Self {
            tiles: unsafe { box_zeroed_array::<UnsafeCell<u64>, MAX_TILES>() },
            owner: UnsafeCell::new(AttachmentTrackKey::default()),
        }
    }

    #[inline]
    pub fn matches_owner(&self, att: &ActiveAttachment, area: PixelRect, epoch: u64) -> bool {
        unsafe { (*self.owner.get()).covers(att, area, epoch) }
    }

    #[inline]
    pub fn set_owner(&self, att: &ActiveAttachment, area: PixelRect, epoch: u64) {
        unsafe {
            *self.owner.get() = AttachmentTrackKey::from_attachment(att, area, epoch);
        }
    }

    #[inline]
    pub fn owner_ptr(&self) -> usize {
        unsafe { (*self.owner.get()).ptr }
    }

    #[inline]
    pub fn invalidate_all(&self) {
        unsafe {
            *self.owner.get() = AttachmentTrackKey::default();
        }
    }

    #[inline]
    pub fn invalidate_ptr(&self, ptr: *const u8) {
        if ptr.is_null() {
            return;
        }
        unsafe {
            if (*self.owner.get()).ptr == ptr as usize {
                *self.owner.get() = AttachmentTrackKey::default();
            }
        }
    }

    /// Initialize packed bitmasks for all 8×8 tiles overlapping `area` (`u64::MAX` on CLEAR/DONT_CARE, `0` on LOAD).
    pub fn reset_area(&self, area: PixelRect, value: u64) {
        let (tx0, ty0, tx1, ty1) = area.tile_bounds();
        let tx0 = tx0.clamp(0, TILE_GRID_DIM as i32);
        let ty0 = ty0.clamp(0, TILE_GRID_DIM as i32);
        let tx1 = tx1.clamp(0, TILE_GRID_DIM as i32);
        let ty1 = ty1.clamp(0, TILE_GRID_DIM as i32);
        for ty in ty0..ty1 {
            for tx in tx0..tx1 {
                let idx = morton_tile_idx(tx as u32, ty as u32);
                unsafe {
                    *self.tiles[idx].get() = value;
                }
            }
        }
    }

    #[inline(always)]
    pub unsafe fn get(&self, tile_idx: usize) -> u64 {
        *self.tiles[tile_idx].get()
    }

    #[inline(always)]
    pub unsafe fn set(&self, tile_idx: usize, val: u64) {
        *self.tiles[tile_idx].get() = val;
    }
}

/// Tracked cleared transient color attachment (e.g. `OIT_ACCUM` / `OIT_REVEALAGE`) whose
/// per-8×8-tile modifications are recorded in `SubpassDirtyTracker::tiles`.
#[derive(Copy, Clone, Default)]
pub struct TrackedCleanColor {
    pub key: AttachmentTrackKey,
    pub clear_bytes: [u8; 16],
    pub clear_bpp: u8,
}

impl TrackedCleanColor {
    #[inline]
    pub fn new(att: &ActiveAttachment, area: PixelRect, rgba: [f32; 4], epoch: u64) -> Self {
        let mut clear_bytes = [0u8; 16];
        let clear_bpp = (att.bpp as u8).clamp(1, 16);
        write_color_pixel_fast(clear_bytes.as_mut_ptr(), att.format, rgba);
        Self {
            key: AttachmentTrackKey::from_attachment(att, area, epoch),
            clear_bytes,
            clear_bpp,
        }
    }
}

/// Per-8×8-tile dirty tracker for cleared transient subpass attachments (up to 4 simultaneous
/// attachments sharing a single demand-zeroed 1 MiB `tiles` bitmap).
///
/// Powers two optimizations simultaneously:
/// 1. **Single-sample coalescing** for `subpassInputMS` shaders (`wboit_resolve_msaa` /
///    `mboit_resolve_msaa`) whose `gl_SampleID` feeds only `subpassLoad`: untouched 8×8 tiles
///    are uniform across all 4 samples, demoting 4× sample-rate execution to 1×.
/// 2. **Dirty-tile-only re-clear**: next frame's `LOAD_OP_CLEAR` with identical clear color
///    only clears 8×8 tiles actually dirtied in the previous frame instead of memsetting 27 MiB!
pub struct SubpassDirtyTracker {
    tiles: Box<[CachePadded<UnsafeCell<u64>>; MAX_SUPER_TILES]>,
    tracked: UnsafeCell<[TrackedCleanColor; 4]>,
    stx0: UnsafeCell<u32>,
    sty0: UnsafeCell<u32>,
    stx1: UnsafeCell<u32>,
    sty1: UnsafeCell<u32>,
    st_size: SuperTileSize,
}

unsafe impl Send for SubpassDirtyTracker {}
unsafe impl Sync for SubpassDirtyTracker {}

impl SubpassDirtyTracker {
    pub fn new_boxed_with_size(st_size: SuperTileSize) -> Self {
        Self {
            tiles: unsafe { box_zeroed_array::<CachePadded<UnsafeCell<u64>>, MAX_SUPER_TILES>() },
            tracked: UnsafeCell::new([TrackedCleanColor::default(); 4]),
            stx0: UnsafeCell::new(0),
            sty0: UnsafeCell::new(0),
            stx1: UnsafeCell::new(0),
            sty1: UnsafeCell::new(0),
            st_size,
        }
    }

    #[inline(always)]
    pub unsafe fn mark_dirty(&self, st_idx: usize, sub_idx: usize) {
        *self.tiles[st_idx].get() |= 1u64 << sub_idx;
    }

    #[inline(always)]
    pub unsafe fn is_tile_clean(&self, st_idx: usize, sub_idx: usize) -> bool {
        (*self.tiles[st_idx].get() & (1u64 << sub_idx)) == 0
    }

    #[inline]
    pub fn matches_clean_clear(
        &self,
        att: &ActiveAttachment,
        area: PixelRect,
        rgba: [f32; 4],
        epoch: u64,
    ) -> bool {
        let mut encoded = [0u8; 16];
        let bpp = (att.bpp as u8).clamp(1, 16);
        write_color_pixel_fast(encoded.as_mut_ptr(), att.format, rgba);
        unsafe {
            let slots = &*self.tracked.get();
            for s in slots {
                if s.key.covers(att, area, epoch)
                    && s.clear_bpp == bpp
                    && s.clear_bytes[..bpp as usize] == encoded[..bpp as usize]
                {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn matches_tracked_input(
        &self,
        att: &ActiveAttachment,
        area: PixelRect,
        epoch: u64,
    ) -> bool {
        unsafe {
            let slots = &*self.tracked.get();
            slots.iter().any(|s| s.key.covers(att, area, epoch))
        }
    }

    #[inline]
    pub fn has_tracked_ptr(&self, ptr: *const u8) -> bool {
        if ptr.is_null() {
            return false;
        }
        let p = ptr as usize;
        unsafe { (*self.tracked.get()).iter().any(|s| s.key.ptr == p) }
    }

    #[inline]
    pub fn any_tracked(&self) -> bool {
        unsafe { (*self.tracked.get()).iter().any(|s| s.key.ptr != 0) }
    }

    #[inline]
    pub fn invalidate_ptr(&self, ptr: *const u8) {
        if ptr.is_null() {
            return;
        }
        let p = ptr as usize;
        unsafe {
            for s in &mut *self.tracked.get() {
                if s.key.ptr == p {
                    s.key = AttachmentTrackKey::default();
                }
            }
        }
    }

    #[inline]
    pub fn invalidate_range(&self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        unsafe {
            for s in &mut *self.tracked.get() {
                if s.key.ptr >= start && s.key.ptr < end {
                    s.key = AttachmentTrackKey::default();
                }
            }
        }
    }

    /// Clear ONLY the dirty 8×8 tiles of `att` within `band` (called in parallel from workers
    /// while CP is waiting at `begin_render_pass`).
    pub unsafe fn clear_dirty_tiles_in_band(
        &self,
        att: &ActiveAttachment,
        band: PixelRect,
        rgba: [f32; 4],
    ) {
        let bounds = band.intersect(PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: att.width as i32,
            max_y: att.height as i32,
        });
        if bounds.is_empty() {
            return;
        }
        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let st_grid = self.st_size.grid_dim() as i32;
        let tps = self.st_size.tiles_per_side() as usize;
        let full_mask = self.st_size.full_sub_mask();
        let full_row = ((1u64 << tps) - 1) as u8;
        let stx0 = (bounds.min_x >> st_shift).clamp(0, st_grid) as u32;
        let sty0 = (bounds.min_y >> st_shift).clamp(0, st_grid) as u32;
        let stx1 = ((bounds.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid) as u32;
        let sty1 = ((bounds.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid) as u32;
        for sty in sty0..sty1 {
            let st_px_y = (sty as i32) * st_px;
            let mut stx = stx0;
            while stx < stx1 {
                let st_idx = morton_st_idx(stx, sty);
                let mask = *self.tiles[st_idx].get();
                if mask == 0 {
                    stx += 1;
                    continue;
                }
                if mask == full_mask {
                    let run_start = (stx as i32) * st_px;
                    let mut stx_end = stx + 1;
                    while stx_end < stx1
                        && *self.tiles[morton_st_idx(stx_end, sty)].get() == full_mask
                    {
                        stx_end += 1;
                    }
                    let r = PixelRect {
                        min_x: run_start,
                        min_y: st_px_y,
                        max_x: (stx_end as i32) * st_px,
                        max_y: st_px_y + st_px,
                    }
                    .intersect(bounds);
                    if !r.is_empty() {
                        clear_color_attachment_fast(att, r, rgba);
                    }
                    stx = stx_end;
                    continue;
                }
                let st_px_x = (stx as i32) * st_px;
                for ly in 0..tps {
                    let mut row_m = ((mask >> (ly * tps)) as u8) & full_row;
                    if row_m == 0 {
                        continue;
                    }
                    let ty_px = st_px_y + (ly as i32) * 8;
                    let y0 = ty_px.max(bounds.min_y);
                    let y1 = (ty_px + 8).min(bounds.max_y);
                    if y0 >= y1 {
                        continue;
                    }
                    if row_m == full_row {
                        let r = PixelRect {
                            min_x: st_px_x.max(bounds.min_x),
                            min_y: y0,
                            max_x: (st_px_x + st_px).min(bounds.max_x),
                            max_y: y1,
                        };
                        if !r.is_empty() {
                            clear_color_attachment_fast(att, r, rgba);
                        }
                    } else {
                        while row_m != 0 {
                            let lx = row_m.trailing_zeros() as usize;
                            row_m &= row_m - 1;
                            let tx_px = st_px_x + (lx as i32) * 8;
                            let r = PixelRect {
                                min_x: tx_px.max(bounds.min_x),
                                min_y: y0,
                                max_x: (tx_px + 8).min(bounds.max_x),
                                max_y: y1,
                            };
                            if !r.is_empty() {
                                clear_color_attachment_fast(att, r, rgba);
                            }
                        }
                    }
                }
                stx += 1;
            }
        }
    }

    /// Returns true if any 8×8 tile overlapping `area` has been marked dirty.
    pub unsafe fn has_any_dirty_in_area(&self, area: PixelRect) -> bool {
        if area.is_empty() {
            return false;
        }
        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let st_grid = self.st_size.grid_dim() as i32;
        let stx0 = (area.min_x >> st_shift).clamp(0, st_grid) as u32;
        let sty0 = (area.min_y >> st_shift).clamp(0, st_grid) as u32;
        let stx1 = ((area.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid) as u32;
        let sty1 = ((area.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid) as u32;
        for sty in sty0..sty1 {
            for stx in stx0..stx1 {
                if *self.tiles[morton_st_idx(stx, sty)].get() != 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Zero all dirty tile bits for the previous & new tracked region and install `new_slots`.
    /// Must only be called on the CP thread while all workers are idle.
    pub unsafe fn reset_dirty_and_set_group(
        &self,
        new_slots: &[TrackedCleanColor; 4],
        area: PixelRect,
    ) {
        let old_x0 = *self.stx0.get();
        let old_y0 = *self.sty0.get();
        let old_x1 = *self.stx1.get();
        let old_y1 = *self.sty1.get();
        for sty in old_y0..old_y1 {
            for stx in old_x0..old_x1 {
                *self.tiles[morton_st_idx(stx, sty)].get() = 0;
            }
        }
        let max_dim = (TILE_GRID_DIM as i32) * 8;
        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let st_grid = self.st_size.grid_dim() as i32;
        let nx0 = area.min_x.clamp(0, max_dim) as u32 >> st_shift;
        let ny0 = area.min_y.clamp(0, max_dim) as u32 >> st_shift;
        let nx1 = ((area.max_x.clamp(0, max_dim) + (st_px - 1)) >> st_shift).min(st_grid) as u32;
        let ny1 = ((area.max_y.clamp(0, max_dim) + (st_px - 1)) >> st_shift).min(st_grid) as u32;
        if nx0 < old_x0 || nx1 > old_x1 || ny0 < old_y0 || ny1 > old_y1 {
            for sty in ny0..ny1 {
                for stx in nx0..nx1 {
                    *self.tiles[morton_st_idx(stx, sty)].get() = 0;
                }
            }
        }
        *self.stx0.get() = nx0;
        *self.sty0.get() = ny0;
        *self.stx1.get() = nx1;
        *self.sty1.get() = ny1;
        *self.tracked.get() = *new_slots;
    }
}

/// Per-8×8-tile stencil dirty tracker for cleared depth/stencil attachments.
///
/// When a pass clears stencil to value `S` (either via `FAST_CLR_ARM` depth+stencil clear or
/// eager `ClearDepthStencil`) and subsequent draws leave stencil untouched on most/all tiles
/// (e.g. vkQuake's `DRAW_WORLD` -> `DRAW_ENTITIES` where `DRAW_ENTITIES` preserves depth with
/// `LOAD_OP_LOAD` and clears only stencil to `0`), the follow-up stencil-only clear can either
/// be skipped completely (0 DRAM writes!) or restricted to only the tiles actually written with
/// stencil enabled.
pub struct StencilDirtyTracker {
    tiles: Box<[CachePadded<UnsafeCell<u64>>; MAX_SUPER_TILES]>,
    key: UnsafeCell<AttachmentTrackKey>,
    clean_s8: UnsafeCell<u8>,
    stx0: UnsafeCell<u32>,
    sty0: UnsafeCell<u32>,
    stx1: UnsafeCell<u32>,
    sty1: UnsafeCell<u32>,
    st_size: SuperTileSize,
}

unsafe impl Send for StencilDirtyTracker {}
unsafe impl Sync for StencilDirtyTracker {}

impl StencilDirtyTracker {
    pub fn new_boxed_with_size(st_size: SuperTileSize) -> Self {
        Self {
            tiles: unsafe { box_zeroed_array::<CachePadded<UnsafeCell<u64>>, MAX_SUPER_TILES>() },
            key: UnsafeCell::new(AttachmentTrackKey::default()),
            clean_s8: UnsafeCell::new(0),
            stx0: UnsafeCell::new(0),
            sty0: UnsafeCell::new(0),
            stx1: UnsafeCell::new(0),
            sty1: UnsafeCell::new(0),
            st_size,
        }
    }

    #[inline(always)]
    pub unsafe fn mark_dirty(&self, st_idx: usize, sub_idx: usize) {
        *self.tiles[st_idx].get() |= 1u64 << sub_idx;
    }

    #[inline]
    pub fn matches_clean_clear(
        &self,
        att: &ActiveAttachment,
        area: PixelRect,
        stencil: u8,
        epoch: u64,
    ) -> bool {
        unsafe { (*self.key.get()).covers(att, area, epoch) && *self.clean_s8.get() == stencil }
    }

    #[inline]
    pub fn has_tracked_ptr(&self, ptr: *const u8) -> bool {
        if ptr.is_null() {
            return false;
        }
        let p = ptr as usize;
        unsafe { (*self.key.get()).ptr == p }
    }

    #[inline]
    pub fn any_tracked(&self) -> bool {
        unsafe { (*self.key.get()).ptr != 0 }
    }

    #[inline]
    pub fn invalidate_all(&self) {
        unsafe {
            *self.key.get() = AttachmentTrackKey::default();
        }
    }

    #[inline]
    pub fn invalidate_ptr(&self, ptr: *const u8) {
        if ptr.is_null() {
            return;
        }
        let p = ptr as usize;
        unsafe {
            if (*self.key.get()).ptr == p {
                *self.key.get() = AttachmentTrackKey::default();
            }
        }
    }

    #[inline]
    pub fn invalidate_range(&self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        unsafe {
            let k = &mut *self.key.get();
            if k.ptr >= start && k.ptr < end {
                *k = AttachmentTrackKey::default();
            }
        }
    }

    /// Returns true if any 8×8 tile overlapping `area` has been marked stencil-dirty.
    /// Must only be called on the CP thread while all workers are idle.
    pub unsafe fn has_any_dirty_in_area(&self, area: PixelRect) -> bool {
        if area.is_empty() {
            return false;
        }
        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let st_grid = self.st_size.grid_dim() as i32;
        let stx0 = (area.min_x >> st_shift).clamp(0, st_grid) as u32;
        let sty0 = (area.min_y >> st_shift).clamp(0, st_grid) as u32;
        let stx1 = ((area.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid) as u32;
        let sty1 = ((area.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid) as u32;
        for sty in sty0..sty1 {
            for stx in stx0..stx1 {
                if *self.tiles[morton_st_idx(stx, sty)].get() != 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Clear ONLY stencil on the dirty 8×8 tiles of `att` within `band` (parallel workers).
    pub unsafe fn clear_dirty_tiles_in_band(
        &self,
        att: &ActiveAttachment,
        band: PixelRect,
        stencil: u32,
    ) {
        let bounds = band.intersect(PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: att.width as i32,
            max_y: att.height as i32,
        });
        if bounds.is_empty() {
            return;
        }
        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let st_grid = self.st_size.grid_dim() as i32;
        let tps = self.st_size.tiles_per_side() as usize;
        let full_mask = self.st_size.full_sub_mask();
        let full_row = ((1u64 << tps) - 1) as u8;
        let stx0 = (bounds.min_x >> st_shift).clamp(0, st_grid) as u32;
        let sty0 = (bounds.min_y >> st_shift).clamp(0, st_grid) as u32;
        let stx1 = ((bounds.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid) as u32;
        let sty1 = ((bounds.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid) as u32;
        for sty in sty0..sty1 {
            let st_px_y = (sty as i32) * st_px;
            let mut stx = stx0;
            while stx < stx1 {
                let st_idx = morton_st_idx(stx, sty);
                let mask = *self.tiles[st_idx].get();
                if mask == 0 {
                    stx += 1;
                    continue;
                }
                if mask == full_mask {
                    let run_start = (stx as i32) * st_px;
                    let mut stx_end = stx + 1;
                    while stx_end < stx1
                        && *self.tiles[morton_st_idx(stx_end, sty)].get() == full_mask
                    {
                        stx_end += 1;
                    }
                    let r = PixelRect {
                        min_x: run_start,
                        min_y: st_px_y,
                        max_x: (stx_end as i32) * st_px,
                        max_y: st_px_y + st_px,
                    }
                    .intersect(bounds);
                    if !r.is_empty() {
                        clear_depth_stencil_attachment(att, r, false, 0.0, true, stencil);
                    }
                    stx = stx_end;
                    continue;
                }
                let st_px_x = (stx as i32) * st_px;
                for ly in 0..tps {
                    let mut row_m = ((mask >> (ly * tps)) as u8) & full_row;
                    if row_m == 0 {
                        continue;
                    }
                    let ty_px = st_px_y + (ly as i32) * 8;
                    let y0 = ty_px.max(bounds.min_y);
                    let y1 = (ty_px + 8).min(bounds.max_y);
                    if y0 >= y1 {
                        continue;
                    }
                    if row_m == full_row {
                        let r = PixelRect {
                            min_x: st_px_x.max(bounds.min_x),
                            min_y: y0,
                            max_x: (st_px_x + st_px).min(bounds.max_x),
                            max_y: y1,
                        };
                        if !r.is_empty() {
                            clear_depth_stencil_attachment(att, r, false, 0.0, true, stencil);
                        }
                    } else {
                        while row_m != 0 {
                            let lx = row_m.trailing_zeros() as usize;
                            row_m &= row_m - 1;
                            let tx_px = st_px_x + (lx as i32) * 8;
                            let r = PixelRect {
                                min_x: tx_px.max(bounds.min_x),
                                min_y: y0,
                                max_x: (tx_px + 8).min(bounds.max_x),
                                max_y: y1,
                            };
                            if !r.is_empty() {
                                clear_depth_stencil_attachment(att, r, false, 0.0, true, stencil);
                            }
                        }
                    }
                }
                stx += 1;
            }
        }
    }

    /// Zero dirty bits for old & new tracked regions and record `att` as clean at `stencil`.
    /// Must only be called on the CP thread while all workers are idle.
    pub unsafe fn reset_clean(
        &self,
        att: &ActiveAttachment,
        area: PixelRect,
        stencil: u8,
        epoch: u64,
    ) {
        let old_x0 = *self.stx0.get();
        let old_y0 = *self.sty0.get();
        let old_x1 = *self.stx1.get();
        let old_y1 = *self.sty1.get();
        for sty in old_y0..old_y1 {
            for stx in old_x0..old_x1 {
                *self.tiles[morton_st_idx(stx, sty)].get() = 0;
            }
        }
        let max_dim = (TILE_GRID_DIM as i32) * 8;
        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let st_grid = self.st_size.grid_dim() as i32;
        let nx0 = area.min_x.clamp(0, max_dim) as u32 >> st_shift;
        let ny0 = area.min_y.clamp(0, max_dim) as u32 >> st_shift;
        let nx1 = ((area.max_x.clamp(0, max_dim) + (st_px - 1)) >> st_shift).min(st_grid) as u32;
        let ny1 = ((area.max_y.clamp(0, max_dim) + (st_px - 1)) >> st_shift).min(st_grid) as u32;
        if nx0 < old_x0 || nx1 > old_x1 || ny0 < old_y0 || ny1 > old_y1 {
            for sty in ny0..ny1 {
                for stx in nx0..nx1 {
                    *self.tiles[morton_st_idx(stx, sty)].get() = 0;
                }
            }
        }
        *self.stx0.get() = nx0;
        *self.sty0.get() = ny0;
        *self.stx1.get() = nx1;
        *self.sty1.get() = ny1;
        *self.key.get() = AttachmentTrackKey::from_attachment(att, area, epoch);
        *self.clean_s8.get() = stencil;
    }
}

/// Number of simultaneously cached color MRT slots (up to 4 local L1 quarters + overflow
/// 64 KiB chunks leased from `SharedCachePool`, covering all 8 MRTs).
pub const MAX_CACHED_COLOR_SLOTS: usize = MAX_COLOR_ATTACHMENTS;

/// Per-MRT cache assignment computed once per subpass/renderpass for `SuperTileCache`
/// (local 64 KiB `4 × 16 KiB` L1 `color_pool` plus overflow 64 KiB chunks from `SharedCachePool`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ColorCachePlan {
    /// Cache slot `0..8` if cached in `SuperTileCache`, or `0xFF` for direct framebuffer writes.
    pub slot: u8,
    /// Starting 16 KiB quarter `0..4` inside `SuperTileCache::color_pool` (`0` when `use_shared_pool`).
    pub q_start: u8,
    /// Number of contiguous 16 KiB quarters owned (`1` = 256B/tile, `2` = 512B/tile, `4` = 1024B/tile).
    pub q_units: u8,
    /// Active pixel width in bytes (`1`, `2`, `4`, `8`, or `16`).
    pub bpp: u8,
    /// True when cached as 4× MSAA `TileMsaa4`.
    pub is_msaa: bool,
    /// True when overflowing local L1 `color_pool` into a leased 64 KiB chunk from `SharedCachePool`.
    pub use_shared_pool: bool,
}

impl ColorCachePlan {
    pub const UNCACHED: Self = Self {
        slot: 0xFF,
        q_start: 0,
        q_units: 0,
        bpp: 0,
        is_msaa: false,
        use_shared_pool: false,
    };

    #[inline(always)]
    pub const fn is_cached(self) -> bool {
        self.slot < MAX_CACHED_COLOR_SLOTS as u8
    }
}

impl Default for ColorCachePlan {
    fn default() -> Self {
        Self::UNCACHED
    }
}

/// Assign up to 4 contiguous 16 KiB quarters (`64 KiB` total) of local `SuperTileCache::color_pool`
/// across a subpass's highest-priority color attachments, spilling any remaining eligible MRTs
/// (up to all 8) into leased 64 KiB chunks from `SharedCachePool` (with runtime direct-FB fallback
/// if the shared pool is momentarily exhausted). Also returns `depth_aliased` when `depth` shares
/// backing memory with any color attachment.
///
/// Priority heuristic (resolved ONCE at subpass/rendering begin, zero per-draw cost):
/// - Skips null, aliased, or non-cacheable attachments.
/// - Prioritizes `loc == 0`, transient/resolved attachments (`store != STORE` or resolve target),
///   `LOAD_OP_CLEAR` targets, and MSAA targets, with lower `loc` as deterministic tie-breaker.
/// - Greedily packs aligned slices (`4` -> `q0`, `2` -> `q0`/`q2`, `1` -> first free quarter) in
///   local L1 first, then assigns overflow MRTs `use_shared_pool = true`.
pub fn plan_subpass_color_cache(
    colors: &[ActiveAttachment; MAX_COLOR_ATTACHMENTS],
    color_count: usize,
    depth: &ActiveAttachment,
    transient_mask: u8,
    clear_mask: u8,
) -> ([ColorCachePlan; MAX_COLOR_ATTACHMENTS], bool) {
    let mut plans = [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
    let count = color_count.min(MAX_COLOR_ATTACHMENTS);
    let mut depth_aliased = false;

    // Detect any aliased backing pointers between color attachments or depth.
    let mut aliased_mask = 0u8;
    for i in 0..count {
        let pi = colors[i].ptr;
        if pi.is_null() {
            continue;
        }
        if !depth.ptr.is_null() && depth.ptr == pi {
            aliased_mask |= 1u8 << i;
            depth_aliased = true;
        }
        for j in (i + 1)..count {
            if colors[j].ptr == pi {
                aliased_mask |= (1u8 << i) | (1u8 << j);
            }
        }
    }

    // Collect eligible candidates with priority scores.
    let mut cands: [(i32, usize, u8, u8, bool); MAX_COLOR_ATTACHMENTS] =
        [(0, 0, 0, 0, false); MAX_COLOR_ATTACHMENTS];
    let mut cand_count = 0usize;
    for loc in 0..count {
        let att = &colors[loc];
        if att.ptr.is_null() || (aliased_mask & (1u8 << loc)) != 0 {
            continue;
        }
        let Some((q_units, bpp)) = cached_color_tile_layout(att.format, att.samples) else {
            continue;
        };
        let is_msaa = att.samples > 1;
        let mut score = (MAX_COLOR_ATTACHMENTS - loc) as i32;
        if loc == 0 {
            score += 100;
        }
        if (transient_mask & (1u8 << loc)) != 0 {
            score += 40;
        }
        if (clear_mask & (1u8 << loc)) != 0 {
            score += 20;
        }
        if is_msaa {
            score += 20;
        }
        cands[cand_count] = (score, loc, q_units, bpp, is_msaa);
        cand_count += 1;
    }

    // Simple insertion sort descending by score (at most 8 items).
    for i in 1..cand_count {
        let key = cands[i];
        let mut j = i;
        while j > 0 && cands[j - 1].0 < key.0 {
            cands[j] = cands[j - 1];
            j -= 1;
        }
        cands[j] = key;
    }

    let mut free_q = 0b1111u8;
    let mut next_slot = 0u8;
    for &(_, loc, q_units, bpp, is_msaa) in &cands[..cand_count] {
        if next_slot >= MAX_CACHED_COLOR_SLOTS as u8 {
            break;
        }
        let alloc = match q_units {
            4 => {
                if free_q == 0b1111 {
                    Some((0u8, 0b1111u8))
                } else {
                    None
                }
            }
            2 => {
                if (free_q & 0b0011) == 0b0011 {
                    Some((0u8, 0b0011u8))
                } else if (free_q & 0b1100) == 0b1100 {
                    Some((2u8, 0b1100u8))
                } else {
                    None
                }
            }
            1 => {
                let q = free_q.trailing_zeros() as u8;
                if q < 4 {
                    Some((q, 1u8 << q))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((q_start, mask)) = alloc {
            free_q &= !mask;
            plans[loc] = ColorCachePlan {
                slot: next_slot,
                q_start,
                q_units,
                bpp,
                is_msaa,
                use_shared_pool: false,
            };
            next_slot += 1;
        } else {
            // Overflow local 64 KiB L1 color pool -> lease a 64 KiB chunk from `SharedCachePool`.
            plans[loc] = ColorCachePlan {
                slot: next_slot,
                q_start: 0,
                q_units,
                bpp,
                is_msaa,
                use_shared_pool: true,
            };
            next_slot += 1;
        }
    }

    (plans, depth_aliased)
}

/// Lock-free 16 KiB quarter allocator backing persistent per-screen-supertile RT caches.
///
/// Backed by a single demand-paged anonymous `mmap` (`VROOOM_SCREEN_TILE_CACHE_MB`, default 64 MiB
/// = 4096 quarters; `0` disables persistent screen-tile caches for legacy per-worker A/B tests).
/// Each 64-bit `CachePadded<AtomicU64>` manages 1 MiB (64 × 16 KiB quarters), so worker-hinted
/// allocation (`hint_word = worker_id`) hits per-worker cache lines with zero cross-core contention
/// and naturally supports aligned 1-, 2-, and 4-quarter (16/32/64 KiB) leases without multi-word locks.
pub struct ScreenTileQuarterPool {
    base: *mut u8,
    total_bytes: usize,
    num_words: usize,
    free_words: Box<[CachePadded<AtomicU64>]>,
    free_quarters: CachePadded<AtomicI32>,
}

unsafe impl Send for ScreenTileQuarterPool {}
unsafe impl Sync for ScreenTileQuarterPool {}

impl ScreenTileQuarterPool {
    const QUARTER_BYTES: usize = 16 * 1024;
    const DEFAULT_MB: usize = 64;
    const MAX_MB: usize = 1024;

    pub fn new_mb(mb: usize) -> Self {
        let mb = mb.min(Self::MAX_MB);
        if mb == 0 {
            return Self {
                base: core::ptr::null_mut(),
                total_bytes: 0,
                num_words: 0,
                free_words: Box::new([]),
                free_quarters: CachePadded(AtomicI32::new(0)),
            };
        }
        let num_words = mb; // 1 word = 64 quarters × 16 KiB = 1 MiB exact!
        let total_quarters = num_words * 64;
        let total_bytes = total_quarters * Self::QUARTER_BYTES;
        let base = unsafe {
            let p = libc::mmap(
                core::ptr::null_mut(),
                total_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if p == libc::MAP_FAILED {
                return Self {
                    base: core::ptr::null_mut(),
                    total_bytes: 0,
                    num_words: 0,
                    free_words: Box::new([]),
                    free_quarters: CachePadded(AtomicI32::new(0)),
                };
            }
            p as *mut u8
        };
        let mut words = Vec::with_capacity(num_words);
        for _ in 0..num_words {
            words.push(CachePadded(AtomicU64::new(u64::MAX)));
        }
        Self {
            base,
            total_bytes,
            num_words,
            free_words: words.into_boxed_slice(),
            free_quarters: CachePadded(AtomicI32::new(total_quarters as i32)),
        }
    }

    #[inline(always)]
    pub fn is_enabled(&self) -> bool {
        self.num_words > 0 && !self.base.is_null()
    }

    #[inline(always)]
    pub fn has_free(&self) -> bool {
        self.free_quarters.0.load(Ordering::Relaxed) > 0
    }

    #[cfg(test)]
    #[inline(always)]
    pub fn free_count(&self) -> u32 {
        self.free_quarters.0.load(Ordering::Relaxed).max(0) as u32
    }

    #[cfg(test)]
    #[inline(always)]
    pub fn total_quarters(&self) -> u32 {
        (self.num_words * 64) as u32
    }

    /// Allocate `q_units` (`1`, `2`, or `4`) naturally-aligned consecutive 16 KiB quarters.
    #[inline]
    pub fn alloc(&self, q_units: u8, hint_word: usize) -> Option<(u32, *mut u8)> {
        if self.num_words == 0 || !matches!(q_units, 1 | 2 | 4) {
            return None;
        }
        // `free()` increments `free_quarters` BEFORE setting the bitmap bit, so `free_quarters`
        // never underestimates truly available quarters (zero false-overflow race).
        if self.free_quarters.0.load(Ordering::Acquire) < (q_units as i32) {
            return None;
        }
        let mut wi = hint_word % self.num_words;
        for _ in 0..self.num_words {
            let atom = &self.free_words[wi].0;
            let mut w = atom.load(Ordering::Relaxed);
            loop {
                let (avail, mask_base) = match q_units {
                    1 => (w, 1u64),
                    2 => (w & (w >> 1) & 0x5555_5555_5555_5555u64, 0x3u64),
                    _ => (
                        w & (w >> 1) & (w >> 2) & (w >> 3) & 0x1111_1111_1111_1111u64,
                        0xFu64,
                    ),
                };
                if avail == 0 {
                    break;
                }
                let bit = avail.trailing_zeros();
                let mask = mask_base << bit;
                match atom.compare_exchange_weak(
                    w,
                    w & !mask,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        self.free_quarters
                            .0
                            .fetch_sub(q_units as i32, Ordering::Relaxed);
                        let q_idx = (wi as u32) * 64 + bit;
                        let ptr = unsafe { self.base.add((q_idx as usize) * Self::QUARTER_BYTES) };
                        return Some((q_idx, ptr));
                    }
                    Err(actual) => {
                        w = actual;
                        core::hint::spin_loop();
                    }
                }
            }
            wi += 1;
            if wi == self.num_words {
                wi = 0;
            }
        }
        None
    }

    #[inline]
    pub fn free(&self, start_q: u32, q_units: u8) {
        debug_assert!(matches!(q_units, 1 | 2 | 4));
        let wi = (start_q / 64) as usize;
        let bit = start_q & 63;
        debug_assert!(wi < self.num_words && bit + (q_units as u32) <= 64);
        let mask = ((1u64 << q_units) - 1) << bit;
        // Increment `free_quarters` BEFORE publishing the free bit so `alloc()` never sees
        // `free_quarters < q_units` while a free bit is present.
        self.free_quarters
            .0
            .fetch_add(q_units as i32, Ordering::Release);
        let prev = self.free_words[wi].0.fetch_or(mask, Ordering::Release);
        debug_assert_eq!(prev & mask, 0, "double-free of ScreenTileQuarterPool quarter");
    }
}

impl Drop for ScreenTileQuarterPool {
    fn drop(&mut self) {
        if !self.base.is_null() && self.total_bytes > 0 {
            unsafe {
                libc::munmap(self.base as *mut libc::c_void, self.total_bytes);
            }
            self.base = core::ptr::null_mut();
            self.total_bytes = 0;
        }
    }
}

/// Options governing end-of-pass persistent screen-tile cache flush / discard / direct MSAA resolve.
#[derive(Copy, Clone)]
pub struct ScreenCacheFlushOpts {
    pub discard_color0: bool,
    pub color0_ptr: *mut u8,
    pub discard_depth: bool,
    pub depth_ptr: *mut u8,
    pub direct_resolve_color0: bool,
    pub resolve_color0_dst: ActiveAttachment,
    pub resolve_area: PixelRect,
}

impl Default for ScreenCacheFlushOpts {
    fn default() -> Self {
        Self {
            discard_color0: false,
            color0_ptr: core::ptr::null_mut(),
            discard_depth: false,
            depth_ptr: core::ptr::null_mut(),
            direct_resolve_color0: false,
            resolve_color0_dst: ActiveAttachment::default(),
            resolve_area: PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: 0,
                max_y: 0,
            },
        }
    }
}

unsafe impl Send for ScreenCacheFlushOpts {}
unsafe impl Sync for ScreenCacheFlushOpts {}

#[derive(Copy, Clone)]
struct CachedColorSlot {
    att: ActiveAttachment,
    /// Pointer to this slot's 16/32/64 KiB storage (local pool, screen quarter pool, or SharedCachePool).
    base_ptr: *mut u8,
    /// `0` => not from `SharedCachePool`; `chunk_idx + 1` => leased 64 KiB chunk from `SharedCachePool::global()`.
    shared_chunk_plus1: u32,
    /// `0` => not from `ScreenTileQuarterPool`; `start_q + 1` => leased `q_units` quarters.
    screen_q_start_plus1: u32,
    st_x: i32,
    st_y: i32,
    q_start: u8,
    q_units: u8,
    screen_q_units: u8,
    q_mask: u8,
    tile_bpp: u8,
    is_msaa: bool,
    replicate_packed: bool,
    loaded: u64,
    dirty: u64,
    fc_mask_ptr: *mut u64,
    fc_pending: u64,
    fc_word: u32,
    packed_table: *const MsaaPackedTable,
}

impl Default for CachedColorSlot {
    fn default() -> Self {
        Self {
            att: ActiveAttachment::default(),
            base_ptr: core::ptr::null_mut(),
            shared_chunk_plus1: 0,
            screen_q_start_plus1: 0,
            st_x: 0,
            st_y: 0,
            q_start: 0,
            q_units: 0,
            screen_q_units: 0,
            q_mask: 0,
            tile_bpp: 0,
            is_msaa: false,
            replicate_packed: false,
            loaded: 0,
            dirty: 0,
            fc_mask_ptr: core::ptr::null_mut(),
            fc_pending: 0,
            fc_word: 0,
            packed_table: core::ptr::null(),
        }
    }
}

#[derive(Copy, Clone)]
struct CachedDepthSlot {
    att: ActiveAttachment,
    base_ptr: *mut u8,
    /// `0` => local `depth_pool`; `start_q + 1` => leased `q_units` quarters from `ScreenTileQuarterPool`.
    screen_q_start_plus1: u32,
    st_x: i32,
    st_y: i32,
    q_units: u8,
    screen_q_units: u8,
    tile_bpp: u8,
    is_msaa: bool,
    replicate_packed: bool,
    loaded: u64,
    dirty: u64,
    fc_mask_ptr: *mut u64,
    fc_pending: u64,
    fc_word: u32,
    fc_s8: u8,
    packed_table: *const MsaaPackedTable,
}

impl Default for CachedDepthSlot {
    fn default() -> Self {
        Self {
            att: ActiveAttachment::default(),
            base_ptr: core::ptr::null_mut(),
            screen_q_start_plus1: 0,
            st_x: 0,
            st_y: 0,
            q_units: 0,
            screen_q_units: 0,
            tile_bpp: 0,
            is_msaa: false,
            replicate_packed: false,
            loaded: 0,
            dirty: 0,
            fc_mask_ptr: core::ptr::null_mut(),
            fc_pending: 0,
            fc_word: 0,
            fc_s8: 0,
            packed_table: core::ptr::null(),
        }
    }
}

/// Fixed 128 KiB per-worker L1 backing used when persistent screen-tile caching is disabled or full.
#[repr(C, align(64))]
struct LocalTilePools {
    color_pool: [[u8; 16384]; 4],
    depth_pool: [[u8; 16384]; 4],
}

/// Lazily-allocated MSAA auxiliary metadata (~20.5 KiB): zero bytes allocated on 1× passes!
#[repr(C, align(64))]
struct ScreenTileMsaaAux {
    depth_s8: [TileMsaa4S8; 64],
    color_packed: [[u64; 64]; MAX_CACHED_COLOR_SLOTS],
    depth_packed: [u64; 64],
}

impl ScreenTileMsaaAux {
    fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe { Box::from_raw(ptr) }
    }
}

enum CacheBacking {
    /// Legacy per-worker 64 KiB color + 64 KiB depth backing (auto-flushed on super-tile release).
    Local(Box<LocalTilePools>),
    /// Persistent per-screen-supertile backing leasing quarters on-demand from `ScreenTileQuarterPool`.
    Screen(*const ScreenTileQuarterPool),
}

/// Unified 64×64 super-tile cache supporting BOTH legacy per-worker L1 pools (`CacheBacking::Local`)
/// and persistent per-screen-supertile quarter leases (`CacheBacking::Screen`):
/// - `1×` single/multi-MRT `1/2/4 Bpp` (1 quarter = 16 KiB each, L1D set-coloring `(sub_idx + q_start * 4) & 63`)
/// - `1×` wide `8 Bpp` (2 quarters = 32 KiB) & `16 Bpp` (4 quarters = 64 KiB)
/// - `4× MSAA` `32 Bpp` (`TileMsaa4`: 4 quarters = 64 KiB, 64B = 1 cache line / quad)
/// - Depth `1×` (`D16`/`D32F`/`D24S8`: 1q; `D32F_S8`: 2q) and `4× MSAA` (4q)
/// - Supports end-of-pass `STORE_OP_DONT_CARE` zero-DRAM discard and direct-from-cache 4× MSAA resolve.
#[repr(C, align(64))]
struct SuperTileCache {
    backing: CacheBacking,
    msaa_aux: Option<Box<ScreenTileMsaaAux>>,
    color_slots: [CachedColorSlot; MAX_CACHED_COLOR_SLOTS],
    depth_slot: CachedDepthSlot,
    st_size: SuperTileSize,
    resident_marked: bool,
}

unsafe impl Send for SuperTileCache {}
unsafe impl Sync for SuperTileCache {}

const _: () = {
    assert!(core::mem::align_of::<LocalTilePools>() == 64);
    assert!(core::mem::size_of::<[[u8; 16384]; 4]>() == 64 * 1024);
    assert!(core::mem::size_of::<[TileU32; 64]>() == 16 * 1024);
    assert!(core::mem::size_of::<[TileMsaa4; 64]>() == 64 * 1024);
};

#[inline(always)]
fn att_matches(a: &ActiveAttachment, b: &ActiveAttachment) -> bool {
    a.ptr == b.ptr
        && a.width == b.width
        && a.height == b.height
        && a.row_stride == b.row_stride
        && a.format == b.format
        && a.samples == b.samples
        && a.sample_stride == b.sample_stride
}

#[inline(always)]
fn is_tile_interior(tile_px_x: i32, tile_px_y: i32, w: u32, h: u32) -> bool {
    tile_px_x >= 0 && tile_px_y >= 0 && (tile_px_x + 8) <= (w as i32) && (tile_px_y + 8) <= (h as i32)
}

#[inline(always)]
const fn quarter_mask(q_start: u8, q_units: u8) -> u8 {
    (((1u32 << q_units) - 1) << q_start) as u8
}

impl SuperTileCache {
    #[cfg(test)]
    fn new_boxed() -> Box<Self> {
        Self::new_boxed_with_size(SuperTileSize::S64)
    }

    fn new_boxed_with_size(st_size: SuperTileSize) -> Box<Self> {
        let layout = std::alloc::Layout::new::<LocalTilePools>();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut LocalTilePools };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        let pools = unsafe { Box::from_raw(ptr) };
        Box::new(Self {
            backing: CacheBacking::Local(pools),
            msaa_aux: None,
            color_slots: [CachedColorSlot::default(); MAX_CACHED_COLOR_SLOTS],
            depth_slot: CachedDepthSlot::default(),
            st_size,
            resident_marked: false,
        })
    }

    fn new_screen_boxed(pool: *const ScreenTileQuarterPool, st_size: SuperTileSize) -> Box<Self> {
        Box::new(Self {
            backing: CacheBacking::Screen(pool),
            msaa_aux: None,
            color_slots: [CachedColorSlot::default(); MAX_CACHED_COLOR_SLOTS],
            depth_slot: CachedDepthSlot::default(),
            st_size,
            resident_marked: false,
        })
    }

    #[inline(always)]
    fn ensure_msaa_aux(&mut self) -> &mut ScreenTileMsaaAux {
        self.msaa_aux.get_or_insert_with(ScreenTileMsaaAux::new_boxed)
    }

    #[inline(always)]
    fn has_any_active(&self) -> bool {
        if !self.depth_slot.base_ptr.is_null()
            || self.depth_slot.loaded != 0
            || self.depth_slot.dirty != 0
            || self.depth_slot.screen_q_start_plus1 != 0
        {
            return true;
        }
        for i in 0..MAX_CACHED_COLOR_SLOTS {
            let s = &self.color_slots[i];
            if !s.base_ptr.is_null()
                || s.loaded != 0
                || s.dirty != 0
                || s.shared_chunk_plus1 != 0
                || s.screen_q_start_plus1 != 0
            {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn slot_tile_ptr_mut(s: &CachedColorSlot, st_size: SuperTileSize, sub_idx: usize) -> *mut u8 {
        let mask = st_size.sub_tiles() - 1;
        match s.q_units {
            1 => {
                // Zero-cost L1D cache-set coloring across 4 planar quarters:
                // q_start=0 -> sub_idx (identical to legacy TileU32), q_start=1..3 -> +4/+8/+12 tiles.
                let slot_tile = (sub_idx + (s.q_start as usize) * 4) & mask;
                unsafe { s.base_ptr.add(slot_tile * 256) }
            }
            2 => {
                let slot_tile = (sub_idx + (s.q_start as usize) * 2) & mask;
                unsafe { s.base_ptr.add(slot_tile * 512) }
            }
            _ => unsafe { s.base_ptr.add(sub_idx * 1024) },
        }
    }

    #[inline(always)]
    fn slot_tile_ptr(s: &CachedColorSlot, st_size: SuperTileSize, sub_idx: usize) -> *const u8 {
        Self::slot_tile_ptr_mut(s, st_size, sub_idx) as *const u8
    }

    #[inline(always)]
    fn depth_tile_ptr_mut(&self, q_units: u8, sub_idx: usize) -> *mut u8 {
        let stride = match q_units {
            1 => 256usize,
            2 => 512usize,
            _ => 1024usize,
        };
        unsafe { self.depth_slot.base_ptr.add(sub_idx * stride) }
    }

    #[inline(always)]
    fn depth_tile_ptr(&self, q_units: u8, sub_idx: usize) -> *const u8 {
        self.depth_tile_ptr_mut(q_units, sub_idx) as *const u8
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn bind_color_slot(
        &mut self,
        slot_idx: usize,
        q_start: u8,
        q_units: u8,
        tile_bpp: u8,
        use_shared_pool: bool,
        worker_id: usize,
        st_idx: usize,
        stx: u32,
        sty: u32,
        st_px_x: i32,
        st_px_y: i32,
        att: ActiveAttachment,
        fc: Option<&FastClearPlane>,
        replicate_packed: bool,
        packed_table: *const MsaaPackedTable,
    ) -> bool {
        let is_msaa = att.samples > 1;
        let is_screen = matches!(self.backing, CacheBacking::Screen(_));
        let qm = if is_screen || use_shared_pool {
            0
        } else {
            quarter_mask(q_start, q_units)
        };
        let cur = &self.color_slots[slot_idx];
        let cur_shared = cur.shared_chunk_plus1 != 0;
        let same = !cur.base_ptr.is_null()
            && (is_screen || cur_shared == use_shared_pool)
            && cur.st_x == st_px_x
            && cur.st_y == st_px_y
            && cur.q_start == q_start
            && cur.q_units == q_units
            && cur.tile_bpp == tile_bpp
            && cur.is_msaa == is_msaa
            && att_matches(&cur.att, &att);
        if same {
            if replicate_packed {
                self.color_slots[slot_idx].replicate_packed = true;
            }
            return true;
        }
        // Flush this slot and any other active slot overlapping our target quarters or backing ptr.
        for other in 0..MAX_CACHED_COLOR_SLOTS {
            let s = &self.color_slots[other];
            let active = !s.base_ptr.is_null()
                || s.loaded != 0
                || s.dirty != 0
                || s.shared_chunk_plus1 != 0
                || s.screen_q_start_plus1 != 0;
            if active
                && (other == slot_idx
                    || (qm != 0 && (s.q_mask & qm) != 0)
                    || (!att.ptr.is_null() && s.att.ptr == att.ptr))
            {
                self.flush_color_slot(other);
            }
        }
        if is_msaa && self.msaa_aux.is_none() {
            self.msaa_aux = Some(ScreenTileMsaaAux::new_boxed());
        }
        let screen_q_units = self.st_size.screen_quarters_for(q_units);
        let (base_ptr, shared_chunk_plus1, screen_q_start_plus1) = match self.backing {
            CacheBacking::Screen(pool) => match (*pool).alloc(screen_q_units, worker_id) {
                Some((start_q, ptr)) => (ptr, 0, start_q + 1),
                None => return false,
            },
            CacheBacking::Local(ref mut pools) => {
                if use_shared_pool {
                    match SharedCachePool::global().alloc_rt_chunk() {
                        Some((chunk_idx, ptr)) => (ptr, chunk_idx + 1, 0),
                        None => return false,
                    }
                } else {
                    (
                        pools
                            .color_pool
                            .as_mut_ptr()
                            .cast::<u8>()
                            .add((q_start as usize) * 16384),
                        0,
                        0,
                    )
                }
            }
        };
        let (fc_ptr, fc_pending, fc_word) = if let Some(fc_plane) = fc {
            fc_plane.lookup_supertile(st_idx, stx, sty, &att)
        } else {
            (core::ptr::null_mut(), 0, 0)
        };
        self.color_slots[slot_idx] = CachedColorSlot {
            att,
            base_ptr,
            shared_chunk_plus1,
            screen_q_start_plus1,
            st_x: st_px_x,
            st_y: st_px_y,
            q_start,
            q_units,
            screen_q_units,
            q_mask: qm,
            tile_bpp,
            is_msaa,
            replicate_packed,
            loaded: 0,
            dirty: 0,
            fc_mask_ptr: fc_ptr,
            fc_pending,
            fc_word,
            packed_table,
        };
        true
    }

    #[inline(always)]
    fn flush_color_matching_ptr(&mut self, ptr: *mut u8) {
        if ptr.is_null() {
            return;
        }
        for i in 0..MAX_CACHED_COLOR_SLOTS {
            let s = &self.color_slots[i];
            if (!s.base_ptr.is_null()
                || s.loaded != 0
                || s.dirty != 0
                || s.shared_chunk_plus1 != 0
                || s.screen_q_start_plus1 != 0)
                && s.att.ptr == ptr
            {
                self.flush_color_slot(i);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn bind_depth(
        &mut self,
        q_units: u8,
        tile_bpp: u8,
        worker_id: usize,
        st_idx: usize,
        stx: u32,
        sty: u32,
        st_px_x: i32,
        st_px_y: i32,
        att: ActiveAttachment,
        fc: Option<&FastClearPlane>,
        replicate_packed: bool,
        packed_table: *const MsaaPackedTable,
    ) -> bool {
        let is_msaa = att.samples > 1;
        let cur = &self.depth_slot;
        let same = !cur.base_ptr.is_null()
            && cur.st_x == st_px_x
            && cur.st_y == st_px_y
            && cur.q_units == q_units
            && cur.tile_bpp == tile_bpp
            && cur.is_msaa == is_msaa
            && att_matches(&cur.att, &att);
        if same {
            if replicate_packed {
                self.depth_slot.replicate_packed = true;
            }
            return true;
        }
        if !cur.base_ptr.is_null() || cur.loaded != 0 || cur.dirty != 0 || cur.screen_q_start_plus1 != 0 {
            self.flush_depth();
        }
        if is_msaa && self.msaa_aux.is_none() {
            self.msaa_aux = Some(ScreenTileMsaaAux::new_boxed());
        }
        let screen_q_units = self.st_size.screen_quarters_for(q_units);
        let (base_ptr, screen_q_start_plus1) = match self.backing {
            CacheBacking::Screen(pool) => match (*pool).alloc(screen_q_units, worker_id) {
                Some((start_q, ptr)) => (ptr, start_q + 1),
                None => return false,
            },
            CacheBacking::Local(ref mut pools) => (pools.depth_pool.as_mut_ptr().cast::<u8>(), 0),
        };
        let (fc_ptr, fc_pending, fc_word, fc_s8) = if let Some(fc_plane) = fc {
            fc_plane.lookup_supertile_ds(st_idx, stx, sty, &att)
        } else {
            (core::ptr::null_mut(), 0, 0, 0)
        };
        self.depth_slot = CachedDepthSlot {
            att,
            base_ptr,
            screen_q_start_plus1,
            st_x: st_px_x,
            st_y: st_px_y,
            q_units,
            screen_q_units,
            tile_bpp,
            is_msaa,
            replicate_packed,
            loaded: 0,
            dirty: 0,
            fc_mask_ptr: fc_ptr,
            fc_pending,
            fc_word,
            fc_s8,
            packed_table,
        };
        true
    }

    #[inline(always)]
    fn unbind_depth_if_loaded(&mut self) {
        if !self.depth_slot.base_ptr.is_null()
            || self.depth_slot.loaded != 0
            || self.depth_slot.dirty != 0
            || self.depth_slot.screen_q_start_plus1 != 0
        {
            self.flush_depth();
        }
    }

    #[inline(always)]
    unsafe fn get_color_tile_ptr_mut(
        &mut self,
        slot_idx: usize,
        sub_idx: usize,
        tile_px_x: i32,
        tile_px_y: i32,
        interior: bool,
        overwrite_all: bool,
    ) -> *mut u8 {
        let bit = 1u64 << sub_idx;
        let s = &self.color_slots[slot_idx];
        let tile_ptr = Self::slot_tile_ptr_mut(s, self.st_size, sub_idx);
        if (s.loaded & bit) == 0 {
            if !overwrite_all {
                if (s.fc_pending & bit) != 0 && s.tile_bpp == 4 {
                    (*(tile_ptr as *mut TileU32)).fill(s.fc_word);
                } else if (s.fc_pending & bit) != 0 && s.tile_bpp == 1 {
                    core::ptr::write_bytes(tile_ptr, s.fc_word as u8, 64);
                } else {
                    fetch_tile_1x(&s.att, tile_px_x, tile_px_y, interior, tile_ptr, s.tile_bpp);
                }
            }
            self.color_slots[slot_idx].loaded |= bit;
        }
        tile_ptr
    }

    #[inline(always)]
    unsafe fn get_color_tile_msaa_mut(
        &mut self,
        slot_idx: usize,
        sub_idx: usize,
        tile_idx: usize,
        tile_px_x: i32,
        tile_px_y: i32,
        interior: bool,
        overwrite_all: bool,
    ) -> (&mut TileMsaa4, &mut u64) {
        let bit = 1u64 << sub_idx;
        let s = self.color_slots[slot_idx];
        let loaded = (s.loaded & bit) != 0;
        if !loaded {
            self.color_slots[slot_idx].loaded |= bit;
        }
        let tile = &mut *(s.base_ptr.cast::<TileMsaa4>().add(sub_idx));
        let packed = &mut self.ensure_msaa_aux().color_packed[slot_idx][sub_idx];
        if !loaded {
            if overwrite_all {
                *packed = u64::MAX;
            } else if (s.fc_pending & bit) != 0 {
                tile.fill_s0_packed(s.fc_word);
                *packed = u64::MAX;
            } else {
                let p = if !s.packed_table.is_null() {
                    (*s.packed_table).get(tile_idx)
                } else {
                    0
                };
                *packed = p;
                fetch_tile_msaa4(&s.att, tile_px_x, tile_px_y, interior, p, tile);
            }
        }
        (tile, packed)
    }

    #[inline(always)]
    unsafe fn get_color_tile_msaa_u8_mut(
        &mut self,
        slot_idx: usize,
        sub_idx: usize,
        tile_px_x: i32,
        tile_px_y: i32,
        interior: bool,
        overwrite_all: bool,
    ) -> (&mut TileMsaa4S8, &mut u64) {
        let bit = 1u64 << sub_idx;
        let s = self.color_slots[slot_idx];
        let loaded = (s.loaded & bit) != 0;
        if !loaded {
            self.color_slots[slot_idx].loaded |= bit;
        }
        let tile = &mut *(s.base_ptr.cast::<TileMsaa4S8>().add(sub_idx));
        let packed = &mut self.ensure_msaa_aux().color_packed[slot_idx][sub_idx];
        if !loaded {
            if overwrite_all {
                *packed = u64::MAX;
            } else if (s.fc_pending & bit) != 0 {
                tile.fill_s0_packed(s.fc_word as u8);
                *packed = u64::MAX;
            } else {
                *packed = 0;
                fetch_tile_msaa4_u8(&s.att, tile_px_x, tile_px_y, interior, 0, tile);
            }
        }
        (tile, packed)
    }

    #[inline(always)]
    fn mark_color_slot_dirty(&mut self, slot_idx: usize, sub_idx: usize) {
        self.color_slots[slot_idx].dirty |= 1u64 << sub_idx;
    }

    #[inline(always)]
    unsafe fn get_depth_tile_ptr_mut(
        &mut self,
        sub_idx: usize,
        tile_px_x: i32,
        tile_px_y: i32,
        interior: bool,
        overwrite_all: bool,
    ) -> *mut u8 {
        let bit = 1u64 << sub_idx;
        let s = self.depth_slot;
        let tile_ptr = self.depth_tile_ptr_mut(s.q_units, sub_idx);
        if (s.loaded & bit) == 0 {
            if !overwrite_all {
                if (s.fc_pending & bit) != 0 && s.tile_bpp == 4 {
                    (*(tile_ptr as *mut TileU32)).fill(s.fc_word);
                } else if (s.fc_pending & bit) != 0
                    && s.tile_bpp == 1
                    && s.att.format == sys::VK_FORMAT_S8_UINT
                {
                    core::ptr::write_bytes(tile_ptr, s.fc_s8, 64);
                } else if (s.fc_pending & bit) != 0
                    && s.tile_bpp == 8
                    && s.att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT
                {
                    let word64 = (s.fc_word as u64) | ((s.fc_s8 as u64) << 32);
                    let p64 = tile_ptr as *mut u64;
                    for i in 0..64usize {
                        *p64.add(i) = word64;
                    }
                } else {
                    fetch_tile_1x(&s.att, tile_px_x, tile_px_y, interior, tile_ptr, s.tile_bpp);
                }
            }
            self.depth_slot.loaded |= bit;
        }
        tile_ptr
    }

    #[inline(always)]
    unsafe fn get_depth_tile_msaa_mut(
        &mut self,
        sub_idx: usize,
        tile_idx: usize,
        tile_px_x: i32,
        tile_px_y: i32,
        interior: bool,
        overwrite_all: bool,
    ) -> (&mut TileMsaa4, Option<&mut TileMsaa4S8>, &mut u64) {
        let bit = 1u64 << sub_idx;
        let s = self.depth_slot;
        let loaded = (s.loaded & bit) != 0;
        if !loaded {
            self.depth_slot.loaded |= bit;
        }
        let tile = &mut *(s.base_ptr.cast::<TileMsaa4>().add(sub_idx));
        let aux = self.ensure_msaa_aux();
        let packed = &mut aux.depth_packed[sub_idx];
        if s.att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT {
            let s8_tile = &mut aux.depth_s8[sub_idx];
            if !loaded {
                if (s.fc_pending & bit) != 0 {
                    tile.fill_s0_packed(s.fc_word);
                    s8_tile.0.fill(s.fc_s8);
                    *packed = u64::MAX;
                } else {
                    let p = if !s.packed_table.is_null() {
                        (*s.packed_table).get(tile_idx)
                    } else {
                        0
                    };
                    *packed = p;
                    fetch_tile_msaa4_d32s8(
                        &s.att,
                        tile_px_x,
                        tile_px_y,
                        interior,
                        p,
                        tile,
                        s8_tile,
                    );
                }
            }
            return (tile, Some(s8_tile), packed);
        }
        if !loaded {
            if overwrite_all {
                *packed = u64::MAX;
            } else if (s.fc_pending & bit) != 0 {
                tile.fill_s0_packed(s.fc_word);
                *packed = u64::MAX;
            } else {
                let p = if !s.packed_table.is_null() {
                    (*s.packed_table).get(tile_idx)
                } else {
                    0
                };
                *packed = p;
                fetch_tile_msaa4(&s.att, tile_px_x, tile_px_y, interior, p, tile);
            }
        }
        (tile, None, packed)
    }

    /// Returns `true` when 8×8 tile `sub_idx` is still untouched in the deferred fast-clear state
    /// (`S8_UINT`) AND `face` fails on `fc_s8` with no stencil mutation — allowing O(1) wave
    /// rejection without allocating, filling, or marking the tile loaded/dirty.
    #[inline(always)]
    fn can_fast_reject_s8_tile(&self, sub_idx: usize, face: &StencilFaceState) -> bool {
        let bit = 1u64 << sub_idx;
        let s = self.depth_slot;
        if (s.loaded & bit) != 0
            || (s.fc_pending & bit) == 0
            || s.att.format != sys::VK_FORMAT_S8_UINT
        {
            return false;
        }
        let dst_s = s.fc_s8;
        let ref_u8 = (face.reference & 0xFF) as u8;
        let cmp_mask = (face.compare_mask & 0xFF) as u8;
        if stencil_compare(face.compare_op, ref_u8, dst_s, cmp_mask) {
            return false;
        }
        let wr_mask = (face.write_mask & 0xFF) as u8;
        if wr_mask == 0 || face.fail_op == sys::VK_STENCIL_OP_KEEP {
            return true;
        }
        let op_val = apply_stencil_op(face.fail_op, dst_s, ref_u8);
        mask_stencil_write(dst_s, op_val, wr_mask) == dst_s
    }

    #[inline(always)]
    unsafe fn get_depth_tile_msaa_s8_mut(
        &mut self,
        sub_idx: usize,
        tile_idx: usize,
        tile_px_x: i32,
        tile_px_y: i32,
        interior: bool,
    ) -> (&mut TileMsaa4S8, &mut u64) {
        let bit = 1u64 << sub_idx;
        let s = self.depth_slot;
        let loaded = (s.loaded & bit) != 0;
        if !loaded {
            self.depth_slot.loaded |= bit;
        }
        let tile = &mut *(s.base_ptr.cast::<TileMsaa4S8>().add(sub_idx));
        let packed = &mut self.ensure_msaa_aux().depth_packed[sub_idx];
        if !loaded {
            if (s.fc_pending & bit) != 0 {
                tile.fill_s0_packed(s.fc_s8);
                *packed = u64::MAX;
            } else {
                let p = if !s.packed_table.is_null() {
                    (*s.packed_table).get(tile_idx)
                } else {
                    0
                };
                *packed = p;
                fetch_tile_msaa4_u8(&s.att, tile_px_x, tile_px_y, interior, p, tile);
            }
        }
        (tile, packed)
    }

    #[inline(always)]
    fn mark_depth_dirty(&mut self, sub_idx: usize) {
        self.depth_slot.dirty |= 1u64 << sub_idx;
    }

    #[inline]
    fn flush_color_slot(&mut self, slot_idx: usize) {
        self.flush_color_slot_opts(slot_idx, ScreenCacheFlushOpts::default());
    }

    #[inline]
    fn flush_color_slot_opts(&mut self, slot_idx: usize, opts: ScreenCacheFlushOpts) {
        let s = self.color_slots[slot_idx];
        let flushed = s.dirty;
        let is_c0 = slot_idx == 0 && !opts.color0_ptr.is_null() && s.att.ptr == opts.color0_ptr;
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as usize;
        let tshift = self.st_size.tiles_shift();
        let tmask = tps - 1;
        let full_row = ((1u64 << tps) - 1) as u8;
        if flushed != 0 && !s.base_ptr.is_null() {
            if is_c0 && opts.direct_resolve_color0 && s.is_msaa && s.tile_bpp == 4 {
                // Direct-from-cache 4× MSAA resolve: resolve dirty tiles straight into 1× resolve
                // target with coalesced 256B scanline bursts — zero reads/writes to 4× MSAA DRAM!
                let dst = &opts.resolve_color0_dst;
                let bounds = opts.resolve_area.intersect(PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: dst.width as i32,
                    max_y: dst.height as i32,
                });
                if !bounds.is_empty() && !dst.ptr.is_null() {
                    let st_x = s.st_x;
                    let st_y = s.st_y;
                    let dst_st_interior = st_x >= bounds.min_x
                        && st_y >= bounds.min_y
                        && (st_x + st_px) <= bounds.max_x
                        && (st_y + st_px) <= bounds.max_y;
                    let packed_arr = self
                        .msaa_aux
                        .as_deref()
                        .map(|a| &a.color_packed[slot_idx]);
                    for row in 0..tps {
                        let row_mask = ((flushed >> (row * tps)) as u8) & full_row;
                        if row_mask == 0 {
                            continue;
                        }
                        let ty = st_y + (row as i32) * 8;
                        let row_y_ok = ty >= bounds.min_y && (ty + 8) <= bounds.max_y;
                        let mut col = 0usize;
                        while col < tps {
                            if (row_mask & (1u8 << col)) == 0 {
                                col += 1;
                                continue;
                            }
                            let tx = st_x + (col as i32) * 8;
                            let col_interior = dst_st_interior
                                || (row_y_ok && tx >= bounds.min_x && (tx + 8) <= bounds.max_x);
                            if col_interior {
                                let start = col;
                                let mut resolved_tiles = [TileU32([0u32; 64]); 8];
                                let mut tile_ptrs = [core::ptr::null::<TileU32>(); 8];
                                let mut cnt = 0usize;
                                while col < tps && (row_mask & (1u8 << col)) != 0 {
                                    let cx = st_x + (col as i32) * 8;
                                    if !(dst_st_interior
                                        || (row_y_ok
                                            && cx >= bounds.min_x
                                            && (cx + 8) <= bounds.max_x))
                                    {
                                        break;
                                    }
                                    let sub = row * tps + col;
                                    let p = packed_arr.map(|a| a[sub]).unwrap_or(0);
                                    let src_tile =
                                        unsafe { &*(s.base_ptr.cast::<TileMsaa4>().add(sub)) };
                                    resolved_tiles[cnt] =
                                        resolve_tile_msaa4_to_u32(dst.format, p, src_tile);
                                    cnt += 1;
                                    col += 1;
                                }
                                for i in 0..cnt {
                                    tile_ptrs[i] = &resolved_tiles[i] as *const TileU32;
                                }
                                let run_x = st_x + (start as i32) * 8;
                                unsafe {
                                    flush_supertile_row_32(dst, run_x, ty, &tile_ptrs[..cnt]);
                                }
                            } else {
                                let sub = row * tps + col;
                                let p = packed_arr.map(|a| a[sub]).unwrap_or(0);
                                let src_tile =
                                    unsafe { &*(s.base_ptr.cast::<TileMsaa4>().add(sub)) };
                                unsafe {
                                    resolve_tile_msaa4_to_dst(dst, bounds, tx, ty, p, src_tile);
                                }
                                col += 1;
                            }
                        }
                    }
                }
                if !s.fc_mask_ptr.is_null() {
                    let rem = s.fc_pending & !flushed;
                    unsafe {
                        *s.fc_mask_ptr = rem;
                    }
                }
            } else if is_c0 && opts.discard_color0 {
                // STORE_OP_DONT_CARE without resolve: discard dirty cached color0 with zero DRAM writes!
            } else {
                let mut dirty = flushed;
                let att = s.att;
                let st_x = s.st_x;
                let st_y = s.st_y;
                let w = att.width;
                let h = att.height;
                let st_interior = is_tile_interior(st_x, st_y, w, h)
                    && (st_x + st_px) <= (w as i32)
                    && (st_y + st_px) <= (h as i32);
                if s.is_msaa {
                    let replicate = s.replicate_packed;
                    let pt = s.packed_table;
                    let packed_arr = self
                        .msaa_aux
                        .as_deref()
                        .map(|a| &a.color_packed[slot_idx]);
                    if s.tile_bpp == 1 {
                        while dirty != 0 {
                            let sub = dirty.trailing_zeros() as usize;
                            dirty &= dirty - 1;
                            let tx = st_x + ((sub & tmask) as i32) * 8;
                            let ty = st_y + ((sub >> tshift) as i32) * 8;
                            let interior = st_interior || is_tile_interior(tx, ty, w, h);
                            let p = packed_arr.map(|a| a[sub]).unwrap_or(0);
                            unsafe {
                                let tile = &*(s.base_ptr.cast::<TileMsaa4S8>().add(sub));
                                flush_tile_msaa4_u8(&att, tx, ty, interior, p, true, tile);
                            }
                        }
                    } else {
                        while dirty != 0 {
                            let sub = dirty.trailing_zeros() as usize;
                            dirty &= dirty - 1;
                            let tx = st_x + ((sub & tmask) as i32) * 8;
                            let ty = st_y + ((sub >> tshift) as i32) * 8;
                            let interior = st_interior || is_tile_interior(tx, ty, w, h);
                            let p = packed_arr.map(|a| a[sub]).unwrap_or(0);
                            unsafe {
                                let tile = &*(s.base_ptr.cast::<TileMsaa4>().add(sub));
                                flush_tile_msaa4(&att, tx, ty, interior, p, replicate, tile);
                                if !pt.is_null() && tx >= 0 && ty >= 0 {
                                    (*pt).set(morton_tile_idx((tx >> 3) as u32, (ty >> 3) as u32), p);
                                }
                            }
                        }
                    }
                } else {
                    let bpp = s.tile_bpp;
                    if (bpp == 4 || bpp == 8) && (st_interior || (st_x >= 0 && st_y >= 0)) {
                        // Coalesce contiguous horizontal dirty interior tile runs into single
                        // sequential scanline bursts (up to 256B/512B per scanline) for optimal
                        // write-combining throughput on uncached VM_IO/Normal-NC framebuffers.
                        for row in 0..tps {
                            let row_mask = ((dirty >> (row * tps)) as u8) & full_row;
                            if row_mask == 0 {
                                continue;
                            }
                            let ty = st_y + (row as i32) * 8;
                            let row_y_ok = ty >= 0 && (ty + 8) <= (h as i32);
                            let mut col = 0usize;
                            while col < tps {
                                if (row_mask & (1u8 << col)) == 0 {
                                    col += 1;
                                    continue;
                                }
                                let tx = st_x + (col as i32) * 8;
                                let col_interior = st_interior
                                    || (row_y_ok && tx >= 0 && (tx + 8) <= (w as i32));
                                if col_interior {
                                    let start = col;
                                    let mut tile_ptrs = [core::ptr::null::<u8>(); 8];
                                    let mut cnt = 0usize;
                                    while col < tps && (row_mask & (1u8 << col)) != 0 {
                                        let cx = st_x + (col as i32) * 8;
                                        if !(st_interior
                                            || (row_y_ok && cx >= 0 && (cx + 8) <= (w as i32)))
                                        {
                                            break;
                                        }
                                        tile_ptrs[cnt] =
                                            Self::slot_tile_ptr(&s, self.st_size, row * tps + col);
                                        cnt += 1;
                                        col += 1;
                                    }
                                    let run_x = st_x + (start as i32) * 8;
                                    unsafe {
                                        if bpp == 4 {
                                            let t32 = core::slice::from_raw_parts(
                                                tile_ptrs.as_ptr() as *const *const TileU32,
                                                cnt,
                                            );
                                            flush_supertile_row_32(&att, run_x, ty, t32);
                                        } else {
                                            flush_supertile_row_64(
                                                &att,
                                                run_x,
                                                ty,
                                                &tile_ptrs[..cnt],
                                            );
                                        }
                                    }
                                } else {
                                    let tile_ptr =
                                        Self::slot_tile_ptr(&s, self.st_size, row * tps + col);
                                    unsafe {
                                        flush_tile_1x(&att, tx, ty, false, tile_ptr, bpp);
                                    }
                                    col += 1;
                                }
                            }
                        }
                    } else {
                        while dirty != 0 {
                            let sub = dirty.trailing_zeros() as usize;
                            dirty &= dirty - 1;
                            let tx = st_x + ((sub & tmask) as i32) * 8;
                            let ty = st_y + ((sub >> tshift) as i32) * 8;
                            let interior = st_interior || is_tile_interior(tx, ty, w, h);
                            let tile_ptr = Self::slot_tile_ptr(&s, self.st_size, sub);
                            unsafe {
                                flush_tile_1x(&att, tx, ty, interior, tile_ptr, bpp);
                            }
                        }
                    }
                }
                if !s.fc_mask_ptr.is_null() {
                    let rem = s.fc_pending & !flushed;
                    unsafe {
                        *s.fc_mask_ptr = rem;
                    }
                }
            }
            self.color_slots[slot_idx].dirty = 0;
        }
        if s.shared_chunk_plus1 != 0 {
            SharedCachePool::global().free_rt_chunk(s.shared_chunk_plus1 - 1);
            self.color_slots[slot_idx].shared_chunk_plus1 = 0;
        }
        if s.screen_q_start_plus1 != 0 {
            if let CacheBacking::Screen(pool) = self.backing {
                unsafe {
                    (*pool).free(s.screen_q_start_plus1 - 1, s.screen_q_units);
                }
            }
            self.color_slots[slot_idx].screen_q_start_plus1 = 0;
        }
        self.color_slots[slot_idx].base_ptr = core::ptr::null_mut();
        self.color_slots[slot_idx].loaded = 0;
        self.color_slots[slot_idx].q_mask = 0;
        self.color_slots[slot_idx].fc_mask_ptr = core::ptr::null_mut();
        self.color_slots[slot_idx].fc_pending = 0;
        self.color_slots[slot_idx].packed_table = core::ptr::null();
    }

    #[inline]
    fn flush_depth(&mut self) {
        self.flush_depth_opts(ScreenCacheFlushOpts::default());
    }

    #[inline]
    fn flush_depth_opts(&mut self, opts: ScreenCacheFlushOpts) {
        let s = self.depth_slot;
        let flushed = s.dirty;
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as usize;
        let tshift = self.st_size.tiles_shift();
        let tmask = tps - 1;
        let discard = opts.discard_depth && !opts.depth_ptr.is_null() && s.att.ptr == opts.depth_ptr;
        if flushed != 0 && !s.base_ptr.is_null() && !discard {
            let mut dirty = flushed;
            let att = s.att;
            let st_x = s.st_x;
            let st_y = s.st_y;
            let w = att.width;
            let h = att.height;
            let st_interior = is_tile_interior(st_x, st_y, w, h)
                && (st_x + st_px) <= (w as i32)
                && (st_y + st_px) <= (h as i32);
            if s.is_msaa {
                let replicate = s.replicate_packed;
                let pt = s.packed_table;
                let is_d32s8 = att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
                let is_s8 = att.format == sys::VK_FORMAT_S8_UINT;
                let aux = self.msaa_aux.as_deref();
                while dirty != 0 {
                    let sub = dirty.trailing_zeros() as usize;
                    dirty &= dirty - 1;
                    let tx = st_x + ((sub & tmask) as i32) * 8;
                    let ty = st_y + ((sub >> tshift) as i32) * 8;
                    let interior = st_interior || is_tile_interior(tx, ty, w, h);
                    let p = aux.map(|a| a.depth_packed[sub]).unwrap_or(0);
                    unsafe {
                        if is_s8 {
                            let tile = &*(s.base_ptr.cast::<TileMsaa4S8>().add(sub));
                            flush_tile_msaa4_u8(&att, tx, ty, interior, p, replicate, tile);
                        } else {
                            let tile = &*(s.base_ptr.cast::<TileMsaa4>().add(sub));
                            if is_d32s8 {
                                if let Some(a) = aux {
                                    flush_tile_msaa4_d32s8(
                                        &att,
                                        tx,
                                        ty,
                                        interior,
                                        p,
                                        replicate,
                                        tile,
                                        &a.depth_s8[sub],
                                    );
                                }
                            } else {
                                flush_tile_msaa4(&att, tx, ty, interior, p, replicate, tile);
                            }
                        }
                        if !pt.is_null() && tx >= 0 && ty >= 0 {
                            (*pt).set(morton_tile_idx((tx >> 3) as u32, (ty >> 3) as u32), p);
                        }
                    }
                }
            } else {
                let q_units = s.q_units;
                let bpp = s.tile_bpp;
                while dirty != 0 {
                    let sub = dirty.trailing_zeros() as usize;
                    dirty &= dirty - 1;
                    let tx = st_x + ((sub & tmask) as i32) * 8;
                    let ty = st_y + ((sub >> tshift) as i32) * 8;
                    let interior = st_interior || is_tile_interior(tx, ty, w, h);
                    let tile_ptr = self.depth_tile_ptr(q_units, sub);
                    unsafe {
                        flush_tile_1x(&att, tx, ty, interior, tile_ptr, bpp);
                    }
                }
            }
            if !s.fc_mask_ptr.is_null() {
                let rem = s.fc_pending & !flushed;
                unsafe {
                    *s.fc_mask_ptr = rem;
                }
            }
            self.depth_slot.dirty = 0;
        } else if flushed != 0 {
            self.depth_slot.dirty = 0;
        }
        if s.screen_q_start_plus1 != 0 {
            if let CacheBacking::Screen(pool) = self.backing {
                unsafe {
                    (*pool).free(s.screen_q_start_plus1 - 1, s.screen_q_units);
                }
            }
            self.depth_slot.screen_q_start_plus1 = 0;
        }
        self.depth_slot.base_ptr = core::ptr::null_mut();
        self.depth_slot.loaded = 0;
        self.depth_slot.fc_mask_ptr = core::ptr::null_mut();
        self.depth_slot.fc_pending = 0;
        self.depth_slot.packed_table = core::ptr::null();
    }

    #[inline]
    fn flush_all(&mut self) {
        self.flush_all_opts(ScreenCacheFlushOpts::default());
    }

    #[inline]
    fn flush_all_opts(&mut self, opts: ScreenCacheFlushOpts) {
        for i in 0..MAX_CACHED_COLOR_SLOTS {
            let s = &self.color_slots[i];
            if !s.base_ptr.is_null()
                || s.loaded != 0
                || s.dirty != 0
                || s.shared_chunk_plus1 != 0
                || s.screen_q_start_plus1 != 0
            {
                self.flush_color_slot_opts(i, opts);
            }
        }
        if !self.depth_slot.base_ptr.is_null()
            || self.depth_slot.loaded != 0
            || self.depth_slot.dirty != 0
            || self.depth_slot.screen_q_start_plus1 != 0
        {
            self.flush_depth_opts(opts);
        }
    }
}

impl Drop for SuperTileCache {
    fn drop(&mut self) {
        // Never dereference raw attachment / fast-clear / packed-table pointers during `Drop`:
        // the CP always flushes explicitly before render-pass/subpass end, and on device teardown
        // or panic unwind the backing `VkDeviceMemory` may already have been unmapped.
        // Only release leased `SharedCachePool` chunks and `ScreenTileQuarterPool` quarters.
        for i in 0..MAX_CACHED_COLOR_SLOTS {
            let s = &mut self.color_slots[i];
            if s.shared_chunk_plus1 != 0 {
                SharedCachePool::global().free_rt_chunk(s.shared_chunk_plus1 - 1);
                s.shared_chunk_plus1 = 0;
            }
            if s.screen_q_start_plus1 != 0 {
                if let CacheBacking::Screen(pool) = self.backing {
                    unsafe {
                        (*pool).free(s.screen_q_start_plus1 - 1, s.screen_q_units);
                    }
                }
                s.screen_q_start_plus1 = 0;
            }
        }
        if self.depth_slot.screen_q_start_plus1 != 0 {
            if let CacheBacking::Screen(pool) = self.backing {
                unsafe {
                    (*pool).free(
                        self.depth_slot.screen_q_start_plus1 - 1,
                        self.depth_slot.screen_q_units,
                    );
                }
            }
            self.depth_slot.screen_q_start_plus1 = 0;
        }
    }
}

/// Persistent screen-space RT cache manager attached to `GraphicsArena`.
///
/// Keeps each 64×64 screen super-tile's active color/depth tile caches resident across worker
/// claims and draw calls until render-pass / subpass / barrier drain.
///
/// **CRITICAL DROP ORDER**: `slots` MUST be declared before `quarters` so every resident
/// `SuperTileCache` releases its leased quarters before `ScreenTileQuarterPool::drop` calls `munmap`.
pub struct ScreenTileCacheManager {
    slots: Box<[UnsafeCell<Option<Box<SuperTileCache>>>; MAX_SUPER_TILES]>,
    quarters: Box<ScreenTileQuarterPool>,
    dirty_words: Box<[CachePadded<AtomicU64>; MAX_SUPER_TILES / 64]>,
    dirty_summary: [CachePadded<AtomicU64>; ST_L1_WORDS],
    any_dirty: AtomicBool,
    overflow_flag: AtomicBool,
    /// `0` = disabled (`MB=0`), `1` = auto (direct-resolve MSAA & uncached external RTs),
    /// `2` = always enabled (`VROOOM_SCREEN_TILE_CACHE_MB=<N> > 0`).
    mode: u8,
    st_size: SuperTileSize,
    pass_active: AtomicBool,
}

unsafe impl Send for ScreenTileCacheManager {}
unsafe impl Sync for ScreenTileCacheManager {}

impl ScreenTileCacheManager {
    pub fn from_env_with_size(st_size: SuperTileSize) -> Self {
        match std::env::var("VROOOM_SCREEN_TILE_CACHE_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            Some(0) => Self::new_with_pool_mode(ScreenTileQuarterPool::new_mb(0), 0, st_size),
            Some(mb) => Self::new_with_pool_mode(ScreenTileQuarterPool::new_mb(mb), 2, st_size),
            None => Self::new_with_pool_mode(
                ScreenTileQuarterPool::new_mb(ScreenTileQuarterPool::DEFAULT_MB),
                1,
                st_size,
            ),
        }
    }

    #[cfg(test)]
    pub fn new_with_pool(pool: ScreenTileQuarterPool) -> Self {
        Self::new_with_pool_size(pool, SuperTileSize::S64)
    }

    #[cfg(test)]
    pub fn new_with_pool_size(pool: ScreenTileQuarterPool, st_size: SuperTileSize) -> Self {
        let mode = if pool.is_enabled() { 2 } else { 0 };
        Self::new_with_pool_mode(pool, mode, st_size)
    }

    fn new_with_pool_mode(pool: ScreenTileQuarterPool, mode: u8, st_size: SuperTileSize) -> Self {
        let mut slots_v: Vec<UnsafeCell<Option<Box<SuperTileCache>>>> =
            Vec::with_capacity(MAX_SUPER_TILES);
        for _ in 0..MAX_SUPER_TILES {
            slots_v.push(UnsafeCell::new(None));
        }
        let slots_raw = Box::into_raw(slots_v.into_boxed_slice())
            as *mut [UnsafeCell<Option<Box<SuperTileCache>>>; MAX_SUPER_TILES];
        let dirty_words =
            unsafe { box_zeroed_array::<CachePadded<AtomicU64>, { MAX_SUPER_TILES / 64 }>() };
        let initial_active = mode == 2 && pool.is_enabled();
        Self {
            slots: unsafe { Box::from_raw(slots_raw) },
            quarters: Box::new(pool),
            dirty_words,
            dirty_summary: core::array::from_fn(|_| CachePadded(AtomicU64::new(0))),
            any_dirty: AtomicBool::new(false),
            overflow_flag: AtomicBool::new(false),
            mode,
            st_size,
            pass_active: AtomicBool::new(initial_active),
        }
    }

    /// Configure whether the active render pass / subpass uses persistent screen-tile caches.
    /// In `Auto` mode, enables only for direct-resolve 4× MSAA passes and uncached external RTs
    /// (avoiding extra end-of-pass barrier & cross-CCD cache misses on cached-DRAM 1× passes).
    #[inline(always)]
    pub fn set_pass_active(&self, auto_want: bool) {
        let on = self.quarters.is_enabled()
            && match self.mode {
                0 => false,
                2 => true,
                _ => auto_want,
            };
        self.pass_active.store(on, Ordering::Release);
    }

    #[inline(always)]
    pub fn is_enabled(&self) -> bool {
        self.pass_active.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn has_dirty(&self) -> bool {
        self.any_dirty.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn had_overflow(&self) -> bool {
        self.overflow_flag.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub fn mark_overflow(&self) {
        self.overflow_flag.store(true, Ordering::Release);
    }

    #[inline(always)]
    pub fn clear_overflow(&self) {
        self.overflow_flag.store(false, Ordering::Relaxed);
    }

    #[inline(always)]
    fn new_cache(&self) -> Box<SuperTileCache> {
        SuperTileCache::new_screen_boxed(&*self.quarters as *const ScreenTileQuarterPool, self.st_size)
    }

    #[inline(always)]
    fn mark_resident(&self, st_idx: usize) {
        let wi = st_idx >> 6;
        let bit = st_idx & 63;
        self.dirty_words[wi]
            .0
            .fetch_or(1u64 << bit, Ordering::Release);
        self.dirty_summary[wi >> 6]
            .0
            .fetch_or(1u64 << (wi & 63), Ordering::Release);
        self.any_dirty.store(true, Ordering::Release);
    }

    /// Collect all resident `st_idx` entries into `out` and clear all dirty bitmaps.
    ///
    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    pub unsafe fn collect_dirty_supertiles(&self, out: *mut u16) -> usize {
        if !self.any_dirty.swap(false, Ordering::AcqRel) {
            return 0;
        }
        let mut count = 0usize;
        for si in 0..ST_L1_WORDS {
            let mut sm = self.dirty_summary[si].0.swap(0, Ordering::AcqRel);
            while sm != 0 {
                let sb = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let wi = si * 64 + sb;
                let mut wm = self.dirty_words[wi].0.swap(0, Ordering::AcqRel);
                let base_st = wi * 64;
                while wm != 0 {
                    let b = wm.trailing_zeros() as usize;
                    wm &= wm - 1;
                    *out.add(count) = (base_st + b) as u16;
                    count += 1;
                }
            }
        }
        count
    }

    /// Flush a single super-tile slot with `opts` and reset its `resident_marked` flag.
    ///
    /// # Safety
    /// Caller must have exclusive access to `slots[st_idx]` (e.g. during parallel end-of-pass flush
    /// where each `st_idx` appears at most once in the collected flush list and raster workers are idle).
    #[inline]
    pub unsafe fn flush_slot(&self, st_idx: usize, opts: ScreenCacheFlushOpts) {
        if let Some(cache) = (&mut *self.slots[st_idx].get()).as_mut() {
            cache.flush_all_opts(opts);
            cache.resident_marked = false;
        }
    }

    /// Flush all resident screen-tile caches inline on the CP thread (used for tiny passes or tests).
    ///
    /// # Safety
    /// Must only be called on the CP thread while all worker threads are idle.
    pub unsafe fn flush_all_inline(&self, opts: ScreenCacheFlushOpts) -> usize {
        if !self.any_dirty.swap(false, Ordering::AcqRel) {
            return 0;
        }
        let mut count = 0usize;
        for si in 0..ST_L1_WORDS {
            let mut sm = self.dirty_summary[si].0.swap(0, Ordering::AcqRel);
            while sm != 0 {
                let sb = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let wi = si * 64 + sb;
                let mut wm = self.dirty_words[wi].0.swap(0, Ordering::AcqRel);
                let base_st = wi * 64;
                while wm != 0 {
                    let b = wm.trailing_zeros() as usize;
                    wm &= wm - 1;
                    self.flush_slot(base_st + b, opts);
                    count += 1;
                }
            }
        }
        count
    }
}

struct WorkerWaveScratch {
    out_color: AlignedF32<{ (MAX_COLOR_ATTACHMENTS + 1) * 4 * 64 }>,
    out_depth: AlignedF32<64>,
}

thread_local! {
    static WORKER_SUPERTILE_CACHE: UnsafeCell<Option<Box<SuperTileCache>>> =
        const { UnsafeCell::new(None) };
    static WORKER_WAVE_SCRATCH: UnsafeCell<Option<Box<WorkerWaveScratch>>> =
        const { UnsafeCell::new(None) };
    static GEOM_CLIP_POLY: UnsafeCell<Option<Box<[ClipVertex; vrooom_rast::MAX_CLIP_POLY_VERTS]>>> =
        const { UnsafeCell::new(None) };
}

/// 64-byte aligned fixed-size float scratch array (zero heap alloc).
#[repr(C, align(64))]
pub struct AlignedF32<const N: usize>(pub [f32; N]);

/// 64-byte aligned fixed-size i32 scratch array (zero heap alloc).
#[repr(C, align(64))]
pub struct AlignedI32<const N: usize>(pub [i32; N]);

// ============================================================================
// Vulkan Graphics Object States
// ============================================================================

#[derive(Copy, Clone)]
pub struct ImageState {
    pub image_type: sys::VkImageType,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub sample_stride: u64,
    pub format: sys::VkFormat,
    pub bpp: u32,
    pub block_w: u8,
    pub block_h: u8,
    pub layout_kind: u8,
    pub plane_count: u8,
    pub chroma_div_x: u8,
    pub chroma_div_y: u8,
    pub is_disjoint: bool,
    pub layer_stride: u64,
    pub mip_offsets: [u64; MAX_MIP_LEVELS],
    pub mip_strides: [u32; MAX_MIP_LEVELS],
    pub alloc_size: u64,
    #[allow(dead_code)]
    pub usage: sys::VkImageUsageFlags,
    pub protected: bool,
    pub bound_ptr: *mut u8,
    pub bound_size: u64,
    pub plane_bpps: [u8; 3],
    pub plane_strides: [u32; 3],
    pub plane_pixel_strides: [u32; 3],
    pub plane_layer_strides: [u64; 3],
    pub plane_offsets: [u64; 3],
    pub plane_alloc_sizes: [u64; 3],
    pub plane_ptrs: [*mut u8; 3],
    pub plane_sizes: [u64; 3],
    /// Non-zero Android external format ID from `VkExternalFormatANDROID` (e.g. `Y8Cb8Cr8_420`).
    pub external_format: u64,
    /// Owned `DeviceMemoryState` slot for `VK_ANDROID_native_buffer` swapchain images, freed on `vkDestroyImage`.
    pub native_buffer_mem: Option<GenHandle>,
    /// Underlying `dma-buf` FD (borrowed from bound `DeviceMemoryState`) for non-coherent ARM64 cache sync.
    /// Backing `VkDeviceMemory` handle (generation-checked so dma-buf sync never touches a
    /// stale or recycled FD after `vkFreeMemory`).
    pub bound_mem: Option<GenHandle>,
    /// True when backed by an uncached external surface (`AHardwareBuffer`, `VK_ANDROID_native_buffer`,
    /// or imported `dma-buf`) whose mmap is `VM_IO` / `Normal-NC` and benefits from the 64 KiB RO texture cache.
    pub is_uncached_external: bool,
}

unsafe impl Send for ImageState {}
unsafe impl Sync for ImageState {}

impl ImageState {
    #[inline]
    pub fn mip_dim(base: u32, mip: u32) -> u32 {
        (base >> mip).max(1)
    }

    #[inline]
    pub fn plane_index_from_aspect(aspect_mask: u32) -> Option<usize> {
        if (aspect_mask & sys::VK_IMAGE_ASPECT_PLANE_0_BIT) != 0 {
            Some(0)
        } else if (aspect_mask & sys::VK_IMAGE_ASPECT_PLANE_1_BIT) != 0 {
            Some(1)
        } else if (aspect_mask & sys::VK_IMAGE_ASPECT_PLANE_2_BIT) != 0 {
            Some(2)
        } else {
            None
        }
    }

    #[inline]
    pub fn plane_dims(&self, plane: usize) -> (u32, u32) {
        if plane == 0 {
            (self.width, self.height)
        } else {
            (
                self.width.div_ceil(self.chroma_div_x.max(1) as u32),
                self.height.div_ceil(self.chroma_div_y.max(1) as u32),
            )
        }
    }

    pub fn new(info: &sys::VkImageCreateInfo) -> Self {
        let width = info.extent.width.max(1);
        let height = info.extent.height.max(1);
        let depth = info.extent.depth.max(1);
        let mip_levels = info.mipLevels.clamp(1, MAX_MIP_LEVELS as u32);
        let array_layers = info.arrayLayers.max(1);
        let samples = info.samples.max(1);
        let fmt_u32 = info.format as u32;
        let is_disjoint = (info.flags & sys::VK_IMAGE_CREATE_DISJOINT_BIT) != 0;

        let mut mip_offsets = [0u64; MAX_MIP_LEVELS];
        let mut mip_strides = [0u32; MAX_MIP_LEVELS];
        let mut plane_bpps = [0u8; 3];
        let mut plane_strides = [0u32; 3];
        let mut plane_pixel_strides = [0u32; 3];
        let mut plane_layer_strides = [0u64; 3];
        let mut plane_offsets = [0u64; 3];
        let mut plane_alloc_sizes = [0u64; 3];

        // Multi-plane YCbCr formats (2 or 3 planes, mipLevels == 1), including P010.
        let is_p010 = info.format == sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
        if is_p010
            || (ycbcr::is_supported_ycbcr_format(fmt_u32) && ycbcr::ycbcr_plane_count(fmt_u32) > 1)
        {
            let plane_count = if is_p010 {
                2
            } else {
                ycbcr::ycbcr_plane_count(fmt_u32)
            };
            let (div_x, div_y) = if is_p010 {
                (2u8, 2u8)
            } else {
                ycbcr::ycbcr_chroma_div(fmt_u32)
            };
            let mut cur_off = 0u64;
            for p in 0..plane_count as usize {
                let (pw, ph) = if p == 0 {
                    (width, height)
                } else {
                    (width.div_ceil(div_x as u32), height.div_ceil(div_y as u32))
                };
                let pbpp: u32 = if is_p010 {
                    if p == 0 { 2 } else { 4 }
                } else if p == 1 && plane_count == 2 {
                    2
                } else {
                    1
                };
                let pstride = ((pw.saturating_mul(pbpp).saturating_add(63)) & !63).max(64);
                let player_stride = ((pstride as u64).saturating_mul(ph as u64).saturating_add(63) & !63).max(64);
                let palloc = player_stride.saturating_mul(array_layers as u64);
                plane_bpps[p] = pbpp as u8;
                plane_strides[p] = pstride;
                plane_pixel_strides[p] = pbpp;
                plane_layer_strides[p] = player_stride;
                plane_offsets[p] = cur_off;
                plane_alloc_sizes[p] = palloc;
                cur_off = (cur_off.saturating_add(palloc).saturating_add(63)) & !63;
            }
            mip_strides[0] = plane_strides[0];
            return Self {
                image_type: info.imageType,
                width,
                height,
                depth,
                mip_levels: 1,
                array_layers,
                samples: 1,
                sample_stride: 0,
                format: info.format,
                bpp: if is_p010 { 2 } else { 1 },
                block_w: 1,
                block_h: 1,
                layout_kind: IMG_LAYOUT_YCBCR_MULTIPLANE,
                plane_count,
                chroma_div_x: div_x,
                chroma_div_y: div_y,
                is_disjoint,
                layer_stride: plane_layer_strides[0],
                mip_offsets,
                mip_strides,
                alloc_size: cur_off.max(64),
                usage: info.usage,
                protected: (info.flags & sys::VK_IMAGE_CREATE_PROTECTED_BIT) != 0,
                bound_ptr: core::ptr::null_mut(),
                bound_size: 0,
                plane_bpps,
                plane_strides,
                plane_pixel_strides,
                plane_layer_strides,
                plane_offsets,
                plane_alloc_sizes,
                plane_ptrs: [core::ptr::null_mut(); 3],
                plane_sizes: [0; 3],
                external_format: 0,
                native_buffer_mem: None,
                bound_mem: None,
                is_uncached_external: false,
            };
        }

        let (block_w, block_h, layout_kind, bpp, chroma_div_x, chroma_div_y) =
            if etc2::is_etc2_eac_format(fmt_u32) {
                (4u8, 4u8, IMG_LAYOUT_ETC2_EAC, etc2::etc2_eac_block_bytes(fmt_u32), 1u8, 1u8)
            } else if let Some((bw, bh, _)) = astc::astc_ldr_info(fmt_u32) {
                (bw as u8, bh as u8, IMG_LAYOUT_ASTC_LDR, 16u32, 1u8, 1u8)
            } else if ycbcr::is_supported_ycbcr_format(fmt_u32) {
                // Packed 422 (G8B8G8R8 / B8G8R8G8): 4 bytes per 2x1 texel block.
                (2u8, 1u8, IMG_LAYOUT_YCBCR_PACKED422, 4u32, 2u8, 1u8)
            } else {
                let bpp = depth_stencil_bpp(info.format)
                    .or_else(|| format_info(info.format).map(|f| f.block_size.max(1) as u32))
                    .unwrap_or(4);
                (1u8, 1u8, IMG_LAYOUT_LINEAR, bpp, 1u8, 1u8)
            };

        let bw = block_w as u32;
        let bh = block_h as u32;
        let mut cur_off = 0u64;
        for m in 0..mip_levels as usize {
            let mw = Self::mip_dim(width, m as u32);
            let mh = Self::mip_dim(height, m as u32);
            let md = Self::mip_dim(depth, m as u32);
            let bx = mw.div_ceil(bw);
            let by = mh.div_ceil(bh);
            let stride = ((bx.saturating_mul(bpp).saturating_add(63)) & !63).max(64);
            mip_offsets[m] = cur_off;
            mip_strides[m] = stride;
            let level_bytes = (stride as u64)
                .saturating_mul(by as u64)
                .saturating_mul(md as u64);
            cur_off = (cur_off.saturating_add(level_bytes).saturating_add(63)) & !63;
        }
        let plane_bytes = cur_off.max(64);
        let (sample_stride, layer_stride) = if samples > 1 {
            (plane_bytes, plane_bytes.saturating_mul(samples as u64))
        } else {
            (0, plane_bytes)
        };
        let alloc_size = layer_stride.saturating_mul(array_layers as u64);
        Self {
            image_type: info.imageType,
            width,
            height,
            depth,
            mip_levels,
            array_layers,
            samples,
            sample_stride,
            format: info.format,
            bpp,
            block_w,
            block_h,
            layout_kind,
            plane_count: 1,
            chroma_div_x,
            chroma_div_y,
            is_disjoint: false,
            layer_stride,
            mip_offsets,
            mip_strides,
            alloc_size,
            usage: info.usage,
            protected: (info.flags & sys::VK_IMAGE_CREATE_PROTECTED_BIT) != 0,
            bound_ptr: core::ptr::null_mut(),
            bound_size: 0,
            plane_bpps,
            plane_strides,
            plane_pixel_strides,
            plane_layer_strides,
            plane_offsets,
            plane_alloc_sizes,
            plane_ptrs: [core::ptr::null_mut(); 3],
            plane_sizes: [0; 3],
            external_format: 0,
            native_buffer_mem: None,
            bound_mem: None,
            is_uncached_external: false,
        }
    }

    pub fn new_swapchain(
        width: u32,
        height: u32,
        format: sys::VkFormat,
        stride: u32,
        ptr: *mut u8,
        size: u64,
        usage: sys::VkImageUsageFlags,
    ) -> Self {
        let mut mip_offsets = [0u64; MAX_MIP_LEVELS];
        let bpp = format_info(format)
            .map(|f| f.block_size.max(1) as u32)
            .unwrap_or(4);
        let mut mip_strides = [0u32; MAX_MIP_LEVELS];
        mip_offsets[0] = 0;
        mip_strides[0] = stride;
        Self {
            image_type: sys::VK_IMAGE_TYPE_2D,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            samples: 1,
            sample_stride: 0,
            format,
            bpp,
            block_w: 1,
            block_h: 1,
            layout_kind: IMG_LAYOUT_LINEAR,
            plane_count: 1,
            chroma_div_x: 1,
            chroma_div_y: 1,
            is_disjoint: false,
            layer_stride: size,
            mip_offsets,
            mip_strides,
            alloc_size: size,
            usage,
            protected: false,
            bound_ptr: ptr,
            bound_size: size,
            plane_bpps: [0; 3],
            plane_strides: [0; 3],
            plane_pixel_strides: [0; 3],
            plane_layer_strides: [0; 3],
            plane_offsets: [0; 3],
            plane_alloc_sizes: [0; 3],
            plane_ptrs: [core::ptr::null_mut(); 3],
            plane_sizes: [0; 3],
            external_format: 0,
            native_buffer_mem: None,
            bound_mem: None,
            is_uncached_external: false,
        }
    }

    pub fn subresource_layout_for(
        &self,
        mip: u32,
        layer: u32,
        aspect_mask: u32,
    ) -> sys::VkSubresourceLayout {
        let m = mip.min(self.mip_levels.saturating_sub(1));
        let l = layer.min(self.array_layers.saturating_sub(1));
        if self.plane_count > 1 {
            let p = Self::plane_index_from_aspect(aspect_mask)
                .unwrap_or(0)
                .min((self.plane_count - 1) as usize);
            let (_, ph) = self.plane_dims(p);
            let stride = self.plane_strides[p] as u64;
            let base = if self.is_disjoint { 0 } else { self.plane_offsets[p] };
            let off = base.saturating_add((l as u64).saturating_mul(self.plane_layer_strides[p]));
            let sz = stride.saturating_mul(ph as u64);
            return sys::VkSubresourceLayout {
                offset: off,
                size: sz,
                rowPitch: stride,
                arrayPitch: self.plane_layer_strides[p],
                depthPitch: sz,
            };
        }
        let stride = self.mip_stride(m) as u64;
        let mh = Self::mip_dim(self.height, m);
        let by = mh.div_ceil(self.block_h.max(1) as u32) as u64;
        let md = Self::mip_dim(self.depth, m) as u64;
        let depth_pitch = stride.saturating_mul(by);
        sys::VkSubresourceLayout {
            offset: self.subresource_offset(m, l),
            size: depth_pitch.saturating_mul(md),
            rowPitch: stride,
            arrayPitch: self.layer_stride,
            depthPitch: depth_pitch,
        }
    }

    #[inline]
    pub fn subresource_offset(&self, mip: u32, layer: u32) -> u64 {
        let m = (mip as usize).min(MAX_MIP_LEVELS - 1);
        (layer as u64)
            .saturating_mul(self.layer_stride)
            .saturating_add(self.mip_offsets[m])
    }

    #[inline]
    pub fn mip_stride(&self, mip: u32) -> u32 {
        self.mip_strides[(mip as usize).min(MAX_MIP_LEVELS - 1)]
    }

    /// True when viewing a block-compressed image (ASTC/ETC2/EAC) through an uncompressed
    /// texel-compatible format (`VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT`), where
    /// each texel of the view maps 1:1 to a compressed block in memory.
    #[inline]
    pub fn is_block_texel_view(&self, view_format: sys::VkFormat) -> bool {
        let fmt = if view_format != sys::VK_FORMAT_UNDEFINED {
            view_format
        } else {
            self.format
        } as u32;
        (self.layout_kind == IMG_LAYOUT_ASTC_LDR || self.layout_kind == IMG_LAYOUT_ETC2_EAC)
            && !etc2::is_etc2_eac_format(fmt)
            && !astc::is_astc_ldr_format(fmt)
    }

    pub fn to_descriptor_binding(&self, view: &ImageViewState) -> DescriptorImageBinding {
        let fmt = if view.format != sys::VK_FORMAT_UNDEFINED {
            view.format
        } else {
            self.format
        };
        let fmt_u32 = fmt as u32;

        // Single-plane view of a multi-plane YCbCr image (e.g. R8/R8G8 storage or sampled view).
        if self.plane_count > 1 {
            if let Some(p) = Self::plane_index_from_aspect(view.aspect_mask) {
                let p = p.min((self.plane_count - 1) as usize);
                let (pw, ph) = self.plane_dims(p);
                let base_layer = view.base_layer.min(self.array_layers.saturating_sub(1));
                let rem_layers = self.array_layers.saturating_sub(base_layer).max(1);
                let layer_count = if view.layer_count == u32::MAX || view.layer_count == 0 {
                    rem_layers
                } else {
                    view.layer_count.min(rem_layers)
                };
                let mut mip_strides = [0u32; MAX_MIP_LEVELS];
                mip_strides[0] = self.plane_strides[p];
                return DescriptorImageBinding {
                    ptr: self.plane_ptrs[p],
                    size: self.plane_sizes[p],
                    width: pw,
                    height: ph,
                    depth: 1,
                    format: fmt_u32,
                    bpp: self.plane_bpps[p].max(1) as u32,
                    base_mip: 0,
                    mip_count: 1,
                    base_layer,
                    layer_count,
                    view_type: view.view_type as u32,
                    swizzle: view.swizzle,
                    aspect_mask: view.aspect_mask,
                    layer_stride: self.plane_layer_strides[p],
                    mip_offsets: [0u64; MAX_MIP_LEVELS],
                    mip_strides,
                    read_texel_fn: Some(resolve_texel_read_fn_with_aspect(fmt_u32, view.aspect_mask)),
                    write_texel_fn: Some(resolve_texel_write_fn(fmt_u32)),
                    samples: 1,
                    block_w: 1,
                    block_h: 1,
                    layout_kind: IMG_LAYOUT_LINEAR,
                    chroma_flags: 0,
                    sample_stride: 0,
                    plane_ptrs: [core::ptr::null_mut(); 2],
                    plane_sizes: [0; 2],
                    plane_layer_strides: [0; 2],
                    plane_strides: [0; 2],
                };
            }
        }

        let base_mip = view.base_mip.min(self.mip_levels.saturating_sub(1));
        let is_2d_view_of_3d = self.depth > 1 && view.view_type != sys::VK_IMAGE_VIEW_TYPE_3D;
        let rem_mips = self.mip_levels.saturating_sub(base_mip).max(1);
        let mip_count = if is_2d_view_of_3d {
            1
        } else if view.mip_count == u32::MAX || view.mip_count == 0 {
            rem_mips
        } else {
            view.mip_count.min(rem_mips)
        };
        let (base_layer, layer_count, layer_stride, depth) = if is_2d_view_of_3d {
            let mh = Self::mip_dim(self.height, base_mip);
            let by = mh.div_ceil(self.block_h.max(1) as u32);
            let md = Self::mip_dim(self.depth, base_mip);
            let base_z = view.base_layer.min(md.saturating_sub(1));
            let rem_z = md.saturating_sub(base_z).max(1);
            let cnt = if view.view_type == sys::VK_IMAGE_VIEW_TYPE_2D {
                1
            } else if view.layer_count == u32::MAX || view.layer_count == 0 {
                rem_z
            } else {
                view.layer_count.min(rem_z)
            };
            let slice_stride = (self.mip_strides[base_mip as usize] as u64).saturating_mul(by as u64);
            (base_z, cnt, slice_stride, 1)
        } else {
            let base_layer = view.base_layer.min(self.array_layers.saturating_sub(1));
            let rem_layers = self.array_layers.saturating_sub(base_layer).max(1);
            let layer_count = if view.layer_count == u32::MAX || view.layer_count == 0 {
                rem_layers
            } else {
                view.layer_count.min(rem_layers)
            };
            (base_layer, layer_count, self.layer_stride, self.depth)
        };
        let (ptr, size) = if self.plane_count > 1 {
            (self.plane_ptrs[0], self.plane_sizes[0])
        } else {
            (self.bound_ptr, self.bound_size)
        };
        let is_block_texel = self.is_block_texel_view(fmt);
        let (
            bind_width,
            bind_height,
            bind_depth,
            bind_base_mip,
            bind_mip_count,
            bind_mip_offsets,
            bind_mip_strides,
            bind_block_w,
            bind_block_h,
            bind_layout_kind,
        ) = if is_block_texel {
            let mw = Self::mip_dim(self.width, base_mip);
            let mh = Self::mip_dim(self.height, base_mip);
            let md = Self::mip_dim(self.depth, base_mip);
            let bx = mw.div_ceil(self.block_w.max(1) as u32);
            let by = mh.div_ceil(self.block_h.max(1) as u32);
            let mut m_off = [0u64; MAX_MIP_LEVELS];
            let mut m_str = [0u32; MAX_MIP_LEVELS];
            m_off[0] = self.mip_offsets[base_mip as usize];
            m_str[0] = self.mip_strides[base_mip as usize];
            (
                bx,
                by,
                if is_2d_view_of_3d { 1 } else { md },
                0u32,
                1u32,
                m_off,
                m_str,
                1u8,
                1u8,
                IMG_LAYOUT_LINEAR,
            )
        } else {
            (
                self.width,
                self.height,
                depth,
                base_mip,
                mip_count,
                self.mip_offsets,
                self.mip_strides,
                self.block_w,
                self.block_h,
                self.layout_kind,
            )
        };
        let uncached_ro = self.is_uncached_external
            && bind_layout_kind == IMG_LAYOUT_LINEAR
            && self.plane_count <= 1
            && self.samples <= 1
            && SharedCachePool::is_tex_cache_enabled();
        let chroma_flags = u8::from(self.chroma_div_x > 1)
            | (u8::from(self.chroma_div_y > 1) << 1)
            | ((self.plane_count & 3) << 2)
            | if uncached_ro { IMG_CHROMA_UNCACHED_RO } else { 0 };
        DescriptorImageBinding {
            ptr,
            size,
            width: bind_width,
            height: bind_height,
            depth: bind_depth,
            format: fmt_u32,
            bpp: self.bpp,
            base_mip: bind_base_mip,
            mip_count: bind_mip_count,
            base_layer,
            layer_count,
            view_type: view.view_type as u32,
            swizzle: view.swizzle,
            aspect_mask: view.aspect_mask,
            layer_stride,
            mip_offsets: bind_mip_offsets,
            mip_strides: bind_mip_strides,
            read_texel_fn: Some(resolve_texel_read_fn_with_aspect(fmt_u32, view.aspect_mask)),
            write_texel_fn: Some(resolve_texel_write_fn(fmt_u32)),
            samples: self.samples,
            block_w: bind_block_w,
            block_h: bind_block_h,
            layout_kind: bind_layout_kind,
            chroma_flags,
            sample_stride: self.sample_stride,
            plane_ptrs: [self.plane_ptrs[1], self.plane_ptrs[2]],
            plane_sizes: [self.plane_sizes[1], self.plane_sizes[2]],
            plane_layer_strides: [self.plane_layer_strides[1], self.plane_layer_strides[2]],
            plane_strides: [self.plane_strides[1], self.plane_strides[2]],
        }
    }
}

#[derive(Copy, Clone)]
pub struct ImageViewState {
    pub image: GenHandle,
    pub format: sys::VkFormat,
    pub view_type: sys::VkImageViewType,
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub aspect_mask: u32,
    pub swizzle: [u8; 4],
    /// Precomputed descriptor payload populated at `vkCreateImageView` time (when the underlying
    /// image is already memory-bound per Vulkan spec), avoiding `images` lock and ~400-insn
    /// `ImageState::to_descriptor_binding` recomputation on every `vkUpdateDescriptorSets`.
    pub cached_desc_binding: Option<DescriptorImageBinding>,
}

#[derive(Copy, Clone)]
pub struct BufferViewState {
    pub buffer: GenHandle,
    pub format: sys::VkFormat,
    pub offset: u64,
    pub range: u64,
    pub bpp: u32,
    /// Precomputed descriptor payload populated at `vkCreateBufferView` time.
    pub cached_desc_binding: Option<DescriptorImageBinding>,
}

impl BufferViewState {
    pub fn to_descriptor_binding(&self, buf: &BufferState) -> DescriptorImageBinding {
        if buf.bound_ptr.is_null() || self.offset > buf.bound_size {
            return DescriptorImageBinding::default();
        }
        let avail = buf.bound_size - self.offset;
        let bytes = if self.range == u64::MAX {
            avail
        } else {
            self.range.min(avail)
        };
        let bpp = self.bpp.max(1);
        let elem_count = (bytes / (bpp as u64)).min(u32::MAX as u64) as u32;
        let fmt_u32 = self.format as u32;
        DescriptorImageBinding {
            ptr: unsafe { buf.bound_ptr.add(self.offset as usize) },
            size: bytes,
            width: elem_count,
            height: 1,
            depth: 1,
            format: fmt_u32,
            bpp,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            view_type: VIEW_TYPE_BUFFER,
            swizzle: [0; 4],
            aspect_mask: 0,
            layer_stride: bytes,
            mip_offsets: [0; MAX_MIP_LEVELS],
            mip_strides: [bytes.min(u32::MAX as u64) as u32; MAX_MIP_LEVELS],
            read_texel_fn: Some(resolve_texel_read_fn(fmt_u32)),
            write_texel_fn: Some(resolve_texel_write_fn(fmt_u32)),
            samples: 1,
            block_w: 1,
            block_h: 1,
            layout_kind: IMG_LAYOUT_LINEAR,
            chroma_flags: 0,
            sample_stride: 0,
            plane_ptrs: [core::ptr::null_mut(); 2],
            plane_sizes: [0; 2],
            plane_layer_strides: [0; 2],
            plane_strides: [0; 2],
        }
    }
}

pub const MAX_COLOR_ATTACHMENTS: usize = 8;
pub const MAX_SUBPASSES: usize = 32;

#[derive(Copy, Clone)]
pub struct SubpassState {
    pub color_count: usize,
    pub color_attachment_indices: [u32; MAX_COLOR_ATTACHMENTS],
    pub resolve_attachment_indices: [u32; MAX_COLOR_ATTACHMENTS],
    pub input_count: usize,
    pub input_attachment_indices: [u32; MAX_COLOR_ATTACHMENTS],
    pub depth_attachment_index: Option<u32>,
    pub depth_resolve_attachment_index: Option<u32>,
    pub depth_resolve_mode: sys::VkResolveModeFlagBits,
    pub stencil_resolve_mode: sys::VkResolveModeFlagBits,
    pub view_mask: u32,
}

impl Default for SubpassState {
    fn default() -> Self {
        Self {
            color_count: 0,
            color_attachment_indices: [sys::VK_ATTACHMENT_UNUSED as u32; MAX_COLOR_ATTACHMENTS],
            resolve_attachment_indices: [sys::VK_ATTACHMENT_UNUSED as u32; MAX_COLOR_ATTACHMENTS],
            input_count: 0,
            input_attachment_indices: [sys::VK_ATTACHMENT_UNUSED as u32; MAX_COLOR_ATTACHMENTS],
            depth_attachment_index: None,
            depth_resolve_attachment_index: None,
            depth_resolve_mode: sys::VK_RESOLVE_MODE_NONE,
            stencil_resolve_mode: sys::VK_RESOLVE_MODE_NONE,
            view_mask: 0,
        }
    }
}

#[derive(Clone, Default)]
pub struct RenderPassState {
    pub attachment_count: usize,
    pub attachment_load_ops: Vec<sys::VkAttachmentLoadOp>,
    pub attachment_store_ops: Vec<sys::VkAttachmentStoreOp>,
    pub attachment_stencil_load_ops: Vec<sys::VkAttachmentLoadOp>,
    pub attachment_stencil_store_ops: Vec<sys::VkAttachmentStoreOp>,
    pub attachment_is_depth_stencil: Vec<bool>,
    pub attachment_used: Vec<bool>,
    pub subpass_count: usize,
    pub subpasses: Vec<SubpassState>,
}

impl RenderPassState {
    pub fn recompute_used_attachments(&mut self) {
        self.attachment_used.clear();
        self.attachment_used.resize(self.attachment_count, false);
        let mark = |used: &mut [bool], idx: u32| {
            if idx != sys::VK_ATTACHMENT_UNUSED as u32 && (idx as usize) < used.len() {
                used[idx as usize] = true;
            }
        };
        for sp in &self.subpasses[..self.subpass_count.min(self.subpasses.len())] {
            for loc in 0..sp.color_count.min(MAX_COLOR_ATTACHMENTS) {
                mark(&mut self.attachment_used, sp.color_attachment_indices[loc]);
                mark(&mut self.attachment_used, sp.resolve_attachment_indices[loc]);
            }
            for loc in 0..sp.input_count.min(MAX_COLOR_ATTACHMENTS) {
                mark(&mut self.attachment_used, sp.input_attachment_indices[loc]);
            }
            if let Some(d) = sp.depth_attachment_index {
                mark(&mut self.attachment_used, d);
            }
            if let Some(dr) = sp.depth_resolve_attachment_index {
                mark(&mut self.attachment_used, dr);
            }
        }
    }
}

#[derive(Clone, Default)]
pub struct FramebufferState {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub attachment_count: usize,
    pub attachments: Vec<GenHandle>,
}

#[derive(Copy, Clone, Debug)]
pub struct VertexBindingDesc {
    #[allow(dead_code)]
    pub binding: u32,
    pub stride: u32,
    pub input_rate: sys::VkVertexInputRate,
    pub divisor: u32,
}

#[derive(Copy, Clone, Debug)]
pub struct VertexAttrDesc {
    pub location: u32,
    pub binding: u32,
    pub format: sys::VkFormat,
    pub offset: u32,
}

#[derive(Copy, Clone, Debug)]
pub struct ColorBlendState {
    pub enable: bool,
    pub src_color: sys::VkBlendFactor,
    pub dst_color: sys::VkBlendFactor,
    pub color_op: sys::VkBlendOp,
    pub src_alpha: sys::VkBlendFactor,
    pub dst_alpha: sys::VkBlendFactor,
    pub alpha_op: sys::VkBlendOp,
    pub write_mask: u32,
}

impl Default for ColorBlendState {
    fn default() -> Self {
        Self {
            enable: false,
            src_color: sys::VK_BLEND_FACTOR_ONE,
            dst_color: sys::VK_BLEND_FACTOR_ZERO,
            color_op: sys::VK_BLEND_OP_ADD,
            src_alpha: sys::VK_BLEND_FACTOR_ONE,
            dst_alpha: sys::VK_BLEND_FACTOR_ZERO,
            alpha_op: sys::VK_BLEND_OP_ADD,
            write_mask: 0xF,
        }
    }
}

pub const DYN_VIEWPORT: u32 = 1 << 0;
pub const DYN_SCISSOR: u32 = 1 << 1;
pub const DYN_LINE_WIDTH: u32 = 1 << 2;
pub const DYN_DEPTH_BIAS: u32 = 1 << 3;
pub const DYN_BLEND_CONSTANTS: u32 = 1 << 4;
pub const DYN_STENCIL_COMPARE_MASK: u32 = 1 << 5;
pub const DYN_STENCIL_WRITE_MASK: u32 = 1 << 6;
pub const DYN_STENCIL_REFERENCE: u32 = 1 << 7;
pub const DYN_CULL_MODE: u32 = 1 << 8;
pub const DYN_FRONT_FACE: u32 = 1 << 9;
pub const DYN_PRIMITIVE_TOPOLOGY: u32 = 1 << 10;
pub const DYN_DEPTH_TEST_ENABLE: u32 = 1 << 11;
pub const DYN_DEPTH_WRITE_ENABLE: u32 = 1 << 12;
pub const DYN_DEPTH_COMPARE_OP: u32 = 1 << 13;
pub const DYN_STENCIL_TEST_ENABLE: u32 = 1 << 14;
pub const DYN_STENCIL_OP: u32 = 1 << 15;
pub const DYN_RASTERIZER_DISCARD_ENABLE: u32 = 1 << 16;
pub const DYN_DEPTH_BIAS_ENABLE: u32 = 1 << 17;
pub const DYN_PRIMITIVE_RESTART_ENABLE: u32 = 1 << 18;
pub const DYN_SAMPLE_LOCATIONS_EXT: u32 = 1 << 19;
pub const DYN_VERTEX_INPUT_BINDING_STRIDE: u32 = 1 << 20;
pub const DYN_DEPTH_BOUNDS_TEST_ENABLE: u32 = 1 << 21;
pub const DYN_DEPTH_BOUNDS: u32 = 1 << 22;
pub const DYN_LOGIC_OP_EXT: u32 = 1 << 23;
pub const DYN_PATCH_CONTROL_POINTS_EXT: u32 = 1 << 24;
pub const DYN_VERTEX_INPUT_EXT: u32 = 1 << 25;
pub const DYN_LINE_STIPPLE: u32 = 1 << 26;
pub const DYN_LINE_STIPPLE_ENABLE_EXT: u32 = 1 << 27;

#[derive(Clone)]
pub struct RawStageDesc {
    pub words: Vec<u32>,
    pub entry_name: String,
    pub spec_overrides: Vec<(u32, u64)>,
}

/// Linkable partial graphics pipeline state for `VK_KHR_pipeline_library` /
/// `VK_EXT_graphics_pipeline_library`. Stores any combination of the 4 orthogonal
/// GPL subsets so final linking is an O(1) struct merge (true fast linking).
#[derive(Clone)]
pub struct GraphicsPipelineLibraryPart {
    pub flags: sys::VkGraphicsPipelineLibraryFlagsEXT,
    pub binding_remap: Vec<(u32, u32, u32)>,
    // Pre-rasterization shaders subset
    pub vs: Option<Arc<CompiledVertexShader>>,
    pub vs_raw: Option<RawStageDesc>,
    pub gs: Option<Arc<CompiledGeometryShader>>,
    pub gs_raw: Option<RawStageDesc>,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub polygon_mode: sys::VkPolygonMode,
    pub rasterizer_discard_enable: bool,
    pub depth_clamp_enable: bool,
    pub negative_one_to_one: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope: f32,
    pub line_width: f32,
    pub line_rasterization_mode: u32,
    pub stippled_line_enable: bool,
    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u16,
    pub provoking_vertex_last: bool,
    pub rasterization_stream: u32,
    pub static_viewport: Option<Viewport>,
    pub static_scissor: Option<PixelRect>,
    // Vertex input interface subset
    pub vertex_bindings: [Option<VertexBindingDesc>; 16],
    pub vertex_attrs: [Option<VertexAttrDesc>; 16],
    pub vertex_attr_count: usize,
    pub topology: sys::VkPrimitiveTopology,
    pub primitive_restart_enable: bool,
    // Fragment shader subset
    pub fs: Option<Arc<CompiledFragmentShader>>,
    pub fs_raw: Option<RawStageDesc>,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: sys::VkCompareOp,
    pub stencil_test_enable: bool,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
    pub has_fs_multisample: bool,
    pub fs_rasterization_samples: u32,
    pub fs_sample_shading_enable: bool,
    pub fs_min_sample_shading: f32,
    pub fs_sample_mask: u32,
    pub fs_sample_locations_enable: bool,
    pub fs_static_sample_locations: Option<SampleLocations>,
    // Fragment output interface subset
    pub color_blend_count: usize,
    pub blends: [ColorBlendState; MAX_COLOR_ATTACHMENTS],
    pub color_attachment_locations: Option<[u32; MAX_COLOR_ATTACHMENTS]>,
    pub logic_op_enable: bool,
    pub logic_op: sys::VkLogicOp,
    pub static_blend_constants: Option<[f32; 4]>,
    pub rasterization_samples: u32,
    pub sample_shading_enable: bool,
    pub min_sample_shading: f32,
    pub sample_mask: u32,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
    pub sample_locations_enable: bool,
    pub static_sample_locations: Option<SampleLocations>,
    // Accumulated dynamic state mask across included subsets
    pub dynamic_state_mask: u32,
}

impl Default for GraphicsPipelineLibraryPart {
    fn default() -> Self {
        Self {
            flags: 0,
            binding_remap: Vec::new(),
            vs: None,
            vs_raw: None,
            gs: None,
            gs_raw: None,
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            polygon_mode: sys::VK_POLYGON_MODE_FILL,
            rasterizer_discard_enable: false,
            depth_clamp_enable: false,
            negative_one_to_one: false,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope: 0.0,
            line_width: 1.0,
            line_rasterization_mode: sys::VK_LINE_RASTERIZATION_MODE_DEFAULT as u32,
            stippled_line_enable: false,
            line_stipple_factor: 1,
            line_stipple_pattern: 0xFFFF,
            provoking_vertex_last: false,
            rasterization_stream: 0,
            static_viewport: None,
            static_scissor: None,
            vertex_bindings: [None; 16],
            vertex_attrs: [None; 16],
            vertex_attr_count: 0,
            topology: sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: false,
            fs: None,
            fs_raw: None,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: sys::VK_COMPARE_OP_ALWAYS,
            stencil_test_enable: false,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            has_fs_multisample: false,
            fs_rasterization_samples: 1,
            fs_sample_shading_enable: false,
            fs_min_sample_shading: 1.0,
            fs_sample_mask: u32::MAX,
            fs_sample_locations_enable: false,
            fs_static_sample_locations: None,
            color_blend_count: 0,
            blends: [ColorBlendState::default(); MAX_COLOR_ATTACHMENTS],
            color_attachment_locations: None,
            logic_op_enable: false,
            logic_op: sys::VK_LOGIC_OP_COPY,
            static_blend_constants: None,
            rasterization_samples: 1,
            sample_shading_enable: false,
            min_sample_shading: 1.0,
            sample_mask: u32::MAX,
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
            sample_locations_enable: false,
            static_sample_locations: None,
            dynamic_state_mask: 0,
        }
    }
}

impl GraphicsPipelineLibraryPart {
    pub fn merge_from(&mut self, other: &Self) {
        self.flags |= other.flags;
        self.dynamic_state_mask |= other.dynamic_state_mask;
        for &entry in &other.binding_remap {
            if !self.binding_remap.contains(&entry) {
                self.binding_remap.push(entry);
            }
        }
        if (other.flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT) != 0 {
            self.vertex_bindings = other.vertex_bindings;
            self.vertex_attrs = other.vertex_attrs;
            self.vertex_attr_count = other.vertex_attr_count;
            self.topology = other.topology;
            self.primitive_restart_enable = other.primitive_restart_enable;
        }
        if (other.flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT) != 0
        {
            if other.vs.is_some() {
                self.vs = other.vs.clone();
            }
            if other.vs_raw.is_some() {
                self.vs_raw = other.vs_raw.clone();
            }
            if other.gs.is_some() {
                self.gs = other.gs.clone();
            }
            if other.gs_raw.is_some() {
                self.gs_raw = other.gs_raw.clone();
            }
            self.cull_mode = other.cull_mode;
            self.front_face = other.front_face;
            self.polygon_mode = other.polygon_mode;
            self.rasterizer_discard_enable = other.rasterizer_discard_enable;
            self.depth_clamp_enable = other.depth_clamp_enable;
            self.negative_one_to_one = other.negative_one_to_one;
            self.depth_bias_enable = other.depth_bias_enable;
            self.depth_bias_constant = other.depth_bias_constant;
            self.depth_bias_clamp = other.depth_bias_clamp;
            self.depth_bias_slope = other.depth_bias_slope;
            self.line_width = other.line_width;
            self.line_rasterization_mode = other.line_rasterization_mode;
            self.stippled_line_enable = other.stippled_line_enable;
            self.line_stipple_factor = other.line_stipple_factor;
            self.line_stipple_pattern = other.line_stipple_pattern;
            self.provoking_vertex_last = other.provoking_vertex_last;
            self.rasterization_stream = other.rasterization_stream;
            self.static_viewport = other.static_viewport;
            self.static_scissor = other.static_scissor;
        }
        if (other.flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) != 0 {
            if other.fs.is_some() {
                self.fs = other.fs.clone();
            }
            if other.fs_raw.is_some() {
                self.fs_raw = other.fs_raw.clone();
            }
            self.depth_test_enable = other.depth_test_enable;
            self.depth_write_enable = other.depth_write_enable;
            self.depth_compare_op = other.depth_compare_op;
            self.stencil_test_enable = other.stencil_test_enable;
            self.stencil_front = other.stencil_front;
            self.stencil_back = other.stencil_back;
            if other.has_fs_multisample {
                self.has_fs_multisample = true;
                self.fs_rasterization_samples = other.fs_rasterization_samples;
                self.fs_sample_shading_enable = other.fs_sample_shading_enable;
                self.fs_min_sample_shading = other.fs_min_sample_shading;
                self.fs_sample_mask = other.fs_sample_mask;
                self.fs_sample_locations_enable = other.fs_sample_locations_enable;
                self.fs_static_sample_locations = other.fs_static_sample_locations;
            }
        }
        if (other.flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) != 0
        {
            self.color_blend_count = other.color_blend_count;
            self.blends = other.blends;
            self.color_attachment_locations = other.color_attachment_locations;
            self.logic_op_enable = other.logic_op_enable;
            self.logic_op = other.logic_op;
            self.static_blend_constants = other.static_blend_constants;
            self.rasterization_samples = other.rasterization_samples;
            self.sample_shading_enable = other.sample_shading_enable;
            self.min_sample_shading = other.min_sample_shading;
            self.sample_mask = other.sample_mask;
            self.alpha_to_coverage_enable = other.alpha_to_coverage_enable;
            self.alpha_to_one_enable = other.alpha_to_one_enable;
            self.sample_locations_enable = other.sample_locations_enable;
            self.static_sample_locations = other.static_sample_locations;
        }
    }
}

#[derive(Clone)]
pub struct GraphicsPipelineState {
    pub vs: Arc<CompiledVertexShader>,
    pub gs: Option<Arc<CompiledGeometryShader>>,
    pub fs: Option<Arc<CompiledFragmentShader>>,
    /// `fs` with settings built in, for the draws that have them.
    pub fs_versions: Option<Arc<crate::fs_versions::FsVersions>>,
    pub vertex_bindings: [Option<VertexBindingDesc>; 16],
    pub vertex_attrs: [Option<VertexAttrDesc>; 16],
    pub vertex_attr_count: usize,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub polygon_mode: sys::VkPolygonMode,
    pub topology: sys::VkPrimitiveTopology,
    pub primitive_restart_enable: bool,
    pub rasterizer_discard_enable: bool,
    pub depth_clamp_enable: bool,
    pub negative_one_to_one: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope: f32,
    pub line_width: f32,
    pub line_rasterization_mode: u32,
    pub stippled_line_enable: bool,
    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u16,
    pub provoking_vertex_last: bool,
    pub rasterization_stream: u32,
    pub dynamic_state_mask: u32,
    pub static_viewport: Option<Viewport>,
    pub static_scissor: Option<PixelRect>,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: sys::VkCompareOp,
    pub stencil_test_enable: bool,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
    #[allow(dead_code)]
    pub color_blend_count: usize,
    pub blends: [ColorBlendState; MAX_COLOR_ATTACHMENTS],
    pub color_attachment_locations: Option<[u32; MAX_COLOR_ATTACHMENTS]>,
    pub logic_op_enable: bool,
    pub logic_op: sys::VkLogicOp,
    pub static_blend_constants: Option<[f32; 4]>,
    pub rasterization_samples: u32,
    pub sample_shading_enable: bool,
    pub min_sample_shading: f32,
    pub sample_mask: u32,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
    pub sample_locations_enable: bool,
    pub static_sample_locations: Option<SampleLocations>,
}

// ============================================================================
// Active Render Targets & Fixed-Size Draw State Snapshots
// ============================================================================

#[derive(Copy, Clone)]
pub struct ActiveAttachment {
    pub ptr: *mut u8,
    pub width: u32,
    pub height: u32,
    pub row_stride: u32,
    pub bpp: u32,
    pub format: sys::VkFormat,
    /// Byte stride between adjacent layers (array layer stride or 3D slice stride).
    pub layer_stride: u64,
    /// Accessible layer/slice count starting at `ptr`.
    pub layer_count: u32,
    /// Sample count (1 or 4).
    pub samples: u32,
    /// Byte stride between consecutive sample planes (`0` when `samples == 1`).
    pub sample_stride: u64,
}

impl Default for ActiveAttachment {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            width: 0,
            height: 0,
            row_stride: 0,
            bpp: 4,
            format: sys::VK_FORMAT_UNDEFINED,
            layer_stride: 0,
            layer_count: 1,
            samples: 1,
            sample_stride: 0,
        }
    }
}

unsafe impl Send for ActiveAttachment {}
unsafe impl Sync for ActiveAttachment {}

/// Heap-backed extended descriptor arrays for descriptor sets with `> MAX_BINDINGS_PER_SET`
/// slots (`VK_EXT_descriptor_indexing`, variable/runtime descriptor arrays, update-after-bind).
/// Held via `Arc` on `DescriptorSetState`, written in place (`SparseSlots`) and shared with
/// `GraphicsDrawState`/`ComputeDispatchState`, whose draws keep it alive.
pub struct DescriptorSetExtStorage {
    pub buffers: SparseSlots<vrooom_jit::DescriptorBufferBinding>,
    pub buffer_avail_sizes: SparseSlots<u64>,
    pub buffer_whole_size: SparseSlots<bool>,
    pub images: Arc<SparseSlots<vrooom_jit::DescriptorImageBinding>>,
    pub samplers: Arc<SparseSlots<vrooom_jit::DescriptorSamplerBinding>>,
    pub has_immutable_sampler: SparseSlots<bool>,
}

impl DescriptorSetExtStorage {
    pub fn new(slots: usize) -> Self {
        Self {
            buffers: SparseSlots::new(slots),
            buffer_avail_sizes: SparseSlots::new(slots),
            buffer_whole_size: SparseSlots::new(slots),
            images: Arc::new(SparseSlots::new(slots)),
            samplers: Arc::new(SparseSlots::new(slots)),
            has_immutable_sampler: SparseSlots::new(slots),
        }
    }

    /// The same images and samplers with buffers of its own, for one draw's dynamic offsets.
    pub fn with_own_buffers(&self) -> Self {
        let n = self.buffers.len();
        Self {
            buffers: self.buffers.copy_prefix(n),
            buffer_avail_sizes: self.buffer_avail_sizes.copy_prefix(n),
            buffer_whole_size: self.buffer_whole_size.copy_prefix(n),
            images: Arc::clone(&self.images),
            samplers: Arc::clone(&self.samplers),
            has_immutable_sampler: SparseSlots::new(0),
        }
    }
}

/// A triangle whose shader computes the same colors at every pixel (a solid fill): what its first
/// tile in a super-tile left, for the others. The worker's color scratch keeps the shader's output.
#[derive(Default)]
struct ConstantRun {
    shaded: bool,
    /// The first tile an opaque fill covers whole, as attachment 0 stores it.
    tile: Option<[u32; 64]>,
}

impl ConstantRun {
    /// The shader reads nothing that depends on the pixel (as its fast variant requires) but its
    /// varyings, and those are the same at the triangle's three vertices.
    fn applies(state: &GraphicsDrawState, pipe: &GraphicsPipelineState, tri: &TriangleSetup) -> bool {
        let Some(fs) = &pipe.fs else {
            return false;
        };
        state.wave_width == 64
            && fs.fast_affine_nodepth_fn.is_some()
            && !fs.has_mem_writes
            && !fs.uses_discard
            && state.fs_invocations_counter.is_null()
            && !state.alpha_to_coverage_enable
            && !state.alpha_to_one_enable
            && !state.line_stipple_enable
            // Without perspective: no division that could spoil a lane outside the triangle.
            && tri.q1 == tri.q0
            && tri.q2 == tri.q0
            && tri.q0.abs() >= 1e-20
            && tri.varyings[..fs.input_varying_scalars.min(MAX_VARYING_SCALARS)]
                .iter()
                .enumerate()
                .all(|(slot, v)| {
                    let flat = slot < 64 && fs.flat_varying_mask & (1 << slot) != 0;
                    flat || (v[1] == 0.0 && v[2] == 0.0 && v[0].is_finite())
                })
    }
}

pub struct GraphicsDrawState {
    pub pipeline: Option<Arc<GraphicsPipelineState>>,
    /// The version of the pipeline's fragment shader for this draw's settings: its code runs, and
    /// its sampler sites are the descriptors'. What it writes is a part of what the shader does.
    pub fs_version: Option<Arc<CompiledFragmentShader>>,
    pub descriptors: DescriptorTable,
    pub push_constants: [u8; MAX_PUSH_CONSTANT_BYTES],
    pub push_constants_size: u32,
    pub color_targets: [ActiveAttachment; MAX_COLOR_ATTACHMENTS],
    pub color_blends: [ColorBlendState; MAX_COLOR_ATTACHMENTS],
    pub color_target_count: usize,
    pub depth_target: ActiveAttachment,
    pub blend_constants: [f32; 4],
    pub line_stipple_enable: bool,
    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u16,
    pub logic_op: sys::VkLogicOp,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: sys::VkCompareOp,
    pub stencil_test_enable: bool,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
    /// Optional active occlusion query sample counter (atomic `fetch_add` on passing pixels).
    pub occlusion_query_counter: *const AtomicU64,
    /// Optional active pipeline-statistics fragment-shader invocation counter.
    pub fs_invocations_counter: *const AtomicU64,
    /// Active multiview `ViewIndex` (`0` when non-multiview).
    pub view_index: u32,
    /// Pre-resolved `const`-generic wave-level Early-Z, Depth/Stencil, and Color RT accessors.
    pub early_z_fn: Option<EarlyZWaveFn>,
    pub ds_wave_fn: Option<DsWaveFn>,
    pub rt_wave_fns: [Option<RtWaveFn>; MAX_COLOR_ATTACHMENTS],
    pub rt_tile_fns: [Option<RtTileFn>; MAX_COLOR_ATTACHMENTS],
    pub color_cache_plans: [ColorCachePlan; MAX_COLOR_ATTACHMENTS],
    pub depth_cache_disabled: bool,
    pub clip_rect: PixelRect,
    pub wave_width: u32,
    /// Disables the 2D Hi-Z table for layered framebuffers (`layers > 1`).
    pub disable_hiz: bool,
    pub rasterization_samples: u32,
    pub sample_locations: SampleLocations,
    pub sample_locations_custom: bool,
    pub sample_shading_enable: bool,
    pub min_sample_shading: f32,
    pub sample_mask: u32,
    pub alpha_to_coverage_enable: bool,
    pub alpha_to_one_enable: bool,
    /// Replicate single-sample packed pixels (`s0 -> s1..s3`) on tile flush when backing MSAA memory may be stored/sampled.
    pub color0_replicate_packed: bool,
    pub depth_replicate_packed: bool,
    /// Disables the 2D `MsaaPackedTable` for layered framebuffers (`layers > 1`).
    pub disable_packed_table: bool,
    /// True when at least one active color target is tracked in `GraphicsArena::subpass_dirty`.
    pub track_subpass_dirty: bool,
    /// True when the active depth/stencil target is tracked in `GraphicsArena::stencil_dirty`
    /// AND this draw's pipeline may modify stencil (`stencil_test_enable` with non-zero write mask).
    pub track_stencil_dirty: bool,
    /// True when ALL input attachments of the active subpass are tracked in `subpass_dirty`,
    /// allowing `sample_id_only_for_subpass_load` MSAA shaders to coalesce clean 8×8 tiles to 1×!
    pub subpass_inputs_use_dirty_mask: bool,
    pub populated_buf_masks: [u16; vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub populated_img_masks: [u16; vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub populated_samp_masks: [u16; vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub ext_desc_refs: [Option<Arc<DescriptorSetExtStorage>>; vrooom_jit::MAX_DESCRIPTOR_SETS],
    pub inline_ubo_refs:
        [Option<Arc<[u8; crate::device::MAX_INLINE_UBO_SLAB_BYTES]>>; vrooom_jit::MAX_DESCRIPTOR_SETS],
}

unsafe impl Send for GraphicsDrawState {}
unsafe impl Sync for GraphicsDrawState {}

impl Default for GraphicsDrawState {
    fn default() -> Self {
        Self {
            pipeline: None,
            fs_version: None,
            descriptors: DescriptorTable::default(),
            push_constants: [0u8; MAX_PUSH_CONSTANT_BYTES],
            push_constants_size: 0,
            color_targets: [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS],
            color_blends: [ColorBlendState::default(); MAX_COLOR_ATTACHMENTS],
            color_target_count: 0,
            depth_target: ActiveAttachment::default(),
            blend_constants: [0.0; 4],
            line_stipple_enable: false,
            line_stipple_factor: 1,
            line_stipple_pattern: 0xFFFF,
            logic_op: sys::VK_LOGIC_OP_COPY,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: sys::VK_COMPARE_OP_LESS,
            stencil_test_enable: false,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            occlusion_query_counter: core::ptr::null(),
            fs_invocations_counter: core::ptr::null(),
            view_index: 0,
            early_z_fn: None,
            ds_wave_fn: None,
            rt_wave_fns: [None; MAX_COLOR_ATTACHMENTS],
            rt_tile_fns: [None; MAX_COLOR_ATTACHMENTS],
            color_cache_plans: [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS],
            depth_cache_disabled: false,
            clip_rect: PixelRect::default(),
            wave_width: 16,
            disable_hiz: false,
            rasterization_samples: 1,
            sample_locations: SampleLocations::SINGLE_CENTER,
            sample_locations_custom: false,
            sample_shading_enable: false,
            min_sample_shading: 0.0,
            sample_mask: u32::MAX,
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
            color0_replicate_packed: true,
            depth_replicate_packed: true,
            disable_packed_table: false,
            track_subpass_dirty: false,
            track_stencil_dirty: false,
            subpass_inputs_use_dirty_mask: false,
            populated_buf_masks: [0; vrooom_jit::MAX_DESCRIPTOR_SETS],
            populated_img_masks: [0; vrooom_jit::MAX_DESCRIPTOR_SETS],
            populated_samp_masks: [0; vrooom_jit::MAX_DESCRIPTOR_SETS],
            ext_desc_refs: core::array::from_fn(|_| None),
            inline_ubo_refs: core::array::from_fn(|_| None),
        }
    }
}

/// Parameters for one parallel multi-threaded Geometry (VS + Clip + Setup) macro-chunk.
#[derive(Copy, Clone)]
pub struct GeomBatchParams {
    pub state_slot: usize,
    pub desc_ptr_for_vs: *const DescriptorTable,
    pub vbs: [ResolvedVertexBuffer; 16],
    pub vertex_bindings: [Option<VertexBindingDesc>; 16],
    pub vertex_attrs: [Option<VertexAttrDesc>; 16],
    pub vertex_attr_count: usize,
    pub ib_ptr: *const u8,
    pub ib_size: u64,
    pub ib_type: u32,
    pub indexed: bool,
    pub is_strip: bool,
    pub prim_restart: bool,
    pub first_elem: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
    pub inst_offset: u32,
    pub draw_index: u32,
    pub instanced_mode: bool,
    pub verts_per_inst: u32,
    pub tris_per_inst: u32,
    pub chunk_tri_base: u32,
    pub chunk_tri_count: u32,
    pub shard_tris: u32,
    pub num_shards: u32,
    pub viewport: Viewport,
    pub clip_rect: PixelRect,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub active_varyings: usize,
    pub depth_clamp: bool,
    pub depth_bias_enable: bool,
    pub depth_bias_constant: f32,
    pub depth_bias_slope: f32,
    pub depth_bias_clamp: f32,
    pub depth_res_r: f32,
    pub provoking_vertex_last: bool,
    pub kill_after_vs: bool,
    pub kill_after_setup: bool,
}

unsafe impl Send for GeomBatchParams {}
unsafe impl Sync for GeomBatchParams {}

impl Default for GeomBatchParams {
    fn default() -> Self {
        Self {
            state_slot: 0,
            desc_ptr_for_vs: core::ptr::null(),
            vbs: [ResolvedVertexBuffer::default(); 16],
            vertex_bindings: [None; 16],
            vertex_attrs: [None; 16],
            vertex_attr_count: 0,
            ib_ptr: core::ptr::null(),
            ib_size: 0,
            ib_type: 0,
            indexed: false,
            is_strip: false,
            prim_restart: false,
            first_elem: 0,
            base_vertex: 0,
            first_instance: 0,
            inst_offset: 0,
            draw_index: 0,
            instanced_mode: false,
            verts_per_inst: 0,
            tris_per_inst: 0,
            chunk_tri_base: 0,
            chunk_tri_count: 0,
            shard_tris: 1,
            num_shards: 0,
            viewport: Viewport::new(1, 1),
            clip_rect: PixelRect::default(),
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            active_varyings: 0,
            depth_clamp: false,
            depth_bias_enable: false,
            depth_bias_constant: 0.0,
            depth_bias_slope: 0.0,
            depth_bias_clamp: 0.0,
            depth_res_r: 0.0,
            provoking_vertex_last: false,
            kill_after_vs: false,
            kill_after_setup: false,
        }
    }
}

/// Compact 8-byte pre-binned triangle entry emitted directly by parallel geometry shards
/// into modulo-32 super-tile buckets (`bucket = st_idx & 31`), eliminating the ~1.8 KiB/tri
/// intermediate `TriangleSetup` copy on the CP thread.
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct BinEmit {
    pub st_idx: u16,
    pub _pad: u16,
    pub tri_idx: u32,
}

/// Lock-free work-stealing 2-phase parallel Geometry + Super-Tile Binning batch hosted inside
/// `GraphicsArena`. Synchronized via `(active_gen, active_helpers, remaining_shards, remaining_bin_buckets)`.
pub struct ParallelGeomBatch {
    pub params: UnsafeCell<GeomBatchParams>,
    pub active_gen: CachePadded<AtomicU32>,
    pub active_helpers: CachePadded<AtomicU32>,
    pub next_shard: CachePadded<AtomicU32>,
    pub remaining_shards: CachePadded<AtomicU32>,
    pub next_bin_bucket: CachePadded<AtomicU32>,
    pub remaining_bin_buckets: CachePadded<AtomicU32>,
    pub next_gen_counter: CachePadded<AtomicU32>,
    /// Per-shard, per-bucket (`st_idx & 31`) compact `(st_idx, tri_idx)` lists populated in Phase A
    /// and merged in strict shard order `0..num_shards` by disjoint bucket workers in Phase B.
    pub shard_buckets: Box<[UnsafeCell<[Vec<BinEmit>; NUM_BIN_BUCKETS]>; MAX_GEOM_SHARDS]>,
    pub shard_bucket_masks: Box<[CachePadded<AtomicU32>; MAX_GEOM_SHARDS]>,
    /// Persistent per-bucket staging `open_blocks` (`NUM_BIN_BUCKETS × BUCKET_STS` = 64 KiB total),
    /// reset in O(dirty_count) at the end of Phase B to avoid stack memset overhead per draw.
    pub bucket_open_blocks:
        Box<[UnsafeCell<[u32; MAX_SUPER_TILES / NUM_BIN_BUCKETS]>; NUM_BIN_BUCKETS]>,
    /// Per-shard `(verts, clip_out, cull_empty, surv)` counters.
    pub stats: Box<[CachePadded<UnsafeCell<[u64; 4]>>; MAX_GEOM_SHARDS]>,
}

unsafe impl Send for ParallelGeomBatch {}
unsafe impl Sync for ParallelGeomBatch {}

impl ParallelGeomBatch {
    pub fn new() -> Self {
        let mut buckets: Vec<UnsafeCell<[Vec<BinEmit>; NUM_BIN_BUCKETS]>> =
            Vec::with_capacity(MAX_GEOM_SHARDS);
        let mut masks: Vec<CachePadded<AtomicU32>> = Vec::with_capacity(MAX_GEOM_SHARDS);
        let mut stats: Vec<CachePadded<UnsafeCell<[u64; 4]>>> = Vec::with_capacity(MAX_GEOM_SHARDS);
        for _ in 0..MAX_GEOM_SHARDS {
            buckets.push(UnsafeCell::new(core::array::from_fn(|_| {
                Vec::<BinEmit>::new()
            })));
            masks.push(CachePadded(AtomicU32::new(0)));
            stats.push(CachePadded(UnsafeCell::new([0u64; 4])));
        }
        let mut open_v: Vec<UnsafeCell<[u32; MAX_SUPER_TILES / NUM_BIN_BUCKETS]>> =
            Vec::with_capacity(NUM_BIN_BUCKETS);
        for _ in 0..NUM_BIN_BUCKETS {
            open_v.push(UnsafeCell::new([NONE_IDX; MAX_SUPER_TILES / NUM_BIN_BUCKETS]));
        }
        let buckets_raw = Box::into_raw(buckets.into_boxed_slice())
            as *mut [UnsafeCell<[Vec<BinEmit>; NUM_BIN_BUCKETS]>; MAX_GEOM_SHARDS];
        let masks_raw = Box::into_raw(masks.into_boxed_slice())
            as *mut [CachePadded<AtomicU32>; MAX_GEOM_SHARDS];
        let open_raw = Box::into_raw(open_v.into_boxed_slice())
            as *mut [UnsafeCell<[u32; MAX_SUPER_TILES / NUM_BIN_BUCKETS]>; NUM_BIN_BUCKETS];
        let stats_raw = Box::into_raw(stats.into_boxed_slice())
            as *mut [CachePadded<UnsafeCell<[u64; 4]>>; MAX_GEOM_SHARDS];
        Self {
            params: UnsafeCell::new(GeomBatchParams::default()),
            active_gen: CachePadded(AtomicU32::new(0)),
            active_helpers: CachePadded(AtomicU32::new(0)),
            next_shard: CachePadded(AtomicU32::new(0)),
            remaining_shards: CachePadded(AtomicU32::new(0)),
            next_bin_bucket: CachePadded(AtomicU32::new(0)),
            remaining_bin_buckets: CachePadded(AtomicU32::new(0)),
            next_gen_counter: CachePadded(AtomicU32::new(1)),
            shard_buckets: unsafe { Box::from_raw(buckets_raw) },
            shard_bucket_masks: unsafe { Box::from_raw(masks_raw) },
            bucket_open_blocks: unsafe { Box::from_raw(open_raw) },
            stats: unsafe { Box::from_raw(stats_raw) },
        }
    }
}

const GEOM_CACHE_CAP: usize = 2048;
const GEOM_CACHE_MASK: usize = GEOM_CACHE_CAP - 1;

struct GeomWorkerScratch {
    vertex_indices: Box<AlignedI32<64>>,
    in_attrs: Box<AlignedF32<{ MAX_VARYING_SCALARS * 64 }>>,
    out_pos: Box<AlignedF32<{ 4 * 64 }>>,
    out_attrs: Box<AlignedF32<{ MAX_VARYING_SCALARS * 64 }>>,
    out_point_size: Box<AlignedF32<64>>,
    out_clip_dist: Box<AlignedF32<{ 8 * 64 }>>,
    out_cull_dist: Box<AlignedF32<{ 8 * 64 }>>,
    // Per-worker 2048-entry direct-mapped PostTransformCache for indexed TRIANGLE_LIST shards
    vc_pos: Box<[[f32; 4]; GEOM_CACHE_CAP]>,
    vc_outcode: Box<[u8; GEOM_CACHE_CAP]>,
    vc_varyings: Box<[[f32; MAX_VARYING_SCALARS]; GEOM_CACHE_CAP]>,
    vc_tag_vidx: Box<[i32; GEOM_CACHE_CAP]>,
    vc_tag_gen: Box<[u32; GEOM_CACHE_CAP]>,
    vc_pin_gen: Box<[u32; GEOM_CACHE_CAP]>,
    vc_gen: u32,
    vc_pin: u32,
    pre_wave: Box<PretransformedWave>,
}

impl GeomWorkerScratch {
    fn new() -> Self {
        Self {
            vertex_indices: Box::new(AlignedI32([0; 64])),
            in_attrs: Box::new(AlignedF32([0.0; MAX_VARYING_SCALARS * 64])),
            out_pos: Box::new(AlignedF32([0.0; 4 * 64])),
            out_attrs: Box::new(AlignedF32([0.0; MAX_VARYING_SCALARS * 64])),
            out_point_size: Box::new(AlignedF32([1.0; 64])),
            out_clip_dist: Box::new(AlignedF32([0.0; 8 * 64])),
            out_cull_dist: Box::new(AlignedF32([0.0; 8 * 64])),
            vc_pos: vec![[0.0; 4]; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_outcode: vec![0u8; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_varyings: vec![[0.0; MAX_VARYING_SCALARS]; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_tag_vidx: vec![0i32; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_tag_gen: vec![0u32; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_pin_gen: vec![0u32; GEOM_CACHE_CAP]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            vc_gen: 1,
            vc_pin: 1,
            pre_wave: Box::new(PretransformedWave::default()),
        }
    }

    #[inline]
    fn begin_shard_cache(&mut self) -> u32 {
        self.vc_gen = self.vc_gen.wrapping_add(1);
        if self.vc_gen == 0 {
            self.vc_tag_gen.fill(0);
            self.vc_gen = 1;
        }
        self.vc_gen
    }

    #[inline]
    fn next_pin(&mut self) -> u32 {
        self.vc_pin = self.vc_pin.wrapping_add(1);
        if self.vc_pin == 0 {
            self.vc_pin_gen.fill(0);
            self.vc_pin = 1;
        }
        self.vc_pin
    }
}

thread_local! {
    static GEOM_SCRATCH: RefCell<Option<Box<GeomWorkerScratch>>> = const { RefCell::new(None) };
}

/// Parallel band-decomposed transfer/resolve workload dispatched onto `PipelineStage::Transfer`.
#[derive(Copy, Clone)]
pub enum TransferTask {
    None,
    ResolveColor {
        src: ActiveAttachment,
        dst: ActiveAttachment,
        area: PixelRect,
        use_fc: bool,
        use_pt: bool,
    },
    ResolveImageRegion {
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
    },
    ResolveDepthStencil {
        src: ActiveAttachment,
        dst: ActiveAttachment,
        area: PixelRect,
        depth_mode: sys::VkResolveModeFlagBits,
        stencil_mode: sys::VkResolveModeFlagBits,
        use_fc: bool,
    },
    ClearColor {
        att: ActiveAttachment,
        area: PixelRect,
        rgba: [f32; 4],
    },
    ClearColorDirtyTiles {
        att: ActiveAttachment,
        area: PixelRect,
        rgba: [f32; 4],
    },
    ClearStencilDirtyTiles {
        att: ActiveAttachment,
        area: PixelRect,
        stencil: u32,
    },
    ResolveFastClear {
        is_depth: bool,
        area: PixelRect,
    },
    ClearDepthStencil {
        att: ActiveAttachment,
        area: PixelRect,
        clear_depth: bool,
        depth: f32,
        clear_stencil: bool,
        stencil: u32,
    },
    FlushScreenTileCaches {
        opts: ScreenCacheFlushOpts,
    },
}

unsafe impl Send for TransferTask {}
unsafe impl Sync for TransferTask {}

/// Lock-free work-stealing horizontal-band parallel Transfer/Resolve batch hosted inside
/// `GraphicsArena`. Synchronized via `(active_gen, active_helpers, next_band, remaining_bands)`.
pub struct ParallelTransferBatch {
    pub task: UnsafeCell<TransferTask>,
    pub band_rows: UnsafeCell<i32>,
    pub num_bands: UnsafeCell<u32>,
    pub flush_st_indices: Box<[UnsafeCell<u16>; MAX_SUPER_TILES]>,
    pub flush_count: UnsafeCell<u32>,
    pub flush_chunk_size: UnsafeCell<u32>,
    pub active_gen: CachePadded<AtomicU32>,
    pub active_helpers: CachePadded<AtomicU32>,
    pub next_band: CachePadded<AtomicU32>,
    pub remaining_bands: CachePadded<AtomicU32>,
    pub next_gen_counter: CachePadded<AtomicU32>,
}

unsafe impl Send for ParallelTransferBatch {}
unsafe impl Sync for ParallelTransferBatch {}

impl ParallelTransferBatch {
    pub fn new() -> Self {
        Self {
            task: UnsafeCell::new(TransferTask::None),
            band_rows: UnsafeCell::new(16),
            num_bands: UnsafeCell::new(0),
            flush_st_indices: unsafe { box_zeroed_array::<UnsafeCell<u16>, MAX_SUPER_TILES>() },
            flush_count: UnsafeCell::new(0),
            flush_chunk_size: UnsafeCell::new(1),
            active_gen: CachePadded(AtomicU32::new(0)),
            active_helpers: CachePadded(AtomicU32::new(0)),
            next_band: CachePadded(AtomicU32::new(0)),
            remaining_bands: CachePadded(AtomicU32::new(0)),
            next_gen_counter: CachePadded(AtomicU32::new(1)),
        }
    }
}

// ============================================================================
// GraphicsArena: Lock-Free 64×64 Super-Tile Scheduler + Separate TriangleSetupPool
// ============================================================================

#[repr(C, align(64))]
pub struct InBandClearCmd {
    pub rect: PixelRect,
    pub att: ActiveAttachment,
    pub aspect_mask: u32,
    pub color_slot: u8,
    pub clear_stencil: u8,
    pub clear_depth: f32,
    pub clear_color: [f32; 4],
    pub refcount: AtomicU32,
}

impl Default for InBandClearCmd {
    fn default() -> Self {
        Self {
            rect: PixelRect::default(),
            att: ActiveAttachment::default(),
            aspect_mask: 0,
            color_slot: 0,
            clear_stencil: 0,
            clear_depth: 1.0,
            clear_color: [0.0; 4],
            refcount: AtomicU32::new(0),
        }
    }
}

pub struct InBandClearPool {
    slots: Box<[UnsafeCell<InBandClearCmd>; IN_BAND_CLEAR_POOL_CAP]>,
    indices: MagazineIndexPool<IN_BAND_CLEAR_POOL_CAP>,
}

unsafe impl Send for InBandClearPool {}
unsafe impl Sync for InBandClearPool {}

impl InBandClearPool {
    pub fn new_boxed() -> Self {
        let mut v: Vec<UnsafeCell<InBandClearCmd>> = Vec::with_capacity(IN_BAND_CLEAR_POOL_CAP);
        for _ in 0..IN_BAND_CLEAR_POOL_CAP {
            v.push(UnsafeCell::new(InBandClearCmd::default()));
        }
        let raw = Box::into_raw(v.into_boxed_slice())
            as *mut [UnsafeCell<InBandClearCmd>; IN_BAND_CLEAR_POOL_CAP];
        Self {
            slots: unsafe { Box::from_raw(raw) },
            indices: MagazineIndexPool::new_boxed(),
        }
    }

    #[inline]
    pub fn alloc_local(&self, worker_id: usize) -> Option<u32> {
        self.indices.alloc_local(worker_id)
    }

    #[inline]
    pub unsafe fn get_mut(&self, idx: u32) -> &mut InBandClearCmd {
        &mut *self.slots[idx as usize].get()
    }

    #[inline]
    pub unsafe fn get(&self, idx: u32) -> &InBandClearCmd {
        &*self.slots[idx as usize].get()
    }

    #[inline]
    pub fn release_ref_local(&self, worker_id: usize, idx: u32) {
        let prev = unsafe { (*self.slots[idx as usize].get()).refcount.fetch_sub(1, Ordering::AcqRel) };
        if prev == 1 {
            self.indices.free_local(worker_id, idx);
            if self.indices.approx_free() < (IN_BAND_CLEAR_POOL_CAP / 2) {
                self.indices.flush_local(worker_id);
            }
        }
    }

    #[inline]
    pub fn flush_local(&self, worker_id: usize) {
        self.indices.flush_local(worker_id);
    }
}

pub struct GraphicsArena {
    pub st_size: SuperTileSize,
    pub st_sched: SuperTileScheduler<BIN_BLOCK_POOL_CAP>,
    pub tri_pool: TriangleSetupPool<TRI_POOL_CAP>,
    pub clear_pool: InBandClearPool,
    pub hiz: HiZTable,
    pub fast_clear: FastClearTable,
    pub color_packed: MsaaPackedTable,
    pub depth_packed: MsaaPackedTable,
    pub subpass_dirty: SubpassDirtyTracker,
    pub stencil_dirty: StencilDirtyTracker,
    pub track_epoch: AtomicU64,
    pub screen_cache: ScreenTileCacheManager,
    pub geom_batch: ParallelGeomBatch,
    pub transfer_batch: ParallelTransferBatch,
    states: Box<[UnsafeCell<GraphicsDrawState>; GRAPHICS_STATE_RING_CAP]>,
    in_flight_tile_waves: CachePadded<AtomicU64>,
    tile_drain_waiters: CachePadded<AtomicUsize>,
    spin_iters: u32,
    tile_drain_lock: Mutex<()>,
    tile_drain_cv: Condvar,
}

unsafe impl Send for GraphicsArena {}
unsafe impl Sync for GraphicsArena {}

impl GraphicsArena {
    pub fn new() -> Arc<Self> {
        let st_size = SuperTileSize::from_env();
        let spin_iters = std::env::var("VROOOM_SPIN_ITERS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(vrooom_sched::DEFAULT_SPIN_ITERS);
        let mut states_v: Vec<UnsafeCell<GraphicsDrawState>> =
            Vec::with_capacity(GRAPHICS_STATE_RING_CAP);
        for _ in 0..GRAPHICS_STATE_RING_CAP {
            states_v.push(UnsafeCell::new(GraphicsDrawState::default()));
        }
        let states_raw = Box::into_raw(states_v.into_boxed_slice())
            as *mut [UnsafeCell<GraphicsDrawState>; GRAPHICS_STATE_RING_CAP];

        Arc::new(Self {
            st_size,
            st_sched: SuperTileScheduler::new_boxed(8),
            tri_pool: TriangleSetupPool::new_boxed(),
            clear_pool: InBandClearPool::new_boxed(),
            hiz: HiZTable::new_boxed_with_size(st_size),
            fast_clear: FastClearTable::new_boxed_with_size(st_size),
            color_packed: MsaaPackedTable::new_boxed(),
            depth_packed: MsaaPackedTable::new_boxed(),
            subpass_dirty: SubpassDirtyTracker::new_boxed_with_size(st_size),
            stencil_dirty: StencilDirtyTracker::new_boxed_with_size(st_size),
            track_epoch: AtomicU64::new(1),
            screen_cache: ScreenTileCacheManager::from_env_with_size(st_size),
            geom_batch: ParallelGeomBatch::new(),
            transfer_batch: ParallelTransferBatch::new(),
            states: unsafe { Box::from_raw(states_raw) },
            in_flight_tile_waves: CachePadded(AtomicU64::new(0)),
            tile_drain_waiters: CachePadded(AtomicUsize::new(0)),
            spin_iters,
            tile_drain_lock: Mutex::new(()),
            tile_drain_cv: Condvar::new(),
        })
    }

    /// Bump invalidation epoch from any thread (e.g. `vkDestroyImage`/`vkFreeMemory`).
    #[inline]
    pub fn bump_track_epoch(&self) {
        self.track_epoch.fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub fn current_track_epoch(&self) -> u64 {
        self.track_epoch.load(Ordering::Acquire)
    }

    /// Invalidate tracked Hi-Z / MSAA packed tables matching `ptr` (CP thread only, while idle).
    #[inline]
    pub fn invalidate_tracked_ptr(&self, ptr: *const u8) {
        self.color_packed.invalidate_ptr(ptr);
        self.depth_packed.invalidate_ptr(ptr);
        self.hiz.invalidate_ptr(ptr);
        self.subpass_dirty.invalidate_ptr(ptr);
        self.stencil_dirty.invalidate_ptr(ptr);
    }

    /// Worker entry point for `PipelineStage::Transfer` parallel resolve bands.
    pub fn execute_transfer_job(&self, _expected_gen: u32) {
        let tb = &self.transfer_batch;
        tb.active_helpers.fetch_add(1, Ordering::SeqCst);
        if tb.active_gen.load(Ordering::SeqCst) != 0 {
            self.run_transfer_bands_inner();
        }
        tb.active_helpers.fetch_sub(1, Ordering::Release);
    }

    /// Steal and execute horizontal 8px-aligned bands of the active `TransferTask` until empty.
    pub fn run_transfer_bands_inner(&self) {
        let tb = &self.transfer_batch;
        let task = unsafe { *tb.task.get() };
        let band_rows = unsafe { *tb.band_rows.get() }.max(8);
        let num_bands = unsafe { *tb.num_bands.get() };
        let prof_on = crate::stats::profile_enabled();
        let t_prof = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        loop {
            let b = tb.next_band.fetch_add(1, Ordering::AcqRel);
            if b >= num_bands {
                break;
            }
            match task {
                TransferTask::None => {}
                TransferTask::ResolveColor {
                    src,
                    dst,
                    area,
                    use_fc,
                    use_pt,
                } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        let fc = if use_fc {
                            Some(&self.fast_clear.color)
                        } else {
                            None
                        };
                        let pt = if use_pt {
                            Some(&self.color_packed)
                        } else {
                            None
                        };
                        unsafe {
                            resolve_color_attachment_msaa4(&src, &dst, sub, fc, pt);
                        }
                    }
                }
                TransferTask::ResolveImageRegion {
                    src_ptr,
                    src_stride,
                    src_sample_stride,
                    src_samples,
                    src_format,
                    src_bpp,
                    src_x0,
                    src_y0,
                    dst_ptr,
                    dst_stride,
                    dst_format,
                    dst_bpp,
                    dst_x0,
                    dst_y0,
                    width,
                    height,
                } => {
                    let row0 = (b as usize) * (band_rows as usize);
                    let row1 = (row0 + (band_rows as usize)).min(height);
                    if row0 < row1 {
                        unsafe {
                            resolve_image_region_msaa4(
                                src_ptr,
                                src_stride,
                                src_sample_stride,
                                src_samples,
                                src_format,
                                src_bpp,
                                src_x0,
                                src_y0 + row0,
                                dst_ptr,
                                dst_stride,
                                dst_format,
                                dst_bpp,
                                dst_x0,
                                dst_y0 + row0,
                                width,
                                row1 - row0,
                            );
                        }
                    }
                }
                TransferTask::ResolveDepthStencil {
                    src,
                    dst,
                    area,
                    depth_mode,
                    stencil_mode,
                    use_fc,
                } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        let fc = if use_fc {
                            Some(&self.fast_clear.depth)
                        } else {
                            None
                        };
                        unsafe {
                            resolve_depth_stencil_attachment_msaa4(
                                &src,
                                &dst,
                                sub,
                                depth_mode,
                                stencil_mode,
                                fc,
                            );
                        }
                    }
                }
                TransferTask::ClearColor { att, area, rgba } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        clear_color_attachment_fast(&att, sub, rgba);
                    }
                }
                TransferTask::ClearColorDirtyTiles { att, area, rgba } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        unsafe {
                            self.subpass_dirty
                                .clear_dirty_tiles_in_band(&att, sub, rgba);
                        }
                    }
                }
                TransferTask::ClearStencilDirtyTiles { att, area, stencil } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        unsafe {
                            self.stencil_dirty
                                .clear_dirty_tiles_in_band(&att, sub, stencil);
                        }
                    }
                }
                TransferTask::ResolveFastClear { is_depth, area } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        unsafe {
                            if is_depth {
                                self.fast_clear.depth.resolve_band(sub);
                            } else {
                                self.fast_clear.color.resolve_band(sub);
                            }
                        }
                    }
                }
                TransferTask::ClearDepthStencil {
                    att,
                    area,
                    clear_depth,
                    depth,
                    clear_stencil,
                    stencil,
                } => {
                    let y0 = area.min_y + (b as i32) * band_rows;
                    let y1 = (y0 + band_rows).min(area.max_y);
                    if y0 < y1 {
                        let sub = PixelRect {
                            min_x: area.min_x,
                            min_y: y0,
                            max_x: area.max_x,
                            max_y: y1,
                        };
                        clear_depth_stencil_attachment(
                            &att,
                            sub,
                            clear_depth,
                            depth,
                            clear_stencil,
                            stencil,
                        );
                    }
                }
                TransferTask::FlushScreenTileCaches { opts } => {
                    let total = unsafe { *tb.flush_count.get() } as usize;
                    let chunk = unsafe { *tb.flush_chunk_size.get() }.max(1) as usize;
                    let i0 = (b as usize) * chunk;
                    let i1 = (i0 + chunk).min(total);
                    for i in i0..i1 {
                        let st_idx = unsafe { *tb.flush_st_indices[i].get() } as usize;
                        unsafe {
                            self.screen_cache.flush_slot(st_idx, opts);
                        }
                    }
                }
            }
            tb.remaining_bands.fetch_sub(1, Ordering::Release);
        }
        if let Some(t0) = t_prof {
            let dt = t0.elapsed().as_nanos() as u64;
            match task {
                TransferTask::ClearColor { .. } | TransferTask::ClearColorDirtyTiles { .. } => {
                    crate::stats::PROF
                        .xfer_clear_color_ns
                        .fetch_add(dt, Ordering::Relaxed);
                }
                TransferTask::ClearDepthStencil { .. }
                | TransferTask::ClearStencilDirtyTiles { .. }
                | TransferTask::ResolveFastClear { .. } => {
                    crate::stats::PROF
                        .xfer_clear_ds_ns
                        .fetch_add(dt, Ordering::Relaxed);
                }
                TransferTask::ResolveColor { .. }
                | TransferTask::ResolveImageRegion { .. }
                | TransferTask::ResolveDepthStencil { .. } => {
                    crate::stats::PROF
                        .xfer_resolve_ns
                        .fetch_add(dt, Ordering::Relaxed);
                }
                TransferTask::FlushScreenTileCaches { .. } => {
                    crate::stats::PROF
                        .xfer_flush_cache_ns
                        .fetch_add(dt, Ordering::Relaxed);
                }
                TransferTask::None => {}
            }
        }
    }

    #[inline]
    fn alloc_tri_slot_worker(&self, worker_id: usize) -> u32 {
        if let Some(idx) = self.tri_pool.alloc_local(worker_id) {
            return idx;
        }
        self.alloc_tri_slot_worker_slow(worker_id)
    }

    #[cold]
    #[inline(never)]
    fn alloc_tri_slot_worker_slow(&self, worker_id: usize) -> u32 {
        if crate::stats::profile_enabled() {
            crate::stats::PROF
                .geom_alloc_slow_cnt
                .fetch_add(1, Ordering::Relaxed);
        }
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = self.tri_pool.alloc_local(worker_id) {
                return idx;
            }
            // Return any locally cached bin blocks so sibling workers cannot starve on AB-BA magazines.
            self.st_sched.blocks.flush_local(worker_id);
            if !self.run_one_supertile(worker_id) {
                self.tri_pool.flush_local(worker_id);
                stalls = stalls.wrapping_add(1);
                if stalls < 64 {
                    core::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn alloc_bin_block_worker_slow(&self, worker_id: usize) -> u32 {
        if crate::stats::profile_enabled() {
            crate::stats::PROF
                .geom_alloc_slow_cnt
                .fetch_add(1, Ordering::Relaxed);
        }
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = self.st_sched.blocks.alloc_local(worker_id) {
                return idx;
            }
            self.tri_pool.flush_local(worker_id);
            if !self.run_one_supertile(worker_id) {
                self.st_sched.blocks.flush_local(worker_id);
                stalls = stalls.wrapping_add(1);
                if stalls < 64 {
                    core::hint::spin_loop();
                } else {
                    thread::yield_now();
                }
            }
        }
    }

    /// Pre-bin a directly-populated `tri_pool[tri_idx]` into this shard's 32 modulo super-tile
    /// buckets (`bucket = st_idx & 31`) in parallel across all geometry workers.
    #[inline]
    fn emit_tri_to_shard_buckets(
        &self,
        worker_id: usize,
        tri_idx: u32,
        clip_rect: PixelRect,
        kill_after_setup: bool,
        buckets: &mut [Vec<BinEmit>; NUM_BIN_BUCKETS],
        bucket_mask: &mut u32,
    ) {
        match self.st_size {
            SuperTileSize::S32 => self.emit_tri_to_shard_buckets_sized::<32>(
                worker_id,
                tri_idx,
                clip_rect,
                kill_after_setup,
                buckets,
                bucket_mask,
            ),
            SuperTileSize::S64 => self.emit_tri_to_shard_buckets_sized::<64>(
                worker_id,
                tri_idx,
                clip_rect,
                kill_after_setup,
                buckets,
                bucket_mask,
            ),
        }
    }

    #[inline]
    fn emit_tri_to_shard_buckets_sized<const ST_PX: i32>(
        &self,
        worker_id: usize,
        tri_idx: u32,
        clip_rect: PixelRect,
        kill_after_setup: bool,
        buckets: &mut [Vec<BinEmit>; NUM_BIN_BUCKETS],
        bucket_mask: &mut u32,
    ) {
        if kill_after_setup {
            self.tri_pool.free_local(worker_id, tri_idx);
            return;
        }
        let st_shift: u32 = if ST_PX == 32 { 5 } else { 6 };
        let st_grid: i32 = 8192 / ST_PX;
        let bbox = unsafe { self.tri_pool.get(tri_idx).bbox };
        let stx0 = (bbox.min_x >> st_shift).clamp(0, st_grid);
        let sty0 = (bbox.min_y >> st_shift).clamp(0, st_grid);
        let stx1 = ((bbox.max_x + (ST_PX - 1)) >> st_shift).clamp(0, st_grid);
        let sty1 = ((bbox.max_y + (ST_PX - 1)) >> st_shift).clamp(0, st_grid);
        let nx = (stx1 - stx0).max(0) as u32;
        let ny = (sty1 - sty0).max(0) as u32;
        let max_refs = nx * ny;

        if max_refs == 0 {
            self.tri_pool.free_local(worker_id, tri_idx);
        } else if max_refs == 1 {
            unsafe {
                self.tri_pool
                    .get(tri_idx)
                    .refcount
                    .store(1, Ordering::Release);
            }
            let st_idx = morton_st_idx(stx0 as u32, sty0 as u32);
            let b = st_idx & (NUM_BIN_BUCKETS - 1);
            buckets[b].push(BinEmit {
                st_idx: st_idx as u16,
                _pad: 0,
                tri_idx,
            });
            *bucket_mask |= 1u32 << b;
        } else if max_refs <= 64 {
            let edges = unsafe { self.tri_pool.get(tri_idx).edges };
            let mut st_list = [0u16; 64];
            let mut st_count = 0usize;
            for sty in sty0..sty1 {
                let st_px_y = sty * ST_PX;
                for stx in stx0..stx1 {
                    let st_px_x = stx * ST_PX;
                    if evaluate_supertile_conservative::<ST_PX>(&edges, clip_rect, st_px_x, st_px_y)
                        != SuperTileCover::Reject
                    {
                        st_list[st_count] = morton_st_idx(stx as u32, sty as u32) as u16;
                        st_count += 1;
                    }
                }
            }
            if st_count == 0 {
                self.tri_pool.free_local(worker_id, tri_idx);
            } else {
                unsafe {
                    self.tri_pool
                        .get(tri_idx)
                        .refcount
                        .store(st_count as u32, Ordering::Release);
                }
                for &st_u16 in &st_list[..st_count] {
                    let b = (st_u16 as usize) & (NUM_BIN_BUCKETS - 1);
                    buckets[b].push(BinEmit {
                        st_idx: st_u16,
                        _pad: 0,
                        tri_idx,
                    });
                    *bucket_mask |= 1u32 << b;
                }
            }
        } else {
            let edges = unsafe {
                let tri = self.tri_pool.get(tri_idx);
                tri.refcount.store(max_refs, Ordering::Release);
                tri.edges
            };
            let mut skipped = 0u32;
            for sty in sty0..sty1 {
                let st_px_y = sty * ST_PX;
                for stx in stx0..stx1 {
                    let st_px_x = stx * ST_PX;
                    if evaluate_supertile_conservative::<ST_PX>(&edges, clip_rect, st_px_x, st_px_y)
                        == SuperTileCover::Reject
                    {
                        skipped += 1;
                        continue;
                    }
                    let st_idx = morton_st_idx(stx as u32, sty as u32);
                    let b = st_idx & (NUM_BIN_BUCKETS - 1);
                    buckets[b].push(BinEmit {
                        st_idx: st_idx as u16,
                        _pad: 0,
                        tri_idx,
                    });
                    *bucket_mask |= 1u32 << b;
                }
            }
            if skipped > 0 {
                self.tri_pool
                    .release_refs_local(worker_id, tri_idx, skipped);
            }
        }
    }

    /// Phase B: Merge pre-binned `(st_idx, tri_idx)` entries for modulo bucket `bucket` across
    /// all shards `0..num_shards` in strict submission order, packing 63-tri `BinBlock`s and
    /// enqueuing them directly to `st_sched` completely lock-free across disjoint buckets.
    fn execute_one_bin_bucket(&self, worker_id: usize, params: &GeomBatchParams, bucket: usize) {
        const BUCKET_STS: usize = MAX_SUPER_TILES / NUM_BIN_BUCKETS; // 2048 (65536 / 32)
        const DIRTY_WORDS: usize = BUCKET_STS / 64; // 32
        let num_shards = params.num_shards as usize;
        let bucket_bit = 1u32 << bucket;

        let mut any = false;
        for s in 0..num_shards {
            if (self.geom_batch.shard_bucket_masks[s].load(Ordering::Relaxed) & bucket_bit) != 0 {
                any = true;
                break;
            }
        }
        if !any {
            return;
        }

        // Disjoint bucket ownership guarantees exclusive mutable access to `bucket_open_blocks[bucket]`.
        let open_blocks = unsafe { &mut *self.geom_batch.bucket_open_blocks[bucket].get() };
        let mut dirty_locals = [0u16; BUCKET_STS];
        let mut dirty_bits = [0u64; DIRTY_WORDS];
        let mut dirty_count = 0usize;
        let mut pending_pub = [(0u16, 0u32); 16];
        let mut pending_pub_len = 0usize;
        let state_slot = params.state_slot as u32;

        // Publish all privately held full + open partial blocks in this bucket so no worker can
        // ever deadlock by hoarding unpublished blocks when `BIN_BLOCK_POOL_CAP` is under pressure.
        let flush_held_blocks = |open_blocks: &mut [u32; BUCKET_STS],
                                 dirty_locals: &mut [u16; BUCKET_STS],
                                 dirty_bits: &mut [u64; DIRTY_WORDS],
                                 dirty_count: &mut usize,
                                 pending_pub: &mut [(u16, u32); 16],
                                 pending_pub_len: &mut usize| {
            let mut partial_count = 0usize;
            for i in 0..*dirty_count {
                let l = dirty_locals[i] as usize;
                if open_blocks[l] != NONE_IDX {
                    partial_count += 1;
                }
            }
            let total_pub = *pending_pub_len + partial_count;
            if total_pub > 0 {
                self.add_in_flight_work(total_pub as u64);
                for &(st_u16, b_idx) in &pending_pub[..*pending_pub_len] {
                    self.st_sched.enqueue_block(st_u16 as usize, b_idx);
                }
                *pending_pub_len = 0;
                for i in 0..*dirty_count {
                    let l = dirty_locals[i] as usize;
                    let b_idx = open_blocks[l];
                    if b_idx != NONE_IDX {
                        open_blocks[l] = NONE_IDX;
                        self.st_sched.enqueue_block((l << 5) | bucket, b_idx);
                    }
                    dirty_bits[l >> 6] = 0;
                }
                *dirty_count = 0;
            }
        };

        for s in 0..num_shards {
            if (self.geom_batch.shard_bucket_masks[s].load(Ordering::Relaxed) & bucket_bit) == 0 {
                continue;
            }
            let slice = unsafe { &(&*self.geom_batch.shard_buckets[s].get())[bucket] };
            for &em in slice {
                let local = (em.st_idx as usize) >> 5;
                let mut blk_idx = open_blocks[local];
                if blk_idx == NONE_IDX {
                    blk_idx = match self.st_sched.blocks.alloc_local(worker_id) {
                        Some(idx) => idx,
                        None => {
                            // Deadlock-proof stall recovery: publish all privately held blocks in
                            // this bucket and flush local magazines before draining super-tiles.
                            flush_held_blocks(
                                open_blocks,
                                &mut dirty_locals,
                                &mut dirty_bits,
                                &mut dirty_count,
                                &mut pending_pub,
                                &mut pending_pub_len,
                            );
                            self.st_sched.blocks.flush_local(worker_id);
                            self.alloc_bin_block_worker_slow(worker_id)
                        }
                    };
                    open_blocks[local] = blk_idx;
                    let w = local >> 6;
                    let bit = 1u64 << (local & 63);
                    if (dirty_bits[w] & bit) == 0 {
                        dirty_bits[w] |= bit;
                        dirty_locals[dirty_count] = local as u16;
                        dirty_count += 1;
                    }
                }
                let full = unsafe {
                    let blk = self.st_sched.blocks.get_mut(blk_idx);
                    let pos = blk.len as usize;
                    blk.entries[pos] = BinTriRef {
                        tri_idx: em.tri_idx,
                        state_slot,
                    };
                    blk.len = (pos + 1) as u32;
                    (pos + 1) == BIN_BLOCK_TRIS
                };
                if full {
                    open_blocks[local] = NONE_IDX;
                    pending_pub[pending_pub_len] = (em.st_idx, blk_idx);
                    pending_pub_len += 1;
                    if pending_pub_len == pending_pub.len() {
                        self.add_in_flight_work(pending_pub_len as u64);
                        for &(st_u16, b_idx) in &pending_pub[..pending_pub_len] {
                            self.st_sched.enqueue_block(st_u16 as usize, b_idx);
                        }
                        pending_pub_len = 0;
                    }
                }
            }
        }

        flush_held_blocks(
            open_blocks,
            &mut dirty_locals,
            &mut dirty_bits,
            &mut dirty_count,
            &mut pending_pub,
            &mut pending_pub_len,
        );
    }

    /// Worker entrypoint for `PipelineStage::Geometry`: safely joins the currently active 2-phase
    /// geometry + binning batch via the SeqCst Dekker `(active_helpers, active_gen)` handshake.
    pub fn execute_geom_job(&self, worker_id: usize, _job_gen: u32) {
        self.geom_batch
            .active_helpers
            .fetch_add(1, Ordering::SeqCst);
        if self.geom_batch.active_gen.load(Ordering::SeqCst) != 0 {
            self.run_geom_shards_inner(worker_id);
        }
        self.geom_batch
            .active_helpers
            .fetch_sub(1, Ordering::Release);
    }

    /// Steal and execute Phase A (VS + clip + direct `tri_pool` setup + 32-bucket pre-bin)
    /// followed by Phase B (parallel 32-way super-tile `BinBlock` packing & enqueue).
    /// Called by both worker threads AND the CP thread (guaranteeing zero deadlock).
    pub fn run_geom_shards_inner(&self, worker_id: usize) {
        let params = unsafe { &*self.geom_batch.params.get() };
        let num_shards = params.num_shards;
        let record_stats = worker_id == CP_WORKER_ID && crate::stats::enabled();
        let prof_on = crate::stats::profile_enabled();
        let t_phase_a = if record_stats || prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        loop {
            let shard = self.geom_batch.next_shard.fetch_add(1, Ordering::AcqRel);
            if shard >= num_shards {
                break;
            }
            self.execute_one_geom_shard(worker_id, params, shard as usize);
            self.geom_batch
                .remaining_shards
                .fetch_sub(1, Ordering::AcqRel);
        }
        if prof_on {
            if let Some(t0) = t_phase_a {
                crate::stats::PROF
                    .geom_phase_a_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        if params.kill_after_vs || params.kill_after_setup {
            if record_stats {
                if let Some(t0) = t_phase_a {
                    crate::stats::STATS
                        .cp_vs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
            return;
        }
        if self.tri_pool.free_count() < 2048 {
            self.tri_pool.flush_local(worker_id);
        }
        let t_wait = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut spin = 0u32;
        while self.geom_batch.remaining_shards.load(Ordering::Acquire) > 0 {
            spin = spin.wrapping_add(1);
            if spin < 256 {
                for _ in 0..8 {
                    core::hint::spin_loop();
                }
            } else if self.tri_pool.free_count() < 2048 {
                if !self.run_one_supertile(worker_id) {
                    for _ in 0..16 {
                        core::hint::spin_loop();
                    }
                    thread::yield_now();
                }
            } else {
                for _ in 0..16 {
                    core::hint::spin_loop();
                }
                thread::yield_now();
            }
        }
        if let Some(tw) = t_wait {
            crate::stats::PROF
                .geom_wait_shards_ns
                .fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if record_stats {
            if let Some(t0) = t_phase_a {
                crate::stats::STATS
                    .cp_vs_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        let t_phase_b = if record_stats || prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let num_buckets = NUM_BIN_BUCKETS as u32;
        loop {
            let bucket = self
                .geom_batch
                .next_bin_bucket
                .fetch_add(1, Ordering::AcqRel);
            if bucket >= num_buckets {
                break;
            }
            self.execute_one_bin_bucket(worker_id, params, bucket as usize);
            self.geom_batch
                .remaining_bin_buckets
                .fetch_sub(1, Ordering::AcqRel);
        }
        if let Some(t0) = t_phase_b {
            let dt = t0.elapsed().as_nanos() as u64;
            if record_stats {
                crate::stats::STATS
                    .cp_bin_ns
                    .fetch_add(dt, Ordering::Relaxed);
            }
            if prof_on {
                crate::stats::PROF
                    .geom_phase_b_ns
                    .fetch_add(dt, Ordering::Relaxed);
            }
        }
    }

    fn execute_one_geom_shard(&self, worker_id: usize, params: &GeomBatchParams, shard_id: usize) {
        let state = unsafe { &*self.states[params.state_slot].get() };
        let Some(ref pipe) = state.pipeline else {
            self.geom_batch.shard_bucket_masks[shard_id].store(0, Ordering::Release);
            return;
        };

        let rel_start = (shard_id as u32).saturating_mul(params.shard_tris);
        if rel_start >= params.chunk_tri_count {
            self.geom_batch.shard_bucket_masks[shard_id].store(0, Ordering::Release);
            return;
        }
        let rel_end = (rel_start + params.shard_tris).min(params.chunk_tri_count);
        let tri_start = params.chunk_tri_base + rel_start;
        let tri_end = params.chunk_tri_base + rel_end;
        let active_varyings = params.active_varyings;
        let wave_width = state.wave_width;
        let depth_clamp = params.depth_clamp;
        let neg1_to_1 = params.viewport.negative_one_to_one;
        let buckets = unsafe { &mut *self.geom_batch.shard_buckets[shard_id].get() };
        for b in buckets.iter_mut() {
            b.clear();
        }
        let mut bucket_mask = 0u32;
        let mut stat_verts = 0u64;
        let mut stat_clip_out = 0u64;
        let mut stat_cull_empty = 0u64;
        let mut stat_surv = 0u64;

        let (flat_mask, nopersp_mask) = pipe
            .fs
            .as_ref()
            .map(|fs| (fs.flat_varying_mask, fs.nopersp_varying_mask))
            .unwrap_or((0, 0));
        // Persistent per-worker initialized clip buffer (zero per-shard memset, zero UB).
        let clip_poly_ptr: *mut ClipVertex = GEOM_CLIP_POLY.with(|cell| unsafe {
            let slot = &mut *cell.get();
            let buf = slot.get_or_insert_with(|| {
                Box::new([ClipVertex::default(); vrooom_rast::MAX_CLIP_POLY_VERTS])
            });
            buf.as_mut_ptr()
        });
        let clip_poly: &mut [ClipVertex] =
            unsafe { core::slice::from_raw_parts_mut(clip_poly_ptr, vrooom_rast::MAX_CLIP_POLY_VERTS) };

        GEOM_SCRATCH.with(|cell| {
            let mut opt = cell.borrow_mut();
            let scratch = opt.get_or_insert_with(|| Box::new(GeomWorkerScratch::new()));

            if params.instanced_mode {
                // Instanced parallel shard: `chunk_tri_base/count` & `shard_tris` carry instance ranges.
                let inst_start = tri_start;
                let inst_end = tri_end;
                let vpi = params.verts_per_inst as usize;
                let tpi = params.tris_per_inst as usize;
                if vpi < 3 || tpi == 0 || inst_start >= inst_end {
                    return;
                }
                let ib_is_u16 = params.ib_type == sys::VK_INDEX_TYPE_UINT16 as u32;
                let ib_is_u8 = params.ib_type == sys::VK_INDEX_TYPE_UINT8 as u32;
                let read_vidx = |local_e: u32| -> i32 {
                    if !params.indexed {
                        return params.first_elem.wrapping_add(local_e) as i32;
                    }
                    if params.ib_ptr.is_null() {
                        return params.base_vertex;
                    }
                    let e = params.first_elem.wrapping_add(local_e);
                    let raw = if ib_is_u8 {
                        let off = e as u64;
                        if off < params.ib_size {
                            unsafe { *params.ib_ptr.add(off as usize) as u32 }
                        } else {
                            0
                        }
                    } else if ib_is_u16 {
                        let off = (e as u64) * 2;
                        if off + 2 <= params.ib_size {
                            unsafe {
                                core::ptr::read_unaligned(params.ib_ptr.add(off as usize) as *const u16)
                                    as u32
                            }
                        } else {
                            0
                        }
                    } else {
                        let off = (e as u64) * 4;
                        if off + 4 <= params.ib_size {
                            unsafe {
                                core::ptr::read_unaligned(params.ib_ptr.add(off as usize) as *const u32)
                            }
                        } else {
                            0
                        }
                    };
                    (raw as i32).wrapping_add(params.base_vertex)
                };

                let ww = (wave_width as usize).min(64);
                let max_batch = if !params.prim_restart && vpi <= ww {
                    if !pipe.vs.uses_instance_index && vpi <= ww / 2 {
                        (ww / vpi).max(1)
                    } else {
                        1
                    }
                } else {
                    0
                };

                if max_batch >= 1 {
                    // Single/multi-instance 64-lane SIMD wave batching (`vpi <= ww`): packs
                    // `max_batch` whole instances per AVX2 VS call and gathers per-vertex
                    // attributes ONCE per shard!
                    let mut base_vidxs = [0i32; 64];
                    for v in 0..vpi {
                        base_vidxs[v] = read_vidx(v as u32);
                    }
                    for bi in 0..max_batch {
                        let off = bi * vpi;
                        for v in 0..vpi {
                            scratch.vertex_indices.0[off + v] = base_vidxs[v];
                        }
                    }
                    let mut per_vertex_ready = false;
                    let mut cur_inst = inst_start;
                    while cur_inst < inst_end {
                        let batch_insts = ((inst_end - cur_inst) as usize).min(max_batch);
                        let lanes = batch_insts * vpi;
                        gather_vertex_inputs_soa_descs_multi_inst(
                            &params.vertex_bindings,
                            &params.vertex_attrs,
                            params.vertex_attr_count,
                            &params.vbs,
                            &base_vidxs[..vpi],
                            vpi,
                            batch_insts,
                            if !per_vertex_ready { max_batch } else { batch_insts },
                            params.first_instance,
                            cur_inst,
                            !per_vertex_ready,
                            pipe.vs.input_loc_mask,
                            pipe.vs.input_int_loc_mask,
                            &mut scratch.in_attrs.0,
                        );
                        per_vertex_ready = true;
                        let exec_mask = if lanes == 64 {
                            u64::MAX
                        } else {
                            (1u64 << lanes) - 1
                        };
                        let mut vs_ctx = VertexWaveContext {
                            wave_width,
                            instance_index: params.first_instance.wrapping_add(cur_inst),
                            exec_mask,
                            vertex_indices: scratch.vertex_indices.0.as_ptr(),
                            in_attrs: scratch.in_attrs.0.as_ptr(),
                            out_pos: scratch.out_pos.0.as_mut_ptr(),
                            out_attrs: scratch.out_attrs.0.as_mut_ptr(),
                            descriptors: params.desc_ptr_for_vs,
                            push_constants: state.push_constants.as_ptr(),
                            push_constants_size: state.push_constants_size,
                            base_vertex: params.base_vertex,
                            base_instance: params.first_instance,
                            draw_index: params.draw_index,
                            out_point_size: scratch.out_point_size.0.as_mut_ptr(),
                            out_clip_dist: scratch.out_clip_dist.0.as_mut_ptr(),
                            out_cull_dist: scratch.out_cull_dist.0.as_mut_ptr(),
                            view_index: state.view_index,
                        };
                        unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                        stat_verts += lanes as u64;

                        if !params.kill_after_vs {
                            pretransform_wave_soa(
                                &scratch.out_pos.0,
                                lanes,
                                &params.viewport,
                                depth_clamp,
                                neg1_to_1,
                                &mut scratch.pre_wave,
                            );
                            for bi in 0..batch_insts {
                                let base_l = bi * vpi;
                                for t in 0..tpi {
                                    let (l0, l1, l2) = if params.is_strip {
                                        let a = base_l + t;
                                        let b = base_l + t + 1;
                                        let c = base_l + t + 2;
                                        if (t & 1) == 0 {
                                            if params.provoking_vertex_last { (c, a, b) } else { (a, b, c) }
                                        } else if params.provoking_vertex_last {
                                            (c, b, a)
                                        } else {
                                            (a, c, b)
                                        }
                                    } else {
                                        let a = base_l + t * 3;
                                        if params.provoking_vertex_last {
                                            (a + 2, a, a + 1)
                                        } else {
                                            (a, a + 1, a + 2)
                                        }
                                    };
                                    let oc0 = scratch.pre_wave.oc[l0];
                                    let oc1 = scratch.pre_wave.oc[l1];
                                    let oc2 = scratch.pre_wave.oc[l2];
                                    if (oc0 & oc1 & oc2) != 0 {
                                        stat_clip_out += 1;
                                        continue;
                                    }
                                    if (oc0 | oc1 | oc2) == 0 {
                                        let Some(pre) = precheck_triangle_from_wave(
                                            &scratch.pre_wave,
                                            l0,
                                            l1,
                                            l2,
                                            params.clip_rect,
                                            params.cull_mode,
                                            params.front_face,
                                        ) else {
                                            stat_cull_empty += 1;
                                            continue;
                                        };
                                        let rast_opts = RasterOptions {
                                            depth_clamp,
                                            depth_bias_enable: params.depth_bias_enable,
                                            depth_bias_constant: params.depth_bias_constant,
                                            depth_bias_slope: params.depth_bias_slope,
                                            depth_bias_clamp: params.depth_bias_clamp,
                                            depth_res_r: params.depth_res_r,
                                            prim_id: t as u32,
                                            layer: 0,
                                            viewport_index: 0,
                                        };
                                        let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                        unsafe {
                                            self.tri_pool.get_mut(tri_idx).fill_from_prechecked_soa(
                                                &pre,
                                                &scratch.out_attrs.0,
                                                l0,
                                                l1,
                                                l2,
                                                active_varyings,
                                                &params.viewport,
                                                &rast_opts,
                                            );
                                        }
                                        self.emit_tri_to_shard_buckets(
                                            worker_id,
                                            tri_idx,
                                            params.clip_rect,
                                            params.kill_after_setup,
                                            buckets,
                                            &mut bucket_mask,
                                        );
                                        stat_surv += 1;
                                    } else {
                                        let p0 = [
                                            scratch.out_pos.0[l0],
                                            scratch.out_pos.0[64 + l0],
                                            scratch.out_pos.0[128 + l0],
                                            scratch.out_pos.0[192 + l0],
                                        ];
                                        let p1 = [
                                            scratch.out_pos.0[l1],
                                            scratch.out_pos.0[64 + l1],
                                            scratch.out_pos.0[128 + l1],
                                            scratch.out_pos.0[192 + l1],
                                        ];
                                        let p2 = [
                                            scratch.out_pos.0[l2],
                                            scratch.out_pos.0[64 + l2],
                                            scratch.out_pos.0[128 + l2],
                                            scratch.out_pos.0[192 + l2],
                                        ];
                                        let rast_opts = RasterOptions {
                                            depth_clamp,
                                            depth_bias_enable: params.depth_bias_enable,
                                            depth_bias_constant: params.depth_bias_constant,
                                            depth_bias_slope: params.depth_bias_slope,
                                            depth_bias_clamp: params.depth_bias_clamp,
                                            depth_res_r: params.depth_res_r,
                                            prim_id: t as u32,
                                            layer: 0,
                                            viewport_index: 0,
                                        };
                                        let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                                        let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                                        let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                                        for c in 0..active_varyings {
                                            c0.varyings[c] = scratch.out_attrs.0[c * 64 + l0];
                                            c1.varyings[c] = scratch.out_attrs.0[c * 64 + l1];
                                            c2.varyings[c] = scratch.out_attrs.0[c * 64 + l2];
                                        }
                                        let poly_n = clip_triangle_vulkan_guard_band(
                                            &c0,
                                            &c1,
                                            &c2,
                                            active_varyings,
                                            depth_clamp,
                                            neg1_to_1,
                                            0,
                                            0,
                                            flat_mask,
                                            nopersp_mask,
                                            clip_poly,
                                        );
                                        if poly_n < 3 {
                                            stat_clip_out += 1;
                                        } else {
                                            for fi in 1..poly_n - 1 {
                                                let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                                let survived = unsafe {
                                                    self.tri_pool.get_mut(tri_idx).build_with_opts(
                                                        &clip_poly[0],
                                                        &clip_poly[fi],
                                                        &clip_poly[fi + 1],
                                                        &params.viewport,
                                                        params.clip_rect,
                                                        params.cull_mode,
                                                        params.front_face,
                                                        active_varyings,
                                                        &rast_opts,
                                                    )
                                                };
                                                if survived {
                                                    self.emit_tri_to_shard_buckets(
                                                        worker_id,
                                                        tri_idx,
                                                        params.clip_rect,
                                                        params.kill_after_setup,
                                                        buckets,
                                                        &mut bucket_mask,
                                                    );
                                                    stat_surv += 1;
                                                } else {
                                                    self.tri_pool.free_local(worker_id, tri_idx);
                                                    stat_cull_empty += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        cur_inst += batch_insts as u32;
                    }
                    return;
                }

                // General per-instance parallel path (`vpi > ww`): uses 2-vertex wave overlap
                // for strips so varying copies are completely skipped for clipped/culled tris!
                let strip_step = ww.saturating_sub(2).max(1) as u32;
                let list_step = ((ww / 3).max(1) * 3) as u32;
                for inst_off in inst_start..inst_end {
                    let instance_idx = params.first_instance.wrapping_add(inst_off);
                    let mut local_v = 0u32;
                    let total_v = params.verts_per_inst;
                    while local_v + 3 <= total_v {
                        let lanes = if params.is_strip {
                            ((total_v - local_v) as usize).min(ww)
                        } else {
                            ((total_v - local_v) as usize).min(list_step as usize)
                        };
                        for l in 0..lanes {
                            scratch.vertex_indices.0[l] = read_vidx(local_v + l as u32);
                        }
                        let exec_mask = if lanes == 64 {
                            u64::MAX
                        } else {
                            (1u64 << lanes) - 1
                        };
                        gather_vertex_inputs_soa_descs(
                            &params.vertex_bindings,
                            &params.vertex_attrs,
                            params.vertex_attr_count,
                            &params.vbs,
                            &scratch.vertex_indices.0,
                            lanes,
                            params.first_instance,
                            inst_off,
                            pipe.vs.input_loc_mask,
                            pipe.vs.input_int_loc_mask,
                            &mut scratch.in_attrs.0,
                        );
                        let mut vs_ctx = VertexWaveContext {
                            wave_width,
                            instance_index: instance_idx,
                            exec_mask,
                            vertex_indices: scratch.vertex_indices.0.as_ptr(),
                            in_attrs: scratch.in_attrs.0.as_ptr(),
                            out_pos: scratch.out_pos.0.as_mut_ptr(),
                            out_attrs: scratch.out_attrs.0.as_mut_ptr(),
                            descriptors: params.desc_ptr_for_vs,
                            push_constants: state.push_constants.as_ptr(),
                            push_constants_size: state.push_constants_size,
                            base_vertex: params.base_vertex,
                            base_instance: params.first_instance,
                            draw_index: params.draw_index,
                            out_point_size: scratch.out_point_size.0.as_mut_ptr(),
                            out_clip_dist: scratch.out_clip_dist.0.as_mut_ptr(),
                            out_cull_dist: scratch.out_cull_dist.0.as_mut_ptr(),
                            view_index: state.view_index,
                        };
                        unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                        stat_verts += lanes as u64;

                        if !params.kill_after_vs {
                            pretransform_wave_soa(
                                &scratch.out_pos.0,
                                lanes,
                                &params.viewport,
                                depth_clamp,
                                neg1_to_1,
                                &mut scratch.pre_wave,
                            );
                            let batch_tris = if params.is_strip {
                                lanes - 2
                            } else {
                                lanes / 3
                            };
                            let base_t = if params.is_strip { local_v } else { local_v / 3 };
                            for ti in 0..batch_tris {
                                let t_idx = base_t + ti as u32;
                                let (l0, l1, l2) = if params.is_strip {
                                    let a = ti;
                                    let b = ti + 1;
                                    let c = ti + 2;
                                    if (t_idx & 1) == 0 {
                                        if params.provoking_vertex_last { (c, a, b) } else { (a, b, c) }
                                    } else if params.provoking_vertex_last {
                                        (c, b, a)
                                    } else {
                                        (a, c, b)
                                    }
                                } else {
                                    let b = ti * 3;
                                    if params.provoking_vertex_last {
                                        (b + 2, b, b + 1)
                                    } else {
                                        (b, b + 1, b + 2)
                                    }
                                };
                                let oc0 = scratch.pre_wave.oc[l0];
                                let oc1 = scratch.pre_wave.oc[l1];
                                let oc2 = scratch.pre_wave.oc[l2];
                                if (oc0 & oc1 & oc2) != 0 {
                                    stat_clip_out += 1;
                                    continue;
                                }
                                if (oc0 | oc1 | oc2) == 0 {
                                    let Some(pre) = precheck_triangle_from_wave(
                                        &scratch.pre_wave,
                                        l0,
                                        l1,
                                        l2,
                                        params.clip_rect,
                                        params.cull_mode,
                                        params.front_face,
                                    ) else {
                                        stat_cull_empty += 1;
                                        continue;
                                    };
                                    let rast_opts = RasterOptions {
                                        depth_clamp,
                                        depth_bias_enable: params.depth_bias_enable,
                                        depth_bias_constant: params.depth_bias_constant,
                                        depth_bias_slope: params.depth_bias_slope,
                                        depth_bias_clamp: params.depth_bias_clamp,
                                        depth_res_r: params.depth_res_r,
                                        prim_id: t_idx,
                                        layer: 0,
                                        viewport_index: 0,
                                    };
                                    let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                    unsafe {
                                        self.tri_pool.get_mut(tri_idx).fill_from_prechecked_soa(
                                            &pre,
                                            &scratch.out_attrs.0,
                                            l0,
                                            l1,
                                            l2,
                                            active_varyings,
                                            &params.viewport,
                                            &rast_opts,
                                        );
                                    }
                                    self.emit_tri_to_shard_buckets(
                                        worker_id,
                                        tri_idx,
                                        params.clip_rect,
                                        params.kill_after_setup,
                                        buckets,
                                        &mut bucket_mask,
                                    );
                                    stat_surv += 1;
                                } else {
                                    let p0 = [
                                        scratch.out_pos.0[l0],
                                        scratch.out_pos.0[64 + l0],
                                        scratch.out_pos.0[128 + l0],
                                        scratch.out_pos.0[192 + l0],
                                    ];
                                    let p1 = [
                                        scratch.out_pos.0[l1],
                                        scratch.out_pos.0[64 + l1],
                                        scratch.out_pos.0[128 + l1],
                                        scratch.out_pos.0[192 + l1],
                                    ];
                                    let p2 = [
                                        scratch.out_pos.0[l2],
                                        scratch.out_pos.0[64 + l2],
                                        scratch.out_pos.0[128 + l2],
                                        scratch.out_pos.0[192 + l2],
                                    ];
                                    let rast_opts = RasterOptions {
                                        depth_clamp,
                                        depth_bias_enable: params.depth_bias_enable,
                                        depth_bias_constant: params.depth_bias_constant,
                                        depth_bias_slope: params.depth_bias_slope,
                                        depth_bias_clamp: params.depth_bias_clamp,
                                        depth_res_r: params.depth_res_r,
                                        prim_id: t_idx,
                                        layer: 0,
                                        viewport_index: 0,
                                    };
                                    let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                                    let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                                    let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                                    for c in 0..active_varyings {
                                        c0.varyings[c] = scratch.out_attrs.0[c * 64 + l0];
                                        c1.varyings[c] = scratch.out_attrs.0[c * 64 + l1];
                                        c2.varyings[c] = scratch.out_attrs.0[c * 64 + l2];
                                    }
                                    let poly_n = clip_triangle_vulkan_guard_band(
                                        &c0, &c1, &c2, active_varyings, depth_clamp, neg1_to_1, 0,
                                        0, flat_mask, nopersp_mask, clip_poly,
                                    );
                                    if poly_n < 3 {
                                        stat_clip_out += 1;
                                    } else {
                                        for fi in 1..poly_n - 1 {
                                            let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                            let survived = unsafe {
                                                self.tri_pool.get_mut(tri_idx).build_with_opts(
                                                    &clip_poly[0],
                                                    &clip_poly[fi],
                                                    &clip_poly[fi + 1],
                                                    &params.viewport,
                                                    params.clip_rect,
                                                    params.cull_mode,
                                                    params.front_face,
                                                    active_varyings,
                                                    &rast_opts,
                                                )
                                            };
                                            if survived {
                                                self.emit_tri_to_shard_buckets(
                                                    worker_id,
                                                    tri_idx,
                                                    params.clip_rect,
                                                    params.kill_after_setup,
                                                    buckets,
                                                    &mut bucket_mask,
                                                );
                                                stat_surv += 1;
                                            } else {
                                                self.tri_pool.free_local(worker_id, tri_idx);
                                                stat_cull_empty += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if params.is_strip {
                            if lanes < ww {
                                break;
                            }
                            local_v += strip_step;
                        } else {
                            local_v += lanes as u32;
                        }
                    }
                }
                return;
            }

            if params.indexed && !params.is_strip {
                // Indexed TRIANGLE_LIST with per-worker 2048-entry PostTransformCache!
                let ib_is_u16 = params.ib_type == sys::VK_INDEX_TYPE_UINT16 as u32;
                let ib_is_u8 = params.ib_type == sys::VK_INDEX_TYPE_UINT8 as u32;
                let read_raw_idx = |elem_idx: u32| -> Option<(u32, bool)> {
                    if params.ib_ptr.is_null() {
                        return None;
                    }
                    if ib_is_u8 {
                        let off = elem_idx as u64;
                        if off >= params.ib_size {
                            return None;
                        }
                        let v = unsafe { *params.ib_ptr.add(off as usize) };
                        Some((v as u32, params.prim_restart && v == u8::MAX))
                    } else if ib_is_u16 {
                        let off = (elem_idx as u64) * 2;
                        if off + 2 > params.ib_size {
                            return None;
                        }
                        let v = unsafe {
                            core::ptr::read_unaligned(params.ib_ptr.add(off as usize) as *const u16)
                        };
                        Some((v as u32, params.prim_restart && v == u16::MAX))
                    } else {
                        let off = (elem_idx as u64) * 4;
                        if off + 4 > params.ib_size {
                            return None;
                        }
                        let v = unsafe {
                            core::ptr::read_unaligned(params.ib_ptr.add(off as usize) as *const u32)
                        };
                        Some((v, params.prim_restart && v == u32::MAX))
                    }
                };

                let inst_gen = scratch.begin_shard_cache();
                let mut elem_cursor = params.first_elem + tri_start * 3;
                let elem_limit = params.first_elem + tri_end * 3;
                let mut cur_prim_id = tri_start;
                let max_misses = (wave_width as usize).min(64);
                let mut chunk_tris = [(0u16, 0u16, 0u16, 0u32); 256];
                let mut miss_slots = [0u16; 64];

                while elem_cursor + 3 <= elem_limit {
                    let cur_pin = scratch.next_pin();
                    let mut chunk_tri_count = 0usize;
                    let mut miss_count = 0usize;

                    while elem_cursor + 3 <= elem_limit && chunk_tri_count < 256 {
                        let (Some((r0, rst0)), Some((r1, rst1)), Some((r2, rst2))) = (
                            read_raw_idx(elem_cursor),
                            read_raw_idx(elem_cursor + 1),
                            read_raw_idx(elem_cursor + 2),
                        ) else {
                            elem_cursor = elem_limit;
                            break;
                        };
                        if rst0 || rst1 || rst2 {
                            elem_cursor += 3;
                            cur_prim_id = cur_prim_id.wrapping_add(1);
                            continue;
                        }
                        let v0 = (r0 as i32).wrapping_add(params.base_vertex);
                        let v1 = (r1 as i32).wrapping_add(params.base_vertex);
                        let v2 = (r2 as i32).wrapping_add(params.base_vertex);
                        let s0 = (v0 as usize) & GEOM_CACHE_MASK;
                        let s1 = (v1 as usize) & GEOM_CACHE_MASK;
                        let s2 = (v2 as usize) & GEOM_CACHE_MASK;

                        if (s0 == s1 && v0 != v1)
                            || (s0 == s2 && v0 != v2)
                            || (s1 == s2 && v1 != v2)
                        {
                            // Rare hash collision inside one triangle: fall back to direct 3-vert VS.
                            if chunk_tri_count > 0 {
                                break;
                            }
                            let verts = [v0, v1, v2];
                            scratch.vertex_indices.0[0] = v0;
                            scratch.vertex_indices.0[1] = v1;
                            scratch.vertex_indices.0[2] = v2;
                            gather_vertex_inputs_soa_descs(
                                &params.vertex_bindings,
                                &params.vertex_attrs,
                                params.vertex_attr_count,
                                &params.vbs,
                                &scratch.vertex_indices.0,
                                3,
                                params.first_instance,
                                params.inst_offset,
                                pipe.vs.input_loc_mask,
                                pipe.vs.input_int_loc_mask,
                                &mut scratch.in_attrs.0,
                            );
                            let mut vs_ctx = VertexWaveContext {
                                wave_width,
                                instance_index: params.first_instance.wrapping_add(params.inst_offset),
                                exec_mask: 0b111,
                                vertex_indices: scratch.vertex_indices.0.as_ptr(),
                                in_attrs: scratch.in_attrs.0.as_ptr(),
                                out_pos: scratch.out_pos.0.as_mut_ptr(),
                                out_attrs: scratch.out_attrs.0.as_mut_ptr(),
                                descriptors: params.desc_ptr_for_vs,
                                push_constants: state.push_constants.as_ptr(),
                                push_constants_size: state.push_constants_size,
                                base_vertex: params.base_vertex,
                                base_instance: params.first_instance,
                                draw_index: params.draw_index,
                                out_point_size: scratch.out_point_size.0.as_mut_ptr(),
                                out_clip_dist: scratch.out_clip_dist.0.as_mut_ptr(),
                                out_cull_dist: scratch.out_cull_dist.0.as_mut_ptr(),
                                view_index: state.view_index,
                            };
                            unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                            stat_verts += 3;
                            let pid = cur_prim_id;
                            cur_prim_id = cur_prim_id.wrapping_add(1);
                            elem_cursor += 3;
                            let _ = verts;
                            if params.kill_after_vs {
                                continue;
                            }
                            let mut cvs = [ClipVertex::default(); 3];
                            for k in 0..3 {
                                cvs[k].pos = [
                                    scratch.out_pos.0[k],
                                    scratch.out_pos.0[64 + k],
                                    scratch.out_pos.0[128 + k],
                                    scratch.out_pos.0[192 + k],
                                ];
                                for c in 0..active_varyings {
                                    cvs[k].varyings[c] = scratch.out_attrs.0[c * 64 + k];
                                }
                            }
                            let (a, b, c_idx) = if params.provoking_vertex_last {
                                (2, 0, 1)
                            } else {
                                (0, 1, 2)
                            };
                            let rast_opts = RasterOptions {
                                depth_clamp,
                                depth_bias_enable: params.depth_bias_enable,
                                depth_bias_constant: params.depth_bias_constant,
                                depth_bias_slope: params.depth_bias_slope,
                                depth_bias_clamp: params.depth_bias_clamp,
                                depth_res_r: params.depth_res_r,
                                prim_id: pid,
                                layer: 0,
                                viewport_index: 0,
                            };
                            let poly_n = clip_triangle_vulkan_guard_band(
                                &cvs[a],
                                &cvs[b],
                                &cvs[c_idx],
                                active_varyings,
                                depth_clamp,
                                neg1_to_1,
                                0,
                                0,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                            );
                            if poly_n < 3 {
                                stat_clip_out += 1;
                            } else {
                                for fi in 1..poly_n - 1 {
                                    let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                    let survived = unsafe {
                                        self.tri_pool.get_mut(tri_idx).build_with_opts(
                                            &clip_poly[0],
                                            &clip_poly[fi],
                                            &clip_poly[fi + 1],
                                            &params.viewport,
                                            params.clip_rect,
                                            params.cull_mode,
                                            params.front_face,
                                            active_varyings,
                                            &rast_opts,
                                        )
                                    };
                                    if survived {
                                        self.emit_tri_to_shard_buckets(
                                            worker_id,
                                            tri_idx,
                                            params.clip_rect,
                                            params.kill_after_setup,
                                            buckets,
                                            &mut bucket_mask,
                                        );
                                        stat_surv += 1;
                                    } else {
                                        self.tri_pool.free_local(worker_id, tri_idx);
                                        stat_cull_empty += 1;
                                    }
                                }
                            }
                            continue;
                        }

                        let tri_verts = [(v0, s0), (v1, s1), (v2, s2)];
                        let mut needed = 0usize;
                        let mut conflict = false;
                        for (idx_k, &(vk, sk)) in tri_verts.iter().enumerate() {
                            if (0..idx_k).any(|j| tri_verts[j].0 == vk) {
                                continue;
                            }
                            if scratch.vc_tag_gen[sk] == inst_gen && scratch.vc_tag_vidx[sk] == vk {
                                continue;
                            }
                            if scratch.vc_pin_gen[sk] == cur_pin {
                                conflict = true;
                                break;
                            }
                            needed += 1;
                        }
                        if conflict || miss_count + needed > max_misses {
                            break;
                        }
                        for &(vk, sk) in &tri_verts {
                            if scratch.vc_tag_gen[sk] == inst_gen && scratch.vc_tag_vidx[sk] == vk {
                                scratch.vc_pin_gen[sk] = cur_pin;
                            } else {
                                scratch.vc_tag_gen[sk] = inst_gen;
                                scratch.vc_tag_vidx[sk] = vk;
                                scratch.vc_pin_gen[sk] = cur_pin;
                                scratch.vertex_indices.0[miss_count] = vk;
                                miss_slots[miss_count] = sk as u16;
                                miss_count += 1;
                            }
                        }
                        chunk_tris[chunk_tri_count] = if params.provoking_vertex_last {
                            (s2 as u16, s0 as u16, s1 as u16, cur_prim_id)
                        } else {
                            (s0 as u16, s1 as u16, s2 as u16, cur_prim_id)
                        };
                        chunk_tri_count += 1;
                        cur_prim_id = cur_prim_id.wrapping_add(1);
                        elem_cursor += 3;
                    }

                    if miss_count > 0 {
                        let exec_mask = if miss_count == 64 {
                            u64::MAX
                        } else {
                            (1u64 << miss_count) - 1
                        };
                        gather_vertex_inputs_soa_descs(
                            &params.vertex_bindings,
                            &params.vertex_attrs,
                            params.vertex_attr_count,
                            &params.vbs,
                            &scratch.vertex_indices.0,
                            miss_count,
                            params.first_instance,
                            params.inst_offset,
                            pipe.vs.input_loc_mask,
                            pipe.vs.input_int_loc_mask,
                            &mut scratch.in_attrs.0,
                        );
                        let mut vs_ctx = VertexWaveContext {
                            wave_width,
                            instance_index: params.first_instance.wrapping_add(params.inst_offset),
                            exec_mask,
                            vertex_indices: scratch.vertex_indices.0.as_ptr(),
                            in_attrs: scratch.in_attrs.0.as_ptr(),
                            out_pos: scratch.out_pos.0.as_mut_ptr(),
                            out_attrs: scratch.out_attrs.0.as_mut_ptr(),
                            descriptors: params.desc_ptr_for_vs,
                            push_constants: state.push_constants.as_ptr(),
                            push_constants_size: state.push_constants_size,
                            base_vertex: params.base_vertex,
                            base_instance: params.first_instance,
                            draw_index: params.draw_index,
                            out_point_size: scratch.out_point_size.0.as_mut_ptr(),
                            out_clip_dist: scratch.out_clip_dist.0.as_mut_ptr(),
                            out_cull_dist: scratch.out_cull_dist.0.as_mut_ptr(),
                            view_index: state.view_index,
                        };
                        unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                        stat_verts += miss_count as u64;
                        for l in 0..miss_count {
                            let s = miss_slots[l] as usize;
                            let p = [
                                scratch.out_pos.0[l],
                                scratch.out_pos.0[64 + l],
                                scratch.out_pos.0[128 + l],
                                scratch.out_pos.0[192 + l],
                            ];
                            scratch.vc_pos[s] = p;
                            scratch.vc_outcode[s] = clip_outcode_opts(p, depth_clamp, neg1_to_1);
                            let dst_v = &mut scratch.vc_varyings[s];
                            for c in 0..active_varyings {
                                dst_v[c] = scratch.out_attrs.0[c * 64 + l];
                            }
                        }
                    }

                    if params.kill_after_vs {
                        continue;
                    }

                    for ti in 0..chunk_tri_count {
                        let (s0_u, s1_u, s2_u, pid) = chunk_tris[ti];
                        let (s0, s1, s2) = (s0_u as usize, s1_u as usize, s2_u as usize);
                        let oc0 = scratch.vc_outcode[s0];
                        let oc1 = scratch.vc_outcode[s1];
                        let oc2 = scratch.vc_outcode[s2];
                        if (oc0 & oc1 & oc2) != 0 {
                            stat_clip_out += 1;
                            continue;
                        }
                        let p0 = scratch.vc_pos[s0];
                        let p1 = scratch.vc_pos[s1];
                        let p2 = scratch.vc_pos[s2];
                        let rast_opts = RasterOptions {
                            depth_clamp,
                            depth_bias_enable: params.depth_bias_enable,
                            depth_bias_constant: params.depth_bias_constant,
                            depth_bias_slope: params.depth_bias_slope,
                            depth_bias_clamp: params.depth_bias_clamp,
                            depth_res_r: params.depth_res_r,
                            prim_id: pid,
                            layer: 0,
                            viewport_index: 0,
                        };
                        if (oc0 | oc1 | oc2) == 0 {
                            let Some(pre) = precheck_triangle(
                                p0,
                                p1,
                                p2,
                                &params.viewport,
                                params.clip_rect,
                                params.cull_mode,
                                params.front_face,
                            ) else {
                                stat_cull_empty += 1;
                                continue;
                            };
                            let tri_idx = self.alloc_tri_slot_worker(worker_id);
                            unsafe {
                                self.tri_pool.get_mut(tri_idx).fill_from_prechecked(
                                    &pre,
                                    &scratch.vc_varyings[s0][..active_varyings],
                                    &scratch.vc_varyings[s1][..active_varyings],
                                    &scratch.vc_varyings[s2][..active_varyings],
                                    &params.viewport,
                                    &rast_opts,
                                );
                            }
                            self.emit_tri_to_shard_buckets(
                                worker_id,
                                tri_idx,
                                params.clip_rect,
                                params.kill_after_setup,
                                buckets,
                                &mut bucket_mask,
                            );
                            stat_surv += 1;
                        } else {
                            let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                            let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                            let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                            c0.varyings[..active_varyings]
                                .copy_from_slice(&scratch.vc_varyings[s0][..active_varyings]);
                            c1.varyings[..active_varyings]
                                .copy_from_slice(&scratch.vc_varyings[s1][..active_varyings]);
                            c2.varyings[..active_varyings]
                                .copy_from_slice(&scratch.vc_varyings[s2][..active_varyings]);
                            let poly_n = clip_triangle_vulkan_guard_band(
                                &c0,
                                &c1,
                                &c2,
                                active_varyings,
                                depth_clamp,
                                neg1_to_1,
                                0,
                                0,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                            );
                            if poly_n < 3 {
                                stat_clip_out += 1;
                            } else {
                                for fi in 1..poly_n - 1 {
                                    let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                    let survived = unsafe {
                                        self.tri_pool.get_mut(tri_idx).build_with_opts(
                                            &clip_poly[0],
                                            &clip_poly[fi],
                                            &clip_poly[fi + 1],
                                            &params.viewport,
                                            params.clip_rect,
                                            params.cull_mode,
                                            params.front_face,
                                            active_varyings,
                                            &rast_opts,
                                        )
                                    };
                                    if survived {
                                        self.emit_tri_to_shard_buckets(
                                            worker_id,
                                            tri_idx,
                                            params.clip_rect,
                                            params.kill_after_setup,
                                            buckets,
                                            &mut bucket_mask,
                                        );
                                        stat_surv += 1;
                                    } else {
                                        self.tri_pool.free_local(worker_id, tri_idx);
                                        stat_cull_empty += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            } else if params.is_strip {
                // Non-indexed or indexed (no prim-restart) TRIANGLE_STRIP shard:
                // elements [first_elem + tri_start .. first_elem + tri_end + 2)
                // Uses 2-vertex wave overlap + AVX2 `pretransform_wave_soa` + zero-copy SOA setup!
                let v_start = params.first_elem + tri_start;
                let v_total = (tri_end - tri_start) + 2;
                let max_lanes = (wave_width as usize).min(64);
                let strip_step = max_lanes.saturating_sub(2).max(1) as u32;
                let ib_is_u16 = params.ib_type == sys::VK_INDEX_TYPE_UINT16 as u32;
                let ib_is_u8 = params.ib_type == sys::VK_INDEX_TYPE_UINT8 as u32;
                let mut local_v = 0u32;

                while local_v + 3 <= v_total {
                    let lanes = ((v_total - local_v) as usize).min(max_lanes);
                    if params.indexed {
                        for l in 0..lanes {
                            let e = v_start + local_v + l as u32;
                            let raw = if params.ib_ptr.is_null() {
                                0u32
                            } else if ib_is_u16 {
                                let off = (e as u64) * 2;
                                if off + 2 <= params.ib_size {
                                    unsafe {
                                        core::ptr::read_unaligned(
                                            params.ib_ptr.add(off as usize) as *const u16,
                                        ) as u32
                                    }
                                } else {
                                    0
                                }
                            } else if ib_is_u8 {
                                let off = e as u64;
                                if off < params.ib_size {
                                    unsafe { *params.ib_ptr.add(off as usize) as u32 }
                                } else {
                                    0
                                }
                            } else {
                                let off = (e as u64) * 4;
                                if off + 4 <= params.ib_size {
                                    unsafe {
                                        core::ptr::read_unaligned(
                                            params.ib_ptr.add(off as usize) as *const u32,
                                        )
                                    }
                                } else {
                                    0
                                }
                            };
                            scratch.vertex_indices.0[l] =
                                (raw as i32).wrapping_add(params.base_vertex);
                        }
                    } else {
                        for l in 0..lanes {
                            scratch.vertex_indices.0[l] = (v_start + local_v + l as u32) as i32;
                        }
                    }
                    let exec_mask = if lanes == 64 {
                        u64::MAX
                    } else {
                        (1u64 << lanes) - 1
                    };
                    gather_vertex_inputs_soa_descs(
                        &params.vertex_bindings,
                        &params.vertex_attrs,
                        params.vertex_attr_count,
                        &params.vbs,
                        &scratch.vertex_indices.0,
                        lanes,
                        params.first_instance,
                        params.inst_offset,
                        pipe.vs.input_loc_mask,
                        pipe.vs.input_int_loc_mask,
                        &mut scratch.in_attrs.0,
                    );
                    let mut vs_ctx = VertexWaveContext {
                        wave_width,
                        instance_index: params.first_instance.wrapping_add(params.inst_offset),
                        exec_mask,
                        vertex_indices: scratch.vertex_indices.0.as_ptr(),
                        in_attrs: scratch.in_attrs.0.as_ptr(),
                        out_pos: scratch.out_pos.0.as_mut_ptr(),
                        out_attrs: scratch.out_attrs.0.as_mut_ptr(),
                        descriptors: params.desc_ptr_for_vs,
                        push_constants: state.push_constants.as_ptr(),
                        push_constants_size: state.push_constants_size,
                        base_vertex: params.base_vertex,
                        base_instance: params.first_instance,
                        draw_index: params.draw_index,
                        out_point_size: scratch.out_point_size.0.as_mut_ptr(),
                        out_clip_dist: scratch.out_clip_dist.0.as_mut_ptr(),
                        out_cull_dist: scratch.out_cull_dist.0.as_mut_ptr(),
                        view_index: state.view_index,
                    };
                    unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                    stat_verts += lanes as u64;

                    if !params.kill_after_vs {
                        pretransform_wave_soa(
                            &scratch.out_pos.0,
                            lanes,
                            &params.viewport,
                            depth_clamp,
                            neg1_to_1,
                            &mut scratch.pre_wave,
                        );
                        let batch_tris = lanes - 2;
                        for ti in 0..batch_tris {
                            let k_global = tri_start + local_v + ti as u32;
                            let a = ti;
                            let b = ti + 1;
                            let c = ti + 2;
                            let (l0, l1, l2) = if (k_global & 1) == 0 {
                                if params.provoking_vertex_last { (c, a, b) } else { (a, b, c) }
                            } else if params.provoking_vertex_last {
                                (c, b, a)
                            } else {
                                (a, c, b)
                            };
                            let oc0 = scratch.pre_wave.oc[l0];
                            let oc1 = scratch.pre_wave.oc[l1];
                            let oc2 = scratch.pre_wave.oc[l2];
                            if (oc0 & oc1 & oc2) != 0 {
                                stat_clip_out += 1;
                                continue;
                            }
                            if (oc0 | oc1 | oc2) == 0 {
                                let Some(pre) = precheck_triangle_from_wave(
                                    &scratch.pre_wave,
                                    l0,
                                    l1,
                                    l2,
                                    params.clip_rect,
                                    params.cull_mode,
                                    params.front_face,
                                ) else {
                                    stat_cull_empty += 1;
                                    continue;
                                };
                                let rast_opts = RasterOptions {
                                    depth_clamp,
                                    depth_bias_enable: params.depth_bias_enable,
                                    depth_bias_constant: params.depth_bias_constant,
                                    depth_bias_slope: params.depth_bias_slope,
                                    depth_bias_clamp: params.depth_bias_clamp,
                                    depth_res_r: params.depth_res_r,
                                    prim_id: k_global,
                                    layer: 0,
                                    viewport_index: 0,
                                };
                                let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                unsafe {
                                    self.tri_pool.get_mut(tri_idx).fill_from_prechecked_soa(
                                        &pre,
                                        &scratch.out_attrs.0,
                                        l0,
                                        l1,
                                        l2,
                                        active_varyings,
                                        &params.viewport,
                                        &rast_opts,
                                    );
                                }
                                self.emit_tri_to_shard_buckets(
                                    worker_id,
                                    tri_idx,
                                    params.clip_rect,
                                    params.kill_after_setup,
                                    buckets,
                                    &mut bucket_mask,
                                );
                                stat_surv += 1;
                            } else {
                                let p0 = [
                                    scratch.out_pos.0[l0],
                                    scratch.out_pos.0[64 + l0],
                                    scratch.out_pos.0[128 + l0],
                                    scratch.out_pos.0[192 + l0],
                                ];
                                let p1 = [
                                    scratch.out_pos.0[l1],
                                    scratch.out_pos.0[64 + l1],
                                    scratch.out_pos.0[128 + l1],
                                    scratch.out_pos.0[192 + l1],
                                ];
                                let p2 = [
                                    scratch.out_pos.0[l2],
                                    scratch.out_pos.0[64 + l2],
                                    scratch.out_pos.0[128 + l2],
                                    scratch.out_pos.0[192 + l2],
                                ];
                                let rast_opts = RasterOptions {
                                    depth_clamp,
                                    depth_bias_enable: params.depth_bias_enable,
                                    depth_bias_constant: params.depth_bias_constant,
                                    depth_bias_slope: params.depth_bias_slope,
                                    depth_bias_clamp: params.depth_bias_clamp,
                                    depth_res_r: params.depth_res_r,
                                    prim_id: k_global,
                                    layer: 0,
                                    viewport_index: 0,
                                };
                                let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                                let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                                let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                                for c in 0..active_varyings {
                                    c0.varyings[c] = scratch.out_attrs.0[c * 64 + l0];
                                    c1.varyings[c] = scratch.out_attrs.0[c * 64 + l1];
                                    c2.varyings[c] = scratch.out_attrs.0[c * 64 + l2];
                                }
                                let poly_n = clip_triangle_vulkan_guard_band(
                                    &c0,
                                    &c1,
                                    &c2,
                                    active_varyings,
                                    depth_clamp,
                                    neg1_to_1,
                                    0,
                                    0,
                                    flat_mask,
                                    nopersp_mask,
                                    clip_poly,
                                );
                                if poly_n < 3 {
                                    stat_clip_out += 1;
                                } else {
                                    for fi in 1..poly_n - 1 {
                                        let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                        let survived = unsafe {
                                            self.tri_pool.get_mut(tri_idx).build_with_opts(
                                                &clip_poly[0],
                                                &clip_poly[fi],
                                                &clip_poly[fi + 1],
                                                &params.viewport,
                                                params.clip_rect,
                                                params.cull_mode,
                                                params.front_face,
                                                active_varyings,
                                                &rast_opts,
                                            )
                                        };
                                        if survived {
                                            self.emit_tri_to_shard_buckets(
                                                worker_id,
                                                tri_idx,
                                                params.clip_rect,
                                                params.kill_after_setup,
                                                buckets,
                                                &mut bucket_mask,
                                            );
                                            stat_surv += 1;
                                        } else {
                                            self.tri_pool.free_local(worker_id, tri_idx);
                                            stat_cull_empty += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if lanes < max_lanes {
                        break;
                    }
                    local_v += strip_step;
                }
            } else {
                // Non-indexed TRIANGLE_LIST shard: triangles [tri_start .. tri_end) in waves of <= 21 tris (63 verts)
                let max_tris_per_wave = ((wave_width as usize).min(64) / 3).max(1);
                let mut cur_t = tri_start;
                while cur_t < tri_end {
                    let batch_tris = ((tri_end - cur_t) as usize).min(max_tris_per_wave);
                    let lanes = batch_tris * 3;
                    let base_v = params.first_elem + cur_t * 3;
                    for l in 0..lanes {
                        scratch.vertex_indices.0[l] = (base_v + l as u32) as i32;
                    }
                    let exec_mask = if lanes == 64 {
                        u64::MAX
                    } else {
                        (1u64 << lanes) - 1
                    };
                    gather_vertex_inputs_soa_descs(
                        &params.vertex_bindings,
                        &params.vertex_attrs,
                        params.vertex_attr_count,
                        &params.vbs,
                        &scratch.vertex_indices.0,
                        lanes,
                        params.first_instance,
                        params.inst_offset,
                        pipe.vs.input_loc_mask,
                        pipe.vs.input_int_loc_mask,
                        &mut scratch.in_attrs.0,
                    );
                    let mut vs_ctx = VertexWaveContext {
                        wave_width,
                        instance_index: params.first_instance.wrapping_add(params.inst_offset),
                        exec_mask,
                        vertex_indices: scratch.vertex_indices.0.as_ptr(),
                        in_attrs: scratch.in_attrs.0.as_ptr(),
                        out_pos: scratch.out_pos.0.as_mut_ptr(),
                        out_attrs: scratch.out_attrs.0.as_mut_ptr(),
                        descriptors: params.desc_ptr_for_vs,
                        push_constants: state.push_constants.as_ptr(),
                        push_constants_size: state.push_constants_size,
                        base_vertex: params.base_vertex,
                        base_instance: params.first_instance,
                        draw_index: params.draw_index,
                        out_point_size: scratch.out_point_size.0.as_mut_ptr(),
                        out_clip_dist: scratch.out_clip_dist.0.as_mut_ptr(),
                        out_cull_dist: scratch.out_cull_dist.0.as_mut_ptr(),
                        view_index: state.view_index,
                    };
                    unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                    stat_verts += lanes as u64;

                    if params.kill_after_vs {
                        cur_t += batch_tris as u32;
                        continue;
                    }

                    pretransform_wave_soa(
                        &scratch.out_pos.0,
                        lanes,
                        &params.viewport,
                        depth_clamp,
                        neg1_to_1,
                        &mut scratch.pre_wave,
                    );
                    for ti in 0..batch_tris {
                        let b = ti * 3;
                        let (l0, l1, l2) = if params.provoking_vertex_last {
                            (b + 2, b, b + 1)
                        } else {
                            (b, b + 1, b + 2)
                        };
                        let oc0 = scratch.pre_wave.oc[l0];
                        let oc1 = scratch.pre_wave.oc[l1];
                        let oc2 = scratch.pre_wave.oc[l2];
                        if (oc0 & oc1 & oc2) != 0 {
                            stat_clip_out += 1;
                            continue;
                        }
                        if (oc0 | oc1 | oc2) == 0 {
                            let Some(pre) = precheck_triangle_from_wave(
                                &scratch.pre_wave,
                                l0,
                                l1,
                                l2,
                                params.clip_rect,
                                params.cull_mode,
                                params.front_face,
                            ) else {
                                stat_cull_empty += 1;
                                continue;
                            };
                            let rast_opts = RasterOptions {
                                depth_clamp,
                                depth_bias_enable: params.depth_bias_enable,
                                depth_bias_constant: params.depth_bias_constant,
                                depth_bias_slope: params.depth_bias_slope,
                                depth_bias_clamp: params.depth_bias_clamp,
                                depth_res_r: params.depth_res_r,
                                prim_id: cur_t + ti as u32,
                                layer: 0,
                                viewport_index: 0,
                            };
                            let tri_idx = self.alloc_tri_slot_worker(worker_id);
                            unsafe {
                                self.tri_pool.get_mut(tri_idx).fill_from_prechecked_soa(
                                    &pre,
                                    &scratch.out_attrs.0,
                                    l0,
                                    l1,
                                    l2,
                                    active_varyings,
                                    &params.viewport,
                                    &rast_opts,
                                );
                            }
                            self.emit_tri_to_shard_buckets(
                                worker_id,
                                tri_idx,
                                params.clip_rect,
                                params.kill_after_setup,
                                buckets,
                                &mut bucket_mask,
                            );
                            stat_surv += 1;
                        } else {
                            let p0 = [
                                scratch.out_pos.0[l0],
                                scratch.out_pos.0[64 + l0],
                                scratch.out_pos.0[128 + l0],
                                scratch.out_pos.0[192 + l0],
                            ];
                            let p1 = [
                                scratch.out_pos.0[l1],
                                scratch.out_pos.0[64 + l1],
                                scratch.out_pos.0[128 + l1],
                                scratch.out_pos.0[192 + l1],
                            ];
                            let p2 = [
                                scratch.out_pos.0[l2],
                                scratch.out_pos.0[64 + l2],
                                scratch.out_pos.0[128 + l2],
                                scratch.out_pos.0[192 + l2],
                            ];
                            let rast_opts = RasterOptions {
                                depth_clamp,
                                depth_bias_enable: params.depth_bias_enable,
                                depth_bias_constant: params.depth_bias_constant,
                                depth_bias_slope: params.depth_bias_slope,
                                depth_bias_clamp: params.depth_bias_clamp,
                                depth_res_r: params.depth_res_r,
                                prim_id: cur_t + ti as u32,
                                layer: 0,
                                viewport_index: 0,
                            };
                            let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                            let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                            let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                            for c in 0..active_varyings {
                                c0.varyings[c] = scratch.out_attrs.0[c * 64 + l0];
                                c1.varyings[c] = scratch.out_attrs.0[c * 64 + l1];
                                c2.varyings[c] = scratch.out_attrs.0[c * 64 + l2];
                            }
                            let poly_n = clip_triangle_vulkan_guard_band(
                                &c0,
                                &c1,
                                &c2,
                                active_varyings,
                                depth_clamp,
                                neg1_to_1,
                                0,
                                0,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                            );
                            if poly_n < 3 {
                                stat_clip_out += 1;
                            } else {
                                for fi in 1..poly_n - 1 {
                                    let tri_idx = self.alloc_tri_slot_worker(worker_id);
                                    let survived = unsafe {
                                        self.tri_pool.get_mut(tri_idx).build_with_opts(
                                            &clip_poly[0],
                                            &clip_poly[fi],
                                            &clip_poly[fi + 1],
                                            &params.viewport,
                                            params.clip_rect,
                                            params.cull_mode,
                                            params.front_face,
                                            active_varyings,
                                            &rast_opts,
                                        )
                                    };
                                    if survived {
                                        self.emit_tri_to_shard_buckets(
                                            worker_id,
                                            tri_idx,
                                            params.clip_rect,
                                            params.kill_after_setup,
                                            buckets,
                                            &mut bucket_mask,
                                        );
                                        stat_surv += 1;
                                    } else {
                                        self.tri_pool.free_local(worker_id, tri_idx);
                                        stat_cull_empty += 1;
                                    }
                                }
                            }
                        }
                    }
                    cur_t += batch_tris as u32;
                }
            }
        });

        unsafe {
            *self.geom_batch.stats[shard_id].get() =
                [stat_verts, stat_clip_out, stat_cull_empty, stat_surv];
        }
        self.geom_batch.shard_bucket_masks[shard_id].store(bucket_mask, Ordering::Release);
    }

    pub unsafe fn state_mut(&self, slot: usize) -> &mut GraphicsDrawState {
        &mut *self.states[slot].get()
    }

    #[inline]
    pub unsafe fn state_ref(&self, slot: usize) -> &GraphicsDrawState {
        &*self.states[slot].get()
    }

    /// Increment in-flight work counter before publishing `count` super-tile `BinBlock`s.
    #[inline]
    pub fn add_in_flight_work(&self, count: u64) {
        self.in_flight_tile_waves
            .fetch_add(count, Ordering::AcqRel);
    }

    /// Cheap relaxed load of currently in-flight super-tile `BinBlock` count.
    #[inline]
    pub fn in_flight_work_relaxed(&self) -> u64 {
        self.in_flight_tile_waves.load(Ordering::Relaxed)
    }

    /// Flush per-worker 64-entry local alloc/free magazines back to central pools ONLY when
    /// a pool drops below 50% free so steady-state workers keep L1-hot zero-atomic magazines.
    #[inline]
    pub fn flush_worker_caches(&self, worker_id: usize) {
        if self.st_sched.blocks.free_count() < (BIN_BLOCK_POOL_CAP / 2) {
            self.st_sched.blocks.flush_local(worker_id);
        }
        if self.tri_pool.free_count() < (TRI_POOL_CAP / 2) {
            self.tri_pool.flush_local(worker_id);
        }
        self.clear_pool.flush_local(worker_id);
    }

    /// True when fragment bin-block or triangle pools are >= 75% occupied (backpressure trigger).
    #[inline]
    pub fn wave_pool_under_pressure(&self) -> bool {
        self.st_sched.blocks.free_count() < (BIN_BLOCK_POOL_CAP / 4)
            || self.tri_pool.free_count() < (TRI_POOL_CAP / 4)
    }

    #[inline]
    pub fn has_ready_tiles(&self) -> bool {
        !self.st_sched.is_empty()
    }

    #[inline]
    pub fn has_ready_tiles_relaxed(&self) -> bool {
        !self.st_sched.is_empty_relaxed()
    }

    /// Wait until all in-flight fragment super-tiles have completed FS + ROP.
    pub fn wait_tiles_idle(&self) {
        if self.in_flight_tile_waves.load(Ordering::Acquire) == 0 {
            return;
        }
        for _ in 0..self.spin_iters {
            core::hint::spin_loop();
            if self.in_flight_tile_waves.load(Ordering::Acquire) == 0 {
                return;
            }
        }
        let mut g = self.tile_drain_lock.lock().unwrap();
        self.tile_drain_waiters.fetch_add(1, Ordering::SeqCst);
        while self.in_flight_tile_waves.load(Ordering::SeqCst) > 0 {
            g = self.tile_drain_cv.wait(g).unwrap();
        }
        self.tile_drain_waiters.fetch_sub(1, Ordering::Relaxed);
    }

    /// Claim one ready 64×64 super-tile and execute its FIFO quantum.
    #[inline]
    pub fn run_one_tile(&self, worker_hint: usize) -> bool {
        self.run_one_supertile(worker_hint)
    }

    /// Claim one ready 64×64 super-tile and execute up to `block_quantum` FIFO `BinBlock`s
    /// (up to 512 triangles) completely lock-free in L1 cache across all 64 inner 8×8 sub-tiles.
    pub fn run_one_supertile(&self, worker_id: usize) -> bool {
        let Some(st_idx) = self.st_sched.claim_supertile(worker_id) else {
            return false;
        };
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let (stx, sty) = morton_st_xy(st_idx);
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as i32;
        let st_px_x = (stx as i32) * st_px;
        let st_px_y = (sty as i32) * st_px;
        let st_tx0 = (stx as i32) * tps;
        let st_ty0 = (sty as i32) * tps;
        let st_tx1 = st_tx0 + tps;
        let st_ty1 = st_ty0 + tps;
        let stats_on = crate::stats::enabled();
        let kill = crate::stats::kill_stage();

        // Persistent per-worker initialized MRT (8 RTs + dual-source src1) & depth scratch
        // (zero 9.2 KiB per-super-tile memset, always valid f32 memory with zero MaybeUninit UB).
        let (out_color_ptr, out_depth_ptr) = WORKER_WAVE_SCRATCH.with(|cell| unsafe {
            let slot = &mut *cell.get();
            let ws = slot.get_or_insert_with(|| {
                Box::new(WorkerWaveScratch {
                    out_color: AlignedF32([0.0f32; (MAX_COLOR_ATTACHMENTS + 1) * 4 * 64]),
                    out_depth: AlignedF32([0.0f32; 64]),
                })
            });
            (ws.out_color.0.as_mut_ptr(), ws.out_depth.0.as_mut_ptr())
        });

        let mut stat_tiles = 0u64;
        let mut stat_waves_enq = 0u64;
        let mut stat_hiz_rej = 0u64;
        let mut stat_ez_rej = 0u64;
        let mut stat_fs_ran = 0u64;
        let mut stat_ds_surv = 0u64;

        let st_size = self.st_size;
        let mut run_blocks = |cache: &mut SuperTileCache| -> u32 {
            let mut ran = 0u32;
            while ran < self.st_sched.block_quantum {
                let Some(blk_idx) = self.st_sched.pop_block(st_idx) else {
                    break;
                };
                let entries = unsafe {
                    let blk = self.st_sched.blocks.get(blk_idx);
                    let len = (blk.len as usize).min(blk.entries.len());
                    &blk.entries[..len]
                };
                for entry in entries {
                    if entry.tri_idx == IN_BAND_CLEAR_TRI_IDX {
                        self.exec_in_band_clear_in_supertile(
                            cache,
                            worker_id,
                            st_idx,
                            stx,
                            sty,
                            st_px_x,
                            st_px_y,
                            st_tx0,
                            st_ty0,
                            entry.state_slot,
                        );
                        self.clear_pool.release_ref_local(worker_id, entry.state_slot);
                        continue;
                    }
                    let state = unsafe { &*self.states[entry.state_slot as usize].get() };
                    let tri = unsafe { self.tri_pool.get(entry.tri_idx) };

                    if let Some(ref pipe) = state.pipeline {
                        match (state.rasterization_samples > 1, st_size) {
                            (true, SuperTileSize::S32) => self.render_tri_in_supertile::<true, 32>(
                                cache,
                                worker_id,
                                st_idx,
                                stx,
                                sty,
                                st_px_x,
                                st_px_y,
                                st_tx0,
                                st_ty0,
                                st_tx1,
                                st_ty1,
                                state,
                                pipe,
                                tri,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                kill,
                                &mut stat_tiles,
                                &mut stat_waves_enq,
                                &mut stat_hiz_rej,
                                &mut stat_ez_rej,
                                &mut stat_fs_ran,
                                &mut stat_ds_surv,
                            ),
                            (true, SuperTileSize::S64) => self.render_tri_in_supertile::<true, 64>(
                                cache,
                                worker_id,
                                st_idx,
                                stx,
                                sty,
                                st_px_x,
                                st_px_y,
                                st_tx0,
                                st_ty0,
                                st_tx1,
                                st_ty1,
                                state,
                                pipe,
                                tri,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                kill,
                                &mut stat_tiles,
                                &mut stat_waves_enq,
                                &mut stat_hiz_rej,
                                &mut stat_ez_rej,
                                &mut stat_fs_ran,
                                &mut stat_ds_surv,
                            ),
                            (false, SuperTileSize::S32) => self.render_tri_in_supertile::<false, 32>(
                                cache,
                                worker_id,
                                st_idx,
                                stx,
                                sty,
                                st_px_x,
                                st_px_y,
                                st_tx0,
                                st_ty0,
                                st_tx1,
                                st_ty1,
                                state,
                                pipe,
                                tri,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                kill,
                                &mut stat_tiles,
                                &mut stat_waves_enq,
                                &mut stat_hiz_rej,
                                &mut stat_ez_rej,
                                &mut stat_fs_ran,
                                &mut stat_ds_surv,
                            ),
                            (false, SuperTileSize::S64) => self.render_tri_in_supertile::<false, 64>(
                                cache,
                                worker_id,
                                st_idx,
                                stx,
                                sty,
                                st_px_x,
                                st_px_y,
                                st_tx0,
                                st_ty0,
                                st_tx1,
                                st_ty1,
                                state,
                                pipe,
                                tri,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                kill,
                                &mut stat_tiles,
                                &mut stat_waves_enq,
                                &mut stat_hiz_rej,
                                &mut stat_ez_rej,
                                &mut stat_fs_ran,
                                &mut stat_ds_surv,
                            ),
                        }
                    }

                    self.tri_pool.release_ref_local(worker_id, entry.tri_idx);
                }
                self.st_sched.blocks.free_local(worker_id, blk_idx);
                ran += 1;
            }
            ran
        };

        let ran_blocks = if self.screen_cache.is_enabled() {
            // We hold exclusive `TILE_OWNED` ownership of `st_idx`, so `slots[st_idx]` is race-free.
            let slot_cell = unsafe { &mut *self.screen_cache.slots[st_idx].get() };
            let use_screen = slot_cell.as_ref().is_some_and(|c| c.has_any_active())
                || self.screen_cache.quarters.has_free();
            if use_screen {
                let cache = slot_cell.get_or_insert_with(|| self.screen_cache.new_cache());
                let ran = run_blocks(cache);
                if cache.has_any_active() && !cache.resident_marked {
                    cache.resident_marked = true;
                    self.screen_cache.mark_resident(st_idx);
                }
                self.st_sched.release_supertile(st_idx);
                ran
            } else {
                // Quarter pool exhausted and `st_idx` not yet resident: fall back cleanly to
                // per-worker L1 cache (flush before releasing `TILE_OWNED`).
                self.screen_cache.mark_overflow();
                WORKER_SUPERTILE_CACHE.with(|cell| {
                    let cache_slot = unsafe { &mut *cell.get() };
                    let cache = cache_slot
                        .get_or_insert_with(|| SuperTileCache::new_boxed_with_size(st_size));
                    cache.st_size = st_size;
                    let ran = run_blocks(cache);
                    cache.flush_all();
                    self.st_sched.release_supertile(st_idx);
                    ran
                })
            }
        } else {
            WORKER_SUPERTILE_CACHE.with(|cell| {
                let cache_slot = unsafe { &mut *cell.get() };
                let cache = cache_slot
                    .get_or_insert_with(|| SuperTileCache::new_boxed_with_size(st_size));
                cache.st_size = st_size;
                let ran = run_blocks(cache);
                // Flush all dirty 8×8 quad-linear tiles strictly BEFORE releasing `TILE_OWNED`!
                cache.flush_all();
                self.st_sched.release_supertile(st_idx);
                ran
            })
        };

        if let Some(t0) = prof_t0 {
            crate::stats::prof_record_gfx_claim(t0.elapsed().as_nanos() as u64);
        }
        if stats_on {
            if stat_tiles > 0 {
                crate::stats::STATS
                    .tiles_claimed
                    .fetch_add(stat_tiles, Ordering::Relaxed);
            }
            if stat_waves_enq > 0 {
                crate::stats::STATS
                    .waves_enq
                    .fetch_add(stat_waves_enq, Ordering::Relaxed);
            }
            if stat_hiz_rej > 0 {
                crate::stats::STATS
                    .waves_hiz_rej
                    .fetch_add(stat_hiz_rej, Ordering::Relaxed);
            }
            if stat_ez_rej > 0 {
                crate::stats::STATS
                    .waves_ez_rej
                    .fetch_add(stat_ez_rej, Ordering::Relaxed);
            }
            if stat_fs_ran > 0 {
                crate::stats::STATS
                    .waves_fs_ran
                    .fetch_add(stat_fs_ran, Ordering::Relaxed);
            }
            if stat_ds_surv > 0 {
                crate::stats::STATS
                    .waves_ds_surv
                    .fetch_add(stat_ds_surv, Ordering::Relaxed);
            }
        }

        if ran_blocks > 0 {
            if self
                .in_flight_tile_waves
                .fetch_sub(ran_blocks as u64, Ordering::SeqCst)
                == ran_blocks as u64
                && self.tile_drain_waiters.load(Ordering::SeqCst) > 0
            {
                let _g = self.tile_drain_lock.lock().unwrap();
                self.tile_drain_cv.notify_all();
            }
        }
        true
    }

    /// Execute an in-band `vkCmdClearAttachments` inside a single owned super-tile in strict
    /// FIFO submission order, updating `SuperTileCache` + `HiZ` in-place with zero global
    /// barrier drain and zero DRAM round-trips.
    #[allow(clippy::too_many_arguments)]
    fn exec_in_band_clear_in_supertile(
        &self,
        cache: &mut SuperTileCache,
        worker_id: usize,
        st_idx: usize,
        stx: u32,
        sty: u32,
        st_px_x: i32,
        st_px_y: i32,
        st_tx0: i32,
        st_ty0: i32,
        clear_slot: u32,
    ) {
        let cmd = unsafe { self.clear_pool.get(clear_slot) };
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as i32;
        let st_rect = cmd.rect.intersect(PixelRect {
            min_x: st_px_x,
            min_y: st_px_y,
            max_x: st_px_x + st_px,
            max_y: st_px_y + st_px,
        });
        if st_rect.is_empty() || cmd.att.ptr.is_null() {
            return;
        }
        let att = cmd.att;
        let sub_x0 = ((st_rect.min_x - st_px_x) >> 3).clamp(0, tps);
        let sub_y0 = ((st_rect.min_y - st_px_y) >> 3).clamp(0, tps);
        let sub_x1 = ((st_rect.max_x - st_px_x + 7) >> 3).clamp(0, tps);
        let sub_y1 = ((st_rect.max_y - st_px_y + 7) >> 3).clamp(0, tps);

        if (cmd.aspect_mask & sys::VK_IMAGE_ASPECT_COLOR_BIT) != 0 {
            let slot_idx = cmd.color_slot as usize;
            let bound = if slot_idx < MAX_CACHED_COLOR_SLOTS {
                if let Some((q_units, tile_bpp)) = cached_color_tile_layout(att.format, att.samples)
                {
                    let fc_opt = if slot_idx == 0 && is_cached_color_32_format(att.format) {
                        Some(&self.fast_clear.color)
                    } else {
                        None
                    };
                    let use_shared = false;
                    let q_start = (slot_idx as u8).min(3);
                    unsafe {
                        cache.bind_color_slot(
                            slot_idx,
                            q_start,
                            q_units,
                            tile_bpp,
                            use_shared,
                            worker_id,
                            st_idx,
                            stx,
                            sty,
                            st_px_x,
                            st_px_y,
                            att,
                            fc_opt,
                            true,
                            core::ptr::null(),
                        )
                    }
                } else {
                    false
                }
            } else {
                false
            };

            if !bound {
                cache.flush_color_matching_ptr(att.ptr);
                if slot_idx == 0 {
                    unsafe {
                        self.fast_clear
                            .color
                            .resolve_supertile(st_idx, st_px_x, st_px_y, &att);
                    }
                }
                clear_color_attachment_fast(&att, st_rect, cmd.clear_color);
                return;
            }

            let tile_bpp = cache.color_slots[slot_idx].tile_bpp as usize;
            let mut px_tmpl = [0u8; 16];
            write_color_pixel_fast(px_tmpl.as_mut_ptr(), att.format, cmd.clear_color);
            for sy in sub_y0..sub_y1 {
                let tile_px_y = st_px_y + sy * 8;
                let y_full = st_rect.min_y <= tile_px_y && st_rect.max_y >= tile_px_y + 8;
                for sx in sub_x0..sub_x1 {
                    let tile_px_x = st_px_x + sx * 8;
                    let full_tile =
                        y_full && st_rect.min_x <= tile_px_x && st_rect.max_x >= tile_px_x + 8;
                    let sub_idx = (sy * tps + sx) as usize;
                    let interior = is_tile_interior(tile_px_x, tile_px_y, att.width, att.height);
                    unsafe {
                        let tile_ptr = cache.get_color_tile_ptr_mut(
                            slot_idx, sub_idx, tile_px_x, tile_px_y, interior, full_tile,
                        );
                        if full_tile {
                            match tile_bpp {
                                1 => core::ptr::write_bytes(tile_ptr, px_tmpl[0], 64),
                                2 => {
                                    let w = u16::from_ne_bytes([px_tmpl[0], px_tmpl[1]]);
                                    core::slice::from_raw_parts_mut(tile_ptr as *mut u16, 64)
                                        .fill(w);
                                }
                                4 => {
                                    let w = u32::from_ne_bytes([
                                        px_tmpl[0], px_tmpl[1], px_tmpl[2], px_tmpl[3],
                                    ]);
                                    (*(tile_ptr as *mut TileU32)).fill(w);
                                }
                                8 => {
                                    let w = u64::from_ne_bytes(px_tmpl[0..8].try_into().unwrap());
                                    core::slice::from_raw_parts_mut(tile_ptr as *mut u64, 64)
                                        .fill(w);
                                }
                                16 => {
                                    let w = u128::from_ne_bytes(px_tmpl);
                                    core::slice::from_raw_parts_mut(tile_ptr as *mut u128, 64)
                                        .fill(w);
                                }
                                _ => {}
                            }
                        } else {
                            for lane in 0..64usize {
                                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
                                let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
                                let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
                                if px >= st_rect.min_x
                                    && px < st_rect.max_x
                                    && py >= st_rect.min_y
                                    && py < st_rect.max_y
                                {
                                    core::ptr::copy_nonoverlapping(
                                        px_tmpl.as_ptr(),
                                        tile_ptr.add(lane * tile_bpp),
                                        tile_bpp,
                                    );
                                }
                            }
                        }
                        cache.mark_color_slot_dirty(slot_idx, sub_idx);
                    }
                }
            }
            return;
        }

        let do_d = (cmd.aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0
            && format_has_depth(att.format);
        let do_s = (cmd.aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0
            && format_has_stencil(att.format);
        if !do_d && !do_s {
            return;
        }
        let d_clamped = cmd.clear_depth.clamp(0.0, 1.0);
        let s8 = cmd.clear_stencil;

        let bound = if let Some((dq_units, dbpp)) = cached_depth_tile_layout(att.format, att.samples)
        {
            let fc_opt = if is_cached_depth_32_format(att.format)
                || att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT
                || att.format == sys::VK_FORMAT_S8_UINT
            {
                Some(&self.fast_clear.depth)
            } else {
                None
            };
            unsafe {
                cache.bind_depth(
                    dq_units,
                    dbpp,
                    worker_id,
                    st_idx,
                    stx,
                    sty,
                    st_px_x,
                    st_px_y,
                    att,
                    fc_opt,
                    false,
                    core::ptr::null(),
                )
            }
        } else {
            false
        };

        if !bound {
            cache.unbind_depth_if_loaded();
            unsafe {
                self.fast_clear
                    .depth
                    .resolve_supertile(st_idx, st_px_x, st_px_y, &att);
            }
            clear_depth_stencil_attachment(&att, st_rect, do_d, d_clamped, do_s, s8 as u32);
            if do_d {
                let full_st = st_rect.min_x <= st_px_x
                    && st_rect.min_y <= st_px_y
                    && st_rect.max_x >= st_px_x + st_px
                    && st_rect.max_y >= st_px_y + st_px;
                for sy in sub_y0..sub_y1 {
                    let tile_px_y = st_px_y + sy * 8;
                    let y_full = st_rect.min_y <= tile_px_y && st_rect.max_y >= tile_px_y + 8;
                    for sx in sub_x0..sub_x1 {
                        let tile_px_x = st_px_x + sx * 8;
                        let full_tile = y_full
                            && st_rect.min_x <= tile_px_x
                            && st_rect.max_x >= tile_px_x + 8;
                        let tile_idx = morton_tile_idx((st_tx0 + sx) as u32, (st_ty0 + sy) as u32);
                        unsafe {
                            self.hiz.update_tile(tile_idx, d_clamped, d_clamped, full_tile);
                        }
                    }
                }
                unsafe {
                    self.hiz.update_supertile(st_idx, d_clamped, d_clamped, full_st);
                }
            }
            return;
        }

        let full_aspects =
            (!format_has_depth(att.format) || do_d) && (!format_has_stencil(att.format) || do_s);
        let full_st = st_rect.min_x <= st_px_x
            && st_rect.min_y <= st_px_y
            && st_rect.max_x >= st_px_x + st_px
            && st_rect.max_y >= st_px_y + st_px;
        let d32_bits = d_clamped.to_bits();
        let d24_bits = quantize_d24(d_clamped);
        let d16_bits = quantize_d16(d_clamped);

        for sy in sub_y0..sub_y1 {
            let tile_px_y = st_px_y + sy * 8;
            let y_full = st_rect.min_y <= tile_px_y && st_rect.max_y >= tile_px_y + 8;
            for sx in sub_x0..sub_x1 {
                let tile_px_x = st_px_x + sx * 8;
                let full_tile =
                    y_full && st_rect.min_x <= tile_px_x && st_rect.max_x >= tile_px_x + 8;
                let sub_idx = (sy * tps + sx) as usize;
                let interior = is_tile_interior(tile_px_x, tile_px_y, att.width, att.height);
                unsafe {
                    let tile_ptr = cache.get_depth_tile_ptr_mut(
                        sub_idx,
                        tile_px_x,
                        tile_px_y,
                        interior,
                        full_tile && full_aspects,
                    );
                    if full_tile {
                        match att.format {
                            sys::VK_FORMAT_D32_SFLOAT => {
                                (*(tile_ptr as *mut TileU32)).fill(d32_bits);
                            }
                            sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
                                (*(tile_ptr as *mut TileU32)).fill(d24_bits);
                            }
                            sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                                let t = &mut *(tile_ptr as *mut TileU32);
                                if do_d && do_s {
                                    t.fill(d24_bits | ((s8 as u32) << 24));
                                } else if do_d {
                                    for w in &mut t.0 {
                                        *w = (*w & 0xFF00_0000) | d24_bits;
                                    }
                                } else {
                                    let sb = (s8 as u32) << 24;
                                    for w in &mut t.0 {
                                        *w = (*w & 0x00FF_FFFF) | sb;
                                    }
                                }
                            }
                            sys::VK_FORMAT_D16_UNORM => {
                                core::slice::from_raw_parts_mut(tile_ptr as *mut u16, 64)
                                    .fill(d16_bits);
                            }
                            sys::VK_FORMAT_S8_UINT => {
                                core::ptr::write_bytes(tile_ptr, s8, 64);
                            }
                            sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                                let s = core::slice::from_raw_parts_mut(tile_ptr as *mut u64, 64);
                                if do_d && do_s {
                                    s.fill((d32_bits as u64) | ((s8 as u64) << 32));
                                } else if do_d {
                                    for w in s {
                                        *w = (*w & 0xFFFF_FFFF_0000_0000) | (d32_bits as u64);
                                    }
                                } else {
                                    let sb = (s8 as u64) << 32;
                                    for w in s {
                                        *w = (*w & 0x0000_0000_FFFF_FFFF) | sb;
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else {
                        for lane in 0..64usize {
                            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
                            let px = tile_px_x + (qx as i32) + ((lane & 1) as i32);
                            let py = tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32);
                            if px < st_rect.min_x
                                || px >= st_rect.max_x
                                || py < st_rect.min_y
                                || py >= st_rect.max_y
                            {
                                continue;
                            }
                            match att.format {
                                sys::VK_FORMAT_D32_SFLOAT => {
                                    (*(tile_ptr as *mut TileU32)).0[lane] = d32_bits;
                                }
                                sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
                                    (*(tile_ptr as *mut TileU32)).0[lane] = d24_bits;
                                }
                                sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                                    let w = &mut (*(tile_ptr as *mut TileU32)).0[lane];
                                    if do_d && do_s {
                                        *w = d24_bits | ((s8 as u32) << 24);
                                    } else if do_d {
                                        *w = (*w & 0xFF00_0000) | d24_bits;
                                    } else {
                                        *w = (*w & 0x00FF_FFFF) | ((s8 as u32) << 24);
                                    }
                                }
                                sys::VK_FORMAT_D16_UNORM => {
                                    *(tile_ptr as *mut u16).add(lane) = d16_bits;
                                }
                                sys::VK_FORMAT_S8_UINT => {
                                    *tile_ptr.add(lane) = s8;
                                }
                                sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                                    let w = &mut *(tile_ptr as *mut u64).add(lane);
                                    if do_d && do_s {
                                        *w = (d32_bits as u64) | ((s8 as u64) << 32);
                                    } else if do_d {
                                        *w = (*w & 0xFFFF_FFFF_0000_0000) | (d32_bits as u64);
                                    } else {
                                        *w = (*w & 0x0000_0000_FFFF_FFFF) | ((s8 as u64) << 32);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    cache.depth_slot.dirty |= 1u64 << sub_idx;
                    if do_s {
                        self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                    }
                    if do_d {
                        let tile_idx = morton_tile_idx((st_tx0 + sx) as u32, (st_ty0 + sy) as u32);
                        self.hiz.update_tile(tile_idx, d_clamped, d_clamped, full_tile);
                    }
                }
            }
        }
        if do_d {
            unsafe {
                self.hiz.update_supertile(st_idx, d_clamped, d_clamped, full_st);
            }
        }
    }

    /// Monomorphized per-triangle super-tile rasterization & shading loop.
    ///
    /// - `MSAA = false`: zero-overhead compact 16 KiB single-sample fast path.
    /// - `MSAA = true`: 4× MSAA with 64-byte quad-cache-line `TileMsaa4` color/Z caches,
    ///   single-sample packed interior compression, and optional sample-rate shading.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn render_tri_in_supertile<const MSAA: bool, const ST_PX: i32>(
        &self,
        cache: &mut SuperTileCache,
        worker_id: usize,
        st_idx: usize,
        stx: u32,
        sty: u32,
        st_px_x: i32,
        st_px_y: i32,
        st_tx0: i32,
        st_ty0: i32,
        st_tx1: i32,
        st_ty1: i32,
        state: &GraphicsDrawState,
        pipe: &GraphicsPipelineState,
        tri: &TriangleSetup,
        out_color_ptr: *mut f32,
        out_depth_ptr: *mut f32,
        stats_on: bool,
        kill: crate::stats::KillStage,
        stat_tiles: &mut u64,
        stat_waves_enq: &mut u64,
        stat_hiz_rej: &mut u64,
        stat_ez_rej: &mut u64,
        stat_fs_ran: &mut u64,
        stat_ds_surv: &mut u64,
    ) {
        if MSAA {
            if (state.sample_mask & 0xF) == 0 {
                return;
            }
        } else if (state.sample_mask & 1) == 0 {
            return;
        }

        let clip_rect = state.clip_rect;
        let (tb_x0, tb_y0, tb_x1, tb_y1) = tri.bbox.tile_bounds();
        let tx0 = tb_x0.max(st_tx0);
        let ty0 = tb_y0.max(st_ty0);
        let tx1 = tb_x1.min(st_tx1);
        let ty1 = tb_y1.min(st_ty1);
        if !(tx0 < tx1 && ty0 < ty1) {
            return;
        }

        let depth_att = state.depth_target;
        let color_count = state.color_target_count.min(MAX_COLOR_ATTACHMENTS);
        let fs_color_mask = pipe.fs.as_ref().map(|fs| fs.color_output_mask).unwrap_or(0);
        let has_ds_buf = !depth_att.ptr.is_null();
        let has_depth = has_ds_buf && format_has_depth(depth_att.format);
        let fs_writes_depth = pipe.fs.as_ref().is_some_and(|fs| fs.writes_depth);
        let fs_uses_discard = pipe.fs.as_ref().is_some_and(|fs| fs.uses_discard);
        let fs_has_mem_writes = pipe.fs.as_ref().is_some_and(|fs| fs.has_mem_writes);
        let fs_early_frag_tests = pipe.fs.as_ref().is_some_and(|fs| fs.early_fragment_tests);
        let can_hiz = has_depth
            && state.depth_test_enable
            && !fs_writes_depth
            && !state.disable_hiz
            && (!fs_has_mem_writes || fs_early_frag_tests);

        // Bind local L1 / shared-pool super-tile caches for up to all 8 MRTs + depth/stencil.
        let mut cached_color_mask = 0u8;
        for rt in 0..color_count {
            let att = state.color_targets[rt];
            if att.ptr.is_null() || (state.color_blends[rt].write_mask & 0xF) == 0 {
                continue;
            }
            let plan = state.color_cache_plans[rt];
            if plan.is_cached() && ((MSAA && plan.is_msaa) || (!MSAA && !plan.is_msaa)) {
                let is_c32 = is_cached_color_32_format(att.format);
                let fc_opt = if rt == 0 && (is_c32 || att.format == sys::VK_FORMAT_R8_UNORM) {
                    Some(&self.fast_clear.color)
                } else {
                    None
                };
                let pt = if MSAA && rt == 0 && is_c32 && !state.disable_packed_table {
                    &self.color_packed as *const MsaaPackedTable
                } else {
                    core::ptr::null()
                };
                let bound = unsafe {
                    cache.bind_color_slot(
                        plan.slot as usize,
                        plan.q_start,
                        plan.q_units,
                        plan.bpp,
                        plan.use_shared_pool,
                        worker_id,
                        st_idx,
                        stx,
                        sty,
                        st_px_x,
                        st_px_y,
                        att,
                        fc_opt,
                        if rt == 0 && is_c32 { state.color0_replicate_packed } else { true },
                        pt,
                    )
                };
                if bound {
                    cached_color_mask |= 1u8 << rt;
                } else {
                    if let Some(fc) = fc_opt {
                        unsafe {
                            fc.resolve_supertile(st_idx, st_px_x, st_px_y, &att);
                        }
                    }
                    if !pt.is_null() {
                        let tps = self.st_size.tiles_per_side() as i32;
                        for ly in 0..tps {
                            for lx in 0..tps {
                                let tidx = morton_tile_idx((st_tx0 + lx) as u32, (st_ty0 + ly) as u32);
                                unsafe {
                                    (*pt).set(tidx, 0);
                                }
                            }
                        }
                    }
                    if self.screen_cache.is_enabled() {
                        self.screen_cache.mark_overflow();
                    }
                }
            } else {
                cache.flush_color_matching_ptr(att.ptr);
                if rt == 0 {
                    unsafe {
                        self.fast_clear
                            .color
                            .resolve_supertile(st_idx, st_px_x, st_px_y, &att);
                    }
                    if self.screen_cache.is_enabled() {
                        self.screen_cache.mark_overflow();
                    }
                }
            }
        }
        let use_depth_cache = if has_ds_buf
            && !state.depth_cache_disabled
            && ((MSAA && depth_att.samples == 4) || (!MSAA && depth_att.samples <= 1))
        {
            if let Some((dq_units, dbpp)) =
                cached_depth_tile_layout(depth_att.format, depth_att.samples)
            {
                let fc_opt = if is_cached_depth_32_format(depth_att.format)
                    || depth_att.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT
                    || depth_att.format == sys::VK_FORMAT_S8_UINT
                {
                    Some(&self.fast_clear.depth)
                } else {
                    None
                };
                let pt = if MSAA && !state.disable_packed_table {
                    &self.depth_packed as *const MsaaPackedTable
                } else {
                    core::ptr::null()
                };
                let bound = unsafe {
                    cache.bind_depth(
                        dq_units,
                        dbpp,
                        worker_id,
                        st_idx,
                        stx,
                        sty,
                        st_px_x,
                        st_px_y,
                        depth_att,
                        fc_opt,
                        state.depth_replicate_packed,
                        pt,
                    )
                };
                if !bound {
                    if let Some(fc) = fc_opt {
                        unsafe {
                            fc.resolve_supertile(st_idx, st_px_x, st_px_y, &depth_att);
                        }
                    }
                    if !pt.is_null() {
                        let tps = self.st_size.tiles_per_side() as i32;
                        for ly in 0..tps {
                            for lx in 0..tps {
                                let tidx = morton_tile_idx((st_tx0 + lx) as u32, (st_ty0 + ly) as u32);
                                unsafe {
                                    (*pt).set(tidx, 0);
                                }
                            }
                        }
                    }
                    if self.screen_cache.is_enabled() {
                        self.screen_cache.mark_overflow();
                    }
                }
                bound
            } else {
                cache.unbind_depth_if_loaded();
                unsafe {
                    self.fast_clear
                        .depth
                        .resolve_supertile(st_idx, st_px_x, st_px_y, &depth_att);
                }
                false
            }
        } else {
            if has_ds_buf {
                cache.unbind_depth_if_loaded();
                unsafe {
                    self.fast_clear
                        .depth
                        .resolve_supertile(st_idx, st_px_x, st_px_y, &depth_att);
                }
            }
            false
        };

        // Coarse 64×64 Super-Tile Hi-Z reject: rejects all 64 inner tiles in 3ns!
        let tri_stencil_face = if tri.is_front_facing != 0 {
            &state.stencil_front
        } else {
            &state.stencil_back
        };
        let stencil_allows_ez =
            !state.stencil_test_enable || stencil_face_allows_early_z_reject(tri_stencil_face);
        if kill != crate::stats::KillStage::AfterBin && can_hiz && stencil_allows_ez {
            let t_hiz = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let bx0 = tri.bbox.min_x.max(st_px_x);
            let by0 = tri.bbox.min_y.max(st_px_y);
            let bx1 = tri.bbox.max_x.min(st_px_x + ST_PX);
            let by1 = tri.bbox.max_y.min(st_px_y + ST_PX);
            let (sz_min_raw, sz_max_raw) = if MSAA || state.sample_locations_custom {
                tri.box_depth_bounds_msaa(bx0, by0, bx1, by1)
            } else {
                tri.box_depth_bounds(bx0, by0, bx1, by1)
            };
            let sz_min = crate::depth_stencil::quantize_depth_for_format(
                state.depth_target.format,
                sz_min_raw,
            );
            let sz_max = crate::depth_stencil::quantize_depth_for_format(
                state.depth_target.format,
                sz_max_raw,
            );
            let st_hiz_res = unsafe {
                self.hiz
                    .test_supertile(st_idx, state.depth_compare_op, sz_min, sz_max)
            };
            if st_hiz_res == HiZResult::TrivialReject {
                if let Some(t0) = t_hiz {
                    let skipped_tiles = ((tx1 - tx0) * (ty1 - ty0)) as u64;
                    *stat_waves_enq += skipped_tiles;
                    *stat_hiz_rej += skipped_tiles;
                    crate::stats::STATS
                        .worker_hiz_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                return;
            }
            if let Some(t0) = t_hiz {
                crate::stats::STATS
                    .worker_hiz_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        // Super-tile trivial accept: skips per-tile edge eval for interior tiles!
        let st_tps: i32 = ST_PX / 8;
        let st_full = (tx1 - tx0 == st_tps && ty1 - ty0 == st_tps)
            && (if MSAA || state.sample_locations_custom {
                evaluate_supertile_generic::<true, ST_PX>(
                    &tri.edges,
                    clip_rect,
                    st_px_x,
                    st_px_y,
                    &state.sample_locations,
                )
            } else {
                evaluate_supertile_generic::<false, ST_PX>(
                    &tri.edges,
                    clip_rect,
                    st_px_x,
                    st_px_y,
                    &state.sample_locations,
                )
            }) == SuperTileCover::Full;

        let wave_width = state.wave_width;
        let quads_per_wave = (wave_width as usize) / 4;
        let wave_mask_bits = if wave_width == 64 {
            u64::MAX
        } else {
            (1u64 << wave_width) - 1
        };
        let wave_quad_mask = if quads_per_wave >= 16 {
            0xFFFFu16
        } else {
            ((1u32 << quads_per_wave) - 1) as u16
        };

        let mut st_wrote_depth = false;
        let mut st_written_min = f32::INFINITY;
        let mut st_written_max = f32::NEG_INFINITY;
        let mut full_tiles_written = 0u32;
        let prof_on = crate::stats::profile_enabled();
        let mut prof_waves = 0u64;
        let prof_t0 = if prof_on {
            Some(std::time::Instant::now())
        } else {
            None
        };

        let mut constant = (!MSAA && ConstantRun::applies(state, pipe, tri)).then(ConstantRun::default);
        // Nothing but the color of a covered tile depends on this triangle.
        let color_only = color_count == 1
            && cached_color_mask & 1 != 0
            && !can_hiz
            && state.ds_wave_fn.is_none()
            && state.occlusion_query_counter.is_null()
            && !state.track_subpass_dirty
            && !stats_on
            && kill == crate::stats::KillStage::None;
        for ty in ty0..ty1 {
            let tile_px_y = ty * 8;
            for tx in tx0..tx1 {
                let tile_px_x = tx * 8;
                let (tile_exec, tile_live, mut tile_msaa) = if MSAA {
                    let mut eval = if st_full {
                        TileEvalMsaa4::FULL
                    } else {
                        evaluate_tile_8x8_msaa4(
                            &tri.edges,
                            clip_rect,
                            tile_px_x,
                            tile_px_y,
                            &state.sample_locations,
                        )
                    };
                    let sm = (state.sample_mask & 0xF) as u8;
                    if sm != 0xF && eval.live_mask != 0 {
                        let mut new_live = 0u64;
                        let mut new_exec = 0u64;
                        let mut m = eval.live_mask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let c = eval.sample_cov[lane] & sm;
                            eval.sample_cov[lane] = c;
                            if c != 0 {
                                new_live |= 1u64 << lane;
                                new_exec |= 0xFu64 << (lane & !3);
                            }
                        }
                        eval.live_mask = new_live;
                        eval.exec_mask = new_exec;
                        eval.interior_quad_mask = 0;
                    }
                    (eval.exec_mask, eval.live_mask, eval)
                } else {
                    let (ex, lv) = if st_full {
                        (u64::MAX, u64::MAX)
                    } else if state.sample_locations_custom {
                        evaluate_tile_8x8_subpixel(
                            &tri.edges,
                            clip_rect,
                            tile_px_x,
                            tile_px_y,
                            state.sample_locations.offsets_q8[0].0,
                            state.sample_locations.offsets_q8[0].1,
                        )
                    } else {
                        evaluate_tile_8x8(&tri.edges, clip_rect, tile_px_x, tile_px_y)
                    };
                    (ex, lv, TileEvalMsaa4::EMPTY)
                };

                if tile_live == 0 {
                    continue;
                }
                if kill == crate::stats::KillStage::AfterBin {
                    if stats_on {
                        *stat_tiles += 1;
                    }
                    continue;
                }
                let solid = constant.as_ref().and_then(|c| c.tile.as_ref());
                if let (Some(tile), true) = (solid, color_only && tile_live == u64::MAX) {
                    let att = &state.color_targets[0];
                    if is_tile_interior(tile_px_x, tile_px_y, att.width, att.height) {
                        let slot = state.color_cache_plans[0].slot as usize;
                        let sub_idx = ((ty - st_ty0) * st_tps + (tx - st_tx0)) as usize;
                        // SAFETY: the slot is bound, and `ConstantRun::tile` is of its format.
                        unsafe {
                            let to = cache
                                .get_color_tile_ptr_mut(slot, sub_idx, tile_px_x, tile_px_y, true, true);
                            *(to as *mut [u32; 64]) = *tile;
                        }
                        cache.mark_color_slot_dirty(slot, sub_idx);
                        prof_waves += u64::from(prof_on);
                        continue;
                    }
                }
                let tile_idx = morton_tile_idx(tx as u32, ty as u32);
                if stats_on {
                    *stat_tiles += 1;
                }

                // Per-8×8-tile Hi-Z check (zero atomics under ST_OWNED!).
                let t_hiz = if stats_on {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                let tile_hiz_res = if can_hiz {
                    let (tz_min_raw, tz_max_raw) = if MSAA || state.sample_locations_custom {
                        tri.tile_depth_bounds_msaa(tile_px_x, tile_px_y)
                    } else {
                        tri.tile_depth_bounds(tile_px_x, tile_px_y)
                    };
                    let tz_min = crate::depth_stencil::quantize_depth_for_format(
                        state.depth_target.format,
                        tz_min_raw,
                    );
                    let tz_max = crate::depth_stencil::quantize_depth_for_format(
                        state.depth_target.format,
                        tz_max_raw,
                    );
                    let res = unsafe {
                        self.hiz
                            .test_tile(tile_idx, state.depth_compare_op, tz_min, tz_max)
                    };
                    if res == HiZResult::TrivialReject && stencil_allows_ez {
                        if let Some(t0) = t_hiz {
                            *stat_waves_enq += 1;
                            *stat_hiz_rej += 1;
                            crate::stats::STATS
                                .worker_hiz_ns
                                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        continue;
                    }
                    res
                } else {
                    HiZResult::Indeterminate
                };
                if let Some(t0) = t_hiz {
                    crate::stats::STATS
                        .worker_hiz_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                let mut tile_wrote_depth = false;
                let mut tile_z_min = f32::INFINITY;
                let mut tile_z_max = f32::NEG_INFINITY;
                let mut tile_written_count = 0u32;

                let mut quad_base = 0usize;
                while quad_base < 16 {
                    let shift = (quad_base * 4) as u32;
                    let w_exec = (tile_exec >> shift) & wave_mask_bits;
                    let w_live = (tile_live >> shift) & wave_mask_bits;
                    if w_live != 0 {
                        if stats_on {
                            *stat_waves_enq += 1;
                        }
                        if prof_on {
                            prof_waves += 1;
                        }
                        let sub_idx =
                            ((ty - st_ty0) as usize) * (st_tps as usize) + ((tx - st_tx0) as usize);
                        let ds_res = if MSAA {
                            let w_int = (tile_msaa.interior_quad_mask >> quad_base) & wave_quad_mask;
                            self.execute_fragment_wave_msaa4_inline(
                                cache,
                                st_idx,
                                sub_idx,
                                tile_idx,
                                cached_color_mask,
                                use_depth_cache,
                                state,
                                pipe,
                                tri,
                                tile_px_x,
                                tile_px_y,
                                quad_base as u32,
                                w_exec,
                                w_live,
                                w_int,
                                &mut tile_msaa.sample_cov,
                                tile_hiz_res,
                                can_hiz,
                                fs_uses_discard,
                                color_count,
                                fs_color_mask,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                stat_ez_rej,
                                stat_fs_ran,
                                stat_ds_surv,
                                kill,
                            )
                        } else {
                            self.execute_fragment_wave_inline(
                                cache,
                                st_idx,
                                sub_idx,
                                cached_color_mask,
                                use_depth_cache,
                                state,
                                pipe,
                                tri,
                                tile_px_x,
                                tile_px_y,
                                quad_base as u32,
                                w_exec,
                                w_live,
                                tile_hiz_res,
                                can_hiz,
                                fs_uses_discard,
                                color_count,
                                fs_color_mask,
                                out_color_ptr,
                                out_depth_ptr,
                                stats_on,
                                stat_ez_rej,
                                stat_fs_ran,
                                stat_ds_surv,
                                kill,
                                constant.as_mut(),
                            )
                        };
                        if let Some((zmin, zmax, cnt)) = ds_res {
                            tile_wrote_depth = true;
                            tile_z_min = tile_z_min.min(zmin);
                            tile_z_max = tile_z_max.max(zmax);
                            tile_written_count += cnt;
                        }
                    }
                    quad_base += quads_per_wave;
                }

                if tile_wrote_depth {
                    let full_tile = tile_written_count == if MSAA { 256 } else { 64 };
                    unsafe {
                        self.hiz
                            .update_tile(tile_idx, tile_z_min, tile_z_max, full_tile);
                    }
                    st_wrote_depth = true;
                    st_written_min = st_written_min.min(tile_z_min);
                    st_written_max = st_written_max.max(tile_z_max);
                    if full_tile {
                        full_tiles_written += 1;
                    }
                }
            }
        }

        if st_wrote_depth {
            unsafe {
                self.hiz.update_supertile(
                    st_idx,
                    st_written_min,
                    st_written_max,
                    full_tiles_written == (st_tps * st_tps) as u32,
                );
            }
        }
        if let Some(t0) = prof_t0 {
            if prof_waves > 0 {
                let (fs_addr, dual_src, sr, sites, fast_aff, varyings) =
                    if let Some(ref fs) = pipe.fs {
                        (
                            fs.entry_fn as usize,
                            fs.writes_dual_src,
                            fs.forces_sample_rate()
                                || (state.sample_shading_enable && state.min_sample_shading > 0.25),
                            fs.sample_sites.len().min(255) as u8,
                            fs.fast_affine_nodepth_fn.is_some(),
                            fs.input_varying_scalars.min(255) as u8,
                        )
                    } else {
                        (0, false, false, 0, false, 0)
                    };
                let (rt0_fmt, blend_en, src_c, dst_c, src_a, dst_a, wm) = if color_count > 0 {
                    let b = state.color_blends[0];
                    (
                        state.color_targets[0].format as u32,
                        b.enable,
                        b.src_color as u32,
                        b.dst_color as u32,
                        b.src_alpha as u32,
                        b.dst_alpha as u32,
                        (b.write_mask & 0xF) as u8,
                    )
                } else {
                    (0, false, 0, 0, 0, 0, 0)
                };
                crate::stats::record_fs_wave_prof(
                    crate::stats::FsProfKey {
                        fs_addr,
                        msaa4: MSAA,
                        rt0_fmt,
                        blend_en,
                        src_c,
                        dst_c,
                        src_a,
                        dst_a,
                        wm,
                        dual_src,
                        discard: fs_uses_discard,
                        sr,
                        sites,
                        fast_aff,
                        varyings,
                    },
                    prof_waves,
                    t0.elapsed().as_nanos() as u64,
                );
            }
        }
    }

    /// Execute one single-sample (`MSAA = false`) fragment wave inline inside a claimed 64×64
    /// super-tile (Early-Z -> FS -> DS -> Color ROP).
    /// Returns `Some((z_min, z_max, written_count))` if any depth pixels were written.
    #[allow(clippy::too_many_arguments)]
/// Expand a per-pixel live bitmask (`64` Z-order pixels = `16` 2×2 quads) into a 2×2 quad
/// execution mask where every quad containing at least one live pixel keeps all 4 lanes active
/// (preserving exact `dFdx`/`dFdy` screen-space derivatives across quad neighbors).
#[inline(always)]
fn expand_to_quad_exec(live: u64) -> u64 {
    let any0 = live | (live >> 1);
    let any = (any0 | (any0 >> 2)) & 0x1111_1111_1111_1111u64;
    any * 0xFu64
}

    #[inline]
    fn execute_fragment_wave_inline(
        &self,
        cache: &mut SuperTileCache,
        st_idx: usize,
        sub_idx: usize,
        cached_color_mask: u8,
        use_depth_cache: bool,
        state: &GraphicsDrawState,
        pipe: &GraphicsPipelineState,
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        quad_base: u32,
        w_exec: u64,
        w_live: u64,
        hiz_res: HiZResult,
        can_hiz: bool,
        fs_uses_discard: bool,
        color_count: usize,
        fs_color_mask: u8,
        out_color_ptr: *mut f32,
        out_depth_ptr: *mut f32,
        stats_on: bool,
        stat_ez_rej: &mut u64,
        stat_fs_ran: &mut u64,
        stat_ds_surv: &mut u64,
        kill: crate::stats::KillStage,
        mut constant: Option<&mut ConstantRun>,
    ) -> Option<(f32, f32, u32)> {
        let depth_att = state.depth_target;
        let depth_interior =
            use_depth_cache && is_tile_interior(tile_px_x, tile_px_y, depth_att.width, depth_att.height);
        let fs_writes_depth = pipe.fs.as_ref().is_some_and(|fs| fs.writes_depth);
        let fs_uses_sample_mask_in = pipe.fs.as_ref().is_some_and(|fs| fs.uses_sample_mask_in);
        let fs_writes_sample_mask = pipe.fs.as_ref().is_some_and(|fs| fs.writes_sample_mask);
        let fs_writes_stencil_ref = pipe.fs.as_ref().is_some_and(|fs| fs.writes_stencil_ref);
        let fs_has_mem_writes = pipe.fs.as_ref().is_some_and(|fs| fs.has_mem_writes);
        let no_color_writes = (0..color_count).all(|rt| {
            state.color_targets[rt].ptr.is_null() || (state.color_blends[rt].write_mask & 0xF) == 0
        });
        let skip_fs_no_color_output = no_color_writes
            && !fs_uses_discard
            && !fs_writes_depth
            && !fs_writes_stencil_ref
            && !fs_writes_sample_mask
            && !state.alpha_to_coverage_enable
            && !fs_has_mem_writes
            && state.fs_invocations_counter.is_null();

        // Early-Z wave-level pre-rejection (hits quad-linear L1 depth cache when 32bpp).
        let mut pre_live_mask = w_live;
        let mut w_exec_eff = w_exec;
        if state.line_stipple_enable && tri.is_line != 0 {
            pre_live_mask = apply_line_stipple_mask(
                tri,
                tile_px_x,
                tile_px_y,
                quad_base,
                pre_live_mask,
                state.line_stipple_factor,
                state.line_stipple_pattern,
            );
            if pre_live_mask == 0 {
                return None;
            }
        }
        let stencil_face = if tri.is_front_facing != 0 {
            &state.stencil_front
        } else {
            &state.stencil_back
        };
        let stencil_allows_ez =
            !state.stencil_test_enable || stencil_face_allows_early_z_reject(stencil_face);
        let mut early_z_passed = hiz_res == HiZResult::TrivialAccept;
        if can_hiz
            && stencil_allows_ez
            && !fs_uses_discard
            && !state.sample_locations_custom
            && !state.alpha_to_coverage_enable
            && !fs_uses_sample_mask_in
            && !fs_writes_sample_mask
            && hiz_res == HiZResult::Indeterminate
        {
            if state.early_z_fn.is_some() {
                let t_ez = if stats_on {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                pre_live_mask = if use_depth_cache {
                    unsafe {
                        let z_tile_ptr = cache.get_depth_tile_ptr_mut(
                            sub_idx,
                            tile_px_x,
                            tile_px_y,
                            depth_interior,
                            false,
                        );
                        early_z_tile_1x(
                            z_tile_ptr,
                            depth_att.format,
                            state.depth_compare_op,
                            tri,
                            tile_px_x,
                            tile_px_y,
                            depth_att.width,
                            depth_att.height,
                            depth_interior,
                            quad_base,
                            pre_live_mask,
                        )
                    }
                } else {
                    let early_z_fn = state.early_z_fn.unwrap();
                    unsafe {
                        early_z_fn(
                            &depth_att,
                            tri,
                            tile_px_x,
                            tile_px_y,
                            quad_base,
                            pre_live_mask,
                        )
                    }
                };
                if let Some(t0) = t_ez {
                    crate::stats::STATS
                        .worker_hiz_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if pre_live_mask == 0 {
                    if stats_on {
                        *stat_ez_rej += 1;
                    }
                    return None;
                }
                early_z_passed = true;
            }
        }
        if kill == crate::stats::KillStage::AfterHiz {
            return None;
        }

        // Early-Stencil for cached stencil-only (`VK_FORMAT_S8_UINT`) attachments.
        let mut early_stencil_done = false;
        if use_depth_cache
            && depth_att.format == sys::VK_FORMAT_S8_UINT
            && state.stencil_test_enable
            && state.ds_wave_fn.is_some()
            && !fs_uses_discard
            && !state.alpha_to_coverage_enable
            && !fs_writes_sample_mask
            && !fs_writes_stencil_ref
            && !fs_uses_sample_mask_in
            && !fs_has_mem_writes
            && state.fs_invocations_counter.is_null()
        {
            let t_es = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if depth_interior && cache.can_fast_reject_s8_tile(sub_idx, stencil_face) {
                if let Some(t0) = t_es {
                    crate::stats::STATS
                        .worker_ds_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            let out_depth_slice: &[f32; 64] = unsafe { &*(out_depth_ptr as *const [f32; 64]) };
            let (summary, dirty) = unsafe {
                let z_tile_ptr = cache.get_depth_tile_ptr_mut(
                    sub_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                    false,
                );
                ds_wave_tile_1x(
                    z_tile_ptr,
                    sys::VK_FORMAT_S8_UINT,
                    tile_px_x,
                    tile_px_y,
                    depth_att.width,
                    depth_att.height,
                    depth_interior,
                    quad_base,
                    pre_live_mask,
                    out_depth_slice,
                    None,
                    false,
                    false,
                    false,
                    false,
                    sys::VK_COMPARE_OP_ALWAYS,
                    true,
                    stencil_face,
                )
            };
            if dirty {
                cache.mark_depth_dirty(sub_idx);
                if state.track_stencil_dirty {
                    unsafe {
                        self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
            }
            if let Some(t0) = t_es {
                crate::stats::STATS
                    .worker_ds_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            pre_live_mask = summary.surviving_mask;
            if pre_live_mask == 0 {
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            w_exec_eff = Self::expand_to_quad_exec(pre_live_mask);
            early_stencil_done = true;
        }

        let skip_ds_after_fs = early_stencil_done
            || state.ds_wave_fn.is_none()
            || (early_z_passed
                && !state.depth_write_enable
                && !state.stencil_test_enable
                && hiz_res != HiZResult::TrivialReject
                && state.depth_compare_op != sys::VK_COMPARE_OP_NEVER);
        // The colors of an earlier tile are this one's too; only the depth ever differs.
        let reuse = skip_ds_after_fs && constant.as_ref().is_some_and(|c| c.shaded);
        if constant.is_some() {
            w_exec_eff = u64::MAX;
        }
        if !skip_fs_no_color_output && !reuse {
            if let Some(ref fs) = pipe.fs {
                let mut active_mask = if color_count > 0 {
                    ((1u16 << color_count) - 1) as u8
                } else {
                    0
                };
                if state.alpha_to_coverage_enable {
                    active_mask |= 1;
                }
                let n_rt = color_count.max(if state.alpha_to_coverage_enable { 1 } else { 0 });
                if n_rt > 0 && (fs.full_color_output_mask & active_mask) != active_mask {
                    for rt in 0..n_rt {
                        if (fs.full_color_output_mask & (1u8 << (rt as u8))) == 0 {
                            unsafe {
                                core::ptr::write_bytes(out_color_ptr.add(rt * 256), 0, 256);
                            }
                        }
                    }
                }
                if color_count > 0
                    && blend_uses_src1(&state.color_blends[0])
                    && !fs.full_dual_src_output
                {
                    unsafe {
                        core::ptr::write_bytes(
                            out_color_ptr.add(MAX_COLOR_ATTACHMENTS * 256),
                            0,
                            256,
                        );
                    }
                }
            }
        }

        let fs_flags = if skip_ds_after_fs {
            FS_FLAG_SKIP_DEPTH
        } else {
            0
        };

        let (sample_pos_x, sample_pos_y) = if state.sample_locations_custom {
            state.sample_locations.offsets_f32[0]
        } else {
            (0.5, 0.5)
        };
        // Filled only where the shader uses them: this runs for every tile.
        let mut sm_in_buf = fs_uses_sample_mask_in.then_some([0u32; 64]);
        let sm_in_ptr = if let Some(sm_in_buf) = &mut sm_in_buf {
            let ww = (state.wave_width as usize).min(64);
            for lane in 0..ww {
                sm_in_buf[lane] = ((pre_live_mask >> lane) & 1) as u32;
            }
            sm_in_buf.as_ptr()
        } else {
            core::ptr::null()
        };
        let mut sm_out_buf = fs_writes_sample_mask.then_some([u32::MAX; 64]);
        let sm_out_ptr = sm_out_buf.as_mut().map_or(core::ptr::null_mut(), |b| b.as_mut_ptr());
        let mut sref_out_buf = fs_writes_stencil_ref.then_some([0u32; 64]);
        let sref_out_ptr = sref_out_buf.as_mut().map_or(core::ptr::null_mut(), |b| b.as_mut_ptr());

        // Execute Cranelift pull-model Fragment Shader.
        let t_fs = if stats_on && !skip_fs_no_color_output && pipe.fs.is_some() {
            *stat_fs_ran += 1;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut live_mask = if reuse {
            pre_live_mask
        } else if !skip_fs_no_color_output {
            if let Some(ref fs) = pipe.fs {
                if !state.fs_invocations_counter.is_null() {
                    unsafe {
                        (*state.fs_invocations_counter)
                            .fetch_add(pre_live_mask.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                let mut ctx = FragmentWaveContext {
                    wave_width: state.wave_width,
                    quad_base,
                    tile_px_x,
                    tile_px_y,
                    exec_mask: w_exec_eff,
                    live_mask: pre_live_mask,
                    tri: tri as *const _,
                    z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
                    out_color: out_color_ptr,
                    out_depth: out_depth_ptr,
                    descriptors: &state.descriptors as *const DescriptorTable,
                    push_constants: state.push_constants.as_ptr(),
                    push_constants_size: state.push_constants_size,
                    flags: fs_flags,
                    sample_id: 0,
                    sample_pos_x,
                    sample_pos_y,
                    sample_locs_xy: [
                        sample_pos_x,
                        sample_pos_y,
                        sample_pos_x,
                        sample_pos_y,
                        sample_pos_x,
                        sample_pos_y,
                        sample_pos_x,
                        sample_pos_y,
                    ],
                    sample_mask_in: sm_in_ptr,
                    sample_mask_out: sm_out_ptr,
                    out_stencil_ref: sref_out_ptr,
                    centroid_dx: core::ptr::null(),
                    centroid_dy: core::ptr::null(),
                    view_index: state.view_index,
                };
                let fs = state.fs_version.as_ref().unwrap_or(fs);
                let entry = if let Some(fast_fn) = fs.fast_affine_nodepth_fn {
                    if state.wave_width == 64
                        && quad_base == 0
                        && w_exec_eff == u64::MAX
                        && skip_ds_after_fs
                        && !state.sample_locations_custom
                        && tri.q1 == tri.q0
                        && tri.q2 == tri.q0
                        && tri.q0.abs() >= 1e-20
                    {
                        fast_fn
                    } else {
                        fs.entry_fn
                    }
                } else {
                    fs.entry_fn
                };
                unsafe {
                    entry(&mut ctx);
                }
                if let Some(c) = constant.as_deref_mut() {
                    c.shaded = true;
                }
                ctx.live_mask
            } else {
                if !skip_ds_after_fs && format_has_depth(depth_att.format) {
                    let mut m = pre_live_mask;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[(quad_base as usize) + (lane >> 2)];
                        let px = (tile_px_x + (qx as i32) + ((lane & 1) as i32)) as f32 + sample_pos_x;
                        let py =
                            (tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32)) as f32 + sample_pos_y;
                        unsafe {
                            *out_depth_ptr.add(lane) = tri.eval_depth_at(px, py);
                        }
                    }
                }
                pre_live_mask
            }
        } else {
            if !skip_ds_after_fs && format_has_depth(depth_att.format) {
                let mut m = pre_live_mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let (qx, qy) = Z_ORDER_QUAD_OFFSETS[(quad_base as usize) + (lane >> 2)];
                    let px = (tile_px_x + (qx as i32) + ((lane & 1) as i32)) as f32 + sample_pos_x;
                    let py =
                        (tile_px_y + (qy as i32) + (((lane >> 1) & 1) as i32)) as f32 + sample_pos_y;
                    unsafe {
                        *out_depth_ptr.add(lane) = tri.eval_depth_at(px, py);
                    }
                }
            }
            pre_live_mask
        };
        if let Some(t0) = t_fs {
            crate::stats::STATS
                .worker_fs_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if kill == crate::stats::KillStage::AfterFs {
            return None;
        }

        if state.alpha_to_coverage_enable && pipe.fs.is_some() && live_mask != 0 {
            let mut m = live_mask;
            let mut next = 0u64;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let a = unsafe { *out_color_ptr.add(192 + lane) };
                if a >= 0.5 {
                    next |= 1u64 << lane;
                }
            }
            live_mask = next;
        }
        if let (Some(sm_out_buf), true) = (&sm_out_buf, live_mask != 0) {
            let mut m = live_mask;
            let mut next = 0u64;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                if (sm_out_buf[lane] & 1) != 0 {
                    next |= 1u64 << lane;
                }
            }
            live_mask = next;
        }
        if live_mask == 0 {
            return None;
        }
        if state.alpha_to_one_enable && pipe.fs.is_some() {
            for rt in 0..color_count {
                if (fs_color_mask & (1u8 << (rt as u8))) == 0 {
                    continue;
                }
                // Vulkan spec §27.6: alpha-to-one does NOT apply to integer color attachments.
                if crate::rop::is_integer_color_format(state.color_targets[rt].format) {
                    continue;
                }
                let a_base = rt * 256 + 192;
                let mut m = live_mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    unsafe {
                        *out_color_ptr.add(a_base + lane) = 1.0;
                    }
                }
            }
        }

        // Wave-level Depth/Stencil ROP.
        let t_ds = if stats_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut depth_write_info = None;
        let surviving_mask = if skip_ds_after_fs {
            live_mask
        } else if let Some(ds_fn) = state.ds_wave_fn {
            let stencil_face = if tri.is_front_facing != 0 {
                &state.stencil_front
            } else {
                &state.stencil_back
            };
            let out_depth_slice: &[f32; 64] = unsafe { &*(out_depth_ptr as *const [f32; 64]) };
            let out_sref_opt = sref_out_buf.as_ref();
            let summary = if use_depth_cache {
                #[cfg(feature = "workload-hist")]
                {
                    let ds_mode = (u8::from(state.depth_test_enable))
                        | ((u8::from(state.stencil_test_enable)) << 1);
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::RopDs,
                        vrooom_jit::hist::FbPath::TileCacheFast,
                        depth_att.format,
                        1,
                        ds_mode,
                        false,
                        false,
                        1,
                        live_mask.count_ones() as u64,
                    );
                }
                let overwrite_all = depth_interior
                    && quad_base == 0
                    && live_mask == u64::MAX
                    && !state.stencil_test_enable
                    && state.depth_test_enable
                    && state.depth_write_enable
                    && (early_z_passed || state.depth_compare_op == sys::VK_COMPARE_OP_ALWAYS)
                    && hiz_res != HiZResult::TrivialReject
                    && depth_att.format != sys::VK_FORMAT_D24_UNORM_S8_UINT
                    && depth_att.format != sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
                let (s, dirty) = unsafe {
                    let z_tile_ptr = cache.get_depth_tile_ptr_mut(
                        sub_idx,
                        tile_px_x,
                        tile_px_y,
                        depth_interior,
                        overwrite_all,
                    );
                    ds_wave_tile_1x(
                        z_tile_ptr,
                        depth_att.format,
                        tile_px_x,
                        tile_px_y,
                        depth_att.width,
                        depth_att.height,
                        depth_interior,
                        quad_base,
                        live_mask,
                        out_depth_slice,
                        out_sref_opt,
                        early_z_passed,
                        hiz_res == HiZResult::TrivialReject,
                        state.depth_test_enable,
                        state.depth_write_enable,
                        state.depth_compare_op,
                        state.stencil_test_enable,
                        stencil_face,
                    )
                };
                if dirty {
                    cache.mark_depth_dirty(sub_idx);
                    if state.track_stencil_dirty {
                        unsafe {
                            self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                        }
                    }
                }
                s
            } else {
                #[cfg(feature = "workload-hist")]
                {
                    let ds_mode = (u8::from(state.depth_test_enable))
                        | ((u8::from(state.stencil_test_enable)) << 1);
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::RopDs,
                        vrooom_jit::hist::FbPath::DirectFbFast,
                        depth_att.format,
                        1,
                        ds_mode,
                        false,
                        false,
                        1,
                        live_mask.count_ones() as u64,
                    );
                }
                if state.track_stencil_dirty {
                    unsafe {
                        self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
                unsafe {
                    ds_fn(
                        &depth_att,
                        tile_px_x,
                        tile_px_y,
                        quad_base,
                        live_mask,
                        out_depth_slice,
                        out_sref_opt,
                        early_z_passed,
                        hiz_res == HiZResult::TrivialReject,
                        state.depth_test_enable,
                        state.depth_write_enable,
                        state.depth_compare_op,
                        stencil_face,
                    )
                }
            };
            if summary.wrote_any_depth {
                depth_write_info = Some((
                    summary.written_z_min,
                    summary.written_z_max,
                    summary.written_depth_count,
                ));
            }
            summary.surviving_mask
        } else {
            live_mask
        };
        if let Some(t0) = t_ds {
            crate::stats::STATS
                .worker_ds_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if surviving_mask != 0 {
                *stat_ds_surv += 1;
            }
        }

        if surviving_mask != 0 && !state.occlusion_query_counter.is_null() {
            unsafe {
                (*state.occlusion_query_counter)
                    .fetch_add(surviving_mask.count_ones() as u64, Ordering::Relaxed);
            }
        }

        // Wave-level Color ROP writeback across all active MRT attachments.
        if kill != crate::stats::KillStage::AfterDs
            && surviving_mask != 0
            && pipe.fs.is_some()
            && !skip_fs_no_color_output
        {
            let t_rop = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            for rt in 0..color_count {
                if (fs_color_mask & (1u8 << (rt as u8))) == 0
                    || (state.color_blends[rt].write_mask & 0xF) == 0
                {
                    continue;
                }
                let base = rt * 256;
                let rt_soa: &[f32; 256] =
                    unsafe { &*(out_color_ptr.add(base) as *const [f32; 256]) };
                if is_noop_alpha_over_wave(
                    state.color_targets[rt].format,
                    &state.color_blends[rt],
                    pipe.logic_op_enable,
                    surviving_mask,
                    rt_soa,
                    state.alpha_to_one_enable,
                ) {
                    continue;
                }
                if state.track_subpass_dirty {
                    unsafe {
                        self.subpass_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
                let src1_ptr = if rt == 0 {
                    unsafe { out_color_ptr.add(MAX_COLOR_ATTACHMENTS * 256) as *const f32 }
                } else {
                    core::ptr::null()
                };
                if (cached_color_mask & (1u8 << rt)) != 0 {
                    if let Some(tile_fn) = state.rt_tile_fns[rt] {
                        let plan = state.color_cache_plans[rt];
                        let att = &state.color_targets[rt];
                        #[cfg(feature = "workload-hist")]
                        {
                            let rmode = crate::rop::classify_rop_mode(
                                att.format,
                                &state.color_blends[rt],
                                pipe.logic_op_enable,
                            );
                            let path = if is_cached_color_32_format(att.format) && rmode != 5 {
                                vrooom_jit::hist::FbPath::TileCacheFast
                            } else {
                                vrooom_jit::hist::FbPath::TileCacheGen
                            };
                            vrooom_jit::hist::record_fb_op(
                                vrooom_jit::hist::FbOpKind::RopColor,
                                path,
                                att.format,
                                1,
                                rmode,
                                false,
                                false,
                                1,
                                surviving_mask.count_ones() as u64,
                            );
                        }
                        let interior =
                            is_tile_interior(tile_px_x, tile_px_y, att.width, att.height);
                        let overwrite_all = interior
                            && quad_base == 0
                            && surviving_mask == u64::MAX
                            && is_opaque_full_blend(&state.color_blends[rt], pipe.logic_op_enable);
                        unsafe {
                            let c_tile_ptr = cache.get_color_tile_ptr_mut(
                                plan.slot as usize,
                                sub_idx,
                                tile_px_x,
                                tile_px_y,
                                interior,
                                overwrite_all,
                            );
                            let packed = constant.as_deref_mut().filter(|_| {
                                rt == 0 && overwrite_all && is_cached_color_32_format(att.format)
                            });
                            let tile = c_tile_ptr as *mut [u32; 64];
                            if let Some(ConstantRun { tile: Some(done), .. }) = packed {
                                *tile = *done;
                                cache.mark_color_slot_dirty(plan.slot as usize, sub_idx);
                                continue;
                            }
                            tile_fn(
                                c_tile_ptr,
                                tile_px_x,
                                tile_px_y,
                                att.width,
                                att.height,
                                interior,
                                quad_base,
                                surviving_mask,
                                rt_soa,
                                src1_ptr,
                                &state.color_blends[rt],
                                state.blend_constants,
                                state.logic_op,
                            );
                            if let Some(c) = packed {
                                c.tile = Some(*tile);
                            }
                        }
                        cache.mark_color_slot_dirty(plan.slot as usize, sub_idx);
                        continue;
                    }
                }
                if let Some(rt_fn) = state.rt_wave_fns[rt] {
                    #[cfg(feature = "workload-hist")]
                    {
                        let att = &state.color_targets[rt];
                        let rmode = crate::rop::classify_rop_mode(
                            att.format,
                            &state.color_blends[rt],
                            pipe.logic_op_enable,
                        );
                        let path = if rmode != 5 {
                            vrooom_jit::hist::FbPath::DirectFbFast
                        } else {
                            vrooom_jit::hist::FbPath::DirectFbGen
                        };
                        vrooom_jit::hist::record_fb_op(
                            vrooom_jit::hist::FbOpKind::RopColor,
                            path,
                            att.format,
                            1,
                            rmode,
                            false,
                            false,
                            1,
                            surviving_mask.count_ones() as u64,
                        );
                    }
                    unsafe {
                        rt_fn(
                            &state.color_targets[rt],
                            tile_px_x,
                            tile_px_y,
                            quad_base,
                            surviving_mask,
                            rt_soa,
                            src1_ptr,
                            &state.color_blends[rt],
                            state.blend_constants,
                            state.logic_op,
                        );
                    }
                }
            }
            if let Some(t0) = t_rop {
                crate::stats::STATS
                    .worker_rop_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        depth_write_info
    }

    /// Execute one 4× MSAA fragment wave inline inside a claimed 64×64 super-tile.
    ///
    /// Supports both:
    /// - **Pixel-rate MSAA** (1 FS pass per wave; interior pixels stay single-sample packed in
    ///   `TileMsaa4` color/Z caches and backend ROP/DS handles per-sample edge/Z-intersection AA)
    /// - **Sample-rate shading** (`sampleShadingEnable` with `minSampleShading > 0.25`, or shaders
    ///   using `gl_SampleID` / `gl_SamplePosition` / `sample` interpolation): repeats covered
    ///   quads up to 4× (one pass per covered sample `s = 0..4`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn execute_fragment_wave_msaa4_inline(
        &self,
        cache: &mut SuperTileCache,
        st_idx: usize,
        sub_idx: usize,
        tile_idx: usize,
        cached_color_mask: u8,
        use_depth_cache: bool,
        state: &GraphicsDrawState,
        pipe: &GraphicsPipelineState,
        tri: &TriangleSetup,
        tile_px_x: i32,
        tile_px_y: i32,
        quad_base: u32,
        w_exec: u64,
        w_live: u64,
        wave_interior_quads: u16,
        sample_cov: &mut [u8; 64],
        hiz_res: HiZResult,
        can_hiz: bool,
        fs_uses_discard: bool,
        color_count: usize,
        fs_color_mask: u8,
        out_color_ptr: *mut f32,
        out_depth_ptr: *mut f32,
        stats_on: bool,
        stat_ez_rej: &mut u64,
        stat_fs_ran: &mut u64,
        stat_ds_surv: &mut u64,
        kill: crate::stats::KillStage,
    ) -> Option<(f32, f32, u32)> {
        let depth_att = state.depth_target;
        let depth_interior =
            use_depth_cache && is_tile_interior(tile_px_x, tile_px_y, depth_att.width, depth_att.height);
        let base_lane = (quad_base as usize) * 4;
        let ww = (state.wave_width as usize).min(64);
        let fs_writes_depth = pipe.fs.as_ref().is_some_and(|fs| fs.writes_depth);
        let fs_writes_sample_mask = pipe.fs.as_ref().is_some_and(|fs| fs.writes_sample_mask);
        let fs_writes_stencil_ref = pipe.fs.as_ref().is_some_and(|fs| fs.writes_stencil_ref);
        let fs_uses_sample_mask_in = pipe.fs.as_ref().is_some_and(|fs| fs.uses_sample_mask_in);
        let fs_uses_centroid = pipe.fs.as_ref().is_some_and(|fs| fs.uses_centroid_interp);
        let fs_has_mem_writes = pipe.fs.as_ref().is_some_and(|fs| fs.has_mem_writes);
        let no_color_writes = (0..color_count).all(|rt| {
            state.color_targets[rt].ptr.is_null() || (state.color_blends[rt].write_mask & 0xF) == 0
        });
        let skip_fs_no_color_output = no_color_writes
            && !fs_uses_discard
            && !fs_writes_depth
            && !fs_writes_stencil_ref
            && !fs_writes_sample_mask
            && !state.alpha_to_coverage_enable
            && !fs_has_mem_writes
            && state.fs_invocations_counter.is_null();
        let fs_forces_sr = pipe.fs.as_ref().is_some_and(|fs| fs.forces_sample_rate());
        let forced_by_state = state.sample_shading_enable && state.min_sample_shading > 0.25;
        let can_coalesce_subpass_sr = !forced_by_state
            && state.subpass_inputs_use_dirty_mask
            && pipe
                .fs
                .as_ref()
                .is_some_and(|fs| fs.sample_id_only_for_subpass_load)
            && unsafe { self.subpass_dirty.is_tile_clean(st_idx, sub_idx) };
        let per_sample_shading = pipe.fs.is_some()
            && !skip_fs_no_color_output
            && !can_coalesce_subpass_sr
            && (fs_forces_sr || forced_by_state);

        let o = state.sample_locations.offsets_f32;
        let sample_locs_xy = [
            o[0].0, o[0].1, o[1].0, o[1].1, o[2].0, o[2].1, o[3].0, o[3].1,
        ];

        // Early-Z wave-level pre-rejection against L1 `TileMsaa4` depth cache.
        let mut pre_live_mask = w_live;
        let mut w_exec_eff = w_exec;
        if state.line_stipple_enable && tri.is_line != 0 {
            pre_live_mask = apply_line_stipple_mask(
                tri,
                tile_px_x,
                tile_px_y,
                quad_base,
                pre_live_mask,
                state.line_stipple_factor,
                state.line_stipple_pattern,
            );
            if pre_live_mask == 0 {
                return None;
            }
        }
        let stencil_face = if tri.is_front_facing != 0 {
            &state.stencil_front
        } else {
            &state.stencil_back
        };
        let stencil_allows_ez =
            !state.stencil_test_enable || stencil_face_allows_early_z_reject(stencil_face);
        let mut early_z_passed = hiz_res == HiZResult::TrivialAccept;
        if can_hiz
            && stencil_allows_ez
            && !fs_uses_discard
            && !state.alpha_to_coverage_enable
            && !fs_writes_sample_mask
            && !fs_uses_sample_mask_in
            && !fs_uses_centroid
            && hiz_res == HiZResult::Indeterminate
            && use_depth_cache
        {
            let t_ez = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            pre_live_mask = unsafe {
                let (z_tile, _z_s8, z_packed) = cache.get_depth_tile_msaa_mut(
                    sub_idx,
                    tile_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                    false,
                );
                early_z_tile_msaa4(
                    z_tile,
                    *z_packed,
                    depth_att.format,
                    state.depth_compare_op,
                    tri,
                    &state.sample_locations,
                    tile_px_x,
                    tile_px_y,
                    depth_att.width,
                    depth_att.height,
                    depth_interior,
                    quad_base,
                    pre_live_mask,
                    sample_cov,
                )
            };
            if let Some(t0) = t_ez {
                crate::stats::STATS
                    .worker_hiz_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if pre_live_mask == 0 {
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            early_z_passed = true;
        }
        if kill == crate::stats::KillStage::AfterHiz {
            return None;
        }

        // Early-Stencil for cached 4× MSAA stencil-only (`VK_FORMAT_S8_UINT`) attachments.
        // Rejects untouched fast-cleared background tiles in O(1) without touching tile cache,
        // and runs `ds_wave_tile_msaa4_s8` before FS to shrink live/exec masks on cover passes.
        let mut early_stencil_done = false;
        if use_depth_cache
            && depth_att.format == sys::VK_FORMAT_S8_UINT
            && state.stencil_test_enable
            && state.ds_wave_fn.is_some()
            && !fs_uses_discard
            && !state.alpha_to_coverage_enable
            && !fs_writes_sample_mask
            && !fs_writes_stencil_ref
            && !fs_uses_sample_mask_in
            && !fs_has_mem_writes
            && state.fs_invocations_counter.is_null()
        {
            let t_es = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            if depth_interior && cache.can_fast_reject_s8_tile(sub_idx, stencil_face) {
                if let Some(t0) = t_es {
                    crate::stats::STATS
                        .worker_ds_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            let (summary, dirty) = unsafe {
                let (s8_tile, z_packed) = cache.get_depth_tile_msaa_s8_mut(
                    sub_idx,
                    tile_idx,
                    tile_px_x,
                    tile_px_y,
                    depth_interior,
                );
                ds_wave_tile_msaa4_s8(
                    s8_tile,
                    z_packed,
                    tile_px_x,
                    tile_px_y,
                    depth_att.width,
                    depth_att.height,
                    depth_interior,
                    quad_base,
                    pre_live_mask,
                    sample_cov,
                    None,
                    true,
                    stencil_face,
                )
            };
            if dirty {
                cache.mark_depth_dirty(sub_idx);
                if state.track_stencil_dirty {
                    unsafe {
                        self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
            }
            if let Some(t0) = t_es {
                crate::stats::STATS
                    .worker_ds_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            pre_live_mask = summary.surviving_mask;
            if pre_live_mask == 0 {
                if stats_on {
                    *stat_ez_rej += 1;
                }
                return None;
            }
            w_exec_eff = Self::expand_to_quad_exec(pre_live_mask);
            early_stencil_done = true;
        }

        let skip_ds_after_fs = early_stencil_done
            || state.ds_wave_fn.is_none()
            || (early_z_passed
                && !state.depth_write_enable
                && !state.stencil_test_enable
                && hiz_res != HiZResult::TrivialReject
                && state.depth_compare_op != sys::VK_COMPARE_OP_NEVER);
        // When the FS does not write gl_FragDepth, MSAA depth is evaluated directly at each
        // sample position in `ds_wave_tile_msaa4`, so skip redundant FS `out_depth` stores!
        let fs_flags = if skip_ds_after_fs || !fs_writes_depth {
            FS_FLAG_SKIP_DEPTH
        } else {
            0
        };
        let stencil_face = if tri.is_front_facing != 0 {
            &state.stencil_front
        } else {
            &state.stencil_back
        };

        let clear_unwritten_colors = |fs: &CompiledFragmentShader| {
            let mut active_mask = if color_count > 0 {
                ((1u16 << color_count) - 1) as u8
            } else {
                0
            };
            if state.alpha_to_coverage_enable {
                active_mask |= 1;
            }
            let n_rt = color_count.max(if state.alpha_to_coverage_enable { 1 } else { 0 });
            if n_rt > 0 && (fs.full_color_output_mask & active_mask) != active_mask {
                for rt in 0..n_rt {
                    if (fs.full_color_output_mask & (1u8 << (rt as u8))) == 0 {
                        unsafe {
                            core::ptr::write_bytes(out_color_ptr.add(rt * 256), 0, 256);
                        }
                    }
                }
            }
            if color_count > 0 && blend_uses_src1(&state.color_blends[0]) && !fs.full_dual_src_output {
                unsafe {
                    core::ptr::write_bytes(
                        out_color_ptr.add(MAX_COLOR_ATTACHMENTS * 256),
                        0,
                        256,
                    );
                }
            }
        };

        // --------------------------------------------------------------------
        // Path A: Sample-Rate Shading (repeat covered quads for s = 0..4)
        // --------------------------------------------------------------------
        if per_sample_shading {
            let fs = pipe.fs.as_ref().unwrap();
            let orig_cov = *sample_cov;
            let mut total_wrote_depth = false;
            let mut total_z_min = f32::INFINITY;
            let mut total_z_max = f32::NEG_INFINITY;
            let mut total_write_cnt = 0u32;

            for s in 0..4usize {
                let s_bit = 1u8 << s;
                let mut s_live = 0u64;
                let mut s_exec = 0u64;
                let mut pass_cov = [0u8; 64];
                let mut m = pre_live_mask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let tlane = base_lane + lane;
                    if tlane < 64 && (sample_cov[tlane] & s_bit) != 0 {
                        s_live |= 1u64 << lane;
                        s_exec |= 0xFu64 << (lane & !3);
                        pass_cov[tlane] = s_bit;
                    }
                }
                if s_live == 0 {
                    continue;
                }

                clear_unwritten_colors(fs);

                let (sx, sy) = o[s];
                let mut sm_in_buf = [0u32; 64];
                let sm_in_ptr = if fs_uses_sample_mask_in {
                    for lane in 0..ww {
                        sm_in_buf[lane] = if ((s_live >> lane) & 1) != 0 {
                            1u32 << s
                        } else {
                            0
                        };
                    }
                    sm_in_buf.as_ptr()
                } else {
                    core::ptr::null()
                };
                let mut sm_out_buf = [u32::MAX; 64];
                let sm_out_ptr = if fs_writes_sample_mask {
                    sm_out_buf.as_mut_ptr()
                } else {
                    core::ptr::null_mut()
                };
                let mut sref_out_buf = [0u32; 64];
                let sref_out_ptr = if fs_writes_stencil_ref {
                    sref_out_buf.as_mut_ptr()
                } else {
                    core::ptr::null_mut()
                };
                let mut c_dx_buf = [0.0f32; 64];
                let mut c_dy_buf = [0.0f32; 64];
                let (c_dx_ptr, c_dy_ptr) = if fs_uses_centroid {
                    for lane in 0..ww {
                        let tlane = base_lane + lane;
                        let cov = if tlane < 64 { orig_cov[tlane] & 0xF } else { 0 };
                        let (cx, cy) = state.sample_locations.centroid_offset_f32(cov);
                        c_dx_buf[lane] = cx - sx;
                        c_dy_buf[lane] = cy - sy;
                    }
                    (c_dx_buf.as_ptr(), c_dy_buf.as_ptr())
                } else {
                    (core::ptr::null(), core::ptr::null())
                };

                let t_fs = if stats_on {
                    *stat_fs_ran += 1;
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                if !state.fs_invocations_counter.is_null() {
                    unsafe {
                        (*state.fs_invocations_counter)
                            .fetch_add(s_live.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                let mut ctx = FragmentWaveContext {
                    wave_width: state.wave_width,
                    quad_base,
                    tile_px_x,
                    tile_px_y,
                    exec_mask: s_exec,
                    live_mask: s_live,
                    tri: tri as *const _,
                    z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
                    out_color: out_color_ptr,
                    out_depth: out_depth_ptr,
                    descriptors: &state.descriptors as *const DescriptorTable,
                    push_constants: state.push_constants.as_ptr(),
                    push_constants_size: state.push_constants_size,
                    flags: fs_flags,
                    sample_id: s as u32,
                    sample_pos_x: sx,
                    sample_pos_y: sy,
                    sample_locs_xy,
                    sample_mask_in: sm_in_ptr,
                    sample_mask_out: sm_out_ptr,
                    out_stencil_ref: sref_out_ptr,
                    centroid_dx: c_dx_ptr,
                    centroid_dy: c_dy_ptr,
                    view_index: state.view_index,
                };
                unsafe {
                    (state.fs_version.as_ref().unwrap_or(fs).entry_fn)(&mut ctx);
                }
                if let Some(t0) = t_fs {
                    crate::stats::STATS
                        .worker_fs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if kill == crate::stats::KillStage::AfterFs {
                    continue;
                }

                let mut live = ctx.live_mask;
                if live != s_live {
                    let mut killed = s_live & !live;
                    while killed != 0 {
                        let lane = killed.trailing_zeros() as usize;
                        killed &= killed - 1;
                        let tlane = base_lane + lane;
                        if tlane < 64 {
                            pass_cov[tlane] = 0;
                        }
                    }
                }
                if state.alpha_to_coverage_enable && live != 0 {
                    let mut km = live;
                    let mut next = 0u64;
                    while km != 0 {
                        let lane = km.trailing_zeros() as usize;
                        km &= km - 1;
                        let tlane = base_lane + lane;
                        let a = unsafe { *out_color_ptr.add(192 + lane) };
                        if (alpha_to_coverage_mask_4x(a) & s_bit) != 0 {
                            next |= 1u64 << lane;
                        } else if tlane < 64 {
                            pass_cov[tlane] = 0;
                        }
                    }
                    live = next;
                }
                if fs_writes_sample_mask && live != 0 {
                    let mut km = live;
                    let mut next = 0u64;
                    while km != 0 {
                        let lane = km.trailing_zeros() as usize;
                        km &= km - 1;
                        let tlane = base_lane + lane;
                        if (sm_out_buf[lane] & (1u32 << s)) != 0 {
                            next |= 1u64 << lane;
                        } else if tlane < 64 {
                            pass_cov[tlane] = 0;
                        }
                    }
                    live = next;
                }
                if live == 0 {
                    continue;
                }

                let t_ds = if stats_on {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                let surv = if skip_ds_after_fs {
                    live
                } else {
                    let out_depth_slice: &[f32; 64] =
                        unsafe { &*(out_depth_ptr as *const [f32; 64]) };
                    let out_sref_opt = if fs_writes_stencil_ref {
                        Some(&sref_out_buf)
                    } else {
                        None
                    };
                    let summary = if use_depth_cache {
                        #[cfg(feature = "workload-hist")]
                        {
                            let ds_mode = (u8::from(state.depth_test_enable))
                                | ((u8::from(state.stencil_test_enable)) << 1);
                            vrooom_jit::hist::record_fb_op(
                                vrooom_jit::hist::FbOpKind::RopDs,
                                vrooom_jit::hist::FbPath::Msaa4TileCache,
                                depth_att.format,
                                4,
                                ds_mode,
                                false,
                                false,
                                1,
                                live.count_ones() as u64,
                            );
                        }
                        let (sum, dirty) = unsafe {
                            if depth_att.format == sys::VK_FORMAT_S8_UINT {
                                let (s8_tile, z_packed) = cache.get_depth_tile_msaa_s8_mut(
                                    sub_idx,
                                    tile_idx,
                                    tile_px_x,
                                    tile_px_y,
                                    depth_interior,
                                );
                                ds_wave_tile_msaa4_s8(
                                    s8_tile,
                                    z_packed,
                                    tile_px_x,
                                    tile_px_y,
                                    depth_att.width,
                                    depth_att.height,
                                    depth_interior,
                                    quad_base,
                                    live,
                                    &mut pass_cov,
                                    out_sref_opt,
                                    state.stencil_test_enable,
                                    stencil_face,
                                )
                            } else {
                                let (z_tile, z_s8, z_packed) = cache.get_depth_tile_msaa_mut(
                                    sub_idx,
                                    tile_idx,
                                    tile_px_x,
                                    tile_px_y,
                                    depth_interior,
                                    false,
                                );
                                ds_wave_tile_msaa4(
                                    z_tile,
                                    z_s8,
                                    z_packed,
                                    depth_att.format,
                                    tile_px_x,
                                    tile_px_y,
                                    depth_att.width,
                                    depth_att.height,
                                    depth_interior,
                                    quad_base,
                                    live,
                                    &mut pass_cov,
                                    out_depth_slice,
                                    out_sref_opt,
                                    fs_writes_depth,
                                    tri,
                                    &state.sample_locations,
                                    early_z_passed,
                                    hiz_res == HiZResult::TrivialReject,
                                    state.depth_test_enable,
                                    state.depth_write_enable,
                                    state.depth_compare_op,
                                    state.stencil_test_enable,
                                    stencil_face,
                                )
                            }
                        };
                        if dirty {
                            cache.mark_depth_dirty(sub_idx);
                            if state.track_stencil_dirty {
                                unsafe {
                                    self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                                }
                            }
                        }
                        sum
                    } else {
                        if state.track_stencil_dirty {
                            unsafe {
                                self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                            }
                        }
                        unsafe {
                            ds_wave_attachment_msaa4_generic(
                                &depth_att,
                                tile_px_x,
                                tile_px_y,
                                quad_base,
                                live,
                                &mut pass_cov,
                                out_depth_slice,
                                out_sref_opt,
                                fs_writes_depth,
                                tri,
                                &state.sample_locations,
                                early_z_passed,
                                hiz_res == HiZResult::TrivialReject,
                                state.depth_test_enable,
                                state.depth_write_enable,
                                state.depth_compare_op,
                                state.stencil_test_enable,
                                stencil_face,
                            )
                        }
                    };
                    if summary.wrote_any_depth {
                        total_wrote_depth = true;
                        total_z_min = total_z_min.min(summary.written_z_min);
                        total_z_max = total_z_max.max(summary.written_z_max);
                        total_write_cnt += summary.written_depth_count;
                    }
                    summary.surviving_mask
                };
                if let Some(t0) = t_ds {
                    crate::stats::STATS
                        .worker_ds_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if surv != 0 {
                        *stat_ds_surv += 1;
                    }
                }

                if surv != 0 && !state.occlusion_query_counter.is_null() {
                    unsafe {
                        (*state.occlusion_query_counter)
                            .fetch_add(surv.count_ones() as u64, Ordering::Relaxed);
                    }
                }

                if kill != crate::stats::KillStage::AfterDs && surv != 0 {
                    let t_rop = if stats_on {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    for rt in 0..color_count {
                        if (fs_color_mask & (1u8 << (rt as u8))) == 0
                            || (state.color_blends[rt].write_mask & 0xF) == 0
                        {
                            continue;
                        }
                        let rt_soa: &[f32; 256] =
                            unsafe { &*(out_color_ptr.add(rt * 256) as *const [f32; 256]) };
                        if is_noop_alpha_over_wave(
                            state.color_targets[rt].format,
                            &state.color_blends[rt],
                            pipe.logic_op_enable,
                            surv,
                            rt_soa,
                            state.alpha_to_one_enable,
                        ) {
                            continue;
                        }
                        if state.track_subpass_dirty {
                            unsafe {
                                self.subpass_dirty.mark_dirty(st_idx, sub_idx);
                            }
                        }
                        let src1_ptr = if rt == 0 {
                            unsafe { out_color_ptr.add(MAX_COLOR_ATTACHMENTS * 256) as *const f32 }
                        } else {
                            core::ptr::null()
                        };
                        if (cached_color_mask & (1u8 << rt)) != 0 {
                            let plan = state.color_cache_plans[rt];
                            let att = &state.color_targets[rt];
                            #[cfg(feature = "workload-hist")]
                            {
                                let rmode = crate::rop::classify_rop_mode(
                                    att.format,
                                    &state.color_blends[rt],
                                    pipe.logic_op_enable,
                                );
                                vrooom_jit::hist::record_fb_op(
                                    vrooom_jit::hist::FbOpKind::RopColor,
                                    vrooom_jit::hist::FbPath::Msaa4TileCache,
                                    att.format,
                                    4,
                                    rmode,
                                    false,
                                    false,
                                    1,
                                    surv.count_ones() as u64,
                                );
                            }
                            let interior =
                                is_tile_interior(tile_px_x, tile_px_y, att.width, att.height);
                            let modified = unsafe {
                                if plan.bpp == 1 {
                                    let (c_tile, c_packed) = cache.get_color_tile_msaa_u8_mut(
                                        plan.slot as usize,
                                        sub_idx,
                                        tile_px_x,
                                        tile_px_y,
                                        interior,
                                        false,
                                    );
                                    write_rt_tile_msaa4_u8(
                                        c_tile,
                                        c_packed,
                                        att.format,
                                        tile_px_x,
                                        tile_px_y,
                                        att.width,
                                        att.height,
                                        interior,
                                        quad_base,
                                        surv,
                                        &pass_cov,
                                        rt_soa,
                                        src1_ptr,
                                        &state.color_blends[rt],
                                        state.blend_constants,
                                        pipe.logic_op_enable,
                                        state.logic_op,
                                        state.alpha_to_one_enable,
                                    )
                                } else {
                                    let (c_tile, c_packed) = cache.get_color_tile_msaa_mut(
                                        plan.slot as usize,
                                        sub_idx,
                                        tile_idx,
                                        tile_px_x,
                                        tile_px_y,
                                        interior,
                                        false,
                                    );
                                    write_rt_tile_msaa4_u32(
                                        c_tile,
                                        c_packed,
                                        att.format,
                                        tile_px_x,
                                        tile_px_y,
                                        att.width,
                                        att.height,
                                        interior,
                                        quad_base,
                                        surv,
                                        &pass_cov,
                                        rt_soa,
                                        src1_ptr,
                                        &state.color_blends[rt],
                                        state.blend_constants,
                                        pipe.logic_op_enable,
                                        state.logic_op,
                                        state.alpha_to_one_enable,
                                    )
                                }
                            };
                            if modified {
                                cache.mark_color_slot_dirty(plan.slot as usize, sub_idx);
                            }
                        } else if !state.color_targets[rt].ptr.is_null() {
                            #[cfg(feature = "workload-hist")]
                            {
                                let att = &state.color_targets[rt];
                                let rmode = crate::rop::classify_rop_mode(
                                    att.format,
                                    &state.color_blends[rt],
                                    pipe.logic_op_enable,
                                );
                                vrooom_jit::hist::record_fb_op(
                                    vrooom_jit::hist::FbOpKind::RopColor,
                                    vrooom_jit::hist::FbPath::Msaa4DirectFb,
                                    att.format,
                                    4,
                                    rmode,
                                    false,
                                    false,
                                    1,
                                    surv.count_ones() as u64,
                                );
                            }
                            unsafe {
                                write_rt_attachment_msaa4_generic(
                                    &state.color_targets[rt],
                                    tile_px_x,
                                    tile_px_y,
                                    quad_base,
                                    surv,
                                    &pass_cov,
                                    rt_soa,
                                    src1_ptr,
                                    &state.color_blends[rt],
                                    state.blend_constants,
                                    pipe.logic_op_enable,
                                    state.logic_op,
                                    state.alpha_to_one_enable,
                                );
                            }
                        }
                    }
                    if let Some(t0) = t_rop {
                        crate::stats::STATS
                            .worker_rop_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }
            }

            return if total_wrote_depth {
                Some((total_z_min, total_z_max, total_write_cnt))
            } else {
                None
            };
        }

        // --------------------------------------------------------------------
        // Path B: Pixel-Rate 4× MSAA (single FS pass per wave; interior stays packed!)
        // --------------------------------------------------------------------
        if !skip_fs_no_color_output {
            if let Some(ref fs) = pipe.fs {
                clear_unwritten_colors(fs);
            }
        }

        let mut sm_in_buf = [0u32; 64];
        let sm_in_ptr = if fs_uses_sample_mask_in {
            for lane in 0..ww {
                let tlane = base_lane + lane;
                sm_in_buf[lane] = if ((pre_live_mask >> lane) & 1) != 0 && tlane < 64 {
                    (sample_cov[tlane] & 0xF) as u32
                } else {
                    0
                };
            }
            sm_in_buf.as_ptr()
        } else {
            core::ptr::null()
        };
        let mut sm_out_buf = [u32::MAX; 64];
        let sm_out_ptr = if fs_writes_sample_mask {
            sm_out_buf.as_mut_ptr()
        } else {
            core::ptr::null_mut()
        };
        let mut sref_out_buf = [0u32; 64];
        let sref_out_ptr = if fs_writes_stencil_ref {
            sref_out_buf.as_mut_ptr()
        } else {
            core::ptr::null_mut()
        };
        let mut c_dx_buf = [0.0f32; 64];
        let mut c_dy_buf = [0.0f32; 64];
        let (c_dx_ptr, c_dy_ptr) = if fs_uses_centroid {
            for lane in 0..ww {
                let tlane = base_lane + lane;
                let cov = if ((pre_live_mask >> lane) & 1) != 0 && tlane < 64 {
                    sample_cov[tlane] & 0xF
                } else {
                    0
                };
                let (cx, cy) = state.sample_locations.centroid_offset_f32(cov);
                c_dx_buf[lane] = cx - 0.5;
                c_dy_buf[lane] = cy - 0.5;
            }
            (c_dx_buf.as_ptr(), c_dy_buf.as_ptr())
        } else {
            (core::ptr::null(), core::ptr::null())
        };

        let t_fs = if stats_on && !skip_fs_no_color_output && pipe.fs.is_some() {
            *stat_fs_ran += 1;
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut live_mask = if !skip_fs_no_color_output {
            if let Some(ref fs) = pipe.fs {
                if !state.fs_invocations_counter.is_null() {
                    unsafe {
                        (*state.fs_invocations_counter)
                            .fetch_add(pre_live_mask.count_ones() as u64, Ordering::Relaxed);
                    }
                }
                let mut ctx = FragmentWaveContext {
                    wave_width: state.wave_width,
                    quad_base,
                    tile_px_x,
                    tile_px_y,
                    exec_mask: w_exec_eff,
                    live_mask: pre_live_mask,
                    tri: tri as *const _,
                    z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
                    out_color: out_color_ptr,
                    out_depth: out_depth_ptr,
                    descriptors: &state.descriptors as *const DescriptorTable,
                    push_constants: state.push_constants.as_ptr(),
                    push_constants_size: state.push_constants_size,
                    flags: fs_flags,
                    sample_id: 0,
                    sample_pos_x: 0.5,
                    sample_pos_y: 0.5,
                    sample_locs_xy,
                    sample_mask_in: sm_in_ptr,
                    sample_mask_out: sm_out_ptr,
                    out_stencil_ref: sref_out_ptr,
                    centroid_dx: c_dx_ptr,
                    centroid_dy: c_dy_ptr,
                    view_index: state.view_index,
                };
                let fs = state.fs_version.as_ref().unwrap_or(fs);
                let entry = if let Some(fast_fn) = fs.fast_affine_nodepth_fn {
                    if state.wave_width == 64
                        && quad_base == 0
                        && w_exec_eff == u64::MAX
                        && !fs_writes_depth
                        && tri.q1 == tri.q0
                        && tri.q2 == tri.q0
                        && tri.q0.abs() >= 1e-20
                    {
                        fast_fn
                    } else {
                        fs.entry_fn
                    }
                } else {
                    fs.entry_fn
                };
                unsafe {
                    entry(&mut ctx);
                }
                ctx.live_mask
            } else {
                pre_live_mask
            }
        } else {
            pre_live_mask
        };
        if let Some(t0) = t_fs {
            crate::stats::STATS
                .worker_fs_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if kill == crate::stats::KillStage::AfterFs {
            return None;
        }

        if live_mask != pre_live_mask {
            let mut killed = pre_live_mask & !live_mask;
            while killed != 0 {
                let lane = killed.trailing_zeros() as usize;
                killed &= killed - 1;
                let tlane = base_lane + lane;
                if tlane < 64 {
                    sample_cov[tlane] = 0;
                }
            }
        }
        if state.alpha_to_coverage_enable && pipe.fs.is_some() && live_mask != 0 {
            let mut m = live_mask;
            let mut next = 0u64;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let tlane = base_lane + lane;
                if tlane >= 64 {
                    continue;
                }
                let a = unsafe { *out_color_ptr.add(192 + lane) };
                let c = sample_cov[tlane] & alpha_to_coverage_mask_4x(a);
                sample_cov[tlane] = c;
                if c != 0 {
                    next |= 1u64 << lane;
                }
            }
            live_mask = next;
        }
        if fs_writes_sample_mask && live_mask != 0 {
            let mut m = live_mask;
            let mut next = 0u64;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let tlane = base_lane + lane;
                if tlane >= 64 {
                    continue;
                }
                let c = sample_cov[tlane] & ((sm_out_buf[lane] & 0xF) as u8);
                sample_cov[tlane] = c;
                if c != 0 {
                    next |= 1u64 << lane;
                }
            }
            live_mask = next;
        }
        if live_mask == 0 {
            return None;
        }

        // Wave-level 4× MSAA Depth/Stencil ROP.
        let t_ds = if stats_on {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut depth_write_info = None;
        let surviving_mask = if skip_ds_after_fs {
            live_mask
        } else {
            let out_depth_slice: &[f32; 64] = unsafe { &*(out_depth_ptr as *const [f32; 64]) };
            let out_sref_opt = if fs_writes_stencil_ref {
                Some(&sref_out_buf)
            } else {
                None
            };
            let summary = if use_depth_cache {
                #[cfg(feature = "workload-hist")]
                {
                    let ds_mode = (u8::from(state.depth_test_enable))
                        | ((u8::from(state.stencil_test_enable)) << 1);
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::RopDs,
                        vrooom_jit::hist::FbPath::Msaa4TileCache,
                        depth_att.format,
                        4,
                        ds_mode,
                        false,
                        false,
                        1,
                        live_mask.count_ones() as u64,
                    );
                }
                let overwrite_all = depth_interior
                    && quad_base == 0
                    && live_mask == u64::MAX
                    && wave_interior_quads == 0xFFFF
                    && !state.alpha_to_coverage_enable
                    && !fs_writes_sample_mask
                    && (state.sample_mask & 0xF) == 0xF
                    && !state.stencil_test_enable
                    && state.depth_test_enable
                    && state.depth_write_enable
                    && (early_z_passed || state.depth_compare_op == sys::VK_COMPARE_OP_ALWAYS)
                    && hiz_res != HiZResult::TrivialReject
                    && depth_att.format != sys::VK_FORMAT_D24_UNORM_S8_UINT
                    && depth_att.format != sys::VK_FORMAT_D32_SFLOAT_S8_UINT
                    && all_sample_cov_full(sample_cov);
                let (s, dirty) = unsafe {
                    if depth_att.format == sys::VK_FORMAT_S8_UINT {
                        let (s8_tile, z_packed) = cache.get_depth_tile_msaa_s8_mut(
                            sub_idx,
                            tile_idx,
                            tile_px_x,
                            tile_px_y,
                            depth_interior,
                        );
                        ds_wave_tile_msaa4_s8(
                            s8_tile,
                            z_packed,
                            tile_px_x,
                            tile_px_y,
                            depth_att.width,
                            depth_att.height,
                            depth_interior,
                            quad_base,
                            live_mask,
                            sample_cov,
                            out_sref_opt,
                            state.stencil_test_enable,
                            stencil_face,
                        )
                    } else {
                        let (z_tile, z_s8, z_packed) = cache.get_depth_tile_msaa_mut(
                            sub_idx,
                            tile_idx,
                            tile_px_x,
                            tile_px_y,
                            depth_interior,
                            overwrite_all,
                        );
                        ds_wave_tile_msaa4(
                            z_tile,
                            z_s8,
                            z_packed,
                            depth_att.format,
                            tile_px_x,
                            tile_px_y,
                            depth_att.width,
                            depth_att.height,
                            depth_interior,
                            quad_base,
                            live_mask,
                            sample_cov,
                            out_depth_slice,
                            out_sref_opt,
                            fs_writes_depth,
                            tri,
                            &state.sample_locations,
                            early_z_passed,
                            hiz_res == HiZResult::TrivialReject,
                            state.depth_test_enable,
                            state.depth_write_enable,
                            state.depth_compare_op,
                            state.stencil_test_enable,
                            stencil_face,
                        )
                    }
                };
                if dirty {
                    cache.mark_depth_dirty(sub_idx);
                    if state.track_stencil_dirty {
                        unsafe {
                            self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                        }
                    }
                }
                s
            } else {
                if state.track_stencil_dirty {
                    unsafe {
                        self.stencil_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
                unsafe {
                    ds_wave_attachment_msaa4_generic(
                        &depth_att,
                        tile_px_x,
                        tile_px_y,
                        quad_base,
                        live_mask,
                        sample_cov,
                        out_depth_slice,
                        out_sref_opt,
                        fs_writes_depth,
                        tri,
                        &state.sample_locations,
                        early_z_passed,
                        hiz_res == HiZResult::TrivialReject,
                        state.depth_test_enable,
                        state.depth_write_enable,
                        state.depth_compare_op,
                        state.stencil_test_enable,
                        stencil_face,
                    )
                }
            };
            if summary.wrote_any_depth {
                depth_write_info = Some((
                    summary.written_z_min,
                    summary.written_z_max,
                    summary.written_depth_count,
                ));
            }
            summary.surviving_mask
        };
        if let Some(t0) = t_ds {
            crate::stats::STATS
                .worker_ds_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if surviving_mask != 0 {
                *stat_ds_surv += 1;
            }
        }

        if surviving_mask != 0 && !state.occlusion_query_counter.is_null() {
            let mut passed_samples = 0u64;
            let mut m = surviving_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let tlane = base_lane + lane;
                if tlane < 64 {
                    passed_samples += (sample_cov[tlane] & 0xF).count_ones() as u64;
                }
            }
            if passed_samples != 0 {
                unsafe {
                    (*state.occlusion_query_counter).fetch_add(passed_samples, Ordering::Relaxed);
                }
            }
        }

        // Wave-level 4× MSAA Color ROP writeback across all active MRT attachments.
        if kill != crate::stats::KillStage::AfterDs
            && surviving_mask != 0
            && pipe.fs.is_some()
            && !skip_fs_no_color_output
        {
            let t_rop = if stats_on {
                Some(std::time::Instant::now())
            } else {
                None
            };
            for rt in 0..color_count {
                if (fs_color_mask & (1u8 << (rt as u8))) == 0
                    || (state.color_blends[rt].write_mask & 0xF) == 0
                {
                    continue;
                }
                let rt_soa: &[f32; 256] =
                    unsafe { &*(out_color_ptr.add(rt * 256) as *const [f32; 256]) };
                if is_noop_alpha_over_wave(
                    state.color_targets[rt].format,
                    &state.color_blends[rt],
                    pipe.logic_op_enable,
                    surviving_mask,
                    rt_soa,
                    state.alpha_to_one_enable,
                ) {
                    continue;
                }
                if state.track_subpass_dirty {
                    unsafe {
                        self.subpass_dirty.mark_dirty(st_idx, sub_idx);
                    }
                }
                let src1_ptr = if rt == 0 {
                    unsafe { out_color_ptr.add(MAX_COLOR_ATTACHMENTS * 256) as *const f32 }
                } else {
                    core::ptr::null()
                };
                if (cached_color_mask & (1u8 << rt)) != 0 {
                    let plan = state.color_cache_plans[rt];
                    let att = &state.color_targets[rt];
                    #[cfg(feature = "workload-hist")]
                    {
                        let rmode = crate::rop::classify_rop_mode(
                            att.format,
                            &state.color_blends[rt],
                            pipe.logic_op_enable,
                        );
                        vrooom_jit::hist::record_fb_op(
                            vrooom_jit::hist::FbOpKind::RopColor,
                            vrooom_jit::hist::FbPath::Msaa4TileCache,
                            att.format,
                            4,
                            rmode,
                            false,
                            false,
                            1,
                            surviving_mask.count_ones() as u64,
                        );
                    }
                    let interior = is_tile_interior(tile_px_x, tile_px_y, att.width, att.height);
                    let overwrite_all = interior
                        && quad_base == 0
                        && surviving_mask == u64::MAX
                        && is_opaque_full_blend(&state.color_blends[rt], pipe.logic_op_enable)
                        && all_sample_cov_full(sample_cov);
                    let modified = unsafe {
                        if plan.bpp == 1 {
                            let (c_tile, c_packed) = cache.get_color_tile_msaa_u8_mut(
                                plan.slot as usize,
                                sub_idx,
                                tile_px_x,
                                tile_px_y,
                                interior,
                                overwrite_all,
                            );
                            write_rt_tile_msaa4_u8(
                                c_tile,
                                c_packed,
                                att.format,
                                tile_px_x,
                                tile_px_y,
                                att.width,
                                att.height,
                                interior,
                                quad_base,
                                surviving_mask,
                                sample_cov,
                                rt_soa,
                                src1_ptr,
                                &state.color_blends[rt],
                                state.blend_constants,
                                pipe.logic_op_enable,
                                state.logic_op,
                                state.alpha_to_one_enable,
                            )
                        } else {
                            let (c_tile, c_packed) = cache.get_color_tile_msaa_mut(
                                plan.slot as usize,
                                sub_idx,
                                tile_idx,
                                tile_px_x,
                                tile_px_y,
                                interior,
                                overwrite_all,
                            );
                            write_rt_tile_msaa4_u32(
                                c_tile,
                                c_packed,
                                att.format,
                                tile_px_x,
                                tile_px_y,
                                att.width,
                                att.height,
                                interior,
                                quad_base,
                                surviving_mask,
                                sample_cov,
                                rt_soa,
                                src1_ptr,
                                &state.color_blends[rt],
                                state.blend_constants,
                                pipe.logic_op_enable,
                                state.logic_op,
                                state.alpha_to_one_enable,
                            )
                        }
                    };
                    if modified {
                        cache.mark_color_slot_dirty(plan.slot as usize, sub_idx);
                    }
                } else if !state.color_targets[rt].ptr.is_null() {
                    #[cfg(feature = "workload-hist")]
                    {
                        let att = &state.color_targets[rt];
                        let rmode = crate::rop::classify_rop_mode(
                            att.format,
                            &state.color_blends[rt],
                            pipe.logic_op_enable,
                        );
                        vrooom_jit::hist::record_fb_op(
                            vrooom_jit::hist::FbOpKind::RopColor,
                            vrooom_jit::hist::FbPath::Msaa4DirectFb,
                            att.format,
                            4,
                            rmode,
                            false,
                            false,
                            1,
                            surviving_mask.count_ones() as u64,
                        );
                    }
                    unsafe {
                        write_rt_attachment_msaa4_generic(
                            &state.color_targets[rt],
                            tile_px_x,
                            tile_px_y,
                            quad_base,
                            surviving_mask,
                            sample_cov,
                            rt_soa,
                            src1_ptr,
                            &state.color_blends[rt],
                            state.blend_constants,
                            pipe.logic_op_enable,
                            state.logic_op,
                            state.alpha_to_one_enable,
                        );
                    }
                }
            }
            if let Some(t0) = t_rop {
                crate::stats::STATS
                    .worker_rop_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }

        depth_write_info
    }
}

/// Convert fragment output alpha `[0, 1]` to a monotonic 4-bit MSAA coverage mask (Vulkan §27.9).
#[inline(always)]
fn alpha_to_coverage_mask_4x(alpha: f32) -> u8 {
    if !(alpha > 0.0) {
        0
    } else if alpha >= 1.0 {
        0xF
    } else {
        let n = (alpha * 4.0 + 0.5) as u32;
        ((1u32 << n.min(4)) - 1) as u8
    }
}

// ============================================================================
// ROP Format Pack/Unpack & Attachment Clear Forwarding (backed by `rop.rs`)
// ============================================================================

#[inline]
fn read_color_pixel(ptr: *const u8, format: sys::VkFormat) -> [f32; 4] {
    read_color_pixel_fast(ptr, format)
}

#[inline]
fn write_color_pixel(ptr: *mut u8, format: sys::VkFormat, rgba: [f32; 4]) {
    write_color_pixel_fast(ptr, format, rgba)
}

pub fn clear_color_attachment(att: &ActiveAttachment, area: PixelRect, rgba: [f32; 4]) {
    clear_color_attachment_fast(att, area, rgba)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DsCopyAspect {
    Whole,
    D24S8Depth,
    D24S8Stencil,
    D32S8Depth,
    D32S8Stencil,
    D16S8Depth,
    D16S8Stencil,
}

#[inline]
fn classify_ds_copy_aspect(format: sys::VkFormat, aspect_mask: u32) -> (DsCopyAspect, usize) {
    let is_depth = (aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    let is_stencil = (aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    match (format, is_depth, is_stencil) {
        (sys::VK_FORMAT_D24_UNORM_S8_UINT, false, true) => (DsCopyAspect::D24S8Stencil, 1),
        (sys::VK_FORMAT_D24_UNORM_S8_UINT, true, false) => (DsCopyAspect::D24S8Depth, 4),
        (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, false, true) => (DsCopyAspect::D32S8Stencil, 1),
        (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, true, false) => (DsCopyAspect::D32S8Depth, 4),
        (sys::VK_FORMAT_D16_UNORM_S8_UINT, false, true) => (DsCopyAspect::D16S8Stencil, 1),
        (sys::VK_FORMAT_D16_UNORM_S8_UINT, true, false) => (DsCopyAspect::D16S8Depth, 2),
        _ => (DsCopyAspect::Whole, 0),
    }
}

pub fn copy_image_to_buffer(
    img: &ImageState,
    dst: &BufferState,
    p: &CmdCopyImageToBufferPayload,
) {
    if dst.bound_ptr.is_null() {
        return;
    }
    let mip = p.mip_level.min(img.mip_levels.saturating_sub(1));
    let (img_ptr, img_size, mw, mh, md, stride, img_bpp, bw, bh, layer_stride, mip_off) =
        if img.plane_count > 1 {
            let pl = ImageState::plane_index_from_aspect(p.aspect_mask)
                .unwrap_or(0)
                .min((img.plane_count - 1) as usize);
            let (pw, ph) = img.plane_dims(pl);
            (
                img.plane_ptrs[pl],
                img.plane_sizes[pl] as usize,
                pw as usize,
                ph as usize,
                1usize,
                img.plane_strides[pl] as usize,
                img.plane_bpps[pl].max(1) as usize,
                1usize,
                1usize,
                img.plane_layer_strides[pl] as usize,
                0usize,
            )
        } else {
            (
                img.bound_ptr,
                img.bound_size as usize,
                ImageState::mip_dim(img.width, mip) as usize,
                ImageState::mip_dim(img.height, mip) as usize,
                ImageState::mip_dim(img.depth, mip) as usize,
                img.mip_stride(mip) as usize,
                img.bpp as usize,
                img.block_w.max(1) as usize,
                img.block_h.max(1) as usize,
                img.layer_stride as usize,
                img.mip_offsets[(mip as usize).min(MAX_MIP_LEVELS - 1)] as usize,
            )
        };
    if img_ptr.is_null() {
        return;
    }
    let m_by = mh.div_ceil(bh);
    let slice_stride = m_by * stride;
    let (ds_aspect, aspect_bpp) = classify_ds_copy_aspect(img.format, p.aspect_mask);
    let buf_bpp = if aspect_bpp != 0 { aspect_bpp } else { img_bpp };
    let w = p.image_extent[0] as usize;
    let h = p.image_extent[1] as usize;
    let d = p.image_extent[2].max(1) as usize;
    let ox = p.image_offset[0].max(0) as usize;
    let oy = p.image_offset[1].max(0) as usize;
    let oz = p.image_offset[2].max(0) as usize;
    if ox >= mw || oy >= mh || oz >= md {
        return;
    }
    let copy_w = w.min(mw - ox);
    let copy_h = h.min(mh - oy);
    let copy_d = d.min(md - oz);
    let copy_bx = copy_w.div_ceil(bw);
    let copy_by = copy_h.div_ceil(bh);
    let obx = ox / bw;
    let oby = oy / bh;
    let dst_row_blocks = if p.buffer_row_length == 0 {
        w.div_ceil(bw)
    } else {
        (p.buffer_row_length as usize).div_ceil(bw)
    };
    let dst_img_block_rows = if p.buffer_image_height == 0 {
        h.div_ceil(bh)
    } else {
        (p.buffer_image_height as usize).div_ceil(bh)
    };
    let Some(dst_row_bytes) = dst_row_blocks.checked_mul(buf_bpp) else {
        return;
    };
    let Some(dst_slice_bytes) = dst_row_bytes.checked_mul(dst_img_block_rows) else {
        return;
    };
    let Some(copy_img_row_bytes) = copy_bx.checked_mul(img_bpp) else {
        return;
    };
    let Some(copy_buf_row_bytes) = copy_bx.checked_mul(buf_bpp) else {
        return;
    };
    let Ok(buf_base_off) = usize::try_from(p.buffer_offset) else {
        return;
    };
    let dst_bound_size = dst.bound_size as usize;
    let layers = p
        .layer_count
        .max(1)
        .min(img.array_layers.saturating_sub(p.base_array_layer));

    let mut buf_slice_idx = 0usize;
    for l in 0..layers {
        let Some(base_off) = ((p.base_array_layer + l) as usize)
            .checked_mul(layer_stride)
            .and_then(|v| v.checked_add(mip_off))
        else {
            break;
        };
        for z in 0..copy_d {
            let Some(img_slice_off) = (oz + z)
                .checked_mul(slice_stride)
                .and_then(|v| base_off.checked_add(v))
            else {
                break;
            };
            let Some(buf_slice_off) = buf_slice_idx
                .checked_mul(dst_slice_bytes)
                .and_then(|v| buf_base_off.checked_add(v))
            else {
                break;
            };
            buf_slice_idx += 1;
            for row in 0..copy_by {
                let Some(src_off) = (oby + row)
                    .checked_mul(stride)
                    .and_then(|v| img_slice_off.checked_add(v))
                    .and_then(|v| obx.checked_mul(img_bpp).and_then(|x| v.checked_add(x)))
                else {
                    break;
                };
                let Some(dst_off) = row
                    .checked_mul(dst_row_bytes)
                    .and_then(|v| buf_slice_off.checked_add(v))
                else {
                    break;
                };
                if src_off.checked_add(copy_img_row_bytes).is_some_and(|e| e <= img_size)
                    && dst_off
                        .checked_add(copy_buf_row_bytes)
                        .is_some_and(|e| e <= dst_bound_size)
                {
                    unsafe {
                        let s_ptr = img_ptr.add(src_off);
                        let d_ptr = dst.bound_ptr.add(dst_off);
                        match ds_aspect {
                            DsCopyAspect::Whole => {
                                core::ptr::copy_nonoverlapping(s_ptr, d_ptr, copy_buf_row_bytes);
                            }
                            DsCopyAspect::D24S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x) = *s_ptr.add(x * 4 + 3);
                                }
                            }
                            DsCopyAspect::D24S8Depth => {
                                for x in 0..copy_w {
                                    let v = core::ptr::read_unaligned(s_ptr.add(x * 4) as *const u32);
                                    core::ptr::write_unaligned(
                                        d_ptr.add(x * 4) as *mut u32,
                                        v & 0x00FF_FFFF,
                                    );
                                }
                            }
                            DsCopyAspect::D32S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x) = *s_ptr.add(x * 8 + 4);
                                }
                            }
                            DsCopyAspect::D32S8Depth => {
                                for x in 0..copy_w {
                                    let v = core::ptr::read_unaligned(s_ptr.add(x * 8) as *const u32);
                                    core::ptr::write_unaligned(d_ptr.add(x * 4) as *mut u32, v);
                                }
                            }
                            DsCopyAspect::D16S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x) = *s_ptr.add(x * 4 + 2);
                                }
                            }
                            DsCopyAspect::D16S8Depth => {
                                for x in 0..copy_w {
                                    let v = core::ptr::read_unaligned(s_ptr.add(x * 4) as *const u16);
                                    core::ptr::write_unaligned(d_ptr.add(x * 2) as *mut u16, v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn copy_buffer_to_image(
    src: &BufferState,
    dst: &ImageState,
    p: &CmdCopyBufferToImagePayload,
) {
    if src.bound_ptr.is_null() {
        return;
    }
    let mip = p.mip_level.min(dst.mip_levels.saturating_sub(1));
    let (img_ptr, img_size, mw, mh, md, stride, img_bpp, bw, bh, layer_stride, mip_off) =
        if dst.plane_count > 1 {
            let pl = ImageState::plane_index_from_aspect(p.aspect_mask)
                .unwrap_or(0)
                .min((dst.plane_count - 1) as usize);
            let (pw, ph) = dst.plane_dims(pl);
            (
                dst.plane_ptrs[pl],
                dst.plane_sizes[pl] as usize,
                pw as usize,
                ph as usize,
                1usize,
                dst.plane_strides[pl] as usize,
                dst.plane_bpps[pl].max(1) as usize,
                1usize,
                1usize,
                dst.plane_layer_strides[pl] as usize,
                0usize,
            )
        } else {
            (
                dst.bound_ptr,
                dst.bound_size as usize,
                ImageState::mip_dim(dst.width, mip) as usize,
                ImageState::mip_dim(dst.height, mip) as usize,
                ImageState::mip_dim(dst.depth, mip) as usize,
                dst.mip_stride(mip) as usize,
                dst.bpp as usize,
                dst.block_w.max(1) as usize,
                dst.block_h.max(1) as usize,
                dst.layer_stride as usize,
                dst.mip_offsets[(mip as usize).min(MAX_MIP_LEVELS - 1)] as usize,
            )
        };
    if img_ptr.is_null() {
        return;
    }
    let m_by = mh.div_ceil(bh);
    let slice_stride = m_by * stride;
    let (ds_aspect, aspect_bpp) = classify_ds_copy_aspect(dst.format, p.aspect_mask);
    let buf_bpp = if aspect_bpp != 0 { aspect_bpp } else { img_bpp };
    let w = p.image_extent[0] as usize;
    let h = p.image_extent[1] as usize;
    let d = p.image_extent[2].max(1) as usize;
    let ox = p.image_offset[0].max(0) as usize;
    let oy = p.image_offset[1].max(0) as usize;
    let oz = p.image_offset[2].max(0) as usize;
    if ox >= mw || oy >= mh || oz >= md {
        return;
    }
    let copy_w = w.min(mw - ox);
    let copy_h = h.min(mh - oy);
    let copy_d = d.min(md - oz);
    let copy_bx = copy_w.div_ceil(bw);
    let copy_by = copy_h.div_ceil(bh);
    let obx = ox / bw;
    let oby = oy / bh;
    let src_row_blocks = if p.buffer_row_length == 0 {
        w.div_ceil(bw)
    } else {
        (p.buffer_row_length as usize).div_ceil(bw)
    };
    let src_img_block_rows = if p.buffer_image_height == 0 {
        h.div_ceil(bh)
    } else {
        (p.buffer_image_height as usize).div_ceil(bh)
    };
    let Some(src_row_bytes) = src_row_blocks.checked_mul(buf_bpp) else {
        return;
    };
    let Some(src_slice_bytes) = src_row_bytes.checked_mul(src_img_block_rows) else {
        return;
    };
    let Some(copy_buf_row_bytes) = copy_bx.checked_mul(buf_bpp) else {
        return;
    };
    let Some(copy_img_row_bytes) = copy_bx.checked_mul(img_bpp) else {
        return;
    };
    let Ok(buf_base_off) = usize::try_from(p.buffer_offset) else {
        return;
    };
    let src_bound_size = src.bound_size as usize;
    let layers = p
        .layer_count
        .max(1)
        .min(dst.array_layers.saturating_sub(p.base_array_layer));

    let mut buf_slice_idx = 0usize;
    let contiguous_whole = ds_aspect == DsCopyAspect::Whole
        && obx == 0
        && copy_buf_row_bytes == stride
        && src_row_bytes == stride;
    for l in 0..layers {
        let Some(base_off) = ((p.base_array_layer + l) as usize)
            .checked_mul(layer_stride)
            .and_then(|v| v.checked_add(mip_off))
        else {
            break;
        };
        for z in 0..copy_d {
            let Some(img_slice_off) = (oz + z)
                .checked_mul(slice_stride)
                .and_then(|v| base_off.checked_add(v))
            else {
                break;
            };
            let Some(buf_slice_off) = buf_slice_idx
                .checked_mul(src_slice_bytes)
                .and_then(|v| buf_base_off.checked_add(v))
            else {
                break;
            };
            buf_slice_idx += 1;
            if contiguous_whole && copy_by > 0 {
                if let (Some(dst_off), Some(total_bytes)) = (
                    oby.checked_mul(stride)
                        .and_then(|v| img_slice_off.checked_add(v)),
                    copy_by.checked_mul(stride),
                ) {
                    if buf_slice_off
                        .checked_add(total_bytes)
                        .is_some_and(|e| e <= src_bound_size)
                        && dst_off
                            .checked_add(total_bytes)
                            .is_some_and(|e| e <= img_size)
                    {
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                src.bound_ptr.add(buf_slice_off),
                                img_ptr.add(dst_off),
                                total_bytes,
                            );
                        }
                        continue;
                    }
                }
            }
            for row in 0..copy_by {
                let Some(src_off) = row
                    .checked_mul(src_row_bytes)
                    .and_then(|v| buf_slice_off.checked_add(v))
                else {
                    break;
                };
                let Some(dst_off) = (oby + row)
                    .checked_mul(stride)
                    .and_then(|v| img_slice_off.checked_add(v))
                    .and_then(|v| obx.checked_mul(img_bpp).and_then(|x| v.checked_add(x)))
                else {
                    break;
                };
                if src_off
                    .checked_add(copy_buf_row_bytes)
                    .is_some_and(|e| e <= src_bound_size)
                    && dst_off
                        .checked_add(copy_img_row_bytes)
                        .is_some_and(|e| e <= img_size)
                {
                    unsafe {
                        let s_ptr = src.bound_ptr.add(src_off);
                        let d_ptr = img_ptr.add(dst_off);
                        match ds_aspect {
                            DsCopyAspect::Whole => {
                                core::ptr::copy_nonoverlapping(s_ptr, d_ptr, copy_buf_row_bytes);
                            }
                            DsCopyAspect::D24S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x * 4 + 3) = *s_ptr.add(x);
                                }
                            }
                            DsCopyAspect::D24S8Depth => {
                                for x in 0..copy_w {
                                    let cur = core::ptr::read_unaligned(d_ptr.add(x * 4) as *const u32);
                                    let dval = core::ptr::read_unaligned(s_ptr.add(x * 4) as *const u32);
                                    core::ptr::write_unaligned(
                                        d_ptr.add(x * 4) as *mut u32,
                                        (cur & 0xFF00_0000) | (dval & 0x00FF_FFFF),
                                    );
                                }
                            }
                            DsCopyAspect::D32S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x * 8 + 4) = *s_ptr.add(x);
                                }
                            }
                            DsCopyAspect::D32S8Depth => {
                                for x in 0..copy_w {
                                    let dval = core::ptr::read_unaligned(s_ptr.add(x * 4) as *const u32);
                                    core::ptr::write_unaligned(d_ptr.add(x * 8) as *mut u32, dval);
                                }
                            }
                            DsCopyAspect::D16S8Stencil => {
                                for x in 0..copy_w {
                                    *d_ptr.add(x * 4 + 2) = *s_ptr.add(x);
                                }
                            }
                            DsCopyAspect::D16S8Depth => {
                                for x in 0..copy_w {
                                    let dval = core::ptr::read_unaligned(s_ptr.add(x * 2) as *const u16);
                                    core::ptr::write_unaligned(d_ptr.add(x * 4) as *mut u16, dval);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn image_aspect_byte_slice(format: sys::VkFormat, aspect_mask: u32, bpp: usize) -> (usize, usize) {
    let is_depth = (aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    let is_stencil = (aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    match (format, is_depth, is_stencil) {
        (sys::VK_FORMAT_D16_UNORM_S8_UINT, true, false) => (0, 2),
        (sys::VK_FORMAT_D16_UNORM_S8_UINT, false, true) => (2, 1),
        (sys::VK_FORMAT_D24_UNORM_S8_UINT, true, false) => (0, 3),
        (sys::VK_FORMAT_D24_UNORM_S8_UINT, false, true) => (3, 1),
        (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, true, false) => (0, 4),
        (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, false, true) => (4, 1),
        _ => (0, bpp),
    }
}

pub fn copy_image(src: &ImageState, dst: &ImageState, p: &CmdCopyImagePayload) {
    // Handle whole multi-plane <-> multi-plane copy when COLOR_BIT (not specific PLANE_n_BIT) is given.
    let src_pl_opt = ImageState::plane_index_from_aspect(p.src_aspect_mask as u32);
    let dst_pl_opt = ImageState::plane_index_from_aspect(p.dst_aspect_mask as u32);
    if src.plane_count > 1 && dst.plane_count > 1 && src_pl_opt.is_none() && dst_pl_opt.is_none() {
        let n_planes = src.plane_count.min(dst.plane_count) as usize;
        for pl in 0..n_planes {
            let mut sub_p = *p;
            let bit = (sys::VK_IMAGE_ASPECT_PLANE_0_BIT << pl) as u16;
            sub_p.src_aspect_mask = bit;
            sub_p.dst_aspect_mask = bit;
            if pl > 0 {
                let dx = src.chroma_div_x.max(1) as i32;
                let dy = src.chroma_div_y.max(1) as i32;
                sub_p.src_offset[0] /= dx;
                sub_p.src_offset[1] /= dy;
                sub_p.dst_offset[0] /= dx;
                sub_p.dst_offset[1] /= dy;
                sub_p.extent[0] = sub_p.extent[0].div_ceil(dx as u32);
                sub_p.extent[1] = sub_p.extent[1].div_ceil(dy as u32);
            }
            copy_image(src, dst, &sub_p);
        }
        return;
    }

    let src_mip = p.src_mip_level.min(src.mip_levels.saturating_sub(1));
    let dst_mip = p.dst_mip_level.min(dst.mip_levels.saturating_sub(1));

    let (s_ptr, s_size, sw, sh, sd, s_stride, s_bpp, s_bw, s_bh, s_layer_stride, s_mip_off) =
        if src.plane_count > 1 {
            let pl = src_pl_opt.unwrap_or(0).min((src.plane_count - 1) as usize);
            let (pw, ph) = src.plane_dims(pl);
            (
                src.plane_ptrs[pl],
                src.plane_sizes[pl] as usize,
                pw as usize,
                ph as usize,
                1usize,
                src.plane_strides[pl] as usize,
                src.plane_bpps[pl].max(1) as usize,
                1usize,
                1usize,
                src.plane_layer_strides[pl] as usize,
                0usize,
            )
        } else {
            (
                src.bound_ptr,
                src.bound_size as usize,
                ImageState::mip_dim(src.width, src_mip) as usize,
                ImageState::mip_dim(src.height, src_mip) as usize,
                ImageState::mip_dim(src.depth, src_mip) as usize,
                src.mip_stride(src_mip) as usize,
                src.bpp as usize,
                src.block_w.max(1) as usize,
                src.block_h.max(1) as usize,
                src.layer_stride as usize,
                src.mip_offsets[(src_mip as usize).min(MAX_MIP_LEVELS - 1)] as usize,
            )
        };
    let (d_ptr, d_size, dw, dh, dd, d_stride, d_bpp, d_bw, d_bh, d_layer_stride, d_mip_off) =
        if dst.plane_count > 1 {
            let pl = dst_pl_opt.unwrap_or(0).min((dst.plane_count - 1) as usize);
            let (pw, ph) = dst.plane_dims(pl);
            (
                dst.plane_ptrs[pl],
                dst.plane_sizes[pl] as usize,
                pw as usize,
                ph as usize,
                1usize,
                dst.plane_strides[pl] as usize,
                dst.plane_bpps[pl].max(1) as usize,
                1usize,
                1usize,
                dst.plane_layer_strides[pl] as usize,
                0usize,
            )
        } else {
            (
                dst.bound_ptr,
                dst.bound_size as usize,
                ImageState::mip_dim(dst.width, dst_mip) as usize,
                ImageState::mip_dim(dst.height, dst_mip) as usize,
                ImageState::mip_dim(dst.depth, dst_mip) as usize,
                dst.mip_stride(dst_mip) as usize,
                dst.bpp as usize,
                dst.block_w.max(1) as usize,
                dst.block_h.max(1) as usize,
                dst.layer_stride as usize,
                dst.mip_offsets[(dst_mip as usize).min(MAX_MIP_LEVELS - 1)] as usize,
            )
        };
    if s_ptr.is_null() || d_ptr.is_null() {
        return;
    }

    let sx = p.src_offset[0].max(0) as usize;
    let sy = p.src_offset[1].max(0) as usize;
    let sz = p.src_offset[2].max(0) as usize;
    let dx = p.dst_offset[0].max(0) as usize;
    let dy = p.dst_offset[1].max(0) as usize;
    let dz = p.dst_offset[2].max(0) as usize;
    if sx >= sw || sy >= sh || sz >= sd || dx >= dw || dy >= dh || dz >= dd {
        return;
    }
    // Vulkan §19.3: `extent` is always expressed in `srcImage` texels.
    let s_bx = sx / s_bw;
    let s_by = sy / s_bh;
    let d_bx = dx / d_bw;
    let d_by = dy / d_bh;
    let copy_bx = (p.extent[0] as usize)
        .min(sw - sx)
        .div_ceil(s_bw)
        .min((dw.div_ceil(d_bw)).saturating_sub(d_bx));
    let copy_by = (p.extent[1] as usize)
        .min(sh - sy)
        .div_ceil(s_bh)
        .min((dh.div_ceil(d_bh)).saturating_sub(d_by));
    let (s_asp_off, s_asp_len) =
        image_aspect_byte_slice(src.format, p.src_aspect_mask as u32, s_bpp);
    let (d_asp_off, d_asp_len) =
        image_aspect_byte_slice(dst.format, p.dst_aspect_mask as u32, d_bpp);
    let whole_pixel_copy =
        s_asp_off == 0 && d_asp_off == 0 && s_asp_len == s_bpp && d_asp_len == d_bpp && s_bpp == d_bpp;
    let elem_bytes = s_asp_len.min(d_asp_len);
    let bpp = s_bpp.min(d_bpp);
    let row_bytes = copy_bx * bpp;
    let s_slice_stride = sh.div_ceil(s_bh) * s_stride;
    let d_slice_stride = dh.div_ceil(d_bh) * d_stride;
    let contiguous_copy = whole_pixel_copy
        && s_bx == 0
        && d_bx == 0
        && s_stride == d_stride
        && row_bytes == s_stride;
    let copy_samples = src.samples.min(dst.samples).max(1) as usize;
    let s_sample_stride = src.sample_stride as usize;
    let d_sample_stride = dst.sample_stride as usize;

    let copy_2d_slice = |s_slice: usize, d_slice: usize| {
        if !whole_pixel_copy {
            for row in 0..copy_by {
                let s_row = s_slice + (s_by + row) * s_stride;
                let d_row = d_slice + (d_by + row) * d_stride;
                for col in 0..copy_bx {
                    let s_off = s_row + (s_bx + col) * s_bpp + s_asp_off;
                    let d_off = d_row + (d_bx + col) * d_bpp + d_asp_off;
                    if s_off + elem_bytes <= s_size && d_off + elem_bytes <= d_size {
                        unsafe {
                            core::ptr::copy(s_ptr.add(s_off), d_ptr.add(d_off), elem_bytes);
                        }
                    }
                }
            }
            return;
        }
        if contiguous_copy && copy_by > 0 {
            let s_off = s_slice + s_by * s_stride;
            let d_off = d_slice + d_by * d_stride;
            let total_bytes = copy_by * s_stride;
            if s_off + total_bytes <= s_size && d_off + total_bytes <= d_size {
                unsafe {
                    core::ptr::copy(s_ptr.add(s_off), d_ptr.add(d_off), total_bytes);
                }
                return;
            }
        }
        for row in 0..copy_by {
            let s_off = s_slice + (s_by + row) * s_stride + s_bx * s_bpp;
            let d_off = d_slice + (d_by + row) * d_stride + d_bx * d_bpp;
            if s_off + row_bytes <= s_size && d_off + row_bytes <= d_size {
                unsafe {
                    core::ptr::copy(s_ptr.add(s_off), d_ptr.add(d_off), row_bytes);
                }
            }
        }
    };

    let src_rem_layers = src.array_layers.saturating_sub(p.src_base_layer);
    let dst_rem_layers = dst.array_layers.saturating_sub(p.dst_base_layer);
    let src_req_layers = if p.layer_count == u32::MAX {
        src_rem_layers
    } else {
        p.layer_count.max(1).min(src_rem_layers)
    };
    let dst_req_layers = if p.dst_layer_count == u32::MAX {
        dst_rem_layers
    } else {
        p.dst_layer_count.max(1).min(dst_rem_layers)
    };

    // Vulkan 1.1 (VK_KHR_maintenance1): copying between 3D and 2D array images maps
    // 3D depth slices to 2D array layers.
    if src.image_type == sys::VK_IMAGE_TYPE_3D && dst.image_type == sys::VK_IMAGE_TYPE_2D {
        let n_slices = (p.extent[2].max(1) as usize)
            .min(sd - sz)
            .min(dst_req_layers as usize);
        let s_base = s_mip_off;
        for i in 0..n_slices {
            let d_base = ((p.dst_base_layer + i as u32) as usize) * d_layer_stride + d_mip_off;
            copy_2d_slice(s_base + (sz + i) * s_slice_stride, d_base);
        }
        return;
    }
    if src.image_type == sys::VK_IMAGE_TYPE_2D && dst.image_type == sys::VK_IMAGE_TYPE_3D {
        let n_slices = (p.extent[2].max(1) as usize)
            .min(dd - dz)
            .min(src_req_layers as usize);
        let d_base = d_mip_off;
        for i in 0..n_slices {
            let s_base = ((p.src_base_layer + i as u32) as usize) * s_layer_stride + s_mip_off;
            copy_2d_slice(s_base, d_base + (dz + i) * d_slice_stride);
        }
        return;
    }

    let copy_d = (p.extent[2].max(1) as usize).min(sd - sz).min(dd - dz);
    let layers = src_req_layers.min(dst_req_layers);
    for l in 0..layers {
        let s_layer_base = ((p.src_base_layer + l) as usize) * s_layer_stride + s_mip_off;
        let d_layer_base = ((p.dst_base_layer + l) as usize) * d_layer_stride + d_mip_off;
        for sample in 0..copy_samples {
            let s_base = s_layer_base + sample * s_sample_stride;
            let d_base = d_layer_base + sample * d_sample_stride;
            for z in 0..copy_d {
                let s_slice = s_base + (sz + z) * s_slice_stride;
                let d_slice = d_base + (dz + z) * d_slice_stride;
                copy_2d_slice(s_slice, d_slice);
            }
        }
    }
}

/// Fast RGBA8 <-> BGRA8 row swizzle with runtime AVX2 (`vpshufb`, 8 px/insn),
/// AArch64 NEON (`vqtbl1q_u8`, 4 px/insn), and scalar tail.
#[inline]
unsafe fn swap_rb_row_u32(src: *const u8, dst: *mut u8, count_px: usize) {
    let mut x = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        use core::sync::atomic::AtomicU8;
        static AVX2_FLAG: AtomicU8 = AtomicU8::new(0);
        let has_avx2 = match AVX2_FLAG.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let h = std::is_x86_feature_detected!("avx2");
                AVX2_FLAG.store(if h { 2 } else { 1 }, Ordering::Relaxed);
                h
            }
        };
        if has_avx2 && count_px >= 8 {
            #[target_feature(enable = "avx2")]
            unsafe fn swap_avx2(src: *const u8, dst: *mut u8, count_px: usize) -> usize {
                use core::arch::x86_64::*;
                let mask = _mm256_setr_epi8(
                    2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                    2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                );
                let mut i = 0usize;
                while i + 8 <= count_px {
                    let v = _mm256_loadu_si256(src.add(i * 4) as *const __m256i);
                    let swz = _mm256_shuffle_epi8(v, mask);
                    _mm256_storeu_si256(dst.add(i * 4) as *mut __m256i, swz);
                    i += 8;
                }
                i
            }
            x = swap_avx2(src, dst, count_px);
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let idx = vld1q_u8([2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15].as_ptr());
        while x + 4 <= count_px {
            let v = vld1q_u8(src.add(x * 4));
            vst1q_u8(dst.add(x * 4), vqtbl1q_u8(v, idx));
            x += 4;
        }
    }
    let s32 = src as *const u32;
    let d32 = dst as *mut u32;
    while x < count_px {
        let px = core::ptr::read_unaligned(s32.add(x));
        let swz = (px & 0xFF00_FF00) | ((px & 0x00FF_0000) >> 16) | ((px & 0x0000_00FF) << 16);
        core::ptr::write_unaligned(d32.add(x), swz);
        x += 1;
    }
}

pub fn blit_image(src: &ImageState, dst: &ImageState, p: &CmdBlitImagePayload) {
    if src.bound_ptr.is_null() || dst.bound_ptr.is_null() {
        return;
    }
    let src_mip = p.src_mip_level.min(src.mip_levels.saturating_sub(1));
    let dst_mip = p.dst_mip_level.min(dst.mip_levels.saturating_sub(1));
    let sw = ImageState::mip_dim(src.width, src_mip) as i32;
    let sh = ImageState::mip_dim(src.height, src_mip) as i32;
    let sd = ImageState::mip_dim(src.depth, src_mip) as i32;
    let dw = ImageState::mip_dim(dst.width, dst_mip) as i32;
    let dh = ImageState::mip_dim(dst.height, dst_mip) as i32;
    let dd = ImageState::mip_dim(dst.depth, dst_mip) as i32;
    let s_stride = src.mip_stride(src_mip) as usize;
    let d_stride = dst.mip_stride(dst_mip) as usize;
    let s_slice_stride = (sh as usize).div_ceil(src.block_h.max(1) as usize) * s_stride;
    let d_slice_stride = (dh as usize) * d_stride;

    let sx0 = p.src_offsets[0][0] as f32;
    let sy0 = p.src_offsets[0][1] as f32;
    let sz0 = p.src_offsets[0][2] as f32;
    let sx1 = p.src_offsets[1][0] as f32;
    let sy1 = p.src_offsets[1][1] as f32;
    let sz1 = p.src_offsets[1][2] as f32;

    let dx0 = p.dst_offsets[0][0];
    let dy0 = p.dst_offsets[0][1];
    let dz0 = p.dst_offsets[0][2];
    let dx1 = p.dst_offsets[1][0];
    let dy1 = p.dst_offsets[1][1];
    let dz1 = p.dst_offsets[1][2];
    let dst_span_x = (dx1 - dx0) as f32;
    let dst_span_y = (dy1 - dy0) as f32;
    let is_3d = src.image_type == sys::VK_IMAGE_TYPE_3D || dst.image_type == sys::VK_IMAGE_TYPE_3D;
    let dst_span_z = if is_3d { (dz1 - dz0) as f32 } else { 1.0 };
    if dst_span_x.abs() < 1e-6 || dst_span_y.abs() < 1e-6 || (is_3d && dst_span_z.abs() < 1e-6) {
        return;
    }

    let d_min_x = dx0.min(dx1).clamp(0, dw);
    let d_max_x = dx0.max(dx1).clamp(0, dw);
    let d_min_y = dy0.min(dy1).clamp(0, dh);
    let d_max_y = dy0.max(dy1).clamp(0, dh);
    let (d_min_z, d_max_z) = if is_3d {
        (dz0.min(dz1).clamp(0, dd), dz0.max(dz1).clamp(0, dd))
    } else {
        (0, 1)
    };
    let linear = p.filter == sys::VK_FILTER_LINEAR as u32;
    let layers = p
        .layer_count
        .max(1)
        .min(src.array_layers.saturating_sub(p.src_base_layer))
        .min(dst.array_layers.saturating_sub(p.dst_base_layer));

    let is_rgba8 = |f: sys::VkFormat| {
        matches!(
            f,
            sys::VK_FORMAT_R8G8B8A8_UNORM
                | sys::VK_FORMAT_R8G8B8A8_SRGB
                | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
                | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
        )
    };
    let is_bgra8 = |f: sys::VkFormat| {
        matches!(
            f,
            sys::VK_FORMAT_B8G8R8A8_UNORM | sys::VK_FORMAT_B8G8R8A8_SRGB
        )
    };
    let is_srgb = |f: sys::VkFormat| {
        matches!(
            f,
            sys::VK_FORMAT_R8G8B8A8_SRGB
                | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
                | sys::VK_FORMAT_B8G8R8A8_SRGB
        )
    };

    // Fast path 1: 1:1 unscaled blit (including Y-flip, e.g. ANGLE/WebGL swapchain present!)
    let src_dx = p.src_offsets[1][0] - p.src_offsets[0][0];
    let src_dy = p.src_offsets[1][1] - p.src_offsets[0][1];
    let dst_dx = dx1 - dx0;
    let dst_dy = dy1 - dy0;
    let exact_1to1_x = src_dx == dst_dx && dst_dx > 0;
    let exact_1to1_y = src_dy.abs() == dst_dy.abs() && dst_dy != 0;
    let same_fmt_exact = src.format == dst.format;
    let swap_rb_exact = ((is_rgba8(src.format) && is_bgra8(dst.format))
        || (is_bgra8(src.format) && is_rgba8(dst.format)))
        && is_srgb(src.format) == is_srgb(dst.format);

    if !is_3d
        && src.layout_kind == IMG_LAYOUT_LINEAR
        && dst.layout_kind == IMG_LAYOUT_LINEAR
        && exact_1to1_x
        && exact_1to1_y
        && (same_fmt_exact || swap_rb_exact)
    {
        let flip_y = (src_dy > 0) != (dst_dy > 0);
        let s_x_start = p.src_offsets[0][0];
        let s_y_min = p.src_offsets[0][1].min(p.src_offsets[1][1]);
        let s_y_max = p.src_offsets[0][1].max(p.src_offsets[1][1]);
        if s_x_start >= 0
            && s_x_start + dst_dx <= sw
            && s_y_min >= 0
            && s_y_max <= sh
            && d_min_x == dx0
            && d_max_x == dx1
            && d_min_y == dy0.min(dy1)
            && d_max_y == dy0.max(dy1)
            && (src.bound_ptr != dst.bound_ptr || (!flip_y && same_fmt_exact))
        {
            let bpp = src.bpp as usize;
            let copy_w = (d_max_x - d_min_x) as usize;
            let row_bytes = copy_w * bpp;
            let rows = (d_max_y - d_min_y) as usize;
            let contiguous_blit = same_fmt_exact
                && !flip_y
                && s_x_start == 0
                && d_min_x == 0
                && s_stride == d_stride
                && row_bytes == s_stride;
            let reverse_rows = src.bound_ptr == dst.bound_ptr && !flip_y && d_min_y > s_y_min;
            for l in 0..layers {
                let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
                let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;
                if contiguous_blit && rows > 0 {
                    let s_off = s_base + (s_y_min as usize) * s_stride;
                    let d_off = d_base + (d_min_y as usize) * d_stride;
                    let total_bytes = rows * s_stride;
                    if s_off
                        .checked_add(total_bytes)
                        .is_some_and(|e| e <= src.bound_size as usize)
                        && d_off
                            .checked_add(total_bytes)
                            .is_some_and(|e| e <= dst.bound_size as usize)
                    {
                        unsafe {
                            core::ptr::copy(
                                src.bound_ptr.add(s_off),
                                dst.bound_ptr.add(d_off),
                                total_bytes,
                            );
                        }
                        continue;
                    }
                }
                for step in 0..rows {
                    let r = if reverse_rows { rows - 1 - step } else { step };
                    let dy = (d_min_y as usize) + r;
                    let sy = if flip_y {
                        (s_y_max as usize) - 1 - r
                    } else {
                        (s_y_min as usize) + r
                    };
                    let s_off = s_base + sy * s_stride + (s_x_start as usize) * bpp;
                    let d_off = d_base + dy * d_stride + (d_min_x as usize) * bpp;
                    if s_off
                        .checked_add(row_bytes)
                        .is_some_and(|e| e <= src.bound_size as usize)
                        && d_off
                            .checked_add(row_bytes)
                            .is_some_and(|e| e <= dst.bound_size as usize)
                    {
                        unsafe {
                            let sp = src.bound_ptr.add(s_off);
                            let dp = dst.bound_ptr.add(d_off);
                            if same_fmt_exact {
                                core::ptr::copy(sp, dp, row_bytes);
                            } else {
                                swap_rb_row_u32(sp, dp, copy_w);
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    // Fast path 1b: exact 2×2 box linear downsample for RGBA8/BGRA8 UNORM (e.g. vkQuake mipmaps!)
    let fast_unorm8 = (src.format == sys::VK_FORMAT_R8G8B8A8_UNORM
        || src.format == sys::VK_FORMAT_B8G8R8A8_UNORM)
        && (dst.format == sys::VK_FORMAT_R8G8B8A8_UNORM
            || dst.format == sys::VK_FORMAT_B8G8R8A8_UNORM);
    if !is_3d
        && linear
        && fast_unorm8
        && src.layout_kind == IMG_LAYOUT_LINEAR
        && dst.layout_kind == IMG_LAYOUT_LINEAR
        && dst_dx > 0
        && dst_dy > 0
        && src_dx == dst_dx * 2
        && src_dy == dst_dy * 2
        && p.src_offsets[0][0] >= 0
        && p.src_offsets[1][0] <= sw
        && p.src_offsets[0][1] >= 0
        && p.src_offsets[1][1] <= sh
        && d_min_x == dx0
        && d_max_x == dx1
        && d_min_y == dy0
        && d_max_y == dy1
    {
        let swap_rb = src.format != dst.format;
        let sx_base = p.src_offsets[0][0] as usize;
        let sy_base = p.src_offsets[0][1] as usize;
        let out_w = dst_dx as usize;
        let out_h = dst_dy as usize;
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn downsample_2x2_row_avx2(
            r0: *const u32,
            r1: *const u32,
            dst: *mut u32,
            count: usize,
            swap_rb: bool,
        ) {
            use core::arch::x86_64::*;
            let mask_rb = _mm256_set1_epi32(0x00FF_00FFu32 as i32);
            let two = _mm256_set1_epi16(2);
            let perm = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
            let swap_shuf = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
            let mut x = 0usize;
            while x + 4 <= count {
                let a = _mm256_loadu_si256(r0.add(x * 2) as *const __m256i);
                let b = _mm256_loadu_si256(r1.add(x * 2) as *const __m256i);
                let a_rb = _mm256_and_si256(a, mask_rb);
                let b_rb = _mm256_and_si256(b, mask_rb);
                let a_ga = _mm256_srli_epi16(a, 8);
                let b_ga = _mm256_srli_epi16(b, 8);
                let v_rb = _mm256_add_epi16(a_rb, b_rb);
                let v_ga = _mm256_add_epi16(a_ga, b_ga);
                let h_rb = _mm256_add_epi16(v_rb, _mm256_srli_epi64(v_rb, 32));
                let h_ga = _mm256_add_epi16(v_ga, _mm256_srli_epi64(v_ga, 32));
                let avg_rb = _mm256_srli_epi16(_mm256_add_epi16(h_rb, two), 2);
                let avg_ga = _mm256_srli_epi16(_mm256_add_epi16(h_ga, two), 2);
                let packed = _mm256_or_si256(avg_rb, _mm256_slli_epi16(avg_ga, 8));
                let mut out128 = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(packed, perm));
                if swap_rb {
                    out128 = _mm_shuffle_epi8(out128, swap_shuf);
                }
                _mm_storeu_si128(dst.add(x) as *mut __m128i, out128);
                x += 4;
            }
            while x < count {
                let p00 = core::ptr::read_unaligned(r0.add(x * 2));
                let p10 = core::ptr::read_unaligned(r0.add(x * 2 + 1));
                let p01 = core::ptr::read_unaligned(r1.add(x * 2));
                let p11 = core::ptr::read_unaligned(r1.add(x * 2 + 1));
                let rb = ((p00 & 0x00FF_00FF)
                    + (p10 & 0x00FF_00FF)
                    + (p01 & 0x00FF_00FF)
                    + (p11 & 0x00FF_00FF)
                    + 0x0002_0002)
                    >> 2;
                let ga = (((p00 >> 8) & 0x00FF_00FF)
                    + ((p10 >> 8) & 0x00FF_00FF)
                    + ((p01 >> 8) & 0x00FF_00FF)
                    + ((p11 >> 8) & 0x00FF_00FF)
                    + 0x0002_0002)
                    >> 2;
                let mut px = (rb & 0x00FF_00FF) | ((ga & 0x00FF_00FF) << 8);
                if swap_rb {
                    px = (px & 0xFF00_FF00)
                        | ((px & 0x00FF_0000) >> 16)
                        | ((px & 0x0000_00FF) << 16);
                }
                core::ptr::write_unaligned(dst.add(x), px);
                x += 1;
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe fn downsample_2x2_row_neon(
            r0: *const u32,
            r1: *const u32,
            dst: *mut u32,
            count: usize,
            swap_rb: bool,
        ) {
            use core::arch::aarch64::*;
            const SWAP_IDX: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
            let swap_shuf = vld1q_u8(SWAP_IDX.as_ptr());
            let mut x = 0usize;
            while x + 4 <= count {
                let row0 = vld2q_u32(r0.add(x * 2));
                let row1 = vld2q_u32(r1.add(x * 2));
                let a0 = vreinterpretq_u8_u32(row0.0);
                let a1 = vreinterpretq_u8_u32(row0.1);
                let b0 = vreinterpretq_u8_u32(row1.0);
                let b1 = vreinterpretq_u8_u32(row1.1);
                let lo = vaddq_u16(
                    vaddl_u8(vget_low_u8(a0), vget_low_u8(a1)),
                    vaddl_u8(vget_low_u8(b0), vget_low_u8(b1)),
                );
                let hi = vaddq_u16(vaddl_high_u8(a0, a1), vaddl_high_u8(b0, b1));
                let mut out = vrshrn_high_n_u16::<2>(vrshrn_n_u16::<2>(lo), hi);
                if swap_rb {
                    out = vqtbl1q_u8(out, swap_shuf);
                }
                vst1q_u8(dst.add(x) as *mut u8, out);
                x += 4;
            }
            while x < count {
                let p00 = core::ptr::read_unaligned(r0.add(x * 2));
                let p10 = core::ptr::read_unaligned(r0.add(x * 2 + 1));
                let p01 = core::ptr::read_unaligned(r1.add(x * 2));
                let p11 = core::ptr::read_unaligned(r1.add(x * 2 + 1));
                let rb = ((p00 & 0x00FF_00FF)
                    + (p10 & 0x00FF_00FF)
                    + (p01 & 0x00FF_00FF)
                    + (p11 & 0x00FF_00FF)
                    + 0x0002_0002)
                    >> 2;
                let ga = (((p00 >> 8) & 0x00FF_00FF)
                    + ((p10 >> 8) & 0x00FF_00FF)
                    + ((p01 >> 8) & 0x00FF_00FF)
                    + ((p11 >> 8) & 0x00FF_00FF)
                    + 0x0002_0002)
                    >> 2;
                let mut px = (rb & 0x00FF_00FF) | ((ga & 0x00FF_00FF) << 8);
                if swap_rb {
                    px = (px & 0xFF00_FF00)
                        | ((px & 0x00FF_0000) >> 16)
                        | ((px & 0x0000_00FF) << 16);
                }
                core::ptr::write_unaligned(dst.add(x), px);
                x += 1;
            }
        }
        for l in 0..layers {
            let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
            let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;
            let s_end = src.bound_size as usize;
            let d_end = dst.bound_size as usize;
            if s_base + (sy_base + out_h * 2).saturating_sub(1) * s_stride + (sx_base + out_w * 2) * 4
                > s_end
                || d_base
                    + ((d_min_y as usize) + out_h).saturating_sub(1) * d_stride
                    + ((d_min_x as usize) + out_w) * 4
                    > d_end
            {
                break;
            }
            unsafe {
                let s_ptr = src.bound_ptr.add(s_base);
                let d_ptr = dst.bound_ptr.add(d_base);
                for r in 0..out_h {
                    let r0 = (s_ptr.add((sy_base + r * 2) * s_stride) as *const u32).add(sx_base);
                    let r1 =
                        (s_ptr.add((sy_base + r * 2 + 1) * s_stride) as *const u32).add(sx_base);
                    let dp = (d_ptr.add(((d_min_y as usize) + r) * d_stride) as *mut u32)
                        .add(d_min_x as usize);
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        downsample_2x2_row_avx2(r0, r1, dp, out_w, swap_rb);
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        downsample_2x2_row_neon(r0, r1, dp, out_w, swap_rb);
                        continue;
                    }
                    #[allow(unreachable_code)]
                    for x in 0..out_w {
                        let p00 = core::ptr::read_unaligned(r0.add(x * 2));
                        let p10 = core::ptr::read_unaligned(r0.add(x * 2 + 1));
                        let p01 = core::ptr::read_unaligned(r1.add(x * 2));
                        let p11 = core::ptr::read_unaligned(r1.add(x * 2 + 1));
                        let rb = ((p00 & 0x00FF_00FF)
                            + (p10 & 0x00FF_00FF)
                            + (p01 & 0x00FF_00FF)
                            + (p11 & 0x00FF_00FF)
                            + 0x0002_0002)
                            >> 2;
                        let ga = (((p00 >> 8) & 0x00FF_00FF)
                            + ((p10 >> 8) & 0x00FF_00FF)
                            + ((p01 >> 8) & 0x00FF_00FF)
                            + ((p11 >> 8) & 0x00FF_00FF)
                            + 0x0002_0002)
                            >> 2;
                        let mut px = (rb & 0x00FF_00FF) | ((ga & 0x00FF_00FF) << 8);
                        if swap_rb {
                            px = (px & 0xFF00_FF00)
                                | ((px & 0x00FF_0000) >> 16)
                                | ((px & 0x0000_00FF) << 16);
                        }
                        core::ptr::write_unaligned(dp.add(x), px);
                    }
                }
            }
        }
        return;
    }

    // Fast path 2: scaled linear/nearest blit between linear UNORM RGBA8/BGRA8 formats
    if !is_3d && fast_unorm8 {
        #[inline(always)]
        fn fast_floor_i32(x: f32) -> i32 {
            let i = x as i32;
            i - ((x < (i as f32)) as i32)
        }
        let swap_rb = src.format != dst.format;
        let inv_dx = (sx1 - sx0) / dst_span_x;
        let inv_dy = (sy1 - sy0) / dst_span_y;
        let max_sx = sw - 1;
        let max_sy = sh - 1;
        for l in 0..layers {
            let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
            let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;
            let s_end = src.bound_size as usize;
            let d_end = dst.bound_size as usize;
            if s_base + (sh as usize).saturating_sub(1) * s_stride + (sw as usize) * 4 > s_end
                || d_base + (d_max_y as usize).saturating_sub(1) * d_stride + (d_max_x as usize) * 4
                    > d_end
            {
                break;
            }
            unsafe {
                let s_ptr = src.bound_ptr.add(s_base);
                let d_ptr = dst.bound_ptr.add(d_base);
                for dy in d_min_y..d_max_y {
                    let sy_f = sy0 + ((dy as f32 + 0.5) - dy0 as f32) * inv_dy;
                    let d_row = d_ptr.add((dy as usize) * d_stride) as *mut u32;
                    if !linear {
                        let sy = fast_floor_i32(sy_f).clamp(0, max_sy) as usize;
                        let s_row = s_ptr.add(sy * s_stride) as *const u32;
                        let mut sx_f = sx0 + ((d_min_x as f32 + 0.5) - dx0 as f32) * inv_dx;
                        for dx in d_min_x..d_max_x {
                            let sx = fast_floor_i32(sx_f).clamp(0, max_sx) as usize;
                            let mut px = core::ptr::read_unaligned(s_row.add(sx));
                            if swap_rb {
                                px = (px & 0xFF00_FF00)
                                    | ((px & 0x00FF_0000) >> 16)
                                    | ((px & 0x0000_00FF) << 16);
                            }
                            core::ptr::write_unaligned(d_row.add(dx as usize), px);
                            sx_f += inv_dx;
                        }
                    } else {
                        let v = sy_f - 0.5;
                        let y0_i = fast_floor_i32(v);
                        let fy = ((v - y0_i as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
                        let iy0 = y0_i.clamp(0, max_sy) as usize;
                        let iy1 = (y0_i + 1).clamp(0, max_sy) as usize;
                        let s_row0 = s_ptr.add(iy0 * s_stride) as *const u32;
                        let s_row1 = s_ptr.add(iy1 * s_stride) as *const u32;
                        let ify = 256 - fy;
                        let mut u = sx0 + ((d_min_x as f32 + 0.5) - dx0 as f32) * inv_dx - 0.5;
                        for dx in d_min_x..d_max_x {
                            let x0_i = fast_floor_i32(u);
                            let fx = ((u - x0_i as f32).clamp(0.0, 1.0) * 256.0 + 0.5) as u32;
                            let ifx = 256 - fx;
                            let ix0 = x0_i.clamp(0, max_sx) as usize;
                            let ix1 = (x0_i + 1).clamp(0, max_sx) as usize;
                            let p00 = core::ptr::read_unaligned(s_row0.add(ix0));
                            let p10 = core::ptr::read_unaligned(s_row0.add(ix1));
                            let p01 = core::ptr::read_unaligned(s_row1.add(ix0));
                            let p11 = core::ptr::read_unaligned(s_row1.add(ix1));
                            let w00 = (ifx * ify) as u64;
                            let w10 = (fx * ify) as u64;
                            let w01 = (ifx * fy) as u64;
                            let w11 = (fx * fy) as u64;
                            let unpack_rb =
                                |p: u32| ((p & 0xFF) as u64) | ((((p >> 16) & 0xFF) as u64) << 32);
                            let unpack_ga =
                                |p: u32| (((p >> 8) & 0xFF) as u64) | (((p >> 24) as u64) << 32);
                            let rb = (unpack_rb(p00) * w00
                                + unpack_rb(p10) * w10
                                + unpack_rb(p01) * w01
                                + unpack_rb(p11) * w11
                                + 0x0000_8000_0000_8000)
                                >> 16;
                            let ga = (unpack_ga(p00) * w00
                                + unpack_ga(p10) * w10
                                + unpack_ga(p01) * w01
                                + unpack_ga(p11) * w11
                                + 0x0000_8000_0000_8000)
                                >> 16;
                            let mut px = (rb as u32 & 0xFF)
                                | ((ga as u32 & 0xFF) << 8)
                                | (((rb >> 32) as u32 & 0xFF) << 16)
                                | (((ga >> 32) as u32 & 0xFF) << 24);
                            if swap_rb {
                                px = (px & 0xFF00_FF00)
                                    | ((px & 0x00FF_0000) >> 16)
                                    | ((px & 0x0000_00FF) << 16);
                            }
                            core::ptr::write_unaligned(d_row.add(dx as usize), px);
                            u += inv_dx;
                        }
                    }
                }
            }
        }
        return;
    }

    for l in 0..layers {
        let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
        let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;

        let read_src = |ix: i32, iy: i32, iz: i32| -> [f32; 4] {
            let cx = ix.clamp(0, sw - 1) as usize;
            let cy = iy.clamp(0, sh - 1) as usize;
            let cz = iz.clamp(0, sd - 1) as usize;
            if src.layout_kind != IMG_LAYOUT_LINEAR {
                let bw = src.block_w.max(1) as usize;
                let bh = src.block_h.max(1) as usize;
                let bx = cx / bw;
                let by = cy / bh;
                let lx = (cx % bw) as u32;
                let ly = (cy % bh) as u32;
                let off = s_base + cz * s_slice_stride + by * s_stride + bx * (src.bpp as usize);
                if off + (src.bpp as usize) <= src.bound_size as usize {
                    let p = unsafe { src.bound_ptr.add(off) };
                    return match src.layout_kind {
                        IMG_LAYOUT_ETC2_EAC => unsafe {
                            etc2::decode_etc2_eac_texel(src.format as u32, p, lx, ly)
                        },
                        IMG_LAYOUT_ASTC_LDR => unsafe {
                            astc::decode_astc_ldr_texel(src.format as u32, p, lx, ly)
                        },
                        _ => [0.0, 0.0, 0.0, 1.0],
                    };
                }
                return [0.0, 0.0, 0.0, 1.0];
            }
            let off = s_base + cz * s_slice_stride + cy * s_stride + cx * (src.bpp as usize);
            if off + (src.bpp as usize) <= src.bound_size as usize {
                read_color_pixel(unsafe { src.bound_ptr.add(off) }, src.format)
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        };

        for dz in d_min_z..d_max_z {
            let sz_f = if is_3d {
                let tz = ((dz as f32 + 0.5) - dz0 as f32) / dst_span_z;
                sz0 + tz * (sz1 - sz0)
            } else {
                0.0
            };
            let d_slice_off = d_base + (dz as usize) * d_slice_stride;
            for dy in d_min_y..d_max_y {
                let ty = ((dy as f32 + 0.5) - dy0 as f32) / dst_span_y;
                let sy_f = sy0 + ty * (sy1 - sy0);
                for dx in d_min_x..d_max_x {
                    let tx = ((dx as f32 + 0.5) - dx0 as f32) / dst_span_x;
                    let sx_f = sx0 + tx * (sx1 - sx0);

                    let rgba = if !linear {
                        read_src(sx_f.floor() as i32, sy_f.floor() as i32, sz_f.floor() as i32)
                    } else {
                        let u = sx_f - 0.5;
                        let v = sy_f - 0.5;
                        let x0 = u.floor() as i32;
                        let y0 = v.floor() as i32;
                        let fx = u - (x0 as f32);
                        let fy = v - (y0 as f32);
                        let sample_slice = |iz: i32| -> [f32; 4] {
                            let c00 = read_src(x0, y0, iz);
                            let c10 = read_src(x0 + 1, y0, iz);
                            let c01 = read_src(x0, y0 + 1, iz);
                            let c11 = read_src(x0 + 1, y0 + 1, iz);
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
                        };
                        if !is_3d || sd <= 1 {
                            sample_slice(0)
                        } else {
                            let w = sz_f - 0.5;
                            let z0 = w.floor() as i32;
                            let fz = w - (z0 as f32);
                            let s0 = sample_slice(z0);
                            let s1 = sample_slice(z0 + 1);
                            let om = 1.0 - fz;
                            [
                                s0[0] * om + s1[0] * fz,
                                s0[1] * om + s1[1] * fz,
                                s0[2] * om + s1[2] * fz,
                                s0[3] * om + s1[3] * fz,
                            ]
                        }
                    };

                    let d_off = d_slice_off + (dy as usize) * d_stride + (dx as usize) * (dst.bpp as usize);
                    if d_off + (dst.bpp as usize) <= dst.bound_size as usize {
                        let out_rgba = clamp_int_for_blit(dst.format, rgba);
                        write_color_pixel(unsafe { dst.bound_ptr.add(d_off) }, dst.format, out_rgba);
                    }
                }
            }
        }
    }
}

/// Clamp integer channels to the destination format's representable range per Vulkan §19.5
/// (`vkCmdBlitImage`). Non-integer and 32-bit integer formats pass through unchanged.
#[inline(always)]
fn clamp_int_for_blit(dst_format: sys::VkFormat, rgba: [f32; 4]) -> [f32; 4] {
    match dst_format {
        sys::VK_FORMAT_R8_UINT
        | sys::VK_FORMAT_R8G8_UINT
        | sys::VK_FORMAT_R8G8B8A8_UINT
        | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
        | sys::VK_FORMAT_B8G8R8A8_UINT => [
            f32::from_bits(rgba[0].to_bits().min(255)),
            f32::from_bits(rgba[1].to_bits().min(255)),
            f32::from_bits(rgba[2].to_bits().min(255)),
            f32::from_bits(rgba[3].to_bits().min(255)),
        ],
        sys::VK_FORMAT_R8_SINT
        | sys::VK_FORMAT_R8G8_SINT
        | sys::VK_FORMAT_R8G8B8A8_SINT
        | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
        | sys::VK_FORMAT_B8G8R8A8_SINT => [
            f32::from_bits((rgba[0].to_bits() as i32).clamp(-128, 127) as u32),
            f32::from_bits((rgba[1].to_bits() as i32).clamp(-128, 127) as u32),
            f32::from_bits((rgba[2].to_bits() as i32).clamp(-128, 127) as u32),
            f32::from_bits((rgba[3].to_bits() as i32).clamp(-128, 127) as u32),
        ],
        sys::VK_FORMAT_R16_UINT
        | sys::VK_FORMAT_R16G16_UINT
        | sys::VK_FORMAT_R16G16B16A16_UINT => [
            f32::from_bits(rgba[0].to_bits().min(65_535)),
            f32::from_bits(rgba[1].to_bits().min(65_535)),
            f32::from_bits(rgba[2].to_bits().min(65_535)),
            f32::from_bits(rgba[3].to_bits().min(65_535)),
        ],
        sys::VK_FORMAT_R16_SINT
        | sys::VK_FORMAT_R16G16_SINT
        | sys::VK_FORMAT_R16G16B16A16_SINT => [
            f32::from_bits((rgba[0].to_bits() as i32).clamp(-32_768, 32_767) as u32),
            f32::from_bits((rgba[1].to_bits() as i32).clamp(-32_768, 32_767) as u32),
            f32::from_bits((rgba[2].to_bits() as i32).clamp(-32_768, 32_767) as u32),
            f32::from_bits((rgba[3].to_bits() as i32).clamp(-32_768, 32_767) as u32),
        ],
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => [
            f32::from_bits(rgba[0].to_bits().min(1023)),
            f32::from_bits(rgba[1].to_bits().min(1023)),
            f32::from_bits(rgba[2].to_bits().min(1023)),
            f32::from_bits(rgba[3].to_bits().min(3)),
        ],
        _ => rgba,
    }
}

pub fn clear_color_image(img: &ImageState, p: &CmdClearColorImagePayload) {
    if img.bound_ptr.is_null() {
        return;
    }
    let base_mip = p.base_mip_level.min(img.mip_levels.saturating_sub(1));
    let rem_mips = img.mip_levels.saturating_sub(base_mip);
    let mips = if p.level_count == u32::MAX {
        rem_mips
    } else {
        p.level_count.min(rem_mips)
    };
    let base_layer = p.base_array_layer.min(img.array_layers.saturating_sub(1));
    let rem_layers = img.array_layers.saturating_sub(base_layer);
    let layers = if p.layer_count == u32::MAX {
        rem_layers
    } else {
        p.layer_count.min(rem_layers)
    };
    for l in base_layer..base_layer + layers {
        for m in base_mip..base_mip + mips {
            let off = img.subresource_offset(m, l) as usize;
            if off >= img.bound_size as usize {
                continue;
            }
            let mw = ImageState::mip_dim(img.width, m);
            let mh = ImageState::mip_dim(img.height, m);
            let md = ImageState::mip_dim(img.depth, m);
            let row_stride = img.mip_stride(m);
            let slice_stride = (mh as usize) * (row_stride as usize);
            for z in 0..md as usize {
                let z_off = off + z * slice_stride;
                if z_off >= img.bound_size as usize {
                    break;
                }
                let att = ActiveAttachment {
                    ptr: unsafe { img.bound_ptr.add(z_off) },
                    width: mw,
                    height: mh,
                    row_stride,
                    bpp: img.bpp,
                    format: img.format,
                    samples: img.samples,
                    sample_stride: img.sample_stride,
                    ..ActiveAttachment::default()
                };
                clear_color_attachment(
                    &att,
                    PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: mw as i32,
                        max_y: mh as i32,
                    },
                    p.color,
                );
            }
        }
    }
}

pub fn clear_depth_stencil_image(img: &ImageState, p: &CmdClearDepthStencilImagePayload) {
    if img.bound_ptr.is_null() {
        return;
    }
    let clear_d = (p.aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    let clear_s = (p.aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    let base_mip = p.base_mip_level.min(img.mip_levels.saturating_sub(1));
    let rem_mips = img.mip_levels.saturating_sub(base_mip);
    let mips = if p.level_count == u32::MAX {
        rem_mips
    } else {
        p.level_count.min(rem_mips)
    };
    let base_layer = p.base_array_layer.min(img.array_layers.saturating_sub(1));
    let rem_layers = img.array_layers.saturating_sub(base_layer);
    let layers = if p.layer_count == u32::MAX {
        rem_layers
    } else {
        p.layer_count.min(rem_layers)
    };
    for l in base_layer..base_layer + layers {
        for m in base_mip..base_mip + mips {
            let off = img.subresource_offset(m, l) as usize;
            if off >= img.bound_size as usize {
                continue;
            }
            let mw = ImageState::mip_dim(img.width, m);
            let mh = ImageState::mip_dim(img.height, m);
            let md = ImageState::mip_dim(img.depth, m);
            let row_stride = img.mip_stride(m);
            let slice_stride = (mh as usize) * (row_stride as usize);
            for z in 0..md as usize {
                let z_off = off + z * slice_stride;
                if z_off >= img.bound_size as usize {
                    break;
                }
                let att = ActiveAttachment {
                    ptr: unsafe { img.bound_ptr.add(z_off) },
                    width: mw,
                    height: mh,
                    row_stride,
                    bpp: img.bpp,
                    format: img.format,
                    samples: img.samples,
                    sample_stride: img.sample_stride,
                    ..ActiveAttachment::default()
                };
                clear_depth_stencil_attachment(
                    &att,
                    PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: mw as i32,
                        max_y: mh as i32,
                    },
                    clear_d,
                    p.depth,
                    clear_s,
                    p.stencil,
                );
            }
        }
    }
}

// ============================================================================
// Vertex Input SOA Gatherer (Zero-Alloc)
// ============================================================================

#[derive(Copy, Clone, Default)]
pub struct ResolvedVertexBuffer {
    pub ptr: *const u8,
    pub size: u64,
}

unsafe impl Send for ResolvedVertexBuffer {}
unsafe impl Sync for ResolvedVertexBuffer {}

#[cold]
#[inline(never)]
fn apply_line_stipple_mask(
    tri: &TriangleSetup,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    factor: u32,
    pattern: u16,
) -> u64 {
    let base_lane = (quad_base as usize) * 4;
    let fac = factor.max(1);
    let mut m = live_mask;
    let mut out = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = (tile_px_x + (qx as i32) + ((tlane & 1) as i32)) as f32 + 0.5;
        let py = (tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32)) as f32 + 0.5;
        let s = (tri.point_min_x * px + tri.point_min_y * py + tri.point_inv_size).max(0.0);
        let bit = ((s as u32) / fac) & 15;
        if ((pattern >> bit) & 1) == 0 {
            out &= !(1u64 << lane);
        }
    }
    out
}

/// Gather vertex input attributes into SOA layout `in_attrs[(location * 4 + comp) * 64 + lane]`.
#[allow(dead_code)]
pub fn gather_vertex_inputs_soa(
    pipe: &GraphicsPipelineState,
    vbs: &[ResolvedVertexBuffer; 16],
    vertex_indices: &[i32; 64],
    lanes: usize,
    instance_idx: u32,
    in_attrs: &mut [f32; MAX_VARYING_SCALARS * 64],
) {
    gather_vertex_inputs_soa_descs(
        &pipe.vertex_bindings,
        &pipe.vertex_attrs,
        pipe.vertex_attr_count,
        vbs,
        vertex_indices,
        lanes,
        instance_idx,
        0,
        pipe.vs.input_loc_mask,
        pipe.vs.input_int_loc_mask,
        in_attrs,
    );
}

/// Fill any declared vertex shader input location that has no bound `VkVertexInputAttributeDescription`
/// with the Vulkan `VK_KHR_maintenance9` default `(0, 0, 0, 1)` value (`1.0` for float, `1u32` for int).
#[inline(always)]
fn fill_unbound_vertex_attrs(
    vs_input_loc_mask: u32,
    vs_input_int_loc_mask: u32,
    bound_mask: u32,
    lanes: usize,
    in_attrs: &mut [f32; MAX_VARYING_SCALARS * 64],
) {
    let mut unbound = vs_input_loc_mask & !bound_mask;
    while unbound != 0 {
        let loc = unbound.trailing_zeros() as usize;
        unbound &= unbound - 1;
        let base_slot = loc * 4;
        if base_slot + 4 > MAX_VARYING_SCALARS {
            break;
        }
        let w_val = if ((vs_input_int_loc_mask >> loc) & 1) != 0 {
            f32::from_bits(1)
        } else {
            1.0
        };
        let s0 = base_slot * 64;
        let s1 = (base_slot + 1) * 64;
        let s2 = (base_slot + 2) * 64;
        let s3 = (base_slot + 3) * 64;
        in_attrs[s0..s0 + lanes].fill(0.0);
        in_attrs[s1..s1 + lanes].fill(0.0);
        in_attrs[s2..s2 + lanes].fill(0.0);
        in_attrs[s3..s3 + lanes].fill(w_val);
    }
}

/// Gather vertex input attributes using explicit binding/attribute descriptor tables
/// (supports static pipeline input, `VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE`,
/// `VK_EXT_vertex_input_dynamic_state`, and instanced `divisor` per Vulkan §22.2).
#[allow(clippy::too_many_arguments)]
/// Gather vertex inputs into 64-lane SOA layout for `batch_insts` consecutive instances,
/// each with `vpi` vertices (`batch_insts * vpi <= 64`).
///
/// When `gather_per_vertex` is `true`, per-vertex attributes are decoded once for `base_vidxs[..vpi]`
/// and replicated across `rep_insts` slots (typically `max_batch`), allowing subsequent batches of
/// the same draw/shard to pass `gather_per_vertex = false` and update ONLY per-instance attributes!
#[allow(clippy::too_many_arguments)]
pub fn gather_vertex_inputs_soa_descs_multi_inst(
    vertex_bindings: &[Option<VertexBindingDesc>; 16],
    vertex_attrs: &[Option<VertexAttrDesc>; 16],
    vertex_attr_count: usize,
    vbs: &[ResolvedVertexBuffer; 16],
    base_vidxs: &[i32],
    vpi: usize,
    batch_insts: usize,
    rep_insts: usize,
    first_instance: u32,
    base_inst_off: u32,
    gather_per_vertex: bool,
    vs_input_loc_mask: u32,
    vs_input_int_loc_mask: u32,
    in_attrs: &mut [f32; MAX_VARYING_SCALARS * 64],
) {
    let mut bound_mask = 0u32;
    for attr_opt in &vertex_attrs[..vertex_attr_count] {
        let Some(attr) = *attr_opt else {
            continue;
        };
        let b_idx = attr.binding as usize;
        if b_idx >= 16 {
            continue;
        }
        let Some(b_desc) = vertex_bindings[b_idx] else {
            continue;
        };
        if attr.location < 32 {
            bound_mask |= 1u32 << attr.location;
        }
        let vb = vbs[b_idx];
        let base_slot = (attr.location as usize) * 4;
        if base_slot + 4 > MAX_VARYING_SCALARS {
            continue;
        }
        let s0 = base_slot * 64;
        let s1 = (base_slot + 1) * 64;
        let s2 = (base_slot + 2) * 64;
        let s3 = (base_slot + 3) * 64;

        if b_desc.input_rate == sys::VK_VERTEX_INPUT_RATE_INSTANCE {
            let stride = b_desc.stride as u64;
            let attr_off = attr.offset as u64;
            for bi in 0..batch_insts {
                let inst_off = base_inst_off.wrapping_add(bi as u32);
                let eff_inst = if b_desc.divisor == 0 {
                    first_instance
                } else if b_desc.divisor == 1 {
                    first_instance.wrapping_add(inst_off)
                } else {
                    first_instance.wrapping_add(inst_off / b_desc.divisor)
                };
                let byte_off = (eff_inst as u64)
                    .saturating_mul(stride)
                    .saturating_add(attr_off);
                let vals = decode_vertex_attr(vb, byte_off, attr.format);
                let lane_base = bi * vpi;
                let end = lane_base + vpi;
                in_attrs[s0 + lane_base..s0 + end].fill(vals[0]);
                in_attrs[s1 + lane_base..s1 + end].fill(vals[1]);
                in_attrs[s2 + lane_base..s2 + end].fill(vals[2]);
                in_attrs[s3 + lane_base..s3 + end].fill(vals[3]);
            }
            continue;
        }

        if !gather_per_vertex {
            continue;
        }

        let stride = b_desc.stride as u64;
        let attr_off = attr.offset as u64;
        for v in 0..vpi {
            let byte_off = (base_vidxs[v].max(0) as u64)
                .saturating_mul(stride)
                .saturating_add(attr_off);
            let vals = decode_vertex_attr(vb, byte_off, attr.format);
            for bi in 0..rep_insts {
                let l = bi * vpi + v;
                in_attrs[s0 + l] = vals[0];
                in_attrs[s1 + l] = vals[1];
                in_attrs[s2 + l] = vals[2];
                in_attrs[s3 + l] = vals[3];
            }
        }
    }
    if gather_per_vertex && (vs_input_loc_mask & !bound_mask) != 0 {
        fill_unbound_vertex_attrs(
            vs_input_loc_mask,
            vs_input_int_loc_mask,
            bound_mask,
            (rep_insts * vpi).min(64),
            in_attrs,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gather_vertex_inputs_soa_descs(
    vertex_bindings: &[Option<VertexBindingDesc>; 16],
    vertex_attrs: &[Option<VertexAttrDesc>; 16],
    vertex_attr_count: usize,
    vbs: &[ResolvedVertexBuffer; 16],
    vertex_indices: &[i32; 64],
    lanes: usize,
    first_instance: u32,
    inst_offset: u32,
    vs_input_loc_mask: u32,
    vs_input_int_loc_mask: u32,
    in_attrs: &mut [f32; MAX_VARYING_SCALARS * 64],
) {
    let mut bound_mask = 0u32;
    for attr_opt in &vertex_attrs[..vertex_attr_count] {
        let Some(attr) = *attr_opt else {
            continue;
        };
        let b_idx = attr.binding as usize;
        if b_idx >= 16 {
            continue;
        }
        let Some(b_desc) = vertex_bindings[b_idx] else {
            continue;
        };
        if attr.location < 32 {
            bound_mask |= 1u32 << attr.location;
        }
        let vb = vbs[b_idx];
        let base_slot = (attr.location as usize) * 4;
        if base_slot + 4 > MAX_VARYING_SCALARS {
            continue;
        }

        // Hoist per-instance attribute decode ONCE outside the lane loop!
        if b_desc.input_rate == sys::VK_VERTEX_INPUT_RATE_INSTANCE {
            // Vulkan §22.2 (VK_KHR_vertex_attribute_divisor):
            // divisor == 0 -> firstInstance; divisor > 0 -> firstInstance + floor(instOffset / divisor).
            let eff_inst = if b_desc.divisor == 0 {
                first_instance
            } else if b_desc.divisor == 1 {
                first_instance.wrapping_add(inst_offset)
            } else {
                first_instance.wrapping_add(inst_offset / b_desc.divisor)
            };
            let byte_off = (eff_inst as u64)
                .saturating_mul(b_desc.stride as u64)
                .saturating_add(attr.offset as u64);
            let vals = decode_vertex_attr(vb, byte_off, attr.format);
            let s0 = base_slot * 64;
            let s1 = (base_slot + 1) * 64;
            let s2 = (base_slot + 2) * 64;
            let s3 = (base_slot + 3) * 64;
            in_attrs[s0..s0 + lanes].fill(vals[0]);
            in_attrs[s1..s1 + lanes].fill(vals[1]);
            in_attrs[s2..s2 + lanes].fill(vals[2]);
            in_attrs[s3..s3 + lanes].fill(vals[3]);
            continue;
        }

        let stride = b_desc.stride as u64;
        let attr_off = attr.offset as u64;
        let s0 = base_slot * 64;
        let s1 = (base_slot + 1) * 64;
        let s2 = (base_slot + 2) * 64;
        let s3 = (base_slot + 3) * 64;

        // Specialized tight loops for the 5 dominant vertex attribute formats (zero format branch/lane!)
        if !vb.ptr.is_null() {
            match attr.format {
                sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                    for lane in 0..lanes {
                        let off = (vertex_indices[lane].max(0) as u64)
                            .saturating_mul(stride)
                            .saturating_add(attr_off);
                        if off + 16 <= vb.size {
                            unsafe {
                                let p = vb.ptr.add(off as usize) as *const f32;
                                in_attrs[s0 + lane] = core::ptr::read_unaligned(p);
                                in_attrs[s1 + lane] = core::ptr::read_unaligned(p.add(1));
                                in_attrs[s2 + lane] = core::ptr::read_unaligned(p.add(2));
                                in_attrs[s3 + lane] = core::ptr::read_unaligned(p.add(3));
                            }
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 1.0;
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_R32G32B32_SFLOAT => {
                    for lane in 0..lanes {
                        let off = (vertex_indices[lane].max(0) as u64)
                            .saturating_mul(stride)
                            .saturating_add(attr_off);
                        if off + 12 <= vb.size {
                            unsafe {
                                let p = vb.ptr.add(off as usize) as *const f32;
                                in_attrs[s0 + lane] = core::ptr::read_unaligned(p);
                                in_attrs[s1 + lane] = core::ptr::read_unaligned(p.add(1));
                                in_attrs[s2 + lane] = core::ptr::read_unaligned(p.add(2));
                                in_attrs[s3 + lane] = 1.0;
                            }
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 1.0;
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_R32G32_SFLOAT => {
                    for lane in 0..lanes {
                        let off = (vertex_indices[lane].max(0) as u64)
                            .saturating_mul(stride)
                            .saturating_add(attr_off);
                        if off + 8 <= vb.size {
                            unsafe {
                                let p = vb.ptr.add(off as usize) as *const f32;
                                in_attrs[s0 + lane] = core::ptr::read_unaligned(p);
                                in_attrs[s1 + lane] = core::ptr::read_unaligned(p.add(1));
                                in_attrs[s2 + lane] = 0.0;
                                in_attrs[s3 + lane] = 1.0;
                            }
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 1.0;
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_R32_SFLOAT => {
                    for lane in 0..lanes {
                        let off = (vertex_indices[lane].max(0) as u64)
                            .saturating_mul(stride)
                            .saturating_add(attr_off);
                        if off + 4 <= vb.size {
                            unsafe {
                                let p = vb.ptr.add(off as usize) as *const f32;
                                in_attrs[s0 + lane] = core::ptr::read_unaligned(p);
                                in_attrs[s1 + lane] = 0.0;
                                in_attrs[s2 + lane] = 0.0;
                                in_attrs[s3 + lane] = 1.0;
                            }
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 1.0;
                        }
                    }
                    continue;
                }
                sys::VK_FORMAT_R8G8B8A8_UNORM => {
                    const INV255: f32 = 1.0 / 255.0;
                    for lane in 0..lanes {
                        let off = (vertex_indices[lane].max(0) as u64)
                            .saturating_mul(stride)
                            .saturating_add(attr_off);
                        if off + 4 <= vb.size {
                            let p = unsafe {
                                core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32)
                            };
                            in_attrs[s0 + lane] = (p & 0xFF) as f32 * INV255;
                            in_attrs[s1 + lane] = ((p >> 8) & 0xFF) as f32 * INV255;
                            in_attrs[s2 + lane] = ((p >> 16) & 0xFF) as f32 * INV255;
                            in_attrs[s3 + lane] = (p >> 24) as f32 * INV255;
                        } else {
                            in_attrs[s0 + lane] = 0.0;
                            in_attrs[s1 + lane] = 0.0;
                            in_attrs[s2 + lane] = 0.0;
                            in_attrs[s3 + lane] = 1.0;
                        }
                    }
                    continue;
                }
                _ => {}
            }
        }

        for lane in 0..lanes {
            let elem_idx = vertex_indices[lane].max(0) as u64;
            let byte_off = elem_idx.saturating_mul(stride).saturating_add(attr_off);
            let vals = decode_vertex_attr(vb, byte_off, attr.format);
            in_attrs[s0 + lane] = vals[0];
            in_attrs[s1 + lane] = vals[1];
            in_attrs[s2 + lane] = vals[2];
            in_attrs[s3 + lane] = vals[3];
        }
    }
    if (vs_input_loc_mask & !bound_mask) != 0 {
        fill_unbound_vertex_attrs(
            vs_input_loc_mask,
            vs_input_int_loc_mask,
            bound_mask,
            lanes,
            in_attrs,
        );
    }
}

#[inline]
fn decode_snorm8(b: u8) -> f32 {
    ((b as i8) as f32 / 127.0).max(-1.0)
}

#[inline]
fn decode_snorm16(v: u16) -> f32 {
    ((v as i16) as f32 / 32767.0).max(-1.0)
}

#[inline]
fn sign_extend_10(v: u32) -> i32 {
    ((v << 22) as i32) >> 22
}

#[inline]
fn sign_extend_2(v: u32) -> i32 {
    ((v << 30) as i32) >> 30
}

#[inline]
fn decode_snorm10(v: u32) -> f32 {
    (sign_extend_10(v) as f32 / 511.0).max(-1.0)
}

#[inline]
fn decode_snorm2(v: u32) -> f32 {
    (sign_extend_2(v) as f32).max(-1.0)
}

#[inline]
fn decode_vertex_attr(vb: ResolvedVertexBuffer, off: u64, fmt: sys::VkFormat) -> [f32; 4] {
    let is_int = matches!(
        fmt,
        sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8_UINT
            | sys::VK_FORMAT_R8G8B8_SINT
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_SINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_SINT_PACK32
            | sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16B16_UINT
            | sys::VK_FORMAT_R16G16B16_SINT
            | sys::VK_FORMAT_R16G16B16A16_UINT
            | sys::VK_FORMAT_R16G16B16A16_SINT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32B32_UINT
            | sys::VK_FORMAT_R32G32B32_SINT
            | sys::VK_FORMAT_R32G32B32A32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
    );
    let mut out = if is_int {
        [
            f32::from_bits(0),
            f32::from_bits(0),
            f32::from_bits(0),
            f32::from_bits(1),
        ]
    } else {
        [0.0f32, 0.0, 0.0, 1.0]
    };
    if vb.ptr.is_null() {
        return out;
    }
    unsafe {
        match fmt {
            // 8-bit 1/2/3/4 components
            sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8B8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32 => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_UNORM => 1,
                    sys::VK_FORMAT_R8G8_UNORM => 2,
                    sys::VK_FORMAT_R8G8B8_UNORM => 3,
                    _ => 4,
                };
                if off + (n as u64) <= vb.size {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = (*p.add(c)) as f32 * (1.0 / 255.0);
                    }
                }
            }
            sys::VK_FORMAT_B8G8R8A8_UNORM => {
                if off + 4 <= vb.size {
                    let p = vb.ptr.add(off as usize);
                    out[0] = (*p.add(2)) as f32 * (1.0 / 255.0);
                    out[1] = (*p.add(1)) as f32 * (1.0 / 255.0);
                    out[2] = (*p) as f32 * (1.0 / 255.0);
                    out[3] = (*p.add(3)) as f32 * (1.0 / 255.0);
                }
            }
            sys::VK_FORMAT_R8_SNORM
            | sys::VK_FORMAT_R8G8_SNORM
            | sys::VK_FORMAT_R8G8B8_SNORM
            | sys::VK_FORMAT_R8G8B8A8_SNORM
            | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32 => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_SNORM => 1,
                    sys::VK_FORMAT_R8G8_SNORM => 2,
                    sys::VK_FORMAT_R8G8B8_SNORM => 3,
                    _ => 4,
                };
                if off + (n as u64) <= vb.size {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = decode_snorm8(*p.add(c));
                    }
                }
            }
            sys::VK_FORMAT_R8_USCALED
            | sys::VK_FORMAT_R8G8_USCALED
            | sys::VK_FORMAT_R8G8B8_USCALED
            | sys::VK_FORMAT_R8G8B8A8_USCALED => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_USCALED => 1,
                    sys::VK_FORMAT_R8G8_USCALED => 2,
                    sys::VK_FORMAT_R8G8B8_USCALED => 3,
                    _ => 4,
                };
                if off + (n as u64) <= vb.size {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = (*p.add(c)) as f32;
                    }
                }
            }
            sys::VK_FORMAT_R8_SSCALED
            | sys::VK_FORMAT_R8G8_SSCALED
            | sys::VK_FORMAT_R8G8B8_SSCALED
            | sys::VK_FORMAT_R8G8B8A8_SSCALED => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_SSCALED => 1,
                    sys::VK_FORMAT_R8G8_SSCALED => 2,
                    sys::VK_FORMAT_R8G8B8_SSCALED => 3,
                    _ => 4,
                };
                if off + (n as u64) <= vb.size {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = (*p.add(c) as i8) as f32;
                    }
                }
            }
            sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8B8_UINT
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32 => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_UINT => 1,
                    sys::VK_FORMAT_R8G8_UINT => 2,
                    sys::VK_FORMAT_R8G8B8_UINT => 3,
                    _ => 4,
                };
                if off + (n as u64) <= vb.size {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = f32::from_bits((*p.add(c)) as u32);
                    }
                }
            }
            sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8_SINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32 => {
                let n = match fmt {
                    sys::VK_FORMAT_R8_SINT => 1,
                    sys::VK_FORMAT_R8G8_SINT => 2,
                    sys::VK_FORMAT_R8G8B8_SINT => 3,
                    _ => 4,
                };
                if off + (n as u64) <= vb.size {
                    let p = vb.ptr.add(off as usize);
                    for c in 0..n {
                        out[c] = f32::from_bits((*p.add(c) as i8 as i32) as u32);
                    }
                }
            }
            // Packed 10/10/10/2 formats
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32 => {
                if off + 4 <= vb.size {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = (v & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[1] = ((v >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[2] = ((v >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[3] = ((v >> 30) & 0x3) as f32 * (1.0 / 3.0);
                }
            }
            sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32 => {
                if off + 4 <= vb.size {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = ((v >> 20) & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[1] = ((v >> 10) & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[2] = (v & 0x3FF) as f32 * (1.0 / 1023.0);
                    out[3] = ((v >> 30) & 0x3) as f32 * (1.0 / 3.0);
                }
            }
            sys::VK_FORMAT_A2B10G10R10_SNORM_PACK32 => {
                if off + 4 <= vb.size {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = decode_snorm10(v & 0x3FF);
                    out[1] = decode_snorm10((v >> 10) & 0x3FF);
                    out[2] = decode_snorm10((v >> 20) & 0x3FF);
                    out[3] = decode_snorm2((v >> 30) & 0x3);
                }
            }
            sys::VK_FORMAT_A2R10G10B10_SNORM_PACK32 => {
                if off + 4 <= vb.size {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = decode_snorm10((v >> 20) & 0x3FF);
                    out[1] = decode_snorm10((v >> 10) & 0x3FF);
                    out[2] = decode_snorm10(v & 0x3FF);
                    out[3] = decode_snorm2((v >> 30) & 0x3);
                }
            }
            sys::VK_FORMAT_A2B10G10R10_UINT_PACK32 => {
                if off + 4 <= vb.size {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = f32::from_bits(v & 0x3FF);
                    out[1] = f32::from_bits((v >> 10) & 0x3FF);
                    out[2] = f32::from_bits((v >> 20) & 0x3FF);
                    out[3] = f32::from_bits((v >> 30) & 0x3);
                }
            }
            sys::VK_FORMAT_A2R10G10B10_UINT_PACK32 => {
                if off + 4 <= vb.size {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = f32::from_bits((v >> 20) & 0x3FF);
                    out[1] = f32::from_bits((v >> 10) & 0x3FF);
                    out[2] = f32::from_bits(v & 0x3FF);
                    out[3] = f32::from_bits((v >> 30) & 0x3);
                }
            }
            sys::VK_FORMAT_A2B10G10R10_SINT_PACK32 => {
                if off + 4 <= vb.size {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = f32::from_bits(sign_extend_10(v & 0x3FF) as u32);
                    out[1] = f32::from_bits(sign_extend_10((v >> 10) & 0x3FF) as u32);
                    out[2] = f32::from_bits(sign_extend_10((v >> 20) & 0x3FF) as u32);
                    out[3] = f32::from_bits(sign_extend_2((v >> 30) & 0x3) as u32);
                }
            }
            sys::VK_FORMAT_A2R10G10B10_SINT_PACK32 => {
                if off + 4 <= vb.size {
                    let v = core::ptr::read_unaligned(vb.ptr.add(off as usize) as *const u32);
                    out[0] = f32::from_bits(sign_extend_10((v >> 20) & 0x3FF) as u32);
                    out[1] = f32::from_bits(sign_extend_10((v >> 10) & 0x3FF) as u32);
                    out[2] = f32::from_bits(sign_extend_10(v & 0x3FF) as u32);
                    out[3] = f32::from_bits(sign_extend_2((v >> 30) & 0x3) as u32);
                }
            }
            // 16-bit 1/2/3/4 components
            sys::VK_FORMAT_R16_UNORM
            | sys::VK_FORMAT_R16G16_UNORM
            | sys::VK_FORMAT_R16G16B16_UNORM
            | sys::VK_FORMAT_R16G16B16A16_UNORM => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_UNORM => 1,
                    sys::VK_FORMAT_R16G16_UNORM => 2,
                    sys::VK_FORMAT_R16G16B16_UNORM => 3,
                    _ => 4,
                };
                if off + (n as u64) * 2 <= vb.size {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = core::ptr::read_unaligned(h.add(c)) as f32 * (1.0 / 65535.0);
                    }
                }
            }
            sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16B16_SNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_SNORM => 1,
                    sys::VK_FORMAT_R16G16_SNORM => 2,
                    sys::VK_FORMAT_R16G16B16_SNORM => 3,
                    _ => 4,
                };
                if off + (n as u64) * 2 <= vb.size {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = decode_snorm16(core::ptr::read_unaligned(h.add(c)));
                    }
                }
            }
            sys::VK_FORMAT_R16_USCALED
            | sys::VK_FORMAT_R16G16_USCALED
            | sys::VK_FORMAT_R16G16B16_USCALED
            | sys::VK_FORMAT_R16G16B16A16_USCALED => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_USCALED => 1,
                    sys::VK_FORMAT_R16G16_USCALED => 2,
                    sys::VK_FORMAT_R16G16B16_USCALED => 3,
                    _ => 4,
                };
                if off + (n as u64) * 2 <= vb.size {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = core::ptr::read_unaligned(h.add(c)) as f32;
                    }
                }
            }
            sys::VK_FORMAT_R16_SSCALED
            | sys::VK_FORMAT_R16G16_SSCALED
            | sys::VK_FORMAT_R16G16B16_SSCALED
            | sys::VK_FORMAT_R16G16B16A16_SSCALED => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_SSCALED => 1,
                    sys::VK_FORMAT_R16G16_SSCALED => 2,
                    sys::VK_FORMAT_R16G16B16_SSCALED => 3,
                    _ => 4,
                };
                if off + (n as u64) * 2 <= vb.size {
                    let h = vb.ptr.add(off as usize) as *const i16;
                    for c in 0..n {
                        out[c] = core::ptr::read_unaligned(h.add(c)) as f32;
                    }
                }
            }
            sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16B16_UINT
            | sys::VK_FORMAT_R16G16B16A16_UINT => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_UINT => 1,
                    sys::VK_FORMAT_R16G16_UINT => 2,
                    sys::VK_FORMAT_R16G16B16_UINT => 3,
                    _ => 4,
                };
                if off + (n as u64) * 2 <= vb.size {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = f32::from_bits(core::ptr::read_unaligned(h.add(c)) as u32);
                    }
                }
            }
            sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16B16_SINT
            | sys::VK_FORMAT_R16G16B16A16_SINT => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_SINT => 1,
                    sys::VK_FORMAT_R16G16_SINT => 2,
                    sys::VK_FORMAT_R16G16B16_SINT => 3,
                    _ => 4,
                };
                if off + (n as u64) * 2 <= vb.size {
                    let h = vb.ptr.add(off as usize) as *const i16;
                    for c in 0..n {
                        out[c] =
                            f32::from_bits((core::ptr::read_unaligned(h.add(c)) as i32) as u32);
                    }
                }
            }
            sys::VK_FORMAT_R16_SFLOAT
            | sys::VK_FORMAT_R16G16_SFLOAT
            | sys::VK_FORMAT_R16G16B16_SFLOAT
            | sys::VK_FORMAT_R16G16B16A16_SFLOAT => {
                let n = match fmt {
                    sys::VK_FORMAT_R16_SFLOAT => 1,
                    sys::VK_FORMAT_R16G16_SFLOAT => 2,
                    sys::VK_FORMAT_R16G16B16_SFLOAT => 3,
                    _ => 4,
                };
                if off + (n as u64) * 2 <= vb.size {
                    let h = vb.ptr.add(off as usize) as *const u16;
                    for c in 0..n {
                        out[c] = f16_to_f32_bits(core::ptr::read_unaligned(h.add(c)));
                    }
                }
            }
            // 32-bit 1/2/3/4 components
            sys::VK_FORMAT_R32_SFLOAT
            | sys::VK_FORMAT_R32G32_SFLOAT
            | sys::VK_FORMAT_R32G32B32_SFLOAT
            | sys::VK_FORMAT_R32G32B32A32_SFLOAT => {
                let n = match fmt {
                    sys::VK_FORMAT_R32_SFLOAT => 1,
                    sys::VK_FORMAT_R32G32_SFLOAT => 2,
                    sys::VK_FORMAT_R32G32B32_SFLOAT => 3,
                    _ => 4,
                };
                if off + (n as u64) * 4 <= vb.size {
                    let p = vb.ptr.add(off as usize) as *const f32;
                    for c in 0..n {
                        out[c] = core::ptr::read_unaligned(p.add(c));
                    }
                }
            }
            sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32B32_SINT
            | sys::VK_FORMAT_R32G32B32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
            | sys::VK_FORMAT_R32G32B32A32_UINT => {
                let n = match fmt {
                    sys::VK_FORMAT_R32_SINT | sys::VK_FORMAT_R32_UINT => 1,
                    sys::VK_FORMAT_R32G32_SINT | sys::VK_FORMAT_R32G32_UINT => 2,
                    sys::VK_FORMAT_R32G32B32_SINT | sys::VK_FORMAT_R32G32B32_UINT => 3,
                    _ => 4,
                };
                if off + (n as u64) * 4 <= vb.size {
                    let p = vb.ptr.add(off as usize) as *const u32;
                    for c in 0..n {
                        out[c] = f32::from_bits(core::ptr::read_unaligned(p.add(c)));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_fast_clear_splats_on_fetch_skips_overwrite_and_resolves_untouched() {
        // Non-multiple-of-8 dimensions exercise border clamping alongside interior tiles.
        let w = 20usize;
        let h = 12usize;
        let sentinel = 0xDEAD_BEEFu32;
        let clear_rgba = [0.0, 1.0, 0.0, 1.0];
        let clear_word = 0xFF00_FF00u32;
        let mut buf = vec![sentinel; w * h];
        let att = ActiveAttachment {
            ptr: buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            ..ActiveAttachment::default()
        };
        let area = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: w as i32,
            max_y: h as i32,
        };
        let fc = FastClearTable::new_boxed();
        let mut cache = SuperTileCache::new_boxed();
        let st_idx = morton_st_idx(0, 0);

        unsafe {
            assert!(fc.try_arm_color(&att, area, clear_rgba));
            // Backing memory stays untouched until tile flush or resolve_all.
            assert!(buf.iter().all(|&p| p == sentinel));

            assert!(cache.bind_color_slot(
                0,
                0,
                1,
                4,
                false,
                0,
                st_idx,
                0,
                0,
                0,
                0,
                att,
                Some(&fc.color),
                false,
                core::ptr::null(),
            ));

            // Tile (0,0) partial fetch: splats clear_word instead of reading sentinel.
            let t0 = &mut *(cache.get_color_tile_ptr_mut(0, 0, 0, 0, true, false) as *mut TileU32);
            assert!(t0.0.iter().all(|&p| p == clear_word));
            t0.0[0] = 0x1122_3344;
            cache.mark_color_slot_dirty(0, 0);

            // Tile (1,0) full overwrite: skips splat and writes all 64 lanes directly.
            let t1 = &mut *(cache.get_color_tile_ptr_mut(0, 1, 8, 0, true, true) as *mut TileU32);
            t1.fill(0x5566_7788);
            cache.mark_color_slot_dirty(0, 1);

            // Tile (0,1) read-only access (not marked dirty): sees clear_word but stays pending.
            let t2 = &mut *(cache.get_color_tile_ptr_mut(0, 8, 0, 8, false, false) as *mut TileU32);
            assert!(t2.0.iter().all(|&p| p == clear_word));

            // Flush quantum 1: tiles 0 and 1 land in memory and clear their pending bits;
            // tile (0,1) and untouched tiles remain sentinel until resolve_all.
            cache.flush_all();
            assert_eq!(buf[0], 0x1122_3344);
            assert_eq!(buf[1], clear_word);
            assert_eq!(buf[8], 0x5566_7788);
            assert_eq!(buf[8 * w], sentinel);
            assert_eq!(buf[16], sentinel);

            // Quantum 2 partial fetch on tile (0,0) reads back flushed memory, not clear_word.
            assert!(cache.bind_color_slot(
                0,
                0,
                1,
                4,
                false,
                0,
                st_idx,
                0,
                0,
                0,
                0,
                att,
                Some(&fc.color),
                false,
                core::ptr::null(),
            ));
            let t0_q2 =
                &mut *(cache.get_color_tile_ptr_mut(0, 0, 0, 0, true, false) as *mut TileU32);
            assert_eq!(t0_q2.0[0], 0x1122_3344);
            assert_eq!(t0_q2.0[1], clear_word);
            cache.flush_all();

            // Resolve remaining untouched interior and border tiles.
            fc.resolve_all();
            assert!(!fc.color.is_active());
            for py in 0..h {
                for px in 0..w {
                    let expected = if px == 0 && py == 0 {
                        0x1122_3344
                    } else if (8..16).contains(&px) && py < 8 {
                        0x5566_7788
                    } else {
                        clear_word
                    };
                    assert_eq!(buf[py * w + px], expected, "mismatch at ({px}, {py})");
                }
            }

            // Unaligned sub-rect refuses fast-clear so callers fall back eagerly.
            let unaligned = PixelRect {
                min_x: 3,
                min_y: 0,
                max_x: 16,
                max_y: 8,
            };
            assert!(!fc.try_arm_color(&att, unaligned, clear_rgba));
        }
    }

    #[test]
    fn unified_quarter_planner_and_multi_mrt_cache() {
        let mut dummy = [0u8; 64];
        let mut mk = |off: usize, fmt: sys::VkFormat, bpp: u32, samples: u32| ActiveAttachment {
            ptr: unsafe { dummy.as_mut_ptr().add(off) },
            width: 16,
            height: 16,
            row_stride: 16 * bpp,
            bpp,
            format: fmt,
            layer_stride: 0,
            layer_count: 1,
            samples,
            sample_stride: if samples > 1 { (16 * 16 * bpp) as u64 } else { 0 },
        };

        // Case 1: Deferred G-buffer: RGBA16F (2q) + 2x RGBA8 (1q each) + 1 overflow MRT!
        let mut colors = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        colors[0] = mk(0, sys::VK_FORMAT_R16G16B16A16_SFLOAT, 8, 1);
        colors[1] = mk(8, sys::VK_FORMAT_R8G8B8A8_UNORM, 4, 1);
        colors[2] = mk(16, sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, 1);
        colors[3] = mk(24, sys::VK_FORMAT_R8G8B8A8_UNORM, 4, 1);
        let depth = mk(32, sys::VK_FORMAT_D32_SFLOAT_S8_UINT, 8, 1);
        let (plans, depth_aliased) = plan_subpass_color_cache(&colors, 4, &depth, 0, 0);
        assert!(!depth_aliased);
        assert_eq!((plans[0].slot, plans[0].q_start, plans[0].q_units, plans[0].bpp), (0, 0, 2, 8));
        assert_eq!((plans[1].slot, plans[1].q_start, plans[1].q_units, plans[1].bpp), (1, 2, 1, 4));
        assert_eq!((plans[2].slot, plans[2].q_start, plans[2].q_units, plans[2].bpp), (2, 3, 1, 4));
            assert_eq!(plans[0].use_shared_pool, false);
        assert_eq!(plans[1].use_shared_pool, false);
        assert_eq!(plans[2].use_shared_pool, false);
        assert!(
            plans[3].is_cached() && plans[3].use_shared_pool,
            "4th MRT overflows local 4 quarters -> SharedCachePool 64 KiB lease"
        );

        // Case 2: 4x 32bpp MRTs all live simultaneously across quarters 0..4!
        let mut mrt4 = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        for i in 0..4 {
            mrt4[i] = mk(i * 4, sys::VK_FORMAT_R8G8B8A8_UNORM, 4, 1);
        }
        let (p4, _) = plan_subpass_color_cache(&mrt4, 4, &depth, 0, 0);
        for i in 0..4 {
            assert!(p4[i].is_cached());
            assert_eq!(p4[i].q_start, i as u8);
            assert_eq!(p4[i].q_units, 1);
        }

        // Case 3: Aliased color/depth excluded safely!
        let mut aliased = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        aliased[0] = mk(0, sys::VK_FORMAT_R8G8B8A8_UNORM, 4, 1);
        let same_depth = mk(0, sys::VK_FORMAT_D32_SFLOAT, 4, 1);
        let (pa, da) = plan_subpass_color_cache(&aliased, 1, &same_depth, 0, 0);
        assert!(da);
        assert!(!pa[0].is_cached());

        // Case 4: Simultaneous 4-MRT SuperTileCache write + overlap auto-flush!
        let mut bufs = vec![vec![0u32; 64]; 4];
        let mut atts = [ActiveAttachment::default(); 4];
        for i in 0..4 {
            atts[i] = ActiveAttachment {
                ptr: bufs[i].as_mut_ptr() as *mut u8,
                width: 8,
                height: 8,
                row_stride: 32,
                bpp: 4,
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                layer_stride: 0,
                layer_count: 1,
                samples: 1,
                sample_stride: 0,
            };
        }
        let mut cache = SuperTileCache::new_boxed();
        let st_idx = morton_st_idx(0, 0);
        unsafe {
            for i in 0..4 {
                assert!(cache.bind_color_slot(
                    i,
                    i as u8,
                    1,
                    4,
                    false,
                    0,
                    st_idx,
                    0,
                    0,
                    0,
                    0,
                    atts[i],
                    None,
                    false,
                    core::ptr::null(),
                ));
                let t = &mut *(cache.get_color_tile_ptr_mut(i, 0, 0, 0, true, true) as *mut TileU32);
                t.fill(0xA000_0000 | (i as u32 + 1));
                cache.mark_color_slot_dirty(i, 0);
            }
            // Binding a 4-quarter RGBA32F attachment at slot 0 must auto-flush all 4 dirty quarters!
            let mut wide = vec![0u8; 64 * 16];
            let att_wide = ActiveAttachment {
                ptr: wide.as_mut_ptr(),
                width: 8,
                height: 8,
                row_stride: 8 * 16,
                bpp: 16,
                format: sys::VK_FORMAT_R32G32B32A32_SFLOAT,
                layer_stride: 0,
                layer_count: 1,
                samples: 1,
                sample_stride: 0,
            };
            assert!(cache.bind_color_slot(
                0,
                0,
                4,
                16,
                false,
                0,
                st_idx,
                0,
                0,
                0,
                0,
                att_wide,
                None,
                false,
                core::ptr::null(),
            ));
            for i in 0..4 {
                assert!(
                    bufs[i].iter().all(|&v| v == (0xA000_0000 | (i as u32 + 1))),
                    "MRT {i} was not auto-flushed on quarter overlap"
                );
            }
            cache.flush_all();
        }
    }

    #[test]
    fn shared_pool_overflow_mrt_coalesced_flush_and_exhaustion_fallback() {
        // 8 simultaneous 64×64 32bpp MRTs: 4 in local L1 color_pool + 4 leased from SharedCachePool!
        let mut bufs = vec![vec![0u32; 64 * 64]; MAX_COLOR_ATTACHMENTS];
        let mut colors = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        for i in 0..MAX_COLOR_ATTACHMENTS {
            colors[i] = ActiveAttachment {
                ptr: bufs[i].as_mut_ptr() as *mut u8,
                width: 64,
                height: 64,
                row_stride: 64 * 4,
                bpp: 4,
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                layer_stride: 0,
                layer_count: 1,
                samples: 1,
                sample_stride: 0,
            };
        }
        let depth = ActiveAttachment::default();
        let (plans, _) = plan_subpass_color_cache(&colors, MAX_COLOR_ATTACHMENTS, &depth, 0, 0);
        for i in 0..4 {
            assert!(plans[i].is_cached() && !plans[i].use_shared_pool);
        }
        for i in 4..MAX_COLOR_ATTACHMENTS {
            assert!(plans[i].is_cached() && plans[i].use_shared_pool);
        }

        let mut cache = SuperTileCache::new_boxed();
        let st_idx = morton_st_idx(0, 0);
        unsafe {
            for rt in 0..MAX_COLOR_ATTACHMENTS {
                let p = plans[rt];
                assert!(cache.bind_color_slot(
                    p.slot as usize,
                    p.q_start,
                    p.q_units,
                    p.bpp,
                    p.use_shared_pool,
                    0,
                    st_idx,
                    0,
                    0,
                    0,
                    0,
                    colors[rt],
                    None,
                    false,
                    core::ptr::null(),
                ));
                // Write a full 8-tile horizontal row (sub 0..8) with unique per-pixel pattern
                // to exercise coalesced 256-byte scanline flush!
                for sub in 0..8usize {
                    let tx = (sub as i32) * 8;
                    let t = &mut *(cache.get_color_tile_ptr_mut(
                        p.slot as usize,
                        sub,
                        tx,
                        0,
                        true,
                        true,
                    ) as *mut TileU32);
                    for (q, &(qx, qy)) in Z_ORDER_QUAD_OFFSETS.iter().enumerate() {
                        for s in 0..4usize {
                            let px = (tx as usize) + (qx as usize) + (s & 1);
                            let py = (qy as usize) + ((s >> 1) & 1);
                            t.0[q * 4 + s] = ((rt as u32) << 24) | ((py as u32) << 8) | (px as u32);
                        }
                    }
                    cache.mark_color_slot_dirty(p.slot as usize, sub);
                }
            }
            cache.flush_all();
        }
        for rt in 0..MAX_COLOR_ATTACHMENTS {
            for py in 0..8usize {
                for px in 0..64usize {
                    let expected = ((rt as u32) << 24) | ((py as u32) << 8) | (px as u32);
                    assert_eq!(bufs[rt][py * 64 + px], expected, "MRT {rt} ({px},{py})");
                }
            }
            for py in 8..64usize {
                for px in 0..64usize {
                    assert_eq!(bufs[rt][py * 64 + px], 0, "untouched MRT {rt} ({px},{py})");
                }
            }
        }

        // Exhaust every shared RT chunk -> bind_color_slot(use_shared_pool=true) must return false
        // cleanly so callers fall back to direct framebuffer writes.
        let pool = SharedCachePool::global();
        let mut drained = Vec::new();
        while let Some((idx, _)) = pool.alloc_rt_chunk() {
            drained.push(idx);
        }
        let bound = unsafe {
            cache.bind_color_slot(
                4,
                0,
                1,
                4,
                true,
                0,
                st_idx,
                0,
                0,
                0,
                0,
                colors[4],
                None,
                false,
                core::ptr::null(),
            )
        };
        assert!(!bound, "exhausted SharedCachePool must cleanly signal fallback");
        for idx in drained {
            pool.free_rt_chunk(idx);
        }
    }

    #[test]
    fn screen_tile_quarter_pool_alignment_exhaustion_and_reuse() {
        let disabled = ScreenTileQuarterPool::new_mb(0);
        assert!(!disabled.is_enabled());
        assert!(disabled.alloc(1, 0).is_none());

        // 1 MiB = 64 quarters = 1 atomic word: exercise 1q, 2q, 4q alignment, exhaustion, & reuse!
        let pool = ScreenTileQuarterPool::new_mb(1);
        assert!(pool.is_enabled());
        assert_eq!(pool.total_quarters(), 64);
        assert_eq!(pool.free_count(), 64);

        let mut leased: Vec<(u32, u8)> = Vec::new();
        // Allocate 8 × 4q (32 quarters), verify 4-quarter alignment + 64 KiB pointer spacing.
        for i in 0..8 {
            let (q, ptr) = pool.alloc(4, i).expect("4q alloc");
            assert_eq!(q & 3, 0, "4q allocation must be 4-quarter aligned");
            assert_eq!((ptr as usize) & 4095, 0);
            assert_eq!((ptr as usize) - (pool.base as usize), (q as usize) * 16384);
            leased.push((q, 4));
        }
        assert_eq!(pool.free_count(), 32);
        // Allocate 8 × 2q (16 quarters), verify 2-quarter alignment.
        for i in 0..8 {
            let (q, _) = pool.alloc(2, i).expect("2q alloc");
            assert_eq!(q & 1, 0, "2q allocation must be 2-quarter aligned");
            leased.push((q, 2));
        }
        // Fill remaining 16 quarters with 1q allocations.
        for i in 0..16 {
            let (q, _) = pool.alloc(1, i).expect("1q alloc");
            leased.push((q, 1));
        }
        assert_eq!(pool.free_count(), 0);
        assert!(!pool.has_free());
        assert!(pool.alloc(1, 0).is_none());
        assert!(pool.alloc(2, 0).is_none());
        assert!(pool.alloc(4, 0).is_none());

        // Free everything and verify full recovery + re-allocation of 16 × 4q!
        for (q, u) in leased.drain(..) {
            pool.free(q, u);
        }
        assert_eq!(pool.free_count(), 64);
        for i in 0..16 {
            let (q, _) = pool.alloc(4, i).expect("4q reuse");
            leased.push((q, 4));
        }
        assert!(pool.alloc(1, 0).is_none());
        for (q, u) in leased {
            pool.free(q, u);
        }
        assert_eq!(pool.free_count(), 64);
    }

    #[test]
    fn screen_tile_cache_persistent_reuse_discard_and_direct_msaa4_resolve() {
        let mgr = ScreenTileCacheManager::new_with_pool(ScreenTileQuarterPool::new_mb(2));
        assert!(mgr.is_enabled());
        assert!(!mgr.has_dirty());

        let w = 64usize;
        let h = 64usize;
        let sentinel = 0xDEADBEEFu32;
        let clear_rgba = [0.0f32, 0.25, 0.5, 1.0];
        let mut clear_enc = [0u8; 4];
        write_color_pixel_fast(
            clear_enc.as_mut_ptr(),
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            clear_rgba,
        );
        let clear_word = u32::from_ne_bytes(clear_enc);

        let mut msaa_color_buf = vec![sentinel; w * h * 4];
        let mut msaa_depth_buf = vec![sentinel; w * h * 4];
        let mut resolve_dst_buf = vec![0xCAFEBABEu32; w * h];

        let msaa_c_att = ActiveAttachment {
            ptr: msaa_color_buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            layer_stride: 0,
            layer_count: 1,
            samples: 4,
            sample_stride: (w * h * 4) as u64,
        };
        let msaa_d_att = ActiveAttachment {
            ptr: msaa_depth_buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_D32_SFLOAT,
            layer_stride: 0,
            layer_count: 1,
            samples: 4,
            sample_stride: (w * h * 4) as u64,
        };
        let resolve_dst_att = ActiveAttachment {
            ptr: resolve_dst_buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            layer_stride: 0,
            layer_count: 1,
            samples: 1,
            sample_stride: 0,
        };
        let area = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: w as i32,
            max_y: h as i32,
        };
        let fc = FastClearTable::new_boxed();
        let st_idx = morton_st_idx(0, 0);

        unsafe {
            assert!(fc.try_arm_color(&msaa_c_att, area, clear_rgba));
            assert!(fc.try_arm_depth(&msaa_d_att, area, true, 1.0, false, 0));

            let slot = &mut *mgr.slots[st_idx].get();
            let cache = slot.get_or_insert_with(|| mgr.new_cache());

            // Claim 1: write packed interior tile (sub=0) + unpacked edge tile (sub=1) + depth (sub=0).
            assert!(cache.bind_color_slot(
                0, 0, 4, 4, false, 0, st_idx, 0, 0, 0, 0, msaa_c_att, Some(&fc.color), false,
                core::ptr::null(),
            ));
            assert!(cache.bind_depth(
                4, 4, 0, st_idx, 0, 0, 0, 0, msaa_d_att, Some(&fc.depth), false, core::ptr::null(),
            ));
            {
                let (t0, p0) = cache.get_color_tile_msaa_mut(0, 0, 0, 0, 0, true, true);
                t0.fill_s0_packed(0xFF40_80C0);
                *p0 = u64::MAX;
                cache.mark_color_slot_dirty(0, 0);
            }
            {
                let (d0, _, pd0) = cache.get_depth_tile_msaa_mut(0, 0, 0, 0, true, true);
                d0.fill_s0_packed(0.5f32.to_bits());
                *pd0 = u64::MAX;
                cache.mark_depth_dirty(0);
            }

            // Claim 2 (different worker_id=3): MUST hit resident cache without flushing to MSAA DRAM!
            assert!(cache.bind_color_slot(
                0, 0, 4, 4, false, 3, st_idx, 0, 0, 0, 0, msaa_c_att, Some(&fc.color), false,
                core::ptr::null(),
            ));
            {
                // Verify tile 0 survived from Claim 1 in cache while MSAA DRAM stayed untouched!
                assert!(msaa_color_buf.iter().all(|&v| v == sentinel));
                let (t0, p0) = cache.get_color_tile_msaa_mut(0, 0, 0, 0, 0, true, false);
                assert_eq!(*p0, u64::MAX);
                assert_eq!(t0.0[0], 0xFF40_80C0);

                // Write an unpacked edge pixel in sub=1: avg(0xFF000000, 0xFF000080, 0xFF000080, 0xFF0000FF)
                let (t1, p1) = cache.get_color_tile_msaa_mut(0, 1, 1, 8, 0, true, false);
                t1.0[0] = 0xFF00_0000;
                t1.0[4] = 0xFF00_0080;
                t1.0[8] = 0xFF00_0080;
                t1.0[12] = 0xFF00_00FF;
                *p1 &= !1u64;
                cache.mark_color_slot_dirty(0, 1);
            }
            cache.resident_marked = true;
            mgr.mark_resident(st_idx);
            assert!(mgr.has_dirty());

            // End-of-pass flush: discard depth + direct-resolve MSAA4 color0 straight to 1x dst!
            let opts = ScreenCacheFlushOpts {
                discard_color0: false,
                color0_ptr: msaa_c_att.ptr,
                discard_depth: true,
                depth_ptr: msaa_d_att.ptr,
                direct_resolve_color0: true,
                resolve_color0_dst: resolve_dst_att,
                resolve_area: area,
            };
            assert_eq!(mgr.flush_all_inline(opts), 1);
            fc.color.resolve_to_attachment(&resolve_dst_att, area);
            fc.depth.discard();

            // 1. ALL quarters returned cleanly to the pool!
            assert_eq!(mgr.quarters.free_count(), mgr.quarters.total_quarters());
            assert!(!mgr.has_dirty());
            // 2. ZERO writes ever touched the 4× MSAA color or depth DRAM buffers!
            assert!(msaa_color_buf.iter().all(|&v| v == sentinel));
            assert!(msaa_depth_buf.iter().all(|&v| v == sentinel));
            // 3. 1× resolve destination received exact packed tile, resolved edge pixel, and fast-clear tiles!
            assert_eq!(resolve_dst_buf[0], 0xFF40_80C0); // sub=0 packed pixel (0,0)
            assert_eq!(resolve_dst_buf[7 * w + 7], 0xFF40_80C0); // sub=0 packed pixel (7,7)
            // sub=1 unpacked pixel (8,0): R = (0 + 128 + 128 + 255 + 2) / 4 = 128 (0x80)
            assert_eq!(resolve_dst_buf[8], 0xFF00_0080);
            // sub=1 packed pixel (9,0): stayed clear_word
            assert_eq!(resolve_dst_buf[9], clear_word);
            // untouched sub=2 pixel (16,0) and bottom-right (63,63): resolved from fast-clear!
            assert_eq!(resolve_dst_buf[16], clear_word);
            assert_eq!(resolve_dst_buf[63 * w + 63], clear_word);
        }
    }

    #[test]
    fn supertile_32x32_fast_clear_screen_cache_and_direct_msaa4_resolve() {
        let w = 64usize;
        let h = 64usize;
        let sentinel = 0xDEAD_BEEFu32;
        let mut msaa_color_buf = vec![sentinel; w * h * 4];
        let mut msaa_depth_buf = vec![sentinel; w * h * 4];
        let mut resolve_dst_buf = vec![0u32; w * h];

        let msaa_c_att = ActiveAttachment {
            ptr: msaa_color_buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            samples: 4,
            sample_stride: (w * h * 4) as u64,
            ..Default::default()
        };
        let msaa_d_att = ActiveAttachment {
            ptr: msaa_depth_buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_D32_SFLOAT,
            samples: 4,
            sample_stride: (w * h * 4) as u64,
            ..Default::default()
        };
        let resolve_dst_att = ActiveAttachment {
            ptr: resolve_dst_buf.as_mut_ptr() as *mut u8,
            width: w as u32,
            height: h as u32,
            row_stride: (w * 4) as u32,
            bpp: 4,
            format: sys::VK_FORMAT_R8G8B8A8_UNORM,
            samples: 1,
            sample_stride: 0,
            ..Default::default()
        };
        let area = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: w as i32,
            max_y: h as i32,
        };
        let fc = FastClearTable::new_boxed_with_size(SuperTileSize::S32);
        let mgr = ScreenTileCacheManager::new_with_pool_size(
            ScreenTileQuarterPool::new_mb(2),
            SuperTileSize::S32,
        );
        let clear_rgba = [0.25, 0.5, 0.75, 1.0];
        let mut clear_bytes = [0u8; 4];
        write_color_pixel_fast(clear_bytes.as_mut_ptr(), msaa_c_att.format, clear_rgba);
        let clear_word = u32::from_ne_bytes(clear_bytes);

        unsafe {
            assert!(fc.try_arm_color(&msaa_c_att, area, clear_rgba));
            assert!(fc.try_arm_depth(&msaa_d_att, area, true, 1.0, false, 0));

            let initial_free = mgr.quarters.free_count();
            // Touch super-tile (1, 1) -> pixels [32..64, 32..64], sub-tile (col=3, row=3) -> sub=15 -> pixels [56..64, 56..64].
            let stx = 1u32;
            let sty = 1u32;
            let st_idx = morton_st_idx(stx, sty);
            let slot_cell = &mut *mgr.slots[st_idx].get();
            let cache = slot_cell.get_or_insert_with(|| mgr.new_cache());
            assert!(cache.bind_color_slot(
                0,
                0,
                4,
                4,
                false,
                0,
                st_idx,
                stx,
                sty,
                32,
                32,
                msaa_c_att,
                Some(&fc.color),
                false,
                core::ptr::null(),
            ));
            assert!(cache.bind_depth(
                4,
                4,
                0,
                st_idx,
                stx,
                sty,
                32,
                32,
                msaa_d_att,
                Some(&fc.depth),
                false,
                core::ptr::null(),
            ));
            // 32×32 MSAA4 leases ONLY 1 quarter (16 KiB) for color + 1 quarter (16 KiB) for depth = 32 KiB L1D!
            assert_eq!(mgr.quarters.free_count(), initial_free - 2);

            let sub = 3 * 4 + 3; // (col=3, row=3) -> px (56, 56)
            let tile_idx = morton_tile_idx(7, 7);
            {
                let (c_tile, c_packed) =
                    cache.get_color_tile_msaa_mut(0, sub, tile_idx, 56, 56, true, false);
                assert_eq!(*c_packed, u64::MAX);
                c_tile.fill_s0_packed(0xFF11_2233);
                cache.mark_color_slot_dirty(0, sub);
            }
            cache.resident_marked = true;
            mgr.mark_resident(st_idx);

            let opts = ScreenCacheFlushOpts {
                discard_color0: false,
                color0_ptr: msaa_c_att.ptr,
                discard_depth: true,
                depth_ptr: msaa_d_att.ptr,
                direct_resolve_color0: true,
                resolve_color0_dst: resolve_dst_att,
                resolve_area: area,
            };
            assert_eq!(mgr.flush_all_inline(opts), 1);
            fc.color.resolve_to_attachment(&resolve_dst_att, area);
            fc.depth.discard();

            assert_eq!(mgr.quarters.free_count(), initial_free);
            assert!(msaa_color_buf.iter().all(|&v| v == sentinel));
            assert!(msaa_depth_buf.iter().all(|&v| v == sentinel));
            // (56, 56) and (63, 63) received written color; (0, 0) and (55, 55) received fast-clear color.
            assert_eq!(resolve_dst_buf[56 * w + 56], 0xFF11_2233);
            assert_eq!(resolve_dst_buf[63 * w + 63], 0xFF11_2233);
            assert_eq!(resolve_dst_buf[0], clear_word);
            assert_eq!(resolve_dst_buf[55 * w + 55], clear_word);
        }
    }
}
