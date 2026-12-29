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

//! Screen tile cache (`ScreenTileCacheManager`, `SuperTileCache`), quarter pools,
//! subpass/stencil dirty trackers, and per-worker wave scratch buffers.

use super::*;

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
    pub(super) tiles: ZeroedArray<CachePadded<UnsafeCell<u64>>, MAX_SUPER_TILES>,
    pub(super) tracked: UnsafeCell<[TrackedCleanColor; 4]>,
    pub(super) stx0: UnsafeCell<u32>,
    pub(super) sty0: UnsafeCell<u32>,
    pub(super) stx1: UnsafeCell<u32>,
    pub(super) sty1: UnsafeCell<u32>,
    pub(super) st_size: SuperTileSize,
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
    pub fn invalidate_all(&self) {
        unsafe {
            for s in &mut *self.tracked.get() {
                s.key = AttachmentTrackKey::default();
            }
        }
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
    pub(super) tiles: ZeroedArray<CachePadded<UnsafeCell<u64>>, MAX_SUPER_TILES>,
    pub(super) key: UnsafeCell<AttachmentTrackKey>,
    pub(super) clean_s8: UnsafeCell<u8>,
    pub(super) stx0: UnsafeCell<u32>,
    pub(super) sty0: UnsafeCell<u32>,
    pub(super) stx1: UnsafeCell<u32>,
    pub(super) sty1: UnsafeCell<u32>,
    pub(super) st_size: SuperTileSize,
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
    pub(super) base: *mut u8,
    pub(super) total_bytes: usize,
    pub(super) num_words: usize,
    pub(super) free_words: Box<[CachePadded<AtomicU64>]>,
    pub(super) free_quarters: CachePadded<AtomicI32>,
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
                match atom.compare_exchange_weak(w, w & !mask, Ordering::AcqRel, Ordering::Relaxed)
                {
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
        debug_assert_eq!(
            prev & mask,
            0,
            "double-free of ScreenTileQuarterPool quarter"
        );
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
pub(super) struct CachedColorSlot {
    pub(super) att: ActiveAttachment,
    /// Pointer to this slot's 16/32/64 KiB storage (local pool, screen quarter pool, or SharedCachePool).
    pub(super) base_ptr: *mut u8,
    /// `0` => not from `SharedCachePool`; `chunk_idx + 1` => leased 64 KiB chunk from `SharedCachePool::global()`.
    pub(super) shared_chunk_plus1: u32,
    /// `0` => not from `ScreenTileQuarterPool`; `start_q + 1` => leased `q_units` quarters.
    pub(super) screen_q_start_plus1: u32,
    pub(super) st_x: i32,
    pub(super) st_y: i32,
    pub(super) q_start: u8,
    pub(super) q_units: u8,
    pub(super) screen_q_units: u8,
    pub(super) q_mask: u8,
    pub(super) tile_bpp: u8,
    pub(super) is_msaa: bool,
    pub(super) replicate_packed: bool,
    pub(super) loaded: u64,
    pub(super) dirty: u64,
    pub(super) fc_mask_ptr: *mut u64,
    pub(super) fc_pending: u64,
    pub(super) fc_word: u32,
    pub(super) packed_table: *const MsaaPackedTable,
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
pub(super) struct CachedDepthSlot {
    pub(super) att: ActiveAttachment,
    pub(super) base_ptr: *mut u8,
    /// `0` => local `depth_pool`; `start_q + 1` => leased `q_units` quarters from `ScreenTileQuarterPool`.
    pub(super) screen_q_start_plus1: u32,
    pub(super) st_x: i32,
    pub(super) st_y: i32,
    pub(super) q_units: u8,
    pub(super) screen_q_units: u8,
    pub(super) tile_bpp: u8,
    pub(super) is_msaa: bool,
    pub(super) replicate_packed: bool,
    pub(super) loaded: u64,
    pub(super) dirty: u64,
    pub(super) fc_mask_ptr: *mut u64,
    pub(super) fc_pending: u64,
    pub(super) fc_word: u32,
    pub(super) fc_s8: u8,
    pub(super) packed_table: *const MsaaPackedTable,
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
pub(super) struct LocalTilePools {
    pub(super) color_pool: [[u8; 16384]; 4],
    pub(super) depth_pool: [[u8; 16384]; 4],
}

/// Lazily-allocated MSAA auxiliary metadata (~20.5 KiB): zero bytes allocated on 1× passes!
#[repr(C, align(64))]
pub(super) struct ScreenTileMsaaAux {
    pub(super) depth_s8: [TileMsaa4S8; 64],
    pub(super) color_packed: [[u64; 64]; MAX_CACHED_COLOR_SLOTS],
    pub(super) depth_packed: [u64; 64],
}

impl ScreenTileMsaaAux {
    pub(super) fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe { Box::from_raw(ptr) }
    }
}

pub(super) enum CacheBacking {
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
pub(super) struct SuperTileCache {
    pub(super) backing: CacheBacking,
    pub(super) msaa_aux: Option<Box<ScreenTileMsaaAux>>,
    pub(super) color_slots: [CachedColorSlot; MAX_CACHED_COLOR_SLOTS],
    pub(super) depth_slot: CachedDepthSlot,
    pub(super) st_size: SuperTileSize,
    pub(super) resident_marked: bool,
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
pub(super) fn att_matches(a: &ActiveAttachment, b: &ActiveAttachment) -> bool {
    a.ptr == b.ptr
        && a.width == b.width
        && a.height == b.height
        && a.row_stride == b.row_stride
        && a.format == b.format
        && a.samples == b.samples
        && a.sample_stride == b.sample_stride
}

#[inline(always)]
pub(super) fn is_tile_interior(tile_px_x: i32, tile_px_y: i32, w: u32, h: u32) -> bool {
    tile_px_x >= 0
        && tile_px_y >= 0
        && (tile_px_x + 8) <= (w as i32)
        && (tile_px_y + 8) <= (h as i32)
}

#[inline(always)]
pub(super) const fn quarter_mask(q_start: u8, q_units: u8) -> u8 {
    (((1u32 << q_units) - 1) << q_start) as u8
}

impl SuperTileCache {
    #[cfg(test)]
    pub(super) fn new_boxed() -> Box<Self> {
        Self::new_boxed_with_size(SuperTileSize::S64)
    }

    pub(super) fn new_boxed_with_size(st_size: SuperTileSize) -> Box<Self> {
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

    pub(super) fn new_screen_boxed(
        pool: *const ScreenTileQuarterPool,
        st_size: SuperTileSize,
    ) -> Box<Self> {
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
    pub(super) fn ensure_msaa_aux(&mut self) -> &mut ScreenTileMsaaAux {
        self.msaa_aux
            .get_or_insert_with(ScreenTileMsaaAux::new_boxed)
    }

    #[inline(always)]
    pub(super) fn has_any_active(&self) -> bool {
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
    pub(super) fn slot_tile_ptr_mut(
        s: &CachedColorSlot,
        st_size: SuperTileSize,
        sub_idx: usize,
    ) -> *mut u8 {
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
    pub(super) fn slot_tile_ptr(
        s: &CachedColorSlot,
        st_size: SuperTileSize,
        sub_idx: usize,
    ) -> *const u8 {
        Self::slot_tile_ptr_mut(s, st_size, sub_idx) as *const u8
    }

    #[inline(always)]
    pub(super) fn depth_tile_ptr_mut(&self, q_units: u8, sub_idx: usize) -> *mut u8 {
        let stride = match q_units {
            1 => 256usize,
            2 => 512usize,
            _ => 1024usize,
        };
        unsafe { self.depth_slot.base_ptr.add(sub_idx * stride) }
    }

    #[inline(always)]
    pub(super) fn depth_tile_ptr(&self, q_units: u8, sub_idx: usize) -> *const u8 {
        self.depth_tile_ptr_mut(q_units, sub_idx) as *const u8
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind_color_slot(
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
        if !is_screen && !use_shared_pool && (q_start as usize).saturating_add(q_units as usize) > 4
        {
            return false;
        }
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
                    match SharedCachePool::try_global().and_then(|p| p.alloc_rt_chunk()) {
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
    pub(super) fn flush_color_matching_ptr(&mut self, ptr: *mut u8) {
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
    pub(super) unsafe fn bind_depth(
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
        if !cur.base_ptr.is_null()
            || cur.loaded != 0
            || cur.dirty != 0
            || cur.screen_q_start_plus1 != 0
        {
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
    pub(super) fn unbind_depth_if_loaded(&mut self) {
        if !self.depth_slot.base_ptr.is_null()
            || self.depth_slot.loaded != 0
            || self.depth_slot.dirty != 0
            || self.depth_slot.screen_q_start_plus1 != 0
        {
            self.flush_depth();
        }
    }

    #[inline(always)]
    pub(super) unsafe fn get_color_tile_ptr_mut(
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
    pub(super) unsafe fn get_color_tile_msaa_mut(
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
    pub(super) unsafe fn get_color_tile_msaa_u8_mut(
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
    pub(super) fn mark_color_slot_dirty(&mut self, slot_idx: usize, sub_idx: usize) {
        self.color_slots[slot_idx].dirty |= 1u64 << sub_idx;
    }

    #[inline(always)]
    pub(super) unsafe fn get_depth_tile_ptr_mut(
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
    pub(super) unsafe fn get_depth_tile_msaa_mut(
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
                        &s.att, tile_px_x, tile_px_y, interior, p, tile, s8_tile,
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
    pub(super) fn can_fast_reject_s8_tile(&self, sub_idx: usize, face: &StencilFaceState) -> bool {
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
    pub(super) unsafe fn get_depth_tile_msaa_s8_mut(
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
    pub(super) fn mark_depth_dirty(&mut self, sub_idx: usize) {
        self.depth_slot.dirty |= 1u64 << sub_idx;
    }

    #[inline]
    pub(super) fn flush_color_slot(&mut self, slot_idx: usize) {
        self.flush_color_slot_opts(slot_idx, ScreenCacheFlushOpts::default());
    }

    #[inline]
    pub(super) fn flush_color_slot_opts(&mut self, slot_idx: usize, opts: ScreenCacheFlushOpts) {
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
                    let packed_arr = self.msaa_aux.as_deref().map(|a| &a.color_packed[slot_idx]);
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
                    let packed_arr = self.msaa_aux.as_deref().map(|a| &a.color_packed[slot_idx]);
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
                                    (*pt).set(
                                        morton_tile_idx((tx >> 3) as u32, (ty >> 3) as u32),
                                        p,
                                    );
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
                                let col_interior =
                                    st_interior || (row_y_ok && tx >= 0 && (tx + 8) <= (w as i32));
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
            if let Some(pool) = SharedCachePool::try_global() {
                pool.free_rt_chunk(s.shared_chunk_plus1 - 1);
            }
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
    pub(super) fn flush_depth(&mut self) {
        self.flush_depth_opts(ScreenCacheFlushOpts::default());
    }

    #[inline]
    pub(super) fn flush_depth_opts(&mut self, opts: ScreenCacheFlushOpts) {
        let s = self.depth_slot;
        let flushed = s.dirty;
        let st_px = self.st_size.px();
        let tps = self.st_size.tiles_per_side() as usize;
        let tshift = self.st_size.tiles_shift();
        let tmask = tps - 1;
        let discard =
            opts.discard_depth && !opts.depth_ptr.is_null() && s.att.ptr == opts.depth_ptr;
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
    pub(super) fn flush_all(&mut self) {
        self.flush_all_opts(ScreenCacheFlushOpts::default());
    }

    #[inline]
    pub(super) fn flush_all_opts(&mut self, opts: ScreenCacheFlushOpts) {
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
                if let Some(pool) = SharedCachePool::try_global() {
                    pool.free_rt_chunk(s.shared_chunk_plus1 - 1);
                }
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
    pub(super) slots: Box<[UnsafeCell<Option<Box<SuperTileCache>>>; MAX_SUPER_TILES]>,
    pub(super) quarters: Box<ScreenTileQuarterPool>,
    pub(super) dirty_words: ZeroedArray<CachePadded<AtomicU64>, { MAX_SUPER_TILES / 64 }>,
    pub(super) dirty_summary: [CachePadded<AtomicU64>; ST_L1_WORDS],
    pub(super) any_dirty: AtomicBool,
    pub(super) overflow_flag: AtomicBool,
    /// `0` = disabled (`MB=0`), `1` = auto (direct-resolve MSAA & uncached external RTs),
    /// `2` = always enabled (`VROOOM_SCREEN_TILE_CACHE_MB=<N> > 0`).
    pub(super) mode: u8,
    pub(super) st_size: SuperTileSize,
    pub(super) pass_active: AtomicBool,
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

    pub(super) fn new_with_pool_mode(
        pool: ScreenTileQuarterPool,
        mode: u8,
        st_size: SuperTileSize,
    ) -> Self {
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
    pub(super) fn new_cache(&self) -> Box<SuperTileCache> {
        SuperTileCache::new_screen_boxed(
            &*self.quarters as *const ScreenTileQuarterPool,
            self.st_size,
        )
    }

    #[inline(always)]
    pub(super) fn mark_resident(&self, st_idx: usize) {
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

pub(super) struct WorkerWaveScratch {
    pub(super) out_color: AlignedF32<{ (MAX_COLOR_ATTACHMENTS + 1) * 4 * 64 }>,
    pub(super) out_depth: AlignedF32<64>,
}

thread_local! {
    pub(super) static WORKER_SUPERTILE_CACHE: UnsafeCell<Option<Box<SuperTileCache>>> =
        const { UnsafeCell::new(None) };
    pub(super) static WORKER_WAVE_SCRATCH: UnsafeCell<Option<Box<WorkerWaveScratch>>> =
        const { UnsafeCell::new(None) };
    pub(super) static GEOM_CLIP_POLY: UnsafeCell<Option<Box<[ClipVertex; vrooom_rast::MAX_CLIP_POLY_VERTS]>>> =
        const { UnsafeCell::new(None) };
}
