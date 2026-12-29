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

//! Core attachment descriptors, blend state, deferred fast-clear planes, and MSAA4 packed masks.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, Ordering};

use vrooom_rast::{PixelRect, Z_ORDER_QUAD_OFFSETS};
use vrooom_sched::{
    box_zeroed_array, morton_st_idx, morton_st_xy, morton_tile_idx, CachePadded, SuperTileSize,
    ZeroedArray, MAX_SUPER_TILES, MAX_TILES, TILE_GRID_DIM,
};
use vrooom_vk::sys;

use crate::depth_stencil::AttachmentTrackKey;
use crate::rop::{is_cached_color_32_format, write_color_pixel_fast};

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

#[inline(always)]
pub fn att_matches(a: &ActiveAttachment, b: &ActiveAttachment) -> bool {
    a.ptr == b.ptr
        && a.width == b.width
        && a.height == b.height
        && a.row_stride == b.row_stride
        && a.format == b.format
        && a.samples == b.samples
        && a.sample_stride == b.sample_stride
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
    masks: ZeroedArray<CachePadded<UnsafeCell<u64>>, MAX_SUPER_TILES>,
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
    pub unsafe fn lookup_supertile(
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
    pub unsafe fn lookup_supertile_ds(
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
    pub unsafe fn matches_attachment(&self, att: &ActiveAttachment) -> bool {
        self.active.load(Ordering::Relaxed) && att_matches(&(*self.meta.get()).att, att)
    }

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
        let is_u8 =
            meta.att.format == sys::VK_FORMAT_S8_UINT || meta.att.format == sys::VK_FORMAT_R8_UNORM;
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
        if !att_matches(&meta.att, att) {
            return;
        }
        let (stx, sty) = morton_st_xy(st_idx);
        if stx < meta.stx0 || stx >= meta.stx1 || sty < meta.sty0 || sty >= meta.sty1 {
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
        let is_u8 =
            meta.att.format == sys::VK_FORMAT_S8_UINT || meta.att.format == sys::VK_FORMAT_R8_UNORM;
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
                fill_rect(
                    x0 as usize,
                    y0 as usize,
                    (x1 - x0) as usize,
                    (y1 - y0) as usize,
                );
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
        let is_d32s8 = dst.format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
        let is_u8 = dst.bpp == 1;
        let word64 = (word as u64) | ((meta.clear_s8 as u64) << 32);
        let fill_dst = |x0: usize, y0: usize, rw: usize, rh: usize| {
            if is_u8 {
                fill_rect_u8(dst, x0, y0, rw, rh, meta.clear_s8);
            } else if is_d32s8 {
                fill_rect_d32s8(dst, x0, y0, rw, rh, word64);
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
            return false;
        }
        let d_clamped = depth.clamp(0.0, 1.0);
        let word = match att.format {
            sys::VK_FORMAT_D32_SFLOAT => {
                if !clear_depth {
                    return false;
                }
                d_clamped.to_bits()
            }
            sys::VK_FORMAT_X8_D24_UNORM_PACK32 => {
                if !clear_depth {
                    return false;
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
                    return false;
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
    tiles: ZeroedArray<UnsafeCell<u64>, MAX_TILES>,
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
    ///
    /// When `value != 0`, only tiles whose in-attachment pixel span is completely covered by
    /// `area` are marked `value`; partially-covered boundary tiles are set to `0` (unpacked) so
    /// preserved MSAA samples outside a non-8×8-aligned `renderArea` are never overwritten.
    pub fn reset_area(&self, area: PixelRect, att_w: u32, att_h: u32, value: u64) {
        let (tx0, ty0, tx1, ty1) = area.tile_bounds();
        let tx0 = tx0.clamp(0, TILE_GRID_DIM as i32);
        let ty0 = ty0.clamp(0, TILE_GRID_DIM as i32);
        let tx1 = tx1.clamp(0, TILE_GRID_DIM as i32);
        let ty1 = ty1.clamp(0, TILE_GRID_DIM as i32);
        let aw = att_w as i32;
        let ah = att_h as i32;
        for ty in ty0..ty1 {
            let py0 = ty * 8;
            let py1 = (py0 + 8).min(ah);
            let y_full = py0 < py1 && py0 >= area.min_y && py1 <= area.max_y;
            for tx in tx0..tx1 {
                let px0 = tx * 8;
                let px1 = (px0 + 8).min(aw);
                let tile_val = if value == 0 {
                    0
                } else if y_full && px0 < px1 && px0 >= area.min_x && px1 <= area.max_x {
                    value
                } else {
                    0
                };
                let idx = morton_tile_idx(tx as u32, ty as u32);
                unsafe {
                    *self.tiles[idx].get() = tile_val;
                }
            }
        }
    }

    /// Replicate single-sample packed pixels (`s0 -> s1..n_samp`) in backing MSAA DRAM for a
    /// single 8×8 tile `(tx, ty)` given its packed bitmask `packed`.
    ///
    /// # Safety
    /// Caller must hold exclusive access to tile `(tx, ty)` of `att`'s backing memory.
    #[inline]
    pub unsafe fn replicate_tile_msaa4(att: &ActiveAttachment, tx: i32, ty: i32, packed: u64) {
        if packed == 0
            || att.ptr.is_null()
            || att.samples <= 1
            || att.sample_stride == 0
            || !matches!(att.bpp, 1 | 2 | 4 | 8)
        {
            return;
        }
        let tile_x0 = tx * 8;
        let tile_y0 = ty * 8;
        let stride = att.row_stride as usize;
        let s_stride = att.sample_stride as usize;
        let n_samp = (att.samples as usize).min(4);
        let mut m = packed;
        while m != 0 {
            let tlane = m.trailing_zeros() as usize;
            m &= m - 1;
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_x0 + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_y0 + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if px < 0 || py < 0 || (px as u32) >= att.width || (py as u32) >= att.height {
                continue;
            }
            match att.bpp {
                8 => {
                    let off = (py as usize) * stride + (px as usize) * 8;
                    let w = (att.ptr.add(off) as *const u64).read_unaligned();
                    for s in 1..n_samp {
                        (att.ptr.add(s * s_stride + off) as *mut u64).write_unaligned(w);
                    }
                }
                4 => {
                    let off = (py as usize) * stride + (px as usize) * 4;
                    let w = (att.ptr.add(off) as *const u32).read_unaligned();
                    for s in 1..n_samp {
                        (att.ptr.add(s * s_stride + off) as *mut u32).write_unaligned(w);
                    }
                }
                2 => {
                    let off = (py as usize) * stride + (px as usize) * 2;
                    let w = (att.ptr.add(off) as *const u16).read_unaligned();
                    for s in 1..n_samp {
                        (att.ptr.add(s * s_stride + off) as *mut u16).write_unaligned(w);
                    }
                }
                1 => {
                    let off = (py as usize) * stride + (px as usize);
                    let v = *att.ptr.add(off);
                    for s in 1..n_samp {
                        *att.ptr.add(s * s_stride + off) = v;
                    }
                }
                _ => {}
            }
        }
    }

    /// Replicate packed pixels (`s0 -> s1..n_samp`) when `replicate == true` and clear packed bits
    /// to `0` for all 8×8 tiles in the super-tile rooted at `(st_tx0, st_ty0)`.
    ///
    /// # Safety
    /// Caller must hold exclusive `TILE_OWNED` ownership of the super-tile `(st_tx0, st_ty0)`.
    #[inline]
    pub unsafe fn replicate_and_clear_supertile(
        &self,
        att: &ActiveAttachment,
        st_tx0: i32,
        st_ty0: i32,
        tiles_per_side: i32,
        replicate: bool,
    ) {
        for ly in 0..tiles_per_side {
            let ty = st_ty0 + ly;
            for lx in 0..tiles_per_side {
                let tx = st_tx0 + lx;
                let tidx = morton_tile_idx(tx as u32, ty as u32);
                let packed = self.get(tidx);
                if packed != 0 {
                    if replicate {
                        Self::replicate_tile_msaa4(att, tx, ty, packed);
                    }
                    self.set(tidx, 0);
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
