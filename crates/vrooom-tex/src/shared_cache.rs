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

//! Unified 64 KiB chunk shared cache pool (`SharedCachePool`).
//!
//! Single contiguous `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` buffer per process/device managed in
//! 64 KiB chunks (untouched pages consume 0 KiB RSS; idle texture chunks can be reclaimed via
//! `madvise(MADV_DONTNEED)`):
//!
//! 1. **Render Target Tile Leases (`RT_CHUNKS = 64`, 4 MiB VA)**:
//!    Lock-free 64-bit freemask (`AtomicU64`) leasing 64 KiB super-tile buffers to
//!    `SuperTileCache` when extra MRTs or wide/MSAA attachments overflow a worker's local 64 KiB
//!    L1 `color_pool`. If exhausted, the rasterizer falls back cleanly to direct framebuffer access.
//!
//! 2. **VA-Tagged 64 KiB 2D Read-Only Texture Tile Cache (default 32 MiB = 64 sets × 8 ways)**:
//!    Lock-free 8-way set-associative cache keyed by `(base_va, tile_x, tile_y, gen)` for
//!    uncached (`VM_IO` / `Normal-NC` / VRAM) external textures (`AHardwareBuffer`, `/dev/dri/renderD128`,
//!    `dma-buf`). The first wave missing a 2D tile (`128×128` for 4 Bpp RGBA8) pulls all 64 KiB in
//!    contiguous SIMD row bursts (`TAG_FILLING -> TAG_READY`); sibling workers hitting the same
//!    tile share the cached chunk with zero duplicate uncached reads. Invalidated in O(1) by
//!    bumping `cur_gen` on `FOREIGN_EXT`/`EXTERNAL` acquire barriers or external writes.

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

/// Size of every chunk in the shared cache pool (64 KiB = one 128×128 RGBA8 texture tile,
/// one 64×64 16 Bpp/MSAA4 super-tile, or four 16 KiB 32-bit 1× super-tile quarters).
pub const SHARED_CHUNK_BYTES: usize = 64 * 1024;
/// Number of 64 KiB chunks reserved for lock-free overflow RT super-tile leases (4 MiB VA).
pub const RT_LEASE_CHUNKS: usize = 64;
/// Set associativity for the 64 KiB read-only texture tile cache.
pub const TEX_CACHE_WAYS: usize = 8;

const TAG_EMPTY: u32 = 0;
const TAG_FILLING: u32 = 1;
const TAG_READY: u32 = 2;
const TAG_EVICTING: u32 = 3;

#[repr(C, align(128))]
struct CachePaddedU64(AtomicU64);

#[repr(C, align(128))]
struct CachePaddedU32(AtomicU32);

#[repr(C, align(128))]
struct CachePaddedBool(AtomicBool);

/// Tag RAM entry for one 64 KiB read-only texture cache chunk (64-byte cache-line isolated).
/// Stores the full `(base_va, tile_xy, bpp, src_stride, img_w, img_h, gen)` key so distinct
/// views/formats/strides aliasing the same VA can never corrupt each other.
#[repr(C, align(64))]
pub struct TexCacheTag {
    state: AtomicU32,
    pin_count: AtomicU32,
    base_va: AtomicU64,
    gen: AtomicU64,
    tile_xy: AtomicU32,
    bpp: AtomicU32,
    src_stride: AtomicU64,
    img_wh: AtomicU64,
    last_use: AtomicU32,
    _pad: [u32; 3],
}

impl TexCacheTag {
    fn new() -> Self {
        Self {
            state: AtomicU32::new(TAG_EMPTY),
            pin_count: AtomicU32::new(0),
            base_va: AtomicU64::new(0),
            gen: AtomicU64::new(0),
            tile_xy: AtomicU32::new(0),
            bpp: AtomicU32::new(0),
            src_stride: AtomicU64::new(0),
            img_wh: AtomicU64::new(0),
            last_use: AtomicU32::new(0),
            _pad: [0; 3],
        }
    }

    #[inline(always)]
    fn matches_key(
        &self,
        cur_gen: u64,
        va_u64: u64,
        tile_xy: u32,
        bpp: u32,
        src_stride: u64,
        img_wh: u64,
    ) -> bool {
        self.gen.load(Ordering::Relaxed) == cur_gen
            && self.base_va.load(Ordering::Relaxed) == va_u64
            && self.tile_xy.load(Ordering::Relaxed) == tile_xy
            && self.bpp.load(Ordering::Relaxed) == bpp
            && self.src_stride.load(Ordering::Relaxed) == src_stride
            && self.img_wh.load(Ordering::Relaxed) == img_wh
    }
}

/// RAII pin keeping a cached 64 KiB 2D texture tile resident while a wave/quad reads from it.
pub struct TexTilePin<'a> {
    tag: &'a TexCacheTag,
    pub ptr: *const u8,
    pub tile_x: u32,
    pub tile_y: u32,
    pub w_shift: u32,
    pub h_shift: u32,
}

impl<'a> Drop for TexTilePin<'a> {
    #[inline(always)]
    fn drop(&mut self) {
        self.tag.pin_count.fetch_sub(1, Ordering::Release);
    }
}

/// Compute `(w_shift, h_shift)` for a 64 KiB 2D tile at `bpp` bytes/pixel:
/// `tile_w * tile_h * bpp == 65536` for `bpp ∈ {1, 2, 4, 8, 16}`.
#[inline(always)]
pub const fn tex_tile_shifts_for_bpp(bpp: u32) -> Option<(u32, u32)> {
    match bpp {
        1 => Some((8, 8)),  // 256×256 × 1B = 64 KiB
        2 => Some((8, 7)),  // 256×128 × 2B = 64 KiB
        4 => Some((7, 7)),  // 128×128 × 4B = 64 KiB
        8 => Some((7, 6)),  // 128×64  × 8B = 64 KiB
        16 => Some((6, 6)), // 64×64  × 16B = 64 KiB
        _ => None,
    }
}

#[inline(always)]
fn hash_tex_set(base_va: u64, tile_x: u32, tile_y: u32, set_mask: usize) -> usize {
    // Mix full VA (including sub-page offset bits for sub-allocated mip slices) with 2D tile coords.
    let mut h = base_va.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (base_va >> 12).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (tile_x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (tile_y as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 27;
    (h as usize) & set_mask
}

/// Unified 64 KiB shared cache pool backing both overflow RT super-tiles and VA-tagged
/// read-only uncached texture tiles.
pub struct SharedCachePool {
    base: *mut u8,
    total_bytes: usize,
    rt_chunks: usize,
    tex_sets: usize,
    tex_set_mask: usize,
    tex_base_offset: usize,
    #[allow(dead_code)]
    tex_bytes: usize,
    /// Bit `i == 1` => RT chunk `i` is free.
    rt_free_mask: CachePaddedU64,
    /// Current valid 64-bit generation for RO texture cache (`0` is never used).
    cur_gen: CachePaddedU64,
    /// Coarse clock bumped on fills (not every hit!) for intra-set LRU victim selection.
    lru_clock: CachePaddedU32,
    /// Set whenever any texture chunk was filled since the last idle discard (isolated cache line).
    tex_touched: CachePaddedBool,
    /// Flat Tag RAM `[set_idx * TEX_CACHE_WAYS + way]`.
    tags: Box<[TexCacheTag]>,
}

unsafe impl Send for SharedCachePool {}
unsafe impl Sync for SharedCachePool {}

static GLOBAL_SHARED_CACHE: OnceLock<Option<SharedCachePool>> = OnceLock::new();

impl SharedCachePool {
    /// Configured texture cache size in MiB (`VROOOM_SHARED_CACHE_MB`, default `64`; `0` disables
    /// the texture cache while still allowing RT chunk leases). Anonymous `mmap` is demand-paged,
    /// so untouched chunks consume 0 KiB RSS while high-DPI (e.g. 3504×2190) multi-layer frames
    /// avoid mid-frame set thrashing.
    pub fn configured_tex_cache_mb() -> usize {
        static MB: OnceLock<usize> = OnceLock::new();
        *MB.get_or_init(
            || match std::env::var("VROOOM_SHARED_CACHE_MB").ok().as_deref() {
                Some(s) => s.trim().parse::<usize>().unwrap_or(64).min(256),
                None => 64,
            },
        )
    }

    /// Runtime check whether the VA-tagged RO texture cache is enabled.
    #[inline]
    pub fn is_tex_cache_enabled() -> bool {
        Self::configured_tex_cache_mb() > 0
    }

    /// Runtime check whether idle texture pages should be discarded via `madvise(MADV_DONTNEED)`
    /// at every invalidation (`VROOOM_SHARED_CACHE_DISCARD_ON_END=1`).
    #[inline]
    pub fn discard_on_invalidate_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            matches!(
                std::env::var("VROOOM_SHARED_CACHE_DISCARD_ON_END")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true") | Some("on")
            )
        })
    }

    /// Fallible process-wide shared cache singleton (lazily mapped on first use; untouched pages
    /// = 0 RSS). Returns `None` if anonymous `mmap` fails so JIT-invoked `extern "C"` texture
    /// helpers never panic or unwind across the C ABI boundary.
    #[inline]
    pub fn try_global() -> Option<&'static Self> {
        GLOBAL_SHARED_CACHE
            .get_or_init(|| {
                let mb = Self::configured_tex_cache_mb();
                // Each set = 8 ways × 64 KiB = 512 KiB = 0.5 MiB.
                let tex_sets = if mb == 0 {
                    0
                } else {
                    let raw_sets = (mb * 2).max(16);
                    raw_sets.next_power_of_two().min(512)
                };
                Self::new(RT_LEASE_CHUNKS, tex_sets)
            })
            .as_ref()
    }

    /// Process-wide shared cache singleton (convenience wrapper for tests).
    #[inline]
    pub fn global() -> &'static Self {
        Self::try_global().expect("SharedCachePool: failed to mmap anonymous 64 KiB chunk pool")
    }

    /// O(1) invalidation of the process-wide RO texture cache, without eagerly mapping the pool
    /// in processes that have never touched uncached external textures or overflow MRTs.
    #[inline]
    pub fn invalidate_textures_if_init() {
        if let Some(Some(pool)) = GLOBAL_SHARED_CACHE.get() {
            pool.invalidate_textures();
        }
    }

    /// Reclaims idle texture cache pages via `madvise(MADV_DONTNEED)` if the pool is initialized.
    /// Caller must ensure no shader waves are executing.
    #[inline]
    pub fn discard_idle_textures_if_init() {
        if let Some(Some(pool)) = GLOBAL_SHARED_CACHE.get() {
            pool.discard_idle_textures();
        }
    }

    /// Create an isolated `SharedCachePool` (also used directly in unit tests).
    pub fn new(rt_chunks: usize, tex_sets: usize) -> Option<Self> {
        let rt_chunks = rt_chunks.min(64);
        let tex_sets = if tex_sets == 0 {
            0
        } else {
            tex_sets.checked_next_power_of_two()?
        };
        let tex_chunks = tex_sets.checked_mul(TEX_CACHE_WAYS)?;
        let total_chunks = rt_chunks.checked_add(tex_chunks)?.max(1);
        let total_bytes = total_chunks.checked_mul(SHARED_CHUNK_BYTES)?;
        let base_raw = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                total_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base_raw == libc::MAP_FAILED || base_raw.is_null() {
            return None;
        }
        let rt_init_mask = if rt_chunks == 64 {
            u64::MAX
        } else if rt_chunks == 0 {
            0
        } else {
            (1u64 << rt_chunks) - 1
        };
        let tags: Box<[TexCacheTag]> = (0..tex_chunks)
            .map(|_| TexCacheTag::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Some(Self {
            base: base_raw as *mut u8,
            total_bytes,
            rt_chunks,
            tex_sets,
            tex_set_mask: tex_sets.saturating_sub(1),
            tex_base_offset: rt_chunks * SHARED_CHUNK_BYTES,
            tex_bytes: tex_chunks * SHARED_CHUNK_BYTES,
            rt_free_mask: CachePaddedU64(AtomicU64::new(rt_init_mask)),
            cur_gen: CachePaddedU64(AtomicU64::new(1)),
            lru_clock: CachePaddedU32(AtomicU32::new(1)),
            tex_touched: CachePaddedBool(AtomicBool::new(false)),
            tags,
        })
    }

    // ------------------------------------------------------------------------
    // Step 1: Lock-Free 64 KiB Render Target Super-Tile Chunk Leases
    // ------------------------------------------------------------------------

    /// Lease a 64 KiB chunk from the shared RT pool (`None` if momentarily exhausted).
    #[inline]
    pub fn alloc_rt_chunk(&self) -> Option<(u32, *mut u8)> {
        if self.rt_chunks == 0 {
            return None;
        }
        let mut mask = self.rt_free_mask.0.load(Ordering::Acquire);
        loop {
            if mask == 0 {
                return None;
            }
            let idx = mask.trailing_zeros();
            let bit = 1u64 << idx;
            match self.rt_free_mask.0.compare_exchange_weak(
                mask,
                mask & !bit,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let ptr = unsafe { self.base.add((idx as usize) * SHARED_CHUNK_BYTES) };
                    return Some((idx, ptr));
                }
                Err(cur) => mask = cur,
            }
        }
    }

    /// Return a previously leased 64 KiB RT chunk to the pool.
    #[inline]
    pub fn free_rt_chunk(&self, idx: u32) {
        if (idx as usize) < self.rt_chunks {
            let bit = 1u64 << idx;
            let prev = self.rt_free_mask.0.fetch_or(bit, Ordering::Release);
            debug_assert_eq!(
                prev & bit,
                0,
                "double-free of SharedCachePool RT chunk {idx}"
            );
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: VA-Tagged 64 KiB 2D Read-Only Texture Tile Cache
    // ------------------------------------------------------------------------

    #[inline(always)]
    fn tex_chunk_ptr(&self, slot: usize) -> *mut u8 {
        unsafe {
            self.base
                .add(self.tex_base_offset + slot * SHARED_CHUNK_BYTES)
        }
    }

    /// O(1) invalidation of all cached read-only texture tiles (call on `FOREIGN_EXT`/`EXTERNAL`
    /// acquire barriers, `vkAcquireImageANDROID`, or writes to uncached external images).
    #[inline]
    pub fn invalidate_textures(&self) {
        if self.tex_sets == 0 {
            return;
        }
        // 64-bit generation counter cannot wrap in practical process lifetimes.
        self.cur_gen.0.fetch_add(1, Ordering::AcqRel);
    }

    /// Safely reclaim idle texture cache pages via `madvise(MADV_DONTNEED)` using atomic
    /// `TAG_READY -> TAG_EVICTING` transitions + `pin_count == 0` Dekker verification.
    /// Safe even in multi-device processes where a sibling `VkDevice` has active pinned or
    /// filling tiles: pinned or in-progress (`TAG_FILLING`) slots are NEVER clobbered or zeroed.
    pub fn discard_idle_textures(&self) {
        if self.tex_sets == 0 || !self.tex_touched.0.swap(false, Ordering::AcqRel) {
            return;
        }
        self.invalidate_textures();
        let mut any_still_busy = false;
        for (slot, tag) in self.tags.iter().enumerate() {
            if tag.state.load(Ordering::Acquire) != TAG_READY {
                if tag.state.load(Ordering::Acquire) != TAG_EMPTY {
                    any_still_busy = true;
                }
                continue;
            }
            if tag.pin_count.load(Ordering::Acquire) != 0 {
                any_still_busy = true;
                continue;
            }
            if tag
                .state
                .compare_exchange(TAG_READY, TAG_EVICTING, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                if tag.pin_count.load(Ordering::SeqCst) == 0 {
                    unsafe {
                        let _ = libc::madvise(
                            self.tex_chunk_ptr(slot) as *mut c_void,
                            SHARED_CHUNK_BYTES,
                            libc::MADV_DONTNEED,
                        );
                    }
                    tag.state.store(TAG_EMPTY, Ordering::Release);
                } else {
                    // A reader pinned just before CAS -> restore TAG_READY without touching pages.
                    tag.state.store(TAG_READY, Ordering::Release);
                    any_still_busy = true;
                }
            } else {
                any_still_busy = true;
            }
        }
        if any_still_busy {
            self.tex_touched.0.store(true, Ordering::Release);
        }
    }

    /// Look up or fetch a 64 KiB 2D texture tile `(tile_x, tile_y)` for the uncached image slice
    /// rooted at `base_va` (`img_w × img_h`, `src_stride` bytes/row, `bpp` bytes/pixel).
    ///
    /// Returns `Some(TexTilePin)` pointing to the WB-cached 64 KiB tile (`row_stride = tile_w * bpp`),
    /// or `None` if the texture cache is disabled / `bpp` unsupported / all 8 ways in the set are
    /// simultaneously pinned (caller falls back directly to `base_va`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lookup_or_fill_tile(
        &self,
        base_va: *const u8,
        img_w: u32,
        img_h: u32,
        src_stride: usize,
        bpp: u32,
        tile_x: u32,
        tile_y: u32,
    ) -> Option<TexTilePin<'_>> {
        if self.tex_sets == 0 || base_va.is_null() || tile_x > 0xFFFF || tile_y > 0xFFFF {
            return None;
        }
        let (w_shift, h_shift) = tex_tile_shifts_for_bpp(bpp)?;
        let va_u64 = base_va as u64;
        let tile_xy = (tile_y << 16) | tile_x;
        let src_stride_u64 = src_stride as u64;
        let img_wh = ((img_h as u64) << 32) | (img_w as u64);
        let set_idx = hash_tex_set(va_u64, tile_x, tile_y, self.tex_set_mask);
        let slot_base = set_idx * TEX_CACHE_WAYS;

        let mut evict_retries = 0u32;
        while evict_retries < 256 {
            let cur_gen = self.cur_gen.0.load(Ordering::Acquire);

            // Fast Pass 1: check all 8 ways for a hit or an in-progress fill of this exact tile.
            let mut filling_slot: Option<usize> = None;
            for w in 0..TEX_CACHE_WAYS {
                let slot = slot_base + w;
                let tag = &self.tags[slot];
                let st = tag.state.load(Ordering::Acquire);
                if st == TAG_READY
                    && tag.matches_key(cur_gen, va_u64, tile_xy, bpp, src_stride_u64, img_wh)
                {
                    // SeqCst Dekker pair with evictor's CAS(->TAG_EVICTING) + pin_count.load(SeqCst)
                    // so ARM64 cannot reorder pin increment past state validation.
                    tag.pin_count.fetch_add(1, Ordering::SeqCst);
                    if tag.state.load(Ordering::SeqCst) == TAG_READY
                        && tag.matches_key(cur_gen, va_u64, tile_xy, bpp, src_stride_u64, img_wh)
                    {
                        // Coarse read-only clock load (zero global RMW storm on hits!).
                        let clk = self.lru_clock.0.load(Ordering::Relaxed);
                        if tag.last_use.load(Ordering::Relaxed) != clk {
                            tag.last_use.store(clk, Ordering::Relaxed);
                        }
                        return Some(TexTilePin {
                            tag,
                            ptr: self.tex_chunk_ptr(slot) as *const u8,
                            tile_x,
                            tile_y,
                            w_shift,
                            h_shift,
                        });
                    }
                    tag.pin_count.fetch_sub(1, Ordering::Release);
                    continue;
                }
                if st == TAG_FILLING
                    && tag.matches_key(cur_gen, va_u64, tile_xy, bpp, src_stride_u64, img_wh)
                {
                    filling_slot = Some(slot);
                }
            }

            if let Some(fslot) = filling_slot {
                // Wait for the sibling worker filling this exact 64 KiB tile to finish rather than
                // issuing a duplicate uncached pull or giving up early during a cold page fault.
                let ftag = &self.tags[fslot];
                let mut spins = 0u32;
                while ftag.state.load(Ordering::Acquire) == TAG_FILLING {
                    spins += 1;
                    if spins < 64 {
                        core::hint::spin_loop();
                    } else if spins < 256 {
                        std::thread::yield_now();
                    } else if spins < 512 {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    } else {
                        return None;
                    }
                }
                evict_retries += 1;
                continue;
            }

            // Pass 2: select victim way (prefer EMPTY -> stale-gen unpinned -> oldest LRU unpinned).
            let now_clk = self.lru_clock.0.load(Ordering::Relaxed);
            let mut victim_way: Option<(usize, u32)> = None; // (way, expected_state)
            let mut best_age = -1i32;
            for w in 0..TEX_CACHE_WAYS {
                let tag = &self.tags[slot_base + w];
                let st = tag.state.load(Ordering::Acquire);
                if st == TAG_EMPTY {
                    victim_way = Some((w, TAG_EMPTY));
                    break;
                }
                if st == TAG_READY && tag.pin_count.load(Ordering::Acquire) == 0 {
                    if tag.gen.load(Ordering::Relaxed) != cur_gen {
                        victim_way = Some((w, TAG_READY));
                        break;
                    }
                    // Signed age clamp prevents concurrent `last_use > now_clk` from underflowing
                    // to u32::MAX and evicting the hottest MRU tile.
                    let age =
                        (now_clk.wrapping_sub(tag.last_use.load(Ordering::Relaxed)) as i32).max(0);
                    if victim_way.is_none() || age >= best_age {
                        best_age = age;
                        victim_way = Some((w, TAG_READY));
                    }
                }
            }

            let Some((w, expected_st)) = victim_way else {
                evict_retries += 1;
                if evict_retries < 32 {
                    core::hint::spin_loop();
                } else if evict_retries < 128 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
                continue;
            };

            let slot = slot_base + w;
            let tag = &self.tags[slot];
            if tag
                .state
                .compare_exchange(
                    expected_st,
                    TAG_EVICTING,
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                )
                .is_err()
            {
                evict_retries += 1;
                continue;
            }

            // Wait for any reader that incremented pin_count before seeing TAG_EVICTING.
            let mut spin = 0u32;
            while tag.pin_count.load(Ordering::SeqCst) != 0 {
                spin += 1;
                if spin < 64 {
                    core::hint::spin_loop();
                } else if spin < 256 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }

            // Publish full metadata and transition to TAG_FILLING so concurrent waves on the same
            // tile wait on us instead of issuing duplicate uncached reads.
            let clk = self
                .lru_clock
                .0
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1);
            tag.base_va.store(va_u64, Ordering::Relaxed);
            tag.tile_xy.store(tile_xy, Ordering::Relaxed);
            tag.bpp.store(bpp, Ordering::Relaxed);
            tag.src_stride.store(src_stride_u64, Ordering::Relaxed);
            tag.img_wh.store(img_wh, Ordering::Relaxed);
            tag.gen.store(cur_gen, Ordering::Relaxed);
            tag.last_use.store(clk, Ordering::Relaxed);
            tag.state.store(TAG_FILLING, Ordering::SeqCst);

            // Deduplicate cold-start races: if a strictly lower way in this set is already filling
            // or ready with the exact same key, release our way and share it.
            let mut dup_lower = false;
            for lw in 0..w {
                let ltag = &self.tags[slot_base + lw];
                let lst = ltag.state.load(Ordering::SeqCst);
                if (lst == TAG_FILLING || lst == TAG_READY)
                    && ltag.matches_key(cur_gen, va_u64, tile_xy, bpp, src_stride_u64, img_wh)
                {
                    dup_lower = true;
                    break;
                }
            }
            if dup_lower {
                tag.state.store(TAG_EMPTY, Ordering::Release);
                evict_retries += 1;
                continue;
            }

            // Contiguous 2D burst pull from uncached `base_va` into the 64 KiB WB chunk.
            let dst = self.tex_chunk_ptr(slot);
            let tile_w = 1u32 << w_shift;
            let tile_h = 1u32 << h_shift;
            let px0 = tile_x << w_shift;
            let py0 = tile_y << h_shift;
            if px0 < img_w && py0 < img_h {
                let copy_w = (img_w - px0).min(tile_w) as usize;
                let copy_h = (img_h - py0).min(tile_h) as usize;
                let bpp_usize = bpp as usize;
                let copy_row_bytes = copy_w * bpp_usize;
                let dst_stride = (tile_w as usize) * bpp_usize;
                let x_byte_off = (px0 as usize) * bpp_usize;
                for r in 0..copy_h {
                    let s_off = ((py0 as usize) + r) * src_stride + x_byte_off;
                    let d_off = r * dst_stride;
                    core::ptr::copy_nonoverlapping(
                        base_va.add(s_off),
                        dst.add(d_off),
                        copy_row_bytes,
                    );
                }
            }

            // Hold our own pin BEFORE marking TAG_READY so no other thread can evict us mid-wave.
            tag.pin_count.fetch_add(1, Ordering::SeqCst);
            tag.state.store(TAG_READY, Ordering::Release);
            self.tex_touched.0.store(true, Ordering::Release);

            return Some(TexTilePin {
                tag,
                ptr: dst as *const u8,
                tile_x,
                tile_y,
                w_shift,
                h_shift,
            });
        }
        None
    }
}

impl Drop for SharedCachePool {
    fn drop(&mut self) {
        if !self.base.is_null() && self.total_bytes > 0 {
            unsafe {
                libc::munmap(self.base as *mut c_void, self.total_bytes);
            }
            self.base = core::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn shared_cache_rt_chunk_lease_exhaustion_and_reuse() {
        let pool = SharedCachePool::new(4, 0).expect("pool");
        let mut leased = Vec::new();
        for _ in 0..4 {
            leased.push(pool.alloc_rt_chunk().expect("chunk"));
        }
        assert!(
            pool.alloc_rt_chunk().is_none(),
            "5th lease must return None"
        );
        // Verify distinct non-overlapping 64 KiB chunks.
        for (i, &(_, p)) in leased.iter().enumerate() {
            unsafe {
                core::ptr::write_bytes(p, (i as u8) + 1, SHARED_CHUNK_BYTES);
            }
        }
        for (i, &(_, p)) in leased.iter().enumerate() {
            unsafe {
                assert_eq!(*p, (i as u8) + 1);
                assert_eq!(*p.add(SHARED_CHUNK_BYTES - 1), (i as u8) + 1);
            }
        }
        pool.free_rt_chunk(leased[2].0);
        let (reused_idx, _) = pool.alloc_rt_chunk().expect("reuse");
        assert_eq!(reused_idx, leased[2].0);
    }

    #[test]
    fn shared_cache_tex_2d_tile_multithreaded_and_invalidation() {
        let pool = Arc::new(SharedCachePool::new(4, 4).expect("pool")); // 4 sets × 8 ways = 32 chunks
        let w = 300u32;
        let h = 260u32;
        let stride = 320usize * 4; // padded stride
        let mut img = vec![0u8; stride * (h as usize)];
        for y in 0..h {
            for x in 0..w {
                let off = (y as usize) * stride + (x as usize) * 4;
                img[off] = (x & 0xFF) as u8;
                img[off + 1] = (y & 0xFF) as u8;
                img[off + 2] = ((x ^ y) & 0xFF) as u8;
                img[off + 3] = 0xFF;
            }
        }
        let img_ptr = img.as_ptr() as usize;

        // 8 threads hammering the exact same tiles concurrently.
        let mut handles = Vec::new();
        for _ in 0..8 {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                for iter in 0..32u32 {
                    for ty in 0..3u32 {
                        for tx in 0..3u32 {
                            let pin = unsafe {
                                p.lookup_or_fill_tile(img_ptr as *const u8, w, h, stride, 4, tx, ty)
                            }
                            .expect("tile pin");
                            let px = (tx * 128 + (iter % 40)).min(w - 1);
                            let py = (ty * 128 + ((iter * 3) % 40)).min(h - 1);
                            let lx = (px & 127) as usize;
                            let ly = (py & 127) as usize;
                            let off = ((ly << 7) + lx) * 4;
                            unsafe {
                                assert_eq!(*pin.ptr.add(off), (px & 0xFF) as u8);
                                assert_eq!(*pin.ptr.add(off + 1), (py & 0xFF) as u8);
                                assert_eq!(*pin.ptr.add(off + 2), ((px ^ py) & 0xFF) as u8);
                                assert_eq!(*pin.ptr.add(off + 3), 0xFF);
                            }
                        }
                    }
                }
            }));
        }
        for hnd in handles {
            hnd.join().unwrap();
        }

        // Mutate backing image and bump generation -> must observe fresh data.
        img[0] = 0x42;
        pool.invalidate_textures();
        {
            let pin = unsafe { pool.lookup_or_fill_tile(img.as_ptr(), w, h, stride, 4, 0, 0) }
                .expect("post-invalidate pin");
            unsafe {
                assert_eq!(*pin.ptr, 0x42);
            }
        }

        // Idle discard via MADV_DONTNEED + refill must still return exact bytes.
        pool.discard_idle_textures();
        {
            let pin = unsafe { pool.lookup_or_fill_tile(img.as_ptr(), w, h, stride, 4, 0, 0) }
                .expect("post-discard pin");
            unsafe {
                assert_eq!(*pin.ptr, 0x42);
            }
        }
    }

    #[test]
    fn shared_cache_key_distinguishes_layout_and_discard_skips_pinned() {
        let pool = SharedCachePool::new(4, 2).expect("pool");
        let mut buf = vec![0u8; 4096];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i * 13 + 7) & 0xFF) as u8;
        }
        // Lookup same base VA with bpp=4, stride=64 vs bpp=2, stride=32: must NOT alias!
        let pin4 =
            unsafe { pool.lookup_or_fill_tile(buf.as_ptr(), 16, 16, 64, 4, 0, 0) }.expect("pin4");
        let pin2 =
            unsafe { pool.lookup_or_fill_tile(buf.as_ptr(), 16, 16, 32, 2, 0, 0) }.expect("pin2");
        assert_ne!(
            pin4.ptr, pin2.ptr,
            "different layouts at same VA must not alias cache slots"
        );
        // Calling discard_idle_textures() while pin4 is still live must NOT zero pin4's backing page!
        let before = unsafe { *pin4.ptr };
        assert_ne!(before, 0);
        pool.discard_idle_textures();
        let after = unsafe { *pin4.ptr };
        assert_eq!(
            after, before,
            "discard_idle_textures zeroed an actively pinned texture tile!"
        );
        drop(pin4);
        drop(pin2);
    }
}
