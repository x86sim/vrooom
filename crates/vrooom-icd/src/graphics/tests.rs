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

//! Unit tests for graphics tile caches, blits, copies, vertex gather, and rasterization.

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

    #[test]
    fn blit_preserves_the_unselected_depth_stencil_aspect() {
        for (format, bytes, stencil) in [
            (sys::VK_FORMAT_D16_UNORM_S8_UINT, 4, 2),
            (sys::VK_FORMAT_D24_UNORM_S8_UINT, 4, 3),
            (sys::VK_FORMAT_D32_SFLOAT_S8_UINT, 8, 4),
        ] {
            let image = |data: &mut [u8]| {
                let mut info: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
                info.imageType = sys::VK_IMAGE_TYPE_2D;
                info.format = format;
                info.extent = sys::VkExtent3D {
                    width: (data.len() / bytes) as u32,
                    height: 1,
                    depth: 1,
                };
                info.mipLevels = 1;
                info.arrayLayers = 1;
                info.samples = sys::VK_SAMPLE_COUNT_1_BIT;
                let mut img = ImageState::new(&info);
                assert_eq!(img.bpp as usize, bytes);
                img.bound_ptr = data.as_mut_ptr();
                img.bound_size = data.len() as u64;
                img
            };
            let mut input = vec![0x31; bytes];
            input.extend(vec![0x42; bytes]);
            let src = image(&mut input);
            for width in [2, 4] {
                for aspect in [sys::VK_IMAGE_ASPECT_DEPTH_BIT, sys::VK_IMAGE_ASPECT_STENCIL_BIT] {
                    let mut output = vec![0x77; width * bytes];
                    let dst = image(&mut output);
                    let region = CmdBlitImagePayload {
                        src_image: 0,
                        dst_image: 0,
                        src_mip_level: 0,
                        src_base_layer: 0,
                        dst_mip_level: 0,
                        dst_base_layer: 0,
                        layer_count: 1,
                        filter: sys::VK_FILTER_NEAREST as u32,
                        aspect_mask: aspect,
                        src_offsets: [[0, 0, 0], [2, 1, 1]],
                        dst_offsets: [[0, 0, 0], [width as i32, 1, 1]],
                    };
                    blit_image(&src, &dst, &region);
                    for (x, pixel) in output.chunks_exact(bytes).enumerate() {
                        let value = if x < width / 2 { 0x31 } else { 0x42 };
                        let depth = aspect == sys::VK_IMAGE_ASPECT_DEPTH_BIT;
                        assert_eq!(pixel[..stencil], vec![if depth { value } else { 0x77 }; stencil]);
                        assert_eq!(pixel[stencil], if depth { 0x77 } else { value });
                    }
                }
            }
        }
    }

    #[test]
    fn scaled_blit_keeps_texel_centers_across_wide_rows() {
        const SRC: i32 = 8192;
        const DST: i32 = 7680;
        let mut pixels: Vec<u32> = (0..SRC)
            .map(|x| if x % 2 == 0 { 0xff000000 } else { 0xffffffff })
            .collect();
        let mut output = vec![0u32; DST as usize];
        let image = |row: &mut [u32]| {
            let width = row.len() as u32;
            ImageState::new_swapchain(
                width,
                1,
                sys::VK_FORMAT_R8G8B8A8_UNORM,
                width * 4,
                row.as_mut_ptr().cast(),
                u64::from(width * 4),
                0,
            )
        };
        let src = image(&mut pixels);
        let dst = image(&mut output);

        for (start, end) in [(0, SRC), (SRC, 0)] {
            for filter in [sys::VK_FILTER_NEAREST, sys::VK_FILTER_LINEAR] {
                blit_image(
                    &src,
                    &dst,
                    &CmdBlitImagePayload {
                        src_image: 0,
                        dst_image: 0,
                        src_mip_level: 0,
                        src_base_layer: 0,
                        dst_mip_level: 0,
                        dst_base_layer: 0,
                        layer_count: 1,
                        filter: filter as u32,
                        aspect_mask: sys::VK_IMAGE_ASPECT_COLOR_BIT,
                        src_offsets: [[start, 0, 0], [end, 1, 1]],
                        dst_offsets: [[0, 0, 0], [DST, 1, 1]],
                    },
                );
                // A 16:15 scale repeats the same 16 source texels every 15 output pixels.
                // Skip the exact nearest-filter tie in the middle of each period.
                for (x, &pixel) in output.iter().enumerate() {
                    if x % 15 == 7 && filter == sys::VK_FILTER_NEAREST {
                        continue;
                    }
                    let expected = output[x % 15] & 255;
                    let actual = pixel & 255;
                    assert!(
                        actual.abs_diff(expected) <= 1,
                        "x={x}, start={start}, filter={filter}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

#[test]
fn robust_vertex_oob_components() {
    let data = [0xffu8; 16];
    let vb = ResolvedVertexBuffer {
        ptr: data.as_ptr(),
        size: 0,
    };
    let binding = VertexBindingDesc {
        binding: 0,
        stride: 16,
        input_rate: sys::VK_VERTEX_INPUT_RATE_VERTEX,
        divisor: 1,
    };
    for format in [
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        sys::VK_FORMAT_R32G32B32A32_SINT,
        sys::VK_FORMAT_R16G16B16A16_UINT,
        sys::VK_FORMAT_R8G8B8A8_UNORM,
        sys::VK_FORMAT_B8G8R8A8_UNORM,
        sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32,
        sys::VK_FORMAT_A2B10G10R10_UINT_PACK32,
        sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32,
    ] {
        let attr = VertexAttrDesc {
            location: 0,
            binding: 0,
            format,
            offset: 0,
        };
        let mut out = [f32::NAN; MAX_VARYING_SCALARS * 64];
        gather_vertex_inputs_soa_descs(
            &[Some(binding); 16],
            &[Some(attr); 16],
            1,
            &[vb; 16],
            &[0; 64],
            1,
            0,
            0,
            1,
            0,
            &mut out,
        );
        assert_eq!([out[0], out[64], out[128], out[192]], [0.0; 4], "{format}");
        assert_eq!(decode_vertex_attr(vb, 0, format), [0.0; 4]);
    }
    assert_eq!(
        decode_vertex_attr(vb, 0, sys::VK_FORMAT_R32G32B32_SFLOAT)[3],
        1.0
    );
    assert_eq!(
        decode_vertex_attr(vb, 0, sys::VK_FORMAT_R16_UINT)[3].to_bits(),
        1
    );
}

#[test]
fn robustness2_null_vertex_binding() {
    let vb = ResolvedVertexBuffer::default();
    assert_eq!(
        decode_vertex_attr(vb, 0, sys::VK_FORMAT_R8G8B8A8_UNORM),
        [0.0; 4]
    );
    assert_eq!(
        decode_vertex_attr(vb, 0, sys::VK_FORMAT_R32_SFLOAT),
        [0.0, 0.0, 0.0, 1.0]
    );
}

#[test]
fn vertex_fetch_negative_offset_and_large_u32_indices_and_inst_u64() {
    // Vertex 0 has non-zero canary data; negative vertexOffset must NOT clamp to vertex 0!
    let mut data = [0u8; 64];
    for (i, val) in [11.0f32, 22.0, 33.0, 44.0].iter().enumerate() {
        data[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    let vb = ResolvedVertexBuffer {
        ptr: data.as_mut_ptr(),
        size: data.len() as u64,
    };
    let binding = VertexBindingDesc {
        binding: 0,
        stride: 16,
        input_rate: sys::VK_VERTEX_INPUT_RATE_VERTEX,
        divisor: 1,
    };
    let mut idxs = [0i64; 64];
    idxs[0] = -1; // negative vertexOffset -> OOB default!
    idxs[1] = 0; // valid vertex 0
    idxs[2] = 0x8000_0000i64; // UINT32 >= 2^31 -> OOB when stride=16

    for (fmt, expected_oob_w) in [
        (sys::VK_FORMAT_R32G32B32A32_SFLOAT, 0.0f32),
        (sys::VK_FORMAT_R32G32B32_SFLOAT, 1.0),
        (sys::VK_FORMAT_R32G32_SFLOAT, 1.0),
        (sys::VK_FORMAT_R32_SFLOAT, 1.0),
        (sys::VK_FORMAT_R8G8B8A8_UNORM, 0.0),
        (sys::VK_FORMAT_R16G16_SFLOAT, 1.0),
    ] {
        let attr = VertexAttrDesc {
            location: 0,
            binding: 0,
            format: fmt,
            offset: 0,
        };
        let mut out = [f32::NAN; MAX_VARYING_SCALARS * 64];
        gather_vertex_inputs_soa_descs(
            &[Some(binding); 16],
            &[Some(attr); 16],
            1,
            &[vb; 16],
            &idxs,
            3,
            0,
            0,
            1,
            0,
            &mut out,
        );
        // Lane 0 (negative index) and lane 2 (2^31 * 16 OOB) must return OOB defaults, never vertex 0!
        for lane in [0usize, 2] {
            assert_eq!(
                [out[lane], out[64 + lane], out[128 + lane], out[192 + lane]],
                [0.0, 0.0, 0.0, expected_oob_w],
                "fmt={fmt} lane={lane} must return OOB default"
            );
        }
    }

    // With stride == 0, UINT32 >= 2^31 is in-bounds (reads offset 0), whereas negative index is STILL OOB!
    let binding_s0 = VertexBindingDesc {
        binding: 0,
        stride: 0,
        input_rate: sys::VK_VERTEX_INPUT_RATE_VERTEX,
        divisor: 1,
    };
    let attr = VertexAttrDesc {
        location: 0,
        binding: 0,
        format: sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        offset: 0,
    };
    let mut out = [f32::NAN; MAX_VARYING_SCALARS * 64];
    gather_vertex_inputs_soa_descs(
        &[Some(binding_s0); 16],
        &[Some(attr); 16],
        1,
        &[vb; 16],
        &idxs,
        3,
        0,
        0,
        1,
        0,
        &mut out,
    );
    assert_eq!([out[0], out[64], out[128], out[192]], [0.0, 0.0, 0.0, 0.0]);
    assert_eq!([out[2], out[66], out[130], out[194]], [11.0, 22.0, 33.0, 44.0]);

    // Instanced u64 eff_inst: firstInstance = u32::MAX, inst_offset = 1 must NOT wrap to instance 0!
    let inst_binding = VertexBindingDesc {
        binding: 0,
        stride: 16,
        input_rate: sys::VK_VERTEX_INPUT_RATE_INSTANCE,
        divisor: 1,
    };
    let mut out_inst = [f32::NAN; MAX_VARYING_SCALARS * 64];
    gather_vertex_inputs_soa_descs(
        &[Some(inst_binding); 16],
        &[Some(attr); 16],
        1,
        &[vb; 16],
        &idxs,
        1,
        u32::MAX,
        1,
        1,
        0,
        &mut out_inst,
    );
    assert_eq!(
        [out_inst[0], out_inst[64], out_inst[128], out_inst[192]],
        [0.0, 0.0, 0.0, 0.0],
        "firstInstance + inst_offset overflow must not wrap to instance 0"
    );
}
