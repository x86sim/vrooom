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

//! Unit tests for `vrooom_rop::depth_stencil`.

use super::depth_bounds::*;
use super::msaa_hiz::*;
use super::scalar::*;
use super::tile::*;
use crate::rop::{TileMsaa4S8, TileU32};
use crate::types::ActiveAttachment;
use vrooom_rast::{PixelRect, SampleLocations, TriangleSetup, Z_ORDER_QUAD_OFFSETS};
use vrooom_sched::morton_tile_idx;
use vrooom_vk::sys;

#[test]
fn d24s8_pack_unpack_preserves_both_channels_independently() {
    let mut buf = [0u8; 64 * 4];
    let att = ActiveAttachment {
        ptr: buf.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: 32,
        bpp: 4,
        format: sys::VK_FORMAT_D24_UNORM_S8_UINT,
        ..ActiveAttachment::default()
    };
    let area = PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: 8,
        max_y: 8,
    };
    clear_depth_stencil_attachment(&att, area, true, 0.75, true, 0xA5);

    let (d0, s0) = unsafe { read_depth_stencil(&att, 3, 4) };
    assert!((d0 - 0.75).abs() < 1e-6);
    assert_eq!(s0, 0xA5);

    // Update depth ONLY; stencil must remain 0xA5.
    unsafe { write_depth_stencil(&att, 3, 4, true, 0.25, false, 0x00) };
    let (d1, s1) = unsafe { read_depth_stencil(&att, 3, 4) };
    assert!((d1 - 0.25).abs() < 1e-6);
    assert_eq!(s1, 0xA5);

    // Verify boundary depth values 0.0 and 1.0 never wrap around!
    assert_eq!(quantize_d24(0.0), 0);
    assert_eq!(quantize_d24(1.0), 0x00FF_FFFF);
    assert_eq!(quantize_d16(0.0), 0);
    assert_eq!(quantize_d16(1.0), 0xFFFF);

    // Update stencil ONLY; depth must remain 0.25.
    unsafe { write_depth_stencil(&att, 3, 4, false, 0.99, true, 0x3C) };
    let (d2, s2) = unsafe { read_depth_stencil(&att, 3, 4) };
    assert!((d2 - 0.25).abs() < 1e-6);
    assert_eq!(s2, 0x3C);

    // Clear to 1.0 and read back exact 1.0!
    clear_depth_stencil_attachment(&att, area, true, 1.0, true, 0x00);
    let (d3, s3) = unsafe { read_depth_stencil(&att, 0, 0) };
    assert!((d3 - 1.0).abs() < 1e-6);
    assert_eq!(s3, 0);
}

#[test]
fn hiz_trivial_accept_and_reject_32bit() {
    let hiz = HiZTable::new_boxed();
    let area = PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: 16,
        max_y: 16,
    };
    hiz.reset_area(area, 0.5, 0.5);
    let tile0 = morton_tile_idx(0, 0);

    unsafe {
        assert_eq!(
            hiz.test_tile(tile0, sys::VK_COMPARE_OP_LESS, 0.6, 0.9),
            HiZResult::TrivialReject
        );
        assert_eq!(
            hiz.test_tile(tile0, sys::VK_COMPARE_OP_LESS, 0.1, 0.4),
            HiZResult::TrivialAccept
        );
        assert_eq!(
            hiz.test_tile(tile0, sys::VK_COMPARE_OP_LESS, 0.4, 0.6),
            HiZResult::Indeterminate
        );
        hiz.update_tile(tile0, 0.2, 0.3, true);
        assert_eq!(
            hiz.test_tile(tile0, sys::VK_COMPARE_OP_LESS_OR_EQUAL, 0.35, 0.8),
            HiZResult::TrivialReject
        );
    }
}

#[test]
fn s8_uint_cached_tile_1x_and_msaa4_match_generic() {
    use crate::rop::{fetch_tile_msaa4_u8, flush_tile_msaa4_u8};

    assert_eq!(
        cached_depth_tile_layout(sys::VK_FORMAT_S8_UINT, 1),
        Some((1, 1))
    );
    assert_eq!(
        cached_depth_tile_layout(sys::VK_FORMAT_S8_UINT, 4),
        Some((1, 1))
    );

    // 4× MSAA S8_UINT: run a Skia-like sequence (clear=0 -> partial-cov INCR_WRAP ->
    // full-cov INVERT -> cover NOTEQUAL 0 + pass ZERO -> fail REPLACE) and compare cached
    // `ds_wave_tile_msaa4_s8` against `ds_wave_attachment_msaa4_generic` bit-for-bit.
    let w = 8u32;
    let h = 8u32;
    let stride = 8u32;
    let s_stride = 64u64;
    let mut ref_buf = vec![0u8; 4 * 64];
    let mut cached_buf = vec![0u8; 4 * 64];
    let ref_att = ActiveAttachment {
        ptr: ref_buf.as_mut_ptr(),
        width: w,
        height: h,
        row_stride: stride,
        bpp: 1,
        format: sys::VK_FORMAT_S8_UINT,
        samples: 4,
        sample_stride: s_stride,
        ..ActiveAttachment::default()
    };
    let cached_att = ActiveAttachment {
        ptr: cached_buf.as_mut_ptr(),
        ..ref_att
    };

    let mut tile = TileMsaa4S8([0u8; 256]);
    tile.fill_s0_packed(0);
    let mut packed = u64::MAX;

    let tri = TriangleSetup::default();
    let samples = SampleLocations::default();
    let out_depth = [0.5f32; 64];

    let passes = [
        // Pass 1: Stencil fill (partial + full cov, INCR_WRAP)
        (
            StencilFaceState {
                fail_op: sys::VK_STENCIL_OP_KEEP,
                pass_op: sys::VK_STENCIL_OP_INCREMENT_AND_WRAP,
                depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                compare_op: sys::VK_COMPARE_OP_ALWAYS,
                compare_mask: 0xFF,
                write_mask: 0xFF,
                reference: 0,
            },
            0xFFFF_FFFF_FFFF_FFFFu64,
            [0u8; 64],
            1u8,
        ),
        // Pass 2: Overlapping edge pass (DECR_WRAP with partial mask)
        (
            StencilFaceState {
                fail_op: sys::VK_STENCIL_OP_KEEP,
                pass_op: sys::VK_STENCIL_OP_DECREMENT_AND_WRAP,
                depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                compare_op: sys::VK_COMPARE_OP_ALWAYS,
                compare_mask: 0xFF,
                write_mask: 0x7F,
                reference: 0,
            },
            0xAAAA_5555_FFFF_00FFu64,
            [0u8; 64],
            2u8,
        ),
        // Pass 3: Skia Cover pass (NOTEQUAL 0, pass ZERO, fail KEEP -> should re-pack!)
        (
            StencilFaceState {
                fail_op: sys::VK_STENCIL_OP_KEEP,
                pass_op: sys::VK_STENCIL_OP_ZERO,
                depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                compare_op: sys::VK_COMPARE_OP_NOT_EQUAL,
                compare_mask: 0xFF,
                write_mask: 0xFF,
                reference: 0,
            },
            u64::MAX,
            [0u8; 64],
            3u8,
        ),
        // Pass 4: Fail-write test (EQUAL 5 -> fails on 0, fail_op REPLACE with 0x3C)
        (
            StencilFaceState {
                fail_op: sys::VK_STENCIL_OP_REPLACE,
                pass_op: sys::VK_STENCIL_OP_KEEP,
                depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                compare_op: sys::VK_COMPARE_OP_EQUAL,
                compare_mask: 0xFF,
                write_mask: 0xFF,
                reference: 0x3C,
            },
            0x00FF_00FF_00FF_00FFu64,
            [0u8; 64],
            4u8,
        ),
    ];

    for (step, (face, live, _, mode)) in passes.iter().enumerate() {
        let mut cov_ref = [0u8; 64];
        for i in 0..64usize {
            cov_ref[i] = match mode {
                1 => ((i as u8).wrapping_mul(3) & 0xF).max(if (i & 3) == 0 { 0xF } else { 0 }),
                2 => {
                    if (i & 1) == 0 {
                        0x5
                    } else {
                        0xF
                    }
                }
                3 => 0xF,
                _ => {
                    if (i % 3) == 0 {
                        0xF
                    } else {
                        0xA
                    }
                }
            };
        }
        let mut cov_cached = cov_ref;
        let s_ref = unsafe {
            ds_wave_attachment_msaa4_generic(
                &ref_att,
                0,
                0,
                0,
                *live,
                &mut cov_ref,
                &out_depth,
                None,
                true,
                &tri,
                &samples,
                false,
                false,
                false,
                false,
                sys::VK_COMPARE_OP_ALWAYS,
                true,
                face,
            )
        };
        let (s_cached, _dirty) = unsafe {
            ds_wave_tile_msaa4_s8(
                &mut tile,
                &mut packed,
                0,
                0,
                w,
                h,
                true,
                0,
                *live,
                &mut cov_cached,
                None,
                true,
                face,
            )
        };
        assert_eq!(
            s_cached.surviving_mask, s_ref.surviving_mask,
            "step {step} mask"
        );
        assert_eq!(cov_cached, cov_ref, "step {step} sample_cov");
        if step == 2 {
            // After Pass 3 (full-cov NOTEQUAL 0 -> ZERO), every pixel must have re-packed!
            assert_eq!(packed, u64::MAX, "step 2 should re-pack all cleared pixels");
        }
    }
    unsafe {
        flush_tile_msaa4_u8(&cached_att, 0, 0, true, packed, true, &tile);
    }
    assert_eq!(cached_buf, ref_buf, "flushed 4x MSAA S8 buffer mismatch");

    // Round-trip fetch from flushed buffer preserves exact packed/unpacked state.
    let mut tile2 = TileMsaa4S8([0xEEu8; 256]);
    unsafe {
        fetch_tile_msaa4_u8(&cached_att, 0, 0, true, packed, &mut tile2);
        let mut rt_buf = vec![0u8; 4 * 64];
        let rt_att = ActiveAttachment {
            ptr: rt_buf.as_mut_ptr(),
            ..cached_att
        };
        flush_tile_msaa4_u8(&rt_att, 0, 0, true, packed, true, &tile2);
        assert_eq!(rt_buf, ref_buf, "fetch+flush round-trip mismatch");
    }

    // 1× S8_UINT cached tile check.
    let mut s1_tile = [0u8; 64];
    let face_inc = StencilFaceState {
        fail_op: sys::VK_STENCIL_OP_KEEP,
        pass_op: sys::VK_STENCIL_OP_INCREMENT_AND_WRAP,
        depth_fail_op: sys::VK_STENCIL_OP_KEEP,
        compare_op: sys::VK_COMPARE_OP_ALWAYS,
        compare_mask: 0xFF,
        write_mask: 0xFF,
        reference: 0,
    };
    let (sum1, dirty1) = unsafe {
        ds_wave_tile_1x(
            s1_tile.as_mut_ptr(),
            sys::VK_FORMAT_S8_UINT,
            0,
            0,
            8,
            8,
            true,
            0,
            0x0F0F_0F0F_0F0F_0F0Fu64,
            &out_depth,
            None,
            false,
            false,
            false,
            false,
            sys::VK_COMPARE_OP_ALWAYS,
            true,
            &face_inc,
        )
    };
    assert!(dirty1);
    assert_eq!(sum1.surviving_mask, 0x0F0F_0F0F_0F0F_0F0Fu64);
    assert_eq!(s1_tile[0], 1);
    assert_eq!(s1_tile[4], 0);
}

#[test]
fn hiz_conservative_default_border_nan_and_s8_fast_clear_resolve() {
    // 1. Default zero-paged HiZTile must decode to conservative (-inf, +inf).
    let def = HiZTile::default();
    assert_eq!(def.z_lo(), f32::NEG_INFINITY);
    assert_eq!(def.z_hi(), f32::INFINITY);

    // 2. Partial 8x8 border tile in reset_area must stay conservative (Indeterminate),
    //    and NaN depth updates must poison tile bounds to (-inf, +inf).
    let hiz = HiZTable::new_boxed();
    hiz.reset_area(
        PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 12,
            max_y: 12,
        },
        0.5,
        0.5,
    );
    let full_t = morton_tile_idx(0, 0);
    let border_t = morton_tile_idx(1, 0);
    unsafe {
        assert_eq!(
            hiz.test_tile(full_t, sys::VK_COMPARE_OP_LESS, 0.8, 0.9),
            HiZResult::TrivialReject
        );
        assert_eq!(
            hiz.test_tile(border_t, sys::VK_COMPARE_OP_LESS, 0.8, 0.9),
            HiZResult::Indeterminate,
            "partial border 8x8 tile must be conservative"
        );
        hiz.update_tile(full_t, f32::NAN, f32::NAN, false);
        assert_eq!(
            hiz.test_tile(full_t, sys::VK_COMPARE_OP_LESS, 0.8, 0.9),
            HiZResult::Indeterminate,
            "NaN depth write must poison Hi-Z to conservative"
        );
    }

    // 3. Armed fast-clear S8_UINT MSAA4 resolve must output the clear stencil (not 0).
    let mut src_buf = vec![0u8; 4 * 64];
    let mut dst_buf = vec![0u8; 64];
    let src_att = ActiveAttachment {
        ptr: src_buf.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: 8,
        bpp: 1,
        format: sys::VK_FORMAT_S8_UINT,
        samples: 4,
        sample_stride: 64,
        ..ActiveAttachment::default()
    };
    let dst_att = ActiveAttachment {
        ptr: dst_buf.as_mut_ptr(),
        samples: 1,
        sample_stride: 0,
        ..src_att
    };
    let fc = crate::types::FastClearTable::new_boxed();
    let area = PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: 8,
        max_y: 8,
    };
    unsafe {
        assert!(fc.try_arm_depth(&src_att, area, false, 1.0, true, 0x5A));
        resolve_depth_stencil_attachment_msaa4(
            &src_att,
            &dst_att,
            area,
            sys::VK_RESOLVE_MODE_NONE,
            sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
            Some(&fc.depth),
        );
    }
    assert!(
        dst_buf.iter().all(|&b| b == 0x5A),
        "S8_UINT MSAA4 fast-clear resolve wrote wrong stencil byte: {:?}",
        &dst_buf[..8]
    );
}

#[test]
fn simd_d32f_early_z_ds_tile_and_d32s8_clear_match_scalar() {
    // 1. D32S8 clear both / depth-only / stencil-only
    let mut row = vec![0u8; 17 * 8];
    let w64 = (0.75f32.to_bits() as u64) | (0xA5u64 << 32);
    unsafe { clear_d32s8_both_fast(row.as_mut_ptr(), 17, w64) };
    for i in 0..17 {
        let got = unsafe { (row.as_ptr().add(i * 8) as *const u64).read_unaligned() };
        assert_eq!(got, w64, "clear_d32s8_both_neon mismatch at {i}");
    }
    let new_d = 0.25f32.to_bits();
    unsafe { clear_d32s8_depth_fast(row.as_mut_ptr(), 17, new_d) };
    for i in 0..17 {
        let d = unsafe { (row.as_ptr().add(i * 8) as *const u32).read_unaligned() };
        assert_eq!(d, new_d);
        assert_eq!(row[i * 8 + 4], 0xA5);
    }
    unsafe { clear_d32s8_stencil_fast(row.as_mut_ptr(), 17, 0x3C) };
    for i in 0..17 {
        let d = unsafe { (row.as_ptr().add(i * 8) as *const u32).read_unaligned() };
        assert_eq!(d, new_d);
        assert_eq!(row[i * 8 + 4], 0x3C);
    }

    // 2. ds_tile_d32f_full_neon across all 8 Vulkan compare ops + NaN poisoning
    let mut dst_init = [0.0f32; 64];
    let mut src_z = [0.0f32; 64];
    for i in 0..64 {
        dst_init[i] = (i as f32) * 0.015;
        src_z[i] = ((63 - i) as f32) * 0.015;
    }
    src_z[10] = dst_init[10]; // exact tie
    for cmp in [
        sys::VK_COMPARE_OP_NEVER,
        sys::VK_COMPARE_OP_LESS,
        sys::VK_COMPARE_OP_EQUAL,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL,
        sys::VK_COMPARE_OP_GREATER,
        sys::VK_COMPARE_OP_NOT_EQUAL,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL,
        sys::VK_COMPARE_OP_ALWAYS,
    ] {
        let mut z_neon = dst_init;
        let (sum, modified) =
            unsafe { ds_tile_d32f_fast(&mut z_neon, &src_z, u64::MAX, false, true, cmp) };
        let mut exp_mask = 0u64;
        let mut z_ref = dst_init;
        let mut exp_min = f32::INFINITY;
        let mut exp_max = f32::NEG_INFINITY;
        for i in 0..64 {
            if depth_compare(cmp, src_z[i], dst_init[i]) {
                exp_mask |= 1u64 << i;
                z_ref[i] = src_z[i];
                exp_min = exp_min.min(src_z[i]);
                exp_max = exp_max.max(src_z[i]);
            }
        }
        assert_eq!(sum.surviving_mask, exp_mask, "cmp={cmp} mask mismatch");
        assert_eq!(modified, exp_mask != 0, "cmp={cmp} modified mismatch");
        assert_eq!(z_neon, z_ref, "cmp={cmp} tile contents mismatch");
        if exp_mask != 0 {
            assert_eq!(sum.written_z_min, exp_min);
            assert_eq!(sum.written_z_max, exp_max);
        }
    }
}

#[test]
fn simd_s8_d24s8_d32s8_and_d32f_partial_mask_match_scalar() {
    let cmp_ops = [
        sys::VK_COMPARE_OP_NEVER,
        sys::VK_COMPARE_OP_LESS,
        sys::VK_COMPARE_OP_EQUAL,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL,
        sys::VK_COMPARE_OP_GREATER,
        sys::VK_COMPARE_OP_NOT_EQUAL,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL,
        sys::VK_COMPARE_OP_ALWAYS,
    ];
    let stencil_ops = [
        sys::VK_STENCIL_OP_KEEP,
        sys::VK_STENCIL_OP_ZERO,
        sys::VK_STENCIL_OP_REPLACE,
        sys::VK_STENCIL_OP_INCREMENT_AND_CLAMP,
        sys::VK_STENCIL_OP_DECREMENT_AND_CLAMP,
        sys::VK_STENCIL_OP_INVERT,
        sys::VK_STENCIL_OP_INCREMENT_AND_WRAP,
        sys::VK_STENCIL_OP_DECREMENT_AND_WRAP,
    ];
    let live_masks = [
        0u64,
        u64::MAX,
        1u64 << 63,
        0x0000_FFFF_0000_FFFF,
        0xA5A5_00FF_1234_5678,
    ];
    let init_s: [u8; 64] = core::array::from_fn(|i| match i {
        0 => 0,
        1 => 1,
        2 => 127,
        3 => 128,
        4 => 254,
        5 => 255,
        _ => ((i * 37 + 13) & 0xFF) as u8,
    });
    let dummy_depth = [0.5f32; 64];

    // 1. Exhaustive S8_UINT, D24_UNORM_S8_UINT (!depth_test), and D32_SFLOAT_S8_UINT (!depth_test)
    for &cmp_op in &cmp_ops {
        for &fail_op in &stencil_ops {
            for &pass_op in &stencil_ops {
                for &(reference, cmp_mask, wr_mask) in &[
                    (0x80u32, 0xFFu32, 0xFFu32),
                    (0x01, 0xFF, 0x00), // read-only clip test
                    (0x5A, 0x0F, 0xF0), // partial compare & write masks
                ] {
                    let face = StencilFaceState {
                        fail_op,
                        pass_op,
                        depth_fail_op: sys::VK_STENCIL_OP_KEEP,
                        compare_op: cmp_op,
                        compare_mask: cmp_mask,
                        write_mask: wr_mask,
                        reference,
                    };
                    for &live_mask in &live_masks {
                        // Scalar oracle
                        let mut ref_s = init_s;
                        let mut exp_surv = 0u64;
                        let mut exp_dirty = false;
                        let r_u8 = (reference & 0xFF) as u8;
                        let cm_u8 = (cmp_mask & 0xFF) as u8;
                        let wm_u8 = (wr_mask & 0xFF) as u8;
                        for lane in 0..64usize {
                            if ((live_mask >> lane) & 1) == 0 {
                                continue;
                            }
                            let dst = ref_s[lane];
                            let op = if stencil_compare(cmp_op, r_u8, dst, cm_u8) {
                                exp_surv |= 1u64 << lane;
                                pass_op
                            } else {
                                fail_op
                            };
                            let next =
                                mask_stencil_write(dst, apply_stencil_op(op, dst, r_u8), wm_u8);
                            if next != dst {
                                ref_s[lane] = next;
                                exp_dirty = true;
                            }
                        }

                        // S8_UINT via ds_wave_tile_1x
                        let mut s8_tile = init_s;
                        let (sum, dirty) = unsafe {
                            ds_wave_tile_1x(
                                s8_tile.as_mut_ptr(),
                                sys::VK_FORMAT_S8_UINT,
                                0,
                                0,
                                64,
                                64,
                                true,
                                0,
                                live_mask,
                                &dummy_depth,
                                None,
                                false,
                                false,
                                false,
                                false,
                                sys::VK_COMPARE_OP_ALWAYS,
                                true,
                                &face,
                            )
                        };
                        assert_eq!(
                            sum.surviving_mask, exp_surv,
                            "S8 surv mismatch cmp={cmp_op} f={fail_op} p={pass_op}"
                        );
                        assert_eq!(
                            dirty, exp_dirty,
                            "S8 dirty mismatch cmp={cmp_op} f={fail_op} p={pass_op}"
                        );
                        assert_eq!(
                            s8_tile, ref_s,
                            "S8 bytes mismatch cmp={cmp_op} f={fail_op} p={pass_op}"
                        );

                        // D24_UNORM_S8_UINT stencil-only (depth bits must stay untouched)
                        let mut d24s8 = TileU32(core::array::from_fn(|i| {
                            ((init_s[i] as u32) << 24) | (0x0012_3400 + i as u32)
                        }));
                        let (sum24, dirty24) = unsafe {
                            ds_wave_tile_32(
                                &mut d24s8,
                                sys::VK_FORMAT_D24_UNORM_S8_UINT,
                                0,
                                0,
                                64,
                                64,
                                true,
                                0,
                                live_mask,
                                &dummy_depth,
                                None,
                                false,
                                false,
                                false,
                                false,
                                sys::VK_COMPARE_OP_ALWAYS,
                                true,
                                &face,
                            )
                        };
                        assert_eq!(sum24.surviving_mask, exp_surv);
                        assert_eq!(dirty24, exp_dirty);
                        for i in 0..64 {
                            assert_eq!((d24s8.0[i] >> 24) as u8, ref_s[i]);
                            assert_eq!(d24s8.0[i] & 0x00FF_FFFF, 0x0012_3400 + i as u32);
                        }

                        // D32_SFLOAT_S8_UINT stencil-only (depth bytes must stay untouched)
                        let mut d32s8 = [0u8; 64 * 8];
                        for i in 0..64 {
                            let z_bits = (0.25f32 + i as f32 * 0.01).to_bits().to_le_bytes();
                            d32s8[i * 8..i * 8 + 4].copy_from_slice(&z_bits);
                            d32s8[i * 8 + 4] = init_s[i];
                        }
                        let (sum32, dirty32) = unsafe {
                            ds_wave_tile_1x(
                                d32s8.as_mut_ptr(),
                                sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
                                0,
                                0,
                                64,
                                64,
                                true,
                                0,
                                live_mask,
                                &dummy_depth,
                                None,
                                false,
                                false,
                                false,
                                false,
                                sys::VK_COMPARE_OP_ALWAYS,
                                true,
                                &face,
                            )
                        };
                        assert_eq!(sum32.surviving_mask, exp_surv);
                        assert_eq!(dirty32, exp_dirty);
                        for i in 0..64 {
                            assert_eq!(d32s8[i * 8 + 4], ref_s[i]);
                            let z_bits = (0.25f32 + i as f32 * 0.01).to_bits().to_le_bytes();
                            assert_eq!(&d32s8[i * 8..i * 8 + 4], &z_bits);
                        }
                    }
                }
            }
        }
    }

    // 2. D32_SFLOAT partial live_mask across all 8 compare ops × write_depth × early_z
    let mut dst_z = [0.0f32; 64];
    let mut src_z = [0.0f32; 64];
    for i in 0..64 {
        dst_z[i] = (i as f32) * 0.015;
        src_z[i] = ((63 - i) as f32) * 0.015;
    }
    src_z[10] = dst_z[10];
    let default_face = StencilFaceState::default();
    for &cmp in &cmp_ops {
        for write_depth in [false, true] {
            for early_z in [false, true] {
                for &live_mask in &live_masks {
                    let mut tile = TileU32(core::array::from_fn(|i| dst_z[i].to_bits()));
                    let (sum, dirty) = unsafe {
                        ds_wave_tile_32(
                            &mut tile,
                            sys::VK_FORMAT_D32_SFLOAT,
                            0,
                            0,
                            64,
                            64,
                            true,
                            0,
                            live_mask,
                            &src_z,
                            None,
                            early_z,
                            false,
                            true,
                            write_depth,
                            cmp,
                            false,
                            &default_face,
                        )
                    };
                    let mut exp_surv = 0u64;
                    let mut exp_z = dst_z;
                    let mut exp_min = f32::INFINITY;
                    let mut exp_max = f32::NEG_INFINITY;
                    let mut exp_cnt = 0u32;
                    for i in 0..64 {
                        if ((live_mask >> i) & 1) == 0 {
                            continue;
                        }
                        let pass = if cmp == sys::VK_COMPARE_OP_NEVER {
                            false
                        } else if early_z || cmp == sys::VK_COMPARE_OP_ALWAYS {
                            true
                        } else {
                            depth_compare(cmp, src_z[i], dst_z[i])
                        };
                        if pass {
                            exp_surv |= 1u64 << i;
                            if write_depth {
                                exp_z[i] = src_z[i];
                                exp_min = exp_min.min(src_z[i]);
                                exp_max = exp_max.max(src_z[i]);
                                exp_cnt += 1;
                            }
                        }
                    }
                    assert_eq!(
                        sum.surviving_mask, exp_surv,
                        "D32F surv cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}"
                    );
                    assert_eq!(dirty, exp_cnt > 0);
                    assert_eq!(sum.written_depth_count, exp_cnt);
                    for i in 0..64 {
                        assert_eq!(tile.0[i], exp_z[i].to_bits());
                    }
                    if exp_cnt > 0 {
                        assert_eq!(sum.written_z_min, exp_min);
                        assert_eq!(sum.written_z_max, exp_max);
                    }
                }
            }
        }
    }
}

#[test]
fn simd_d16_and_d24_depth_and_early_z_match_scalar() {
    let cmp_ops = [
        sys::VK_COMPARE_OP_NEVER,
        sys::VK_COMPARE_OP_LESS,
        sys::VK_COMPARE_OP_EQUAL,
        sys::VK_COMPARE_OP_LESS_OR_EQUAL,
        sys::VK_COMPARE_OP_GREATER,
        sys::VK_COMPARE_OP_NOT_EQUAL,
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL,
        sys::VK_COMPARE_OP_ALWAYS,
    ];
    let live_masks = [
        0u64,
        u64::MAX,
        1u64 << 63,
        0x0000_FFFF_0000_FFFF,
        0xA5A5_00FF_1234_5678,
    ];
    let default_face = StencilFaceState::default();

    // Use exact representable D16/D24 fractions + boundary values (-0.1, 0.0, 1.0, 1.5, NaN)
    // so round-to-nearest-even matches scalar quantize bit-for-bit.
    let mut src_z = [0.0f32; 64];
    let mut init_d16 = [0u16; 64];
    let mut init_d24s8 = [0u32; 64];
    for i in 0..64usize {
        let k16 = ((i * 997) % 65536) as u16;
        init_d16[i] = k16;
        let k24 = ((i * 250_007) % 0x0100_0000) as u32;
        let st = ((i * 17 + 5) & 0xFF) as u32;
        init_d24s8[i] = (st << 24) | k24;
        src_z[i] = match i {
            0 => 0.0,
            1 => 1.0,
            2 => -0.25,
            3 => 1.5,
            4 => f32::NAN,
            5 => (k16 as f32) * D16_INV, // exact tie for D16
            6 => d24_to_f32(k24),        // exact tie for D24
            _ => (((63 - i) * 1000) as f32) * D16_INV,
        };
    }

    // 1. D16_UNORM ds_wave_tile_1x
    for &cmp in &cmp_ops {
        for write_depth in [false, true] {
            for early_z in [false, true] {
                for &live_mask in &live_masks {
                    let mut tile = init_d16;
                    let (sum, dirty) = unsafe {
                        ds_wave_tile_1x(
                            tile.as_mut_ptr() as *mut u8,
                            sys::VK_FORMAT_D16_UNORM,
                            0,
                            0,
                            64,
                            64,
                            true,
                            0,
                            live_mask,
                            &src_z,
                            None,
                            early_z,
                            false,
                            true,
                            write_depth,
                            cmp,
                            false,
                            &default_face,
                        )
                    };
                    let mut exp_surv = 0u64;
                    let mut exp_tile = init_d16;
                    let mut exp_min = u16::MAX;
                    let mut exp_max = 0u16;
                    let mut exp_cnt = 0u32;
                    for i in 0..64 {
                        if ((live_mask >> i) & 1) == 0 {
                            continue;
                        }
                        let sq = if src_z[i].is_nan() {
                            0
                        } else {
                            quantize_d16(src_z[i])
                        };
                        let pass = if cmp == sys::VK_COMPARE_OP_NEVER {
                            false
                        } else if early_z || cmp == sys::VK_COMPARE_OP_ALWAYS {
                            true
                        } else {
                            depth_compare(
                                cmp,
                                (sq as f32) * D16_INV,
                                (init_d16[i] as f32) * D16_INV,
                            )
                        };
                        if pass {
                            exp_surv |= 1u64 << i;
                            if write_depth {
                                exp_tile[i] = sq;
                                exp_min = exp_min.min(sq);
                                exp_max = exp_max.max(sq);
                                exp_cnt += 1;
                            }
                        }
                    }
                    assert_eq!(
                        sum.surviving_mask, exp_surv,
                        "D16 surv cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}"
                    );
                    assert_eq!(dirty, exp_cnt > 0);
                    assert_eq!(sum.written_depth_count, exp_cnt);
                    assert_eq!(
                        tile, exp_tile,
                        "D16 tile cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}"
                    );
                    if exp_cnt > 0 {
                        assert_eq!(sum.written_z_min, (exp_min as f32) * D16_INV);
                        assert_eq!(sum.written_z_max, (exp_max as f32) * D16_INV);
                    }
                }
            }
        }
    }

    // 2. D24_UNORM_S8_UINT & X8_D24_UNORM_PACK32 ds_wave_tile_32 (stencil byte preserved!)
    for fmt in [
        sys::VK_FORMAT_D24_UNORM_S8_UINT,
        sys::VK_FORMAT_X8_D24_UNORM_PACK32,
    ] {
        for &cmp in &cmp_ops {
            for write_depth in [false, true] {
                for early_z in [false, true] {
                    for &live_mask in &live_masks {
                        let mut tile = TileU32(init_d24s8);
                        let (sum, dirty) = unsafe {
                            ds_wave_tile_32(
                                &mut tile,
                                fmt,
                                0,
                                0,
                                64,
                                64,
                                true,
                                0,
                                live_mask,
                                &src_z,
                                None,
                                early_z,
                                false,
                                true,
                                write_depth,
                                cmp,
                                false,
                                &default_face,
                            )
                        };
                        let mut exp_surv = 0u64;
                        let mut exp_tile = init_d24s8;
                        let mut exp_min = u32::MAX;
                        let mut exp_max = 0u32;
                        let mut exp_cnt = 0u32;
                        for i in 0..64 {
                            if ((live_mask >> i) & 1) == 0 {
                                continue;
                            }
                            let sq = if src_z[i].is_nan() {
                                0
                            } else {
                                quantize_d24(src_z[i])
                            };
                            let dq = init_d24s8[i] & 0x00FF_FFFF;
                            let pass = if cmp == sys::VK_COMPARE_OP_NEVER {
                                false
                            } else if early_z || cmp == sys::VK_COMPARE_OP_ALWAYS {
                                true
                            } else {
                                depth_compare(cmp, d24_to_f32(sq), d24_to_f32(dq))
                            };
                            if pass {
                                exp_surv |= 1u64 << i;
                                if write_depth {
                                    exp_tile[i] = if fmt == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                                        (init_d24s8[i] & 0xFF00_0000) | sq
                                    } else {
                                        sq
                                    };
                                    exp_min = exp_min.min(sq);
                                    exp_max = exp_max.max(sq);
                                    exp_cnt += 1;
                                }
                            }
                        }
                        assert_eq!(
                            sum.surviving_mask, exp_surv,
                            "D24 surv fmt={fmt} cmp={cmp} wd={write_depth} ez={early_z}"
                        );
                        assert_eq!(dirty, exp_cnt > 0);
                        assert_eq!(sum.written_depth_count, exp_cnt);
                        assert_eq!(
                            tile.0, exp_tile,
                            "D24 tile fmt={fmt} cmp={cmp} wd={write_depth} ez={early_z}"
                        );
                        if exp_cnt > 0 {
                            assert_eq!(sum.written_z_min, d24_to_f32(exp_min));
                            assert_eq!(sum.written_z_max, d24_to_f32(exp_max));
                        }
                    }
                }
            }
        }
    }

    // 3. early_z_tile_1x (D16) & early_z_tile_32 (D24S8) vs scalar TriangleSetup::eval_depth_at
    let mut v0 = vrooom_rast::ClipVertex::default();
    v0.pos = [-1.0, -1.0, 0.2, 1.0];
    let mut v1 = vrooom_rast::ClipVertex::default();
    v1.pos = [1.0, -1.0, 0.8, 1.0];
    let mut v2 = vrooom_rast::ClipVertex::default();
    v2.pos = [-1.0, 1.0, 0.5, 1.0];
    let vp = vrooom_rast::Viewport::new(64, 64);
    let mut tri = TriangleSetup::default();
    assert!(tri.build(
        &v0,
        &v1,
        &v2,
        &vp,
        vp.pixel_rect(),
        vrooom_rast::CullMode::None,
        vrooom_rast::FrontFace::CounterClockwise,
        0,
    ));
    let tile_d24 = TileU32(init_d24s8);
    for &cmp in &cmp_ops {
        for &live_mask in &live_masks {
            let got_d16 = unsafe {
                early_z_tile_1x(
                    init_d16.as_ptr() as *const u8,
                    sys::VK_FORMAT_D16_UNORM,
                    cmp,
                    &tri,
                    0,
                    0,
                    64,
                    64,
                    true,
                    0,
                    live_mask,
                )
            };
            let got_d24 = unsafe {
                early_z_tile_32(
                    &tile_d24,
                    sys::VK_FORMAT_D24_UNORM_S8_UINT,
                    cmp,
                    &tri,
                    0,
                    0,
                    64,
                    64,
                    true,
                    0,
                    live_mask,
                )
            };
            let mut exp_d16 = 0u64;
            let mut exp_d24 = 0u64;
            for lane in 0..64usize {
                if ((live_mask >> lane) & 1) == 0 {
                    continue;
                }
                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
                let px = (qx as i32) + ((lane & 1) as i32);
                let py = (qy as i32) + (((lane >> 1) & 1) as i32);
                let z = tri
                    .eval_depth_at(px as f32 + 0.5, py as f32 + 0.5)
                    .clamp(0.0, 1.0);
                let q16 = (z * D16_MAX).round_ties_even() as u16;
                if depth_compare(
                    cmp,
                    (q16 as f32) * D16_INV,
                    (init_d16[lane] as f32) * D16_INV,
                ) {
                    exp_d16 |= 1u64 << lane;
                }
                let q24 = quantize_d24(z);
                if depth_compare(cmp, d24_to_f32(q24), d24_to_f32(init_d24s8[lane])) {
                    exp_d24 |= 1u64 << lane;
                }
            }
            assert_eq!(
                got_d16, exp_d16,
                "early_z D16 cmp={cmp} mask={live_mask:#x}"
            );
            assert_eq!(
                got_d24, exp_d24,
                "early_z D24 cmp={cmp} mask={live_mask:#x}"
            );
        }
    }
}

#[test]
fn multipass_equal_depth_invariance_early_ds_vs_eval_depth_at() {
    // Regression test for PERF-1: Z-prepass (`early_ds_tile_1x`) followed by a
    // `VK_COMPARE_OP_EQUAL` pass evaluated via `eval_depth_at` + `ds_wave_tile_1x`
    // must achieve 100% (0 dropped pixels) invariance on both D32_SFLOAT and D24_UNORM_S8_UINT.
    let vp = vrooom_rast::Viewport::new(1024, 768);
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed & 0x00FF_FFFF) as f32) / (0x0100_0000 as f32)
    };
    let stencil_off = StencilFaceState::default();
    let mut tested_tris = 0usize;
    for _ in 0..120 {
        let mut verts = [vrooom_rast::ClipVertex::default(); 3];
        for v in &mut verts {
            let x = next_f() * 2.0 - 1.0;
            let y = next_f() * 2.0 - 1.0;
            let z = next_f();
            let w = 0.25 + next_f() * 8.0;
            v.pos = [x * w, y * w, z * w, w];
        }
        let mut tri = TriangleSetup::default();
        if !tri.build(
            &verts[0],
            &verts[1],
            &verts[2],
            &vp,
            vp.pixel_rect(),
            vrooom_rast::CullMode::None,
            vrooom_rast::FrontFace::CounterClockwise,
            0,
        ) {
            continue;
        }
        tested_tris += 1;
        let tx = (tri.bbox.min_x / 8) * 8;
        let ty = (tri.bbox.min_y / 8) * 8;
        let mut out_depth = [0.0f32; 64];
        for lane in 0..64usize {
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[lane >> 2];
            let px = tx + (qx as i32) + ((lane & 1) as i32);
            let py = ty + (qy as i32) + (((lane >> 1) & 1) as i32);
            out_depth[lane] = tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5);
        }
        for &fmt in &[sys::VK_FORMAT_D32_SFLOAT, sys::VK_FORMAT_D24_UNORM_S8_UINT] {
            let mut tile = TileU32(
                [if fmt == sys::VK_FORMAT_D32_SFLOAT {
                    1.0f32.to_bits()
                } else {
                    0x00FF_FFFF
                }; 64],
            );
            let (pass1, _) = unsafe {
                early_ds_tile_1x(
                    tile.0.as_mut_ptr() as *mut u8,
                    fmt,
                    &tri,
                    tx,
                    ty,
                    u64::MAX,
                    false,
                    true,
                    sys::VK_COMPARE_OP_ALWAYS,
                )
            }
            .expect("early_ds_tile_1x supports D32F and D24S8");
            assert_eq!(
                pass1.surviving_mask,
                u64::MAX,
                "prepass should accept all lanes fmt={fmt}"
            );
            let (pass2, _) = unsafe {
                ds_wave_tile_1x(
                    tile.0.as_mut_ptr() as *mut u8,
                    fmt,
                    tx,
                    ty,
                    1024,
                    768,
                    true,
                    0,
                    u64::MAX,
                    &out_depth,
                    None,
                    false,
                    false,
                    true,
                    false,
                    sys::VK_COMPARE_OP_EQUAL,
                    false,
                    &stencil_off,
                )
            };
            assert_eq!(
                pass2.surviving_mask, u64::MAX,
                "VK_COMPARE_OP_EQUAL second pass dropped pixels! fmt={fmt} tx={tx} ty={ty} pass2={:#018x}",
                pass2.surviving_mask
            );
        }
    }
    assert!(tested_tris >= 40);
}

#[test]
fn depth_bounds_keeps_stored_depth_inside_inclusive_range() {
    let bounds = DepthBounds {
        enable: true,
        min: 0.25,
        max: 0.75,
    };
    assert!(bounds.contains(0.25));
    assert!(bounds.contains(0.50));
    assert!(bounds.contains(0.75));
    assert!(!bounds.contains(0.249));
    assert!(!bounds.contains(0.751));
    assert!(!bounds.contains(f32::NAN));

    let disabled = DepthBounds::DISABLED;
    assert!(disabled.contains(0.0));
    assert!(disabled.contains(1.0));
    assert!(disabled.contains(f32::NAN));
}

#[test]
fn depth_bounds_filters_1x_d32f_tile_by_stored_depth() {
    let mut tile = TileU32([0u32; 64]);
    // Quad-linear lane 0 is pixel (0,0). Store 0.10, 0.50, 0.90 in the first three lanes.
    tile.0[0] = 0.10f32.to_bits();
    tile.0[1] = 0.50f32.to_bits();
    tile.0[2] = 0.90f32.to_bits();
    tile.0[3] = 0.25f32.to_bits();

    let bounds = DepthBounds {
        enable: true,
        min: 0.25,
        max: 0.75,
    };
    let live = 0b1111u64;
    let filtered = unsafe {
        apply_depth_bounds_tile_1x(
            tile.0.as_ptr() as *const u8,
            sys::VK_FORMAT_D32_SFLOAT,
            0,
            0,
            8,
            8,
            true,
            0,
            live,
            bounds,
        )
    };
    // Lane 0 (0.10) fails, lane 1 (0.50) passes, lane 2 (0.90) fails, lane 3 (0.25) passes.
    assert_eq!(filtered, 0b1010);

    let unchanged = unsafe {
        apply_depth_bounds_tile_1x(
            tile.0.as_ptr() as *const u8,
            sys::VK_FORMAT_D32_SFLOAT,
            0,
            0,
            8,
            8,
            true,
            0,
            live,
            DepthBounds::DISABLED,
        )
    };
    assert_eq!(unchanged, live);
}

#[test]
fn depth_bounds_filters_attachment_and_skips_when_no_depth() {
    let mut buf = [0u8; 8 * 8 * 4];
    let att = ActiveAttachment {
        ptr: buf.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: 32,
        bpp: 4,
        format: sys::VK_FORMAT_D32_SFLOAT,
        samples: 1,
        ..ActiveAttachment::default()
    };
    unsafe {
        write_depth_stencil(&att, 0, 0, true, 0.10, false, 0);
        write_depth_stencil(&att, 1, 0, true, 0.50, false, 0);
    }
    let bounds = DepthBounds {
        enable: true,
        min: 0.25,
        max: 0.75,
    };
    // quad_base 0, lanes 0 and 1 cover pixels (0,0) and (1,0).
    let filtered = unsafe { apply_depth_bounds_attachment_1x(&att, 0, 0, 0, 0b0011, bounds) };
    assert_eq!(filtered, 0b0010);

    let mut s8 = [0u8; 64];
    let s8_att = ActiveAttachment {
        ptr: s8.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: 8,
        bpp: 1,
        format: sys::VK_FORMAT_S8_UINT,
        samples: 1,
        ..ActiveAttachment::default()
    };
    let s8_live = unsafe { apply_depth_bounds_attachment_1x(&s8_att, 0, 0, 0, 0b0011, bounds) };
    assert_eq!(
        s8_live, 0b0011,
        "depth bounds is a no-op without a depth aspect"
    );
}

#[test]
fn depth_bounds_filters_msaa4_per_sample_coverage() {
    let mut tile = crate::rop::TileMsaa4([0u32; 256]);
    // Pixel 0 samples: s0=0.10, s1=0.50, s2=0.90, s3=0.40. Unpacked layout: s0_idx = tlane.
    tile.0[0] = 0.10f32.to_bits();
    tile.0[4] = 0.50f32.to_bits();
    tile.0[8] = 0.90f32.to_bits();
    tile.0[12] = 0.40f32.to_bits();

    let mut sample_cov = [0u8; 64];
    sample_cov[0] = 0xF;
    let packed = 0u64;
    let bounds = DepthBounds {
        enable: true,
        min: 0.25,
        max: 0.75,
    };
    let surviving = unsafe {
        apply_depth_bounds_tile_msaa4(
            &tile,
            packed,
            sys::VK_FORMAT_D32_SFLOAT,
            0,
            0,
            8,
            8,
            true,
            0,
            0b0001,
            &mut sample_cov,
            bounds,
        )
    };
    assert_eq!(surviving, 0b0001);
    assert_eq!(
        sample_cov[0], 0b1010,
        "only samples 1 and 3 are inside [0.25, 0.75]"
    );
}

#[inline]
fn ref_f32_min_ignore_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        a.min(b)
    }
}

#[inline]
fn ref_f32_max_ignore_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        a.max(b)
    }
}

#[inline]
fn ref_d32_resolve(dv: [f32; 4], dm: sys::VkResolveModeFlagBits) -> f32 {
    match dm {
        sys::VK_RESOLVE_MODE_AVERAGE_BIT => ((dv[0] + dv[1]) + dv[2] + dv[3]) * 0.25,
        sys::VK_RESOLVE_MODE_MIN_BIT => ref_f32_min_ignore_nan(
            ref_f32_min_ignore_nan(ref_f32_min_ignore_nan(dv[0], dv[1]), dv[2]),
            dv[3],
        ),
        sys::VK_RESOLVE_MODE_MAX_BIT => ref_f32_max_ignore_nan(
            ref_f32_max_ignore_nan(ref_f32_max_ignore_nan(dv[0], dv[1]), dv[2]),
            dv[3],
        ),
        _ => dv[0],
    }
}

#[inline]
fn ref_d24_resolve(
    words: [u32; 4],
    dm: sys::VkResolveModeFlagBits,
    sm: sys::VkResolveModeFlagBits,
    do_d: bool,
    do_s: bool,
    is_x8_d24: bool,
    prev: u32,
) -> u32 {
    let dm24 = 0x00FF_FFFFu32;
    let ed = match dm {
        sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
            // Exact round-ties-even `(s / 4.0).round_ties_even()`, matching `quantize_d24`.
            let s = (words[0] & dm24) + (words[1] & dm24) + (words[2] & dm24) + (words[3] & dm24);
            (s + 1 + ((s >> 2) & 1)) >> 2
        }
        sys::VK_RESOLVE_MODE_MIN_BIT => (words[0] & dm24)
            .min(words[1] & dm24)
            .min(words[2] & dm24)
            .min(words[3] & dm24),
        sys::VK_RESOLVE_MODE_MAX_BIT => (words[0] & dm24)
            .max(words[1] & dm24)
            .max(words[2] & dm24)
            .max(words[3] & dm24),
        _ => words[0] & dm24,
    };
    if is_x8_d24 {
        return ed;
    }
    let es = match sm {
        sys::VK_RESOLVE_MODE_MIN_BIT => (words[0] >> 24)
            .min(words[1] >> 24)
            .min(words[2] >> 24)
            .min(words[3] >> 24),
        sys::VK_RESOLVE_MODE_MAX_BIT => (words[0] >> 24)
            .max(words[1] >> 24)
            .max(words[2] >> 24)
            .max(words[3] >> 24),
        _ => words[0] >> 24,
    };
    (if do_d { ed } else { prev & dm24 }) | (if do_s { es << 24 } else { prev & 0xFF00_0000 })
}

#[test]
fn msaa_ds_resolve_fast_matches_reference_all_modes() {
    let (w, h, x0) = (40usize, 3usize, 3i32);
    let modes_d = [
        sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        sys::VK_RESOLVE_MODE_AVERAGE_BIT,
        sys::VK_RESOLVE_MODE_MIN_BIT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
    ];
    let modes_s = [
        sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        sys::VK_RESOLVE_MODE_MIN_BIT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
    ];
    let mut state = 0x1234_5678u32;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let snan_bits: u32 = 0x7F81_4623;
    let special_f32: [[u32; 4]; 10] = [
        // qNaN in sample 0, 1, 2, 3
        [
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
        [
            0.25f32.to_bits(),
            f32::NAN.to_bits(),
            0.75f32.to_bits(),
            0.5f32.to_bits(),
        ],
        [
            0.25f32.to_bits(),
            0.75f32.to_bits(),
            f32::NAN.to_bits(),
            0.5f32.to_bits(),
        ],
        [
            0.25f32.to_bits(),
            0.75f32.to_bits(),
            0.5f32.to_bits(),
            f32::NAN.to_bits(),
        ],
        // sNaN in sample 0 and sample 1 (catches AVX-512 VRANGEPS / NEON FMAXNM sNaN hazard)
        [
            snan_bits,
            1.0f32.to_bits(),
            (-1.0f32).to_bits(),
            (-2.0f32).to_bits(),
        ],
        [
            1.0f32.to_bits(),
            snan_bits,
            (-1.0f32).to_bits(),
            (-2.0f32).to_bits(),
        ],
        // All-NaN (mix of qNaN and sNaN)
        [
            f32::NAN.to_bits(),
            snan_bits,
            f32::NAN.to_bits(),
            f32::NAN.to_bits(),
        ],
        // -Inf and +Inf
        [
            f32::NEG_INFINITY.to_bits(),
            (-1.0f32).to_bits(),
            0.5f32.to_bits(),
            f32::INFINITY.to_bits(),
        ],
        [
            0.25f32.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            (-0.5f32).to_bits(),
            0.0f32.to_bits(),
        ],
        // -0.0 and +0.0 together
        [
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
        ],
    ];
    for format in [
        sys::VK_FORMAT_D32_SFLOAT,
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
        sys::VK_FORMAT_D24_UNORM_S8_UINT,
        sys::VK_FORMAT_X8_D24_UNORM_PACK32,
    ] {
        let bpp = if format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT {
            8
        } else {
            4
        };
        let stride = w * bpp + 4;
        let plane = stride * h;
        let mut src_buf = vec![0u8; plane * 4];
        for b in src_buf.iter_mut() {
            *b = rnd() as u8;
        }
        let is_d32 =
            format == sys::VK_FORMAT_D32_SFLOAT || format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
        if is_d32 {
            // Place special f32 edge cases in both the SIMD vector body (row 0) and scalar tail (row 1).
            for (idx, quad) in special_f32.iter().enumerate() {
                for (k, &bits) in quad.iter().enumerate() {
                    let off = k * plane + (x0 as usize + idx) * bpp;
                    src_buf[off..off + 4].copy_from_slice(&bits.to_le_bytes());
                }
            }
            for (tail_i, &quad) in [special_f32[1], special_f32[4], special_f32[7]]
                .iter()
                .enumerate()
            {
                let px = w - 3 + tail_i;
                for (k, &bits) in quad.iter().enumerate() {
                    let off = k * plane + stride + px * bpp;
                    src_buf[off..off + 4].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        let has_stencil = format_has_stencil(format);
        for &dm in &modes_d {
            for &sm in &modes_s {
                for (do_d, do_s) in [(true, true), (true, false), (false, true)] {
                    if !has_stencil && do_s {
                        continue;
                    }
                    let mut dst_buf = vec![0xA5u8; plane];
                    let src_att = ActiveAttachment {
                        ptr: src_buf.as_mut_ptr(),
                        width: w as u32,
                        height: h as u32,
                        row_stride: stride as u32,
                        bpp: bpp as u32,
                        format,
                        samples: 4,
                        sample_stride: plane as u64,
                        ..ActiveAttachment::default()
                    };
                    let dst_att = ActiveAttachment {
                        ptr: dst_buf.as_mut_ptr(),
                        samples: 1,
                        sample_stride: 0,
                        ..src_att
                    };
                    let area = PixelRect {
                        min_x: x0,
                        min_y: 0,
                        max_x: w as i32,
                        max_y: h as i32,
                    };
                    unsafe {
                        resolve_depth_stencil_attachment_msaa4(
                            &src_att,
                            &dst_att,
                            area,
                            if do_d { dm } else { sys::VK_RESOLVE_MODE_NONE },
                            if do_s { sm } else { sys::VK_RESOLVE_MODE_NONE },
                            None,
                        );
                    }
                    for py in 0..h {
                        // Pixels outside `area` (`0..x0`) and row-stride padding must stay untouched.
                        for px in 0..x0 as usize {
                            let doff = py * stride + px * bpp;
                            assert!(
                                dst_buf[doff..doff + bpp].iter().all(|&b| b == 0xA5),
                                "fmt={format} clobbered outside area at px={px} py={py}"
                            );
                        }
                        let pad_off = py * stride + w * bpp;
                        assert!(
                            dst_buf[pad_off..pad_off + 4].iter().all(|&b| b == 0xA5),
                            "fmt={format} clobbered stride padding at py={py}"
                        );
                        for px in x0 as usize..w {
                            let words: [u32; 4] = core::array::from_fn(|s| {
                                let off = s * plane + py * stride + px * bpp;
                                u32::from_le_bytes(src_buf[off..off + 4].try_into().unwrap())
                            });
                            let doff = py * stride + px * bpp;
                            let got =
                                u32::from_le_bytes(dst_buf[doff..doff + 4].try_into().unwrap());
                            if !is_d32 {
                                let is_x8 = format == sys::VK_FORMAT_X8_D24_UNORM_PACK32;
                                let exp =
                                    ref_d24_resolve(words, dm, sm, do_d, do_s, is_x8, 0xA5A5_A5A5);
                                assert_eq!(
                                    got, exp,
                                    "D24 fmt={format} dm={dm} sm={sm} do_d={do_d} do_s={do_s} px={px} py={py} got={got:#010x} exp={exp:#010x}"
                                );
                            } else if do_d {
                                let dv = words.map(f32::from_bits);
                                let ed = ref_d32_resolve(dv, dm);
                                let gf = f32::from_bits(got);
                                assert!(
                                    gf == ed || (gf.is_nan() && ed.is_nan()),
                                    "D32 dm={dm} px={px} py={py} got={got:#010x} ({gf}) exp={:#010x} ({ed})",
                                    ed.to_bits()
                                );
                            }
                            if format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT && do_s {
                                let sv: [u8; 4] = core::array::from_fn(|s| {
                                    src_buf[s * plane + py * stride + px * bpp + 4]
                                });
                                let es = match sm {
                                    sys::VK_RESOLVE_MODE_MIN_BIT => *sv.iter().min().unwrap(),
                                    sys::VK_RESOLVE_MODE_MAX_BIT => *sv.iter().max().unwrap(),
                                    _ => sv[0],
                                };
                                assert_eq!(dst_buf[doff + 4], es, "S8 sm={sm} px={px}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn msaa_ds_resolve_unaligned_subvector_and_border_guard() {
    // True 1-byte misaligned pointers (`ptr.add(1)`) catch debug `from_raw_parts(_mut)` alignment
    // assertions, plus sub-vector widths (`count < 4`) and border non-clobber checks.
    let modes_d = [
        sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        sys::VK_RESOLVE_MODE_AVERAGE_BIT,
        sys::VK_RESOLVE_MODE_MIN_BIT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
    ];
    let modes_s = [
        sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        sys::VK_RESOLVE_MODE_MIN_BIT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
    ];
    for format in [
        sys::VK_FORMAT_D32_SFLOAT,
        sys::VK_FORMAT_D24_UNORM_S8_UINT,
        sys::VK_FORMAT_X8_D24_UNORM_PACK32,
    ] {
        let is_d32 = format == sys::VK_FORMAT_D32_SFLOAT;
        let is_x8 = format == sys::VK_FORMAT_X8_D24_UNORM_PACK32;
        let has_stencil = format_has_stencil(format);
        // Test sub-vector counts (1, 2, 3) and a multi-vector+tail count (19) with non-zero x0/y0.
        for &(w, h, x0, x1, y0, y1) in &[
            (5usize, 3usize, 1i32, 2i32, 1i32, 2i32), // count = 1
            (6, 3, 2, 4, 1, 3),                       // count = 2
            (7, 3, 2, 5, 0, 2),                       // count = 3
            (25, 3, 3, 22, 1, 3),                     // count = 19 (SIMD + tail)
        ] {
            let bpp = 4usize;
            // Odd stride (not a multiple of 4) combined with +1 base offset tests every row unaligned.
            let stride = w * bpp + 1;
            let plane = stride * h;
            let mut src_raw = vec![0xCCu8; 1 + plane * 4 + 1];
            let mut state = 0xCAFE_BABEu32 ^ (w as u32);
            for py in 0..h {
                for px in 0..w {
                    for s in 0..4usize {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        let word = if is_d32 {
                            match (px + s) % 9 {
                                0 => f32::NAN.to_bits(),
                                1 => f32::NEG_INFINITY.to_bits(),
                                2 => f32::INFINITY.to_bits(),
                                3 => (-0.0f32).to_bits(),
                                4 => 0.0f32.to_bits(),
                                _ => (((state & 0xFFFF) as f32) / 65535.0 - 0.5).to_bits(),
                            }
                        } else {
                            state
                        };
                        let off = 1 + s * plane + py * stride + px * bpp;
                        src_raw[off..off + 4].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
            for &dm in &modes_d {
                for &sm in &modes_s {
                    for (do_d, do_s) in [(true, true), (true, false), (false, true)] {
                        if !has_stencil && do_s {
                            continue;
                        }
                        let mut dst_raw = vec![0xA5u8; 1 + plane + 1];
                        let src_att = ActiveAttachment {
                            ptr: unsafe { src_raw.as_mut_ptr().add(1) },
                            width: w as u32,
                            height: h as u32,
                            row_stride: stride as u32,
                            bpp: bpp as u32,
                            format,
                            samples: 4,
                            sample_stride: plane as u64,
                            ..ActiveAttachment::default()
                        };
                        let dst_att = ActiveAttachment {
                            ptr: unsafe { dst_raw.as_mut_ptr().add(1) },
                            samples: 1,
                            sample_stride: 0,
                            ..src_att
                        };
                        let area = PixelRect {
                            min_x: x0,
                            min_y: y0,
                            max_x: x1,
                            max_y: y1,
                        };
                        unsafe {
                            resolve_depth_stencil_attachment_msaa4(
                                &src_att,
                                &dst_att,
                                area,
                                if do_d { dm } else { sys::VK_RESOLVE_MODE_NONE },
                                if do_s { sm } else { sys::VK_RESOLVE_MODE_NONE },
                                None,
                            );
                        }
                        // Guard bytes before and after the buffer must remain untouched.
                        assert_eq!(dst_raw[0], 0xA5);
                        assert_eq!(dst_raw[1 + plane], 0xA5);
                        for py in 0..h {
                            // Unaligned stride padding byte must stay 0xA5.
                            assert_eq!(dst_raw[1 + py * stride + w * bpp], 0xA5);
                            for px in 0..w {
                                let doff = 1 + py * stride + px * bpp;
                                let in_area = (px as i32) >= x0
                                    && (px as i32) < x1
                                    && (py as i32) >= y0
                                    && (py as i32) < y1;
                                if !in_area {
                                    assert_eq!(
                                        &dst_raw[doff..doff + 4],
                                        &[0xA5; 4],
                                        "unaligned clobber outside area fmt={format} px={px} py={py}"
                                    );
                                    continue;
                                }
                                let words: [u32; 4] = core::array::from_fn(|s| {
                                    let off = 1 + s * plane + py * stride + px * bpp;
                                    u32::from_le_bytes(src_raw[off..off + 4].try_into().unwrap())
                                });
                                let got =
                                    u32::from_le_bytes(dst_raw[doff..doff + 4].try_into().unwrap());
                                if is_d32 {
                                    let ed = ref_d32_resolve(words.map(f32::from_bits), dm);
                                    let gf = f32::from_bits(got);
                                    assert!(
                                        gf == ed || (gf.is_nan() && ed.is_nan()),
                                        "unaligned D32 dm={dm} count={} px={px} py={py} got={got:#010x} exp={:#010x}",
                                        x1 - x0,
                                        ed.to_bits()
                                    );
                                } else {
                                    let exp = ref_d24_resolve(
                                        words,
                                        dm,
                                        sm,
                                        do_d,
                                        do_s,
                                        is_x8,
                                        0xA5A5_A5A5,
                                    );
                                    assert_eq!(
                                        got, exp,
                                        "unaligned D24 fmt={format} dm={dm} sm={sm} do_d={do_d} do_s={do_s} count={} px={px} py={py}",
                                        x1 - x0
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

#[test]
fn msaa_ds_resolve_fast_clear_inactive_and_active_tiles() {
    use crate::types::FastClearTable;

    // 32x16 = 4x2 grid of 8x8 tiles (all within super-tile (0, 0)).
    let (w, h) = (32usize, 16usize);
    let bpp = 4usize;
    let stride = w * bpp;
    let plane = stride * h;
    let full_area = PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: w as i32,
        max_y: h as i32,
    };
    let sub_area = PixelRect {
        min_x: 3,
        min_y: 2,
        max_x: 29,
        max_y: 14,
    };
    let modes_d = [
        sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        sys::VK_RESOLVE_MODE_AVERAGE_BIT,
        sys::VK_RESOLVE_MODE_MIN_BIT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
    ];
    let modes_s = [
        sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        sys::VK_RESOLVE_MODE_MIN_BIT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
    ];

    for format in [
        sys::VK_FORMAT_D32_SFLOAT,
        sys::VK_FORMAT_D24_UNORM_S8_UINT,
        sys::VK_FORMAT_X8_D24_UNORM_PACK32,
    ] {
        let is_d32 = format == sys::VK_FORMAT_D32_SFLOAT;
        let is_x8 = format == sys::VK_FORMAT_X8_D24_UNORM_PACK32;
        let has_stencil = format_has_stencil(format);

        // Fill MSAA src with distinctive non-clear values (including D24 average half-way ties
        // [0, 0, 1, 1] -> integer (+2)>>2 = 1 vs scalar f64 round_ties_even = 0).
        let mut src_buf = vec![0u8; plane * 4];
        for py in 0..h {
            for px in 0..w {
                for s in 0..4usize {
                    let word: u32 = if is_d32 {
                        (0.125 + (px as f32) * 0.01 + (py as f32) * 0.02 + (s as f32) * 0.05)
                            .to_bits()
                    } else if px == 0 && py == 0 {
                        let d = if s < 2 { 0u32 } else { 1u32 };
                        let st = (0x10 + s as u32 * 5) << 24;
                        d | st
                    } else {
                        let d = ((px * 1234 + py * 5678 + s * 999) as u32) & 0x00FF_FFFF;
                        let st = (((px * 7 + py * 13 + s * 31) & 0xFF) as u32) << 24;
                        d | st
                    };
                    let off = s * plane + py * stride + px * bpp;
                    src_buf[off..off + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        let src_att = ActiveAttachment {
            ptr: src_buf.as_mut_ptr(),
            width: w as u32,
            height: h as u32,
            row_stride: stride as u32,
            bpp: bpp as u32,
            format,
            samples: 4,
            sample_stride: plane as u64,
            ..ActiveAttachment::default()
        };

        // 1. Inactive FastClearPlane (`Some(&fc.depth)` when `!fc.depth.is_active()`):
        //    this is what `vrooom-icd` passes on every single-layer non-CLEAR render pass.
        let inactive_fc = FastClearTable::new_boxed();
        assert!(!inactive_fc.depth.is_active());
        for &dm in &modes_d {
            for &sm in &modes_s {
                for (do_d, do_s) in [(true, true), (true, false), (false, true)] {
                    if !has_stencil && do_s {
                        continue;
                    }
                    let mut dst_buf = vec![0xA5u8; plane];
                    let dst_att = ActiveAttachment {
                        ptr: dst_buf.as_mut_ptr(),
                        samples: 1,
                        sample_stride: 0,
                        ..src_att
                    };
                    unsafe {
                        resolve_depth_stencil_attachment_msaa4(
                            &src_att,
                            &dst_att,
                            full_area,
                            if do_d { dm } else { sys::VK_RESOLVE_MODE_NONE },
                            if do_s { sm } else { sys::VK_RESOLVE_MODE_NONE },
                            Some(&inactive_fc.depth),
                        );
                    }
                    for py in 0..h {
                        for px in 0..w {
                            let words: [u32; 4] = core::array::from_fn(|s| {
                                let off = s * plane + py * stride + px * bpp;
                                u32::from_le_bytes(src_buf[off..off + 4].try_into().unwrap())
                            });
                            let doff = py * stride + px * bpp;
                            let got =
                                u32::from_le_bytes(dst_buf[doff..doff + 4].try_into().unwrap());
                            if is_d32 {
                                let ed = ref_d32_resolve(words.map(f32::from_bits), dm);
                                let gf = f32::from_bits(got);
                                assert!(gf == ed || (gf.is_nan() && ed.is_nan()));
                            } else {
                                let exp =
                                    ref_d24_resolve(words, dm, sm, do_d, do_s, is_x8, 0xA5A5_A5A5);
                                assert_eq!(
                                    got, exp,
                                    "inactive fc fmt={format} dm={dm} sm={sm} do_d={do_d} do_s={do_s} px={px} py={py}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. Active FastClearPlane (`LOAD_OP_CLEAR` pass) with mixed cleared and touched tiles:
        //    Row ty=0: tile (0,0)=cleared, (1,0)=touched, (2,0)=touched, (3,0)=cleared
        //    Row ty=1: tile (0,1)=touched, (1,1)=cleared, (2,1)=cleared, (3,1)=touched
        let clear_d = 0.75f32;
        let clear_s = 0x5Au32;
        let clear_word = if is_d32 {
            clear_d.to_bits()
        } else if is_x8 {
            quantize_d24(clear_d)
        } else {
            quantize_d24(clear_d) | (clear_s << 24)
        };
        let active_fc = FastClearTable::new_boxed();
        let touched_tiles = [(1u32, 0u32), (2, 0), (0, 1), (3, 1)];
        unsafe {
            assert!(active_fc.try_arm_depth(
                &src_att,
                full_area,
                true,
                clear_d,
                has_stencil,
                clear_s,
            ));
            let (mask_ptr, mut mask, _, _) = active_fc.depth.lookup_supertile_ds(0, 0, 0, &src_att);
            assert!(!mask_ptr.is_null());
            for &(tx, ty) in &touched_tiles {
                // SuperTileSize::S64 has 8 tiles per side.
                mask &= !(1u64 << (ty * 8 + tx));
            }
            *mask_ptr = mask;
        }
        assert!(active_fc.depth.is_active());

        for area in [full_area, sub_area] {
            for &dm in &modes_d {
                for &sm in &modes_s {
                    for (do_d, do_s) in [(true, true), (true, false), (false, true)] {
                        if !has_stencil && do_s {
                            continue;
                        }
                        let mut dst_buf = vec![0xA5u8; plane];
                        let dst_att = ActiveAttachment {
                            ptr: dst_buf.as_mut_ptr(),
                            samples: 1,
                            sample_stride: 0,
                            ..src_att
                        };
                        unsafe {
                            resolve_depth_stencil_attachment_msaa4(
                                &src_att,
                                &dst_att,
                                area,
                                if do_d { dm } else { sys::VK_RESOLVE_MODE_NONE },
                                if do_s { sm } else { sys::VK_RESOLVE_MODE_NONE },
                                Some(&active_fc.depth),
                            );
                        }
                        for py in 0..h {
                            for px in 0..w {
                                let doff = py * stride + px * bpp;
                                let in_area = (px as i32) >= area.min_x
                                    && (px as i32) < area.max_x
                                    && (py as i32) >= area.min_y
                                    && (py as i32) < area.max_y;
                                if !in_area {
                                    assert_eq!(
                                        &dst_buf[doff..doff + 4],
                                        &[0xA5; 4],
                                        "active fc clobbered outside area fmt={format} px={px} py={py}"
                                    );
                                    continue;
                                }
                                let got =
                                    u32::from_le_bytes(dst_buf[doff..doff + 4].try_into().unwrap());
                                let tx = (px >> 3) as u32;
                                let ty = (py >> 3) as u32;
                                let is_touched = touched_tiles.contains(&(tx, ty));
                                if !is_touched {
                                    let exp = if is_d32 || is_x8 || (do_d && do_s) {
                                        clear_word
                                    } else if do_d {
                                        (clear_word & 0x00FF_FFFF) | 0xA500_0000
                                    } else {
                                        (clear_word & 0xFF00_0000) | 0x00A5_A5A5
                                    };
                                    assert_eq!(
                                        got, exp,
                                        "active fc cleared tile fmt={format} dm={dm} sm={sm} do_d={do_d} do_s={do_s} px={px} py={py}"
                                    );
                                } else {
                                    let words: [u32; 4] = core::array::from_fn(|s| {
                                        let off = s * plane + py * stride + px * bpp;
                                        u32::from_le_bytes(
                                            src_buf[off..off + 4].try_into().unwrap(),
                                        )
                                    });
                                    if is_d32 {
                                        let ed = ref_d32_resolve(words.map(f32::from_bits), dm);
                                        let gf = f32::from_bits(got);
                                        assert!(gf == ed || (gf.is_nan() && ed.is_nan()));
                                    } else {
                                        let exp = ref_d24_resolve(
                                            words,
                                            dm,
                                            sm,
                                            do_d,
                                            do_s,
                                            is_x8,
                                            0xA5A5_A5A5,
                                        );
                                        assert_eq!(
                                            got, exp,
                                            "active fc touched tile fmt={format} dm={dm} sm={sm} do_d={do_d} do_s={do_s} px={px} py={py}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Active FastClearPlane armed for a DIFFERENT attachment must not leak into `src_att`.
        let mut other_src = vec![0u8; plane * 4];
        let other_att = ActiveAttachment {
            ptr: other_src.as_mut_ptr(),
            ..src_att
        };
        let other_fc = FastClearTable::new_boxed();
        unsafe {
            assert!(other_fc.try_arm_depth(&other_att, full_area, true, 0.25, has_stencil, 0xEE,));
        }
        let mut dst_buf = vec![0xA5u8; plane];
        let dst_att = ActiveAttachment {
            ptr: dst_buf.as_mut_ptr(),
            samples: 1,
            sample_stride: 0,
            ..src_att
        };
        unsafe {
            resolve_depth_stencil_attachment_msaa4(
                &src_att,
                &dst_att,
                full_area,
                sys::VK_RESOLVE_MODE_AVERAGE_BIT,
                if has_stencil {
                    sys::VK_RESOLVE_MODE_MAX_BIT
                } else {
                    sys::VK_RESOLVE_MODE_NONE
                },
                Some(&other_fc.depth),
            );
        }
        for py in 0..h {
            for px in 0..w {
                let words: [u32; 4] = core::array::from_fn(|s| {
                    let off = s * plane + py * stride + px * bpp;
                    u32::from_le_bytes(src_buf[off..off + 4].try_into().unwrap())
                });
                let doff = py * stride + px * bpp;
                let got = u32::from_le_bytes(dst_buf[doff..doff + 4].try_into().unwrap());
                if is_d32 {
                    let ed = ref_d32_resolve(
                        words.map(f32::from_bits),
                        sys::VK_RESOLVE_MODE_AVERAGE_BIT,
                    );
                    let gf = f32::from_bits(got);
                    assert!(gf == ed || (gf.is_nan() && ed.is_nan()));
                } else {
                    let exp = ref_d24_resolve(
                        words,
                        sys::VK_RESOLVE_MODE_AVERAGE_BIT,
                        sys::VK_RESOLVE_MODE_MAX_BIT,
                        true,
                        has_stencil,
                        is_x8,
                        0xA5A5_A5A5,
                    );
                    assert_eq!(
                        got, exp,
                        "mismatched active fc fmt={format} px={px} py={py}"
                    );
                }
            }
        }
    }
}

#[test]
fn msaa_ds_resolve_fast_path_guard_validates_format_and_bpp() {
    let base_src = ActiveAttachment {
        width: 16,
        height: 16,
        row_stride: 64,
        bpp: 4,
        format: sys::VK_FORMAT_D24_UNORM_S8_UINT,
        samples: 4,
        sample_stride: 1024,
        ..ActiveAttachment::default()
    };
    let base_dst = ActiveAttachment {
        samples: 1,
        sample_stride: 0,
        ..base_src
    };
    for format in [
        sys::VK_FORMAT_D32_SFLOAT,
        sys::VK_FORMAT_D24_UNORM_S8_UINT,
        sys::VK_FORMAT_X8_D24_UNORM_PACK32,
    ] {
        let src = ActiveAttachment { format, ..base_src };
        let dst = ActiveAttachment { format, ..base_dst };
        assert!(ds_resolve_uses_simd_fast_path(
            &src,
            &dst,
            sys::VK_RESOLVE_MODE_AVERAGE_BIT,
            sys::VK_RESOLVE_MODE_NONE,
        ));
        // Non-4 bpp must be rejected even if src.bpp == dst.bpp.
        let bad_bpp_src = ActiveAttachment { bpp: 8, ..src };
        let bad_bpp_dst = ActiveAttachment { bpp: 8, ..dst };
        assert!(!ds_resolve_uses_simd_fast_path(
            &bad_bpp_src,
            &bad_bpp_dst,
            sys::VK_RESOLVE_MODE_AVERAGE_BIT,
            sys::VK_RESOLVE_MODE_NONE,
        ));
        assert!(!ds_resolve_uses_simd_fast_path(
            &src,
            &bad_bpp_dst,
            sys::VK_RESOLVE_MODE_AVERAGE_BIT,
            sys::VK_RESOLVE_MODE_NONE,
        ));
    }
    // Unsupported formats (e.g. D32S8) must fall back to scalar.
    let d32s8_src = ActiveAttachment {
        format: sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
        bpp: 8,
        ..base_src
    };
    let d32s8_dst = ActiveAttachment {
        format: sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
        bpp: 8,
        ..base_dst
    };
    assert!(!ds_resolve_uses_simd_fast_path(
        &d32s8_src,
        &d32s8_dst,
        sys::VK_RESOLVE_MODE_AVERAGE_BIT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
    ));
}

/// Manual bench: `cargo test --release -p vrooom-rop msaa_ds_resolve_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn msaa_ds_resolve_bench() {
    use std::hint::black_box;
    use std::time::Instant;
    let (w, h) = (1920usize, 1080usize);
    for format in [sys::VK_FORMAT_D24_UNORM_S8_UINT, sys::VK_FORMAT_D32_SFLOAT] {
        let bpp = if format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT {
            8
        } else {
            4
        };
        let stride = w * bpp;
        let plane = stride * h;
        let mut src_buf = vec![0u8; plane * 4];
        let mut state = 0x9E37_79B9u32;
        for chunk in src_buf.as_chunks_mut::<4>().0 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let word = if format == sys::VK_FORMAT_D32_SFLOAT {
                ((state >> 8) as f32 / 16_777_216.0).to_bits()
            } else {
                state
            };
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        let mut dst_buf = vec![0u8; plane];
        let src_att = ActiveAttachment {
            ptr: src_buf.as_mut_ptr(),
            width: w as u32,
            height: h as u32,
            row_stride: stride as u32,
            bpp: bpp as u32,
            format,
            samples: 4,
            sample_stride: plane as u64,
            ..ActiveAttachment::default()
        };
        let dst_att = ActiveAttachment {
            ptr: dst_buf.as_mut_ptr(),
            samples: 1,
            sample_stride: 0,
            ..src_att
        };
        let area = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: w as i32,
            max_y: h as i32,
        };
        let mut best = [f64::MAX; 2];
        for _ in 0..5 {
            let t = Instant::now();
            for py in 0..h as u32 {
                for px in 0..w as u32 {
                    let (d0, s0) = unsafe { read_depth_stencil_sample(&src_att, px, py, 0) };
                    let (mut sum, mut mn, mut mx) = (d0, s0, s0);
                    for s in 1..4 {
                        let (ds, ss) = unsafe { read_depth_stencil_sample(&src_att, px, py, s) };
                        sum += ds;
                        mn = mn.min(ss);
                        mx = mx.max(ss);
                    }
                    let _ = mn;
                    unsafe {
                        write_depth_stencil_sample(&dst_att, px, py, 0, true, sum * 0.25, true, mx)
                    };
                }
            }
            black_box(&dst_buf);
            best[0] = best[0].min(t.elapsed().as_nanos() as f64 / (w * h) as f64);
            let t = Instant::now();
            unsafe {
                resolve_depth_stencil_attachment_msaa4(
                    &src_att,
                    &dst_att,
                    area,
                    sys::VK_RESOLVE_MODE_AVERAGE_BIT,
                    sys::VK_RESOLVE_MODE_MAX_BIT,
                    None,
                )
            };
            black_box(&dst_buf);
            best[1] = best[1].min(t.elapsed().as_nanos() as f64 / (w * h) as f64);
        }
        println!(
            "msaa ds resolve fmt={format} 1920x1080 avg+stencil-max: scalar {:.3} ns/px, fast {:.3} ns/px ({:.2}x)",
            best[0],
            best[1],
            best[0] / best[1]
        );
    }
}

#[test]
fn ds_wave_stencil_fallback_nan_updates_hiz() {
    // Regression test: linear `ds_wave_stencil_impl` must mark NaN depth writes in
    // `DepthTileSummary` via `accum_z_bounds` (`z_min = 0.0, z_max = 1.0`, or conservative bounds)
    // so Hi-Z never keeps stale finite bounds after a NaN depth write.
    let mut ds_buf = vec![0u8; 8 * 8 * 8]; // D32_SFLOAT_S8_UINT (8 bpp)
    let att = ActiveAttachment {
        ptr: ds_buf.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: 64,
        bpp: 8,
        format: sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
        samples: 1,
        ..ActiveAttachment::default()
    };
    let mut z_vals = [0.5f32; 64];
    z_vals[0] = f32::NAN;
    let st_always = StencilFaceState {
        fail_op: sys::VK_STENCIL_OP_KEEP,
        pass_op: sys::VK_STENCIL_OP_KEEP,
        depth_fail_op: sys::VK_STENCIL_OP_KEEP,
        compare_op: sys::VK_COMPARE_OP_ALWAYS,
        compare_mask: 0xFF,
        write_mask: 0xFF,
        reference: 0,
    };
    let f = resolve_ds_wave_fn(
        sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
        true,
        true,
        sys::VK_COMPARE_OP_ALWAYS,
        true,
    )
    .expect("stencil DS fn");
    let summary = unsafe {
        f(
            &att,
            0,
            0,
            0,
            1,
            &z_vals,
            None,
            false,
            false,
            true,
            true,
            sys::VK_COMPARE_OP_ALWAYS,
            &st_always,
        )
    };
    assert_eq!(summary.surviving_mask, 1);
    assert!(summary.wrote_any_depth);
    assert!(
        summary.written_z_min.is_nan()
            || summary.written_z_max.is_nan()
            || (summary.written_z_min <= 0.0 && summary.written_z_max >= 1.0),
        "NaN depth write under stencil fallback must poison written_z_min/max, got [{}, {}]",
        summary.written_z_min,
        summary.written_z_max
    );
}

#[test]
fn d24_msaa4_average_round_ties_even_and_d32f_snan_tail() {
    // 1. D24_UNORM_S8_UINT MSAA4 AVERAGE must use round-ties-even identically across SIMD & scalar:
    //    pixel 0: sum = 1 + 2 + 3 + 4 = 10 -> 10/4 = 2.5 -> ties-to-even = 2
    //    pixel 1: sum = 1 + 2 + 3 + 8 = 14 -> 14/4 = 3.5 -> ties-to-even = 4
    let w = 19u32; // wide enough to exercise both SIMD body and scalar tail
    let h = 1u32;
    let plane = (w * h * 4) as usize;
    let mut src_buf = vec![0u8; plane * 4];
    let mut dst_buf = vec![0u8; plane];
    let samples_p0 = [1u32, 2, 3, 4];
    let samples_p1 = [1u32, 2, 3, 8];
    for s in 0..4usize {
        for px in 0..w as usize {
            let v = if px % 2 == 0 {
                samples_p0[s]
            } else {
                samples_p1[s]
            };
            let word = (v & 0x00FF_FFFF) | ((s as u32) << 24);
            let off = s * plane + px * 4;
            src_buf[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    let src_att = ActiveAttachment {
        ptr: src_buf.as_mut_ptr(),
        width: w,
        height: h,
        row_stride: w * 4,
        bpp: 4,
        format: sys::VK_FORMAT_D24_UNORM_S8_UINT,
        samples: 4,
        sample_stride: plane as u64,
        ..ActiveAttachment::default()
    };
    let dst_att = ActiveAttachment {
        ptr: dst_buf.as_mut_ptr(),
        samples: 1,
        sample_stride: 0,
        ..src_att
    };
    let area = PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: w as i32,
        max_y: 1,
    };
    unsafe {
        resolve_depth_stencil_attachment_msaa4(
            &src_att,
            &dst_att,
            area,
            sys::VK_RESOLVE_MODE_AVERAGE_BIT,
            sys::VK_RESOLVE_MODE_MAX_BIT,
            None,
        );
    }
    for px in 0..w as usize {
        let word = u32::from_le_bytes(dst_buf[px * 4..px * 4 + 4].try_into().unwrap());
        let expected = if px % 2 == 0 { 2 } else { 4 };
        assert_eq!(
            word & 0x00FF_FFFF,
            expected,
            "D24 tie rounding mismatch at px={px}"
        );
        assert_eq!(word >> 24, 3, "stencil MAX mismatch at px={px}");
    }

    // 2. D32_SFLOAT MSAA4 scalar tail MIN/MAX must quiet signaling NaNs (bit 22 set).
    let snan = f32::from_bits(0x7F80_0001);
    let mut fsrc = vec![0u8; 4 * 4 * 3]; // width=3 -> guaranteed scalar tail
    let mut fdst = vec![0u8; 4 * 3];
    for s in 0..4usize {
        for px in 0..3usize {
            let v = if px == 0 || s == 0 { snan } else { 0.25 };
            let off = s * 12 + px * 4;
            fsrc[off..off + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    let fsrc_att = ActiveAttachment {
        ptr: fsrc.as_mut_ptr(),
        width: 3,
        height: 1,
        row_stride: 12,
        bpp: 4,
        format: sys::VK_FORMAT_D32_SFLOAT,
        samples: 4,
        sample_stride: 12,
        ..ActiveAttachment::default()
    };
    let fdst_att = ActiveAttachment {
        ptr: fdst.as_mut_ptr(),
        samples: 1,
        sample_stride: 0,
        ..fsrc_att
    };
    let area3 = PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: 3,
        max_y: 1,
    };
    unsafe {
        resolve_depth_stencil_attachment_msaa4(
            &fsrc_att,
            &fdst_att,
            area3,
            sys::VK_RESOLVE_MODE_MIN_BIT,
            sys::VK_RESOLVE_MODE_NONE,
            None,
        );
    }
    let out0 = u32::from_le_bytes(fdst[0..4].try_into().unwrap());
    assert!(f32::from_bits(out0).is_nan());
    assert_ne!(
        out0 & 0x0040_0000,
        0,
        "all-sNaN D32F MIN must output quiet NaN, got {out0:#x}"
    );
    let out1 = f32::from_bits(u32::from_le_bytes(fdst[4..8].try_into().unwrap()));
    assert_eq!(
        out1, 0.25,
        "mixed sNaN + finite D32F MIN must select finite 0.25"
    );
}
