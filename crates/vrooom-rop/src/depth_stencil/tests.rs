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
                2 => if (i & 1) == 0 { 0x5 } else { 0xF },
                3 => 0xF,
                _ => if (i % 3) == 0 { 0xF } else { 0xA },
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
        assert_eq!(s_cached.surviving_mask, s_ref.surviving_mask, "step {step} mask");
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
                            let next = mask_stencil_write(dst, apply_stencil_op(op, dst, r_u8), wm_u8);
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
                        assert_eq!(sum.surviving_mask, exp_surv, "S8 surv mismatch cmp={cmp_op} f={fail_op} p={pass_op}");
                        assert_eq!(dirty, exp_dirty, "S8 dirty mismatch cmp={cmp_op} f={fail_op} p={pass_op}");
                        assert_eq!(s8_tile, ref_s, "S8 bytes mismatch cmp={cmp_op} f={fail_op} p={pass_op}");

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
                    assert_eq!(sum.surviving_mask, exp_surv, "D32F surv cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}");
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
            6 => d24_to_f32(k24), // exact tie for D24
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
                        let sq = if src_z[i].is_nan() { 0 } else { quantize_d16(src_z[i]) };
                        let pass = if cmp == sys::VK_COMPARE_OP_NEVER {
                            false
                        } else if early_z || cmp == sys::VK_COMPARE_OP_ALWAYS {
                            true
                        } else {
                            depth_compare(cmp, (sq as f32) * D16_INV, (init_d16[i] as f32) * D16_INV)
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
                    assert_eq!(sum.surviving_mask, exp_surv, "D16 surv cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}");
                    assert_eq!(dirty, exp_cnt > 0);
                    assert_eq!(sum.written_depth_count, exp_cnt);
                    assert_eq!(tile, exp_tile, "D16 tile cmp={cmp} wd={write_depth} ez={early_z} m={live_mask:#x}");
                    if exp_cnt > 0 {
                        assert_eq!(sum.written_z_min, (exp_min as f32) * D16_INV);
                        assert_eq!(sum.written_z_max, (exp_max as f32) * D16_INV);
                    }
                }
            }
        }
    }

    // 2. D24_UNORM_S8_UINT & X8_D24_UNORM_PACK32 ds_wave_tile_32 (stencil byte preserved!)
    for fmt in [sys::VK_FORMAT_D24_UNORM_S8_UINT, sys::VK_FORMAT_X8_D24_UNORM_PACK32] {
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
                        assert_eq!(sum.surviving_mask, exp_surv, "D24 surv fmt={fmt} cmp={cmp} wd={write_depth} ez={early_z}");
                        assert_eq!(dirty, exp_cnt > 0);
                        assert_eq!(sum.written_depth_count, exp_cnt);
                        assert_eq!(tile.0, exp_tile, "D24 tile fmt={fmt} cmp={cmp} wd={write_depth} ez={early_z}");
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
                let z = tri.eval_depth_at(px as f32 + 0.5, py as f32 + 0.5).clamp(0.0, 1.0);
                let q16 = (z * D16_MAX).round_ties_even() as u16;
                if depth_compare(cmp, (q16 as f32) * D16_INV, (init_d16[lane] as f32) * D16_INV) {
                    exp_d16 |= 1u64 << lane;
                }
                let q24 = quantize_d24(z);
                if depth_compare(cmp, d24_to_f32(q24), d24_to_f32(init_d24s8[lane])) {
                    exp_d24 |= 1u64 << lane;
                }
            }
            assert_eq!(got_d16, exp_d16, "early_z D16 cmp={cmp} mask={live_mask:#x}");
            assert_eq!(got_d24, exp_d24, "early_z D24 cmp={cmp} mask={live_mask:#x}");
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
            let mut tile = TileU32([if fmt == sys::VK_FORMAT_D32_SFLOAT {
                1.0f32.to_bits()
            } else {
                0x00FF_FFFF
            }; 64]);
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
                pass1.surviving_mask, u64::MAX,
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
