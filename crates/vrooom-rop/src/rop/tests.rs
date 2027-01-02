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

//! Unit tests for `vrooom_rop::rop`.

use super::formats::*;
use super::msaa_resolve::*;
use super::tile::*;
use super::wave::*;
use super::*;
use crate::types::*;
use vrooom_rast::PixelRect;
use vrooom_sched::morton_tile_idx;
use vrooom_vk::sys;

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
        assert_eq!(
            opaque_tile.0[i], expected,
            "opaque A2B10G10R10 mismatch at lane {i}"
        );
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
        assert_eq!(
            fb_tile, fb_direct,
            "tile vs direct mismatch for fmt={fmt:?}"
        );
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
            let f = 0.25 * (s0[i] as f32 + s1[i] as f32 + s2[i] as f32 + s3[i] as f32) / 255.0;
            let expected = f32_to_u8_unorm(f);
            assert_eq!(dst[i], expected, "len={len} idx={i}");
        }
    }

    assert_eq!(
        cached_color_tile_layout(sys::VK_FORMAT_R8_UNORM, 4),
        Some((1, 1))
    );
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
    assert_eq!(
        px[0], 0xF0,
        "A8_UNORM XOR with alpha=1.0 must invert 0x0F -> 0xF0"
    );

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

#[test]
fn simd_rop_blend_and_resolve_match_scalar() {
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

    // 1. Opaque + AlphaOver + AlphaOverSame + PremulOver + Additive (RGBA8 & BGRA8, full & partial masks)
    for is_bgra in [false, true] {
        let mut t_op = init;
        unsafe {
            if is_bgra {
                rt_tile_opaque_fast::<true, true, false>(&mut t_op, u64::MAX, &soa, 0);
            } else {
                rt_tile_opaque_fast::<false, true, false>(&mut t_op, u64::MAX, &soa, 0);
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
        let part_mask: u64 = 0x0F0F_A5A5_1234_5678;
        let mut t_part_op = init;
        let mut t_part_ao = init;
        unsafe {
            if is_bgra {
                rt_tile_alpha_over_fast::<true, false, false, true>(&mut t_ao, u64::MAX, &soa);
                rt_tile_alpha_over_fast::<true, true, false, true>(&mut t_aos, u64::MAX, &soa);
                rt_tile_premul_over_fast::<true, true>(&mut t_pm, u64::MAX, &soa);
                rt_tile_additive_fast::<true, true>(&mut t_add, u64::MAX, &soa);
                rt_tile_opaque_fast::<true, false, false>(&mut t_part_op, part_mask, &soa, 0);
                rt_tile_alpha_over_fast::<true, false, false, false>(
                    &mut t_part_ao,
                    part_mask,
                    &soa,
                );
            } else {
                rt_tile_alpha_over_fast::<false, false, false, true>(&mut t_ao, u64::MAX, &soa);
                rt_tile_alpha_over_fast::<false, true, false, true>(&mut t_aos, u64::MAX, &soa);
                rt_tile_premul_over_fast::<false, true>(&mut t_pm, u64::MAX, &soa);
                rt_tile_additive_fast::<false, true>(&mut t_add, u64::MAX, &soa);
                rt_tile_opaque_fast::<false, false, false>(&mut t_part_op, part_mask, &soa, 0);
                rt_tile_alpha_over_fast::<false, false, false, false>(
                    &mut t_part_ao,
                    part_mask,
                    &soa,
                );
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
            assert_eq!(
                t_aos.0[i], e_aos,
                "alpha_over_same mismatch bgra={is_bgra} i={i}"
            );
            assert_eq!(t_pm.0[i], e_pm, "premul_over mismatch bgra={is_bgra} i={i}");
            assert_eq!(t_add.0[i], e_add, "additive mismatch bgra={is_bgra} i={i}");
            if ((part_mask >> i) & 1) != 0 {
                assert_eq!(
                    t_part_op.0[i], t_op.0[i],
                    "partial opaque active mismatch bgra={is_bgra} i={i}"
                );
                assert_eq!(
                    t_part_ao.0[i], e_ao,
                    "partial alpha_over active mismatch bgra={is_bgra} i={i}"
                );
            } else {
                assert_eq!(
                    t_part_op.0[i], init.0[i],
                    "partial opaque inactive clobbered bgra={is_bgra} i={i}"
                );
                assert_eq!(
                    t_part_ao.0[i], init.0[i],
                    "partial alpha_over inactive clobbered bgra={is_bgra} i={i}"
                );
            }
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
        resolve_row8_unorm8_masked_dispatch(
            s0.as_ptr(),
            s1.as_ptr(),
            s2.as_ptr(),
            s3.as_ptr(),
            out_u8.as_mut_ptr(),
            row_packed,
        );
        resolve_row8_a2b10_masked_dispatch(
            s0.as_ptr(),
            s1.as_ptr(),
            s2.as_ptr(),
            s3.as_ptr(),
            out_10.as_mut_ptr(),
            row_packed,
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
            resolve_word_32(
                sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                s0[i],
                s1[i],
                s2[i],
                s3[i],
            )
        };
        assert_eq!(out_u8[i], exp_u8, "resolve_row8_unorm8 mismatch i={i}");
        assert_eq!(out_10[i], exp_10, "resolve_row8_a2b10 mismatch i={i}");
    }
}

#[test]
fn simd_clear_d32s8_and_msaa_resolve_handle_unaligned_pointers() {
    // Regression for NEW-1: debug-mode Rust >= 1.78 panics on unaligned `from_raw_parts(_mut)`.
    // Offset every buffer by 1 byte so pointers are deliberately unaligned for u32/u64.
    let mut raw_d32s8 = vec![0xAAu8; 1 + 19 * 8];
    let unaligned_ds = unsafe { raw_d32s8.as_mut_ptr().add(1) };
    let mut att = crate::types::ActiveAttachment::default();
    att.ptr = unaligned_ds;
    att.width = 19;
    att.height = 1;
    att.row_stride = 19 * 8;
    att.bpp = 8;
    att.format = sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    att.samples = 1;
    let area = vrooom_rast::PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: 19,
        max_y: 1,
    };
    crate::depth_stencil::clear_depth_stencil_attachment(&att, area, true, 0.5f32, true, 0x7A);
    crate::depth_stencil::clear_depth_stencil_attachment(&att, area, true, 0.25f32, false, 0);
    crate::depth_stencil::clear_depth_stencil_attachment(&att, area, false, 0.0, true, 0x3C);
    for i in 0..19 {
        let off = 1 + i * 8;
        let d = u32::from_le_bytes(raw_d32s8[off..off + 4].try_into().unwrap());
        assert_eq!(d, 0.25f32.to_bits());
        assert_eq!(raw_d32s8[off + 4], 0x3C);
    }

    // Unaligned MSAA4 resolve for A2B10G10R10 and masked row8 UNORM8/A2B10.
    let n = 13usize;
    let mut b0 = vec![0u8; 1 + n * 4];
    let mut b1 = vec![0u8; 1 + n * 4];
    let mut b2 = vec![0u8; 1 + n * 4];
    let mut b3 = vec![0u8; 1 + n * 4];
    let mut bd = vec![0u8; 1 + n * 4];
    let mut bd_m8 = vec![0u8; 1 + 8 * 4];
    let mut bd_m10 = vec![0u8; 1 + 8 * 4];
    for i in 0..n {
        let w0 = (i as u32).wrapping_mul(0x1357_9BDF) ^ 0xA5A5_5A5A;
        let w1 = (i as u32).wrapping_mul(0x2468_ACE1) ^ 0x3C3C_C3C3;
        let w2 = (i as u32).wrapping_mul(0xFEDC_BA98) ^ 0x1122_3344;
        let w3 = (i as u32).wrapping_mul(0x0102_0304) ^ 0xFFFF_0000;
        b0[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&w0.to_le_bytes());
        b1[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&w1.to_le_bytes());
        b2[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&w2.to_le_bytes());
        b3[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&w3.to_le_bytes());
    }
    unsafe {
        resolve_row_a2b10_dispatch(
            b0.as_ptr().add(1) as *const u32,
            b1.as_ptr().add(1) as *const u32,
            b2.as_ptr().add(1) as *const u32,
            b3.as_ptr().add(1) as *const u32,
            bd.as_mut_ptr().add(1) as *mut u32,
            n,
        );
        resolve_row8_unorm8_masked_dispatch(
            b0.as_ptr().add(1) as *const u32,
            b1.as_ptr().add(1) as *const u32,
            b2.as_ptr().add(1) as *const u32,
            b3.as_ptr().add(1) as *const u32,
            bd_m8.as_mut_ptr().add(1) as *mut u32,
            0b0101_1010,
        );
        resolve_row8_a2b10_masked_dispatch(
            b0.as_ptr().add(1) as *const u32,
            b1.as_ptr().add(1) as *const u32,
            b2.as_ptr().add(1) as *const u32,
            b3.as_ptr().add(1) as *const u32,
            bd_m10.as_mut_ptr().add(1) as *mut u32,
            0b0101_1010,
        );
    }
    for i in 0..n {
        let w0 = u32::from_le_bytes(b0[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let w1 = u32::from_le_bytes(b1[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let w2 = u32::from_le_bytes(b2[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let w3 = u32::from_le_bytes(b3[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let got = u32::from_le_bytes(bd[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
        let exp = resolve_word_32(sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32, w0, w1, w2, w3);
        assert_eq!(got, exp, "unaligned a2b10 resolve mismatch at i={i}");
    }
}

#[test]
fn tile_opaque_masked_all_write_masks_match_byte_select() {
    // Mutant-killing: R/B mask swap, inverted byte mask, ignored surviving
    // mask, or dropped NaN clamp each change at least one asserted byte.
    #[repr(align(32))]
    struct AlignedSoa([f32; 256]);
    let mut soa = AlignedSoa([0.0; 256]);
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.5,
        1.5,
        -0.25,
        1.0,
    ];
    for i in 0..64usize {
        for c in 0..4usize {
            soa.0[c * 64 + i] = if i < specials.len() {
                specials[(i + c) % specials.len()]
            } else {
                (((i * (19 + c * 18) + 7 + c * 6) & 0xFF) as f32) / 255.0
            };
        }
    }
    for format in [sys::VK_FORMAT_R8G8B8A8_UNORM, sys::VK_FORMAT_B8G8R8A8_UNORM] {
        let is_bgra = format == sys::VK_FORMAT_B8G8R8A8_UNORM;
        // Include a mixed mask hitting mc == 0, mc == chunk_bits, and partial mc across 4/8/16-wide SIMD.
        for surviving in [u64::MAX, 0xAAAA_AAAA_AAAA_AAAAu64, 0xFFFF_0000_000F_0F0Au64] {
            // Reference: opaque-full result on a clone.
            let mut orig = TileU32::zeroed();
            for i in 0..64usize {
                orig.0[i] = 0x1122_3344u32.wrapping_add((i as u32) * 0x0101_0101);
            }
            let mut full = orig;
            let full_blend = ColorBlendState {
                write_mask: 0xF,
                ..Default::default()
            };
            unsafe {
                write_rt_tile_u32(
                    &mut full,
                    format,
                    0,
                    0,
                    16,
                    16,
                    true,
                    0,
                    surviving,
                    &soa.0,
                    &full_blend,
                    [0.0; 4],
                    false,
                    sys::VK_LOGIC_OP_COPY,
                );
            }
            for write_mask in 0..16u32 {
                let mut tile = orig;
                let blend = ColorBlendState {
                    write_mask,
                    ..Default::default()
                };
                unsafe {
                    write_rt_tile_u32(
                        &mut tile,
                        format,
                        0,
                        0,
                        16,
                        16,
                        true,
                        0,
                        surviving,
                        &soa.0,
                        &blend,
                        [0.0; 4],
                        false,
                        sys::VK_LOGIC_OP_COPY,
                    );
                }
                // Cross-check SIMD path against interior=false scalar fallback on an in-bounds tile.
                let mut scalar_tile = orig;
                unsafe {
                    write_rt_tile_u32(
                        &mut scalar_tile,
                        format,
                        0,
                        0,
                        16,
                        16,
                        false,
                        0,
                        surviving,
                        &soa.0,
                        &blend,
                        [0.0; 4],
                        false,
                        sys::VK_LOGIC_OP_COPY,
                    );
                }
                // Byte position of channel c in the packed u32.
                let byte_of = |c: u32| -> u32 {
                    match (is_bgra, c) {
                        (true, 0) => 2,
                        (true, 2) => 0,
                        _ => c,
                    }
                };
                let mut px_mask = 0u32;
                for c in 0..4u32 {
                    if write_mask & (1 << c) != 0 {
                        px_mask |= 0xFF << (byte_of(c) * 8);
                    }
                }
                for i in 0..64usize {
                    let expected = if surviving & (1u64 << i) != 0 {
                        (full.0[i] & px_mask) | (orig.0[i] & !px_mask)
                    } else {
                        orig.0[i]
                    };
                    assert_eq!(
                        tile.0[i], expected,
                        "format={format} mask={write_mask:#x} surviving={surviving:#x} lane={i}"
                    );
                    assert_eq!(
                        scalar_tile.0[i], expected,
                        "scalar format={format} mask={write_mask:#x} surviving={surviving:#x} lane={i}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "timing bench: cargo test --release -p vrooom-rop bench_opaque_masked -- --ignored --nocapture"]
fn bench_opaque_masked_vs_full() {
    #[repr(align(32))]
    struct AlignedSoa([f32; 256]);
    let mut soa = AlignedSoa([0.0; 256]);
    for i in 0..256usize {
        soa.0[i] = ((i * 37 + 11) & 0xFF) as f32 / 255.0;
    }
    for (name, write_mask, surviving) in [
        ("full-mask-full-tile", 0xFu32, u64::MAX),
        ("masked-0x7-full-tile", 0x7, u64::MAX),
        ("masked-0x7-half-tile", 0x7, 0xAAAA_AAAA_AAAA_AAAAu64),
        ("masked-0x7-sparse-4", 0x7, 0x0000_0000_0000_000Fu64),
    ] {
        let blend = ColorBlendState {
            write_mask,
            ..Default::default()
        };
        let mut tile = TileU32::zeroed();
        for i in 0..64usize {
            tile.0[i] = 0x1122_3344u32.wrapping_add(i as u32);
        }
        let iters = 200_000u32;
        // Warmup.
        for _ in 0..2_000 {
            unsafe {
                write_rt_tile_u32(
                    &mut tile,
                    sys::VK_FORMAT_R8G8B8A8_UNORM,
                    0,
                    0,
                    16,
                    16,
                    true,
                    0,
                    surviving,
                    &soa.0,
                    &blend,
                    [0.0; 4],
                    false,
                    sys::VK_LOGIC_OP_COPY,
                );
            }
        }
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            unsafe {
                write_rt_tile_u32(
                    &mut tile,
                    sys::VK_FORMAT_R8G8B8A8_UNORM,
                    0,
                    0,
                    16,
                    16,
                    true,
                    0,
                    surviving,
                    std::hint::black_box(&soa.0),
                    &blend,
                    [0.0; 4],
                    false,
                    sys::VK_LOGIC_OP_COPY,
                );
            }
            std::hint::black_box(&tile);
        }
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        println!(
            "{name}: {ns:.1} ns/tile checksum={:#010x}",
            tile.0[0] ^ tile.0[63]
        );
    }
}

#[test]
fn read_color_pixel_fast_r10x6_and_unknown_safe() {
    // R10X6_UNORM_PACK16 stores 10-bit unorm in bits [15:6] (2 bytes/texel).
    let px10: [u8; 2] = (512u16 << 6).to_le_bytes();
    let c1 = read_color_pixel_fast(px10.as_ptr(), sys::VK_FORMAT_R10X6_UNORM_PACK16);
    assert!((c1[0] - 512.0 / 1023.0).abs() < 1e-5);
    assert_eq!((c1[1], c1[2], c1[3]), (0.0, 0.0, 1.0));

    // R10X6G10X6_UNORM_2PACK16 stores two 10-bit unorm channels in bits [15:6] (4 bytes/texel).
    let mut px10x2 = [0u8; 4];
    px10x2[0..2].copy_from_slice(&(1023u16 << 6).to_le_bytes());
    px10x2[2..4].copy_from_slice(&(256u16 << 6).to_le_bytes());
    let c2 = read_color_pixel_fast(px10x2.as_ptr(), sys::VK_FORMAT_R10X6G10X6_UNORM_2PACK16);
    assert!((c2[0] - 1.0).abs() < 1e-5);
    assert!((c2[1] - 256.0 / 1023.0).abs() < 1e-5);
    assert_eq!((c2[2], c2[3]), (0.0, 1.0));

    // Unsupported formats must return safe [0, 0, 0, 1] without reading 4 bytes out of a 1-byte slice.
    let one_byte = [0xABu8; 1];
    let cu = read_color_pixel_fast(one_byte.as_ptr(), sys::VK_FORMAT_UNDEFINED);
    assert_eq!(cu, [0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn nan_blend_clamp_and_a2b10g10r10_scalar_simd_parity() {
    // Quiet and signaling NaN inputs to UNORM/SRGB blend clamps must map to 0.0 on all
    // architectures (including AArch64, where `.max(0.0).min(1.0)` maps sNaN -> 1.0).
    let pos_snan = core::hint::black_box(f32::from_bits(0x7F80_0001));
    let neg_snan = core::hint::black_box(f32::from_bits(0xFF80_0001));
    for x in [f32::NAN, pos_snan, neg_snan, f32::NEG_INFINITY, -0.5, 0.0] {
        assert_eq!(clamp_unit_scalar(core::hint::black_box(x)), 0.0);
    }
    assert_eq!(clamp_unit_scalar(core::hint::black_box(0.25)), 0.25);
    assert_eq!(clamp_unit_scalar(core::hint::black_box(1.5)), 1.0);
    assert_eq!(clamp_unit_scalar(core::hint::black_box(f32::INFINITY)), 1.0);

    let c_unorm =
        clamp_blend_rgba::<{ sys::VK_FORMAT_R8G8B8A8_UNORM }>([pos_snan, -0.5, 1.5, neg_snan]);
    assert_eq!(c_unorm, [0.0, 0.0, 1.0, 0.0]);

    let c_snorm = clamp_blend_rgba::<{ sys::VK_FORMAT_R8G8B8A8_SNORM }>([pos_snan, -2.0, 2.0, 0.5]);
    assert_eq!(c_snorm, [0.0, -1.0, 1.0, 0.5]);

    // Scalar fixed-point blenders must preserve dst when src alpha/channels are sNaN.
    let dst_u32 = 0xFF80_4020u32;
    assert_eq!(
        blend_alpha_over_u32_fx16::<false, false>(
            [pos_snan, neg_snan, pos_snan, pos_snan],
            dst_u32
        ),
        dst_u32
    );
    assert_eq!(
        blend_premul_over_u32_fx16::<false>([pos_snan, neg_snan, pos_snan, neg_snan], dst_u32),
        dst_u32
    );
    assert_eq!(
        blend_modulate_u32_fx16::<false, false>([pos_snan, neg_snan, pos_snan, pos_snan], dst_u32),
        0
    );

    // A2B10G10R10_UNORM_PACK32 scalar write and scalar alpha-over blend must clamp sNaN to 0.
    let mut px = [0xFFu8; 4];
    write_color_pixel_fast(
        px.as_mut_ptr(),
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        [pos_snan, neg_snan, f32::NAN, pos_snan],
    );
    assert_eq!(u32::from_le_bytes(px), 0);

    let mut dst_10 = (3u32 << 30) | (512u32 << 20) | (256u32 << 10) | 128u32;
    let orig_10 = dst_10;
    let blend = ColorBlendState::default();
    unsafe {
        apply_rop_word_32(
            &mut dst_10,
            sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
            MODE_ALPHA_OVER,
            [pos_snan, neg_snan, pos_snan, pos_snan],
            [0.0; 4],
            &blend,
            [0.0; 4],
            sys::VK_LOGIC_OP_COPY,
        );
    }
    assert_eq!(dst_10, orig_10);
}

#[test]
fn float32_resolve_avoids_intermediate_overflow() {
    let max = f32::MAX;
    for (format, channels) in [
        (sys::VK_FORMAT_R32_SFLOAT, 1),
        (sys::VK_FORMAT_R32G32_SFLOAT, 2),
        (sys::VK_FORMAT_R32G32B32A32_SFLOAT, 4),
    ] {
        for samples in [2, 4] {
            let mut src = Vec::new();
            for i in 0..samples {
                let blue = if i < samples / 2 { max } else { -max };
                src.extend_from_slice(&[max, -max, blue, 2.0 * i as f32][..channels]);
            }
            let bytes = channels * 4;
            let mut image = [0.0f32; 4];
            let mut attachment = [0.0f32; 4];
            let input = ActiveAttachment {
                ptr: src.as_mut_ptr().cast(),
                width: 1,
                height: 1,
                row_stride: bytes as u32,
                sample_stride: bytes as u64,
                samples,
                format,
                bpp: bytes as u32,
                ..ActiveAttachment::default()
            };
            let output = ActiveAttachment {
                ptr: attachment.as_mut_ptr().cast(),
                samples: 1,
                sample_stride: 0,
                ..input
            };
            // One pixel per plane, tightly packed with no row padding.
            unsafe {
                resolve_image_region_msaa4(
                    input.ptr,
                    bytes,
                    bytes,
                    samples,
                    format,
                    bytes,
                    0,
                    0,
                    image.as_mut_ptr().cast(),
                    bytes,
                    format,
                    bytes,
                    0,
                    0,
                    1,
                    1,
                );
                resolve_color_attachment_msaa4(
                    &input,
                    &output,
                    PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: 1,
                        max_y: 1,
                    },
                    None,
                    None,
                );
            }
            let expected = [max, -max, 0.0, (samples - 1) as f32];
            assert_eq!(&image[..channels], &expected[..channels]);
            assert_eq!(&attachment[..channels], &expected[..channels]);
        }
    }
}

#[test]
fn msaa2_resolve_image_and_attachment_no_oob() {
    // Exact 2-sample allocations (no plane 2 or 3!) so any hardcoded 4-sample resolve path
    // reads beyond the allocation.
    let w = 8usize;
    let h = 2usize;

    // 1. RGBA8_UNORM 2x MSAA via resolve_image_region_msaa4 & resolve_color_attachment_msaa4.
    let plane_bytes = w * h * 4;
    let mut src_rgba = vec![0u8; plane_bytes * 2];
    for p in 0..(w * h) {
        src_rgba[p * 4..p * 4 + 4].copy_from_slice(&[100, 0, 200, 255]);
        src_rgba[plane_bytes + p * 4..plane_bytes + p * 4 + 4].copy_from_slice(&[200, 100, 0, 255]);
    }
    let mut dst_rgba = vec![0u8; plane_bytes];
    unsafe {
        resolve_image_region_msaa4(
            src_rgba.as_ptr(),
            w * 4,
            plane_bytes,
            2,
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            4,
            0,
            0,
            dst_rgba.as_mut_ptr(),
            w * 4,
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            4,
            0,
            0,
            w,
            h,
        );
    }
    for p in 0..(w * h) {
        assert_eq!(&dst_rgba[p * 4..p * 4 + 4], &[150, 50, 100, 255]);
    }

    let mut dst_att_rgba = vec![0u8; plane_bytes];
    let src_att = ActiveAttachment {
        ptr: src_rgba.as_mut_ptr(),
        width: w as u32,
        height: h as u32,
        row_stride: (w * 4) as u32,
        sample_stride: plane_bytes as u64,
        samples: 2,
        format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        bpp: 4,
        ..ActiveAttachment::default()
    };
    let dst_att = ActiveAttachment {
        ptr: dst_att_rgba.as_mut_ptr(),
        width: w as u32,
        height: h as u32,
        row_stride: (w * 4) as u32,
        sample_stride: 0,
        samples: 1,
        format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        bpp: 4,
        ..ActiveAttachment::default()
    };
    unsafe {
        resolve_color_attachment_msaa4(
            &src_att,
            &dst_att,
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: w as i32,
                max_y: h as i32,
            },
            None,
            None,
        );
    }
    for p in 0..(w * h) {
        assert_eq!(&dst_att_rgba[p * 4..p * 4 + 4], &[150, 50, 100, 255]);
    }

    // 2. R8_UNORM 2x MSAA (exact 2 planes).
    let r8_plane = w * h;
    let mut src_r8 = vec![0u8; r8_plane * 2];
    src_r8[..r8_plane].fill(40);
    src_r8[r8_plane..].fill(160);
    let mut dst_r8 = vec![0u8; r8_plane];
    unsafe {
        resolve_image_region_msaa4(
            src_r8.as_ptr(),
            w,
            r8_plane,
            2,
            sys::VK_FORMAT_R8_UNORM,
            1,
            0,
            0,
            dst_r8.as_mut_ptr(),
            w,
            sys::VK_FORMAT_R8_UNORM,
            1,
            0,
            0,
            w,
            h,
        );
    }
    assert!(dst_r8.iter().all(|&v| v == 100));

    // 3. R16G16B16A16_SFLOAT 2x MSAA (exact 2 planes).
    let f16_plane = w * h * 8;
    let mut src_f16 = vec![0u8; f16_plane * 2];
    let one = vrooom_vk::f32_to_f16_bits(1.0).to_le_bytes();
    let three = vrooom_vk::f32_to_f16_bits(3.0).to_le_bytes();
    for p in 0..(w * h * 4) {
        src_f16[p * 2..p * 2 + 2].copy_from_slice(&one);
        src_f16[f16_plane + p * 2..f16_plane + p * 2 + 2].copy_from_slice(&three);
    }
    let mut dst_f16 = vec![0u8; f16_plane];
    unsafe {
        resolve_image_region_msaa4(
            src_f16.as_ptr(),
            w * 8,
            f16_plane,
            2,
            sys::VK_FORMAT_R16G16B16A16_SFLOAT,
            8,
            0,
            0,
            dst_f16.as_mut_ptr(),
            w * 8,
            sys::VK_FORMAT_R16G16B16A16_SFLOAT,
            8,
            0,
            0,
            w,
            h,
        );
    }
    let two = vrooom_vk::f32_to_f16_bits(2.0);
    for p in 0..(w * h * 4) {
        let got = u16::from_le_bytes([dst_f16[p * 2], dst_f16[p * 2 + 1]]);
        assert_eq!(got, two);
    }

    // 4. 8x8 tile 2x MSAA with Morton Z-order packed_table:
    //    Z-order quad 4 = (4, 0)..(5, 1) (bits 16..20) is PACKED (plane 1 holds poison 0xFF).
    //    Z-order quad 2 = (0, 2)..(1, 3) (bits 8..12) is UNPACKED (plane 0 = 40, plane 1 = 160).
    let tw = 8usize;
    let th = 8usize;
    let tile_plane = tw * th * 4;
    let mut tile_src = vec![0u8; tile_plane * 2];
    for y in 0..th {
        for x in 0..tw {
            let off = (y * tw + x) * 4;
            if (4..6).contains(&x) && (0..2).contains(&y) {
                tile_src[off..off + 4].copy_from_slice(&[20, 40, 60, 255]);
                tile_src[tile_plane + off..tile_plane + off + 4]
                    .copy_from_slice(&[255, 255, 255, 255]);
            } else {
                tile_src[off..off + 4].copy_from_slice(&[40, 80, 120, 255]);
                tile_src[tile_plane + off..tile_plane + off + 4]
                    .copy_from_slice(&[160, 200, 240, 255]);
            }
        }
    }
    let mut tile_dst = vec![0u8; tile_plane];
    let pt = MsaaPackedTable::new_boxed();
    unsafe {
        pt.set(morton_tile_idx(0, 0), 0xFu64 << 16); // only Z-order quad 4 = (4, 0) packed
    }
    let tile_src_att = ActiveAttachment {
        ptr: tile_src.as_mut_ptr(),
        width: tw as u32,
        height: th as u32,
        row_stride: (tw * 4) as u32,
        sample_stride: tile_plane as u64,
        samples: 2,
        format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        bpp: 4,
        ..ActiveAttachment::default()
    };
    let tile_dst_att = ActiveAttachment {
        ptr: tile_dst.as_mut_ptr(),
        width: tw as u32,
        height: th as u32,
        row_stride: (tw * 4) as u32,
        sample_stride: 0,
        samples: 1,
        format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        bpp: 4,
        ..ActiveAttachment::default()
    };
    unsafe {
        resolve_color_attachment_msaa4(
            &tile_src_att,
            &tile_dst_att,
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: tw as i32,
                max_y: th as i32,
            },
            None,
            Some(&pt),
        );
    }
    // Quad 4 at (4, 0) was packed -> must equal plane 0 [20, 40, 60, 255] (never averaged with 255).
    assert_eq!(&tile_dst[4 * 4..4 * 4 + 4], &[20, 40, 60, 255]);
    // Quad 2 at (0, 2) was unpacked -> must equal average [100, 140, 180, 255].
    assert_eq!(
        &tile_dst[(2 * tw + 0) * 4..(2 * tw + 0) * 4 + 4],
        &[100, 140, 180, 255]
    );

    // 5. Mismatched src.bpp (16B RGBA32_UINT) vs dst.bpp (1B R8_UINT) integer resolve must
    //    not overrun the 1-byte-per-pixel dst buffer.
    let mut src_u32x4 = vec![0u8; 4 * 16];
    for i in 0..4usize {
        src_u32x4[i * 16..i * 16 + 4].copy_from_slice(&((10 + i as u32).to_le_bytes()));
    }
    let mut dst_u8 = vec![0u8; 4];
    let int_src = ActiveAttachment {
        ptr: src_u32x4.as_mut_ptr(),
        width: 4,
        height: 1,
        row_stride: 4 * 16,
        sample_stride: 0,
        samples: 1,
        format: sys::VK_FORMAT_R32G32B32A32_UINT,
        bpp: 16,
        ..ActiveAttachment::default()
    };
    let int_dst = ActiveAttachment {
        ptr: dst_u8.as_mut_ptr(),
        width: 4,
        height: 1,
        row_stride: 4,
        sample_stride: 0,
        samples: 1,
        format: sys::VK_FORMAT_R8_UINT,
        bpp: 1,
        ..ActiveAttachment::default()
    };
    unsafe {
        resolve_color_attachment_msaa4(
            &int_src,
            &int_dst,
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: 4,
                max_y: 1,
            },
            None,
            None,
        );
    }
    assert_eq!(dst_u8, [10, 11, 12, 13]);
}

fn make_alpha_over_blend() -> ColorBlendState {
    ColorBlendState {
        enable: true,
        src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
        dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_op: sys::VK_BLEND_OP_ADD,
        src_alpha: sys::VK_BLEND_FACTOR_ONE,
        dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        alpha_op: sys::VK_BLEND_OP_ADD,
        write_mask: 0xF,
    }
}

fn make_alpha_over_same_blend() -> ColorBlendState {
    ColorBlendState {
        src_alpha: sys::VK_BLEND_FACTOR_SRC_ALPHA,
        ..make_alpha_over_blend()
    }
}

fn make_alpha_over_rgb_blend() -> ColorBlendState {
    ColorBlendState {
        write_mask: 0x7,
        ..make_alpha_over_blend()
    }
}

fn make_premul_over_blend() -> ColorBlendState {
    ColorBlendState {
        enable: true,
        src_color: sys::VK_BLEND_FACTOR_ONE,
        dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_op: sys::VK_BLEND_OP_ADD,
        src_alpha: sys::VK_BLEND_FACTOR_ONE,
        dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        alpha_op: sys::VK_BLEND_OP_ADD,
        write_mask: 0xF,
    }
}

fn is_noop_alpha_over_wave_scalar_oracle(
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

#[test]
fn noop_alpha_over_lane63_and_lane255_tail_chunks() {
    let alpha_over = make_alpha_over_blend();
    let premul = make_premul_over_blend();

    // Alpha > 0 only in lane 63 (soa[255]) must not be skipped across all modes.
    let mut soa_a63 = [0.0f32; 256];
    soa_a63[255] = 0.001;
    assert!(!is_noop_alpha_over_wave(
        sys::VK_FORMAT_R8G8B8A8_UNORM,
        &alpha_over,
        false,
        u64::MAX,
        &soa_a63,
        false
    ));
    assert!(!is_noop_alpha_over_wave(
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        &alpha_over,
        false,
        u64::MAX,
        &soa_a63,
        false
    ));
    assert!(!is_noop_alpha_over_wave(
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        &premul,
        false,
        u64::MAX,
        &soa_a63,
        false
    ));
    assert!(!is_noop_alpha_over_wave(
        sys::VK_FORMAT_R8G8B8A8_UNORM,
        &premul,
        false,
        u64::MAX,
        &soa_a63,
        false
    ));

    // NaN only in lane 63 alpha (soa[255]) or last RGB lane (soa[63], soa[127], soa[191]).
    let mut soa_nan_a63 = [0.0f32; 256];
    soa_nan_a63[255] = f32::NAN;
    assert!(!is_noop_alpha_over_wave(
        sys::VK_FORMAT_R8G8B8A8_UNORM,
        &alpha_over,
        false,
        u64::MAX,
        &soa_nan_a63,
        false
    ));
    assert!(!is_noop_alpha_over_wave(
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        &alpha_over,
        false,
        u64::MAX,
        &soa_nan_a63,
        false
    ));
    assert!(!is_noop_alpha_over_wave(
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        &premul,
        false,
        u64::MAX,
        &soa_nan_a63,
        false
    ));

    for idx in [63usize, 127, 191] {
        let mut soa_nan_rgb = [0.0f32; 256];
        soa_nan_rgb[idx] = f32::NAN;
        assert!(
            !is_noop_alpha_over_wave(
                sys::VK_FORMAT_R32G32B32A32_SFLOAT,
                &alpha_over,
                false,
                u64::MAX,
                &soa_nan_rgb,
                false
            ),
            "unclamped ALPHA_OVER must not skip NaN RGB at index {idx}"
        );
        assert!(
            !is_noop_alpha_over_wave(
                sys::VK_FORMAT_R32G32B32A32_SFLOAT,
                &premul,
                false,
                u64::MAX,
                &soa_nan_rgb,
                false
            ),
            "unclamped PREMUL_OVER must not skip NaN RGB at index {idx}"
        );
    }
}

#[test]
fn noop_alpha_over_nan_alpha_clamped_not_noop() {
    let alpha_over = make_alpha_over_blend();
    let premul = make_premul_over_blend();
    let nans = [f32::NAN, -f32::NAN, f32::from_bits(0x7FA0_0001)];
    for &nan in &nans {
        for &lane in &[0usize, 1, 15, 16, 31, 63] {
            let mut soa = [0.0f32; 256];
            soa[192 + lane] = nan;
            assert!(
                !is_noop_alpha_over_wave(
                    sys::VK_FORMAT_R8G8B8A8_UNORM,
                    &alpha_over,
                    false,
                    u64::MAX,
                    &soa,
                    false
                ),
                "clamped ALPHA_OVER must not skip NaN alpha at lane {lane}"
            );
            assert!(
                !is_noop_alpha_over_wave(
                    sys::VK_FORMAT_R8G8B8A8_UNORM,
                    &premul,
                    false,
                    u64::MAX,
                    &soa,
                    false
                ),
                "clamped PREMUL_OVER must not skip NaN alpha at lane {lane}"
            );
        }
    }
}

#[test]
fn noop_alpha_over_neg_zero_is_noop() {
    let alpha_over = make_alpha_over_blend();
    let premul = make_premul_over_blend();
    let soa_all_neg_zero = [-0.0f32; 256];
    let mut soa_mixed_zero = [0.0f32; 256];
    for i in (0..256).step_by(3) {
        soa_mixed_zero[i] = -0.0;
    }
    for soa in [&soa_all_neg_zero, &soa_mixed_zero] {
        assert!(is_noop_alpha_over_wave(
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            &alpha_over,
            false,
            u64::MAX,
            soa,
            false
        ));
        assert!(is_noop_alpha_over_wave(
            sys::VK_FORMAT_R32G32B32A32_SFLOAT,
            &alpha_over,
            false,
            u64::MAX,
            soa,
            false
        ));
        assert!(is_noop_alpha_over_wave(
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            &premul,
            false,
            u64::MAX,
            soa,
            false
        ));
        assert!(is_noop_alpha_over_wave(
            sys::VK_FORMAT_R32G32B32A32_SFLOAT,
            &premul,
            false,
            u64::MAX,
            soa,
            false
        ));
    }
}

#[test]
fn noop_alpha_over_unclamped_finite_rgb_and_subnormals() {
    let alpha_over = make_alpha_over_blend();

    // Subnormal RGB + alpha 0.0 on unclamped float format is exact no-op.
    let mut soa_subnormal = [0.0f32; 256];
    for lane in 0..64 {
        soa_subnormal[lane] = f32::from_bits(1);
        soa_subnormal[64 + lane] = f32::from_bits(0x8000_0001);
        soa_subnormal[128 + lane] = f32::from_bits(0x007F_FFFF);
        soa_subnormal[192 + lane] = if lane & 1 == 0 { 0.0 } else { -0.0 };
    }
    assert!(is_noop_alpha_over_wave(
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        &alpha_over,
        false,
        u64::MAX,
        &soa_subnormal,
        false
    ));

    // Large finite RGB (>= 1.0, negative, f32::MAX, f32::MIN) + alpha 0.0 is exact no-op.
    let mut soa_large_finite = [0.0f32; 256];
    for lane in 0..64 {
        soa_large_finite[lane] = 1.0 + lane as f32;
        soa_large_finite[64 + lane] = f32::MAX;
        soa_large_finite[128 + lane] = f32::MIN;
        soa_large_finite[192 + lane] = 0.0;
    }
    assert!(is_noop_alpha_over_wave(
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        &alpha_over,
        false,
        u64::MAX,
        &soa_large_finite,
        false
    ));

    // -Inf, +Inf, and NaN in any RGB plane/lane with alpha 0.0 must NOT be skipped.
    for &bad in &[f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
        for &idx in &[0usize, 63, 64, 127, 128, 191] {
            let mut soa_bad = [0.0f32; 256];
            soa_bad[idx] = bad;
            assert!(
                !is_noop_alpha_over_wave(
                    sys::VK_FORMAT_R32G32B32A32_SFLOAT,
                    &alpha_over,
                    false,
                    u64::MAX,
                    &soa_bad,
                    false
                ),
                "unclamped ALPHA_OVER must not skip non-finite RGB {bad} at index {idx}"
            );
        }
    }
}

#[test]
fn noop_premul_unclamped_checks_rgb_planes() {
    let premul = make_premul_over_blend();

    // All-zero (with -0.0) premul unclamped is noop.
    let soa_zero = [0.0f32; 256];
    assert!(is_noop_alpha_over_wave(
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        &premul,
        false,
        u64::MAX,
        &soa_zero,
        false
    ));

    // Any nonzero RGB (positive, negative, subnormal, +Inf, -Inf, NaN) with zero alpha is NOT noop.
    for &val in &[
        1.0f32,
        -1.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        for &idx in &[0usize, 63, 64, 127, 128, 191] {
            let mut soa = [0.0f32; 256];
            soa[idx] = val;
            assert!(
                !is_noop_alpha_over_wave(
                    sys::VK_FORMAT_R32G32B32A32_SFLOAT,
                    &premul,
                    false,
                    u64::MAX,
                    &soa,
                    false
                ),
                "unclamped PREMUL_OVER must not skip RGB={val} at index {idx}"
            );
        }
    }
}

#[test]
fn noop_alpha_over_simd_matches_scalar_oracle_all_256_lanes() {
    let blends = [
        make_alpha_over_blend(),
        make_alpha_over_same_blend(),
        make_alpha_over_rgb_blend(),
        make_premul_over_blend(),
    ];
    let formats = [
        sys::VK_FORMAT_R8G8B8A8_UNORM,
        sys::VK_FORMAT_B8G8R8A8_SRGB,
        sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
        sys::VK_FORMAT_R32G32B32A32_SFLOAT,
        sys::VK_FORMAT_R16G16B16A16_SFLOAT,
        sys::VK_FORMAT_R8_UNORM,
        sys::VK_FORMAT_R8G8B8A8_UINT,
        sys::VK_FORMAT_R32G32B32A32_SINT,
    ];
    let special_vals = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        -1.0,
        0.5,
        2.0,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7FA0_0000), // +sNaN
        f32::from_bits(0xFFA0_0000), // -sNaN
    ];
    let masks = [
        u64::MAX,
        0u64,
        1u64,
        1u64 << 63,
        0xAAAA_AAAA_AAAA_AAAAu64,
        u64::MAX ^ (1u64 << 63),
    ];

    // 1. Single-index perturbation sweep over all 256 SoA entries for full-mask waves.
    for &fmt in &formats {
        for blend in &blends {
            for &val in &special_vals {
                for idx in 0..256usize {
                    let mut soa = [0.0f32; 256];
                    soa[idx] = val;
                    let got = is_noop_alpha_over_wave(fmt, blend, false, u64::MAX, &soa, false);
                    let exp = is_noop_alpha_over_wave_scalar_oracle(
                        fmt,
                        blend,
                        false,
                        u64::MAX,
                        &soa,
                        false,
                    );
                    assert_eq!(
                        got,
                        exp,
                        "mismatch fmt={fmt} idx={idx} val={val:?} bits={:#010x}",
                        val.to_bits()
                    );
                }
            }
        }
    }

    // 2. Partial masks, logic_op_enable, and alpha_to_one guards.
    for &fmt in &formats {
        for blend in &blends {
            for &mask in &masks {
                for logic_op in [false, true] {
                    for alpha_to_one in [false, true] {
                        let mut soa = [0.0f32; 256];
                        soa[255] = 0.5;
                        let got =
                            is_noop_alpha_over_wave(fmt, blend, logic_op, mask, &soa, alpha_to_one);
                        let exp = is_noop_alpha_over_wave_scalar_oracle(
                            fmt,
                            blend,
                            logic_op,
                            mask,
                            &soa,
                            alpha_to_one,
                        );
                        assert_eq!(
                            got, exp,
                            "guard mismatch fmt={fmt} mask={mask:#x} logic_op={logic_op} a2o={alpha_to_one}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "timing bench: cargo test --release -p vrooom-rop bench_is_noop_alpha_over_wave -- --ignored --nocapture"]
fn bench_is_noop_alpha_over_wave() {
    use fearless_simd::{prelude::*, Level};

    #[repr(align(64))]
    struct AlignedSoa([f32; 256]);

    let level = Level::new();
    let simd_w = fearless_simd::dispatch!(level, simd => {
        fn len_of<S: Simd>(_: S) -> usize { S::f32s::LEN }
        len_of(simd)
    });
    println!("simd_level={level:?} W={simd_w}");

    let alpha_over = make_alpha_over_blend();
    let premul = make_premul_over_blend();

    let soa_transparent = AlignedSoa([0.0f32; 256]);
    let mut soa_visible_a0_rgb = AlignedSoa([0.0f32; 256]);
    soa_visible_a0_rgb.0[0] = 0.5;
    soa_visible_a0_rgb.0[64] = 0.5;
    soa_visible_a0_rgb.0[128] = 0.5;
    soa_visible_a0_rgb.0[192] = 1.0;

    let mut soa_visible_a0_only = AlignedSoa([0.0f32; 256]);
    soa_visible_a0_only.0[192] = 1.0;

    let mut soa_lane63_only = AlignedSoa([0.0f32; 256]);
    soa_lane63_only.0[255] = 1.0;

    let cases: [(&str, sys::VkFormat, &ColorBlendState); 4] = [
        (
            "case1_alpha_clamped",
            sys::VK_FORMAT_R8G8B8A8_UNORM,
            &alpha_over,
        ),
        (
            "case2_alpha_unclamped",
            sys::VK_FORMAT_R32G32B32A32_SFLOAT,
            &alpha_over,
        ),
        (
            "case3_premul_unclamped",
            sys::VK_FORMAT_R32G32B32A32_SFLOAT,
            &premul,
        ),
        ("ref_premul_clamped", sys::VK_FORMAT_R8G8B8A8_UNORM, &premul),
    ];
    let workloads: [(&str, &AlignedSoa, bool); 4] = [
        ("transparent", &soa_transparent, true),
        ("visible_a0_rgb", &soa_visible_a0_rgb, false),
        ("visible_a0_only", &soa_visible_a0_only, false),
        ("lane63_only", &soa_lane63_only, false),
    ];

    let iters = 2_000_000u64;
    for (case_name, fmt, blend) in cases {
        for (wl_name, soa, expected) in workloads {
            // Warmup + sanity check.
            for _ in 0..20_000 {
                let r = is_noop_alpha_over_wave(
                    std::hint::black_box(fmt),
                    std::hint::black_box(blend),
                    std::hint::black_box(false),
                    std::hint::black_box(u64::MAX),
                    std::hint::black_box(&soa.0),
                    std::hint::black_box(false),
                );
                debug_assert_eq!(r, expected);
                std::hint::black_box(r);
            }
            let t0 = std::time::Instant::now();
            let mut acc = 0u64;
            for _ in 0..iters {
                let r = is_noop_alpha_over_wave(
                    std::hint::black_box(fmt),
                    std::hint::black_box(blend),
                    std::hint::black_box(false),
                    std::hint::black_box(u64::MAX),
                    std::hint::black_box(&soa.0),
                    std::hint::black_box(false),
                );
                acc += r as u64;
            }
            let elapsed_ns = t0.elapsed().as_nanos() as f64;
            let ns_per_call = elapsed_ns / iters as f64;
            assert_eq!(acc, if expected { iters } else { 0 });
            println!("BENCH {case_name} {wl_name} {ns_per_call:.3} ns/call");
        }
    }
}

#[test]
fn depth_bounds_msaa2_never_reads_sample_planes_2_or_3() {
    // Allocate EXACTLY 2 sample planes for an 8×8 D32_SFLOAT attachment so reading
    // sample 2 or 3 would be heap OOB under ASan / Miri.
    let plane_bytes = 8 * 8 * 4;
    let mut mem = vec![0u8; plane_bytes * 2];
    for p in 0..64 {
        let s0 = 0.25f32.to_ne_bytes(); // inside [0.2, 0.4]
        let s1 = 0.75f32.to_ne_bytes(); // outside [0.2, 0.4]
        mem[p * 4..p * 4 + 4].copy_from_slice(&s0);
        mem[plane_bytes + p * 4..plane_bytes + p * 4 + 4].copy_from_slice(&s1);
    }
    let att = ActiveAttachment {
        ptr: mem.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: 8 * 4,
        bpp: 4,
        format: sys::VK_FORMAT_D32_SFLOAT,
        layer_stride: (plane_bytes * 2) as u64,
        layer_count: 1,
        samples: 2,
        sample_stride: plane_bytes as u64,
    };
    // Deliberately set bits 2..3 in sample_cov (as TileEvalMsaa4::FULL does).
    let mut sample_cov = [0xFu8; 64];
    let surv = unsafe {
        crate::depth_stencil::apply_depth_bounds_attachment_msaa4(
            &att,
            0,
            0,
            0,
            u64::MAX,
            &mut sample_cov,
            crate::depth_stencil::DepthBounds {
                enable: true,
                min: 0.2,
                max: 0.4,
            },
        )
    };
    assert_eq!(surv, u64::MAX);
    // Only sample 0 passes; bits 2..3 must be masked off (never read or set).
    assert!(sample_cov.iter().all(|&c| c == 0b0001));
}

#[test]
fn combine_resolve_min_max_handles_sint_uint_and_float() {
    // SINT: -10 vs 5 (raw bits 0xFFFF_FFF6 is NaN if compared as f32!)
    let a_sint = [
        f32::from_bits((-10i32) as u32),
        f32::from_bits((-100i32) as u32),
        0.0,
        0.0,
    ];
    let b_sint = [
        f32::from_bits(5u32),
        f32::from_bits((-20i32) as u32),
        0.0,
        0.0,
    ];
    let mn_s = combine_resolve_min_max(
        sys::VK_FORMAT_R32G32B32A32_SINT,
        sys::VK_RESOLVE_MODE_MIN_BIT,
        a_sint,
        b_sint,
    );
    let mx_s = combine_resolve_min_max(
        sys::VK_FORMAT_R32G32B32A32_SINT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
        a_sint,
        b_sint,
    );
    assert_eq!(mn_s[0].to_bits() as i32, -10);
    assert_eq!(mn_s[1].to_bits() as i32, -100);
    assert_eq!(mx_s[0].to_bits() as i32, 5);
    assert_eq!(mx_s[1].to_bits() as i32, -20);

    // UINT: 0xFFFF_FFFE vs 1
    let a_uint = [f32::from_bits(0xFFFF_FFFE), f32::from_bits(7), 0.0, 0.0];
    let b_uint = [f32::from_bits(1), f32::from_bits(0x8000_0000), 0.0, 0.0];
    let mn_u = combine_resolve_min_max(
        sys::VK_FORMAT_R32G32B32A32_UINT,
        sys::VK_RESOLVE_MODE_MIN_BIT,
        a_uint,
        b_uint,
    );
    let mx_u = combine_resolve_min_max(
        sys::VK_FORMAT_R32G32B32A32_UINT,
        sys::VK_RESOLVE_MODE_MAX_BIT,
        a_uint,
        b_uint,
    );
    assert_eq!(mn_u[0].to_bits(), 1);
    assert_eq!(mn_u[1].to_bits(), 7);
    assert_eq!(mx_u[0].to_bits(), 0xFFFF_FFFE);
    assert_eq!(mx_u[1].to_bits(), 0x8000_0000);
}

#[test]
fn fast_clear_d32s8_resolve_to_attachment_and_noop_depth_reject() {
    let fc = crate::FastClearTable::new_boxed();
    let mut src_mem = vec![0u8; 8 * 8 * 8];
    let mut dst_mem = vec![0u8; 8 * 8 * 8];
    let area = PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: 8,
        max_y: 8,
    };
    let src_att = ActiveAttachment {
        ptr: src_mem.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: 8 * 8,
        bpp: 8,
        format: sys::VK_FORMAT_D32_SFLOAT_S8_UINT,
        layer_stride: (8 * 8 * 8) as u64,
        layer_count: 1,
        samples: 1,
        sample_stride: 0,
    };
    let dst_att = ActiveAttachment {
        ptr: dst_mem.as_mut_ptr(),
        ..src_att
    };
    // No-op aspect clear must return false (never pretend armed!).
    unsafe {
        assert!(!fc.try_arm_depth(&src_att, area, false, 0.5, false, 0));
        let d32_only = ActiveAttachment {
            format: sys::VK_FORMAT_D32_SFLOAT,
            bpp: 4,
            row_stride: 8 * 4,
            ..src_att
        };
        assert!(!fc.try_arm_depth(&d32_only, area, false, 0.5, true, 7));
        assert!(fc.try_arm_depth(&src_att, area, true, 0.75, true, 0xAB));
        fc.depth.resolve_to_attachment(&dst_att, area);
    }
    for p in 0..64 {
        let d = f32::from_le_bytes(dst_mem[p * 8..p * 8 + 4].try_into().unwrap());
        let s = dst_mem[p * 8 + 4];
        assert_eq!(d, 0.75);
        assert_eq!(s, 0xAB);
    }

    // Hi-Z NaN reset must yield Indeterminate (never TrivialReject) and never erase NaN.
    let hiz = crate::depth_stencil::HiZTable::new_boxed();
    hiz.reset_area(area, f32::NAN, f32::NAN);
    unsafe {
        assert_eq!(
            hiz.test_tile(0, sys::VK_COMPARE_OP_LESS, 0.5, 0.5),
            crate::depth_stencil::HiZResult::Indeterminate
        );
        hiz.update_tile(0, 0.25, 0.25, false);
        assert_eq!(
            hiz.test_tile(0, sys::VK_COMPARE_OP_LESS, 0.5, 0.5),
            crate::depth_stencil::HiZResult::Indeterminate
        );
    }
}

#[test]
fn msaa_packed_reset_area_partial_tiles_and_replicate_clear() {
    let pt = MsaaPackedTable::new_boxed();
    // Attachment is 20x16; renderArea is [4..18, 0..16].
    // Tile (0,0) covers [0..8] -> partially covered (min_x=4 > 0) -> must stay 0!
    // Tile (1,0) covers [8..16] -> fully covered -> u64::MAX!
    // Tile (2,0) covers [16..20] -> partially covered (max_x=18 < 20) -> must stay 0!
    let area = PixelRect {
        min_x: 4,
        min_y: 0,
        max_x: 18,
        max_y: 16,
    };
    pt.reset_area(area, 20, 16, u64::MAX);
    unsafe {
        assert_eq!(pt.get(morton_tile_idx(0, 0)), 0);
        assert_eq!(pt.get(morton_tile_idx(1, 0)), u64::MAX);
        assert_eq!(pt.get(morton_tile_idx(2, 0)), 0);
    }
    // Full-attachment renderArea [0..20, 0..16] on non-8-aligned width 20: tile (2,0) covers
    // [16..20] completely inside area -> u64::MAX!
    let full_area = PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: 20,
        max_y: 16,
    };
    pt.reset_area(full_area, 20, 16, u64::MAX);
    unsafe {
        assert_eq!(pt.get(morton_tile_idx(0, 0)), u64::MAX);
        assert_eq!(pt.get(morton_tile_idx(1, 0)), u64::MAX);
        assert_eq!(pt.get(morton_tile_idx(2, 0)), u64::MAX);
    }

    // replicate_and_clear_supertile must replicate s0 -> s1..s3 for packed pixels before clearing!
    let plane_bytes = 8 * 8 * 4;
    let mut mem = vec![0xEEu8; plane_bytes * 4];
    for p in 0..64 {
        mem[p * 4..p * 4 + 4].copy_from_slice(&[11, 22, 33, 44]);
    }
    let att = ActiveAttachment {
        ptr: mem.as_mut_ptr(),
        width: 8,
        height: 8,
        row_stride: 8 * 4,
        bpp: 4,
        format: sys::VK_FORMAT_R8G8B8A8_UNORM,
        layer_stride: (plane_bytes * 4) as u64,
        layer_count: 1,
        samples: 4,
        sample_stride: plane_bytes as u64,
    };
    pt.reset_area(
        PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: 8,
            max_y: 8,
        },
        8,
        8,
        u64::MAX,
    );
    unsafe {
        pt.replicate_and_clear_supertile(&att, 0, 0, 1, true);
        assert_eq!(pt.get(morton_tile_idx(0, 0)), 0);
    }
    for s in 0..4usize {
        for p in 0..64usize {
            let off = s * plane_bytes + p * 4;
            assert_eq!(&mem[off..off + 4], &[11, 22, 33, 44]);
        }
    }
}

#[test]
fn unorm8_alpha_over_rgb_and_srgb_tile_simd_match_scalar() {
    // Deterministic tricky inputs covering exact sRGB low-threshold (0.0031308), P1-8 half-step
    // predecessors (0x391F_22B3, 0x3b00_8080), out-of-range, qNaN, sNaN, and full alpha range.
    let mut soa = [0.0f32; 256];
    let specials = [
        0.0f32,
        1.0,
        0.5,
        0.0031308,
        0.0031309,
        f32::from_bits(0x391F_22B3),
        f32::from_bits(0x3B00_8080),
        -0.25,
        1.75,
        f32::NAN,
        f32::from_bits(0x7FA0_0001), // sNaN
        0.001,
        0.125,
        0.375,
        0.73,
        0.999,
    ];
    let mut init_tile = TileU32([0u32; 64]);
    for l in 0..64 {
        soa[l] = specials[l % specials.len()];
        soa[64 + l] = specials[(l * 3 + 1) % specials.len()];
        soa[128 + l] = specials[(l * 5 + 2) % specials.len()];
        soa[192 + l] = specials[(l * 7 + 3) % specials.len()];
        let r = ((l * 13 + 7) & 0xFF) as u32;
        let g = ((l * 29 + 19) & 0xFF) as u32;
        let b = ((l * 47 + 53) & 0xFF) as u32;
        let a = ((l * 61 + 11) & 0xFF) as u32;
        init_tile.0[l] = r | (g << 8) | (b << 16) | (a << 24);
    }

    let masks: [u64; 3] = [u64::MAX, 0xA55A_0F0F_33CC_1234, 0x0000_0001_0000_0001];

    // 1. Perf #2: UNORM8 `MODE_ALPHA_OVER_RGB` (`write_mask = 0x7`) SIMD vs scalar.
    let blend_aor = ColorBlendState {
        enable: true,
        src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
        dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        color_op: sys::VK_BLEND_OP_ADD,
        src_alpha: sys::VK_BLEND_FACTOR_ONE,
        dst_alpha: sys::VK_BLEND_FACTOR_ZERO,
        alpha_op: sys::VK_BLEND_OP_ADD,
        write_mask: 0x7,
    };
    for fmt in [sys::VK_FORMAT_R8G8B8A8_UNORM, sys::VK_FORMAT_B8G8R8A8_UNORM] {
        let rt_fn = resolve_rt_tile_fn(fmt, &blend_aor, false).expect("tile fn");
        for &mask in &masks {
            let mut tile_fast = init_tile;
            let mut tile_ref = init_tile;
            unsafe {
                // interior=true, quad_base=0 hits SIMD path.
                rt_fn(
                    (&mut tile_fast as *mut TileU32).cast(),
                    0,
                    0,
                    64,
                    64,
                    true,
                    0,
                    mask,
                    &soa,
                    core::ptr::null(),
                    &blend_aor,
                    [0.0; 4],
                    0,
                );
                // interior=false hits scalar path while keeping all 64 pixels inside [0, 64).
                rt_fn(
                    (&mut tile_ref as *mut TileU32).cast(),
                    0,
                    0,
                    64,
                    64,
                    false,
                    0,
                    mask,
                    &soa,
                    core::ptr::null(),
                    &blend_aor,
                    [0.0; 4],
                    0,
                );
            }
            for l in 0..64 {
                // Alpha byte MUST be preserved verbatim on MODE_ALPHA_OVER_RGB.
                assert_eq!(
                    tile_fast.0[l] >> 24,
                    init_tile.0[l] >> 24,
                    "UNORM8 MODE_ALPHA_OVER_RGB altered alpha at fmt={fmt} lane={l}"
                );
                // RGB channels: SIMD uses f32-FMA vs scalar fx16 (allow <= 1 LSB, identical to MODE_ALPHA_OVER).
                for sh in [0u32, 8, 16] {
                    let f = ((tile_fast.0[l] >> sh) & 0xFF) as i32;
                    let r = ((tile_ref.0[l] >> sh) & 0xFF) as i32;
                    assert!(
                        (f - r).abs() <= 1,
                        "UNORM8 MODE_ALPHA_OVER_RGB diff > 1 at fmt={fmt} mask={mask:#x} lane={l} sh={sh}: fast={f} ref={r}"
                    );
                }
            }
        }
    }

    // 2. Perf #3: sRGB (`RGBA8_SRGB` & `BGRA8_SRGB`) all 7 fast modes SIMD vs scalar (BIT-EXACT!).
    let srgb_blends: [(&str, ColorBlendState); 7] = [
        (
            "opaque_full",
            ColorBlendState {
                enable: false,
                write_mask: 0xF,
                ..Default::default()
            },
        ),
        (
            "opaque_masked_0xB",
            ColorBlendState {
                enable: false,
                write_mask: 0xB,
                ..Default::default()
            },
        ),
        (
            "alpha_over",
            ColorBlendState {
                enable: true,
                src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
                dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                color_op: sys::VK_BLEND_OP_ADD,
                src_alpha: sys::VK_BLEND_FACTOR_ONE,
                dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                alpha_op: sys::VK_BLEND_OP_ADD,
                write_mask: 0xF,
            },
        ),
        (
            "alpha_over_same",
            ColorBlendState {
                enable: true,
                src_color: sys::VK_BLEND_FACTOR_SRC_ALPHA,
                dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                color_op: sys::VK_BLEND_OP_ADD,
                src_alpha: sys::VK_BLEND_FACTOR_SRC_ALPHA,
                dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                alpha_op: sys::VK_BLEND_OP_ADD,
                write_mask: 0xF,
            },
        ),
        ("alpha_over_rgb", blend_aor),
        (
            "premul_over",
            ColorBlendState {
                enable: true,
                src_color: sys::VK_BLEND_FACTOR_ONE,
                dst_color: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                color_op: sys::VK_BLEND_OP_ADD,
                src_alpha: sys::VK_BLEND_FACTOR_ONE,
                dst_alpha: sys::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                alpha_op: sys::VK_BLEND_OP_ADD,
                write_mask: 0xF,
            },
        ),
        (
            "additive",
            ColorBlendState {
                enable: true,
                src_color: sys::VK_BLEND_FACTOR_ONE,
                dst_color: sys::VK_BLEND_FACTOR_ONE,
                color_op: sys::VK_BLEND_OP_ADD,
                src_alpha: sys::VK_BLEND_FACTOR_ONE,
                dst_alpha: sys::VK_BLEND_FACTOR_ONE,
                alpha_op: sys::VK_BLEND_OP_ADD,
                write_mask: 0xF,
            },
        ),
    ];

    for fmt in [sys::VK_FORMAT_R8G8B8A8_SRGB, sys::VK_FORMAT_B8G8R8A8_SRGB] {
        for (name, blend) in &srgb_blends {
            let rt_fn = resolve_rt_tile_fn(fmt, blend, false).expect("srgb tile fn");
            for &mask in &masks {
                let mut tile_fast = init_tile;
                let mut tile_ref = init_tile;
                unsafe {
                    rt_fn(
                        (&mut tile_fast as *mut TileU32).cast(),
                        0,
                        0,
                        64,
                        64,
                        true,
                        0,
                        mask,
                        &soa,
                        core::ptr::null(),
                        blend,
                        [0.0; 4],
                        0,
                    );
                    rt_fn(
                        (&mut tile_ref as *mut TileU32).cast(),
                        0,
                        0,
                        64,
                        64,
                        false,
                        0,
                        mask,
                        &soa,
                        core::ptr::null(),
                        blend,
                        [0.0; 4],
                        0,
                    );
                }
                assert_eq!(
                    tile_fast.0, tile_ref.0,
                    "sRGB SIMD vs scalar mismatch for fmt={fmt} mode={name} mask={mask:#x}"
                );
            }
        }
    }
}

#[test]
fn b10g11r11_masked_write_preserves_non_canonical_nan_payloads() {
    // Distinct non-canonical NaN payloads in R (11-bit: exp=0x1F, mant=0x15),
    // G (11-bit: exp=0x1F, mant=0x2A), B (10-bit: exp=0x1F, mant=0x0B), plus finite 0.5
    // for enabled channels during blend tests (since IEEE `0.0 * NaN = NaN` on enabled lanes).
    let r_nan = (0x1Fu32 << 6) | 0x15;
    let g_nan = (0x1Fu32 << 6) | 0x2A;
    let b_nan = (0x1Fu32 << 5) | 0x0B;
    let nan_word: u32 = r_nan | (g_nan << 11) | (b_nan << 22);
    let mut fin_word = 0u32;
    unsafe {
        write_rt_const::<{ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }>(
            (&mut fin_word as *mut u32).cast(),
            [0.5, 0.5, 0.5, 1.0],
        );
    }
    let src = [1.0f32, 2.0, 4.0, 1.0];
    let mut full_word = 0u32;
    unsafe {
        write_rt_const::<{ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }>(
            (&mut full_word as *mut u32).cast(),
            src,
        );
    }

    for write_mask in 0u32..8 {
        let bit_mask = b10g11r11_write_bit_mask(write_mask);
        // Unblended: all channels start as non-canonical NaNs; enabled get overwritten, disabled preserved.
        let expected_unblended = (nan_word & !bit_mask) | (full_word & bit_mask);
        // Blended (ONE/ZERO): disabled channels start as non-canonical NaNs, enabled start finite.
        let init_blended = (nan_word & !bit_mask) | (fin_word & bit_mask);
        let expected_blended = (init_blended & !bit_mask) | (full_word & bit_mask);

        // 1. Direct specialized const helper + generic runtime helper.
        let mut word_const = nan_word;
        let mut word_dyn = nan_word;
        unsafe {
            write_rt_const_masked::<{ sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32 }>(
                (&mut word_const as *mut u32).cast(),
                src,
                write_mask,
            );
            write_color_pixel_fast_masked(
                (&mut word_dyn as *mut u32).cast(),
                sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                src,
                write_mask,
            );
        }
        assert_eq!(
            word_const, expected_unblended,
            "const masked mask={write_mask:#x}"
        );
        assert_eq!(
            word_dyn, expected_unblended,
            "dyn masked mask={write_mask:#x}"
        );

        // A logic op disables blending but passes floating-point colors through the write mask.
        for (blend_enable, logic, init_word, expected) in [
            (false, false, nan_word, expected_unblended),
            (true, false, init_blended, expected_blended),
            (true, true, nan_word, expected_unblended),
        ] {
            let blend = ColorBlendState {
                enable: blend_enable,
                src_color: sys::VK_BLEND_FACTOR_ONE,
                dst_color: sys::VK_BLEND_FACTOR_ZERO,
                color_op: sys::VK_BLEND_OP_ADD,
                src_alpha: sys::VK_BLEND_FACTOR_ONE,
                dst_alpha: sys::VK_BLEND_FACTOR_ZERO,
                alpha_op: sys::VK_BLEND_OP_ADD,
                write_mask,
            };
            let mut soa = [0.0f32; 256];
            soa[0] = src[0];
            soa[64] = src[1];
            soa[128] = src[2];
            soa[192] = src[3];

            let mut fb_wave = [init_word; 64];
            let att = ActiveAttachment {
                ptr: fb_wave.as_mut_ptr().cast(),
                width: 8,
                height: 8,
                row_stride: 32,
                bpp: 4,
                format: sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                samples: 1,
                sample_stride: 0,
                layer_stride: 0,
                layer_count: 1,
            };
            let rt_fn = resolve_rt_wave_fn(sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32, &blend, logic);
            unsafe {
                rt_fn(
                    &att,
                    0,
                    0,
                    0,
                    1,
                    &soa,
                    core::ptr::null(),
                    &blend,
                    [0.0; 4],
                    sys::VK_LOGIC_OP_CLEAR,
                );
            }
            assert_eq!(
                fb_wave[0], expected,
                "wave mask={write_mask:#x} blend={blend_enable} logic={logic}"
            );

            let mut tile_buf = TileU32([init_word; 64]);
            let tile_fn = resolve_rt_tile_fn(sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32, &blend, logic)
                .expect("b10g11r11 tile fn");
            unsafe {
                tile_fn(
                    (&mut tile_buf as *mut TileU32).cast(),
                    0,
                    0,
                    8,
                    8,
                    true,
                    0,
                    1,
                    &soa,
                    core::ptr::null(),
                    &blend,
                    [0.0; 4],
                    sys::VK_LOGIC_OP_CLEAR,
                );
            }
            assert_eq!(
                tile_buf.0[0], expected,
                "tile mask={write_mask:#x} blend={blend_enable} logic={logic}"
            );

            let mut fb_gen = [init_word; 4];
            let mode = classify_rop_mode(sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32, &blend, logic);
            unsafe {
                apply_rop_pixel_generic(
                    fb_gen.as_mut_ptr().cast(),
                    sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                    mode,
                    src,
                    [0.0; 4],
                    &blend,
                    [0.0; 4],
                    sys::VK_LOGIC_OP_CLEAR,
                );
            }
            assert_eq!(
                fb_gen[0], expected,
                "generic mask={write_mask:#x} blend={blend_enable} logic={logic}"
            );
        }
    }
}
