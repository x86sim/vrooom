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

//! 4× MSAA cached-tile Early-Z & depth/stencil ROP, generic MSAA4 fallback, MSAA4 depth/stencil
//! resolve, and per-8×8-tile hierarchical-Z (`HiZTable`).

use core::cell::UnsafeCell;

use fearless_simd::prelude::*;

use vrooom_rast::{PixelRect, SampleLocations, TriangleSetup, Z_ORDER_QUAD_OFFSETS};
use vrooom_sched::{
    box_zeroed_array, morton_st_idx, morton_tile_idx, CachePadded, SuperTileSize, ZeroedArray,
    MAX_SUPER_TILES, MAX_TILES, TILE_GRID_DIM,
};
use vrooom_vk::sys;

use crate::rop::{TileMsaa4, TileMsaa4S8};
use crate::types::{ActiveAttachment, FastClearPlane};

use super::scalar::*;

// ============================================================================
// 4× MSAA Cached-Tile Early-Z, Depth/Stencil ROP, Generic Fallback, & Resolve
// ============================================================================

/// Returns `true` when a stencil face state has ZERO side effects on depth-test failure and
/// never fails the stencil test itself (`compareOp == ALWAYS && (depthFailOp == KEEP || writeMask == 0)`).
/// Under this condition, coarse Hi-Z rejection and Early-Z pixel rejection are 100% bit-exact valid!
#[inline(always)]
pub const fn stencil_face_allows_early_z_reject(face: &StencilFaceState) -> bool {
    face.compare_op == sys::VK_COMPARE_OP_ALWAYS
        && (face.depth_fail_op == sys::VK_STENCIL_OP_KEEP || (face.write_mask & 0xFF) == 0)
}

/// Precompute per-sample depth delta `dz_s[s] = (sx - 0.5)*dz_dx + (sy - 0.5)*dz_dy`.
#[inline(always)]
fn sample_depth_deltas(tri: &TriangleSetup, samples: &SampleLocations) -> ([f32; 4], bool) {
    let (dz_dx, dz_dy) = tri.depth_gradients();
    let mut dz = [0.0f32; 4];
    for s in 0..4usize {
        let (sx, sy) = samples.offsets_f32[s];
        dz[s] = (sx - 0.5) * dz_dx + (sy - 0.5) * dz_dy;
    }
    let flat_z = dz_dx == 0.0 && dz_dy == 0.0;
    (dz, flat_z)
}

/// Early-Z test directly against an L1-resident quad-cache-line 8×8 4× MSAA `TileMsaa4`.
/// Updates `sample_cov[tlane]` in-place to the surviving sample mask and returns the surviving
/// pixel mask (bit `lane` set iff `sample_cov[tlane] != 0`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn early_z_tile_msaa4(
    tile: &TileMsaa4,
    packed: u64,
    format: sys::VkFormat,
    cmp: sys::VkCompareOp,
    tri: &TriangleSetup,
    samples: &SampleLocations,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
) -> u64 {
    if cmp == sys::VK_COMPARE_OP_ALWAYS {
        return live_mask;
    }
    if cmp == sys::VK_COMPARE_OP_NEVER {
        let base_lane = (quad_base as usize) * 4;
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane < 64 {
                sample_cov[tlane] = 0;
            }
        }
        return 0;
    }

    let is_d32 = format == sys::VK_FORMAT_D32_SFLOAT || format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    let (dz_s, flat_z) = sample_depth_deltas(tri, samples);
    let (z_org, dz_dx, dz_dy) = tri.tile_z_plane(tile_px_x, tile_px_y);
    let base_lane = (quad_base as usize) * 4;
    let mut surviving = 0u64;
    let mut m = live_mask;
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
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if !interior {
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                sample_cov[tlane] = 0;
                continue;
            }
        }
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let is_packed = (packed & (1u64 << tlane)) != 0;
        let cx = (qx as f32) + ((tlane & 1) as f32) + 0.5;
        let cy = (qy as f32) + (((tlane >> 1) & 1) as f32) + 0.5;
        let z_center_raw = TriangleSetup::eval_tile_depth_unclamped(z_org, dz_dx, dz_dy, cx, cy);
        let z_center_clamped = z_center_raw.clamp(tri.z_clamp_min, tri.z_clamp_max);
        if is_packed && flat_z {
            let (src_z, dst_z) = if is_d32 {
                (z_center_clamped, f32::from_bits(tile.0[s0_idx]))
            } else {
                (
                    d24_to_f32(quantize_d24(z_center_clamped)),
                    d24_to_f32(tile.0[s0_idx]),
                )
            };
            if depth_compare(cmp, src_z, dst_z) {
                surviving |= 1u64 << lane;
            } else {
                sample_cov[tlane] = 0;
            }
            continue;
        }
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let src_z_raw = (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max);
            let slot_idx = if is_packed { s0_idx } else { s0_idx + (s << 2) };
            let (src_z, dst_z) = if is_d32 {
                (src_z_raw, f32::from_bits(tile.0[slot_idx]))
            } else {
                (
                    d24_to_f32(quantize_d24(src_z_raw)),
                    d24_to_f32(tile.0[slot_idx]),
                )
            };
            if depth_compare(cmp, src_z, dst_z) {
                pass_cov |= 1u8 << s;
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
    }
    surviving
}

/// 4× MSAA Depth/Stencil test & writeback directly against an L1-resident `TileMsaa4`
/// with single-sample packed-pixel tracking (`packed: &mut u64`).
///
/// Updates `sample_cov[tlane]` in-place to the surviving sample mask (samples passing both
/// stencil & depth test). Returns `(summary, tile_modified)` where `summary.written_depth_count`
/// counts total written subsamples (`256` = full 8×8×4 tile overwrite for Hi-Z!).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_tile_msaa4(
    tile: &mut TileMsaa4,
    mut stencil_tile: Option<&mut TileMsaa4S8>,
    packed: &mut u64,
    format: sys::VkFormat,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    use_out_depth: bool,
    tri: &TriangleSetup,
    samples: &SampleLocations,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    let is_d32 = format == sys::VK_FORMAT_D32_SFLOAT || format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    let has_s =
        format == sys::VK_FORMAT_D24_UNORM_S8_UINT || format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT;
    let base_lane = (quad_base as usize) * 4;
    let (dz_s, tri_flat_z) = if use_out_depth {
        ([0.0f32; 4], true)
    } else {
        sample_depth_deltas(tri, samples)
    };

    if !(stencil_test && has_s) {
        let eff_cmp = if depth_test {
            depth_cmp
        } else {
            sys::VK_COMPARE_OP_ALWAYS
        };
        let eff_write = depth_test && depth_write;
        if hiz_reject || eff_cmp == sys::VK_COMPARE_OP_NEVER {
            let mut m = live_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let tlane = base_lane + lane;
                if tlane < 64 {
                    sample_cov[tlane] = 0;
                }
            }
            return (
                DepthTileSummary {
                    surviving_mask: 0,
                    wrote_any_depth: false,
                    written_z_min: f32::INFINITY,
                    written_z_max: f32::NEG_INFINITY,
                    written_depth_count: 0,
                },
                false,
            );
        }

        let (z_org, dz_dx, dz_dy) = tri.tile_z_plane(tile_px_x, tile_px_y);
        let mut surviving = 0u64;
        let mut wrote_any = false;
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        let mut write_cnt = 0u32;
        let mut m = live_mask;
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
            let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
            let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
            let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
            if !interior {
                if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                    sample_cov[tlane] = 0;
                    continue;
                }
            }
            let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
            let bit = 1u64 << tlane;
            let is_packed = (*packed & bit) != 0;
            let (z_center_raw, z_center_clamped) = if use_out_depth {
                let z = out_depth[lane];
                (z, z)
            } else {
                let cx = (qx as f32) + ((tlane & 1) as f32) + 0.5;
                let cy = (qy as f32) + (((tlane >> 1) & 1) as f32) + 0.5;
                let raw = TriangleSetup::eval_tile_depth_unclamped(z_org, dz_dx, dz_dy, cx, cy);
                (raw, raw.clamp(tri.z_clamp_min, tri.z_clamp_max))
            };
            let z_center = if is_d32 {
                z_center_clamped
            } else {
                d24_to_f32(quantize_d24(z_center_clamped))
            };

            // Fast packed-Z path for full-coverage flat-Z (or FS-written depth) pixels!
            if cov == 0xF
                && tri_flat_z
                && (is_packed || early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS)
            {
                let pass = if early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS {
                    true
                } else {
                    let dst_z = if is_d32 {
                        f32::from_bits(tile.0[s0_idx])
                    } else {
                        d24_to_f32(tile.0[s0_idx])
                    };
                    depth_compare(eff_cmp, z_center, dst_z)
                };
                if !pass {
                    sample_cov[tlane] = 0;
                    continue;
                }
                surviving |= 1u64 << lane;
                if eff_write {
                    if format == sys::VK_FORMAT_D32_SFLOAT {
                        tile.0[s0_idx] = z_center.to_bits();
                        *packed |= bit;
                    } else if format == sys::VK_FORMAT_D32_SFLOAT_S8_UINT {
                        let z_bits = z_center.to_bits();
                        if is_packed {
                            tile.0[s0_idx] = z_bits;
                        } else {
                            tile.0[s0_idx] = z_bits;
                            tile.0[s0_idx + 4] = z_bits;
                            tile.0[s0_idx + 8] = z_bits;
                            tile.0[s0_idx + 12] = z_bits;
                        }
                    } else if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                        if is_packed {
                            tile.0[s0_idx] =
                                (tile.0[s0_idx] & 0xFF00_0000) | quantize_d24(z_center_clamped);
                        } else {
                            let d24 = quantize_d24(z_center_clamped);
                            for s in 0..4usize {
                                let idx = s0_idx + (s << 2);
                                tile.0[idx] = (tile.0[idx] & 0xFF00_0000) | d24;
                            }
                        }
                    } else {
                        tile.0[s0_idx] = quantize_d24(z_center_clamped);
                        *packed |= bit;
                    }
                    wrote_any = true;
                    accum_z_bounds(&mut z_min, &mut z_max, z_center);
                    write_cnt += 4;
                }
                continue;
            }

            // General per-sample Z test & write (exact Z-intersection anti-aliasing!).
            let mut pass_cov = 0u8;
            let mut sample_z = [0.0f32; 4];
            let mut cm = cov;
            while cm != 0 {
                let s = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                let src_z_raw = if use_out_depth {
                    z_center_clamped
                } else {
                    (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max)
                };
                let src_z = if is_d32 {
                    src_z_raw
                } else {
                    d24_to_f32(quantize_d24(src_z_raw))
                };
                sample_z[s] = src_z;
                let pass = if early_z_passed || eff_cmp == sys::VK_COMPARE_OP_ALWAYS {
                    true
                } else {
                    let idx = if is_packed { s0_idx } else { s0_idx + (s << 2) };
                    let dst_z = if is_d32 {
                        f32::from_bits(tile.0[idx])
                    } else {
                        d24_to_f32(tile.0[idx])
                    };
                    depth_compare(eff_cmp, src_z, dst_z)
                };
                if pass {
                    pass_cov |= 1u8 << s;
                }
            }
            sample_cov[tlane] = pass_cov;
            if pass_cov == 0 {
                continue;
            }
            surviving |= 1u64 << lane;
            if eff_write {
                if is_packed {
                    tile.unpack_pixel(tlane);
                    if let Some(st) = stencil_tile.as_deref_mut() {
                        st.unpack_pixel(tlane);
                    }
                    *packed &= !bit;
                }
                let mut wm = pass_cov;
                while wm != 0 {
                    let s = wm.trailing_zeros() as usize;
                    wm &= wm - 1;
                    let idx = s0_idx + (s << 2);
                    let sz = sample_z[s];
                    if is_d32 {
                        tile.0[idx] = sz.to_bits();
                    } else if format == sys::VK_FORMAT_D24_UNORM_S8_UINT {
                        tile.0[idx] = (tile.0[idx] & 0xFF00_0000) | quantize_d24(sz);
                    } else {
                        tile.0[idx] = quantize_d24(sz);
                    }
                    wrote_any = true;
                    accum_z_bounds(&mut z_min, &mut z_max, sz);
                    write_cnt += 1;
                }
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: wrote_any,
                written_z_min: z_min,
                written_z_max: z_max,
                written_depth_count: write_cnt,
            },
            wrote_any,
        );
    }

    // Stencil-enabled D24_UNORM_S8_UINT / D32_SFLOAT_S8_UINT per-sample in `TileMsaa4`.
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let ez_safe_stencil = stencil_face_allows_early_z_reject(stencil_face);
    let simple_replace_stencil = ez_safe_stencil
        && out_stencil_ref.is_none()
        && stencil_face.pass_op == sys::VK_STENCIL_OP_REPLACE;
    let simple_replace_bits = base_ref_u8 & wr_mask;
    let simple_keep_mask = !wr_mask;
    let eff_depth_cmp = if depth_test {
        depth_cmp
    } else {
        sys::VK_COMPARE_OP_ALWAYS
    };
    let eff_depth_write = depth_test && depth_write;
    if ez_safe_stencil && (hiz_reject || eff_depth_cmp == sys::VK_COMPARE_OP_NEVER) {
        let mut m = live_mask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let tlane = base_lane + lane;
            if tlane < 64 {
                sample_cov[tlane] = 0;
            }
        }
        return (
            DepthTileSummary {
                surviving_mask: 0,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }
    let (z_org, dz_dx, dz_dy) = tri.tile_z_plane(tile_px_x, tile_px_y);
    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut dirty = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;
    let mut m = live_mask;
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
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if !interior {
            if px < 0 || py < 0 || (px as u32) >= width || (py as u32) >= height {
                sample_cov[tlane] = 0;
                continue;
            }
        }
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let bit = 1u64 << tlane;
        let is_packed = (*packed & bit) != 0;
        let (z_center_raw, z_center_clamped) = if use_out_depth {
            let z = out_depth[lane];
            (z, z)
        } else {
            let cx = (qx as f32) + ((tlane & 1) as f32) + 0.5;
            let cy = (qy as f32) + (((tlane >> 1) & 1) as f32) + 0.5;
            let raw = TriangleSetup::eval_tile_depth_unclamped(z_org, dz_dx, dz_dy, cx, cy);
            (raw, raw.clamp(tri.z_clamp_min, tri.z_clamp_max))
        };
        let z_center = if is_d32 {
            z_center_clamped
        } else {
            d24_to_f32(quantize_d24(z_center_clamped))
        };

        // Fast path for depth-fail-preserving stencil writes (`compareOp == ALWAYS`,
        // `depthFailOp == KEEP`, e.g. SSAO entity mask / sky stencil): skip stencil on depth fail,
        // avoid unpacking packed pixels unless a sample actually writes!
        if ez_safe_stencil {
            if cov == 0xF && tri_flat_z && is_packed {
                let pass = if early_z_passed || eff_depth_cmp == sys::VK_COMPARE_OP_ALWAYS {
                    true
                } else {
                    let dst_z = if is_d32 {
                        f32::from_bits(tile.0[s0_idx])
                    } else {
                        d24_to_f32(tile.0[s0_idx])
                    };
                    depth_compare(eff_depth_cmp, z_center, dst_z)
                };
                if !pass {
                    sample_cov[tlane] = 0;
                    continue;
                }
                surviving |= 1u64 << lane;
                let ref_u8 = if let Some(sr) = out_stencil_ref {
                    (sr[lane] & 0xFF) as u8
                } else {
                    base_ref_u8
                };
                let dst_s = if is_d32 {
                    stencil_tile.as_deref().map_or(0, |st| st.0[s0_idx])
                } else {
                    (tile.0[s0_idx] >> 24) as u8
                };
                let new_s = if simple_replace_stencil {
                    (dst_s & simple_keep_mask) | simple_replace_bits
                } else {
                    let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
                    mask_stencil_write(dst_s, op_val, wr_mask)
                };
                let write_s = new_s != dst_s;
                if eff_depth_write || write_s {
                    if is_d32 {
                        if eff_depth_write {
                            tile.0[s0_idx] = z_center.to_bits();
                        }
                        if write_s {
                            if let Some(st) = stencil_tile.as_deref_mut() {
                                st.0[s0_idx] = new_s;
                            }
                        }
                    } else {
                        let d_bits = if eff_depth_write {
                            quantize_d24(z_center)
                        } else {
                            tile.0[s0_idx] & 0x00FF_FFFF
                        };
                        let s_bits = if write_s {
                            (new_s as u32) << 24
                        } else {
                            tile.0[s0_idx] & 0xFF00_0000
                        };
                        tile.0[s0_idx] = d_bits | s_bits;
                    }
                    dirty = true;
                    if eff_depth_write {
                        wrote_any = true;
                        accum_z_bounds(&mut z_min, &mut z_max, z_center);
                        write_cnt += 4;
                    }
                }
                continue;
            }
            let mut pass_cov = 0u8;
            let mut sample_z = [0.0f32; 4];
            let mut cm = cov;
            while cm != 0 {
                let s = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                let src_z_raw = if use_out_depth {
                    z_center_clamped
                } else {
                    (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max)
                };
                let src_z = if is_d32 {
                    src_z_raw
                } else {
                    d24_to_f32(quantize_d24(src_z_raw))
                };
                sample_z[s] = src_z;
                let pass = if early_z_passed || eff_depth_cmp == sys::VK_COMPARE_OP_ALWAYS {
                    true
                } else {
                    let idx = if is_packed { s0_idx } else { s0_idx + (s << 2) };
                    let dst_z = if is_d32 {
                        f32::from_bits(tile.0[idx])
                    } else {
                        d24_to_f32(tile.0[idx])
                    };
                    depth_compare(eff_depth_cmp, src_z, dst_z)
                };
                if pass {
                    pass_cov |= 1u8 << s;
                }
            }
            sample_cov[tlane] = pass_cov;
            if pass_cov == 0 {
                continue;
            }
            surviving |= 1u64 << lane;
            if is_packed && (eff_depth_write || wr_mask != 0) {
                tile.unpack_pixel(tlane);
                if let Some(st) = stencil_tile.as_deref_mut() {
                    st.unpack_pixel(tlane);
                }
                *packed &= !bit;
            }
            let ref_u8 = if let Some(sr) = out_stencil_ref {
                (sr[lane] & 0xFF) as u8
            } else {
                base_ref_u8
            };
            let mut wm = pass_cov;
            while wm != 0 {
                let s = wm.trailing_zeros() as usize;
                wm &= wm - 1;
                let idx = s0_idx + (s << 2);
                let sz = sample_z[s];
                let dst_s = if is_d32 {
                    stencil_tile.as_deref().map_or(0, |st| st.0[idx])
                } else {
                    (tile.0[idx] >> 24) as u8
                };
                let new_s = if simple_replace_stencil {
                    (dst_s & simple_keep_mask) | simple_replace_bits
                } else {
                    let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
                    mask_stencil_write(dst_s, op_val, wr_mask)
                };
                let write_s = new_s != dst_s;
                if eff_depth_write || write_s {
                    if is_d32 {
                        if eff_depth_write {
                            tile.0[idx] = sz.to_bits();
                        }
                        if write_s {
                            if let Some(st) = stencil_tile.as_deref_mut() {
                                st.0[idx] = new_s;
                            }
                        }
                    } else {
                        let v = tile.0[idx];
                        let d_bits = if eff_depth_write {
                            quantize_d24(sz)
                        } else {
                            v & 0x00FF_FFFF
                        };
                        let s_bits = if write_s {
                            (new_s as u32) << 24
                        } else {
                            v & 0xFF00_0000
                        };
                        tile.0[idx] = d_bits | s_bits;
                    }
                    dirty = true;
                    if eff_depth_write {
                        wrote_any = true;
                        accum_z_bounds(&mut z_min, &mut z_max, sz);
                        write_cnt += 1;
                    }
                }
            }
            continue;
        }

        if is_packed {
            tile.unpack_pixel(tlane);
            if let Some(st) = stencil_tile.as_deref_mut() {
                st.unpack_pixel(tlane);
            }
            *packed &= !bit;
        }
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let idx = s0_idx + (s << 2);
            let v = tile.0[idx];
            let (dst_z, dst_s) = if is_d32 {
                (
                    f32::from_bits(v),
                    stencil_tile.as_deref().map_or(0, |st| st.0[idx]),
                )
            } else {
                (d24_to_f32(v), (v >> 24) as u8)
            };
            if !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
                let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
                let masked = mask_stencil_write(dst_s, op_val, wr_mask);
                if masked != dst_s {
                    if is_d32 {
                        if let Some(st) = stencil_tile.as_deref_mut() {
                            st.0[idx] = masked;
                        }
                    } else {
                        tile.0[idx] = (v & 0x00FF_FFFF) | ((masked as u32) << 24);
                    }
                    dirty = true;
                }
                continue;
            }
            let src_z_raw = if use_out_depth {
                z_center_clamped
            } else {
                (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max)
            };
            let src_z = if is_d32 {
                src_z_raw
            } else {
                d24_to_f32(quantize_d24(src_z_raw))
            };
            let depth_pass = if depth_test {
                if early_z_passed {
                    true
                } else if hiz_reject {
                    false
                } else {
                    depth_compare(depth_cmp, src_z, dst_z)
                }
            } else {
                true
            };
            if !depth_pass {
                let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
                let masked = mask_stencil_write(dst_s, op_val, wr_mask);
                if masked != dst_s {
                    if is_d32 {
                        if let Some(st) = stencil_tile.as_deref_mut() {
                            st.0[idx] = masked;
                        }
                    } else {
                        tile.0[idx] = (v & 0x00FF_FFFF) | ((masked as u32) << 24);
                    }
                    dirty = true;
                }
                continue;
            }
            pass_cov |= 1u8 << s;
            let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
            let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
            let write_s = new_s != dst_s;
            if (depth_test && depth_write) || write_s {
                if is_d32 {
                    if depth_test && depth_write {
                        tile.0[idx] = src_z.to_bits();
                    }
                    if write_s {
                        if let Some(st) = stencil_tile.as_deref_mut() {
                            st.0[idx] = new_s;
                        }
                    }
                } else {
                    let d_bits = if depth_test && depth_write {
                        quantize_d24(src_z)
                    } else {
                        v & 0x00FF_FFFF
                    };
                    let s_bits = if write_s {
                        (new_s as u32) << 24
                    } else {
                        v & 0xFF00_0000
                    };
                    tile.0[idx] = d_bits | s_bits;
                }
                dirty = true;
                if depth_test && depth_write {
                    wrote_any = true;
                    accum_z_bounds(&mut z_min, &mut z_max, src_z);
                    write_cnt += 1;
                }
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
    }
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: wrote_any,
            written_z_min: z_min,
            written_z_max: z_max,
            written_depth_count: write_cnt,
        },
        dirty,
    )
}

/// Cached 4× MSAA stencil-only wave evaluation directly in L1 `TileMsaa4S8` (`VK_FORMAT_S8_UINT`,
/// 1 quarter / 256 B per 8×8 tile). Keeps uniform pixels packed (`*packed` bit = 1) on full-coverage
/// updates and on fail-KEEP rejections, and re-packs unpacked pixels when all 4 samples converge
/// (e.g., Skia stencil-and-cover `pass_op = ZERO`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_tile_msaa4_s8(
    tile: &mut TileMsaa4S8,
    packed: &mut u64,
    tile_px_x: i32,
    tile_px_y: i32,
    width: u32,
    height: u32,
    interior: bool,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> (DepthTileSummary, bool) {
    let base_lane = (quad_base as usize) * 4;
    if !stencil_test {
        let mut surviving = 0u64;
        let mut m = live_mask;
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
                    sample_cov[tlane] = 0;
                    continue;
                }
            }
            surviving |= 1u64 << lane;
        }
        return (
            DepthTileSummary {
                surviving_mask: surviving,
                wrote_any_depth: false,
                written_z_min: f32::INFINITY,
                written_z_max: f32::NEG_INFINITY,
                written_depth_count: 0,
            },
            false,
        );
    }

    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_op = stencil_face.compare_op;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let fail_op = stencil_face.fail_op;
    let pass_op = stencil_face.pass_op;

    let mut surviving = 0u64;
    let mut dirty = false;
    let mut m = live_mask;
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
                sample_cov[tlane] = 0;
                continue;
            }
        }
        let s0_idx = ((tlane >> 2) << 4) + (tlane & 3);
        let bit = 1u64 << tlane;
        let is_packed = (*packed & bit) != 0;
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };

        if is_packed {
            let dst_s = tile.0[s0_idx];
            if !stencil_compare(cmp_op, ref_u8, dst_s, cmp_mask) {
                sample_cov[tlane] = 0;
                if wr_mask != 0 && fail_op != sys::VK_STENCIL_OP_KEEP {
                    let op_val = apply_stencil_op(fail_op, dst_s, ref_u8);
                    let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                    if new_s != dst_s {
                        if cov == 0xF {
                            tile.0[s0_idx] = new_s;
                        } else {
                            tile.unpack_pixel(tlane);
                            *packed &= !bit;
                            let mut wm = cov;
                            while wm != 0 {
                                let s = wm.trailing_zeros() as usize;
                                wm &= wm - 1;
                                tile.0[s0_idx + (s << 2)] = new_s;
                            }
                        }
                        dirty = true;
                    }
                }
                continue;
            }
            surviving |= 1u64 << lane;
            if wr_mask != 0 && pass_op != sys::VK_STENCIL_OP_KEEP {
                let op_val = apply_stencil_op(pass_op, dst_s, ref_u8);
                let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                if new_s != dst_s {
                    if cov == 0xF {
                        tile.0[s0_idx] = new_s;
                    } else {
                        tile.unpack_pixel(tlane);
                        *packed &= !bit;
                        let mut wm = cov;
                        while wm != 0 {
                            let s = wm.trailing_zeros() as usize;
                            wm &= wm - 1;
                            tile.0[s0_idx + (s << 2)] = new_s;
                        }
                    }
                    dirty = true;
                }
            }
            continue;
        }

        // Unpacked pixel: test and update each covered sample independently.
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let idx = s0_idx + (s << 2);
            let dst_s = tile.0[idx];
            if !stencil_compare(cmp_op, ref_u8, dst_s, cmp_mask) {
                if wr_mask != 0 && fail_op != sys::VK_STENCIL_OP_KEEP {
                    let op_val = apply_stencil_op(fail_op, dst_s, ref_u8);
                    let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                    if new_s != dst_s {
                        tile.0[idx] = new_s;
                        dirty = true;
                    }
                }
                continue;
            }
            pass_cov |= 1u8 << s;
            if wr_mask != 0 && pass_op != sys::VK_STENCIL_OP_KEEP {
                let op_val = apply_stencil_op(pass_op, dst_s, ref_u8);
                let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                if new_s != dst_s {
                    tile.0[idx] = new_s;
                    dirty = true;
                }
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
        // Re-pack pixel if all 4 samples now agree (e.g. cover pass zeroing stencil back to 0).
        let v0 = tile.0[s0_idx];
        if tile.0[s0_idx + 4] == v0 && tile.0[s0_idx + 8] == v0 && tile.0[s0_idx + 12] == v0 {
            *packed |= bit;
        }
    }
    (
        DepthTileSummary {
            surviving_mask: surviving,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        },
        dirty,
    )
}

/// Generic 4× MSAA Depth/Stencil evaluation for non-cached formats (`D16`, `D16_S8`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ds_wave_attachment_msaa4_generic(
    att: &ActiveAttachment,
    tile_px_x: i32,
    tile_px_y: i32,
    quad_base: u32,
    live_mask: u64,
    sample_cov: &mut [u8; 64],
    out_depth: &[f32; 64],
    out_stencil_ref: Option<&[u32; 64]>,
    use_out_depth: bool,
    tri: &TriangleSetup,
    samples: &SampleLocations,
    early_z_passed: bool,
    hiz_reject: bool,
    depth_test: bool,
    depth_write: bool,
    depth_cmp: sys::VkCompareOp,
    stencil_test: bool,
    stencil_face: &StencilFaceState,
) -> DepthTileSummary {
    if att.ptr.is_null() {
        return DepthTileSummary {
            surviving_mask: live_mask,
            wrote_any_depth: false,
            written_z_min: f32::INFINITY,
            written_z_max: f32::NEG_INFINITY,
            written_depth_count: 0,
        };
    }
    let has_d = format_has_depth(att.format);
    let has_s = format_has_stencil(att.format);
    let do_stencil = stencil_test && has_s;
    let do_depth = depth_test && has_d;
    let base_ref_u8 = (stencil_face.reference & 0xFF) as u8;
    let cmp_mask = (stencil_face.compare_mask & 0xFF) as u8;
    let wr_mask = (stencil_face.write_mask & 0xFF) as u8;
    let (dz_s, _) = if use_out_depth {
        ([0.0f32; 4], true)
    } else {
        sample_depth_deltas(tri, samples)
    };
    let base_lane = (quad_base as usize) * 4;
    let max_samples = att.samples.clamp(1, 4) as usize;
    let sample_mask_max = (1u8 << max_samples) - 1;

    let (z_org, dz_dx, dz_dy) = tri.tile_z_plane(tile_px_x, tile_px_y);
    let mut surviving = 0u64;
    let mut wrote_any = false;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut write_cnt = 0u32;
    let mut m = live_mask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let tlane = base_lane + lane;
        if tlane >= 64 {
            continue;
        }
        let cov = sample_cov[tlane] & sample_mask_max;
        if cov == 0 {
            continue;
        }
        let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
        let px = tile_px_x + (qx as i32) + ((tlane & 1) as i32);
        let py = tile_px_y + (qy as i32) + (((tlane >> 1) & 1) as i32);
        if px < 0 || py < 0 || (px as u32) >= att.width || (py as u32) >= att.height {
            continue;
        }
        let ux = px as u32;
        let uy = py as u32;
        let ref_u8 = if let Some(sr) = out_stencil_ref {
            (sr[lane] & 0xFF) as u8
        } else {
            base_ref_u8
        };
        let (z_center_raw, z_center_clamped) = if use_out_depth {
            let z = out_depth[lane];
            (z, z)
        } else {
            let cx = (qx as f32) + ((tlane & 1) as f32) + 0.5;
            let cy = (qy as f32) + (((tlane >> 1) & 1) as f32) + 0.5;
            let raw = TriangleSetup::eval_tile_depth_unclamped(z_org, dz_dx, dz_dy, cx, cy);
            (raw, raw.clamp(tri.z_clamp_min, tri.z_clamp_max))
        };
        let mut pass_cov = 0u8;
        let mut cm = cov;
        while cm != 0 {
            let s = cm.trailing_zeros() as usize;
            cm &= cm - 1;
            let (dst_z, dst_s) = read_depth_stencil_sample(att, ux, uy, s);
            if do_stencil && !stencil_compare(stencil_face.compare_op, ref_u8, dst_s, cmp_mask) {
                let op_val = apply_stencil_op(stencil_face.fail_op, dst_s, ref_u8);
                let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                if new_s != dst_s {
                    write_depth_stencil_sample(att, ux, uy, s, false, 0.0, true, new_s);
                }
                continue;
            }
            let src_z_raw = if use_out_depth {
                z_center_clamped
            } else {
                (z_center_raw + dz_s[s]).clamp(tri.z_clamp_min, tri.z_clamp_max)
            };
            let src_z = quantize_depth_for_format(att.format, src_z_raw);
            let depth_pass = if do_depth {
                if early_z_passed {
                    true
                } else if hiz_reject {
                    false
                } else {
                    depth_compare(depth_cmp, src_z, dst_z)
                }
            } else {
                true
            };
            if !depth_pass {
                if do_stencil {
                    let op_val = apply_stencil_op(stencil_face.depth_fail_op, dst_s, ref_u8);
                    let new_s = mask_stencil_write(dst_s, op_val, wr_mask);
                    if new_s != dst_s {
                        write_depth_stencil_sample(att, ux, uy, s, false, 0.0, true, new_s);
                    }
                }
                continue;
            }
            pass_cov |= 1u8 << s;
            let write_d = do_depth && depth_write;
            let (write_s, new_s) = if do_stencil {
                let op_val = apply_stencil_op(stencil_face.pass_op, dst_s, ref_u8);
                let ns = mask_stencil_write(dst_s, op_val, wr_mask);
                (ns != dst_s, ns)
            } else {
                (false, dst_s)
            };
            if write_d || write_s {
                write_depth_stencil_sample(att, ux, uy, s, write_d, src_z, write_s, new_s);
                if write_d {
                    wrote_any = true;
                    accum_z_bounds(&mut z_min, &mut z_max, src_z);
                    write_cnt += 1;
                }
            }
        }
        sample_cov[tlane] = pass_cov;
        if pass_cov != 0 {
            surviving |= 1u64 << lane;
        }
    }
    DepthTileSummary {
        surviving_mask: surviving,
        wrote_any_depth: wrote_any,
        written_z_min: z_min,
        written_z_max: z_max,
        written_depth_count: write_cnt,
    }
}

#[inline(always)]
unsafe fn load_u32_vec<S: Simd>(simd: S, p: *const u8, off: usize, wb: usize) -> S::u32s {
    S::u8s::from_slice(simd, core::slice::from_raw_parts(p.add(off), wb)).bitcast::<S::u32s>()
}

#[inline(always)]
unsafe fn store_u32_vec<S: Simd>(_simd: S, v: S::u32s, d: *mut u8, off: usize, wb: usize) {
    v.bitcast::<S::u8s>()
        .store_slice(core::slice::from_raw_parts_mut(d.add(off), wb));
}

/// Canonicalize any NaN lane (including signaling NaNs) to a quiet NaN while leaving all
/// non-NaN lanes (`±0.0`, `±Inf`, finite, subnormal) bit-for-bit unchanged.
///
/// AVX-512 `VRANGEPS` (`_mm512_range_ps`) and AArch64 NEON `FMINNM`/`FMAXNM` follow IEEE
/// 754-2008 `minNum`/`maxNum`, which return `qNaN` when either input is an `sNaN` rather than
/// selecting the other finite operand. Quieting NaNs first ensures a 4-sample `MIN`/`MAX`
/// reduction never drops a valid sample when another sample carries an `sNaN` bit pattern.
#[inline(always)]
fn quiet_nan_vec<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let qnan = S::f32s::splat(simd, f32::NAN);
    x.simd_eq(x).select(x, qnan)
}

#[inline(always)]
fn f32_min_ignore_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        a.min(b)
    }
}

#[inline(always)]
fn f32_max_ignore_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        a.max(b)
    }
}

#[inline(always)]
fn resolve_d24_depth_vec<S: Simd, const D_MODE: u32>(
    simd: S,
    v0: S::u32s,
    v1: S::u32s,
    v2: S::u32s,
    v3: S::u32s,
    dm: S::u32s,
) -> S::u32s {
    let a = v0 & dm;
    if D_MODE == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
        return a;
    }
    let b = v1 & dm;
    let c = v2 & dm;
    let e = v3 & dm;
    match D_MODE {
        sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
            // Exact integer round-ties-even for 4-sample sum / 4 (matching scalar f64 round_ties_even):
            // `(s + 1 + ((s >> 2) & 1)) >> 2` rounds halves `.5` to even without float conversion.
            let one = S::u32s::splat(simd, 1);
            let s = (a + b) + (c + e);
            (s + one + ((s >> 2) & one)) >> 2
        }
        sys::VK_RESOLVE_MODE_MIN_BIT => a.min(b).min(c).min(e),
        sys::VK_RESOLVE_MODE_MAX_BIT => a.max(b).max(c).max(e),
        _ => a,
    }
}

#[inline(always)]
fn resolve_d24_depth_scalar<const D_MODE: u32>(v0: u32, v1: u32, v2: u32, v3: u32) -> u32 {
    const DM: u32 = 0x00FF_FFFF;
    let a = v0 & DM;
    if D_MODE == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
        return a;
    }
    let b = v1 & DM;
    let c = v2 & DM;
    let e = v3 & DM;
    match D_MODE {
        sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
            let s = a + b + c + e;
            (s + 1 + ((s >> 2) & 1)) >> 2
        }
        sys::VK_RESOLVE_MODE_MIN_BIT => a.min(b).min(c).min(e),
        sys::VK_RESOLVE_MODE_MAX_BIT => a.max(b).max(c).max(e),
        _ => a,
    }
}

/// Resolve the upper 8-bit stencil lane in-place (`[31:24]`), avoiding redundant `>> 24` / `<< 24`
/// shifts since unsigned comparison on `s << 24` is order-preserving.
#[inline(always)]
fn resolve_s8_hi_vec<S: Simd, const S_MODE: u32>(
    v0: S::u32s,
    v1: S::u32s,
    v2: S::u32s,
    v3: S::u32s,
    smask: S::u32s,
) -> S::u32s {
    let a = v0 & smask;
    if S_MODE == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
        return a;
    }
    let b = v1 & smask;
    let c = v2 & smask;
    let e = v3 & smask;
    match S_MODE {
        sys::VK_RESOLVE_MODE_MIN_BIT => a.min(b).min(c).min(e),
        sys::VK_RESOLVE_MODE_MAX_BIT => a.max(b).max(c).max(e),
        _ => a,
    }
}

#[inline(always)]
fn resolve_s8_hi_scalar<const S_MODE: u32>(v0: u32, v1: u32, v2: u32, v3: u32) -> u32 {
    const SM: u32 = 0xFF00_0000;
    let a = v0 & SM;
    if S_MODE == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
        return a;
    }
    let b = v1 & SM;
    let c = v2 & SM;
    let e = v3 & SM;
    match S_MODE {
        sys::VK_RESOLVE_MODE_MIN_BIT => a.min(b).min(c).min(e),
        sys::VK_RESOLVE_MODE_MAX_BIT => a.max(b).max(c).max(e),
        _ => a,
    }
}

#[inline(always)]
unsafe fn resolve_d32f_row_mode<S: Simd, const D_MODE: u32>(
    simd: S,
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    count: usize,
) {
    let w = S::u32s::LEN;
    let wb = w * 4;
    let mut i = 0usize;
    while i + w <= count {
        let off = i * 4;
        let d0 = load_u32_vec(simd, s0, off, wb).bitcast::<S::f32s>();
        let d1 = load_u32_vec(simd, s1, off, wb).bitcast::<S::f32s>();
        let d2 = load_u32_vec(simd, s2, off, wb).bitcast::<S::f32s>();
        let d3 = load_u32_vec(simd, s3, off, wb).bitcast::<S::f32s>();
        let od = match D_MODE {
            sys::VK_RESOLVE_MODE_AVERAGE_BIT => ((d0 + d1) + d2 + d3) * 0.25,
            sys::VK_RESOLVE_MODE_MIN_BIT => {
                let q0 = quiet_nan_vec(simd, d0);
                let q1 = quiet_nan_vec(simd, d1);
                let q2 = quiet_nan_vec(simd, d2);
                let q3 = quiet_nan_vec(simd, d3);
                q0.min_precise(q1).min_precise(q2).min_precise(q3)
            }
            sys::VK_RESOLVE_MODE_MAX_BIT => {
                let q0 = quiet_nan_vec(simd, d0);
                let q1 = quiet_nan_vec(simd, d1);
                let q2 = quiet_nan_vec(simd, d2);
                let q3 = quiet_nan_vec(simd, d3);
                q0.max_precise(q1).max_precise(q2).max_precise(q3)
            }
            _ => d0,
        };
        store_u32_vec(simd, od.bitcast::<S::u32s>(), d, off, wb);
        i += w;
    }
    while i < count {
        let off = i * 4;
        let d0 = f32::from_bits((s0.add(off) as *const u32).read_unaligned());
        let d1 = f32::from_bits((s1.add(off) as *const u32).read_unaligned());
        let d2 = f32::from_bits((s2.add(off) as *const u32).read_unaligned());
        let d3 = f32::from_bits((s3.add(off) as *const u32).read_unaligned());
        let od = match D_MODE {
            sys::VK_RESOLVE_MODE_AVERAGE_BIT => ((d0 + d1) + d2 + d3) * 0.25,
            sys::VK_RESOLVE_MODE_MIN_BIT => {
                let r = f32_min_ignore_nan(f32_min_ignore_nan(f32_min_ignore_nan(d0, d1), d2), d3);
                if r.is_nan() {
                    f32::NAN
                } else {
                    r
                }
            }
            sys::VK_RESOLVE_MODE_MAX_BIT => {
                let r = f32_max_ignore_nan(f32_max_ignore_nan(f32_max_ignore_nan(d0, d1), d2), d3);
                if r.is_nan() {
                    f32::NAN
                } else {
                    r
                }
            }
            _ => d0,
        };
        (d.add(off) as *mut u32).write_unaligned(od.to_bits());
        i += 1;
    }
}

/// `VK_FORMAT_X8_D24_UNORM_PACK32`: zeroes the unused upper byte (matching
/// `write_depth_stencil_sample`) and skips destination loads.
#[inline(always)]
unsafe fn resolve_x8d24_row_mode<S: Simd, const D_MODE: u32>(
    simd: S,
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    count: usize,
) {
    let dm = S::u32s::splat(simd, 0x00FF_FFFF);
    let w = S::u32s::LEN;
    let wb = w * 4;
    let mut i = 0usize;
    if D_MODE == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
        while i + w <= count {
            let off = i * 4;
            let v0 = load_u32_vec(simd, s0, off, wb);
            store_u32_vec(simd, v0 & dm, d, off, wb);
            i += w;
        }
        while i < count {
            let off = i * 4;
            let v0 = (s0.add(off) as *const u32).read_unaligned();
            (d.add(off) as *mut u32).write_unaligned(v0 & 0x00FF_FFFF);
            i += 1;
        }
        return;
    }
    while i + w <= count {
        let off = i * 4;
        let v0 = load_u32_vec(simd, s0, off, wb);
        let v1 = load_u32_vec(simd, s1, off, wb);
        let v2 = load_u32_vec(simd, s2, off, wb);
        let v3 = load_u32_vec(simd, s3, off, wb);
        let od = resolve_d24_depth_vec::<S, D_MODE>(simd, v0, v1, v2, v3, dm);
        store_u32_vec(simd, od, d, off, wb);
        i += w;
    }
    while i < count {
        let off = i * 4;
        let v0 = (s0.add(off) as *const u32).read_unaligned();
        let v1 = (s1.add(off) as *const u32).read_unaligned();
        let v2 = (s2.add(off) as *const u32).read_unaligned();
        let v3 = (s3.add(off) as *const u32).read_unaligned();
        (d.add(off) as *mut u32)
            .write_unaligned(resolve_d24_depth_scalar::<D_MODE>(v0, v1, v2, v3));
        i += 1;
    }
}

/// `VK_FORMAT_D24_UNORM_S8_UINT` depth-only resolve: preserves destination stencil `[31:24]`.
#[inline(always)]
unsafe fn resolve_d24s8_depth_only<S: Simd, const D_MODE: u32>(
    simd: S,
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    count: usize,
) {
    let dm = S::u32s::splat(simd, 0x00FF_FFFF);
    let smask = S::u32s::splat(simd, 0xFF00_0000);
    let w = S::u32s::LEN;
    let wb = w * 4;
    let mut i = 0usize;
    if D_MODE == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
        while i + w <= count {
            let off = i * 4;
            let v0 = load_u32_vec(simd, s0, off, wb);
            let cur = load_u32_vec(simd, d, off, wb);
            store_u32_vec(simd, (v0 & dm) | (cur & smask), d, off, wb);
            i += w;
        }
        while i < count {
            let off = i * 4;
            let v0 = (s0.add(off) as *const u32).read_unaligned();
            let cur = (d.add(off) as *const u32).read_unaligned();
            (d.add(off) as *mut u32).write_unaligned((v0 & 0x00FF_FFFF) | (cur & 0xFF00_0000));
            i += 1;
        }
        return;
    }
    while i + w <= count {
        let off = i * 4;
        let v0 = load_u32_vec(simd, s0, off, wb);
        let v1 = load_u32_vec(simd, s1, off, wb);
        let v2 = load_u32_vec(simd, s2, off, wb);
        let v3 = load_u32_vec(simd, s3, off, wb);
        let cur = load_u32_vec(simd, d, off, wb);
        let od = resolve_d24_depth_vec::<S, D_MODE>(simd, v0, v1, v2, v3, dm);
        store_u32_vec(simd, od | (cur & smask), d, off, wb);
        i += w;
    }
    while i < count {
        let off = i * 4;
        let v0 = (s0.add(off) as *const u32).read_unaligned();
        let v1 = (s1.add(off) as *const u32).read_unaligned();
        let v2 = (s2.add(off) as *const u32).read_unaligned();
        let v3 = (s3.add(off) as *const u32).read_unaligned();
        let cur = (d.add(off) as *const u32).read_unaligned();
        let od = resolve_d24_depth_scalar::<D_MODE>(v0, v1, v2, v3);
        (d.add(off) as *mut u32).write_unaligned(od | (cur & 0xFF00_0000));
        i += 1;
    }
}

/// `VK_FORMAT_D24_UNORM_S8_UINT` stencil-only resolve: preserves destination depth `[23:0]`.
#[inline(always)]
unsafe fn resolve_d24s8_stencil_only<S: Simd, const S_MODE: u32>(
    simd: S,
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    count: usize,
) {
    let dm = S::u32s::splat(simd, 0x00FF_FFFF);
    let smask = S::u32s::splat(simd, 0xFF00_0000);
    let w = S::u32s::LEN;
    let wb = w * 4;
    let mut i = 0usize;
    if S_MODE == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
        while i + w <= count {
            let off = i * 4;
            let v0 = load_u32_vec(simd, s0, off, wb);
            let cur = load_u32_vec(simd, d, off, wb);
            store_u32_vec(simd, (cur & dm) | (v0 & smask), d, off, wb);
            i += w;
        }
        while i < count {
            let off = i * 4;
            let v0 = (s0.add(off) as *const u32).read_unaligned();
            let cur = (d.add(off) as *const u32).read_unaligned();
            (d.add(off) as *mut u32).write_unaligned((cur & 0x00FF_FFFF) | (v0 & 0xFF00_0000));
            i += 1;
        }
        return;
    }
    while i + w <= count {
        let off = i * 4;
        let v0 = load_u32_vec(simd, s0, off, wb);
        let v1 = load_u32_vec(simd, s1, off, wb);
        let v2 = load_u32_vec(simd, s2, off, wb);
        let v3 = load_u32_vec(simd, s3, off, wb);
        let cur = load_u32_vec(simd, d, off, wb);
        let os = resolve_s8_hi_vec::<S, S_MODE>(v0, v1, v2, v3, smask);
        store_u32_vec(simd, (cur & dm) | os, d, off, wb);
        i += w;
    }
    while i < count {
        let off = i * 4;
        let v0 = (s0.add(off) as *const u32).read_unaligned();
        let v1 = (s1.add(off) as *const u32).read_unaligned();
        let v2 = (s2.add(off) as *const u32).read_unaligned();
        let v3 = (s3.add(off) as *const u32).read_unaligned();
        let cur = (d.add(off) as *const u32).read_unaligned();
        let os = resolve_s8_hi_scalar::<S_MODE>(v0, v1, v2, v3);
        (d.add(off) as *mut u32).write_unaligned((cur & 0x00FF_FFFF) | os);
        i += 1;
    }
}

/// `VK_FORMAT_D24_UNORM_S8_UINT` full depth+stencil resolve: overwrites all 32 bits (no dst load).
#[inline(always)]
unsafe fn resolve_d24s8_both<S: Simd, const D_MODE: u32, const S_MODE: u32>(
    simd: S,
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    count: usize,
) {
    let dm = S::u32s::splat(simd, 0x00FF_FFFF);
    let smask = S::u32s::splat(simd, 0xFF00_0000);
    let w = S::u32s::LEN;
    let wb = w * 4;
    let mut i = 0usize;
    while i + w <= count {
        let off = i * 4;
        let v0 = load_u32_vec(simd, s0, off, wb);
        let v1 = load_u32_vec(simd, s1, off, wb);
        let v2 = load_u32_vec(simd, s2, off, wb);
        let v3 = load_u32_vec(simd, s3, off, wb);
        let od = resolve_d24_depth_vec::<S, D_MODE>(simd, v0, v1, v2, v3, dm);
        let os = resolve_s8_hi_vec::<S, S_MODE>(v0, v1, v2, v3, smask);
        store_u32_vec(simd, od | os, d, off, wb);
        i += w;
    }
    while i < count {
        let off = i * 4;
        let v0 = (s0.add(off) as *const u32).read_unaligned();
        let v1 = (s1.add(off) as *const u32).read_unaligned();
        let v2 = (s2.add(off) as *const u32).read_unaligned();
        let v3 = (s3.add(off) as *const u32).read_unaligned();
        let od = resolve_d24_depth_scalar::<D_MODE>(v0, v1, v2, v3);
        let os = resolve_s8_hi_scalar::<S_MODE>(v0, v1, v2, v3);
        (d.add(off) as *mut u32).write_unaligned(od | os);
        i += 1;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn resolve_d24s8_both_dispatch_d<S: Simd, const S_MODE: u32>(
    simd: S,
    depth_mode: sys::VkResolveModeFlagBits,
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    count: usize,
) {
    match depth_mode {
        sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
            resolve_d24s8_both::<S, { sys::VK_RESOLVE_MODE_AVERAGE_BIT }, S_MODE>(
                simd, s0, s1, s2, s3, d, count,
            );
        }
        sys::VK_RESOLVE_MODE_MIN_BIT => {
            resolve_d24s8_both::<S, { sys::VK_RESOLVE_MODE_MIN_BIT }, S_MODE>(
                simd, s0, s1, s2, s3, d, count,
            );
        }
        sys::VK_RESOLVE_MODE_MAX_BIT => {
            resolve_d24s8_both::<S, { sys::VK_RESOLVE_MODE_MAX_BIT }, S_MODE>(
                simd, s0, s1, s2, s3, d, count,
            );
        }
        _ => {
            resolve_d24s8_both::<S, { sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT }, S_MODE>(
                simd, s0, s1, s2, s3, d, count,
            );
        }
    }
}

// Fast row-wise depth/stencil resolve for the common same-format 4x MSAA cases.
// D32 depth keeps the scalar f32 operation order; D24 depth/stencil resolve in
// exact integer space instead of round-tripping through f32/f64 per sample.
// Format and resolve-mode dispatch are hoisted outside the inner SIMD loops.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn resolve_ds_row_simd<S: Simd>(
    simd: S,
    format: sys::VkFormat,
    depth_mode: sys::VkResolveModeFlagBits,
    stencil_mode: sys::VkResolveModeFlagBits,
    do_d: bool,
    do_s: bool,
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    d: *mut u8,
    count: usize,
) {
    if format == sys::VK_FORMAT_D32_SFLOAT {
        match depth_mode {
            sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
                resolve_d32f_row_mode::<S, { sys::VK_RESOLVE_MODE_AVERAGE_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            sys::VK_RESOLVE_MODE_MIN_BIT => {
                resolve_d32f_row_mode::<S, { sys::VK_RESOLVE_MODE_MIN_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            sys::VK_RESOLVE_MODE_MAX_BIT => {
                resolve_d32f_row_mode::<S, { sys::VK_RESOLVE_MODE_MAX_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            _ => {
                resolve_d32f_row_mode::<S, { sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
        }
        return;
    }

    if format == sys::VK_FORMAT_X8_D24_UNORM_PACK32 {
        match depth_mode {
            sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
                resolve_x8d24_row_mode::<S, { sys::VK_RESOLVE_MODE_AVERAGE_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            sys::VK_RESOLVE_MODE_MIN_BIT => {
                resolve_x8d24_row_mode::<S, { sys::VK_RESOLVE_MODE_MIN_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            sys::VK_RESOLVE_MODE_MAX_BIT => {
                resolve_x8d24_row_mode::<S, { sys::VK_RESOLVE_MODE_MAX_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            _ => {
                resolve_x8d24_row_mode::<S, { sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
        }
        return;
    }

    // VK_FORMAT_D24_UNORM_S8_UINT
    if do_d && do_s {
        match stencil_mode {
            sys::VK_RESOLVE_MODE_MIN_BIT => {
                resolve_d24s8_both_dispatch_d::<S, { sys::VK_RESOLVE_MODE_MIN_BIT }>(
                    simd, depth_mode, s0, s1, s2, s3, d, count,
                );
            }
            sys::VK_RESOLVE_MODE_MAX_BIT => {
                resolve_d24s8_both_dispatch_d::<S, { sys::VK_RESOLVE_MODE_MAX_BIT }>(
                    simd, depth_mode, s0, s1, s2, s3, d, count,
                );
            }
            _ => {
                resolve_d24s8_both_dispatch_d::<S, { sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT }>(
                    simd, depth_mode, s0, s1, s2, s3, d, count,
                );
            }
        }
    } else if do_d {
        match depth_mode {
            sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
                resolve_d24s8_depth_only::<S, { sys::VK_RESOLVE_MODE_AVERAGE_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            sys::VK_RESOLVE_MODE_MIN_BIT => {
                resolve_d24s8_depth_only::<S, { sys::VK_RESOLVE_MODE_MIN_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            sys::VK_RESOLVE_MODE_MAX_BIT => {
                resolve_d24s8_depth_only::<S, { sys::VK_RESOLVE_MODE_MAX_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            _ => {
                resolve_d24s8_depth_only::<S, { sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
        }
    } else {
        match stencil_mode {
            sys::VK_RESOLVE_MODE_MIN_BIT => {
                resolve_d24s8_stencil_only::<S, { sys::VK_RESOLVE_MODE_MIN_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            sys::VK_RESOLVE_MODE_MAX_BIT => {
                resolve_d24s8_stencil_only::<S, { sys::VK_RESOLVE_MODE_MAX_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
            _ => {
                resolve_d24s8_stencil_only::<S, { sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT }>(
                    simd, s0, s1, s2, s3, d, count,
                );
            }
        }
    }
}

crate::define_simd_dispatch! {
    #[allow(clippy::too_many_arguments)]
    unsafe fn resolve_ds_row_fast(
        format: sys::VkFormat,
        depth_mode: sys::VkResolveModeFlagBits,
        stencil_mode: sys::VkResolveModeFlagBits,
        do_d: bool,
        do_s: bool,
        s0: *const u8,
        s1: *const u8,
        s2: *const u8,
        s3: *const u8,
        d: *mut u8,
        count: usize,
    ) => resolve_ds_row_simd
}

/// Returns `true` when `(src, dst, depth_mode, stencil_mode)` can take the 32bpp SIMD /
/// tile-aware fast-clear MSAA4 resolve path.
#[inline(always)]
pub(super) fn ds_resolve_uses_simd_fast_path(
    src: &ActiveAttachment,
    dst: &ActiveAttachment,
    depth_mode: sys::VkResolveModeFlagBits,
    stencil_mode: sys::VkResolveModeFlagBits,
) -> bool {
    let fast_format = matches!(
        src.format,
        sys::VK_FORMAT_D32_SFLOAT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_X8_D24_UNORM_PACK32
    );
    let depth_mode_ok = matches!(
        depth_mode,
        sys::VK_RESOLVE_MODE_NONE
            | sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
            | sys::VK_RESOLVE_MODE_AVERAGE_BIT
            | sys::VK_RESOLVE_MODE_MIN_BIT
            | sys::VK_RESOLVE_MODE_MAX_BIT
    );
    let stencil_mode_ok = matches!(
        stencil_mode,
        sys::VK_RESOLVE_MODE_NONE
            | sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
            | sys::VK_RESOLVE_MODE_MIN_BIT
            | sys::VK_RESOLVE_MODE_MAX_BIT
    );
    fast_format
        && src.format == dst.format
        && src.samples == 4
        && src.sample_stride > 0
        && src.bpp == 4
        && dst.bpp == 4
        && depth_mode_ok
        && stencil_mode_ok
}

/// Fill a rectangular run `[x_lo, x_lo + rw) × [y_lo, y_hi)` in a 32bpp destination attachment
/// with a fast-cleared depth/stencil word (zero MSAA reads, unaligned-safe).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_ds_clear_run_32(
    dst: &ActiveAttachment,
    format: sys::VkFormat,
    do_d: bool,
    do_s: bool,
    x_lo: usize,
    y_lo: i32,
    y_hi: i32,
    rw: usize,
    clear_word: u32,
) {
    let dst_stride = dst.row_stride as usize;
    if format == sys::VK_FORMAT_D24_UNORM_S8_UINT && !(do_d && do_s) {
        let (keep_mask, clear_bits) = if do_d {
            (0xFF00_0000u32, clear_word & 0x00FF_FFFF)
        } else {
            (0x00FF_FFFFu32, clear_word & 0xFF00_0000)
        };
        for py in y_lo..y_hi {
            let d_row = dst.ptr.add((py as usize) * dst_stride + x_lo * 4);
            for i in 0..rw {
                let p = d_row.add(i * 4) as *mut u32;
                let cur = p.read_unaligned();
                p.write_unaligned((cur & keep_mask) | clear_bits);
            }
        }
        return;
    }
    let word = if format == sys::VK_FORMAT_X8_D24_UNORM_PACK32 {
        clear_word & 0x00FF_FFFF
    } else {
        clear_word
    };
    let pair = (word as u64) | ((word as u64) << 32);
    let pairs = rw >> 1;
    let rem = rw & 1;
    for py in y_lo..y_hi {
        let d_row = dst.ptr.add((py as usize) * dst_stride + x_lo * 4);
        let d64 = d_row as *mut u64;
        for i in 0..pairs {
            d64.add(i).write_unaligned(pair);
        }
        if rem != 0 {
            (d64.add(pairs) as *mut u32).write_unaligned(word);
        }
    }
}

/// Resolve a rectangular 32bpp 4× MSAA region `[x_lo, x_lo + count) × [y_lo, y_hi)` using direct
/// plane-0 row copies for full-word `SAMPLE_ZERO` resolves and SIMD rows for all other modes.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn resolve_ds_rect_fast(
    src: &ActiveAttachment,
    dst: &ActiveAttachment,
    depth_mode: sys::VkResolveModeFlagBits,
    stencil_mode: sys::VkResolveModeFlagBits,
    do_d: bool,
    do_s: bool,
    x_lo: usize,
    y_lo: i32,
    y_hi: i32,
    count: usize,
) {
    let direct_copy = (src.format == sys::VK_FORMAT_D32_SFLOAT
        && depth_mode == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT)
        || (src.format == sys::VK_FORMAT_D24_UNORM_S8_UINT
            && do_d
            && do_s
            && depth_mode == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
            && stencil_mode == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT);
    let src_stride = src.row_stride as usize;
    let dst_stride = dst.row_stride as usize;
    if direct_copy {
        let bytes = count * 4;
        for py in y_lo..y_hi {
            let s_off = (py as usize) * src_stride + x_lo * 4;
            let d_off = (py as usize) * dst_stride + x_lo * 4;
            core::ptr::copy_nonoverlapping(src.ptr.add(s_off), dst.ptr.add(d_off), bytes);
        }
        return;
    }
    let ss = src.sample_stride as usize;
    for py in y_lo..y_hi {
        let s_off = (py as usize) * src_stride + x_lo * 4;
        let d_off = (py as usize) * dst_stride + x_lo * 4;
        resolve_ds_row_fast(
            src.format,
            depth_mode,
            stencil_mode,
            do_d,
            do_s,
            src.ptr.add(s_off),
            src.ptr.add(ss + s_off),
            src.ptr.add(ss * 2 + s_off),
            src.ptr.add(ss * 3 + s_off),
            dst.ptr.add(d_off),
            count,
        );
    }
}

/// Resolve a 4× MSAA depth/stencil attachment (`src`) into a 1× depth/stencil attachment (`dst`)
/// over `area`, supporting independent Vulkan 1.2 depth & stencil resolve modes
/// (`SAMPLE_ZERO`, `AVERAGE`, `MIN`, `MAX`, `NONE`).
pub unsafe fn resolve_depth_stencil_attachment_msaa4(
    src: &ActiveAttachment,
    dst: &ActiveAttachment,
    area: PixelRect,
    depth_mode: sys::VkResolveModeFlagBits,
    stencil_mode: sys::VkResolveModeFlagBits,
    fast_clear: Option<&FastClearPlane>,
) {
    if src.ptr.is_null() || dst.ptr.is_null() {
        return;
    }
    let do_d = depth_mode != sys::VK_RESOLVE_MODE_NONE
        && format_has_depth(src.format)
        && format_has_depth(dst.format);
    let do_s = stencil_mode != sys::VK_RESOLVE_MODE_NONE
        && format_has_stencil(src.format)
        && format_has_stencil(dst.format);
    if !do_d && !do_s {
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
    let n_samples = src.samples.clamp(1, 4) as usize;
    // Fast 32bpp SIMD + tile-aware fast-clear resolve path (same format, 4 samples, 4 bpp).
    if ds_resolve_uses_simd_fast_path(src, dst, depth_mode, stencil_mode) {
        if let Some(fc) = fast_clear.filter(|fc| fc.matches_attachment(src)) {
            let (tx0, ty0, tx1, ty1) = bounds.tile_bounds();
            for ty in ty0..ty1 {
                let tile_y0 = ty * 8;
                let y_lo = tile_y0.max(bounds.min_y);
                let y_hi = (tile_y0 + 8).min(bounds.max_y);
                let mut tx = tx0;
                while tx < tx1 {
                    if let Some((clear_word, _)) = fc.lookup_tile_ds(tx as u32, ty as u32, src) {
                        let run_tx0 = tx;
                        tx += 1;
                        while tx < tx1 && fc.lookup_tile_ds(tx as u32, ty as u32, src).is_some() {
                            tx += 1;
                        }
                        let x_lo = (run_tx0 * 8).max(bounds.min_x);
                        let x_hi = (tx * 8).min(bounds.max_x);
                        let rw = (x_hi - x_lo) as usize;
                        if rw > 0 {
                            fill_ds_clear_run_32(
                                dst,
                                src.format,
                                do_d,
                                do_s,
                                x_lo as usize,
                                y_lo,
                                y_hi,
                                rw,
                                clear_word,
                            );
                        }
                    } else {
                        let run_tx0 = tx;
                        tx += 1;
                        while tx < tx1 && fc.lookup_tile_ds(tx as u32, ty as u32, src).is_none() {
                            tx += 1;
                        }
                        let x_lo = (run_tx0 * 8).max(bounds.min_x);
                        let x_hi = (tx * 8).min(bounds.max_x);
                        let rw = (x_hi - x_lo) as usize;
                        if rw > 0 {
                            resolve_ds_rect_fast(
                                src,
                                dst,
                                depth_mode,
                                stencil_mode,
                                do_d,
                                do_s,
                                x_lo as usize,
                                y_lo,
                                y_hi,
                                rw,
                            );
                        }
                    }
                }
            }
        } else {
            resolve_ds_rect_fast(
                src,
                dst,
                depth_mode,
                stencil_mode,
                do_d,
                do_s,
                bounds.min_x as usize,
                bounds.min_y,
                bounds.max_y,
                (bounds.max_x - bounds.min_x) as usize,
            );
        }
        return;
    }
    for py in bounds.min_y..bounds.max_y {
        for px in bounds.min_x..bounds.max_x {
            let ux = px as u32;
            let uy = py as u32;
            if let Some(fc) = fast_clear {
                if let Some((word, s8)) = fc.lookup_tile_ds(ux >> 3, uy >> 3, src) {
                    let (cd, cs) = match src.format {
                        sys::VK_FORMAT_D32_SFLOAT => (f32::from_bits(word), 0u8),
                        sys::VK_FORMAT_D32_SFLOAT_S8_UINT => (f32::from_bits(word), s8),
                        sys::VK_FORMAT_D24_UNORM_S8_UINT => (d24_to_f32(word), (word >> 24) as u8),
                        sys::VK_FORMAT_S8_UINT => (1.0, s8),
                        sys::VK_FORMAT_D16_UNORM => (((word & 0xFFFF) as f32) * D16_INV, 0u8),
                        sys::VK_FORMAT_D16_UNORM_S8_UINT => (
                            ((word & 0xFFFF) as f32) * D16_INV,
                            ((word >> 16) & 0xFF) as u8,
                        ),
                        _ => (d24_to_f32(word), 0u8),
                    };
                    write_depth_stencil_sample(dst, ux, uy, 0, do_d, cd, do_s, cs);
                    continue;
                }
            }
            let (d0, s0) = read_depth_stencil_sample(src, ux, uy, 0);
            let mut out_d = d0;
            let mut out_s = s0;
            if n_samples > 1 {
                if do_d && depth_mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                    let mut sum = d0;
                    let mut mn = d0;
                    let mut mx = d0;
                    for s in 1..n_samples {
                        let (ds, _) = read_depth_stencil_sample(src, ux, uy, s);
                        sum += ds;
                        mn = f32_min_ignore_nan(mn, ds);
                        mx = f32_max_ignore_nan(mx, ds);
                    }
                    out_d = match depth_mode {
                        sys::VK_RESOLVE_MODE_AVERAGE_BIT => sum / (n_samples as f32),
                        sys::VK_RESOLVE_MODE_MIN_BIT => {
                            if mn.is_nan() {
                                f32::NAN
                            } else {
                                mn
                            }
                        }
                        sys::VK_RESOLVE_MODE_MAX_BIT => {
                            if mx.is_nan() {
                                f32::NAN
                            } else {
                                mx
                            }
                        }
                        _ => d0,
                    };
                }
                if do_s && stencil_mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                    let mut mn = s0;
                    let mut mx = s0;
                    for s in 1..n_samples {
                        let (_, ss) = read_depth_stencil_sample(src, ux, uy, s);
                        mn = mn.min(ss);
                        mx = mx.max(ss);
                    }
                    out_s = match stencil_mode {
                        sys::VK_RESOLVE_MODE_MIN_BIT => mn,
                        sys::VK_RESOLVE_MODE_MAX_BIT => mx,
                        _ => s0,
                    };
                }
            }
            write_depth_stencil_sample(dst, ux, uy, 0, do_d, out_d, do_s, out_s);
        }
    }
}

// ============================================================================
// Per-8×8-Tile 32-bit Hi-Z (`z_lo`, `z_hi`) for Trivial Tile Accept / Reject
// ============================================================================

/// 8-byte per-tile conservative depth range (`f32` accommodates both D24S8 and D32F).
/// `z_lo` is stored XORed with `(-inf).to_bits()` and `z_hi` XORed with `(+inf).to_bits()` so
/// all-zero OS demand-paged memory represents the truly conservative default `(-inf, +inf)`
/// (safe for unrestricted depth ranges and NaN/unbounded shader depth writes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct HiZTile {
    z_lo_xor: u32,
    z_hi_xor: u32,
}

impl HiZTile {
    const NEG_INF_BITS: u32 = f32::NEG_INFINITY.to_bits();
    const POS_INF_BITS: u32 = f32::INFINITY.to_bits();

    #[inline(always)]
    pub const fn new(z_lo: f32, z_hi: f32) -> Self {
        Self {
            z_lo_xor: z_lo.to_bits() ^ Self::NEG_INF_BITS,
            z_hi_xor: z_hi.to_bits() ^ Self::POS_INF_BITS,
        }
    }

    #[inline(always)]
    pub const fn z_lo(self) -> f32 {
        f32::from_bits(self.z_lo_xor ^ Self::NEG_INF_BITS)
    }

    #[inline(always)]
    pub const fn z_hi(self) -> f32 {
        f32::from_bits(self.z_hi_xor ^ Self::POS_INF_BITS)
    }

    #[inline(always)]
    pub fn set_z_lo(&mut self, z_lo: f32) {
        self.z_lo_xor = z_lo.to_bits() ^ Self::NEG_INF_BITS;
    }

    #[inline(always)]
    pub fn set_z_hi(&mut self, z_hi: f32) {
        self.z_hi_xor = z_hi.to_bits() ^ Self::POS_INF_BITS;
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HiZResult {
    /// Every pixel in the tile is guaranteed to fail the depth test (skip FS + ROP!).
    TrivialReject,
    /// Every pixel in the tile is guaranteed to pass the depth test (skip per-pixel Z compare!).
    TrivialAccept,
    /// Depth ranges overlap; fall back to per-pixel depth test.
    Indeterminate,
}

/// Demand-zeroed Hi-Z table covering all 1,048,576 8×8 tiles (`8K × 8K`) + coarse 64×64
/// super-tile Hi-Z table (`16,384` super-tiles) indexed by Morton `tile_idx` / `st_idx`.
///
/// Exclusive ownership in `SuperTileScheduler` guarantees race-free read/write of both
/// `super_tiles[st_idx]` and all 64 inner `tiles[(st_idx << 6)..((st_idx + 1) << 6)]`
/// with zero atomics or locks.
/// Identity + valid area of the attachment currently tracked by `HiZTable` / `MsaaPackedTable`,
/// allowing safe persistence across `VK_ATTACHMENT_LOAD_OP_LOAD` render passes on the same target.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AttachmentTrackKey {
    pub epoch: u64,
    pub ptr: usize,
    pub width: u32,
    pub height: u32,
    pub format: sys::VkFormat,
    pub samples: u32,
    pub row_stride: u32,
    pub sample_stride: u64,
    pub valid_min_x: i32,
    pub valid_min_y: i32,
    pub valid_max_x: i32,
    pub valid_max_y: i32,
}

impl AttachmentTrackKey {
    #[inline]
    pub fn from_attachment(att: &ActiveAttachment, area: PixelRect, epoch: u64) -> Self {
        Self {
            epoch,
            ptr: att.ptr as usize,
            width: att.width,
            height: att.height,
            format: att.format,
            samples: att.samples,
            row_stride: att.row_stride,
            sample_stride: att.sample_stride,
            valid_min_x: area.min_x,
            valid_min_y: area.min_y,
            valid_max_x: area.max_x,
            valid_max_y: area.max_y,
        }
    }

    #[inline]
    pub fn covers(&self, att: &ActiveAttachment, area: PixelRect, epoch: u64) -> bool {
        self.ptr != 0
            && self.epoch == epoch
            && self.ptr == att.ptr as usize
            && self.width == att.width
            && self.height == att.height
            && self.format == att.format
            && self.samples == att.samples
            && self.row_stride == att.row_stride
            && self.sample_stride == att.sample_stride
            && area.min_x >= self.valid_min_x
            && area.min_y >= self.valid_min_y
            && area.max_x <= self.valid_max_x
            && area.max_y <= self.valid_max_y
    }
}

pub struct HiZTable {
    tiles: ZeroedArray<UnsafeCell<HiZTile>, MAX_TILES>,
    super_tiles: ZeroedArray<CachePadded<UnsafeCell<HiZTile>>, MAX_SUPER_TILES>,
    owner: UnsafeCell<AttachmentTrackKey>,
    st_size: SuperTileSize,
}

unsafe impl Send for HiZTable {}
unsafe impl Sync for HiZTable {}

#[inline(always)]
pub(super) fn eval_hiz_bounds(
    t: HiZTile,
    op: sys::VkCompareOp,
    tri_z_min: f32,
    tri_z_max: f32,
) -> HiZResult {
    match op {
        sys::VK_COMPARE_OP_NEVER => return HiZResult::TrivialReject,
        sys::VK_COMPARE_OP_ALWAYS => return HiZResult::TrivialAccept,
        _ => {}
    }
    let t_z_lo = t.z_lo();
    let t_z_hi = t.z_hi();
    if !t_z_lo.is_finite()
        || !t_z_hi.is_finite()
        || !tri_z_min.is_finite()
        || !tri_z_max.is_finite()
    {
        return HiZResult::Indeterminate;
    }
    match op {
        sys::VK_COMPARE_OP_LESS => {
            if tri_z_min >= t_z_hi {
                HiZResult::TrivialReject
            } else if tri_z_max < t_z_lo {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_LESS_OR_EQUAL => {
            if tri_z_min > t_z_hi {
                HiZResult::TrivialReject
            } else if tri_z_max <= t_z_lo {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_GREATER => {
            if tri_z_max <= t_z_lo {
                HiZResult::TrivialReject
            } else if tri_z_min > t_z_hi {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_GREATER_OR_EQUAL => {
            if tri_z_max < t_z_lo {
                HiZResult::TrivialReject
            } else if tri_z_min >= t_z_hi {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_EQUAL => {
            if tri_z_max < t_z_lo || tri_z_min > t_z_hi {
                HiZResult::TrivialReject
            } else {
                HiZResult::Indeterminate
            }
        }
        sys::VK_COMPARE_OP_NOT_EQUAL => {
            if tri_z_max < t_z_lo || tri_z_min > t_z_hi {
                HiZResult::TrivialAccept
            } else {
                HiZResult::Indeterminate
            }
        }
        _ => HiZResult::Indeterminate,
    }
}

impl HiZTable {
    #[cfg(test)]
    pub fn new_boxed() -> Self {
        Self::new_boxed_with_size(SuperTileSize::S64)
    }

    pub fn new_boxed_with_size(st_size: SuperTileSize) -> Self {
        Self {
            tiles: unsafe { box_zeroed_array::<UnsafeCell<HiZTile>, MAX_TILES>() },
            super_tiles: unsafe {
                box_zeroed_array::<CachePadded<UnsafeCell<HiZTile>>, MAX_SUPER_TILES>()
            },
            owner: UnsafeCell::new(AttachmentTrackKey::default()),
            st_size,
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

    /// Initialize Hi-Z bounds for all 8×8 tiles and 64×64 super-tiles overlapping `area` on pass
    /// begin (called on CP thread while tiles are idle).
    pub fn reset_area(&self, area: PixelRect, z_lo: f32, z_hi: f32) {
        let (tx0, ty0, tx1, ty1) = area.tile_bounds();
        let tx0 = tx0.clamp(0, TILE_GRID_DIM as i32);
        let ty0 = ty0.clamp(0, TILE_GRID_DIM as i32);
        let tx1 = tx1.clamp(0, TILE_GRID_DIM as i32);
        let ty1 = ty1.clamp(0, TILE_GRID_DIM as i32);
        let val = if z_lo.is_finite() && z_hi.is_finite() {
            HiZTile::new(z_lo, z_hi)
        } else {
            HiZTile::default()
        };
        let conservative = HiZTile::default();
        for ty in ty0..ty1 {
            let py0 = ty * 8;
            let py1 = py0 + 8;
            let y_full = py0 >= area.min_y && py1 <= area.max_y;
            for tx in tx0..tx1 {
                let px0 = tx * 8;
                let px1 = px0 + 8;
                let full_tile = y_full && px0 >= area.min_x && px1 <= area.max_x;
                let idx = morton_tile_idx(tx as u32, ty as u32);
                unsafe {
                    *self.tiles[idx].get() = if full_tile { val } else { conservative };
                }
            }
        }

        let st_px = self.st_size.px();
        let st_shift = self.st_size.px_shift();
        let st_grid = self.st_size.grid_dim() as i32;
        let stx0 = (area.min_x >> st_shift).clamp(0, st_grid);
        let sty0 = (area.min_y >> st_shift).clamp(0, st_grid);
        let stx1 = ((area.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid);
        let sty1 = ((area.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid);
        for sty in sty0..sty1 {
            let py0 = sty * st_px;
            let py1 = py0 + st_px;
            let y_full = py0 >= area.min_y && py1 <= area.max_y;
            for stx in stx0..stx1 {
                let px0 = stx * st_px;
                let px1 = px0 + st_px;
                let full_st = y_full && px0 >= area.min_x && px1 <= area.max_x;
                let st_idx = morton_st_idx(stx as u32, sty as u32);
                unsafe {
                    *self.super_tiles[st_idx].get() = if full_st { val } else { conservative };
                }
            }
        }
    }

    /// Test a triangle's tile-clamped `[tri_z_min, tri_z_max]` against `tiles[tile_idx]`.
    ///
    /// # Safety
    /// Caller must hold exclusive tile/super-tile ownership of `tile_idx`.
    #[inline]
    pub unsafe fn test_tile(
        &self,
        tile_idx: usize,
        op: sys::VkCompareOp,
        tri_z_min: f32,
        tri_z_max: f32,
    ) -> HiZResult {
        eval_hiz_bounds(*self.tiles[tile_idx].get(), op, tri_z_min, tri_z_max)
    }

    /// Test a triangle's super-tile-clamped `[tri_z_min, tri_z_max]` against `super_tiles[st_idx]`.
    ///
    /// # Safety
    /// Caller must hold exclusive super-tile ownership of `st_idx`.
    #[inline]
    pub unsafe fn test_supertile(
        &self,
        st_idx: usize,
        op: sys::VkCompareOp,
        tri_z_min: f32,
        tri_z_max: f32,
    ) -> HiZResult {
        eval_hiz_bounds(*self.super_tiles[st_idx].get(), op, tri_z_min, tri_z_max)
    }

    /// Conservatively expand (or replace on full-tile opaque overwrite) 8×8 tile Hi-Z bounds.
    ///
    /// # Safety
    /// Caller must hold exclusive tile/super-tile ownership of `tile_idx`.
    #[inline]
    pub unsafe fn update_tile(
        &self,
        tile_idx: usize,
        written_min: f32,
        written_max: f32,
        full_tile_overwrite: bool,
    ) {
        let cell = &mut *self.tiles[tile_idx].get();
        if !written_min.is_finite() || !written_max.is_finite() {
            *cell = HiZTile::default();
        } else if full_tile_overwrite {
            cell.set_z_lo(written_min);
            cell.set_z_hi(written_max);
        } else {
            let cur_lo = cell.z_lo();
            let cur_hi = cell.z_hi();
            if cur_lo.is_nan() || cur_hi.is_nan() {
                *cell = HiZTile::default();
            } else {
                cell.set_z_lo(cur_lo.min(written_min));
                cell.set_z_hi(cur_hi.max(written_max));
            }
        }
    }

    /// Conservatively expand (or replace when all 64 inner 8×8 tiles were fully overwritten)
    /// 64×64 super-tile Hi-Z bounds.
    ///
    /// # Safety
    /// Caller must hold exclusive super-tile ownership of `st_idx`.
    #[inline]
    pub unsafe fn update_supertile(
        &self,
        st_idx: usize,
        written_min: f32,
        written_max: f32,
        full_supertile_overwrite: bool,
    ) {
        let cell = &mut *self.super_tiles[st_idx].get();
        if !written_min.is_finite() || !written_max.is_finite() {
            *cell = HiZTile::default();
        } else if full_supertile_overwrite {
            cell.set_z_lo(written_min);
            cell.set_z_hi(written_max);
        } else {
            let cur_lo = cell.z_lo();
            let cur_hi = cell.z_hi();
            if cur_lo.is_nan() || cur_hi.is_nan() {
                *cell = HiZTile::default();
            } else {
                cell.set_z_lo(cur_lo.min(written_min));
                cell.set_z_hi(cur_hi.max(written_max));
            }
        }
    }
}
