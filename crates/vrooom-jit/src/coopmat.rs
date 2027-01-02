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

//! Portable wide `fearless_simd` microkernels and runtime helpers for
//! `VK_KHR_cooperative_matrix` (`16×16×16`, `VK_SCOPE_SUBGROUP_KHR`).
//!
//! Uses `fearless_simd 1.4` (`Avx512` `f32x16`/`i32x16`, `Avx2` `f32x8`/`i32x8`,
//! `Sse4_2`/`Sse2`/`Neon` `f32x4`/`i32x4`, `Fallback`) with zero `core::arch` SIMD.
//! Each `16×16` matrix is stored contiguously in row-major order at its native element width
//! (`1` byte for `i8`/`u8`, `2` bytes for `f16`, `4` bytes for `f32`/`i32`/`u32`):
//! - At `subgroup_size == 4`, the 4-lane Cranelift strip stack/spill buffer IS the exact
//!   256-element `[T; 256]` matrix, enabling zero-copy direct invocation of the microkernels.
//! - At `subgroup_size ∈ {8, 16, 32, 64}`, the `K = subgroup_size / 4` strips gather/scatter
//!   contiguous `256 / K`-element slices via `SubgroupScratch::coopmat_{a,b,c,out}`.

use fearless_simd::{Bytes, Select, Simd, SimdBase, SimdFloat};

use crate::texture::{f16_to_f32_bits, f32_to_f16_bits, vrooom_f32_to_f16_rtz};

/// Element type tag shared between JIT IR lowering and `coopmat` runtime helpers.
pub const COOPMAT_ELEM_F16: u32 = 0;
pub const COOPMAT_ELEM_F32: u32 = 1;
pub const COOPMAT_ELEM_I8: u32 = 2;
pub const COOPMAT_ELEM_U8: u32 = 3;
pub const COOPMAT_ELEM_I32: u32 = 4;
pub const COOPMAT_ELEM_U32: u32 = 5;

/// `OpCooperativeMatrixMulAddKHR` operand flag bits (matching SPIR-V `CooperativeMatrixOperands`).
pub const COOPMAT_OP_A_SIGNED: u32 = 0x01;
pub const COOPMAT_OP_B_SIGNED: u32 = 0x02;
pub const COOPMAT_OP_C_SIGNED: u32 = 0x04;
pub const COOPMAT_OP_R_SIGNED: u32 = 0x08;
pub const COOPMAT_OP_SATURATING: u32 = 0x10;

/// Element-wise unary op tags for [`vrooom_coopmat_ewise_unop`].
pub const COOPMAT_UNOP_FNEG: u32 = 0;
pub const COOPMAT_UNOP_SNEG: u32 = 1;
pub const COOPMAT_UNOP_FCONVERT: u32 = 2;
pub const COOPMAT_UNOP_SCONVERT: u32 = 3;
pub const COOPMAT_UNOP_UCONVERT: u32 = 4;
pub const COOPMAT_UNOP_STOF: u32 = 5;
pub const COOPMAT_UNOP_UTOF: u32 = 6;
pub const COOPMAT_UNOP_FTOS: u32 = 7;
pub const COOPMAT_UNOP_FTOU: u32 = 8;
pub const COOPMAT_UNOP_BITCAST: u32 = 9;
pub const COOPMAT_UNOP_FCONVERT_RTZ: u32 = 10;

/// Element-wise binary op tags for [`vrooom_coopmat_ewise_binop`].
pub const COOPMAT_BINOP_FADD: u32 = 0;
pub const COOPMAT_BINOP_FSUB: u32 = 1;
pub const COOPMAT_BINOP_FMUL: u32 = 2;
pub const COOPMAT_BINOP_FDIV: u32 = 3;
pub const COOPMAT_BINOP_IADD: u32 = 4;
pub const COOPMAT_BINOP_ISUB: u32 = 5;
pub const COOPMAT_BINOP_IMUL: u32 = 6;
pub const COOPMAT_BINOP_SDIV: u32 = 7;
pub const COOPMAT_BINOP_UDIV: u32 = 8;

#[inline(always)]
fn simd_level() -> fearless_simd::Level {
    fearless_simd::Level::new()
}

// ============================================================================
// Wide Portable `fearless_simd` 16×16×16 GEMM Microkernels
// ============================================================================

/// Portable wide-SIMD `16×16×16` FP32 GEMM (`out = A * B + C`, row-major).
///
/// Processes 8 output rows × `W` columns (`W = 16` on AVX-512, `8` on AVX2, `4` on NEON/SSE)
/// per inner K-loop, loading each `B[k, col..col+W]` vector once across 8 independent FMA chains
/// (10/16 YMM registers on AVX2, 0 spills) to saturate dual FMA pipelines and halve B loads.
/// Safe when `c` and `out` alias identically (`c_ptr == out_ptr`).
#[inline(always)]
fn muladd_f32_16x16x16_impl<S: Simd>(
    simd: S,
    a: &[f32; 256],
    b: &[f32; 256],
    c: &[f32; 256],
    out: &mut [f32; 256],
) {
    let w = core::mem::size_of::<S::f32s>() / 4;
    let mut col = 0usize;
    while col < 16 {
        let mut row = 0usize;
        while row < 16 {
            let r0 = row * 16;
            let r1 = (row + 1) * 16;
            let r2 = (row + 2) * 16;
            let r3 = (row + 3) * 16;
            let r4 = (row + 4) * 16;
            let r5 = (row + 5) * 16;
            let r6 = (row + 6) * 16;
            let r7 = (row + 7) * 16;

            let mut acc0 = S::f32s::from_slice(simd, &c[r0 + col..r0 + col + w]);
            let mut acc1 = S::f32s::from_slice(simd, &c[r1 + col..r1 + col + w]);
            let mut acc2 = S::f32s::from_slice(simd, &c[r2 + col..r2 + col + w]);
            let mut acc3 = S::f32s::from_slice(simd, &c[r3 + col..r3 + col + w]);
            let mut acc4 = S::f32s::from_slice(simd, &c[r4 + col..r4 + col + w]);
            let mut acc5 = S::f32s::from_slice(simd, &c[r5 + col..r5 + col + w]);
            let mut acc6 = S::f32s::from_slice(simd, &c[r6 + col..r6 + col + w]);
            let mut acc7 = S::f32s::from_slice(simd, &c[r7 + col..r7 + col + w]);

            let mut k = 0usize;
            while k < 16 {
                let bv = S::f32s::from_slice(simd, &b[k * 16 + col..k * 16 + col + w]);
                acc0 = S::f32s::splat(simd, a[r0 + k]).mul_add(bv, acc0);
                acc1 = S::f32s::splat(simd, a[r1 + k]).mul_add(bv, acc1);
                acc2 = S::f32s::splat(simd, a[r2 + k]).mul_add(bv, acc2);
                acc3 = S::f32s::splat(simd, a[r3 + k]).mul_add(bv, acc3);
                acc4 = S::f32s::splat(simd, a[r4 + k]).mul_add(bv, acc4);
                acc5 = S::f32s::splat(simd, a[r5 + k]).mul_add(bv, acc5);
                acc6 = S::f32s::splat(simd, a[r6 + k]).mul_add(bv, acc6);
                acc7 = S::f32s::splat(simd, a[r7 + k]).mul_add(bv, acc7);
                k += 1;
            }

            acc0.store_slice(&mut out[r0 + col..r0 + col + w]);
            acc1.store_slice(&mut out[r1 + col..r1 + col + w]);
            acc2.store_slice(&mut out[r2 + col..r2 + col + w]);
            acc3.store_slice(&mut out[r3 + col..r3 + col + w]);
            acc4.store_slice(&mut out[r4 + col..r4 + col + w]);
            acc5.store_slice(&mut out[r5 + col..r5 + col + w]);
            acc6.store_slice(&mut out[r6 + col..r6 + col + w]);
            acc7.store_slice(&mut out[r7 + col..r7 + col + w]);
            row += 8;
        }
        col += w;
    }
}

/// Branchless wide `fearless_simd` IEEE-754 binary16 → binary32 unpack for a 256-element tile.
/// Bit-exact with [`f16_to_f32_bits`] across all 65,536 `u16` encodings (normals, subnormals,
/// ±0, ±Inf, and NaN payloads) with zero `core::arch` SIMD.
#[inline(always)]
fn unpack_f16_tile_simd<S: Simd>(simd: S, src: &[u16; 256], dst: &mut [f32; 256]) {
    let w = core::mem::size_of::<S::u32s>() / 4;
    let mask_sign = S::u32s::splat(simd, 0x8000);
    let mask_em = S::u32s::splat(simd, 0x7FFF);
    let mask_exp = S::u32s::splat(simd, 0x7C00);
    let mask_mant = S::u32s::splat(simd, 0x03FF);
    let zero_u = S::u32s::splat(simd, 0);
    let exp_bias = S::u32s::splat(simd, 112u32 << 23);
    let inf_bias = S::u32s::splat(simd, 0x7F80_0000);
    let sub_magic_u = S::u32s::splat(simd, 0x3880_0000);
    let sub_magic_f = S::f32s::splat(simd, f32::from_bits(0x3880_0000));
    let mut lane_u = [0u32; 16];
    let mut i = 0usize;
    while i < 256 {
        let mut j = 0usize;
        while j < w {
            lane_u[j] = src[i + j] as u32;
            j += 1;
        }
        let h = S::u32s::from_slice(simd, &lane_u[..w]);
        let sign = (h & mask_sign) << 16;
        let em = h & mask_em;
        let exp = h & mask_exp;
        let mant_sh = (h & mask_mant) << 13;
        let is_zero_or_sub = exp.simd_eq(zero_u);
        let is_inf_nan = exp.simd_eq(mask_exp);
        let norm_bits = (em << 13) + exp_bias;
        let inf_bits = inf_bias | mant_sh;
        let sub_f = (sub_magic_u | mant_sh).bitcast::<S::f32s>() - sub_magic_f;
        let sub_bits = sub_f.bitcast::<S::u32s>();
        let mag_bits = is_zero_or_sub.select(sub_bits, is_inf_nan.select(inf_bits, norm_bits));
        (sign | mag_bits)
            .bitcast::<S::f32s>()
            .store_slice(&mut dst[i..i + w]);
        i += w;
    }
}

#[inline(always)]
fn muladd_f16_f32_16x16x16_impl<S: Simd>(
    simd: S,
    a_h: &[u16; 256],
    b_h: &[u16; 256],
    c: &[f32; 256],
    out: &mut [f32; 256],
) {
    let mut a = [0.0f32; 256];
    let mut b = [0.0f32; 256];
    unpack_f16_tile_simd(simd, a_h, &mut a);
    unpack_f16_tile_simd(simd, b_h, &mut b);
    muladd_f32_16x16x16_impl(simd, &a, &b, c, out);
}

#[inline(always)]
fn muladd_f16_f16_16x16x16_impl<S: Simd>(
    simd: S,
    a_h: &[u16; 256],
    b_h: &[u16; 256],
    c_h: &[u16; 256],
    out_f: &mut [f32; 256],
) {
    let mut a = [0.0f32; 256];
    let mut b = [0.0f32; 256];
    let mut c = [0.0f32; 256];
    unpack_f16_tile_simd(simd, a_h, &mut a);
    unpack_f16_tile_simd(simd, b_h, &mut b);
    unpack_f16_tile_simd(simd, c_h, &mut c);
    muladd_f32_16x16x16_impl(simd, &a, &b, &c, out_f);
}

/// Portable wide-SIMD `16×16×16` integer wrapping GEMM (`out = A * B + C`, row-major).
#[inline(always)]
fn muladd_i32_16x16x16_impl<S: Simd>(
    simd: S,
    a: &[i32; 256],
    b: &[i32; 256],
    c: &[i32; 256],
    out: &mut [i32; 256],
) {
    let w = core::mem::size_of::<S::i32s>() / 4;
    let mut col = 0usize;
    while col < 16 {
        let mut row = 0usize;
        while row < 16 {
            let r0 = row * 16;
            let r1 = (row + 1) * 16;
            let r2 = (row + 2) * 16;
            let r3 = (row + 3) * 16;

            let mut acc0 = S::i32s::from_slice(simd, &c[r0 + col..r0 + col + w]);
            let mut acc1 = S::i32s::from_slice(simd, &c[r1 + col..r1 + col + w]);
            let mut acc2 = S::i32s::from_slice(simd, &c[r2 + col..r2 + col + w]);
            let mut acc3 = S::i32s::from_slice(simd, &c[r3 + col..r3 + col + w]);

            let mut k = 0usize;
            while k < 16 {
                let bv = S::i32s::from_slice(simd, &b[k * 16 + col..k * 16 + col + w]);
                acc0 += S::i32s::splat(simd, a[r0 + k]) * bv;
                acc1 += S::i32s::splat(simd, a[r1 + k]) * bv;
                acc2 += S::i32s::splat(simd, a[r2 + k]) * bv;
                acc3 += S::i32s::splat(simd, a[r3 + k]) * bv;
                k += 1;
            }

            acc0.store_slice(&mut out[r0 + col..r0 + col + w]);
            acc1.store_slice(&mut out[r1 + col..r1 + col + w]);
            acc2.store_slice(&mut out[r2 + col..r2 + col + w]);
            acc3.store_slice(&mut out[r3 + col..r3 + col + w]);
            row += 4;
        }
        col += w;
    }
}

/// Dispatch `muladd_f32_16x16x16_impl` onto a specific `fearless_simd::Level` (non-generic
/// `#[target_feature]` wrappers preserve full AVX-512/AVX2/NEON vectorization).
pub fn dispatch_muladd_f32_16x16x16(
    level: fearless_simd::Level,
    a: &[f32; 256],
    b: &[f32; 256],
    c: &[f32; 256],
    out: &mut [f32; 256],
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(
            enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
        )]
        unsafe fn run_avx512(a: &[f32; 256], b: &[f32; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f32_16x16x16_impl(fearless_simd::x86::Avx512::assume_supported(), a, b, c, out);
        }
        #[target_feature(
            enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
        )]
        unsafe fn run_avx2(a: &[f32; 256], b: &[f32; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f32_16x16x16_impl(fearless_simd::x86::Avx2::assume_supported(), a, b, c, out);
        }
        #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
        unsafe fn run_sse42(a: &[f32; 256], b: &[f32; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f32_16x16x16_impl(fearless_simd::x86::Sse4_2::assume_supported(), a, b, c, out);
        }
        #[target_feature(enable = "fxsr,sse,sse2")]
        unsafe fn run_sse2(a: &[f32; 256], b: &[f32; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f32_16x16x16_impl(fearless_simd::x86::Sse2::assume_supported(), a, b, c, out);
        }
        unsafe {
            match level {
                fearless_simd::Level::Avx512(_) => run_avx512(a, b, c, out),
                fearless_simd::Level::Avx2(_) => run_avx2(a, b, c, out),
                fearless_simd::Level::Sse4_2(_) => run_sse42(a, b, c, out),
                fearless_simd::Level::Sse2(_) => run_sse2(a, b, c, out),
                _ => fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                    muladd_f32_16x16x16_impl(simd, a, b, c, out);
                }),
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[target_feature(enable = "neon")]
        unsafe fn run_neon(a: &[f32; 256], b: &[f32; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f32_16x16x16_impl(
                fearless_simd::aarch64::Neon::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        match level {
            fearless_simd::Level::Neon(_) => unsafe { run_neon(a, b, c, out) },
            _ => fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                muladd_f32_16x16x16_impl(simd, a, b, c, out);
            }),
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        fearless_simd::dispatch!(level, simd => {
            muladd_f32_16x16x16_impl(simd, a, b, c, out);
        });
    }
}

/// Dispatch `muladd_i32_16x16x16_impl` onto a specific `fearless_simd::Level`.
pub fn dispatch_muladd_i32_16x16x16(
    level: fearless_simd::Level,
    a: &[i32; 256],
    b: &[i32; 256],
    c: &[i32; 256],
    out: &mut [i32; 256],
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(
            enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
        )]
        unsafe fn run_avx512(a: &[i32; 256], b: &[i32; 256], c: &[i32; 256], out: &mut [i32; 256]) {
            muladd_i32_16x16x16_impl(fearless_simd::x86::Avx512::assume_supported(), a, b, c, out);
        }
        #[target_feature(
            enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
        )]
        unsafe fn run_avx2(a: &[i32; 256], b: &[i32; 256], c: &[i32; 256], out: &mut [i32; 256]) {
            muladd_i32_16x16x16_impl(fearless_simd::x86::Avx2::assume_supported(), a, b, c, out);
        }
        #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
        unsafe fn run_sse42(a: &[i32; 256], b: &[i32; 256], c: &[i32; 256], out: &mut [i32; 256]) {
            muladd_i32_16x16x16_impl(fearless_simd::x86::Sse4_2::assume_supported(), a, b, c, out);
        }
        #[target_feature(enable = "fxsr,sse,sse2")]
        unsafe fn run_sse2(a: &[i32; 256], b: &[i32; 256], c: &[i32; 256], out: &mut [i32; 256]) {
            muladd_i32_16x16x16_impl(fearless_simd::x86::Sse2::assume_supported(), a, b, c, out);
        }
        unsafe {
            match level {
                fearless_simd::Level::Avx512(_) => run_avx512(a, b, c, out),
                fearless_simd::Level::Avx2(_) => run_avx2(a, b, c, out),
                fearless_simd::Level::Sse4_2(_) => run_sse42(a, b, c, out),
                fearless_simd::Level::Sse2(_) => run_sse2(a, b, c, out),
                _ => fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                    muladd_i32_16x16x16_impl(simd, a, b, c, out);
                }),
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[target_feature(enable = "neon")]
        unsafe fn run_neon(a: &[i32; 256], b: &[i32; 256], c: &[i32; 256], out: &mut [i32; 256]) {
            muladd_i32_16x16x16_impl(
                fearless_simd::aarch64::Neon::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        match level {
            fearless_simd::Level::Neon(_) => unsafe { run_neon(a, b, c, out) },
            _ => fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                muladd_i32_16x16x16_impl(simd, a, b, c, out);
            }),
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        fearless_simd::dispatch!(level, simd => {
            muladd_i32_16x16x16_impl(simd, a, b, c, out);
        });
    }
}

/// Dispatch fused wide-SIMD `F16 × F16 + F32 -> F32` `16×16×16` GEMM.
pub fn dispatch_muladd_f16_f32_16x16x16(
    level: fearless_simd::Level,
    a_h: &[u16; 256],
    b_h: &[u16; 256],
    c: &[f32; 256],
    out: &mut [f32; 256],
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(
            enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
        )]
        unsafe fn run_avx512(a: &[u16; 256], b: &[u16; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f16_f32_16x16x16_impl(
                fearless_simd::x86::Avx512::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        #[target_feature(
            enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
        )]
        unsafe fn run_avx2(a: &[u16; 256], b: &[u16; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f16_f32_16x16x16_impl(
                fearless_simd::x86::Avx2::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
        unsafe fn run_sse42(a: &[u16; 256], b: &[u16; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f16_f32_16x16x16_impl(
                fearless_simd::x86::Sse4_2::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        #[target_feature(enable = "fxsr,sse,sse2")]
        unsafe fn run_sse2(a: &[u16; 256], b: &[u16; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f16_f32_16x16x16_impl(
                fearless_simd::x86::Sse2::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        unsafe {
            match level {
                fearless_simd::Level::Avx512(_) => run_avx512(a_h, b_h, c, out),
                fearless_simd::Level::Avx2(_) => run_avx2(a_h, b_h, c, out),
                fearless_simd::Level::Sse4_2(_) => run_sse42(a_h, b_h, c, out),
                fearless_simd::Level::Sse2(_) => run_sse2(a_h, b_h, c, out),
                _ => fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                    muladd_f16_f32_16x16x16_impl(simd, a_h, b_h, c, out);
                }),
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[target_feature(enable = "neon")]
        unsafe fn run_neon(a: &[u16; 256], b: &[u16; 256], c: &[f32; 256], out: &mut [f32; 256]) {
            muladd_f16_f32_16x16x16_impl(
                fearless_simd::aarch64::Neon::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        match level {
            fearless_simd::Level::Neon(_) => unsafe { run_neon(a_h, b_h, c, out) },
            _ => fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                muladd_f16_f32_16x16x16_impl(simd, a_h, b_h, c, out);
            }),
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        fearless_simd::dispatch!(level, simd => {
            muladd_f16_f32_16x16x16_impl(simd, a_h, b_h, c, out);
        });
    }
}

/// Dispatch fused wide-SIMD `F16 × F16 + F16 -> F32` accumulation (caller rounds to `f16`).
pub fn dispatch_muladd_f16_f16_16x16x16(
    level: fearless_simd::Level,
    a_h: &[u16; 256],
    b_h: &[u16; 256],
    c_h: &[u16; 256],
    out_f: &mut [f32; 256],
) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(
            enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
        )]
        unsafe fn run_avx512(a: &[u16; 256], b: &[u16; 256], c: &[u16; 256], out: &mut [f32; 256]) {
            muladd_f16_f16_16x16x16_impl(
                fearless_simd::x86::Avx512::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        #[target_feature(
            enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
        )]
        unsafe fn run_avx2(a: &[u16; 256], b: &[u16; 256], c: &[u16; 256], out: &mut [f32; 256]) {
            muladd_f16_f16_16x16x16_impl(
                fearless_simd::x86::Avx2::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
        unsafe fn run_sse42(a: &[u16; 256], b: &[u16; 256], c: &[u16; 256], out: &mut [f32; 256]) {
            muladd_f16_f16_16x16x16_impl(
                fearless_simd::x86::Sse4_2::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        #[target_feature(enable = "fxsr,sse,sse2")]
        unsafe fn run_sse2(a: &[u16; 256], b: &[u16; 256], c: &[u16; 256], out: &mut [f32; 256]) {
            muladd_f16_f16_16x16x16_impl(
                fearless_simd::x86::Sse2::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        unsafe {
            match level {
                fearless_simd::Level::Avx512(_) => run_avx512(a_h, b_h, c_h, out_f),
                fearless_simd::Level::Avx2(_) => run_avx2(a_h, b_h, c_h, out_f),
                fearless_simd::Level::Sse4_2(_) => run_sse42(a_h, b_h, c_h, out_f),
                fearless_simd::Level::Sse2(_) => run_sse2(a_h, b_h, c_h, out_f),
                _ => fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                    muladd_f16_f16_16x16x16_impl(simd, a_h, b_h, c_h, out_f);
                }),
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[target_feature(enable = "neon")]
        unsafe fn run_neon(a: &[u16; 256], b: &[u16; 256], c: &[u16; 256], out: &mut [f32; 256]) {
            muladd_f16_f16_16x16x16_impl(
                fearless_simd::aarch64::Neon::assume_supported(),
                a,
                b,
                c,
                out,
            );
        }
        match level {
            fearless_simd::Level::Neon(_) => unsafe { run_neon(a_h, b_h, c_h, out_f) },
            _ => fearless_simd::dispatch!(fearless_simd::Level::baseline(), simd => {
                muladd_f16_f16_16x16x16_impl(simd, a_h, b_h, c_h, out_f);
            }),
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        fearless_simd::dispatch!(level, simd => {
            muladd_f16_f16_16x16x16_impl(simd, a_h, b_h, c_h, out_f);
        });
    }
}

#[inline(always)]
fn ranges_disjoint(p1: usize, len1: usize, p2: usize, len2: usize) -> bool {
    p1.saturating_add(len1) <= p2 || p2.saturating_add(len2) <= p1
}

/// `16×16×16` `F32 × F32 + F32 -> F32` (supports aliased `out == a | b | c`).
pub extern "C" fn vrooom_coopmat_muladd_f32(
    a_ptr: *const f32,
    b_ptr: *const f32,
    c_ptr: *const f32,
    out_ptr: *mut f32,
) {
    if a_ptr.is_null() || b_ptr.is_null() || c_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let (ap, bp, cp, op) = (
        a_ptr as usize,
        b_ptr as usize,
        c_ptr as usize,
        out_ptr as usize,
    );
    let aligned = (ap | bp | cp | op) & 3 == 0;
    let disjoint = ranges_disjoint(op, 1024, ap, 1024)
        && ranges_disjoint(op, 1024, bp, 1024)
        && ranges_disjoint(op, 1024, cp, 1024);
    if aligned && disjoint {
        unsafe {
            dispatch_muladd_f32_16x16x16(
                simd_level(),
                &*(a_ptr as *const [f32; 256]),
                &*(b_ptr as *const [f32; 256]),
                &*(c_ptr as *const [f32; 256]),
                &mut *(out_ptr as *mut [f32; 256]),
            );
        }
        return;
    }
    let mut a = [0.0f32; 256];
    let mut b = [0.0f32; 256];
    let mut c = [0.0f32; 256];
    let mut out = [0.0f32; 256];
    unsafe {
        core::ptr::copy_nonoverlapping(a_ptr as *const u8, a.as_mut_ptr() as *mut u8, 256 * 4);
        core::ptr::copy_nonoverlapping(b_ptr as *const u8, b.as_mut_ptr() as *mut u8, 256 * 4);
        core::ptr::copy_nonoverlapping(c_ptr as *const u8, c.as_mut_ptr() as *mut u8, 256 * 4);
    }
    dispatch_muladd_f32_16x16x16(simd_level(), &a, &b, &c, &mut out);
    unsafe {
        core::ptr::copy_nonoverlapping(out.as_ptr() as *const u8, out_ptr as *mut u8, 256 * 4);
    }
}

/// `16×16×16` `F16 × F16 + F32 -> F32` (fused wide-SIMD f16 unpack + 8-row FMA GEMM).
pub extern "C" fn vrooom_coopmat_muladd_f16_f32(
    a_ptr: *const u16,
    b_ptr: *const u16,
    c_ptr: *const f32,
    out_ptr: *mut f32,
) {
    if a_ptr.is_null() || b_ptr.is_null() || c_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let (ap, bp, cp, op) = (
        a_ptr as usize,
        b_ptr as usize,
        c_ptr as usize,
        out_ptr as usize,
    );
    let aligned = ((ap | bp) & 1 == 0) && ((cp | op) & 3 == 0);
    let disjoint = ranges_disjoint(op, 1024, ap, 512)
        && ranges_disjoint(op, 1024, bp, 512)
        && ranges_disjoint(op, 1024, cp, 1024);
    if aligned && disjoint {
        unsafe {
            dispatch_muladd_f16_f32_16x16x16(
                simd_level(),
                &*(a_ptr as *const [u16; 256]),
                &*(b_ptr as *const [u16; 256]),
                &*(c_ptr as *const [f32; 256]),
                &mut *(out_ptr as *mut [f32; 256]),
            );
        }
        return;
    }
    let mut a_h = [0u16; 256];
    let mut b_h = [0u16; 256];
    let mut c = [0.0f32; 256];
    let mut out = [0.0f32; 256];
    unsafe {
        core::ptr::copy_nonoverlapping(a_ptr as *const u8, a_h.as_mut_ptr() as *mut u8, 256 * 2);
        core::ptr::copy_nonoverlapping(b_ptr as *const u8, b_h.as_mut_ptr() as *mut u8, 256 * 2);
        core::ptr::copy_nonoverlapping(c_ptr as *const u8, c.as_mut_ptr() as *mut u8, 256 * 4);
    }
    dispatch_muladd_f16_f32_16x16x16(simd_level(), &a_h, &b_h, &c, &mut out);
    unsafe {
        core::ptr::copy_nonoverlapping(out.as_ptr() as *const u8, out_ptr as *mut u8, 256 * 4);
    }
}

/// `16×16×16` `F16 × F16 + F16 -> F16` (internal F32 FMA accumulation, RNE or RTZ round to F16).
pub extern "C" fn vrooom_coopmat_muladd_f16_f16(
    a_ptr: *const u16,
    b_ptr: *const u16,
    c_ptr: *const u16,
    out_ptr: *mut u16,
    rtz: u32,
) {
    if a_ptr.is_null() || b_ptr.is_null() || c_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let mut out_f = [0.0f32; 256];
    let aligned = (a_ptr as usize | b_ptr as usize | c_ptr as usize) & 1 == 0;
    if aligned {
        unsafe {
            dispatch_muladd_f16_f16_16x16x16(
                simd_level(),
                &*(a_ptr as *const [u16; 256]),
                &*(b_ptr as *const [u16; 256]),
                &*(c_ptr as *const [u16; 256]),
                &mut out_f,
            );
        }
    } else {
        let mut a_h = [0u16; 256];
        let mut b_h = [0u16; 256];
        let mut c_h = [0u16; 256];
        unsafe {
            core::ptr::copy_nonoverlapping(
                a_ptr as *const u8,
                a_h.as_mut_ptr() as *mut u8,
                256 * 2,
            );
            core::ptr::copy_nonoverlapping(
                b_ptr as *const u8,
                b_h.as_mut_ptr() as *mut u8,
                256 * 2,
            );
            core::ptr::copy_nonoverlapping(
                c_ptr as *const u8,
                c_h.as_mut_ptr() as *mut u8,
                256 * 2,
            );
        }
        dispatch_muladd_f16_f16_16x16x16(simd_level(), &a_h, &b_h, &c_h, &mut out_f);
    }
    let mut out_h = [0u16; 256];
    if rtz != 0 {
        for i in 0..256 {
            out_h[i] = vrooom_f32_to_f16_rtz(out_f[i]) as u16;
        }
    } else {
        for i in 0..256 {
            out_h[i] = f32_to_f16_bits(out_f[i]);
        }
    }
    unsafe {
        core::ptr::copy_nonoverlapping(out_h.as_ptr() as *const u8, out_ptr as *mut u8, 256 * 2);
    }
}

/// `16×16×16` `I8/U8 × I8/U8 + I32/U32 -> I32/U32` honoring `COOPMAT_OP_*` flags
/// (signedness override bits `0x01..0x08` + `COOPMAT_OP_SATURATING` `0x10`).
pub extern "C" fn vrooom_coopmat_muladd_i8_i32(
    a_ptr: *const u8,
    b_ptr: *const u8,
    c_ptr: *const u32,
    out_ptr: *mut u32,
    flags: u32,
) {
    if a_ptr.is_null() || b_ptr.is_null() || c_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let mut a_raw = [0u8; 256];
    let mut b_raw = [0u8; 256];
    let mut c_raw = [0u32; 256];
    unsafe {
        core::ptr::copy_nonoverlapping(a_ptr, a_raw.as_mut_ptr(), 256);
        core::ptr::copy_nonoverlapping(b_ptr, b_raw.as_mut_ptr(), 256);
        core::ptr::copy_nonoverlapping(c_ptr as *const u8, c_raw.as_mut_ptr() as *mut u8, 256 * 4);
    }
    let a_signed = (flags & COOPMAT_OP_A_SIGNED) != 0;
    let b_signed = (flags & COOPMAT_OP_B_SIGNED) != 0;
    let c_signed = (flags & COOPMAT_OP_C_SIGNED) != 0;
    let r_signed = (flags & COOPMAT_OP_R_SIGNED) != 0;
    let saturating = (flags & COOPMAT_OP_SATURATING) != 0;

    let mut a_i = [0i32; 256];
    let mut b_i = [0i32; 256];
    for i in 0..256 {
        a_i[i] = if a_signed {
            (a_raw[i] as i8) as i32
        } else {
            a_raw[i] as i32
        };
        b_i[i] = if b_signed {
            (b_raw[i] as i8) as i32
        } else {
            b_raw[i] as i32
        };
    }

    if !saturating {
        let mut c_i = [0i32; 256];
        for i in 0..256 {
            c_i[i] = c_raw[i] as i32;
        }
        let mut out_i = [0i32; 256];
        dispatch_muladd_i32_16x16x16(simd_level(), &a_i, &b_i, &c_i, &mut out_i);
        unsafe {
            core::ptr::copy_nonoverlapping(
                out_i.as_ptr() as *const u8,
                out_ptr as *mut u8,
                256 * 4,
            );
        }
    } else {
        // Exact i64 accumulation: max |sum_{k=0..16} a_ik * b_kj| <= 16 * 255 * 255 = 1,040,400,
        // so adding any i32 or u32 `c` value can never overflow i64.
        let mut out_u = [0u32; 256];
        for r in 0..16 {
            for col in 0..16 {
                let idx = r * 16 + col;
                let mut acc: i64 = if c_signed {
                    (c_raw[idx] as i32) as i64
                } else {
                    c_raw[idx] as i64
                };
                for k in 0..16 {
                    acc += (a_i[r * 16 + k] as i64) * (b_i[k * 16 + col] as i64);
                }
                out_u[idx] = if r_signed {
                    acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32
                } else {
                    acc.clamp(0, u32::MAX as i64) as u32
                };
            }
        }
        unsafe {
            core::ptr::copy_nonoverlapping(
                out_u.as_ptr() as *const u8,
                out_ptr as *mut u8,
                256 * 4,
            );
        }
    }
}

// ============================================================================
// Memory Load/Store, Splat, Masked Copy, Select, and Element-Wise Helpers
// ============================================================================

#[inline(always)]
fn elem_bytes_for_kind(kind: u32) -> usize {
    match kind {
        COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8 => 1,
        COOPMAT_ELEM_F16 => 2,
        _ => 4,
    }
}

#[inline(always)]
fn ptr_range_valid(addr: u64, len: u64, bound_lo: u64, bound_hi: u64, is_bda: bool) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    if is_bda {
        if addr == 0 {
            return false;
        }
        #[cfg(feature = "hardened")]
        {
            crate::runtime::validate_device_addr_range(addr, len)
        }
        #[cfg(not(feature = "hardened"))]
        {
            let _ = (bound_lo, bound_hi, end);
            true
        }
    } else {
        addr >= bound_lo && end <= bound_hi
    }
}

/// Load or store this 4-lane strip's slice of a `16×16` cooperative matrix to/from memory
/// (supports SSBO, Workgroup LDS, VariablePointers, and PhysicalStorageBuffer BDA, both
/// RowMajor and ColumnMajor, `stride == 0` broadcast, robust OOB zero/drop, and `--features
/// hardened` BDA validation).
///
/// `flags`:
/// - bit 0: `is_store` (`0 = load`, `1 = store`)
/// - bit 1: `col_major` (`0 = RowMajor`, `1 = ColumnMajor`)
/// - bit 2: `is_bda` (`0 = bounded [bound_lo, bound_hi)`, `1 = BDA`)
/// - bits 8..15: `elem_bytes` (`1 | 2 | 4`)
/// - bits 16..23: `elems_per_lane` (`4 | 8 | 16 | 32 | 64`)
#[allow(clippy::too_many_arguments)]
pub extern "C" fn vrooom_coopmat_load_store(
    mat_strip_ptr: *mut u8,
    base_addr: u64,
    bound_lo: u64,
    bound_hi: u64,
    stride_bytes: u64,
    strip_elem_start: u32,
    exec_mask_ptr: *const i32,
    flags: u32,
) {
    if mat_strip_ptr.is_null() || exec_mask_ptr.is_null() {
        return;
    }
    let is_store = (flags & 1) != 0;
    let col_major = (flags & 2) != 0;
    let is_bda = (flags & 4) != 0;
    let eb = ((flags >> 8) & 0xFF) as usize;
    let elems_per_lane = ((flags >> 16) & 0xFF) as usize;
    if !matches!(eb, 1 | 2 | 4) || elems_per_lane == 0 || elems_per_lane > 64 {
        return;
    }
    let lane_bytes = elems_per_lane * eb;
    let mask = unsafe { *(exec_mask_ptr as *const [i32; 4]) };
    let all_active = mask[0] != 0 && mask[1] != 0 && mask[2] != 0 && mask[3] != 0;
    let start = strip_elem_start as usize;

    // Fast path: all 4 lanes active, whole-row aligned slices (`elems_per_lane % 16 == 0`,
    // i.e. G = 4/8/16), with upfront per-row (RowMajor) or per-column (ColumnMajor) validation!
    if all_active && (start & 15) == 0 && (elems_per_lane & 15) == 0 {
        let total_rows = (4 * elems_per_lane) / 16;
        let first_row = start / 16;
        if first_row + total_rows <= 16 {
            if !col_major {
                let row_bytes = 16 * eb;
                let mut all_rows_ok = true;
                for dr in 0..total_rows {
                    let r = first_row + dr;
                    let Some(row_off) = (r as u64).checked_mul(stride_bytes) else {
                        all_rows_ok = false;
                        break;
                    };
                    let Some(row_addr) = base_addr.checked_add(row_off) else {
                        all_rows_ok = false;
                        break;
                    };
                    if !ptr_range_valid(row_addr, row_bytes as u64, bound_lo, bound_hi, is_bda) {
                        all_rows_ok = false;
                        break;
                    }
                }
                if all_rows_ok {
                    for dr in 0..total_rows {
                        let r = first_row + dr;
                        let row_addr =
                            base_addr.wrapping_add((r as u64).wrapping_mul(stride_bytes));
                        unsafe {
                            let dst_off = mat_strip_ptr.add(dr * row_bytes);
                            if is_store {
                                core::ptr::copy_nonoverlapping(
                                    dst_off,
                                    row_addr as *mut u8,
                                    row_bytes,
                                );
                            } else {
                                core::ptr::copy_nonoverlapping(
                                    row_addr as *const u8,
                                    dst_off,
                                    row_bytes,
                                );
                            }
                        }
                    }
                    return;
                }
            } else {
                // ColumnMajor fast transpose: validate each of the 16 columns once for
                // `[first_row .. first_row + total_rows)` instead of 256 per-element checks.
                let col_slice_bytes = (total_rows * eb) as u64;
                let row_base_off = (first_row * eb) as u64;
                let mut col_addrs = [0u64; 16];
                let mut all_cols_ok = true;
                for (c, slot) in col_addrs.iter_mut().enumerate() {
                    let Some(col_addr) = (c as u64)
                        .checked_mul(stride_bytes)
                        .and_then(|co| co.checked_add(row_base_off))
                        .and_then(|off| base_addr.checked_add(off))
                    else {
                        all_cols_ok = false;
                        break;
                    };
                    if !ptr_range_valid(col_addr, col_slice_bytes, bound_lo, bound_hi, is_bda) {
                        all_cols_ok = false;
                        break;
                    }
                    *slot = col_addr;
                }
                if all_cols_ok {
                    unsafe {
                        match (eb, is_store) {
                            (2, false) => {
                                let dst = mat_strip_ptr as *mut u16;
                                for (c, &ca) in col_addrs.iter().enumerate() {
                                    let src = ca as *const u16;
                                    for dr in 0..total_rows {
                                        dst.add(dr * 16 + c)
                                            .write_unaligned(src.add(dr).read_unaligned());
                                    }
                                }
                            }
                            (2, true) => {
                                let src = mat_strip_ptr as *const u16;
                                for (c, &ca) in col_addrs.iter().enumerate() {
                                    let dst = ca as *mut u16;
                                    for dr in 0..total_rows {
                                        dst.add(dr)
                                            .write_unaligned(src.add(dr * 16 + c).read_unaligned());
                                    }
                                }
                            }
                            (4, false) => {
                                let dst = mat_strip_ptr as *mut u32;
                                for (c, &ca) in col_addrs.iter().enumerate() {
                                    let src = ca as *const u32;
                                    for dr in 0..total_rows {
                                        dst.add(dr * 16 + c)
                                            .write_unaligned(src.add(dr).read_unaligned());
                                    }
                                }
                            }
                            (4, true) => {
                                let src = mat_strip_ptr as *const u32;
                                for (c, &ca) in col_addrs.iter().enumerate() {
                                    let dst = ca as *mut u32;
                                    for dr in 0..total_rows {
                                        dst.add(dr)
                                            .write_unaligned(src.add(dr * 16 + c).read_unaligned());
                                    }
                                }
                            }
                            (1, false) => {
                                for (c, &ca) in col_addrs.iter().enumerate() {
                                    let src = ca as *const u8;
                                    for dr in 0..total_rows {
                                        *mat_strip_ptr.add(dr * 16 + c) = *src.add(dr);
                                    }
                                }
                            }
                            (1, true) => {
                                for (c, &ca) in col_addrs.iter().enumerate() {
                                    let dst = ca as *mut u8;
                                    for dr in 0..total_rows {
                                        *dst.add(dr) = *mat_strip_ptr.add(dr * 16 + c);
                                    }
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    return;
                }
            }
        }
    }

    // General path: handles ColumnMajor, partial exec_mask, sub-row G=32/64 slices, and OOB robust access.
    for lane in 0..4usize {
        let lane_ptr = unsafe { mat_strip_ptr.add(lane * lane_bytes) };
        if mask[lane] == 0 {
            if !is_store {
                unsafe {
                    core::ptr::write_bytes(lane_ptr, 0, lane_bytes);
                }
            }
            continue;
        }
        for i in 0..elems_per_lane {
            let flat = start + lane * elems_per_lane + i;
            if flat >= 256 {
                break;
            }
            let r = flat / 16;
            let c = flat % 16;
            let (major, minor) = if col_major { (c, r) } else { (r, c) };
            let addr_opt = (major as u64)
                .checked_mul(stride_bytes)
                .and_then(|mo| mo.checked_add((minor * eb) as u64))
                .and_then(|off| base_addr.checked_add(off));
            let local_ptr = unsafe { lane_ptr.add(i * eb) };
            if let Some(addr) = addr_opt {
                if ptr_range_valid(addr, eb as u64, bound_lo, bound_hi, is_bda) {
                    unsafe {
                        if is_store {
                            core::ptr::copy_nonoverlapping(local_ptr, addr as *mut u8, eb);
                        } else {
                            core::ptr::copy_nonoverlapping(addr as *const u8, local_ptr, eb);
                        }
                    }
                    continue;
                }
            }
            if !is_store {
                unsafe {
                    core::ptr::write_bytes(local_ptr, 0, eb);
                }
            }
        }
    }
}

/// Splat per-lane scalar values `[u32; 4]` into a strip's coopmat buffer (handles
/// `OpCompositeConstruct` / `OpConstantComposite` single-constituent splat).
/// For `COOPMAT_ELEM_F16`, `vals_ptr` holds `f32` bits per lane which are rounded to binary16
/// (matching VROOOM's internal `F32X4` SSA representation for `OpTypeFloat 16`).
pub extern "C" fn vrooom_coopmat_splat(
    dst_ptr: *mut u8,
    vals_ptr: *const u32,
    elem_kind: u32,
    elems_per_lane: u32,
    rtz_16: u32,
) {
    if dst_ptr.is_null() || vals_ptr.is_null() {
        return;
    }
    let l = (elems_per_lane as usize).min(64);
    let vals = unsafe { *(vals_ptr as *const [u32; 4]) };
    match elem_kind {
        COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8 => {
            for (lane, &v) in vals.iter().enumerate() {
                unsafe {
                    core::ptr::write_bytes(dst_ptr.add(lane * l), v as u8, l);
                }
            }
        }
        COOPMAT_ELEM_F16 => {
            let dst16 = dst_ptr as *mut u16;
            for (lane, &v) in vals.iter().enumerate() {
                let f = f32::from_bits(v);
                let h = if rtz_16 != 0 {
                    vrooom_f32_to_f16_rtz(f) as u16
                } else {
                    f32_to_f16_bits(f)
                };
                for i in 0..l {
                    unsafe {
                        dst16.add(lane * l + i).write_unaligned(h);
                    }
                }
            }
        }
        _ => {
            let dst32 = dst_ptr as *mut u32;
            for (lane, &v) in vals.iter().enumerate() {
                for i in 0..l {
                    unsafe {
                        dst32.add(lane * l + i).write_unaligned(v);
                    }
                }
            }
        }
    }
}

/// Lane-masked copy of a strip's coopmat backing (`dst[lane] = mask[lane] ? src[lane] : dst[lane]`).
pub extern "C" fn vrooom_coopmat_masked_copy(
    dst_ptr: *mut u8,
    src_ptr: *const u8,
    mask_ptr: *const i32,
    bytes_per_lane: u32,
) {
    if dst_ptr.is_null() || src_ptr.is_null() {
        return;
    }
    let lb = (bytes_per_lane as usize).min(256);
    if mask_ptr.is_null() {
        unsafe {
            core::ptr::copy(src_ptr, dst_ptr, lb * 4);
        }
        return;
    }
    let mask = unsafe { *(mask_ptr as *const [i32; 4]) };
    for (lane, &m) in mask.iter().enumerate() {
        if m != 0 {
            unsafe {
                core::ptr::copy(src_ptr.add(lane * lb), dst_ptr.add(lane * lb), lb);
            }
        }
    }
}

/// Per-lane `OpSelect` on two strip coopmat buffers (`dst[lane] = cond[lane] ? a[lane] : b[lane]`).
pub extern "C" fn vrooom_coopmat_select(
    dst_ptr: *mut u8,
    cond_ptr: *const i32,
    a_ptr: *const u8,
    b_ptr: *const u8,
    bytes_per_lane: u32,
) {
    if dst_ptr.is_null() || cond_ptr.is_null() || a_ptr.is_null() || b_ptr.is_null() {
        return;
    }
    let lb = (bytes_per_lane as usize).min(256);
    let cond = unsafe { *(cond_ptr as *const [i32; 4]) };
    for (lane, &c) in cond.iter().enumerate() {
        let src = if c != 0 { a_ptr } else { b_ptr };
        unsafe {
            core::ptr::copy(src.add(lane * lb), dst_ptr.add(lane * lb), lb);
        }
    }
}

#[inline(always)]
unsafe fn read_elem_bits(ptr: *const u8, idx: usize, kind: u32) -> u32 {
    match kind {
        COOPMAT_ELEM_I8 => (*ptr.add(idx) as i8) as i32 as u32,
        COOPMAT_ELEM_U8 => *ptr.add(idx) as u32,
        COOPMAT_ELEM_F16 => {
            let h = (ptr as *const u16).add(idx).read_unaligned();
            f16_to_f32_bits(h).to_bits()
        }
        _ => (ptr as *const u32).add(idx).read_unaligned(),
    }
}

#[inline(always)]
unsafe fn write_elem_bits(ptr: *mut u8, idx: usize, kind: u32, bits: u32, rtz_16: bool) {
    match kind {
        COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8 => {
            *ptr.add(idx) = bits as u8;
        }
        COOPMAT_ELEM_F16 => {
            let f = f32::from_bits(bits);
            let h = if rtz_16 {
                vrooom_f32_to_f16_rtz(f) as u16
            } else {
                f32_to_f16_bits(f)
            };
            (ptr as *mut u16).add(idx).write_unaligned(h);
        }
        _ => {
            (ptr as *mut u32).add(idx).write_unaligned(bits);
        }
    }
}

/// Convert `f64` directly to IEEE-754 binary16 bits using round-toward-zero (RTZ),
/// avoiding double rounding through `f32` and clamping finite overflow to `±65504.0` (`0x7BFF`).
#[inline]
fn f64_to_f16_rtz_bits(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return if mant != 0 {
            sign | 0x7E00 | ((mant >> 42) as u16)
        } else {
            sign | 0x7C00
        };
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7BFF;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | (1u64 << 52);
        let hmant = full_mant >> (42 + shift);
        return sign | (hmant as u16);
    }
    let hexp = (unbiased + 15) as u32;
    let hmant = mant >> 42;
    sign | ((hexp << 10) as u16) | (hmant as u16)
}

/// Element-wise unary op & conversion helper on strip coopmat buffers (`4 * elems_per_lane`).
pub extern "C" fn vrooom_coopmat_ewise_unop(
    dst_ptr: *mut u8,
    src_ptr: *const u8,
    op: u32,
    src_kind: u32,
    dst_kind: u32,
    elems_per_lane: u32,
) {
    if dst_ptr.is_null() || src_ptr.is_null() {
        return;
    }
    let total = (elems_per_lane as usize).min(64) * 4;
    let op_code = op & 0xFFFF;
    if op_code == COOPMAT_UNOP_BITCAST {
        let sb = elem_bytes_for_kind(src_kind);
        let db = elem_bytes_for_kind(dst_kind);
        if sb == db {
            unsafe {
                core::ptr::copy(src_ptr, dst_ptr, total * sb);
            }
            return;
        }
    }
    let rtz_16 = (op & 0x1_0000) != 0 || op_code == COOPMAT_UNOP_FCONVERT_RTZ;
    for i in 0..total {
        unsafe {
            let s = read_elem_bits(src_ptr, i, src_kind);
            let out_bits: u32 = match op_code {
                COOPMAT_UNOP_FNEG => {
                    if src_kind == COOPMAT_ELEM_F16 && dst_kind == COOPMAT_ELEM_F16 {
                        let h = (src_ptr as *const u16).add(i).read_unaligned() ^ 0x8000;
                        (dst_ptr as *mut u16).add(i).write_unaligned(h);
                        continue;
                    }
                    (-f32::from_bits(s)).to_bits()
                }
                COOPMAT_UNOP_SNEG => (s as i32).wrapping_neg() as u32,
                COOPMAT_UNOP_FCONVERT | COOPMAT_UNOP_FCONVERT_RTZ => s,
                COOPMAT_UNOP_SCONVERT => {
                    let sv = match src_kind {
                        COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8 => (s as i8) as i32,
                        _ => s as i32,
                    };
                    sv as u32
                }
                COOPMAT_UNOP_UCONVERT => match src_kind {
                    COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8 => s & 0xFF,
                    _ => s,
                },
                COOPMAT_UNOP_STOF => {
                    let sv = match src_kind {
                        COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8 => (s as i8) as i32,
                        _ => s as i32,
                    };
                    if rtz_16 && dst_kind == COOPMAT_ELEM_F16 {
                        let h = f64_to_f16_rtz_bits(sv as f64);
                        (dst_ptr as *mut u16).add(i).write_unaligned(h);
                        continue;
                    }
                    (sv as f32).to_bits()
                }
                COOPMAT_UNOP_UTOF => {
                    let uv = match src_kind {
                        COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8 => s & 0xFF,
                        _ => s,
                    };
                    if rtz_16 && dst_kind == COOPMAT_ELEM_F16 {
                        let h = f64_to_f16_rtz_bits(uv as f64);
                        (dst_ptr as *mut u16).add(i).write_unaligned(h);
                        continue;
                    }
                    (uv as f32).to_bits()
                }
                COOPMAT_UNOP_FTOS => {
                    let f = f32::from_bits(s);
                    let iv = if dst_kind == COOPMAT_ELEM_I8 || dst_kind == COOPMAT_ELEM_U8 {
                        (f as i8) as i32
                    } else {
                        f as i32
                    };
                    iv as u32
                }
                COOPMAT_UNOP_FTOU => {
                    let f = f32::from_bits(s);
                    if dst_kind == COOPMAT_ELEM_I8 || dst_kind == COOPMAT_ELEM_U8 {
                        (f as u8) as u32
                    } else {
                        f as u32
                    }
                }
                _ => s,
            };
            write_elem_bits(dst_ptr, i, dst_kind, out_bits, rtz_16);
        }
    }
}

/// Element-wise binary op helper on strip coopmat buffers (`dst = op(a, b)`).
/// When `b_is_per_lane_scalar != 0`, `b_ptr` points to `[u32; 4]` (one scalar per lane,
/// e.g. for `OpMatrixTimesScalar` where `f16` scalar is passed as `f32` bits).
#[allow(clippy::too_many_arguments)]
pub extern "C" fn vrooom_coopmat_ewise_binop(
    dst_ptr: *mut u8,
    a_ptr: *const u8,
    b_ptr: *const u8,
    op: u32,
    elem_kind: u32,
    elems_per_lane: u32,
    b_is_per_lane_scalar: u32,
    rtz_16: u32,
) {
    if dst_ptr.is_null() || a_ptr.is_null() || b_ptr.is_null() {
        return;
    }
    let l = (elems_per_lane as usize).min(64);
    let rtz = rtz_16 != 0;
    let b_scalars = if b_is_per_lane_scalar != 0 {
        unsafe { *(b_ptr as *const [u32; 4]) }
    } else {
        [0u32; 4]
    };
    for lane in 0..4usize {
        for j in 0..l {
            let idx = lane * l + j;
            unsafe {
                let av = read_elem_bits(a_ptr, idx, elem_kind);
                let bv = if b_is_per_lane_scalar != 0 {
                    b_scalars[lane]
                } else {
                    read_elem_bits(b_ptr, idx, elem_kind)
                };
                let res: u32 = match op {
                    COOPMAT_BINOP_FADD => {
                        if rtz && elem_kind == COOPMAT_ELEM_F16 {
                            let h = f64_to_f16_rtz_bits(
                                (f32::from_bits(av) as f64) + (f32::from_bits(bv) as f64),
                            );
                            (dst_ptr as *mut u16).add(idx).write_unaligned(h);
                            continue;
                        }
                        (f32::from_bits(av) + f32::from_bits(bv)).to_bits()
                    }
                    COOPMAT_BINOP_FSUB => {
                        if rtz && elem_kind == COOPMAT_ELEM_F16 {
                            let h = f64_to_f16_rtz_bits(
                                (f32::from_bits(av) as f64) - (f32::from_bits(bv) as f64),
                            );
                            (dst_ptr as *mut u16).add(idx).write_unaligned(h);
                            continue;
                        }
                        (f32::from_bits(av) - f32::from_bits(bv)).to_bits()
                    }
                    COOPMAT_BINOP_FMUL => (f32::from_bits(av) * f32::from_bits(bv)).to_bits(),
                    COOPMAT_BINOP_FDIV => (f32::from_bits(av) / f32::from_bits(bv)).to_bits(),
                    COOPMAT_BINOP_IADD => av.wrapping_add(bv),
                    COOPMAT_BINOP_ISUB => av.wrapping_sub(bv),
                    COOPMAT_BINOP_IMUL => av.wrapping_mul(bv),
                    COOPMAT_BINOP_SDIV => {
                        let a_s = if elem_kind == COOPMAT_ELEM_I8 || elem_kind == COOPMAT_ELEM_U8 {
                            (av as i8) as i32
                        } else {
                            av as i32
                        };
                        let b_s = if elem_kind == COOPMAT_ELEM_I8 || elem_kind == COOPMAT_ELEM_U8 {
                            (bv as i8) as i32
                        } else {
                            bv as i32
                        };
                        if b_s == 0 {
                            0
                        } else {
                            a_s.wrapping_div(b_s) as u32
                        }
                    }
                    COOPMAT_BINOP_UDIV => {
                        let a_u = if elem_kind == COOPMAT_ELEM_I8 || elem_kind == COOPMAT_ELEM_U8 {
                            av & 0xFF
                        } else {
                            av
                        };
                        let b_u = if elem_kind == COOPMAT_ELEM_I8 || elem_kind == COOPMAT_ELEM_U8 {
                            bv & 0xFF
                        } else {
                            bv
                        };
                        a_u.checked_div(b_u).unwrap_or(0)
                    }
                    _ => av,
                };
                write_elem_bits(dst_ptr, idx, elem_kind, res, rtz);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn supported_host_levels() -> Vec<fearless_simd::Level> {
        let mut levels = vec![fearless_simd::Level::baseline()];
        let cur = fearless_simd::Level::new();
        levels.push(cur);
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(l) = cur.as_sse2() {
                levels.push(fearless_simd::Level::Sse2(l));
            }
            if let Some(l) = cur.as_sse4_2() {
                levels.push(fearless_simd::Level::Sse4_2(l));
            }
            if let Some(l) = cur.as_avx2() {
                levels.push(fearless_simd::Level::Avx2(l));
            }
            if let Some(l) = cur.as_avx512() {
                levels.push(fearless_simd::Level::Avx512(l));
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if let Some(l) = cur.as_neon() {
                levels.push(fearless_simd::Level::Neon(l));
            }
        }
        levels
    }

    #[test]
    fn coopmat_f32_and_f16_muladd_matches_scalar_across_all_simd_levels() {
        let mut a = [0.0f32; 256];
        let mut b = [0.0f32; 256];
        let mut c = [0.0f32; 256];
        for i in 0..256 {
            a[i] = ((i as i32 * 13 % 29) - 14) as f32 * 0.25;
            b[i] = ((i as i32 * 7 % 23) - 11) as f32 * 0.25;
            c[i] = ((i as i32 * 5 % 17) - 8) as f32 * 0.5;
        }
        let mut ref_out = [0.0f32; 256];
        for r in 0..16 {
            for col in 0..16 {
                let mut acc = c[r * 16 + col];
                for k in 0..16 {
                    acc = a[r * 16 + k].mul_add(b[k * 16 + col], acc);
                }
                ref_out[r * 16 + col] = acc;
            }
        }
        for lvl in supported_host_levels() {
            let mut out = [0.0f32; 256];
            dispatch_muladd_f32_16x16x16(lvl, &a, &b, &c, &mut out);
            for i in 0..256 {
                let diff = (out[i] - ref_out[i]).abs();
                assert!(
                    diff <= 1e-4,
                    "level={lvl:?} idx={i}: got {} ref {}",
                    out[i],
                    ref_out[i]
                );
            }
        }

        // F16×F16+F32->F32 & F16×F16+F16->F16 roundtrip.
        let mut a_h = [0u16; 256];
        let mut b_h = [0u16; 256];
        let mut c_h = [0u16; 256];
        for i in 0..256 {
            a_h[i] = f32_to_f16_bits(a[i]);
            b_h[i] = f32_to_f16_bits(b[i]);
            c_h[i] = f32_to_f16_bits(c[i]);
        }
        let mut out_f32 = [0.0f32; 256];
        vrooom_coopmat_muladd_f16_f32(a_h.as_ptr(), b_h.as_ptr(), c.as_ptr(), out_f32.as_mut_ptr());
        for i in 0..256 {
            assert!((out_f32[i] - ref_out[i]).abs() <= 1e-3);
        }
        let mut out_f16 = [0u16; 256];
        vrooom_coopmat_muladd_f16_f16(
            a_h.as_ptr(),
            b_h.as_ptr(),
            c_h.as_ptr(),
            out_f16.as_mut_ptr(),
            0,
        );
        for i in 0..256 {
            assert!((f16_to_f32_bits(out_f16[i]) - ref_out[i]).abs() <= 0.125);
        }
    }

    #[test]
    fn coopmat_i8_i32_muladd_wrapping_saturating_and_mixed_signedness() {
        let mut a = [0u8; 256];
        let mut b = [0u8; 256];
        let mut c = [0u32; 256];
        for i in 0..256 {
            a[i] = (i.wrapping_mul(37).wrapping_add(131)) as u8;
            b[i] = (i.wrapping_mul(53).wrapping_add(197)) as u8;
            c[i] = match i % 4 {
                0 => i32::MAX as u32 - 5,
                1 => i32::MIN as u32 + 5,
                2 => u32::MAX - 10,
                _ => 42,
            };
        }
        for flags in 0..32u32 {
            let a_s = (flags & COOPMAT_OP_A_SIGNED) != 0;
            let b_s = (flags & COOPMAT_OP_B_SIGNED) != 0;
            let c_s = (flags & COOPMAT_OP_C_SIGNED) != 0;
            let r_s = (flags & COOPMAT_OP_R_SIGNED) != 0;
            let sat = (flags & COOPMAT_OP_SATURATING) != 0;

            let mut out = [0u32; 256];
            vrooom_coopmat_muladd_i8_i32(
                a.as_ptr(),
                b.as_ptr(),
                c.as_ptr(),
                out.as_mut_ptr(),
                flags,
            );

            for r in 0..16 {
                for col in 0..16 {
                    let idx = r * 16 + col;
                    let mut sum: i64 = if c_s {
                        (c[idx] as i32) as i64
                    } else {
                        c[idx] as i64
                    };
                    for k in 0..16 {
                        let av = if a_s {
                            (a[r * 16 + k] as i8) as i64
                        } else {
                            a[r * 16 + k] as i64
                        };
                        let bv = if b_s {
                            (b[k * 16 + col] as i8) as i64
                        } else {
                            b[k * 16 + col] as i64
                        };
                        sum += av * bv;
                    }
                    let expected = if sat {
                        if r_s {
                            sum.clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32
                        } else {
                            sum.clamp(0, u32::MAX as i64) as u32
                        }
                    } else {
                        (sum as i32) as u32
                    };
                    assert_eq!(out[idx], expected, "flags={flags:#x} idx={idx}");
                }
            }
        }
    }

    #[test]
    fn unpack_f16_tile_simd_is_bit_exact_for_all_65536_values() {
        for lvl in supported_host_levels() {
            for block in 0..256usize {
                let mut src = [0u16; 256];
                for i in 0..256 {
                    src[i] = (block * 256 + i) as u16;
                }
                let mut got = [0.0f32; 256];
                fearless_simd::dispatch!(lvl, simd => {
                    unpack_f16_tile_simd(simd, &src, &mut got);
                });
                for i in 0..256 {
                    let want = f16_to_f32_bits(src[i]);
                    assert_eq!(
                        got[i].to_bits(),
                        want.to_bits(),
                        "lvl={lvl:?} h=0x{:04x}: got=0x{:08x} want=0x{:08x}",
                        src[i],
                        got[i].to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn coopmat_col_major_fast_load_store_matches_scalar_general_path() {
        // Test F16 (eb=2) and F32 (eb=4) ColumnMajor with G=8 (elems_per_lane=32, 2 strips).
        let stride_u16 = 20usize; // padded stride > 16
        let mut src_mem = vec![0u16; 16 * stride_u16];
        for c in 0..16 {
            for r in 0..16 {
                src_mem[c * stride_u16 + r] = ((r * 16 + c) * 13 + 7) as u16;
            }
        }
        let mut fast_mat = [0u16; 256];
        let mut ref_mat = [0u16; 256];
        let all_on = [-1i32; 4];
        let flags = (1u32 << 1) | (2u32 << 8) | (32u32 << 16); // col_major, eb=2, elems=32
        let base = src_mem.as_ptr() as u64;
        let hi = base + (src_mem.len() * 2) as u64;
        for strip in 0..2u32 {
            // Fast path (all_active, elems_per_lane=32, start=0 or 128)
            vrooom_coopmat_load_store(
                unsafe { (fast_mat.as_mut_ptr() as *mut u8).add(strip as usize * 256) },
                base,
                base,
                hi,
                (stride_u16 * 2) as u64,
                strip * 128,
                all_on.as_ptr(),
                flags,
            );
            // Force general path via lane-by-lane masks
            for lane in 0..4usize {
                let mut m = [0i32; 4];
                m[lane] = -1;
                let mut tmp = [0u16; 128];
                vrooom_coopmat_load_store(
                    tmp.as_mut_ptr() as *mut u8,
                    base,
                    base,
                    hi,
                    (stride_u16 * 2) as u64,
                    strip * 128,
                    m.as_ptr(),
                    flags,
                );
                ref_mat[strip as usize * 128 + lane * 32..strip as usize * 128 + (lane + 1) * 32]
                    .copy_from_slice(&tmp[lane * 32..(lane + 1) * 32]);
            }
        }
        assert_eq!(fast_mat, ref_mat);
    }

    #[test]
    fn coopmat_muladd_unaligned_pointers_and_f16_rtz_rounding() {
        // P1 #10: All 4 muladd helpers must accept 1B-misaligned pointers without typed-pointer
        // alignment UB or debug assertions, matching aligned reference outputs bit-for-bit.
        let mut a_f32 = [0.0f32; 256];
        let mut b_f32 = [0.0f32; 256];
        let mut c_f32 = [0.0f32; 256];
        for i in 0..256 {
            a_f32[i] = ((i % 13) as f32 - 6.0) * 0.25;
            b_f32[i] = ((i % 11) as f32 - 5.0) * 0.5;
            c_f32[i] = (i as f32) * 0.125;
        }
        let mut ref_f32 = [0.0f32; 256];
        vrooom_coopmat_muladd_f32(
            a_f32.as_ptr(),
            b_f32.as_ptr(),
            c_f32.as_ptr(),
            ref_f32.as_mut_ptr(),
        );
        let copy_unaligned = |src: &[u8]| -> Vec<u8> {
            let mut v = vec![0xAAu8; src.len() + 2];
            v[1..1 + src.len()].copy_from_slice(src);
            v
        };
        let ua_f32 = copy_unaligned(unsafe {
            core::slice::from_raw_parts(a_f32.as_ptr() as *const u8, 256 * 4)
        });
        let ub_f32 = copy_unaligned(unsafe {
            core::slice::from_raw_parts(b_f32.as_ptr() as *const u8, 256 * 4)
        });
        let uc_f32 = copy_unaligned(unsafe {
            core::slice::from_raw_parts(c_f32.as_ptr() as *const u8, 256 * 4)
        });
        let mut ud_f32 = vec![0u8; 256 * 4 + 2];
        vrooom_coopmat_muladd_f32(
            unsafe { ua_f32.as_ptr().add(1) as *const f32 },
            unsafe { ub_f32.as_ptr().add(1) as *const f32 },
            unsafe { uc_f32.as_ptr().add(1) as *const f32 },
            unsafe { ud_f32.as_mut_ptr().add(1) as *mut f32 },
        );
        let ref_f32_bytes =
            unsafe { core::slice::from_raw_parts(ref_f32.as_ptr() as *const u8, 256 * 4) };
        assert_eq!(&ud_f32[1..1 + 256 * 4], ref_f32_bytes);

        // F16 x F16 + F16: test both unaligned pointers AND RTE (rtz=0) vs RTZ (rtz=1).
        // 1.0 (0x3C00) + 0.000732421875 (1.5 * 2^-11 = 0x1200):
        // exact sum = 1.0 + 0.75 * 2^-10 -> RTE rounds up to 0x3C01, RTZ truncates to 0x3C00!
        let mut a_f16 = [0u16; 256];
        let mut b_f16 = [0u16; 256];
        let mut c_f16 = [0u16; 256];
        a_f16[0] = 0x3C00; // 1.0
        b_f16[0] = 0x1200; // 0.000732421875
        c_f16[0] = 0x3C00; // 1.0
        let ua_f16 = copy_unaligned(unsafe {
            core::slice::from_raw_parts(a_f16.as_ptr() as *const u8, 256 * 2)
        });
        let ub_f16 = copy_unaligned(unsafe {
            core::slice::from_raw_parts(b_f16.as_ptr() as *const u8, 256 * 2)
        });
        let uc_f16 = copy_unaligned(unsafe {
            core::slice::from_raw_parts(c_f16.as_ptr() as *const u8, 256 * 2)
        });
        let mut ud_rte = vec![0u8; 256 * 2 + 2];
        let mut ud_rtz = vec![0u8; 256 * 2 + 2];
        vrooom_coopmat_muladd_f16_f16(
            unsafe { ua_f16.as_ptr().add(1) as *const u16 },
            unsafe { ub_f16.as_ptr().add(1) as *const u16 },
            unsafe { uc_f16.as_ptr().add(1) as *const u16 },
            unsafe { ud_rte.as_mut_ptr().add(1) as *mut u16 },
            0,
        );
        vrooom_coopmat_muladd_f16_f16(
            unsafe { ua_f16.as_ptr().add(1) as *const u16 },
            unsafe { ub_f16.as_ptr().add(1) as *const u16 },
            unsafe { uc_f16.as_ptr().add(1) as *const u16 },
            unsafe { ud_rtz.as_mut_ptr().add(1) as *mut u16 },
            1,
        );
        let rte0 = u16::from_ne_bytes([ud_rte[1], ud_rte[2]]);
        let rtz0 = u16::from_ne_bytes([ud_rtz[1], ud_rtz[2]]);
        assert_eq!(rte0, 0x3C01, "F16 RTE should round 1.0 + 0.75 ULP up");
        assert_eq!(
            rtz0, 0x3C00,
            "F16 RTZ should truncate 1.0 + 0.75 ULP toward zero"
        );

        // F16 x F16 + F32 unaligned
        let mut ud_f16_f32 = vec![0u8; 256 * 4 + 2];
        vrooom_coopmat_muladd_f16_f32(
            unsafe { ua_f16.as_ptr().add(1) as *const u16 },
            unsafe { ub_f16.as_ptr().add(1) as *const u16 },
            unsafe { uc_f32.as_ptr().add(1) as *const f32 },
            unsafe { ud_f16_f32.as_mut_ptr().add(1) as *mut f32 },
        );
        let got_f16_f32 = f32::from_ne_bytes(ud_f16_f32[1..5].try_into().unwrap());
        assert!((got_f16_f32 - 0.000_732_421_9).abs() < 1e-6);

        // I8 x I8 + I32 unaligned
        let a_i8 = [3u8; 256];
        let b_i8 = [4u8; 256];
        let c_i32 = [10u32; 256];
        let uc_i32 = copy_unaligned(unsafe {
            core::slice::from_raw_parts(c_i32.as_ptr() as *const u8, 256 * 4)
        });
        let mut ud_i32 = vec![0u8; 256 * 4 + 2];
        vrooom_coopmat_muladd_i8_i32(
            a_i8.as_ptr(),
            b_i8.as_ptr(),
            unsafe { uc_i32.as_ptr().add(1) as *const u32 },
            unsafe { ud_i32.as_mut_ptr().add(1) as *mut u32 },
            0x0F,
        );
        let got_i32 = u32::from_ne_bytes(ud_i32[1..5].try_into().unwrap());
        assert_eq!(got_i32, 10 + 16 * 3 * 4);
    }
}
