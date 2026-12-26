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

//! VROOOM Raster Operations (ROP), Depth/Stencil, MSAA4 Resolve, Hi-Z, and Fast-Clear crate.
//!
//! Zero-WSI, zero-Cranelift crate containing:
//! - [`types`]: [`ActiveAttachment`], [`ColorBlendState`], [`FastClearPlane`], [`FastClearTable`],
//!   and [`MsaaPackedTable`].
//! - [`rop`]: Quad-linear tile caches (`TileU32`, `TileMsaa4`, `TileMsaa4S8`), color format
//!   pack/unpack & sRGB LUTs, portable `fearless_simd` blend/ROP wave writers, and MSAA4 resolves.
//! - [`depth_stencil`]: Depth/stencil format helpers, quantized D16/D24/D32F/S8 wave tests,
//!   depth bounds, MSAA4 depth/stencil execution & resolve, and hierarchical-Z (`HiZTable`).
//! - [`blit`]: Portable `fearless_simd` 2×2 downsample and row blit helpers.

pub mod blit;
pub mod depth_stencil;
pub mod rop;
pub mod types;

pub use types::{
    ActiveAttachment, ColorBlendState, FastClearPlane, FastClearTable, MsaaPackedTable,
};

/// Cached runtime SIMD level detected once per process via `fearless_simd::Level::new()`.
#[inline(always)]
pub fn simd_level() -> fearless_simd::Level {
    fearless_simd::Level::new()
}

/// Generate a direct `#[target_feature]` dispatcher around a portable `#[inline(always)]`
/// `fearless_simd` kernel `impl_fn<S: Simd, const ...>(simd: S, args...) -> Ret`.
///
/// Unlike `fearless_simd::dispatch!`, arguments are passed directly in registers to the
/// specialized `#[target_feature]` function (zero closure capture indirection), and on
/// `aarch64` NEON is invoked directly with zero runtime branch.
#[macro_export]
macro_rules! define_simd_dispatch {
    (
        $(#[$meta:meta])*
        $vis:vis unsafe fn $name:ident (
            $($arg:ident : $arg_ty:ty),* $(,)?
        ) $(-> $ret:ty)? => $impl_fn:ident
    ) => {
        $(#[$meta])*
        #[inline]
        $vis unsafe fn $name($($arg : $arg_ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(
                    enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
                )]
                unsafe fn run_avx512($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::x86::Avx512::assume_supported(), $($arg),*)
                }
                #[target_feature(
                    enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
                )]
                unsafe fn run_avx2($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::x86::Avx2::assume_supported(), $($arg),*)
                }
                #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
                unsafe fn run_sse42($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::x86::Sse4_2::assume_supported(), $($arg),*)
                }
                #[target_feature(enable = "fxsr,sse,sse2")]
                unsafe fn run_sse2($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::x86::Sse2::assume_supported(), $($arg),*)
                }
                match $crate::simd_level() {
                    fearless_simd::Level::Avx2(_) => run_avx2($($arg),*),
                    fearless_simd::Level::Avx512(_) => run_avx512($($arg),*),
                    fearless_simd::Level::Sse4_2(_) => run_sse42($($arg),*),
                    _ => run_sse2($($arg),*),
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                #[target_feature(enable = "neon")]
                unsafe fn run_neon($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn(fearless_simd::aarch64::Neon::assume_supported(), $($arg),*)
                }
                run_neon($($arg),*)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                fearless_simd::dispatch!($crate::simd_level(), simd => {
                    $impl_fn(simd, $($arg),*)
                })
            }
        }
    };
    (
        $(#[$meta:meta])*
        $vis:vis unsafe fn $name:ident < $(const $c:ident : $ct:ty),+ $(,)? > (
            $($arg:ident : $arg_ty:ty),* $(,)?
        ) $(-> $ret:ty)? => $impl_fn:ident
    ) => {
        $(#[$meta])*
        #[inline]
        $vis unsafe fn $name<$(const $c : $ct),+>($($arg : $arg_ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(
                    enable = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves"
                )]
                unsafe fn run_avx512<$(const $c : $ct),+>($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn::<fearless_simd::x86::Avx512, $($c),+>(
                        fearless_simd::x86::Avx512::assume_supported(),
                        $($arg),*
                    )
                }
                #[target_feature(
                    enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
                )]
                unsafe fn run_avx2<$(const $c : $ct),+>($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn::<fearless_simd::x86::Avx2, $($c),+>(
                        fearless_simd::x86::Avx2::assume_supported(),
                        $($arg),*
                    )
                }
                #[target_feature(enable = "fxsr,sse4.2,cmpxchg16b,popcnt")]
                unsafe fn run_sse42<$(const $c : $ct),+>($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn::<fearless_simd::x86::Sse4_2, $($c),+>(
                        fearless_simd::x86::Sse4_2::assume_supported(),
                        $($arg),*
                    )
                }
                #[target_feature(enable = "fxsr,sse,sse2")]
                unsafe fn run_sse2<$(const $c : $ct),+>($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn::<fearless_simd::x86::Sse2, $($c),+>(
                        fearless_simd::x86::Sse2::assume_supported(),
                        $($arg),*
                    )
                }
                match $crate::simd_level() {
                    fearless_simd::Level::Avx2(_) => run_avx2::<$($c),+>($($arg),*),
                    fearless_simd::Level::Avx512(_) => run_avx512::<$($c),+>($($arg),*),
                    fearless_simd::Level::Sse4_2(_) => run_sse42::<$($c),+>($($arg),*),
                    _ => run_sse2::<$($c),+>($($arg),*),
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                #[target_feature(enable = "neon")]
                unsafe fn run_neon<$(const $c : $ct),+>($($arg : $arg_ty),*) $(-> $ret)? {
                    $impl_fn::<fearless_simd::aarch64::Neon, $($c),+>(
                        fearless_simd::aarch64::Neon::assume_supported(),
                        $($arg),*
                    )
                }
                run_neon::<$($c),+>($($arg),*)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                fearless_simd::dispatch!($crate::simd_level(), simd => {
                    $impl_fn::<_, $($c),+>(simd, $($arg),*)
                })
            }
        }
    };
}
