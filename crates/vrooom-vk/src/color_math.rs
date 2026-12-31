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

//! IEEE-754 half-float (f16) and exact L1-resident sRGB LUT conversions shared across
//! VROOOM's ROP, texture sampler, and JIT crates.

use std::sync::OnceLock;

#[inline]
pub fn f16_to_f32_bits(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1F;
    let mant = (h as u32) & 0x03FF;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half-float -> normalized f32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign
            | 0x7C00
            | if mant != 0 {
                0x0200 | ((mant >> 13) as u16)
            } else {
                0
            };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Inf
    }
    if unbiased < -25 {
        return sign; // Underflow to signed zero
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32 + 13;
        let full_mant = mant | 0x0080_0000;
        let h_mant = (full_mant >> shift) as u16;
        let half = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        let round = u16::from(rem > half || (rem == half && (h_mant & 1) != 0));
        return sign | (h_mant + round);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let round = u16::from(rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0));
    sign | (h_exp + h_mant + round)
}

#[inline]
pub fn f32_to_f16_rtz_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign
            | 0x7C00
            | if mant != 0 {
                0x0200 | ((mant >> 13) as u16)
            } else {
                0
            };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7BFF; // RTZ clamps finite overflow to max finite f16
    }
    if unbiased < -24 {
        return sign; // Underflow to signed zero
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32 + 13;
        let h_mant = ((mant | 0x0080_0000) >> shift) as u16;
        return sign | h_mant;
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    sign | h_exp | h_mant
}

/// Exact compile-time 256-entry sRGB u8 -> linear f32 LUT (1 KiB L1-resident, zero atomics).
#[allow(clippy::excessive_precision)]
pub const SRGB_TO_LINEAR_TABLE: [f32; 256] = [
    0.000000000e+00f32,
    3.035269835e-04f32,
    6.070539671e-04f32,
    9.105809506e-04f32,
    1.214107934e-03f32,
    1.517634918e-03f32,
    1.821161901e-03f32,
    2.124688885e-03f32,
    2.428215868e-03f32,
    2.731742852e-03f32,
    3.035269835e-03f32,
    3.346535764e-03f32,
    3.676507324e-03f32,
    4.024717018e-03f32,
    4.391442037e-03f32,
    4.776953481e-03f32,
    5.181516702e-03f32,
    5.605391624e-03f32,
    6.048833023e-03f32,
    6.512090793e-03f32,
    6.995410187e-03f32,
    7.499032043e-03f32,
    8.023192985e-03f32,
    8.568125618e-03f32,
    9.134058702e-03f32,
    9.721217320e-03f32,
    1.032982303e-02f32,
    1.096009401e-02f32,
    1.161224518e-02f32,
    1.228648836e-02f32,
    1.298303234e-02f32,
    1.370208305e-02f32,
    1.444384360e-02f32,
    1.520851442e-02f32,
    1.599629337e-02f32,
    1.680737575e-02f32,
    1.764195449e-02f32,
    1.850022013e-02f32,
    1.938236096e-02f32,
    2.028856306e-02f32,
    2.121901038e-02f32,
    2.217388479e-02f32,
    2.315336618e-02f32,
    2.415763245e-02f32,
    2.518685963e-02f32,
    2.624122189e-02f32,
    2.732089164e-02f32,
    2.842603950e-02f32,
    2.955683444e-02f32,
    3.071344373e-02f32,
    3.189603307e-02f32,
    3.310476657e-02f32,
    3.433980681e-02f32,
    3.560131488e-02f32,
    3.688945040e-02f32,
    3.820437160e-02f32,
    3.954623528e-02f32,
    4.091519691e-02f32,
    4.231141062e-02f32,
    4.373502926e-02f32,
    4.518620439e-02f32,
    4.666508634e-02f32,
    4.817182423e-02f32,
    4.970656598e-02f32,
    5.126945837e-02f32,
    5.286064702e-02f32,
    5.448027644e-02f32,
    5.612849005e-02f32,
    5.780543019e-02f32,
    5.951123816e-02f32,
    6.124605423e-02f32,
    6.301001765e-02f32,
    6.480326669e-02f32,
    6.662593864e-02f32,
    6.847816984e-02f32,
    7.036009570e-02f32,
    7.227185068e-02f32,
    7.421356838e-02f32,
    7.618538148e-02f32,
    7.818742181e-02f32,
    8.021982031e-02f32,
    8.228270713e-02f32,
    8.437621154e-02f32,
    8.650046204e-02f32,
    8.865558629e-02f32,
    9.084171118e-02f32,
    9.305896285e-02f32,
    9.530746663e-02f32,
    9.758734714e-02f32,
    9.989872825e-02f32,
    1.022417331e-01f32,
    1.046164841e-01f32,
    1.070231030e-01f32,
    1.094617108e-01f32,
    1.119324278e-01f32,
    1.144353738e-01f32,
    1.169706678e-01f32,
    1.195384280e-01f32,
    1.221387722e-01f32,
    1.247718176e-01f32,
    1.274376804e-01f32,
    1.301364767e-01f32,
    1.328683216e-01f32,
    1.356333297e-01f32,
    1.384316150e-01f32,
    1.412632911e-01f32,
    1.441284709e-01f32,
    1.470272665e-01f32,
    1.499597898e-01f32,
    1.529261520e-01f32,
    1.559264637e-01f32,
    1.589608351e-01f32,
    1.620293756e-01f32,
    1.651321945e-01f32,
    1.682694002e-01f32,
    1.714411007e-01f32,
    1.746474037e-01f32,
    1.778884160e-01f32,
    1.811642442e-01f32,
    1.844749945e-01f32,
    1.878207723e-01f32,
    1.912016827e-01f32,
    1.946178304e-01f32,
    1.980693196e-01f32,
    2.015562538e-01f32,
    2.050787364e-01f32,
    2.086368701e-01f32,
    2.122307574e-01f32,
    2.158605001e-01f32,
    2.195261997e-01f32,
    2.232279573e-01f32,
    2.269658735e-01f32,
    2.307400485e-01f32,
    2.345505822e-01f32,
    2.383975738e-01f32,
    2.422811225e-01f32,
    2.462013267e-01f32,
    2.501582847e-01f32,
    2.541520943e-01f32,
    2.581828529e-01f32,
    2.622506575e-01f32,
    2.663556048e-01f32,
    2.704977910e-01f32,
    2.746773121e-01f32,
    2.788942635e-01f32,
    2.831487404e-01f32,
    2.874408377e-01f32,
    2.917706498e-01f32,
    2.961382708e-01f32,
    3.005437944e-01f32,
    3.049873141e-01f32,
    3.094689228e-01f32,
    3.139887134e-01f32,
    3.185467781e-01f32,
    3.231432091e-01f32,
    3.277780981e-01f32,
    3.324515363e-01f32,
    3.371636150e-01f32,
    3.419144249e-01f32,
    3.467040564e-01f32,
    3.515325995e-01f32,
    3.564001441e-01f32,
    3.613067798e-01f32,
    3.662525956e-01f32,
    3.712376805e-01f32,
    3.762621230e-01f32,
    3.813260114e-01f32,
    3.864294338e-01f32,
    3.915724777e-01f32,
    3.967552307e-01f32,
    4.019777798e-01f32,
    4.072402119e-01f32,
    4.125426135e-01f32,
    4.178850708e-01f32,
    4.232676700e-01f32,
    4.286904966e-01f32,
    4.341536362e-01f32,
    4.396571738e-01f32,
    4.452011945e-01f32,
    4.507857828e-01f32,
    4.564110232e-01f32,
    4.620769997e-01f32,
    4.677837961e-01f32,
    4.735314961e-01f32,
    4.793201831e-01f32,
    4.851499401e-01f32,
    4.910208498e-01f32,
    4.969329951e-01f32,
    5.028864580e-01f32,
    5.088813209e-01f32,
    5.149176654e-01f32,
    5.209955732e-01f32,
    5.271151257e-01f32,
    5.332764040e-01f32,
    5.394794890e-01f32,
    5.457244614e-01f32,
    5.520114015e-01f32,
    5.583403896e-01f32,
    5.647115057e-01f32,
    5.711248295e-01f32,
    5.775804404e-01f32,
    5.840784179e-01f32,
    5.906188409e-01f32,
    5.972017884e-01f32,
    6.038273389e-01f32,
    6.104955708e-01f32,
    6.172065624e-01f32,
    6.239603917e-01f32,
    6.307571363e-01f32,
    6.375968740e-01f32,
    6.444796820e-01f32,
    6.514056374e-01f32,
    6.583748173e-01f32,
    6.653872983e-01f32,
    6.724431570e-01f32,
    6.795424696e-01f32,
    6.866853124e-01f32,
    6.938717613e-01f32,
    7.011018919e-01f32,
    7.083757799e-01f32,
    7.156935005e-01f32,
    7.230551289e-01f32,
    7.304607401e-01f32,
    7.379104088e-01f32,
    7.454042095e-01f32,
    7.529422168e-01f32,
    7.605245047e-01f32,
    7.681511472e-01f32,
    7.758222183e-01f32,
    7.835377915e-01f32,
    7.912979403e-01f32,
    7.991027380e-01f32,
    8.069522577e-01f32,
    8.148465722e-01f32,
    8.227857544e-01f32,
    8.307698768e-01f32,
    8.387990117e-01f32,
    8.468732315e-01f32,
    8.549926081e-01f32,
    8.631572135e-01f32,
    8.713671192e-01f32,
    8.796223969e-01f32,
    8.879231179e-01f32,
    8.962693534e-01f32,
    9.046611744e-01f32,
    9.130986518e-01f32,
    9.215818563e-01f32,
    9.301108584e-01f32,
    9.386857285e-01f32,
    9.473065367e-01f32,
    9.559733532e-01f32,
    9.646862479e-01f32,
    9.734452904e-01f32,
    9.822505503e-01f32,
    9.911020971e-01f32,
    1.000000000e+00f32,
];

static LINEAR_TO_SRGB_LUT: OnceLock<[u8; 16384]> = OnceLock::new();

fn init_linear_to_srgb() -> [u8; 16384] {
    let mut lut = [0u8; 16384];
    for (i, slot) in lut.iter_mut().enumerate() {
        let c = (i as f64) / 16383.0;
        let s = if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        *slot = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    lut
}

#[inline(always)]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    SRGB_TO_LINEAR_TABLE[v as usize]
}

#[inline(always)]
pub fn linear_to_srgb_lut() -> &'static [u8; 16384] {
    LINEAR_TO_SRGB_LUT.get_or_init(init_linear_to_srgb)
}

#[inline(always)]
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        return (c * (12.92 * 255.0)).round() as u8;
    }
    let idx = (c * 16383.0).round() as usize;
    linear_to_srgb_lut()[idx.min(16383)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_specials_subnormals_and_rounding() {
        // Signed zeros
        assert_eq!(f16_to_f32_bits(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32_bits(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_rtz_bits(-0.0), 0x8000);

        // Infinities and NaNs
        assert_eq!(f16_to_f32_bits(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32_bits(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32_bits(0x7E00).is_nan());
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert_ne!(f32_to_f16_bits(f32::NAN) & 0x03FF, 0);
        assert_eq!(f32_to_f16_bits(f32::NAN) & 0x7C00, 0x7C00);

        // Overflow: RNE -> Inf, RTZ -> max finite (65504.0 = 0x7BFF)
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00);
        assert_eq!(f32_to_f16_bits(-100_000.0), 0xFC00);
        assert_eq!(f32_to_f16_rtz_bits(100_000.0), 0x7BFF);
        assert_eq!(f32_to_f16_rtz_bits(-100_000.0), 0xFBFF);

        // Exhaustive finite f16 -> f32 -> f16 exact round-trip (all 65536 patterns minus NaNs)
        for h in 0..=u16::MAX {
            if (h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0 {
                continue; // NaN payload may canonicalize quiet bit
            }
            let f = f16_to_f32_bits(h);
            assert_eq!(f32_to_f16_bits(f), h, "RNE roundtrip failed for {h:#06x}");
            assert_eq!(
                f32_to_f16_rtz_bits(f),
                h,
                "RTZ roundtrip failed for {h:#06x}"
            );
        }

        // Ties-to-even check between 1.0 (0x3C00) and 1.0 + 2^-10 (0x3C01)
        let half_ulp = 2.0f32.powi(-11);
        assert_eq!(f32_to_f16_bits(1.0 + half_ulp), 0x3C00); // ties to even (0)
        assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-10) + half_ulp), 0x3C02); // ties to even (2)
        assert_eq!(
            f32_to_f16_rtz_bits(1.0 + 2.0f32.powi(-10) + half_ulp),
            0x3C01
        ); // RTZ truncates
    }

    #[test]
    fn srgb_u8_linear_roundtrip_and_clamping() {
        for v in 0..=255u8 {
            let lin = srgb_u8_to_linear(v);
            assert!((0.0..=1.0).contains(&lin));
            assert_eq!(linear_to_srgb_u8(lin), v, "sRGB roundtrip mismatch at {v}");
        }
        assert_eq!(linear_to_srgb_u8(-1.0), 0);
        assert_eq!(linear_to_srgb_u8(2.0), 255);
        // P1-8 half-step predecessor must not double-round up to 1.
        assert_eq!(linear_to_srgb_u8(f32::from_bits(0x391F_22B3)), 0);
    }
}
