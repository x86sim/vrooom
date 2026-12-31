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

//! `OpSwitch` on 8/16-bit selectors. Written as SPIR-V text because `glslangValidator` rejects
//! 8/16-bit `switch` statements.

use super::untyped_pointers::{assemble, bytes, run_compiled, words};
use super::*;

/// Reads `uint in[lane]`, narrows it to unsigned 8 and 16 bits, reinterprets both as signed and
/// writes the case each switch takes to `out[2 * lane]` and `out[2 * lane + 1]`.
const SHADER: &str = r#"
    OpCapability Shader
    OpCapability Int8
    OpCapability Int16
    OpMemoryModel Logical GLSL450
    OpEntryPoint GLCompute %main "main" %lane_var %in %out
    OpExecutionMode %main LocalSize 4 1 1
    OpDecorate %lane_var BuiltIn LocalInvocationIndex
    OpDecorate %array ArrayStride 4
    OpDecorate %block Block
    OpMemberDecorate %block 0 Offset 0
    OpDecorate %in DescriptorSet 0
    OpDecorate %in Binding 0
    OpDecorate %out DescriptorSet 0
    OpDecorate %out Binding 1
    %void = OpTypeVoid
    %main_type = OpTypeFunction %void
    %uint = OpTypeInt 32 0
    %uchar = OpTypeInt 8 0
    %char = OpTypeInt 8 1
    %ushort = OpTypeInt 16 0
    %short = OpTypeInt 16 1
    %array = OpTypeRuntimeArray %uint
    %block = OpTypeStruct %array
    %ptr_block = OpTypePointer StorageBuffer %block
    %ptr_uint = OpTypePointer StorageBuffer %uint
    %ptr_input = OpTypePointer Input %uint
    %lane_var = OpVariable %ptr_input Input
    %in = OpVariable %ptr_block StorageBuffer
    %out = OpVariable %ptr_block StorageBuffer
    %u0 = OpConstant %uint 0
    %u1 = OpConstant %uint 1
    %u2 = OpConstant %uint 2
    %u3 = OpConstant %uint 3
    %main = OpFunction %void None %main_type
    %entry = OpLabel
    %lane = OpLoad %uint %lane_var
    %in_ptr = OpAccessChain %ptr_uint %in %u0 %lane
    %value = OpLoad %uint %in_ptr
    %narrow8 = OpUConvert %uchar %value
    %signed8 = OpBitcast %char %narrow8
    %narrow16 = OpUConvert %ushort %value
    %signed16 = OpBitcast %short %narrow16
    OpSelectionMerge %merge8 None
    OpSwitch %signed8 %default8 -128 %min8 -1 %minus_one8 127 %max8
    %min8 = OpLabel
    OpBranch %merge8
    %minus_one8 = OpLabel
    OpBranch %merge8
    %max8 = OpLabel
    OpBranch %merge8
    %default8 = OpLabel
    OpBranch %merge8
    %merge8 = OpLabel
    %case8 = OpPhi %uint %u1 %min8 %u2 %minus_one8 %u3 %max8 %u0 %default8
    OpSelectionMerge %merge16 None
    OpSwitch %signed16 %default16 -32768 %min16 -1 %minus_one16 32767 %max16
    %min16 = OpLabel
    OpBranch %merge16
    %minus_one16 = OpLabel
    OpBranch %merge16
    %max16 = OpLabel
    OpBranch %merge16
    %default16 = OpLabel
    OpBranch %merge16
    %merge16 = OpLabel
    %case16 = OpPhi %uint %u1 %min16 %u2 %minus_one16 %u3 %max16 %u0 %default16
    %slot8 = OpIMul %uint %lane %u2
    %slot16 = OpIAdd %uint %slot8 %u1
    %out8 = OpAccessChain %ptr_uint %out %u0 %slot8
    OpStore %out8 %case8
    %out16 = OpAccessChain %ptr_uint %out %u0 %slot16
    OpStore %out16 %case16
    OpReturn
    OpFunctionEnd
"#;

#[test]
fn switch_on_8_and_16_bit_selectors_takes_spec_branch() {
    let cs = compile_compute_shader(&assemble(SHADER), "main").unwrap();
    let inputs: [u32; 12] = [
        0,
        0x7f,
        0x80,
        0xff,
        0x180,
        0x7fff,
        0x8000,
        0xffff,
        0x1_8000,
        0xffff_ff80,
        0xffff_8000,
        0x1234_567f,
    ];
    let case = |value: i32, min: i32, max: i32| match value {
        v if v == min => 1,
        -1 => 2,
        v if v == max => 3,
        _ => 0,
    };
    let mut got = Vec::new();
    for lanes in inputs.chunks(4) {
        let mut input = bytes(lanes);
        let mut out = bytes(&[u32::MAX; 8]);
        run_compiled(&cs, &mut [&mut input, &mut out], &[], &mut []);
        got.extend(words(&out));
    }
    let want: Vec<u32> = inputs
        .iter()
        .flat_map(|&v| {
            [
                case((v as i8).into(), i8::MIN.into(), i8::MAX.into()),
                case((v as i16).into(), i16::MIN.into(), i16::MAX.into()),
            ]
        })
        .collect();
    assert_eq!(
        got, want,
        "OpSwitch took the wrong case; [i8, i16] per input {inputs:x?}"
    );
}

/// Applies `OpNot` to unsigned 8-bit and 16-bit values and switches on the results.
const NOT_SHADER: &str = r#"
    OpCapability Shader
    OpCapability Int8
    OpCapability Int16
    OpMemoryModel Logical GLSL450
    OpEntryPoint GLCompute %main "main" %lane_var %in %out
    OpExecutionMode %main LocalSize 4 1 1
    OpDecorate %lane_var BuiltIn LocalInvocationIndex
    OpDecorate %array ArrayStride 4
    OpDecorate %block Block
    OpMemberDecorate %block 0 Offset 0
    OpDecorate %in DescriptorSet 0
    OpDecorate %in Binding 0
    OpDecorate %out DescriptorSet 0
    OpDecorate %out Binding 1
    %void = OpTypeVoid
    %main_type = OpTypeFunction %void
    %uint = OpTypeInt 32 0
    %uchar = OpTypeInt 8 0
    %ushort = OpTypeInt 16 0
    %array = OpTypeRuntimeArray %uint
    %block = OpTypeStruct %array
    %ptr_block = OpTypePointer StorageBuffer %block
    %ptr_uint = OpTypePointer StorageBuffer %uint
    %ptr_input = OpTypePointer Input %uint
    %lane_var = OpVariable %ptr_input Input
    %in = OpVariable %ptr_block StorageBuffer
    %out = OpVariable %ptr_block StorageBuffer
    %u0 = OpConstant %uint 0
    %u1 = OpConstant %uint 1
    %u2 = OpConstant %uint 2
    %u3 = OpConstant %uint 3
    %u4 = OpConstant %uint 4
    %main = OpFunction %void None %main_type
    %entry = OpLabel
    %lane = OpLoad %uint %lane_var
    %in_ptr = OpAccessChain %ptr_uint %in %u0 %lane
    %value = OpLoad %uint %in_ptr
    %narrow8 = OpUConvert %uchar %value
    %not8 = OpNot %uchar %narrow8
    %narrow16 = OpUConvert %ushort %value
    %not16 = OpNot %ushort %narrow16
    OpSelectionMerge %merge8 None
    OpSwitch %not8 %default8 255 %c8_1 240 %c8_2 127 %c8_3 0 %c8_4
    %c8_1 = OpLabel
    OpBranch %merge8
    %c8_2 = OpLabel
    OpBranch %merge8
    %c8_3 = OpLabel
    OpBranch %merge8
    %c8_4 = OpLabel
    OpBranch %merge8
    %default8 = OpLabel
    OpBranch %merge8
    %merge8 = OpLabel
    %case8 = OpPhi %uint %u1 %c8_1 %u2 %c8_2 %u3 %c8_3 %u4 %c8_4 %u0 %default8
    OpSelectionMerge %merge16 None
    OpSwitch %not16 %default16 65535 %c16_1 65280 %c16_2 32767 %c16_3 0 %c16_4
    %c16_1 = OpLabel
    OpBranch %merge16
    %c16_2 = OpLabel
    OpBranch %merge16
    %c16_3 = OpLabel
    OpBranch %merge16
    %c16_4 = OpLabel
    OpBranch %merge16
    %default16 = OpLabel
    OpBranch %merge16
    %merge16 = OpLabel
    %case16 = OpPhi %uint %u1 %c16_1 %u2 %c16_2 %u3 %c16_3 %u4 %c16_4 %u0 %default16
    %slot8 = OpIMul %uint %lane %u2
    %slot16 = OpIAdd %uint %slot8 %u1
    %out8 = OpAccessChain %ptr_uint %out %u0 %slot8
    OpStore %out8 %case8
    %out16 = OpAccessChain %ptr_uint %out %u0 %slot16
    OpStore %out16 %case16
    OpReturn
    OpFunctionEnd
"#;

#[test]
fn switch_on_narrow_unsigned_not_takes_spec_branch() {
    let cs = compile_compute_shader(&assemble(NOT_SHADER), "main").unwrap();
    let inputs: [u32; 4] = [0x0000, 0x000f, 0x8080, 0xffff];
    let mut input = bytes(&inputs);
    let mut out = bytes(&[u32::MAX; 8]);
    run_compiled(&cs, &mut [&mut input, &mut out], &[], &mut []);
    let got = words(&out);
    // ~0x00=255 (1), ~0x0000=65535 (1)
    // ~0x0f=240 (2), ~0x000f=65520 (0)
    // ~0x80=127 (3), ~0x8080=32639 (0)
    // ~0xff=0   (4), ~0xffff=0     (4)
    assert_eq!(got, vec![1, 1, 2, 0, 3, 0, 4, 4]);

    let inputs2: [u32; 4] = [0x00ff, 0x8000, 0x0000, 0xffff];
    let mut input2 = bytes(&inputs2);
    let mut out2 = bytes(&[u32::MAX; 8]);
    run_compiled(&cs, &mut [&mut input2, &mut out2], &[], &mut []);
    let got2 = words(&out2);
    // ~0xff=0   (4), ~0x00ff=65280 (2)
    // ~0x00=255 (1), ~0x8000=32767 (3)
    // ~0x00=255 (1), ~0x0000=65535 (1)
    // ~0xff=0   (4), ~0xffff=0     (4)
    assert_eq!(got2, vec![4, 2, 1, 3, 1, 1, 4, 4]);
}

/// Applies `OpBitwiseAnd`, `OpBitwiseOr`, and `OpBitwiseXor` with operand signedness differing from
/// result signedness on 8-bit and 16-bit integers, then switches on each result.
const MIXED_BITWISE_SHADER: &str = r#"
    OpCapability Shader
    OpCapability Int8
    OpCapability Int16
    OpMemoryModel Logical GLSL450
    OpEntryPoint GLCompute %main "main" %lane_var %in %out
    OpExecutionMode %main LocalSize 4 1 1
    OpDecorate %lane_var BuiltIn LocalInvocationIndex
    OpDecorate %array ArrayStride 4
    OpDecorate %block Block
    OpMemberDecorate %block 0 Offset 0
    OpDecorate %in DescriptorSet 0
    OpDecorate %in Binding 0
    OpDecorate %out DescriptorSet 0
    OpDecorate %out Binding 1
    %void = OpTypeVoid
    %main_type = OpTypeFunction %void
    %uint = OpTypeInt 32 0
    %uchar = OpTypeInt 8 0
    %char = OpTypeInt 8 1
    %ushort = OpTypeInt 16 0
    %short = OpTypeInt 16 1
    %array = OpTypeRuntimeArray %uint
    %block = OpTypeStruct %array
    %ptr_block = OpTypePointer StorageBuffer %block
    %ptr_uint = OpTypePointer StorageBuffer %uint
    %ptr_input = OpTypePointer Input %uint
    %lane_var = OpVariable %ptr_input Input
    %in = OpVariable %ptr_block StorageBuffer
    %out = OpVariable %ptr_block StorageBuffer
    %u0 = OpConstant %uint 0
    %u1 = OpConstant %uint 1
    %u2 = OpConstant %uint 2
    %u3 = OpConstant %uint 3
    %u4 = OpConstant %uint 4
    %u5 = OpConstant %uint 5
    %u6 = OpConstant %uint 6
    %c_neg2 = OpConstant %char -2
    %uc_0 = OpConstant %uchar 0
    %uc_1 = OpConstant %uchar 1
    %s_neg2 = OpConstant %short -2
    %us_0 = OpConstant %ushort 0
    %us_1 = OpConstant %ushort 1
    %main = OpFunction %void None %main_type
    %entry = OpLabel
    %lane = OpLoad %uint %lane_var
    %in_ptr = OpAccessChain %ptr_uint %in %u0 %lane
    %value = OpLoad %uint %in_ptr
    %s8 = OpSConvert %char %value
    %u8 = OpUConvert %uchar %value
    %s16 = OpSConvert %short %value
    %u16 = OpUConvert %ushort %value

    %and8 = OpBitwiseAnd %uchar %s8 %c_neg2
    %or8 = OpBitwiseOr %uchar %s8 %uc_0
    %xor8 = OpBitwiseXor %char %u8 %uc_1
    %and16 = OpBitwiseAnd %ushort %s16 %s_neg2
    %or16 = OpBitwiseOr %ushort %s16 %us_0
    %xor16 = OpBitwiseXor %short %u16 %us_1

    OpSelectionMerge %m_and8 None
    OpSwitch %and8 %d_and8 254 %h_and8
    %h_and8 = OpLabel
    OpBranch %m_and8
    %d_and8 = OpLabel
    OpBranch %m_and8
    %m_and8 = OpLabel
    %r_and8 = OpPhi %uint %u1 %h_and8 %u0 %d_and8

    OpSelectionMerge %m_or8 None
    OpSwitch %or8 %d_or8 255 %h_or8
    %h_or8 = OpLabel
    OpBranch %m_or8
    %d_or8 = OpLabel
    OpBranch %m_or8
    %m_or8 = OpLabel
    %r_or8 = OpPhi %uint %u1 %h_or8 %u0 %d_or8

    OpSelectionMerge %m_xor8 None
    OpSwitch %xor8 %d_xor8 -127 %h_xor8
    %h_xor8 = OpLabel
    OpBranch %m_xor8
    %d_xor8 = OpLabel
    OpBranch %m_xor8
    %m_xor8 = OpLabel
    %r_xor8 = OpPhi %uint %u1 %h_xor8 %u0 %d_xor8

    OpSelectionMerge %m_and16 None
    OpSwitch %and16 %d_and16 65534 %h_and16
    %h_and16 = OpLabel
    OpBranch %m_and16
    %d_and16 = OpLabel
    OpBranch %m_and16
    %m_and16 = OpLabel
    %r_and16 = OpPhi %uint %u1 %h_and16 %u0 %d_and16

    OpSelectionMerge %m_or16 None
    OpSwitch %or16 %d_or16 65535 %h_or16
    %h_or16 = OpLabel
    OpBranch %m_or16
    %d_or16 = OpLabel
    OpBranch %m_or16
    %m_or16 = OpLabel
    %r_or16 = OpPhi %uint %u1 %h_or16 %u0 %d_or16

    OpSelectionMerge %m_xor16 None
    OpSwitch %xor16 %d_xor16 -32767 %h_xor16
    %h_xor16 = OpLabel
    OpBranch %m_xor16
    %d_xor16 = OpLabel
    OpBranch %m_xor16
    %m_xor16 = OpLabel
    %r_xor16 = OpPhi %uint %u1 %h_xor16 %u0 %d_xor16

    %base = OpIMul %uint %lane %u6
    %idx0 = OpIAdd %uint %base %u0
    %idx1 = OpIAdd %uint %base %u1
    %idx2 = OpIAdd %uint %base %u2
    %idx3 = OpIAdd %uint %base %u3
    %idx4 = OpIAdd %uint %base %u4
    %idx5 = OpIAdd %uint %base %u5
    %p0 = OpAccessChain %ptr_uint %out %u0 %idx0
    OpStore %p0 %r_and8
    %p1 = OpAccessChain %ptr_uint %out %u0 %idx1
    OpStore %p1 %r_or8
    %p2 = OpAccessChain %ptr_uint %out %u0 %idx2
    OpStore %p2 %r_xor8
    %p3 = OpAccessChain %ptr_uint %out %u0 %idx3
    OpStore %p3 %r_and16
    %p4 = OpAccessChain %ptr_uint %out %u0 %idx4
    OpStore %p4 %r_or16
    %p5 = OpAccessChain %ptr_uint %out %u0 %idx5
    OpStore %p5 %r_xor16
    OpReturn
    OpFunctionEnd
"#;

#[test]
fn switch_on_narrow_mixed_sign_bitwise_takes_spec_branch() {
    let cs = compile_compute_shader(&assemble(MIXED_BITWISE_SHADER), "main").unwrap();
    // lane 0: 0xffff -> s8=-1, u8=0xff, s16=-1, u16=0xffff -> and8=254(1), or8=255(1), xor8=-2(0), and16=65534(1), or16=65535(1), xor16=-2(0)
    // lane 1: 0x0080 -> s8=-128, u8=0x80, s16=128, u16=0x0080 -> and8=128(0), or8=128(0), xor8=-127(1), and16=128(0), or16=128(0), xor16=129(0)
    // lane 2: 0x8000 -> s8=0, u8=0, s16=-32768, u16=0x8000 -> and8=0(0), or8=0(0), xor8=1(0), and16=32768(0), or16=32768(0), xor16=-32767(1)
    // lane 3: 0x0000 -> all 0
    let inputs: [u32; 4] = [0xffff, 0x0080, 0x8000, 0x0000];
    let mut input = bytes(&inputs);
    let mut out = bytes(&[u32::MAX; 24]);
    run_compiled(&cs, &mut [&mut input, &mut out], &[], &mut []);
    let got = words(&out);
    assert_eq!(
        got,
        vec![
            1, 1, 0, 1, 1, 0, // lane 0
            0, 0, 1, 0, 0, 0, // lane 1
            0, 0, 0, 0, 0, 1, // lane 2
            0, 0, 0, 0, 0, 0, // lane 3
        ]
    );
}

/// Regression for `OpSMulExtended` on unsigned `u8`/`u16` (must preserve zero-extension)
/// and `GlslStd450Op::Ldexp` with unsigned `u8`/`u16` exponent (must sign-extend to signed int).
const FOLLOWUP_NARROW_SHADER: &str = r#"
    OpCapability Shader
    OpCapability Int8
    OpCapability Int16
    %ext = OpExtInstImport "GLSL.std.450"
    OpMemoryModel Logical GLSL450
    OpEntryPoint GLCompute %main "main" %lane_var %in %out
    OpExecutionMode %main LocalSize 4 1 1
    OpDecorate %lane_var BuiltIn LocalInvocationIndex
    OpDecorate %array ArrayStride 4
    OpDecorate %block Block
    OpMemberDecorate %block 0 Offset 0
    OpDecorate %in DescriptorSet 0
    OpDecorate %in Binding 0
    OpDecorate %out DescriptorSet 0
    OpDecorate %out Binding 1
    %void = OpTypeVoid
    %main_type = OpTypeFunction %void
    %uint = OpTypeInt 32 0
    %uchar = OpTypeInt 8 0
    %ushort = OpTypeInt 16 0
    %float = OpTypeFloat 32
    %st_u8 = OpTypeStruct %uchar %uchar
    %st_u16 = OpTypeStruct %ushort %ushort
    %array = OpTypeRuntimeArray %uint
    %block = OpTypeStruct %array
    %ptr_block = OpTypePointer StorageBuffer %block
    %ptr_uint = OpTypePointer StorageBuffer %uint
    %ptr_in = OpTypePointer Input %uint
    %lane_var = OpVariable %ptr_in Input
    %in = OpVariable %ptr_block StorageBuffer
    %out = OpVariable %ptr_block StorageBuffer
    %u0 = OpConstant %uint 0
    %u1 = OpConstant %uint 1
    %u2 = OpConstant %uint 2
    %u3 = OpConstant %uint 3
    %u4 = OpConstant %uint 4
    %u5 = OpConstant %uint 5
    %u8_1 = OpConstant %uchar 1
    %u16_1 = OpConstant %ushort 1
    %main = OpFunction %void None %main_type
    %entry = OpLabel
    %lane = OpLoad %uint %lane_var
    %in_ptr = OpAccessChain %ptr_uint %in %u0 %lane
    %raw = OpLoad %uint %in_ptr
    %x8 = OpUConvert %uchar %raw
    %x16 = OpUConvert %ushort %raw
    %f4 = OpConvertUToF %float %u4

    ; 1. OpSMulExtended on unsigned u8/u16: (-1 * 1) = (0xff, 0xff) / (0xffff, 0xffff)
    %sm8 = OpSMulExtended %st_u8 %x8 %u8_1
    %sm8_lo = OpCompositeExtract %uchar %sm8 0
    %sm8_hi = OpCompositeExtract %uchar %sm8 1
    OpSelectionMerge %m_sm8 None
    OpSwitch %sm8_lo %d_sm8 255 %h_sm8
    %h_sm8 = OpLabel
    OpBranch %m_sm8
    %d_sm8 = OpLabel
    OpBranch %m_sm8
    %m_sm8 = OpLabel
    %r_sm8 = OpPhi %uint %u1 %h_sm8 %u0 %d_sm8

    OpSelectionMerge %m_sm8h None
    OpSwitch %sm8_hi %d_sm8h 255 %h_sm8h
    %h_sm8h = OpLabel
    OpBranch %m_sm8h
    %d_sm8h = OpLabel
    OpBranch %m_sm8h
    %m_sm8h = OpLabel
    %r_sm8h = OpPhi %uint %u1 %h_sm8h %u0 %d_sm8h

    %sm16 = OpSMulExtended %st_u16 %x16 %u16_1
    %sm16_hi = OpCompositeExtract %ushort %sm16 1
    OpSelectionMerge %m_sm16 None
    OpSwitch %sm16_hi %d_sm16 65535 %h_sm16
    %h_sm16 = OpLabel
    OpBranch %m_sm16
    %d_sm16 = OpLabel
    OpBranch %m_sm16
    %m_sm16 = OpLabel
    %r_sm16 = OpPhi %uint %u1 %h_sm16 %u0 %d_sm16

    ; 2. Ldexp(4.0, u8(0xff) / u16(0xffff)) -> 4.0 * 2^(-1) = 2.0 (GLSL.std.450 opcode 53)
    %ld8 = OpExtInst %float %ext 53 %f4 %x8
    %r_ld8 = OpBitcast %uint %ld8
    %ld16 = OpExtInst %float %ext 53 %f4 %x16
    %r_ld16 = OpBitcast %uint %ld16

    %base = OpIMul %uint %lane %u5
    %idx0 = OpIAdd %uint %base %u0
    %idx1 = OpIAdd %uint %base %u1
    %idx2 = OpIAdd %uint %base %u2
    %idx3 = OpIAdd %uint %base %u3
    %idx4 = OpIAdd %uint %base %u4
    %p0 = OpAccessChain %ptr_uint %out %u0 %idx0
    OpStore %p0 %r_sm8
    %p1 = OpAccessChain %ptr_uint %out %u0 %idx1
    OpStore %p1 %r_sm8h
    %p2 = OpAccessChain %ptr_uint %out %u0 %idx2
    OpStore %p2 %r_sm16
    %p3 = OpAccessChain %ptr_uint %out %u0 %idx3
    OpStore %p3 %r_ld8
    %p4 = OpAccessChain %ptr_uint %out %u0 %idx4
    OpStore %p4 %r_ld16
    OpReturn
    OpFunctionEnd
"#;

#[test]
fn smul_extended_and_ldexp_narrow_unsigned_ops() {
    let cs = compile_compute_shader(&assemble(FOLLOWUP_NARROW_SHADER), "main").unwrap();
    // lane 0: 0xffff -> x8=255(-1), x16=65535(-1) -> sm8=(1,1), sm16_hi=1, ld8=2.0, ld16=2.0
    // lane 1: 0x0000 -> x8=0,       x16=0         -> sm8=(0,0), sm16_hi=0, ld8=4.0, ld16=4.0
    // lane 2: 0x00fe -> x8=254(-2), x16=254(+254) -> sm8=(0,1), sm16_hi=0, ld8=1.0, ld16=+Inf
    // lane 3: 0xfffe -> x8=254(-2), x16=65534(-2) -> sm8=(0,1), sm16_hi=1, ld8=1.0, ld16=1.0
    let inputs: [u32; 4] = [0xffff, 0x0000, 0x00fe, 0xfffe];
    let mut input = bytes(&inputs);
    let mut out = bytes(&[0u32; 20]);
    run_compiled(&cs, &mut [&mut input, &mut out], &[], &mut []);
    let got = words(&out);
    assert_eq!(
        got,
        vec![
            1,
            1,
            1,
            2.0f32.to_bits(),
            2.0f32.to_bits(),
            0,
            0,
            0,
            4.0f32.to_bits(),
            4.0f32.to_bits(),
            0,
            1,
            0,
            1.0f32.to_bits(),
            f32::INFINITY.to_bits(),
            0,
            1,
            1,
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ]
    );
}

/// Conditional loop exit inside an `if` without an inner `OpSelectionMerge`: the stay arm must
/// stop at `%if_merge` instead of falling through and executing `%if_merge` twice.
const COND_LOOP_EXIT_IN_IF_SHADER: &str = r#"
    OpCapability Shader
    OpMemoryModel Logical GLSL450
    OpEntryPoint GLCompute %main "main" %lane_var %out
    OpExecutionMode %main LocalSize 4 1 1
    OpDecorate %lane_var BuiltIn LocalInvocationIndex
    OpDecorate %array ArrayStride 4
    OpDecorate %block Block
    OpMemberDecorate %block 0 Offset 0
    OpDecorate %out DescriptorSet 0
    OpDecorate %out Binding 0
    %void = OpTypeVoid
    %main_type = OpTypeFunction %void
    %uint = OpTypeInt 32 0
    %bool = OpTypeBool
    %array = OpTypeRuntimeArray %uint
    %block = OpTypeStruct %array
    %ptr_block = OpTypePointer StorageBuffer %block
    %ptr_uint = OpTypePointer StorageBuffer %uint
    %ptr_in = OpTypePointer Input %uint
    %ptr_fn = OpTypePointer Function %uint
    %lane_var = OpVariable %ptr_in Input
    %out = OpVariable %ptr_block StorageBuffer
    %u0 = OpConstant %uint 0
    %u1 = OpConstant %uint 1
    %u2 = OpConstant %uint 2
    %u3 = OpConstant %uint 3
    %u10 = OpConstant %uint 10
    %u100 = OpConstant %uint 100
    %main = OpFunction %void None %main_type
    %entry = OpLabel
    %acc = OpVariable %ptr_fn Function
    OpStore %acc %u0
    %lane = OpLoad %uint %lane_var
    OpBranch %loop_hdr
    %loop_hdr = OpLabel
    %i = OpPhi %uint %u0 %entry %i_next %loop_cont
    %in_range = OpULessThan %bool %i %u3
    OpLoopMerge %loop_merge %loop_cont None
    OpBranchConditional %in_range %loop_body %loop_merge
    %loop_body = OpLabel
    %take_then = OpULessThan %bool %lane %u2
    OpSelectionMerge %if_merge None
    OpBranchConditional %take_then %then %if_merge
    %then = OpLabel
    ; Lane 0 breaks on i == 1; lane 1 stays in %then and runs %after_break -> %if_merge.
    %is_lane0 = OpIEqual %bool %lane %u0
    %is_i1 = OpIEqual %bool %i %u1
    %do_break = OpLogicalAnd %bool %is_lane0 %is_i1
    OpBranchConditional %do_break %loop_merge %after_break
    %after_break = OpLabel
    %v0 = OpLoad %uint %acc
    %v1 = OpIAdd %uint %v0 %u10
    OpStore %acc %v1
    OpBranch %if_merge
    %if_merge = OpLabel
    ; Must execute ONCE per active iteration, never twice for lane 1!
    %v2 = OpLoad %uint %acc
    %v3 = OpIAdd %uint %v2 %u100
    OpStore %acc %v3
    OpBranch %loop_cont
    %loop_cont = OpLabel
    %i_next = OpIAdd %uint %i %u1
    OpBranch %loop_hdr
    %loop_merge = OpLabel
    %res = OpLoad %uint %acc
    %dst = OpAccessChain %ptr_uint %out %u0 %lane
    OpStore %dst %res
    OpReturn
    OpFunctionEnd
"#;

#[test]
fn conditional_loop_exit_inside_if_stops_at_if_merge() {
    let cs = compile_compute_shader(&assemble(COND_LOOP_EXIT_IN_IF_SHADER), "main").unwrap();
    let mut out = bytes(&[0u32; 4]);
    run_compiled(&cs, &mut [&mut out], &[], &mut []);
    let got = words(&out);
    // lane 0: i=0 -> +10 +100 = 110; i=1 -> breaks out of loop => 110
    // lane 1: i=0,1,2 -> (+10 +100) * 3 = 330 (if %if_merge ran twice, would be 630!)
    // lane 2,3: i=0,1,2 -> +100 * 3 = 300
    assert_eq!(got, vec![110, 330, 300, 300]);
}
