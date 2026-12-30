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

//! `SPV_KHR_untyped_pointers` from SPIR-V text to executed code.
//!
//! The shaders are written in `spirv-as` syntax and assembled by [`assemble`], because
//! `glslangValidator` has no way to emit these instructions.

use super::*;
use std::collections::HashMap;
use std::sync::OnceLock;
use vrooom_spirv::SpirvDecodeError;

fn enumerant(name: &str) -> u32 {
    match name {
        // Capabilities
        "Shader" => 1,
        "Int64" => 11,
        "Int16" => 22,
        "Int8" => 39,
        "GroupNonUniform" => 61,
        "Float16" => 9,
        "Int64Atomics" => 12,
        "StoragePushConstant8" => 4450,
        "StoragePushConstant16" => 4435,
        "UniformAndStorageBuffer8BitAccess" => 4449,
        "UniformAndStorageBuffer16BitAccess" => 4434,
        "WorkgroupMemoryExplicitLayoutKHR" => 4428,
        "WorkgroupMemoryExplicitLayout8BitAccessKHR" => 4429,
        "StorageBuffer16BitAccess" => 4433,
        "VariablePointersStorageBuffer" => 4441,
        "VariablePointers" => 4442,
        "StorageBuffer8BitAccess" => 4448,
        "UntypedPointersKHR" => 4473,
        "PhysicalStorageBufferAddresses" => 5347,
        // Models and modes
        "PhysicalStorageBuffer64" => 5348,
        "Logical" => 0,
        "GLSL450" => 1,
        "GLCompute" => 5,
        "Fragment" => 4,
        "LocalSize" => 17,
        "OriginUpperLeft" => 7,
        // Storage classes
        "UniformConstant" => 0,
        "Input" => 1,
        "Uniform" => 2,
        "Workgroup" => 4,
        "Private" => 6,
        "Function" => 7,
        "PushConstant" => 9,
        "Image" => 11,
        "StorageBuffer" => 12,
        "PhysicalStorageBuffer" => 5349,
        // Decorations and built-ins
        "Block" => 2,
        "RowMajor" => 4,
        "ArrayStride" => 6,
        "MatrixStride" => 7,
        "BuiltIn" => 11,
        "Flat" => 14,
        "Aliased" => 20,
        "Binding" => 33,
        "DescriptorSet" => 34,
        "Offset" => 35,
        "LocalInvocationIndex" => 29,
        "SubgroupLocalInvocationId" => 41,
        // Everything else
        "None" => 0,
        "Aligned" => 2,
        "2D" => 1,
        "R32ui" => 33,
        _ => panic!("unknown enumerant {name}"),
    }
}

pub(super) fn assemble(text: &str) -> Vec<u32> {
    static OPS: OnceLock<HashMap<&'static str, Op>> = OnceLock::new();
    let ops = OPS.get_or_init(|| {
        (0..8192)
            .filter_map(Op::from_u16)
            .map(|op| (op.info().name, op))
            .collect()
    });
    let mut ids: HashMap<&str, u32> = HashMap::new();
    let mut words = vec![vrooom_spirv::SPIRV_MAGIC, 0x0001_0600, 0, 0, 0];
    for line in text.lines() {
        let line = line.split(';').next().unwrap();
        let mut tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        let result = (tokens.get(1) == Some(&"=")).then(|| tokens.drain(..2).next().unwrap());
        let op = *ops
            .get(tokens[0])
            .unwrap_or_else(|| panic!("unknown instruction {}", tokens[0]));
        tokens.remove(0);
        if let Some(result) = result {
            tokens.insert(op.info().has_result_type as usize, result);
        }
        let mut operands = Vec::new();
        for token in tokens {
            if token.starts_with('%') {
                let next = ids.len() as u32 + 1;
                operands.push(*ids.entry(token).or_insert(next));
            } else if let Some(string) = token.strip_prefix('"') {
                let mut bytes = string.trim_end_matches('"').as_bytes().to_vec();
                bytes.resize((bytes.len() / 4 + 1) * 4, 0);
                operands.extend(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| u32::from_le_bytes(c)),
                );
            } else if let Ok(number) = token.parse::<i64>() {
                operands.push(number as u32);
            } else {
                operands.push(enumerant(token));
            }
        }
        words.extend(spv_inst(op, &operands));
    }
    words[3] = ids.len() as u32 + 1;
    words
}

const DECLARATIONS: &str = "
    %void = OpTypeVoid
    %main_type = OpTypeFunction %void
    %bool = OpTypeBool
    %uint = OpTypeInt 32 0
    %int = OpTypeInt 32 1
    %ulong = OpTypeInt 64 0
    %ushort = OpTypeInt 16 0
    %uchar = OpTypeInt 8 0
    %float = OpTypeFloat 32
    %uvec2 = OpTypeVector %uint 2
    %uvec4 = OpTypeVector %uint 4
    %vec2 = OpTypeVector %float 2
    %u0 = OpConstant %uint 0
    %u1 = OpConstant %uint 1
    %u2 = OpConstant %uint 2
    %u3 = OpConstant %uint 3
    %u4 = OpConstant %uint 4
    %u8 = OpConstant %uint 8
    %u16 = OpConstant %uint 16
    %u64 = OpConstant %uint 64
    %relaxed = OpConstant %uint 64
    %uints = OpTypeRuntimeArray %uint
    %Uints = OpTypeStruct %uints
    %ushorts = OpTypeRuntimeArray %ushort
    %uchars = OpTypeRuntimeArray %uchar
    %uvec4s = OpTypeRuntimeArray %uvec4
    %ptr_input_uint = OpTypePointer Input %uint
    %lane_var = OpVariable %ptr_input_uint Input
    %ptr = OpTypeUntypedPointerKHR StorageBuffer
    %in = OpUntypedVariableKHR %ptr StorageBuffer %Uints
    %out = OpUntypedVariableKHR %ptr StorageBuffer %Uints
";

/// A shader with `%in` (binding 0) and `%out` (binding 1), both untyped `uint[]` blocks, that
/// runs `body` with the lane number in `%lane`.
#[derive(Clone, Copy, Default)]
struct Shader<'a> {
    fragment: bool,
    decorations: &'a str,
    declarations: &'a str,
    locals: &'a str,
    body: &'a str,
    functions: &'a str,
}

impl Shader<'_> {
    fn words(&self) -> Vec<u32> {
        let globals: String = format!("{DECLARATIONS}{}", self.declarations)
            .lines()
            .filter(|l| l.contains("= OpVariable") || l.contains("= OpUntypedVariableKHR"))
            .map(|l| format!(" {}", l.split_whitespace().next().unwrap()))
            .collect();
        let (entry, lane) = if self.fragment {
            (
                format!(
                    "OpEntryPoint Fragment %main \"main\"{globals}
                     OpExecutionMode %main OriginUpperLeft
                     OpDecorate %lane_var Flat"
                ),
                "SubgroupLocalInvocationId",
            )
        } else {
            (
                format!(
                    "OpEntryPoint GLCompute %main \"main\"{globals}
                     OpExecutionMode %main LocalSize 4 1 1"
                ),
                "LocalInvocationIndex",
            )
        };
        assemble(&format!(
            "OpCapability Shader
             OpCapability Int64
             OpCapability Int16
             OpCapability Int8
             OpCapability GroupNonUniform
             OpCapability StorageBuffer16BitAccess
             OpCapability StorageBuffer8BitAccess
             OpCapability UniformAndStorageBuffer16BitAccess
             OpCapability UniformAndStorageBuffer8BitAccess
             OpCapability StoragePushConstant16
             OpCapability StoragePushConstant8
             OpCapability Float16
             OpCapability Int64Atomics
             OpCapability VariablePointersStorageBuffer
             OpCapability VariablePointers
             OpCapability PhysicalStorageBufferAddresses
             OpCapability WorkgroupMemoryExplicitLayoutKHR
             OpCapability WorkgroupMemoryExplicitLayout8BitAccessKHR
             OpCapability UntypedPointersKHR
             OpExtension \"SPV_KHR_untyped_pointers\"
             OpExtension \"SPV_KHR_workgroup_memory_explicit_layout\"
             OpMemoryModel PhysicalStorageBuffer64 GLSL450
             {entry}
             OpDecorate %lane_var BuiltIn {lane}
             OpDecorate %Uints Block
             OpMemberDecorate %Uints 0 Offset 0
             OpDecorate %uints ArrayStride 4
             OpDecorate %ushorts ArrayStride 2
             OpDecorate %uchars ArrayStride 1
             OpDecorate %uvec4s ArrayStride 16
             OpDecorate %in DescriptorSet 0
             OpDecorate %in Binding 0
             OpDecorate %out DescriptorSet 0
             OpDecorate %out Binding 1
             {}
             {DECLARATIONS}
             {}
             %main = OpFunction %void None %main_type
             %entry = OpLabel
             {}
             %lane = OpLoad %uint %lane_var
             {}
             OpReturn
             OpFunctionEnd
             {}",
            self.decorations, self.declarations, self.locals, self.body, self.functions
        ))
    }

    fn compile(&self) -> Result<CompiledComputeShader, CompileError> {
        compile_compute_shader(&self.words(), "main")
    }

    /// Run four invocations. `buffers` are bindings 0, 1, ... of set 0.
    fn run(&self, buffers: &mut [&mut [u8]], push: &[u64], shared: &mut [u8]) {
        let cs = self
            .compile()
            .unwrap_or_else(|e| panic!("{e:?}\n{}", self.body));
        run_compiled(&cs, buffers, push, shared);
    }

    /// `run` on `uint` buffers without push constants or workgroup memory; returns `%out`.
    fn run_uints<const N: usize>(&self, input: &[u32], output: [u32; N]) -> [u32; N] {
        let mut input = bytes(input);
        let mut out = bytes(&output);
        self.run(&mut [&mut input, &mut out], &[], &mut []);
        words(&out).try_into().unwrap()
    }

    fn rejected(&self) -> &'static str {
        match self.compile() {
            Err(CompileError::Decode(SpirvDecodeError::InvalidUntypedPointer {
                reason, ..
            })) => reason,
            Err(e) => panic!("expected InvalidUntypedPointer, got {e:?}"),
            Ok(_) => panic!("expected the compile to fail:\n{}", self.body),
        }
    }
}

pub(super) fn run_compiled(
    cs: &CompiledComputeShader,
    buffers: &mut [&mut [u8]],
    push: &[u64],
    shared: &mut [u8],
) {
    let mut desc = Box::new(DescriptorTable::default());
    for (binding, data) in buffers.iter_mut().enumerate() {
        desc.buffers[0][binding] = DescriptorBufferBinding {
            ptr: data.as_mut_ptr(),
            size: data.len() as u64,
        };
    }
    let mut spill = vec![0u128; cs.spill_frame_bytes.div_ceil(16)];
    let mut ctx = ComputeWaveContext {
        wave_width: 4,
        exec_mask: 0xf,
        local_size: [4, 1, 1],
        num_workgroups: [1; 3],
        descriptors: &*desc,
        push_constants: push.as_ptr().cast(),
        push_constants_size: core::mem::size_of_val(push) as u32,
        workgroup_mem: shared.as_mut_ptr(),
        workgroup_mem_size: shared.len() as u32,
        spill_ptr: spill.as_mut_ptr().cast(),
        spill_stride: cs.spill_frame_bytes as u32,
        ..unsafe { core::mem::zeroed() }
    };
    // A shader with barriers returns the phase to resume at, or 0 at the end.
    loop {
        ctx.resume_phase = unsafe { (cs.entry_fn)(&mut ctx) };
        if ctx.resume_phase == 0 {
            break;
        }
    }
}

pub(super) fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(super) fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

const INPUT: [u32; 16] = {
    let mut words = [0; 16];
    let mut i = 0;
    while i < 16 {
        words[i] = 0x0302_0100 + 0x0404_0404 * i as u32;
        i += 1;
    }
    words
};

/// `%p`: pointer to `%out[%lane]`.
const OUT: &str = "%p = OpUntypedAccessChainKHR %ptr %Uints %out %u0 %lane\n";

fn with_out(body: &str) -> String {
    format!("{OUT}{body}")
}

#[test]
fn load_reads_the_result_type() {
    for (what, load, expected) in [
        (
            "uint",
            "%a = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %lane
             %v = OpLoad %uint %a",
            [0, 1, 2, 3].map(|i| INPUT[i]),
        ),
        (
            "float bits",
            "%a = OpUntypedInBoundsAccessChainKHR %ptr %Uints %in %u0 %lane
             %f = OpLoad %float %a
             %v = OpBitcast %uint %f",
            [0, 1, 2, 3].map(|i| INPUT[i]),
        ),
        (
            "ushort through an array of ushort",
            "%a = OpUntypedAccessChainKHR %ptr %ushorts %in %lane
             %s = OpLoad %ushort %a
             %v = OpUConvert %uint %s",
            [0x0100, 0x0302, 0x0504, 0x0706],
        ),
        (
            "uchar through an array of uchar",
            "%a = OpUntypedAccessChainKHR %ptr %uchars %in %lane
             %c = OpLoad %uchar %a
             %v = OpUConvert %uint %c",
            [0, 1, 2, 3],
        ),
        (
            "ulong from a pointer to uint",
            "%i = OpIMul %uint %lane %u2
             %a = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %i
             %l = OpLoad %ulong %a
             %w = OpBitcast %uvec2 %l
             %v = OpCompositeExtract %uint %w 1",
            [1, 3, 5, 7].map(|i| INPUT[i]),
        ),
        (
            "uvec4 through an array of uvec4",
            "%a = OpUntypedAccessChainKHR %ptr %uvec4s %in %lane
             %w = OpLoad %uvec4 %a
             %v = OpCompositeExtract %uint %w 2",
            [2, 6, 10, 14].map(|i| INPUT[i]),
        ),
        (
            "the variable itself",
            "%w = OpLoad %uvec2 %in
             %v = OpCompositeExtract %uint %w 1",
            [INPUT[1]; 4],
        ),
        (
            "past the end",
            "%i = OpIAdd %uint %lane %u16
             %a = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %i
             %v = OpLoad %uint %a",
            [0; 4],
        ),
    ] {
        let body = with_out(&format!("{load}\nOpStore %p %v"));
        let shader = Shader {
            body: &body,
            ..Default::default()
        };
        assert_eq!(shader.run_uints(&INPUT, [9; 4]), expected, "{what}");
    }
}

/// Load every scalar and vector type from every readable storage class whose memory is declared as
/// `uvec4`, store it into the `uint` output, and compare bytes.
#[test]
fn every_type_from_every_storage_class() {
    let mut data = bytes(&INPUT);
    let push: Vec<u64> = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect();
    for (scalar, size) in [
        ("OpTypeInt 8 0", 1),
        ("OpTypeInt 8 1", 1),
        ("OpTypeInt 16 0", 2),
        ("OpTypeInt 16 1", 2),
        ("OpTypeFloat 16", 2),
        ("OpTypeInt 32 0", 4),
        ("OpTypeInt 32 1", 4),
        ("OpTypeFloat 32", 4),
        ("OpTypeInt 64 0", 8),
        ("OpTypeInt 64 1", 8),
    ] {
        // Types shared with `DECLARATIONS` must not be declared twice.
        let (declare, scalar_ty) = match scalar {
            "OpTypeInt 8 0" => (String::new(), "%uchar"),
            "OpTypeInt 16 0" => (String::new(), "%ushort"),
            "OpTypeInt 32 0" => (String::new(), "%uint"),
            "OpTypeInt 32 1" => (String::new(), "%int"),
            "OpTypeFloat 32" => (String::new(), "%float"),
            "OpTypeInt 64 0" => (String::new(), "%ulong"),
            _ => (format!("%scalar = {scalar}\n"), "%scalar"),
        };
        for count in 1..=4usize {
            let known = match (scalar_ty, count) {
                (ty, 1) => Some(ty),
                ("%uint", 2) => Some("%uvec2"),
                ("%uint", 4) => Some("%uvec4"),
                ("%float", 2) => Some("%vec2"),
                _ => None,
            };
            let (vector, ty) = match known {
                Some(ty) => (String::new(), ty),
                None => (format!("%T = OpTypeVector {scalar_ty} {count}\n"), "%T"),
            };
            for storage in ["StorageBuffer", "Uniform", "PushConstant"] {
                let binding = if storage == "PushConstant" {
                    ""
                } else {
                    "OpDecorate %source DescriptorSet 0\nOpDecorate %source Binding 2\n"
                };
                let decorations = format!(
                    "{binding}OpDecorate %Source Block
                     OpMemberDecorate %Source 0 Offset 0
                     OpDecorate %uvec4x4 ArrayStride 16"
                );
                let pointer = if storage == "StorageBuffer" {
                    String::new()
                } else {
                    format!("%ptr_source = OpTypeUntypedPointerKHR {storage}\n")
                };
                let ptr = if storage == "StorageBuffer" {
                    "%ptr"
                } else {
                    "%ptr_source"
                };
                let declarations = format!(
                    "{declare}{vector}{pointer}
                     %uvec4x4 = OpTypeArray %uvec4 %u4
                     %Source = OpTypeStruct %uvec4x4
                     %source = OpUntypedVariableKHR {ptr} {storage} %Source"
                );
                let body = format!(
                    "%a = OpUntypedAccessChainKHR {ptr} %Source %source %u0 %lane
                     %v = OpLoad {ty} %a
                     %p = OpUntypedAccessChainKHR %ptr %uvec4s %out %lane
                     OpStore %p %v"
                );
                let len = size * count;
                let shader = Shader {
                    decorations: &decorations,
                    declarations: &declarations,
                    body: &body,
                    ..Default::default()
                };
                let mut out = [0xee; 64 + 32];
                shader.run(&mut [&mut [], &mut out, &mut data], &push, &mut []);
                for lane in 0..4 {
                    let at = 16 * lane;
                    // A wider type is overwritten by the next lane past its stride, and reads
                    // zero past the end of the source.
                    let own = len.min(16);
                    assert_eq!(
                        out[at..at + own],
                        data[at..at + own],
                        "{scalar} x{count} from {storage}, lane {lane}"
                    );
                    if len < 16 {
                        assert!(
                            out[at + len..at + 16].iter().all(|&b| b == 0xee),
                            "{scalar} x{count} from {storage}, lane {lane}: wrote too much"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn store_writes_the_object_type() {
    let shader = Shader {
        body: "%i = OpIMul %uint %lane %u4
               %a = OpUntypedAccessChainKHR %ptr %uchars %out %i
               %c = OpUConvert %uchar %lane
               OpStore %a %c
               %j = OpIAdd %uint %i %u2
               %b = OpUntypedAccessChainKHR %ptr %uchars %out %j
               %s = OpUConvert %ushort %i
               OpStore %b %s",
        ..Default::default()
    };
    // Byte 0 is the lane, byte 1 is untouched, the upper half is `4 * lane`.
    let expected = [0x0000_ff00, 0x0004_ff01, 0x0008_ff02, 0x000c_ff03, u32::MAX];
    assert_eq!(shader.run_uints(&[], [u32::MAX; 5]), expected);
}

#[test]
fn chains_mix_typed_and_untyped_bases() {
    let declarations = "
        %ptr_Uints = OpTypePointer StorageBuffer %Uints
        %ptr_uints = OpTypePointer StorageBuffer %uints
        %ptr_uvec4 = OpTypePointer StorageBuffer %uvec4
        %typed = OpVariable %ptr_Uints StorageBuffer
        %Pair = OpTypeStruct %uvec2 %uvec2
        %pairs = OpTypeRuntimeArray %Pair";
    let decorations = "
        OpDecorate %typed DescriptorSet 0
        OpDecorate %typed Binding 0
        OpMemberDecorate %Pair 0 Offset 0
        OpMemberDecorate %Pair 1 Offset 8
        OpDecorate %pairs ArrayStride 16";
    for (what, chain) in [
        (
            "typed variable",
            "%a = OpUntypedAccessChainKHR %ptr %pairs %typed %lane %u1 %u1",
        ),
        (
            "typed access chain",
            "%t = OpAccessChain %ptr_uints %typed %u0
             %a = OpUntypedAccessChainKHR %ptr %pairs %t %lane %u1 %u1",
        ),
        (
            "untyped chain on untyped chain",
            "%s = OpUntypedAccessChainKHR %ptr %uvec4s %in %lane
             %t = OpUntypedAccessChainKHR %ptr %Pair %s %u1
             %a = OpUntypedAccessChainKHR %ptr %uvec2 %t %u1",
        ),
        (
            "chain without indexes",
            "%s = OpUntypedAccessChainKHR %ptr %pairs %in %lane %u1 %u1
             %a = OpUntypedAccessChainKHR %ptr %uint %s",
        ),
        (
            "copied pointer",
            "%s = OpUntypedAccessChainKHR %ptr %pairs %in %lane
             %t = OpCopyObject %ptr %s
             %a = OpUntypedAccessChainKHR %ptr %Pair %t %u1 %u1",
        ),
    ] {
        let body = with_out(&format!("{chain}\n%v = OpLoad %uint %a\nOpStore %p %v"));
        let shader = Shader {
            decorations,
            declarations,
            body: &body,
            ..Default::default()
        };
        let expected = [3, 7, 11, 15].map(|i| INPUT[i]);
        assert_eq!(shader.run_uints(&INPUT, [9; 4]), expected, "{what}");
    }
}

#[test]
fn ptr_access_chain_uses_the_stride_of_the_base_pointer() {
    let decorations = "
        OpDecorate %ptr_16 ArrayStride 16
        OpDecorate %ptr_8 ArrayStride 8";
    let declarations = "
        %ptr_16 = OpTypeUntypedPointerKHR StorageBuffer
        %ptr_8 = OpTypeUntypedPointerKHR StorageBuffer
        %minus = OpConstant %int -1";
    for (what, chain, expected) in [
        (
            // The stride of the result type must not leak into this step.
            "stride 16, result stride 8",
            "%s = OpUntypedAccessChainKHR %ptr_16 %Uints %in %u0 %u1
             %a = OpUntypedPtrAccessChainKHR %ptr_8 %uint %s %lane",
            [1, 5, 9, 13].map(|i| INPUT[i]),
        ),
        (
            "stride 8, then 16",
            "%s = OpUntypedAccessChainKHR %ptr_8 %Uints %in %u0 %u0
             %t = OpUntypedPtrAccessChainKHR %ptr_16 %uint %s %u1
             %a = OpUntypedInBoundsPtrAccessChainKHR %ptr %uint %t %lane",
            [2, 6, 10, 14].map(|i| INPUT[i]),
        ),
        (
            "indexes walk Base Type",
            "%s = OpUntypedAccessChainKHR %ptr_16 %Uints %in %u0 %u0
             %a = OpUntypedPtrAccessChainKHR %ptr %uvec2 %s %lane %u1",
            [1, 5, 9, 13].map(|i| INPUT[i]),
        ),
        (
            "negative element",
            "%i = OpIAdd %uint %lane %u4
             %s = OpUntypedAccessChainKHR %ptr_16 %Uints %in %u0 %i
             %a = OpUntypedPtrAccessChainKHR %ptr %uint %s %minus",
            [0, 1, 2, 3].map(|i| INPUT[i]),
        ),
    ] {
        let body = with_out(&format!("{chain}\n%v = OpLoad %uint %a\nOpStore %p %v"));
        let shader = Shader {
            decorations,
            declarations,
            body: &body,
            ..Default::default()
        };
        assert_eq!(shader.run_uints(&INPUT, [9; 4]), expected, "{what}");
    }
}

#[test]
fn row_major_matrix_layout_survives_until_the_pointer_is_retyped() {
    let base = Shader {
        decorations: "
            OpDecorate %Matrix Block
            OpMemberDecorate %Matrix 0 Offset 0
            OpMemberDecorate %Matrix 0 RowMajor
            OpMemberDecorate %Matrix 0 MatrixStride 16",
        declarations: "
            %mat2 = OpTypeMatrix %vec2 2
            %Matrix = OpTypeStruct %mat2",
        ..Default::default()
    };
    let store = "%u = OpBitcast %uvec2 %v
                 OpStore %out %u";
    let bits = |i: usize| INPUT[i];
    for (what, load, expected) in [
        (
            "column by chain",
            "%a = OpUntypedAccessChainKHR %ptr %Matrix %in %u0 %u1
             %v = OpLoad %vec2 %a",
            [bits(1), bits(5)],
        ),
        (
            "column in two chains",
            "%m = OpUntypedAccessChainKHR %ptr %Matrix %in %u0
             %a = OpUntypedAccessChainKHR %ptr %mat2 %m %u1
             %v = OpLoad %vec2 %a",
            [bits(1), bits(5)],
        ),
        (
            "whole matrix",
            "%a = OpUntypedAccessChainKHR %ptr %Matrix %in %u0
             %m = OpLoad %mat2 %a
             %v = OpCompositeExtract %vec2 %m 1",
            [bits(1), bits(5)],
        ),
        (
            "other type at the same address",
            "%a = OpUntypedAccessChainKHR %ptr %Matrix %in %u0 %u1
             %w = OpLoad %uvec2 %a
             %v = OpBitcast %vec2 %w",
            [bits(1), bits(2)],
        ),
    ] {
        let body = format!("{load}\n{store}");
        let got = Shader {
            body: &body,
            ..base
        }
        .run_uints(&INPUT, [9; 2]);
        assert_eq!(got, expected, "{what}");
    }
}

#[test]
fn array_length_and_descriptor_arrays() {
    let shader = Shader {
        decorations: "
            OpDecorate %Head Block
            OpMemberDecorate %Head 0 Offset 0
            OpMemberDecorate %Head 1 Offset 16
            OpDecorate %blocks DescriptorSet 0
            OpDecorate %blocks Binding 2",
        declarations: "
            %Head = OpTypeStruct %uvec4 %uvec4s
            %Blocks = OpTypeArray %Uints %u2
            %blocks = OpUntypedVariableKHR %ptr StorageBuffer %Blocks",
        body: "%n0 = OpUntypedArrayLengthKHR %uint %Uints %in 0
               %n1 = OpUntypedArrayLengthKHR %uint %Head %in 1
               %block = OpUntypedAccessChainKHR %ptr %Blocks %blocks %u1
               %n2 = OpUntypedArrayLengthKHR %uint %Uints %block 0
               %a = OpUntypedAccessChainKHR %ptr %Blocks %blocks %u1 %u0 %u2
               %v = OpLoad %uint %a
               %r = OpCompositeConstruct %uvec4 %n0 %n1 %n2 %v
               OpStore %out %r",
        ..Default::default()
    };
    let mut input = bytes(&INPUT);
    let mut out = [0; 16];
    let mut first = [0; 8];
    let mut second = bytes(&[70, 71, 72]);
    shader.run(
        &mut [&mut input, &mut out, &mut first, &mut second],
        &[],
        &mut [],
    );
    assert_eq!(words(&out), [16, 3, 3, 72]);
}

#[test]
fn atomics_use_the_value_type() {
    // `%p` points to `%out[lane]`; results go to `%out[4 + lane]`.
    let body = |atomic: &str| {
        with_out(&format!(
            "%i = OpIAdd %uint %lane %u4
             %q = OpUntypedAccessChainKHR %ptr %Uints %out %u0 %i
             {atomic}
             OpStore %q %old"
        ))
    };
    let start = [10, 11, 12, 13];
    for (atomic, after) in [
        ("%old = OpAtomicLoad %uint %p %u1 %u0", start),
        ("%old = OpAtomicExchange %uint %p %u1 %u0 %u3", [3; 4]),
        (
            "%old = OpAtomicCompareExchange %uint %p %u1 %u0 %u0 %u3 %twelve",
            [10, 11, 3, 13],
        ),
        (
            "%old = OpAtomicIIncrement %uint %p %u1 %u0",
            [11, 12, 13, 14],
        ),
        (
            "%old = OpAtomicIDecrement %uint %p %u1 %u0",
            [9, 10, 11, 12],
        ),
        ("%old = OpAtomicIAdd %uint %p %u1 %u0 %u3", [13, 14, 15, 16]),
        ("%old = OpAtomicISub %uint %p %u1 %u0 %u3", [7, 8, 9, 10]),
        (
            "%old = OpAtomicUMin %uint %p %u1 %u0 %twelve",
            [10, 11, 12, 12],
        ),
        (
            "%old = OpAtomicUMax %uint %p %u1 %u0 %twelve",
            [12, 12, 12, 13],
        ),
        ("%old = OpAtomicAnd %uint %p %u1 %u0 %u8", [8; 4]),
        ("%old = OpAtomicOr %uint %p %u1 %u0 %u1", [11, 11, 13, 13]),
        ("%old = OpAtomicXor %uint %p %u1 %u0 %u1", [11, 10, 13, 12]),
    ] {
        let body = body(atomic);
        let shader = Shader {
            declarations: "%twelve = OpConstant %uint 12",
            body: &body,
            ..Default::default()
        };
        let mut before = [0; 8];
        before[..4].copy_from_slice(&start);
        let got = shader.run_uints(&[], before);
        assert_eq!(got[..4], after, "{atomic}: memory");
        assert_eq!(got[4..], start, "{atomic}: result");
    }
    // Signed minimum on memory declared as `uint`, and the instruction without a result.
    let shader = Shader {
        declarations: "%minus = OpConstant %int -7",
        body: "%a = OpUntypedAccessChainKHR %ptr %Uints %out %u0 %u0
               %old = OpAtomicSMin %int %a %u1 %u0 %minus
               %b = OpUntypedAccessChainKHR %ptr %Uints %out %u0 %u1
               OpAtomicStore %b %u1 %u0 %minus",
        ..Default::default()
    };
    assert_eq!(
        shader.run_uints(&[], [5, 5, 5]),
        [-7i32 as u32, -7i32 as u32, 5]
    );
    // 64 bits wide on memory declared as `uint`: the carry reaches the upper word.
    let shader = Shader {
        body: "%long_one = OpUConvert %ulong %u1
               %old = OpAtomicIAdd %ulong %out %u1 %u0 %long_one",
        ..Default::default()
    };
    assert_eq!(shader.run_uints(&[], [u32::MAX - 3, 6, 5]), [0, 7, 5]);
}

#[test]
fn copies_between_typed_and_untyped_pointers() {
    let declarations = "
        %ptr_uvec2 = OpTypePointer StorageBuffer %uvec2
        %uvec2s = OpTypeRuntimeArray %uvec2
        %Uvec2s = OpTypeStruct %uvec2s
        %ptr_uvec2s = OpTypePointer StorageBuffer %Uvec2s
        %typed_in = OpVariable %ptr_uvec2s StorageBuffer
        %typed_out = OpVariable %ptr_uvec2s StorageBuffer";
    let decorations = "
        OpDecorate %uvec2s ArrayStride 8
        OpDecorate %Uvec2s Block
        OpMemberDecorate %Uvec2s 0 Offset 0
        OpDecorate %typed_in DescriptorSet 0
        OpDecorate %typed_in Binding 0
        OpDecorate %typed_out DescriptorSet 0
        OpDecorate %typed_out Binding 1";
    let pointers = "
        %i = OpIMul %uint %lane %u2
        %src_typed = OpAccessChain %ptr_uvec2 %typed_in %u0 %lane
        %dst_typed = OpAccessChain %ptr_uvec2 %typed_out %u0 %lane
        %src = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %i
        %dst = OpUntypedAccessChainKHR %ptr %Uints %out %u0 %i";
    for copy in [
        // The typed side decides the size: 8 bytes, not the `uint` the chain ended on.
        "OpCopyMemory %dst %src_typed",
        "OpCopyMemory %dst_typed %src",
        "OpCopyMemory %dst %src_typed Aligned 4",
        "OpCopyMemorySized %dst %src %u8",
        "OpCopyMemorySized %dst %src_typed %u8 Aligned 4",
        "OpCopyMemorySized %dst_typed %src %u8 Aligned 4 Aligned 4",
    ] {
        let body = format!("{pointers}\n{copy}");
        let shader = Shader {
            decorations,
            declarations,
            body: &body,
            ..Default::default()
        };
        let got = shader.run_uints(&INPUT, [9; 9]);
        assert_eq!(got[..8], INPUT[..8], "{copy}");
        assert_eq!(got[8], 9, "{copy}");
    }
}

#[test]
fn pointer_comparisons_and_byte_differences() {
    let shader = Shader {
        decorations: "OpDecorate %ptr_16 ArrayStride 16",
        declarations: "%ptr_16 = OpTypeUntypedPointerKHR StorageBuffer",
        body: "%a = OpUntypedAccessChainKHR %ptr_16 %Uints %in %u0 %u1
               %b = OpUntypedAccessChainKHR %ptr_16 %Uints %in %u0 %u4
               %c = OpUntypedAccessChainKHR %ptr_16 %uchars %in %u4
               %d = OpUntypedAccessChainKHR %ptr_16 %uchars %in %u16
               %diff = OpPtrDiff %uint %b %a
               %diff_uchar = OpPtrDiff %uint %d %c
               %eq = OpPtrEqual %bool %a %c
               %ne = OpPtrNotEqual %bool %a %b
               %x = OpSelect %uint %eq %u1 %u0
               %y = OpSelect %uint %ne %u1 %u0
               %r = OpCompositeConstruct %uvec4 %diff %diff_uchar %x %y
               OpStore %out %r",
        ..Default::default()
    };
    // Untyped pointers point into an array of bytes, whatever their stride says.
    assert_eq!(shader.run_uints(&INPUT, [9; 4]), [12, 12, 1, 1]);
}

#[test]
fn variable_pointers() {
    let pick = "%odd = OpBitwiseAnd %uint %lane %u1
                %is_odd = OpINotEqual %bool %odd %u0
                %a = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %lane
                %b = OpUntypedAccessChainKHR %ptr %uvec4s %in %u2";
    // Lanes 1 and 3 read `INPUT[8]`, the others their own element.
    let picked = [INPUT[0], INPUT[8], INPUT[2], INPUT[8]];
    let function = "
        %pass = OpFunction %ptr None %pass_type
        %arg = OpFunctionParameter %ptr
        %pass_entry = OpLabel
        OpReturnValue %arg
        OpFunctionEnd
        %read = OpFunction %uint None %read_type
        %arg2 = OpFunctionParameter %ptr
        %read_entry = OpLabel
        %loaded = OpLoad %uint %arg2
        OpReturnValue %loaded
        OpFunctionEnd";
    let declarations = "
        %pass_type = OpTypeFunction %ptr %ptr
        %read_type = OpTypeFunction %uint %ptr
        %ptr_function = OpTypePointer Function %ptr
        %ptr_private = OpTypePointer Private %ptr
        %private = OpVariable %ptr_private Private
        %null = OpConstantNull %ptr";
    for (what, route, expected) in [
        (
            "select",
            "%s = OpSelect %ptr %is_odd %b %a
             %v = OpLoad %uint %s",
            picked,
        ),
        (
            "select with null",
            "%s = OpSelect %ptr %is_odd %null %a
             %v = OpLoad %uint %s",
            [INPUT[0], 0, INPUT[2], 0],
        ),
        (
            "phi",
            "OpSelectionMerge %join None
             OpBranchConditional %is_odd %then %join
             %then = OpLabel
             OpBranch %join
             %join = OpLabel
             %s = OpPhi %ptr %a %entry %b %then
             %v = OpLoad %uint %s",
            picked,
        ),
        (
            "function parameter and result",
            "%s = OpSelect %ptr %is_odd %b %a
             %t = OpFunctionCall %ptr %pass %s
             %v = OpFunctionCall %uint %read %t",
            picked,
        ),
        (
            "Function variable",
            "%s = OpSelect %ptr %is_odd %b %a
             OpStore %local %s
             %t = OpLoad %ptr %local
             %v = OpLoad %uint %t",
            picked,
        ),
        (
            "Private variable",
            "%s = OpSelect %ptr %is_odd %b %a
             OpStore %private %s
             %t = OpLoad %ptr %private
             %v = OpLoad %uint %t",
            picked,
        ),
        (
            "chain on a selected pointer",
            "%s = OpSelect %ptr %is_odd %b %a
             %t = OpUntypedAccessChainKHR %ptr %uvec2 %s %u1
             %v = OpLoad %uint %t",
            [INPUT[1], INPUT[9], INPUT[3], INPUT[9]],
        ),
    ] {
        let body = format!("{pick}\n{OUT}\n{route}\nOpStore %p %v");
        let shader = Shader {
            declarations,
            locals: "%local = OpVariable %ptr_function Function",
            body: &body,
            functions: function,
            ..Default::default()
        };
        assert_eq!(shader.run_uints(&INPUT, [9; 4]), expected, "{what}");
    }
}

#[test]
fn physical_storage_buffer_pointers() {
    let declarations = "
        %Push = OpTypeStruct %ulong %ulong
        %ptr_push = OpTypeUntypedPointerKHR PushConstant
        %push = OpUntypedVariableKHR %ptr_push PushConstant %Push
        %phys = OpTypeUntypedPointerKHR PhysicalStorageBuffer
        %phys_16 = OpTypeUntypedPointerKHR PhysicalStorageBuffer
        %phys_uvec2 = OpTypePointer PhysicalStorageBuffer %uvec2
        %pass_type = OpTypeFunction %phys %phys";
    let functions = "
        %pass = OpFunction %phys None %pass_type
        %arg = OpFunctionParameter %phys
        %pass_entry = OpLabel
        OpReturnValue %arg
        OpFunctionEnd";
    let decorations = "
        OpDecorate %Push Block
        OpMemberDecorate %Push 0 Offset 0
        OpMemberDecorate %Push 1 Offset 8
        OpDecorate %phys_16 ArrayStride 16";
    let mut input = bytes(&INPUT);
    let base = input.as_mut_ptr() as u64;
    crate::runtime::register_device_memory_range(base, 64);
    for (what, load, expected) in [
        (
            "integer to pointer",
            "%base = OpConvertUToPtr %phys %address
             %a = OpUntypedAccessChainKHR %phys %uints %base %lane
             %v = OpLoad %uint %a Aligned 4",
            [0, 1, 2, 3],
        ),
        (
            "pointer loaded from memory",
            "%base = OpLoad %phys %pa
             %a = OpUntypedAccessChainKHR %phys %uvec4s %base %lane %u1
             %v = OpLoad %uint %a Aligned 4",
            [1, 5, 9, 13],
        ),
        (
            "pointer access chain",
            "%base = OpConvertUToPtr %phys_16 %address
             %a = OpUntypedPtrAccessChainKHR %phys %uint %base %lane
             %v = OpLoad %uint %a Aligned 4",
            [0, 4, 8, 12],
        ),
        (
            "bitcast from untyped",
            "%base = OpConvertUToPtr %phys %address
             %a = OpBitcast %phys_uvec2 %base
             %w = OpLoad %uvec2 %a Aligned 4
             %v = OpCompositeExtract %uint %w 1",
            [1; 4],
        ),
        (
            "bitcast from an integer",
            "%base = OpBitcast %phys %address
             %a = OpUntypedAccessChainKHR %phys %uints %base %lane
             %v = OpLoad %uint %a Aligned 4",
            [0, 1, 2, 3],
        ),
        (
            "bitcast from an integer vector to a typed pointer, and back",
            "%halves = OpBitcast %uvec2 %address
             %base = OpBitcast %phys_uvec2 %halves
             %integer = OpBitcast %ulong %base
             %a = OpBitcast %phys_uvec2 %integer
             %w = OpLoad %uvec2 %a Aligned 4
             %v = OpCompositeExtract %uint %w 1",
            [1; 4],
        ),
        (
            "bitcast to untyped",
            "%base = OpConvertUToPtr %phys_uvec2 %address
             %b = OpBitcast %phys %base
             %a = OpUntypedAccessChainKHR %phys %uints %b %u3
             %v = OpLoad %uint %a Aligned 4",
            [3; 4],
        ),
        (
            "select",
            "%base = OpConvertUToPtr %phys %address
             %a = OpUntypedAccessChainKHR %phys %uints %base %lane
             %b = OpUntypedAccessChainKHR %phys %uvec4s %base %u2
             %s = OpSelect %phys %is_odd %b %a
             %v = OpLoad %uint %s Aligned 4",
            [0, 8, 2, 8],
        ),
        (
            "phi",
            "%base = OpConvertUToPtr %phys %address
             %a = OpUntypedAccessChainKHR %phys %uints %base %lane
             %b = OpUntypedAccessChainKHR %phys %uvec4s %base %u2
             OpSelectionMerge %join None
             OpBranchConditional %is_odd %then %join
             %then = OpLabel
             OpBranch %join
             %join = OpLabel
             %s = OpPhi %phys %a %entry %b %then
             %v = OpLoad %uint %s Aligned 4",
            [0, 8, 2, 8],
        ),
        (
            "function parameter and result",
            "%base = OpConvertUToPtr %phys %address
             %a = OpUntypedAccessChainKHR %phys %uints %base %lane
             %s = OpFunctionCall %phys %pass %a
             %v = OpLoad %uint %s Aligned 4",
            [0, 1, 2, 3],
        ),
    ] {
        let body = with_out(&format!(
            "%pa = OpUntypedAccessChainKHR %ptr_push %Push %push %u0
             %address = OpLoad %ulong %pa
             %odd = OpBitwiseAnd %uint %lane %u1
             %is_odd = OpINotEqual %bool %odd %u0
             {load}
             OpStore %p %v"
        ));
        let shader = Shader {
            decorations,
            declarations,
            body: &body,
            functions,
            ..Default::default()
        };
        let mut out = [0; 16];
        shader.run(&mut [&mut [], &mut out], &[base, 0], &mut []);
        assert_eq!(words(&out), expected.map(|i: usize| INPUT[i]), "{what}");
    }
    crate::runtime::unregister_device_memory_range(base, 64);
}

/// Two Block variables in workgroup memory: `%a` holds 4 words, `%b` starts with `%b[lane]`.
fn workgroup_shader<'a>(decorations: &'a str, body: &'a str) -> Shader<'a> {
    Shader {
        decorations,
        declarations: "
            %uint4 = OpTypeArray %uint %u4
            %Shared = OpTypeStruct %uint4
            %ptr_shared = OpTypeUntypedPointerKHR Workgroup
            %a = OpUntypedVariableKHR %ptr_shared Workgroup %Shared
            %b = OpUntypedVariableKHR %ptr_shared Workgroup %Shared",
        body,
        ..Default::default()
    }
}

#[test]
fn workgroup_blocks_alias_only_when_decorated() {
    const LAYOUT: &str = "
        OpDecorate %Shared Block
        OpMemberDecorate %Shared 0 Offset 0
        OpDecorate %uint4 ArrayStride 4\n";
    let body = with_out(
        "%pa = OpUntypedAccessChainKHR %ptr_shared %Shared %a %u0 %lane
         %pb = OpUntypedAccessChainKHR %ptr_shared %Shared %b %u0 %lane
         OpStore %pb %u8
         OpStore %pa %lane
         %v = OpLoad %uint %pb
         OpStore %p %v",
    );
    for (what, aliased, size, expected) in [
        ("neither", "", 32, [8; 4]),
        ("one", "OpDecorate %a Aliased", 32, [8; 4]),
        (
            "both",
            "OpDecorate %a Aliased\nOpDecorate %b Aliased",
            16,
            [0, 1, 2, 3],
        ),
    ] {
        let decorations = format!("{LAYOUT}{aliased}");
        let shader = workgroup_shader(&decorations, &body);
        assert_eq!(
            shader.compile().unwrap().workgroup_mem_bytes,
            size,
            "{what}"
        );
        let mut out = [0; 16];
        let mut shared = vec![0; 64];
        shader.run(&mut [&mut [], &mut out], &[], &mut shared);
        assert_eq!(words(&out), expected, "{what}");
    }
    // Sized copies and atomics reach workgroup memory too.
    let body = with_out(
        "%pa = OpUntypedAccessChainKHR %ptr_shared %Shared %a %u0 %lane
         OpAtomicStore %pa %u2 %u0 %u3
         %old = OpAtomicIAdd %uint %pa %u2 %u0 %lane
         %pb = OpUntypedAccessChainKHR %ptr_shared %uints %b %lane
         OpCopyMemorySized %pb %pa %u4
         OpCopyMemorySized %p %pb %u4",
    );
    let mut out = [0; 16];
    workgroup_shader(LAYOUT, &body).run(&mut [&mut [], &mut out], &[], &mut [0; 64]);
    assert_eq!(words(&out), [3, 4, 5, 6]);
}

#[test]
fn image_texel_pointer_takes_the_sampled_type() {
    let shader = Shader {
        decorations: "OpDecorate %image DescriptorSet 0
                      OpDecorate %image Binding 2",
        declarations: "
            %Img = OpTypeImage %uint 2D 0 0 0 2 R32ui
            %ptr_img = OpTypePointer UniformConstant %Img
            %image = OpVariable %ptr_img UniformConstant
            %ptr_texel = OpTypeUntypedPointerKHR Image
            %ivec2 = OpTypeVector %int 2
            %origin = OpConstantNull %ivec2",
        body: "%texel = OpImageTexelPointer %ptr_texel %image %origin %u0
               %old = OpAtomicIAdd %uint %texel %u1 %u0 %u1",
        ..Default::default()
    };
    shader
        .compile()
        .expect("atomic through an untyped texel pointer");
}

#[test]
fn fragment_writes_through_untyped_pointers_skip_helper_lanes() {
    for write in [
        "OpStore %p %u8",
        "OpCopyMemorySized %p %in %u4",
        "%q = OpUntypedPtrAccessChainKHR %ptr %uint %p %u0
         OpStore %q %u8",
        "%q = OpCopyObject %ptr %p
         %old = OpAtomicExchange %uint %q %u1 %u0 %u8",
    ] {
        let body = with_out(write);
        let shader = Shader {
            fragment: true,
            body: &body,
            ..Default::default()
        };
        let fs = compile_fragment_shader(&shader.words(), "main").unwrap();
        assert!(fs.has_mem_writes, "{write}");
        let mut input = bytes(&[8]);
        let mut out = [0; 16];
        let mut desc = Box::new(DescriptorTable::default());
        for (binding, data) in [&mut input[..], &mut out[..]].into_iter().enumerate() {
            desc.buffers[0][binding] = DescriptorBufferBinding {
                ptr: data.as_mut_ptr(),
                size: data.len() as u64,
            };
        }
        let setup = TriangleSetup::default();
        let mut color = [0.0; 256];
        let mut depth = [0.0; 64];
        let mut ctx = FragmentWaveContext {
            wave_width: 4,
            exec_mask: 0xf,
            live_mask: 0b1010,
            tri: &setup,
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: color.as_mut_ptr(),
            out_depth: depth.as_mut_ptr(),
            descriptors: &*desc,
            ..Default::default()
        };
        unsafe { (fs.entry_fn)(&mut ctx) };
        assert_eq!(words(&out), [0, 8, 0, 8], "{write}");
    }
}

#[test]
fn read_only_memory_cannot_be_written() {
    for (storage, binding) in [
        (
            "Uniform",
            "OpDecorate %ro DescriptorSet 0\nOpDecorate %ro Binding 2",
        ),
        ("PushConstant", ""),
    ] {
        let decorations = format!(
            "{binding}
             OpDecorate %Ro Block
             OpMemberDecorate %Ro 0 Offset 0"
        );
        let declarations = format!(
            "%Ro = OpTypeStruct %uvec4
             %ptr_ro = OpTypeUntypedPointerKHR {storage}
             %ro = OpUntypedVariableKHR %ptr_ro {storage} %Ro"
        );
        let base = Shader {
            decorations: &decorations,
            declarations: &declarations,
            ..Default::default()
        };
        let read = with_out(
            "%q = OpUntypedAccessChainKHR %ptr_ro %uvec4 %ro %lane
             %v = OpLoad %uint %q
             OpStore %p %v",
        );
        let mut data = bytes(&INPUT[..4]);
        let mut out = [0; 16];
        let push: Vec<u64> = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| u64::from_le_bytes(c))
            .collect();
        let before = push.clone();
        let shader = Shader {
            body: &read,
            ..base
        };
        shader.run(&mut [&mut [], &mut out, &mut data], &push, &mut []);
        assert_eq!(words(&out), INPUT[..4], "{storage}");

        for write in [
            "OpStore %q %u1",
            "OpCopyMemorySized %q %in %u4",
            "%old = OpAtomicIAdd %uint %q %u1 %u0 %u1",
            "%s = OpCopyObject %ptr_ro %q
             OpStore %s %u1",
            // Another type, so the pointer goes through a cast.
            "OpStore %q %lane_float",
        ] {
            let body = format!(
                "%lane_float = OpConvertUToF %float %lane
                 %q = OpUntypedAccessChainKHR %ptr_ro %Ro %ro %u0 %lane
                 {write}"
            );
            // A plain store into a uniform block compiles to nothing; the rest is rejected.
            let shader = Shader {
                body: &body,
                ..base
            };
            match shader.compile() {
                Err(CompileError::Unsupported(_)) => {}
                Err(e) => panic!("{storage}, {write}: {e:?}"),
                Ok(_) => {
                    assert!(write.contains("OpStore"), "{storage}: {write}");
                    let mut input = bytes(&INPUT);
                    shader.run(&mut [&mut input, &mut out, &mut data], &push, &mut []);
                    assert_eq!(words(&data), INPUT[..4], "{storage}: {write}");
                    assert_eq!(push, before, "{storage}: {write}");
                }
            }
        }
    }
}

#[test]
fn invalid_uses_are_rejected() {
    let body = |body: &str| {
        Shader {
            declarations: "
                %ptr_uint = OpTypePointer StorageBuffer %uint
                %Blocks = OpTypeArray %Uints %u2
                %blocks = OpUntypedVariableKHR %ptr StorageBuffer %Blocks",
            body,
            ..Default::default()
        }
        .rejected()
    };
    let chain = "%a = OpUntypedAccessChainKHR";
    for (what, code, reason) in [
        (
            "typed result",
            format!("{chain} %ptr_uint %Uints %in %u0 %u0"),
            "must be an untyped pointer",
        ),
        (
            "Base Type is a pointer",
            format!("{chain} %ptr %ptr_uint %in"),
            "non-pointer type",
        ),
        (
            "Base Type is not a type",
            format!("{chain} %ptr %u1 %in"),
            "non-pointer type",
        ),
        (
            "Base is not a pointer",
            format!("{chain} %ptr %uvec4 %lane %u1"),
            "not a pointer",
        ),
        (
            "index into a scalar",
            format!("{chain} %ptr %uint %in %u0"),
            "without members",
        ),
        (
            "dynamic struct member",
            format!("{chain} %ptr %Uints %in %lane"),
            "struct member",
        ),
        (
            "struct member out of range",
            format!("{chain} %ptr %Uints %in %u1"),
            "struct member",
        ),
        (
            "descriptor array as a block",
            format!("{chain} %ptr %Uints %blocks %u0 %u0"),
            "array of blocks",
        ),
        (
            "block as a descriptor array",
            format!("{chain} %ptr %Blocks %in %u1 %u0 %u0"),
            "array of blocks",
        ),
        (
            "load from a descriptor array",
            "%v = OpLoad %uint %blocks".into(),
            "array of blocks",
        ),
        (
            "copy without a type",
            "OpCopyMemory %out %in".into(),
            "typed pointer",
        ),
        (
            "array length of a non-struct",
            "%n = OpUntypedArrayLengthKHR %uint %uints %in 0".into(),
            "runtime array",
        ),
        (
            "array length of another member",
            "%n = OpUntypedArrayLengthKHR %uint %Uints %in 1".into(),
            "runtime array",
        ),
    ] {
        let got = body(&code);
        assert!(got.contains(reason), "{what}: {got}");
    }

    for (what, declarations, reason) in [
        (
            "no Data Type",
            "%x = OpUntypedVariableKHR %ptr StorageBuffer",
            "Data Type",
        ),
        (
            "storage class mismatch",
            "%x = OpUntypedVariableKHR %ptr Uniform %Uints",
            "differ in storage class",
        ),
        (
            "typed pointer type",
            "%ptr_uints = OpTypePointer StorageBuffer %Uints
             %x = OpUntypedVariableKHR %ptr_uints StorageBuffer %uvec4",
            "untyped pointer type",
        ),
        (
            "OpVariable with an untyped pointer type",
            "%x = OpVariable %ptr StorageBuffer",
            "Data Type",
        ),
        (
            "Private",
            "%ptr_private = OpTypeUntypedPointerKHR Private",
            "not supported for untyped pointers",
        ),
        (
            "UniformConstant",
            "%ptr_constant = OpTypeUntypedPointerKHR UniformConstant",
            "not supported for untyped pointers",
        ),
        (
            "PhysicalStorageBuffer variable",
            "%ptr_phys = OpTypeUntypedPointerKHR PhysicalStorageBuffer
             %x = OpUntypedVariableKHR %ptr_phys PhysicalStorageBuffer %uint",
            "not supported for variables",
        ),
    ] {
        let shader = Shader {
            declarations,
            ..Default::default()
        };
        let got = shader.rejected();
        assert!(got.contains(reason), "{what}: {got}");
    }
}

#[test]
fn memory_budgets_cover_untyped_variables() {
    let compile = |length: u32| {
        let declarations = format!(
            "%length = OpConstant %uint {length}
             %big = OpTypeArray %uint %length
             %Big = OpTypeStruct %big
             %ptr_shared = OpTypeUntypedPointerKHR Workgroup
             %shared = OpUntypedVariableKHR %ptr_shared Workgroup %Big"
        );
        Shader {
            decorations: "OpDecorate %big ArrayStride 4
                          OpDecorate %Big Block
                          OpMemberDecorate %Big 0 Offset 0",
            declarations: &declarations,
            ..Default::default()
        }
        .compile()
        .map(|cs| cs.workgroup_mem_bytes)
    };
    assert_eq!(compile(1024).unwrap(), 4096);
    assert!(matches!(
        compile(1 << 20),
        Err(CompileError::Validation(
            SpirvValidationError::WorkgroupMemoryTooLarge(_)
        ))
    ));
}

#[test]
fn ids_past_the_declared_bound_do_not_collide() {
    // Nothing checks the bound in the header, so new ids must not rely on it.
    let body = with_out(
        "%f = OpConvertUToF %float %lane
         OpStore %p %f",
    );
    let mut words = Shader {
        body: &body,
        ..Default::default()
    }
    .words();
    let expected = [0.0f32, 1.0, 2.0, 3.0].map(f32::to_bits);
    // Whatever id a cast would take next, it must not be one the module uses.
    for bound in 1..=words[3] {
        words[3] = bound;
        let cs = compile_compute_shader(&words, "main")
            .unwrap_or_else(|e| panic!("bound {bound}: {e:?}"));
        let mut out = [0; 16];
        run_compiled(&cs, &mut [&mut [], &mut out], &[], &mut []);
        assert_eq!(self::words(&out), expected, "bound {bound}");
    }
}

#[test]
fn variable_initializer_follows_the_data_type() {
    let words = Shader {
        decorations: "OpDecorate %Shared Block
                      OpMemberDecorate %Shared 0 Offset 0",
        declarations: "
            %Shared = OpTypeStruct %uvec4
            %zero = OpConstantNull %Shared
            %ptr_shared = OpTypeUntypedPointerKHR Workgroup
            %shared = OpUntypedVariableKHR %ptr_shared Workgroup %Shared %zero",
        ..Default::default()
    }
    .words();
    let module = SpirvModule::from_words(&words).unwrap();
    let var = module
        .global_vars
        .values()
        .find(|v| v.storage_class == StorageClass::Workgroup)
        .unwrap();
    let zero = var.initializer.and_then(|id| module.consts.get(&id));
    assert!(matches!(zero, Some(SpirvConst::Null { ty_id }) if *ty_id == var.pointee_ty));
}

/// The shader shapes of the CTS group `untyped_pointers.*.block_array`: `float` blocks behind a
/// dynamically indexed descriptor array, read as `uvec4` blocks through a strided pointer.
#[test]
fn block_arrays_like_cts() {
    let declarations = "
        %ptr_16 = OpTypeUntypedPointerKHR StorageBuffer
        %floats = OpTypeRuntimeArray %float
        %In0 = OpTypeStruct %floats
        %In1 = OpTypeStruct %uvec4s
        %Blocks = OpTypeArray %In0 %u4
        %ptr_In0 = OpTypePointer StorageBuffer %In0
        %ptr_Blocks = OpTypePointer StorageBuffer %Blocks
        %typed_blocks = OpVariable %ptr_Blocks StorageBuffer
        %blocks = OpUntypedVariableKHR %ptr StorageBuffer %Blocks";
    let decorations = "
        OpDecorate %ptr_16 ArrayStride 16
        OpDecorate %floats ArrayStride 4
        OpDecorate %In0 Block
        OpMemberDecorate %In0 0 Offset 0
        OpDecorate %In1 Block
        OpMemberDecorate %In1 0 Offset 0
        OpDecorate %typed_blocks DescriptorSet 0
        OpDecorate %typed_blocks Binding 2
        OpDecorate %blocks DescriptorSet 0
        OpDecorate %blocks Binding 2";
    let next = "%next = OpBitwiseXor %uint %lane %u1
                %low = OpULessThan %bool %lane %u2\n";
    // Lanes 2 and 3 swap their blocks in the select cases.
    let (own, swapped) = ([0, 1, 2, 3], [0, 1, 3, 2]);
    for (what, chain, block) in [
        (
            "basic",
            "%a = OpUntypedAccessChainKHR %ptr %Blocks %blocks %lane %u0 %u5",
            own,
        ),
        (
            "typed variable",
            "%a = OpUntypedAccessChainKHR %ptr %Blocks %typed_blocks %lane %u0 %u5",
            own,
        ),
        (
            "reinterpret, typed chain",
            "%s = OpAccessChain %ptr_In0 %typed_blocks %lane
             %a = OpUntypedAccessChainKHR %ptr %In1 %s %u0 %u1 %u1",
            own,
        ),
        (
            "reinterpret, untyped chain and pointer chain",
            "%s = OpUntypedAccessChainKHR %ptr %Blocks %blocks %lane
             %t = OpUntypedAccessChainKHR %ptr_16 %In1 %s %u0 %u0
             %a = OpUntypedPtrAccessChainKHR %ptr %uvec4 %t %u1 %u1",
            own,
        ),
        (
            "select, typed chain",
            "%s = OpAccessChain %ptr_In0 %typed_blocks %lane
             %t = OpAccessChain %ptr_In0 %typed_blocks %next
             %sel = OpSelect %ptr_In0 %low %s %t
             %a = OpUntypedAccessChainKHR %ptr %In1 %sel %u0 %u1 %u1",
            swapped,
        ),
        (
            "select, untyped chain and pointer chain",
            "%s = OpUntypedAccessChainKHR %ptr %Blocks %blocks %lane
             %t = OpUntypedAccessChainKHR %ptr %Blocks %blocks %next
             %sel = OpSelect %ptr %low %s %t
             %e = OpUntypedAccessChainKHR %ptr_16 %In1 %sel %u0 %u0
             %a = OpUntypedPtrAccessChainKHR %ptr %uvec4 %e %u1 %u1",
            swapped,
        ),
    ] {
        let declarations = format!("{declarations}\n%u5 = OpConstant %uint 5");
        let body = with_out(&format!(
            "{next}{chain}\n%v = OpLoad %uint %a\nOpStore %p %v"
        ));
        let shader = Shader {
            decorations,
            declarations: &declarations,
            body: &body,
            ..Default::default()
        };
        // Block `i` holds `100 * i + j` at word `j`.
        let mut blocks: Vec<Vec<u8>> = (0..4)
            .map(|i| bytes(&std::array::from_fn::<u32, 8, _>(|j| 100 * i + j as u32)))
            .collect();
        let mut out = [0; 16];
        let mut unused = [];
        let mut buffers: Vec<&mut [u8]> = vec![&mut unused, &mut out];
        buffers.extend(blocks.iter_mut().map(|b| &mut b[..]));
        shader.run(&mut buffers, &[], &mut []);
        assert_eq!(words(&out), block.map(|i: u32| 100 * i + 5), "{what}");
    }
}

#[test]
fn selected_workgroup_pointers() {
    let body = with_out(
        "%pa = OpUntypedAccessChainKHR %ptr_shared %Shared %a %u0 %lane
         %pb = OpUntypedAccessChainKHR %ptr_shared %Shared %b %u0 %lane
         %low = OpULessThan %bool %lane %u2
         %s = OpSelect %ptr_shared %low %pa %pb
         OpStore %pa %u1
         OpStore %pb %u2
         OpStore %s %u8
         OpCopyMemorySized %p %pb %u4",
    );
    let shader = workgroup_shader(
        "OpDecorate %Shared Block
         OpMemberDecorate %Shared 0 Offset 0
         OpDecorate %uint4 ArrayStride 4",
        &body,
    );
    let mut out = [0; 16];
    let mut shared = vec![0; 64];
    shader.run(&mut [&mut [], &mut out], &[], &mut shared);
    assert_eq!(words(&out), [2, 2, 8, 8]);
    assert_eq!(words(&shared[..32]), [8, 8, 1, 1, 2, 2, 8, 8]);
}

const PHYSICAL_MATRIX: Shader = Shader {
    fragment: false,
    decorations: "
        OpDecorate %Push Block
        OpMemberDecorate %Push 0 Offset 0
        OpDecorate %Matrix Block
        OpMemberDecorate %Matrix 0 Offset 0
        OpMemberDecorate %Matrix 0 RowMajor
        OpMemberDecorate %Matrix 0 MatrixStride 16",
    declarations: "
        %mat2 = OpTypeMatrix %vec2 2
        %Matrix = OpTypeStruct %mat2
        %Push = OpTypeStruct %ulong
        %ptr_push = OpTypeUntypedPointerKHR PushConstant
        %push = OpUntypedVariableKHR %ptr_push PushConstant %Push
        %phys = OpTypeUntypedPointerKHR PhysicalStorageBuffer
        %load_type = OpTypeFunction %mat2 %phys
        %column_type = OpTypeFunction %vec2 %phys
        %store_type = OpTypeFunction %void %phys %mat2",
    locals: "",
    body: "",
    functions: "
        %load = OpFunction %mat2 None %load_type
        %load_arg = OpFunctionParameter %phys
        %load_entry = OpLabel
        %loaded = OpLoad %mat2 %load_arg Aligned 4
        OpReturnValue %loaded
        OpFunctionEnd
        %column = OpFunction %vec2 None %column_type
        %column_arg = OpFunctionParameter %phys
        %column_entry = OpLabel
        %column_ptr = OpUntypedAccessChainKHR %phys %mat2 %column_arg %u1
        %column_value = OpLoad %vec2 %column_ptr Aligned 4
        OpReturnValue %column_value
        OpFunctionEnd
        %store = OpFunction %void None %store_type
        %store_arg = OpFunctionParameter %phys
        %store_value = OpFunctionParameter %mat2
        %store_entry = OpLabel
        OpStore %store_arg %store_value Aligned 4
        OpReturn
        OpFunctionEnd",
};

/// `%m`: physical pointer to the row-major matrix at the address in the push constants.
const PHYSICAL_MATRIX_POINTER: &str = "
    %pa = OpUntypedAccessChainKHR %ptr_push %Push %push %u0
    %address = OpLoad %ulong %pa
    %base = OpConvertUToPtr %phys %address
    %m = OpUntypedAccessChainKHR %phys %Matrix %base %u0\n";

#[test]
fn physical_row_major_matrix_loads_through_parameters_and_copies() {
    let mut input = bytes(&INPUT);
    let base = input.as_mut_ptr() as u64;
    crate::runtime::register_device_memory_range(base, 64);
    for (what, load) in [
        (
            "parameter",
            "%w = OpFunctionCall %mat2 %load %m
             %v = OpCompositeExtract %vec2 %w 1",
        ),
        (
            "copy",
            "%c = OpCopyObject %phys %m
             %w = OpLoad %mat2 %c Aligned 4
             %v = OpCompositeExtract %vec2 %w 1",
        ),
        (
            "copy of a copy as parameter",
            "%c = OpCopyObject %phys %m
             %d = OpCopyObject %phys %c
             %w = OpFunctionCall %mat2 %load %d
             %v = OpCompositeExtract %vec2 %w 1",
        ),
        (
            "column of a parameter",
            "%v = OpFunctionCall %vec2 %column %m",
        ),
        (
            "column of a copy",
            "%c = OpCopyObject %phys %m
             %a = OpUntypedAccessChainKHR %phys %mat2 %c %u1
             %v = OpLoad %vec2 %a Aligned 4",
        ),
    ] {
        let body = format!(
            "{PHYSICAL_MATRIX_POINTER}{load}
             %u = OpBitcast %uvec2 %v
             OpStore %out %u"
        );
        let mut out = [0; 8];
        Shader {
            body: &body,
            ..PHYSICAL_MATRIX
        }
        .run(&mut [&mut [], &mut out], &[base], &mut []);
        assert_eq!(words(&out), [INPUT[1], INPUT[5]], "{what}");
    }
    crate::runtime::unregister_device_memory_range(base, 64);
}

#[test]
fn physical_row_major_matrix_stores_through_parameters_and_copies() {
    for (what, store) in [
        ("parameter", "%x = OpFunctionCall %void %store %m %value"),
        (
            "copy",
            "%c = OpCopyObject %phys %m
             OpStore %c %value Aligned 4",
        ),
        (
            "copy as parameter",
            "%c = OpCopyObject %phys %m
             %x = OpFunctionCall %void %store %c %value",
        ),
    ] {
        // Columns (1, 2) and (3, 4).
        let body = format!(
            "{PHYSICAL_MATRIX_POINTER}
             %f1 = OpConvertUToF %float %u1
             %f2 = OpConvertUToF %float %u2
             %f3 = OpConvertUToF %float %u3
             %f4 = OpConvertUToF %float %u4
             %c0 = OpCompositeConstruct %vec2 %f1 %f2
             %c1 = OpCompositeConstruct %vec2 %f3 %f4
             %value = OpCompositeConstruct %mat2 %c0 %c1
             {store}"
        );
        let mut memory = bytes(&[9; 8]);
        let base = memory.as_mut_ptr() as u64;
        crate::runtime::register_device_memory_range(base, 32);
        Shader {
            body: &body,
            ..PHYSICAL_MATRIX
        }
        .run(&mut [], &[base], &mut []);
        crate::runtime::unregister_device_memory_range(base, 32);
        let [f1, f2, f3, f4] = [1.0f32, 2.0, 3.0, 4.0].map(f32::to_bits);
        assert_eq!(words(&memory), [f1, f3, 9, 9, f2, f4, 9, 9], "{what}");
    }
}

/// Casts between physical pointers in a loop header, used in the body, after the loop and after a
/// barrier. Lane `i` reads `i + 1` elements, so the lanes leave the loop one by one.
#[test]
fn physical_pointer_casts_in_loops_and_across_barriers() {
    let body = format!(
        "{PHYSICAL_MATRIX_POINTER}
         %first = OpBitcast %phys_uint %base
         OpBranch %header
         %header = OpLabel
         %i = OpPhi %uint %u0 %entry %next_i %continue
         %sum = OpPhi %uint %u0 %entry %next_sum %continue
         %cur = OpPhi %phys_uint %first %entry %next %continue
         %pair = OpBitcast %phys_uvec2 %cur
         %more = OpULessThanEqual %bool %i %lane
         OpLoopMerge %merge %continue None
         OpBranchConditional %more %loop %merge
         %loop = OpLabel
         %w = OpLoad %uvec2 %pair Aligned 4
         %x = OpCompositeExtract %uint %w 1
         %next_sum = OpIAdd %uint %sum %x
         OpBranch %continue
         %continue = OpLabel
         %next_i = OpIAdd %uint %i %u1
         %next = OpPtrAccessChain %phys_uint %cur %u1
         OpBranch %header
         %merge = OpLabel
         OpControlBarrier %u2 %u2 %relaxed
         %last = OpLoad %uvec2 %pair Aligned 4
         %y = OpCompositeExtract %uint %last 0
         %v = OpBitwiseXor %uint %sum %y
         {OUT}
         OpStore %p %v"
    );
    let declarations = format!(
        "{}
         %phys_uint = OpTypePointer PhysicalStorageBuffer %uint
         %phys_uvec2 = OpTypePointer PhysicalStorageBuffer %uvec2",
        PHYSICAL_MATRIX.declarations
    );
    let decorations = format!(
        "{}\nOpDecorate %phys_uint ArrayStride 4",
        PHYSICAL_MATRIX.decorations
    );
    let mut input = bytes(&INPUT);
    let base = input.as_mut_ptr() as u64;
    crate::runtime::register_device_memory_range(base, 64);
    let mut out = [0; 16];
    let cs = Shader {
        body: &body,
        declarations: &declarations,
        decorations: &decorations,
        ..PHYSICAL_MATRIX
    }
    .compile()
    .unwrap();
    assert!(cs.spill_frame_bytes > 0, "a barrier makes a coroutine");
    run_compiled(&cs, &mut [&mut [], &mut out], &[base], &mut []);
    crate::runtime::unregister_device_memory_range(base, 64);
    let expected = [0, 1, 2, 3].map(|lane: usize| {
        let sum = INPUT[1..lane + 2]
            .iter()
            .fold(0, |a: u32, &w| a.wrapping_add(w));
        sum ^ INPUT[lane + 1]
    });
    assert_eq!(words(&out), expected);
}

/// Descriptor arrays `%typed_blocks` and `%blocks` at binding 2.
const BLOCK_ARRAYS: Shader = Shader {
    fragment: false,
    decorations: "
        OpDecorate %typed_blocks DescriptorSet 0
        OpDecorate %typed_blocks Binding 2
        OpDecorate %blocks DescriptorSet 0
        OpDecorate %blocks Binding 2",
    declarations: "
        %Blocks = OpTypeArray %Uints %u4
        %ptr_uint = OpTypePointer StorageBuffer %uint
        %ptr_Blocks = OpTypePointer StorageBuffer %Blocks
        %typed_blocks = OpVariable %ptr_Blocks StorageBuffer
        %blocks = OpUntypedVariableKHR %ptr StorageBuffer %Blocks
        %use_type = OpTypeFunction %void %ptr",
    locals: "",
    body: "",
    functions: "",
};

#[test]
fn copied_block_arrays_stay_descriptor_arrays() {
    for (what, value) in [
        (
            "copy",
            "%b = OpCopyObject %ptr %blocks
             %a = OpUntypedAccessChainKHR %ptr %Blocks %b %lane %u0 %u1
             %v = OpLoad %uint %a",
        ),
        (
            "copy of a copy",
            "%b = OpCopyObject %ptr %blocks
             %c = OpCopyObject %ptr %b
             %a = OpUntypedAccessChainKHR %ptr %Blocks %c %lane %u0 %u1
             %v = OpLoad %uint %a",
        ),
        (
            "pointer chain with Element 0",
            "%b = OpCopyObject %ptr %blocks
             %a = OpUntypedPtrAccessChainKHR %ptr %Blocks %b %u0 %lane %u0 %u1
             %v = OpLoad %uint %a",
        ),
        (
            "copy of a typed pointer",
            "%b = OpCopyObject %ptr_Blocks %typed_blocks
             %a = OpUntypedAccessChainKHR %ptr %Blocks %b %lane %u0 %u1
             %v = OpLoad %uint %a",
        ),
    ] {
        let body = with_out(&format!("{value}\nOpStore %p %v"));
        let shader = Shader {
            body: &body,
            ..BLOCK_ARRAYS
        };
        // Block `i` holds `100 * i + j` at word `j`.
        let mut blocks = [0, 100, 200, 300].map(|first| bytes(&[first, first + 1]));
        let mut out = [0; 16];
        let mut unused = [];
        let mut buffers: Vec<&mut [u8]> = vec![&mut unused, &mut out];
        buffers.extend(blocks.iter_mut().map(|b| &mut b[..]));
        shader.run(&mut buffers, &[], &mut []);
        assert_eq!(words(&out), [1, 101, 201, 301], "{what}");
    }
}

#[test]
fn copied_block_arrays_are_not_memory() {
    for access in [
        "%v = OpLoad %uint %b",
        "%v = OpLoad %Blocks %b",
        "OpStore %b %u1",
        "%v = OpAtomicIAdd %uint %b %u1 %u0 %u1",
        "%q = OpAccessChain %ptr_uint %typed_blocks %u0 %u0 %u0
         OpCopyMemory %b %q",
        "%n = OpUntypedArrayLengthKHR %uint %Uints %b 0",
        "%a = OpUntypedAccessChainKHR %ptr %Uints %b %u0 %u0",
        "%a = OpUntypedPtrAccessChainKHR %ptr %Uints %b %u0 %u0 %u0",
    ] {
        for copies in [
            "%b = OpCopyObject %ptr %blocks",
            "%c = OpCopyObject %ptr %blocks
             %b = OpCopyObject %ptr %c",
        ] {
            let body = format!("{copies}\n{access}");
            let reason = Shader {
                body: &body,
                ..BLOCK_ARRAYS
            }
            .rejected();
            assert!(reason.contains("array of blocks"), "{body}: {reason}");
        }
    }
    // The other way round: a block does not turn into an array of descriptors.
    let reason = Shader {
        body: "%b = OpCopyObject %ptr %in
               %a = OpUntypedAccessChainKHR %ptr %Blocks %b %u1 %u0 %u0",
        ..BLOCK_ARRAYS
    }
    .rejected();
    assert!(reason.contains("array of blocks"), "{reason}");
}

/// The pass does not know what these pointers point to, so the JIT has to refuse.
#[test]
fn block_arrays_of_unknown_origin_are_not_memory() {
    let select = "%low = OpULessThan %bool %lane %u2
                  %s = OpSelect %ptr %low %blocks %blocks\n";
    let call = "%x = OpFunctionCall %void %use %blocks";
    let chain = "%a = OpUntypedAccessChainKHR %ptr";
    let mut compiled = Vec::new();
    for (what, body, callee) in [
        (
            "load from parameter",
            call.to_string(),
            "%v = OpLoad %uint %arg".to_string(),
        ),
        ("store to parameter", call.into(), "OpStore %arg %u1".into()),
        (
            "atomic on parameter",
            call.into(),
            "%v = OpAtomicIAdd %uint %arg %u1 %u0 %u1".into(),
        ),
        (
            "parameter as one block",
            call.into(),
            format!("{chain} %Uints %arg %u0 %u0"),
        ),
        (
            "sized copy from parameter",
            call.into(),
            "OpCopyMemorySized %out %arg %u4".into(),
        ),
        (
            "step over an array of blocks",
            "%a = OpUntypedPtrAccessChainKHR %ptr %Blocks %blocks %u1 %u0 %u0 %u0".into(),
            String::new(),
        ),
        (
            "load from select",
            format!("{select}%v = OpLoad %uint %s"),
            String::new(),
        ),
        (
            "sized copy from select",
            format!("{select}OpCopyMemorySized %out %s %u4"),
            String::new(),
        ),
        (
            "sized copy to select",
            format!("{select}OpCopyMemorySized %s %in %u4"),
            String::new(),
        ),
    ] {
        let functions = format!(
            "%use = OpFunction %void None %use_type
             %arg = OpFunctionParameter %ptr
             %use_entry = OpLabel
             {callee}
             OpReturn
             OpFunctionEnd"
        );
        let shader = Shader {
            body: &body,
            functions: &functions,
            ..BLOCK_ARRAYS
        };
        match shader.compile() {
            Err(CompileError::Unsupported(_)) => {}
            Err(e) => panic!("{what}: {e:?}"),
            Ok(_) => compiled.push(what),
        }
    }
    assert!(compiled.is_empty(), "compiled: {compiled:?}");
}

#[test]
fn sized_copies_reject_block_arrays() {
    for array in ["%blocks", "%typed_blocks", "%copy", "%typed_copy"] {
        for copy in [
            format!("OpCopyMemorySized %out {array} %u4"),
            format!("OpCopyMemorySized {array} %in %u4"),
        ] {
            let body = format!(
                "%copy = OpCopyObject %ptr %blocks
                 %typed_copy = OpCopyObject %ptr_Blocks %typed_blocks
                 {copy}"
            );
            let shader = Shader {
                body: &body,
                ..BLOCK_ARRAYS
            };
            match shader.compile() {
                Err(CompileError::Unsupported(msg)) => {
                    assert!(msg.contains("no byte-addressable backing"), "{copy}: {msg}")
                }
                Err(e) => panic!("{copy}: {e:?}"),
                Ok(_) => panic!("{copy}: compiled"),
            }
        }
    }
    // One element of the array is a buffer like any other.
    let mut second = bytes(&[7]);
    let mut out = [0; 4];
    Shader {
        body: "%block = OpUntypedAccessChainKHR %ptr %Blocks %blocks %u1
               OpCopyMemorySized %out %block %u4",
        ..BLOCK_ARRAYS
    }
    .run(&mut [&mut [], &mut out, &mut [], &mut second], &[], &mut []);
    assert_eq!(words(&out), [7]);
}

#[test]
fn new_ids_do_not_collide_with_ids_outside_functions() {
    // `%set` gets the highest id, and it is neither a type, a constant, a variable nor a result
    // in a block.
    let body = with_out(
        "%f = OpConvertUToF %float %lane
         OpStore %p %f",
    );
    let composite_insert = Op::CompositeInsert as u32;
    // For this one the parser itself makes an id, which holds the changed column.
    let insert = format!(
        "%mat2 = OpTypeMatrix %vec2 2
         %zero = OpConstantNull %mat2
         %one = OpConstant %float 1065353216
         %inserted = OpSpecConstantOp %mat2 {composite_insert} %one %zero 1 1"
    );
    for (declarations, parser_ids) in [("", 0), (&insert, 1)] {
        let mut words = Shader {
            declarations,
            body: &body,
            functions: "%set = OpExtInstImport \"GLSL.std.450\"",
            ..Default::default()
        }
        .words();
        let set = words[3] - 1;
        for bound in [1, set, set + 1] {
            words[3] = bound;
            let module = SpirvModule::from_words(&words).unwrap();
            assert_eq!(module.glsl_std_450_id, Some(set));
            let past_set = module.consts.keys().filter(|&&id| id > set);
            assert_eq!(past_set.count(), parser_ids);
            let instructions = module
                .functions
                .values()
                .flat_map(|f| &f.blocks)
                .flat_map(|b| &b.instructions);
            let results = instructions.filter_map(|i| i.result_id);
            for id in results.chain(module.types.keys().copied()) {
                assert_ne!(id, set, "bound {bound}");
                assert!(!module.consts.contains_key(&id), "bound {bound}: %{id}");
                assert!(id < module.header.bound, "bound {bound}: %{id}");
            }
        }
    }
}

#[test]
fn pointer_difference_needs_two_untyped_pointers() {
    for operands in ["%a %t", "%t %a"] {
        let body = format!(
            "%a = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %u1
             %t = OpAccessChain %ptr_uint %typed %u0 %u0
             %d = OpPtrDiff %uint {operands}"
        );
        let reason = Shader {
            decorations: "
                OpDecorate %ptr_uint ArrayStride 4
                OpDecorate %typed DescriptorSet 0
                OpDecorate %typed Binding 0",
            declarations: "
                %ptr_uint = OpTypePointer StorageBuffer %uint
                %ptr_Uints = OpTypePointer StorageBuffer %Uints
                %typed = OpVariable %ptr_Uints StorageBuffer",
            body: &body,
            ..Default::default()
        }
        .rejected();
        assert!(
            reason.contains("typed and an untyped"),
            "{operands}: {reason}"
        );
    }
}

/// Id 0 is invalid, and `SpirvType::Pointer` uses it for "no pointee".
#[test]
fn type_id_zero_is_not_a_pointee() {
    let zero = "OpTypeInt 0 32 0";
    for (what, declarations, body) in [
        (
            "variable without Data Type",
            format!("{zero}\n%x = OpUntypedVariableKHR %ptr StorageBuffer"),
            "",
        ),
        (
            "Base Type",
            zero.into(),
            "%a = OpUntypedAccessChainKHR %ptr 0 %in",
        ),
        (
            "Structure",
            "OpTypeStruct 0 %uints".into(),
            "%n = OpUntypedArrayLengthKHR %uint 0 %in 0",
        ),
    ] {
        let words = Shader {
            declarations: &declarations,
            body,
            ..Default::default()
        }
        .words();
        assert!(
            matches!(
                SpirvModule::from_words(&words),
                Err(SpirvDecodeError::InvalidUntypedPointer { .. })
            ),
            "{what}"
        );
    }
}

#[test]
fn one_cast_per_retyped_pointer() {
    for (what, body, casts) in [
        (
            "pointer chain, other type",
            "%a = OpUntypedPtrAccessChainKHR %ptr %uvec4 %in %u1",
            1,
        ),
        (
            "pointer chain, same type",
            "%s = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %u0
             %a = OpUntypedPtrAccessChainKHR %ptr %uint %s %u1",
            1,
        ),
        (
            "difference",
            "%a = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %u0
             %b = OpUntypedAccessChainKHR %ptr %Uints %in %u0 %u1
             %d = OpPtrDiff %uint %b %a",
            2,
        ),
    ] {
        let words = Shader {
            body,
            ..Default::default()
        }
        .words();
        let module = SpirvModule::from_words(&words).unwrap();
        let instructions = module
            .functions
            .values()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.instructions);
        let got = instructions.filter(|i| i.op == Op::Bitcast).count();
        assert_eq!(got, casts, "{what}");
    }
}
