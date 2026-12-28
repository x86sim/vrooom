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

//! Regression test: InterpolateAtOffset must reject scalar/integer offset operands
//! with a compile error instead of panicking on the 2-component index.

use vrooom_jit::{compile_fragment_shader, CompileError};
use vrooom_spirv::{
    Decoration, ExecutionMode, ExecutionModel, GlslStd450Op, Op, StorageClass, SPIRV_MAGIC,
};

fn inst(op: Op, ops: &[u32]) -> Vec<u32> {
    let wc = (ops.len() + 1) as u32;
    let mut v = vec![(wc << 16) | (op as u16 as u32)];
    v.extend_from_slice(ops);
    v
}

fn header(bound: u32) -> Vec<u32> {
    vec![SPIRV_MAGIC, 0x0001_0600, 0, bound, 0]
}

fn add(w: &mut Vec<u32>, op: Op, ops: &[u32]) {
    w.extend(inst(op, ops));
}

fn interpolate_at_offset_spv(wrong_type_vec2: bool) -> Vec<u32> {
    let (void, fnty, f32ty, u32ty, vec2ty, vec4ty, uvec2ty) = (1, 2, 3, 4, 5, 6, 7);
    let (ptr_input_f32, ptr_output_vec4) = (8, 9);
    let (c_f32, off_scalar, off_uvec2) = (10, 11, 12);
    let (in_var, out_var) = (14, 15);
    let (glsl, func, lbl, interp_res, composite) = (20, 30, 31, 32, 33);

    let mut w = header(64);
    add(&mut w, Op::Capability, &[1]);
    add(
        &mut w,
        Op::ExtInstImport,
        &[glsl, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0],
    );
    add(&mut w, Op::MemoryModel, &[0, 1]);
    add(
        &mut w,
        Op::EntryPoint,
        &[
            ExecutionModel::Fragment as u32,
            func,
            0x6e69_616d,
            0,
            in_var,
            out_var,
        ],
    );
    add(
        &mut w,
        Op::ExecutionMode,
        &[func, ExecutionMode::OriginUpperLeft as u32],
    );
    add(
        &mut w,
        Op::Decorate,
        &[in_var, Decoration::Location as u32, 0],
    );
    add(
        &mut w,
        Op::Decorate,
        &[out_var, Decoration::Location as u32, 0],
    );

    add(&mut w, Op::TypeVoid, &[void]);
    add(&mut w, Op::TypeFunction, &[fnty, void]);
    add(&mut w, Op::TypeFloat, &[f32ty, 32]);
    add(&mut w, Op::TypeInt, &[u32ty, 32, 0]);
    add(&mut w, Op::TypeVector, &[vec2ty, f32ty, 2]);
    add(&mut w, Op::TypeVector, &[vec4ty, f32ty, 4]);
    add(&mut w, Op::TypeVector, &[uvec2ty, u32ty, 2]);
    add(
        &mut w,
        Op::TypePointer,
        &[ptr_input_f32, StorageClass::Input as u32, f32ty],
    );
    add(
        &mut w,
        Op::TypePointer,
        &[ptr_output_vec4, StorageClass::Output as u32, vec4ty],
    );
    add(&mut w, Op::Constant, &[f32ty, c_f32, 0x3e80_0000]); // 0.25
    add(&mut w, Op::Constant, &[f32ty, off_scalar, 0x3e80_0000]);
    add(&mut w, Op::ConstantNull, &[uvec2ty, off_uvec2]);
    add(
        &mut w,
        Op::Variable,
        &[ptr_input_f32, in_var, StorageClass::Input as u32],
    );
    add(
        &mut w,
        Op::Variable,
        &[ptr_output_vec4, out_var, StorageClass::Output as u32],
    );

    add(&mut w, Op::Function, &[void, func, 0, fnty]);
    add(&mut w, Op::Label, &[lbl]);
    let off = if wrong_type_vec2 {
        off_uvec2
    } else {
        off_scalar
    };
    add(
        &mut w,
        Op::ExtInst,
        &[
            f32ty,
            interp_res,
            glsl,
            GlslStd450Op::InterpolateAtOffset as u32,
            in_var,
            off,
        ],
    );
    add(
        &mut w,
        Op::CompositeConstruct,
        &[
            vec4ty, composite, interp_res, interp_res, interp_res, interp_res,
        ],
    );
    add(&mut w, Op::Store, &[out_var, composite]);
    add(&mut w, Op::Return, &[]);
    add(&mut w, Op::FunctionEnd, &[]);
    w
}

#[test]
fn interpolate_at_offset_scalar_operand_returns_unsupported() {
    let w = interpolate_at_offset_spv(false);
    let result = std::panic::catch_unwind(|| compile_fragment_shader(&w, "main"));
    assert!(
        result.is_ok(),
        "compiler must not panic on scalar offset operand"
    );
    let err = result
        .unwrap()
        .err()
        .expect("scalar InterpolateAtOffset operand must be rejected");
    assert!(
        matches!(err, CompileError::Unsupported(_)),
        "unexpected {err:?}"
    );
}

#[test]
fn interpolate_at_offset_wrong_type_vector_returns_unsupported() {
    let w = interpolate_at_offset_spv(true);
    let result = std::panic::catch_unwind(|| compile_fragment_shader(&w, "main"));
    assert!(
        result.is_ok(),
        "compiler must not ICE on integer offset vector"
    );
    let err = result
        .unwrap()
        .err()
        .expect("integer InterpolateAtOffset vector must be rejected");
    assert!(
        matches!(err, CompileError::Unsupported(_)),
        "unexpected {err:?}"
    );
}
