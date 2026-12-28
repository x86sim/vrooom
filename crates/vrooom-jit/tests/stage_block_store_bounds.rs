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

//! Regression test: a short store into a stage Output Block must return a
//! compile error instead of panicking while slicing components for the member.

use vrooom_jit::{compile_vertex_shader, CompileError};
use vrooom_spirv::{
    Decoration, ExecutionModel, Op, SpirvModule, SpirvValidationError, SPIRV_MAGIC,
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

const DEC_BLOCK: u32 = Decoration::Block as u32;
const DEC_OFFSET: u32 = Decoration::Offset as u32;

fn short_stage_block_store_spv() -> Vec<u32> {
    let (void, fnty, f32ty, blk, ptr_out, var_out, c_one, func, lbl) = (1, 2, 3, 4, 5, 6, 7, 8, 9);
    let mut w = header(20);
    add(&mut w, Op::Capability, &[1]);
    add(&mut w, Op::MemoryModel, &[0, 1]);
    add(
        &mut w,
        Op::EntryPoint,
        &[ExecutionModel::Vertex as u32, func, 0x6e69_616d, 0, var_out],
    );
    add(&mut w, Op::Decorate, &[blk, DEC_BLOCK]);
    add(&mut w, Op::MemberDecorate, &[blk, 0, DEC_OFFSET, 0]);
    add(&mut w, Op::MemberDecorate, &[blk, 1, DEC_OFFSET, 4]);
    add(&mut w, Op::MemberDecorate, &[blk, 2, DEC_OFFSET, 8]);
    add(&mut w, Op::TypeVoid, &[void]);
    add(&mut w, Op::TypeFunction, &[fnty, void]);
    add(&mut w, Op::TypeFloat, &[f32ty, 32]);
    add(&mut w, Op::TypeStruct, &[blk, f32ty, f32ty, f32ty]);
    add(
        &mut w,
        Op::TypePointer,
        &[ptr_out, vrooom_spirv::StorageClass::Output as u32, blk],
    );
    add(&mut w, Op::Constant, &[f32ty, c_one, 0x3f80_0000]);
    add(
        &mut w,
        Op::Variable,
        &[ptr_out, var_out, vrooom_spirv::StorageClass::Output as u32],
    );
    add(&mut w, Op::Function, &[void, func, 0, fnty]);
    add(&mut w, Op::Label, &[lbl]);
    add(&mut w, Op::Store, &[var_out, c_one]);
    add(&mut w, Op::Return, &[]);
    add(&mut w, Op::FunctionEnd, &[]);
    w
}

#[test]
fn short_stage_block_output_store_returns_error_without_panic() {
    let w = short_stage_block_store_spv();
    assert!(matches!(
        SpirvModule::from_words(&w)
            .expect("parse short store module")
            .validate_for_jit(),
        Err(SpirvValidationError::TypeMismatch { op: Op::Store, .. })
    ));
    let result = std::panic::catch_unwind(|| compile_vertex_shader(&w, "main"));
    assert!(
        result.is_ok(),
        "compiler must not panic on short Block store"
    );
    let err = result
        .unwrap()
        .err()
        .expect("short Block Output store must be rejected");
    assert!(
        matches!(
            err,
            CompileError::Validation(SpirvValidationError::TypeMismatch { op: Op::Store, .. })
                | CompileError::Unsupported(_)
        ),
        "unexpected {err:?}"
    );
}
