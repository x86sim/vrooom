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

//! Rounding `f32x4` to half precision with the CPU's own conversions, `vcvtps2ph` and `vcvtph2ps`.
//! Shaders in half precision round after every operation, and the bitwise version takes ~13
//! instructions.
//!
//! Cranelift has neither instruction. A shader's CLIF says `x86_pmulhrsw(x, x)` for the rounding, an
//! operation nothing else here uses and no optimization knows. `split` turns each, once the function
//! is optimized, into two instructions with the lengths and operands of the real ones, each at a
//! source location of its own; `patch` finds them by those in the machine code and rewrites them.

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{types, Function, Inst, InstBuilder, MemFlagsData, Opcode, SourceLoc, Value};
use cranelift_codegen::ir::immediates::V128Imm;
use cranelift_codegen::{Final, MachBufferFinalized, MachSrcLoc};
use cranelift_frontend::FunctionBuilder;
use std::sync::atomic::{AtomicBool, Ordering};

/// Set if `patch` ever fails: the bitwise version from then on.
static FAILED: AtomicBool = AtomicBool::new(false);

pub(crate) fn enabled() -> bool {
    crate::texture::has_avx2_fma_f16c() && !FAILED.load(Ordering::Relaxed)
}

/// `v` rounded to half precision, to nearest even, as `f32x4`.
pub(crate) fn quantize(fb: &mut FunctionBuilder, v: Value) -> Value {
    let words = fb.ins().bitcast(types::I16X8, little(), v);
    let rounded = fb.ins().x86_pmulhrsw(words, words);
    fb.ins().bitcast(types::F32X4, little(), rounded)
}

fn little() -> MemFlagsData {
    MemFlagsData::new().with_endianness(cranelift_codegen::ir::Endianness::Little)
}

/// Both stand-ins for each rounding in an optimized function. Returns how many source locations
/// (from 1 on, odd ones `vcvtps2ph`) they have.
pub(crate) fn split(func: &mut Function) -> u32 {
    let blocks: Vec<_> = func.layout.blocks().collect();
    let marked: Vec<Inst> = blocks
        .iter()
        .flat_map(|&b| func.layout.block_insts(b))
        .filter(|&i| func.dfg.insts[i].opcode() == Opcode::X86Pmulhrsw)
        .collect();
    if marked.is_empty() {
        return 0;
    }
    // `vpalignr` by one byte.
    let align = func.dfg.immediates.push(V128Imm(core::array::from_fn(|i| i as u8 + 1)).to_vec().into());
    let mut loc = 0;
    for inst in marked {
        let v = func.dfg.inst_args(inst)[0];
        let mut pos = FuncCursor::new(func).at_inst(inst);
        pos.set_srcloc(SourceLoc::new(loc + 1));
        let bytes = pos.ins().bitcast(types::I8X16, little(), v);
        let half = pos.ins().shuffle(bytes, bytes, align);
        let half = pos.ins().bitcast(types::I16X8, little(), half);
        pos.func.dfg.inst_args_mut(inst).fill(half);
        pos.func.set_srcloc(inst, SourceLoc::new(loc + 2));
        loc += 2;
    }
    loc
}

/// The function's code with the real instructions at its `locs` source locations. None: one wasn't
/// there as expected, and shaders have to be compiled again without them.
pub(crate) fn patch(buffer: &MachBufferFinalized<Final>, locs: u32) -> Option<Vec<u8>> {
    let mut code = buffer.data().to_vec();
    let mut seen = vec![false; locs as usize];
    for &MachSrcLoc { start, end, loc } in buffer.get_srclocs_sorted() {
        if loc.is_default() {
            continue;
        }
        let seen = seen.get_mut((loc.bits() as usize).wrapping_sub(1))?;
        // Moves of the register allocator may stand beside the instruction.
        let range = &mut code[start as usize..end as usize];
        let ps2ph = loc.bits() % 2 == 1;
        let mut at = (0..range.len()).filter(|&i| stand_in(&range[i..], ps2ph));
        let Some(i) = at.next() else { continue };
        if *seen || at.next().is_some() {
            return None;
        }
        *seen = true;
        rewrite(&mut range[i..], ps2ph);
    }
    seen.iter().all(|&s| s).then_some(code)
}

pub(crate) fn give_up() {
    if !FAILED.swap(true, Ordering::Relaxed) {
        eprintln!("[vrooom] F16C instructions not placed: rounding to half precision in software");
    }
}

/// Whether `code` starts with a `vpalignr` by one byte or a `vpmulhrsw`, of registers only. The two
/// sources are one value, though the register allocator may have copied it: `rewrite` keeps the second.
fn stand_in(code: &[u8], ps2ph: bool) -> bool {
    let (map, opcode, len) = if ps2ph { (3, 0x0F, 6) } else { (2, 0x0B, 5) };
    code.len() >= len
        && code[0] == 0xC4
        && code[1] & 0x1F == map
        && code[2] & 7 == 1
        && code[3] == opcode
        && code[4] >> 6 == 3
        && (!ps2ph || code[5] == 1)
}

fn rewrite(code: &mut [u8], ps2ph: bool) {
    // No second source register, 128 bits, the 66 prefix.
    code[2] = 0x79;
    if ps2ph {
        // Its destination is the `rm` operand: swap the registers, and their high bits R and B.
        let (r, b) = (code[1] >> 7, (code[1] >> 5) & 1);
        code[1] = b << 7 | 0x40 | r << 5 | 3;
        code[3] = 0x1D;
        code[4] = 0xC0 | (code[4] & 7) << 3 | (code[4] >> 3) & 7;
        code[5] = 0; // round to nearest even, whatever MXCSR says
    } else {
        code[3] = 0x13;
    }
}
