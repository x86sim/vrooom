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

//! Keeps values that several conditional blocks need from being recomputed in each of them.
//!
//! Cranelift's egraph pass places a pure instruction at its first use and reuses it only in
//! blocks dominated by that use. SSBO/LDS loads and stores lower to guarded diamonds, so in
//!
//! ```glsl
//! b[i] = x; x = f(x); b[i + 1] = x; x = f(x); b[i + 2] = x; ...
//! ```
//!
//! the first use of every `x` sits in one arm of a diamond, which dominates nothing that
//! follows. Each later store then recomputes the whole chain: `n` stores emit `O(n^2)`
//! instructions, which are slow to compile and slow to run.
//!
//! [`anchor_shared_values`] finds the nearest block that dominates all the uses of such a value
//! and passes the value to one of its successors as an extra block argument. Terminators are
//! never moved, so the egraph has to compute the value there, where every use can see it. The
//! extra parameters are unused, and [`remove_anchors`] drops them right after the egraph pass.

use super::*;
use cranelift_codegen::dominator_tree::DominatorTree;
use cranelift_codegen::entity::packed_option::ReservedValue;
use cranelift_codegen::entity::SecondaryMap;
use cranelift_codegen::flowgraph::ControlFlowGraph;
use cranelift_codegen::ir::{BlockCall, Function, Inst};
use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::OptLevel;

/// Uses kept per value. A value that reaches the limit may stay unanchored, or be anchored below
/// some of its uses; both are only missed optimizations.
const MAX_SITES: usize = 7;

/// Blocks on the hot path where a value will be needed, reduced to those not dominated by
/// another one. Stored inline, because the pass keeps one for every value of the function.
#[derive(Clone, Copy)]
struct Sites {
    len: u32,
    blocks: [Block; MAX_SITES],
}

impl Default for Sites {
    fn default() -> Self {
        Self {
            len: 0,
            blocks: [Block::reserved_value(); MAX_SITES],
        }
    }
}

impl Sites {
    fn as_slice(&self) -> &[Block] {
        &self.blocks[..self.len as usize]
    }

    fn add(&mut self, domtree: &DominatorTree, block: Block) {
        let mut kept = 0;
        for i in 0..self.len as usize {
            let site = self.blocks[i];
            if domtree.block_dominates(site, block) {
                return; // Nothing was dropped before this: sites never dominate each other.
            }
            if !domtree.block_dominates(block, site) {
                self.blocks[kept] = site;
                kept += 1;
            }
        }
        if kept < MAX_SITES {
            self.blocks[kept] = block;
            kept += 1;
        }
        self.len = kept as u32;
    }
}

/// Facts about a block that the pass looks up for many values.
#[derive(Clone, Copy)]
struct BlockInfo {
    /// Distance from the entry block in the dominator tree.
    depth: u32,
    /// Immediate dominator (the block itself for the entry block).
    idom: Block,
    /// A farther dominator. The skips form a skew-binary list, so that a climb of `d` levels
    /// takes `O(log d)` steps with one link per block.
    skip: Block,
    /// Cold, or dominated by a cold block.
    cold: bool,
    /// Index of the first terminator edge whose successor no other edge reaches.
    target: Option<u32>,
}

impl Default for BlockInfo {
    fn default() -> Self {
        Self {
            depth: 0,
            idom: Block::reserved_value(),
            skip: Block::reserved_value(),
            cold: false,
            target: None,
        }
    }
}

type BlockInfos = SecondaryMap<Block, BlockInfo>;

fn block_infos(func: &Function, cfg: &ControlFlowGraph, domtree: &DominatorTree) -> BlockInfos {
    let mut infos = BlockInfos::with_capacity(func.dfg.num_blocks());
    for &block in domtree.cfg_rpo() {
        let mut info = BlockInfo {
            depth: 0,
            idom: block,
            skip: block,
            cold: func.layout.is_cold(block),
            target: anchor_target(func, cfg, block),
        };
        if let Some(idom) = domtree.idom(block) {
            let up = infos[idom];
            let (up1, up2) = (infos[up.skip], infos[infos[up.skip].skip]);
            info.depth = up.depth + 1;
            info.idom = idom;
            info.skip = if up.depth - up1.depth == up1.depth - up2.depth {
                up1.skip
            } else {
                idom
            };
            info.cold |= up.cold;
        }
        infos[block] = info;
    }
    infos
}

fn anchor_target(func: &Function, cfg: &ControlFlowGraph, block: Block) -> Option<u32> {
    let dfg = &func.dfg;
    let term = func.layout.last_inst(block)?;
    let calls = dfg.insts[term].branch_destination(&dfg.jump_tables, &dfg.exception_tables);
    let target = calls.iter().position(|call| {
        // The CFG lists each branch once, even if several of its edges reach the same block.
        let succ = call.block(&dfg.value_lists);
        let same = |other: &&BlockCall| other.block(&dfg.value_lists) == succ;
        cfg.pred_iter(succ).nth(1).is_none() && calls.iter().filter(same).nth(1).is_none()
    })?;
    Some(target as u32)
}

/// Nearest block that dominates all of `sites`, which must not be empty.
fn common_dominator(domtree: &DominatorTree, infos: &BlockInfos, sites: &[Block]) -> Block {
    let covers = |block: Block| sites.iter().all(|&s| domtree.block_dominates(block, s));
    let mut common = sites[0];
    for &site in &sites[1..] {
        if infos[site].depth < infos[common].depth {
            common = site;
        }
    }
    while !covers(common) {
        let BlockInfo { idom, skip, .. } = infos[common];
        common = if covers(skip) { idom } else { skip };
    }
    common
}

/// Runs `Context::optimize`, computing the values shared by sibling blocks only once.
pub(super) fn optimize_with_anchors(
    ctx: &mut cranelift_codegen::Context,
    isa: &dyn TargetIsa,
) -> Result<(), CompileError> {
    let err = |e| CompileError::Cranelift(format!("optimize failed: {e:?}"));
    // Same steps as `Context::optimize`, with the anchors around the egraph pass.
    if isa.flags().enable_nan_canonicalization() {
        ctx.canonicalize_nans(isa).map_err(err)?;
    }
    ctx.verify_if(isa).map_err(err)?;
    ctx.compute_cfg();
    ctx.compute_domtree();
    ctx.eliminate_unreachable_code(isa).map_err(err)?;
    ctx.remove_constant_phis(isa).map_err(err)?;
    ctx.func.dfg.resolve_all_aliases();
    if isa.flags().opt_level() == OptLevel::None {
        return Ok(());
    }
    let anchors = anchor_shared_values(ctx);
    if !anchors.is_empty() {
        ctx.verify_if(isa).map_err(err)?;
    }
    ctx.egraph_pass(isa, &mut Default::default()).map_err(err)?;
    if !anchors.is_empty() {
        remove_anchors(ctx, &anchors);
        ctx.verify_if(isa).map_err(err)?;
    }
    Ok(())
}

/// Constants and address arithmetic: recomputing them is cheaper than keeping them in a register.
fn is_cheap(func: &Function, inst: Inst) -> bool {
    match func.dfg.insts[inst].opcode() {
        Opcode::Iconst
        | Opcode::F32const
        | Opcode::F64const
        | Opcode::Vconst
        | Opcode::SymbolValue
        | Opcode::StackAddr
        | Opcode::Splat
        | Opcode::Bitcast
        | Opcode::Extractlane
        | Opcode::Uextend => true,
        Opcode::Iadd => func.dfg.ctrl_typevar(inst) == types::I64,
        _ => false,
    }
}

fn is_movable(func: &Function, inst: Inst) -> bool {
    let op = func.dfg.insts[inst].opcode();
    !(op.is_terminator()
        || op.is_branch()
        || op.is_call()
        || op.can_load()
        || op.can_store()
        || op.can_trap()
        || op.other_side_effects())
        && func.dfg.inst_results(inst).len() == 1
}

/// Adds the anchors and returns the parameters that carry them, in the order they were added.
/// Needs an up-to-date CFG and dominator tree, which it leaves valid: only block arguments change.
fn anchor_shared_values(ctx: &mut cranelift_codegen::Context) -> Vec<(Block, Value)> {
    let (func, domtree) = (&mut ctx.func, &ctx.domtree);
    let infos = block_infos(func, &ctx.cfg, domtree);
    let mut sites: SecondaryMap<Value, Sites> = SecondaryMap::with_capacity(func.dfg.num_values());
    let mut found: Vec<(Block, u32, Value)> = Vec::new();
    // Postorder with reversed instructions: every use of a value is seen before its definition.
    for &block in domtree.cfg_postorder() {
        if infos[block].cold {
            continue; // Values that only cold blocks need stay there, off the hot path.
        }
        let mut next = func.layout.last_inst(block);
        while let Some(inst) = next {
            next = func.layout.prev_inst(inst);
            let mut inst_sites = Sites::default();
            if is_movable(func, inst) {
                let value = func.dfg.first_result(inst);
                inst_sites = sites[value];
                if inst_sites.len > 1 && !is_cheap(func, inst) {
                    let common = common_dominator(domtree, &infos, inst_sites.as_slice());
                    // Without a target the egraph pass still computes the value at each site.
                    if let Some(target) = infos[common].target {
                        found.push((common, target, value));
                        inst_sites = Sites::default();
                        inst_sites.add(domtree, common);
                    }
                }
            } else {
                inst_sites.add(domtree, block);
            }
            for v in func.dfg.inst_values(inst) {
                for &b in inst_sites.as_slice() {
                    sites[v].add(domtree, b);
                }
            }
        }
    }

    let mut anchors = Vec::with_capacity(found.len());
    for (block, target, value) in found {
        let Some(term) = func.layout.last_inst(block) else {
            continue;
        };
        let dfg = &mut func.dfg;
        let call = &mut dfg.insts[term]
            .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables)
            [target as usize];
        let succ = call.block(&dfg.value_lists);
        if dfg.blocks[succ].params(&dfg.value_lists).len() >= usize::from(u16::MAX) {
            continue;
        }
        call.append_argument(value, &mut dfg.value_lists);
        let ty = dfg.value_type(value);
        anchors.push((succ, dfg.append_block_param(succ, ty)));
    }
    anchors
}

/// Drops the parameters added by [`anchor_shared_values`] and their arguments.
/// Needs an up-to-date CFG, which it leaves valid.
fn remove_anchors(ctx: &mut cranelift_codegen::Context, anchors: &[(Block, Value)]) {
    let (func, cfg) = (&mut ctx.func, &ctx.cfg);
    // The last parameter goes first, so that nothing has to shift.
    for &(block, param) in anchors.iter().rev() {
        if !func.layout.is_block_inserted(block) {
            continue; // The egraph pass folded the branch that led here.
        }
        let dfg = &mut func.dfg;
        let Some(index) = dfg.block_params(block).iter().rposition(|&p| p == param) else {
            continue;
        };
        dfg.remove_block_param(param);
        for pred in cfg.pred_iter(block) {
            let calls = dfg.insts[pred.inst]
                .branch_destination_mut(&mut dfg.jump_tables, &mut dfg.exception_tables);
            for call in calls {
                if call.block(&dfg.value_lists) == block {
                    call.remove(index, &mut dfg.value_lists);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds `fn(f32x4, i32, i64)`; `body` starts in the entry block and gets the parameters.
    fn build(body: impl FnOnce(&mut FunctionBuilder, Value, Value, Value)) -> Function {
        let isa = cached_native_isa("speed").unwrap();
        let mut func = Function::new();
        for ty in [types::F32X4, types::I32, types::I64] {
            func.signature.params.push(AbiParam::new(ty));
        }
        func.signature.call_conv = isa.default_call_conv();
        let mut fctx = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut func, &mut fctx);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let (arg, cond, ptr) = {
            let p = b.block_params(entry);
            (p[0], p[1], p[2])
        };
        body(&mut b, arg, cond, ptr);
        b.seal_all_blocks();
        b.finalize(isa.frontend_config());
        func
    }

    /// `if cond { store value }`, and continues after it.
    fn guarded_store(b: &mut FunctionBuilder, cond: Value, value: Value, ptr: Value, cold: bool) {
        let (store, next) = (b.create_block(), b.create_block());
        if cold {
            b.set_cold_block(store);
        }
        b.ins().brif(cond, store, &[], next, &[]);
        b.switch_to_block(store);
        b.ins().store(MemFlagsData::trusted(), value, ptr, 0);
        b.ins().jump(next, &[]);
        b.switch_to_block(next);
    }

    fn count(func: &Function, op: Opcode) -> usize {
        func.layout
            .blocks()
            .flat_map(|b| func.layout.block_insts(b))
            .filter(|&i| func.dfg.insts[i].opcode() == op)
            .count()
    }

    /// Parameters of all blocks but the entry block.
    fn block_param_count(func: &Function) -> usize {
        let entry = func.layout.entry_block().unwrap();
        func.layout
            .blocks()
            .filter(|&b| b != entry)
            .map(|b| func.dfg.block_params(b).len())
            .sum()
    }

    fn analyzed(func: Function) -> cranelift_codegen::Context {
        let mut ctx = cranelift_codegen::Context::for_function(func);
        ctx.compute_cfg();
        ctx.compute_domtree();
        ctx
    }

    fn optimized(func: Function) -> Function {
        let isa = cached_native_isa("speed").unwrap();
        let mut ctx = cranelift_codegen::Context::for_function(func);
        optimize_with_anchors(&mut ctx, &*isa).unwrap();
        ctx.verify(&*isa).unwrap();
        ctx.func
    }

    #[test]
    fn guarded_store_chain_stays_linear() {
        for n in [1usize, 2, 40, 400] {
            let func = optimized(build(|b, arg, cond, ptr| {
                let mut x = arg;
                for _ in 0..n {
                    x = b.ins().fadd(x, arg);
                    guarded_store(b, cond, x, ptr, false);
                }
                b.ins().return_(&[]);
            }));
            assert_eq!(count(&func, Opcode::Fadd), n, "n = {n}");
            assert_eq!(count(&func, Opcode::Store), n, "n = {n}");
            assert_eq!(block_param_count(&func), 0, "n = {n}");
        }
    }

    #[test]
    fn anchor_that_folds_to_a_loop_param_is_removed() {
        // `i + 0` is anchored, then the egraph pass turns it into the loop parameter `i`, which
        // `remove_constant_phis` would not see as a constant.
        let func = build(|b, arg, cond, ptr| {
            let (header, exit) = (b.create_block(), b.create_block());
            let i = b.append_block_param(header, types::I32);
            b.ins().jump(header, &[cond.into()]);
            b.switch_to_block(header);
            let zero = b.ins().iconst(types::I32, 0);
            let same = b.ins().iadd(i, zero);
            guarded_store(b, cond, same, ptr, false);
            guarded_store(b, cond, same, ptr, false);
            let next = b.ins().iadd_imm_s(i, -1);
            b.ins().store(MemFlagsData::trusted(), arg, ptr, 16);
            b.ins().brif(next, header, &[next.into()], exit, &[]);
            b.switch_to_block(exit);
            b.ins().return_(&[]);
        });
        let mut ctx = analyzed(func.clone());
        assert_eq!(anchor_shared_values(&mut ctx).len(), 1);
        assert_eq!(block_param_count(&ctx.func), 2);
        // Only the loop parameter is left.
        assert_eq!(block_param_count(&optimized(func)), 1);
    }

    #[test]
    fn anchor_on_a_folded_branch_is_removed() {
        // The egraph pass folds the branch that carries the anchor, whichever way it goes.
        for taken in [0, 1] {
            let func = build(|b, arg, cond, ptr| {
                let x = b.ins().fadd(arg, arg);
                let known = b.ins().iconst(types::I32, taken);
                guarded_store(b, known, x, ptr, false);
                guarded_store(b, cond, x, ptr, false);
                b.ins().return_(&[]);
            });
            assert_eq!(anchor_shared_values(&mut analyzed(func.clone())).len(), 1);
            let func = optimized(func);
            assert_eq!(count(&func, Opcode::Fadd), 1, "taken = {taken}");
            assert_eq!(block_param_count(&func), 0, "taken = {taken}");
        }
    }

    #[test]
    fn cold_uses_do_not_hide_hot_ones() {
        let shared = |hot: usize| {
            build(|b, arg, cond, ptr| {
                let x = b.ins().fadd(arg, arg);
                for _ in 0..hot {
                    guarded_store(b, cond, x, ptr, false);
                }
                // More than `MAX_SITES`, and visited before the hot uses.
                for _ in 0..2 * MAX_SITES {
                    guarded_store(b, cond, x, ptr, true);
                }
                b.ins().return_(&[]);
            })
        };
        assert_eq!(anchor_shared_values(&mut analyzed(shared(2))).len(), 1);
        assert_eq!(count(&optimized(shared(2)), Opcode::Fadd), 1);
        // Values needed only in cold blocks stay off the hot path.
        assert!(anchor_shared_values(&mut analyzed(shared(0))).is_empty());
    }

    #[test]
    fn block_without_a_target_gets_no_anchor() {
        // A loop pre-guard: both successors of the entry block have another predecessor.
        let func = build(|b, arg, cond, ptr| {
            let (header, exit) = (b.create_block(), b.create_block());
            let y = b.ins().fmul(arg, arg);
            let x = b.ins().fadd(y, arg);
            b.ins().brif(cond, header, &[], exit, &[]);
            b.switch_to_block(header);
            b.ins().store(MemFlagsData::trusted(), x, ptr, 0);
            let again = b.ins().load(types::I32, MemFlagsData::trusted(), ptr, 32);
            b.ins().brif(again, header, &[], exit, &[]);
            b.switch_to_block(exit);
            b.ins().store(MemFlagsData::trusted(), x, ptr, 16);
            b.ins().return_(&[]);
        });
        assert!(anchor_shared_values(&mut analyzed(func.clone())).is_empty());
        assert_eq!(block_param_count(&optimized(func)), 0);
    }

    #[test]
    fn common_dominator_matches_a_plain_climb() {
        // Random nested and sequential diamonds, some of them cold.
        fn blocks(b: &mut FunctionBuilder, cond: Value, seed: &mut u32, depth: u32) {
            for _ in 0..4 {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 17;
                *seed ^= *seed << 5;
                let (then, next) = (b.create_block(), b.create_block());
                if seed.is_multiple_of(5) {
                    b.set_cold_block(then);
                }
                b.ins().brif(cond, then, &[], next, &[]);
                b.switch_to_block(then);
                if depth > 0 && !seed.is_multiple_of(4) {
                    blocks(b, cond, seed, depth - 1);
                }
                b.ins().jump(next, &[]);
                b.switch_to_block(next);
            }
        }
        let mut seed = 0x9E37_79B9;
        let ctx = analyzed(build(|b, _, cond, _| {
            blocks(b, cond, &mut seed, 3);
            b.ins().return_(&[]);
        }));
        let domtree = &ctx.domtree;
        let infos = block_infos(&ctx.func, &ctx.cfg, domtree);
        let all: Vec<Block> = domtree.cfg_rpo().copied().collect();
        assert!(all.len() > 200);
        for &block in &all {
            let chain = || std::iter::successors(Some(block), |&b| domtree.idom(b));
            assert_eq!(infos[block].depth as usize, chain().count() - 1);
            assert_eq!(
                infos[block].cold,
                chain().any(|b| ctx.func.layout.is_cold(b))
            );
            for step in [1, 7, 31] {
                let sites: Vec<Block> = (0..3)
                    .map(|k| all[(block.as_u32() as usize * 17 + k * step) % all.len()])
                    .collect();
                let expected = std::iter::successors(Some(sites[0]), |&b| domtree.idom(b))
                    .find(|&b| sites.iter().all(|&s| domtree.block_dominates(b, s)))
                    .unwrap();
                assert_eq!(common_dominator(domtree, &infos, &sites), expected);
            }
        }
    }
}
