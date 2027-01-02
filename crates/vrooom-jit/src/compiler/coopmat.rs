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

//! SPIR-V `VK_KHR_cooperative_matrix` (`SPV_KHR_cooperative_matrix`) compiler lowering.
//!
//! Each `16×16` cooperative matrix value is backed by a [`CoopMatBacking`] (16-byte-aligned
//! Cranelift `StackSlot` in non-barrier shaders, or persistent per-strip `Spill(u32)` offset in
//! barrier/wide-subgroup coroutine shaders — zero copy across `OpControlBarrier`).
//!
//! Layout per 4-lane strip (`G ∈ {4, 8, 16, 32, 64}`, `L = 256 / G` elements per invocation):
//! `[lane0: [T; L], lane1: [T; L], lane2: [T; L], lane3: [T; L]]` at native element width `T`.
//! - For `G == 4`, the strip buffer IS the entire row-major `[T; 256]` tile -> zero-copy direct
//!   call into wide `fearless_simd` `16×16×16` microkernels.
//! - For `G > 4` (`K = G / 4` strips), `OpCooperativeMatrixMulAddKHR` gathers/scatters via
//!   `SubgroupScratch::coopmat_{a,b,c,out}` across two cooperative subgroup yields.

use super::*;
use crate::coopmat::{
    COOPMAT_BINOP_FADD, COOPMAT_BINOP_FDIV, COOPMAT_BINOP_FMUL, COOPMAT_BINOP_FSUB,
    COOPMAT_BINOP_IADD, COOPMAT_BINOP_IMUL, COOPMAT_BINOP_ISUB, COOPMAT_BINOP_SDIV,
    COOPMAT_BINOP_UDIV, COOPMAT_ELEM_F16, COOPMAT_ELEM_F32, COOPMAT_ELEM_I32, COOPMAT_ELEM_I8,
    COOPMAT_ELEM_U32, COOPMAT_ELEM_U8, COOPMAT_UNOP_BITCAST, COOPMAT_UNOP_FCONVERT,
    COOPMAT_UNOP_FCONVERT_RTZ, COOPMAT_UNOP_FNEG, COOPMAT_UNOP_FTOS, COOPMAT_UNOP_FTOU,
    COOPMAT_UNOP_SCONVERT, COOPMAT_UNOP_SNEG, COOPMAT_UNOP_STOF, COOPMAT_UNOP_UCONVERT,
    COOPMAT_UNOP_UTOF,
};

/// Maximum cumulative spill bytes reserved for cooperative matrices in barrier/coroutine shaders (1 MiB).
const MAX_COOPMAT_STORAGE_BYTES: u32 = 1024 * 1024;
/// Maximum cumulative stack-slot bytes reserved for cooperative matrices in non-barrier shaders (256 KiB).
const MAX_COOPMAT_STACK_BYTES: u32 = 256 * 1024;

#[derive(Copy, Clone, Debug)]
pub(super) struct CoopMatInfo {
    pub(super) elem_kind: u32,
    pub(super) elem_bytes: usize,
    pub(super) elems_per_lane: usize,
    pub(super) lane_bytes: usize,
    pub(super) strip_bytes: usize,
    pub(super) elem_is_float: bool,
    pub(super) mat_use: u32,
}

impl<'a> WaveLowerer<'a> {
    pub(super) fn coopmat_info(&self, ty_id: u32) -> Option<CoopMatInfo> {
        if self.stage != CompileStage::Compute {
            return None;
        }
        let Some(SpirvType::CooperativeMatrixKHR {
            elem_ty,
            scope,
            rows,
            cols,
            mat_use,
            ..
        }) = self.spv.types.get(&ty_id)
        else {
            return None;
        };
        if *scope != 3 || *rows != 16 || *cols != 16 || *mat_use > 2 {
            return None;
        }
        let sg = (self.subgroup_size as usize).clamp(4, 64);
        let elems_per_lane = 256 / sg;
        let (elem_kind, elem_bytes, elem_is_float) = match self.spv.types.get(elem_ty) {
            Some(SpirvType::Float { width: 16 }) => (COOPMAT_ELEM_F16, 2, true),
            Some(SpirvType::Float { width: 32 }) => (COOPMAT_ELEM_F32, 4, true),
            Some(SpirvType::Int {
                width: 8,
                signed: true,
            }) => (COOPMAT_ELEM_I8, 1, false),
            Some(SpirvType::Int {
                width: 8,
                signed: false,
            }) => (COOPMAT_ELEM_U8, 1, false),
            Some(SpirvType::Int {
                width: 32,
                signed: true,
            }) => (COOPMAT_ELEM_I32, 4, false),
            Some(SpirvType::Int {
                width: 32,
                signed: false,
            }) => (COOPMAT_ELEM_U32, 4, false),
            _ => return None,
        };
        let lane_bytes = elems_per_lane * elem_bytes;
        Some(CoopMatInfo {
            elem_kind,
            elem_bytes,
            elems_per_lane,
            lane_bytes,
            strip_bytes: lane_bytes * 4,
            elem_is_float,
            mat_use: *mat_use,
        })
    }

    pub(super) fn is_coopmat_type(&self, ty_id: u32) -> bool {
        matches!(
            self.spv.types.get(&ty_id),
            Some(SpirvType::CooperativeMatrixKHR { .. })
        )
    }

    /// If `ty_id` is a `CooperativeMatrixKHR` or nested `Array<...<CooperativeMatrixKHR>>`,
    /// returns `Some((total_matrix_count, leaf_coopmat_ty_id))`.
    pub(super) fn coopmat_var_count(&self, ty_id: u32) -> Option<(usize, u32)> {
        let mut cur = ty_id;
        let mut count = 1usize;
        for _ in 0..=32 {
            match self.spv.types.get(&cur) {
                Some(SpirvType::CooperativeMatrixKHR { .. }) => {
                    return Some((count.max(1), cur));
                }
                Some(SpirvType::Array {
                    elem_ty,
                    len_const_id,
                    ..
                }) => {
                    let len = (self.const_u32(*len_const_id).unwrap_or(1) as usize).max(1);
                    count = count.checked_mul(len)?;
                    cur = *elem_ty;
                }
                _ => return None,
            }
        }
        None
    }

    pub(super) fn alloc_coopmat_storage(
        &mut self,
        mat_count: usize,
        coopmat_ty: u32,
    ) -> Result<CoopMatBacking, CompileError> {
        let info = self.coopmat_info(coopmat_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{coopmat_ty}"))
        })?;
        let raw_bytes = mat_count
            .max(1)
            .checked_mul(info.strip_bytes)
            .and_then(|b| u32::try_from(b).ok())
            .ok_or_else(|| CompileError::OutOfMemory("coopmat storage size overflow".into()))?;
        let aligned_bytes = raw_bytes
            .checked_add(15)
            .map(|v| v & !15)
            .ok_or_else(|| CompileError::OutOfMemory("coopmat storage size overflow".into()))?;
        let storage_cap = if self.has_barrier_coroutine {
            MAX_COOPMAT_STORAGE_BYTES
        } else {
            MAX_COOPMAT_STACK_BYTES
        };
        let next_cm = self
            .coopmat_storage_bytes
            .checked_add(aligned_bytes)
            .filter(|&tot| tot <= storage_cap)
            .ok_or_else(|| {
                CompileError::OutOfMemory("cooperative matrix storage exceeds shader cap".into())
            })?;
        self.coopmat_storage_bytes = next_cm;

        if self.has_barrier_coroutine {
            let off = self
                .spill_resident_bytes
                .checked_add(15)
                .map(|v| v & !15)
                .ok_or_else(|| {
                    CompileError::OutOfMemory("coroutine spill resident size overflow".into())
                })?;
            let next_res = off.checked_add(aligned_bytes).ok_or_else(|| {
                CompileError::OutOfMemory("coroutine spill resident size overflow".into())
            })?;
            if (next_res as usize) > crate::compiler::MAX_CU_OVERFLOW_SPILL {
                return Err(CompileError::OutOfMemory(
                    "coroutine spill resident storage exceeds CU cap".into(),
                ));
            }
            self.spill_resident_bytes = next_res;
            Ok(CoopMatBacking::Spill(off))
        } else {
            let slot = self.fb.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                aligned_bytes,
                4,
            ));
            Ok(CoopMatBacking::Stack(slot))
        }
    }

    pub(super) fn emit_coopmat_base_ptr(&mut self, backing: CoopMatBacking) -> Value {
        match backing {
            CoopMatBacking::Stack(slot) => self.fb.ins().stack_addr(self.ptr_ty, slot, 0),
            CoopMatBacking::Spill(off) => {
                let strip = self
                    .strip_var_opt
                    .map(|sv| self.fb.use_var(sv))
                    .unwrap_or_else(|| self.fb.ins().iconst(types::I32, 0));
                let strip_u64 = self.fb.ins().uextend(types::I64, strip);
                let strip_off = self.fb.ins().imul(strip_u64, self.spill_stride_u64);
                let frame_ptr = self.fb.ins().iadd(self.spill_ptr, strip_off);
                if off == 0 {
                    frame_ptr
                } else {
                    self.fb.ins().iadd_imm_u(frame_ptr, off as i64)
                }
            }
        }
    }

    pub(super) fn emit_coopmat_zero(
        &mut self,
        backing: CoopMatBacking,
        mat_count: usize,
        coopmat_ty: u32,
    ) -> Result<(), CompileError> {
        let info = self.coopmat_info(coopmat_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{coopmat_ty}"))
        })?;
        let base_ptr = self.emit_coopmat_base_ptr(backing);
        let z_v = self.splat_i32(0);
        let scratch_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        self.fb
            .ins()
            .store(MemFlagsData::trusted(), z_v, scratch_ptr, 0);
        let kind_c = self.fb.ins().iconst(types::I32, info.elem_kind as i64);
        let l_c = self.fb.ins().iconst(types::I32, info.elems_per_lane as i64);
        let rtz_c = self.fb.ins().iconst(types::I32, 0);
        for m in 0..mat_count {
            let m_ptr = if m == 0 {
                base_ptr
            } else {
                self.fb
                    .ins()
                    .iadd_imm_u(base_ptr, (m * info.strip_bytes) as i64)
            };
            self.fb.ins().call(
                self.math.coopmat_splat,
                &[m_ptr, scratch_ptr, kind_c, l_c, rtz_c],
            );
        }
        Ok(())
    }

    /// Initialize (or zero-reset) a `Function` or `Private` cooperative-matrix variable (scalar
    /// `CooperativeMatrixKHR` or nested `Array<CoopMat>`).
    pub(super) fn init_coopmat_var(
        &mut self,
        backing: CoopMatBacking,
        mat_count: usize,
        coopmat_ty: u32,
        init_opt: Option<u32>,
    ) -> Result<(), CompileError> {
        let Some(init_id) = init_opt else {
            return self.emit_coopmat_zero(backing, mat_count, coopmat_ty);
        };
        let info = self.coopmat_info(coopmat_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{coopmat_ty}"))
        })?;
        let init_is_direct_cm = self.spv.consts.get(&init_id).is_some_and(|c| {
            let tid = match *c {
                SpirvConst::Composite { ty_id, .. }
                | SpirvConst::Null { ty_id }
                | SpirvConst::Undef { ty_id }
                | SpirvConst::Scalar { ty_id, .. } => ty_id,
                SpirvConst::Bool(_) => return false,
            };
            matches!(
                self.spv.types.get(&tid),
                Some(SpirvType::CooperativeMatrixKHR { .. })
            )
        });
        if mat_count == 1 && init_is_direct_cm {
            let v = self.eval_val(init_id)?;
            if let SimdVal::CoopMat {
                backing: src_back, ..
            } = v
            {
                let dst_ptr = self.emit_coopmat_base_ptr(backing);
                let src_ptr = self.emit_coopmat_base_ptr(src_back);
                self.emit_coopmat_masked_copy(dst_ptr, src_ptr, None, info.lane_bytes);
                return Ok(());
            }
            return self.emit_coopmat_zero(backing, 1, coopmat_ty);
        }
        // Array of cooperative matrices (including `coopmat[1]`): walk nested
        // `SpirvConst::Composite` leaves into slots, advancing by exact sub-array leaf counts
        // for `Null` / `Undef` / `0` entries so later elements remain aligned.
        self.emit_coopmat_zero(backing, mat_count, coopmat_ty)?;
        let base_ptr = self.emit_coopmat_base_ptr(backing);
        let mut leaves: Vec<Option<u32>> = Vec::with_capacity(mat_count);
        fn cm_leaf_count(spv: &SpirvModule, mut ty_id: u32) -> usize {
            let mut count = 1usize;
            for _ in 0..32 {
                match spv.types.get(&ty_id) {
                    Some(SpirvType::CooperativeMatrixKHR { .. }) => return count,
                    Some(SpirvType::Array {
                        elem_ty,
                        len_const_id,
                        ..
                    }) => {
                        let len = spv.const_as_u32(*len_const_id).unwrap_or(0) as usize;
                        count = count.saturating_mul(len);
                        ty_id = *elem_ty;
                    }
                    _ => return 0,
                }
            }
            0
        }
        fn collect_cm_const_leaves(
            spv: &SpirvModule,
            cid: u32,
            out: &mut Vec<Option<u32>>,
            limit: usize,
            depth: usize,
        ) {
            if depth > 32 || out.len() >= limit {
                return;
            }
            match spv.consts.get(&cid) {
                Some(SpirvConst::Composite {
                    ty_id,
                    constituents,
                }) => {
                    if matches!(
                        spv.types.get(ty_id),
                        Some(SpirvType::CooperativeMatrixKHR { .. })
                    ) {
                        out.push(Some(cid));
                    } else {
                        let elem_leaves = match spv.types.get(ty_id) {
                            Some(SpirvType::Array { elem_ty, .. }) => cm_leaf_count(spv, *elem_ty),
                            _ => 1,
                        };
                        for &c in constituents {
                            if out.len() >= limit {
                                break;
                            }
                            if c == 0 {
                                let n = elem_leaves.min(limit - out.len());
                                out.resize(out.len() + n, None);
                            } else {
                                collect_cm_const_leaves(spv, c, out, limit, depth + 1);
                            }
                        }
                    }
                }
                Some(SpirvConst::Null { ty_id } | SpirvConst::Undef { ty_id }) => {
                    let n = cm_leaf_count(spv, *ty_id).min(limit - out.len());
                    out.resize(out.len() + n, None);
                }
                _ => out.push(Some(cid)),
            }
        }
        collect_cm_const_leaves(self.spv, init_id, &mut leaves, mat_count, 0);
        for (m, leaf_opt) in leaves.into_iter().enumerate() {
            if let Some(leaf_id) = leaf_opt {
                if let SimdVal::CoopMat {
                    backing: src_back, ..
                } = self.eval_val(leaf_id)?
                {
                    let dst_ptr = if m == 0 {
                        base_ptr
                    } else {
                        self.fb
                            .ins()
                            .iadd_imm_u(base_ptr, (m * info.strip_bytes) as i64)
                    };
                    let src_ptr = self.emit_coopmat_base_ptr(src_back);
                    self.emit_coopmat_masked_copy(dst_ptr, src_ptr, None, info.lane_bytes);
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_coopmat_masked_copy(
        &mut self,
        dst_ptr: Value,
        src_ptr: Value,
        mask_opt: Option<Value>,
        lane_bytes: usize,
    ) {
        let mask_ptr = match mask_opt {
            Some(m) => {
                let p = self
                    .fb
                    .ins()
                    .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
                self.fb.ins().store(MemFlagsData::trusted(), m, p, 0);
                p
            }
            None => self.fb.ins().iconst(self.ptr_ty, 0),
        };
        let lb_c = self.fb.ins().iconst(types::I32, lane_bytes as i64);
        self.fb.ins().call(
            self.math.coopmat_masked_copy,
            &[dst_ptr, src_ptr, mask_ptr, lb_c],
        );
    }

    pub(super) fn emit_coopmat_splat(
        &mut self,
        ty_id: u32,
        scalar_v: Value,
    ) -> Result<SimdVal, CompileError> {
        let info = self.coopmat_info(ty_id).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{ty_id}"))
        })?;
        let backing = self.alloc_coopmat_storage(1, ty_id)?;
        let dst_ptr = self.emit_coopmat_base_ptr(backing);
        let scratch_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        self.fb
            .ins()
            .store(MemFlagsData::trusted(), scalar_v, scratch_ptr, 0);
        let kind_c = self.fb.ins().iconst(types::I32, info.elem_kind as i64);
        let l_c = self.fb.ins().iconst(types::I32, info.elems_per_lane as i64);
        let rtz_c = self
            .fb
            .ins()
            .iconst(types::I32, i64::from(self.rounding_mode_rtz_16));
        self.fb.ins().call(
            self.math.coopmat_splat,
            &[dst_ptr, scratch_ptr, kind_c, l_c, rtz_c],
        );
        Ok(SimdVal::CoopMat { backing, ty_id })
    }

    pub(super) fn emit_coopmat_extract(
        &mut self,
        backing: CoopMatBacking,
        ty_id: u32,
        idx: usize,
    ) -> Result<SimdVal, CompileError> {
        let info = self.coopmat_info(ty_id).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{ty_id}"))
        })?;
        if idx >= info.elems_per_lane {
            let z = if info.elem_is_float {
                self.splat_f32(0.0)
            } else {
                self.splat_i32(0)
            };
            return Ok(SimdVal::Scalar(z));
        }
        let base_ptr = self.emit_coopmat_base_ptr(backing);
        let mut out_v = if info.elem_is_float {
            self.splat_f32(0.0)
        } else {
            self.splat_i32(0)
        };
        for lane in 0..4usize {
            let off = (lane * info.lane_bytes + idx * info.elem_bytes) as i64;
            let addr = if off == 0 {
                base_ptr
            } else {
                self.fb.ins().iadd_imm_u(base_ptr, off)
            };
            let lv = self.load_coopmat_scalar_elem(addr, info);
            out_v = self.fb.ins().insertlane(out_v, lv, lane as u8);
        }
        Ok(SimdVal::Scalar(out_v))
    }

    pub(super) fn emit_coopmat_insert(
        &mut self,
        src_backing: CoopMatBacking,
        ty_id: u32,
        elem_v: Value,
        idx: usize,
    ) -> Result<SimdVal, CompileError> {
        let info = self.coopmat_info(ty_id).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{ty_id}"))
        })?;
        let dst_backing = self.alloc_coopmat_storage(1, ty_id)?;
        let dst_ptr = self.emit_coopmat_base_ptr(dst_backing);
        let src_ptr = self.emit_coopmat_base_ptr(src_backing);
        self.emit_coopmat_masked_copy(dst_ptr, src_ptr, None, info.lane_bytes);
        if idx < info.elems_per_lane {
            for lane in 0..4usize {
                let off = (lane * info.lane_bytes + idx * info.elem_bytes) as i64;
                let addr = if off == 0 {
                    dst_ptr
                } else {
                    self.fb.ins().iadd_imm_u(dst_ptr, off)
                };
                let lv = self.fb.ins().extractlane(elem_v, lane as u8);
                self.store_coopmat_scalar_elem(addr, info, lv);
            }
        }
        Ok(SimdVal::CoopMat {
            backing: dst_backing,
            ty_id,
        })
    }

    fn load_coopmat_scalar_elem(&mut self, addr: Value, info: CoopMatInfo) -> Value {
        let mf = MemFlagsData::new();
        match info.elem_kind {
            COOPMAT_ELEM_I8 => self.fb.ins().sload8(types::I32, mf, addr, 0),
            COOPMAT_ELEM_U8 => self.fb.ins().uload8(types::I32, mf, addr, 0),
            COOPMAT_ELEM_F16 => {
                let h = self.fb.ins().uload16(types::I32, mf, addr, 0);
                self.emit_f16_to_f32_scalar(h)
            }
            COOPMAT_ELEM_F32 => self.fb.ins().load(types::F32, mf, addr, 0),
            _ => self.fb.ins().load(types::I32, mf, addr, 0),
        }
    }

    fn store_coopmat_scalar_elem(&mut self, addr: Value, info: CoopMatInfo, scalar_v: Value) {
        let mf = MemFlagsData::new();
        match info.elem_kind {
            COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8 => {
                self.fb.ins().istore8(mf, scalar_v, addr, 0);
            }
            COOPMAT_ELEM_F16 => {
                let mut v4 = self.fb.ins().splat(types::F32X4, scalar_v);
                if self.rounding_mode_rtz_16 {
                    v4 = self.emit_f32x4_quantize_f16_rtz(v4);
                }
                let h4 = self.emit_f32x4_to_f16x4_rte(v4);
                let h = self.fb.ins().extractlane(h4, 0);
                self.fb.ins().istore16(mf, h, addr, 0);
            }
            _ => {
                self.fb.ins().store(mf, scalar_v, addr, 0);
            }
        }
    }

    /// Load a whole cooperative matrix OR one indexed scalar element (`mat[i]`) from a
    /// `Function`/`Private` [`PtrVal::CoopMatLocal`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_coopmat_local_load(
        &mut self,
        backing: CoopMatBacking,
        coopmat_ty: u32,
        mat_offset: usize,
        dyn_mat_offset: Option<Variable>,
        dyn_oob: Option<Variable>,
        total_mats: usize,
        elem_index: Option<usize>,
        dyn_elem_index: Option<Variable>,
    ) -> Result<SimdVal, CompileError> {
        let info = self.coopmat_info(coopmat_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{coopmat_ty}"))
        })?;
        let base_ptr = self.emit_coopmat_base_ptr(backing);
        let oob_v = dyn_oob.map(|v| self.fb.use_var(v));

        // Case 1: Scalar element access (`mat[i]` or `arr[k][i]`).
        if elem_index.is_some() || dyn_elem_index.is_some() {
            let static_ei = elem_index.unwrap_or(0);
            let dyn_ei_v = dyn_elem_index.map(|v| self.fb.use_var(v));
            let dyn_mo_v = dyn_mat_offset.map(|v| self.fb.use_var(v));
            let zero_s = if info.elem_is_float {
                self.fb.ins().f32const(0.0)
            } else {
                self.fb.ins().iconst(types::I32, 0)
            };
            let mut out_v = if info.elem_is_float {
                self.splat_f32(0.0)
            } else {
                self.splat_i32(0)
            };
            for lane in 0..4usize {
                let mut valid = self.fb.ins().iconst(types::I8, 1);
                if let Some(ov) = oob_v {
                    let ol = self.fb.ins().extractlane(ov, lane as u8);
                    let ok = self.fb.ins().icmp_imm_u(IntCC::Equal, ol, 0);
                    valid = self.fb.ins().band(valid, ok);
                }
                let mat_idx_i32 = if let Some(dm) = dyn_mo_v {
                    let d = self.fb.ins().extractlane(dm, lane as u8);
                    if mat_offset == 0 {
                        d
                    } else {
                        self.fb.ins().iadd_imm_u(d, mat_offset as i64)
                    }
                } else {
                    self.fb.ins().iconst(types::I32, mat_offset as i64)
                };
                let mat_ok = self.fb.ins().icmp_imm_u(
                    IntCC::UnsignedLessThan,
                    mat_idx_i32,
                    total_mats as i64,
                );
                valid = self.fb.ins().band(valid, mat_ok);
                let z32 = self.fb.ins().iconst(types::I32, 0);
                let safe_mat = self.fb.ins().select(mat_ok, mat_idx_i32, z32);

                let ei_i32 = if let Some(de) = dyn_ei_v {
                    let d = self.fb.ins().extractlane(de, lane as u8);
                    if static_ei == 0 {
                        d
                    } else {
                        self.fb.ins().iadd_imm_u(d, static_ei as i64)
                    }
                } else {
                    self.fb.ins().iconst(types::I32, static_ei as i64)
                };
                let ei_ok = self.fb.ins().icmp_imm_u(
                    IntCC::UnsignedLessThan,
                    ei_i32,
                    info.elems_per_lane as i64,
                );
                valid = self.fb.ins().band(valid, ei_ok);
                let safe_ei = self.fb.ins().select(ei_ok, ei_i32, z32);

                let mat_u64 = self.fb.ins().uextend(types::I64, safe_mat);
                let mat_byte = self.fb.ins().imul_imm_u(mat_u64, info.strip_bytes as i64);
                let ei_u64 = self.fb.ins().uextend(types::I64, safe_ei);
                let ei_byte = if info.elem_bytes == 1 {
                    ei_u64
                } else {
                    self.fb.ins().imul_imm_u(ei_u64, info.elem_bytes as i64)
                };
                let lane_off = (lane * info.lane_bytes) as i64;
                let off0 = self.fb.ins().iadd(mat_byte, ei_byte);
                let off1 = if lane_off == 0 {
                    off0
                } else {
                    self.fb.ins().iadd_imm_u(off0, lane_off)
                };
                let addr = self.fb.ins().iadd(base_ptr, off1);
                let loaded = self.load_coopmat_scalar_elem(addr, info);
                let final_s = self.fb.ins().select(valid, loaded, zero_s);
                out_v = self.fb.ins().insertlane(out_v, final_s, lane as u8);
            }
            return Ok(SimdVal::Scalar(out_v));
        }

        // Case 2: Whole cooperative matrix load (`mat` or `arr[k]`).
        let dst_backing = self.alloc_coopmat_storage(1, coopmat_ty)?;
        let dst_ptr = self.emit_coopmat_base_ptr(dst_backing);
        if dyn_mat_offset.is_none() && oob_v.is_none() {
            if mat_offset >= total_mats {
                self.emit_coopmat_zero(dst_backing, 1, coopmat_ty)?;
            } else {
                let src_ptr = if mat_offset == 0 {
                    base_ptr
                } else {
                    self.fb
                        .ins()
                        .iadd_imm_u(base_ptr, (mat_offset * info.strip_bytes) as i64)
                };
                self.emit_coopmat_masked_copy(dst_ptr, src_ptr, None, info.lane_bytes);
            }
            return Ok(SimdVal::CoopMat {
                backing: dst_backing,
                ty_id: coopmat_ty,
            });
        }
        // Dynamic matrix array index: copy per lane from `arr[idx_lane]`.
        self.emit_coopmat_zero(dst_backing, 1, coopmat_ty)?;
        let dyn_mo_v = dyn_mat_offset.map(|v| self.fb.use_var(v));
        for lane in 0..4usize {
            let mut valid = self.fb.ins().iconst(types::I8, 1);
            if let Some(ov) = oob_v {
                let ol = self.fb.ins().extractlane(ov, lane as u8);
                let ok = self.fb.ins().icmp_imm_u(IntCC::Equal, ol, 0);
                valid = self.fb.ins().band(valid, ok);
            }
            let mat_idx = if let Some(dm) = dyn_mo_v {
                let d = self.fb.ins().extractlane(dm, lane as u8);
                if mat_offset == 0 {
                    d
                } else {
                    self.fb.ins().iadd_imm_u(d, mat_offset as i64)
                }
            } else {
                self.fb.ins().iconst(types::I32, mat_offset as i64)
            };
            let mat_ok =
                self.fb
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedLessThan, mat_idx, total_mats as i64);
            valid = self.fb.ins().band(valid, mat_ok);
            let z32 = self.fb.ins().iconst(types::I32, 0);
            let safe_mat = self.fb.ins().select(valid, mat_idx, z32);
            let mat_u64 = self.fb.ins().uextend(types::I64, safe_mat);
            let mat_byte = self.fb.ins().imul_imm_u(mat_u64, info.strip_bytes as i64);
            let src_ptr = self.fb.ins().iadd(base_ptr, mat_byte);

            let mut lane_mask = self.splat_i32(0);
            let neg1 = self.fb.ins().iconst(types::I32, -1);
            let m_lane = self.fb.ins().select(valid, neg1, z32);
            lane_mask = self.fb.ins().insertlane(lane_mask, m_lane, lane as u8);
            self.emit_coopmat_masked_copy(dst_ptr, src_ptr, Some(lane_mask), info.lane_bytes);
        }
        Ok(SimdVal::CoopMat {
            backing: dst_backing,
            ty_id: coopmat_ty,
        })
    }

    /// Store a whole cooperative matrix OR one indexed scalar element (`mat[i] = v`) into a
    /// `Function`/`Private` [`PtrVal::CoopMatLocal`], honoring `exec_mask_var` and OOB bounds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_coopmat_local_store(
        &mut self,
        backing: CoopMatBacking,
        coopmat_ty: u32,
        mat_offset: usize,
        dyn_mat_offset: Option<Variable>,
        dyn_oob: Option<Variable>,
        total_mats: usize,
        elem_index: Option<usize>,
        dyn_elem_index: Option<Variable>,
        val_id: u32,
    ) -> Result<(), CompileError> {
        let info = self.coopmat_info(coopmat_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{coopmat_ty}"))
        })?;
        let base_ptr = self.emit_coopmat_base_ptr(backing);
        let em = self.fb.use_var(self.exec_mask_var);
        let eff_mask = if let Some(ov) = dyn_oob {
            let oob_v = self.fb.use_var(ov);
            let in_b = self.fb.ins().bnot(oob_v);
            self.fb.ins().band(em, in_b)
        } else {
            em
        };

        // Case 1: Scalar element store (`mat[i] = val`).
        if elem_index.is_some() || dyn_elem_index.is_some() {
            let val_v = self.eval_val(val_id)?.as_scalar()?;
            let static_ei = elem_index.unwrap_or(0);
            let dyn_ei_v = dyn_elem_index.map(|v| self.fb.use_var(v));
            let dyn_mo_v = dyn_mat_offset.map(|v| self.fb.use_var(v));
            for lane in 0..4usize {
                let ml = self.fb.ins().extractlane(eff_mask, lane as u8);
                let mut active = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ml, 0);
                let mat_idx = if let Some(dm) = dyn_mo_v {
                    let d = self.fb.ins().extractlane(dm, lane as u8);
                    if mat_offset == 0 {
                        d
                    } else {
                        self.fb.ins().iadd_imm_u(d, mat_offset as i64)
                    }
                } else {
                    self.fb.ins().iconst(types::I32, mat_offset as i64)
                };
                let mat_ok =
                    self.fb
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedLessThan, mat_idx, total_mats as i64);
                active = self.fb.ins().band(active, mat_ok);

                let ei_i32 = if let Some(de) = dyn_ei_v {
                    let d = self.fb.ins().extractlane(de, lane as u8);
                    if static_ei == 0 {
                        d
                    } else {
                        self.fb.ins().iadd_imm_u(d, static_ei as i64)
                    }
                } else {
                    self.fb.ins().iconst(types::I32, static_ei as i64)
                };
                let ei_ok = self.fb.ins().icmp_imm_u(
                    IntCC::UnsignedLessThan,
                    ei_i32,
                    info.elems_per_lane as i64,
                );
                active = self.fb.ins().band(active, ei_ok);

                let store_blk = self.fb.create_block();
                let next_blk = self.fb.create_block();
                self.fb.ins().brif(active, store_blk, &[], next_blk, &[]);
                self.fb.switch_to_block(store_blk);
                self.maybe_seal(store_blk);
                let mat_u64 = self.fb.ins().uextend(types::I64, mat_idx);
                let mat_byte = self.fb.ins().imul_imm_u(mat_u64, info.strip_bytes as i64);
                let ei_u64 = self.fb.ins().uextend(types::I64, ei_i32);
                let ei_byte = if info.elem_bytes == 1 {
                    ei_u64
                } else {
                    self.fb.ins().imul_imm_u(ei_u64, info.elem_bytes as i64)
                };
                let lane_off = (lane * info.lane_bytes) as i64;
                let off0 = self.fb.ins().iadd(mat_byte, ei_byte);
                let off1 = if lane_off == 0 {
                    off0
                } else {
                    self.fb.ins().iadd_imm_u(off0, lane_off)
                };
                let addr = self.fb.ins().iadd(base_ptr, off1);
                let sv = self.fb.ins().extractlane(val_v, lane as u8);
                self.store_coopmat_scalar_elem(addr, info, sv);
                self.fb.ins().jump(next_blk, &[]);
                self.fb.switch_to_block(next_blk);
                self.maybe_seal(next_blk);
            }
            return Ok(());
        }

        // Case 2: Whole cooperative matrix store.
        let SimdVal::CoopMat {
            backing: src_backing,
            ..
        } = self.eval_val(val_id)?
        else {
            return Err(CompileError::Unsupported(format!(
                "OpStore into cooperative matrix local requires CoopMat value (%{val_id})"
            )));
        };
        let src_ptr = self.emit_coopmat_base_ptr(src_backing);
        if dyn_mat_offset.is_none() {
            if mat_offset < total_mats {
                let dst_ptr = if mat_offset == 0 {
                    base_ptr
                } else {
                    self.fb
                        .ins()
                        .iadd_imm_u(base_ptr, (mat_offset * info.strip_bytes) as i64)
                };
                let mask_opt = if self.is_uncond_local_lane() && dyn_oob.is_none() {
                    None
                } else {
                    Some(eff_mask)
                };
                self.emit_coopmat_masked_copy(dst_ptr, src_ptr, mask_opt, info.lane_bytes);
            }
            return Ok(());
        }
        let dyn_mo_v = dyn_mat_offset.unwrap();
        let dm_val = self.fb.use_var(dyn_mo_v);
        let z32 = self.fb.ins().iconst(types::I32, 0);
        let neg1 = self.fb.ins().iconst(types::I32, -1);
        for lane in 0..4usize {
            let ml = self.fb.ins().extractlane(eff_mask, lane as u8);
            let lane_on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ml, 0);
            let d = self.fb.ins().extractlane(dm_val, lane as u8);
            let mat_idx = if mat_offset == 0 {
                d
            } else {
                self.fb.ins().iadd_imm_u(d, mat_offset as i64)
            };
            let mat_ok =
                self.fb
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedLessThan, mat_idx, total_mats as i64);
            let active = self.fb.ins().band(lane_on, mat_ok);
            let safe_mat = self.fb.ins().select(active, mat_idx, z32);
            let mat_u64 = self.fb.ins().uextend(types::I64, safe_mat);
            let mat_byte = self.fb.ins().imul_imm_u(mat_u64, info.strip_bytes as i64);
            let dst_ptr = self.fb.ins().iadd(base_ptr, mat_byte);

            let mut lane_mask = self.splat_i32(0);
            let m_lane = self.fb.ins().select(active, neg1, z32);
            lane_mask = self.fb.ins().insertlane(lane_mask, m_lane, lane as u8);
            self.emit_coopmat_masked_copy(dst_ptr, src_ptr, Some(lane_mask), info.lane_bytes);
        }
        Ok(())
    }

    pub(super) fn emit_coopmat_select(
        &mut self,
        res_ty: u32,
        cond_v: Value,
        a_backing: CoopMatBacking,
        b_backing: CoopMatBacking,
    ) -> Result<SimdVal, CompileError> {
        let info = self.coopmat_info(res_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{res_ty}"))
        })?;
        let dst_backing = self.alloc_coopmat_storage(1, res_ty)?;
        let dst_ptr = self.emit_coopmat_base_ptr(dst_backing);
        let a_ptr = self.emit_coopmat_base_ptr(a_backing);
        let b_ptr = self.emit_coopmat_base_ptr(b_backing);
        let cond_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        self.fb
            .ins()
            .store(MemFlagsData::trusted(), cond_v, cond_ptr, 0);
        let lb_c = self.fb.ins().iconst(types::I32, info.lane_bytes as i64);
        self.fb.ins().call(
            self.math.coopmat_select,
            &[dst_ptr, cond_ptr, a_ptr, b_ptr, lb_c],
        );
        Ok(SimdVal::CoopMat {
            backing: dst_backing,
            ty_id: res_ty,
        })
    }

    /// Lower `OpCooperativeMatrixLengthKHR`: returns `(rows * cols) / subgroup_size` as `u32`.
    pub(super) fn emit_coopmat_length(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let cm_ty = *inst.operands.get(2).ok_or_else(|| {
            CompileError::Unsupported("OpCooperativeMatrixLengthKHR missing type operand".into())
        })?;
        let info = self.coopmat_info(cm_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{cm_ty}"))
        })?;
        let len_v = self.splat_i32(info.elems_per_lane as i32);
        self.define_ssa(rid, rt, SimdVal::Scalar(len_v));
        Ok(())
    }

    /// Shared helper to resolve the memory base address, bounds, `is_bda`, and byte stride for
    /// `OpCooperativeMatrixLoadKHR` / `OpCooperativeMatrixStoreKHR`.
    fn resolve_coopmat_mem_params(
        &mut self,
        ptr_id: u32,
        layout_id: u32,
        stride_id_opt: Option<u32>,
        info: CoopMatInfo,
        is_store: bool,
    ) -> Result<(Value, Value, Value, bool, Value, bool), CompileError> {
        if self.stage != CompileStage::Compute {
            return Err(CompileError::Unsupported(
                "VK_KHR_cooperative_matrix is only supported in Compute shaders".into(),
            ));
        }
        let layout = self.spv.const_as_u32(layout_id).ok_or_else(|| {
            CompileError::Unsupported("cooperative matrix MemoryLayout must be constant".into())
        })?;
        if layout > 1 {
            return Err(CompileError::Unsupported(format!(
                "unsupported cooperative matrix MemoryLayout {layout}"
            )));
        }
        let col_major = layout == 1;

        let ptr = self.resolve_ptr(ptr_id)?;
        if is_store && self.ptr_is_readonly(&ptr) {
            return Err(CompileError::Unsupported(
                "OpCooperativeMatrixStoreKHR target pointer is read-only".into(),
            ));
        }
        // Per SPV_KHR_cooperative_matrix, `Stride` is in units of elements of the type pointed to
        // by `Pointer` (not `ArrayStride` on the `OpTypePointer`).
        let pointee_ty = Self::ptr_pointee_ty(&ptr);
        let pointee_stride_bytes = self.spv.type_byte_size(pointee_ty).max(1) as u64;

        let stride_lanes_opt: Option<[Value; 4]> = if let Some(sid) = stride_id_opt {
            let sv = self.eval_val(sid)?;
            let lanes = match sv {
                SimdVal::Scalar(v) => {
                    let vty = self.fb.func.dfg.value_type(v);
                    if vty == types::I64 {
                        [v; 4]
                    } else if vty == types::I32X4 {
                        core::array::from_fn(|lane| {
                            let s32 = self.fb.ins().extractlane(v, lane as u8);
                            self.fb.ins().uextend(types::I64, s32)
                        })
                    } else {
                        return Err(CompileError::Unsupported(format!(
                            "invalid cooperative matrix stride type {vty}"
                        )));
                    }
                }
                SimdVal::Vector(vs)
                    if vs.len() == 4
                        && vs
                            .iter()
                            .all(|&v| self.fb.func.dfg.value_type(v) == types::I64) =>
                {
                    [vs[0], vs[1], vs[2], vs[3]]
                }
                SimdVal::Vector(vs)
                    if vs.len() == 1 && self.fb.func.dfg.value_type(vs[0]) == types::I64 =>
                {
                    [vs[0]; 4]
                }
                _ => {
                    return Err(CompileError::Unsupported(
                        "invalid cooperative matrix stride operand".into(),
                    ));
                }
            };
            Some(lanes)
        } else {
            None
        };

        let (addrs, bounds_opt) = self.emit_ptr_to_raw_addrs_and_bounds(&ptr)?;
        // Pick lane 0 (uniform per spec), or first active lane if lane 0 is masked off.
        let em = self.fb.use_var(self.exec_mask_var);
        let zero64 = self.fb.ins().iconst(types::I64, 0);
        let (is_bda, bases, ends) = match bounds_opt {
            Some((b, e)) => (false, b, e),
            None => (true, [zero64; 4], [zero64; 4]),
        };
        let mut sel_addr = addrs[0];
        let mut sel_lo = bases[0];
        let mut sel_hi = ends[0];
        let mut sel_stride = stride_lanes_opt.map(|l| l[0]);
        for lane in (1..4u8).rev() {
            let ml = self.fb.ins().extractlane(em, lane);
            let on = self.fb.ins().icmp_imm_u(IntCC::NotEqual, ml, 0);
            sel_addr = self.fb.ins().select(on, addrs[lane as usize], sel_addr);
            sel_lo = self.fb.ins().select(on, bases[lane as usize], sel_lo);
            sel_hi = self.fb.ins().select(on, ends[lane as usize], sel_hi);
            if let (Some(lanes), Some(cur_s)) = (stride_lanes_opt, sel_stride) {
                sel_stride = Some(self.fb.ins().select(on, lanes[lane as usize], cur_s));
            }
        }
        let m0 = self.fb.ins().extractlane(em, 0);
        let on0 = self.fb.ins().icmp_imm_u(IntCC::NotEqual, m0, 0);
        sel_addr = self.fb.ins().select(on0, addrs[0], sel_addr);
        sel_lo = self.fb.ins().select(on0, bases[0], sel_lo);
        sel_hi = self.fb.ins().select(on0, ends[0], sel_hi);
        if let (Some(lanes), Some(cur_s)) = (stride_lanes_opt, sel_stride) {
            sel_stride = Some(self.fb.ins().select(on0, lanes[0], cur_s));
        }

        let stride_bytes = if let Some(stride_u64) = sel_stride {
            let scale_v = self
                .fb
                .ins()
                .iconst(types::I64, pointee_stride_bytes as i64);
            let prod_lo = self.fb.ins().imul(stride_u64, scale_v);
            let prod_hi = self.fb.ins().umulhi(stride_u64, scale_v);
            let overflow = self.fb.ins().icmp_imm_u(IntCC::NotEqual, prod_hi, 0);
            let sentinel = self.fb.ins().iconst(types::I64, -1i64);
            self.fb.ins().select(overflow, sentinel, prod_lo)
        } else {
            self.fb
                .ins()
                .iconst(types::I64, (16 * info.elem_bytes) as i64)
        };

        Ok((sel_addr, sel_lo, sel_hi, is_bda, stride_bytes, col_major))
    }

    fn emit_coopmat_strip_elem_start(&mut self, info: CoopMatInfo) -> Value {
        if self.subgroup_size <= 4 {
            self.fb.ins().iconst(types::I32, 0)
        } else {
            // `subgroup_local_id_v` lane 0 is `cur_strip * 4` inside the subgroup.
            let lid0 = self.fb.ins().extractlane(self.subgroup_local_id_v, 0);
            self.fb.ins().imul_imm_u(lid0, info.elems_per_lane as i64)
        }
    }

    /// Lower `OpCooperativeMatrixLoadKHR`.
    pub(super) fn emit_coopmat_load(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ops = &inst.operands;
        if ops.len() < 4 {
            return Err(CompileError::Unsupported(
                "OpCooperativeMatrixLoadKHR missing operands".into(),
            ));
        }
        let info = self.coopmat_info(rt).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{rt}"))
        })?;
        // MemoryOperands at ops[5]: MakePointerVisible (0x10) requires acquire fence.
        if ops.get(5).is_some_and(|&m| (m & 0x10) != 0) {
            self.fb.ins().fence();
        }
        let (base_addr, bound_lo, bound_hi, is_bda, stride_bytes, col_major) =
            self.resolve_coopmat_mem_params(ops[2], ops[3], ops.get(4).copied(), info, false)?;

        let dst_backing = self.alloc_coopmat_storage(1, rt)?;
        let dst_ptr = self.emit_coopmat_base_ptr(dst_backing);
        let strip_start = self.emit_coopmat_strip_elem_start(info);
        let em = self.fb.use_var(self.exec_mask_var);
        let mask_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        self.fb
            .ins()
            .store(MemFlagsData::trusted(), em, mask_ptr, 0);

        let flags = (u32::from(col_major) << 1)
            | (u32::from(is_bda) << 2)
            | ((info.elem_bytes as u32) << 8)
            | ((info.elems_per_lane as u32) << 16);
        let flags_c = self.fb.ins().iconst(types::I32, flags as i64);
        self.fb.ins().call(
            self.math.coopmat_load_store,
            &[
                dst_ptr,
                base_addr,
                bound_lo,
                bound_hi,
                stride_bytes,
                strip_start,
                mask_ptr,
                flags_c,
            ],
        );
        self.define_ssa(
            rid,
            rt,
            SimdVal::CoopMat {
                backing: dst_backing,
                ty_id: rt,
            },
        );
        Ok(())
    }

    /// Lower `OpCooperativeMatrixStoreKHR`.
    pub(super) fn emit_coopmat_store(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let ops = &inst.operands;
        if ops.len() < 3 {
            return Err(CompileError::Unsupported(
                "OpCooperativeMatrixStoreKHR missing operands".into(),
            ));
        }
        let SimdVal::CoopMat {
            backing: src_backing,
            ty_id: obj_ty,
        } = self.eval_val(ops[1])?
        else {
            return Err(CompileError::Unsupported(
                "OpCooperativeMatrixStoreKHR object is not a cooperative matrix".into(),
            ));
        };
        let info = self.coopmat_info(obj_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported cooperative matrix type %{obj_ty}"))
        })?;
        let (base_addr, bound_lo, bound_hi, is_bda, stride_bytes, col_major) =
            self.resolve_coopmat_mem_params(ops[0], ops[2], ops.get(3).copied(), info, true)?;

        let src_ptr = self.emit_coopmat_base_ptr(src_backing);
        let strip_start = self.emit_coopmat_strip_elem_start(info);
        let em = self.fb.use_var(self.exec_mask_var);
        let mask_ptr = self
            .fb
            .ins()
            .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
        self.fb
            .ins()
            .store(MemFlagsData::trusted(), em, mask_ptr, 0);

        let flags = 1u32
            | (u32::from(col_major) << 1)
            | (u32::from(is_bda) << 2)
            | ((info.elem_bytes as u32) << 8)
            | ((info.elems_per_lane as u32) << 16);
        let flags_c = self.fb.ins().iconst(types::I32, flags as i64);
        self.fb.ins().call(
            self.math.coopmat_load_store,
            &[
                src_ptr,
                base_addr,
                bound_lo,
                bound_hi,
                stride_bytes,
                strip_start,
                mask_ptr,
                flags_c,
            ],
        );
        // MemoryOperands at ops[4]: MakePointerAvailable (0x08) requires release fence.
        if ops.get(4).is_some_and(|&m| (m & 0x08) != 0) {
            self.fb.ins().fence();
        }
        Ok(())
    }

    /// Lower `OpCooperativeMatrixMulAddKHR` (`D = A * B + C`, `16×16×16`).
    pub(super) fn emit_coopmat_muladd(&mut self, inst: &SpirvInst) -> Result<(), CompileError> {
        let (rt, rid) = self.inst_result_pair(inst)?;
        let ops = &inst.operands;
        if ops.len() < 5 {
            return Err(CompileError::Unsupported(
                "OpCooperativeMatrixMulAddKHR missing operands".into(),
            ));
        }
        let SimdVal::CoopMat {
            backing: a_back,
            ty_id: a_ty,
        } = self.eval_val(ops[2])?
        else {
            return Err(CompileError::Unsupported(
                "OpCooperativeMatrixMulAddKHR A is not a cooperative matrix".into(),
            ));
        };
        let SimdVal::CoopMat {
            backing: b_back,
            ty_id: b_ty,
        } = self.eval_val(ops[3])?
        else {
            return Err(CompileError::Unsupported(
                "OpCooperativeMatrixMulAddKHR B is not a cooperative matrix".into(),
            ));
        };
        let SimdVal::CoopMat {
            backing: c_back,
            ty_id: c_ty,
        } = self.eval_val(ops[4])?
        else {
            return Err(CompileError::Unsupported(
                "OpCooperativeMatrixMulAddKHR C is not a cooperative matrix".into(),
            ));
        };
        let ai = self.coopmat_info(a_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported coopmat A type %{a_ty}"))
        })?;
        let bi = self.coopmat_info(b_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported coopmat B type %{b_ty}"))
        })?;
        let ci = self.coopmat_info(c_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported coopmat C type %{c_ty}"))
        })?;
        let ri = self.coopmat_info(rt).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported coopmat Result type %{rt}"))
        })?;

        if ai.mat_use != 0 || bi.mat_use != 1 || ci.mat_use != 2 || ri.mat_use != 2 {
            return Err(CompileError::Unsupported(format!(
                "invalid OpCooperativeMatrixMulAddKHR matrix uses (A={}, B={}, C={}, R={})",
                ai.mat_use, bi.mat_use, ci.mat_use, ri.mat_use
            )));
        }

        let cm_operands = ops.get(5).copied().unwrap_or(0);
        if (cm_operands & !0x1F) != 0 {
            return Err(CompileError::Unsupported(format!(
                "unsupported OpCooperativeMatrixMulAddKHR operands mask {cm_operands:#x}"
            )));
        }
        if (ri.elem_is_float && (cm_operands & 0x10) != 0)
            || (ai.elem_is_float && (cm_operands & 0x01) != 0)
            || (bi.elem_is_float && (cm_operands & 0x02) != 0)
            || (ci.elem_is_float && (cm_operands & 0x04) != 0)
            || (ri.elem_is_float && (cm_operands & 0x08) != 0)
        {
            return Err(CompileError::Unsupported(format!(
                "invalid integer/saturating OpCooperativeMatrixMulAddKHR operands {cm_operands:#x} on floating-point matrix"
            )));
        }
        let rtz_16 = match self
            .spv
            .decorations
            .get(&rid)
            .and_then(|d| d.fp_rounding_mode)
        {
            Some(1) => true,
            Some(0) => false,
            _ => self.rounding_mode_rtz_16,
        };
        let emit_kernel_call = |s: &mut Self,
                                ap: Value,
                                bp: Value,
                                cp: Value,
                                op: Value|
         -> Result<(), CompileError> {
            match (ai.elem_kind, bi.elem_kind, ci.elem_kind, ri.elem_kind) {
                (COOPMAT_ELEM_F32, COOPMAT_ELEM_F32, COOPMAT_ELEM_F32, COOPMAT_ELEM_F32) => {
                    s.fb.ins()
                        .call(s.math.coopmat_muladd_f32, &[ap, bp, cp, op]);
                }
                (COOPMAT_ELEM_F16, COOPMAT_ELEM_F16, COOPMAT_ELEM_F32, COOPMAT_ELEM_F32) => {
                    s.fb.ins()
                        .call(s.math.coopmat_muladd_f16_f32, &[ap, bp, cp, op]);
                }
                (COOPMAT_ELEM_F16, COOPMAT_ELEM_F16, COOPMAT_ELEM_F16, COOPMAT_ELEM_F16) => {
                    let rtz_c = s.fb.ins().iconst(types::I32, i64::from(rtz_16));
                    s.fb.ins()
                        .call(s.math.coopmat_muladd_f16_f16, &[ap, bp, cp, op, rtz_c]);
                }
                (
                    COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8,
                    COOPMAT_ELEM_I8 | COOPMAT_ELEM_U8,
                    COOPMAT_ELEM_I32 | COOPMAT_ELEM_U32,
                    COOPMAT_ELEM_I32 | COOPMAT_ELEM_U32,
                ) => {
                    // Per SPV_KHR_cooperative_matrix: integer signedness in
                    // `OpCooperativeMatrixMulAddKHR` is controlled SOLELY by the
                    // `CooperativeMatrixOperands` bits `0x01..0x08` (ignoring `OpTypeInt`
                    // signedness); omitting the operand is equivalent to `None` (0 = all unsigned).
                    let flags = cm_operands & 0x1F;
                    let flags_c = s.fb.ins().iconst(types::I32, flags as i64);
                    s.fb.ins()
                        .call(s.math.coopmat_muladd_i8_i32, &[ap, bp, cp, op, flags_c]);
                }
                _ => {
                    return Err(CompileError::Unsupported(format!(
                        "unsupported OpCooperativeMatrixMulAddKHR element combo ({}, {}, {}, {})",
                        ai.elem_kind, bi.elem_kind, ci.elem_kind, ri.elem_kind
                    )));
                }
            }
            Ok(())
        };

        let out_back = self.alloc_coopmat_storage(1, rt)?;

        if self.subgroup_size <= 4 {
            // Zero-copy fast path: this 4-lane strip IS the entire 256-element tile!
            let ap = self.emit_coopmat_base_ptr(a_back);
            let bp = self.emit_coopmat_base_ptr(b_back);
            let cp = self.emit_coopmat_base_ptr(c_back);
            let op = self.emit_coopmat_base_ptr(out_back);
            emit_kernel_call(self, ap, bp, cp, op)?;
        } else {
            // Wide subgroup (`G ∈ {8, 16, 32, 64}`, `K = G / 4` strips):
            // 1. Gather each strip's slice into `sg_scratch_write.{coopmat_a,b,c}`.
            let lid0 = self.fb.ins().extractlane(self.subgroup_local_id_v, 0);
            let strip_in_sg = self.fb.ins().ushr_imm_u(lid0, 2);
            let strip_u64 = self.fb.ins().uextend(types::I64, strip_in_sg);

            let copy_strip_slice = |s: &mut Self,
                                    dst_base: Value,
                                    field_off: usize,
                                    src_ptr: Value,
                                    strip_bytes: usize| {
                let off = s.fb.ins().imul_imm_u(strip_u64, strip_bytes as i64);
                let fptr = s.fb.ins().iadd_imm_u(dst_base, field_off as i64);
                let dst = s.fb.ins().iadd(fptr, off);
                s.emit_coopmat_masked_copy(dst, src_ptr, None, strip_bytes / 4);
            };

            let ap = self.emit_coopmat_base_ptr(a_back);
            let bp = self.emit_coopmat_base_ptr(b_back);
            let cp = self.emit_coopmat_base_ptr(c_back);
            copy_strip_slice(
                self,
                self.sg_scratch_write_ptr,
                offset_of!(SubgroupScratch, coopmat_a),
                ap,
                ai.strip_bytes,
            );
            copy_strip_slice(
                self,
                self.sg_scratch_write_ptr,
                offset_of!(SubgroupScratch, coopmat_b),
                bp,
                bi.strip_bytes,
            );
            copy_strip_slice(
                self,
                self.sg_scratch_write_ptr,
                offset_of!(SubgroupScratch, coopmat_c),
                cp,
                ci.strip_bytes,
            );

            // 2. Last strip in the subgroup runs the wide-SIMD 16×16×16 microkernel immediately
            //    from `sg_scratch_write.{coopmat_a,b,c}` into `sg_scratch_write.coopmat_out`
            //    (every preceding strip 0..K-1 already populated its slice during this phase,
            //    cutting wide-subgroup coroutine yields in half: 1 yield instead of 2!).
            let ww = self.fb.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(ComputeWaveContext, wave_width) as i32,
            );
            let sg_sz_c = self.fb.ins().iconst(types::I32, self.subgroup_size as i64);
            let eff_sg_w = self.fb.ins().umin(ww, sg_sz_c);
            let next_lid = self.fb.ins().iadd_imm_u(lid0, 4);
            let is_last = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, next_lid, eff_sg_w);
            let run_blk = self.fb.create_block();
            let join_blk = self.fb.create_block();
            self.fb.ins().brif(is_last, run_blk, &[], join_blk, &[]);
            self.fb.switch_to_block(run_blk);
            self.maybe_seal(run_blk);
            let sa = self.fb.ins().iadd_imm_u(
                self.sg_scratch_write_ptr,
                offset_of!(SubgroupScratch, coopmat_a) as i64,
            );
            let sb = self.fb.ins().iadd_imm_u(
                self.sg_scratch_write_ptr,
                offset_of!(SubgroupScratch, coopmat_b) as i64,
            );
            let sc = self.fb.ins().iadd_imm_u(
                self.sg_scratch_write_ptr,
                offset_of!(SubgroupScratch, coopmat_c) as i64,
            );
            let so = self.fb.ins().iadd_imm_u(
                self.sg_scratch_write_ptr,
                offset_of!(SubgroupScratch, coopmat_out) as i64,
            );
            emit_kernel_call(self, sa, sb, sc, so)?;
            self.fb.ins().jump(join_blk, &[]);
            self.fb.switch_to_block(join_blk);
            self.maybe_seal(join_blk);

            // 3. Single yield: host swaps write/read so `sg_scratch_read.coopmat_out` is visible to all strips.
            self.emit_subgroup_yield();

            // 4. Each strip copies its contiguous slice from `sg_scratch_read.coopmat_out` into `out_back`.
            let lid0_f = self.fb.ins().extractlane(self.subgroup_local_id_v, 0);
            let s_idx = self.fb.ins().ushr_imm_u(lid0_f, 2);
            let s_u64 = self.fb.ins().uextend(types::I64, s_idx);
            let off = self.fb.ins().imul_imm_u(s_u64, ri.strip_bytes as i64);
            let so_base = self.fb.ins().iadd_imm_u(
                self.sg_scratch_read_ptr,
                offset_of!(SubgroupScratch, coopmat_out) as i64,
            );
            let src_slice = self.fb.ins().iadd(so_base, off);
            let dst_slice = self.emit_coopmat_base_ptr(out_back);
            self.emit_coopmat_masked_copy(dst_slice, src_slice, None, ri.lane_bytes);
        }

        self.define_ssa(
            rid,
            rt,
            SimdVal::CoopMat {
                backing: out_back,
                ty_id: rt,
            },
        );
        Ok(())
    }

    /// Lower element-wise unary & conversion ops on cooperative matrices.
    pub(super) fn emit_coopmat_unop(
        &mut self,
        res_ty: u32,
        src_backing: CoopMatBacking,
        src_ty: u32,
        op: Op,
        res_id: u32,
    ) -> Result<SimdVal, CompileError> {
        let si = self.coopmat_info(src_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported coopmat src type %{src_ty}"))
        })?;
        let di = self.coopmat_info(res_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported coopmat dst type %{res_ty}"))
        })?;
        let rtz_16 = match self
            .spv
            .decorations
            .get(&res_id)
            .and_then(|d| d.fp_rounding_mode)
        {
            Some(1) => true,
            Some(0) => false,
            _ => self.rounding_mode_rtz_16,
        };
        let base_tag = match op {
            Op::FNegate => COOPMAT_UNOP_FNEG,
            Op::SNegate => COOPMAT_UNOP_SNEG,
            Op::FConvert => {
                if rtz_16 {
                    COOPMAT_UNOP_FCONVERT_RTZ
                } else {
                    COOPMAT_UNOP_FCONVERT
                }
            }
            Op::SConvert => COOPMAT_UNOP_SCONVERT,
            Op::UConvert => COOPMAT_UNOP_UCONVERT,
            Op::ConvertSToF => COOPMAT_UNOP_STOF,
            Op::ConvertUToF => COOPMAT_UNOP_UTOF,
            Op::ConvertFToS => COOPMAT_UNOP_FTOS,
            Op::ConvertFToU => COOPMAT_UNOP_FTOU,
            Op::Bitcast => {
                if si.elem_bytes != di.elem_bytes || si.mat_use != di.mat_use {
                    return Err(CompileError::Unsupported(format!(
                        "OpBitcast cooperative matrix element width/use mismatch (src={}B/use={}, dst={}B/use={})",
                        si.elem_bytes, si.mat_use, di.elem_bytes, di.mat_use
                    )));
                }
                COOPMAT_UNOP_BITCAST
            }
            _ => {
                return Err(CompileError::Unsupported(format!(
                    "unsupported cooperative matrix unary op {op:?}"
                )));
            }
        };
        let unop_tag = if rtz_16 && matches!(op, Op::FConvert | Op::ConvertSToF | Op::ConvertUToF) {
            base_tag | 0x1_0000
        } else {
            base_tag
        };
        let dst_backing = self.alloc_coopmat_storage(1, res_ty)?;
        let dst_ptr = self.emit_coopmat_base_ptr(dst_backing);
        let src_ptr = self.emit_coopmat_base_ptr(src_backing);
        let op_c = self.fb.ins().iconst(types::I32, unop_tag as i64);
        let sk_c = self.fb.ins().iconst(types::I32, si.elem_kind as i64);
        let dk_c = self.fb.ins().iconst(types::I32, di.elem_kind as i64);
        let l_c = self.fb.ins().iconst(types::I32, di.elems_per_lane as i64);
        self.fb.ins().call(
            self.math.coopmat_ewise_unop,
            &[dst_ptr, src_ptr, op_c, sk_c, dk_c, l_c],
        );
        Ok(SimdVal::CoopMat {
            backing: dst_backing,
            ty_id: res_ty,
        })
    }

    /// Lower element-wise binary ops (`FAdd`/`FSub`/`FMul`/`FDiv`/`IAdd`/`ISub`/`IMul`/
    /// `SDiv`/`UDiv`) and `OpMatrixTimesScalar` on cooperative matrices.
    pub(super) fn emit_coopmat_binop(
        &mut self,
        res_ty: u32,
        a_backing: CoopMatBacking,
        b_val: SimdVal,
        op: Op,
    ) -> Result<SimdVal, CompileError> {
        let info = self.coopmat_info(res_ty).ok_or_else(|| {
            CompileError::Unsupported(format!("unsupported coopmat result type %{res_ty}"))
        })?;
        let binop_tag = match op {
            Op::FAdd => COOPMAT_BINOP_FADD,
            Op::FSub => COOPMAT_BINOP_FSUB,
            Op::FMul | Op::MatrixTimesScalar => {
                if info.elem_is_float {
                    COOPMAT_BINOP_FMUL
                } else {
                    COOPMAT_BINOP_IMUL
                }
            }
            Op::FDiv => COOPMAT_BINOP_FDIV,
            Op::IAdd => COOPMAT_BINOP_IADD,
            Op::ISub => COOPMAT_BINOP_ISUB,
            Op::IMul => COOPMAT_BINOP_IMUL,
            Op::SDiv => COOPMAT_BINOP_SDIV,
            Op::UDiv => COOPMAT_BINOP_UDIV,
            _ => {
                return Err(CompileError::Unsupported(format!(
                    "unsupported cooperative matrix binary op {op:?}"
                )));
            }
        };
        let (b_ptr, is_scalar) = match b_val {
            SimdVal::CoopMat { backing: bb, .. } => (self.emit_coopmat_base_ptr(bb), 0i64),
            SimdVal::Scalar(sv) => {
                let p = self
                    .fb
                    .ins()
                    .stack_addr(self.ptr_ty, self.tex_scratch_slot, 0);
                self.fb.ins().store(MemFlagsData::trusted(), sv, p, 0);
                (p, 1i64)
            }
            SimdVal::Vector(_) => {
                return Err(CompileError::Unsupported(
                    "invalid vector RHS in cooperative matrix binary op".into(),
                ));
            }
        };
        let dst_backing = self.alloc_coopmat_storage(1, res_ty)?;
        let dst_ptr = self.emit_coopmat_base_ptr(dst_backing);
        let a_ptr = self.emit_coopmat_base_ptr(a_backing);
        let op_c = self.fb.ins().iconst(types::I32, binop_tag as i64);
        let ek_c = self.fb.ins().iconst(types::I32, info.elem_kind as i64);
        let l_c = self.fb.ins().iconst(types::I32, info.elems_per_lane as i64);
        let sc_c = self.fb.ins().iconst(types::I32, is_scalar);
        let rtz_c = self
            .fb
            .ins()
            .iconst(types::I32, i64::from(self.rounding_mode_rtz_16));
        self.fb.ins().call(
            self.math.coopmat_ewise_binop,
            &[dst_ptr, a_ptr, b_ptr, op_c, ek_c, l_c, sc_c, rtz_c],
        );
        Ok(SimdVal::CoopMat {
            backing: dst_backing,
            ty_id: res_ty,
        })
    }
}
