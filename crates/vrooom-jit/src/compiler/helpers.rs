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

//! Runtime math, texture, atomic, and ray-query helper symbol declarations and imports.

use super::*;

// ============================================================================
// Runtime Math Helper Registration
// ============================================================================

/// Sampling plans per wave: more samples than this in one shader share them.
pub(super) const MAX_TEX_PLANS: usize = 8;

pub(super) struct MathHelperIds {
    pub(super) zero_page: DataId,
    pub(super) f16_table: DataId,
    pub(super) empty_buf_page: DataId,
    pub(super) empty_img_page: DataId,
    pub(super) empty_samp_page: DataId,
    pub(super) empty_buf_dir: DataId,
    pub(super) empty_img_dir: DataId,
    pub(super) empty_samp_dir: DataId,
    pub(super) unary: HashMap<&'static str, FuncId>,
    pub(super) binary: HashMap<&'static str, FuncId>,
    pub(super) frexp_exp: FuncId,
    pub(super) ldexp: FuncId,
    pub(super) sample_2d: FuncId,
    pub(super) sample_2d_shared: FuncId,
    /// Where the CPU and the target have the kernels that work from plans.
    pub(super) sample_2d_planned: Option<FuncId>,
    pub(super) sample_2d_uniform_dyn: FuncId,
    pub(super) resolve_quad_sampler: FuncId,
    pub(super) resolve_quad_sampler_db: FuncId,
    pub(super) image_fetch: FuncId,
    pub(super) image_write: FuncId,
    pub(super) image_query_size: FuncId,
    pub(super) image_query_samples: FuncId,
    pub(super) image_gather: FuncId,
    pub(super) image_query_lod: FuncId,
    pub(super) sample_2d_nu: FuncId,
    pub(super) image_gather_nu: FuncId,
    pub(super) image_query_lod_nu: FuncId,
    pub(super) image_fetch_nu: FuncId,
    pub(super) image_write_nu: FuncId,
    pub(super) atomic_u32: FuncId,
    pub(super) atomic_u64: FuncId,
    pub(super) image_texel_ptr: FuncId,
    pub(super) gs_emit_vertex: FuncId,
    pub(super) gs_end_primitive: FuncId,
    pub(super) idot_accsat_64: FuncId,
    pub(super) eval_wave_persp_varyings: FuncId,
    pub(super) rq_zero: FuncId,
    pub(super) rq_init: FuncId,
    pub(super) rq_proceed: FuncId,
    pub(super) rq_terminate: FuncId,
    pub(super) rq_confirm: FuncId,
    pub(super) rq_generate: FuncId,
    pub(super) rq_get: FuncId,
    pub(super) copy_memory_sized: FuncId,
    pub(super) read_clock: FuncId,
    pub(super) coopmat_muladd_f32: FuncId,
    pub(super) coopmat_muladd_f16_f32: FuncId,
    pub(super) coopmat_muladd_f16_f16: FuncId,
    pub(super) coopmat_muladd_i8_i32: FuncId,
    pub(super) coopmat_load_store: FuncId,
    pub(super) coopmat_splat: FuncId,
    pub(super) coopmat_masked_copy: FuncId,
    pub(super) coopmat_select: FuncId,
    pub(super) coopmat_ewise_unop: FuncId,
    pub(super) coopmat_ewise_binop: FuncId,
    #[cfg(feature = "workload-hist")]
    pub(super) hist_inline_sample: FuncId,
    #[cfg(feature = "workload-hist")]
    pub(super) hist_inline_img_op: FuncId,
    #[cfg(feature = "hardened")]
    pub(super) hardened_check_bda: FuncId,
    #[cfg(feature = "hardened")]
    pub(super) hardened_check_as: FuncId,
    #[cfg(feature = "hardened")]
    pub(super) hardened_load_db_buf: FuncId,
    #[cfg(feature = "hardened")]
    pub(super) hardened_load_db_as: FuncId,
    pub(super) sample_2d_db: FuncId,
    pub(super) sample_2d_nu_db: FuncId,
    pub(super) sample_wave_db: FuncId,
    pub(super) image_gather_db: FuncId,
    pub(super) image_gather_nu_db: FuncId,
    pub(super) image_query_lod_db: FuncId,
    pub(super) image_query_lod_nu_db: FuncId,
    pub(super) image_query_size_db: FuncId,
    pub(super) image_query_samples_db: FuncId,
    pub(super) image_fetch_db: FuncId,
    pub(super) image_fetch_nu_db: FuncId,
    pub(super) image_write_db: FuncId,
    pub(super) image_write_nu_db: FuncId,
    pub(super) image_texel_ptr_db: FuncId,
    pub(super) sample_2d_sig: Signature,
    pub(super) sample_wave_sig: Signature,
    pub(super) resolved_quad_sample_sig: Signature,
}

pub(super) struct MathHelperRefs {
    pub(super) zero_page: cranelift_codegen::ir::GlobalValue,
    pub(super) f16_table: cranelift_codegen::ir::GlobalValue,
    pub(super) empty_buf_page: cranelift_codegen::ir::GlobalValue,
    pub(super) empty_img_page: cranelift_codegen::ir::GlobalValue,
    pub(super) empty_samp_page: cranelift_codegen::ir::GlobalValue,
    pub(super) empty_buf_dir: cranelift_codegen::ir::GlobalValue,
    pub(super) empty_img_dir: cranelift_codegen::ir::GlobalValue,
    pub(super) empty_samp_dir: cranelift_codegen::ir::GlobalValue,
    pub(super) unary: HashMap<&'static str, FuncRef>,
    pub(super) binary: HashMap<&'static str, FuncRef>,
    pub(super) frexp_exp: FuncRef,
    pub(super) ldexp: FuncRef,
    pub(super) sample_2d: FuncRef,
    pub(super) sample_2d_shared: FuncRef,
    pub(super) sample_2d_planned: Option<FuncRef>,
    pub(super) sample_2d_uniform_dyn: FuncRef,
    pub(super) resolve_quad_sampler: FuncRef,
    pub(super) resolve_quad_sampler_db: FuncRef,
    pub(super) image_fetch: FuncRef,
    pub(super) image_write: FuncRef,
    pub(super) image_query_size: FuncRef,
    pub(super) image_query_samples: FuncRef,
    pub(super) image_gather: FuncRef,
    pub(super) image_query_lod: FuncRef,
    pub(super) sample_2d_nu: FuncRef,
    pub(super) image_gather_nu: FuncRef,
    pub(super) image_query_lod_nu: FuncRef,
    pub(super) image_fetch_nu: FuncRef,
    pub(super) image_write_nu: FuncRef,
    pub(super) atomic_u32: FuncRef,
    pub(super) atomic_u64: FuncRef,
    pub(super) image_texel_ptr: FuncRef,
    pub(super) gs_emit_vertex: FuncRef,
    pub(super) gs_end_primitive: FuncRef,
    pub(super) idot_accsat_64: FuncRef,
    pub(super) eval_wave_persp_varyings: FuncRef,
    pub(super) rq_zero: FuncRef,
    pub(super) rq_init: FuncRef,
    pub(super) rq_proceed: FuncRef,
    pub(super) rq_terminate: FuncRef,
    pub(super) rq_confirm: FuncRef,
    pub(super) rq_generate: FuncRef,
    pub(super) rq_get: FuncRef,
    pub(super) copy_memory_sized: FuncRef,
    pub(super) read_clock: FuncRef,
    pub(super) coopmat_muladd_f32: FuncRef,
    pub(super) coopmat_muladd_f16_f32: FuncRef,
    pub(super) coopmat_muladd_f16_f16: FuncRef,
    pub(super) coopmat_muladd_i8_i32: FuncRef,
    pub(super) coopmat_load_store: FuncRef,
    pub(super) coopmat_splat: FuncRef,
    pub(super) coopmat_masked_copy: FuncRef,
    pub(super) coopmat_select: FuncRef,
    pub(super) coopmat_ewise_unop: FuncRef,
    pub(super) coopmat_ewise_binop: FuncRef,
    #[cfg(feature = "workload-hist")]
    pub(super) hist_inline_sample: FuncRef,
    #[cfg(feature = "workload-hist")]
    pub(super) hist_inline_img_op: FuncRef,
    #[cfg(feature = "hardened")]
    pub(super) hardened_check_bda: FuncRef,
    #[cfg(feature = "hardened")]
    pub(super) hardened_check_as: FuncRef,
    #[cfg(feature = "hardened")]
    pub(super) hardened_load_db_buf: FuncRef,
    #[cfg(feature = "hardened")]
    pub(super) hardened_load_db_as: FuncRef,
    pub(super) sample_2d_db: FuncRef,
    pub(super) sample_2d_nu_db: FuncRef,
    pub(super) sample_wave_db: FuncRef,
    pub(super) image_gather_db: FuncRef,
    pub(super) image_gather_nu_db: FuncRef,
    pub(super) image_query_lod_db: FuncRef,
    pub(super) image_query_lod_nu_db: FuncRef,
    pub(super) image_query_size_db: FuncRef,
    pub(super) image_query_samples_db: FuncRef,
    pub(super) image_fetch_db: FuncRef,
    pub(super) image_fetch_nu_db: FuncRef,
    pub(super) image_write_db: FuncRef,
    pub(super) image_write_nu_db: FuncRef,
    pub(super) image_texel_ptr_db: FuncRef,
    pub(super) sample_2d_sig: SigRef,
    pub(super) sample_wave_sig: SigRef,
    pub(super) resolved_quad_sample_sig: SigRef,
}

pub(super) fn declare_math_helpers(module: &mut JITModule) -> Result<MathHelperIds, CompileError> {
    let cc = module.target_config().default_call_conv;
    let ptr_ty = module.target_config().pointer_type();

    let mut unary_sig = Signature::new(cc);
    unary_sig.params.push(AbiParam::new(types::F32));
    unary_sig.returns.push(AbiParam::new(types::F32));

    let mut binary_sig = Signature::new(cc);
    binary_sig.params.push(AbiParam::new(types::F32));
    binary_sig.params.push(AbiParam::new(types::F32));
    binary_sig.returns.push(AbiParam::new(types::F32));

    // (desc, img_sb, samp_sb, u4, v4, extra4, flags, out_rgba4) -> void
    let mut sample_2d_sig = Signature::new(cc);
    sample_2d_sig.params.push(AbiParam::new(ptr_ty));
    sample_2d_sig.params.push(AbiParam::new(types::I32));
    sample_2d_sig.params.push(AbiParam::new(types::I32));
    sample_2d_sig.params.push(AbiParam::new(ptr_ty));
    sample_2d_sig.params.push(AbiParam::new(ptr_ty));
    sample_2d_sig.params.push(AbiParam::new(ptr_ty));
    sample_2d_sig.params.push(AbiParam::new(types::I32));
    sample_2d_sig.params.push(AbiParam::new(ptr_ty));

    // (req: *mut TexWaveRequest) -> void
    let mut sample_wave_sig = Signature::new(cc);
    sample_wave_sig.params.push(AbiParam::new(ptr_ty));

    // (desc, img_sb, x4, y4, extra4, flags, out_rgba4) -> void
    let mut image_fetch_sig = Signature::new(cc);
    image_fetch_sig.params.push(AbiParam::new(ptr_ty));
    image_fetch_sig.params.push(AbiParam::new(types::I32));
    image_fetch_sig.params.push(AbiParam::new(ptr_ty));
    image_fetch_sig.params.push(AbiParam::new(ptr_ty));
    image_fetch_sig.params.push(AbiParam::new(ptr_ty));
    image_fetch_sig.params.push(AbiParam::new(types::I32));
    image_fetch_sig.params.push(AbiParam::new(ptr_ty));

    // (desc, img_sb, x4, y4, mask4, rgba4, layer4, sample4, flags) -> void
    let mut image_write_sig = Signature::new(cc);
    image_write_sig.params.push(AbiParam::new(ptr_ty));
    image_write_sig.params.push(AbiParam::new(types::I32));
    image_write_sig.params.push(AbiParam::new(ptr_ty));
    image_write_sig.params.push(AbiParam::new(ptr_ty));
    image_write_sig.params.push(AbiParam::new(ptr_ty));
    image_write_sig.params.push(AbiParam::new(ptr_ty));
    image_write_sig.params.push(AbiParam::new(ptr_ty));
    image_write_sig.params.push(AbiParam::new(ptr_ty));
    image_write_sig.params.push(AbiParam::new(types::I32));

    // (desc, img_sb, lod, out_whdl) -> void
    let mut image_query_sig = Signature::new(cc);
    image_query_sig.params.push(AbiParam::new(ptr_ty));
    image_query_sig.params.push(AbiParam::new(types::I32));
    image_query_sig.params.push(AbiParam::new(types::I32));
    image_query_sig.params.push(AbiParam::new(ptr_ty));

    // (desc, img_sb) -> i32
    let mut image_query_samples_sig = Signature::new(cc);
    image_query_samples_sig.params.push(AbiParam::new(ptr_ty));
    image_query_samples_sig
        .params
        .push(AbiParam::new(types::I32));
    image_query_samples_sig
        .returns
        .push(AbiParam::new(types::I32));

    // (desc, img_sb, samp_sb, u4, v4, out_xy4) -> void
    let mut query_lod_sig = Signature::new(cc);
    query_lod_sig.params.push(AbiParam::new(ptr_ty));
    query_lod_sig.params.push(AbiParam::new(types::I32));
    query_lod_sig.params.push(AbiParam::new(types::I32));
    query_lod_sig.params.push(AbiParam::new(ptr_ty));
    query_lod_sig.params.push(AbiParam::new(ptr_ty));
    query_lod_sig.params.push(AbiParam::new(ptr_ty));

    // (f32) -> i32
    let mut f32_to_i32_sig = Signature::new(cc);
    f32_to_i32_sig.params.push(AbiParam::new(types::F32));
    f32_to_i32_sig.returns.push(AbiParam::new(types::I32));

    let mut ldexp_sig = Signature::new(cc);
    ldexp_sig.params.push(AbiParam::new(types::F32));
    ldexp_sig.params.push(AbiParam::new(types::I32));
    ldexp_sig.returns.push(AbiParam::new(types::F32));

    // (base_ptr, buf_size, byte_off, op_code, val, cmp) -> u32
    let mut atomic_sig = Signature::new(cc);
    atomic_sig.params.push(AbiParam::new(ptr_ty));
    atomic_sig.params.push(AbiParam::new(types::I64));
    atomic_sig.params.push(AbiParam::new(types::I32));
    atomic_sig.params.push(AbiParam::new(types::I32));
    atomic_sig.params.push(AbiParam::new(types::I32));
    atomic_sig.params.push(AbiParam::new(types::I32));
    atomic_sig.returns.push(AbiParam::new(types::I32));

    // (base_ptr, buf_size, byte_off, op_code, val64, cmp64) -> u64
    let mut atomic_u64_sig = Signature::new(cc);
    atomic_u64_sig.params.push(AbiParam::new(ptr_ty));
    atomic_u64_sig.params.push(AbiParam::new(types::I64));
    atomic_u64_sig.params.push(AbiParam::new(types::I32));
    atomic_u64_sig.params.push(AbiParam::new(types::I32));
    atomic_u64_sig.params.push(AbiParam::new(types::I64));
    atomic_u64_sig.params.push(AbiParam::new(types::I64));
    atomic_u64_sig.returns.push(AbiParam::new(types::I64));

    // (desc, img_sb, x, y, z_or_layer, sample, flags) -> *mut u8
    let mut texel_ptr_sig = Signature::new(cc);
    texel_ptr_sig.params.push(AbiParam::new(ptr_ty));
    texel_ptr_sig.params.push(AbiParam::new(types::I32));
    texel_ptr_sig.params.push(AbiParam::new(types::I32));
    texel_ptr_sig.params.push(AbiParam::new(types::I32));
    texel_ptr_sig.params.push(AbiParam::new(types::I32));
    texel_ptr_sig.params.push(AbiParam::new(types::I32));
    texel_ptr_sig.params.push(AbiParam::new(types::I32));
    texel_ptr_sig.returns.push(AbiParam::new(ptr_ty));

    let mut unary = HashMap::new();
    for name in [
        "vrooom_sin_f32",
        "vrooom_cos_f32",
        "vrooom_tan_f32",
        "vrooom_asin_f32",
        "vrooom_acos_f32",
        "vrooom_atan_f32",
        "vrooom_exp_f32",
        "vrooom_exp2_f32",
        "vrooom_log_f32",
        "vrooom_log2_f32",
        "vrooom_sinh_f32",
        "vrooom_cosh_f32",
        "vrooom_tanh_f32",
        "vrooom_asinh_f32",
        "vrooom_acosh_f32",
        "vrooom_atanh_f32",
        "vrooom_round_f32",
        "vrooom_round_even_f32",
        "vrooom_frexp_sig_f32",
    ] {
        let id = module
            .declare_function(name, Linkage::Import, &unary_sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        unary.insert(name, id);
    }
    let mut binary = HashMap::new();
    for name in ["vrooom_pow_f32", "vrooom_atan2_f32"] {
        let id = module
            .declare_function(name, Linkage::Import, &binary_sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        binary.insert(name, id);
    }
    let frexp_exp = module
        .declare_function("vrooom_frexp_exp_f32", Linkage::Import, &f32_to_i32_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let ldexp = module
        .declare_function("vrooom_ldexp_f32", Linkage::Import, &ldexp_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let sample_2d = module
        .declare_function("vrooom_sample_2d_quad", Linkage::Import, &sample_2d_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let sample_2d_shared = module
        .declare_function("vrooom_sample_2d_quad_shared", Linkage::Import, &sample_2d_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    // (plan, desc, img_sb, samp_sb, flags, scratch) -> void
    let mut sample_2d_planned_sig = Signature::new(cc);
    for ty in [ptr_ty, ptr_ty, types::I32, types::I32, types::I32, ptr_ty] {
        sample_2d_planned_sig.params.push(AbiParam::new(ty));
    }
    let sample_2d_planned = crate::texture::has_quad_plans()
        .then(|| {
            let name = "vrooom_sample_2d_quad_planned";
            module.declare_function(name, Linkage::Import, &sample_2d_planned_sig)
        })
        .transpose()
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let sample_2d_uniform_dyn = module
        .declare_function(
            "vrooom_sample_2d_quad_uniform_dyn",
            Linkage::Import,
            &sample_2d_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    // (desc, img_sb, samp_sb, flags, out_slot) -> void
    let mut resolve_qs_sig = Signature::new(cc);
    resolve_qs_sig.params.push(AbiParam::new(ptr_ty));
    resolve_qs_sig.params.push(AbiParam::new(types::I32));
    resolve_qs_sig.params.push(AbiParam::new(types::I32));
    resolve_qs_sig.params.push(AbiParam::new(types::I32));
    resolve_qs_sig.params.push(AbiParam::new(ptr_ty));
    let resolve_quad_sampler = module
        .declare_function(
            "vrooom_resolve_quad_sampler",
            Linkage::Import,
            &resolve_qs_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    // (img_ptr, samp_ptr, flags, out_slot, hardened_copy_buf) -> void
    let mut resolve_qs_db_sig = Signature::new(cc);
    resolve_qs_db_sig.params.push(AbiParam::new(ptr_ty));
    resolve_qs_db_sig.params.push(AbiParam::new(ptr_ty));
    resolve_qs_db_sig.params.push(AbiParam::new(types::I32));
    resolve_qs_db_sig.params.push(AbiParam::new(ptr_ty));
    resolve_qs_db_sig.params.push(AbiParam::new(ptr_ty));
    let resolve_quad_sampler_db = module
        .declare_function(
            "vrooom_resolve_quad_sampler_db",
            Linkage::Import,
            &resolve_qs_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    // (slot_ptr, u4_ptr, v4_ptr, extra4_ptr, out_ptr) -> void
    let mut resolved_quad_sample_sig = Signature::new(cc);
    for _ in 0..5 {
        resolved_quad_sample_sig.params.push(AbiParam::new(ptr_ty));
    }
    let image_fetch = module
        .declare_function("vrooom_image_fetch_quad", Linkage::Import, &image_fetch_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_write = module
        .declare_function("vrooom_image_write_quad", Linkage::Import, &image_write_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_query_size = module
        .declare_function("vrooom_image_query_size", Linkage::Import, &image_query_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_query_samples = module
        .declare_function(
            "vrooom_image_query_samples",
            Linkage::Import,
            &image_query_samples_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_gather = module
        .declare_function("vrooom_image_gather_quad", Linkage::Import, &sample_2d_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_query_lod = module
        .declare_function(
            "vrooom_image_query_lod_quad",
            Linkage::Import,
            &query_lod_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    // Non-uniform waterfall helpers
    // (desc, img_sb4, samp_sb4, mask4, u4, v4, extra4, flags, out_rgba4) -> void
    let mut sample_2d_nu_sig = Signature::new(cc);
    for _ in 0..7 {
        sample_2d_nu_sig.params.push(AbiParam::new(ptr_ty));
    }
    sample_2d_nu_sig.params.push(AbiParam::new(types::I32));
    sample_2d_nu_sig.params.push(AbiParam::new(ptr_ty));
    let sample_2d_nu = module
        .declare_function(
            "vrooom_sample_2d_quad_nu",
            Linkage::Import,
            &sample_2d_nu_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_gather_nu = module
        .declare_function(
            "vrooom_image_gather_quad_nu",
            Linkage::Import,
            &sample_2d_nu_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    // (desc, img_sb4, samp_sb4, mask4, u4, v4, out_xy4) -> void
    let mut query_lod_nu_sig = Signature::new(cc);
    for _ in 0..7 {
        query_lod_nu_sig.params.push(AbiParam::new(ptr_ty));
    }
    let image_query_lod_nu = module
        .declare_function(
            "vrooom_image_query_lod_quad_nu",
            Linkage::Import,
            &query_lod_nu_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    // (desc, img_sb4, mask4, x4, y4, extra4, flags, out_rgba4) -> void
    let mut image_fetch_nu_sig = Signature::new(cc);
    for _ in 0..6 {
        image_fetch_nu_sig.params.push(AbiParam::new(ptr_ty));
    }
    image_fetch_nu_sig.params.push(AbiParam::new(types::I32));
    image_fetch_nu_sig.params.push(AbiParam::new(ptr_ty));
    let image_fetch_nu = module
        .declare_function(
            "vrooom_image_fetch_quad_nu",
            Linkage::Import,
            &image_fetch_nu_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    // (desc, img_sb4, x4, y4, mask4, rgba4, layer4, sample4, flags) -> void
    let mut image_write_nu_sig = Signature::new(cc);
    for _ in 0..8 {
        image_write_nu_sig.params.push(AbiParam::new(ptr_ty));
    }
    image_write_nu_sig.params.push(AbiParam::new(types::I32));
    let image_write_nu = module
        .declare_function(
            "vrooom_image_write_quad_nu",
            Linkage::Import,
            &image_write_nu_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let atomic_u32 = module
        .declare_function("vrooom_atomic_u32", Linkage::Import, &atomic_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let atomic_u64 = module
        .declare_function("vrooom_atomic_u64", Linkage::Import, &atomic_u64_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_texel_ptr = module
        .declare_function("vrooom_image_texel_ptr", Linkage::Import, &texel_ptr_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut gs_emit_sig = Signature::new(cc);
    gs_emit_sig.params.push(AbiParam::new(ptr_ty));
    gs_emit_sig.params.push(AbiParam::new(types::I32));
    let gs_emit_vertex = module
        .declare_function("vrooom_gs_emit_vertex", Linkage::Import, &gs_emit_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let gs_end_primitive = module
        .declare_function("vrooom_gs_end_primitive", Linkage::Import, &gs_emit_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut idot_accsat_sig = Signature::new(cc);
    idot_accsat_sig.params.push(AbiParam::new(ptr_ty));
    idot_accsat_sig.params.push(AbiParam::new(ptr_ty));
    idot_accsat_sig.params.push(AbiParam::new(types::I64));
    idot_accsat_sig.params.push(AbiParam::new(types::I32));
    idot_accsat_sig.params.push(AbiParam::new(types::I32));
    idot_accsat_sig.returns.push(AbiParam::new(types::I64));
    let idot_accsat_64 = module
        .declare_function("vrooom_idot_accsat_64", Linkage::Import, &idot_accsat_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    let mut copy_sized_sig = Signature::new(cc);
    copy_sized_sig.params.extend([AbiParam::new(types::I64); 8]);
    copy_sized_sig.returns.push(AbiParam::new(types::I64));
    let copy_memory_sized = module
        .declare_function("vrooom_copy_memory_sized", Linkage::Import, &copy_sized_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    let mut read_clock_sig = Signature::new(cc);
    read_clock_sig.returns.push(AbiParam::new(types::I64));
    let read_clock = module
        .declare_function("vrooom_read_clock", Linkage::Import, &read_clock_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    #[cfg(feature = "hardened")]
    let hardened_check_bda = {
        let mut sig = Signature::new(cc);
        sig.params.push(AbiParam::new(types::I64));
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("vrooom_hardened_check_bda", Linkage::Import, &sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?
    };
    #[cfg(feature = "hardened")]
    let hardened_check_as = {
        let mut sig = Signature::new(cc);
        sig.params.push(AbiParam::new(types::I64));
        sig.returns.push(AbiParam::new(types::I64));
        module
            .declare_function("vrooom_hardened_check_as", Linkage::Import, &sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?
    };

    // VK_KHR_ray_query 4-lane quad FFI helpers
    let mut rq_init_sig = Signature::new(cc);
    rq_init_sig.params.push(AbiParam::new(ptr_ty));
    rq_init_sig.params.push(AbiParam::new(ptr_ty));
    rq_init_sig.params.push(AbiParam::new(types::I32));
    let rq_init = module
        .declare_function("vrooom_ray_query_init_quad", Linkage::Import, &rq_init_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    let mut rq_proceed_sig = Signature::new(cc);
    rq_proceed_sig.params.push(AbiParam::new(ptr_ty));
    rq_proceed_sig.params.push(AbiParam::new(types::I32));
    rq_proceed_sig.returns.push(AbiParam::new(types::I32));
    let rq_proceed = module
        .declare_function(
            "vrooom_ray_query_proceed_quad",
            Linkage::Import,
            &rq_proceed_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    let mut rq_void_sig = Signature::new(cc);
    rq_void_sig.params.push(AbiParam::new(ptr_ty));
    rq_void_sig.params.push(AbiParam::new(types::I32));
    let rq_zero = module
        .declare_function("vrooom_ray_query_zero_quad", Linkage::Import, &rq_void_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let rq_terminate = module
        .declare_function(
            "vrooom_ray_query_terminate_quad",
            Linkage::Import,
            &rq_void_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let rq_confirm = module
        .declare_function(
            "vrooom_ray_query_confirm_quad",
            Linkage::Import,
            &rq_void_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let rq_generate = module
        .declare_function(
            "vrooom_ray_query_generate_quad",
            Linkage::Import,
            &rq_init_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    let mut rq_get_sig = Signature::new(cc);
    rq_get_sig.params.push(AbiParam::new(ptr_ty));
    rq_get_sig.params.push(AbiParam::new(types::I32));
    rq_get_sig.params.push(AbiParam::new(ptr_ty));
    rq_get_sig.params.push(AbiParam::new(ptr_ty));
    rq_get_sig.params.push(AbiParam::new(types::I32));
    let rq_get = module
        .declare_function("vrooom_ray_query_get_quad", Linkage::Import, &rq_get_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    // (tri, tile_px_x, tile_px_y, active_qmask, out_pi, out_pj, dsts, num_slots) -> void
    let mut wave_bary_sig = Signature::new(cc);
    wave_bary_sig.params.push(AbiParam::new(ptr_ty));
    wave_bary_sig.params.push(AbiParam::new(types::I32));
    wave_bary_sig.params.push(AbiParam::new(types::I32));
    wave_bary_sig.params.push(AbiParam::new(types::I32));
    wave_bary_sig.params.push(AbiParam::new(ptr_ty));
    wave_bary_sig.params.push(AbiParam::new(ptr_ty));
    wave_bary_sig.params.push(AbiParam::new(ptr_ty));
    wave_bary_sig.params.push(AbiParam::new(types::I32));
    let eval_wave_persp_varyings = module
        .declare_function(
            "vrooom_eval_wave_persp_varyings",
            Linkage::Import,
            &wave_bary_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    #[cfg(feature = "workload-hist")]
    let (hist_inline_sample, hist_inline_img_op) = {
        let mut hs_sig = Signature::new(cc);
        hs_sig.params.push(AbiParam::new(ptr_ty));
        hs_sig.params.push(AbiParam::new(ptr_ty));
        hs_sig.params.push(AbiParam::new(types::I32));
        let hs = module
            .declare_function("vrooom_hist_inline_sample", Linkage::Import, &hs_sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        let mut hi_sig = Signature::new(cc);
        hi_sig.params.push(AbiParam::new(types::I32));
        hi_sig.params.push(AbiParam::new(ptr_ty));
        hi_sig.params.push(AbiParam::new(types::I32));
        let hi = module
            .declare_function("vrooom_hist_inline_img_op", Linkage::Import, &hi_sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        (hs, hi)
    };

    // `VK_EXT_descriptor_buffer` pointer-based runtime helpers.
    #[cfg(feature = "hardened")]
    let (hardened_load_db_buf, hardened_load_db_as) = {
        let mut buf_sig = Signature::new(cc);
        buf_sig.params.push(AbiParam::new(ptr_ty));
        buf_sig.params.push(AbiParam::new(ptr_ty));
        buf_sig.returns.push(AbiParam::new(types::I64));
        let f_buf = module
            .declare_function("vrooom_hardened_load_db_buf", Linkage::Import, &buf_sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        let mut as_sig = Signature::new(cc);
        as_sig.params.push(AbiParam::new(ptr_ty));
        as_sig.returns.push(AbiParam::new(types::I64));
        let f_as = module
            .declare_function("vrooom_hardened_load_db_as", Linkage::Import, &as_sig)
            .map_err(|e| CompileError::Cranelift(e.to_string()))?;
        (f_buf, f_as)
    };
    let mut sample_2d_db_sig = Signature::new(cc);
    for _ in 0..5 {
        sample_2d_db_sig.params.push(AbiParam::new(ptr_ty));
    }
    sample_2d_db_sig.params.push(AbiParam::new(types::I32));
    sample_2d_db_sig.params.push(AbiParam::new(ptr_ty));
    let sample_2d_db = module
        .declare_function(
            "vrooom_sample_2d_quad_db",
            Linkage::Import,
            &sample_2d_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_gather_db = module
        .declare_function(
            "vrooom_image_gather_quad_db",
            Linkage::Import,
            &sample_2d_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut sample_2d_nu_db_sig = Signature::new(cc);
    for _ in 0..6 {
        sample_2d_nu_db_sig.params.push(AbiParam::new(ptr_ty));
    }
    sample_2d_nu_db_sig.params.push(AbiParam::new(types::I32));
    sample_2d_nu_db_sig.params.push(AbiParam::new(ptr_ty));
    let sample_2d_nu_db = module
        .declare_function(
            "vrooom_sample_2d_quad_nu_db",
            Linkage::Import,
            &sample_2d_nu_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_gather_nu_db = module
        .declare_function(
            "vrooom_image_gather_quad_nu_db",
            Linkage::Import,
            &sample_2d_nu_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let sample_wave_db = module
        .declare_function("vrooom_sample_wave_db", Linkage::Import, &sample_wave_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut query_lod_db_sig = Signature::new(cc);
    for _ in 0..5 {
        query_lod_db_sig.params.push(AbiParam::new(ptr_ty));
    }
    let image_query_lod_db = module
        .declare_function(
            "vrooom_image_query_lod_quad_db",
            Linkage::Import,
            &query_lod_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut query_lod_nu_db_sig = Signature::new(cc);
    for _ in 0..6 {
        query_lod_nu_db_sig.params.push(AbiParam::new(ptr_ty));
    }
    let image_query_lod_nu_db = module
        .declare_function(
            "vrooom_image_query_lod_quad_nu_db",
            Linkage::Import,
            &query_lod_nu_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut query_size_db_sig = Signature::new(cc);
    query_size_db_sig.params.push(AbiParam::new(ptr_ty));
    query_size_db_sig.params.push(AbiParam::new(types::I32));
    query_size_db_sig.params.push(AbiParam::new(ptr_ty));
    let image_query_size_db = module
        .declare_function(
            "vrooom_image_query_size_db",
            Linkage::Import,
            &query_size_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut query_samples_db_sig = Signature::new(cc);
    query_samples_db_sig.params.push(AbiParam::new(ptr_ty));
    query_samples_db_sig.returns.push(AbiParam::new(types::I32));
    let image_query_samples_db = module
        .declare_function(
            "vrooom_image_query_samples_db",
            Linkage::Import,
            &query_samples_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut fetch_db_sig = Signature::new(cc);
    for _ in 0..4 {
        fetch_db_sig.params.push(AbiParam::new(ptr_ty));
    }
    fetch_db_sig.params.push(AbiParam::new(types::I32));
    fetch_db_sig.params.push(AbiParam::new(ptr_ty));
    let image_fetch_db = module
        .declare_function("vrooom_image_fetch_quad_db", Linkage::Import, &fetch_db_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut fetch_nu_db_sig = Signature::new(cc);
    for _ in 0..5 {
        fetch_nu_db_sig.params.push(AbiParam::new(ptr_ty));
    }
    fetch_nu_db_sig.params.push(AbiParam::new(types::I32));
    fetch_nu_db_sig.params.push(AbiParam::new(ptr_ty));
    let image_fetch_nu_db = module
        .declare_function(
            "vrooom_image_fetch_quad_nu_db",
            Linkage::Import,
            &fetch_nu_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut write_db_sig = Signature::new(cc);
    for _ in 0..7 {
        write_db_sig.params.push(AbiParam::new(ptr_ty));
    }
    write_db_sig.params.push(AbiParam::new(types::I32));
    let image_write_db = module
        .declare_function("vrooom_image_write_quad_db", Linkage::Import, &write_db_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let image_write_nu_db = module
        .declare_function(
            "vrooom_image_write_quad_nu_db",
            Linkage::Import,
            &write_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut texel_ptr_db_sig = Signature::new(cc);
    texel_ptr_db_sig.params.push(AbiParam::new(ptr_ty));
    for _ in 0..5 {
        texel_ptr_db_sig.params.push(AbiParam::new(types::I32));
    }
    texel_ptr_db_sig.returns.push(AbiParam::new(ptr_ty));
    let image_texel_ptr_db = module
        .declare_function(
            "vrooom_image_texel_ptr_db",
            Linkage::Import,
            &texel_ptr_db_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    let mut import_data = |name| {
        module
            .declare_data(name, Linkage::Import, false, false)
            .map_err(|e| CompileError::Cranelift(e.to_string()))
    };
    let zero_page = import_data("vrooom_zero_page")?;
    let f16_table = import_data("vrooom_f16_table")?;
    let empty_buf_page = import_data("vrooom_empty_buf_page")?;
    let empty_img_page = import_data("vrooom_empty_img_page")?;
    let empty_samp_page = import_data("vrooom_empty_samp_page")?;
    let empty_buf_dir = import_data("vrooom_empty_buf_dir")?;
    let empty_img_dir = import_data("vrooom_empty_img_dir")?;
    let empty_samp_dir = import_data("vrooom_empty_samp_dir")?;

    let mut cm_4ptr_sig = Signature::new(cc);
    for _ in 0..4 {
        cm_4ptr_sig.params.push(AbiParam::new(ptr_ty));
    }
    let coopmat_muladd_f32 = module
        .declare_function("vrooom_coopmat_muladd_f32", Linkage::Import, &cm_4ptr_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let coopmat_muladd_f16_f32 = module
        .declare_function(
            "vrooom_coopmat_muladd_f16_f32",
            Linkage::Import,
            &cm_4ptr_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut cm_4ptr_i32_sig = cm_4ptr_sig.clone();
    cm_4ptr_i32_sig.params.push(AbiParam::new(types::I32));
    let coopmat_muladd_f16_f16 = module
        .declare_function(
            "vrooom_coopmat_muladd_f16_f16",
            Linkage::Import,
            &cm_4ptr_i32_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let coopmat_muladd_i8_i32 = module
        .declare_function(
            "vrooom_coopmat_muladd_i8_i32",
            Linkage::Import,
            &cm_4ptr_i32_sig,
        )
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut cm_ls_sig = Signature::new(cc);
    cm_ls_sig.params.push(AbiParam::new(ptr_ty));
    for _ in 0..4 {
        cm_ls_sig.params.push(AbiParam::new(types::I64));
    }
    cm_ls_sig.params.push(AbiParam::new(types::I32));
    cm_ls_sig.params.push(AbiParam::new(ptr_ty));
    cm_ls_sig.params.push(AbiParam::new(types::I32));
    let coopmat_load_store = module
        .declare_function("vrooom_coopmat_load_store", Linkage::Import, &cm_ls_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut cm_splat_sig = Signature::new(cc);
    cm_splat_sig.params.push(AbiParam::new(ptr_ty));
    cm_splat_sig.params.push(AbiParam::new(ptr_ty));
    for _ in 0..3 {
        cm_splat_sig.params.push(AbiParam::new(types::I32));
    }
    let coopmat_splat = module
        .declare_function("vrooom_coopmat_splat", Linkage::Import, &cm_splat_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut cm_copy_sig = Signature::new(cc);
    for _ in 0..3 {
        cm_copy_sig.params.push(AbiParam::new(ptr_ty));
    }
    cm_copy_sig.params.push(AbiParam::new(types::I32));
    let coopmat_masked_copy = module
        .declare_function("vrooom_coopmat_masked_copy", Linkage::Import, &cm_copy_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut cm_sel_sig = cm_4ptr_sig;
    cm_sel_sig.params.push(AbiParam::new(types::I32));
    let coopmat_select = module
        .declare_function("vrooom_coopmat_select", Linkage::Import, &cm_sel_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut cm_unop_sig = Signature::new(cc);
    cm_unop_sig.params.push(AbiParam::new(ptr_ty));
    cm_unop_sig.params.push(AbiParam::new(ptr_ty));
    for _ in 0..4 {
        cm_unop_sig.params.push(AbiParam::new(types::I32));
    }
    let coopmat_ewise_unop = module
        .declare_function("vrooom_coopmat_ewise_unop", Linkage::Import, &cm_unop_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;
    let mut cm_binop_sig = Signature::new(cc);
    for _ in 0..3 {
        cm_binop_sig.params.push(AbiParam::new(ptr_ty));
    }
    for _ in 0..5 {
        cm_binop_sig.params.push(AbiParam::new(types::I32));
    }
    let coopmat_ewise_binop = module
        .declare_function("vrooom_coopmat_ewise_binop", Linkage::Import, &cm_binop_sig)
        .map_err(|e| CompileError::Cranelift(e.to_string()))?;

    Ok(MathHelperIds {
        zero_page,
        f16_table,
        empty_buf_page,
        empty_img_page,
        empty_samp_page,
        empty_buf_dir,
        empty_img_dir,
        empty_samp_dir,
        unary,
        binary,
        frexp_exp,
        ldexp,
        sample_2d,
        sample_2d_shared,
        sample_2d_planned,
        sample_2d_uniform_dyn,
        resolve_quad_sampler,
        resolve_quad_sampler_db,
        image_fetch,
        image_write,
        image_query_size,
        image_query_samples,
        image_gather,
        image_query_lod,
        sample_2d_nu,
        image_gather_nu,
        image_query_lod_nu,
        image_fetch_nu,
        image_write_nu,
        atomic_u32,
        atomic_u64,
        image_texel_ptr,
        gs_emit_vertex,
        gs_end_primitive,
        idot_accsat_64,
        eval_wave_persp_varyings,
        rq_zero,
        rq_init,
        rq_proceed,
        rq_terminate,
        rq_confirm,
        rq_generate,
        rq_get,
        copy_memory_sized,
        read_clock,
        coopmat_muladd_f32,
        coopmat_muladd_f16_f32,
        coopmat_muladd_f16_f16,
        coopmat_muladd_i8_i32,
        coopmat_load_store,
        coopmat_splat,
        coopmat_masked_copy,
        coopmat_select,
        coopmat_ewise_unop,
        coopmat_ewise_binop,
        #[cfg(feature = "workload-hist")]
        hist_inline_sample,
        #[cfg(feature = "workload-hist")]
        hist_inline_img_op,
        #[cfg(feature = "hardened")]
        hardened_check_bda,
        #[cfg(feature = "hardened")]
        hardened_check_as,
        #[cfg(feature = "hardened")]
        hardened_load_db_buf,
        #[cfg(feature = "hardened")]
        hardened_load_db_as,
        sample_2d_db,
        sample_2d_nu_db,
        sample_wave_db,
        image_gather_db,
        image_gather_nu_db,
        image_query_lod_db,
        image_query_lod_nu_db,
        image_query_size_db,
        image_query_samples_db,
        image_fetch_db,
        image_fetch_nu_db,
        image_write_db,
        image_write_nu_db,
        image_texel_ptr_db,
        sample_2d_sig,
        sample_wave_sig,
        resolved_quad_sample_sig,
    })
}

pub(super) fn import_math_helpers(
    module: &mut JITModule,
    func: &mut cranelift_codegen::ir::Function,
    ids: &MathHelperIds,
) -> MathHelperRefs {
    let unary = ids
        .unary
        .iter()
        .map(|(&k, &id)| (k, module.declare_func_in_func(id, func)))
        .collect();
    let binary = ids
        .binary
        .iter()
        .map(|(&k, &id)| (k, module.declare_func_in_func(id, func)))
        .collect();
    let frexp_exp = module.declare_func_in_func(ids.frexp_exp, func);
    let ldexp = module.declare_func_in_func(ids.ldexp, func);
    let sample_2d = module.declare_func_in_func(ids.sample_2d, func);
    let sample_2d_shared = module.declare_func_in_func(ids.sample_2d_shared, func);
    let sample_2d_planned =
        ids.sample_2d_planned.map(|id| module.declare_func_in_func(id, func));
    let sample_2d_uniform_dyn = module.declare_func_in_func(ids.sample_2d_uniform_dyn, func);
    let resolve_quad_sampler = module.declare_func_in_func(ids.resolve_quad_sampler, func);
    let resolve_quad_sampler_db = module.declare_func_in_func(ids.resolve_quad_sampler_db, func);
    let image_fetch = module.declare_func_in_func(ids.image_fetch, func);
    let image_write = module.declare_func_in_func(ids.image_write, func);
    let image_query_size = module.declare_func_in_func(ids.image_query_size, func);
    let image_query_samples = module.declare_func_in_func(ids.image_query_samples, func);
    let image_gather = module.declare_func_in_func(ids.image_gather, func);
    let image_query_lod = module.declare_func_in_func(ids.image_query_lod, func);
    let sample_2d_nu = module.declare_func_in_func(ids.sample_2d_nu, func);
    let image_gather_nu = module.declare_func_in_func(ids.image_gather_nu, func);
    let image_query_lod_nu = module.declare_func_in_func(ids.image_query_lod_nu, func);
    let image_fetch_nu = module.declare_func_in_func(ids.image_fetch_nu, func);
    let image_write_nu = module.declare_func_in_func(ids.image_write_nu, func);
    let atomic_u32 = module.declare_func_in_func(ids.atomic_u32, func);
    let atomic_u64 = module.declare_func_in_func(ids.atomic_u64, func);
    let image_texel_ptr = module.declare_func_in_func(ids.image_texel_ptr, func);
    let gs_emit_vertex = module.declare_func_in_func(ids.gs_emit_vertex, func);
    let gs_end_primitive = module.declare_func_in_func(ids.gs_end_primitive, func);
    let idot_accsat_64 = module.declare_func_in_func(ids.idot_accsat_64, func);
    let eval_wave_persp_varyings = module.declare_func_in_func(ids.eval_wave_persp_varyings, func);
    let rq_zero = module.declare_func_in_func(ids.rq_zero, func);
    let rq_init = module.declare_func_in_func(ids.rq_init, func);
    let rq_proceed = module.declare_func_in_func(ids.rq_proceed, func);
    let rq_terminate = module.declare_func_in_func(ids.rq_terminate, func);
    let rq_confirm = module.declare_func_in_func(ids.rq_confirm, func);
    let rq_generate = module.declare_func_in_func(ids.rq_generate, func);
    let rq_get = module.declare_func_in_func(ids.rq_get, func);
    #[cfg(feature = "workload-hist")]
    let hist_inline_sample = module.declare_func_in_func(ids.hist_inline_sample, func);
    #[cfg(feature = "workload-hist")]
    let hist_inline_img_op = module.declare_func_in_func(ids.hist_inline_img_op, func);
    let copy_memory_sized = module.declare_func_in_func(ids.copy_memory_sized, func);
    let read_clock = module.declare_func_in_func(ids.read_clock, func);
    let coopmat_muladd_f32 = module.declare_func_in_func(ids.coopmat_muladd_f32, func);
    let coopmat_muladd_f16_f32 = module.declare_func_in_func(ids.coopmat_muladd_f16_f32, func);
    let coopmat_muladd_f16_f16 = module.declare_func_in_func(ids.coopmat_muladd_f16_f16, func);
    let coopmat_muladd_i8_i32 = module.declare_func_in_func(ids.coopmat_muladd_i8_i32, func);
    let coopmat_load_store = module.declare_func_in_func(ids.coopmat_load_store, func);
    let coopmat_splat = module.declare_func_in_func(ids.coopmat_splat, func);
    let coopmat_masked_copy = module.declare_func_in_func(ids.coopmat_masked_copy, func);
    let coopmat_select = module.declare_func_in_func(ids.coopmat_select, func);
    let coopmat_ewise_unop = module.declare_func_in_func(ids.coopmat_ewise_unop, func);
    let coopmat_ewise_binop = module.declare_func_in_func(ids.coopmat_ewise_binop, func);
    #[cfg(feature = "hardened")]
    let hardened_check_bda = module.declare_func_in_func(ids.hardened_check_bda, func);
    #[cfg(feature = "hardened")]
    let hardened_check_as = module.declare_func_in_func(ids.hardened_check_as, func);
    #[cfg(feature = "hardened")]
    let hardened_load_db_buf = module.declare_func_in_func(ids.hardened_load_db_buf, func);
    #[cfg(feature = "hardened")]
    let hardened_load_db_as = module.declare_func_in_func(ids.hardened_load_db_as, func);
    let sample_2d_db = module.declare_func_in_func(ids.sample_2d_db, func);
    let sample_2d_nu_db = module.declare_func_in_func(ids.sample_2d_nu_db, func);
    let sample_wave_db = module.declare_func_in_func(ids.sample_wave_db, func);
    let image_gather_db = module.declare_func_in_func(ids.image_gather_db, func);
    let image_gather_nu_db = module.declare_func_in_func(ids.image_gather_nu_db, func);
    let image_query_lod_db = module.declare_func_in_func(ids.image_query_lod_db, func);
    let image_query_lod_nu_db = module.declare_func_in_func(ids.image_query_lod_nu_db, func);
    let image_query_size_db = module.declare_func_in_func(ids.image_query_size_db, func);
    let image_query_samples_db = module.declare_func_in_func(ids.image_query_samples_db, func);
    let image_fetch_db = module.declare_func_in_func(ids.image_fetch_db, func);
    let image_fetch_nu_db = module.declare_func_in_func(ids.image_fetch_nu_db, func);
    let image_write_db = module.declare_func_in_func(ids.image_write_db, func);
    let image_write_nu_db = module.declare_func_in_func(ids.image_write_nu_db, func);
    let image_texel_ptr_db = module.declare_func_in_func(ids.image_texel_ptr_db, func);
    let sample_2d_sig = func.import_signature(ids.sample_2d_sig.clone());
    let sample_wave_sig = func.import_signature(ids.sample_wave_sig.clone());
    let [
        zero_page,
        f16_table,
        empty_buf_page,
        empty_img_page,
        empty_samp_page,
        empty_buf_dir,
        empty_img_dir,
        empty_samp_dir,
    ] = [
        ids.zero_page,
        ids.f16_table,
        ids.empty_buf_page,
        ids.empty_img_page,
        ids.empty_samp_page,
        ids.empty_buf_dir,
        ids.empty_img_dir,
        ids.empty_samp_dir,
    ]
    .map(|id| {
        let data = module.declare_data_in_func(id, func);
        // By its full address, as the constant pools: the code may lie more than 2 GiB away.
        if let GlobalValueData::Symbol { colocated, .. } = &mut func.global_values[data] {
            *colocated = false;
        }
        data
    });

    let resolved_quad_sample_sig = func.import_signature(ids.resolved_quad_sample_sig.clone());
    MathHelperRefs {
        zero_page,
        f16_table,
        empty_buf_page,
        empty_img_page,
        empty_samp_page,
        empty_buf_dir,
        empty_img_dir,
        empty_samp_dir,
        unary,
        binary,
        frexp_exp,
        ldexp,
        sample_2d,
        sample_2d_shared,
        sample_2d_planned,
        sample_2d_uniform_dyn,
        resolve_quad_sampler,
        resolve_quad_sampler_db,
        image_fetch,
        image_write,
        image_query_size,
        image_query_samples,
        image_gather,
        image_query_lod,
        sample_2d_nu,
        image_gather_nu,
        image_query_lod_nu,
        image_fetch_nu,
        image_write_nu,
        atomic_u32,
        atomic_u64,
        image_texel_ptr,
        gs_emit_vertex,
        gs_end_primitive,
        idot_accsat_64,
        eval_wave_persp_varyings,
        rq_zero,
        rq_init,
        rq_proceed,
        rq_terminate,
        rq_confirm,
        rq_generate,
        rq_get,
        copy_memory_sized,
        read_clock,
        coopmat_muladd_f32,
        coopmat_muladd_f16_f32,
        coopmat_muladd_f16_f16,
        coopmat_muladd_i8_i32,
        coopmat_load_store,
        coopmat_splat,
        coopmat_masked_copy,
        coopmat_select,
        coopmat_ewise_unop,
        coopmat_ewise_binop,
        #[cfg(feature = "workload-hist")]
        hist_inline_sample,
        #[cfg(feature = "workload-hist")]
        hist_inline_img_op,
        #[cfg(feature = "hardened")]
        hardened_check_bda,
        #[cfg(feature = "hardened")]
        hardened_check_as,
        #[cfg(feature = "hardened")]
        hardened_load_db_buf,
        #[cfg(feature = "hardened")]
        hardened_load_db_as,
        sample_2d_db,
        sample_2d_nu_db,
        sample_wave_db,
        image_gather_db,
        image_gather_nu_db,
        image_query_lod_db,
        image_query_lod_nu_db,
        image_query_size_db,
        image_query_samples_db,
        image_fetch_db,
        image_fetch_nu_db,
        image_write_db,
        image_write_nu_db,
        image_texel_ptr_db,
        sample_2d_sig,
        sample_wave_sig,
        resolved_quad_sample_sig,
    }
}
