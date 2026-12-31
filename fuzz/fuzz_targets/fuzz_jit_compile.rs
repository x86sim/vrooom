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

#![no_main]

use std::collections::HashMap;
use std::sync::{Arc, Once, OnceLock};

use libfuzzer_sys::{fuzz_mutator, fuzz_target, fuzzer_mutate};
use vrooom_jit::compiler::{
    compile_compute_shader_in_arena_with_db, compile_compute_shader_with_subgroup_size,
    compile_fragment_shader_in_arena_with_db, compile_fragment_shader_with_spec,
    compile_geometry_shader_in_arena_with_db, compile_geometry_shader_with_spec,
    compile_vertex_shader_in_arena_with_db, compile_vertex_shader_with_spec, CompileError,
};
use vrooom_jit::{
    DbBindingDesc, DbPipelineLayoutDesc, DbSetLayoutDesc, JitArenaPool, DB_DESC_SIZE_AS,
    DB_DESC_SIZE_BUFFER, DB_DESC_SIZE_COMBINED, DB_DESC_SIZE_IMAGE, DB_DESC_SIZE_SAMPLER,
};
use vrooom_spirv::{ExecutionModel, SpirvModule, SPIRV_MAGIC};

static INIT_ENV: Once = Once::new();
static FUZZ_DB_ARENA: OnceLock<Arc<JitArenaPool>> = OnceLock::new();

/// Build a deterministic `VK_EXT_descriptor_buffer` layout from SPIR-V module variables + seed
/// tag so `fuzz_jit_compile` exercises `descriptor_buffer_mode = true` (buffers, inline UBOs,
/// images, samplers, combined image+samplers, acceleration structures, push descriptors, and
/// embedded immutable samplers) alongside standard descriptor-set lowering.
fn build_fuzz_db_layout(tag: u32) -> DbPipelineLayoutDesc {
    let mut layout = DbPipelineLayoutDesc::default();
    let strides = [
        DB_DESC_SIZE_BUFFER as u32,
        DB_DESC_SIZE_IMAGE as u32,
        DB_DESC_SIZE_SAMPLER as u32,
        DB_DESC_SIZE_COMBINED as u32,
        DB_DESC_SIZE_AS as u32,
    ];
    let mut bindings = Vec::with_capacity(8);
    let mut off = 0u64;
    for b in 0..8u32 {
        let kind = ((tag.wrapping_shr(b * 3)) ^ b) % 6;
        let is_inline = kind == 5;
        let stride = if is_inline {
            0
        } else {
            strides[(kind as usize) % strides.len()]
        };
        let count = if is_inline { 64 } else { 4 };
        bindings.push(DbBindingDesc {
            vk_binding: b,
            byte_offset: off,
            stride,
            count,
            is_inline_ubo: is_inline,
            is_combined: kind == 3,
            is_accel_struct: kind == 4,
            has_imm_samplers: kind == 2 && (tag & 0x100) != 0,
            imm_sampler_base: 0,
        });
        off = off.saturating_add(if is_inline {
            64
        } else {
            (stride as u64) * (count as u64)
        });
        off = (off + 63) & !63;
    }
    layout.sets[0] = Some(DbSetLayoutDesc {
        is_push_descriptor: (tag & 0x200) != 0,
        is_embedded_samplers: false,
        bindings,
    });
    layout.sets[1] = Some(DbSetLayoutDesc {
        is_push_descriptor: false,
        is_embedded_samplers: true,
        bindings: vec![DbBindingDesc {
            vk_binding: 0,
            byte_offset: 0,
            stride: 0,
            count: 2,
            is_inline_ubo: false,
            is_combined: false,
            is_accel_struct: false,
            has_imm_samplers: true,
            imm_sampler_base: 0,
        }],
    });
    layout
}

/// Surface Cranelift IR verifier failures as fuzzer crashes instead of silently
/// swallowing them when `VROOOM_VERIFY_IR=1` is enabled.
fn check_compile_res<T>(res: Result<T, CompileError>) {
    if let Err(CompileError::Cranelift(msg)) = res {
        if msg.contains("Verifier") {
            panic!("Cranelift IR verifier failure: {msg}");
        }
    }
}

// Word-aligned mutator that preserves the 5-word SPIR-V header magic when mutating raw `.spv`
// inputs so libFuzzer spends its budget deep inside SPIR-V lowering and Cranelift IR verification.
fuzz_mutator!(|data: &mut [u8], size: usize, max_size: usize, seed: u32| {
    let mut new_size = fuzzer_mutate(data, size, max_size);
    if new_size >= 20 && (seed & 0x3) != 0 {
        new_size &= !3usize;
        if new_size >= 20 {
            data[0..4].copy_from_slice(&SPIRV_MAGIC.to_le_bytes());
            // Keep version in a sane 1.0..=1.6 range and schema = 0.
            data[4] = 0;
            data[5] = (seed as u8) % 7;
            data[6] = 1;
            data[7] = 0;
            data[16..20].copy_from_slice(&0u32.to_le_bytes());
        }
    }
    new_size
});

fuzz_target!(|data: &[u8]| {
    // SAFETY/PRECONDITION: libFuzzer invokes `LLVMFuzzerTestOneInput` on a single main
    // thread prior to worker forks; `Once::call_once` sets `VROOOM_VERIFY_IR` once
    // before any JIT compilation or worker threads are spawned.
    INIT_ENV.call_once(|| {
        std::env::set_var("VROOOM_VERIFY_IR", "1");
    });

    if data.len() < 20 || data.len() > 16 * 1024 {
        return;
    }

    let n_words = data.len() / 4;
    if n_words < 5 {
        return;
    }
    let mut words = Vec::with_capacity(n_words);
    for chunk in data.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    if words[0] != SPIRV_MAGIC {
        return;
    }

    let Ok(module) = SpirvModule::from_words(&words) else {
        return;
    };
    if module.validate_for_jit().is_err() {
        return;
    }

    // Derive deterministic specialization overrides + subgroup size from module header/words.
    let mut spec = HashMap::new();
    let tag = words.get(2).copied().unwrap_or(0);
    if (tag & 1) != 0 {
        spec.insert(0u32, ((tag >> 1) & 0x7) as u64);
    }
    let sg_sizes = [4u32, 8, 16, 32, 64];
    let sg_size = sg_sizes[((tag >> 4) as usize) % sg_sizes.len()];

    // Compile every declared entry point across all 4 supported stages (alternating standard
    // descriptor tables and `VK_EXT_descriptor_buffer` `descriptor_buffer_mode = true`), plus
    // try mismatched stage compilation on the first entry point to stress cross-stage guards.
    let use_db = (tag & 0x80) != 0;
    let db_layout = use_db.then(|| build_fuzz_db_layout(tag));
    let arena = FUZZ_DB_ARENA.get_or_init(JitArenaPool::new);
    for ep in module.entry_points.iter().take(2) {
        match ep.model {
            ExecutionModel::GLCompute => {
                if let Some(ref dl) = db_layout {
                    check_compile_res(compile_compute_shader_in_arena_with_db(
                        arena,
                        &words,
                        &ep.name,
                        &spec,
                        &[],
                        sg_size,
                        Some(dl),
                    ));
                } else {
                    check_compile_res(compile_compute_shader_with_subgroup_size(
                        &words,
                        &ep.name,
                        &spec,
                        &[],
                        sg_size,
                    ));
                }
            }
            ExecutionModel::Vertex => {
                if let Some(ref dl) = db_layout {
                    check_compile_res(compile_vertex_shader_in_arena_with_db(
                        arena,
                        &words,
                        &ep.name,
                        &spec,
                        &[],
                        Some(dl),
                    ));
                } else {
                    check_compile_res(compile_vertex_shader_with_spec(&words, &ep.name, &spec));
                }
            }
            ExecutionModel::Geometry => {
                if let Some(ref dl) = db_layout {
                    check_compile_res(compile_geometry_shader_in_arena_with_db(
                        arena,
                        &words,
                        &ep.name,
                        &spec,
                        &[],
                        Some(dl),
                    ));
                } else {
                    check_compile_res(compile_geometry_shader_with_spec(&words, &ep.name, &spec));
                }
            }
            ExecutionModel::Fragment => {
                if let Some(ref dl) = db_layout {
                    check_compile_res(compile_fragment_shader_in_arena_with_db(
                        arena,
                        &words,
                        &ep.name,
                        &spec,
                        &[],
                        Some(dl),
                    ));
                } else {
                    check_compile_res(compile_fragment_shader_with_spec(&words, &ep.name, &spec));
                }
            }
            _ => {}
        }
    }

    if let Some(ep) = module.entry_points.first() {
        if ep.model != ExecutionModel::GLCompute {
            // Probe cross-stage isolation (expected to fail cleanly, never panic or miscompile).
            check_compile_res(compile_compute_shader_with_subgroup_size(
                &words,
                &ep.name,
                &spec,
                &[],
                4,
            ));
        }
    }
});
