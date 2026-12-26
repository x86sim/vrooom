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

//! Compile-time and peak-memory benchmark over SPIR-V files.
//! `spvbench [--passes] FILE.{vert,frag,comp}.spv...`: one line per file (entry point "main"): the
//! compile, then the same shader from its saved code.
use cranelift_codegen::timing;
use std::collections::HashMap;
use std::time::Instant;
use vrooom_jit::*;

fn peak_mb() -> i64 {
    let mut r: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut r) };
    r.ru_maxrss as i64 / 1024
}

fn main() {
    let mut passes = false;
    let none: HashMap<u32, u64> = HashMap::new();
    for path in std::env::args().skip(1) {
        if path == "--passes" {
            passes = true;
            continue;
        }
        let bytes = std::fs::read(&path).expect("read");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let compile = |arena: &std::sync::Arc<JitArenaPool>| {
            if path.ends_with(".vert.spv") {
                compile_vertex_shader_in_arena(arena, &words, "main", &none, &[]).map(|s| s.code_hash)
            } else if path.ends_with(".frag.spv") {
                compile_fragment_shader_in_arena(arena, &words, "main", &none, &[]).map(|s| s.code_hash)
            } else {
                compile_compute_shader_in_arena(arena, &words, "main", &none, &[], 4).map(|s| s.code_hash)
            }
        };
        let arena = JitArenaPool::new();
        let t = Instant::now();
        let r = compile(&arena);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let name = path.rsplit('/').next().unwrap();
        let saved = r.as_ref().ok().and_then(|hash| Some((*hash, arena.saved_code(hash)?)));
        let loaded = saved.map(|(hash, code)| {
            let arena = JitArenaPool::new();
            let bytes = code.len();
            arena.save_code(hash, code);
            let t = Instant::now();
            compile(&arena).unwrap();
            format!("{:7.1} ms from {} KB saved", t.elapsed().as_secs_f64() * 1e3, bytes / 1024)
        });
        let loaded = loaded.unwrap_or_else(|| format!("not saved {:?}", r.err()));
        println!("{ms:9.1} ms  peak {:6} MB  {name}  {loaded}", peak_mb());
        let times = timing::take_current();
        if passes {
            println!("{times}");
        }
    }
}
