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

//! `VROOOM_CODE_ID`: a hash of everything compiled shader code depends on (this compiler, the
//! structures its code reads and the Cranelift version), so saved code never outlives the build
//! that made it (`code_cache.rs`).

use std::hash::Hasher;
use std::path::{Path, PathBuf};

#[allow(deprecated)]
fn main() {
    let mut files = vec![PathBuf::from("../../Cargo.lock")];
    for dir in ["src", "../vrooom-spirv/src", "../vrooom-rast/src", "../vrooom-sched/src"] {
        sources(Path::new(dir), &mut files);
    }
    files.sort();
    // SipHasher: fixed keys, unlike `RandomState`, and stable across Rust versions.
    let mut hash = std::hash::SipHasher::new();
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
        hash.write(file.to_string_lossy().as_bytes());
        hash.write(&std::fs::read(&file).unwrap_or_default());
    }
    println!("cargo:rustc-env=VROOOM_CODE_ID={:016x}", hash.finish());
}

fn sources(dir: &Path, files: &mut Vec<PathBuf>) {
    println!("cargo:rerun-if-changed={}", dir.display());
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            sources(&path, files);
        } else if path.extension().is_some_and(|e| e == "rs") {
            files.push(path);
        }
    }
}
