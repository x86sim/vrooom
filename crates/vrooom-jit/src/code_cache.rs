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

//! Compiled shaders as bytes, for `VkPipelineCache` data: machine code, constant pools, relocations
//! and the metadata a compile returns. Loading one patches addresses instead of compiling.
//!
//! The bytes are trusted no further than the application that hands them back: a checksum rejects
//! damage, and `code_id` rejects code of another build, CPU or option.

use crate::compiler::Input;
use crate::jit_arena::{cached_native_isa, Sha256};
use cranelift_codegen::binemit::Reloc;
use cranelift_module::{ModuleReloc, ModuleRelocTarget};
use std::sync::{Arc, OnceLock};

const MAGIC: &[u8; 8] = b"VRMCODE1";

/// Bytes to values, in the order `Blob::put` wrote them. Every read is bounds checked.
pub(crate) struct Reader<'a>(pub(crate) &'a [u8]);

impl<'a> Reader<'a> {
    pub(crate) fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }
}

pub(crate) trait Blob: Sized {
    fn put(&self, out: &mut Vec<u8>);
    fn get(r: &mut Reader) -> Option<Self>;
}

macro_rules! blob_int {
    ($($t:ty),*) => {$(
        impl Blob for $t {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn get(r: &mut Reader) -> Option<Self> {
                Some(<$t>::from_le_bytes(r.take(core::mem::size_of::<$t>())?.try_into().ok()?))
            }
        }
    )*};
}
blob_int!(u8, u16, u32, u64, u128, i64, f32);

impl Blob for usize {
    fn put(&self, out: &mut Vec<u8>) {
        (*self as u64).put(out);
    }
    fn get(r: &mut Reader) -> Option<Self> {
        u64::get(r)?.try_into().ok()
    }
}

impl Blob for bool {
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
    fn get(r: &mut Reader) -> Option<Self> {
        Some(u8::get(r)? != 0)
    }
}

impl<T: Blob + Copy + Default, const N: usize> Blob for [T; N] {
    fn put(&self, out: &mut Vec<u8>) {
        self.iter().for_each(|v| v.put(out));
    }
    fn get(r: &mut Reader) -> Option<Self> {
        let mut a = [T::default(); N];
        for v in &mut a {
            *v = T::get(r)?;
        }
        Some(a)
    }
}

impl<T: Blob> Blob for Vec<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.len().put(out);
        self.iter().for_each(|v| v.put(out));
    }
    fn get(r: &mut Reader) -> Option<Self> {
        let n = usize::get(r)?;
        // Every element takes a byte at least, so a wrong length ends here, not in an allocation.
        (n <= r.0.len()).then(|| (0..n).map(|_| T::get(r)).collect())?
    }
}

impl<T: Blob> Blob for Option<T> {
    fn put(&self, out: &mut Vec<u8>) {
        self.is_some().put(out);
        self.iter().for_each(|v| v.put(out));
    }
    fn get(r: &mut Reader) -> Option<Self> {
        Some(if bool::get(r)? { Some(T::get(r)?) } else { None })
    }
}

/// The fields of a plain struct, in order.
macro_rules! blob_struct {
    ($t:ty { $($f:ident),* $(,)? }) => {
        impl $crate::code_cache::Blob for $t {
            fn put(&self, out: &mut Vec<u8>) {
                $(self.$f.put(out);)*
            }
            fn get(r: &mut $crate::code_cache::Reader) -> Option<Self> {
                Some(Self { $($f: $crate::code_cache::Blob::get(r)?),* })
            }
        }
    };
}
pub(crate) use blob_struct;

/// The relocations shader code uses, by their index here. Code with another is not saved.
const RELOCS: [Reloc; 8] = [
    Reloc::Abs8,
    Reloc::X86PCRel4,
    Reloc::X86CallPCRel4,
    Reloc::X86CallPLTRel4,
    Reloc::X86GOTPCRel4,
    Reloc::Arm64Call,
    Reloc::Aarch64AdrGotPage21,
    Reloc::Aarch64Ld64GotLo12Nc,
];

/// An address to patch: `namespace` and `index` name a function or data object by the order it was
/// declared in, which is the same when the code is loaded.
struct SavedReloc {
    offset: u32,
    kind: u8,
    namespace: u32,
    index: u32,
    addend: i64,
}
blob_struct!(SavedReloc { offset, kind, namespace, index, addend });

/// One compiled function and the constant pools declared for it, in order.
#[derive(Default)]
pub(crate) struct SavedFunction {
    pub(crate) pools: Vec<Vec<u8>>,
    pub(crate) align: u64,
    pub(crate) code: Vec<u8>,
    relocs: Vec<SavedReloc>,
}
blob_struct!(SavedFunction { pools, align, code, relocs });

impl SavedFunction {
    /// None: a relocation that can't be saved.
    pub(crate) fn set_code(&mut self, align: u64, code: &[u8], relocs: &[ModuleReloc]) -> Option<()> {
        self.relocs = relocs
            .iter()
            .map(|r| {
                let ModuleRelocTarget::User { namespace, index } = r.name else {
                    return None;
                };
                Some(SavedReloc {
                    offset: r.offset,
                    kind: RELOCS.iter().position(|&k| k == r.kind)? as u8,
                    namespace,
                    index,
                    addend: r.addend,
                })
            })
            .collect::<Option<_>>()?;
        self.align = align;
        self.code = code.to_vec();
        Some(())
    }

    pub(crate) fn module_relocs(&self) -> Option<Vec<ModuleReloc>> {
        self.relocs
            .iter()
            .map(|r| {
                let kind = *RELOCS.get(r.kind as usize)?;
                let size = if kind == Reloc::Abs8 { 8 } else { 4 };
                (r.offset as usize + size <= self.code.len()).then_some(ModuleReloc {
                    offset: r.offset,
                    kind,
                    name: ModuleRelocTarget::user(r.namespace, r.index),
                    addend: r.addend,
                })
            })
            .collect()
    }
}

/// What saved code belongs to: this build of the compiler, its options and the CPU's features.
fn code_id() -> Option<[u8; 32]> {
    static ID: OnceLock<Option<[u8; 32]>> = OnceLock::new();
    *ID.get_or_init(|| {
        // Set by build.rs; a build without it (Android's Soong) saves no code.
        let build = option_env!("VROOOM_CODE_ID")?;
        let isa = cached_native_isa("speed").ok()?;
        let mut h = Sha256::new();
        h.update(build.as_bytes());
        h.update(isa.triple().to_string().as_bytes());
        h.update(isa.flags().to_string().as_bytes());
        for flag in isa.isa_flags() {
            h.update(flag.to_string().as_bytes());
        }
        #[cfg(target_arch = "x86_64")]
        h.update_u8(u8::from(crate::texture::has_avx2_fma_f16c()));
        h.update_u8(u8::from(crate::texture::kill_tex_enabled()));
        h.update_u8(u8::from(cfg!(feature = "workload-hist")));
        Some(h.finalize())
    })
}

/// The versions of a shader with settings built in (vrooom-icd's `fs_versions`), as saved beside code.
pub struct Saved {
    pub inputs: Vec<Input>,
    pub versions: Vec<SavedVersion>,
}
blob_struct!(Saved { inputs, versions });

pub struct SavedVersion {
    /// Its code's key.
    pub code: [u8; 32],
    /// By input, the values it was compiled for.
    pub values: Vec<Option<u64>>,
    /// The inputs whose values a draw has to have.
    pub expects: Vec<usize>,
}
blob_struct!(SavedVersion { code, values, expects });

impl Blob for Input {
    fn put(&self, out: &mut Vec<u8>) {
        let (pointer, delta, len) = match *self {
            Self::Push { offset, len } => (None, offset as u64, len),
            Self::Memory { pointer, delta, len } => (Some(pointer), delta, len),
        };
        pointer.put(out);
        delta.put(out);
        len.put(out);
    }
    fn get(r: &mut Reader) -> Option<Self> {
        let (pointer, delta, len) = (Option::<u32>::get(r)?, u64::get(r)?, u32::get(r)?);
        if !matches!(len, 1 | 2 | 4 | 8) {
            return None;
        }
        Some(match pointer {
            None => Self::Push { offset: delta.try_into().ok()?, len },
            Some(pointer) => Self::Memory { pointer, delta, len },
        })
    }
}

impl Saved {
    pub fn pack(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.put(&mut out);
        out
    }

    pub fn unpack(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader(bytes);
        Self::get(&mut r).filter(|_| r.0.is_empty())
    }
}

/// A shader's content hash (`hash_shader_content`) and its saved code.
pub type SavedShader = ([u8; 32], Arc<[u8]>);

/// How many bytes `pack_shaders` returns, without making them.
pub fn packed_len(shaders: &[SavedShader]) -> usize {
    if shaders.is_empty() || code_id().is_none() {
        return 0;
    }
    MAGIC.len() + 64 + shaders.iter().map(|(_, code)| 40 + code.len()).sum::<usize>()
}

/// The bytes of an application's pipeline cache for `shaders`.
pub fn pack_shaders(shaders: &[SavedShader]) -> Vec<u8> {
    let Some(id) = code_id().filter(|_| !shaders.is_empty()) else {
        return Vec::new();
    };
    let mut body = Vec::with_capacity(packed_len(shaders));
    for (hash, code) in shaders {
        hash.put(&mut body);
        code.len().put(&mut body);
        body.extend_from_slice(code);
    }
    let mut out = MAGIC.to_vec();
    id.put(&mut out);
    checksum(&body).put(&mut out);
    out.append(&mut body);
    out
}

/// The shaders `pack_shaders` wrote, or none where the bytes are damaged or not of this build and
/// CPU.
pub fn unpack_shaders(bytes: &[u8]) -> Vec<SavedShader> {
    let mut r = Reader(bytes);
    let mut read = || {
        let ours = r.take(MAGIC.len())? == MAGIC && <[u8; 32]>::get(&mut r)? == code_id()?;
        if !ours || <[u8; 32]>::get(&mut r)? != checksum(r.0) {
            return None;
        }
        let mut shaders = Vec::new();
        while !r.0.is_empty() {
            let hash = Blob::get(&mut r)?;
            let len = usize::get(&mut r)?;
            shaders.push((hash, Arc::from(r.take(len)?)));
        }
        Some(shaders)
    };
    read().unwrap_or_default()
}

fn checksum(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_versions_read_back() {
        let inputs = vec![
            Input::Push { offset: 8, len: 4 },
            Input::Memory { pointer: 16, delta: 1 << 31, len: 2 },
        ];
        let version =
            SavedVersion { code: [7; 32], values: vec![Some(1), None], expects: vec![0] };
        let bytes = Saved { inputs: inputs.clone(), versions: vec![version] }.pack();
        let back = Saved::unpack(&bytes).unwrap();
        assert_eq!(back.inputs, inputs);
        assert_eq!(back.versions[0].values, [Some(1), None]);
        assert_eq!((back.versions[0].code, &back.versions[0].expects[..]), ([7; 32], &[0][..]));
        for n in 0..bytes.len() {
            assert!(Saved::unpack(&bytes[..n]).is_none());
        }
    }
}
