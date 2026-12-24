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

//! Versions of large fragment shaders with their settings built in.
//!
//! A shader that draws everything reads what to do from buffers: switches, weights, sizes. Where many
//! draws bring the same values, a version compiled for them leaves out the branches they rule out.
//! The command thread, which prepares each draw once the writes before it are done, reads the values
//! (`FsVersions::pick`) and takes a version only if every value it was compiled for is there. Versions
//! are made on a thread of their own from draws that found none; no draw waits for one. They are kept
//! with the code in a `VkPipelineCache`, so the next run has them from its first draw.
//!
//! `VROOOM_FS_VERSIONS=0` turns it off.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, LazyLock, Mutex, OnceLock, RwLock, Weak};
use crate::device::DeviceMemoryState;
use vrooom_jit::{CompiledFragmentShader, FragmentSource, Input, JitArenaPool};
use vrooom_jit::{sha256_tagged, Saved, SavedVersion};
use vrooom_sched::SlotPool;

/// SPIR-V words from which a shader is worth it: versions of smaller ones ran about as fast.
const MIN_WORDS: usize = 3000;
/// iOS's interface shader is taken 50 ways while a phone starts, the same ones each time.
const MAX_VERSIONS: usize = 64;
/// Draws without a version before the first attempt at some, and how many are kept to look at. Each
/// attempt waits for four times as many as the one before: a shader whose settings never repeat costs
/// little.
const FIRST: u64 = 4;
const SAMPLES: usize = 128;
/// A version no draw took for this many draws of its shader makes room for a new one.
const STALE: u64 = 1000;

/// The values of a shader's inputs in one draw. None: not readable.
type Values = Vec<Option<u64>>;

struct Version {
    /// By index into the inputs, the values it is compiled for, with those its code didn't use.
    values: Values,
    /// Those a draw has to have.
    expects: Vec<(usize, u64)>,
    shader: Arc<CompiledFragmentShader>,
    last_used: AtomicU64,
}

impl Version {
    fn fits(&self, values: &Values) -> bool {
        self.expects.iter().all(|&(i, v)| values[i] == Some(v))
    }
}

#[derive(Default)]
struct Watch {
    samples: Vec<Values>,
    /// Draws without a version since the last attempt, and how many attempts there were.
    missed: u64,
    attempts: u32,
    busy: bool,
}

pub struct FsVersions {
    source: FragmentSource,
    arena: Arc<JitArenaPool>,
    /// The shader's `code_hash`.
    shader: [u8; 32],
    inputs: OnceLock<Vec<Input>>,
    versions: RwLock<Vec<Version>>,
    watch: Mutex<Watch>,
    draws: AtomicU64,
}

type Job = Box<dyn FnOnce() + Send>;

/// The thread that compiles: at the lowest priority, so that it takes no time from drawing.
static COMPILER: LazyLock<Option<Mutex<mpsc::Sender<Job>>>> = LazyLock::new(|| {
    let (tx, rx) = mpsc::channel::<Job>();
    let run = move || {
        #[cfg(target_os = "linux")]
        unsafe {
            let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
            libc::setpriority(libc::PRIO_PROCESS, tid, 19);
        }
        rx.iter().for_each(|job| job());
    };
    let started = std::thread::Builder::new().name("vrooom-versions".into()).spawn(run);
    started.ok().map(|_| Mutex::new(tx))
});

fn enabled() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var("VROOOM_FS_VERSIONS").map_or(true, |v| v != "0"));
    *ON
}

/// 0, 1, 1.0, and pairs of halves of these: the values of switches and unused weights.
fn is_switch(v: u64) -> bool {
    let half = |h: u64| h == 0 || h == 0x3C00;
    matches!(v, 0 | 1 | 0x3F80_0000) || v >> 32 == 0 && half(v & 0xFFFF) && half(v >> 16)
}

impl FsVersions {
    /// The versions of a shader, which its pipelines share. None: not one that gains.
    pub fn of(
        arena: &Arc<JitArenaPool>,
        shader: &CompiledFragmentShader,
        words: &[u32],
        entry: &str,
        spec: &[(u32, u64)],
        remap: &[(u32, u32, u32)],
    ) -> Option<Arc<Self>> {
        // What a shader that writes memory reads can change under it.
        if words.len() < MIN_WORDS || shader.has_mem_writes || !enabled() {
            return None;
        }
        static ALL: LazyLock<Mutex<HashMap<(usize, [u8; 32]), Weak<FsVersions>>>> =
            LazyLock::new(Default::default);
        let mut all = ALL.lock().unwrap();
        let key = (Arc::as_ptr(arena) as usize, shader.code_hash);
        if let Some(known) = all.get(&key).and_then(Weak::upgrade) {
            return Some(known);
        }
        all.retain(|_, v| v.strong_count() > 0);
        let new = Arc::new(Self {
            source: FragmentSource {
                words: words.to_vec(),
                entry_point: entry.to_string(),
                spec_overrides: spec.iter().copied().collect(),
                binding_remap: remap.to_vec(),
            },
            arena: Arc::clone(arena),
            shader: shader.code_hash,
            inputs: OnceLock::new(),
            versions: RwLock::new(Vec::new()),
            watch: Mutex::new(Watch::default()),
            draws: AtomicU64::new(0),
        });
        all.insert(key, Arc::downgrade(&new));
        if arena.saved_code(&Self::saved_key(&new.shader)).is_some() {
            new.start(|v| {
                v.load();
            });
        }
        Some(new)
    }

    /// The version for a draw with these push constants. `readable` says whether an address range is
    /// device memory: an input of a branch the draw doesn't take may point anywhere.
    pub fn pick(
        self: &Arc<Self>,
        push: &[u8],
        readable: impl FnMut(u64, usize) -> bool,
    ) -> Option<Arc<CompiledFragmentShader>> {
        let draw = self.draws.fetch_add(1, Ordering::Relaxed);
        let Some(inputs) = self.inputs.get() else {
            self.start(|v| {
                if v.inputs.get().is_none() && v.load().is_none() {
                    let _ = v.inputs.set(v.source.inputs(&v.arena).unwrap_or_default());
                }
            });
            return None;
        };
        if inputs.is_empty() {
            return None;
        }
        let values = read(inputs, push, readable);
        for version in self.versions.read().unwrap().iter() {
            if version.fits(&values) {
                version.last_used.store(draw, Ordering::Relaxed);
                return Some(Arc::clone(&version.shader));
            }
        }
        self.missed(values);
        None
    }

    /// Runs `work` on the compiling thread, one at a time for a shader.
    fn start(self: &Arc<Self>, work: impl FnOnce(&Self) + Send + 'static) {
        let mut watch = self.watch.lock().unwrap();
        let Some(compiler) = COMPILER.as_ref().filter(|_| !watch.busy) else { return };
        watch.busy = true;
        let this = Arc::clone(self);
        let job = Box::new(move || {
            work(&this);
            this.watch.lock().unwrap().busy = false;
        });
        let _ = compiler.lock().unwrap().send(job);
    }

    fn missed(self: &Arc<Self>, values: Values) {
        let mut watch = self.watch.lock().unwrap();
        watch.missed += 1;
        if watch.samples.len() == SAMPLES {
            watch.samples.remove(0);
        }
        watch.samples.push(values);
        if watch.busy || watch.missed < FIRST << (2 * watch.attempts.min(5)) {
            return;
        }
        watch.missed = 0;
        watch.attempts += 1;
        let samples = std::mem::take(&mut watch.samples);
        drop(watch);
        self.start(move |v| v.add_versions(samples));
    }

    /// Versions for these draws, one for each way they take through the shader. A way taken once is
    /// worth it too: the next run takes it again.
    fn add_versions(&self, mut samples: Vec<Values>) {
        let versions = self.versions.read().unwrap();
        samples.retain(|s| !versions.iter().any(|v| v.fits(s)));
        drop(versions);
        while let Some(last) = samples.last().cloned() {
            let Some(decides) = self.add_version(&last, &samples) else { return };
            samples.retain(|s| decides.iter().any(|&i| s[i] != last[i]));
        }
    }

    /// A version for the draws among `samples` that take the same way as `last`: with what decides its
    /// branches, and the switches those draws share if there are several. Other values stay loads.
    /// Returns the inputs that decide.
    fn add_version(&self, last: &Values, samples: &[Values]) -> Option<Vec<usize>> {
        let inputs = self.inputs.get()?;
        let used = self.source.used_inputs(&self.arena, inputs, last)?;
        let decides: Vec<usize> = used.iter().filter(|u| u.1).map(|u| u.0).collect();
        let alike: Vec<&Values> =
            samples.iter().filter(|s| decides.iter().all(|&i| s[i] == last[i])).collect();
        let build_in = |i: usize| {
            let v = last[i]?;
            let shared = || alike.len() > 1 && is_switch(v) && alike.iter().all(|s| s[i] == Some(v));
            (decides.contains(&i) || shared()).then_some(v)
        };
        let values: Values = (0..last.len()).map(build_in).collect();
        let (shader, used) = self.source.version(&self.arena, inputs, &values).ok()?;
        let expects: Vec<_> = used.iter().filter_map(|&i| Some((i, values[i]?))).collect();
        if expects.is_empty() {
            return None;
        }
        let draw = self.draws.load(Ordering::Relaxed);
        let mut versions = self.versions.write().unwrap();
        if versions.len() == MAX_VERSIONS {
            let used = |i: usize| versions[i].last_used.load(Ordering::Relaxed);
            let oldest = (0..MAX_VERSIONS).min_by_key(|&i| used(i))?;
            if draw.saturating_sub(used(oldest)) <= STALE {
                return None;
            }
            versions.remove(oldest);
        }
        let last_used = AtomicU64::new(draw);
        versions.push(Version { values, expects, shader: Arc::new(shader), last_used });
        self.save(&versions);
        Some(decides)
    }

    /// The key of the saved versions of the shader with this key.
    fn saved_key(shader: &[u8; 32]) -> [u8; 32] {
        sha256_tagged(b"VROOOM-FS-VERSIONS", shader)
    }

    /// What a pipeline cache keeps for a shader besides its code: its versions, and their code.
    pub fn saved(arena: &JitArenaPool, shader: &[u8; 32]) -> Vec<[u8; 32]> {
        let key = Self::saved_key(shader);
        let Some(saved) = arena.saved_code(&key) else { return Vec::new() };
        let codes = Saved::unpack(&saved).map_or(Vec::new(), |s| s.versions);
        std::iter::once(key).chain(codes.into_iter().map(|v| v.code)).collect()
    }

    fn save(&self, versions: &[Version]) {
        let Some(inputs) = self.inputs.get() else { return };
        let versions = versions.iter().map(|v| SavedVersion {
            code: v.shader.code_hash,
            values: v.values.clone(),
            expects: v.expects.iter().map(|e| e.0).collect(),
        });
        let saved = Saved { inputs: inputs.clone(), versions: versions.collect() };
        self.arena.replace_code(Self::saved_key(&self.shader), saved.pack().into());
    }

    /// The versions an earlier run saved.
    fn load(&self) -> Option<()> {
        let saved = Saved::unpack(&self.arena.saved_code(&Self::saved_key(&self.shader))?)?;
        let mut versions = Vec::new();
        for v in saved.versions {
            if v.values.len() != saved.inputs.len() {
                continue;
            }
            let expects = v.expects.iter().map(|&i| Some((i, (*v.values.get(i)?)?)));
            let Some(expects) = expects.collect::<Option<Vec<_>>>() else { continue };
            let shader = self.source.saved_version(&self.arena, &saved.inputs, &v.values);
            let Some(shader) = shader else { continue };
            versions.push(Version {
                values: v.values,
                expects,
                shader: Arc::new(shader),
                last_used: AtomicU64::new(0),
            });
        }
        *self.versions.write().unwrap() = versions;
        self.inputs.set(saved.inputs).ok()
    }
}

/// The address ranges of the device's memory, sorted.
#[derive(Default)]
pub struct DeviceMemory {
    ranges: Vec<(u64, u64)>,
    changes: Option<u64>,
}

impl DeviceMemory {
    pub fn refresh<const N: usize>(&mut self, memories: &Mutex<SlotPool<DeviceMemoryState, N>>) {
        let memories = memories.lock().unwrap();
        if self.changes == Some(memories.changes()) {
            return;
        }
        self.changes = Some(memories.changes());
        self.ranges.clear();
        self.ranges.extend(memories.live_values().map(|m| (m.ptr as u64, m.ptr as u64 + m.size as u64)));
        self.ranges.sort_unstable();
    }

    pub fn holds(&self, at: u64, len: usize) -> bool {
        let i = self.ranges.partition_point(|r| r.0 <= at);
        // Imported host pages may lie inside another range: the nearest few that start before it.
        let near = self.ranges[..i].iter().rev().take(4);
        at.checked_add(len as u64).is_some_and(|end| near.into_iter().any(|r| end <= r.1))
    }
}

fn read(inputs: &[Input], push: &[u8], mut readable: impl FnMut(u64, usize) -> bool) -> Values {
    let at = |off: usize, len: usize| {
        let mut b = [0u8; 8];
        b[..len].copy_from_slice(push.get(off..off + len)?);
        Some(u64::from_le_bytes(b))
    };
    inputs
        .iter()
        .map(|input| match *input {
            Input::Push { offset, len } => at(offset as usize, len as usize),
            Input::Memory { pointer, delta, len } => {
                let address = at(pointer as usize, 8)?.wrapping_add(delta);
                if !readable(address, len as usize) {
                    return None;
                }
                let mut b = [0u8; 8];
                // SAFETY: device memory that a draw about to run reads, so nothing writes or frees it.
                unsafe {
                    std::ptr::copy_nonoverlapping(address as *const u8, b.as_mut_ptr(), len as usize)
                };
                Some(u64::from_le_bytes(b))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unreadable_inputs_match_no_version() {
        let data = [7u32, 9];
        let base = data.as_ptr() as u64;
        let mut push = base.to_le_bytes().to_vec();
        push.extend(3u32.to_le_bytes());
        let inputs = [
            Input::Push { offset: 8, len: 4 },
            Input::Memory { pointer: 0, delta: 4, len: 4 },
            Input::Memory { pointer: 0, delta: 4096, len: 4 },
            Input::Push { offset: 12, len: 4 },
        ];
        let values = read(&inputs, &push, |at, len| at >= base && at + len as u64 <= base + 8);
        assert_eq!(values, [Some(3), Some(9), None, None]);
    }

    #[test]
    fn switches() {
        for v in [0, 1, 0x3F80_0000, 0x3C00, 0x3C00_0000, 0x3C00_3C00] {
            assert!(is_switch(v), "{v:x}");
        }
        for v in [2, 0x3F00_0000, 0x3800, 0x1_0000_0000] {
            assert!(!is_switch(v), "{v:x}");
        }
    }
}
