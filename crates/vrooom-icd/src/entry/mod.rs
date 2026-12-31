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

//! Domain-grouped `VrooomDriver` Vulkan API entrypoints and helpers.
//!
//! ## Module Map
//! - [`phys_dev`]: Physical device properties/features/formats/extensions and instance queries.
//! - [`resources`]: Device/queue lifecycle, memory, buffers, images, views, render passes, framebuffers.
//! - [`descriptors`]: Shader modules, samplers, descriptor set layouts/pools/sets/updates/templates.
//! - [`pipelines`]: Pipeline caches, compute/graphics pipeline compilation, binaries, executables, fault.
//! - [`cmd_record`]: Command pools, command buffers, and primary `vkCmd*` recording.
//! - [`cmd_misc`]: Secondary command buffers, query pools, and events.
//! - [`sync_debug`]: Fences, semaphores, queue submission, private data, debug utils & report.
//! - [`wsi_rt`]: WSI surfaces/swapchains/present timing, deferred ops, and acceleration structures.

mod cmd_misc;
mod cmd_record;
mod descriptors;
mod phys_dev;
mod pipelines;
mod resources;
mod sync_debug;
mod wsi_rt;

pub(crate) use self::phys_dev::*;
pub(crate) use self::pipelines::fnv1a_words;
pub(crate) use self::resources::*;

/// Advertised `maxPerSetDescriptors`. A layout within it must be reported
/// as supported by `vkGetDescriptorSetLayoutSupport`.
pub(crate) const MAX_PER_SET_DESCRIPTORS: u32 = 1024;

/// Advertised `maxInlineUniformBlockSize`, in bytes.
pub(crate) const MAX_INLINE_UNIFORM_BLOCK_SIZE: u32 = 256;

/// Bit `i` set when `enables[i]` is `VK_FALSE`. Entries past
/// `MAX_COLOR_ATTACHMENTS` are ignored.
pub(crate) fn color_write_disable_bits(enables: &[vrooom_vk::sys::VkBool32]) -> u8 {
    let bits = enables
        .iter()
        .take(crate::graphics::MAX_COLOR_ATTACHMENTS)
        .enumerate();
    bits.fold(0, |mask, (i, &on)| mask | (u8::from(on == 0) << i))
}

/// Fallible `Vec::with_capacity` for user-supplied counts so malicious or huge
/// Vulkan array lengths return `VK_ERROR_OUT_OF_HOST_MEMORY` instead of aborting.
#[inline]
pub(crate) fn try_vec_with_capacity<T>(cap: usize) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap).ok()?;
    Some(v)
}

/// Decodes a non-dispatchable Vulkan handle and verifies its `HandleKind` tag.
#[inline]
pub(crate) fn typed_handle<T>(
    raw: *mut T,
    kind: vrooom_vk::handles::HandleKind,
) -> Option<vrooom_vk::GenHandle> {
    let h = vrooom_vk::GenHandle::from_raw_handle(raw);
    h.matches_kind(kind).then_some(h)
}
