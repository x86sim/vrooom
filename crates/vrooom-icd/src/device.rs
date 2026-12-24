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

//! Per-device fixed-size pools, zero-alloc compute & graphics wave arenas,
//! Command Processor token interpreter, and worker-pool executor for VROOOM.

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use vrooom_cmd::{
    interpret_chunk, CmdAsJobPayload, CmdBeginRenderPassPayload, CmdBeginRenderingPayload,
    CmdBindDescriptorSetsPayload, CmdBindIndexBuffer3Payload, CmdBindIndexBufferPayload,
    CmdBindPipelinePayload, CmdBindTransformFeedbackBuffersPayload, CmdBindVertexBuffers2Payload,
    CmdBindVertexBuffers3Payload, CmdBindVertexBuffersPayload, CmdBlitImagePayload,
    CmdClearAttachmentsPayload, CmdClearColorImagePayload, CmdClearDepthStencilImagePayload,
    CmdCopyBufferPayload, CmdCopyBufferToImagePayload, CmdCopyImagePayload,
    CmdCopyImageToBufferPayload, CmdCopyMemoryImagePayload, CmdCopyMemoryPayload,
    CmdCopyQueryPoolResultsPayload, CmdCopyQueryPoolResultsToMemoryPayload, CmdDispatchBasePayload,
    CmdDispatchIndirect2Payload, CmdDispatchIndirectPayload, CmdDispatchPayload,
    CmdDrawIndexedPayload, CmdDrawIndirect2Payload, CmdDrawIndirectByteCountPayload,
    CmdDrawIndirectCount2Payload, CmdDrawIndirectCountPayload, CmdDrawIndirectPayload,
    CmdDrawPayload, CmdEventPayload, CmdExecuteCommandsPayload, CmdFillBufferPayload,
    CmdFillMemoryPayload, CmdFnPtr, CmdPipelineBarrierPayload, CmdPushConstantsPayload,
    CmdPushDescriptorSetHeader, CmdQueryPayload, CmdResolveImagePayload, CmdSetDepthBiasPayload,
    CmdSetDepthBoundsPayload, CmdSetLineStipplePayload, CmdSetRenderingAttachmentLocationsPayload,
    CmdSetSampleLocationsPayload, CmdSetScissorPayload, CmdSetStencilFaceValPayload,
    CmdSetStencilOpPayload, CmdSetVertexInputPayload, CmdSetViewportPayload,
    CmdTransformFeedbackCounterPayload, CmdUpdateBufferHeader, CmdUpdateMemoryHeader,
    CmdWaitEventsPayload, PushDescriptorWriteEntry, TokenChunk, TokenHeader, TokenPacket,
    TokenSink,
};
use vrooom_jit::{
    CompiledComputeShader, CompiledFragmentShader, CompiledGeometryShader, CompiledVertexShader,
    ComputeWaveContext, DescriptorBufferBinding, DescriptorImageBinding, DescriptorSamplerBinding,
    DescriptorSetExt, DescriptorTable, GeometryWaveContext, GsInVertex, GsOutVertex, JitArenaPool,
    SamplerHelperCache, VertexWaveContext, XfbLayout, XfbSource, MAX_BINDINGS_PER_SET,
    MAX_DESCRIPTOR_SETS, MAX_PUSH_CONSTANT_BYTES,
};
use vrooom_spirv::GeomOutputTopology;
use vrooom_rast::{
    clip_and_expand_line_vulkan_mode, clip_outcode_opts, clip_triangle_vulkan_guard_band,
    evaluate_supertile_conservative, expand_point_vulkan, precheck_triangle,
    precheck_triangle_from_wave, pretransform_wave_soa, ClipVertex, CullMode, ExpandedQuadVerts,
    FrontFace, PixelRect, PretransformedWave, RasterOptions, SampleLocations, SuperTileCover,
    Viewport, MAX_VARYING_SCALARS, Z_ORDER_QUAD_OFFSETS,
};
use vrooom_sched::{
    box_zeroed_array, morton_st_idx, morton_tile_idx, BinTriRef, BoundedRing, CachePadded,
    ConcurrentSlab, ConcurrentSlabGuard, DeviceScheduler, PipelineStage, SchedulerConfig, SlotPool,
    StageJob, SuperTileSize, TileWorkerHooks, WaveWidth, WorkerPool, BIN_BLOCK_TRIS, CP_WORKER_ID,
    MAX_SUPER_TILES, NONE_IDX, QUEUE_CAP,
};
use vrooom_vk::cmd_opcodes::CmdOpcode;
use vrooom_vk::handles::HandleKind;
use vrooom_vk::{sys, DispatchableHeader, GenHandle};

use crate::depth_stencil::{
    clear_depth_stencil_attachment, depth_stencil_bpp, format_has_depth, format_has_stencil,
    read_depth_stencil_sample, resolve_depth_stencil_attachment_msaa4, resolve_ds_wave_fn,
    resolve_early_z_fn, write_depth_stencil_sample, StencilFaceState,
};
use crate::rop::{
    is_cached_color_32_format, read_color_pixel_fast, resolve_color_attachment_msaa4,
    resolve_image_region_msaa4, resolve_rt_tile_fn, resolve_rt_wave_fn, write_color_pixel_fast,
};
use crate::graphics::{
    blit_image, clear_color_attachment, clear_color_image, clear_depth_stencil_image,
    copy_buffer_to_image, copy_image, copy_image_to_buffer, gather_vertex_inputs_soa_descs,
    gather_vertex_inputs_soa_descs_multi_inst,
    plan_subpass_color_cache, ActiveAttachment, AlignedF32, AlignedI32, BufferViewState,
    ColorCachePlan, DescriptorSetExtStorage, FramebufferState, GeomBatchParams, GraphicsArena,
    GraphicsPipelineLibraryPart, GraphicsPipelineState, ImageState, ImageViewState,
    MsaaPackedTable, RenderPassState, ResolvedVertexBuffer, ScreenCacheFlushOpts,
    TrackedCleanColor, TransferTask, VertexAttrDesc, VertexBindingDesc, DYN_BLEND_CONSTANTS,
    DYN_CULL_MODE,
    DYN_DEPTH_BIAS, DYN_DEPTH_BIAS_ENABLE, DYN_DEPTH_COMPARE_OP, DYN_DEPTH_TEST_ENABLE,
    DYN_DEPTH_WRITE_ENABLE, DYN_FRONT_FACE, DYN_LINE_STIPPLE, DYN_LINE_STIPPLE_ENABLE_EXT,
    DYN_LINE_WIDTH, DYN_LOGIC_OP_EXT,
    DYN_PRIMITIVE_RESTART_ENABLE, DYN_PRIMITIVE_TOPOLOGY, DYN_RASTERIZER_DISCARD_ENABLE,
    DYN_SAMPLE_LOCATIONS_EXT, DYN_SCISSOR, DYN_STENCIL_COMPARE_MASK, DYN_STENCIL_OP,
    DYN_STENCIL_REFERENCE, DYN_STENCIL_TEST_ENABLE, DYN_STENCIL_WRITE_MASK,
    DYN_VERTEX_INPUT_BINDING_STRIDE, DYN_VERTEX_INPUT_EXT, DYN_VIEWPORT, GEOM_MACRO_CHUNK_TRIS,
    GRAPHICS_STATE_RING_CAP,
    MAX_COLOR_ATTACHMENTS, MAX_FRAMEBUFFERS, MAX_GEOM_SHARDS,
    MAX_IMAGES,
    MAX_RENDER_PASSES, MAX_SUBPASSES, NUM_BIN_BUCKETS, TRI_POOL_CAP,
};
use crate::wsi::{SwapchainState, MAX_SWAPCHAINS};
use crate::VrooomPhysicalDevice;

pub const MAX_COMMAND_POOLS: usize = 256;
pub const MAX_FENCES: usize = 1024;
pub const MAX_SEMAPHORES: usize = 1024;
pub const MAX_MEMORIES: usize = 4096;
pub const MAX_SHADER_MODULES: usize = 512;
pub const MAX_DESC_SET_LAYOUTS: usize = 512;
pub const MAX_PIPELINE_LAYOUTS: usize = 512;
pub const MAX_DESC_POOLS: usize = 256;
pub const MAX_PRIVATE_DATA_SLOTS: usize = 256;
pub const MAX_PIPELINES: usize = 1024;
pub const MAX_PIPELINE_BINARIES: usize = 1024;
pub const MAX_QUERY_POOLS: usize = 256;
pub const MAX_EVENTS: usize = 256;
pub const MAX_DEFERRED_OPS: usize = 1024;
pub const MAX_ACCEL_STRUCTS: usize = 8192;

pub const SUBMIT_RING_CAP: usize = 2048;
pub const STATE_RING_CAP: usize = 256;
pub const WAVE_RING_CAP: usize = QUEUE_CAP; // 4096
/// Per-CU 64 KiB Workgroup Local Data Share (LDS), 64-byte aligned.
pub const CU_LDS_BYTES: usize = 65536;
/// Per-CU default 2 MiB coroutine spill slab (256 strips × 8 KiB/strip at max 1024 invocations).
pub const CU_SPILL_BYTES: usize = 2 * 1024 * 1024;
/// Tag bit in `StageJob.payload_index` distinguishing CU workgroup-pull jobs from Tier 0 wave slots.
pub const CU_WORKGROUP_JOB_TAG: u32 = 0x8000_0000;

// ============================================================================
// Device Object Pool Entries
// ============================================================================

struct FenceInner {
    signaled: bool,
    perm_fd: Option<i32>,
    perm_shared: *mut AtomicU32,
    /// Temporary imported payload (OPAQUE_FD -> temp_shared, SYNC_FD -> pollable fd or -1).
    temp_fd: Option<i32>,
    temp_shared: *mut AtomicU32,
    temp_is_sync_fd: bool,
    /// Sync FDs exported while the fence had a pending signal (copy transference).
    transferred_sync_efds: Vec<i32>,
}

unsafe impl Send for FenceInner {}

/// Cached OS virtual memory page size (4096 on Linux x86_64, 16384 on 16KB-page Android ARM64).
#[inline]
pub fn os_page_size() -> usize {
    static PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps >= 4096 && (ps as usize).is_power_of_two() {
            ps as usize
        } else {
            4096
        }
    })
}

#[inline]
pub fn try_align_up_page(size: usize) -> Option<usize> {
    let ps = os_page_size();
    let mask = ps - 1;
    let base = size.max(ps);
    let rounded = base.checked_add(mask)? & !mask;
    // Reject values that would wrap signed `off_t` / `isize` in `ftruncate`/`mmap`.
    if rounded == 0 || rounded > (isize::MAX as usize) {
        return None;
    }
    Some(rounded)
}

#[allow(dead_code)]
#[inline]
pub fn align_up_page(size: usize) -> usize {
    try_align_up_page(size).unwrap_or_else(os_page_size)
}

fn create_fence_memfd(signaled: bool) -> Option<(i32, *mut AtomicU32)> {
    let ps = os_page_size();
    unsafe {
        let fd = libc::memfd_create(
            b"vrooom-fence\0".as_ptr() as *const libc::c_char,
            libc::MFD_CLOEXEC,
        );
        if fd < 0 {
            return None;
        }
        if libc::ftruncate(fd, ps as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            libc::close(fd);
            return None;
        }
        let atom = ptr as *mut AtomicU32;
        (*atom).store(u32::from(signaled), Ordering::SeqCst);
        Some((fd, atom))
    }
}

fn map_fence_memfd(fd: i32) -> Option<*mut AtomicU32> {
    if fd < 0 {
        return None;
    }
    let ps = os_page_size();
    unsafe {
        let mut st: libc::stat = core::mem::zeroed();
        if libc::fstat(fd, &mut st) != 0 || st.st_size < (ps as libc::off_t) {
            return None;
        }
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            None
        } else {
            Some(ptr as *mut AtomicU32)
        }
    }
}

pub struct FenceState {
    inner: Mutex<FenceInner>,
    cv: Condvar,
    wake_notify: Option<Arc<WakeNotify>>,
}

impl Drop for FenceState {
    fn drop(&mut self) {
        if let Ok(mut g) = self.inner.lock() {
            if !g.perm_shared.is_null() {
                unsafe {
                    libc::munmap(g.perm_shared as *mut c_void, os_page_size());
                }
                g.perm_shared = core::ptr::null_mut();
            }
            if let Some(fd) = g.perm_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
            if !g.temp_shared.is_null() {
                unsafe {
                    libc::munmap(g.temp_shared as *mut c_void, os_page_size());
                }
                g.temp_shared = core::ptr::null_mut();
            }
            if let Some(fd) = g.temp_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
            for fd in g.transferred_sync_efds.drain(..) {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
        }
    }
}

impl FenceState {
    #[allow(dead_code)]
    pub fn new(signaled: bool) -> Self {
        Self::new_with_export(signaled, 0)
    }

    pub fn new_with_export(
        signaled: bool,
        export_handle_types: sys::VkExternalFenceHandleTypeFlags,
    ) -> Self {
        Self::new_with_export_and_wake(signaled, export_handle_types, None)
    }

    pub fn new_with_export_and_wake(
        signaled: bool,
        export_handle_types: sys::VkExternalFenceHandleTypeFlags,
        wake_notify: Option<Arc<WakeNotify>>,
    ) -> Self {
        let (perm_fd, perm_shared) =
            if (export_handle_types & sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT) != 0 {
                match create_fence_memfd(signaled) {
                    Some((fd, ptr)) => (Some(fd), ptr),
                    None => (None, core::ptr::null_mut()),
                }
            } else {
                (None, core::ptr::null_mut())
            };
        Self {
            inner: Mutex::new(FenceInner {
                signaled,
                perm_fd,
                perm_shared,
                temp_fd: None,
                temp_shared: core::ptr::null_mut(),
                temp_is_sync_fd: false,
                transferred_sync_efds: Vec::new(),
            }),
            cv: Condvar::new(),
            wake_notify,
        }
    }

    fn is_signaled_locked(g: &FenceInner) -> bool {
        if let Some(tfd) = g.temp_fd {
            if g.temp_is_sync_fd {
                return crate::sync_file::sync_file_is_signaled(tfd);
            }
            if !g.temp_shared.is_null() {
                return unsafe { (*g.temp_shared).load(Ordering::Acquire) != 0 };
            }
        }
        if !g.perm_shared.is_null() {
            return unsafe { (*g.perm_shared).load(Ordering::Acquire) != 0 };
        }
        g.signaled
    }

    pub fn signal(&self) {
        {
            let mut g = self.inner.lock().unwrap();
            if !g.transferred_sync_efds.is_empty() {
                let one: u64 = 1;
                for fd in g.transferred_sync_efds.drain(..) {
                    if fd >= 0 {
                        unsafe {
                            let _ = libc::write(fd, (&one as *const u64) as *const c_void, 8);
                            libc::close(fd);
                        }
                    }
                }
                self.cv.notify_all();
                drop(g);
                if let Some(ref wn) = self.wake_notify {
                    wn.notify_all();
                }
                return;
            }
            if g.temp_fd.is_some() {
                if g.temp_is_sync_fd {
                    // Replace temporary sync_fd with already-signaled sentinel (-1).
                    if let Some(old) = g.temp_fd.replace(-1) {
                        if old >= 0 {
                            unsafe { libc::close(old) };
                        }
                    }
                } else if !g.temp_shared.is_null() {
                    unsafe { (*g.temp_shared).store(1, Ordering::Release) };
                }
            } else if !g.perm_shared.is_null() {
                unsafe { (*g.perm_shared).store(1, Ordering::Release) };
            } else {
                g.signaled = true;
            }
            self.cv.notify_all();
        }
        if let Some(ref wn) = self.wake_notify {
            wn.notify_all();
        }
    }

    pub fn reset(&self) {
        let mut g = self.inner.lock().unwrap();
        for fd in g.transferred_sync_efds.drain(..) {
            if fd >= 0 {
                unsafe { libc::close(fd) };
            }
        }
        if g.temp_fd.is_some() {
            // Per Vulkan §7.3.2, resetting a fence with a temporary imported payload restores
            // its permanent payload (and resets it).
            if !g.temp_shared.is_null() {
                unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                g.temp_shared = core::ptr::null_mut();
            }
            if let Some(fd) = g.temp_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
            g.temp_is_sync_fd = false;
        }
        if !g.perm_shared.is_null() {
            unsafe { (*g.perm_shared).store(0, Ordering::Release) };
        }
        g.signaled = false;
    }

    pub fn is_signaled(&self) -> bool {
        let g = self.inner.lock().unwrap();
        Self::is_signaled_locked(&g)
    }

    #[inline]
    pub fn has_external_wait(&self) -> bool {
        let g = self.inner.lock().unwrap();
        g.temp_is_sync_fd || !g.temp_shared.is_null() || !g.perm_shared.is_null()
    }

    pub fn wait_until(&self, deadline: Option<Instant>, zero_timeout: bool) -> bool {
        loop {
            let sync_poll_fd: Option<i32>;
            let shared_poll: bool;
            {
                let mut g = self.inner.lock().unwrap();
                if Self::is_signaled_locked(&g) {
                    return true;
                }
                if zero_timeout {
                    return false;
                }
                if g.temp_is_sync_fd {
                    // Dup the FD under the mutex so a concurrent reset/destroy can never close
                    // the FD out from under our unlocked poll().
                    sync_poll_fd = match g.temp_fd {
                        Some(fd) if fd >= 0 => {
                            let d = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
                            if d >= 0 { Some(d) } else { return false }
                        }
                        other => other,
                    };
                    shared_poll = false;
                } else if !g.temp_shared.is_null() || !g.perm_shared.is_null() {
                    sync_poll_fd = None;
                    shared_poll = true;
                } else {
                    match deadline {
                        None => {
                            while !Self::is_signaled_locked(&g) {
                                g = self.cv.wait(g).unwrap();
                            }
                            return true;
                        }
                        Some(dl) => {
                            let now = Instant::now();
                            if now >= dl {
                                return false;
                            }
                            let (guard, _) = self
                                .cv
                                .wait_timeout_while(g, dl - now, |inner| {
                                    !Self::is_signaled_locked(inner)
                                })
                                .unwrap();
                            return Self::is_signaled_locked(&guard);
                        }
                    }
                }
            }
            if let Some(fd) = sync_poll_fd {
                if fd < 0 {
                    return true;
                }
                let ms: i32 = match deadline {
                    None => -1,
                    Some(dl) => {
                        let now = Instant::now();
                        if now >= dl {
                            unsafe { libc::close(fd) };
                            return false;
                        }
                        let rem = dl - now;
                        let ceil_ms = (rem.as_nanos() + 999_999) / 1_000_000;
                        ceil_ms.clamp(1, i32::MAX as u128) as i32
                    }
                };
                let ok = crate::sync_file::sync_file_wait(fd, ms);
                unsafe { libc::close(fd) };
                if ok {
                    return true;
                }
                if let Some(dl) = deadline {
                    if Instant::now() >= dl {
                        return false;
                    }
                }
            } else if shared_poll {
                if let Some(dl) = deadline {
                    let now = Instant::now();
                    if now >= dl {
                        return false;
                    }
                    let rem = dl - now;
                    let g = self.inner.lock().unwrap();
                    if Self::is_signaled_locked(&g) {
                        return true;
                    }
                    let _ = self
                        .cv
                        .wait_timeout(g, rem.min(Duration::from_millis(1)))
                        .unwrap();
                } else {
                    let g = self.inner.lock().unwrap();
                    if Self::is_signaled_locked(&g) {
                        return true;
                    }
                    let _ = self.cv.wait_timeout(g, Duration::from_millis(1)).unwrap();
                }
            }
        }
    }

    pub fn wait_ns(&self, timeout_ns: u64) -> bool {
        let deadline = if timeout_ns == u64::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_nanos(timeout_ns))
        };
        self.wait_until(deadline, timeout_ns == 0)
    }

    /// Wait on multiple fences with a single shared deadline.
    /// - `wait_all == true`: waits until EVERY fence is signaled (without multiplying timeout by N).
    /// - `wait_all == false`: waits on the shared `wake_notify` condvar until ANY fence is
    ///   signaled (never deadlocking on an unsignaled `fences[0]` when `fences[1]` signals!).
    pub fn wait_many(
        fences: &[Arc<FenceState>],
        wait_all: bool,
        timeout_ns: u64,
        wake_notify: &WakeNotify,
    ) -> bool {
        if fences.is_empty() {
            return true;
        }
        let deadline = if timeout_ns == u64::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_nanos(timeout_ns))
        };
        if wait_all {
            for f in fences {
                if !f.wait_until(deadline, timeout_ns == 0) {
                    return false;
                }
            }
            return true;
        }
        // waitAll == VK_FALSE
        if fences.len() == 1 {
            return fences[0].wait_until(deadline, timeout_ns == 0);
        }
        loop {
            if fences.iter().any(|f| f.is_signaled()) {
                return true;
            }
            if timeout_ns == 0 {
                return false;
            }
            let any_ext = fences.iter().any(|f| f.has_external_wait());
            let g = wake_notify.lock.lock().unwrap();
            // Re-check under wake_notify.lock to close any lost-wakeup window with `signal()`.
            if fences.iter().any(|f| f.is_signaled()) {
                return true;
            }
            match deadline {
                None => {
                    if any_ext {
                        let _ = wake_notify
                            .cv
                            .wait_timeout(g, Duration::from_millis(1))
                            .unwrap();
                    } else {
                        drop(wake_notify.cv.wait(g).unwrap());
                    }
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return false;
                    }
                    let mut rem = dl - now;
                    if any_ext {
                        rem = rem.min(Duration::from_millis(1));
                    }
                    let _ = wake_notify.cv.wait_timeout(g, rem).unwrap();
                }
            }
        }
    }

    pub fn export_fd(
        &self,
        handle_type: sys::VkExternalFenceHandleTypeFlagBits,
    ) -> Option<i32> {
        let mut g = self.inner.lock().unwrap();
        if handle_type == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT {
            #[cfg(target_os = "android")]
            {
                // On Android, libui::Fence / libsync::sync_merge / drm_hwcomposer require either
                // a real kernel sync_file FD or -1 (already signaled). Returning an eventfd fails
                // SYNC_IOC_FILE_INFO / SYNC_IOC_MERGE with ENOTTY and causes HWC3 BAD_DISPLAY.
                // Caller (`get_fence_fd_khr`) has already waited for device idle so any pending
                // VROOOM work is complete. Preserve a real imported kernel sync_file if still
                // pending; otherwise consume/reset the payload (copy transference) and return -1.
                if g.temp_is_sync_fd {
                    if let Some(tfd) = g.temp_fd.take() {
                        g.temp_is_sync_fd = false;
                        if tfd >= 0
                            && crate::sync_file::is_sync_file(tfd)
                            && !crate::sync_file::sync_file_is_signaled(tfd)
                        {
                            return Some(tfd);
                        }
                        if tfd >= 0 {
                            unsafe { libc::close(tfd) };
                        }
                    }
                }
                if g.temp_fd.is_some() {
                    if !g.temp_shared.is_null() {
                        unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                        g.temp_shared = core::ptr::null_mut();
                    }
                    if let Some(fd) = g.temp_fd.take() {
                        if fd >= 0 {
                            unsafe { libc::close(fd) };
                        }
                    }
                    g.temp_is_sync_fd = false;
                }
                if !g.perm_shared.is_null() {
                    unsafe { (*g.perm_shared).store(0, Ordering::Release) };
                }
                g.signaled = false;
                return Some(-1);
            }
            #[cfg(not(target_os = "android"))]
            {
            let already_sig = Self::is_signaled_locked(&g);
            if already_sig {
                // Copy transference resets the source fence payload.
                if g.temp_fd.is_some() {
                    if !g.temp_shared.is_null() {
                        unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                        g.temp_shared = core::ptr::null_mut();
                    }
                    if let Some(fd) = g.temp_fd.take() {
                        if fd >= 0 {
                            unsafe { libc::close(fd) };
                        }
                    }
                    g.temp_is_sync_fd = false;
                }
                if !g.perm_shared.is_null() {
                    unsafe { (*g.perm_shared).store(0, Ordering::Release) };
                }
                g.signaled = false;
                let efd = unsafe { libc::eventfd(1, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                return (efd >= 0).then_some(efd);
            }
            if g.temp_is_sync_fd {
                if let Some(tfd) = g.temp_fd.take() {
                    g.temp_is_sync_fd = false;
                    if tfd >= 0 {
                        return Some(tfd);
                    }
                    let efd = unsafe { libc::eventfd(1, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                    return (efd >= 0).then_some(efd);
                }
            }
            // Pending signal: transfer completion to a fresh eventfd so future signal() wakes it.
            let efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
            if efd < 0 {
                return None;
            }
            let dup = unsafe { libc::fcntl(efd, libc::F_DUPFD_CLOEXEC, 0) };
            if dup < 0 {
                unsafe { libc::close(efd) };
                return None;
            }
            g.transferred_sync_efds.push(efd);
            Some(dup)
            }
        } else {
            // OPAQUE_FD_BIT: reference transference via shared memfd page.
            if g.perm_fd.is_none() {
                let (fd, ptr) = create_fence_memfd(g.signaled)?;
                g.perm_fd = Some(fd);
                g.perm_shared = ptr;
            }
            let fd = g.perm_fd?;
            let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            (dup >= 0).then_some(dup)
        }
    }

    pub fn import_fd(
        &self,
        fd: i32,
        handle_type: sys::VkExternalFenceHandleTypeFlagBits,
        temporary: bool,
    ) -> bool {
        let mut g = self.inner.lock().unwrap();
        if handle_type == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT {
            if !g.temp_shared.is_null() {
                unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                g.temp_shared = core::ptr::null_mut();
            }
            if let Some(old) = g.temp_fd.take() {
                if old >= 0 {
                    unsafe { libc::close(old) };
                }
            }
            // Per Vulkan spec, fd == -1 means already-signaled sync_fd.
            g.temp_fd = Some(fd);
            g.temp_is_sync_fd = true;
            self.cv.notify_all();
            true
        } else {
            // OPAQUE_FD_BIT
            let Some(ptr) = map_fence_memfd(fd) else {
                return false;
            };
            if temporary {
                if !g.temp_shared.is_null() {
                    unsafe { libc::munmap(g.temp_shared as *mut c_void, os_page_size()) };
                }
                if let Some(old) = g.temp_fd.take() {
                    if old >= 0 {
                        unsafe { libc::close(old) };
                    }
                }
                g.temp_fd = Some(fd);
                g.temp_shared = ptr;
                g.temp_is_sync_fd = false;
            } else {
                if !g.perm_shared.is_null() {
                    unsafe { libc::munmap(g.perm_shared as *mut c_void, os_page_size()) };
                }
                if let Some(old) = g.perm_fd.take() {
                    if old >= 0 {
                        unsafe { libc::close(old) };
                    }
                }
                g.perm_fd = Some(fd);
                g.perm_shared = ptr;
            }
            self.cv.notify_all();
            true
        }
    }
}

/// Shared wakeup notifier for both the CP thread (new submits / host timeline signals)
/// and `vkWaitSemaphores` (multi-semaphore timeline waits).
pub struct WakeNotify {
    pub lock: Mutex<u64>,
    pub cv: Condvar,
}

impl WakeNotify {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            lock: Mutex::new(0),
            cv: Condvar::new(),
        })
    }

    pub fn notify_all(&self) {
        let mut g = self.lock.lock().unwrap();
        *g = g.wrapping_add(1);
        self.cv.notify_all();
    }
}

struct SemaphoreInner {
    signaled: bool,
    is_timeline: bool,
    counter: u64,
    perm_fd: Option<i32>,
    /// Temporary imported sync_fd (Some(-1) = already-signaled per Vulkan spec).
    temp_fd: Option<i32>,
    /// Optional MAP_SHARED 4KB memfd page holding an `AtomicU64` timeline counter
    /// for cross-device / cross-instance `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`.
    shared_counter: *mut AtomicU64,
}

unsafe impl Send for SemaphoreInner {}

fn create_timeline_memfd(initial_value: u64) -> Option<(i32, *mut AtomicU64)> {
    let ps = os_page_size();
    unsafe {
        let fd = libc::memfd_create(b"vrooom-tl-sem\0".as_ptr() as *const libc::c_char, libc::MFD_CLOEXEC);
        if fd < 0 {
            return None;
        }
        if libc::ftruncate(fd, ps as libc::off_t) != 0 {
            libc::close(fd);
            return None;
        }
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED {
            libc::close(fd);
            return None;
        }
        let atom_ptr = ptr as *mut AtomicU64;
        (*atom_ptr).store(initial_value, Ordering::SeqCst);
        Some((fd, atom_ptr))
    }
}

fn map_timeline_memfd(fd: i32) -> Option<*mut AtomicU64> {
    if fd < 0 {
        return None;
    }
    let ps = os_page_size();
    unsafe {
        let mut st: libc::stat = core::mem::zeroed();
        if libc::fstat(fd, &mut st) != 0 || st.st_size < (ps as libc::off_t) {
            return None;
        }
        let ptr = libc::mmap(
            core::ptr::null_mut(),
            ps,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED {
            None
        } else {
            Some(ptr as *mut AtomicU64)
        }
    }
}

pub struct SemaphoreState {
    inner: Mutex<SemaphoreInner>,
    cv: Condvar,
    wake_notify: Option<Arc<WakeNotify>>,
}

impl Drop for SemaphoreState {
    fn drop(&mut self) {
        if let Ok(mut g) = self.inner.lock() {
            if !g.shared_counter.is_null() {
                unsafe {
                    libc::munmap(g.shared_counter as *mut c_void, os_page_size());
                }
                g.shared_counter = core::ptr::null_mut();
            }
            if let Some(fd) = g.perm_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
            if let Some(fd) = g.temp_fd.take() {
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                }
            }
        }
    }
}

impl SemaphoreState {
    #[allow(dead_code)]
    pub fn new_with_export(exportable: bool) -> Self {
        Self::new_with_export_and_wake(exportable, None)
    }

    pub fn new_with_export_and_wake(
        exportable: bool,
        wake_notify: Option<Arc<WakeNotify>>,
    ) -> Self {
        let perm_fd = if exportable {
            let efd = unsafe {
                libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK | libc::EFD_SEMAPHORE)
            };
            if efd >= 0 {
                Some(efd)
            } else {
                None
            }
        } else {
            None
        };
        Self {
            inner: Mutex::new(SemaphoreInner {
                signaled: false,
                is_timeline: false,
                counter: 0,
                perm_fd,
                temp_fd: None,
                shared_counter: core::ptr::null_mut(),
            }),
            cv: Condvar::new(),
            wake_notify,
        }
    }

    pub fn new_timeline(
        initial_value: u64,
        exportable: bool,
        wake_notify: Arc<WakeNotify>,
    ) -> Self {
        let (perm_fd, shared_counter) = if exportable {
            match create_timeline_memfd(initial_value) {
                Some((fd, ptr)) => (Some(fd), ptr),
                None => (None, core::ptr::null_mut()),
            }
        } else {
            (None, core::ptr::null_mut())
        };
        Self {
            inner: Mutex::new(SemaphoreInner {
                signaled: false,
                is_timeline: true,
                counter: initial_value,
                perm_fd,
                temp_fd: None,
                shared_counter,
            }),
            cv: Condvar::new(),
            wake_notify: Some(wake_notify),
        }
    }

    #[inline]
    pub fn is_timeline(&self) -> bool {
        self.inner.lock().unwrap().is_timeline
    }

    #[inline]
    pub fn has_external_timeline(&self) -> bool {
        !self.inner.lock().unwrap().shared_counter.is_null()
    }

    #[inline]
    pub fn get_counter_value(&self) -> u64 {
        let g = self.inner.lock().unwrap();
        if !g.shared_counter.is_null() {
            unsafe { (*g.shared_counter).load(Ordering::Acquire) }
        } else {
            g.counter
        }
    }

    pub fn signal_timeline(&self, value: u64) {
        {
            let mut g = self.inner.lock().unwrap();
            if !g.shared_counter.is_null() {
                unsafe {
                    (*g.shared_counter).fetch_max(value, Ordering::AcqRel);
                }
            }
            if value > g.counter {
                g.counter = value;
            }
            self.cv.notify_all();
        }
        if let Some(ref wn) = self.wake_notify {
            wn.notify_all();
        }
    }

    #[inline]
    pub fn is_binary_ready_nonblocking(&self) -> bool {
        let g = self.inner.lock().unwrap();
        if g.is_timeline {
            return true;
        }
        if let Some(tfd) = g.temp_fd {
            return crate::sync_file::sync_file_is_signaled(tfd);
        }
        if let Some(pfd_fd) = g.perm_fd {
            let mut pfd = libc::pollfd {
                fd: pfd_fd,
                events: libc::POLLIN,
                revents: 0,
            };
            return unsafe { libc::poll(&mut pfd, 1, 0) > 0 };
        }
        g.signaled
    }

    pub fn signal(&self) {
        {
            let mut g = self.inner.lock().unwrap();
            g.signaled = true;
            if let Some(efd) = g.perm_fd {
                let one: u64 = 1;
                unsafe {
                    let _ = libc::write(efd, (&one as *const u64) as *const c_void, 8);
                }
            }
            self.cv.notify_all();
        }
        if let Some(ref wn) = self.wake_notify {
            wn.notify_all();
        }
    }

    pub fn wait_and_consume(&self, shutdown: &AtomicBool) {
        // Check external FD payload first so cross-device waits synchronize properly.
        // Dup `perm_fd` under lock so concurrent import/destroy can never close our polled FD.
        let ext_wait = {
            let mut g = self.inner.lock().unwrap();
            if let Some(tfd) = g.temp_fd.take() {
                Some((tfd, true))
            } else if let Some(pfd) = g.perm_fd {
                g.signaled = false;
                let dup_pfd = unsafe { libc::fcntl(pfd, libc::F_DUPFD_CLOEXEC, 0) };
                if dup_pfd >= 0 {
                    Some((dup_pfd, true))
                } else {
                    None
                }
            } else {
                while !g.signaled && !shutdown.load(Ordering::Acquire) {
                    let (guard, _) = self
                        .cv
                        .wait_timeout(g, Duration::from_millis(2))
                        .unwrap();
                    g = guard;
                }
                g.signaled = false;
                None
            }
        };

        if let Some((fd, close_after)) = ext_wait {
            let t0 = if crate::stats::enabled() {
                Some(Instant::now())
            } else {
                None
            };
            if fd >= 0 {
                while !shutdown.load(Ordering::Acquire) {
                    if crate::sync_file::sync_file_wait(fd, 50) {
                        break;
                    }
                }
                unsafe {
                    if !crate::sync_file::is_sync_file(fd) {
                        let mut val: u64 = 0;
                        let _ = libc::read(fd, (&mut val as *mut u64) as *mut c_void, 8);
                    }
                    if close_after {
                        libc::close(fd);
                    }
                }
            }
            if let Some(t0) = t0 {
                crate::stats::STATS.sem_waits.fetch_add(1, Ordering::Relaxed);
                crate::stats::STATS
                    .cp_sem_wait_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
    }

    pub fn export_fd(
        &self,
        handle_type: sys::VkExternalSemaphoreHandleTypeFlagBits,
    ) -> Option<i32> {
        let mut g = self.inner.lock().unwrap();
        if g.is_timeline {
            if handle_type != sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT {
                return None;
            }
            if g.perm_fd.is_none() {
                let (fd, ptr) = create_timeline_memfd(g.counter)?;
                g.perm_fd = Some(fd);
                g.shared_counter = ptr;
            }
            let fd = g.perm_fd?;
            let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            return (dup >= 0).then_some(dup);
        }
        if handle_type == sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT {
            #[cfg(target_os = "android")]
            {
                // On Android, libui::Fence / libsync::sync_merge / drm_hwcomposer require either
                // a real kernel sync_file FD or -1 (already signaled), never an eventfd.
                // Caller (`get_semaphore_fd_khr`) has already waited for device idle.
                if let Some(tfd) = g.temp_fd.take() {
                    if tfd >= 0
                        && crate::sync_file::is_sync_file(tfd)
                        && !crate::sync_file::sync_file_is_signaled(tfd)
                    {
                        return Some(tfd);
                    }
                    if tfd >= 0 {
                        unsafe { libc::close(tfd) };
                    }
                }
                if let Some(efd) = g.perm_fd {
                    let mut val: u64 = 0;
                    let _ = unsafe { libc::read(efd, (&mut val as *mut u64) as *mut c_void, 8) };
                }
                g.signaled = false;
                return Some(-1);
            }
            #[cfg(not(target_os = "android"))]
            {
            // Check whether already signaled (locally or via eventfd).
            let mut is_sig = g.signaled;
            if let Some(efd) = g.perm_fd {
                let mut val: u64 = 0;
                let n = unsafe { libc::read(efd, (&mut val as *mut u64) as *mut c_void, 8) };
                if n == 8 && val > 0 {
                    is_sig = true;
                }
            }
            if is_sig {
                g.signaled = false;
                let efd = unsafe { libc::eventfd(1, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                return (efd >= 0).then_some(efd);
            }
            let efd = match g.perm_fd {
                Some(fd) => fd,
                None => {
                    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                    if fd < 0 {
                        return None;
                    }
                    g.perm_fd = Some(fd);
                    fd
                }
            };
            let dup = unsafe { libc::fcntl(efd, libc::F_DUPFD_CLOEXEC, 0) };
            (dup >= 0).then_some(dup)
            }
        } else {
            // OPAQUE_FD_BIT: share permanent eventfd counter across devices.
            let efd = match g.perm_fd {
                Some(fd) => fd,
                None => {
                    let init = if g.signaled { 1 } else { 0 };
                    let fd =
                        unsafe { libc::eventfd(init, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
                    if fd < 0 {
                        return None;
                    }
                    g.perm_fd = Some(fd);
                    fd
                }
            };
            let dup = unsafe { libc::fcntl(efd, libc::F_DUPFD_CLOEXEC, 0) };
            (dup >= 0).then_some(dup)
        }
    }

    pub fn import_fd(
        &self,
        fd: i32,
        handle_type: sys::VkExternalSemaphoreHandleTypeFlagBits,
        temporary: bool,
    ) {
        let mut g = self.inner.lock().unwrap();
        if g.is_timeline {
            if !g.shared_counter.is_null() {
                unsafe {
                    libc::munmap(g.shared_counter as *mut c_void, os_page_size());
                }
                g.shared_counter = core::ptr::null_mut();
            }
            if let Some(old) = g.perm_fd.take() {
                if old >= 0 {
                    unsafe { libc::close(old) };
                }
            }
            if fd >= 0 {
                if let Some(ptr) = map_timeline_memfd(fd) {
                    g.shared_counter = ptr;
                    g.perm_fd = Some(fd);
                } else {
                    unsafe { libc::close(fd) };
                }
            }
            drop(g);
            if let Some(ref wn) = self.wake_notify {
                wn.notify_all();
            }
            return;
        }
        if temporary || handle_type == sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT {
            if let Some(old) = g.temp_fd.take() {
                if old >= 0 {
                    unsafe { libc::close(old) };
                }
            }
            g.temp_fd = Some(fd);
        } else {
            if let Some(old) = g.perm_fd.take() {
                if old >= 0 {
                    unsafe { libc::close(old) };
                }
            }
            g.perm_fd = (fd >= 0).then_some(fd);
            g.signaled = false;
        }
    }
}

pub struct EventState {
    signaled: Mutex<bool>,
    cv: Condvar,
}

impl EventState {
    pub fn new() -> Self {
        Self {
            signaled: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    pub fn set(&self) {
        let mut g = self.signaled.lock().unwrap();
        *g = true;
        self.cv.notify_all();
    }

    pub fn reset(&self) {
        let mut g = self.signaled.lock().unwrap();
        *g = false;
    }

    pub fn is_set(&self) -> bool {
        *self.signaled.lock().unwrap()
    }

    pub fn wait_until_set(&self, shutdown: &AtomicBool) {
        let mut g = self.signaled.lock().unwrap();
        while !*g && !shutdown.load(Ordering::Acquire) {
            let (ng, _) = self.cv.wait_timeout(g, Duration::from_millis(2)).unwrap();
            g = ng;
        }
    }
}

pub struct QueryPoolState {
    pub query_type: sys::VkQueryType,
    #[allow(dead_code)]
    pub query_count: u32,
    pub pipeline_statistics: sys::VkQueryPipelineStatisticFlags,
    pub counters_per_query: usize,
    pub values: Box<[AtomicU64]>,
    pub available: Box<[AtomicBool]>,
}

impl QueryPoolState {
    pub fn new(
        query_type: sys::VkQueryType,
        query_count: u32,
        pipeline_statistics: sys::VkQueryPipelineStatisticFlags,
    ) -> Self {
        let n = query_count as usize;
        let counters_per_query = if query_type == sys::VK_QUERY_TYPE_PIPELINE_STATISTICS {
            pipeline_statistics.count_ones().max(1) as usize
        } else if query_type == sys::VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT {
            2
        } else {
            1
        };
        let mut values = Vec::with_capacity(n * counters_per_query);
        let mut available = Vec::with_capacity(n);
        for _ in 0..(n * counters_per_query) {
            values.push(AtomicU64::new(0));
        }
        for _ in 0..n {
            available.push(AtomicBool::new(false));
        }
        Self {
            query_type,
            query_count,
            pipeline_statistics,
            counters_per_query,
            values: values.into_boxed_slice(),
            available: available.into_boxed_slice(),
        }
    }

    #[inline]
    pub fn stat_counter(
        &self,
        query: u32,
        stat_bit: sys::VkQueryPipelineStatisticFlagBits,
    ) -> Option<&AtomicU64> {
        if self.query_type != sys::VK_QUERY_TYPE_PIPELINE_STATISTICS
            || (self.pipeline_statistics & stat_bit) == 0
        {
            return None;
        }
        let slot = (self.pipeline_statistics & (stat_bit - 1)).count_ones() as usize;
        let idx = (query as usize) * self.counters_per_query + slot;
        self.values.get(idx)
    }

    #[inline]
    pub fn add_stat(&self, query: u32, stat_bit: sys::VkQueryPipelineStatisticFlagBits, delta: u64) {
        if delta != 0 {
            if let Some(c) = self.stat_counter(query, stat_bit) {
                c.fetch_add(delta, Ordering::Relaxed);
            }
        }
    }

    pub fn reset(&self, first: u32, count: u32) {
        let start = (first as usize).min(self.available.len());
        let end = start
            .saturating_add(count as usize)
            .min(self.available.len());
        for q in start..end {
            let base = q * self.counters_per_query;
            for k in 0..self.counters_per_query {
                self.values[base + k].store(0, Ordering::Release);
            }
            self.available[q].store(false, Ordering::Release);
        }
    }

    pub fn all_available(&self, first: u32, count: u32) -> bool {
        let start = first as usize;
        let end = start.saturating_add(count as usize);
        if end > self.available.len() {
            return false;
        }
        for i in start..end {
            if !self.available[i].load(Ordering::Acquire) {
                return false;
            }
        }
        true
    }

    pub fn write_results(
        &self,
        first_query: u32,
        query_count: u32,
        dst: *mut u8,
        dst_size: usize,
        stride: u64,
        flags: sys::VkQueryResultFlags,
    ) -> sys::VkResult {
        let is_64 = (flags & sys::VK_QUERY_RESULT_64_BIT) != 0;
        let with_avail = (flags & sys::VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        let partial = (flags & sys::VK_QUERY_RESULT_PARTIAL_BIT) != 0;
        let elem_size = if is_64 { 8usize } else { 4usize };
        let c_cnt = self.counters_per_query;
        let row_elems = c_cnt + usize::from(with_avail);
        let row_bytes = elem_size * row_elems;
        let eff_stride = if stride == 0 {
            row_bytes
        } else {
            stride as usize
        };
        let mut all_ready = true;
        for i in 0..query_count as usize {
            let q = (first_query as usize).saturating_add(i);
            if q >= self.available.len() {
                all_ready = false;
                break;
            }
            let avail = self.available[q].load(Ordering::Acquire);
            if !avail {
                all_ready = false;
            }
            let off = i.saturating_mul(eff_stride);
            if dst.is_null() || off.saturating_add(row_bytes) > dst_size {
                break;
            }
            let base = q * c_cnt;
            unsafe {
                if avail || partial {
                    for k in 0..c_cnt {
                        let val = self.values[base + k].load(Ordering::Acquire);
                        let elem_off = off + k * elem_size;
                        if is_64 {
                            core::ptr::write_unaligned(dst.add(elem_off) as *mut u64, val);
                        } else {
                            core::ptr::write_unaligned(dst.add(elem_off) as *mut u32, val as u32);
                        }
                    }
                }
                if with_avail {
                    let av = if avail { 1u64 } else { 0u64 };
                    let av_off = off + c_cnt * elem_size;
                    if is_64 {
                        core::ptr::write_unaligned(dst.add(av_off) as *mut u64, av);
                    } else {
                        core::ptr::write_unaligned(dst.add(av_off) as *mut u32, av as u32);
                    }
                }
            }
        }
        if all_ready {
            sys::VK_SUCCESS
        } else {
            sys::VK_NOT_READY
        }
    }
}

pub struct CommandPoolState {
    #[allow(dead_code)]
    pub queue_family_index: u32,
    #[allow(dead_code)]
    pub flags: sys::VkCommandPoolCreateFlags,
    /// Raw addresses of all live `VrooomCommandBuffer` allocations owned by this pool so
    /// `vkResetCommandPool` resets them and `vkDestroyCommandPool` frees any unfreed CBs.
    pub allocated_cbs: Vec<usize>,
}

/// Host-backed "Virtual VRAM" allocation created via `mmap(MAP_ANONYMOUS)`
/// Locked per-plane pointer & strides from Android `AHardwareBuffer_lockPlanes`.
#[derive(Copy, Clone, Default)]
pub struct AhbLockedPlane {
    pub ptr: *mut u8,
    pub row_stride: u32,
    pub pixel_stride: u32,
}

/// Token header flag on `CmdOpcode::PipelineBarrier` / `PipelineBarrier2` indicating an external
/// queue-family acquire (`VK_QUEUE_FAMILY_EXTERNAL` / `VK_QUEUE_FAMILY_FOREIGN_EXT`) or host write
/// barrier that must invalidate the shared RO uncached-texture tile cache.
pub const BARRIER_FLAG_EXTERNAL_ACQUIRE: u16 = 1;

/// (ready to also back imported `dma-buf` fds in Milestone 3).
pub struct DeviceMemoryState {
    pub ptr: *mut u8,
    pub size: usize,
    pub mapped: bool,
    pub fd: Option<i32>,
    pub ahb: *mut c_void,
    pub ahb_locked: bool,
    pub ahb_planes: [AhbLockedPlane; 3],
    pub ahb_plane_count: u8,
    pub ahb_format: u32,
    pub ahb_stride_pixels: u32,
    pub memory_object_id: u64,
    pub imported: bool,
    pub is_uncached_external: bool,
    /// The application's own pages (`VK_EXT_external_memory_host`): used in place, never unmapped.
    pub host_owned: bool,
}

unsafe impl Send for DeviceMemoryState {}
unsafe impl Sync for DeviceMemoryState {}

#[repr(C)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

const UDMABUF_FLAGS_CLOEXEC: u32 = 0x01;
const UDMABUF_CREATE_IOCTL: libc::c_ulong = 0x4018_7542;
#[cfg(target_env = "gnu")]
type IoctlRequest = libc::c_ulong;
#[cfg(not(target_env = "gnu"))]
type IoctlRequest = libc::c_int;

/// The host's page size, `minImportedHostPointerAlignment`.
pub fn host_page_size() -> usize {
    (unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).max(4096) as usize
}

impl DeviceMemoryState {
    pub fn allocate(size: usize) -> Option<Self> {
        let alloc_size = try_align_up_page(size)?;
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                alloc_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            return None;
        }
        Some(Self {
            ptr: ptr as *mut u8,
            size: alloc_size,
            mapped: false,
            fd: None,
            ahb: core::ptr::null_mut(),
            ahb_locked: false,
            ahb_planes: [AhbLockedPlane::default(); 3],
            ahb_plane_count: 0,
            ahb_format: 0,
            ahb_stride_pixels: 0,
            memory_object_id: 0,
            imported: false,
            is_uncached_external: false,
            host_owned: false,
        })
    }

    pub fn allocate_exportable(size: usize) -> Option<Self> {
        let alloc_size = try_align_up_page(size)?;
        let name = c"vrooom_vk_mem";
        let fd = unsafe {
            libc::syscall(
                libc::SYS_memfd_create,
                name.as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            ) as i32
        };
        if fd < 0 {
            return None;
        }
        if unsafe { libc::ftruncate(fd, alloc_size as libc::off_t) } != 0 {
            unsafe { libc::close(fd) };
            return None;
        }
        unsafe {
            let _ = libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK);
        }
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                alloc_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            unsafe { libc::close(fd) };
            return None;
        }
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        let mem_id = if unsafe { libc::fstat(fd, &mut st) } == 0 {
            st.st_ino
        } else {
            0
        };
        Some(Self {
            ptr: ptr as *mut u8,
            size: alloc_size,
            mapped: false,
            fd: Some(fd),
            ahb: core::ptr::null_mut(),
            ahb_locked: false,
            ahb_planes: [AhbLockedPlane::default(); 3],
            ahb_plane_count: 0,
            ahb_format: 0,
            ahb_stride_pixels: 0,
            memory_object_id: mem_id,
            imported: false,
            is_uncached_external: false,
            host_owned: false,
        })
    }

    /// `size` bytes of the application's memory at `ptr`, which it keeps mapped until the memory
    /// object is freed. None: not whole pages.
    pub fn import_host(size: usize, ptr: *mut c_void) -> Option<Self> {
        let page = host_page_size();
        if ptr.is_null() || size == 0 || ptr as usize % page != 0 || size % page != 0 {
            return None;
        }
        Some(Self {
            ptr: ptr as *mut u8,
            size,
            mapped: false,
            fd: None,
            ahb: core::ptr::null_mut(),
            ahb_locked: false,
            ahb_planes: [AhbLockedPlane::default(); 3],
            ahb_plane_count: 0,
            ahb_format: 0,
            ahb_stride_pixels: 0,
            memory_object_id: 0,
            imported: true,
            is_uncached_external: false,
            host_owned: true,
        })
    }

    pub fn import_fd(size: usize, fd: i32) -> Option<Self> {
        if fd < 0 {
            return None;
        }
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        let fstat_ok = unsafe { libc::fstat(fd, &mut st) } == 0;
        let (mut file_size, mem_id) = if fstat_ok {
            (
                if st.st_size > 0 { st.st_size as usize } else { 0 },
                st.st_ino,
            )
        } else {
            (0, 0)
        };
        if file_size == 0 {
            let end = unsafe { libc::lseek(fd, 0, libc::SEEK_END) };
            if end > 0 {
                let _ = unsafe { libc::lseek(fd, 0, libc::SEEK_SET) };
                file_size = end as usize;
            }
        }
        // Reject 0-byte regular files/memfds so `mmap` never maps pages past EOF (SIGBUS).
        if file_size == 0 && fstat_ok && (st.st_mode & libc::S_IFMT) == libc::S_IFREG {
            return None;
        }
        // Never request an mmap length exceeding an imported dma-buf's actual size
        // (dma-buf mmap fails with EINVAL if len > dmabuf->size, e.g. under 16KB page rounding).
        let map_size = if file_size > 0 {
            file_size
        } else {
            try_align_up_page(size)?
        };
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                map_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED || ptr.is_null() {
            let err = std::io::Error::last_os_error();
            crate::stats::log_anomaly(
                "import_fd",
                &format!(
                    "mmap failed: fd={fd} req_size={size} file_size={file_size} map_size={map_size} err={err}"
                ),
            );
            return None;
        }
        Some(Self {
            ptr: ptr as *mut u8,
            size: map_size,
            mapped: false,
            fd: Some(fd),
            ahb: core::ptr::null_mut(),
            ahb_locked: false,
            ahb_planes: [AhbLockedPlane::default(); 3],
            ahb_plane_count: 0,
            ahb_format: 0,
            ahb_stride_pixels: 0,
            memory_object_id: mem_id,
            imported: true,
            is_uncached_external: false,
            host_owned: false,
        })
    }

    #[cfg(target_os = "android")]
    pub fn from_ahb_planes(
        ptr: *mut u8,
        size: usize,
        ahb: *mut c_void,
        ahb_planes: [AhbLockedPlane; 3],
        ahb_plane_count: u8,
        ahb_format: u32,
        ahb_stride_pixels: u32,
        ahb_locked: bool,
        fd: Option<i32>,
    ) -> Self {
        let is_uncached_external = ahb_plane_count <= 1
            && ahb_format != crate::android::AHARDWAREBUFFER_FORMAT_BLOB
            && !crate::android::is_ycbcr_ahb_format(ahb_format);
        Self {
            ptr,
            size,
            mapped: false,
            fd,
            ahb,
            ahb_locked,
            ahb_planes,
            ahb_plane_count,
            ahb_format,
            ahb_stride_pixels,
            memory_object_id: ahb as u64,
            imported: true,
            is_uncached_external,
            host_owned: false,
        }
    }

    pub fn export_fd(&self, handle_type: sys::VkExternalMemoryHandleTypeFlagBits) -> Option<i32> {
        let fd = self.fd?;
        if handle_type == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT {
            let udev = unsafe { libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
            if udev >= 0 {
                let req = UdmabufCreate {
                    memfd: fd as u32,
                    flags: UDMABUF_FLAGS_CLOEXEC,
                    offset: 0,
                    size: self.size as u64,
                };
                let dmabuf_fd = unsafe { libc::ioctl(udev, UDMABUF_CREATE_IOCTL as IoctlRequest, &req) };
                unsafe { libc::close(udev) };
                if dmabuf_fd >= 0 {
                    return Some(dmabuf_fd);
                }
            }
        }
        let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        (dup >= 0).then_some(dup)
    }
}

impl Drop for DeviceMemoryState {
    fn drop(&mut self) {
        if self.host_owned {
            return;
        }
        #[cfg(target_os = "android")]
        if !self.ahb.is_null() {
            if self.ahb_locked {
                unsafe { crate::android::release_ahb_memory(self.ahb) };
                self.ahb = core::ptr::null_mut();
                self.ptr = core::ptr::null_mut();
                self.size = 0;
                return;
            }
            if !self.ptr.is_null() && self.size > 0 {
                unsafe {
                    libc::munmap(self.ptr as *mut c_void, self.size);
                }
            }
            if let Some(fd) = self.fd.take() {
                if fd >= 0 {
                    unsafe {
                        crate::android::dmabuf_sync_fd(fd, true);
                        libc::close(fd);
                    }
                }
            }
            unsafe { crate::android::release_ahb_ref_only(self.ahb) };
            self.ahb = core::ptr::null_mut();
            self.ptr = core::ptr::null_mut();
            self.size = 0;
            return;
        }
        if !self.ptr.is_null() && self.size > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut c_void, self.size);
            }
        }
        if let Some(fd) = self.fd.take() {
            if fd >= 0 {
                unsafe { libc::close(fd) };
            }
        }
    }
}

#[derive(Copy, Clone)]
pub struct BufferState {
    pub size: u64,
    #[allow(dead_code)]
    pub usage: sys::VkBufferUsageFlags,
    pub protected: bool,
    pub bound_ptr: *mut u8,
    pub bound_size: u64,
}

unsafe impl Send for BufferState {}
unsafe impl Sync for BufferState {}

pub type ShaderCacheKey = (String, Vec<(u32, u64)>, Vec<(u32, u32, u32)>);

pub struct ShaderModuleState {
    pub words: Vec<u32>,
    pub vs_cache: Mutex<HashMap<ShaderCacheKey, Arc<CompiledVertexShader>>>,
    pub gs_cache: Mutex<HashMap<ShaderCacheKey, Arc<CompiledGeometryShader>>>,
    pub fs_cache: Mutex<HashMap<ShaderCacheKey, Arc<CompiledFragmentShader>>>,
    pub cs_cache: Mutex<HashMap<ShaderCacheKey, Arc<CompiledComputeShader>>>,
}

impl ShaderModuleState {
    pub fn new(words: Vec<u32>) -> Self {
        Self {
            words,
            vs_cache: Mutex::new(HashMap::new()),
            gs_cache: Mutex::new(HashMap::new()),
            fs_cache: Mutex::new(HashMap::new()),
            cs_cache: Mutex::new(HashMap::new()),
        }
    }
}

#[derive(Copy, Clone)]
pub struct SamplerState(pub DescriptorSamplerBinding);

pub const MAX_INLINE_UBO_SLAB_BYTES: usize = 1024;

#[derive(Clone)]
pub struct DescriptorSetLayoutState {
    pub id: u64,
    #[allow(dead_code)]
    pub binding_count: u32,
    /// Dense slot indices (in Vulkan dynamic-offset binding order) that consume dynamic offsets.
    pub dynamic_bindings: [u32; MAX_BINDINGS_PER_SET],
    pub dynamic_count: usize,
    /// Immutable samplers baked into layout bindings (`VK_DESCRIPTOR_TYPE_SAMPLER` / `COMBINED_IMAGE_SAMPLER`).
    pub immutable_samplers: [Option<DescriptorSamplerBinding>; MAX_BINDINGS_PER_SET],
    /// Optional remapping from arbitrary/overlapping Vulkan binding numbers `(vk_binding, dense_base, count)`
    /// sorted ascending by `vk_binding`. Empty (`sparse_count == 0`) for standard dense 0..16 layouts.
    pub sparse_bindings: [(u32, u8, u8); MAX_BINDINGS_PER_SET],
    pub sparse_count: u8,
    /// Extended binding remap `(vk_binding, dense_base, count)` sorted ascending by `vk_binding`
    /// for layouts with `> MAX_BINDINGS_PER_SET` slots/bindings or variable descriptor counts.
    pub ext_bindings: Option<Arc<Vec<(u32, u32, u32)>>>,
    /// Immutable samplers for extended layouts `(dense_slot, sampler)`.
    pub ext_immutable_samplers: Option<Arc<Vec<(u32, DescriptorSamplerBinding)>>>,
    /// Total descriptor slots in the layout (using declared max count for any variable binding).
    pub total_slots: u32,
    /// `VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT` metadata (always the highest binding).
    pub has_variable_count: bool,
    pub variable_binding: u32,
    pub variable_base_slot: u32,
    pub variable_is_inline: bool,
    /// Inline uniform block byte offset and byte size within a set's `MAX_INLINE_UBO_SLAB_BYTES` slab.
    pub inline_offsets: [u16; MAX_BINDINGS_PER_SET],
    pub inline_sizes: [u16; MAX_BINDINGS_PER_SET],
    pub inline_mask: u16,
    pub has_immutable_samplers: bool,
}

impl Default for DescriptorSetLayoutState {
    fn default() -> Self {
        Self {
            id: 0,
            binding_count: 0,
            dynamic_bindings: [0; MAX_BINDINGS_PER_SET],
            dynamic_count: 0,
            immutable_samplers: [None; MAX_BINDINGS_PER_SET],
            sparse_bindings: [(0, 0, 0); MAX_BINDINGS_PER_SET],
            sparse_count: 0,
            ext_bindings: None,
            ext_immutable_samplers: None,
            total_slots: 0,
            has_variable_count: false,
            variable_binding: 0,
            variable_base_slot: 0,
            variable_is_inline: false,
            inline_offsets: [0; MAX_BINDINGS_PER_SET],
            inline_sizes: [0; MAX_BINDINGS_PER_SET],
            inline_mask: 0,
            has_immutable_samplers: false,
        }
    }
}

pub struct PipelineLayoutState {
    #[allow(dead_code)]
    pub set_layout_count: u32,
    /// Snapshotted set layouts per set slot so `vkCmdPushDescriptorSet` survives DSL destruction.
    pub set_layouts: [Option<Arc<DescriptorSetLayoutState>>; MAX_DESCRIPTOR_SETS],
    /// `(set, vk_binding, dense_slot)` pairs for any set in this layout whose bindings are remapped.
    pub binding_remap: Vec<(u32, u32, u32)>,
}

pub struct DescriptorPoolState {
    #[allow(dead_code)]
    pub max_sets: u32,
    pub allocated_sets: Vec<GenHandle>,
}

pub struct DescriptorSetState {
    pub layout: GenHandle,
    /// Per-set monotonic update counter bumped via plain Relaxed load + Release store on
    /// `vkUpdateDescriptorSets` / `vkUpdateDescriptorSetWithTemplate` (externally synchronized
    /// per Vulkan §14.2.5) — avoids a global `lock xadd` and lets CP cache reuse check per-set
    /// staleness lock-free.
    pub update_version: AtomicU64,
    pub buffers: [DescriptorBufferBinding; MAX_BINDINGS_PER_SET],
    /// Total remaining bytes in the underlying VkBuffer starting at `VkDescriptorBufferInfo.offset`,
    /// needed for dynamic UBO/SSBO offsets (`offset + dynamicOffset + range <= bound_size`).
    pub buffer_avail_sizes: [u64; MAX_BINDINGS_PER_SET],
    /// True if `VkDescriptorBufferInfo.range == VK_WHOLE_SIZE`.
    pub buffer_whole_size: [bool; MAX_BINDINGS_PER_SET],
    pub images: [DescriptorImageBinding; MAX_BINDINGS_PER_SET],
    pub samplers: [DescriptorSamplerBinding; MAX_BINDINGS_PER_SET],
    pub has_immutable_sampler: [bool; MAX_BINDINGS_PER_SET],
    /// Bitmasks of bindings populated in this descriptor set (`bit b` = binding `b`),
    /// avoiding full 16-slot `DescriptorImageBinding` copies on every draw.
    pub buffers_mask: u16,
    pub images_mask: u16,
    pub samplers_mask: u16,
    /// Copied from layout on allocation so writes/copies/binds survive layout destruction.
    pub dynamic_bindings: [u32; MAX_BINDINGS_PER_SET],
    pub dynamic_count: u8,
    pub sparse_bindings: [(u32, u8, u8); MAX_BINDINGS_PER_SET],
    pub sparse_count: u8,
    pub ext_bindings: Option<Arc<Vec<(u32, u32, u32)>>>,
    /// Heap-backed extended descriptor storage for sets with `> MAX_BINDINGS_PER_SET` slots.
    /// `None` for standard `<= 16`-slot sets (zero heap alloc / zero Arc overhead).
    pub ext: Option<Arc<DescriptorSetExtStorage>>,
    pub total_slots: u32,
    pub inline_offsets: [u16; MAX_BINDINGS_PER_SET],
    pub inline_sizes: [u16; MAX_BINDINGS_PER_SET],
    pub inline_mask: u16,
    /// Per-set copy-on-write inline uniform block storage (lazily allocated only when
    /// `inline_mask != 0`). Snapshotted by `Arc` clone into `ComputeDispatchState` /
    /// `GraphicsDrawState` so concurrent host descriptor updates never race in-flight workers
    /// and allocation works beyond `MAX_DESC_SETS` slots.
    pub inline_ubo: Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>,
}

impl DescriptorSetState {
    /// Lazily allocate the per-set inline UBO slab (if `inline_mask != 0`) and wire all
    /// inline binding buffer pointers to it.
    pub fn init_inline_ubo(&mut self) {
        if self.inline_mask == 0 {
            return;
        }
        let slab = self
            .inline_ubo
            .get_or_insert_with(|| Arc::new([0u8; MAX_INLINE_UBO_SLAB_BYTES]));
        let base_ptr = slab.as_ptr() as *mut u8;
        let mut m = self.inline_mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let off = self.inline_offsets[b] as usize;
            let sz = self.inline_sizes[b] as usize;
            if off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                self.buffers[b] = DescriptorBufferBinding {
                    ptr: unsafe { base_ptr.add(off) },
                    size: sz as u64,
                };
                self.buffer_avail_sizes[b] = sz as u64;
                self.buffer_whole_size[b] = false;
                self.buffers_mask |= 1u16 << b;
            }
        }
    }

    /// Copy-on-write update into an inline UBO binding, refreshing all inline binding pointers
    /// if `Arc::make_mut` cloned a new backing slab while workers held the previous snapshot.
    pub fn write_inline_ubo(&mut self, binding_idx: usize, byte_off: usize, src: &[u8]) {
        if binding_idx >= MAX_BINDINGS_PER_SET
            || (self.inline_mask & (1u16 << binding_idx)) == 0
            || src.is_empty()
        {
            return;
        }
        let base_off = self.inline_offsets[binding_idx] as usize;
        let max_sz = self.inline_sizes[binding_idx] as usize;
        if byte_off >= max_sz || base_off.saturating_add(max_sz) > MAX_INLINE_UBO_SLAB_BYTES {
            return;
        }
        let copy_n = src.len().min(max_sz - byte_off);
        if copy_n == 0 {
            return;
        }
        let slab_arc = self
            .inline_ubo
            .get_or_insert_with(|| Arc::new([0u8; MAX_INLINE_UBO_SLAB_BYTES]));
        let slab_mut = Arc::make_mut(slab_arc);
        slab_mut[base_off + byte_off..base_off + byte_off + copy_n].copy_from_slice(&src[..copy_n]);
        let base_ptr = slab_mut.as_mut_ptr();
        let mut m = self.inline_mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let off = self.inline_offsets[b] as usize;
            let sz = self.inline_sizes[b] as usize;
            if off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                self.buffers[b] = DescriptorBufferBinding {
                    ptr: unsafe { base_ptr.add(off) },
                    size: sz as u64,
                };
                self.buffer_avail_sizes[b] = sz as u64;
                self.buffer_whole_size[b] = false;
                self.buffers_mask |= 1u16 << b;
            }
        }
    }
}

impl Clone for DescriptorSetState {
    fn clone(&self) -> Self {
        Self {
            layout: self.layout,
            update_version: AtomicU64::new(self.update_version.load(Ordering::Relaxed)),
            buffers: self.buffers,
            buffer_avail_sizes: self.buffer_avail_sizes,
            buffer_whole_size: self.buffer_whole_size,
            images: self.images,
            samplers: self.samplers,
            has_immutable_sampler: self.has_immutable_sampler,
            buffers_mask: self.buffers_mask,
            images_mask: self.images_mask,
            samplers_mask: self.samplers_mask,
            dynamic_bindings: self.dynamic_bindings,
            dynamic_count: self.dynamic_count,
            sparse_bindings: self.sparse_bindings,
            sparse_count: self.sparse_count,
            ext_bindings: self.ext_bindings.clone(),
            ext: self.ext.clone(),
            total_slots: self.total_slots,
            inline_offsets: self.inline_offsets,
            inline_sizes: self.inline_sizes,
            inline_mask: self.inline_mask,
            inline_ubo: self.inline_ubo.clone(),
        }
    }
}

impl DescriptorSetState {
    /// Bump this set's version counter without a locked RMW instruction.
    /// Caller holds exclusive access to this `DescriptorSetState` per Vulkan §14.2.5.
    #[inline(always)]
    pub fn bump_version(&self) {
        let next = self.update_version.load(Ordering::Relaxed).wrapping_add(1);
        self.update_version.store(next, Ordering::Release);
    }

    /// Reset metadata & drop optional heap allocations in-place so the backing ~7 KiB
    /// descriptor slot arrays can be reused by `ConcurrentSlab::alloc_reused` without zeroing
    /// or moving untouched slots. Every reader checks `buffers_mask`/`images_mask`/`samplers_mask`.
    #[inline]
    pub fn reset_for_reuse(&mut self) {
        self.layout = GenHandle::NULL;
        self.bump_version();
        self.buffers_mask = 0;
        self.images_mask = 0;
        self.samplers_mask = 0;
        self.has_immutable_sampler = [false; MAX_BINDINGS_PER_SET];
        self.dynamic_count = 0;
        self.sparse_count = 0;
        self.ext_bindings = None;
        self.ext = None;
        self.total_slots = 0;
        self.inline_mask = 0;
        self.inline_ubo = None;
    }

    #[inline]
    pub fn slot_capacity(&self) -> usize {
        if self.ext.is_some() {
            self.total_slots as usize
        } else {
            MAX_BINDINGS_PER_SET
        }
    }

    /// Map `(vk_binding, elem)` (where `elem = dstArrayElement + d`) to a dense slot index,
    /// handling extended bindings, sparse binding numbers, and consecutive-binding overflow per
    /// Vulkan §14.2.5.
    #[inline]
    pub fn map_binding(&self, vk_binding: u32, elem: u32) -> usize {
        if let Some(ref ext_b) = self.ext_bindings {
            let start = ext_b.partition_point(|e| e.0 < vk_binding);
            let mut i = start;
            let mut rem = elem as usize;
            while i < ext_b.len() {
                let (_, base, cnt) = ext_b[i];
                let cnt = cnt as usize;
                if rem < cnt {
                    return (base as usize).saturating_add(rem);
                }
                rem -= cnt;
                i += 1;
            }
            return usize::MAX;
        }
        if self.sparse_count == 0 {
            return (vk_binding as usize).saturating_add(elem as usize);
        }
        let n = self.sparse_count as usize;
        let mut start = None;
        for i in 0..n {
            if self.sparse_bindings[i].0 >= vk_binding {
                start = Some(i);
                break;
            }
        }
        let Some(mut i) = start else {
            return MAX_BINDINGS_PER_SET;
        };
        let mut rem = elem as usize;
        while i < n {
            let (_, base, cnt) = self.sparse_bindings[i];
            let cnt = cnt as usize;
            if rem < cnt {
                return (base as usize).saturating_add(rem);
            }
            rem -= cnt;
            i += 1;
        }
        MAX_BINDINGS_PER_SET
    }

    #[inline]
    pub fn write_buffer(
        &mut self,
        slot: usize,
        binding: DescriptorBufferBinding,
        avail: u64,
        whole: bool,
    ) {
        if slot < MAX_BINDINGS_PER_SET {
            self.buffers[slot] = binding;
            self.buffer_avail_sizes[slot] = avail;
            self.buffer_whole_size[slot] = whole;
            if !binding.ptr.is_null() {
                self.buffers_mask |= 1u16 << slot;
            } else {
                self.buffers_mask &= !(1u16 << slot);
            }
        }
        if let Some(ref ext) = self.ext {
            if slot < self.total_slots as usize {
                if binding.ptr.is_null() && ext.buffers.len() == 0 {
                    return;
                }
                ext.buffers.set(slot, binding);
                ext.buffer_avail_sizes.set(slot, avail);
                ext.buffer_whole_size.set(slot, whole);
            }
        }
    }

    #[inline]
    pub fn write_image(&mut self, slot: usize, binding: DescriptorImageBinding) {
        self.write_image_ref(slot, &binding);
    }

    /// Write an image descriptor by reference (avoiding passing ~360B `DescriptorImageBinding`
    /// by value on the stack).
    #[inline]
    pub fn write_image_ref(&mut self, slot: usize, binding: &DescriptorImageBinding) {
        if slot < MAX_BINDINGS_PER_SET {
            self.images[slot] = *binding;
            if !binding.ptr.is_null() {
                self.images_mask |= 1u16 << slot;
            } else {
                self.images_mask &= !(1u16 << slot);
            }
        }
        if let Some(ref ext) = self.ext {
            if slot < self.total_slots as usize {
                if binding.ptr.is_null() && ext.images.len() == 0 {
                    return;
                }
                ext.images.set(slot, *binding);
            }
        }
    }

    #[inline]
    pub fn write_sampler(&mut self, slot: usize, binding: DescriptorSamplerBinding) {
        self.write_sampler_ref(slot, &binding);
    }

    #[inline]
    pub fn write_sampler_ref(&mut self, slot: usize, binding: &DescriptorSamplerBinding) {
        let is_imm = if let Some(ref ext_arc) = self.ext {
            ext_arc
                .has_immutable_sampler
                .get(slot)
                .unwrap_or(false)
        } else if slot < MAX_BINDINGS_PER_SET {
            self.has_immutable_sampler[slot]
        } else {
            return;
        };
        if is_imm {
            return;
        }
        if slot < MAX_BINDINGS_PER_SET {
            self.samplers[slot] = *binding;
            self.samplers_mask |= 1u16 << slot;
        }
        if let Some(ref ext) = self.ext {
            if slot < self.total_slots as usize {
                ext.samplers.set(slot, *binding);
            }
        }
    }

    #[inline]
    pub fn write_immutable_sampler(&mut self, slot: usize, binding: DescriptorSamplerBinding) {
        if slot < MAX_BINDINGS_PER_SET {
            self.samplers[slot] = binding;
            self.has_immutable_sampler[slot] = true;
            self.samplers_mask |= 1u16 << slot;
        }
        if let Some(ref ext) = self.ext {
            if slot < self.total_slots as usize {
                ext.samplers.set(slot, binding);
                ext.has_immutable_sampler.set(slot, true);
            }
        }
    }

    #[inline]
    pub fn copy_slot_from(&mut self, d_idx: usize, src: &DescriptorSetState, s_idx: usize) {
        // Common fast path: standard `<= 16`-slot descriptor sets (no extended storage).
        // Avoids writing ~340 bytes of default DescriptorImageBinding/DescriptorSamplerBinding
        // when those slots are empty (every reader checks buffers_mask/images_mask/samplers_mask).
        if self.ext.is_none() && src.ext.is_none() {
            if d_idx >= MAX_BINDINGS_PER_SET || s_idx >= MAX_BINDINGS_PER_SET {
                return;
            }
            let s_bit = 1u16 << s_idx;
            let d_bit = 1u16 << d_idx;
            if (src.buffers_mask & s_bit) != 0 {
                self.buffers[d_idx] = src.buffers[s_idx];
                self.buffer_avail_sizes[d_idx] = src.buffer_avail_sizes[s_idx];
                self.buffer_whole_size[d_idx] = src.buffer_whole_size[s_idx];
                self.buffers_mask |= d_bit;
            } else {
                self.buffers_mask &= !d_bit;
            }
            if (src.images_mask & s_bit) != 0 {
                self.images[d_idx] = src.images[s_idx];
                self.images_mask |= d_bit;
            } else {
                self.images_mask &= !d_bit;
            }
            if (src.samplers_mask & s_bit) != 0 {
                if !self.has_immutable_sampler[d_idx] {
                    self.samplers[d_idx] = src.samplers[s_idx];
                    self.samplers_mask |= d_bit;
                }
            } else if !self.has_immutable_sampler[d_idx] {
                self.samplers_mask &= !d_bit;
            }
            return;
        }

        let (buf, avail, whole, has_buf) = if let Some(ref src_ext) = src.ext {
            if let Some(b) = src_ext.buffers.get(s_idx) {
                (
                    b,
                    src_ext.buffer_avail_sizes.get(s_idx).unwrap_or(0),
                    src_ext.buffer_whole_size.get(s_idx).unwrap_or(false),
                    !b.ptr.is_null(),
                )
            } else {
                (DescriptorBufferBinding::default(), 0, false, false)
            }
        } else if s_idx < MAX_BINDINGS_PER_SET {
            if (src.buffers_mask & (1u16 << s_idx)) != 0 {
                (
                    src.buffers[s_idx],
                    src.buffer_avail_sizes[s_idx],
                    src.buffer_whole_size[s_idx],
                    true,
                )
            } else {
                (DescriptorBufferBinding::default(), 0, false, false)
            }
        } else {
            (DescriptorBufferBinding::default(), 0, false, false)
        };
        if has_buf
            || d_idx < MAX_BINDINGS_PER_SET
            || self
                .ext
                .as_ref()
                .is_some_and(|e| d_idx < e.buffers.len())
        {
            self.write_buffer(d_idx, buf, avail, whole);
            if d_idx < MAX_BINDINGS_PER_SET {
                if has_buf {
                    self.buffers_mask |= 1u16 << d_idx;
                } else {
                    self.buffers_mask &= !(1u16 << d_idx);
                }
            }
        }

        let (img, has_img) = if let Some(ref src_ext) = src.ext {
            if let Some(im) = src_ext.images.get(s_idx) {
                (im, !im.ptr.is_null())
            } else {
                (DescriptorImageBinding::default(), false)
            }
        } else if s_idx < MAX_BINDINGS_PER_SET {
            if (src.images_mask & (1u16 << s_idx)) != 0 {
                (src.images[s_idx], true)
            } else {
                (DescriptorImageBinding::default(), false)
            }
        } else {
            (DescriptorImageBinding::default(), false)
        };
        if has_img
            || d_idx < MAX_BINDINGS_PER_SET
            || self
                .ext
                .as_ref()
                .is_some_and(|e| d_idx < e.images.len())
        {
            self.write_image(d_idx, img);
            if d_idx < MAX_BINDINGS_PER_SET {
                if has_img {
                    self.images_mask |= 1u16 << d_idx;
                } else {
                    self.images_mask &= !(1u16 << d_idx);
                }
            }
        }

        let (samp, has_samp) = if let Some(ref src_ext) = src.ext {
            if let Some(s) = src_ext.samplers.get(s_idx) {
                (s, true)
            } else {
                (DescriptorSamplerBinding::default(), false)
            }
        } else if s_idx < MAX_BINDINGS_PER_SET {
            if (src.samplers_mask & (1u16 << s_idx)) != 0 {
                (src.samplers[s_idx], true)
            } else {
                (DescriptorSamplerBinding::default(), false)
            }
        } else {
            (DescriptorSamplerBinding::default(), false)
        };
        if has_samp {
            self.write_sampler(d_idx, samp);
        } else {
            let dst_imm = if let Some(ref ext_arc) = self.ext {
                ext_arc
                    .has_immutable_sampler
                    .get(d_idx)
                    .unwrap_or(false)
            } else if d_idx < MAX_BINDINGS_PER_SET {
                self.has_immutable_sampler[d_idx]
            } else {
                true
            };
            if !dst_imm {
                if d_idx < MAX_BINDINGS_PER_SET {
                    self.samplers[d_idx] = DescriptorSamplerBinding::default();
                    self.samplers_mask &= !(1u16 << d_idx);
                }
                if let Some(ref ext) = self.ext {
                    if d_idx < ext.samplers.len() {
                        ext.samplers.set(d_idx, DescriptorSamplerBinding::default());
                    }
                }
            }
        }
    }
}

impl Default for DescriptorSetState {
    fn default() -> Self {
        Self {
            layout: GenHandle::NULL,
            update_version: AtomicU64::new(1),
            buffers: [DescriptorBufferBinding::default(); MAX_BINDINGS_PER_SET],
            buffer_avail_sizes: [0; MAX_BINDINGS_PER_SET],
            buffer_whole_size: [false; MAX_BINDINGS_PER_SET],
            images: [DescriptorImageBinding::default(); MAX_BINDINGS_PER_SET],
            samplers: [DescriptorSamplerBinding::default(); MAX_BINDINGS_PER_SET],
            has_immutable_sampler: [false; MAX_BINDINGS_PER_SET],
            buffers_mask: 0,
            images_mask: 0,
            samplers_mask: 0,
            dynamic_bindings: [0; MAX_BINDINGS_PER_SET],
            dynamic_count: 0,
            sparse_bindings: [(0, 0, 0); MAX_BINDINGS_PER_SET],
            sparse_count: 0,
            ext_bindings: None,
            ext: None,
            total_slots: 0,
            inline_offsets: [0; MAX_BINDINGS_PER_SET],
            inline_sizes: [0; MAX_BINDINGS_PER_SET],
            inline_mask: 0,
            inline_ubo: None,
        }
    }
}

#[derive(Clone)]
pub struct DescriptorUpdateTemplateState {
    pub entries: Arc<[sys::VkDescriptorUpdateTemplateEntry]>,
    #[allow(dead_code)]
    pub template_type: sys::VkDescriptorUpdateTemplateType,
    pub pipeline_bind_point: sys::VkPipelineBindPoint,
    pub pipeline_layout: GenHandle,
    #[allow(dead_code)]
    pub set: u32,
    pub push_dsl_id: u64,
}

pub struct PrivateDataSlotState {
    pub entries: Mutex<HashMap<(u32, u64), u64>>,
}

impl Default for PrivateDataSlotState {
    fn default() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }
}

pub struct PipelineCacheState {
    pub keys: Mutex<HashSet<u64>>,
    /// The shaders of its pipelines, by `code_hash`: their compiled code is the cache's data.
    pub shaders: Mutex<BTreeSet<[u8; 32]>>,
}

impl PipelineCacheState {
    pub fn add_pipeline(&self, key: u64, pipeline: &PipelineState) {
        self.keys.lock().unwrap().insert(key);
        let mut shaders = self.shaders.lock().unwrap();
        shaders.extend(pipeline.compute.as_ref().map(|s| s.code_hash));
        if let Some(part) = &pipeline.graphics_library {
            shaders.extend(part.vs.as_ref().map(|s| s.code_hash));
            shaders.extend(part.gs.as_ref().map(|s| s.code_hash));
            shaders.extend(part.fs.as_ref().map(|s| s.code_hash));
        }
    }
}

impl Default for PipelineCacheState {
    fn default() -> Self {
        Self {
            keys: Mutex::new(HashSet::new()),
            shaders: Mutex::new(BTreeSet::new()),
        }
    }
}

#[derive(Clone)]
pub struct PipelineBinaryState {
    pub key: [u8; 32],
    pub data: Vec<u8>,
}

pub struct PipelineState {
    pub compute: Option<Arc<CompiledComputeShader>>,
    pub graphics: Option<Arc<GraphicsPipelineState>>,
    pub graphics_library: Option<Arc<GraphicsPipelineLibraryPart>>,
    pub captured_binary: Mutex<Option<PipelineBinaryState>>,
}

// ============================================================================
// Fixed-Size Zero-Alloc Compute Unit Array & Wave Execution Arena
// ============================================================================

#[repr(C, align(64))]
pub struct AlignedBytes<const N: usize>(pub [u8; N]);

impl<const N: usize> AlignedBytes<N> {
    pub fn new_zeroed_box() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

/// Dedicated Compute Unit (CU) exclusively owned by a single worker thread (or the CP
/// inline fallback slot), holding its own 64-byte-aligned 64 KiB LDS and coroutine spill slab.
pub struct ComputeUnit {
    pub lds: Box<AlignedBytes<CU_LDS_BYTES>>,
    pub spill: Box<AlignedBytes<CU_SPILL_BYTES>>,
}

impl ComputeUnit {
    pub fn new() -> Self {
        Self {
            lds: AlignedBytes::<CU_LDS_BYTES>::new_zeroed_box(),
            spill: AlignedBytes::<CU_SPILL_BYTES>::new_zeroed_box(),
        }
    }
}

pub struct ComputeDispatchState {
    pub shader: Option<Arc<CompiledComputeShader>>,
    pub descriptors: DescriptorTable,
    pub populated_buf_masks: [u16; MAX_DESCRIPTOR_SETS],
    pub populated_img_masks: [u16; MAX_DESCRIPTOR_SETS],
    pub populated_samp_masks: [u16; MAX_DESCRIPTOR_SETS],
    pub ext_desc_refs: [Option<Arc<DescriptorSetExtStorage>>; MAX_DESCRIPTOR_SETS],
    pub inline_ubo_refs: [Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>; MAX_DESCRIPTOR_SETS],
    pub push_constants: [u8; MAX_PUSH_CONSTANT_BYTES],
    pub push_constants_size: u32,
    pub base_workgroups: [u32; 3],
    pub num_workgroups: [u32; 3],
    pub total_wgs: u64,
    pub wg_invocations: u32,
    pub wave_width: u32,
    pub next_wg: CachePadded<AtomicU64>,
}

impl Default for ComputeDispatchState {
    fn default() -> Self {
        Self {
            shader: None,
            descriptors: DescriptorTable::default(),
            populated_buf_masks: [0; MAX_DESCRIPTOR_SETS],
            populated_img_masks: [0; MAX_DESCRIPTOR_SETS],
            populated_samp_masks: [0; MAX_DESCRIPTOR_SETS],
            ext_desc_refs: core::array::from_fn(|_| None),
            inline_ubo_refs: core::array::from_fn(|_| None),
            push_constants: [0u8; MAX_PUSH_CONSTANT_BYTES],
            push_constants_size: 0,
            base_workgroups: [0, 0, 0],
            num_workgroups: [1, 1, 1],
            total_wgs: 1,
            wg_invocations: 1,
            wave_width: 16,
            next_wg: CachePadded(AtomicU64::new(0)),
        }
    }
}

#[derive(Copy, Clone, Default)]
pub struct ComputeWaveJob {
    pub state_slot: u32,
    pub workgroup_id: [u32; 3],
    pub local_linear_base: u32,
    pub exec_mask: u64,
}

/// Pre-allocated fixed-size arena holding compute state snapshots, wave job slots, and
/// the fixed Compute Unit (CU) array (`num_workers + 1` CUs: one per worker + CP fallback).
/// Zero heap allocation during `vkCmdDispatch` execution across all worker threads.
pub struct ComputeArena {
    states: Box<[UnsafeCell<ComputeDispatchState>; STATE_RING_CAP]>,
    waves: Box<[UnsafeCell<ComputeWaveJob>; WAVE_RING_CAP]>,
    free_wave_slots: BoundedRing<u32, WAVE_RING_CAP>,
    cus: Box<[UnsafeCell<ComputeUnit>]>,
    num_workers: usize,
}

unsafe impl Send for ComputeArena {}
unsafe impl Sync for ComputeArena {}

impl ComputeArena {
    pub fn new(num_workers: usize) -> Arc<Self> {
        let num_workers = num_workers.max(1);
        let mut states_v: Vec<UnsafeCell<ComputeDispatchState>> =
            Vec::with_capacity(STATE_RING_CAP);
        for _ in 0..STATE_RING_CAP {
            states_v.push(UnsafeCell::new(ComputeDispatchState::default()));
        }
        let states_raw = Box::into_raw(states_v.into_boxed_slice())
            as *mut [UnsafeCell<ComputeDispatchState>; STATE_RING_CAP];

        let mut waves_v: Vec<UnsafeCell<ComputeWaveJob>> = Vec::with_capacity(WAVE_RING_CAP);
        for _ in 0..WAVE_RING_CAP {
            waves_v.push(UnsafeCell::new(ComputeWaveJob::default()));
        }
        let waves_raw = Box::into_raw(waves_v.into_boxed_slice())
            as *mut [UnsafeCell<ComputeWaveJob>; WAVE_RING_CAP];

        let free_wave_slots = BoundedRing::new_boxed();
        for i in 0..WAVE_RING_CAP as u32 {
            let _ = free_wave_slots.try_push(i);
        }

        let mut cus_v = Vec::with_capacity(num_workers + 1);
        for _ in 0..=num_workers {
            cus_v.push(UnsafeCell::new(ComputeUnit::new()));
        }

        Arc::new(Self {
            states: unsafe { Box::from_raw(states_raw) },
            waves: unsafe { Box::from_raw(waves_raw) },
            free_wave_slots,
            cus: cus_v.into_boxed_slice(),
            num_workers,
        })
    }

    #[inline]
    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// Dedicated CU index reserved exclusively for CP thread inline backpressure execution.
    #[inline]
    pub fn cp_cu_id(&self) -> usize {
        self.num_workers
    }

    /// Borrow state slot mutably for zero-stack-copy in-place population.
    pub unsafe fn state_mut(&self, slot: usize) -> &mut ComputeDispatchState {
        &mut *self.states[slot].get()
    }

    /// Acquire a free wave slot, populate it, and return its index.
    pub fn alloc_wave(&self, job: ComputeWaveJob) -> Option<u32> {
        let slot = self.free_wave_slots.try_pop()?;
        unsafe {
            *self.waves[slot as usize].get() = job;
        }
        Some(slot)
    }

    /// Dispatch a `BackendShader` job payload (either CU workgroup-pull or Tier 0 wave slot).
    #[inline]
    pub fn execute_backend_job(&self, cu_id: usize, payload_index: u32) {
        if (payload_index & CU_WORKGROUP_JOB_TAG) != 0 {
            let state_slot = (payload_index & !CU_WORKGROUP_JOB_TAG) as usize;
            self.execute_cu_workgroups(cu_id, state_slot);
        } else {
            self.execute_wave_slot(cu_id, payload_index);
        }
    }

    /// Execute workgroups on `cu_id` by atomically pulling `next_wg` until `total_wgs`.
    /// Runs an entire workgroup on one CU so 64 KiB LDS stays hot in L1/L2 cache with zero
    /// cross-core coherence traffic and full cooperative `OpControlBarrier` phase-stepping.
    pub fn execute_cu_workgroups(&self, cu_id: usize, state_slot: usize) {
        let cu = unsafe { &mut *self.cus[cu_id.min(self.cus.len() - 1)].get() };
        let state = unsafe { &*self.states[state_slot].get() };
        let Some(ref shader) = state.shader else {
            return;
        };

        let total_wgs = state.total_wgs;
        let wg_inv = state.wg_invocations;
        let wave_width = state.wave_width;
        let gx = state.num_workgroups[0].max(1) as u64;
        let gy = state.num_workgroups[1].max(1) as u64;
        let gxy = gx * gy;

        let lds_bytes = (shader.workgroup_mem_bytes as usize).min(CU_LDS_BYTES);
        let spill_stride = shader.spill_frame_bytes as u32;
        let total_strips = ((wg_inv + 3) / 4) as usize;
        let needed_spill = total_strips.saturating_mul(spill_stride as usize);

        // Zero-alloc for all shaders fitting within the pre-allocated 2 MiB CU spill slab;
        // fallback heap buffer only if a pathological shader exceeds 512 spilled SIMD vars.
        let mut overflow_spill: Vec<u8> = if shader.has_control_barrier && needed_spill > CU_SPILL_BYTES
        {
            vec![0u8; needed_spill]
        } else {
            Vec::new()
        };
        let spill_base_ptr = if !overflow_spill.is_empty() {
            overflow_spill.as_mut_ptr()
        } else {
            cu.spill.0.as_mut_ptr()
        };

        // Guided self-scheduling: pull large contiguous chunks (up to 32 WGs) early in a
        // dispatch for L1/L2 locality and low atomic traffic, then smoothly taper down to 1 WG
        // near the tail so all 32 cores finish barriers within ~1 WG instead of leaving 31 cores
        // waiting on a 10+ WG straggler chunk.
        let num_workers = self.cus.len().max(1) as u64;
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };

        loop {
            let approx_cur = state.next_wg.load(Ordering::Relaxed);
            if approx_cur >= total_wgs {
                break;
            }
            let rem = total_wgs - approx_cur;
            let wg_chunk = (rem / (num_workers * 4)).clamp(1, 32);
            let wg_start = state.next_wg.fetch_add(wg_chunk, Ordering::AcqRel);
            if wg_start >= total_wgs {
                break;
            }
            let wg_end = (wg_start + wg_chunk).min(total_wgs);
            for wg_idx in wg_start..wg_end {
                let wz = state.base_workgroups[2].wrapping_add((wg_idx / gxy) as u32);
                let rem = wg_idx % gxy;
                let wy = state.base_workgroups[1].wrapping_add((rem / gx) as u32);
                let wx = state.base_workgroups[0].wrapping_add((rem % gx) as u32);

                if lds_bytes > 0 {
                    cu.lds.0[..lds_bytes].fill(0);
                }

                if !shader.has_control_barrier {
                    // Tier 1: Barrier-free workgroup — run all waves straight through on this CU.
                    let mut base = 0u32;
                    while base < wg_inv {
                        let lanes = (wg_inv - base).min(wave_width);
                        let exec_mask = if lanes == 64 {
                            u64::MAX
                        } else {
                            (1u64 << lanes) - 1
                        };
                        let mut ctx = ComputeWaveContext {
                            wave_width,
                            local_linear_base: base,
                            exec_mask,
                            workgroup_id: [wx, wy, wz],
                            _pad0: 0,
                            num_workgroups: state.num_workgroups,
                            _pad1: 0,
                            local_size: shader.local_size,
                            _pad2: 0,
                            descriptors: &state.descriptors as *const DescriptorTable,
                            push_constants: state.push_constants.as_ptr(),
                            push_constants_size: state.push_constants_size,
                            resume_phase: 0,
                            workgroup_mem: cu.lds.0.as_mut_ptr(),
                            workgroup_mem_size: CU_LDS_BYTES as u32,
                            spill_stride: 0,
                            spill_ptr: core::ptr::null_mut(),
                        };
                        unsafe {
                            (shader.entry_fn)(&mut ctx);
                        }
                        base += wave_width;
                    }
                } else {
                    // Tier 2: Cooperative coroutine phase-stepping across all waves/strips of this WG.
                    let mut phase = 0u32;
                    loop {
                        let mut next_phase = 0u32;
                        let mut base = 0u32;
                        while base < wg_inv {
                            let lanes = (wg_inv - base).min(wave_width);
                            let exec_mask = if lanes == 64 {
                                u64::MAX
                            } else {
                                (1u64 << lanes) - 1
                            };
                            let strip_base = (base / 4) as usize;
                            let wave_spill_ptr = if spill_stride > 0 {
                                unsafe { spill_base_ptr.add(strip_base * (spill_stride as usize)) }
                            } else {
                                core::ptr::null_mut()
                            };
                            let mut ctx = ComputeWaveContext {
                                wave_width,
                                local_linear_base: base,
                                exec_mask,
                                workgroup_id: [wx, wy, wz],
                                _pad0: 0,
                                num_workgroups: state.num_workgroups,
                                _pad1: 0,
                                local_size: shader.local_size,
                                _pad2: 0,
                                descriptors: &state.descriptors as *const DescriptorTable,
                                push_constants: state.push_constants.as_ptr(),
                                push_constants_size: state.push_constants_size,
                                resume_phase: phase,
                                workgroup_mem: cu.lds.0.as_mut_ptr(),
                                workgroup_mem_size: CU_LDS_BYTES as u32,
                                spill_stride,
                                spill_ptr: wave_spill_ptr,
                            };
                            let yielded = unsafe { (shader.entry_fn)(&mut ctx) };
                            if yielded != 0 {
                                next_phase = yielded;
                            }
                            base += wave_width;
                        }
                        if next_phase == 0 {
                            break;
                        }
                        phase = next_phase;
                    }
                }
            }
        }
        if let Some(t0) = prof_t0 {
            crate::stats::record_compute_worker_ns(
                shader.entry_fn as usize,
                t0.elapsed().as_nanos() as u64,
            );
        }
    }

    /// Execute a single Tier 0 `ComputeWaveJob` stored at `slot` and immediately recycle `slot`.
    pub fn execute_wave_slot(&self, cu_id: usize, slot: u32) {
        let job = unsafe { *self.waves[slot as usize].get() };
        // Recycle the wave slot immediately before running the shader!
        let _ = self.free_wave_slots.try_push(slot);

        let cu = unsafe { &mut *self.cus[cu_id.min(self.cus.len() - 1)].get() };
        let state = unsafe { &*self.states[job.state_slot as usize].get() };
        let Some(ref shader) = state.shader else {
            return;
        };

        let mut ctx = ComputeWaveContext {
            wave_width: state.wave_width,
            local_linear_base: job.local_linear_base,
            exec_mask: job.exec_mask,
            workgroup_id: job.workgroup_id,
            _pad0: 0,
            num_workgroups: state.num_workgroups,
            _pad1: 0,
            local_size: shader.local_size,
            _pad2: 0,
            descriptors: &state.descriptors as *const DescriptorTable,
            push_constants: state.push_constants.as_ptr(),
            push_constants_size: state.push_constants_size,
            resume_phase: 0,
            workgroup_mem: cu.lds.0.as_mut_ptr(),
            workgroup_mem_size: CU_LDS_BYTES as u32,
            spill_stride: 0,
            spill_ptr: core::ptr::null_mut(),
        };
        unsafe {
            (shader.entry_fn)(&mut ctx);
        }
    }
}

// ============================================================================
// Device Pools Container (shared between Vulkan API and CP thread)
// ============================================================================

pub struct DevicePools {
    pub command_pools: Mutex<SlotPool<CommandPoolState, MAX_COMMAND_POOLS>>,
    pub fences: Mutex<SlotPool<Arc<FenceState>, MAX_FENCES>>,
    pub semaphores: Mutex<SlotPool<Arc<SemaphoreState>, MAX_SEMAPHORES>>,
    pub swapchains: Mutex<SlotPool<Arc<SwapchainState>, MAX_SWAPCHAINS>>,
    pub memories: Mutex<SlotPool<DeviceMemoryState, MAX_MEMORIES>>,
    pub buffers: ConcurrentSlab<BufferState, 8, 512>,
    pub buffer_views: ConcurrentSlab<BufferViewState, 8, 512>,
    pub images: Mutex<SlotPool<ImageState, MAX_IMAGES>>,
    pub image_views: ConcurrentSlab<ImageViewState, 8, 512>,
    pub render_passes: Mutex<SlotPool<Arc<RenderPassState>, MAX_RENDER_PASSES>>,
    pub framebuffers: Mutex<SlotPool<Arc<FramebufferState>, MAX_FRAMEBUFFERS>>,
    pub shader_modules: Mutex<SlotPool<ShaderModuleState, MAX_SHADER_MODULES>>,
    pub desc_set_layouts: Mutex<SlotPool<DescriptorSetLayoutState, MAX_DESC_SET_LAYOUTS>>,
    pub pipeline_layouts: Mutex<SlotPool<PipelineLayoutState, MAX_PIPELINE_LAYOUTS>>,
    pub desc_pools: Mutex<SlotPool<DescriptorPoolState, MAX_DESC_POOLS>>,
    pub desc_sets: ConcurrentSlab<DescriptorSetState, 6, 2048>,
    pub next_dsl_id: AtomicU64,
    pub retained_push_layouts: Mutex<HashMap<u64, Arc<DescriptorSetLayoutState>>>,
    pub desc_update_templates: ConcurrentSlab<DescriptorUpdateTemplateState, 6, 64>,
    pub samplers: ConcurrentSlab<SamplerState, 8, 512>,
    pub pipelines: Mutex<SlotPool<PipelineState, MAX_PIPELINES>>,
    pub pipeline_binaries: Mutex<SlotPool<PipelineBinaryState, MAX_PIPELINE_BINARIES>>,
    pub pipeline_binary_cache: Mutex<HashMap<[u8; 32], Vec<u8>>>,
    pub next_memory_object_id: AtomicU64,
    pub query_pools: Mutex<SlotPool<Arc<QueryPoolState>, MAX_QUERY_POOLS>>,
    pub events: Mutex<SlotPool<Arc<EventState>, MAX_EVENTS>>,
    pub private_data_slots: Mutex<SlotPool<PrivateDataSlotState, MAX_PRIVATE_DATA_SLOTS>>,
    pub deferred_ops: Mutex<SlotPool<Arc<DeferredOperationState>, MAX_DEFERRED_OPS>>,
    pub accel_structs: Mutex<SlotPool<AccelerationStructureState, MAX_ACCEL_STRUCTS>>,
    /// Monotonic epoch bumped whenever a buffer's backing memory is bound or a buffer is destroyed
    /// (invalidates the CP thread's cached resolved VB/IB pointers without taking `buffers` lock).
    pub buffer_epoch: AtomicU64,
    /// Monotonic epoch bumped whenever descriptor sets, images, views, samplers, buffers, or TLAS
    /// are mutated or destroyed (invalidates CP cached `GraphicsDrawState` slots lock-free).
    pub descriptor_epoch: AtomicU64,
    /// Monotonic epoch bumped ONLY while holding `desc_sets` mutex (using a plain Relaxed load +
    /// Release store instead of a `lock xadd` RMW on every `vkUpdateDescriptorSets`).
    pub desc_sets_write_epoch: AtomicU64,
    /// Monotonic epoch bumped whenever a pipeline is destroyed (invalidates CP bound handle cache).
    pub pipeline_epoch: AtomicU64,
}

impl DevicePools {
    /// Bump `desc_sets_write_epoch` without a locked RMW instruction; caller MUST hold `desc_sets`.
    #[inline(always)]
    pub fn bump_desc_sets_epoch_locked(&self) {
        let next = self
            .desc_sets_write_epoch
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        self.desc_sets_write_epoch.store(next, Ordering::Release);
    }

    /// Combined descriptor epoch read lock-free by the CP thread.
    #[inline(always)]
    pub fn combined_descriptor_epoch(&self) -> u64 {
        self.descriptor_epoch
            .load(Ordering::Acquire)
            .wrapping_add(self.desc_sets_write_epoch.load(Ordering::Acquire))
    }
}

/// State for `VK_KHR_deferred_host_operations`.
pub struct DeferredOperationState {
    pub result: AtomicI32,
}

impl DeferredOperationState {
    pub fn new() -> Self {
        Self {
            result: AtomicI32::new(sys::VK_SUCCESS),
        }
    }
}

/// State for `VK_KHR_acceleration_structure` (`VkAccelerationStructureKHR`).
#[derive(Copy, Clone, Debug)]
pub struct AccelerationStructureState {
    pub ptr: *mut u8,
    pub size: u64,
    #[allow(dead_code)]
    pub as_type: u32,
    pub buffer: GenHandle,
    pub offset: u64,
}

unsafe impl Send for AccelerationStructureState {}
unsafe impl Sync for AccelerationStructureState {}

/// Resolve `(ptr, size)` for an acceleration structure using an already-locked `buffers` pool,
/// supporting late-bound `VkBuffer`s (`vkCreateAccelerationStructureKHR` before `vkBindBufferMemory`).
#[inline]
pub fn resolve_as_ptr_size_with_bufs(
    a: &AccelerationStructureState,
    bufs: &ConcurrentSlabGuard<'_, BufferState, 8, 512>,
) -> (*mut u8, u64) {
    if !a.ptr.is_null() {
        return (a.ptr, a.size);
    }
    if a.buffer.matches_kind(HandleKind::Buffer) {
        if let Some(buf) = bufs.get(a.buffer.slot(), a.buffer.generation()) {
            if !buf.bound_ptr.is_null() && a.offset <= buf.bound_size {
                let ptr = unsafe { buf.bound_ptr.add(a.offset as usize) };
                let avail = buf.bound_size - a.offset;
                return (ptr, a.size.min(avail));
            }
        }
    }
    (core::ptr::null_mut(), 0)
}

/// Lock-free resolution of `(ptr, size)` for an acceleration structure using `ConcurrentSlab`.
#[inline]
pub unsafe fn resolve_as_ptr_size_lockfree(
    pools: &DevicePools,
    a: &AccelerationStructureState,
) -> (*mut u8, u64) {
    if !a.ptr.is_null() {
        return (a.ptr, a.size);
    }
    if a.buffer.matches_kind(HandleKind::Buffer) {
        if let Some(buf) = pools
            .buffers
            .get_ref_lockfree(a.buffer.slot(), a.buffer.generation())
        {
            if !buf.bound_ptr.is_null() && a.offset <= buf.bound_size {
                let ptr = buf.bound_ptr.add(a.offset as usize);
                let avail = buf.bound_size - a.offset;
                return (ptr, a.size.min(avail));
            }
        }
    }
    (core::ptr::null_mut(), 0)
}

/// Resolve `(ptr, size)` for an acceleration structure (only locks `pools.buffers` if unbound at creation).
#[inline]
pub fn resolve_as_ptr_size(pools: &DevicePools, a: &AccelerationStructureState) -> (*mut u8, u64) {
    if !a.ptr.is_null() {
        return (a.ptr, a.size);
    }
    let bufs = pools.buffers.lock().unwrap();
    resolve_as_ptr_size_with_bufs(a, &bufs)
}

/// One recorded BLAS or TLAS build entry inside `AsCmdJob::Build`.
#[derive(Clone, Debug)]
pub struct AsBuildEntry {
    pub dst_as: GenHandle,
    pub is_tlas: bool,
    pub is_host: bool,
    pub build_flags: u32,
    pub blas_geoms: Vec<vrooom_jit::rt::BlasGeomInput>,
    pub tlas_geoms: Vec<vrooom_jit::rt::TlasGeomInput>,
    /// Optional `(indirect_device_address, indirect_stride)` for indirect builds.
    pub indirect: Option<(u64, u32)>,
}

/// Command-buffer-owned heap payload for recorded `VK_KHR_acceleration_structure` commands.
#[derive(Clone, Debug)]
pub enum AsCmdJob {
    Build {
        entries: Vec<AsBuildEntry>,
    },
    Copy {
        src: GenHandle,
        dst: GenHandle,
        #[allow(dead_code)]
        mode: u32,
    },
    CopyToMemory {
        src: GenHandle,
        dst_addr: u64,
    },
    CopyFromMemory {
        src_addr: u64,
        dst: GenHandle,
    },
    WriteProperties {
        accel_structs: Vec<GenHandle>,
        query_type: sys::VkQueryType,
        query_pool: GenHandle,
        first_query: u32,
    },
}

/// Execute an `AsCmdJob` synchronously (used both by the CP thread and by host AS commands).
pub fn execute_as_cmd_job(pools: &DevicePools, job: &AsCmdJob) {
    match job {
        AsCmdJob::Build { entries } => {
            for entry in entries {
                let dst_opt = {
                    let guard = pools.accel_structs.lock().unwrap();
                    guard
                        .get(entry.dst_as.slot(), entry.dst_as.generation())
                        .copied()
                };
                let Some(dst) = dst_opt else {
                    continue;
                };
                let (dst_ptr, dst_size) = resolve_as_ptr_size(pools, &dst);
                if dst_ptr.is_null() {
                    continue;
                }
                if entry.is_tlas {
                    let mut tgeoms = entry.tlas_geoms.clone();
                    if let Some((ind_addr, ind_stride)) = entry.indirect {
                        if ind_addr != 0 {
                            for (gi, g) in tgeoms.iter_mut().enumerate() {
                                let r = unsafe {
                                    core::ptr::read_unaligned(
                                        (ind_addr as *const u8).add(gi * (ind_stride as usize))
                                            as *const sys::VkAccelerationStructureBuildRangeInfoKHR,
                                    )
                                };
                                g.primitive_count = r.primitiveCount;
                                g.primitive_offset = r.primitiveOffset;
                            }
                        }
                    }
                    let mut resolved_host_insts: Vec<Vec<vrooom_jit::rt::VkAsInstanceRaw>> =
                        Vec::new();
                    if entry.is_host {
                        // Vulkan §38.2.3: For host TLAS builds (`vkBuildAccelerationStructuresKHR`),
                        // `VkAccelerationStructureInstanceKHR::accelerationStructureReference` is a
                        // `VkAccelerationStructureKHR` handle, NOT a `VkDeviceAddress`!
                        let bufs = pools.buffers.lock().unwrap();
                        let as_guard = pools.accel_structs.lock().unwrap();
                        resolved_host_insts.reserve(tgeoms.len());
                        for g in &mut tgeoms {
                            let mut resolved =
                                Vec::with_capacity(g.primitive_count as usize);
                            if g.primitive_count > 0 && g.data != 0 {
                                let base = unsafe {
                                    (g.data as *const u8).add(g.primitive_offset as usize)
                                };
                                for idx in 0..g.primitive_count as usize {
                                    let mut raw = unsafe {
                                        if g.array_of_pointers {
                                            let pp =
                                                *(base.add(idx * 8) as *const *const vrooom_jit::rt::VkAsInstanceRaw);
                                            if pp.is_null() {
                                                vrooom_jit::rt::VkAsInstanceRaw::default()
                                            } else {
                                                core::ptr::read_unaligned(pp)
                                            }
                                        } else {
                                            core::ptr::read_unaligned(
                                                (base as *const vrooom_jit::rt::VkAsInstanceRaw)
                                                    .add(idx),
                                            )
                                        }
                                    };
                                    if raw.acceleration_structure_reference != 0 {
                                        let bh = GenHandle::from_raw_handle(
                                            raw.acceleration_structure_reference
                                                as sys::VkAccelerationStructureKHR,
                                        );
                                        raw.acceleration_structure_reference = as_guard
                                            .get(bh.slot(), bh.generation())
                                            .map(|a| resolve_as_ptr_size_with_bufs(a, &bufs).0 as u64)
                                            .unwrap_or(0);
                                    }
                                    resolved.push(raw);
                                }
                            }
                            g.data = resolved.as_ptr() as u64;
                            g.array_of_pointers = false;
                            g.primitive_offset = 0;
                            resolved_host_insts.push(resolved);
                        }
                    }
                    unsafe {
                        vrooom_jit::rt::build_tlas(dst_ptr, dst_size, entry.build_flags, &tgeoms);
                        vrooom_jit::rt::finalize_as_aabb_flag(dst_ptr);
                    }
                    drop(resolved_host_insts);
                } else {
                    let mut bgeoms = entry.blas_geoms.clone();
                    if let Some((ind_addr, ind_stride)) = entry.indirect {
                        if ind_addr != 0 {
                            for (gi, g) in bgeoms.iter_mut().enumerate() {
                                let r = unsafe {
                                    core::ptr::read_unaligned(
                                        (ind_addr as *const u8).add(gi * (ind_stride as usize))
                                            as *const sys::VkAccelerationStructureBuildRangeInfoKHR,
                                    )
                                };
                                match g {
                                    vrooom_jit::rt::BlasGeomInput::Triangles {
                                        primitive_count,
                                        primitive_offset,
                                        first_vertex,
                                        transform_offset,
                                        ..
                                    } => {
                                        *primitive_count = r.primitiveCount;
                                        *primitive_offset = r.primitiveOffset;
                                        *first_vertex = r.firstVertex;
                                        *transform_offset = r.transformOffset;
                                    }
                                    vrooom_jit::rt::BlasGeomInput::Aabbs {
                                        primitive_count,
                                        primitive_offset,
                                        ..
                                    } => {
                                        *primitive_count = r.primitiveCount;
                                        *primitive_offset = r.primitiveOffset;
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        vrooom_jit::rt::build_blas(dst_ptr, dst_size, entry.build_flags, &bgeoms);
                        vrooom_jit::rt::finalize_as_aabb_flag(dst_ptr);
                    }
                }
            }
        }
        AsCmdJob::Copy { src, dst, mode: _ } => {
            let (src_opt, dst_opt) = {
                let guard = pools.accel_structs.lock().unwrap();
                (
                    guard.get(src.slot(), src.generation()).copied(),
                    guard.get(dst.slot(), dst.generation()).copied(),
                )
            };
            if let (Some(s), Some(d)) = (src_opt, dst_opt) {
                let (s_ptr, _) = resolve_as_ptr_size(pools, &s);
                let (d_ptr, d_size) = resolve_as_ptr_size(pools, &d);
                unsafe {
                    vrooom_jit::rt::copy_as(s_ptr, d_ptr, d_size);
                }
            }
        }
        AsCmdJob::CopyToMemory { src, dst_addr } => {
            if *dst_addr == 0 {
                return;
            }
            let src_opt = {
                let guard = pools.accel_structs.lock().unwrap();
                guard.get(src.slot(), src.generation()).copied()
            };
            if let Some(s) = src_opt {
                let (s_ptr, _) = resolve_as_ptr_size(pools, &s);
                unsafe {
                    vrooom_jit::rt::serialize_as(s_ptr, *dst_addr as *mut u8);
                }
            }
        }
        AsCmdJob::CopyFromMemory { src_addr, dst } => {
            if *src_addr == 0 {
                return;
            }
            let dst_opt = {
                let guard = pools.accel_structs.lock().unwrap();
                guard.get(dst.slot(), dst.generation()).copied()
            };
            if let Some(d) = dst_opt {
                let (d_ptr, d_size) = resolve_as_ptr_size(pools, &d);
                unsafe {
                    vrooom_jit::rt::deserialize_as(*src_addr as *const u8, d_ptr, d_size);
                }
            }
        }
        AsCmdJob::WriteProperties {
            accel_structs,
            query_type,
            query_pool,
            first_query,
        } => {
            let qp_opt = {
                let guard = pools.query_pools.lock().unwrap();
                guard
                    .get(query_pool.slot(), query_pool.generation())
                    .cloned()
            };
            let Some(qp) = qp_opt else {
                return;
            };
            let bufs = pools.buffers.lock().unwrap();
            let as_guard = pools.accel_structs.lock().unwrap();
            for (i, as_h) in accel_structs.iter().enumerate() {
                let q = (*first_query as usize) + i;
                if q >= qp.values.len() {
                    break;
                }
                let val = if let Some(a) = as_guard.get(as_h.slot(), as_h.generation()) {
                    let (a_ptr, _) = resolve_as_ptr_size_with_bufs(a, &bufs);
                    match *query_type {
                        sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR
                        | sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR => unsafe {
                            vrooom_jit::rt::query_compacted_size(a_ptr)
                        },
                        sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR => unsafe {
                            vrooom_jit::rt::query_serialization_size(a_ptr)
                        },
                        sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR => unsafe {
                            vrooom_jit::rt::query_serialization_blas_pointers(a_ptr)
                        },
                        _ => unsafe { vrooom_jit::rt::query_compacted_size(a_ptr) },
                    }
                } else {
                    0
                };
                qp.values[q].store(val, Ordering::Release);
                qp.available[q].store(true, Ordering::Release);
            }
        }
    }
}

impl DevicePools {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            command_pools: Mutex::new(SlotPool::new_boxed()),
            fences: Mutex::new(SlotPool::new_boxed()),
            semaphores: Mutex::new(SlotPool::new_boxed()),
            swapchains: Mutex::new(SlotPool::new_boxed()),
            memories: Mutex::new(SlotPool::new_boxed()),
            buffers: ConcurrentSlab::new_boxed(),
            buffer_views: ConcurrentSlab::new_boxed(),
            images: Mutex::new(SlotPool::new_boxed()),
            image_views: ConcurrentSlab::new_boxed(),
            render_passes: Mutex::new(SlotPool::new_boxed()),
            framebuffers: Mutex::new(SlotPool::new_boxed()),
            shader_modules: Mutex::new(SlotPool::new_boxed()),
            desc_set_layouts: Mutex::new(SlotPool::new_boxed()),
            pipeline_layouts: Mutex::new(SlotPool::new_boxed()),
            desc_pools: Mutex::new(SlotPool::new_boxed()),
            desc_sets: ConcurrentSlab::new_boxed(),
            next_dsl_id: AtomicU64::new(1),
            retained_push_layouts: Mutex::new(HashMap::new()),
            desc_update_templates: ConcurrentSlab::new_boxed(),
            samplers: ConcurrentSlab::new_boxed(),
            pipelines: Mutex::new(SlotPool::new_boxed()),
            pipeline_binaries: Mutex::new(SlotPool::new_boxed()),
            pipeline_binary_cache: Mutex::new(HashMap::new()),
            next_memory_object_id: AtomicU64::new(0x1000_0000),
            query_pools: Mutex::new(SlotPool::new_boxed()),
            events: Mutex::new(SlotPool::new_boxed()),
            private_data_slots: Mutex::new(SlotPool::new_boxed()),
            deferred_ops: Mutex::new(SlotPool::new_boxed()),
            accel_structs: Mutex::new(SlotPool::new_boxed()),
            buffer_epoch: AtomicU64::new(1),
            descriptor_epoch: AtomicU64::new(1),
            desc_sets_write_epoch: AtomicU64::new(0),
            pipeline_epoch: AtomicU64::new(1),
        })
    }
}

// ============================================================================
// Dispatchable Device / Queue / CommandBuffer & Per-Device CP Thread
// ============================================================================

#[repr(C)]
pub struct VrooomCommandBuffer {
    pub header: DispatchableHeader,
    pub device: *mut VrooomDevice,
    pub pool_handle: GenHandle,
    pub level: sys::VkCommandBufferLevel,
    pub recording: bool,
    pub tokens: TokenChunk,
    pub as_jobs: Vec<Box<AsCmdJob>>,
}

pub const SUBMIT_INLINE_CMDS: usize = 16;

pub struct SubmitPacket {
    pub epoch: u64,
    pub submit_seq: u64,
    pub queue_index: u32,
    pub cmd_buffers: [*const VrooomCommandBuffer; SUBMIT_INLINE_CMDS],
    pub cmd_count: usize,
    pub extra_cmds: Vec<*const VrooomCommandBuffer>,
    pub wait_semaphores: [Option<Arc<SemaphoreState>>; 8],
    pub wait_values: [u64; 8],
    pub wait_sem_count: usize,
    pub extra_waits: Vec<(Arc<SemaphoreState>, u64)>,
    pub signal_semaphores: [Option<Arc<SemaphoreState>>; 8],
    pub signal_values: [u64; 8],
    pub signal_sem_count: usize,
    pub extra_signals: Vec<(Arc<SemaphoreState>, u64)>,
    pub fence: Option<Arc<FenceState>>,
}

unsafe impl Send for SubmitPacket {}

pub struct CpShared {
    pub submit_ring: BoundedRing<SubmitPacket, SUBMIT_RING_CAP>,
    pub shutdown: AtomicBool,
    pub next_epoch: AtomicU64,
    pub completed_epoch: AtomicU64,
    pub submitted_count: AtomicU64,
    pub completed_submit_seq: AtomicU64,
    pub idle_waiters: AtomicU32,
    pub cp_sleeping: AtomicBool,
    pub wake_notify: Arc<WakeNotify>,
    pub idle_lock: Mutex<u64>,
    pub idle_cv: Condvar,
    pub scheduler: Arc<DeviceScheduler>,
    pub arena: Arc<ComputeArena>,
    pub graphics_arena: Arc<GraphicsArena>,
    pub pools: Arc<DevicePools>,
    pub jit_arena: Arc<JitArenaPool>,
    pub sampler_cache: Arc<SamplerHelperCache>,
    pub wave_width: WaveWidth,
    pub tokens_executed: AtomicU64,
    pub clock_origin: Instant,
}

impl CpShared {
    /// Wake the CP thread only if it is parked in `wake_notify.cv.wait`, avoiding a mutex lock
    /// and futex syscall on every submit while the CP is actively draining packets.
    #[inline]
    pub fn wake_cp(&self) {
        core::sync::atomic::fence(Ordering::SeqCst);
        if self.cp_sleeping.load(Ordering::Relaxed) {
            self.wake_notify.notify_all();
        }
    }

    /// Drain all stage-ring jobs (compute, parallel raster shards) AND all fragment tile waves.
    pub fn wait_all_work_idle(&self) {
        let t0 = if crate::stats::enabled() {
            crate::stats::STATS
                .wait_idle_calls
                .fetch_add(1, Ordering::Relaxed);
            Some(Instant::now())
        } else {
            None
        };
        self.scheduler.wait_all_idle();
        self.graphics_arena.wait_tiles_idle();
        if let Some(t0) = t0 {
            crate::stats::STATS
                .cp_wait_idle_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// Direct-mapped post-transform vertex cache (2048 entries, zero runtime allocs).
/// Eliminates 4x-6x redundant vertex shading on indexed triangle meshes.
const VERT_CACHE_CAP: usize = 2048;
const VERT_CACHE_MASK: usize = VERT_CACHE_CAP - 1;

struct PostTransformCache {
    pos: Box<[[f32; 4]; VERT_CACHE_CAP]>,
    outcode: Box<[u8; VERT_CACHE_CAP]>,
    varyings: Box<[[f32; MAX_VARYING_SCALARS]; VERT_CACHE_CAP]>,
    tag_vidx: Box<[i32; VERT_CACHE_CAP]>,
    tag_gen: Box<[u32; VERT_CACHE_CAP]>,
    pin_gen: Box<[u32; VERT_CACHE_CAP]>,
    gen: u32,
    pin_id: u32,
}

impl PostTransformCache {
    fn new() -> Self {
        let pos = vec![[0.0f32; 4]; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let outcode = vec![0u8; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let varyings = vec![[0.0f32; MAX_VARYING_SCALARS]; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let tag_vidx = vec![0i32; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let tag_gen = vec![0u32; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let pin_gen = vec![0u32; VERT_CACHE_CAP]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        Self {
            pos,
            outcode,
            varyings,
            tag_vidx,
            tag_gen,
            pin_gen,
            gen: 1,
            pin_id: 1,
        }
    }

    #[inline]
    fn begin_instance(&mut self) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.tag_gen.fill(0);
            self.gen = 1;
        }
    }

    #[inline]
    fn next_pin(&mut self) -> u32 {
        self.pin_id = self.pin_id.wrapping_add(1);
        if self.pin_id == 0 {
            self.pin_gen.fill(0);
            self.pin_id = 1;
        }
        self.pin_id
    }
}

struct CpClipScratch {
    clip_poly: [ClipVertex; vrooom_rast::MAX_CLIP_POLY_VERTS],
    ring_verts: [ClipVertex; 3],
    fan_first: ClipVertex,
    cv_tmp: ClipVertex,
}

thread_local! {
    static CP_CLIP_SCRATCH: UnsafeCell<Option<Box<CpClipScratch>>> =
        const { UnsafeCell::new(None) };
}

#[inline]
fn get_cp_clip_scratch() -> *mut CpClipScratch {
    CP_CLIP_SCRATCH.with(|cell| unsafe {
        let slot = &mut *cell.get();
        let b = slot.get_or_insert_with(|| {
            Box::new(CpClipScratch {
                clip_poly: [ClipVertex::default(); vrooom_rast::MAX_CLIP_POLY_VERTS],
                ring_verts: [ClipVertex::default(); 3],
                fan_first: ClipVertex::default(),
                cv_tmp: ClipVertex::default(),
            })
        });
        &mut **b as *mut CpClipScratch
    })
}

/// Reusable zero-alloc vertex-stage SOA scratch storage owned exclusively by the CP thread.
struct VsScratch {
    vertex_indices: AlignedI32<64>,
    in_attrs: Box<AlignedF32<{ MAX_VARYING_SCALARS * 64 }>>,
    out_pos: AlignedF32<{ 4 * 64 }>,
    out_attrs: Box<AlignedF32<{ MAX_VARYING_SCALARS * 64 }>>,
    out_point_size: AlignedF32<64>,
    out_clip_dist: AlignedF32<{ 8 * 64 }>,
    out_cull_dist: AlignedF32<{ 8 * 64 }>,
    /// Dedicated heap-allocated descriptor table when VS itself performs texture fetches.
    vs_descriptors: Box<DescriptorTable>,
    /// Dedicated heap-allocated descriptor table for Geometry Shader invocations.
    gs_descriptors: Box<DescriptorTable>,
    /// Reusable vertex buffer accumulating one contiguous VS output run before GS assembly.
    gs_run_verts: Vec<GsInVertex>,
    /// Reusable output buffer populated by `OpEmitVertex` / `OpEndPrimitive` per GS invocation.
    gs_out_verts: Vec<GsOutVertex>,
    /// Direct-mapped post-transform vertex cache for indexed draws.
    vert_cache: PostTransformCache,
    /// Per-wave pre-transformed vertex screen geometry (AVX2 outcodes + 1/w + Fixed24_8).
    pre_wave: Box<PretransformedWave>,
}

impl VsScratch {
    fn new() -> Self {
        Self {
            vertex_indices: AlignedI32([0; 64]),
            in_attrs: Box::new(AlignedF32([0.0; MAX_VARYING_SCALARS * 64])),
            out_pos: AlignedF32([0.0; 4 * 64]),
            out_attrs: Box::new(AlignedF32([0.0; MAX_VARYING_SCALARS * 64])),
            out_point_size: AlignedF32([1.0; 64]),
            out_clip_dist: AlignedF32([0.0; 8 * 64]),
            out_cull_dist: AlignedF32([0.0; 8 * 64]),
            vs_descriptors: Box::new(DescriptorTable::default()),
            gs_descriptors: Box::new(DescriptorTable::default()),
            gs_run_verts: Vec::new(),
            gs_out_verts: Vec::new(),
            vert_cache: PostTransformCache::new(),
            pre_wave: Box::new(PretransformedWave::default()),
        }
    }
}

struct CpState {
    epoch: u64,
    next_state_slot: usize,
    next_gfx_state_slot: usize,
    /// Per-64×64-super-tile currently staging `BinBlock` index (`NONE_IDX` if closed).
    cp_open_blocks: Box<[u32; MAX_SUPER_TILES]>,
    /// Compact dirty list of super-tile indices with an open staging block (deduped via `cp_dirty_bits`).
    cp_dirty_sts: Box<[u16; MAX_SUPER_TILES]>,
    cp_dirty_bits: Box<[u64; MAX_SUPER_TILES / 64]>,
    cp_dirty_count: usize,
    cp_published_since_wake: u32,
    cp_staged_tris: u32,
    /// True whenever CP has submitted async GPU work (draw/compute) since the last idle drain.
    gpu_work_dirty: bool,
    /// True whenever an async worker task (compute dispatch or FS with SSBO/BDA/image/atomic
    /// writes) may still be writing host-visible buffer/image memory since the last idle drain.
    async_mem_write_dirty: bool,
    /// Where `FsVersions` may read.
    device_memory: crate::fs_versions::DeviceMemory,
    active_color0_discard_on_end: bool,
    active_depth_discard_on_end: bool,
    active_color0_direct_resolve_ok: bool,
    active_subpass_inputs_use_dirty_mask: bool,
    bound_compute_pipeline: Option<Arc<CompiledComputeShader>>,
    bound_graphics_pipeline: Option<Arc<GraphicsPipelineState>>,
    bound_compute_pipe_handle: GenHandle,
    bound_graphics_pipe_handle: GenHandle,
    cached_pipe_epoch: u64,
    bound_compute_sets: [GenHandle; MAX_DESCRIPTOR_SETS],
    bound_compute_dyn_offsets: [[u32; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
    bound_compute_dyn_mask: u8,
    bound_graphics_sets: [GenHandle; MAX_DESCRIPTOR_SETS],
    bound_graphics_dyn_offsets: [[u32; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
    bound_graphics_dyn_mask: u8,
    /// Dirty tracking & ring-slot reuse for `GraphicsDrawState` across consecutive draws.
    gfx_state_dirty: bool,
    last_gfx_state_slot: Option<usize>,
    last_gfx_view_index: u32,
    last_gfx_view_ord: u32,
    cached_desc_epoch: u64,
    cached_desc_buf_epoch: u64,
    cached_gfx_set_versions: [u64; MAX_DESCRIPTOR_SETS],
    push_desc_gfx: [DescriptorSetState; MAX_DESCRIPTOR_SETS],
    push_desc_comp: [DescriptorSetState; MAX_DESCRIPTOR_SETS],
    push_desc_layout_gfx: [u64; MAX_DESCRIPTOR_SETS],
    push_desc_layout_comp: [u64; MAX_DESCRIPTOR_SETS],
    push_desc_mask_gfx: u8,
    push_desc_mask_comp: u8,
    push_inline_gfx: Box<[[u8; MAX_INLINE_UBO_SLAB_BYTES]; MAX_DESCRIPTOR_SETS]>,
    push_inline_comp: Box<[[u8; MAX_INLINE_UBO_SLAB_BYTES]; MAX_DESCRIPTOR_SETS]>,
    push_constants: [u8; MAX_PUSH_CONSTANT_BYTES],
    push_constants_size: u32,
    push_constants_compute: [u8; MAX_PUSH_CONSTANT_BYTES],
    push_constants_compute_size: u32,
    // Graphics dynamic & active pass state
    bound_vb_handles: [GenHandle; 16],
    bound_vb_addrs: [u64; 16],
    bound_vb_offsets: [u64; 16],
    bound_vb_sizes: [u64; 16],
    dynamic_vb_strides: [Option<u32>; 16],
    dynamic_vertex_bindings: [Option<VertexBindingDesc>; 16],
    dynamic_vertex_attrs: [Option<VertexAttrDesc>; 16],
    dynamic_vertex_attr_count: usize,
    bound_ib_handle: GenHandle,
    bound_ib_addr: u64,
    bound_ib_offset: u64,
    bound_ib_size: u64,
    bound_ib_type: u32,
    cached_vbs: [ResolvedVertexBuffer; 16],
    cached_ib: ResolvedVertexBuffer,
    cached_buf_epoch: u64,
    vb_dirty_mask: u16,
    ib_dirty: bool,
    dynamic_viewport: Option<Viewport>,
    dynamic_scissor: Option<PixelRect>,
    dynamic_cull_mode: Option<CullMode>,
    dynamic_front_face: Option<FrontFace>,
    dynamic_blend_constants: Option<[f32; 4]>,
    dynamic_line_width: Option<f32>,
    dynamic_line_stipple: Option<(u32, u16)>,
    dynamic_line_stipple_enable: Option<bool>,
    dynamic_color_att_locations: Option<[u32; MAX_COLOR_ATTACHMENTS]>,
    dynamic_depth_bias: Option<(f32, f32, f32)>,
    dynamic_topology: Option<sys::VkPrimitiveTopology>,
    dynamic_depth_test_enable: Option<bool>,
    dynamic_depth_write_enable: Option<bool>,
    dynamic_depth_compare_op: Option<sys::VkCompareOp>,
    dynamic_stencil_test_enable: Option<bool>,
    dynamic_stencil_cmp_mask_front: Option<u32>,
    dynamic_stencil_cmp_mask_back: Option<u32>,
    dynamic_stencil_write_mask_front: Option<u32>,
    dynamic_stencil_write_mask_back: Option<u32>,
    dynamic_stencil_ref_front: Option<u32>,
    dynamic_stencil_ref_back: Option<u32>,
    dynamic_stencil_op_front: Option<(sys::VkStencilOp, sys::VkStencilOp, sys::VkStencilOp, sys::VkCompareOp)>,
    dynamic_stencil_op_back: Option<(sys::VkStencilOp, sys::VkStencilOp, sys::VkStencilOp, sys::VkCompareOp)>,
    dynamic_rasterizer_discard_enable: Option<bool>,
    dynamic_depth_bias_enable: Option<bool>,
    dynamic_primitive_restart_enable: Option<bool>,
    dynamic_logic_op: Option<sys::VkLogicOp>,
    #[allow(dead_code)]
    dynamic_depth_bounds_test_enable: Option<bool>,
    #[allow(dead_code)]
    dynamic_depth_bounds: Option<(f32, f32)>,
    dynamic_sample_locations: Option<SampleLocations>,
    subpass_sample_locations: [Option<SampleLocations>; MAX_SUBPASSES],
    active_colors: [ActiveAttachment; MAX_COLOR_ATTACHMENTS],
    active_color_views: [GenHandle; MAX_COLOR_ATTACHMENTS],
    active_color_resolves: [ActiveAttachment; MAX_COLOR_ATTACHMENTS],
    active_color_resolve_views: [GenHandle; MAX_COLOR_ATTACHMENTS],
    active_color_resolve_modes: [sys::VkResolveModeFlagBits; MAX_COLOR_ATTACHMENTS],
    active_color_cache_plans: [ColorCachePlan; MAX_COLOR_ATTACHMENTS],
    active_depth_cache_disabled: bool,
    active_has_uncached_rt: bool,
    active_color_count: usize,
    active_depth: ActiveAttachment,
    active_depth_enabled: bool,
    active_stencil_enabled: bool,
    active_depth_resolve: ActiveAttachment,
    active_stencil_resolve: ActiveAttachment,
    active_depth_resolve_mode: sys::VkResolveModeFlagBits,
    active_stencil_resolve_mode: sys::VkResolveModeFlagBits,
    active_rp: Option<Arc<RenderPassState>>,
    active_fb: Option<Arc<FramebufferState>>,
    active_fb_layers: u32,
    active_view_mask: u32,
    current_view_index: u32,
    current_view_ord: u32,
    active_subpass: usize,
    active_occlusion_query: Option<(Arc<QueryPoolState>, u32)>,
    active_pipe_stats_query: Option<(Arc<QueryPoolState>, u32)>,
    active_prim_gen_queries: [Option<(Arc<QueryPoolState>, u32)>; 4],
    active_xfb_queries: [Option<(Arc<QueryPoolState>, u32)>; 4],
    xfb_active: bool,
    xfb_ptrs: [*mut u8; 4],
    xfb_sizes: [u64; 4],
    xfb_cursors: [u64; 4],
    render_area: PixelRect,
    vs_scratch: VsScratch,
    exec_cmd_depth: u32,
}

impl CpState {
    #[inline]
    fn has_xfb_or_pgq_queries(&self) -> bool {
        self.active_prim_gen_queries.iter().any(Option::is_some)
            || self.active_xfb_queries.iter().any(Option::is_some)
    }
}

struct CpTokenSink<'a> {
    shared: &'a CpShared,
    state: &'a mut CpState,
}

impl CpTokenSink<'_> {
    #[inline(always)]
    fn invalidate_gfx_state_slot(&mut self) {
        self.state.gfx_state_dirty = true;
        self.state.last_gfx_state_slot = None;
    }

    #[inline]
    fn exec_bind_pipeline(&mut self, p: CmdBindPipelinePayload) {
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let h = GenHandle(p.pipeline_handle);
        if h.matches_kind(HandleKind::Pipeline) {
            let cur_pe = self.shared.pools.pipeline_epoch.load(Ordering::Acquire);
            if cur_pe != self.state.cached_pipe_epoch {
                self.state.bound_compute_pipe_handle = GenHandle::NULL;
                self.state.bound_graphics_pipe_handle = GenHandle::NULL;
                self.state.cached_pipe_epoch = cur_pe;
            }
            if p.bind_point == sys::VK_PIPELINE_BIND_POINT_COMPUTE as u32 {
                if self.state.bound_compute_pipe_handle != h {
                    let pipe = {
                        let guard = self.shared.pools.pipelines.lock().unwrap();
                        guard
                            .get(h.slot(), h.generation())
                            .and_then(|ps| ps.compute.clone())
                    };
                    self.state.bound_compute_pipeline = pipe;
                    self.state.bound_compute_pipe_handle = h;
                }
            } else if p.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32 {
                if self.state.bound_graphics_pipe_handle != h {
                    let pipe = {
                        let guard = self.shared.pools.pipelines.lock().unwrap();
                        guard
                            .get(h.slot(), h.generation())
                            .and_then(|ps| ps.graphics.clone())
                    };
                    self.state.bound_graphics_pipeline = pipe;
                    self.state.bound_graphics_pipe_handle = h;
                    self.state.gfx_state_dirty = true;
                }
            }
        }
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_bind_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_bind_calls
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    fn exec_bind_descriptor_sets(&mut self, p: &CmdBindDescriptorSetsPayload) {
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let first = p.first_set as usize;
        let count = (p.set_count as usize).min(MAX_DESCRIPTOR_SETS.saturating_sub(first));
        let is_gfx = p.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32;
        let (target_sets, target_dyns, dyn_mask, push_mask, push_layouts) = if is_gfx {
            (
                &mut self.state.bound_graphics_sets,
                &mut self.state.bound_graphics_dyn_offsets,
                &mut self.state.bound_graphics_dyn_mask,
                &mut self.state.push_desc_mask_gfx,
                &mut self.state.push_desc_layout_gfx,
            )
        } else {
            (
                &mut self.state.bound_compute_sets,
                &mut self.state.bound_compute_dyn_offsets,
                &mut self.state.bound_compute_dyn_mask,
                &mut self.state.push_desc_mask_comp,
                &mut self.state.push_desc_layout_comp,
            )
        };
        let dyn_total = (p.dynamic_offset_count as usize).min(32);
        let mut changed = false;
        if dyn_total == 0 {
            // Zero dynamic offsets (~85%+ of binds): lock-free!
            for i in 0..count {
                let slot = first + i;
                let bit = 1u8 << slot;
                let set_h = GenHandle(p.sets[i]);
                let had_push = (*push_mask & bit) != 0;
                let had_dyn = (*dyn_mask & bit) != 0;
                if target_sets[slot] != set_h || had_push || had_dyn {
                    target_sets[slot] = set_h;
                    if had_dyn {
                        target_dyns[slot] = [0u32; MAX_BINDINGS_PER_SET];
                        *dyn_mask &= !bit;
                    }
                    *push_mask &= !bit;
                    push_layouts[slot] = 0;
                    changed = true;
                }
            }
        } else {
            let mut dyn_cursor = 0usize;
            let sets_guard = self.shared.pools.desc_sets.lock().unwrap();
            for i in 0..count {
                let slot = first + i;
                let bit = 1u8 << slot;
                let set_h = GenHandle(p.sets[i]);
                let had_push = (*push_mask & bit) != 0;
                let mut new_dyns = [0u32; MAX_BINDINGS_PER_SET];
                let mut any_nonzero = false;
                if dyn_cursor < dyn_total && set_h.matches_kind(HandleKind::DescriptorSet) {
                    if let Some(ds) = sets_guard.get(set_h.slot(), set_h.generation()) {
                        let dc = (ds.dynamic_count as usize).min(MAX_BINDINGS_PER_SET);
                        for k in 0..dc {
                            if dyn_cursor >= dyn_total {
                                break;
                            }
                            let v = p.dynamic_offsets[dyn_cursor];
                            new_dyns[k] = v;
                            any_nonzero |= v != 0;
                            dyn_cursor += 1;
                        }
                    }
                }
                let dyns_changed = if any_nonzero || (*dyn_mask & bit) != 0 {
                    target_dyns[slot] != new_dyns
                } else {
                    false
                };
                if target_sets[slot] != set_h || had_push || dyns_changed {
                    target_sets[slot] = set_h;
                    target_dyns[slot] = new_dyns;
                    if any_nonzero {
                        *dyn_mask |= bit;
                    } else {
                        *dyn_mask &= !bit;
                    }
                    *push_mask &= !bit;
                    push_layouts[slot] = 0;
                    changed = true;
                }
            }
        }
        if is_gfx && changed {
            self.state.gfx_state_dirty = true;
        }
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_bind_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_bind_calls
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    fn exec_push_constants(&mut self, p: &CmdPushConstantsPayload) {
        let off = (p.offset as usize).min(MAX_PUSH_CONSTANT_BYTES);
        let len = (p.size as usize).min(MAX_PUSH_CONSTANT_BYTES - off);
        let end = (off + len) as u32;
        let is_gfx = p.stage_flags == 0
            || (p.stage_flags & !sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        let is_comp = p.stage_flags == 0
            || (p.stage_flags & sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        if is_gfx
            && (self.state.push_constants[off..off + len] != p.data[..len]
                || end > self.state.push_constants_size)
        {
            self.state.push_constants[off..off + len].copy_from_slice(&p.data[..len]);
            if end > self.state.push_constants_size {
                self.state.push_constants_size = end;
            }
            self.state.gfx_state_dirty = true;
        }
        if is_comp
            && (self.state.push_constants_compute[off..off + len] != p.data[..len]
                || end > self.state.push_constants_compute_size)
        {
            self.state.push_constants_compute[off..off + len].copy_from_slice(&p.data[..len]);
            if end > self.state.push_constants_compute_size {
                self.state.push_constants_compute_size = end;
            }
        }
    }

    #[inline]
    fn exec_pipeline_barrier(&mut self, is_barrier2: bool, flags: u16, p: CmdPipelineBarrierPayload) {
        crate::stats::STATS.barriers.fetch_add(1, Ordering::Relaxed);
        let ext_acquire = (flags & BARRIER_FLAG_EXTERNAL_ACQUIRE) != 0;
        const SYNC_ONLY_SRC_STAGES: u64 = (sys::VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_VERTEX_INPUT_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_VERTEX_SHADER_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_TRANSFER_BIT as u64)
            | (sys::VK_PIPELINE_STAGE_HOST_BIT as u64);
        let need_drain = ext_acquire
            || is_barrier2
            || (p.src_stage_mask & !SYNC_ONLY_SRC_STAGES) != 0;
        let had_async_writes = self.state.async_mem_write_dirty;
        if need_drain {
            self.flush_and_wait_idle();
            if self.state.active_color_count > 0
                && self.state.active_colors[0].samples > 1
                && self.state.active_color0_discard_on_end
            {
                unsafe {
                    replicate_packed_tiles_msaa4(
                        &self.state.active_colors[0],
                        self.state.render_area,
                        &self.shared.graphics_arena.color_packed,
                    );
                }
            }
            if !self.state.active_depth.ptr.is_null()
                && self.state.active_depth.samples > 1
                && self.state.active_depth_discard_on_end
            {
                unsafe {
                    replicate_packed_tiles_msaa4(
                        &self.state.active_depth,
                        self.state.render_area,
                        &self.shared.graphics_arena.depth_packed,
                    );
                }
            }
            if ext_acquire || had_async_writes {
                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                if ext_acquire && vrooom_jit::SharedCachePool::discard_on_invalidate_enabled() {
                    vrooom_jit::SharedCachePool::discard_idle_textures_if_init();
                }
            }
            if ext_acquire {
                self.invalidate_gfx_state_slot();
            }
        }
    }

    #[inline]
    fn exec_set_viewport(&mut self, p: CmdSetViewportPayload) {
        let nv = Viewport {
            x: p.x,
            y: p.y,
            width: p.width,
            height: p.height,
            min_depth: p.min_depth,
            max_depth: p.max_depth,
            negative_one_to_one: false,
        };
        let same = self.state.dynamic_viewport.is_some_and(|cur| {
            cur.x.to_bits() == nv.x.to_bits()
                && cur.y.to_bits() == nv.y.to_bits()
                && cur.width.to_bits() == nv.width.to_bits()
                && cur.height.to_bits() == nv.height.to_bits()
                && cur.min_depth.to_bits() == nv.min_depth.to_bits()
                && cur.max_depth.to_bits() == nv.max_depth.to_bits()
        });
        if !same {
            self.state.dynamic_viewport = Some(nv);
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_scissor(&mut self, p: CmdSetScissorPayload) {
        let nr = PixelRect {
            min_x: p.x,
            min_y: p.y,
            max_x: (p.x as i64 + p.width as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            max_y: (p.y as i64 + p.height as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        };
        if self.state.dynamic_scissor != Some(nr) {
            self.state.dynamic_scissor = Some(nr);
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_blend_constants(&mut self, bc: [f32; 4]) {
        let same = self.state.dynamic_blend_constants.is_some_and(|cur| {
            cur[0].to_bits() == bc[0].to_bits()
                && cur[1].to_bits() == bc[1].to_bits()
                && cur[2].to_bits() == bc[2].to_bits()
                && cur[3].to_bits() == bc[3].to_bits()
        });
        if !same {
            self.state.dynamic_blend_constants = Some(bc);
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_line_stipple(&mut self, p: CmdSetLineStipplePayload) {
        let nv = Some((p.factor.max(1), p.pattern));
        if self.state.dynamic_line_stipple != nv {
            self.state.dynamic_line_stipple = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_line_stipple_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_line_stipple_enable != nv {
            self.state.dynamic_line_stipple_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_stencil_compare_mask(&mut self, p: CmdSetStencilFaceValPayload) {
        let mut changed = false;
        if (p.face_mask & sys::VK_STENCIL_FACE_FRONT_BIT) != 0
            && self.state.dynamic_stencil_cmp_mask_front != Some(p.value)
        {
            self.state.dynamic_stencil_cmp_mask_front = Some(p.value);
            changed = true;
        }
        if (p.face_mask & sys::VK_STENCIL_FACE_BACK_BIT) != 0
            && self.state.dynamic_stencil_cmp_mask_back != Some(p.value)
        {
            self.state.dynamic_stencil_cmp_mask_back = Some(p.value);
            changed = true;
        }
        if changed {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_stencil_write_mask(&mut self, p: CmdSetStencilFaceValPayload) {
        let mut changed = false;
        if (p.face_mask & sys::VK_STENCIL_FACE_FRONT_BIT) != 0
            && self.state.dynamic_stencil_write_mask_front != Some(p.value)
        {
            self.state.dynamic_stencil_write_mask_front = Some(p.value);
            changed = true;
        }
        if (p.face_mask & sys::VK_STENCIL_FACE_BACK_BIT) != 0
            && self.state.dynamic_stencil_write_mask_back != Some(p.value)
        {
            self.state.dynamic_stencil_write_mask_back = Some(p.value);
            changed = true;
        }
        if changed {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_stencil_reference(&mut self, p: CmdSetStencilFaceValPayload) {
        let mut changed = false;
        if (p.face_mask & sys::VK_STENCIL_FACE_FRONT_BIT) != 0
            && self.state.dynamic_stencil_ref_front != Some(p.value)
        {
            self.state.dynamic_stencil_ref_front = Some(p.value);
            changed = true;
        }
        if (p.face_mask & sys::VK_STENCIL_FACE_BACK_BIT) != 0
            && self.state.dynamic_stencil_ref_back != Some(p.value)
        {
            self.state.dynamic_stencil_ref_back = Some(p.value);
            changed = true;
        }
        if changed {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_primitive_topology(&mut self, raw: u32) {
        let nv = Some(raw as sys::VkPrimitiveTopology);
        if self.state.dynamic_topology != nv {
            self.state.dynamic_topology = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_depth_test_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_depth_test_enable != nv {
            self.state.dynamic_depth_test_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_depth_write_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_depth_write_enable != nv {
            self.state.dynamic_depth_write_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_sample_locations(&mut self, p: CmdSetSampleLocationsPayload) {
        let n = p.samples_per_pixel.clamp(1, 4) as u8;
        let coords = [
            (p.coords[0][0], p.coords[0][1]),
            (p.coords[1][0], p.coords[1][1]),
            (p.coords[2][0], p.coords[2][1]),
            (p.coords[3][0], p.coords[3][1]),
        ];
        let nv = Some(SampleLocations::from_f32(n, &coords[..n as usize]));
        if self.state.dynamic_sample_locations != nv {
            self.state.dynamic_sample_locations = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_depth_compare_op(&mut self, raw: u32) {
        let nv = Some(raw as sys::VkCompareOp);
        if self.state.dynamic_depth_compare_op != nv {
            self.state.dynamic_depth_compare_op = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_stencil_test_enable(&mut self, raw: u32) {
        let nv = Some(raw != 0);
        if self.state.dynamic_stencil_test_enable != nv {
            self.state.dynamic_stencil_test_enable = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_stencil_op(&mut self, p: CmdSetStencilOpPayload) {
        let ops = (
            p.fail_op as sys::VkStencilOp,
            p.pass_op as sys::VkStencilOp,
            p.depth_fail_op as sys::VkStencilOp,
            p.compare_op as sys::VkCompareOp,
        );
        let mut changed = false;
        if (p.face_mask & sys::VK_STENCIL_FACE_FRONT_BIT) != 0
            && self.state.dynamic_stencil_op_front != Some(ops)
        {
            self.state.dynamic_stencil_op_front = Some(ops);
            changed = true;
        }
        if (p.face_mask & sys::VK_STENCIL_FACE_BACK_BIT) != 0
            && self.state.dynamic_stencil_op_back != Some(ops)
        {
            self.state.dynamic_stencil_op_back = Some(ops);
            changed = true;
        }
        if changed {
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_logic_op(&mut self, raw: u32) {
        let nv = Some(raw as sys::VkLogicOp);
        if self.state.dynamic_logic_op != nv {
            self.state.dynamic_logic_op = nv;
            self.state.gfx_state_dirty = true;
        }
    }

    #[inline]
    fn exec_set_vertex_input(&mut self, p: &CmdSetVertexInputPayload) {
        self.state.dynamic_vertex_bindings = [None; 16];
        let b_cnt = (p.binding_count as usize).min(16);
        for i in 0..b_cnt {
            let b = p.bindings[i];
            let slot = b.binding as usize;
            if slot < 16 {
                self.state.dynamic_vertex_bindings[slot] = Some(VertexBindingDesc {
                    binding: b.binding,
                    stride: b.stride,
                    input_rate: b.input_rate as sys::VkVertexInputRate,
                    divisor: b.divisor,
                });
                self.state.dynamic_vb_strides[slot] = Some(b.stride);
            }
        }
        self.state.dynamic_vertex_attrs = [None; 16];
        let a_cnt = (p.attr_count as usize).min(16);
        for i in 0..a_cnt {
            let a = p.attrs[i];
            self.state.dynamic_vertex_attrs[i] = Some(VertexAttrDesc {
                location: a.location,
                binding: a.binding,
                format: a.format as sys::VkFormat,
                offset: a.offset,
            });
        }
        self.state.dynamic_vertex_attr_count = a_cnt;
    }

    #[inline]
    fn exec_bind_vertex_buffers(&mut self, p: &CmdBindVertexBuffersPayload) {
        let first = p.first_binding as usize;
        let count = (p.binding_count as usize).min(16usize.saturating_sub(first));
        for i in 0..count {
            let slot = first + i;
            let new_h = GenHandle(p.buffers[i]);
            let new_off = p.offsets[i];
            if self.state.bound_vb_handles[slot] != new_h
                || self.state.bound_vb_addrs[slot] != 0
                || self.state.bound_vb_offsets[slot] != new_off
                || self.state.bound_vb_sizes[slot] != u64::MAX
            {
                self.state.bound_vb_handles[slot] = new_h;
                self.state.bound_vb_addrs[slot] = 0;
                self.state.bound_vb_offsets[slot] = new_off;
                self.state.bound_vb_sizes[slot] = u64::MAX;
                self.state.vb_dirty_mask |= 1u16 << slot;
            }
        }
    }

    #[inline]
    fn exec_bind_vertex_buffers2(&mut self, p: &CmdBindVertexBuffers2Payload) {
        let first = p.first_binding as usize;
        let count = (p.binding_count as usize).min(16usize.saturating_sub(first));
        for i in 0..count {
            let slot = first + i;
            let new_h = GenHandle(p.buffers[i]);
            let new_off = p.offsets[i];
            let new_sz = if p.has_sizes != 0 { p.sizes[i] } else { u64::MAX };
            if self.state.bound_vb_handles[slot] != new_h
                || self.state.bound_vb_addrs[slot] != 0
                || self.state.bound_vb_offsets[slot] != new_off
                || self.state.bound_vb_sizes[slot] != new_sz
            {
                self.state.bound_vb_handles[slot] = new_h;
                self.state.bound_vb_addrs[slot] = 0;
                self.state.bound_vb_offsets[slot] = new_off;
                self.state.bound_vb_sizes[slot] = new_sz;
                self.state.vb_dirty_mask |= 1u16 << slot;
            }
            if p.has_strides != 0 {
                let st = p.strides[i] as u32;
                self.state.dynamic_vb_strides[slot] = Some(st);
                if let Some(ref mut b) = self.state.dynamic_vertex_bindings[slot] {
                    b.stride = st;
                }
            }
        }
    }

    #[inline]
    fn exec_bind_vertex_buffers3(&mut self, p: &CmdBindVertexBuffers3Payload) {
        let first = p.first_binding as usize;
        let count = (p.binding_count as usize).min(16usize.saturating_sub(first));
        for i in 0..count {
            let slot = first + i;
            let new_addr = p.addresses[i];
            let new_sz = p.sizes[i];
            if self.state.bound_vb_handles[slot] != GenHandle::NULL
                || self.state.bound_vb_addrs[slot] != new_addr
                || self.state.bound_vb_offsets[slot] != 0
                || self.state.bound_vb_sizes[slot] != new_sz
            {
                self.state.bound_vb_handles[slot] = GenHandle::NULL;
                self.state.bound_vb_addrs[slot] = new_addr;
                self.state.bound_vb_offsets[slot] = 0;
                self.state.bound_vb_sizes[slot] = new_sz;
                self.state.vb_dirty_mask |= 1u16 << slot;
            }
            if (p.set_stride_mask & (1u32 << i)) != 0 {
                let st = p.strides[i] as u32;
                self.state.dynamic_vb_strides[slot] = Some(st);
                if let Some(ref mut b) = self.state.dynamic_vertex_bindings[slot] {
                    b.stride = st;
                }
            }
        }
    }

    #[inline]
    fn exec_bind_index_buffer(&mut self, p: CmdBindIndexBufferPayload) {
        let new_h = GenHandle(p.buffer);
        if self.state.bound_ib_handle != new_h
            || self.state.bound_ib_addr != 0
            || self.state.bound_ib_offset != p.offset
            || self.state.bound_ib_size != p.size
        {
            self.state.bound_ib_handle = new_h;
            self.state.bound_ib_addr = 0;
            self.state.bound_ib_offset = p.offset;
            self.state.bound_ib_size = p.size;
            self.state.ib_dirty = true;
        }
        self.state.bound_ib_type = p.index_type;
    }

    #[inline]
    fn exec_bind_index_buffer3(&mut self, p: CmdBindIndexBuffer3Payload) {
        if self.state.bound_ib_handle != GenHandle::NULL
            || self.state.bound_ib_addr != p.address
            || self.state.bound_ib_offset != 0
            || self.state.bound_ib_size != p.size
        {
            self.state.bound_ib_handle = GenHandle::NULL;
            self.state.bound_ib_addr = p.address;
            self.state.bound_ib_offset = 0;
            self.state.bound_ib_size = p.size;
            self.state.ib_dirty = true;
        }
        self.state.bound_ib_type = p.index_type;
    }

    #[inline]
    fn exec_execute_commands(&mut self, p: CmdExecuteCommandsPayload) {
        // Bound secondary CB nesting depth to prevent stack overflow on cyclic secondary CBs.
        if self.state.exec_cmd_depth >= 8 {
            return;
        }
        self.state.exec_cmd_depth += 1;
        let count = (p.count as usize).min(32);
        for i in 0..count {
            let cb_ptr = p.cbs[i] as *const VrooomCommandBuffer;
            if !cb_ptr.is_null() {
                let sec_cb = unsafe { &*cb_ptr };
                execute_chunk_threaded(&sec_cb.tokens, self);
            }
        }
        self.state.exec_cmd_depth -= 1;
    }
}

impl TokenSink for CpTokenSink<'_> {
    fn on_token(&mut self, opcode: CmdOpcode, packet: TokenPacket<'_>) {
        match opcode {
            CmdOpcode::BindPipeline => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindPipelinePayload>() } {
                    self.exec_bind_pipeline(p);
                }
            }
            CmdOpcode::BindDescriptorSets => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindDescriptorSetsPayload>() } {
                    self.exec_bind_descriptor_sets(&p);
                }
            }
            CmdOpcode::PushConstants => {
                if let Some(p) = unsafe { packet.read_pod::<CmdPushConstantsPayload>() } {
                    self.exec_push_constants(&p);
                }
            }
            CmdOpcode::PushDescriptorSet => {
                self.execute_push_descriptor_set(packet);
            }
            CmdOpcode::PipelineBarrier | CmdOpcode::PipelineBarrier2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdPipelineBarrierPayload>() } {
                    self.exec_pipeline_barrier(
                        opcode == CmdOpcode::PipelineBarrier2,
                        packet.header.flags,
                        p,
                    );
                }
            }
            CmdOpcode::CopyBuffer | CmdOpcode::CopyBuffer2 => {
                let prof_t0 = if crate::stats::profile_enabled() { Some(Instant::now()) } else { None };
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyBufferPayload>() } {
                    self.flush_and_wait_idle();
                    let src_h = GenHandle(p.src_buffer);
                    let dst_h = GenHandle(p.dst_buffer);
                    let guard = self.shared.pools.buffers.lock().unwrap();
                    if let (Some(src), Some(dst)) = (
                        guard.get(src_h.slot(), src_h.generation()),
                        guard.get(dst_h.slot(), dst_h.generation()),
                    ) {
                        if !src.bound_ptr.is_null() && !dst.bound_ptr.is_null() {
                            let max_src = src.bound_size.saturating_sub(p.src_offset);
                            let max_dst = dst.bound_size.saturating_sub(p.dst_offset);
                            let copy_len = p.size.min(max_src).min(max_dst) as usize;
                            if copy_len > 0 {
                                // Use `ptr::copy` (memmove) because two VkBuffers may alias the
                                // same VkDeviceMemory range.
                                unsafe {
                                    core::ptr::copy(
                                        src.bound_ptr.add(p.src_offset as usize),
                                        dst.bound_ptr.add(p.dst_offset as usize),
                                        copy_len,
                                    );
                                }
                            }
                        }
                    }
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF.cp_copy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF.cp_copy_calls.fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::FillBuffer => {
                if let Some(p) = unsafe { packet.read_pod::<CmdFillBufferPayload>() } {
                    self.flush_and_wait_idle();
                    let dst_h = GenHandle(p.dst_buffer);
                    let guard = self.shared.pools.buffers.lock().unwrap();
                    if let Some(dst) = guard.get(dst_h.slot(), dst_h.generation()) {
                        if !dst.bound_ptr.is_null() {
                            let avail = dst.bound_size.saturating_sub(p.dst_offset);
                            let bytes = if p.size == u64::MAX {
                                avail
                            } else {
                                p.size.min(avail)
                            };
                            let words = (bytes / 4) as usize;
                            if words > 0 {
                                unsafe {
                                    let ptr = dst.bound_ptr.add(p.dst_offset as usize) as *mut u32;
                                    for i in 0..words {
                                        ptr.add(i).write_unaligned(p.data);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyImageToBuffer | CmdOpcode::CopyImageToBuffer2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyImageToBufferPayload>() } {
                    self.flush_and_wait_idle();
                    let img_h = GenHandle(p.src_image);
                    let buf_h = GenHandle(p.dst_buffer);
                    let img_opt = {
                        let imgs = self.shared.pools.images.lock().unwrap();
                        imgs.get(img_h.slot(), img_h.generation()).copied()
                    };
                    let buf_opt = {
                        let bufs = self.shared.pools.buffers.lock().unwrap();
                        bufs.get(buf_h.slot(), buf_h.generation()).copied()
                    };
                    if let (Some(img), Some(dst)) = (img_opt, buf_opt) {
                        copy_image_to_buffer(&img, &dst, &p);
                    }
                }
            }
            CmdOpcode::CopyBufferToImage | CmdOpcode::CopyBufferToImage2 => {
                let prof_t0 = if crate::stats::profile_enabled() { Some(Instant::now()) } else { None };
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyBufferToImagePayload>() } {
                    self.flush_and_wait_idle();
                    let buf_h = GenHandle(p.src_buffer);
                    let img_h = GenHandle(p.dst_image);
                    let buf_opt = {
                        let bufs = self.shared.pools.buffers.lock().unwrap();
                        bufs.get(buf_h.slot(), buf_h.generation()).copied()
                    };
                    let img_opt = {
                        let imgs = self.shared.pools.images.lock().unwrap();
                        imgs.get(img_h.slot(), img_h.generation()).copied()
                    };
                    if let (Some(src), Some(dst)) = (buf_opt, img_opt) {
                        let t0 = if crate::stats::enabled() { Some(Instant::now()) } else { None };
                        copy_buffer_to_image(&src, &dst, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(dst.bound_ptr);
                        if dst.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                        if let Some(t0) = t0 {
                            crate::stats::STATS.copy_b2i.fetch_add(1, Ordering::Relaxed);
                            crate::stats::STATS.cp_copy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF.cp_copy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF.cp_copy_calls.fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::CopyImage | CmdOpcode::CopyImage2 => {
                let prof_t0 = if crate::stats::profile_enabled() { Some(Instant::now()) } else { None };
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyImagePayload>() } {
                    self.flush_and_wait_idle();
                    let src_h = GenHandle(p.src_image);
                    let dst_h = GenHandle(p.dst_image);
                    let (src_opt, dst_opt) = {
                        let imgs = self.shared.pools.images.lock().unwrap();
                        (
                            imgs.get(src_h.slot(), src_h.generation()).copied(),
                            imgs.get(dst_h.slot(), dst_h.generation()).copied(),
                        )
                    };
                    if let (Some(src), Some(dst)) = (src_opt, dst_opt) {
                        copy_image(&src, &dst, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(dst.bound_ptr);
                        if dst.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                    }
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF.cp_copy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF.cp_copy_calls.fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::BlitImage | CmdOpcode::BlitImage2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBlitImagePayload>() } {
                    self.flush_and_wait_idle();
                    let src_h = GenHandle(p.src_image);
                    let dst_h = GenHandle(p.dst_image);
                    let (src_opt, dst_opt) = {
                        let imgs = self.shared.pools.images.lock().unwrap();
                        (
                            imgs.get(src_h.slot(), src_h.generation()).copied(),
                            imgs.get(dst_h.slot(), dst_h.generation()).copied(),
                        )
                    };
                    if let (Some(src), Some(dst)) = (src_opt, dst_opt) {
                        let t0 = if crate::stats::enabled() || crate::stats::profile_enabled() {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        #[cfg(feature = "workload-hist")]
                        {
                            let w = (p.dst_offsets[1][0] - p.dst_offsets[0][0]).unsigned_abs() as u64;
                            let h = (p.dst_offsets[1][1] - p.dst_offsets[0][1]).unsigned_abs() as u64;
                            let is_fast = src.format == dst.format
                                && is_cached_color_32_format(src.format);
                            vrooom_jit::hist::record_fb_op(
                                vrooom_jit::hist::FbOpKind::Blit,
                                if is_fast {
                                    vrooom_jit::hist::FbPath::BlitFast
                                } else {
                                    vrooom_jit::hist::FbPath::BlitGeneric
                                },
                                dst.format,
                                1,
                                (p.filter as u8) & 1,
                                dst.is_uncached_external,
                                false,
                                1,
                                w * h,
                            );
                        }
                        blit_image(&src, &dst, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(dst.bound_ptr);
                        if dst.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                        if let Some(t0) = t0 {
                            let elapsed = t0.elapsed().as_nanos() as u64;
                            if crate::stats::enabled() {
                                crate::stats::STATS.blits.fetch_add(1, Ordering::Relaxed);
                                crate::stats::STATS.cp_blit_ns.fetch_add(elapsed, Ordering::Relaxed);
                            }
                            if crate::stats::profile_enabled() {
                                crate::stats::record_blit_ns(
                                    src.format as u32,
                                    dst.format as u32,
                                    (p.src_offsets[1][0] - p.src_offsets[0][0]).abs(),
                                    (p.src_offsets[1][1] - p.src_offsets[0][1]).abs(),
                                    (p.dst_offsets[1][0] - p.dst_offsets[0][0]).abs(),
                                    (p.dst_offsets[1][1] - p.dst_offsets[0][1]).abs(),
                                    p.filter,
                                    elapsed,
                                );
                            }
                        }
                    }
                }
            }
            CmdOpcode::ResolveImage | CmdOpcode::ResolveImage2 => {
                let prof_t0 = if crate::stats::profile_enabled() { Some(Instant::now()) } else { None };
                if let Some(p) = unsafe { packet.read_pod::<CmdResolveImagePayload>() } {
                    self.flush_and_wait_idle();
                    let src_h = GenHandle(p.src_image);
                    let dst_h = GenHandle(p.dst_image);
                    let (src_opt, dst_opt) = {
                        let imgs = self.shared.pools.images.lock().unwrap();
                        (
                            imgs.get(src_h.slot(), src_h.generation()).copied(),
                            imgs.get(dst_h.slot(), dst_h.generation()).copied(),
                        )
                    };
                    if let (Some(src), Some(dst)) = (src_opt, dst_opt) {
                        self.resolve_image_cmd_parallel(&src, &dst, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(dst.bound_ptr);
                        if dst.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                        if let Some(t0) = prof_t0 {
                            let el = t0.elapsed().as_nanos() as u64;
                            crate::stats::PROF.cp_resolve_img_ns.fetch_add(el, Ordering::Relaxed);
                            crate::stats::PROF.cp_resolve_img_calls.fetch_add(1, Ordering::Relaxed);
                            crate::stats::record_resolve_img_ns(
                                src.format as u32,
                                dst.format as u32,
                                src.samples,
                                p.extent[0] as usize,
                                p.extent[1] as usize,
                                el,
                            );
                        }
                    }
                }
            }
            CmdOpcode::UpdateBuffer => {
                if let Some(hdr) = unsafe { packet.read_pod::<CmdUpdateBufferHeader>() } {
                    self.flush_and_wait_idle();
                    let hdr_len = core::mem::size_of::<CmdUpdateBufferHeader>();
                    let data_len = (hdr.data_size as usize)
                        .min(packet.payload.len().saturating_sub(hdr_len));
                    let dst_h = GenHandle(hdr.dst_buffer);
                    let guard = self.shared.pools.buffers.lock().unwrap();
                    if let Some(dst) = guard.get(dst_h.slot(), dst_h.generation()) {
                        if !dst.bound_ptr.is_null() && hdr.dst_offset <= dst.bound_size {
                            let avail = (dst.bound_size - hdr.dst_offset) as usize;
                            let copy_len = data_len.min(avail);
                            if copy_len > 0 {
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        packet.payload.as_ptr().add(hdr_len),
                                        dst.bound_ptr.add(hdr.dst_offset as usize),
                                        copy_len,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyMemoryKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyMemoryPayload>() } {
                    self.flush_and_wait_idle();
                    if p.src_address != 0 && p.dst_address != 0 && p.size > 0 {
                        unsafe {
                            core::ptr::copy(
                                p.src_address as *const u8,
                                p.dst_address as *mut u8,
                                p.size as usize,
                            );
                        }
                    }
                }
            }
            CmdOpcode::CopyMemoryToImageKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyMemoryImagePayload>() } {
                    self.flush_and_wait_idle();
                    if p.address != 0 {
                        let img_h = GenHandle(p.image);
                        let img_opt = {
                            let imgs = self.shared.pools.images.lock().unwrap();
                            imgs.get(img_h.slot(), img_h.generation()).copied()
                        };
                        if let Some(dst) = img_opt {
                            let synth_src = BufferState {
                                size: p.address_size,
                                usage: 0,
                                protected: false,
                                bound_ptr: p.address as *mut u8,
                                bound_size: p.address_size,
                            };
                            let b2i = CmdCopyBufferToImagePayload {
                                src_buffer: 0,
                                dst_image: p.image,
                                buffer_offset: 0,
                                buffer_row_length: p.row_length,
                                buffer_image_height: p.image_height,
                                image_offset: p.image_offset,
                                image_extent: p.image_extent,
                                mip_level: p.mip_level,
                                base_array_layer: p.base_array_layer,
                                layer_count: p.layer_count,
                                aspect_mask: p.aspect_mask,
                            };
                            copy_buffer_to_image(&synth_src, &dst, &b2i);
                            self.shared
                                .graphics_arena
                                .invalidate_tracked_ptr(dst.bound_ptr);
                            if dst.is_uncached_external {
                                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyImageToMemoryKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyMemoryImagePayload>() } {
                    self.flush_and_wait_idle();
                    if p.address != 0 {
                        let img_h = GenHandle(p.image);
                        let img_opt = {
                            let imgs = self.shared.pools.images.lock().unwrap();
                            imgs.get(img_h.slot(), img_h.generation()).copied()
                        };
                        if let Some(img) = img_opt {
                            let synth_dst = BufferState {
                                size: p.address_size,
                                usage: 0,
                                protected: false,
                                bound_ptr: p.address as *mut u8,
                                bound_size: p.address_size,
                            };
                            let i2b = CmdCopyImageToBufferPayload {
                                src_image: p.image,
                                dst_buffer: 0,
                                buffer_offset: 0,
                                buffer_row_length: p.row_length,
                                buffer_image_height: p.image_height,
                                image_offset: p.image_offset,
                                image_extent: p.image_extent,
                                mip_level: p.mip_level,
                                base_array_layer: p.base_array_layer,
                                layer_count: p.layer_count,
                                aspect_mask: p.aspect_mask,
                            };
                            copy_image_to_buffer(&img, &synth_dst, &i2b);
                        }
                    }
                }
            }
            CmdOpcode::UpdateMemoryKHR => {
                if let Some(hdr) = unsafe { packet.read_pod::<CmdUpdateMemoryHeader>() } {
                    self.flush_and_wait_idle();
                    let hdr_len = core::mem::size_of::<CmdUpdateMemoryHeader>();
                    let data_len = (hdr.data_size as usize)
                        .min(packet.payload.len().saturating_sub(hdr_len))
                        .min(hdr.dst_size as usize);
                    if hdr.dst_address != 0 && data_len > 0 {
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                packet.payload.as_ptr().add(hdr_len),
                                hdr.dst_address as *mut u8,
                                data_len,
                            );
                        }
                    }
                }
            }
            CmdOpcode::FillMemoryKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdFillMemoryPayload>() } {
                    self.flush_and_wait_idle();
                    if p.dst_address != 0 && p.size != u64::MAX {
                        let words = (p.size / 4) as usize;
                        if words > 0 {
                            unsafe {
                                let ptr = p.dst_address as *mut u32;
                                for i in 0..words {
                                    ptr.add(i).write_unaligned(p.data);
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::ClearColorImage => {
                if let Some(p) = unsafe { packet.read_pod::<CmdClearColorImagePayload>() } {
                    self.flush_and_wait_idle();
                    let img_h = GenHandle(p.image);
                    let img_opt = {
                        let imgs = self.shared.pools.images.lock().unwrap();
                        imgs.get(img_h.slot(), img_h.generation()).copied()
                    };
                    if let Some(img) = img_opt {
                        clear_color_image(&img, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(img.bound_ptr);
                        if img.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                    }
                }
            }
            CmdOpcode::ClearDepthStencilImage => {
                if let Some(p) = unsafe { packet.read_pod::<CmdClearDepthStencilImagePayload>() } {
                    self.flush_and_wait_idle();
                    let img_h = GenHandle(p.image);
                    let img_opt = {
                        let imgs = self.shared.pools.images.lock().unwrap();
                        imgs.get(img_h.slot(), img_h.generation()).copied()
                    };
                    if let Some(img) = img_opt {
                        clear_depth_stencil_image(&img, &p);
                        self.shared
                            .graphics_arena
                            .invalidate_tracked_ptr(img.bound_ptr);
                        if img.is_uncached_external {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                    }
                }
            }
            CmdOpcode::ClearAttachments => {
                let prof_t0 = if crate::stats::profile_enabled() { Some(Instant::now()) } else { None };
                if let Some(p) = unsafe { packet.read_pod::<CmdClearAttachmentsPayload>() } {
                    self.clear_attachments(p);
                    self.invalidate_gfx_state_slot();
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF.cp_clear_att_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF.cp_clear_att_calls.fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::BeginRenderPass | CmdOpcode::BeginRenderPass2 => {
                let prof_t0 = if crate::stats::profile_enabled() { Some(Instant::now()) } else { None };
                if let Some(p) = unsafe { packet.read_pod::<CmdBeginRenderPassPayload>() } {
                    let pod_sz = core::mem::size_of::<CmdBeginRenderPassPayload>();
                    let extra = if packet.payload.len() > pod_sz {
                        &packet.payload[pod_sz..]
                    } else {
                        &[]
                    };
                    self.begin_render_pass(p, extra);
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF.cp_begin_rp_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF.cp_begin_rp_calls.fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::NextSubpass | CmdOpcode::NextSubpass2 => {
                self.advance_subpass();
            }
            CmdOpcode::BeginRendering => {
                let prof_t0 = if crate::stats::profile_enabled() { Some(Instant::now()) } else { None };
                if let Some(p) = unsafe { packet.read_pod::<CmdBeginRenderingPayload>() } {
                    self.begin_rendering(p);
                }
                if let Some(t0) = prof_t0 {
                    crate::stats::PROF.cp_begin_rp_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    crate::stats::PROF.cp_begin_rp_calls.fetch_add(1, Ordering::Relaxed);
                }
            }
            CmdOpcode::EndRenderPass | CmdOpcode::EndRenderPass2 | CmdOpcode::EndRendering => {
                self.end_render_pass_or_rendering();
            }
            CmdOpcode::SetViewport => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetViewportPayload>() } {
                    self.exec_set_viewport(p);
                }
            }
            CmdOpcode::SetScissor => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetScissorPayload>() } {
                    self.exec_set_scissor(p);
                }
            }
            CmdOpcode::SetCullMode => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_cull_mode = Some(vk_cull_mode_to_rast(raw));
                }
            }
            CmdOpcode::SetFrontFace => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_front_face = Some(vk_front_face_to_rast(raw));
                }
            }
            CmdOpcode::SetBlendConstants => {
                if let Some(bc) = unsafe { packet.read_pod::<[f32; 4]>() } {
                    self.exec_set_blend_constants(bc);
                }
            }
            CmdOpcode::SetLineWidth => {
                if let Some(w) = unsafe { packet.read_pod::<f32>() } {
                    self.state.dynamic_line_width = Some(w);
                }
            }
            CmdOpcode::SetLineStipple => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetLineStipplePayload>() } {
                    self.exec_set_line_stipple(p);
                }
            }
            CmdOpcode::SetLineStippleEnableEXT => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_line_stipple_enable(raw);
                }
            }
            CmdOpcode::SetRenderingAttachmentLocations => {
                if let Some(p) =
                    unsafe { packet.read_pod::<CmdSetRenderingAttachmentLocationsPayload>() }
                {
                    if self.state.gpu_work_dirty {
                        self.flush_and_wait_idle();
                    }
                    self.state.dynamic_color_att_locations = if p.has_locations != 0 {
                        Some(p.locations)
                    } else {
                        None
                    };
                    self.invalidate_gfx_state_slot();
                }
            }
            CmdOpcode::SetRenderingInputAttachmentIndices => {
                // Input attachment descriptors directly reference their VkImageView in VROOOM.
            }
            CmdOpcode::SetDepthBias => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetDepthBiasPayload>() } {
                    self.state.dynamic_depth_bias =
                        Some((p.constant_factor, p.clamp, p.slope_factor));
                }
            }
            CmdOpcode::SetStencilCompareMask => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetStencilFaceValPayload>() } {
                    self.exec_set_stencil_compare_mask(p);
                }
            }
            CmdOpcode::SetStencilWriteMask => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetStencilFaceValPayload>() } {
                    self.exec_set_stencil_write_mask(p);
                }
            }
            CmdOpcode::SetStencilReference => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetStencilFaceValPayload>() } {
                    self.exec_set_stencil_reference(p);
                }
            }
            CmdOpcode::SetPrimitiveTopology => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_primitive_topology(raw);
                }
            }
            CmdOpcode::SetDepthTestEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_depth_test_enable(raw);
                }
            }
            CmdOpcode::SetDepthWriteEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_depth_write_enable(raw);
                }
            }
            CmdOpcode::SetSampleLocationsEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetSampleLocationsPayload>() } {
                    self.exec_set_sample_locations(p);
                }
            }
            CmdOpcode::SetDepthCompareOp => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_depth_compare_op(raw);
                }
            }
            CmdOpcode::SetStencilTestEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_stencil_test_enable(raw);
                }
            }
            CmdOpcode::SetStencilOp => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetStencilOpPayload>() } {
                    self.exec_set_stencil_op(p);
                }
            }
            CmdOpcode::SetRasterizerDiscardEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_rasterizer_discard_enable = Some(raw != 0);
                }
            }
            CmdOpcode::SetDepthBiasEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_depth_bias_enable = Some(raw != 0);
                }
            }
            CmdOpcode::SetPrimitiveRestartEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_primitive_restart_enable = Some(raw != 0);
                }
            }
            CmdOpcode::SetLogicOpEXT => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.exec_set_logic_op(raw);
                }
            }
            CmdOpcode::SetDepthBoundsTestEnable => {
                if let Some(raw) = unsafe { packet.read_pod::<u32>() } {
                    self.state.dynamic_depth_bounds_test_enable = Some(raw != 0);
                }
            }
            CmdOpcode::SetDepthBounds => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetDepthBoundsPayload>() } {
                    self.state.dynamic_depth_bounds = Some((p.min_depth_bounds, p.max_depth_bounds));
                }
            }
            CmdOpcode::SetPatchControlPointsEXT => {}
            CmdOpcode::SetVertexInputEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdSetVertexInputPayload>() } {
                    self.exec_set_vertex_input(&p);
                }
            }
            CmdOpcode::BindVertexBuffers => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindVertexBuffersPayload>() } {
                    self.exec_bind_vertex_buffers(&p);
                }
            }
            CmdOpcode::BindVertexBuffers2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindVertexBuffers2Payload>() } {
                    self.exec_bind_vertex_buffers2(&p);
                }
            }
            CmdOpcode::BindVertexBuffers3KHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindVertexBuffers3Payload>() } {
                    self.exec_bind_vertex_buffers3(&p);
                }
            }
            CmdOpcode::BindIndexBuffer | CmdOpcode::BindIndexBuffer2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindIndexBufferPayload>() } {
                    self.exec_bind_index_buffer(p);
                }
            }
            CmdOpcode::BindIndexBuffer3KHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdBindIndexBuffer3Payload>() } {
                    self.exec_bind_index_buffer3(p);
                }
            }
            CmdOpcode::Dispatch => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDispatchPayload>() } {
                    self.dispatch_compute_base([0, 0, 0], p);
                }
            }
            CmdOpcode::DispatchBase => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDispatchBasePayload>() } {
                    self.dispatch_compute_base(
                        [p.base_group_x, p.base_group_y, p.base_group_z],
                        CmdDispatchPayload {
                            group_count_x: p.group_count_x,
                            group_count_y: p.group_count_y,
                            group_count_z: p.group_count_z,
                        },
                    );
                }
            }
            CmdOpcode::DispatchIndirect => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDispatchIndirectPayload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    let buf_h = GenHandle(p.buffer);
                    let cmd_opt = {
                        let bufs = self.shared.pools.buffers.lock().unwrap();
                        bufs.get(buf_h.slot(), buf_h.generation()).and_then(|b| {
                            if !b.bound_ptr.is_null()
                                && p.offset.saturating_add(12) <= b.bound_size
                            {
                                let cmd = unsafe {
                                    core::ptr::read_unaligned(
                                        b.bound_ptr.add(p.offset as usize)
                                            as *const sys::VkDispatchIndirectCommand,
                                    )
                                };
                                Some(cmd)
                            } else {
                                None
                            }
                        })
                    };
                    if let Some(cmd) = cmd_opt {
                        self.dispatch_compute_base(
                            [0, 0, 0],
                            CmdDispatchPayload {
                                group_count_x: cmd.x,
                                group_count_y: cmd.y,
                                group_count_z: cmd.z,
                            },
                        );
                    }
                }
            }
            CmdOpcode::DispatchIndirect2KHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDispatchIndirect2Payload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    if p.address != 0 && p.size >= 12 {
                        let cmd = unsafe {
                            core::ptr::read_unaligned(
                                p.address as *const sys::VkDispatchIndirectCommand,
                            )
                        };
                        self.dispatch_compute_base(
                            [0, 0, 0],
                            CmdDispatchPayload {
                                group_count_x: cmd.x,
                                group_count_y: cmd.y,
                                group_count_z: cmd.z,
                            },
                        );
                    }
                }
            }
            CmdOpcode::Draw => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawPayload>() } {
                    self.execute_draw(
                        false,
                        p.vertex_count,
                        p.instance_count,
                        p.first_vertex,
                        0,
                        p.first_instance,
                        0,
                    );
                }
            }
            CmdOpcode::DrawIndexed => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndexedPayload>() } {
                    self.execute_draw(
                        true,
                        p.index_count,
                        p.instance_count,
                        p.first_index,
                        p.vertex_offset,
                        p.first_instance,
                        0,
                    );
                }
            }
            CmdOpcode::DrawIndirect | CmdOpcode::DrawIndexedIndirect => {
                let indexed = opcode == CmdOpcode::DrawIndexedIndirect;
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirectPayload>() } {
                    self.execute_draw_indirect(indexed, p.buffer, p.offset, p.draw_count, p.stride);
                }
            }
            CmdOpcode::DrawIndirectCount | CmdOpcode::DrawIndexedIndirectCount => {
                let indexed = opcode == CmdOpcode::DrawIndexedIndirectCount;
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirectCountPayload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    let cnt_h = GenHandle(p.count_buffer);
                    let actual_count = {
                        let bufs = self.shared.pools.buffers.lock().unwrap();
                        bufs.get(cnt_h.slot(), cnt_h.generation())
                            .and_then(|b| {
                                if !b.bound_ptr.is_null()
                                    && p.count_buffer_offset.saturating_add(4) <= b.bound_size
                                {
                                    Some(unsafe {
                                        core::ptr::read_unaligned(
                                            b.bound_ptr.add(p.count_buffer_offset as usize)
                                                as *const u32,
                                        )
                                    })
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0)
                            .min(p.max_draw_count)
                    };
                    self.execute_draw_indirect(indexed, p.buffer, p.offset, actual_count, p.stride);
                }
            }
            CmdOpcode::DrawIndirect2KHR | CmdOpcode::DrawIndexedIndirect2KHR => {
                let indexed = opcode == CmdOpcode::DrawIndexedIndirect2KHR;
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirect2Payload>() } {
                    if p.draw_count > 0 && p.address != 0 {
                        if self.state.async_mem_write_dirty {
                            self.flush_and_wait_idle();
                        }
                        self.execute_draw_indirect_ptr(
                            indexed,
                            p.address as *const u8,
                            p.size,
                            0,
                            p.draw_count,
                            p.stride,
                        );
                    }
                }
            }
            CmdOpcode::DrawIndirectCount2KHR | CmdOpcode::DrawIndexedIndirectCount2KHR => {
                let indexed = opcode == CmdOpcode::DrawIndexedIndirectCount2KHR;
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirectCount2Payload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    let actual_count = if p.count_address != 0 && p.count_size >= 4 {
                        unsafe { core::ptr::read_unaligned(p.count_address as *const u32) }
                            .min(p.max_draw_count)
                    } else {
                        0
                    };
                    if actual_count > 0 && p.address != 0 {
                        self.execute_draw_indirect_ptr(
                            indexed,
                            p.address as *const u8,
                            p.size,
                            0,
                            actual_count,
                            p.stride,
                        );
                    }
                }
            }
            CmdOpcode::BindTransformFeedbackBuffersEXT
            | CmdOpcode::BindTransformFeedbackBuffers2EXT => {
                if let Some(p) =
                    unsafe { packet.read_pod::<CmdBindTransformFeedbackBuffersPayload>() }
                {
                    let first = p.first_binding as usize;
                    let count = (p.binding_count as usize).min(4usize.saturating_sub(first));
                    let bufs = if p.is_addr == 0 {
                        Some(self.shared.pools.buffers.lock().unwrap())
                    } else {
                        None
                    };
                    for i in 0..count {
                        let slot = first + i;
                        let mut ptr = core::ptr::null_mut();
                        let mut sz = 0u64;
                        if p.is_addr != 0 {
                            let addr = p.buffers_or_addrs[i];
                            if addr != 0 {
                                ptr = addr as *mut u8;
                                sz = p.sizes[i];
                            }
                        } else if let Some(ref guard) = bufs {
                            let h = GenHandle(p.buffers_or_addrs[i]);
                            if h.matches_kind(HandleKind::Buffer) {
                                if let Some(b) = guard.get(h.slot(), h.generation()) {
                                    let off = p.offsets[i];
                                    if !b.bound_ptr.is_null() && off <= b.bound_size {
                                        let avail = b.bound_size - off;
                                        let req = p.sizes[i];
                                        ptr = unsafe { b.bound_ptr.add(off as usize) };
                                        sz = if req == u64::MAX { avail } else { avail.min(req) };
                                    }
                                }
                            }
                        }
                        self.state.xfb_ptrs[slot] = ptr;
                        self.state.xfb_sizes[slot] = sz;
                        self.state.xfb_cursors[slot] = 0;
                    }
                }
            }
            CmdOpcode::BeginTransformFeedbackEXT | CmdOpcode::BeginTransformFeedback2EXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdTransformFeedbackCounterPayload>() }
                {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    self.state.xfb_cursors = [0; 4];
                    let first = p.first_counter as usize;
                    let count = (p.counter_count as usize).min(4usize.saturating_sub(first));
                    if count > 0 {
                        let bufs = if p.is_addr == 0 {
                            Some(self.shared.pools.buffers.lock().unwrap())
                        } else {
                            None
                        };
                        for i in 0..count {
                            let slot = first + i;
                            let val = if p.is_addr != 0 {
                                let addr = p.buffers_or_addrs[i];
                                if addr != 0 {
                                    unsafe { core::ptr::read_unaligned(addr as *const u32) }
                                } else {
                                    0
                                }
                            } else if let Some(ref guard) = bufs {
                                let h = GenHandle(p.buffers_or_addrs[i]);
                                if h.matches_kind(HandleKind::Buffer) {
                                    guard
                                        .get(h.slot(), h.generation())
                                        .and_then(|b| {
                                            let off = p.offsets[i];
                                            if !b.bound_ptr.is_null()
                                                && off.saturating_add(4) <= b.bound_size
                                            {
                                                Some(unsafe {
                                                    core::ptr::read_unaligned(
                                                        b.bound_ptr.add(off as usize) as *const u32,
                                                    )
                                                })
                                            } else {
                                                None
                                            }
                                        })
                                        .unwrap_or(0)
                                } else {
                                    0
                                }
                            } else {
                                0
                            };
                            self.state.xfb_cursors[slot] = val as u64;
                        }
                    }
                    self.state.xfb_active = true;
                }
            }
            CmdOpcode::EndTransformFeedbackEXT | CmdOpcode::EndTransformFeedback2EXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdTransformFeedbackCounterPayload>() }
                {
                    self.flush_and_wait_idle();
                    let first = p.first_counter as usize;
                    let count = (p.counter_count as usize).min(4usize.saturating_sub(first));
                    if count > 0 {
                        let bufs = if p.is_addr == 0 {
                            Some(self.shared.pools.buffers.lock().unwrap())
                        } else {
                            None
                        };
                        for i in 0..count {
                            let slot = first + i;
                            let val = self.state.xfb_cursors[slot] as u32;
                            if p.is_addr != 0 {
                                let addr = p.buffers_or_addrs[i];
                                if addr != 0 {
                                    unsafe {
                                        core::ptr::write_unaligned(addr as *mut u32, val);
                                    }
                                }
                            } else if let Some(ref guard) = bufs {
                                let h = GenHandle(p.buffers_or_addrs[i]);
                                if h.matches_kind(HandleKind::Buffer) {
                                    if let Some(b) = guard.get(h.slot(), h.generation()) {
                                        let off = p.offsets[i];
                                        if !b.bound_ptr.is_null()
                                            && off.saturating_add(4) <= b.bound_size
                                        {
                                            unsafe {
                                                core::ptr::write_unaligned(
                                                    b.bound_ptr.add(off as usize) as *mut u32,
                                                    val,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.state.xfb_active = false;
                }
            }
            CmdOpcode::DrawIndirectByteCountEXT | CmdOpcode::DrawIndirectByteCount2EXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdDrawIndirectByteCountPayload>() } {
                    if self.state.async_mem_write_dirty {
                        self.flush_and_wait_idle();
                    }
                    let counter_val: u32 = if p.is_addr != 0 {
                        if p.buffer_or_addr != 0 {
                            unsafe { core::ptr::read_unaligned(p.buffer_or_addr as *const u32) }
                        } else {
                            0
                        }
                    } else {
                        let h = GenHandle(p.buffer_or_addr);
                        let bufs = self.shared.pools.buffers.lock().unwrap();
                        if h.matches_kind(HandleKind::Buffer) {
                            bufs.get(h.slot(), h.generation())
                                .and_then(|b| {
                                    if !b.bound_ptr.is_null()
                                        && p.buffer_offset.saturating_add(4) <= b.bound_size
                                    {
                                        Some(unsafe {
                                            core::ptr::read_unaligned(
                                                b.bound_ptr.add(p.buffer_offset as usize)
                                                    as *const u32,
                                            )
                                        })
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0)
                        } else {
                            0
                        }
                    };
                    let vcount = if counter_val > p.counter_offset && p.vertex_stride > 0 {
                        (counter_val - p.counter_offset) / p.vertex_stride
                    } else {
                        0
                    };
                    if vcount > 0 && p.instance_count > 0 {
                        self.execute_draw(
                            false,
                            vcount,
                            p.instance_count,
                            0,
                            0,
                            p.first_instance,
                            0,
                        );
                    }
                }
            }
            CmdOpcode::ExecuteCommands => {
                if let Some(p) = unsafe { packet.read_pod::<CmdExecuteCommandsPayload>() } {
                    self.exec_execute_commands(p);
                }
            }
            CmdOpcode::ResetQueryPool => {
                if let Some(p) = unsafe { packet.read_pod::<CmdQueryPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.query_pool);
                    if h.matches_kind(HandleKind::QueryPool) {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unwrap();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            qp.reset(p.first_query, p.query_count);
                        }
                    }
                }
            }
            CmdOpcode::BeginQuery | CmdOpcode::BeginQueryIndexedEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdQueryPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.query_pool);
                    if h.matches_kind(HandleKind::QueryPool) {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unwrap();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            let idx = p.first_query as usize;
                            let view_cnt = self.state.active_view_mask.count_ones().max(1);
                            if idx < qp.available.len() {
                                qp.reset(p.first_query, view_cnt);
                                match qp.query_type {
                                    sys::VK_QUERY_TYPE_OCCLUSION => {
                                        self.state.active_occlusion_query =
                                            Some((qp, p.first_query));
                                        self.state.gfx_state_dirty = true;
                                    }
                                    sys::VK_QUERY_TYPE_PIPELINE_STATISTICS => {
                                        self.state.active_pipe_stats_query =
                                            Some((qp, p.first_query));
                                        self.state.gfx_state_dirty = true;
                                    }
                                    sys::VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT => {
                                        let stream = p.index as usize;
                                        if stream < 4 {
                                            self.state.active_prim_gen_queries[stream] =
                                                Some((qp, p.first_query));
                                        }
                                    }
                                    sys::VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT => {
                                        let stream = p.index as usize;
                                        if stream < 4 {
                                            self.state.active_xfb_queries[stream] =
                                                Some((qp, p.first_query));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::EndQuery | CmdOpcode::EndQueryIndexedEXT => {
                if let Some(p) = unsafe { packet.read_pod::<CmdQueryPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.query_pool);
                    if h.matches_kind(HandleKind::QueryPool) {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unwrap();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            let idx = p.first_query as usize;
                            let view_cnt = self.state.active_view_mask.count_ones().max(1) as usize;
                            for k in 0..view_cnt {
                                if idx + k < qp.available.len() {
                                    qp.available[idx + k].store(true, Ordering::Release);
                                }
                            }
                            match qp.query_type {
                                sys::VK_QUERY_TYPE_OCCLUSION => {
                                    self.state.active_occlusion_query = None;
                                    self.state.gfx_state_dirty = true;
                                }
                                sys::VK_QUERY_TYPE_PIPELINE_STATISTICS => {
                                    self.state.active_pipe_stats_query = None;
                                    self.state.gfx_state_dirty = true;
                                }
                                sys::VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT => {
                                    let stream = p.index as usize;
                                    if stream < 4 {
                                        self.state.active_prim_gen_queries[stream] = None;
                                    }
                                }
                                sys::VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT => {
                                    let stream = p.index as usize;
                                    if stream < 4 {
                                        self.state.active_xfb_queries[stream] = None;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            CmdOpcode::WriteTimestamp | CmdOpcode::WriteTimestamp2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdQueryPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.query_pool);
                    if h.matches_kind(HandleKind::QueryPool) {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unwrap();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            let idx = p.first_query as usize;
                            let view_cnt = self.state.active_view_mask.count_ones().max(1) as usize;
                            let ns = self.shared.clock_origin.elapsed().as_nanos() as u64;
                            for k in 0..view_cnt {
                                if idx + k < qp.values.len() {
                                    qp.values[idx + k].store(ns, Ordering::Release);
                                    qp.available[idx + k].store(true, Ordering::Release);
                                }
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyQueryPoolResults => {
                if let Some(p) = unsafe { packet.read_pod::<CmdCopyQueryPoolResultsPayload>() } {
                    self.flush_and_wait_idle();
                    let qh = GenHandle(p.query_pool);
                    let bh = GenHandle(p.dst_buffer);
                    if qh.matches_kind(HandleKind::QueryPool) && bh.matches_kind(HandleKind::Buffer)
                    {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unwrap();
                            guard.get(qh.slot(), qh.generation()).cloned()
                        };
                        let buf_opt = {
                            let guard = self.shared.pools.buffers.lock().unwrap();
                            guard.get(bh.slot(), bh.generation()).copied()
                        };
                        if let (Some(qp), Some(buf)) = (qp_opt, buf_opt) {
                            if !buf.bound_ptr.is_null() && p.dst_offset <= buf.bound_size {
                                let dst_ptr = unsafe { buf.bound_ptr.add(p.dst_offset as usize) };
                                let dst_size = (buf.bound_size - p.dst_offset) as usize;
                                let _ = qp.write_results(
                                    p.first_query,
                                    p.query_count,
                                    dst_ptr,
                                    dst_size,
                                    p.stride,
                                    p.flags,
                                );
                            }
                        }
                    }
                }
            }
            CmdOpcode::CopyQueryPoolResultsToMemoryKHR => {
                if let Some(p) =
                    unsafe { packet.read_pod::<CmdCopyQueryPoolResultsToMemoryPayload>() }
                {
                    self.flush_and_wait_idle();
                    let qh = GenHandle(p.query_pool);
                    if qh.matches_kind(HandleKind::QueryPool) && p.dst_address != 0 {
                        let qp_opt = {
                            let guard = self.shared.pools.query_pools.lock().unwrap();
                            guard.get(qh.slot(), qh.generation()).cloned()
                        };
                        if let Some(qp) = qp_opt {
                            let _ = qp.write_results(
                                p.first_query,
                                p.query_count,
                                p.dst_address as *mut u8,
                                p.dst_size as usize,
                                p.stride,
                                p.flags,
                            );
                        }
                    }
                }
            }
            CmdOpcode::SetEvent | CmdOpcode::SetEvent2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdEventPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.event);
                    if h.matches_kind(HandleKind::Event) {
                        let ev_opt = {
                            let guard = self.shared.pools.events.lock().unwrap();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(ev) = ev_opt {
                            ev.set();
                        }
                    }
                }
            }
            CmdOpcode::ResetEvent | CmdOpcode::ResetEvent2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdEventPayload>() } {
                    self.flush_and_wait_idle();
                    let h = GenHandle(p.event);
                    if h.matches_kind(HandleKind::Event) {
                        let ev_opt = {
                            let guard = self.shared.pools.events.lock().unwrap();
                            guard.get(h.slot(), h.generation()).cloned()
                        };
                        if let Some(ev) = ev_opt {
                            ev.reset();
                        }
                    }
                }
            }
            CmdOpcode::BuildAccelerationStructuresKHR
            | CmdOpcode::BuildAccelerationStructuresIndirectKHR
            | CmdOpcode::CopyAccelerationStructureKHR
            | CmdOpcode::CopyAccelerationStructureToMemoryKHR
            | CmdOpcode::CopyMemoryToAccelerationStructureKHR
            | CmdOpcode::WriteAccelerationStructuresPropertiesKHR => {
                if let Some(p) = unsafe { packet.read_pod::<CmdAsJobPayload>() } {
                    if self.state.gpu_work_dirty {
                        self.flush_and_wait_idle();
                    }
                    if p.job_ptr != 0 {
                        let job = unsafe { &*(p.job_ptr as *const AsCmdJob) };
                        execute_as_cmd_job(&self.shared.pools, job);
                    }
                }
            }
            CmdOpcode::WaitEvents | CmdOpcode::WaitEvents2 => {
                if let Some(p) = unsafe { packet.read_pod::<CmdWaitEventsPayload>() } {
                    self.flush_and_wait_idle();
                    let count = (p.event_count as usize).min(16);
                    for i in 0..count {
                        let h = GenHandle(p.events[i]);
                        if h.matches_kind(HandleKind::Event) {
                            let ev_opt = {
                                let guard = self.shared.pools.events.lock().unwrap();
                                guard.get(h.slot(), h.generation()).cloned()
                            };
                            if let Some(ev) = ev_opt {
                                ev.wait_until_set(&self.shared.shutdown);
                            }
                        }
                    }
                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                }
            }
            _ => {}
        }
    }
}

// ============================================================================
// Direct-Threaded Command Buffer Executor (Limited Tail-Call Dispatch)
// ============================================================================

/// Concrete CP direct-threaded handler signature (3 register args: `rdi`, `rsi`, `edx` -> `rax`).
/// Hot leaf handlers tail-call the next handler up to `MAX_CP_TAIL_CHAIN` steps before returning
/// `next_pc` to the trampoline, guaranteeing zero stack overflow even if LLVM misses TCO.
type CpCmdFn = unsafe fn(&mut CpTokenSink<'_>, *const u8, u32) -> *const u8;

const MAX_CP_TAIL_CHAIN: u32 = 16;

#[inline(always)]
unsafe fn cp_tail_next(sink: &mut CpTokenSink<'_>, next_pc: *const u8, budget: u32) -> *const u8 {
    if budget > 0 {
        let next_hdr = &*(next_pc as *const TokenHeader);
        let next_fn: CpCmdFn = core::mem::transmute(next_hdr.handler.0);
        return next_fn(sink, next_pc, budget - 1);
    }
    next_pc
}

#[inline(always)]
unsafe fn cp_next_pc(pc: *const u8) -> *const u8 {
    let hdr = &*(pc as *const TokenHeader);
    pc.add(hdr.byte_len as usize)
}

#[inline(always)]
unsafe fn cp_read_pod<T: Copy>(pc: *const u8) -> T {
    core::ptr::read_unaligned(pc.add(core::mem::size_of::<TokenHeader>()) as *const T)
}

/// Borrow an inline POD payload directly inside the 8-byte aligned token slab (zero stack copy!).
#[inline(always)]
unsafe fn cp_ref_pod<'a, T: Copy>(pc: *const u8) -> &'a T {
    const { assert!(core::mem::align_of::<T>() <= 8) };
    &*(pc.add(core::mem::size_of::<TokenHeader>()) as *const T)
}

/// Execute a `TokenChunk` via direct-threaded limited-tail-call handlers baked at record time.
/// Falls back transparently to `interpret_chunk` if the chunk was created without a dispatch table.
#[inline(never)]
fn execute_chunk_threaded(chunk: &TokenChunk, sink: &mut CpTokenSink<'_>) -> u64 {
    if !chunk.has_dispatch_table() {
        return interpret_chunk(chunk, sink) as u64;
    }
    let mut total_tokens = 0u64;
    let slab_count = chunk.active_slab_count();
    for s in 0..slab_count {
        let mut pc = chunk.slab_ptr(s);
        while !pc.is_null() {
            let hdr = unsafe { &*(pc as *const TokenHeader) };
            let f: CpCmdFn = unsafe { core::mem::transmute(hdr.handler.0) };
            pc = unsafe { f(sink, pc, MAX_CP_TAIL_CHAIN) };
        }
        total_tokens += chunk.slab_token_count(s) as u64;
    }
    total_tokens
}

unsafe fn cp_cmd_end_slab(_sink: &mut CpTokenSink<'_>, _pc: *const u8, _budget: u32) -> *const u8 {
    core::ptr::null()
}

unsafe fn cp_cmd_nop(sink: &mut CpTokenSink<'_>, pc: *const u8, budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    cp_tail_next(sink, next_pc, budget)
}

/// Cold/infrequent opcode fallback: reconstructs `TokenPacket` and delegates to `TokenSink::on_token`,
/// then returns `next_pc` to the trampoline.
unsafe fn cp_cmd_cold(sink: &mut CpTokenSink<'_>, pc: *const u8, _budget: u32) -> *const u8 {
    let hdr = core::ptr::read_unaligned(pc as *const TokenHeader);
    let len = hdr.byte_len as usize;
    let hdr_sz = core::mem::size_of::<TokenHeader>();
    let payload_len = len.saturating_sub(hdr_sz);
    let payload = core::slice::from_raw_parts(pc.add(hdr_sz), payload_len);
    if let Some(op) = hdr.opcode_enum() {
        sink.on_token(op, TokenPacket { header: hdr, payload });
    }
    pc.add(len)
}

unsafe fn cp_cmd_bind_pipeline(sink: &mut CpTokenSink<'_>, pc: *const u8, budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdBindPipelinePayload>(pc);
    sink.exec_bind_pipeline(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_bind_descriptor_sets(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindDescriptorSetsPayload>(pc);
    sink.exec_bind_descriptor_sets(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_push_constants(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdPushConstantsPayload>(pc);
    sink.exec_push_constants(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_bind_vertex_buffers(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindVertexBuffersPayload>(pc);
    sink.exec_bind_vertex_buffers(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_bind_vertex_buffers2(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindVertexBuffers2Payload>(pc);
    sink.exec_bind_vertex_buffers2(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_bind_vertex_buffers3(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdBindVertexBuffers3Payload>(pc);
    sink.exec_bind_vertex_buffers3(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_bind_index_buffer(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdBindIndexBufferPayload>(pc);
    sink.exec_bind_index_buffer(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_bind_index_buffer3(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdBindIndexBuffer3Payload>(pc);
    sink.exec_bind_index_buffer3(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_viewport(sink: &mut CpTokenSink<'_>, pc: *const u8, budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetViewportPayload>(pc);
    sink.exec_set_viewport(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_scissor(sink: &mut CpTokenSink<'_>, pc: *const u8, budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetScissorPayload>(pc);
    sink.exec_set_scissor(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_cull_mode(sink: &mut CpTokenSink<'_>, pc: *const u8, budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_cull_mode = Some(vk_cull_mode_to_rast(raw));
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_front_face(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_front_face = Some(vk_front_face_to_rast(raw));
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_blend_constants(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let bc = cp_read_pod::<[f32; 4]>(pc);
    sink.exec_set_blend_constants(bc);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_line_width(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let w = cp_read_pod::<f32>(pc);
    sink.state.dynamic_line_width = Some(w);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_line_stipple(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetLineStipplePayload>(pc);
    sink.exec_set_line_stipple(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_line_stipple_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_line_stipple_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_depth_bias(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetDepthBiasPayload>(pc);
    sink.state.dynamic_depth_bias = Some((p.constant_factor, p.clamp, p.slope_factor));
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_stencil_compare_mask(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetStencilFaceValPayload>(pc);
    sink.exec_set_stencil_compare_mask(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_stencil_write_mask(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetStencilFaceValPayload>(pc);
    sink.exec_set_stencil_write_mask(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_stencil_reference(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetStencilFaceValPayload>(pc);
    sink.exec_set_stencil_reference(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_primitive_topology(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_primitive_topology(raw);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_depth_test_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_depth_test_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_depth_write_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_depth_write_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_sample_locations(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetSampleLocationsPayload>(pc);
    sink.exec_set_sample_locations(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_depth_compare_op(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_depth_compare_op(raw);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_stencil_test_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_stencil_test_enable(raw);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_stencil_op(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetStencilOpPayload>(pc);
    sink.exec_set_stencil_op(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_rasterizer_discard_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_rasterizer_discard_enable = Some(raw != 0);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_depth_bias_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_depth_bias_enable = Some(raw != 0);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_primitive_restart_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_primitive_restart_enable = Some(raw != 0);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_logic_op(sink: &mut CpTokenSink<'_>, pc: *const u8, budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.exec_set_logic_op(raw);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_depth_bounds_test_enable(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let raw = cp_read_pod::<u32>(pc);
    sink.state.dynamic_depth_bounds_test_enable = Some(raw != 0);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_depth_bounds(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdSetDepthBoundsPayload>(pc);
    sink.state.dynamic_depth_bounds = Some((p.min_depth_bounds, p.max_depth_bounds));
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_set_vertex_input(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_ref_pod::<CmdSetVertexInputPayload>(pc);
    sink.exec_set_vertex_input(p);
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_draw(sink: &mut CpTokenSink<'_>, pc: *const u8, budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDrawPayload>(pc);
    sink.execute_draw(
        false,
        p.vertex_count,
        p.instance_count,
        p.first_vertex,
        0,
        p.first_instance,
        0,
    );
    cp_tail_next(sink, next_pc, budget)
}

unsafe fn cp_cmd_draw_indexed(sink: &mut CpTokenSink<'_>, pc: *const u8, budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDrawIndexedPayload>(pc);
    sink.execute_draw(
        true,
        p.index_count,
        p.instance_count,
        p.first_index,
        p.vertex_offset,
        p.first_instance,
        0,
    );
    cp_tail_next(sink, next_pc, budget)
}

// Heavy / pass-boundary handlers: execute and return `next_pc` to the trampoline (resets budget).

unsafe fn cp_cmd_draw_indirect(sink: &mut CpTokenSink<'_>, pc: *const u8, _budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDrawIndirectPayload>(pc);
    sink.execute_draw_indirect(false, p.buffer, p.offset, p.draw_count, p.stride);
    next_pc
}

unsafe fn cp_cmd_draw_indexed_indirect(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDrawIndirectPayload>(pc);
    sink.execute_draw_indirect(true, p.buffer, p.offset, p.draw_count, p.stride);
    next_pc
}

unsafe fn cp_cmd_dispatch(sink: &mut CpTokenSink<'_>, pc: *const u8, _budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDispatchPayload>(pc);
    sink.dispatch_compute_base([0, 0, 0], p);
    next_pc
}

unsafe fn cp_cmd_dispatch_base(sink: &mut CpTokenSink<'_>, pc: *const u8, _budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdDispatchBasePayload>(pc);
    sink.dispatch_compute_base(
        [p.base_group_x, p.base_group_y, p.base_group_z],
        CmdDispatchPayload {
            group_count_x: p.group_count_x,
            group_count_y: p.group_count_y,
            group_count_z: p.group_count_z,
        },
    );
    next_pc
}

unsafe fn cp_cmd_pipeline_barrier(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let hdr = &*(pc as *const TokenHeader);
    let next_pc = pc.add(hdr.byte_len as usize);
    let p = cp_read_pod::<CmdPipelineBarrierPayload>(pc);
    sink.exec_pipeline_barrier(false, hdr.flags, p);
    next_pc
}

unsafe fn cp_cmd_pipeline_barrier2(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let hdr = &*(pc as *const TokenHeader);
    let next_pc = pc.add(hdr.byte_len as usize);
    let p = cp_read_pod::<CmdPipelineBarrierPayload>(pc);
    sink.exec_pipeline_barrier(true, hdr.flags, p);
    next_pc
}

unsafe fn cp_cmd_begin_render_pass(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let prof_t0 = if crate::stats::profile_enabled() {
        Some(Instant::now())
    } else {
        None
    };
    let hdr = core::ptr::read_unaligned(pc as *const TokenHeader);
    let total_payload = (hdr.byte_len as usize).saturating_sub(core::mem::size_of::<TokenHeader>());
    let pod_sz = core::mem::size_of::<CmdBeginRenderPassPayload>();
    let p = cp_read_pod::<CmdBeginRenderPassPayload>(pc);
    let extra = if hdr.flags != 0 && total_payload > pod_sz {
        core::slice::from_raw_parts(
            pc.add(core::mem::size_of::<TokenHeader>() + pod_sz),
            total_payload - pod_sz,
        )
    } else {
        &[]
    };
    sink.begin_render_pass(p, extra);
    if let Some(t0) = prof_t0 {
        crate::stats::PROF
            .cp_begin_rp_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        crate::stats::PROF
            .cp_begin_rp_calls
            .fetch_add(1, Ordering::Relaxed);
    }
    next_pc
}

unsafe fn cp_cmd_next_subpass(sink: &mut CpTokenSink<'_>, pc: *const u8, _budget: u32) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    sink.advance_subpass();
    next_pc
}

unsafe fn cp_cmd_begin_rendering(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let prof_t0 = if crate::stats::profile_enabled() {
        Some(Instant::now())
    } else {
        None
    };
    let p = cp_read_pod::<CmdBeginRenderingPayload>(pc);
    sink.begin_rendering(p);
    if let Some(t0) = prof_t0 {
        crate::stats::PROF
            .cp_begin_rp_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        crate::stats::PROF
            .cp_begin_rp_calls
            .fetch_add(1, Ordering::Relaxed);
    }
    next_pc
}

unsafe fn cp_cmd_end_render_pass(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    sink.end_render_pass_or_rendering();
    next_pc
}

unsafe fn cp_cmd_execute_commands(
    sink: &mut CpTokenSink<'_>,
    pc: *const u8,
    _budget: u32,
) -> *const u8 {
    let next_pc = cp_next_pc(pc);
    let p = cp_read_pod::<CmdExecuteCommandsPayload>(pc);
    sink.exec_execute_commands(p);
    next_pc
}

const fn build_cp_dispatch_table() -> [CmdFnPtr; CmdOpcode::COUNT] {
    let mut t = [CmdFnPtr(cp_cmd_cold as *const ()); CmdOpcode::COUNT];
    t[CmdOpcode::Nop as usize] = CmdFnPtr(cp_cmd_nop as *const ());
    t[CmdOpcode::SetPatchControlPointsEXT as usize] = CmdFnPtr(cp_cmd_nop as *const ());
    t[CmdOpcode::SetRenderingInputAttachmentIndices as usize] = CmdFnPtr(cp_cmd_nop as *const ());
    t[CmdOpcode::BindPipeline as usize] = CmdFnPtr(cp_cmd_bind_pipeline as *const ());
    t[CmdOpcode::BindDescriptorSets as usize] = CmdFnPtr(cp_cmd_bind_descriptor_sets as *const ());
    t[CmdOpcode::PushConstants as usize] = CmdFnPtr(cp_cmd_push_constants as *const ());
    t[CmdOpcode::BindVertexBuffers as usize] = CmdFnPtr(cp_cmd_bind_vertex_buffers as *const ());
    t[CmdOpcode::BindVertexBuffers2 as usize] = CmdFnPtr(cp_cmd_bind_vertex_buffers2 as *const ());
    t[CmdOpcode::BindVertexBuffers3KHR as usize] = CmdFnPtr(cp_cmd_bind_vertex_buffers3 as *const ());
    t[CmdOpcode::BindIndexBuffer as usize] = CmdFnPtr(cp_cmd_bind_index_buffer as *const ());
    t[CmdOpcode::BindIndexBuffer2 as usize] = CmdFnPtr(cp_cmd_bind_index_buffer as *const ());
    t[CmdOpcode::BindIndexBuffer3KHR as usize] = CmdFnPtr(cp_cmd_bind_index_buffer3 as *const ());
    t[CmdOpcode::SetViewport as usize] = CmdFnPtr(cp_cmd_set_viewport as *const ());
    t[CmdOpcode::SetScissor as usize] = CmdFnPtr(cp_cmd_set_scissor as *const ());
    t[CmdOpcode::SetCullMode as usize] = CmdFnPtr(cp_cmd_set_cull_mode as *const ());
    t[CmdOpcode::SetFrontFace as usize] = CmdFnPtr(cp_cmd_set_front_face as *const ());
    t[CmdOpcode::SetBlendConstants as usize] = CmdFnPtr(cp_cmd_set_blend_constants as *const ());
    t[CmdOpcode::SetLineWidth as usize] = CmdFnPtr(cp_cmd_set_line_width as *const ());
    t[CmdOpcode::SetLineStipple as usize] = CmdFnPtr(cp_cmd_set_line_stipple as *const ());
    t[CmdOpcode::SetLineStippleEnableEXT as usize] =
        CmdFnPtr(cp_cmd_set_line_stipple_enable as *const ());
    t[CmdOpcode::SetDepthBias as usize] = CmdFnPtr(cp_cmd_set_depth_bias as *const ());
    t[CmdOpcode::SetStencilCompareMask as usize] =
        CmdFnPtr(cp_cmd_set_stencil_compare_mask as *const ());
    t[CmdOpcode::SetStencilWriteMask as usize] =
        CmdFnPtr(cp_cmd_set_stencil_write_mask as *const ());
    t[CmdOpcode::SetStencilReference as usize] =
        CmdFnPtr(cp_cmd_set_stencil_reference as *const ());
    t[CmdOpcode::SetPrimitiveTopology as usize] =
        CmdFnPtr(cp_cmd_set_primitive_topology as *const ());
    t[CmdOpcode::SetDepthTestEnable as usize] = CmdFnPtr(cp_cmd_set_depth_test_enable as *const ());
    t[CmdOpcode::SetDepthWriteEnable as usize] =
        CmdFnPtr(cp_cmd_set_depth_write_enable as *const ());
    t[CmdOpcode::SetSampleLocationsEXT as usize] =
        CmdFnPtr(cp_cmd_set_sample_locations as *const ());
    t[CmdOpcode::SetDepthCompareOp as usize] = CmdFnPtr(cp_cmd_set_depth_compare_op as *const ());
    t[CmdOpcode::SetStencilTestEnable as usize] =
        CmdFnPtr(cp_cmd_set_stencil_test_enable as *const ());
    t[CmdOpcode::SetStencilOp as usize] = CmdFnPtr(cp_cmd_set_stencil_op as *const ());
    t[CmdOpcode::SetRasterizerDiscardEnable as usize] =
        CmdFnPtr(cp_cmd_set_rasterizer_discard_enable as *const ());
    t[CmdOpcode::SetDepthBiasEnable as usize] = CmdFnPtr(cp_cmd_set_depth_bias_enable as *const ());
    t[CmdOpcode::SetPrimitiveRestartEnable as usize] =
        CmdFnPtr(cp_cmd_set_primitive_restart_enable as *const ());
    t[CmdOpcode::SetLogicOpEXT as usize] = CmdFnPtr(cp_cmd_set_logic_op as *const ());
    t[CmdOpcode::SetDepthBoundsTestEnable as usize] =
        CmdFnPtr(cp_cmd_set_depth_bounds_test_enable as *const ());
    t[CmdOpcode::SetDepthBounds as usize] = CmdFnPtr(cp_cmd_set_depth_bounds as *const ());
    t[CmdOpcode::SetVertexInputEXT as usize] = CmdFnPtr(cp_cmd_set_vertex_input as *const ());
    t[CmdOpcode::Draw as usize] = CmdFnPtr(cp_cmd_draw as *const ());
    t[CmdOpcode::DrawIndexed as usize] = CmdFnPtr(cp_cmd_draw_indexed as *const ());
    t[CmdOpcode::DrawIndirect as usize] = CmdFnPtr(cp_cmd_draw_indirect as *const ());
    t[CmdOpcode::DrawIndexedIndirect as usize] =
        CmdFnPtr(cp_cmd_draw_indexed_indirect as *const ());
    t[CmdOpcode::Dispatch as usize] = CmdFnPtr(cp_cmd_dispatch as *const ());
    t[CmdOpcode::DispatchBase as usize] = CmdFnPtr(cp_cmd_dispatch_base as *const ());
    t[CmdOpcode::PipelineBarrier as usize] = CmdFnPtr(cp_cmd_pipeline_barrier as *const ());
    t[CmdOpcode::PipelineBarrier2 as usize] = CmdFnPtr(cp_cmd_pipeline_barrier2 as *const ());
    t[CmdOpcode::BeginRenderPass as usize] = CmdFnPtr(cp_cmd_begin_render_pass as *const ());
    t[CmdOpcode::BeginRenderPass2 as usize] = CmdFnPtr(cp_cmd_begin_render_pass as *const ());
    t[CmdOpcode::NextSubpass as usize] = CmdFnPtr(cp_cmd_next_subpass as *const ());
    t[CmdOpcode::NextSubpass2 as usize] = CmdFnPtr(cp_cmd_next_subpass as *const ());
    t[CmdOpcode::BeginRendering as usize] = CmdFnPtr(cp_cmd_begin_rendering as *const ());
    t[CmdOpcode::EndRenderPass as usize] = CmdFnPtr(cp_cmd_end_render_pass as *const ());
    t[CmdOpcode::EndRenderPass2 as usize] = CmdFnPtr(cp_cmd_end_render_pass as *const ());
    t[CmdOpcode::EndRendering as usize] = CmdFnPtr(cp_cmd_end_render_pass as *const ());
    t[CmdOpcode::ExecuteCommands as usize] = CmdFnPtr(cp_cmd_execute_commands as *const ());
    t
}

/// Static compile-time handler table baked directly into `TokenHeader::handler` at CB record time.
pub static CP_DISPATCH_TABLE: [CmdFnPtr; CmdOpcode::COUNT] = build_cp_dispatch_table();

/// End-of-slab sentinel handler written automatically at the tail of every `TokenChunk` slab.
pub const CP_END_SLAB_FN: CmdFnPtr = CmdFnPtr(cp_cmd_end_slab as *const ());

pub fn vk_cull_mode_to_rast(mode: sys::VkCullModeFlags) -> CullMode {
    let front = (mode & sys::VK_CULL_MODE_FRONT_BIT) != 0;
    let back = (mode & sys::VK_CULL_MODE_BACK_BIT) != 0;
    match (front, back) {
        (false, false) => CullMode::None,
        (true, false) => CullMode::Front,
        (false, true) => CullMode::Back,
        (true, true) => CullMode::FrontAndBack,
    }
}

pub fn vk_front_face_to_rast(ff: sys::VkFrontFace) -> FrontFace {
    if ff == sys::VK_FRONT_FACE_CLOCKWISE {
        FrontFace::Clockwise
    } else {
        FrontFace::CounterClockwise
    }
}

/// Replicate single-sample packed pixels (`s0 -> s1, s2, s3`) in backing 4× MSAA memory for all
/// 8×8 tiles overlapping `area` where `packed_table` marks pixels as packed.
unsafe fn replicate_packed_tiles_msaa4(
    att: &ActiveAttachment,
    area: PixelRect,
    packed_table: &MsaaPackedTable,
) {
    if att.ptr.is_null()
        || att.samples <= 1
        || att.sample_stride == 0
        || (att.bpp != 1 && att.bpp != 4 && att.bpp != 8)
    {
        return;
    }
    let bounds = area.intersect(PixelRect {
        min_x: 0,
        min_y: 0,
        max_x: att.width as i32,
        max_y: att.height as i32,
    });
    if bounds.is_empty() {
        return;
    }
    let (tx0, ty0, tx1, ty1) = bounds.tile_bounds();
    let stride = att.row_stride as usize;
    let s_stride = att.sample_stride as usize;
    let p1 = att.ptr.add(s_stride);
    let p2 = att.ptr.add(s_stride * 2);
    let p3 = att.ptr.add(s_stride * 3);
    let is_8b = att.bpp == 8;
    let is_1b = att.bpp == 1;
    for ty in ty0..ty1 {
        let tile_y0 = ty * 8;
        for tx in tx0..tx1 {
            let tile_x0 = tx * 8;
            let p = packed_table.get(morton_tile_idx(tx as u32, ty as u32));
            if p == 0 {
                continue;
            }
            let mut m = p;
            while m != 0 {
                let tlane = m.trailing_zeros() as usize;
                m &= m - 1;
                let (qx, qy) = Z_ORDER_QUAD_OFFSETS[tlane >> 2];
                let px = tile_x0 + (qx as i32) + ((tlane & 1) as i32);
                let py = tile_y0 + (qy as i32) + (((tlane >> 1) & 1) as i32);
                if px < 0 || py < 0 || (px as u32) >= att.width || (py as u32) >= att.height {
                    continue;
                }
                if is_8b {
                    let off = (py as usize) * stride + (px as usize) * 8;
                    let w = (att.ptr.add(off) as *const u64).read_unaligned();
                    (p1.add(off) as *mut u64).write_unaligned(w);
                    (p2.add(off) as *mut u64).write_unaligned(w);
                    (p3.add(off) as *mut u64).write_unaligned(w);
                } else if is_1b {
                    let off = (py as usize) * stride + (px as usize);
                    let v = *att.ptr.add(off);
                    *p1.add(off) = v;
                    *p2.add(off) = v;
                    *p3.add(off) = v;
                } else {
                    let off = (py as usize) * stride + (px as usize) * 4;
                    let w = (att.ptr.add(off) as *const u32).read_unaligned();
                    (p1.add(off) as *mut u32).write_unaligned(w);
                    (p2.add(off) as *mut u32).write_unaligned(w);
                    (p3.add(off) as *mut u32).write_unaligned(w);
                }
            }
        }
    }
}

#[inline]
fn offset_attachment_layer(att: &ActiveAttachment, layer: u32) -> ActiveAttachment {
    if att.ptr.is_null() || layer == 0 {
        return *att;
    }
    if layer >= att.layer_count || att.layer_stride == 0 {
        return ActiveAttachment::default();
    }
    let mut out = *att;
    out.ptr = unsafe { att.ptr.add((layer as usize) * (att.layer_stride as usize)) };
    out
}

impl CpTokenSink<'_> {
    /// Execute `vkCmdResolveImage` / `vkCmdResolveImage2` with parallel worker bands on large regions.
    fn resolve_image_cmd_parallel(
        &self,
        src: &ImageState,
        dst: &ImageState,
        p: &CmdResolveImagePayload,
    ) {
        if src.bound_ptr.is_null() || dst.bound_ptr.is_null() {
            return;
        }
        let src_mip = p.src_mip_level.min(src.mip_levels.saturating_sub(1));
        let dst_mip = p.dst_mip_level.min(dst.mip_levels.saturating_sub(1));
        let sw = ImageState::mip_dim(src.width, src_mip) as usize;
        let sh = ImageState::mip_dim(src.height, src_mip) as usize;
        let sd = ImageState::mip_dim(src.depth, src_mip) as usize;
        let dw = ImageState::mip_dim(dst.width, dst_mip) as usize;
        let dh = ImageState::mip_dim(dst.height, dst_mip) as usize;
        let dd = ImageState::mip_dim(dst.depth, dst_mip) as usize;
        let sx = p.src_offset[0].max(0) as usize;
        let sy = p.src_offset[1].max(0) as usize;
        let sz = p.src_offset[2].max(0) as usize;
        let dx = p.dst_offset[0].max(0) as usize;
        let dy = p.dst_offset[1].max(0) as usize;
        let dz = p.dst_offset[2].max(0) as usize;
        if sx >= sw || sy >= sh || sz >= sd || dx >= dw || dy >= dh || dz >= dd {
            return;
        }
        let copy_w = (p.extent[0] as usize).min(sw - sx).min(dw - dx);
        let copy_h = (p.extent[1] as usize).min(sh - sy).min(dh - dy);
        let copy_d = (p.extent[2].max(1) as usize).min(sd - sz).min(dd - dz);
        if copy_w == 0 || copy_h == 0 || copy_d == 0 {
            return;
        }
        let s_stride = src.mip_stride(src_mip) as usize;
        let d_stride = dst.mip_stride(dst_mip) as usize;
        let s_slice_stride = sh * s_stride;
        let d_slice_stride = dh * d_stride;
        let layers = p
            .layer_count
            .max(1)
            .min(src.array_layers.saturating_sub(p.src_base_layer))
            .min(dst.array_layers.saturating_sub(p.dst_base_layer));
        let band_rect = PixelRect {
            min_x: 0,
            min_y: 0,
            max_x: copy_w as i32,
            max_y: copy_h as i32,
        };
        let is_ds = depth_stencil_bpp(src.format).is_some() && depth_stencil_bpp(dst.format).is_some();
        let custom_color_mode = !is_ds
            && p.resolve_mode != 0
            && p.resolve_mode != sys::VK_RESOLVE_MODE_AVERAGE_BIT as u32;
        let n_samples = src.samples.clamp(1, 4) as usize;
        for l in 0..layers {
            let s_base = src.subresource_offset(src_mip, p.src_base_layer + l) as usize;
            let d_base = dst.subresource_offset(dst_mip, p.dst_base_layer + l) as usize;
            for z in 0..copy_d {
                let s_slice = s_base + (sz + z) * s_slice_stride;
                let d_slice = d_base + (dz + z) * d_slice_stride;
                if s_slice >= src.bound_size as usize || d_slice >= dst.bound_size as usize {
                    continue;
                }
                if is_ds {
                    let has_d = (p.aspect_mask == 0
                        || (p.aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0)
                        && format_has_depth(src.format)
                        && format_has_depth(dst.format);
                    let has_s = (p.aspect_mask == 0
                        || (p.aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0)
                        && format_has_stencil(src.format)
                        && format_has_stencil(dst.format);
                    let d_mode = if has_d {
                        if p.resolve_mode != 0 {
                            p.resolve_mode as sys::VkResolveModeFlagBits
                        } else {
                            sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                        }
                    } else {
                        sys::VK_RESOLVE_MODE_NONE
                    };
                    let s_mode = if has_s {
                        if p.stencil_resolve_mode != 0 {
                            p.stencil_resolve_mode as sys::VkResolveModeFlagBits
                        } else {
                            sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                        }
                    } else {
                        sys::VK_RESOLVE_MODE_NONE
                    };
                    let do_d = d_mode != sys::VK_RESOLVE_MODE_NONE;
                    let do_s = s_mode != sys::VK_RESOLVE_MODE_NONE;
                    if !do_d && !do_s {
                        continue;
                    }
                    let src_att = ActiveAttachment {
                        ptr: unsafe { src.bound_ptr.add(s_slice) },
                        width: sw as u32,
                        height: sh as u32,
                        row_stride: s_stride as u32,
                        bpp: src.bpp,
                        format: src.format,
                        samples: src.samples,
                        sample_stride: src.sample_stride,
                        ..ActiveAttachment::default()
                    };
                    let dst_att = ActiveAttachment {
                        ptr: unsafe { dst.bound_ptr.add(d_slice) },
                        width: dw as u32,
                        height: dh as u32,
                        row_stride: d_stride as u32,
                        bpp: dst.bpp,
                        format: dst.format,
                        samples: 1,
                        sample_stride: 0,
                        ..ActiveAttachment::default()
                    };
                    unsafe {
                        for ry in 0..copy_h {
                            let sy_u = (sy + ry) as u32;
                            let dy_u = (dy + ry) as u32;
                            for rx in 0..copy_w {
                                let sx_u = (sx + rx) as u32;
                                let dx_u = (dx + rx) as u32;
                                let (d0, s0) = read_depth_stencil_sample(&src_att, sx_u, sy_u, 0);
                                let mut out_d = d0;
                                let mut out_s = s0;
                                if n_samples > 1 {
                                    if do_d && d_mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                                        let mut sum = d0;
                                        let mut mn = d0;
                                        let mut mx = d0;
                                        for s in 1..n_samples {
                                            let (ds, _) =
                                                read_depth_stencil_sample(&src_att, sx_u, sy_u, s);
                                            sum += ds;
                                            mn = mn.min(ds);
                                            mx = mx.max(ds);
                                        }
                                        out_d = match d_mode {
                                            sys::VK_RESOLVE_MODE_AVERAGE_BIT => {
                                                sum / (n_samples as f32)
                                            }
                                            sys::VK_RESOLVE_MODE_MIN_BIT => mn,
                                            sys::VK_RESOLVE_MODE_MAX_BIT => mx,
                                            _ => d0,
                                        };
                                    }
                                    if do_s && s_mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                                        let mut mn = s0;
                                        let mut mx = s0;
                                        for s in 1..n_samples {
                                            let (_, ss) =
                                                read_depth_stencil_sample(&src_att, sx_u, sy_u, s);
                                            mn = mn.min(ss);
                                            mx = mx.max(ss);
                                        }
                                        out_s = match s_mode {
                                            sys::VK_RESOLVE_MODE_MIN_BIT => mn,
                                            sys::VK_RESOLVE_MODE_MAX_BIT => mx,
                                            _ => s0,
                                        };
                                    }
                                }
                                write_depth_stencil_sample(
                                    &dst_att, dx_u, dy_u, 0, do_d, out_d, do_s, out_s,
                                );
                            }
                        }
                    }
                    continue;
                }
                if custom_color_mode {
                    let s_ptr = unsafe { src.bound_ptr.add(s_slice) };
                    let d_ptr = unsafe { dst.bound_ptr.add(d_slice) };
                    let mode = p.resolve_mode as sys::VkResolveModeFlagBits;
                    let s_ss = src.sample_stride as usize;
                    unsafe {
                        for ry in 0..copy_h {
                            for rx in 0..copy_w {
                                let soff = (sy + ry) * s_stride + (sx + rx) * (src.bpp as usize);
                                let doff = (dy + ry) * d_stride + (dx + rx) * (dst.bpp as usize);
                                let mut acc = read_color_pixel_fast(s_ptr.add(soff), src.format);
                                if n_samples > 1 && mode != sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT {
                                    for s in 1..n_samples {
                                        let c = read_color_pixel_fast(
                                            s_ptr.add(s * s_ss + soff),
                                            src.format,
                                        );
                                        for k in 0..4 {
                                            acc[k] = match mode {
                                                sys::VK_RESOLVE_MODE_MIN_BIT => acc[k].min(c[k]),
                                                sys::VK_RESOLVE_MODE_MAX_BIT => acc[k].max(c[k]),
                                                _ => acc[k],
                                            };
                                        }
                                    }
                                }
                                write_color_pixel_fast(d_ptr.add(doff), dst.format, acc);
                            }
                        }
                    }
                    continue;
                }
                self.dispatch_parallel_transfer(
                    TransferTask::ResolveImageRegion {
                        src_ptr: unsafe { src.bound_ptr.add(s_slice) },
                        src_stride: s_stride,
                        src_sample_stride: src.sample_stride as usize,
                        src_samples: src.samples,
                        src_format: src.format,
                        src_bpp: src.bpp as usize,
                        src_x0: sx,
                        src_y0: sy,
                        dst_ptr: unsafe { dst.bound_ptr.add(d_slice) },
                        dst_stride: d_stride,
                        dst_format: dst.format,
                        dst_bpp: dst.bpp as usize,
                        dst_x0: dx,
                        dst_y0: dy,
                        width: copy_w,
                        height: copy_h,
                    },
                    band_rect,
                );
            }
        }
    }

    fn resolve_image_view(&self, view_h: GenHandle) -> ActiveAttachment {
        if !view_h.matches_kind(HandleKind::ImageView) {
            return ActiveAttachment::default();
        }
        let view_opt = {
            let views = self.shared.pools.image_views.lock().unwrap();
            views.get(view_h.slot(), view_h.generation()).copied()
        };
        let Some(view) = view_opt else {
            return ActiveAttachment::default();
        };
        let img_opt = {
            let imgs = self.shared.pools.images.lock().unwrap();
            imgs.get(view.image.slot(), view.image.generation()).copied()
        };
        let Some(img) = img_opt else {
            return ActiveAttachment::default();
        };
        let mip = view.base_mip.min(img.mip_levels.saturating_sub(1));
        let fmt = if view.format != sys::VK_FORMAT_UNDEFINED {
            view.format
        } else {
            img.format
        };
        if img.plane_count > 1 {
            if let Some(p) = ImageState::plane_index_from_aspect(view.aspect_mask) {
                let p = p.min((img.plane_count - 1) as usize);
                let (pw, ph) = img.plane_dims(p);
                let layer = view.base_layer.min(img.array_layers.saturating_sub(1));
                let rem = img.array_layers.saturating_sub(layer).max(1);
                let layer_count = if view.layer_count == u32::MAX || view.layer_count == 0 {
                    rem
                } else {
                    view.layer_count.min(rem)
                };
                let layer_off = (layer as u64).saturating_mul(img.plane_layer_strides[p]);
                let ptr = if img.plane_ptrs[p].is_null() || layer_off >= img.plane_sizes[p] {
                    core::ptr::null_mut()
                } else {
                    unsafe { img.plane_ptrs[p].add(layer_off as usize) }
                };
                return ActiveAttachment {
                    ptr,
                    width: pw,
                    height: ph,
                    row_stride: img.plane_strides[p],
                    bpp: img.plane_bpps[p].max(1) as u32,
                    format: fmt,
                    layer_stride: img.plane_layer_strides[p],
                    layer_count,
                    samples: 1,
                    sample_stride: 0,
                };
            }
        }
        let (mw, mh) = if img.is_block_texel_view(fmt) {
            (
                ImageState::mip_dim(img.width, mip).div_ceil(img.block_w.max(1) as u32),
                ImageState::mip_dim(img.height, mip).div_ceil(img.block_h.max(1) as u32),
            )
        } else {
            (
                ImageState::mip_dim(img.width, mip),
                ImageState::mip_dim(img.height, mip),
            )
        };
        let row_stride = img.mip_stride(mip);
        let (sub_off, layer_stride, layer_count) =
            if img.depth > 1 || view.view_type == sys::VK_IMAGE_VIEW_TYPE_3D {
                let md = ImageState::mip_dim(img.depth, mip);
                let base_z = view.base_layer.min(md.saturating_sub(1));
                let slice_stride = (row_stride as u64).saturating_mul(mh as u64);
                let off = img
                    .subresource_offset(mip, 0)
                    .saturating_add((base_z as u64).saturating_mul(slice_stride));
                let rem_z = md.saturating_sub(base_z).max(1);
                let cnt = if view.view_type == sys::VK_IMAGE_VIEW_TYPE_3D
                    || view.layer_count == u32::MAX
                    || view.layer_count == 0
                {
                    rem_z
                } else {
                    view.layer_count.min(rem_z)
                };
                (off, slice_stride, cnt)
            } else {
                let layer = view.base_layer.min(img.array_layers.saturating_sub(1));
                let off = img.subresource_offset(mip, layer);
                let rem = img.array_layers.saturating_sub(layer).max(1);
                let cnt = if view.layer_count == u32::MAX || view.layer_count == 0 {
                    rem
                } else {
                    view.layer_count.min(rem)
                };
                (off, img.layer_stride, cnt)
            };
        let ptr = if img.bound_ptr.is_null() || sub_off >= img.bound_size {
            core::ptr::null_mut()
        } else {
            unsafe { img.bound_ptr.add(sub_off as usize) }
        };
        ActiveAttachment {
            ptr,
            width: mw,
            height: mh,
            row_stride,
            bpp: img.bpp,
            format: fmt,
            layer_stride,
            layer_count,
            samples: img.samples,
            sample_stride: img.sample_stride,
        }
    }

    fn resolve_view_image(&self, view_h: GenHandle) -> Option<ImageState> {
        if view_h == GenHandle::NULL {
            return None;
        }
        let view = {
            let views = self.shared.pools.image_views.lock().unwrap();
            views.get(view_h.slot(), view_h.generation()).copied()
        }?;
        let imgs = self.shared.pools.images.lock().unwrap();
        imgs.get(view.image.slot(), view.image.generation()).copied()
    }

    fn is_multiplane_or_external_view(&self, view_h: GenHandle) -> bool {
        self.resolve_view_image(view_h)
            .is_some_and(|img| img.external_format != 0 || img.plane_count > 1)
    }

    fn sync_active_attachment_dmabufs(&self, end: bool) {
        #[cfg(target_os = "android")]
        {
            let sync_img = |im: ImageState| {
                let Some(mh) = im.bound_mem.or(im.native_buffer_mem) else {
                    return;
                };
                let fd = {
                    let mems = self.shared.pools.memories.lock().unwrap();
                    mems.get(mh.slot(), mh.generation()).and_then(|m| m.fd)
                };
                if let Some(fd) = fd {
                    unsafe { crate::android::dmabuf_sync_fd(fd, end) };
                }
            };
            for loc in 0..self.state.active_color_count {
                if let Some(im) = self.resolve_view_image(self.state.active_color_views[loc]) {
                    sync_img(im);
                }
                if let Some(im) = self.resolve_view_image(self.state.active_color_resolve_views[loc])
                {
                    sync_img(im);
                }
            }
        }
        #[cfg(not(target_os = "android"))]
        let _ = end;
    }

    fn bind_subpass_attachments(&mut self, rp: &RenderPassState, fb: &FramebufferState, sp_idx: usize) {
        self.state.active_colors = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolves = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_modes = [sys::VK_RESOLVE_MODE_NONE; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_cache_plans = [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
        self.state.active_depth_cache_disabled = false;
        self.state.active_has_uncached_rt = false;
        self.state.active_color_count = 0;
        self.state.active_depth = ActiveAttachment::default();
        self.state.active_depth_enabled = false;
        self.state.active_stencil_enabled = false;
        self.state.active_depth_resolve = ActiveAttachment::default();
        self.state.active_stencil_resolve = ActiveAttachment::default();
        self.state.active_depth_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        self.state.active_stencil_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        if sp_idx >= rp.subpass_count {
            return;
        }
        let sp = &rp.subpasses[sp_idx];
        self.state.active_view_mask = sp.view_mask;
        self.state.active_color_count = sp.color_count.min(MAX_COLOR_ATTACHMENTS);
        let mut transient_mask = 0u8;
        let mut clear_mask = 0u8;
        for loc in 0..self.state.active_color_count {
            let att_idx = sp.color_attachment_indices[loc] as usize;
            if att_idx < fb.attachment_count {
                let cview = fb.attachments[att_idx];
                self.state.active_colors[loc] = self.resolve_image_view(cview);
                self.state.active_color_views[loc] = cview;
                if self
                    .resolve_view_image(cview)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    self.state.active_has_uncached_rt = true;
                }
                if att_idx < rp.attachment_count {
                    if rp.attachment_store_ops[att_idx] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE {
                        transient_mask |= 1u8 << loc;
                    }
                    if rp.attachment_load_ops[att_idx] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR {
                        clear_mask |= 1u8 << loc;
                    }
                }
            }
            let res_idx = sp.resolve_attachment_indices[loc] as usize;
            if res_idx < fb.attachment_count {
                let res_view = fb.attachments[res_idx];
                self.state.active_color_resolves[loc] = self.resolve_image_view(res_view);
                self.state.active_color_resolve_views[loc] = res_view;
                let res_img = self.resolve_view_image(res_view);
                if res_img.is_some_and(|im| im.is_uncached_external) {
                    self.state.active_has_uncached_rt = true;
                }
                let is_ext_res = res_img.is_some_and(|im| im.external_format != 0);
                self.state.active_color_resolve_modes[loc] = if is_ext_res {
                    sys::VK_RESOLVE_MODE_EXTERNAL_FORMAT_DOWNSAMPLE_ANDROID
                } else {
                    sys::VK_RESOLVE_MODE_AVERAGE_BIT
                };
                transient_mask |= 1u8 << loc;
            }
        }
        if let Some(ds_idx_u32) = sp.depth_attachment_index {
            let ds_idx = ds_idx_u32 as usize;
            if ds_idx < fb.attachment_count {
                let dv = fb.attachments[ds_idx];
                self.state.active_depth = self.resolve_image_view(dv);
                self.state.active_depth_enabled = !self.state.active_depth.ptr.is_null();
                self.state.active_stencil_enabled = !self.state.active_depth.ptr.is_null();
                if self
                    .resolve_view_image(dv)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    self.state.active_has_uncached_rt = true;
                }
            }
        }
        if let Some(dr_idx_u32) = sp.depth_resolve_attachment_index {
            let dr_idx = dr_idx_u32 as usize;
            if dr_idx < fb.attachment_count {
                let drv = fb.attachments[dr_idx];
                self.state.active_depth_resolve = self.resolve_image_view(drv);
                self.state.active_stencil_resolve = self.state.active_depth_resolve;
                if self
                    .resolve_view_image(drv)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    self.state.active_has_uncached_rt = true;
                }
                self.state.active_depth_resolve_mode = sp.depth_resolve_mode;
                self.state.active_stencil_resolve_mode = sp.stencil_resolve_mode;
            }
        }
        let (plans, depth_aliased) = plan_subpass_color_cache(
            &self.state.active_colors,
            self.state.active_color_count,
            &self.state.active_depth,
            transient_mask,
            clear_mask,
        );
        self.state.active_color_cache_plans = plans;
        self.state.active_depth_cache_disabled = depth_aliased;
        let cur_ep = self.shared.graphics_arena.current_track_epoch();
        self.state.active_subpass_inputs_use_dirty_mask = self.state.active_fb_layers == 1
            && self.state.active_view_mask == 0
            && sp.input_count > 0
            && (0..sp.input_count).all(|ii| {
                let ia = sp.input_attachment_indices[ii] as usize;
                if ia >= fb.attachment_count {
                    return false;
                }
                let ia_att = self.resolve_image_view(fb.attachments[ia]);
                self.shared.graphics_arena.subpass_dirty.matches_tracked_input(
                    &ia_att,
                    self.state.render_area,
                    cur_ep,
                )
            });
        self.sync_active_attachment_dmabufs(false);
    }

    /// Dispatch a band-decomposed `TransferTask` across all worker threads (+ CP participation)
    /// when the area is large enough to amortize wakeup overhead; tiny targets execute inline.
    fn dispatch_parallel_transfer(&self, task: TransferTask, area: PixelRect) {
        let worker_threads = self.shared.scheduler.config.worker_threads;
        let w = (area.max_x - area.min_x).max(0) as u64;
        let h = (area.max_y - area.min_y).max(0);
        let too_small = match task {
            TransferTask::ClearColor { att, .. }
            | TransferTask::ClearColorDirtyTiles { att, .. }
            | TransferTask::ClearStencilDirtyTiles { att, .. }
            | TransferTask::ClearDepthStencil { att, .. } => {
                let bytes = w
                    .saturating_mul(h as u64)
                    .saturating_mul(att.bpp.max(1) as u64)
                    .saturating_mul(att.samples.max(1) as u64);
                bytes < 256 * 1024
            }
            TransferTask::ResolveImageRegion {
                src_format,
                dst_format,
                ..
            } => {
                let px = w.saturating_mul(h as u64);
                if crate::rop::is_byte_unorm_resolve_format(src_format) && src_format == dst_format {
                    px < 131_072
                } else {
                    px < 32_768
                }
            }
            _ => w.saturating_mul(h as u64) < 16_384,
        };
        if worker_threads <= 1 || h <= 16 || too_small {
            match task {
                TransferTask::None => {}
                TransferTask::ResolveColor {
                    src,
                    dst,
                    area,
                    use_fc,
                    use_pt,
                } => unsafe {
                    resolve_color_attachment_msaa4(
                        &src,
                        &dst,
                        area,
                        if use_fc {
                            Some(&self.shared.graphics_arena.fast_clear.color)
                        } else {
                            None
                        },
                        if use_pt {
                            Some(&self.shared.graphics_arena.color_packed)
                        } else {
                            None
                        },
                    );
                },
                TransferTask::ResolveImageRegion {
                    src_ptr,
                    src_stride,
                    src_sample_stride,
                    src_samples,
                    src_format,
                    src_bpp,
                    src_x0,
                    src_y0,
                    dst_ptr,
                    dst_stride,
                    dst_format,
                    dst_bpp,
                    dst_x0,
                    dst_y0,
                    width,
                    height,
                } => unsafe {
                    resolve_image_region_msaa4(
                        src_ptr,
                        src_stride,
                        src_sample_stride,
                        src_samples,
                        src_format,
                        src_bpp,
                        src_x0,
                        src_y0,
                        dst_ptr,
                        dst_stride,
                        dst_format,
                        dst_bpp,
                        dst_x0,
                        dst_y0,
                        width,
                        height,
                    );
                },
                TransferTask::ResolveDepthStencil {
                    src,
                    dst,
                    area,
                    depth_mode,
                    stencil_mode,
                    use_fc,
                } => unsafe {
                    resolve_depth_stencil_attachment_msaa4(
                        &src,
                        &dst,
                        area,
                        depth_mode,
                        stencil_mode,
                        if use_fc {
                            Some(&self.shared.graphics_arena.fast_clear.depth)
                        } else {
                            None
                        },
                    );
                },
                TransferTask::ClearColor { att, area, rgba } => {
                    clear_color_attachment(&att, area, rgba);
                }
                TransferTask::ClearColorDirtyTiles { att, area, rgba } => unsafe {
                    self.shared
                        .graphics_arena
                        .subpass_dirty
                        .clear_dirty_tiles_in_band(&att, area, rgba);
                },
                TransferTask::ClearStencilDirtyTiles { att, area, stencil } => unsafe {
                    self.shared
                        .graphics_arena
                        .stencil_dirty
                        .clear_dirty_tiles_in_band(&att, area, stencil);
                },
                TransferTask::ResolveFastClear { is_depth, area } => unsafe {
                    if is_depth {
                        self.shared.graphics_arena.fast_clear.depth.resolve_band(area);
                    } else {
                        self.shared.graphics_arena.fast_clear.color.resolve_band(area);
                    }
                },
                TransferTask::ClearDepthStencil {
                    att,
                    area,
                    clear_depth,
                    depth,
                    clear_stencil,
                    stencil,
                } => {
                    clear_depth_stencil_attachment(
                        &att,
                        area,
                        clear_depth,
                        depth,
                        clear_stencil,
                        stencil,
                    );
                }
                TransferTask::FlushScreenTileCaches { opts } => unsafe {
                    self.shared
                        .graphics_arena
                        .screen_cache
                        .flush_all_inline(opts);
                },
            }
            return;
        }

        // Align band height to multiples of 8px so every 8×8 tile stays wholly inside one band.
        let target_bands = ((worker_threads * 2).clamp(4, 64)) as i32;
        let band_rows = (((h + target_bands - 1) / target_bands + 7) & !7).max(16);
        let num_bands = ((h + band_rows - 1) / band_rows) as u32;
        let tb = &self.shared.graphics_arena.transfer_batch;
        let gen = tb
            .next_gen_counter
            .fetch_add(1, Ordering::Relaxed)
            .max(1);
        unsafe {
            *tb.task.get() = task;
            *tb.band_rows.get() = band_rows;
            *tb.num_bands.get() = num_bands;
        }
        tb.next_band.store(0, Ordering::Release);
        tb.remaining_bands.store(num_bands, Ordering::Release);
        tb.active_gen.store(gen, Ordering::Release);

        let helper_jobs = num_bands.saturating_sub(1).min(worker_threads as u32);
        let existing = self.shared.scheduler.transfer.approx_len();
        let to_enqueue = (helper_jobs as usize).saturating_sub(existing);
        for _ in 0..to_enqueue {
            let _ = self.shared.scheduler.enqueue(StageJob {
                stage: PipelineStage::Transfer,
                epoch: self.state.epoch,
                payload_index: gen,
                count: 1,
            });
        }
        if helper_jobs > 0 {
            self.shared.scheduler.wake_all();
        }

        self.shared.graphics_arena.run_transfer_bands_inner();
        let mut spin = 0u32;
        while tb.remaining_bands.load(Ordering::Acquire) > 0 {
            spin = spin.wrapping_add(1);
            if spin < 256 {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        tb.active_gen.store(0, Ordering::SeqCst);
        let mut hspin = 0u32;
        while tb.active_helpers.load(Ordering::SeqCst) > 0 {
            hspin = hspin.wrapping_add(1);
            if hspin < 256 {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }

    /// Flush all resident persistent screen-tile RT caches in parallel across workers (or inline
    /// when `<= 4` super-tiles are resident). Caller MUST have already drained all raster workers.
    fn flush_screen_tile_caches(&self, opts: ScreenCacheFlushOpts) {
        let ga = &self.shared.graphics_arena;
        if !ga.screen_cache.has_dirty() {
            return;
        }
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let tb = &ga.transfer_batch;
        let count = unsafe {
            ga.screen_cache
                .collect_dirty_supertiles(tb.flush_st_indices.as_ptr() as *mut u16)
        };
        if count == 0 {
            return;
        }
        let worker_threads = self.shared.scheduler.config.worker_threads;
        if worker_threads <= 1 || count <= 4 {
            for i in 0..count {
                let st_idx = unsafe { *tb.flush_st_indices[i].get() } as usize;
                unsafe {
                    ga.screen_cache.flush_slot(st_idx, opts);
                }
            }
            if let Some(t0) = prof_t0 {
                crate::stats::PROF
                    .cp_flush_cache_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .cp_flush_cache_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        let target_chunks = (worker_threads * 2).clamp(4, 128);
        let chunk_size = ((count + target_chunks - 1) / target_chunks).clamp(1, 8) as u32;
        let num_bands = ((count as u32) + chunk_size - 1) / chunk_size;
        let gen = tb
            .next_gen_counter
            .fetch_add(1, Ordering::Relaxed)
            .max(1);
        unsafe {
            *tb.task.get() = TransferTask::FlushScreenTileCaches { opts };
            *tb.flush_count.get() = count as u32;
            *tb.flush_chunk_size.get() = chunk_size;
            *tb.num_bands.get() = num_bands;
        }
        tb.next_band.store(0, Ordering::Release);
        tb.remaining_bands.store(num_bands, Ordering::Release);
        tb.active_gen.store(gen, Ordering::Release);

        let helper_jobs = num_bands.saturating_sub(1).min(worker_threads as u32);
        let existing = self.shared.scheduler.transfer.approx_len();
        let to_enqueue = (helper_jobs as usize).saturating_sub(existing);
        for _ in 0..to_enqueue {
            let _ = self.shared.scheduler.enqueue(StageJob {
                stage: PipelineStage::Transfer,
                epoch: self.state.epoch,
                payload_index: gen,
                count: 1,
            });
        }
        if helper_jobs > 0 {
            self.shared.scheduler.wake_all();
        }

        ga.run_transfer_bands_inner();
        let mut spin = 0u32;
        while tb.remaining_bands.load(Ordering::Acquire) > 0 {
            spin = spin.wrapping_add(1);
            if spin < 256 {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        tb.active_gen.store(0, Ordering::SeqCst);
        let mut hspin = 0u32;
        while tb.active_helpers.load(Ordering::SeqCst) > 0 {
            hspin = hspin.wrapping_add(1);
            if hspin < 256 {
                core::hint::spin_loop();
            } else {
                thread::yield_now();
            }
        }
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_flush_cache_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_flush_cache_calls
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// True when the active pass qualifies for bit-exact direct-from-cache 4× MSAA resolve of
    /// color0 straight into its 1× resolve target (zero reads/writes to the 4× MSAA DRAM buffer).
    fn compute_direct_resolve_c0_ok(&self) -> bool {
        if !self.state.active_color0_discard_on_end
            || self.state.active_view_mask != 0
            || self.state.active_fb_layers != 1
            || self.state.active_color_count == 0
        {
            return false;
        }
        let c0 = &self.state.active_colors[0];
        let r0 = &self.state.active_color_resolves[0];
        if c0.ptr.is_null()
            || r0.ptr.is_null()
            || c0.samples != 4
            || r0.samples > 1
            || c0.format != r0.format
            || !is_cached_color_32_format(c0.format)
        {
            return false;
        }
        let mode = self.state.active_color_resolve_modes[0];
        if mode == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
            || mode == sys::VK_RESOLVE_MODE_EXTERNAL_FORMAT_DOWNSAMPLE_ANDROID
        {
            return false;
        }
        if self
            .resolve_view_image(self.state.active_color_resolve_views[0])
            .is_some_and(|im| im.external_format != 0)
        {
            return false;
        }
        let plan = self.state.active_color_cache_plans[0];
        plan.is_cached()
            && plan.is_msaa
            && self.shared.graphics_arena.fast_clear.color.is_active()
    }

    /// Returns a bitmask of color attachment locations `loc` in `subpass_idx` whose MSAA color
    /// resolve is guaranteed to be completely overwritten by a subsequent subpass resolving the
    /// same `(src, dst)` attachment pair before `dst` is ever read or written by any intermediate
    /// subpass (e.g. vkQuake's `SUBPASS_OIT_RESOLVE -> SUBPASS_FTE_PARTICLES`).
    fn redundant_color_resolve_mask(rp: &RenderPassState, subpass_idx: usize) -> u8 {
        if subpass_idx + 1 >= rp.subpass_count {
            return 0;
        }
        let sp = &rp.subpasses[subpass_idx];
        let mut mask = 0u8;
        for loc in 0..sp.color_count.min(MAX_COLOR_ATTACHMENTS) {
            let src_att = sp.color_attachment_indices[loc];
            let dst_att = sp.resolve_attachment_indices[loc];
            if src_att == sys::VK_ATTACHMENT_UNUSED as u32
                || dst_att == sys::VK_ATTACHMENT_UNUSED as u32
            {
                continue;
            }
            let mut overwritten = false;
            for k in (subpass_idx + 1)..rp.subpass_count {
                let nsp = &rp.subpasses[k];
                // Bail if `dst_att` is read/written as color, input, or depth/stencil in subpass k.
                let mut dst_used = false;
                for c in 0..nsp.color_count.min(MAX_COLOR_ATTACHMENTS) {
                    if nsp.color_attachment_indices[c] == dst_att {
                        dst_used = true;
                        break;
                    }
                }
                if !dst_used {
                    for i in 0..nsp.input_count.min(MAX_COLOR_ATTACHMENTS) {
                        if nsp.input_attachment_indices[i] == dst_att {
                            dst_used = true;
                            break;
                        }
                    }
                }
                if !dst_used
                    && (nsp.depth_attachment_index == Some(dst_att)
                        || nsp.depth_resolve_attachment_index == Some(dst_att))
                {
                    dst_used = true;
                }
                if dst_used {
                    break;
                }
                if nsp.view_mask == sp.view_mask {
                    for c in 0..nsp.color_count.min(MAX_COLOR_ATTACHMENTS) {
                        if nsp.color_attachment_indices[c] == src_att
                            && nsp.resolve_attachment_indices[c] == dst_att
                        {
                            overwritten = true;
                            break;
                        }
                    }
                    if overwritten {
                        break;
                    }
                }
            }
            if overwritten {
                mask |= 1u8 << (loc as u8);
            }
        }
        mask
    }

    /// Resolve active subpass / dynamic-rendering MSAA color & depth/stencil resolve targets
    /// in parallel across all worker threads via `PipelineStage::Transfer`.
    /// Caller MUST have already drained all workers (`wait_all_work_idle`) and MUST call this
    /// BEFORE discarding or resolving `fast_clear`.
    fn resolve_active_subpass(&self, skip_color_mask: u8) {
        let fb_layers = self.state.active_fb_layers.max(1);
        let vm = self.state.active_view_mask;
        for loc in 0..self.state.active_color_count {
            if (skip_color_mask & (1u8 << (loc as u8))) != 0 {
                continue;
            }
            let src = &self.state.active_colors[loc];
            let dst = &self.state.active_color_resolves[loc];
            if src.ptr.is_null() || dst.ptr.is_null() {
                continue;
            }
            let res_img = self.resolve_view_image(self.state.active_color_resolve_views[loc]);
            let ext_downsample = self.state.active_color_resolve_modes[loc]
                == sys::VK_RESOLVE_MODE_EXTERNAL_FORMAT_DOWNSAMPLE_ANDROID
                || res_img.is_some_and(|im| im.external_format != 0);
            let sample_zero_only =
                self.state.active_color_resolve_modes[loc] == sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            if ext_downsample {
                // Materialize any deferred fast-clear on color0 so clear-only passes have valid pixels in src.ptr.
                if loc == 0 && self.shared.graphics_arena.fast_clear.color.is_active() {
                    unsafe {
                        self.shared.graphics_arena.fast_clear.resolve_all();
                    }
                }
                let w = src.width.min(dst.width);
                let h = src.height.min(dst.height);
                let bounds = self.state.render_area.intersect(PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: w as i32,
                    max_y: h as i32,
                });
                if !bounds.is_empty() && src.bpp == 4 {
                    let dst_is_p010 = dst.format
                        == sys::VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
                        || res_img.is_some_and(|im| {
                            im.external_format as u32
                                == crate::android::AHARDWAREBUFFER_FORMAT_YCBCR_P010
                        });
                    let comp_bytes: usize = if dst_is_p010 { 2 } else { 1 };
                    let (ptrs, rstrides, pstrides) = if let Some(im) = res_img {
                        if im.plane_count >= 3
                            && !im.plane_ptrs[0].is_null()
                            && !im.plane_ptrs[1].is_null()
                            && !im.plane_ptrs[2].is_null()
                        {
                            (
                                im.plane_ptrs,
                                [
                                    im.plane_strides[0] as usize,
                                    im.plane_strides[1] as usize,
                                    im.plane_strides[2] as usize,
                                ],
                                [
                                    im.plane_pixel_strides[0].max(comp_bytes as u32) as usize,
                                    im.plane_pixel_strides[1].max(comp_bytes as u32) as usize,
                                    im.plane_pixel_strides[2].max(comp_bytes as u32) as usize,
                                ],
                            )
                        } else if im.plane_count == 2
                            && !im.plane_ptrs[0].is_null()
                            && !im.plane_ptrs[1].is_null()
                        {
                            (
                                [
                                    im.plane_ptrs[0],
                                    im.plane_ptrs[1],
                                    unsafe { im.plane_ptrs[1].add(comp_bytes) },
                                ],
                                [
                                    im.plane_strides[0] as usize,
                                    im.plane_strides[1] as usize,
                                    im.plane_strides[1] as usize,
                                ],
                                [comp_bytes, comp_bytes * 2, comp_bytes * 2],
                            )
                        } else {
                            let y_stride = dst.row_stride as usize;
                            let uv_ptr = unsafe {
                                dst.ptr.add(y_stride.saturating_mul(dst.height as usize))
                            };
                            (
                                [dst.ptr, uv_ptr, unsafe { uv_ptr.add(comp_bytes) }],
                                [y_stride, y_stride, y_stride],
                                [comp_bytes, comp_bytes * 2, comp_bytes * 2],
                            )
                        }
                    } else {
                        let y_stride = dst.row_stride as usize;
                        let uv_ptr =
                            unsafe { dst.ptr.add(y_stride.saturating_mul(dst.height as usize)) };
                        (
                            [dst.ptr, uv_ptr, unsafe { uv_ptr.add(comp_bytes) }],
                            [y_stride, y_stride, y_stride],
                            [comp_bytes, comp_bytes * 2, comp_bytes * 2],
                        )
                    };
                    unsafe {
                        crate::android::resolve_color_to_external_ycbcr_planes(
                            src.ptr,
                            src.row_stride as usize,
                            src.format,
                            ptrs,
                            rstrides,
                            pstrides,
                            dst_is_p010,
                            w,
                            h,
                            bounds.min_x.max(0) as u32,
                            bounds.min_y.max(0) as u32,
                            bounds.max_x.max(0) as u32,
                            bounds.max_y.max(0) as u32,
                        );
                    }
                }
                continue;
            }
            for l in 0..fb_layers {
                if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                    continue;
                }
                let mut s_layer = offset_attachment_layer(src, l);
                if sample_zero_only {
                    s_layer.samples = 1;
                    s_layer.sample_stride = 0;
                }
                let d_layer = offset_attachment_layer(dst, l);
                let bounds = self.state.render_area.intersect(PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: s_layer.width.min(d_layer.width) as i32,
                    max_y: s_layer.height.min(d_layer.height) as i32,
                });
                if bounds.is_empty() {
                    continue;
                }
                let cur_ep = self.shared.graphics_arena.current_track_epoch();
                let use_fc = vm == 0 && fb_layers == 1 && loc == 0;
                if use_fc
                    && sample_zero_only
                    && self.shared.graphics_arena.fast_clear.color.is_active()
                {
                    unsafe {
                        self.shared.graphics_arena.fast_clear.color.resolve();
                    }
                }
                let use_pt = vm == 0
                    && fb_layers == 1
                    && loc == 0
                    && !sample_zero_only
                    && self
                        .shared
                        .graphics_arena
                        .color_packed
                        .matches_owner(&s_layer, bounds, cur_ep);
                #[cfg(feature = "workload-hist")]
                {
                    let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                        * ((bounds.max_y - bounds.min_y).max(0) as u64);
                    let fast_res = (is_cached_color_32_format(s_layer.format)
                        || s_layer.format == sys::VK_FORMAT_R8_UNORM)
                        && s_layer.format == d_layer.format;
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::ResolveColor,
                        if fast_res {
                            vrooom_jit::hist::FbPath::ResolveFast
                        } else {
                            vrooom_jit::hist::FbPath::ResolveGeneric
                        },
                        s_layer.format,
                        s_layer.samples.max(1),
                        0,
                        self.state.active_has_uncached_rt,
                        use_pt,
                        1,
                        px,
                    );
                }
                self.dispatch_parallel_transfer(
                    TransferTask::ResolveColor {
                        src: s_layer,
                        dst: d_layer,
                        area: bounds,
                        use_fc,
                        use_pt,
                    },
                    bounds,
                );
            }
        }
        if !self.state.active_depth.ptr.is_null() {
            let same_ds_resolve = !self.state.active_depth_resolve.ptr.is_null()
                && self.state.active_depth_resolve.ptr == self.state.active_stencil_resolve.ptr
                && self.state.active_depth_resolve.format
                    == self.state.active_stencil_resolve.format;
            if same_ds_resolve {
                for l in 0..fb_layers {
                    if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                        continue;
                    }
                    let s_layer = offset_attachment_layer(&self.state.active_depth, l);
                    let d_layer = offset_attachment_layer(&self.state.active_depth_resolve, l);
                    self.shared
                        .graphics_arena
                        .stencil_dirty
                        .invalidate_ptr(d_layer.ptr);
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: s_layer.width.min(d_layer.width) as i32,
                        max_y: s_layer.height.min(d_layer.height) as i32,
                    });
                    if bounds.is_empty() {
                        continue;
                    }
                    #[cfg(feature = "workload-hist")]
                    {
                        let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                            * ((bounds.max_y - bounds.min_y).max(0) as u64);
                        vrooom_jit::hist::record_fb_op(
                            vrooom_jit::hist::FbOpKind::ResolveDs,
                            vrooom_jit::hist::FbPath::ResolveFast,
                            s_layer.format,
                            s_layer.samples.max(1),
                            0,
                            self.state.active_has_uncached_rt,
                            false,
                            1,
                            px,
                        );
                    }
                    self.dispatch_parallel_transfer(
                        TransferTask::ResolveDepthStencil {
                            src: s_layer,
                            dst: d_layer,
                            area: bounds,
                            depth_mode: self.state.active_depth_resolve_mode,
                            stencil_mode: self.state.active_stencil_resolve_mode,
                            use_fc: vm == 0 && fb_layers == 1,
                        },
                        bounds,
                    );
                }
            } else {
                if !self.state.active_depth_resolve.ptr.is_null()
                    && self.state.active_depth_resolve_mode != sys::VK_RESOLVE_MODE_NONE
                {
                    for l in 0..fb_layers {
                        if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                            continue;
                        }
                        let s_layer = offset_attachment_layer(&self.state.active_depth, l);
                        let d_layer = offset_attachment_layer(&self.state.active_depth_resolve, l);
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_ptr(d_layer.ptr);
                        let bounds = self.state.render_area.intersect(PixelRect {
                            min_x: 0,
                            min_y: 0,
                            max_x: s_layer.width.min(d_layer.width) as i32,
                            max_y: s_layer.height.min(d_layer.height) as i32,
                        });
                        if bounds.is_empty() {
                            continue;
                        }
                        self.dispatch_parallel_transfer(
                            TransferTask::ResolveDepthStencil {
                                src: s_layer,
                                dst: d_layer,
                                area: bounds,
                                depth_mode: self.state.active_depth_resolve_mode,
                                stencil_mode: sys::VK_RESOLVE_MODE_NONE,
                                use_fc: vm == 0 && fb_layers == 1,
                            },
                            bounds,
                        );
                    }
                }
                if !self.state.active_stencil_resolve.ptr.is_null()
                    && self.state.active_stencil_resolve_mode != sys::VK_RESOLVE_MODE_NONE
                {
                    for l in 0..fb_layers {
                        if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                            continue;
                        }
                        let s_layer = offset_attachment_layer(&self.state.active_depth, l);
                        let d_layer =
                            offset_attachment_layer(&self.state.active_stencil_resolve, l);
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_ptr(d_layer.ptr);
                        let bounds = self.state.render_area.intersect(PixelRect {
                            min_x: 0,
                            min_y: 0,
                            max_x: s_layer.width.min(d_layer.width) as i32,
                            max_y: s_layer.height.min(d_layer.height) as i32,
                        });
                        if bounds.is_empty() {
                            continue;
                        }
                        self.dispatch_parallel_transfer(
                            TransferTask::ResolveDepthStencil {
                                src: s_layer,
                                dst: d_layer,
                                area: bounds,
                                depth_mode: sys::VK_RESOLVE_MODE_NONE,
                                stencil_mode: self.state.active_stencil_resolve_mode,
                                use_fc: vm == 0 && fb_layers == 1,
                            },
                            bounds,
                        );
                    }
                }
            }
        }
    }

    fn advance_subpass(&mut self) {
        self.invalidate_gfx_state_slot();
        self.flush_pending_rast();
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        self.shared.wait_all_work_idle();
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_wait_barrier_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_wait_barrier_calls
                .fetch_add(1, Ordering::Relaxed);
        }
        self.flush_screen_tile_caches(ScreenCacheFlushOpts::default());
        self.state.active_color0_direct_resolve_ok = false;
        let skip_mask = self
            .state
            .active_rp
            .as_ref()
            .map(|rp| Self::redundant_color_resolve_mask(rp, self.state.active_subpass))
            .unwrap_or(0);
        self.resolve_active_subpass(skip_mask);
        unsafe {
            self.shared.graphics_arena.fast_clear.resolve_all();
        }
        if self.state.active_has_uncached_rt {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        }
        self.state.gpu_work_dirty = false;
        self.state.async_mem_write_dirty = false;
        let (Some(rp), Some(fb)) = (self.state.active_rp.clone(), self.state.active_fb.clone())
        else {
            return;
        };
        let next = self.state.active_subpass + 1;
        if next < rp.subpass_count {
            let prev_c0_ptr = if self.state.active_color_count > 0 {
                self.state.active_colors[0].ptr
            } else {
                core::ptr::null_mut()
            };
            let prev_depth_ptr = self.state.active_depth.ptr;
            self.state.active_subpass = next;
            self.bind_subpass_attachments(&rp, &fb, next);
            let is_last = next + 1 == rp.subpass_count;
            let sp = &rp.subpasses[next];
            self.state.active_color0_discard_on_end = is_last
                && sp.color_count > 0
                && (sp.color_attachment_indices[0] as usize) < rp.attachment_count
                && rp.attachment_store_ops[sp.color_attachment_indices[0] as usize]
                    == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
            self.state.active_depth_discard_on_end = is_last
                && sp.depth_attachment_index.is_some_and(|i| {
                    let idx = i as usize;
                    if idx >= rp.attachment_count {
                        return false;
                    }
                    let depth_discard = !format_has_depth(self.state.active_depth.format)
                        || rp.attachment_store_ops[idx] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    let stencil_discard = !format_has_stencil(self.state.active_depth.format)
                        || rp.attachment_stencil_store_ops[idx]
                            == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
                    depth_discard && stencil_discard
                });
            self.shared.graphics_arena.screen_cache.clear_overflow();
            self.state.active_color0_direct_resolve_ok = false;
            self.shared
                .graphics_arena
                .screen_cache
                .set_pass_active(self.state.active_has_uncached_rt);
            // Preserve Hi-Z / MSAA packed tables across subpasses whenever the underlying attachment
            // still matches the tracked owner (e.g. SUBPASS_WBOIT uses RGBA16F OIT_ACCUM which is
            // not a 32bpp packed-table format, so scene color0's `color_packed` survives untouched
            // straight into SUBPASS_OIT_RESOLVE and final ResolveColor!).
            let cur_ep = self.shared.graphics_arena.current_track_epoch();
            let area = self.state.render_area;
            if self.state.active_depth.ptr != prev_depth_ptr {
                if !self.state.active_depth.ptr.is_null()
                    && !self
                        .shared
                        .graphics_arena
                        .hiz
                        .matches_owner(&self.state.active_depth, area, cur_ep)
                {
                    self.shared.graphics_arena.hiz.reset_area(area, 0.0, 1.0);
                    if self.state.active_fb_layers == 1 {
                        self.shared.graphics_arena.hiz.set_owner(
                            &self.state.active_depth,
                            area,
                            cur_ep,
                        );
                    } else {
                        self.shared.graphics_arena.hiz.invalidate_all();
                    }
                }
                if !self.state.active_depth.ptr.is_null()
                    && self.state.active_depth.samples > 1
                    && !self.shared.graphics_arena.depth_packed.matches_owner(
                        &self.state.active_depth,
                        area,
                        cur_ep,
                    )
                {
                    self.shared
                        .graphics_arena
                        .depth_packed
                        .reset_area(area, 0);
                    if self.state.active_fb_layers == 1 {
                        self.shared.graphics_arena.depth_packed.set_owner(
                            &self.state.active_depth,
                            area,
                            cur_ep,
                        );
                    } else {
                        self.shared.graphics_arena.depth_packed.invalidate_all();
                    }
                }
            }
            if self.state.active_color_count > 0
                && self.state.active_colors[0].samples > 1
                && is_cached_color_32_format(self.state.active_colors[0].format)
                && self.state.active_colors[0].ptr != prev_c0_ptr
                && !self.shared.graphics_arena.color_packed.matches_owner(
                    &self.state.active_colors[0],
                    area,
                    cur_ep,
                )
            {
                self.shared
                    .graphics_arena
                    .color_packed
                    .reset_area(area, 0);
                if self.state.active_fb_layers == 1 {
                    self.shared.graphics_arena.color_packed.set_owner(
                        &self.state.active_colors[0],
                        area,
                        cur_ep,
                    );
                } else {
                    self.shared.graphics_arena.color_packed.invalidate_all();
                }
            }
        }
    }

    fn begin_render_pass(&mut self, p: CmdBeginRenderPassPayload, extra: &[u8]) {
        crate::stats::STATS.render_passes.fetch_add(1, Ordering::Relaxed);
        self.invalidate_gfx_state_slot();
        self.flush_and_wait_idle();
        self.state.dynamic_color_att_locations = None;
        let rp_h = GenHandle(p.render_pass);
        let fb_h = GenHandle(p.framebuffer);
        let rp = {
            let rps = self.shared.pools.render_passes.lock().unwrap();
            rps.get(rp_h.slot(), rp_h.generation()).cloned()
        };
        let fb_orig = {
            let fbs = self.shared.pools.framebuffers.lock().unwrap();
            fbs.get(fb_h.slot(), fb_h.generation()).cloned()
        };
        let (Some(rp), Some(fb_orig)) = (rp, fb_orig) else {
            return;
        };
        let fb = if p.override_attachment_count > 0 {
            let cnt = p.override_attachment_count as usize;
            let mut fb_mod = (*fb_orig).clone();
            fb_mod.attachment_count = cnt;
            fb_mod.attachments.resize(cnt, GenHandle::NULL);
            for i in 0..cnt.min(16) {
                fb_mod.attachments[i] = GenHandle(p.override_attachments[i]);
            }
            if cnt > 16 {
                let base_off = (p.clear_value_count as usize).saturating_sub(16) * 16;
                for i in 16..cnt {
                    let off = base_off + (i - 16) * 8;
                    if off + 8 <= extra.len() {
                        fb_mod.attachments[i] = GenHandle(u64::from_ne_bytes(
                            extra[off..off + 8].try_into().unwrap(),
                        ));
                    }
                }
            }
            Arc::new(fb_mod)
        } else {
            fb_orig
        };
        let read_clear_val = |idx: usize| -> [u32; 4] {
            if idx < 16 {
                p.clear_values[idx]
            } else {
                let off = (idx - 16) * 16;
                if off + 16 <= extra.len() {
                    [
                        u32::from_ne_bytes(extra[off..off + 4].try_into().unwrap()),
                        u32::from_ne_bytes(extra[off + 4..off + 8].try_into().unwrap()),
                        u32::from_ne_bytes(extra[off + 8..off + 12].try_into().unwrap()),
                        u32::from_ne_bytes(extra[off + 12..off + 16].try_into().unwrap()),
                    ]
                } else {
                    [0; 4]
                }
            }
        };

        let area = PixelRect {
            min_x: p.render_area[0],
            min_y: p.render_area[1],
            max_x: p.render_area[0].saturating_add(p.render_area[2].max(0)),
            max_y: p.render_area[1].saturating_add(p.render_area[3].max(0)),
        };
        self.state.render_area = if area.is_empty() {
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: fb.width as i32,
                max_y: fb.height as i32,
            }
        } else {
            area
        };

        let rp_all_views_mask = rp.subpasses[..rp.subpass_count]
            .iter()
            .fold(0u32, |m, sp| m | sp.view_mask);
        let mv_layers = if rp_all_views_mask != 0 {
            32 - rp_all_views_mask.leading_zeros()
        } else {
            1
        };
        let fb_layers = fb.layers.max(mv_layers).max(1);
        self.state.active_fb_layers = fb_layers;

        // Clear every attachment with LOAD_OP_CLEAR once at render-pass begin, deferring
        // unaliased subpass-0 cached 32bpp RT0 color and depth/stencil clears per 8×8 tile
        // (single-layer passes only; multi-layer passes clear every layer eagerly).
        let mut subpass0_clear_d: Option<f32> = None;
        let att_n = rp.attachment_count.min(fb.attachment_count);
        let (subpass0_c0, subpass0_ds) = if rp.subpass_count > 0 {
            let sp0 = &rp.subpasses[0];
            let c0 = if sp0.color_count > 0 && (sp0.color_attachment_indices[0] as usize) < att_n {
                Some(sp0.color_attachment_indices[0])
            } else {
                None
            };
            let ds = sp0.depth_attachment_index.filter(|&i| (i as usize) < att_n);
            (c0, ds)
        } else {
            (None, None)
        };
        let is_fb_att_aliased = |idx: usize, ptr: *mut u8| -> bool {
            !ptr.is_null()
                && (0..att_n)
                    .any(|oi| oi != idx && self.resolve_image_view(fb.attachments[oi]).ptr == ptr)
        };
        let cur_ep_clear = self.shared.graphics_arena.current_track_epoch();
        let mut new_dirty_group = [TrackedCleanColor::default(); 4];
        let mut new_dirty_count = 0usize;
        for att_idx in 0..att_n {
            if !rp.attachment_used[att_idx] {
                continue;
            }
            let has_cv = att_idx < (p.clear_value_count as usize);
            if rp.attachment_is_depth_stencil[att_idx] {
                let clear_d =
                    rp.attachment_load_ops[att_idx] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR && has_cv;
                let clear_s = rp.attachment_stencil_load_ops[att_idx]
                    == sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                    && has_cv;
                if clear_d || clear_s {
                    let att = self.resolve_image_view(fb.attachments[att_idx]);
                    let raw = read_clear_val(att_idx);
                    let (cd, cs) = (f32::from_bits(raw[0]), raw[1]);
                    let clear_s_eff = clear_s
                        || (clear_d
                            && rp.attachment_stencil_load_ops[att_idx]
                                == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE);
                    let cs_eff = if clear_s { cs } else { 0 };
                    let can_defer = rp_all_views_mask == 0
                        && fb_layers == 1
                        && subpass0_ds == Some(att_idx as u32)
                        && !is_fb_att_aliased(att_idx, att.ptr);
                    let deferred = can_defer
                        && unsafe {
                            self.shared.graphics_arena.fast_clear.try_arm_depth(
                                &att,
                                self.state.render_area,
                                clear_d,
                                cd,
                                clear_s_eff,
                                cs_eff,
                            )
                        };
                    let bounds = if !att.ptr.is_null() {
                        self.state.render_area.intersect(PixelRect {
                            min_x: 0,
                            min_y: 0,
                            max_x: att.width as i32,
                            max_y: att.height as i32,
                        })
                    } else {
                        PixelRect::default()
                    };
                    let stencil_track_ok = clear_s_eff
                        && format_has_stencil(att.format)
                        && rp_all_views_mask == 0
                        && fb_layers == 1
                        && !is_fb_att_aliased(att_idx, att.ptr)
                        && !bounds.is_empty()
                        && bounds.min_x >= 0
                        && bounds.min_y >= 0
                        && bounds.max_x <= 8192
                        && bounds.max_y <= 8192;
                    #[cfg(feature = "workload-hist")]
                    let mut ds_hist_path = if deferred {
                        vrooom_jit::hist::FbPath::FastClearArm
                    } else {
                        vrooom_jit::hist::FbPath::EagerClearPar
                    };
                    if deferred {
                        if stencil_track_ok {
                            unsafe {
                                self.shared.graphics_arena.stencil_dirty.reset_clean(
                                    &att,
                                    bounds,
                                    (cs_eff & 0xFF) as u8,
                                    cur_ep_clear,
                                );
                            }
                        } else if clear_s_eff {
                            self.shared
                                .graphics_arena
                                .stencil_dirty
                                .invalidate_ptr(att.ptr);
                        }
                    } else if !att.ptr.is_null() && !bounds.is_empty() {
                        if !clear_d
                            && stencil_track_ok
                            && self
                                .shared
                                .graphics_arena
                                .stencil_dirty
                                .matches_clean_clear(
                                    &att,
                                    bounds,
                                    (cs_eff & 0xFF) as u8,
                                    cur_ep_clear,
                                )
                        {
                            let any_dirty = unsafe {
                                self.shared
                                    .graphics_arena
                                    .stencil_dirty
                                    .has_any_dirty_in_area(bounds)
                            };
                            if any_dirty {
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearStencilDirtyTiles {
                                        att,
                                        area: bounds,
                                        stencil: cs_eff,
                                    },
                                    bounds,
                                );
                                unsafe {
                                    self.shared.graphics_arena.stencil_dirty.reset_clean(
                                        &att,
                                        bounds,
                                        (cs_eff & 0xFF) as u8,
                                        cur_ep_clear,
                                    );
                                }
                                #[cfg(feature = "workload-hist")]
                                {
                                    ds_hist_path = vrooom_jit::hist::FbPath::DirtyClearPar;
                                }
                            } else {
                                #[cfg(feature = "workload-hist")]
                                {
                                    ds_hist_path = vrooom_jit::hist::FbPath::StencilSkip;
                                }
                            }
                        } else {
                            for l in 0..fb_layers {
                                if rp_all_views_mask != 0
                                    && (rp_all_views_mask & (1u32.checked_shl(l).unwrap_or(0))) == 0
                                {
                                    continue;
                                }
                                let layer_att = offset_attachment_layer(&att, l);
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearDepthStencil {
                                        att: layer_att,
                                        area: bounds,
                                        clear_depth: clear_d,
                                        depth: cd,
                                        clear_stencil: clear_s_eff,
                                        stencil: cs_eff,
                                    },
                                    bounds,
                                );
                            }
                            if stencil_track_ok {
                                unsafe {
                                    self.shared.graphics_arena.stencil_dirty.reset_clean(
                                        &att,
                                        bounds,
                                        (cs_eff & 0xFF) as u8,
                                        cur_ep_clear,
                                    );
                                }
                            } else if clear_s_eff
                                || rp.attachment_stencil_load_ops[att_idx]
                                    == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                            {
                                self.shared
                                    .graphics_arena
                                    .stencil_dirty
                                    .invalidate_ptr(att.ptr);
                            }
                        }
                    }
                    #[cfg(feature = "workload-hist")]
                    if !att.ptr.is_null() {
                        let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                            * ((bounds.max_y - bounds.min_y).max(0) as u64);
                        let aspect_mode = match (clear_d, clear_s_eff) {
                            (true, true) => 4,
                            (true, false) => 2,
                            (false, true) => 3,
                            _ => 0,
                        };
                        vrooom_jit::hist::record_fb_op(
                            vrooom_jit::hist::FbOpKind::ClearDs,
                            ds_hist_path,
                            att.format,
                            att.samples.max(1),
                            aspect_mode,
                            self.state.active_has_uncached_rt,
                            ds_hist_path.is_fast(),
                            1,
                            px,
                        );
                    }
                    if clear_d && subpass0_ds == Some(att_idx as u32) {
                        subpass0_clear_d = Some(cd);
                    }
                } else if rp.attachment_stencil_load_ops[att_idx]
                    == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                {
                    let att = self.resolve_image_view(fb.attachments[att_idx]);
                    self.shared
                        .graphics_arena
                        .stencil_dirty
                        .invalidate_ptr(att.ptr);
                }
            } else if rp.attachment_load_ops[att_idx] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                && has_cv
                && !self.is_multiplane_or_external_view(fb.attachments[att_idx])
            {
                let att = self.resolve_image_view(fb.attachments[att_idx]);
                self.shared
                    .graphics_arena
                    .stencil_dirty
                    .invalidate_ptr(att.ptr);
                let raw = read_clear_val(att_idx);
                let cc = [
                    f32::from_bits(raw[0]),
                    f32::from_bits(raw[1]),
                    f32::from_bits(raw[2]),
                    f32::from_bits(raw[3]),
                ];
                let can_defer = rp_all_views_mask == 0
                    && fb_layers == 1
                    && subpass0_c0 == Some(att_idx as u32)
                    && !is_fb_att_aliased(att_idx, att.ptr);
                let deferred = can_defer
                    && unsafe {
                        self.shared.graphics_arena.fast_clear.try_arm_color(
                            &att,
                            self.state.render_area,
                            cc,
                        )
                    };
                #[cfg(feature = "workload-hist")]
                let mut used_dirty_clear = false;
                if !deferred && !att.ptr.is_null() {
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    if !bounds.is_empty() {
                        let track_ok = rp_all_views_mask == 0
                            && fb_layers == 1
                            && !is_fb_att_aliased(att_idx, att.ptr)
                            && bounds.min_x >= 0
                            && bounds.min_y >= 0
                            && bounds.max_x <= 8192
                            && bounds.max_y <= 8192;
                        if track_ok
                            && self.shared.graphics_arena.subpass_dirty.matches_clean_clear(
                                &att,
                                bounds,
                                cc,
                                cur_ep_clear,
                            )
                        {
                            #[cfg(feature = "workload-hist")]
                            {
                                used_dirty_clear = true;
                            }
                            if unsafe {
                                self.shared
                                    .graphics_arena
                                    .subpass_dirty
                                    .has_any_dirty_in_area(bounds)
                            } {
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearColorDirtyTiles {
                                        att,
                                        area: bounds,
                                        rgba: cc,
                                    },
                                    bounds,
                                );
                            }
                            if new_dirty_count < 4 {
                                new_dirty_group[new_dirty_count] =
                                    TrackedCleanColor::new(&att, bounds, cc, cur_ep_clear);
                                new_dirty_count += 1;
                            }
                        } else {
                            if !track_ok {
                                self.shared
                                    .graphics_arena
                                    .subpass_dirty
                                    .invalidate_ptr(att.ptr);
                            }
                            for l in 0..fb_layers {
                                if rp_all_views_mask != 0
                                    && (rp_all_views_mask & (1u32.checked_shl(l).unwrap_or(0))) == 0
                                {
                                    continue;
                                }
                                let layer_att = offset_attachment_layer(&att, l);
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearColor {
                                        att: layer_att,
                                        area: bounds,
                                        rgba: cc,
                                    },
                                    bounds,
                                );
                            }
                            if track_ok && new_dirty_count < 4 {
                                new_dirty_group[new_dirty_count] =
                                    TrackedCleanColor::new(&att, bounds, cc, cur_ep_clear);
                                new_dirty_count += 1;
                            }
                        }
                    }
                }
                #[cfg(feature = "workload-hist")]
                if !att.ptr.is_null() {
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                        * ((bounds.max_y - bounds.min_y).max(0) as u64);
                    let path = if deferred {
                        vrooom_jit::hist::FbPath::FastClearArm
                    } else if used_dirty_clear {
                        vrooom_jit::hist::FbPath::DirtyClearPar
                    } else {
                        vrooom_jit::hist::FbPath::EagerClearPar
                    };
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::ClearColor,
                        path,
                        att.format,
                        att.samples.max(1),
                        1,
                        self.state.active_has_uncached_rt,
                        deferred || used_dirty_clear,
                        1,
                        px,
                    );
                }
            }
        }
        if new_dirty_count > 0 {
            unsafe {
                self.shared
                    .graphics_arena
                    .subpass_dirty
                    .reset_dirty_and_set_group(&new_dirty_group, self.state.render_area);
            }
        }

        self.state.active_rp = Some(Arc::clone(&rp));
        self.state.active_fb = Some(Arc::clone(&fb));
        self.state.active_subpass = 0;
        self.state.subpass_sample_locations = [None; MAX_SUBPASSES];
        if p.has_subpass_sample_locations != 0 {
            for si in 0..p.subpass_sample_locs.len().min(MAX_SUBPASSES) {
                if (p.subpass_sample_loc_mask & (1u32 << si)) != 0 {
                    let n = p.subpass_sample_locs_count[si].clamp(1, 4);
                    let raw = &p.subpass_sample_locs[si];
                    let coords = [
                        (raw[0][0], raw[0][1]),
                        (raw[1][0], raw[1][1]),
                        (raw[2][0], raw[2][1]),
                        (raw[3][0], raw[3][1]),
                    ];
                    self.state.subpass_sample_locations[si] =
                        Some(SampleLocations::from_f32(n, &coords[..n as usize]));
                }
            }
        }
        self.bind_subpass_attachments(&rp, &fb, 0);
        self.state.active_color0_discard_on_end = rp.subpass_count == 1
            && subpass0_c0.is_some_and(|i| {
                rp.attachment_store_ops[i as usize] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE
            });
        self.state.active_depth_discard_on_end = rp.subpass_count == 1
            && subpass0_ds.is_some_and(|i| {
                let idx = i as usize;
                let depth_discard = !format_has_depth(self.state.active_depth.format)
                    || rp.attachment_store_ops[idx] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
                let stencil_discard = !format_has_stencil(self.state.active_depth.format)
                    || rp.attachment_stencil_store_ops[idx]
                        == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE;
                depth_discard && stencil_discard
            });
        self.shared.graphics_arena.screen_cache.clear_overflow();
        self.state.active_color0_direct_resolve_ok = self.compute_direct_resolve_c0_ok();
        self.shared.graphics_arena.screen_cache.set_pass_active(
            self.state.active_color0_direct_resolve_ok || self.state.active_has_uncached_rt,
        );

        let cur_ep = self.shared.graphics_arena.current_track_epoch();
        let area = self.state.render_area;
        if self.state.active_color_count > 0
            && self.state.active_colors[0].samples > 1
            && is_cached_color_32_format(self.state.active_colors[0].format)
        {
            let c0_att = &self.state.active_colors[0];
            let c0_load = subpass0_c0.map(|i| rp.attachment_load_ops[i as usize]);
            let c0_packed_init = fb_layers == 1
                && matches!(
                    c0_load,
                    Some(sys::VK_ATTACHMENT_LOAD_OP_CLEAR | sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                );
            if c0_packed_init {
                self.shared
                    .graphics_arena
                    .color_packed
                    .reset_area(area, u64::MAX);
                self.shared
                    .graphics_arena
                    .color_packed
                    .set_owner(c0_att, area, cur_ep);
            } else if fb_layers == 1
                && c0_load == Some(sys::VK_ATTACHMENT_LOAD_OP_LOAD)
                && self
                    .shared
                    .graphics_arena
                    .color_packed
                    .matches_owner(c0_att, area, cur_ep)
            {
                // Preserve valid per-pixel MSAA packed table across LOAD_OP_LOAD passes!
            } else {
                self.shared.graphics_arena.color_packed.reset_area(area, 0);
                if fb_layers == 1 {
                    self.shared
                        .graphics_arena
                        .color_packed
                        .set_owner(c0_att, area, cur_ep);
                } else {
                    self.shared.graphics_arena.color_packed.invalidate_all();
                }
            }
        }
        if !self.state.active_depth.ptr.is_null() && self.state.active_depth.samples > 1 {
            let ds_att = &self.state.active_depth;
            let ds_packed_init = fb_layers == 1
                && subpass0_ds.is_some_and(|i| {
                    let idx = i as usize;
                    let d_ok = !format_has_depth(ds_att.format)
                        || matches!(
                            rp.attachment_load_ops[idx],
                            sys::VK_ATTACHMENT_LOAD_OP_CLEAR | sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                        );
                    let s_ok = !format_has_stencil(ds_att.format)
                        || matches!(
                            rp.attachment_stencil_load_ops[idx],
                            sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                                | sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE
                        );
                    d_ok && s_ok
                });
            let ds_preserve_ok = fb_layers == 1
                && subpass0_ds.is_some_and(|i| {
                    let idx = i as usize;
                    let d_pres = !format_has_depth(ds_att.format)
                        || rp.attachment_load_ops[idx] == sys::VK_ATTACHMENT_LOAD_OP_LOAD;
                    let s_pres = !format_has_stencil(ds_att.format)
                        || matches!(
                            rp.attachment_stencil_load_ops[idx],
                            sys::VK_ATTACHMENT_LOAD_OP_LOAD | sys::VK_ATTACHMENT_LOAD_OP_CLEAR
                        );
                    d_pres && s_pres
                });
            if ds_packed_init {
                self.shared
                    .graphics_arena
                    .depth_packed
                    .reset_area(area, u64::MAX);
                self.shared
                    .graphics_arena
                    .depth_packed
                    .set_owner(ds_att, area, cur_ep);
            } else if ds_preserve_ok
                && self
                    .shared
                    .graphics_arena
                    .depth_packed
                    .matches_owner(ds_att, area, cur_ep)
            {
                // Preserve valid MSAA depth/stencil packed table across LOAD (or depth-LOAD + uniform stencil-CLEAR)!
            } else {
                self.shared.graphics_arena.depth_packed.reset_area(area, 0);
                if fb_layers == 1 {
                    self.shared
                        .graphics_arena
                        .depth_packed
                        .set_owner(ds_att, area, cur_ep);
                } else {
                    self.shared.graphics_arena.depth_packed.invalidate_all();
                }
            }
        }

        if let Some(ds_i) = subpass0_ds {
            let ds_att = &self.state.active_depth;
            if let Some(cd) = subpass0_clear_d {
                self.shared.graphics_arena.hiz.reset_area(area, cd, cd);
                if fb_layers == 1 && !ds_att.ptr.is_null() {
                    self.shared
                        .graphics_arena
                        .hiz
                        .set_owner(ds_att, area, cur_ep);
                } else {
                    self.shared.graphics_arena.hiz.invalidate_all();
                }
            } else if fb_layers == 1
                && rp.attachment_load_ops[ds_i as usize] == sys::VK_ATTACHMENT_LOAD_OP_LOAD
                && self
                    .shared
                    .graphics_arena
                    .hiz
                    .matches_owner(ds_att, area, cur_ep)
            {
                // Preserve valid Hi-Z bounds across depth LOAD_OP_LOAD passes!
            } else {
                self.shared.graphics_arena.hiz.reset_area(area, 0.0, 1.0);
                if fb_layers == 1 && !ds_att.ptr.is_null() {
                    self.shared
                        .graphics_arena
                        .hiz
                        .set_owner(ds_att, area, cur_ep);
                } else {
                    self.shared.graphics_arena.hiz.invalidate_all();
                }
            }
        }
    }

    fn begin_rendering(&mut self, p: CmdBeginRenderingPayload) {
        self.invalidate_gfx_state_slot();
        self.flush_and_wait_idle();
        let is_suspending = (p.rendering_flags & sys::VK_RENDERING_SUSPENDING_BIT) != 0;
        let is_resuming = (p.rendering_flags & sys::VK_RENDERING_RESUMING_BIT) != 0;
        self.state.dynamic_color_att_locations = None;
        self.state.subpass_sample_locations = [None; MAX_SUBPASSES];
        self.state.active_colors = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolves = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_modes = [sys::VK_RESOLVE_MODE_NONE; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_count = (p.color_count as usize).min(MAX_COLOR_ATTACHMENTS);
        let mut max_w = 0u32;
        let mut max_h = 0u32;
        let mut has_uncached_rt = false;
        for i in 0..self.state.active_color_count {
            if p.color_image_views[i] != 0 {
                let cvh = GenHandle(p.color_image_views[i]);
                let att = self.resolve_image_view(cvh);
                max_w = max_w.max(att.width);
                max_h = max_h.max(att.height);
                self.state.active_colors[i] = att;
                self.state.active_color_views[i] = cvh;
                if self
                    .resolve_view_image(cvh)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    has_uncached_rt = true;
                }
            }
            if !is_suspending
                && p.color_resolve_views[i] != 0
                && p.color_resolve_modes[i] != sys::VK_RESOLVE_MODE_NONE as u32
            {
                let res_vh = GenHandle(p.color_resolve_views[i]);
                self.state.active_color_resolves[i] = self.resolve_image_view(res_vh);
                self.state.active_color_resolve_views[i] = res_vh;
                self.state.active_color_resolve_modes[i] =
                    p.color_resolve_modes[i] as sys::VkResolveModeFlagBits;
                if self
                    .resolve_view_image(res_vh)
                    .is_some_and(|im| im.is_uncached_external)
                {
                    has_uncached_rt = true;
                }
            }
        }
        let has_ds_view = p.has_depth != 0 || p.has_stencil != 0;
        self.state.active_depth = if has_ds_view {
            let dvh = GenHandle(p.depth_image_view);
            let att = self.resolve_image_view(dvh);
            max_w = max_w.max(att.width);
            max_h = max_h.max(att.height);
            if self
                .resolve_view_image(dvh)
                .is_some_and(|im| im.is_uncached_external)
            {
                has_uncached_rt = true;
            }
            att
        } else {
            ActiveAttachment::default()
        };
        self.state.active_depth_enabled = p.has_depth != 0 && !self.state.active_depth.ptr.is_null();
        self.state.active_stencil_enabled =
            p.has_stencil != 0 && !self.state.active_depth.ptr.is_null();
        self.state.active_depth_resolve = ActiveAttachment::default();
        self.state.active_stencil_resolve = ActiveAttachment::default();
        self.state.active_depth_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        self.state.active_stencil_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        if !is_suspending
            && p.depth_resolve_view != 0
            && p.depth_resolve_mode != sys::VK_RESOLVE_MODE_NONE as u32
        {
            let drvh = GenHandle(p.depth_resolve_view);
            self.state.active_depth_resolve = self.resolve_image_view(drvh);
            if self
                .resolve_view_image(drvh)
                .is_some_and(|im| im.is_uncached_external)
            {
                has_uncached_rt = true;
            }
            self.state.active_depth_resolve_mode =
                p.depth_resolve_mode as sys::VkResolveModeFlagBits;
        }
        if !is_suspending
            && p.stencil_resolve_view != 0
            && p.stencil_resolve_mode != sys::VK_RESOLVE_MODE_NONE as u32
        {
            let srvh = GenHandle(p.stencil_resolve_view);
            self.state.active_stencil_resolve = self.resolve_image_view(srvh);
            if self
                .resolve_view_image(srvh)
                .is_some_and(|im| im.is_uncached_external)
            {
                has_uncached_rt = true;
            }
            self.state.active_stencil_resolve_mode =
                p.stencil_resolve_mode as sys::VkResolveModeFlagBits;
        }
        self.state.active_has_uncached_rt = has_uncached_rt;

        self.state.active_color0_discard_on_end = !is_suspending
            && self.state.active_color_count > 0
            && p.color_image_views[0] != 0
            && p.color_store_ops[0] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE as u32;
        self.state.active_depth_discard_on_end = !is_suspending
            && has_ds_view
            && (!self.state.active_depth_enabled
                || !format_has_depth(self.state.active_depth.format)
                || p.depth_store_op == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE as u32)
            && (!self.state.active_stencil_enabled
                || !format_has_stencil(self.state.active_depth.format)
                || p.stencil_store_op == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE as u32);
        let mut dyn_transient_mask = 0u8;
        let mut dyn_clear_mask = 0u8;
        for i in 0..self.state.active_color_count {
            if p.color_image_views[i] != 0 {
                if !is_suspending
                    && (p.color_store_ops[i] == sys::VK_ATTACHMENT_STORE_OP_DONT_CARE as u32
                        || !self.state.active_color_resolves[i].ptr.is_null())
                {
                    dyn_transient_mask |= 1u8 << i;
                }
                if !is_resuming && p.color_load_ops[i] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32 {
                    dyn_clear_mask |= 1u8 << i;
                }
            }
        }
        let (plans, depth_aliased) = plan_subpass_color_cache(
            &self.state.active_colors,
            self.state.active_color_count,
            &self.state.active_depth,
            dyn_transient_mask,
            dyn_clear_mask,
        );
        self.state.active_color_cache_plans = plans;
        self.state.active_depth_cache_disabled = depth_aliased;
        self.sync_active_attachment_dmabufs(false);

        let area = PixelRect {
            min_x: p.render_area[0],
            min_y: p.render_area[1],
            max_x: p.render_area[0].saturating_add(p.render_area[2].max(0)),
            max_y: p.render_area[1].saturating_add(p.render_area[3].max(0)),
        };
        self.state.render_area = if area.is_empty() {
            PixelRect {
                min_x: 0,
                min_y: 0,
                max_x: max_w as i32,
                max_y: max_h as i32,
            }
        } else {
            area
        };

        let mv_layers = if p.view_mask != 0 {
            32 - p.view_mask.leading_zeros()
        } else {
            1
        };
        let fb_layers = p.layer_count.max(mv_layers).max(1);
        self.state.active_fb_layers = fb_layers;
        self.state.active_view_mask = p.view_mask;

        let cur_ep = self.shared.graphics_arena.current_track_epoch();
        let area = self.state.render_area;
        if self.state.active_color_count > 0
            && self.state.active_colors[0].samples > 1
            && is_cached_color_32_format(self.state.active_colors[0].format)
        {
            let c0_att = &self.state.active_colors[0];
            let c0_packed_init = !is_resuming
                && p.view_mask == 0
                && fb_layers == 1
                && (p.color_load_ops[0] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32
                    || p.color_load_ops[0] == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32);
            let c0_preserve = p.view_mask == 0
                && fb_layers == 1
                && (is_resuming || p.color_load_ops[0] == sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32)
                && self
                    .shared
                    .graphics_arena
                    .color_packed
                    .matches_owner(c0_att, area, cur_ep);
            if c0_packed_init {
                self.shared
                    .graphics_arena
                    .color_packed
                    .reset_area(area, u64::MAX);
                self.shared
                    .graphics_arena
                    .color_packed
                    .set_owner(c0_att, area, cur_ep);
            } else if !c0_preserve {
                self.shared.graphics_arena.color_packed.reset_area(area, 0);
                if p.view_mask == 0 && fb_layers == 1 {
                    self.shared
                        .graphics_arena
                        .color_packed
                        .set_owner(c0_att, area, cur_ep);
                } else {
                    self.shared.graphics_arena.color_packed.invalidate_all();
                }
            }
        }
        if !self.state.active_depth.ptr.is_null() && self.state.active_depth.samples > 1 {
            let ds_att = &self.state.active_depth;
            let ds_packed_init = !is_resuming
                && p.view_mask == 0
                && fb_layers == 1
                && (!format_has_depth(ds_att.format)
                    || p.depth_load_op == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32
                    || p.depth_load_op == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32)
                && (!format_has_stencil(ds_att.format)
                    || p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32
                    || p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32);
            let ds_preserve = p.view_mask == 0
                && fb_layers == 1
                && (is_resuming
                    || ((!format_has_depth(ds_att.format)
                        || p.depth_load_op == sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32)
                        && (!format_has_stencil(ds_att.format)
                            || p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32
                            || p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32)))
                && self
                    .shared
                    .graphics_arena
                    .depth_packed
                    .matches_owner(ds_att, area, cur_ep);
            if ds_packed_init {
                self.shared
                    .graphics_arena
                    .depth_packed
                    .reset_area(area, u64::MAX);
                self.shared
                    .graphics_arena
                    .depth_packed
                    .set_owner(ds_att, area, cur_ep);
            } else if !ds_preserve {
                self.shared.graphics_arena.depth_packed.reset_area(area, 0);
                if p.view_mask == 0 && fb_layers == 1 {
                    self.shared
                        .graphics_arena
                        .depth_packed
                        .set_owner(ds_att, area, cur_ep);
                } else {
                    self.shared.graphics_arena.depth_packed.invalidate_all();
                }
            }
        }

        let c0_ptr = self.state.active_colors[0].ptr;
        let c0_aliased = !c0_ptr.is_null()
            && ((1..self.state.active_color_count)
                .any(|j| self.state.active_colors[j].ptr == c0_ptr)
                || self.state.active_depth.ptr == c0_ptr);
        for i in 0..self.state.active_color_count {
            if !is_resuming
                && p.color_image_views[i] != 0
                && p.color_load_ops[i] == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32
                && !self.is_multiplane_or_external_view(GenHandle(p.color_image_views[i]))
            {
                let deferred = p.view_mask == 0
                    && fb_layers == 1
                    && i == 0
                    && !c0_aliased
                    && unsafe {
                        self.shared.graphics_arena.fast_clear.try_arm_color(
                            &self.state.active_colors[0],
                            self.state.render_area,
                            p.clear_colors[0],
                        )
                    };
                let att = self.state.active_colors[i];
                #[cfg(feature = "workload-hist")]
                if !att.ptr.is_null() {
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                        * ((bounds.max_y - bounds.min_y).max(0) as u64);
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::ClearColor,
                        if deferred {
                            vrooom_jit::hist::FbPath::FastClearArm
                        } else {
                            vrooom_jit::hist::FbPath::EagerClearPar
                        },
                        att.format,
                        att.samples.max(1),
                        1,
                        self.state.active_has_uncached_rt,
                        deferred,
                        1,
                        px,
                    );
                }
                if !deferred && !att.ptr.is_null() {
                    let bounds = self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    if !bounds.is_empty() {
                        for l in 0..fb_layers {
                            if p.view_mask != 0
                                && (p.view_mask & (1u32.checked_shl(l).unwrap_or(0))) == 0
                            {
                                continue;
                            }
                            let layer_att = offset_attachment_layer(&att, l);
                            self.dispatch_parallel_transfer(
                                TransferTask::ClearColor {
                                    att: layer_att,
                                    area: bounds,
                                    rgba: p.clear_colors[i],
                                },
                                bounds,
                            );
                        }
                    }
                }
            }
        }
        if has_ds_view {
            let clear_d = !is_resuming
                && p.has_depth != 0
                && p.depth_load_op == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32;
            let clear_s = !is_resuming
                && p.has_stencil != 0
                && p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_CLEAR as u32;
            if clear_d || clear_s {
                let clear_s_eff = clear_s
                    || (clear_d
                        && p.has_stencil != 0
                        && p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32);
                let cs_eff = if clear_s { p.clear_stencil } else { 0 };
                let d_ptr = self.state.active_depth.ptr;
                let d_aliased = !d_ptr.is_null()
                    && (0..self.state.active_color_count)
                        .any(|j| self.state.active_colors[j].ptr == d_ptr);
                let deferred = p.view_mask == 0
                    && fb_layers == 1
                    && !d_aliased
                    && unsafe {
                        self.shared.graphics_arena.fast_clear.try_arm_depth(
                            &self.state.active_depth,
                            self.state.render_area,
                            clear_d,
                            p.clear_depth,
                            clear_s_eff,
                            cs_eff,
                        )
                    };
                let att = self.state.active_depth;
                let bounds = if !att.ptr.is_null() {
                    self.state.render_area.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    })
                } else {
                    PixelRect::default()
                };
                let stencil_track_ok = clear_s_eff
                    && format_has_stencil(att.format)
                    && p.view_mask == 0
                    && fb_layers == 1
                    && !d_aliased
                    && !bounds.is_empty()
                    && bounds.min_x >= 0
                    && bounds.min_y >= 0
                    && bounds.max_x <= 8192
                    && bounds.max_y <= 8192;
                #[cfg(feature = "workload-hist")]
                let mut ds_hist_path = if deferred {
                    vrooom_jit::hist::FbPath::FastClearArm
                } else {
                    vrooom_jit::hist::FbPath::EagerClearPar
                };
                if deferred {
                    if stencil_track_ok {
                        unsafe {
                            self.shared.graphics_arena.stencil_dirty.reset_clean(
                                &att,
                                bounds,
                                (cs_eff & 0xFF) as u8,
                                cur_ep,
                            );
                        }
                    } else if clear_s_eff {
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_ptr(att.ptr);
                    }
                } else if !att.ptr.is_null() && !bounds.is_empty() {
                    if !clear_d
                        && stencil_track_ok
                        && self.shared.graphics_arena.stencil_dirty.matches_clean_clear(
                            &att,
                            bounds,
                            (cs_eff & 0xFF) as u8,
                            cur_ep,
                        )
                    {
                        let any_dirty = unsafe {
                            self.shared
                                .graphics_arena
                                .stencil_dirty
                                .has_any_dirty_in_area(bounds)
                        };
                        if any_dirty {
                            self.dispatch_parallel_transfer(
                                TransferTask::ClearStencilDirtyTiles {
                                    att,
                                    area: bounds,
                                    stencil: cs_eff,
                                },
                                bounds,
                            );
                            unsafe {
                                self.shared.graphics_arena.stencil_dirty.reset_clean(
                                    &att,
                                    bounds,
                                    (cs_eff & 0xFF) as u8,
                                    cur_ep,
                                );
                            }
                            #[cfg(feature = "workload-hist")]
                            {
                                ds_hist_path = vrooom_jit::hist::FbPath::DirtyClearPar;
                            }
                        } else {
                            #[cfg(feature = "workload-hist")]
                            {
                                ds_hist_path = vrooom_jit::hist::FbPath::StencilSkip;
                            }
                        }
                    } else {
                        for l in 0..fb_layers {
                            if p.view_mask != 0
                                && (p.view_mask & (1u32.checked_shl(l).unwrap_or(0))) == 0
                            {
                                continue;
                            }
                            let layer_att = offset_attachment_layer(&att, l);
                            self.dispatch_parallel_transfer(
                                TransferTask::ClearDepthStencil {
                                    att: layer_att,
                                    area: bounds,
                                    clear_depth: clear_d,
                                    depth: p.clear_depth,
                                    clear_stencil: clear_s_eff,
                                    stencil: cs_eff,
                                },
                                bounds,
                            );
                        }
                        if stencil_track_ok {
                            unsafe {
                                self.shared.graphics_arena.stencil_dirty.reset_clean(
                                    &att,
                                    bounds,
                                    (cs_eff & 0xFF) as u8,
                                    cur_ep,
                                );
                            }
                        } else if clear_s_eff
                            || p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32
                        {
                            self.shared
                                .graphics_arena
                                .stencil_dirty
                                .invalidate_ptr(att.ptr);
                        }
                    }
                }
                #[cfg(feature = "workload-hist")]
                if !att.ptr.is_null() {
                    let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                        * ((bounds.max_y - bounds.min_y).max(0) as u64);
                    let aspect_mode = match (clear_d, clear_s_eff) {
                        (true, true) => 4,
                        (true, false) => 2,
                        (false, true) => 3,
                        _ => 0,
                    };
                    vrooom_jit::hist::record_fb_op(
                        vrooom_jit::hist::FbOpKind::ClearDs,
                        ds_hist_path,
                        att.format,
                        att.samples.max(1),
                        aspect_mode,
                        self.state.active_has_uncached_rt,
                        ds_hist_path.is_fast(),
                        1,
                        px,
                    );
                }
            } else if !is_resuming
                && p.stencil_load_op == sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32
            {
                self.shared
                    .graphics_arena
                    .stencil_dirty
                    .invalidate_ptr(self.state.active_depth.ptr);
            }
            if clear_d {
                self.shared.graphics_arena.hiz.reset_area(
                    self.state.render_area,
                    p.clear_depth,
                    p.clear_depth,
                );
                if p.view_mask == 0 && fb_layers == 1 && !self.state.active_depth.ptr.is_null() {
                    self.shared.graphics_arena.hiz.set_owner(
                        &self.state.active_depth,
                        self.state.render_area,
                        cur_ep,
                    );
                } else {
                    self.shared.graphics_arena.hiz.invalidate_all();
                }
            } else if p.view_mask == 0
                && fb_layers == 1
                && (is_resuming || p.depth_load_op == sys::VK_ATTACHMENT_LOAD_OP_LOAD as u32)
                && self.shared.graphics_arena.hiz.matches_owner(
                    &self.state.active_depth,
                    self.state.render_area,
                    cur_ep,
                )
            {
                // Preserve valid Hi-Z across resuming / LOAD_OP_LOAD dynamic rendering!
            } else {
                self.shared
                    .graphics_arena
                    .hiz
                    .reset_area(self.state.render_area, 0.0, 1.0);
                if p.view_mask == 0 && fb_layers == 1 && !self.state.active_depth.ptr.is_null() {
                    self.shared.graphics_arena.hiz.set_owner(
                        &self.state.active_depth,
                        self.state.render_area,
                        cur_ep,
                    );
                } else {
                    self.shared.graphics_arena.hiz.invalidate_all();
                }
            }
        }
        for i in 0..self.state.active_color_count {
            self.shared
                .graphics_arena
                .subpass_dirty
                .invalidate_ptr(self.state.active_colors[i].ptr);
            self.shared
                .graphics_arena
                .stencil_dirty
                .invalidate_ptr(self.state.active_colors[i].ptr);
        }
        self.state.active_subpass_inputs_use_dirty_mask = false;
        self.shared.graphics_arena.screen_cache.clear_overflow();
        self.state.active_color0_direct_resolve_ok = self.compute_direct_resolve_c0_ok();
        self.shared.graphics_arena.screen_cache.set_pass_active(
            self.state.active_color0_direct_resolve_ok || self.state.active_has_uncached_rt,
        );
    }

    fn alloc_clear_slot(&mut self) -> u32 {
        if let Some(idx) = self
            .shared
            .graphics_arena
            .clear_pool
            .alloc_local(CP_WORKER_ID)
        {
            return idx;
        }
        if self.state.cp_dirty_count > 0 {
            self.flush_pending_rast();
        }
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = self
                .shared
                .graphics_arena
                .clear_pool
                .alloc_local(CP_WORKER_ID)
            {
                return idx;
            }
            if stalls == 0 || (stalls & 63) == 0 {
                self.shared.scheduler.wake_all();
            }
            stalls = stalls.wrapping_add(1);
            if stalls < 64 {
                core::hint::spin_loop();
            } else if stalls < 512 {
                thread::yield_now();
            } else if !self.shared.graphics_arena.run_one_supertile(CP_WORKER_ID) {
                thread::yield_now();
            }
        }
    }

    fn try_in_band_clear_attachments(&mut self, p: &CmdClearAttachmentsPayload) -> bool {
        let has_pending_work = self.state.gpu_work_dirty
            || self.state.cp_dirty_count > 0
            || self.state.cp_published_since_wake > 0
            || self.shared.graphics_arena.screen_cache.has_dirty();
        if !has_pending_work {
            return false;
        }
        if self.state.active_view_mask != 0 || self.state.active_fb_layers != 1 {
            return false;
        }
        let att_n = (p.attachment_count as usize).min(p.attachments.len());
        let rect_n = (p.rect_count as usize).min(p.rects.len());
        if att_n == 0 || rect_n == 0 {
            return true;
        }
        // Verify every (rect, attachment) pair is single-layer 1x non-aliased and cache-supported.
        for ri in 0..rect_n {
            if p.rect_layers[ri][0] != 0 || p.rect_layers[ri][1].max(1) != 1 {
                return false;
            }
        }
        for ai in 0..att_n {
            let entry = &p.attachments[ai];
            let do_c = (entry.aspect_mask & sys::VK_IMAGE_ASPECT_COLOR_BIT) != 0;
            let do_ds = (entry.aspect_mask
                & (sys::VK_IMAGE_ASPECT_DEPTH_BIT | sys::VK_IMAGE_ASPECT_STENCIL_BIT))
                != 0;
            if do_c {
                let loc = entry.color_attachment as usize;
                if loc < self.state.active_color_count {
                    let att = &self.state.active_colors[loc];
                    if !att.ptr.is_null() {
                        if att.samples > 1
                            || loc >= crate::graphics::MAX_CACHED_COLOR_SLOTS
                            || crate::rop::cached_color_tile_layout(att.format, 1).is_none()
                            || self.shared.graphics_arena.subpass_dirty.has_tracked_ptr(att.ptr)
                        {
                            return false;
                        }
                        let aliased = (0..self.state.active_color_count)
                            .any(|j| j != loc && self.state.active_colors[j].ptr == att.ptr)
                            || self.state.active_depth.ptr == att.ptr;
                        if aliased {
                            return false;
                        }
                    }
                }
            }
            if do_ds && !self.state.active_depth.ptr.is_null() {
                let att = &self.state.active_depth;
                if att.samples > 1
                    || crate::depth_stencil::cached_depth_tile_layout(att.format, 1).is_none()
                {
                    return false;
                }
                let d_aliased = (0..self.state.active_color_count)
                    .any(|j| self.state.active_colors[j].ptr == att.ptr);
                if d_aliased {
                    return false;
                }
            }
        }

        let st_px = self.shared.graphics_arena.st_size.px();
        let st_shift = self.shared.graphics_arena.st_size.px_shift();
        let st_grid = self.shared.graphics_arena.st_size.grid_dim() as i32;

        for ri in 0..rect_n {
            let r = p.rects[ri];
            let rect = PixelRect {
                min_x: r[0],
                min_y: r[1],
                max_x: r[0].saturating_add(r[2].max(0)),
                max_y: r[1].saturating_add(r[3].max(0)),
            }
            .intersect(self.state.render_area);
            if rect.is_empty() {
                continue;
            }
            for ai in 0..att_n {
                let entry = &p.attachments[ai];
                if (entry.aspect_mask & sys::VK_IMAGE_ASPECT_COLOR_BIT) != 0 {
                    let loc = entry.color_attachment as usize;
                    if loc < self.state.active_color_count {
                        let att = self.state.active_colors[loc];
                        if !att.ptr.is_null() {
                            let bounds = rect.intersect(PixelRect {
                                min_x: 0,
                                min_y: 0,
                                max_x: att.width as i32,
                                max_y: att.height as i32,
                            });
                            if !bounds.is_empty() {
                                let stx0 = (bounds.min_x >> st_shift).clamp(0, st_grid);
                                let sty0 = (bounds.min_y >> st_shift).clamp(0, st_grid);
                                let stx1 = ((bounds.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid);
                                let sty1 = ((bounds.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid);
                                let n_st = ((stx1 - stx0).max(0) as u32) * ((sty1 - sty0).max(0) as u32);
                                if n_st > 0 {
                                    let slot = self.alloc_clear_slot();
                                    unsafe {
                                        let c = self.shared.graphics_arena.clear_pool.get_mut(slot);
                                        c.rect = bounds;
                                        c.att = att;
                                        c.aspect_mask = sys::VK_IMAGE_ASPECT_COLOR_BIT;
                                        c.color_slot = loc as u8;
                                        c.clear_color = entry.clear_color;
                                        c.refcount.store(n_st, Ordering::Release);
                                    }
                                    for sty in sty0..sty1 {
                                        for stx in stx0..stx1 {
                                            let st_idx = morton_st_idx(stx as u32, sty as u32);
                                            self.append_to_supertile(
                                                st_idx,
                                                crate::graphics::IN_BAND_CLEAR_TRI_IDX,
                                                slot,
                                            );
                                        }
                                    }
                                    self.state.gpu_work_dirty = true;
                                }
                            }
                        }
                    }
                }
                let ds_mask = entry.aspect_mask
                    & (sys::VK_IMAGE_ASPECT_DEPTH_BIT | sys::VK_IMAGE_ASPECT_STENCIL_BIT);
                if ds_mask != 0 && !self.state.active_depth.ptr.is_null() {
                    let att = self.state.active_depth;
                    let bounds = rect.intersect(PixelRect {
                        min_x: 0,
                        min_y: 0,
                        max_x: att.width as i32,
                        max_y: att.height as i32,
                    });
                    if !bounds.is_empty() {
                        let stx0 = (bounds.min_x >> st_shift).clamp(0, st_grid);
                        let sty0 = (bounds.min_y >> st_shift).clamp(0, st_grid);
                        let stx1 = ((bounds.max_x + (st_px - 1)) >> st_shift).clamp(0, st_grid);
                        let sty1 = ((bounds.max_y + (st_px - 1)) >> st_shift).clamp(0, st_grid);
                        let n_st = ((stx1 - stx0).max(0) as u32) * ((sty1 - sty0).max(0) as u32);
                        if n_st > 0 {
                            let slot = self.alloc_clear_slot();
                            unsafe {
                                let c = self.shared.graphics_arena.clear_pool.get_mut(slot);
                                c.rect = bounds;
                                c.att = att;
                                c.aspect_mask = ds_mask;
                                c.clear_depth = entry.clear_depth;
                                c.clear_stencil = (entry.clear_stencil & 0xFF) as u8;
                                c.refcount.store(n_st, Ordering::Release);
                            }
                            for sty in sty0..sty1 {
                                for stx in stx0..stx1 {
                                    let st_idx = morton_st_idx(stx as u32, sty as u32);
                                    self.append_to_supertile(
                                        st_idx,
                                        crate::graphics::IN_BAND_CLEAR_TRI_IDX,
                                        slot,
                                    );
                                }
                            }
                            self.state.gpu_work_dirty = true;
                        }
                    }
                }
            }
        }
        true
    }

    fn clear_attachments(&mut self, p: CmdClearAttachmentsPayload) {
        if self.try_in_band_clear_attachments(&p) {
            return;
        }
        self.flush_and_wait_idle();
        let att_n = (p.attachment_count as usize).min(p.attachments.len());
        let rect_n = (p.rect_count as usize).min(p.rects.len());
        for ri in 0..rect_n {
            let r = p.rects[ri];
            let rect = PixelRect {
                min_x: r[0],
                min_y: r[1],
                max_x: r[0].saturating_add(r[2].max(0)),
                max_y: r[1].saturating_add(r[3].max(0)),
            }
            .intersect(self.state.render_area);
            if rect.is_empty() {
                continue;
            }
            let vm = self.state.active_view_mask;
            let base_layer = if vm != 0 { 0 } else { p.rect_layers[ri][0] };
            let layer_cnt = if vm != 0 {
                self.state.active_fb_layers.max(1)
            } else {
                p.rect_layers[ri][1].max(1)
            };
            let is_single_layer0 =
                vm == 0 && self.state.active_fb_layers == 1 && base_layer == 0 && layer_cnt == 1;
            for ai in 0..att_n {
                let entry = &p.attachments[ai];
                if (entry.aspect_mask & sys::VK_IMAGE_ASPECT_COLOR_BIT) != 0 {
                    let loc = entry.color_attachment as usize;
                    if loc < self.state.active_color_count {
                        let att = &self.state.active_colors[loc];
                        self.shared
                            .graphics_arena
                            .subpass_dirty
                            .invalidate_ptr(att.ptr);
                        let c0_aliased = loc == 0
                            && !att.ptr.is_null()
                            && ((1..self.state.active_color_count)
                                .any(|j| self.state.active_colors[j].ptr == att.ptr)
                                || self.state.active_depth.ptr == att.ptr);
                        let deferred = is_single_layer0
                            && loc == 0
                            && !c0_aliased
                            && unsafe {
                                self.shared.graphics_arena.fast_clear.try_arm_color(
                                    att,
                                    rect,
                                    entry.clear_color,
                                )
                            };
                        if !deferred {
                            if loc == 0
                                && base_layer == 0
                                && self.shared.graphics_arena.fast_clear.color.is_active()
                            {
                                unsafe {
                                    self.shared.graphics_arena.fast_clear.color.resolve();
                                }
                            }
                            if loc == 0 && is_single_layer0 && att.samples > 1 {
                                let tile_aligned = (rect.min_x & 7) == 0
                                    && (rect.min_y & 7) == 0
                                    && ((rect.max_x & 7) == 0 || rect.max_x >= att.width as i32)
                                    && ((rect.max_y & 7) == 0 || rect.max_y >= att.height as i32);
                                if !tile_aligned && self.state.active_color0_discard_on_end {
                                    unsafe {
                                        replicate_packed_tiles_msaa4(
                                            att,
                                            rect,
                                            &self.shared.graphics_arena.color_packed,
                                        );
                                    }
                                }
                                self.shared.graphics_arena.color_packed.reset_area(
                                    rect,
                                    if tile_aligned { u64::MAX } else { 0 },
                                );
                            }
                            let end_layer = base_layer
                                .saturating_add(layer_cnt)
                                .min(self.state.active_fb_layers.max(1));
                            let bounds = rect.intersect(PixelRect {
                                min_x: 0,
                                min_y: 0,
                                max_x: att.width as i32,
                                max_y: att.height as i32,
                            });
                            if !bounds.is_empty() {
                                for l in base_layer..end_layer {
                                    if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                                        continue;
                                    }
                                    let layer_att = offset_attachment_layer(att, l);
                                    self.dispatch_parallel_transfer(
                                        TransferTask::ClearColor {
                                            att: layer_att,
                                            area: bounds,
                                            rgba: entry.clear_color,
                                        },
                                        bounds,
                                    );
                                }
                            }
                        } else if loc == 0 && att.samples > 1 {
                            self.shared
                                .graphics_arena
                                .color_packed
                                .reset_area(rect, u64::MAX);
                        }
                    }
                }
                let do_d = (entry.aspect_mask & sys::VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
                let do_s = (entry.aspect_mask & sys::VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
                if (do_d || do_s) && !self.state.active_depth.ptr.is_null() {
                    let d_ptr = self.state.active_depth.ptr;
                    if do_s {
                        self.shared
                            .graphics_arena
                            .stencil_dirty
                            .invalidate_ptr(d_ptr);
                    }
                    let d_aliased = (0..self.state.active_color_count)
                        .any(|j| self.state.active_colors[j].ptr == d_ptr);
                    let deferred = is_single_layer0
                        && !d_aliased
                        && unsafe {
                            self.shared.graphics_arena.fast_clear.try_arm_depth(
                                &self.state.active_depth,
                                rect,
                                do_d,
                                entry.clear_depth,
                                do_s,
                                entry.clear_stencil,
                            )
                        };
                    if !deferred {
                        if base_layer == 0
                            && self.shared.graphics_arena.fast_clear.depth.is_active()
                        {
                            unsafe {
                                self.shared.graphics_arena.fast_clear.depth.resolve();
                            }
                        }
                        if is_single_layer0 && self.state.active_depth.samples > 1 {
                            let full_aspects = (!format_has_depth(self.state.active_depth.format)
                                || do_d)
                                && (!format_has_stencil(self.state.active_depth.format) || do_s);
                            let tile_aligned = full_aspects
                                && (rect.min_x & 7) == 0
                                && (rect.min_y & 7) == 0
                                && ((rect.max_x & 7) == 0
                                    || rect.max_x >= self.state.active_depth.width as i32)
                                && ((rect.max_y & 7) == 0
                                    || rect.max_y >= self.state.active_depth.height as i32);
                            if !tile_aligned && self.state.active_depth_discard_on_end {
                                unsafe {
                                    replicate_packed_tiles_msaa4(
                                        &self.state.active_depth,
                                        rect,
                                        &self.shared.graphics_arena.depth_packed,
                                    );
                                }
                            }
                            self.shared.graphics_arena.depth_packed.reset_area(
                                rect,
                                if tile_aligned { u64::MAX } else { 0 },
                            );
                        }
                        let end_layer = base_layer
                            .saturating_add(layer_cnt)
                            .min(self.state.active_fb_layers.max(1));
                        let bounds = rect.intersect(PixelRect {
                            min_x: 0,
                            min_y: 0,
                            max_x: self.state.active_depth.width as i32,
                            max_y: self.state.active_depth.height as i32,
                        });
                        if !bounds.is_empty() {
                            for l in base_layer..end_layer {
                                if vm != 0 && (vm & (1u32.checked_shl(l).unwrap_or(0))) == 0 {
                                    continue;
                                }
                                let layer_att = offset_attachment_layer(&self.state.active_depth, l);
                                self.dispatch_parallel_transfer(
                                    TransferTask::ClearDepthStencil {
                                        att: layer_att,
                                        area: bounds,
                                        clear_depth: do_d,
                                        depth: entry.clear_depth,
                                        clear_stencil: do_s,
                                        stencil: entry.clear_stencil,
                                    },
                                    bounds,
                                );
                            }
                        }
                    } else if self.state.active_depth.samples > 1 {
                        self.shared
                            .graphics_arena
                            .depth_packed
                            .reset_area(rect, u64::MAX);
                    }
                    if do_d {
                        // Reset Hi-Z conservatively to [0, 1] for partial-tile clears so no
                        // untouched neighbor pixels in a shared 8x8 tile can ever false-reject!
                        let tile_aligned = (rect.min_x & 7) == 0
                            && (rect.min_y & 7) == 0
                            && ((rect.max_x & 7) == 0
                                || rect.max_x >= self.state.active_depth.width as i32)
                            && ((rect.max_y & 7) == 0
                                || rect.max_y >= self.state.active_depth.height as i32);
                        if tile_aligned {
                            self.shared.graphics_arena.hiz.reset_area(
                                rect,
                                entry.clear_depth,
                                entry.clear_depth,
                            );
                        } else {
                            self.shared.graphics_arena.hiz.reset_area(rect, 0.0, 1.0);
                        }
                    }
                }
            }
        }
    }

    /// Execute `vkCmdPushDescriptorSet{,2}` / `vkCmdPushDescriptorSetWithTemplate{,2}` token.
    fn execute_push_descriptor_set(&mut self, packet: TokenPacket<'_>) {
        let Some(hdr) = (unsafe { packet.read_pod::<CmdPushDescriptorSetHeader>() }) else {
            return;
        };
        let set_idx = hdr.set as usize;
        if set_idx >= MAX_DESCRIPTOR_SETS {
            return;
        }
        let hdr_sz = core::mem::size_of::<CmdPushDescriptorSetHeader>();
        let entry_sz = core::mem::size_of::<PushDescriptorWriteEntry>();
        let n_entries = hdr.entry_count as usize;
        let entries_end = hdr_sz.saturating_add(n_entries.saturating_mul(entry_sz));
        if packet.payload.len() < entries_end {
            return;
        }
        if hdr.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32 {
            self.state.gfx_state_dirty = true;
        }

        // Check if any entry writes inline UBO bytes; flush in-flight async draws before mutating slab.
        let mut has_inline = false;
        for i in 0..n_entries {
            let e = unsafe {
                core::ptr::read_unaligned(
                    packet.payload.as_ptr().add(hdr_sz + i * entry_sz)
                        as *const PushDescriptorWriteEntry,
                )
            };
            if e.kind == 3 {
                has_inline = true;
                break;
            }
        }
        if has_inline && self.state.gpu_work_dirty {
            self.flush_and_wait_idle();
        }

        let dsl_opt = if hdr.layout != 0 {
            self.shared
                .pools
                .retained_push_layouts
                .lock()
                .unwrap()
                .get(&hdr.layout)
                .cloned()
        } else {
            None
        };

        let is_gfx = hdr.bind_point == sys::VK_PIPELINE_BIND_POINT_GRAPHICS as u32;
        let layout_changed = {
            let (push_layouts, push_mask) = if is_gfx {
                (&self.state.push_desc_layout_gfx, self.state.push_desc_mask_gfx)
            } else {
                (&self.state.push_desc_layout_comp, self.state.push_desc_mask_comp)
            };
            let set_bit = 1u8 << set_idx;
            (push_mask & set_bit) == 0 || push_layouts[set_idx] != hdr.layout
        };
        if !has_inline
            && layout_changed
            && dsl_opt.as_ref().is_some_and(|d| d.inline_mask != 0)
            && self.state.gpu_work_dirty
        {
            self.flush_and_wait_idle();
        }
        let (push_sets, push_layouts, push_mask, push_inline) = if is_gfx {
            (
                &mut self.state.push_desc_gfx,
                &mut self.state.push_desc_layout_gfx,
                &mut self.state.push_desc_mask_gfx,
                &mut self.state.push_inline_gfx,
            )
        } else {
            (
                &mut self.state.push_desc_comp,
                &mut self.state.push_desc_layout_comp,
                &mut self.state.push_desc_mask_comp,
                &mut self.state.push_inline_comp,
            )
        };

        let set_bit = 1u8 << set_idx;
        let ds = &mut push_sets[set_idx];
        let slab_ptr = push_inline[set_idx].as_mut_ptr();
        if (*push_mask & set_bit) == 0 || push_layouts[set_idx] != hdr.layout {
            *ds = DescriptorSetState::default();
            push_layouts[set_idx] = hdr.layout;
            *push_mask |= set_bit;
            if let Some(ref dsl) = dsl_opt {
                ds.dynamic_bindings = dsl.dynamic_bindings;
                ds.dynamic_count = dsl.dynamic_count as u8;
                ds.sparse_bindings = dsl.sparse_bindings;
                ds.sparse_count = dsl.sparse_count;
                ds.ext_bindings = dsl.ext_bindings.clone();
                ds.total_slots = dsl.total_slots;
                if (dsl.total_slots as usize) > MAX_BINDINGS_PER_SET {
                    ds.ext = Some(Arc::new(DescriptorSetExtStorage::new(dsl.total_slots as usize)));
                }
                ds.inline_offsets = dsl.inline_offsets;
                ds.inline_sizes = dsl.inline_sizes;
                ds.inline_mask = dsl.inline_mask;
                if let Some(ref ext_imm) = dsl.ext_immutable_samplers {
                    for &(slot, imm) in ext_imm.iter() {
                        ds.write_immutable_sampler(slot as usize, imm);
                    }
                } else {
                    for b in 0..MAX_BINDINGS_PER_SET {
                        if let Some(imm) = dsl.immutable_samplers[b] {
                            ds.write_immutable_sampler(b, imm);
                        }
                    }
                }
                for b in 0..MAX_BINDINGS_PER_SET {
                    if (dsl.inline_mask & (1u16 << b)) != 0 {
                        let off = dsl.inline_offsets[b] as usize;
                        let sz = dsl.inline_sizes[b] as usize;
                        if off + sz <= MAX_INLINE_UBO_SLAB_BYTES {
                            let b_bind = unsafe {
                                core::ptr::write_bytes(slab_ptr.add(off), 0, sz);
                                DescriptorBufferBinding {
                                    ptr: slab_ptr.add(off),
                                    size: sz as u64,
                                }
                            };
                            ds.write_buffer(b, b_bind, sz as u64, false);
                        }
                    }
                }
            }
        }

        let pools = &self.shared.pools;
        let mut inline_cursor = entries_end;
        let cap = ds.slot_capacity();

        for i in 0..n_entries {
            let e = unsafe {
                core::ptr::read_unaligned(
                    packet.payload.as_ptr().add(hdr_sz + i * entry_sz)
                        as *const PushDescriptorWriteEntry,
                )
            };
            match e.kind {
                0 => {
                    // Buffer write (lock-free via ConcurrentSlab).
                    let binding_idx = ds.map_binding(e.dst_binding, e.dst_array_elem);
                    if binding_idx >= cap {
                        continue;
                    }
                    let buf_h = GenHandle(e.handle_a);
                    if let Some(buf) = unsafe {
                        pools
                            .buffers
                            .get_ref_lockfree(buf_h.slot(), buf_h.generation())
                    } {
                        if !buf.bound_ptr.is_null() && e.offset <= buf.bound_size {
                            let avail = buf.bound_size - e.offset;
                            let whole = e.range == u64::MAX;
                            let range = if whole { avail } else { e.range.min(avail) };
                            ds.write_buffer(
                                binding_idx,
                                DescriptorBufferBinding {
                                    ptr: unsafe { buf.bound_ptr.add(e.offset as usize) },
                                    size: range,
                                },
                                avail,
                                whole,
                            );
                        }
                    }
                }
                1 => {
                    // Image / sampler write (lock-free via ConcurrentSlab).
                    let binding_idx = ds.map_binding(e.dst_binding, e.dst_array_elem);
                    if binding_idx >= cap {
                        continue;
                    }
                    let dt = e.desc_type as sys::VkDescriptorType;
                    let wants_img = dt != sys::VK_DESCRIPTOR_TYPE_SAMPLER;
                    let wants_samp = dt == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                        || dt == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    if wants_img && e.handle_a != 0 {
                        let vh = GenHandle(e.handle_a);
                        if let Some(view) = unsafe {
                            pools
                                .image_views
                                .get_ref_lockfree(vh.slot(), vh.generation())
                        } {
                            if let Some(ref binding) = view.cached_desc_binding {
                                ds.write_image_ref(binding_idx, binding);
                            } else {
                                let imgs = pools.images.lock().unwrap();
                                if let Some(img) =
                                    imgs.get(view.image.slot(), view.image.generation())
                                {
                                    let b = img.to_descriptor_binding(view);
                                    ds.write_image_ref(binding_idx, &b);
                                }
                            }
                        }
                    }
                    if wants_samp && e.handle_b != 0 {
                        let sh = GenHandle(e.handle_b);
                        if let Some(samp) = unsafe {
                            pools.samplers.get_ref_lockfree(sh.slot(), sh.generation())
                        } {
                            ds.write_sampler_ref(binding_idx, &samp.0);
                        }
                    }
                }
                2 => {
                    // Texel buffer view write (lock-free via ConcurrentSlab).
                    let binding_idx = ds.map_binding(e.dst_binding, e.dst_array_elem);
                    if binding_idx >= cap {
                        continue;
                    }
                    let bvh = GenHandle(e.handle_a);
                    if let Some(bv) = unsafe {
                        pools
                            .buffer_views
                            .get_ref_lockfree(bvh.slot(), bvh.generation())
                    } {
                        if let Some(ref binding) = bv.cached_desc_binding {
                            ds.write_image_ref(binding_idx, binding);
                        } else if let Some(buf) = unsafe {
                            pools
                                .buffers
                                .get_ref_lockfree(bv.buffer.slot(), bv.buffer.generation())
                        } {
                            let b = bv.to_descriptor_binding(buf);
                            ds.write_image_ref(binding_idx, &b);
                        }
                    }
                }
                3 => {
                    // Inline uniform block write: `dst_array_elem` = byte offset, `range` = byte len.
                    let byte_len = e.range as usize;
                    let src_end = inline_cursor.saturating_add(byte_len);
                    let src_slice = if src_end <= packet.payload.len() {
                        &packet.payload[inline_cursor..src_end]
                    } else {
                        &[]
                    };
                    inline_cursor = src_end;
                    let binding_idx = ds.map_binding(e.dst_binding, 0);
                    if binding_idx < MAX_BINDINGS_PER_SET
                        && (ds.inline_mask & (1u16 << binding_idx)) != 0
                        && !ds.buffers[binding_idx].ptr.is_null()
                    {
                        let byte_off = e.dst_array_elem as usize;
                        let max_sz = ds.inline_sizes[binding_idx] as usize;
                        if byte_off < max_sz {
                            let copy_n = src_slice.len().min(max_sz - byte_off);
                            if copy_n > 0 {
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        src_slice.as_ptr(),
                                        ds.buffers[binding_idx].ptr.add(byte_off),
                                        copy_n,
                                    );
                                }
                            }
                        }
                    }
                }
                4 => {
                    // Acceleration structure write
                    let binding_idx = ds.map_binding(e.dst_binding, e.dst_array_elem);
                    if binding_idx >= cap {
                        continue;
                    }
                    let ash = GenHandle(e.handle_a);
                    let accel_structs = pools.accel_structs.lock().unwrap();
                    if let Some(a) = accel_structs.get(ash.slot(), ash.generation()) {
                        let (a_ptr, a_size) = unsafe { resolve_as_ptr_size_lockfree(pools, a) };
                        ds.write_buffer(
                            binding_idx,
                            DescriptorBufferBinding {
                                ptr: a_ptr,
                                size: a_size,
                            },
                            a_size,
                            false,
                        );
                    } else {
                        ds.write_buffer(binding_idx, DescriptorBufferBinding::default(), 0, false);
                    }
                }
                _ => {}
            }
        }
    }

    /// Populate `out` in-place from bound descriptor sets (and/or pushed descriptor sets) + dynamic
    /// buffer offsets (zero stack copies of the ~41 KiB `DescriptorTable`, and skips zeroing sets
    /// that were already empty via `populated_mask`!).
    #[allow(clippy::too_many_arguments)]
    fn populate_descriptor_table(
        &self,
        bound_sets: &[GenHandle; MAX_DESCRIPTOR_SETS],
        dyn_offsets: &[[u32; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
        push_mask: u8,
        push_sets: &[DescriptorSetState; MAX_DESCRIPTOR_SETS],
        out: &mut DescriptorTable,
        pop_buf: &mut [u16; MAX_DESCRIPTOR_SETS],
        pop_img: &mut [u16; MAX_DESCRIPTOR_SETS],
        pop_samp: &mut [u16; MAX_DESCRIPTOR_SETS],
        ext_refs: &mut [Option<Arc<DescriptorSetExtStorage>>; MAX_DESCRIPTOR_SETS],
        inline_refs: &mut [Option<Arc<[u8; MAX_INLINE_UBO_SLAB_BYTES]>>; MAX_DESCRIPTOR_SETS],
    ) {
        for set_idx in 0..MAX_DESCRIPTOR_SETS {
            let old_bm = pop_buf[set_idx];
            let old_im = pop_img[set_idx];
            let old_sm = pop_samp[set_idx];
            let is_pushed = (push_mask & (1u8 << set_idx)) != 0;
            let ds_opt: Option<&DescriptorSetState> = if is_pushed {
                Some(&push_sets[set_idx])
            } else {
                let h = bound_sets[set_idx];
                if h.matches_kind(HandleKind::DescriptorSet) {
                    unsafe {
                        self.shared
                            .pools
                            .desc_sets
                            .get_ref_lockfree(h.slot(), h.generation())
                    }
                } else {
                    None
                }
            };
            if let Some(ds) = ds_opt {
                let bm = ds.buffers_mask;
                let mut m = bm;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out.buffers[set_idx][b] = ds.buffers[b];
                }
                let mut stale_b = old_bm & !bm;
                while stale_b != 0 {
                    let b = stale_b.trailing_zeros() as usize;
                    stale_b &= stale_b - 1;
                    out.buffers[set_idx][b] = DescriptorBufferBinding::default();
                }
                pop_buf[set_idx] = bm;

                let im = ds.images_mask;
                let mut m = im;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out.images[set_idx][b] = ds.images[b];
                }
                let mut stale_i = old_im & !im;
                while stale_i != 0 {
                    let b = stale_i.trailing_zeros() as usize;
                    stale_i &= stale_i - 1;
                    out.images[set_idx][b] = DescriptorImageBinding::default();
                }
                pop_img[set_idx] = im;

                let sm = ds.samplers_mask;
                let mut m = sm;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out.samplers[set_idx][b] = ds.samplers[b];
                }
                let mut stale_s = old_sm & !sm;
                while stale_s != 0 {
                    let b = stale_s.trailing_zeros() as usize;
                    stale_s &= stale_s - 1;
                    out.samplers[set_idx][b] = DescriptorSamplerBinding::default();
                }
                pop_samp[set_idx] = sm;

                let dyn_cnt = if is_pushed {
                    0usize
                } else {
                    (ds.dynamic_count as usize).min(MAX_BINDINGS_PER_SET)
                };
                if let Some(ref ext_arc) = ds.ext {
                    let mut any_nz_dyn = false;
                    for k in 0..dyn_cnt {
                        if dyn_offsets[set_idx][k] != 0 {
                            any_nz_dyn = true;
                            break;
                        }
                    }
                    let snap_arc = if any_nz_dyn && ext_arc.buffers.len() != 0 {
                        let own = ext_arc.with_own_buffers();
                        for k in 0..dyn_cnt {
                            let dyn_off = dyn_offsets[set_idx][k] as u64;
                            if dyn_off == 0 {
                                continue;
                            }
                            let b = ds.dynamic_bindings[k] as usize;
                            if let Some(mut binding) = own.buffers.get(b) {
                                if !binding.ptr.is_null() {
                                    let avail = own.buffer_avail_sizes.get(b).unwrap_or(0);
                                    if dyn_off < avail {
                                        binding.ptr = unsafe { binding.ptr.add(dyn_off as usize) };
                                        let rem = avail - dyn_off;
                                        binding.size = if own.buffer_whole_size.get(b) == Some(true) {
                                            rem
                                        } else {
                                            binding.size.min(rem)
                                        };
                                    } else {
                                        binding.ptr = core::ptr::null_mut();
                                        binding.size = 0;
                                    }
                                }
                                own.buffers.set(b, binding);
                                if b < MAX_BINDINGS_PER_SET {
                                    out.buffers[set_idx][b] = binding;
                                }
                            }
                        }
                        Arc::new(own)
                    } else {
                        Arc::clone(ext_arc)
                    };
                    out.set_ext[set_idx] = DescriptorSetExt {
                        buffers_ptr: snap_arc.buffers.as_ptr(),
                        images_ptr: snap_arc.images.as_ptr(),
                        samplers_ptr: snap_arc.samplers.as_ptr(),
                        buffers_len: snap_arc.buffers.len() as u32,
                        images_len: snap_arc.images.len() as u32,
                        samplers_len: snap_arc.samplers.len() as u32,
                        _pad: 0,
                    };
                    ext_refs[set_idx] = Some(snap_arc);
                } else {
                    if dyn_cnt > 0 {
                        for k in 0..dyn_cnt {
                            let dyn_off = dyn_offsets[set_idx][k] as u64;
                            if dyn_off == 0 {
                                continue;
                            }
                            let b = ds.dynamic_bindings[k] as usize;
                            if b < MAX_BINDINGS_PER_SET {
                                let binding = &mut out.buffers[set_idx][b];
                                if !binding.ptr.is_null() {
                                    let avail = ds.buffer_avail_sizes[b];
                                    if dyn_off < avail {
                                        binding.ptr = unsafe { binding.ptr.add(dyn_off as usize) };
                                        let rem = avail - dyn_off;
                                        binding.size = if ds.buffer_whole_size[b] {
                                            rem
                                        } else {
                                            binding.size.min(rem)
                                        };
                                    } else {
                                        binding.ptr = core::ptr::null_mut();
                                        binding.size = 0;
                                    }
                                }
                            }
                        }
                    }
                    if ext_refs[set_idx].is_some() {
                        ext_refs[set_idx] = None;
                        out.set_ext[set_idx] = DescriptorSetExt::default();
                    }
                }
                if ds.inline_ubo.is_some() || inline_refs[set_idx].is_some() {
                    inline_refs[set_idx] = ds.inline_ubo.clone();
                }
                continue;
            }
            let mut stale_b = old_bm;
            while stale_b != 0 {
                let b = stale_b.trailing_zeros() as usize;
                stale_b &= stale_b - 1;
                out.buffers[set_idx][b] = DescriptorBufferBinding::default();
            }
            let mut stale_i = old_im;
            while stale_i != 0 {
                let b = stale_i.trailing_zeros() as usize;
                stale_i &= stale_i - 1;
                out.images[set_idx][b] = DescriptorImageBinding::default();
            }
            let mut stale_s = old_sm;
            while stale_s != 0 {
                let b = stale_s.trailing_zeros() as usize;
                stale_s &= stale_s - 1;
                out.samplers[set_idx][b] = DescriptorSamplerBinding::default();
            }
            pop_buf[set_idx] = 0;
            pop_img[set_idx] = 0;
            pop_samp[set_idx] = 0;
            if ext_refs[set_idx].is_some() {
                ext_refs[set_idx] = None;
                out.set_ext[set_idx] = DescriptorSetExt::default();
            }
            if inline_refs[set_idx].is_some() {
                inline_refs[set_idx] = None;
            }
        }
    }

    #[inline(always)]
    fn resolve_vertex_input<'a>(
        &'a self,
        pipe: &'a GraphicsPipelineState,
        scratch: &'a mut core::mem::MaybeUninit<[Option<VertexBindingDesc>; 16]>,
    ) -> (
        &'a [Option<VertexBindingDesc>; 16],
        &'a [Option<VertexAttrDesc>; 16],
        usize,
    ) {
        let dm = pipe.dynamic_state_mask;
        if (dm & (DYN_VERTEX_INPUT_EXT | DYN_VERTEX_INPUT_BINDING_STRIDE)) == 0 {
            return (
                &pipe.vertex_bindings,
                &pipe.vertex_attrs,
                pipe.vertex_attr_count,
            );
        }
        let (base_bindings, attrs, attr_count) = if (dm & DYN_VERTEX_INPUT_EXT) != 0 {
            (
                &self.state.dynamic_vertex_bindings,
                &self.state.dynamic_vertex_attrs,
                self.state.dynamic_vertex_attr_count,
            )
        } else {
            (
                &pipe.vertex_bindings,
                &pipe.vertex_attrs,
                pipe.vertex_attr_count,
            )
        };
        if (dm & DYN_VERTEX_INPUT_BINDING_STRIDE) == 0 {
            return (base_bindings, attrs, attr_count);
        }
        let bindings = scratch.write(*base_bindings);
        for slot in 0..16 {
            if let (Some(ref mut b), Some(st)) =
                (&mut bindings[slot], self.state.dynamic_vb_strides[slot])
            {
                b.stride = st;
            }
        }
        (bindings, attrs, attr_count)
    }

    #[inline]
    fn flush_and_wait_idle(&mut self) {
        if !self.state.gpu_work_dirty
            && self.state.cp_dirty_count == 0
            && self.state.cp_published_since_wake == 0
            && !self.shared.graphics_arena.screen_cache.has_dirty()
            && !self.shared.graphics_arena.fast_clear.color.is_active()
            && !self.shared.graphics_arena.fast_clear.depth.is_active()
        {
            return;
        }
        self.flush_pending_rast();
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        self.shared.wait_all_work_idle();
        if let Some(t0) = prof_t0 {
            crate::stats::PROF
                .cp_wait_barrier_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .cp_wait_barrier_calls
                .fetch_add(1, Ordering::Relaxed);
        }
        self.flush_screen_tile_caches(ScreenCacheFlushOpts::default());
        self.state.active_color0_direct_resolve_ok = false;
        unsafe {
            self.shared.graphics_arena.fast_clear.resolve_all();
        }
        self.state.gpu_work_dirty = false;
        self.state.async_mem_write_dirty = false;
    }

    fn end_render_pass_or_rendering(&mut self) {
        self.invalidate_gfx_state_slot();
        let has_color0_resolve = self.state.active_color_count > 0
            && !self.state.active_color_resolves[0].ptr.is_null();
        let has_resolves = (0..self.state.active_color_count)
            .any(|i| !self.state.active_color_resolves[i].ptr.is_null())
            || !self.state.active_depth_resolve.ptr.is_null()
            || !self.state.active_stencil_resolve.ptr.is_null();
        if self.state.gpu_work_dirty
            || self.state.cp_dirty_count > 0
            || self.state.cp_published_since_wake > 0
            || self.shared.graphics_arena.screen_cache.has_dirty()
            || self.shared.graphics_arena.fast_clear.color.is_active()
            || self.shared.graphics_arena.fast_clear.depth.is_active()
            || has_resolves
        {
            self.flush_pending_rast();
            self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
            let prof_t0 = if crate::stats::profile_enabled() {
                Some(Instant::now())
            } else {
                None
            };
            self.shared.wait_all_work_idle();
            if let Some(t0) = prof_t0 {
                crate::stats::PROF
                    .cp_wait_end_rp_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .cp_wait_end_rp_calls
                    .fetch_add(1, Ordering::Relaxed);
            }
            let prof_post_t0 = if crate::stats::profile_enabled() {
                if self.state.active_color_count > 0 && self.state.active_colors[0].samples > 1 {
                    crate::stats::PROF.rp_msaa4.fetch_add(1, Ordering::Relaxed);
                }
                if has_resolves {
                    crate::stats::PROF.rp_resolve.fetch_add(1, Ordering::Relaxed);
                }
                Some(Instant::now())
            } else {
                None
            };
            let direct_resolve_c0 = self.state.active_color0_direct_resolve_ok
                && self.shared.graphics_arena.screen_cache.is_enabled()
                && !self.shared.graphics_arena.screen_cache.had_overflow()
                && self.shared.graphics_arena.fast_clear.color.is_active();
            if direct_resolve_c0 && prof_post_t0.is_some() {
                crate::stats::PROF.rp_direct_resolve.fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "workload-hist")]
            if direct_resolve_c0 && self.state.active_color_count > 0 {
                let c0 = &self.state.active_colors[0];
                let bounds = self.state.render_area.intersect(PixelRect {
                    min_x: 0,
                    min_y: 0,
                    max_x: c0.width as i32,
                    max_y: c0.height as i32,
                });
                let px = ((bounds.max_x - bounds.min_x).max(0) as u64)
                    * ((bounds.max_y - bounds.min_y).max(0) as u64);
                vrooom_jit::hist::record_fb_op(
                    vrooom_jit::hist::FbOpKind::ResolveColor,
                    vrooom_jit::hist::FbPath::DirectResolveCache,
                    c0.format,
                    c0.samples.max(1),
                    0,
                    self.state.active_has_uncached_rt,
                    true,
                    1,
                    px,
                );
            }
            let flush_opts = ScreenCacheFlushOpts {
                discard_color0: self.state.active_color0_discard_on_end
                    && !direct_resolve_c0
                    && !has_color0_resolve,
                color0_ptr: if self.state.active_color_count > 0 {
                    self.state.active_colors[0].ptr
                } else {
                    core::ptr::null_mut()
                },
                discard_depth: self.state.active_depth_discard_on_end
                    && self.state.active_depth_resolve.ptr.is_null()
                    && self.state.active_stencil_resolve.ptr.is_null(),
                depth_ptr: self.state.active_depth.ptr,
                direct_resolve_color0: direct_resolve_c0,
                resolve_color0_dst: if direct_resolve_c0 {
                    self.state.active_color_resolves[0]
                } else {
                    ActiveAttachment::default()
                },
                resolve_area: self.state.render_area,
            };
            self.flush_screen_tile_caches(flush_opts);
            let prof_fc_t0 = if prof_post_t0.is_some() { Some(Instant::now()) } else { None };
            if direct_resolve_c0 {
                unsafe {
                    self.shared
                        .graphics_arena
                        .fast_clear
                        .color
                        .resolve_to_attachment(
                            &self.state.active_color_resolves[0],
                            self.state.render_area,
                        );
                }
            }
            let prof_res_t0 = if prof_post_t0.is_some() { Some(Instant::now()) } else { None };
            if has_resolves {
                self.resolve_active_subpass(if direct_resolve_c0 { 1 } else { 0 });
            }
            if let Some(t0) = prof_res_t0 {
                crate::stats::PROF
                    .cp_resolve_subpass_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let prof_fc2_t0 = if prof_post_t0.is_some() { Some(Instant::now()) } else { None };
            unsafe {
                if self.state.active_color0_discard_on_end {
                    self.shared.graphics_arena.fast_clear.color.discard();
                }
                if self.state.active_depth_discard_on_end {
                    self.shared.graphics_arena.fast_clear.depth.discard();
                    self.shared.graphics_arena.stencil_dirty.invalidate_all();
                }
                if let Some((area, bytes)) = self.shared.graphics_arena.fast_clear.color.pending_resolve_work() {
                    if bytes >= 256 * 1024 && self.shared.scheduler.config.worker_threads > 1 {
                        self.dispatch_parallel_transfer(
                            TransferTask::ResolveFastClear {
                                is_depth: false,
                                area,
                            },
                            area,
                        );
                        self.shared.graphics_arena.fast_clear.color.discard();
                    } else {
                        self.shared.graphics_arena.fast_clear.color.resolve();
                    }
                }
                if let Some((area, bytes)) = self.shared.graphics_arena.fast_clear.depth.pending_resolve_work() {
                    if bytes >= 256 * 1024 && self.shared.scheduler.config.worker_threads > 1 {
                        self.dispatch_parallel_transfer(
                            TransferTask::ResolveFastClear {
                                is_depth: true,
                                area,
                            },
                            area,
                        );
                        self.shared.graphics_arena.fast_clear.depth.discard();
                    } else {
                        self.shared.graphics_arena.fast_clear.depth.resolve();
                    }
                }
            }
            if let Some(t0) = prof_fc2_t0 {
                let mut ns = t0.elapsed().as_nanos() as u64;
                if let (Some(tfc), Some(tres)) = (prof_fc_t0, prof_res_t0) {
                    ns = ns.saturating_add(tres.saturating_duration_since(tfc).as_nanos() as u64);
                }
                crate::stats::PROF
                    .cp_fast_clear_res_ns
                    .fetch_add(ns, Ordering::Relaxed);
            }
            if let Some(t0) = prof_post_t0 {
                crate::stats::PROF
                    .cp_end_rp_post_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.state.gpu_work_dirty = false;
            self.state.async_mem_write_dirty = false;
        }
        self.sync_active_attachment_dmabufs(true);
        if self.state.active_has_uncached_rt {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        }
        self.state.active_colors = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolves = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_views = [GenHandle::NULL; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_resolve_modes = [sys::VK_RESOLVE_MODE_NONE; MAX_COLOR_ATTACHMENTS];
        self.state.active_color_cache_plans = [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
        self.state.active_depth_cache_disabled = false;
        self.state.active_has_uncached_rt = false;
        self.state.active_color_count = 0;
        self.state.active_depth = ActiveAttachment::default();
        self.state.active_depth_enabled = false;
        self.state.active_stencil_enabled = false;
        self.state.active_depth_resolve = ActiveAttachment::default();
        self.state.active_stencil_resolve = ActiveAttachment::default();
        self.state.active_depth_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        self.state.active_stencil_resolve_mode = sys::VK_RESOLVE_MODE_NONE;
        self.state.active_rp = None;
        self.state.active_fb = None;
        self.state.active_fb_layers = 1;
        self.state.active_view_mask = 0;
        self.state.current_view_index = 0;
        self.state.current_view_ord = 0;
        self.state.active_subpass = 0;
        self.state.subpass_sample_locations = [None; MAX_SUBPASSES];
        self.state.active_color0_discard_on_end = false;
        self.state.active_depth_discard_on_end = false;
        self.state.active_color0_direct_resolve_ok = false;
        self.state.active_subpass_inputs_use_dirty_mask = false;
    }

    #[inline]
    fn resolve_draw_sample_locations(&self, pipe: &GraphicsPipelineState) -> (SampleLocations, bool) {
        let default_locs = if pipe.rasterization_samples > 1 {
            SampleLocations::STANDARD_4X
        } else {
            SampleLocations::SINGLE_CENTER
        };
        if !pipe.sample_locations_enable {
            return (default_locs, false);
        }
        let chosen = if (pipe.dynamic_state_mask & DYN_SAMPLE_LOCATIONS_EXT) != 0 {
            self.state.dynamic_sample_locations.unwrap_or(default_locs)
        } else if let Some(sl) = pipe.static_sample_locations {
            sl
        } else if let Some(sl) =
            self.state.subpass_sample_locations[self.state.active_subpass.min(MAX_SUBPASSES - 1)]
        {
            sl
        } else {
            default_locs
        };
        (chosen, chosen != default_locs)
    }

    #[inline]
    fn alloc_tri_slot(&mut self) -> u32 {
        if let Some(idx) = self
            .shared
            .graphics_arena
            .tri_pool
            .alloc_local(CP_WORKER_ID)
        {
            return idx;
        }
        if self.state.cp_dirty_count > 0 {
            self.flush_pending_rast();
        }
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = self
                .shared
                .graphics_arena
                .tri_pool
                .alloc_local(CP_WORKER_ID)
            {
                return idx;
            }
            if stalls == 0 || (stalls & 63) == 0 {
                self.shared.scheduler.wake_all();
            }
            stalls = stalls.wrapping_add(1);
            if stalls < 64 {
                core::hint::spin_loop();
            } else if stalls < 512 {
                thread::yield_now();
            } else if !self.shared.graphics_arena.run_one_supertile(CP_WORKER_ID) {
                thread::yield_now();
            }
        }
    }

    #[inline]
    fn alloc_bin_block(&mut self) -> u32 {
        if let Some(idx) = self
            .shared
            .graphics_arena
            .st_sched
            .blocks
            .alloc_local(CP_WORKER_ID)
        {
            return idx;
        }
        if self.state.cp_dirty_count > 0 {
            self.flush_pending_rast();
        }
        self.shared.graphics_arena.flush_worker_caches(CP_WORKER_ID);
        let mut stalls = 0u32;
        loop {
            if let Some(idx) = self
                .shared
                .graphics_arena
                .st_sched
                .blocks
                .alloc_local(CP_WORKER_ID)
            {
                return idx;
            }
            if stalls == 0 || (stalls & 63) == 0 {
                self.shared.scheduler.wake_all();
            }
            stalls = stalls.wrapping_add(1);
            if stalls < 64 {
                core::hint::spin_loop();
            } else if stalls < 512 {
                thread::yield_now();
            } else if !self.shared.graphics_arena.run_one_supertile(CP_WORKER_ID) {
                thread::yield_now();
            }
        }
    }

    #[inline(always)]
    fn append_to_supertile(&mut self, st_idx: usize, tri_idx: u32, state_slot: u32) {
        let mut blk_idx = self.state.cp_open_blocks[st_idx];
        if blk_idx == NONE_IDX {
            blk_idx = self.alloc_bin_block();
            self.state.cp_open_blocks[st_idx] = blk_idx;
            let w = st_idx >> 6;
            let bit = 1u64 << (st_idx & 63);
            if (self.state.cp_dirty_bits[w] & bit) == 0 {
                self.state.cp_dirty_bits[w] |= bit;
                self.state.cp_dirty_sts[self.state.cp_dirty_count] = st_idx as u16;
                self.state.cp_dirty_count += 1;
            }
        }
        let full = unsafe {
            let blk = self.shared.graphics_arena.st_sched.blocks.get_mut(blk_idx);
            let pos = blk.len as usize;
            blk.entries[pos] = BinTriRef {
                tri_idx,
                state_slot,
            };
            blk.len = (pos + 1) as u32;
            (pos + 1) == BIN_BLOCK_TRIS
        };
        if full {
            self.state.cp_open_blocks[st_idx] = NONE_IDX;
            self.shared.graphics_arena.add_in_flight_work(1);
            self.shared
                .graphics_arena
                .st_sched
                .enqueue_block(st_idx, blk_idx);
            self.state.cp_published_since_wake += 1;
            if self.state.cp_published_since_wake >= 16
                || self.shared.scheduler.has_sleeping_workers_relaxed()
            {
                self.state.cp_published_since_wake = 0;
                self.shared.scheduler.wake_all();
            }
        }
    }

    /// Bin a surviving `TriangleSetup` into overlapping `32×32` or `64×64` super-tile `BinBlock`s.
    #[inline]
    fn submit_tri_slot(&mut self, tri_idx: u32, state_slot: usize) {
        match self.shared.graphics_arena.st_size {
            SuperTileSize::S32 => self.submit_tri_slot_sized::<32>(tri_idx, state_slot),
            SuperTileSize::S64 => self.submit_tri_slot_sized::<64>(tri_idx, state_slot),
        }
    }

    #[inline]
    fn submit_tri_slot_sized<const ST_PX: i32>(&mut self, tri_idx: u32, state_slot: usize) {
        if crate::stats::kill_stage() == crate::stats::KillStage::AfterSetup {
            self.shared
                .graphics_arena
                .tri_pool
                .free_local(CP_WORKER_ID, tri_idx);
            return;
        }
        let stats_on = crate::stats::enabled();
        let t_bin = if stats_on { Some(Instant::now()) } else { None };
        let st_shift: u32 = if ST_PX == 32 { 5 } else { 6 };
        let st_grid: i32 = 8192 / ST_PX;

        let bbox = unsafe { self.shared.graphics_arena.tri_pool.get(tri_idx).bbox };
        let stx0 = (bbox.min_x >> st_shift).clamp(0, st_grid);
        let sty0 = (bbox.min_y >> st_shift).clamp(0, st_grid);
        let stx1 = ((bbox.max_x + (ST_PX - 1)) >> st_shift).clamp(0, st_grid);
        let sty1 = ((bbox.max_y + (ST_PX - 1)) >> st_shift).clamp(0, st_grid);
        let nx = (stx1 - stx0).max(0) as u32;
        let ny = (sty1 - sty0).max(0) as u32;
        let max_refs = nx * ny;

        if max_refs == 0 {
            self.shared
                .graphics_arena
                .tri_pool
                .free_local(CP_WORKER_ID, tri_idx);
        } else if max_refs == 1 {
            // Fast path (~99% of microtriangles & majority of scene triangles): single super-tile!
            // Avoids copying tri.edges (96 B) or reading state_ref(state_slot).
            unsafe {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .get(tri_idx)
                    .refcount
                    .store(1, Ordering::Release);
            }
            let st_idx = morton_st_idx(stx0 as u32, sty0 as u32);
            self.append_to_supertile(st_idx, tri_idx, state_slot as u32);
            self.state.cp_staged_tris += 1;
        } else if max_refs <= 64 {
            let (edges, clip_rect) = unsafe {
                let tri = self.shared.graphics_arena.tri_pool.get(tri_idx);
                let st = self.shared.graphics_arena.state_ref(state_slot);
                (tri.edges, st.clip_rect)
            };
            let mut st_list = [0u16; 64];
            let mut st_count = 0usize;
            for sty in sty0..sty1 {
                let st_px_y = sty * ST_PX;
                for stx in stx0..stx1 {
                    let st_px_x = stx * ST_PX;
                    if evaluate_supertile_conservative::<ST_PX>(&edges, clip_rect, st_px_x, st_px_y)
                        != SuperTileCover::Reject
                    {
                        st_list[st_count] = morton_st_idx(stx as u32, sty as u32) as u16;
                        st_count += 1;
                    }
                }
            }
            if st_count == 0 {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .free_local(CP_WORKER_ID, tri_idx);
            } else {
                unsafe {
                    self.shared
                        .graphics_arena
                        .tri_pool
                        .get(tri_idx)
                        .refcount
                        .store(st_count as u32, Ordering::Release);
                }
                for i in 0..st_count {
                    self.append_to_supertile(st_list[i] as usize, tri_idx, state_slot as u32);
                }
                self.state.cp_staged_tris += 1;
            }
        } else {
            let (edges, clip_rect) = unsafe {
                let tri = self.shared.graphics_arena.tri_pool.get(tri_idx);
                let st = self.shared.graphics_arena.state_ref(state_slot);
                tri.refcount.store(max_refs, Ordering::Release);
                (tri.edges, st.clip_rect)
            };
            let mut skipped = 0u32;
            for sty in sty0..sty1 {
                let st_px_y = sty * ST_PX;
                for stx in stx0..stx1 {
                    let st_px_x = stx * ST_PX;
                    if evaluate_supertile_conservative::<ST_PX>(&edges, clip_rect, st_px_x, st_px_y)
                        == SuperTileCover::Reject
                    {
                        skipped += 1;
                        continue;
                    }
                    let st_idx = morton_st_idx(stx as u32, sty as u32);
                    self.append_to_supertile(st_idx, tri_idx, state_slot as u32);
                }
            }
            if skipped > 0 {
                self.shared.graphics_arena.tri_pool.release_refs_local(
                    CP_WORKER_ID,
                    tri_idx,
                    skipped,
                );
            }
            self.state.cp_staged_tris += 1;
        }

        // Keep workers fed with full CP/worker overlap instead of letting open blocks sit
        // unpublished until `end_render_pass` on low/medium-poly frames (e.g. Quake3e, Aquarium):
        // - Wake sleeping workers early once >= 128 triangles are staged.
        // - Keep active workers saturated whenever in-flight blocks dip below worker count
        //   and >= 256 triangles are staged (zero fragmentation on dense microtriangle streams
        //   where `in_flight_work` stays well above `worker_count`).
        let low_work = self.shared.graphics_arena.in_flight_work_relaxed()
            < (self.shared.scheduler.worker_count() as u64);
        if low_work
            && ((self.state.cp_staged_tris >= 128
                && self.shared.scheduler.has_sleeping_workers_relaxed())
                || self.state.cp_staged_tris >= 256)
        {
            if let Some(t0) = t_bin {
                crate::stats::STATS
                    .cp_bin_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.flush_pending_rast();
            return;
        }

        if let Some(t0) = t_bin {
            crate::stats::STATS
                .cp_bin_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_expanded_quad(
        &mut self,
        q: &ExpandedQuadVerts,
        viewport: &Viewport,
        clip_rect: PixelRect,
        active_varyings: usize,
        rast_opts: &RasterOptions,
        state_slot: usize,
    ) {
        let tris = [(0usize, 1usize, 2usize), (0usize, 2usize, 3usize)];
        for (i0, i1, i2) in tris {
            let tri_idx = self.alloc_tri_slot();
            let survived = unsafe {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .get_mut(tri_idx)
                    .build_screen_triangle(
                        q.corners[i0],
                        q.corners[i1],
                        q.corners[i2],
                        &q.endpoint_varyings[q.var_idx[i0]],
                        &q.endpoint_varyings[q.var_idx[i1]],
                        &q.endpoint_varyings[q.var_idx[i2]],
                        viewport,
                        clip_rect,
                        active_varyings,
                        rast_opts,
                        q.is_point,
                        q.point_min_x,
                        q.point_min_y,
                        q.point_inv_size,
                    )
            };
            if survived {
                self.submit_tri_slot(tri_idx, state_slot);
            } else {
                self.shared
                    .graphics_arena
                    .tri_pool
                    .free_local(CP_WORKER_ID, tri_idx);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_draw(
        &mut self,
        indexed: bool,
        count: u32,
        instance_count: u32,
        first_elem: u32,
        vertex_offset: i32,
        first_instance: u32,
        draw_index: u32,
    ) {
        let prof_t0 = if crate::stats::profile_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        let vm = self.state.active_view_mask;
        if vm == 0 {
            self.state.current_view_index = 0;
            self.state.current_view_ord = 0;
            self.execute_draw_one_view(
                indexed,
                count,
                instance_count,
                first_elem,
                vertex_offset,
                first_instance,
                draw_index,
            );
            if let Some(t0) = prof_t0 {
                crate::stats::PROF
                    .cp_draw_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF.cp_draws.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        let mut m = vm;
        let mut ord = 0u32;
        while m != 0 {
            let v = m.trailing_zeros();
            m &= m - 1;
            self.state.current_view_index = v;
            self.state.current_view_ord = ord;
            self.execute_draw_one_view(
                indexed,
                count,
                instance_count,
                first_elem,
                vertex_offset,
                first_instance,
                draw_index,
            );
            ord += 1;
        }
        self.state.current_view_index = 0;
        self.state.current_view_ord = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_draw_one_view(
        &mut self,
        indexed: bool,
        count: u32,
        instance_count: u32,
        first_elem: u32,
        vertex_offset: i32,
        first_instance: u32,
        draw_index: u32,
    ) {
        if count == 0 || instance_count == 0 {
            return;
        }
        let stats_on = crate::stats::enabled();
        if stats_on {
            crate::stats::STATS.draws.fetch_add(1, Ordering::Relaxed);
            if indexed {
                crate::stats::STATS
                    .indexed_draws
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let Some(pipe) = self.state.bound_graphics_pipeline.clone() else {
            if stats_on {
                crate::stats::STATS
                    .draws_skipped_pipe
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        };

        // Resolve vertex buffers & optional index buffer via CP cache (lock-free when unchanged).
        let cur_buf_epoch = self.shared.pools.buffer_epoch.load(Ordering::Acquire);
        if cur_buf_epoch != self.state.cached_buf_epoch {
            self.state.vb_dirty_mask = u16::MAX;
            self.state.ib_dirty = true;
            self.state.cached_buf_epoch = cur_buf_epoch;
        }
        let need_ib_resolve = indexed && self.state.ib_dirty;
        if self.state.vb_dirty_mask != 0 || need_ib_resolve {
            let bufs = self.shared.pools.buffers.lock().unwrap();
            let mut m = self.state.vb_dirty_mask;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                let mut resolved = ResolvedVertexBuffer::default();
                let h = self.state.bound_vb_handles[b];
                if h.matches_kind(HandleKind::Buffer) {
                    if let Some(buf) = bufs.get(h.slot(), h.generation()) {
                        let off = self.state.bound_vb_offsets[b];
                        if !buf.bound_ptr.is_null() && off <= buf.bound_size {
                            let avail = buf.bound_size - off;
                            let req_sz = self.state.bound_vb_sizes[b];
                            let eff_size = if req_sz == u64::MAX {
                                avail
                            } else {
                                avail.min(req_sz)
                            };
                            resolved = ResolvedVertexBuffer {
                                ptr: unsafe { buf.bound_ptr.add(off as usize) },
                                size: eff_size,
                            };
                        }
                    }
                } else if self.state.bound_vb_addrs[b] != 0 {
                    resolved = ResolvedVertexBuffer {
                        ptr: self.state.bound_vb_addrs[b] as *const u8,
                        size: self.state.bound_vb_sizes[b],
                    };
                }
                self.state.cached_vbs[b] = resolved;
            }
            self.state.vb_dirty_mask = 0;
            if need_ib_resolve {
                let mut resolved = ResolvedVertexBuffer::default();
                let h = self.state.bound_ib_handle;
                if h.matches_kind(HandleKind::Buffer) {
                    if let Some(buf) = bufs.get(h.slot(), h.generation()) {
                        let off = self.state.bound_ib_offset;
                        if !buf.bound_ptr.is_null() && off <= buf.bound_size {
                            let avail = buf.bound_size - off;
                            let eff_sz = if self.state.bound_ib_size == u64::MAX {
                                avail
                            } else {
                                avail.min(self.state.bound_ib_size)
                            };
                            resolved = ResolvedVertexBuffer {
                                ptr: unsafe { buf.bound_ptr.add(off as usize) },
                                size: eff_sz,
                            };
                        }
                    }
                } else if self.state.bound_ib_addr != 0 {
                    resolved = ResolvedVertexBuffer {
                        ptr: self.state.bound_ib_addr as *const u8,
                        size: self.state.bound_ib_size,
                    };
                }
                self.state.cached_ib = resolved;
                self.state.ib_dirty = false;
            }
        }
        let vbs = self.state.cached_vbs;
        let ib_ptr: *const u8 = if indexed { self.state.cached_ib.ptr } else { core::ptr::null() };
        let ib_size: u64 = if indexed { self.state.cached_ib.size } else { 0 };
        if indexed && ib_ptr.is_null() {
            if stats_on {
                crate::stats::STATS
                    .draws_skipped_ib
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }

        // Resolve static vs dynamic pipeline state.
        let dm = pipe.dynamic_state_mask;
        let render_area = self.state.render_area;
        let mut viewport = if (dm & DYN_VIEWPORT) != 0 {
            self.state.dynamic_viewport
        } else {
            pipe.static_viewport.or(self.state.dynamic_viewport)
        }
        .unwrap_or_else(|| Viewport {
            x: render_area.min_x as f32,
            y: render_area.min_y as f32,
            width: (render_area.max_x - render_area.min_x).max(0) as f32,
            height: (render_area.max_y - render_area.min_y).max(0) as f32,
            min_depth: 0.0,
            max_depth: 1.0,
            negative_one_to_one: false,
        });
        viewport.negative_one_to_one = pipe.negative_one_to_one;
        let neg1_to_1 = pipe.negative_one_to_one;
        let scissor = if (dm & DYN_SCISSOR) != 0 {
            self.state.dynamic_scissor
        } else {
            pipe.static_scissor.or(self.state.dynamic_scissor)
        }
        .unwrap_or(render_area);
        let clip_rect = viewport.pixel_rect().intersect(scissor).intersect(render_area);

        let cull_mode = if (dm & DYN_CULL_MODE) != 0 {
            self.state.dynamic_cull_mode.unwrap_or(pipe.cull_mode)
        } else {
            pipe.cull_mode
        };
        let front_face = if (dm & DYN_FRONT_FACE) != 0 {
            self.state.dynamic_front_face.unwrap_or(pipe.front_face)
        } else {
            pipe.front_face
        };
        let eff_topology = if (dm & DYN_PRIMITIVE_TOPOLOGY) != 0 {
            self.state.dynamic_topology.unwrap_or(pipe.topology)
        } else {
            pipe.topology
        };
        let eff_prim_restart = if (dm & DYN_PRIMITIVE_RESTART_ENABLE) != 0 {
            self.state
                .dynamic_primitive_restart_enable
                .unwrap_or(pipe.primitive_restart_enable)
        } else {
            pipe.primitive_restart_enable
        };
        let eff_rasterizer_discard = if (dm & DYN_RASTERIZER_DISCARD_ENABLE) != 0 {
            self.state
                .dynamic_rasterizer_discard_enable
                .unwrap_or(pipe.rasterizer_discard_enable)
        } else {
            pipe.rasterizer_discard_enable
        };
        let eff_line_width = if (dm & DYN_LINE_WIDTH) != 0 {
            self.state.dynamic_line_width.unwrap_or(pipe.line_width)
        } else {
            pipe.line_width
        };
        let eff_depth_bias_enable = if (dm & DYN_DEPTH_BIAS_ENABLE) != 0 {
            self.state
                .dynamic_depth_bias_enable
                .unwrap_or(pipe.depth_bias_enable)
        } else {
            pipe.depth_bias_enable
        };
        let (eff_bias_const, eff_bias_clamp, eff_bias_slope) = if (dm & DYN_DEPTH_BIAS) != 0 {
            self.state.dynamic_depth_bias.unwrap_or((
                pipe.depth_bias_constant,
                pipe.depth_bias_clamp,
                pipe.depth_bias_slope,
            ))
        } else {
            (
                pipe.depth_bias_constant,
                pipe.depth_bias_clamp,
                pipe.depth_bias_slope,
            )
        };
        let eff_depth_test = if (dm & DYN_DEPTH_TEST_ENABLE) != 0 {
            self.state
                .dynamic_depth_test_enable
                .unwrap_or(pipe.depth_test_enable)
        } else {
            pipe.depth_test_enable
        };
        let eff_depth_write = if (dm & DYN_DEPTH_WRITE_ENABLE) != 0 {
            self.state
                .dynamic_depth_write_enable
                .unwrap_or(pipe.depth_write_enable)
        } else {
            pipe.depth_write_enable
        };
        let eff_depth_cmp = if (dm & DYN_DEPTH_COMPARE_OP) != 0 {
            self.state
                .dynamic_depth_compare_op
                .unwrap_or(pipe.depth_compare_op)
        } else {
            pipe.depth_compare_op
        };
        let eff_stencil_test = if (dm & DYN_STENCIL_TEST_ENABLE) != 0 {
            self.state
                .dynamic_stencil_test_enable
                .unwrap_or(pipe.stencil_test_enable)
        } else {
            pipe.stencil_test_enable
        };
        let mut eff_stencil_front = pipe.stencil_front;
        let mut eff_stencil_back = pipe.stencil_back;
        if (dm & DYN_STENCIL_COMPARE_MASK) != 0 {
            if let Some(v) = self.state.dynamic_stencil_cmp_mask_front {
                eff_stencil_front.compare_mask = v;
            }
            if let Some(v) = self.state.dynamic_stencil_cmp_mask_back {
                eff_stencil_back.compare_mask = v;
            }
        }
        if (dm & DYN_STENCIL_WRITE_MASK) != 0 {
            if let Some(v) = self.state.dynamic_stencil_write_mask_front {
                eff_stencil_front.write_mask = v;
            }
            if let Some(v) = self.state.dynamic_stencil_write_mask_back {
                eff_stencil_back.write_mask = v;
            }
        }
        if (dm & DYN_STENCIL_REFERENCE) != 0 {
            if let Some(v) = self.state.dynamic_stencil_ref_front {
                eff_stencil_front.reference = v;
            }
            if let Some(v) = self.state.dynamic_stencil_ref_back {
                eff_stencil_back.reference = v;
            }
        }
        if (dm & DYN_STENCIL_OP) != 0 {
            if let Some((f, p, df, cmp)) = self.state.dynamic_stencil_op_front {
                eff_stencil_front.fail_op = f;
                eff_stencil_front.pass_op = p;
                eff_stencil_front.depth_fail_op = df;
                eff_stencil_front.compare_op = cmp;
            }
            if let Some((f, p, df, cmp)) = self.state.dynamic_stencil_op_back {
                eff_stencil_back.fail_op = f;
                eff_stencil_back.pass_op = p;
                eff_stencil_back.depth_fail_op = df;
                eff_stencil_back.compare_op = cmp;
            }
        }

        let xfb_or_query_active =
            self.state.xfb_active || self.state.has_xfb_or_pgq_queries();
        if !eff_rasterizer_discard && !xfb_or_query_active && clip_rect.is_empty() {
            if stats_on {
                crate::stats::STATS
                    .draws_skipped_clip
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        let skip_rast = eff_rasterizer_discard || clip_rect.is_empty();

        let depth_res_r = match self.state.active_depth.format {
            sys::VK_FORMAT_D16_UNORM | sys::VK_FORMAT_D16_UNORM_S8_UINT => 1.0 / 65_535.0,
            sys::VK_FORMAT_D32_SFLOAT | sys::VK_FORMAT_D32_SFLOAT_S8_UINT => 1.0 / 8_388_608.0,
            _ => 1.0 / 16_777_215.0,
        };

        let wave_width = self.shared.wave_width.lanes() as u32;
        let pre_fs_varyings = pipe
            .gs
            .as_ref()
            .map_or(pipe.vs.output_varying_scalars, |g| g.output_varying_scalars);
        let active_varyings = pipe
            .fs
            .as_ref()
            .map(|fs| fs.input_varying_scalars)
            .unwrap_or(0)
            .max(pre_fs_varyings)
            .min(MAX_VARYING_SCALARS);
        let clip_dist_count = pipe
            .gs
            .as_ref()
            .map_or(pipe.vs.clip_distance_count, |g| g.clip_distance_count);
        let cull_dist_count = pipe
            .gs
            .as_ref()
            .map_or(pipe.vs.cull_distance_count, |g| g.cull_distance_count);
        let mut vb_scratch = core::mem::MaybeUninit::uninit();
        let (eff_vbindings_ref, eff_vattrs_ref, eff_vattr_count) =
            self.resolve_vertex_input(&pipe, &mut vb_scratch);
        let eff_vbindings_ptr = eff_vbindings_ref as *const [Option<VertexBindingDesc>; 16];
        let eff_vattrs_ptr = eff_vattrs_ref as *const [Option<VertexAttrDesc>; 16];

        // Fast path: reuse the previously populated `GraphicsDrawState` slot when pipeline,
        // descriptors (including per-set lock-free update_version), dynamic FS/ROP/clip state,
        // render targets, and view did not change!
        let cur_desc_epoch = self.shared.pools.combined_descriptor_epoch();
        let mut cur_set_versions = [0u64; MAX_DESCRIPTOR_SETS];
        let mut sets_unchanged = cur_desc_epoch == self.state.cached_desc_epoch;
        for s in 0..MAX_DESCRIPTOR_SETS {
            if (self.state.push_desc_mask_gfx & (1u8 << s)) == 0 {
                let h = self.state.bound_graphics_sets[s];
                if h.matches_kind(HandleKind::DescriptorSet) {
                    let v = unsafe {
                        self.shared
                            .pools
                            .desc_sets
                            .get_ref_lockfree(h.slot(), h.generation())
                            .map_or(0, |ds| ds.update_version.load(Ordering::Acquire))
                    };
                    cur_set_versions[s] = v;
                    if v != self.state.cached_gfx_set_versions[s] {
                        sets_unchanged = false;
                    }
                }
            }
        }
        let can_reuse_slot = !self.state.gfx_state_dirty
            && pipe.gs.is_none()
            && sets_unchanged
            && cur_buf_epoch == self.state.cached_desc_buf_epoch
            && self.state.current_view_index == self.state.last_gfx_view_index
            && self.state.current_view_ord == self.state.last_gfx_view_ord;

        let (state_slot, desc_ptr_for_vs): (usize, *const DescriptorTable) =
            if let (true, Some(prev_slot)) = (can_reuse_slot, self.state.last_gfx_state_slot) {
                if crate::stats::profile_enabled() {
                    crate::stats::PROF
                        .draw_state_reuse_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                let dp = if !pipe.vs.sample_sites.is_empty() {
                    &*self.state.vs_scratch.vs_descriptors as *const DescriptorTable
                } else {
                    unsafe {
                        &self.shared.graphics_arena.state_ref(prev_slot).descriptors
                            as *const DescriptorTable
                    }
                };
                (prev_slot, dp)
            } else {
                if crate::stats::profile_enabled() {
                    crate::stats::PROF
                        .draw_state_reuse_misses
                        .fetch_add(1, Ordering::Relaxed);
                }
                // Acquire a GraphicsDrawState slot (drain if ring wrapped).
                if self.state.next_gfx_state_slot >= GRAPHICS_STATE_RING_CAP {
                    self.flush_and_wait_idle();
                    self.state.next_gfx_state_slot = 0;
                    self.state.last_gfx_state_slot = None;
                }
                let state_slot = self.state.next_gfx_state_slot;
                self.state.next_gfx_state_slot += 1;

                let eff_blend_constants = if (dm & DYN_BLEND_CONSTANTS) != 0 {
                    self.state.dynamic_blend_constants.unwrap_or([0.0; 4])
                } else {
                    pipe.static_blend_constants
                        .or(self.state.dynamic_blend_constants)
                        .unwrap_or([0.0; 4])
                };
                let eff_logic_op = if (dm & DYN_LOGIC_OP_EXT) != 0 {
                    self.state.dynamic_logic_op.unwrap_or(pipe.logic_op)
                } else {
                    pipe.logic_op
                };
                let is_line_draw = pipe.polygon_mode == sys::VK_POLYGON_MODE_LINE
                    || matches!(
                        eff_topology,
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                            | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
                            | sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY
                            | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                    )
                    || pipe
                        .gs
                        .as_ref()
                        .is_some_and(|g| matches!(g.output_topology, GeomOutputTopology::LineStrip));
                let eff_stipple_enable = is_line_draw
                    && if (dm & DYN_LINE_STIPPLE_ENABLE_EXT) != 0 {
                        self.state
                            .dynamic_line_stipple_enable
                            .unwrap_or(pipe.stippled_line_enable)
                    } else {
                        pipe.stippled_line_enable
                    };
                let (eff_stipple_factor, eff_stipple_pattern) = if (dm & DYN_LINE_STIPPLE) != 0 {
                    self.state
                        .dynamic_line_stipple
                        .unwrap_or((pipe.line_stipple_factor, pipe.line_stipple_pattern))
                } else {
                    (pipe.line_stipple_factor, pipe.line_stipple_pattern)
                };
                let eff_color_locs = self
                    .state
                    .dynamic_color_att_locations
                    .or(pipe.color_attachment_locations);
                let non_identity_locs = eff_color_locs.is_some_and(|locs| {
                    let cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
                    (0..cnt).any(|i| locs[i] != i as u32)
                });
                if non_identity_locs {
                    if self.state.gpu_work_dirty
                        || self.shared.graphics_arena.fast_clear.color.is_active()
                    {
                        self.flush_and_wait_idle();
                    }
                    if self.state.active_color_count > 0 && self.state.active_colors[0].samples > 1
                    {
                        unsafe {
                            replicate_packed_tiles_msaa4(
                                &self.state.active_colors[0],
                                self.state.render_area,
                                &self.shared.graphics_arena.color_packed,
                            );
                        }
                        self.shared
                            .graphics_arena
                            .color_packed
                            .reset_area(self.state.render_area, 0);
                    }
                }

                // Populate GraphicsDrawState IN-PLACE inside the pre-allocated arena slot (0 stack copy!).
                let t_desc = if stats_on { Some(Instant::now()) } else { None };
                let dp: *const DescriptorTable = unsafe {
                    let dst_state = self.shared.graphics_arena.state_mut(state_slot);
                    dst_state.pipeline = Some(Arc::clone(&pipe));
                    self.populate_descriptor_table(
                        &self.state.bound_graphics_sets,
                        &self.state.bound_graphics_dyn_offsets,
                        self.state.push_desc_mask_gfx,
                        &self.state.push_desc_gfx,
                        &mut dst_state.descriptors,
                        &mut dst_state.populated_buf_masks,
                        &mut dst_state.populated_img_masks,
                        &mut dst_state.populated_samp_masks,
                        &mut dst_state.ext_desc_refs,
                        &mut dst_state.inline_ubo_refs,
                    );
                    let view_idx = self.state.current_view_index;
                    let view_ord = self.state.current_view_ord;
                    dst_state.view_index = view_idx;
                    dst_state.push_constants = self.state.push_constants;
                    dst_state.push_constants_size = self.state.push_constants_size;
                    dst_state.depth_target = if view_idx == 0 {
                        self.state.active_depth
                    } else {
                        offset_attachment_layer(&self.state.active_depth, view_idx)
                    };
                    dst_state.blend_constants = eff_blend_constants;
                    dst_state.line_stipple_enable = eff_stipple_enable;
                    dst_state.line_stipple_factor = eff_stipple_factor.max(1);
                    dst_state.line_stipple_pattern = eff_stipple_pattern;
                    dst_state.logic_op = eff_logic_op;
                    dst_state.depth_test_enable = eff_depth_test && self.state.active_depth_enabled;
                    dst_state.depth_write_enable =
                        eff_depth_write && self.state.active_depth_enabled;
                    dst_state.depth_compare_op = eff_depth_cmp;
                    dst_state.stencil_test_enable =
                        eff_stencil_test && self.state.active_stencil_enabled;
                    dst_state.stencil_front = eff_stencil_front;
                    dst_state.stencil_back = eff_stencil_back;
                    dst_state.occlusion_query_counter =
                        if let Some((ref qp, qidx)) = self.state.active_occlusion_query {
                            let qi = (qidx + view_ord) as usize;
                            if qi < qp.values.len() {
                                &qp.values[qi] as *const AtomicU64
                            } else {
                                core::ptr::null()
                            }
                        } else {
                            core::ptr::null()
                        };
                    dst_state.fs_invocations_counter =
                        if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                            qp.stat_counter(
                                qidx + view_ord,
                                sys::VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
                            )
                            .map(|c| c as *const AtomicU64)
                            .unwrap_or(core::ptr::null())
                        } else {
                            core::ptr::null()
                        };
                    dst_state.early_z_fn = if !self.state.active_depth.ptr.is_null() {
                        Some(resolve_early_z_fn(
                            self.state.active_depth.format,
                            eff_depth_cmp,
                        ))
                    } else {
                        None
                    };
                    dst_state.ds_wave_fn = if !self.state.active_depth.ptr.is_null() {
                        resolve_ds_wave_fn(
                            self.state.active_depth.format,
                            dst_state.depth_test_enable,
                            dst_state.depth_write_enable,
                            eff_depth_cmp,
                            dst_state.stencil_test_enable,
                        )
                    } else {
                        None
                    };
                    dst_state.rt_wave_fns = [None; MAX_COLOR_ATTACHMENTS];
                    dst_state.rt_tile_fns = [None; MAX_COLOR_ATTACHMENTS];
                    dst_state.depth_cache_disabled = self.state.active_depth_cache_disabled;
                    if non_identity_locs {
                        let locs = eff_color_locs.unwrap();
                        dst_state.color_targets = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
                        dst_state.color_blends =
                            [crate::graphics::ColorBlendState::default(); MAX_COLOR_ATTACHMENTS];
                        dst_state.color_cache_plans =
                            [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
                        let att_cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
                        let mut max_loc = 0usize;
                        for att_i in 0..att_cnt {
                            let loc = locs[att_i];
                            if loc != sys::VK_ATTACHMENT_UNUSED as u32
                                && (loc as usize) < MAX_COLOR_ATTACHMENTS
                            {
                                let dst_rt = loc as usize;
                                dst_state.color_targets[dst_rt] = if view_idx == 0 {
                                    self.state.active_colors[att_i]
                                } else {
                                    offset_attachment_layer(
                                        &self.state.active_colors[att_i],
                                        view_idx,
                                    )
                                };
                                dst_state.color_blends[dst_rt] = pipe.blends[att_i];
                                max_loc = max_loc.max(dst_rt + 1);
                            }
                        }
                        dst_state.color_target_count = max_loc;
                        for rt in 0..max_loc {
                            if !dst_state.color_targets[rt].ptr.is_null() {
                                dst_state.rt_wave_fns[rt] = Some(resolve_rt_wave_fn(
                                    dst_state.color_targets[rt].format,
                                    &dst_state.color_blends[rt],
                                    pipe.logic_op_enable,
                                ));
                            }
                        }
                    } else {
                        if view_idx == 0 {
                            dst_state.color_targets = self.state.active_colors;
                        } else {
                            dst_state.color_targets =
                                [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
                            let rt_cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
                            for rt in 0..rt_cnt {
                                dst_state.color_targets[rt] =
                                    offset_attachment_layer(&self.state.active_colors[rt], view_idx);
                            }
                        }
                        dst_state.color_blends = pipe.blends;
                        dst_state.color_target_count = self.state.active_color_count;
                        dst_state.color_cache_plans = self.state.active_color_cache_plans;
                        let rt_cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
                        for rt in 0..rt_cnt {
                            if !self.state.active_colors[rt].ptr.is_null() {
                                dst_state.rt_wave_fns[rt] = Some(resolve_rt_wave_fn(
                                    self.state.active_colors[rt].format,
                                    &dst_state.color_blends[rt],
                                    pipe.logic_op_enable,
                                ));
                                if dst_state.color_cache_plans[rt].is_cached()
                                    && !dst_state.color_cache_plans[rt].is_msaa
                                {
                                    dst_state.rt_tile_fns[rt] = resolve_rt_tile_fn(
                                        self.state.active_colors[rt].format,
                                        &dst_state.color_blends[rt],
                                        pipe.logic_op_enable,
                                    );
                                }
                            }
                        }
                    }
                    let (mut eff_sample_locs, mut sample_locs_custom) =
                        self.resolve_draw_sample_locations(&pipe);
                    if is_line_draw
                        && pipe.line_rasterization_mode == 2
                        && pipe.rasterization_samples == 4
                    {
                        // Vulkan §25.5.1.2: Bresenham lines are rasterized without multisample AA.
                        eff_sample_locs = SampleLocations::from_f32(4, &[(0.5, 0.5); 4]);
                        sample_locs_custom = true;
                    }
                    dst_state.clip_rect = clip_rect;
                    dst_state.wave_width = wave_width;
                    dst_state.disable_hiz = self.state.active_fb_layers > 1;
                    dst_state.rasterization_samples = pipe.rasterization_samples;
                    dst_state.sample_locations = eff_sample_locs;
                    dst_state.sample_locations_custom = sample_locs_custom;
                    dst_state.sample_shading_enable = pipe.sample_shading_enable;
                    dst_state.min_sample_shading = pipe.min_sample_shading;
                    dst_state.sample_mask = pipe.sample_mask;
                    dst_state.alpha_to_coverage_enable = pipe.alpha_to_coverage_enable;
                    dst_state.alpha_to_one_enable = pipe.alpha_to_one_enable;
                    dst_state.color0_replicate_packed =
                        !self.state.active_color0_discard_on_end || self.state.active_fb_layers > 1;
                    dst_state.depth_replicate_packed = !self.state.active_depth_discard_on_end
                        || !self.state.active_depth_resolve.ptr.is_null()
                        || !self.state.active_stencil_resolve.ptr.is_null()
                        || self.state.active_fb_layers > 1;
                    dst_state.disable_packed_table =
                        self.state.active_fb_layers > 1 || non_identity_locs;
                    let mut any_tracked_rt = false;
                    for rt in 0..dst_state.color_target_count.min(MAX_COLOR_ATTACHMENTS) {
                        let p = dst_state.color_targets[rt].ptr;
                        if self.shared.graphics_arena.subpass_dirty.has_tracked_ptr(p) {
                            if self.state.active_fb_layers == 1 && self.state.active_view_mask == 0
                            {
                                any_tracked_rt = true;
                            } else {
                                self.shared.graphics_arena.subpass_dirty.invalidate_ptr(p);
                            }
                        }
                    }
                    dst_state.track_subpass_dirty = any_tracked_rt;
                    let ds_p = dst_state.depth_target.ptr;
                    let stencil_may_write = dst_state.stencil_test_enable
                        && ((dst_state.stencil_front.write_mask & 0xFF) != 0
                            || (dst_state.stencil_back.write_mask & 0xFF) != 0);
                    let mut track_s_dirty = false;
                    if stencil_may_write
                        && self.shared.graphics_arena.stencil_dirty.has_tracked_ptr(ds_p)
                    {
                        if self.state.active_fb_layers == 1 && self.state.active_view_mask == 0 {
                            track_s_dirty = true;
                        } else {
                            self.shared
                                .graphics_arena
                                .stencil_dirty
                                .invalidate_ptr(ds_p);
                        }
                    }
                    dst_state.track_stencil_dirty = track_s_dirty;
                    dst_state.subpass_inputs_use_dirty_mask =
                        self.state.active_subpass_inputs_use_dirty_mask;

                    dst_state.fs_version = pipe.fs_versions.as_ref().and_then(|versions| {
                        let push = &dst_state.push_constants[..dst_state.push_constants_size as usize];
                        self.state.device_memory.refresh(&self.shared.pools.memories);
                        versions.pick(push, |at, len| self.state.device_memory.holds(at, len))
                    });
                    if let Some(ref gs) = pipe.gs {
                        // Keep independent VS & GS descriptor copies in `vs_scratch` so multi-layer
                        // state-ring wraps can never invalidate VS/GS descriptor pointers mid-draw.
                        *self.state.vs_scratch.vs_descriptors = dst_state.descriptors;
                        if !pipe.vs.sample_sites.is_empty() {
                            pipe.vs.resolve_sampler_sites(
                                &mut self.state.vs_scratch.vs_descriptors,
                                &self.shared.sampler_cache,
                            );
                        }
                        *self.state.vs_scratch.gs_descriptors = dst_state.descriptors;
                        if !gs.sample_sites.is_empty() {
                            gs.resolve_sampler_sites(
                                &mut self.state.vs_scratch.gs_descriptors,
                                &self.shared.sampler_cache,
                            );
                        }
                        if let Some(fs) = dst_state.fs_version.as_ref().or(pipe.fs.as_ref()) {
                            fs.resolve_sampler_sites(
                                &mut dst_state.descriptors,
                                &self.shared.sampler_cache,
                            );
                        }
                        &*self.state.vs_scratch.vs_descriptors as *const DescriptorTable
                    } else {
                        if let Some(fs) = dst_state.fs_version.as_ref().or(pipe.fs.as_ref()) {
                            fs.resolve_sampler_sites(
                                &mut dst_state.descriptors,
                                &self.shared.sampler_cache,
                            );
                        }
                        if !pipe.vs.sample_sites.is_empty() {
                            *self.state.vs_scratch.vs_descriptors = dst_state.descriptors;
                            pipe.vs.resolve_sampler_sites(
                                &mut self.state.vs_scratch.vs_descriptors,
                                &self.shared.sampler_cache,
                            );
                            &*self.state.vs_scratch.vs_descriptors as *const DescriptorTable
                        } else {
                            &dst_state.descriptors as *const DescriptorTable
                        }
                    }
                };
                if let Some(t0) = t_desc {
                    crate::stats::STATS
                        .cp_desc_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if !non_identity_locs && pipe.gs.is_none() {
                    self.state.gfx_state_dirty = false;
                    self.state.last_gfx_state_slot = Some(state_slot);
                    self.state.last_gfx_view_index = self.state.current_view_index;
                    self.state.last_gfx_view_ord = self.state.current_view_ord;
                    self.state.cached_desc_epoch = cur_desc_epoch;
                    self.state.cached_desc_buf_epoch = cur_buf_epoch;
                    self.state.cached_gfx_set_versions = cur_set_versions;
                } else {
                    self.state.gfx_state_dirty = true;
                    self.state.last_gfx_state_slot = None;
                }
                (state_slot, dp)
            };

        let kill = crate::stats::kill_stage();
        if kill == crate::stats::KillStage::AfterDraw {
            return;
        }
        self.state.gpu_work_dirty = true;
        if pipe.fs.as_ref().is_some_and(|fs| fs.has_mem_writes) {
            self.state.async_mem_write_dirty = true;
        }

        let base_vertex = if indexed { vertex_offset } else { first_elem as i32 };
        if crate::stats::profile_enabled() {
            let p = &crate::stats::PROF;
            if pipe.rasterization_samples > 1 {
                p.draw_msaa4.fetch_add(1, Ordering::Relaxed);
            }
            if eff_stencil_test {
                p.draw_stencil.fetch_add(1, Ordering::Relaxed);
            }
            if eff_depth_test {
                p.draw_depth.fetch_add(1, Ordering::Relaxed);
            }
            if instance_count > 1 {
                p.draw_instanced.fetch_add(1, Ordering::Relaxed);
                p.draw_total_instances
                    .fetch_add(instance_count as u64, Ordering::Relaxed);
            }
            if pipe.fs.is_none() {
                p.draw_no_fs.fetch_add(1, Ordering::Relaxed);
            }
            if !self.state.active_depth.ptr.is_null() {
                match self.state.active_depth.format {
                    sys::VK_FORMAT_S8_UINT => {
                        p.draw_s8_only.fetch_add(1, Ordering::Relaxed);
                    }
                    sys::VK_FORMAT_D24_UNORM_S8_UINT => {
                        p.draw_d24s8.fetch_add(1, Ordering::Relaxed);
                    }
                    sys::VK_FORMAT_D32_SFLOAT_S8_UINT => {
                        p.draw_d32s8.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {}
                }
            }
            match eff_topology {
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => {
                    p.draw_tri_list.fetch_add(1, Ordering::Relaxed);
                }
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => {
                    p.draw_tri_strip.fetch_add(1, Ordering::Relaxed);
                }
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => {
                    p.draw_tri_fan.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
            if eff_prim_restart {
                p.draw_prim_restart.fetch_add(1, Ordering::Relaxed);
            }
        }

        // Record pipeline statistics counters (zero cost when inactive).
        // Primitives-generated and transform-feedback stream queries are counted exactly
        // during primitive assembly (handling primitive restart and multi-stream GS).
        if self.state.active_pipe_stats_query.is_some() {
            let ia_verts = (count as u64).saturating_mul(instance_count as u64);
            let prims_per_inst: u64 = match eff_topology {
                sys::VK_PRIMITIVE_TOPOLOGY_POINT_LIST => count as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST => (count / 2) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => count.saturating_sub(1) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => (count / 3) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
                | sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => count.saturating_sub(2) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => (count / 4) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => {
                    count.saturating_sub(3) as u64
                }
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => (count / 6) as u64,
                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => {
                    if count >= 6 {
                        ((count - 4) / 2) as u64
                    } else {
                        0
                    }
                }
                _ => 0,
            };
            let ia_prims = prims_per_inst.saturating_mul(instance_count as u64);
            let view_ord = self.state.current_view_ord;
            if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                let qi = qidx + view_ord;
                qp.add_stat(
                    qi,
                    sys::VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT,
                    ia_verts,
                );
                qp.add_stat(
                    qi,
                    sys::VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT,
                    ia_prims,
                );
                qp.add_stat(
                    qi,
                    sys::VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT,
                    ia_verts,
                );
                if pipe.gs.is_none() && !eff_rasterizer_discard {
                    qp.add_stat(
                        qi,
                        sys::VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT,
                        ia_prims,
                    );
                    qp.add_stat(
                        qi,
                        sys::VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
                        ia_prims,
                    );
                }
            }
        }

        if let Some(ref gs) = pipe.gs {
            self.execute_draw_with_gs(
                &pipe,
                gs,
                state_slot,
                desc_ptr_for_vs,
                &vbs,
                ib_ptr,
                ib_size,
                indexed,
                count,
                instance_count,
                first_elem,
                vertex_offset,
                first_instance,
                draw_index,
                base_vertex,
                eff_topology,
                eff_prim_restart,
                eff_rasterizer_discard,
                eff_line_width,
                eff_depth_bias_enable,
                eff_bias_const,
                eff_bias_clamp,
                eff_bias_slope,
                unsafe { self.shared.graphics_arena.state_ref(state_slot).blend_constants },
                eff_depth_test,
                eff_depth_write,
                eff_depth_cmp,
                eff_stencil_test,
                eff_stencil_front,
                eff_stencil_back,
                &viewport,
                clip_rect,
                cull_mode,
                front_face,
                depth_res_r,
                active_varyings,
                clip_dist_count,
                cull_dist_count,
                wave_width,
                kill,
                stats_on,
            );
            return;
        }

        // Parallel Multi-Threaded Geometry (Phase A: VS + Clip + Direct tri_pool Setup + 32-bucket
        // pre-bin; Phase B: 32-way parallel BinBlock packing & enqueue) on PipelineStage::Geometry!
        // Preserves exact per-super-tile Vulkan draw order with zero intermediate TriangleSetup copy.
        let worker_threads = self.shared.scheduler.config.worker_threads;
        let is_tri_list = eff_topology == sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        let is_tri_strip = eff_topology == sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        let tris_per_inst = if is_tri_list {
            count / 3
        } else if is_tri_strip && !eff_prim_restart && count >= 3 {
            count - 2
        } else {
            0
        };
        let ww_serial = (wave_width as usize).min(64);
        let fast_wave_batched_inst = instance_count > 1
            && !pipe.vs.uses_instance_index
            && !eff_prim_restart
            && count >= 3
            && (count as usize) <= ww_serial / 2;
        let par_total_tris = tris_per_inst.saturating_mul(instance_count);
        let par_min_tris = if fast_wave_batched_inst {
            2048
        } else {
            // Single-instance (`Design` 1024-tri glyph batches are ~2× faster in parallel)
            // and >32-vert instanced draws (`Canvas Arcs` strokes).
            1024
        };
        let use_parallel_geom = worker_threads > 1
            && !skip_rast
            && !xfb_or_query_active
            && clip_dist_count == 0
            && cull_dist_count == 0
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
            && par_total_tris >= par_min_tris
            && tris_per_inst > 0
            && (is_tri_list || is_tri_strip)
            && !(indexed && eff_prim_restart);

        let prof_on = crate::stats::profile_enabled();
        if prof_on && instance_count > 1 {
            if pipe.vs.uses_instance_index {
                crate::stats::PROF
                    .draw_inst_uses_ii
                    .fetch_add(1, Ordering::Relaxed);
            }
            if (count as usize) > ww_serial / 2 {
                crate::stats::PROF
                    .draw_inst_big_vpi
                    .fetch_add(1, Ordering::Relaxed);
            }
        }

        if use_parallel_geom {
            let t_path = if prof_on { Some(Instant::now()) } else { None };
            // Flush any open blocks from earlier small draws so Phase B preserves strict draw order.
            self.flush_pending_rast();
            let gb = &self.shared.graphics_arena.geom_batch;
            // Provably deadlock-free macro-chunk cap: worst-case 7 clipped tris/input tri plus
            // per-worker 128-slot magazine headroom always stays strictly below TRI_POOL_CAP.
            let max_chunk_tris = GEOM_MACRO_CHUNK_TRIS
                .min(((TRI_POOL_CAP.saturating_sub((worker_threads + 1) * 128)) / 7) as u32)
                .max(1024);
            let kill_after_vs = kill == crate::stats::KillStage::AfterVs;
            let kill_after_setup = kill == crate::stats::KillStage::AfterSetup;
            let use_inst_sharding = instance_count >= 4 && tris_per_inst <= max_chunk_tris;

            let dispatch_geom_chunk = |instanced_mode: bool,
                                       inst_offset: u32,
                                       chunk_base: u32,
                                       chunk_units: u32,
                                       chunk_tris_stat: u32,
                                       num_shards: u32| {
                let shard_units = (chunk_units + num_shards - 1) / num_shards;
                let actual_shards = (chunk_units + shard_units - 1) / shard_units;
                let gen = gb
                    .next_gen_counter
                    .fetch_add(1, Ordering::Relaxed)
                    .max(1);
                unsafe {
                    *gb.params.get() = GeomBatchParams {
                        state_slot,
                        desc_ptr_for_vs,
                        vbs,
                        vertex_bindings: *eff_vbindings_ptr,
                        vertex_attrs: *eff_vattrs_ptr,
                        vertex_attr_count: eff_vattr_count,
                        ib_ptr,
                        ib_size,
                        ib_type: self.state.bound_ib_type,
                        indexed,
                        is_strip: is_tri_strip,
                        prim_restart: eff_prim_restart,
                        first_elem,
                        base_vertex,
                        first_instance,
                        inst_offset,
                        draw_index,
                        instanced_mode,
                        verts_per_inst: count,
                        tris_per_inst,
                        chunk_tri_base: chunk_base,
                        chunk_tri_count: chunk_units,
                        shard_tris: shard_units,
                        num_shards: actual_shards,
                        viewport,
                        clip_rect,
                        cull_mode,
                        front_face,
                        active_varyings,
                        depth_clamp: pipe.depth_clamp_enable,
                        depth_bias_enable: eff_depth_bias_enable,
                        depth_bias_constant: eff_bias_const,
                        depth_bias_slope: eff_bias_slope,
                        depth_bias_clamp: eff_bias_clamp,
                        depth_res_r,
                        provoking_vertex_last: pipe.provoking_vertex_last,
                        kill_after_vs,
                        kill_after_setup,
                    };
                }
                gb.next_shard.store(0, Ordering::Release);
                gb.remaining_shards.store(actual_shards, Ordering::Release);
                gb.next_bin_bucket.store(0, Ordering::Release);
                gb.remaining_bin_buckets
                    .store(NUM_BIN_BUCKETS as u32, Ordering::Release);
                gb.active_gen.store(gen, Ordering::Release);

                // Wake worker helpers on PipelineStage::Geometry; CP itself joins both Phase A & B!
                // Cap enqueued tokens by actual_shards (and existing ring depth) so small/medium
                // batches don't wake idle workers or pile up stale tokens across chunks.
                let helper_jobs = actual_shards
                    .saturating_sub(1)
                    .min(worker_threads as u32);
                let existing_geom = self.shared.scheduler.geometry.approx_len();
                let to_enqueue = (helper_jobs as usize).saturating_sub(existing_geom);
                for _ in 0..to_enqueue {
                    let _ = self.shared.scheduler.enqueue(StageJob {
                        stage: PipelineStage::Geometry,
                        epoch: self.state.epoch,
                        payload_index: gen,
                        count: 1,
                    });
                }
                if helper_jobs > 0 {
                    self.shared.scheduler.wake_all();
                }

                // CP participates in stealing Phase A shards + Phase B bin buckets (zero deadlock).
                self.shared
                    .graphics_arena
                    .run_geom_shards_inner(CP_WORKER_ID);

                if kill_after_vs || kill_after_setup {
                    let mut spin = 0u32;
                    while gb.remaining_shards.load(Ordering::Acquire) > 0 {
                        spin = spin.wrapping_add(1);
                        if spin < 256 {
                            for _ in 0..8 {
                                core::hint::spin_loop();
                            }
                        } else {
                            for _ in 0..16 {
                                core::hint::spin_loop();
                            }
                            thread::yield_now();
                        }
                    }
                } else {
                    let t_wb = if prof_on { Some(Instant::now()) } else { None };
                    let mut bspin = 0u32;
                    while gb.remaining_bin_buckets.load(Ordering::Acquire) > 0 {
                        bspin = bspin.wrapping_add(1);
                        if bspin < 256 {
                            for _ in 0..8 {
                                core::hint::spin_loop();
                            }
                        } else if self.shared.graphics_arena.st_sched.blocks.free_count() < 2048 {
                            if !self.shared.graphics_arena.run_one_supertile(CP_WORKER_ID) {
                                for _ in 0..16 {
                                    core::hint::spin_loop();
                                }
                                thread::yield_now();
                            }
                        } else {
                            for _ in 0..16 {
                                core::hint::spin_loop();
                            }
                            thread::yield_now();
                        }
                    }
                    if let Some(t0) = t_wb {
                        crate::stats::PROF
                            .cp_par_wait_bkt_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }
                // Seal this generation (SeqCst Dekker pair with worker active_helpers.fetch_add)
                // and wait for any active helper to leave before mutating params.
                gb.active_gen.store(0, Ordering::SeqCst);
                let t_wh = if prof_on { Some(Instant::now()) } else { None };
                let mut hspin = 0u32;
                while gb.active_helpers.load(Ordering::SeqCst) > 0 {
                    hspin = hspin.wrapping_add(1);
                    if hspin < 256 {
                        for _ in 0..8 {
                            core::hint::spin_loop();
                        }
                    } else {
                        for _ in 0..16 {
                            core::hint::spin_loop();
                        }
                        thread::yield_now();
                    }
                }
                if let Some(t0) = t_wh {
                    crate::stats::PROF
                        .cp_par_wait_hlp_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if !kill_after_vs && !kill_after_setup {
                    self.shared.scheduler.wake_all();
                }

                if stats_on {
                    let mut v_sum = 0u64;
                    let mut co_sum = 0u64;
                    let mut ce_sum = 0u64;
                    let mut sv_sum = 0u64;
                    for s in 0..actual_shards as usize {
                        let st = unsafe { *gb.stats[s].get() };
                        v_sum += st[0];
                        co_sum += st[1];
                        ce_sum += st[2];
                        sv_sum += st[3];
                    }
                    crate::stats::STATS.verts.fetch_add(v_sum, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_in
                        .fetch_add(chunk_tris_stat as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_clipped_out
                        .fetch_add(co_sum, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_culled_or_empty
                        .fetch_add(ce_sum, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_survived
                        .fetch_add(sv_sum, Ordering::Relaxed);
                }
            };

            if use_inst_sharding {
                let max_chunk_insts = (max_chunk_tris / tris_per_inst).max(1);
                let mut inst_base = 0u32;
                while inst_base < instance_count {
                    let chunk_insts = (instance_count - inst_base).min(max_chunk_insts);
                    let chunk_tris = chunk_insts.saturating_mul(tris_per_inst);
                    let num_shards = if chunk_tris >= 4096 {
                        (worker_threads.max(32))
                            .min(MAX_GEOM_SHARDS)
                            .min(chunk_insts as usize) as u32
                    } else {
                        (chunk_tris / 128)
                            .clamp(2, (worker_threads as u32).min(MAX_GEOM_SHARDS as u32))
                            .min(chunk_insts)
                    }
                    .max(1);
                    dispatch_geom_chunk(true, 0, inst_base, chunk_insts, chunk_tris, num_shards);
                    inst_base += chunk_insts;
                }
            } else {
                for inst_off in 0..instance_count {
                    let mut macro_base = 0u32;
                    while macro_base < tris_per_inst {
                        let chunk_tris = (tris_per_inst - macro_base).min(max_chunk_tris);
                        let num_shards = if chunk_tris >= 1024 {
                            (worker_threads.max(32)).min(MAX_GEOM_SHARDS) as u32
                        } else {
                            (chunk_tris / 64)
                                .clamp(2, (worker_threads as u32).min(MAX_GEOM_SHARDS as u32))
                        };
                        dispatch_geom_chunk(
                            false,
                            inst_off,
                            macro_base,
                            chunk_tris,
                            chunk_tris,
                            num_shards,
                        );
                        macro_base += chunk_tris;
                    }
                }
            }
            if let Some(t0) = t_path {
                crate::stats::PROF
                    .draw_par_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_par_cnt
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_par_tris
                    .fetch_add(par_total_tris as u64, Ordering::Relaxed);
            }
            return;
        }

        let (flat_mask, nopersp_mask) = pipe
            .fs
            .as_ref()
            .map(|fs| (fs.flat_varying_mask, fs.nopersp_varying_mask))
            .unwrap_or((0, 0));
        // Persistent CP-thread initialized clip scratch (zero 6+ KiB per-draw memset, zero UB).
        let cp_clip_ptr = get_cp_clip_scratch();
        let clip_poly: &mut [ClipVertex] = unsafe { &mut (*cp_clip_ptr).clip_poly };
        let mut prim_id = 0u32;
        let ib_is_u16 = self.state.bound_ib_type == sys::VK_INDEX_TYPE_UINT16 as u32;
        let ib_is_u8 = self.state.bound_ib_type == sys::VK_INDEX_TYPE_UINT8 as u32;

        #[inline(always)]
        unsafe fn read_index_val(
            ib_ptr: *const u8,
            ib_size: u64,
            e: u32,
            ib_is_u16: bool,
            ib_is_u8: bool,
        ) -> u32 {
            if ib_is_u16 {
                let byte_off = (e as u64) * 2;
                if byte_off + 2 <= ib_size {
                    core::ptr::read_unaligned(ib_ptr.add(byte_off as usize) as *const u16) as u32
                } else {
                    0
                }
            } else if ib_is_u8 {
                let byte_off = e as u64;
                if byte_off < ib_size {
                    *ib_ptr.add(byte_off as usize) as u32
                } else {
                    0
                }
            } else {
                let byte_off = (e as u64) * 4;
                if byte_off + 4 <= ib_size {
                    core::ptr::read_unaligned(ib_ptr.add(byte_off as usize) as *const u32)
                } else {
                    0
                }
            }
        }

        // Fast path: small-to-medium instanced draws (`count <= wave_width`).
        // Packs `wave_width / count` whole instances (`>= 2` when `count <= ww/2 && !uses_instance_index`,
        // `1` when `ww/2 < count <= ww`) into ONE 64-lane AVX2 VS wave and gathers per-vertex
        // attributes only ONCE per draw!
        let use_serial_multi_inst_fast = instance_count > 1
            && !eff_prim_restart
            && !skip_rast
            && !xfb_or_query_active
            && clip_dist_count == 0
            && cull_dist_count == 0
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
            && (is_tri_list || is_tri_strip)
            && count >= 3
            && (count as usize) <= ww_serial
            && tris_per_inst > 0;

        if use_serial_multi_inst_fast {
            let t_path = if prof_on { Some(Instant::now()) } else { None };
            let vpi = count as usize;
            let tpi = tris_per_inst as usize;
            let max_batch = if !pipe.vs.uses_instance_index && vpi <= ww_serial / 2 {
                (ww_serial / vpi).max(1)
            } else {
                1
            };
            let mut base_vidxs = [0i32; 64];
            for v in 0..vpi {
                let e = first_elem.wrapping_add(v as u32);
                base_vidxs[v] = if indexed {
                    let raw = unsafe { read_index_val(ib_ptr, ib_size, e, ib_is_u16, ib_is_u8) };
                    (raw as i32).wrapping_add(vertex_offset)
                } else {
                    e as i32
                };
            }
            for bi in 0..max_batch {
                let off = bi * vpi;
                for v in 0..vpi {
                    self.state.vs_scratch.vertex_indices.0[off + v] = base_vidxs[v];
                }
            }
            let mut per_vertex_ready = false;
            let mut cur_inst = 0u32;
            while cur_inst < instance_count {
                let batch_insts = ((instance_count - cur_inst) as usize).min(max_batch);
                let lanes = batch_insts * vpi;
                let t_vs = if stats_on { Some(Instant::now()) } else { None };
                gather_vertex_inputs_soa_descs_multi_inst(
                    unsafe { &*eff_vbindings_ptr },
                    unsafe { &*eff_vattrs_ptr },
                    eff_vattr_count,
                    &vbs,
                    &base_vidxs[..vpi],
                    vpi,
                    batch_insts,
                    if !per_vertex_ready { max_batch } else { batch_insts },
                    first_instance,
                    cur_inst,
                    !per_vertex_ready,
                    pipe.vs.input_loc_mask,
                    pipe.vs.input_int_loc_mask,
                    &mut self.state.vs_scratch.in_attrs.0,
                );
                per_vertex_ready = true;
                let exec_mask = if lanes == 64 {
                    u64::MAX
                } else {
                    (1u64 << lanes) - 1
                };
                let mut vs_ctx = VertexWaveContext {
                    wave_width,
                    instance_index: first_instance.wrapping_add(cur_inst),
                    exec_mask,
                    vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                    in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                    out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                    out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                    descriptors: desc_ptr_for_vs,
                    push_constants: self.state.push_constants.as_ptr(),
                    push_constants_size: self.state.push_constants_size,
                    base_vertex,
                    base_instance: first_instance,
                    draw_index,
                    out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                    out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                    out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                    view_index: self.state.current_view_index,
                };
                unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                if let Some(t0) = t_vs {
                    crate::stats::STATS.verts.fetch_add(lanes as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .cp_vs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if kill == crate::stats::KillStage::AfterVs {
                    cur_inst += batch_insts as u32;
                    continue;
                }
                let t_setup = if stats_on { Some(Instant::now()) } else { None };
                let bin_ns_before = if stats_on {
                    crate::stats::STATS.cp_bin_ns.load(Ordering::Relaxed)
                } else {
                    0
                };
                let mut n_clip_out = 0u64;
                let mut n_cull_empty = 0u64;
                let mut n_surv = 0u64;
                pretransform_wave_soa(
                    &self.state.vs_scratch.out_pos.0,
                    lanes,
                    &viewport,
                    pipe.depth_clamp_enable,
                    neg1_to_1,
                    &mut self.state.vs_scratch.pre_wave,
                );
                for bi in 0..batch_insts {
                    let base_l = bi * vpi;
                    for t in 0..tpi {
                        let (l0, l1, l2) = if is_tri_strip {
                            let a = base_l + t;
                            let b = base_l + t + 1;
                            let c = base_l + t + 2;
                            if (t & 1) == 0 {
                                if pipe.provoking_vertex_last { (c, a, b) } else { (a, b, c) }
                            } else if pipe.provoking_vertex_last {
                                (c, b, a)
                            } else {
                                (a, c, b)
                            }
                        } else {
                            let a = base_l + t * 3;
                            if pipe.provoking_vertex_last {
                                (a + 2, a, a + 1)
                            } else {
                                (a, a + 1, a + 2)
                            }
                        };
                        let oc0 = self.state.vs_scratch.pre_wave.oc[l0];
                        let oc1 = self.state.vs_scratch.pre_wave.oc[l1];
                        let oc2 = self.state.vs_scratch.pre_wave.oc[l2];
                        if (oc0 & oc1 & oc2) != 0 {
                            n_clip_out += 1;
                            continue;
                        }
                        if (oc0 | oc1 | oc2) == 0 {
                            let Some(pre) = precheck_triangle_from_wave(
                                &self.state.vs_scratch.pre_wave,
                                l0,
                                l1,
                                l2,
                                clip_rect,
                                cull_mode,
                                front_face,
                            ) else {
                                n_cull_empty += 1;
                                continue;
                            };
                            let rast_opts = RasterOptions {
                                depth_clamp: pipe.depth_clamp_enable,
                                depth_bias_enable: eff_depth_bias_enable,
                                depth_bias_constant: eff_bias_const,
                                depth_bias_slope: eff_bias_slope,
                                depth_bias_clamp: eff_bias_clamp,
                                depth_res_r,
                                prim_id: t as u32,
                                layer: 0,
                                viewport_index: 0,
                            };
                            let tri_idx = self.alloc_tri_slot();
                            unsafe {
                                self.shared
                                    .graphics_arena
                                    .tri_pool
                                    .get_mut(tri_idx)
                                    .fill_from_prechecked_soa(
                                        &pre,
                                        &self.state.vs_scratch.out_attrs.0,
                                        l0,
                                        l1,
                                        l2,
                                        active_varyings,
                                        &viewport,
                                        &rast_opts,
                                    );
                            }
                            n_surv += 1;
                            self.submit_tri_slot(tri_idx, state_slot);
                        } else {
                            let p0 = [
                                self.state.vs_scratch.out_pos.0[l0],
                                self.state.vs_scratch.out_pos.0[64 + l0],
                                self.state.vs_scratch.out_pos.0[128 + l0],
                                self.state.vs_scratch.out_pos.0[192 + l0],
                            ];
                            let p1 = [
                                self.state.vs_scratch.out_pos.0[l1],
                                self.state.vs_scratch.out_pos.0[64 + l1],
                                self.state.vs_scratch.out_pos.0[128 + l1],
                                self.state.vs_scratch.out_pos.0[192 + l1],
                            ];
                            let p2 = [
                                self.state.vs_scratch.out_pos.0[l2],
                                self.state.vs_scratch.out_pos.0[64 + l2],
                                self.state.vs_scratch.out_pos.0[128 + l2],
                                self.state.vs_scratch.out_pos.0[192 + l2],
                            ];
                            let rast_opts = RasterOptions {
                                depth_clamp: pipe.depth_clamp_enable,
                                depth_bias_enable: eff_depth_bias_enable,
                                depth_bias_constant: eff_bias_const,
                                depth_bias_slope: eff_bias_slope,
                                depth_bias_clamp: eff_bias_clamp,
                                depth_res_r,
                                prim_id: t as u32,
                                layer: 0,
                                viewport_index: 0,
                            };
                            let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                            let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                            let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                            for c in 0..active_varyings {
                                c0.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l0];
                                c1.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l1];
                                c2.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l2];
                            }
                            let poly_n = clip_triangle_vulkan_guard_band(
                                &c0,
                                &c1,
                                &c2,
                                active_varyings,
                                pipe.depth_clamp_enable,
                                neg1_to_1,
                                0,
                                0,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                            );
                            if poly_n < 3 {
                                n_clip_out += 1;
                            } else {
                                for fi in 1..(poly_n - 1) {
                                    let Some(pre) = precheck_triangle(
                                        clip_poly[0].pos,
                                        clip_poly[fi].pos,
                                        clip_poly[fi + 1].pos,
                                        &viewport,
                                        clip_rect,
                                        cull_mode,
                                        front_face,
                                    ) else {
                                        n_cull_empty += 1;
                                        continue;
                                    };
                                    let tri_idx = self.alloc_tri_slot();
                                    unsafe {
                                        self.shared
                                            .graphics_arena
                                            .tri_pool
                                            .get_mut(tri_idx)
                                            .fill_from_prechecked(
                                                &pre,
                                                &clip_poly[0].varyings[..active_varyings],
                                                &clip_poly[fi].varyings[..active_varyings],
                                                &clip_poly[fi + 1].varyings[..active_varyings],
                                                &viewport,
                                                &rast_opts,
                                            );
                                    }
                                    n_surv += 1;
                                    self.submit_tri_slot(tri_idx, state_slot);
                                }
                            }
                        }
                    }
                }
                if let Some(t0) = t_setup {
                    crate::stats::STATS
                        .tris_in
                        .fetch_add((batch_insts * tpi) as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_clipped_out
                        .fetch_add(n_clip_out, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_culled_or_empty
                        .fetch_add(n_cull_empty, Ordering::Relaxed);
                    crate::stats::STATS
                        .tris_survived
                        .fetch_add(n_surv, Ordering::Relaxed);
                    let bin_ns_delta = crate::stats::STATS
                        .cp_bin_ns
                        .load(Ordering::Relaxed)
                        .saturating_sub(bin_ns_before);
                    let setup_only_ns =
                        (t0.elapsed().as_nanos() as u64).saturating_sub(bin_ns_delta);
                    crate::stats::STATS
                        .cp_setup_ns
                        .fetch_add(setup_only_ns, Ordering::Relaxed);
                }
                cur_inst += batch_insts as u32;
            }
            if let Some(t0) = t_path {
                crate::stats::PROF
                    .draw_ser_multi_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_ser_multi_cnt
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_ser_multi_tris
                    .fetch_add(par_total_tris as u64, Ordering::Relaxed);
            }
            return;
        }

        // Fast path: indexed TRIANGLE_LIST + FILL + no user clip/cull distances (supports prim restart!).
        // Uses 2048-entry post-transform vertex cache + 7-bit outcode reject + zero-copy SOA setup!
        let use_indexed_tri_fast = indexed
            && eff_topology == sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
            && !skip_rast
            && !xfb_or_query_active
            && clip_dist_count == 0
            && cull_dist_count == 0;

        if use_indexed_tri_fast {
            let t_path = if prof_on { Some(Instant::now()) } else { None };
            let restart_val: u32 = if ib_is_u16 {
                0xFFFF
            } else if ib_is_u8 {
                0xFF
            } else {
                0xFFFF_FFFF
            };
            const CHUNK_MAX_TRIS: usize = 64;
            let mut chunk_tris = [(0u16, 0u16, 0u16); CHUNK_MAX_TRIS];
            let mut miss_slots = [0u16; 64];
            let max_misses = (wave_width as usize).min(64);

            for inst_off in 0..instance_count {
                let instance_idx = first_instance.wrapping_add(inst_off);
                self.state.vs_scratch.vert_cache.begin_instance();
                let inst_gen = self.state.vs_scratch.vert_cache.gen;

                let mut elem_cursor = 0u32;
                while elem_cursor + 3 <= count {
                    let cur_pin = self.state.vs_scratch.vert_cache.next_pin();
                    let mut chunk_tri_count = 0usize;
                    let mut miss_count = 0usize;

                    while elem_cursor + 3 <= count && chunk_tri_count < CHUNK_MAX_TRIS {
                        let e0 = first_elem + elem_cursor;
                        let r0 =
                            unsafe { read_index_val(ib_ptr, ib_size, e0, ib_is_u16, ib_is_u8) };
                        if eff_prim_restart && r0 == restart_val {
                            elem_cursor += 1;
                            continue;
                        }
                        let r1 =
                            unsafe { read_index_val(ib_ptr, ib_size, e0 + 1, ib_is_u16, ib_is_u8) };
                        if eff_prim_restart && r1 == restart_val {
                            elem_cursor += 2;
                            continue;
                        }
                        let r2 =
                            unsafe { read_index_val(ib_ptr, ib_size, e0 + 2, ib_is_u16, ib_is_u8) };
                        if eff_prim_restart && r2 == restart_val {
                            elem_cursor += 3;
                            continue;
                        }
                        let v0 = (r0 as i32).wrapping_add(vertex_offset);
                        let v1 = (r1 as i32).wrapping_add(vertex_offset);
                        let v2 = (r2 as i32).wrapping_add(vertex_offset);
                        let s0 = (v0 as usize) & VERT_CACHE_MASK;
                        let s1 = (v1 as usize) & VERT_CACHE_MASK;
                        let s2 = (v2 as usize) & VERT_CACHE_MASK;

                        // Degenerate stride-2048 self-collision inside a single triangle: skip fast cache for this tri.
                        if (s0 == s1 && v0 != v1) || (s0 == s2 && v0 != v2) || (s1 == s2 && v1 != v2)
                        {
                            if chunk_tri_count > 0 {
                                break;
                            }
                            // Shade 3 vertices directly in scratch and emit single triangle.
                            self.state.vs_scratch.vertex_indices.0[0] = v0;
                            self.state.vs_scratch.vertex_indices.0[1] = v1;
                            self.state.vs_scratch.vertex_indices.0[2] = v2;
                            gather_vertex_inputs_soa_descs(
                                unsafe { &*eff_vbindings_ptr },
                                unsafe { &*eff_vattrs_ptr },
                                eff_vattr_count,
                                &vbs,
                                &self.state.vs_scratch.vertex_indices.0,
                                3,
                                first_instance,
                                inst_off,
                                pipe.vs.input_loc_mask,
                                pipe.vs.input_int_loc_mask,
                                &mut self.state.vs_scratch.in_attrs.0,
                            );
                            let mut vs_ctx = VertexWaveContext {
                                wave_width,
                                instance_index: instance_idx,
                                exec_mask: 0b111,
                                vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                                in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                                out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                                out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                                descriptors: desc_ptr_for_vs,
                                push_constants: self.state.push_constants.as_ptr(),
                                push_constants_size: self.state.push_constants_size,
                                base_vertex,
                                base_instance: first_instance,
                                draw_index,
                                out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                                out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                                out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                                view_index: self.state.current_view_index,
                            };
                            unsafe {
                                (pipe.vs.entry_fn)(&mut vs_ctx);
                            }
                            let mut cvs = [ClipVertex::default(); 3];
                            for l in 0..3 {
                                cvs[l].pos = [
                                    self.state.vs_scratch.out_pos.0[l],
                                    self.state.vs_scratch.out_pos.0[64 + l],
                                    self.state.vs_scratch.out_pos.0[128 + l],
                                    self.state.vs_scratch.out_pos.0[192 + l],
                                ];
                                for c in 0..active_varyings {
                                    cvs[l].varyings[c] =
                                        self.state.vs_scratch.out_attrs.0[c * 64 + l];
                                }
                            }
                            let (a, b, c_idx) = if pipe.provoking_vertex_last {
                                (2, 0, 1)
                            } else {
                                (0, 1, 2)
                            };
                            let rast_opts = RasterOptions {
                                depth_clamp: pipe.depth_clamp_enable,
                                depth_bias_enable: eff_depth_bias_enable,
                                depth_bias_constant: eff_bias_const,
                                depth_bias_slope: eff_bias_slope,
                                depth_bias_clamp: eff_bias_clamp,
                                depth_res_r,
                                prim_id,
                                layer: 0,
                                viewport_index: 0,
                            };
                            prim_id = prim_id.wrapping_add(1);
                            let poly_n = clip_triangle_vulkan_guard_band(
                                &cvs[a],
                                &cvs[b],
                                &cvs[c_idx],
                                active_varyings,
                                pipe.depth_clamp_enable,
                                neg1_to_1,
                                0,
                                0,
                                flat_mask,
                                nopersp_mask,
                                clip_poly,
                            );
                            for fi in 1..poly_n.saturating_sub(1) {
                                let tri_idx = self.alloc_tri_slot();
                                let survived = unsafe {
                                    self.shared
                                        .graphics_arena
                                        .tri_pool
                                        .get_mut(tri_idx)
                                        .build_with_opts(
                                            &clip_poly[0],
                                            &clip_poly[fi],
                                            &clip_poly[fi + 1],
                                            &viewport,
                                            clip_rect,
                                            cull_mode,
                                            front_face,
                                            active_varyings,
                                            &rast_opts,
                                        )
                                };
                                if survived {
                                    self.submit_tri_slot(tri_idx, state_slot);
                                } else {
                                    self.shared
                                        .graphics_arena
                                        .tri_pool
                                        .free_local(CP_WORKER_ID, tri_idx);
                                }
                            }
                            elem_cursor += 3;
                            continue;
                        }

                        // Dry-run check whether all 3 vertices fit into this chunk without evicting a pinned slot.
                        let vc = &mut self.state.vs_scratch.vert_cache;
                        let tri_verts = [(v0, s0), (v1, s1), (v2, s2)];
                        let mut needed_misses = 0usize;
                        let mut conflict = false;
                        for (idx_k, &(vk, sk)) in tri_verts.iter().enumerate() {
                            // Deduplicate within the same triangle.
                            let dup_in_tri = (0..idx_k).any(|j| tri_verts[j].0 == vk);
                            if dup_in_tri {
                                continue;
                            }
                            if vc.tag_gen[sk] == inst_gen && vc.tag_vidx[sk] == vk {
                                continue;
                            }
                            if vc.pin_gen[sk] == cur_pin {
                                conflict = true;
                                break;
                            }
                            needed_misses += 1;
                        }
                        if conflict || miss_count + needed_misses > max_misses {
                            break;
                        }

                        // Commit triangle to chunk and queue any cache misses.
                        for &(vk, sk) in &tri_verts {
                            if vc.tag_gen[sk] == inst_gen && vc.tag_vidx[sk] == vk {
                                vc.pin_gen[sk] = cur_pin;
                            } else {
                                vc.tag_gen[sk] = inst_gen;
                                vc.tag_vidx[sk] = vk;
                                vc.pin_gen[sk] = cur_pin;
                                self.state.vs_scratch.vertex_indices.0[miss_count] = vk;
                                miss_slots[miss_count] = sk as u16;
                                miss_count += 1;
                            }
                        }
                        chunk_tris[chunk_tri_count] = if pipe.provoking_vertex_last {
                            (s2 as u16, s0 as u16, s1 as u16)
                        } else {
                            (s0 as u16, s1 as u16, s2 as u16)
                        };
                        chunk_tri_count += 1;
                        elem_cursor += 3;
                    }

                    // Run VS ONCE for ONLY the unique cache-miss vertices in this chunk!
                    if miss_count > 0 {
                        let t_vs = if stats_on { Some(Instant::now()) } else { None };
                        let exec_mask = if miss_count == 64 {
                            u64::MAX
                        } else {
                            (1u64 << miss_count) - 1
                        };
                        gather_vertex_inputs_soa_descs(
                            unsafe { &*eff_vbindings_ptr },
                            unsafe { &*eff_vattrs_ptr },
                            eff_vattr_count,
                            &vbs,
                            &self.state.vs_scratch.vertex_indices.0,
                            miss_count,
                            first_instance,
                            inst_off,
                            pipe.vs.input_loc_mask,
                            pipe.vs.input_int_loc_mask,
                            &mut self.state.vs_scratch.in_attrs.0,
                        );
                        let mut vs_ctx = VertexWaveContext {
                            wave_width,
                            instance_index: instance_idx,
                            exec_mask,
                            vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                            in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                            out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                            out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                            descriptors: desc_ptr_for_vs,
                            push_constants: self.state.push_constants.as_ptr(),
                            push_constants_size: self.state.push_constants_size,
                            base_vertex,
                            base_instance: first_instance,
                            draw_index,
                            out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                            out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                            out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                            view_index: self.state.current_view_index,
                        };
                        unsafe {
                            (pipe.vs.entry_fn)(&mut vs_ctx);
                        }
                        let depth_clamp = pipe.depth_clamp_enable;
                        let out_pos = &self.state.vs_scratch.out_pos.0;
                        let out_attrs = &self.state.vs_scratch.out_attrs.0;
                        let vc = &mut self.state.vs_scratch.vert_cache;
                        for l in 0..miss_count {
                            let s = miss_slots[l] as usize;
                            let p = [
                                out_pos[l],
                                out_pos[64 + l],
                                out_pos[128 + l],
                                out_pos[192 + l],
                            ];
                            vc.pos[s] = p;
                            vc.outcode[s] = clip_outcode_opts(p, depth_clamp, neg1_to_1);
                            let dst_v = &mut vc.varyings[s];
                            for c in 0..active_varyings {
                                dst_v[c] = out_attrs[c * 64 + l];
                            }
                        }
                        if let Some(t0) = t_vs {
                            crate::stats::STATS
                                .verts
                                .fetch_add(miss_count as u64, Ordering::Relaxed);
                            crate::stats::STATS
                                .cp_vs_ns
                                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }

                    if kill == crate::stats::KillStage::AfterVs {
                        continue;
                    }

                    // Assemble, outcode-reject, backface-cull, and setup all chunk triangles!
                    let t_setup = if stats_on { Some(Instant::now()) } else { None };
                    let bin_ns_before = if stats_on {
                        crate::stats::STATS.cp_bin_ns.load(Ordering::Relaxed)
                    } else {
                        0
                    };
                    let mut n_clip_out = 0u64;
                    let mut n_cull_empty = 0u64;
                    let mut n_surv = 0u64;
                    if stats_on {
                        crate::stats::STATS
                            .tris_in
                            .fetch_add(chunk_tri_count as u64, Ordering::Relaxed);
                    }
                    for ti in 0..chunk_tri_count {
                        let (s0_u, s1_u, s2_u) = chunk_tris[ti];
                        let (s0, s1, s2) = (s0_u as usize, s1_u as usize, s2_u as usize);
                        let (oc0, oc1, oc2, p0, p1, p2) = {
                            let vc = &self.state.vs_scratch.vert_cache;
                            (
                                vc.outcode[s0],
                                vc.outcode[s1],
                                vc.outcode[s2],
                                vc.pos[s0],
                                vc.pos[s1],
                                vc.pos[s2],
                            )
                        };
                        let cur_prim_id = prim_id;
                        prim_id = prim_id.wrapping_add(1);

                        // 1. 7-bit frustum outcode trivial reject (skips ~64% of Aquarium tris in 2ns!).
                        if (oc0 & oc1 & oc2) != 0 {
                            n_clip_out += 1;
                            continue;
                        }

                        let rast_opts = RasterOptions {
                            depth_clamp: pipe.depth_clamp_enable,
                            depth_bias_enable: eff_depth_bias_enable,
                            depth_bias_constant: eff_bias_const,
                            depth_bias_slope: eff_bias_slope,
                            depth_bias_clamp: eff_bias_clamp,
                            depth_res_r,
                            prim_id: cur_prim_id,
                            layer: 0,
                            viewport_index: 0,
                        };

                        // 2. Unclipped fast path: position-only backface cull + bbox BEFORE alloc_tri_slot or varying reads!
                        if (oc0 | oc1 | oc2) == 0 {
                            let Some(pre) = precheck_triangle(
                                p0,
                                p1,
                                p2,
                                &viewport,
                                clip_rect,
                                cull_mode,
                                front_face,
                            ) else {
                                n_cull_empty += 1;
                                continue;
                            };
                            let tri_idx = self.alloc_tri_slot();
                            {
                                let vc = &self.state.vs_scratch.vert_cache;
                                unsafe {
                                    self.shared
                                        .graphics_arena
                                        .tri_pool
                                        .get_mut(tri_idx)
                                        .fill_from_prechecked(
                                            &pre,
                                            &vc.varyings[s0][..active_varyings],
                                            &vc.varyings[s1][..active_varyings],
                                            &vc.varyings[s2][..active_varyings],
                                            &viewport,
                                            &rast_opts,
                                        );
                                }
                            }
                            n_surv += 1;
                            self.submit_tri_slot(tri_idx, state_slot);
                            continue;
                        }

                        // 3. Triangle straddles a frustum plane (~1% of tris): build ClipVertex & clip.
                        let mut cv0_val = ClipVertex::default();
                        let mut cv1_val = ClipVertex::default();
                        let mut cv2_val = ClipVertex::default();
                        {
                            let vc = &self.state.vs_scratch.vert_cache;
                            cv0_val.pos = p0;
                            cv1_val.pos = p1;
                            cv2_val.pos = p2;
                            cv0_val.point_size = 1.0;
                            cv1_val.point_size = 1.0;
                            cv2_val.point_size = 1.0;
                            cv0_val.varyings[..active_varyings]
                                .copy_from_slice(&vc.varyings[s0][..active_varyings]);
                            cv1_val.varyings[..active_varyings]
                                .copy_from_slice(&vc.varyings[s1][..active_varyings]);
                            cv2_val.varyings[..active_varyings]
                                .copy_from_slice(&vc.varyings[s2][..active_varyings]);
                        }
                        let poly_n = clip_triangle_vulkan_guard_band(
                            &cv0_val,
                            &cv1_val,
                            &cv2_val,
                            active_varyings,
                            pipe.depth_clamp_enable,
                            neg1_to_1,
                            0,
                            0,
                            flat_mask,
                            nopersp_mask,
                            clip_poly,
                        );
                        if poly_n < 3 {
                            n_clip_out += 1;
                            continue;
                        }
                        for fi in 1..(poly_n - 1) {
                            let Some(pre) = precheck_triangle(
                                clip_poly[0].pos,
                                clip_poly[fi].pos,
                                clip_poly[fi + 1].pos,
                                &viewport,
                                clip_rect,
                                cull_mode,
                                front_face,
                            ) else {
                                n_cull_empty += 1;
                                continue;
                            };
                            let tri_idx = self.alloc_tri_slot();
                            unsafe {
                                self.shared
                                    .graphics_arena
                                    .tri_pool
                                    .get_mut(tri_idx)
                                    .fill_from_prechecked(
                                        &pre,
                                        &clip_poly[0].varyings[..active_varyings],
                                        &clip_poly[fi].varyings[..active_varyings],
                                        &clip_poly[fi + 1].varyings[..active_varyings],
                                        &viewport,
                                        &rast_opts,
                                    );
                            }
                            n_surv += 1;
                            self.submit_tri_slot(tri_idx, state_slot);
                        }
                    }
                    if let Some(t0) = t_setup {
                        crate::stats::STATS
                            .tris_clipped_out
                            .fetch_add(n_clip_out, Ordering::Relaxed);
                        crate::stats::STATS
                            .tris_culled_or_empty
                            .fetch_add(n_cull_empty, Ordering::Relaxed);
                        crate::stats::STATS
                            .tris_survived
                            .fetch_add(n_surv, Ordering::Relaxed);
                        let bin_ns_delta = crate::stats::STATS
                            .cp_bin_ns
                            .load(Ordering::Relaxed)
                            .saturating_sub(bin_ns_before);
                        let setup_only_ns =
                            (t0.elapsed().as_nanos() as u64).saturating_sub(bin_ns_delta);
                        crate::stats::STATS
                            .cp_setup_ns
                            .fetch_add(setup_only_ns, Ordering::Relaxed);
                    }
                }
            }
            if let Some(t0) = t_path {
                crate::stats::PROF
                    .draw_idx_fast_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_idx_fast_cnt
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_idx_fast_tris
                    .fetch_add(par_total_tris as u64, Ordering::Relaxed);
            }
            return;
        }

        // Fast serial SOA path for TRIANGLE_STRIP (indexed or non-indexed) and non-indexed
        // TRIANGLE_LIST with large vertex counts (`count > ww_serial` or `instance_count == 1`).
        // Uses 2-vertex wave overlap for strips and reads varyings directly from SOA ONLY after
        // outcode + `precheck_triangle` pass (eliminating `ClipVertex` ring & culled copies!).
        let use_serial_strip_list_fast = (is_tri_strip || (!indexed && is_tri_list))
            && !eff_prim_restart
            && !skip_rast
            && !xfb_or_query_active
            && clip_dist_count == 0
            && cull_dist_count == 0
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
            && tris_per_inst > 0;

        if use_serial_strip_list_fast {
            let t_path = if prof_on { Some(Instant::now()) } else { None };
            let strip_step = ww_serial.saturating_sub(2).max(1) as u32;
            let list_step = ((ww_serial / 3).max(1) * 3) as u32;
            for inst_off in 0..instance_count {
                let instance_idx = first_instance.wrapping_add(inst_off);
                let mut local_v = 0u32;
                while local_v + 3 <= count {
                    let lanes = if is_tri_strip {
                        ((count - local_v) as usize).min(ww_serial)
                    } else {
                        ((count - local_v) as usize).min(list_step as usize)
                    };
                    for l in 0..lanes {
                        let e = first_elem.wrapping_add(local_v + l as u32);
                        self.state.vs_scratch.vertex_indices.0[l] = if indexed {
                            let raw = unsafe {
                                read_index_val(ib_ptr, ib_size, e, ib_is_u16, ib_is_u8)
                            };
                            (raw as i32).wrapping_add(vertex_offset)
                        } else {
                            e as i32
                        };
                    }
                    let t_vs = if stats_on { Some(Instant::now()) } else { None };
                    gather_vertex_inputs_soa_descs(
                        unsafe { &*eff_vbindings_ptr },
                        unsafe { &*eff_vattrs_ptr },
                        eff_vattr_count,
                        &vbs,
                        &self.state.vs_scratch.vertex_indices.0,
                        lanes,
                        first_instance,
                        inst_off,
                        pipe.vs.input_loc_mask,
                        pipe.vs.input_int_loc_mask,
                        &mut self.state.vs_scratch.in_attrs.0,
                    );
                    let exec_mask = if lanes == 64 {
                        u64::MAX
                    } else {
                        (1u64 << lanes) - 1
                    };
                    let mut vs_ctx = VertexWaveContext {
                        wave_width,
                        instance_index: instance_idx,
                        exec_mask,
                        vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                        in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                        out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                        out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                        descriptors: desc_ptr_for_vs,
                        push_constants: self.state.push_constants.as_ptr(),
                        push_constants_size: self.state.push_constants_size,
                        base_vertex,
                        base_instance: first_instance,
                        draw_index,
                        out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                        out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                        out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                        view_index: self.state.current_view_index,
                    };
                    unsafe { (pipe.vs.entry_fn)(&mut vs_ctx) };
                    if let Some(t0) = t_vs {
                        crate::stats::STATS.verts.fetch_add(lanes as u64, Ordering::Relaxed);
                        crate::stats::STATS
                            .cp_vs_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    if kill != crate::stats::KillStage::AfterVs {
                        let t_setup = if stats_on { Some(Instant::now()) } else { None };
                        let bin_ns_before = if stats_on {
                            crate::stats::STATS.cp_bin_ns.load(Ordering::Relaxed)
                        } else {
                            0
                        };
                        let batch_tris = if is_tri_strip { lanes - 2 } else { lanes / 3 };
                        let base_t = if is_tri_strip { local_v } else { local_v / 3 };
                        let mut n_clip_out = 0u64;
                        let mut n_cull_empty = 0u64;
                        let mut n_surv = 0u64;
                        pretransform_wave_soa(
                            &self.state.vs_scratch.out_pos.0,
                            lanes,
                            &viewport,
                            pipe.depth_clamp_enable,
                            neg1_to_1,
                            &mut self.state.vs_scratch.pre_wave,
                        );
                        for ti in 0..batch_tris {
                            let t_idx = base_t + ti as u32;
                            let (l0, l1, l2) = if is_tri_strip {
                                let a = ti;
                                let b = ti + 1;
                                let c = ti + 2;
                                if (t_idx & 1) == 0 {
                                    if pipe.provoking_vertex_last { (c, a, b) } else { (a, b, c) }
                                } else if pipe.provoking_vertex_last {
                                    (c, b, a)
                                } else {
                                    (a, c, b)
                                }
                            } else {
                                let b = ti * 3;
                                if pipe.provoking_vertex_last {
                                    (b + 2, b, b + 1)
                                } else {
                                    (b, b + 1, b + 2)
                                }
                            };
                            let oc0 = self.state.vs_scratch.pre_wave.oc[l0];
                            let oc1 = self.state.vs_scratch.pre_wave.oc[l1];
                            let oc2 = self.state.vs_scratch.pre_wave.oc[l2];
                            if (oc0 & oc1 & oc2) != 0 {
                                n_clip_out += 1;
                                continue;
                            }
                            if (oc0 | oc1 | oc2) == 0 {
                                let Some(pre) = precheck_triangle_from_wave(
                                    &self.state.vs_scratch.pre_wave,
                                    l0,
                                    l1,
                                    l2,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                ) else {
                                    n_cull_empty += 1;
                                    continue;
                                };
                                let rast_opts = RasterOptions {
                                    depth_clamp: pipe.depth_clamp_enable,
                                    depth_bias_enable: eff_depth_bias_enable,
                                    depth_bias_constant: eff_bias_const,
                                    depth_bias_slope: eff_bias_slope,
                                    depth_bias_clamp: eff_bias_clamp,
                                    depth_res_r,
                                    prim_id: t_idx,
                                    layer: 0,
                                    viewport_index: 0,
                                };
                                let tri_idx = self.alloc_tri_slot();
                                unsafe {
                                    self.shared
                                        .graphics_arena
                                        .tri_pool
                                        .get_mut(tri_idx)
                                        .fill_from_prechecked_soa(
                                            &pre,
                                            &self.state.vs_scratch.out_attrs.0,
                                            l0,
                                            l1,
                                            l2,
                                            active_varyings,
                                            &viewport,
                                            &rast_opts,
                                        );
                                }
                                n_surv += 1;
                                self.submit_tri_slot(tri_idx, state_slot);
                            } else {
                                let p0 = [
                                    self.state.vs_scratch.out_pos.0[l0],
                                    self.state.vs_scratch.out_pos.0[64 + l0],
                                    self.state.vs_scratch.out_pos.0[128 + l0],
                                    self.state.vs_scratch.out_pos.0[192 + l0],
                                ];
                                let p1 = [
                                    self.state.vs_scratch.out_pos.0[l1],
                                    self.state.vs_scratch.out_pos.0[64 + l1],
                                    self.state.vs_scratch.out_pos.0[128 + l1],
                                    self.state.vs_scratch.out_pos.0[192 + l1],
                                ];
                                let p2 = [
                                    self.state.vs_scratch.out_pos.0[l2],
                                    self.state.vs_scratch.out_pos.0[64 + l2],
                                    self.state.vs_scratch.out_pos.0[128 + l2],
                                    self.state.vs_scratch.out_pos.0[192 + l2],
                                ];
                                let rast_opts = RasterOptions {
                                    depth_clamp: pipe.depth_clamp_enable,
                                    depth_bias_enable: eff_depth_bias_enable,
                                    depth_bias_constant: eff_bias_const,
                                    depth_bias_slope: eff_bias_slope,
                                    depth_bias_clamp: eff_bias_clamp,
                                    depth_res_r,
                                    prim_id: t_idx,
                                    layer: 0,
                                    viewport_index: 0,
                                };
                                let mut c0 = ClipVertex { pos: p0, ..ClipVertex::default() };
                                let mut c1 = ClipVertex { pos: p1, ..ClipVertex::default() };
                                let mut c2 = ClipVertex { pos: p2, ..ClipVertex::default() };
                                for c in 0..active_varyings {
                                    c0.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l0];
                                    c1.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l1];
                                    c2.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + l2];
                                }
                                let poly_n = clip_triangle_vulkan_guard_band(
                                    &c0,
                                    &c1,
                                    &c2,
                                    active_varyings,
                                    pipe.depth_clamp_enable,
                                    neg1_to_1,
                                    0,
                                    0,
                                    flat_mask,
                                    nopersp_mask,
                                    clip_poly,
                                );
                                if poly_n < 3 {
                                    n_clip_out += 1;
                                } else {
                                    for fi in 1..(poly_n - 1) {
                                        let Some(pre) = precheck_triangle(
                                            clip_poly[0].pos,
                                            clip_poly[fi].pos,
                                            clip_poly[fi + 1].pos,
                                            &viewport,
                                            clip_rect,
                                            cull_mode,
                                            front_face,
                                        ) else {
                                            n_cull_empty += 1;
                                            continue;
                                        };
                                        let tri_idx = self.alloc_tri_slot();
                                        unsafe {
                                            self.shared
                                                .graphics_arena
                                                .tri_pool
                                                .get_mut(tri_idx)
                                                .fill_from_prechecked(
                                                    &pre,
                                                    &clip_poly[0].varyings[..active_varyings],
                                                    &clip_poly[fi].varyings[..active_varyings],
                                                    &clip_poly[fi + 1].varyings[..active_varyings],
                                                    &viewport,
                                                    &rast_opts,
                                                );
                                        }
                                        n_surv += 1;
                                        self.submit_tri_slot(tri_idx, state_slot);
                                    }
                                }
                            }
                        }
                        if let Some(t0) = t_setup {
                            crate::stats::STATS
                                .tris_in
                                .fetch_add(batch_tris as u64, Ordering::Relaxed);
                            crate::stats::STATS
                                .tris_clipped_out
                                .fetch_add(n_clip_out, Ordering::Relaxed);
                            crate::stats::STATS
                                .tris_culled_or_empty
                                .fetch_add(n_cull_empty, Ordering::Relaxed);
                            crate::stats::STATS
                                .tris_survived
                                .fetch_add(n_surv, Ordering::Relaxed);
                            let bin_ns_delta = crate::stats::STATS
                                .cp_bin_ns
                                .load(Ordering::Relaxed)
                                .saturating_sub(bin_ns_before);
                            let setup_only_ns =
                                (t0.elapsed().as_nanos() as u64).saturating_sub(bin_ns_delta);
                            crate::stats::STATS
                                .cp_setup_ns
                                .fetch_add(setup_only_ns, Ordering::Relaxed);
                        }
                    }
                    if is_tri_strip {
                        if lanes < ww_serial {
                            break;
                        }
                        local_v += strip_step;
                    } else {
                        local_v += lanes as u32;
                    }
                }
            }
            if let Some(t0) = t_path {
                crate::stats::PROF
                    .draw_ser_multi_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_ser_multi_cnt
                    .fetch_add(1, Ordering::Relaxed);
                crate::stats::PROF
                    .draw_ser_multi_tris
                    .fetch_add(par_total_tris as u64, Ordering::Relaxed);
            }
            return;
        }

        // General path: non-indexed draws, strips, fans, lines, points, prim restart, or clip/cull distances.
        // Uses compact uninitialized ring slots (zero 596B per-vertex memset) + outcode & precheck fast path!
        let t_path_gen = if prof_on { Some(Instant::now()) } else { None };
        let ring_verts: &mut [ClipVertex; 3] = unsafe { &mut (*cp_clip_ptr).ring_verts };
        let fan_first: &mut ClipVertex = unsafe { &mut (*cp_clip_ptr).fan_first };
        let cv_tmp: &mut ClipVertex = unsafe { &mut (*cp_clip_ptr).cv_tmp };

        #[inline(always)]
        fn copy_cv_compact(
            dst: &mut ClipVertex,
            src: &ClipVertex,
            n_var: usize,
            n_clip: usize,
            n_cull: usize,
        ) {
            dst.pos = src.pos;
            dst.point_size = src.point_size;
            dst.varyings[..n_var].copy_from_slice(&src.varyings[..n_var]);
            if n_clip > 0 {
                dst.clip_dist[..n_clip].copy_from_slice(&src.clip_dist[..n_clip]);
            }
            if n_cull > 0 {
                dst.cull_dist[..n_cull].copy_from_slice(&src.cull_dist[..n_cull]);
            }
        }

        for inst_off in 0..instance_count {
            let instance_idx = first_instance.wrapping_add(inst_off);
            let mut emitted_in_inst = 0u32;
            let mut stipple_counter = 0.0f32;

            let mut elem = 0u32;
            while elem < count {
                let lanes = ((count - elem) as usize).min(wave_width as usize);
                let mut exec_mask = if lanes == 64 {
                    u64::MAX
                } else {
                    (1u64 << lanes) - 1
                };
                let mut restart_mask = 0u64;

                for lane in 0..lanes {
                    let e = first_elem + elem + (lane as u32);
                    let vidx = if indexed {
                        let raw_u32 =
                            unsafe { read_index_val(ib_ptr, ib_size, e, ib_is_u16, ib_is_u8) };
                        let is_restart = eff_prim_restart
                            && ((ib_is_u16 && raw_u32 == 0xFFFF)
                                || (ib_is_u8 && raw_u32 == 0xFF)
                                || (!ib_is_u16 && !ib_is_u8 && raw_u32 == 0xFFFF_FFFF));
                        if is_restart {
                            restart_mask |= 1u64 << lane;
                            exec_mask &= !(1u64 << lane);
                            0
                        } else {
                            (raw_u32 as i32).wrapping_add(vertex_offset)
                        }
                    } else {
                        e as i32
                    };
                    self.state.vs_scratch.vertex_indices.0[lane] = vidx;
                    self.state.vs_scratch.out_point_size.0[lane] = 1.0;
                }

                let t_vs = if stats_on { Some(Instant::now()) } else { None };
                gather_vertex_inputs_soa_descs(
                    unsafe { &*eff_vbindings_ptr },
                    unsafe { &*eff_vattrs_ptr },
                    eff_vattr_count,
                    &vbs,
                    &self.state.vs_scratch.vertex_indices.0,
                    lanes,
                    first_instance,
                    inst_off,
                    pipe.vs.input_loc_mask,
                    pipe.vs.input_int_loc_mask,
                    &mut self.state.vs_scratch.in_attrs.0,
                );

                if exec_mask != 0 {
                    let mut vs_ctx = VertexWaveContext {
                        wave_width,
                        instance_index: instance_idx,
                        exec_mask,
                        vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                        in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                        out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                        out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                        descriptors: desc_ptr_for_vs,
                        push_constants: self.state.push_constants.as_ptr(),
                        push_constants_size: self.state.push_constants_size,
                        base_vertex,
                        base_instance: first_instance,
                        draw_index,
                        out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                        out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                        out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                        view_index: self.state.current_view_index,
                    };
                    unsafe {
                        (pipe.vs.entry_fn)(&mut vs_ctx);
                    }
                }
                if let Some(t0) = t_vs {
                    crate::stats::STATS
                        .verts
                        .fetch_add(lanes as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .cp_vs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                if (skip_rast && !xfb_or_query_active) || kill == crate::stats::KillStage::AfterVs {
                    elem += lanes as u32;
                    continue;
                }

                // Primitive assembly -> Outcode Reject -> Precheck Cull -> Clip -> Setup -> Tile Binning
                let t_asm = if stats_on { Some(Instant::now()) } else { None };
                let bin_ns_before = if stats_on {
                    crate::stats::STATS.cp_bin_ns.load(Ordering::Relaxed)
                } else {
                    0
                };
                for lane in 0..lanes {
                    if (restart_mask & (1u64 << lane)) != 0 {
                        emitted_in_inst = 0;
                        stipple_counter = 0.0;
                        continue;
                    }
                    cv_tmp.pos = [
                        self.state.vs_scratch.out_pos.0[0 * 64 + lane],
                        self.state.vs_scratch.out_pos.0[1 * 64 + lane],
                        self.state.vs_scratch.out_pos.0[2 * 64 + lane],
                        self.state.vs_scratch.out_pos.0[3 * 64 + lane],
                    ];
                    cv_tmp.point_size = self.state.vs_scratch.out_point_size.0[lane];
                    for c in 0..active_varyings {
                        cv_tmp.varyings[c] = self.state.vs_scratch.out_attrs.0[c * 64 + lane];
                    }
                    for c in 0..clip_dist_count {
                        cv_tmp.clip_dist[c] = self.state.vs_scratch.out_clip_dist.0[c * 64 + lane];
                    }
                    for c in 0..cull_dist_count {
                        cv_tmp.cull_dist[c] = self.state.vs_scratch.out_cull_dist.0[c * 64 + lane];
                    }

                    match eff_topology {
                        sys::VK_PRIMITIVE_TOPOLOGY_POINT_LIST => {
                            let cur_prim_id = prim_id;
                            prim_id = prim_id.wrapping_add(1);
                            if xfb_or_query_active {
                                let vref: [&ClipVertex; 1] = [cv_tmp];
                                self.record_xfb_clip_verts(&pipe.vs.xfb, 0, &vref, cur_prim_id);
                            }
                            if !skip_rast {
                                let rast_opts = RasterOptions {
                                    depth_clamp: pipe.depth_clamp_enable,
                                    depth_bias_enable: false,
                                    depth_bias_constant: 0.0,
                                    depth_bias_slope: 0.0,
                                    depth_bias_clamp: 0.0,
                                    depth_res_r,
                                    prim_id: cur_prim_id,
                                    layer: 0,
                                    viewport_index: 0,
                                };
                                if let Some(q) = expand_point_vulkan(
                                    cv_tmp,
                                    &viewport,
                                    pipe.depth_clamp_enable,
                                    clip_dist_count,
                                    cull_dist_count,
                                ) {
                                    self.submit_expanded_quad(
                                        &q,
                                        &viewport,
                                        clip_rect,
                                        active_varyings,
                                        &rast_opts,
                                        state_slot,
                                    );
                                }
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                        | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
                        | sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY
                        | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => {
                            let emit_line = match eff_topology {
                                sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST => {
                                    let slot = (emitted_in_inst & 1) as usize;
                                    emitted_in_inst += 1;
                                    copy_cv_compact(
                                        &mut ring_verts[slot],
                                        cv_tmp,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    slot == 1
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => {
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    if idx == 0 {
                                        copy_cv_compact(
                                            &mut ring_verts[0],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        false
                                    } else {
                                        copy_cv_compact(
                                            &mut ring_verts[1],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        true
                                    }
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => {
                                    let m = emitted_in_inst & 3;
                                    emitted_in_inst += 1;
                                    if m == 1 {
                                        copy_cv_compact(
                                            &mut ring_verts[0],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                    } else if m == 2 {
                                        copy_cv_compact(
                                            &mut ring_verts[1],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                    }
                                    m == 3
                                }
                                _ => {
                                    // VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    if idx == 1 {
                                        copy_cv_compact(
                                            &mut ring_verts[0],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        false
                                    } else if idx == 2 {
                                        copy_cv_compact(
                                            &mut ring_verts[1],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        false
                                    } else {
                                        idx >= 3
                                    }
                                }
                            };
                            if emit_line {
                                let cur_prim_id = prim_id;
                                prim_id = prim_id.wrapping_add(1);
                                if xfb_or_query_active {
                                    let vref: [&ClipVertex; 2] = [&ring_verts[0], &ring_verts[1]];
                                    self.record_xfb_clip_verts(&pipe.vs.xfb, 0, &vref, cur_prim_id);
                                }
                                if !skip_rast {
                                    let rast_opts = RasterOptions {
                                        depth_clamp: pipe.depth_clamp_enable,
                                        depth_bias_enable: false,
                                        depth_bias_constant: 0.0,
                                        depth_bias_slope: 0.0,
                                        depth_bias_clamp: 0.0,
                                        depth_res_r,
                                        prim_id: cur_prim_id,
                                        layer: 0,
                                        viewport_index: 0,
                                    };
                                    let is_strip_topo = matches!(
                                        eff_topology,
                                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
                                            | sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                                    );
                                    let cur_stipple =
                                        if is_strip_topo { stipple_counter } else { 0.0 };
                                    let (la, lb) = if pipe.provoking_vertex_last {
                                        (&ring_verts[1], &ring_verts[0])
                                    } else {
                                        (&ring_verts[0], &ring_verts[1])
                                    };
                                    if let Some((q, next_stipple)) =
                                        clip_and_expand_line_vulkan_mode(
                                            la,
                                            lb,
                                            active_varyings,
                                            &viewport,
                                            eff_line_width,
                                            pipe.depth_clamp_enable,
                                            clip_dist_count,
                                            cull_dist_count,
                                            pipe.line_rasterization_mode,
                                            cur_stipple,
                                        )
                                    {
                                        if is_strip_topo {
                                            stipple_counter = next_stipple;
                                        }
                                        self.submit_expanded_quad(
                                            &q,
                                            &viewport,
                                            clip_rect,
                                            active_varyings,
                                            &rast_opts,
                                            state_slot,
                                        );
                                    }
                                }
                                if eff_topology == sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP {
                                    let (r0, r1) = ring_verts.split_at_mut(1);
                                    copy_cv_compact(
                                        &mut r0[0],
                                        &r1[0],
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                } else if eff_topology
                                    == sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                                {
                                    let (r0, r1) = ring_verts.split_at_mut(1);
                                    copy_cv_compact(
                                        &mut r0[0],
                                        &r1[0],
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    copy_cv_compact(
                                        &mut ring_verts[1],
                                        cv_tmp,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                }
                            }
                        }
                        _ => {
                            // Zero-shift rotating ring assembly for strips/fans/lists!
                            let tri_ready: Option<(usize, usize, usize)> = match eff_topology {
                                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => {
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    let slot = (idx % 3) as usize;
                                    copy_cv_compact(
                                        &mut ring_verts[slot],
                                        cv_tmp,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    if idx < 2 {
                                        None
                                    } else {
                                        let k = idx - 2;
                                        let s0 = (k % 3) as usize;
                                        let s1 = ((k + 1) % 3) as usize;
                                        if (k & 1) == 0 {
                                            if pipe.provoking_vertex_last {
                                                Some((slot, s0, s1))
                                            } else {
                                                Some((s0, s1, slot))
                                            }
                                        } else if pipe.provoking_vertex_last {
                                            Some((slot, s1, s0))
                                        } else {
                                            Some((s0, slot, s1))
                                        }
                                    }
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => {
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    if idx == 0 {
                                        copy_cv_compact(
                                            fan_first,
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        None
                                    } else {
                                        let slot = (idx & 1) as usize;
                                        copy_cv_compact(
                                            &mut ring_verts[slot],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        if idx == 1 {
                                            None
                                        } else if pipe.provoking_vertex_last {
                                            // Vulkan §23.1.5: triangle k=(v0, v_{k+1}, v_{k+2})
                                            // provoking vertex is v_{k+2} (`slot`); cyclic shift
                                            // preserves winding.
                                            Some((slot, 3, slot ^ 1))
                                        } else {
                                            // Vulkan §23.1.5: first-vertex convention provoking
                                            // vertex for fan triangle k is v_{k+1} (`slot ^ 1`).
                                            Some((slot ^ 1, slot, 3))
                                        }
                                    }
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => {
                                    let m = emitted_in_inst % 6;
                                    emitted_in_inst += 1;
                                    if m == 0 || m == 2 || m == 4 {
                                        copy_cv_compact(
                                            &mut ring_verts[(m / 2) as usize],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        None
                                    } else if m == 5 {
                                        if pipe.provoking_vertex_last {
                                            Some((2, 0, 1))
                                        } else {
                                            Some((0, 1, 2))
                                        }
                                    } else {
                                        None
                                    }
                                }
                                sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => {
                                    let idx = emitted_in_inst;
                                    emitted_in_inst += 1;
                                    if (idx & 1) == 0 {
                                        let slot = ((idx / 2) % 3) as usize;
                                        copy_cv_compact(
                                            &mut ring_verts[slot],
                                            cv_tmp,
                                            active_varyings,
                                            clip_dist_count,
                                            cull_dist_count,
                                        );
                                        None
                                    } else if idx >= 5 {
                                        let k = (idx - 5) / 2;
                                        let s0 = (k % 3) as usize;
                                        let s1 = ((k + 1) % 3) as usize;
                                        let s2 = ((k + 2) % 3) as usize;
                                        if (k & 1) == 0 {
                                            if pipe.provoking_vertex_last {
                                                Some((s2, s0, s1))
                                            } else {
                                                Some((s0, s1, s2))
                                            }
                                        } else if pipe.provoking_vertex_last {
                                            Some((s2, s1, s0))
                                        } else {
                                            Some((s0, s2, s1))
                                        }
                                    } else {
                                        None
                                    }
                                }
                                _ => {
                                    let slot = (emitted_in_inst % 3) as usize;
                                    emitted_in_inst += 1;
                                    copy_cv_compact(
                                        &mut ring_verts[slot],
                                        cv_tmp,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    if slot == 2 {
                                        if pipe.provoking_vertex_last {
                                            Some((2, 0, 1))
                                        } else {
                                            Some((0, 1, 2))
                                        }
                                    } else {
                                        None
                                    }
                                }
                            };

                            if let Some((i0, i1, i2)) = tri_ready {
                                let get_v = |id: usize| -> &ClipVertex {
                                    if id == 3 {
                                        fan_first
                                    } else {
                                        &ring_verts[id]
                                    }
                                };
                                let tv0 = get_v(i0);
                                let tv1 = get_v(i1);
                                let tv2 = get_v(i2);
                                let cur_prim_id = prim_id;
                                prim_id = prim_id.wrapping_add(1);
                                if xfb_or_query_active {
                                    let xfb_verts: [&ClipVertex; 3] = if pipe.provoking_vertex_last {
                                        [tv1, tv2, tv0]
                                    } else {
                                        [tv0, tv1, tv2]
                                    };
                                    self.record_xfb_clip_verts(
                                        &pipe.vs.xfb,
                                        0,
                                        &xfb_verts,
                                        cur_prim_id,
                                    );
                                }
                                if skip_rast {
                                    continue;
                                }
                                let rast_opts = RasterOptions {
                                    depth_clamp: pipe.depth_clamp_enable,
                                    depth_bias_enable: eff_depth_bias_enable,
                                    depth_bias_constant: eff_bias_const,
                                    depth_bias_slope: eff_bias_slope,
                                    depth_bias_clamp: eff_bias_clamp,
                                    depth_res_r,
                                    prim_id: cur_prim_id,
                                    layer: 0,
                                    viewport_index: 0,
                                };
                                if stats_on {
                                    crate::stats::STATS
                                        .tris_in
                                        .fetch_add(1, Ordering::Relaxed);
                                }

                                let oc0 = clip_outcode_opts(tv0.pos, pipe.depth_clamp_enable, neg1_to_1);
                                let oc1 = clip_outcode_opts(tv1.pos, pipe.depth_clamp_enable, neg1_to_1);
                                let oc2 = clip_outcode_opts(tv2.pos, pipe.depth_clamp_enable, neg1_to_1);
                                let trivially_out = (oc0 & oc1 & oc2) != 0
                                    || (0..cull_dist_count).any(|k| {
                                        tv0.cull_dist[k] < 0.0
                                            && tv1.cull_dist[k] < 0.0
                                            && tv2.cull_dist[k] < 0.0
                                    });
                                if trivially_out {
                                    if stats_on {
                                        crate::stats::STATS
                                            .tris_clipped_out
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                } else if (oc0 | oc1 | oc2) == 0
                                    && (0..clip_dist_count).all(|k| {
                                        tv0.clip_dist[k] >= 0.0
                                            && tv1.clip_dist[k] >= 0.0
                                            && tv2.clip_dist[k] >= 0.0
                                    })
                                    && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
                                {
                                    if let Some(pre) = precheck_triangle(
                                        tv0.pos,
                                        tv1.pos,
                                        tv2.pos,
                                        &viewport,
                                        clip_rect,
                                        cull_mode,
                                        front_face,
                                    ) {
                                        let tri_idx = self.alloc_tri_slot();
                                        unsafe {
                                            self.shared
                                                .graphics_arena
                                                .tri_pool
                                                .get_mut(tri_idx)
                                                .fill_from_prechecked(
                                                    &pre,
                                                    &tv0.varyings[..active_varyings],
                                                    &tv1.varyings[..active_varyings],
                                                    &tv2.varyings[..active_varyings],
                                                    &viewport,
                                                    &rast_opts,
                                                );
                                        }
                                        if stats_on {
                                            crate::stats::STATS
                                                .tris_survived
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                        self.submit_tri_slot(tri_idx, state_slot);
                                    } else if stats_on {
                                        crate::stats::STATS
                                            .tris_culled_or_empty
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    let poly_n = clip_triangle_vulkan_guard_band(
                                        tv0,
                                        tv1,
                                        tv2,
                                        active_varyings,
                                        pipe.depth_clamp_enable,
                                        neg1_to_1,
                                        clip_dist_count,
                                        cull_dist_count,
                                        flat_mask,
                                        nopersp_mask,
                                        clip_poly,
                                    );
                                    if poly_n < 3 {
                                        if stats_on {
                                            crate::stats::STATS
                                                .tris_clipped_out
                                                .fetch_add(1, Ordering::Relaxed);
                                        }
                                    } else if pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL {
                                        for fi in 1..(poly_n - 1) {
                                            if let Some(pre) = precheck_triangle(
                                                clip_poly[0].pos,
                                                clip_poly[fi].pos,
                                                clip_poly[fi + 1].pos,
                                                &viewport,
                                                clip_rect,
                                                cull_mode,
                                                front_face,
                                            ) {
                                                let tri_idx = self.alloc_tri_slot();
                                                unsafe {
                                                    self.shared
                                                        .graphics_arena
                                                        .tri_pool
                                                        .get_mut(tri_idx)
                                                        .fill_from_prechecked(
                                                            &pre,
                                                            &clip_poly[0].varyings
                                                                [..active_varyings],
                                                            &clip_poly[fi].varyings
                                                                [..active_varyings],
                                                            &clip_poly[fi + 1].varyings
                                                                [..active_varyings],
                                                            &viewport,
                                                            &rast_opts,
                                                        );
                                                }
                                                if stats_on {
                                                    crate::stats::STATS
                                                        .tris_survived
                                                        .fetch_add(1, Ordering::Relaxed);
                                                }
                                                self.submit_tri_slot(tri_idx, state_slot);
                                            } else if stats_on {
                                                crate::stats::STATS
                                                    .tris_culled_or_empty
                                                    .fetch_add(1, Ordering::Relaxed);
                                            }
                                        }
                                    } else {
                                        // Check triangle face culling before non-fill decomposition.
                                        let p0 = &clip_poly[0];
                                        let p1 = &clip_poly[1];
                                        let p2 = &clip_poly[2];
                                        let sx0 = viewport.x
                                            + (p0.pos[0] / p0.pos[3] * 0.5 + 0.5) * viewport.width;
                                        let sy0 = viewport.y
                                            + (p0.pos[1] / p0.pos[3] * 0.5 + 0.5) * viewport.height;
                                        let sx1 = viewport.x
                                            + (p1.pos[0] / p1.pos[3] * 0.5 + 0.5) * viewport.width;
                                        let sy1 = viewport.y
                                            + (p1.pos[1] / p1.pos[3] * 0.5 + 0.5) * viewport.height;
                                        let sx2 = viewport.x
                                            + (p2.pos[0] / p2.pos[3] * 0.5 + 0.5) * viewport.width;
                                        let sy2 = viewport.y
                                            + (p2.pos[1] / p2.pos[3] * 0.5 + 0.5) * viewport.height;
                                        let det =
                                            (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
                                        let is_front = match front_face {
                                            FrontFace::CounterClockwise => det < 0.0,
                                            FrontFace::Clockwise => det > 0.0,
                                        };
                                        let culled = match cull_mode {
                                            CullMode::None => false,
                                            CullMode::Front => is_front,
                                            CullMode::Back => !is_front,
                                            CullMode::FrontAndBack => true,
                                        };
                                        if !culled {
                                            if pipe.polygon_mode == sys::VK_POLYGON_MODE_LINE {
                                                let edges =
                                                    [(tv0, tv1), (tv1, tv2), (tv2, tv0)];
                                                for (ea, eb) in edges {
                                                    if let Some((q, _)) =
                                                        clip_and_expand_line_vulkan_mode(
                                                            ea,
                                                            eb,
                                                            active_varyings,
                                                            &viewport,
                                                            eff_line_width,
                                                            pipe.depth_clamp_enable,
                                                            clip_dist_count,
                                                            cull_dist_count,
                                                            pipe.line_rasterization_mode,
                                                            0.0,
                                                        )
                                                    {
                                                        self.submit_expanded_quad(
                                                            &q,
                                                            &viewport,
                                                            clip_rect,
                                                            active_varyings,
                                                            &rast_opts,
                                                            state_slot,
                                                        );
                                                    }
                                                }
                                            } else {
                                                for pv in [tv0, tv1, tv2] {
                                                    if let Some(q) = expand_point_vulkan(
                                                        pv,
                                                        &viewport,
                                                        pipe.depth_clamp_enable,
                                                        clip_dist_count,
                                                        cull_dist_count,
                                                    ) {
                                                        self.submit_expanded_quad(
                                                            &q,
                                                            &viewport,
                                                            clip_rect,
                                                            active_varyings,
                                                            &rast_opts,
                                                            state_slot,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                            }
                        }
                    }
                }
                if let Some(t0) = t_asm {
                    let bin_ns_delta = crate::stats::STATS
                        .cp_bin_ns
                        .load(Ordering::Relaxed)
                        .saturating_sub(bin_ns_before);
                    let setup_only_ns =
                        (t0.elapsed().as_nanos() as u64).saturating_sub(bin_ns_delta);
                    crate::stats::STATS
                        .cp_setup_ns
                        .fetch_add(setup_only_ns, Ordering::Relaxed);
                }

                elem += lanes as u32;
            }
        }
        if let Some(t0) = t_path_gen {
            crate::stats::PROF
                .draw_generic_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            crate::stats::PROF
                .draw_generic_cnt
                .fetch_add(1, Ordering::Relaxed);
            crate::stats::PROF
                .draw_generic_tris
                .fetch_add(par_total_tris as u64, Ordering::Relaxed);
        }
    }

    /// Populate a `GraphicsDrawState` ring slot in-place for a specific framebuffer `layer`
    /// (`layer == 0` uses the base attachment pointers; `layer > 0` offsets every color/depth
    /// attachment by `layer * layer_stride`).
    #[allow(clippy::too_many_arguments)]
    fn acquire_layer_state_slot(
        &mut self,
        layer: u32,
        layer_slots: &mut [usize; 64],
        extra_layer_slots: &mut HashMap<u32, usize>,
        pipe: &Arc<GraphicsPipelineState>,
        eff_blend_constants: [f32; 4],
        eff_depth_test: bool,
        eff_depth_write: bool,
        eff_depth_cmp: sys::VkCompareOp,
        eff_stencil_test: bool,
        eff_stencil_front: StencilFaceState,
        eff_stencil_back: StencilFaceState,
        clip_rect: PixelRect,
        wave_width: u32,
    ) -> usize {
        if (layer as usize) < layer_slots.len() {
            let cached = layer_slots[layer as usize];
            if cached != usize::MAX {
                return cached;
            }
        } else if let Some(&cached) = extra_layer_slots.get(&layer) {
            return cached;
        }

        if self.state.next_gfx_state_slot >= GRAPHICS_STATE_RING_CAP {
            self.flush_and_wait_idle();
            self.state.next_gfx_state_slot = 0;
            self.invalidate_gfx_state_slot();
            layer_slots.fill(usize::MAX);
            extra_layer_slots.clear();
        }
        let slot = self.state.next_gfx_state_slot;
        self.state.next_gfx_state_slot += 1;

        let eff_color_locs = self
            .state
            .dynamic_color_att_locations
            .or(pipe.color_attachment_locations);
        let non_identity_locs = eff_color_locs.is_some_and(|locs| {
            let cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
            (0..cnt).any(|i| locs[i] != i as u32)
        });
        let is_line_draw = pipe.polygon_mode == sys::VK_POLYGON_MODE_LINE
            || pipe
                .gs
                .as_ref()
                .is_some_and(|g| matches!(g.output_topology, GeomOutputTopology::LineStrip));
        let dm = pipe.dynamic_state_mask;
        let eff_stipple_enable = is_line_draw
            && if (dm & DYN_LINE_STIPPLE_ENABLE_EXT) != 0 {
                self.state
                    .dynamic_line_stipple_enable
                    .unwrap_or(pipe.stippled_line_enable)
            } else {
                pipe.stippled_line_enable
            };
        let (eff_stipple_factor, eff_stipple_pattern) = if (dm & DYN_LINE_STIPPLE) != 0 {
            self.state
                .dynamic_line_stipple
                .unwrap_or((pipe.line_stipple_factor, pipe.line_stipple_pattern))
        } else {
            (pipe.line_stipple_factor, pipe.line_stipple_pattern)
        };

        unsafe {
            let dst_state = self.shared.graphics_arena.state_mut(slot);
            dst_state.pipeline = Some(Arc::clone(pipe));
            self.populate_descriptor_table(
                &self.state.bound_graphics_sets,
                &self.state.bound_graphics_dyn_offsets,
                self.state.push_desc_mask_gfx,
                &self.state.push_desc_gfx,
                &mut dst_state.descriptors,
                &mut dst_state.populated_buf_masks,
                &mut dst_state.populated_img_masks,
                &mut dst_state.populated_samp_masks,
                &mut dst_state.ext_desc_refs,
                &mut dst_state.inline_ubo_refs,
            );
            dst_state.push_constants = self.state.push_constants;
            dst_state.push_constants_size = self.state.push_constants_size;
            dst_state.fs_version = None;
            let rt_cnt = self.state.active_color_count.min(MAX_COLOR_ATTACHMENTS);
            dst_state.depth_target = offset_attachment_layer(&self.state.active_depth, layer);
            dst_state.blend_constants = eff_blend_constants;
            dst_state.line_stipple_enable = eff_stipple_enable;
            dst_state.line_stipple_factor = eff_stipple_factor.max(1);
            dst_state.line_stipple_pattern = eff_stipple_pattern;
            dst_state.logic_op = if (pipe.dynamic_state_mask & DYN_LOGIC_OP_EXT) != 0 {
                self.state.dynamic_logic_op.unwrap_or(pipe.logic_op)
            } else {
                pipe.logic_op
            };
            dst_state.depth_test_enable = eff_depth_test && self.state.active_depth_enabled;
            dst_state.depth_write_enable = eff_depth_write && self.state.active_depth_enabled;
            dst_state.depth_compare_op = eff_depth_cmp;
            dst_state.stencil_test_enable = eff_stencil_test && self.state.active_stencil_enabled;
            dst_state.stencil_front = eff_stencil_front;
            dst_state.stencil_back = eff_stencil_back;
            let view_ord = self.state.current_view_ord;
            dst_state.view_index = self.state.current_view_index;
            dst_state.occlusion_query_counter =
                if let Some((ref qp, qidx)) = self.state.active_occlusion_query {
                    let qi = (qidx + view_ord) as usize;
                    if qi < qp.values.len() {
                        &qp.values[qi] as *const AtomicU64
                    } else {
                        core::ptr::null()
                    }
                } else {
                    core::ptr::null()
                };
            dst_state.fs_invocations_counter =
                if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                    qp.stat_counter(
                        qidx + view_ord,
                        sys::VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT,
                    )
                    .map(|c| c as *const AtomicU64)
                    .unwrap_or(core::ptr::null())
                } else {
                    core::ptr::null()
                };
            dst_state.early_z_fn = if !dst_state.depth_target.ptr.is_null() {
                Some(resolve_early_z_fn(
                    dst_state.depth_target.format,
                    eff_depth_cmp,
                ))
            } else {
                None
            };
            dst_state.ds_wave_fn = if !dst_state.depth_target.ptr.is_null() {
                resolve_ds_wave_fn(
                    dst_state.depth_target.format,
                    dst_state.depth_test_enable,
                    dst_state.depth_write_enable,
                    eff_depth_cmp,
                    dst_state.stencil_test_enable,
                )
            } else {
                None
            };
            dst_state.rt_wave_fns = [None; MAX_COLOR_ATTACHMENTS];
            dst_state.rt_tile_fns = [None; MAX_COLOR_ATTACHMENTS];
            dst_state.depth_cache_disabled = self.state.active_depth_cache_disabled;
            dst_state.color_targets = [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS];
            if non_identity_locs {
                let locs = eff_color_locs.unwrap();
                dst_state.color_blends = [crate::graphics::ColorBlendState::default(); MAX_COLOR_ATTACHMENTS];
                dst_state.color_cache_plans = [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS];
                let mut max_loc = 0usize;
                for att_i in 0..rt_cnt {
                    let loc = locs[att_i];
                    if loc != sys::VK_ATTACHMENT_UNUSED as u32 && (loc as usize) < MAX_COLOR_ATTACHMENTS {
                        let dst_rt = loc as usize;
                        dst_state.color_targets[dst_rt] =
                            offset_attachment_layer(&self.state.active_colors[att_i], layer);
                        dst_state.color_blends[dst_rt] = pipe.blends[att_i];
                        max_loc = max_loc.max(dst_rt + 1);
                    }
                }
                dst_state.color_target_count = max_loc;
                for rt in 0..max_loc {
                    if !dst_state.color_targets[rt].ptr.is_null() {
                        dst_state.rt_wave_fns[rt] = Some(resolve_rt_wave_fn(
                            dst_state.color_targets[rt].format,
                            &dst_state.color_blends[rt],
                            pipe.logic_op_enable,
                        ));
                    }
                }
            } else {
                dst_state.color_target_count = rt_cnt;
                dst_state.color_blends = pipe.blends;
                dst_state.color_cache_plans = self.state.active_color_cache_plans;
                for rt in 0..rt_cnt {
                    dst_state.color_targets[rt] =
                        offset_attachment_layer(&self.state.active_colors[rt], layer);
                    if !dst_state.color_targets[rt].ptr.is_null() {
                        dst_state.rt_wave_fns[rt] = Some(resolve_rt_wave_fn(
                            dst_state.color_targets[rt].format,
                            &dst_state.color_blends[rt],
                            pipe.logic_op_enable,
                        ));
                        if dst_state.color_cache_plans[rt].is_cached()
                            && !dst_state.color_cache_plans[rt].is_msaa
                        {
                            dst_state.rt_tile_fns[rt] = resolve_rt_tile_fn(
                                dst_state.color_targets[rt].format,
                                &dst_state.color_blends[rt],
                                pipe.logic_op_enable,
                            );
                        }
                    }
                }
            }
            let (mut eff_sample_locs, mut sample_locs_custom) =
                self.resolve_draw_sample_locations(pipe);
            if is_line_draw
                && pipe.line_rasterization_mode == 2
                && pipe.rasterization_samples == 4
            {
                eff_sample_locs = SampleLocations::from_f32(4, &[(0.5, 0.5); 4]);
                sample_locs_custom = true;
            }
            dst_state.clip_rect = clip_rect;
            dst_state.wave_width = wave_width;
            dst_state.disable_hiz = self.state.active_fb_layers > 1;
            dst_state.rasterization_samples = pipe.rasterization_samples;
            dst_state.sample_locations = eff_sample_locs;
            dst_state.sample_locations_custom = sample_locs_custom;
            dst_state.sample_shading_enable = pipe.sample_shading_enable;
            dst_state.min_sample_shading = pipe.min_sample_shading;
            dst_state.sample_mask = pipe.sample_mask;
            dst_state.alpha_to_coverage_enable = pipe.alpha_to_coverage_enable;
            dst_state.alpha_to_one_enable = pipe.alpha_to_one_enable;
            dst_state.color0_replicate_packed =
                !self.state.active_color0_discard_on_end || self.state.active_fb_layers > 1;
            dst_state.depth_replicate_packed = !self.state.active_depth_discard_on_end
                || !self.state.active_depth_resolve.ptr.is_null()
                || !self.state.active_stencil_resolve.ptr.is_null()
                || self.state.active_fb_layers > 1;
            dst_state.disable_packed_table =
                self.state.active_fb_layers > 1 || non_identity_locs;
            let mut any_tracked_rt = false;
            for rt in 0..dst_state.color_target_count.min(MAX_COLOR_ATTACHMENTS) {
                let p = dst_state.color_targets[rt].ptr;
                if self.shared.graphics_arena.subpass_dirty.has_tracked_ptr(p) {
                    if self.state.active_fb_layers == 1 && self.state.active_view_mask == 0 {
                        any_tracked_rt = true;
                    } else {
                        self.shared.graphics_arena.subpass_dirty.invalidate_ptr(p);
                    }
                }
            }
            dst_state.track_subpass_dirty = any_tracked_rt;
            let ds_p = dst_state.depth_target.ptr;
            let stencil_may_write = dst_state.stencil_test_enable
                && ((dst_state.stencil_front.write_mask & 0xFF) != 0
                    || (dst_state.stencil_back.write_mask & 0xFF) != 0);
            let mut track_s_dirty = false;
            if stencil_may_write && self.shared.graphics_arena.stencil_dirty.has_tracked_ptr(ds_p) {
                if self.state.active_fb_layers == 1 && self.state.active_view_mask == 0 {
                    track_s_dirty = true;
                } else {
                    self.shared
                        .graphics_arena
                        .stencil_dirty
                        .invalidate_ptr(ds_p);
                }
            }
            dst_state.track_stencil_dirty = track_s_dirty;
            dst_state.subpass_inputs_use_dirty_mask =
                self.state.active_subpass_inputs_use_dirty_mask;
            if let Some(ref fs) = pipe.fs {
                fs.resolve_sampler_sites(&mut dst_state.descriptors, &self.shared.sampler_cache);
            }
        }

        if (layer as usize) < layer_slots.len() {
            layer_slots[layer as usize] = slot;
        } else {
            extra_layer_slots.insert(layer, slot);
        }
        slot
    }

    #[inline]
    fn gs_out_to_clip_vertex(
        v: &GsOutVertex,
        active_varyings: usize,
        clip_dist_count: usize,
        cull_dist_count: usize,
    ) -> ClipVertex {
        let mut cv = ClipVertex {
            pos: v.pos,
            point_size: v.point_size,
            ..ClipVertex::default()
        };
        if active_varyings > 0 {
            cv.varyings[..active_varyings].copy_from_slice(&v.attrs[..active_varyings]);
        }
        if clip_dist_count > 0 {
            cv.clip_dist[..clip_dist_count].copy_from_slice(&v.clip_dist[..clip_dist_count]);
        }
        if cull_dist_count > 0 {
            cv.cull_dist[..cull_dist_count].copy_from_slice(&v.cull_dist[..cull_dist_count]);
        }
        cv
    }

    /// Clip, cull, setup, and bin one triangle emitted by a Geometry Shader into `target_slot`.
    #[allow(clippy::too_many_arguments)]
    fn submit_gs_triangle(
        &mut self,
        tv0: &ClipVertex,
        tv1: &ClipVertex,
        tv2: &ClipVertex,
        pipe: &GraphicsPipelineState,
        viewport: &Viewport,
        clip_rect: PixelRect,
        cull_mode: CullMode,
        front_face: FrontFace,
        eff_line_width: f32,
        active_varyings: usize,
        clip_dist_count: usize,
        cull_dist_count: usize,
        rast_opts: &RasterOptions,
        target_slot: usize,
        clip_poly: &mut [ClipVertex],
        stats_on: bool,
    ) {
        if stats_on {
            crate::stats::STATS.tris_in.fetch_add(1, Ordering::Relaxed);
        }
        let oc0 = clip_outcode_opts(tv0.pos, pipe.depth_clamp_enable, viewport.negative_one_to_one);
        let oc1 = clip_outcode_opts(tv1.pos, pipe.depth_clamp_enable, viewport.negative_one_to_one);
        let oc2 = clip_outcode_opts(tv2.pos, pipe.depth_clamp_enable, viewport.negative_one_to_one);
        let trivially_out = (oc0 & oc1 & oc2) != 0
            || (0..cull_dist_count).any(|k| {
                tv0.cull_dist[k] < 0.0 && tv1.cull_dist[k] < 0.0 && tv2.cull_dist[k] < 0.0
            });
        if trivially_out {
            if stats_on {
                crate::stats::STATS
                    .tris_clipped_out
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if (oc0 | oc1 | oc2) == 0
            && (0..clip_dist_count).all(|k| {
                tv0.clip_dist[k] >= 0.0 && tv1.clip_dist[k] >= 0.0 && tv2.clip_dist[k] >= 0.0
            })
            && pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL
        {
            if let Some(pre) = precheck_triangle(
                tv0.pos,
                tv1.pos,
                tv2.pos,
                viewport,
                clip_rect,
                cull_mode,
                front_face,
            ) {
                let tri_idx = self.alloc_tri_slot();
                unsafe {
                    self.shared
                        .graphics_arena
                        .tri_pool
                        .get_mut(tri_idx)
                        .fill_from_prechecked(
                            &pre,
                            &tv0.varyings[..active_varyings],
                            &tv1.varyings[..active_varyings],
                            &tv2.varyings[..active_varyings],
                            viewport,
                            rast_opts,
                        );
                }
                if stats_on {
                    crate::stats::STATS
                        .tris_survived
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.submit_tri_slot(tri_idx, target_slot);
            } else if stats_on {
                crate::stats::STATS
                    .tris_culled_or_empty
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }

        let (flat_mask, nopersp_mask) = pipe
            .fs
            .as_ref()
            .map(|fs| (fs.flat_varying_mask, fs.nopersp_varying_mask))
            .unwrap_or((0, 0));
        let poly_n = clip_triangle_vulkan_guard_band(
            tv0,
            tv1,
            tv2,
            active_varyings,
            pipe.depth_clamp_enable,
            viewport.negative_one_to_one,
            clip_dist_count,
            cull_dist_count,
            flat_mask,
            nopersp_mask,
            clip_poly,
        );
        if poly_n < 3 {
            if stats_on {
                crate::stats::STATS
                    .tris_clipped_out
                    .fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if pipe.polygon_mode == sys::VK_POLYGON_MODE_FILL {
            for fi in 1..(poly_n - 1) {
                if let Some(pre) = precheck_triangle(
                    clip_poly[0].pos,
                    clip_poly[fi].pos,
                    clip_poly[fi + 1].pos,
                    viewport,
                    clip_rect,
                    cull_mode,
                    front_face,
                ) {
                    let tri_idx = self.alloc_tri_slot();
                    unsafe {
                        self.shared
                            .graphics_arena
                            .tri_pool
                            .get_mut(tri_idx)
                            .fill_from_prechecked(
                                &pre,
                                &clip_poly[0].varyings[..active_varyings],
                                &clip_poly[fi].varyings[..active_varyings],
                                &clip_poly[fi + 1].varyings[..active_varyings],
                                viewport,
                                rast_opts,
                            );
                    }
                    if stats_on {
                        crate::stats::STATS
                            .tris_survived
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    self.submit_tri_slot(tri_idx, target_slot);
                } else if stats_on {
                    crate::stats::STATS
                        .tris_culled_or_empty
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            let p0 = &clip_poly[0];
            let p1 = &clip_poly[1];
            let p2 = &clip_poly[2];
            let sx0 = viewport.x + (p0.pos[0] / p0.pos[3] * 0.5 + 0.5) * viewport.width;
            let sy0 = viewport.y + (p0.pos[1] / p0.pos[3] * 0.5 + 0.5) * viewport.height;
            let sx1 = viewport.x + (p1.pos[0] / p1.pos[3] * 0.5 + 0.5) * viewport.width;
            let sy1 = viewport.y + (p1.pos[1] / p1.pos[3] * 0.5 + 0.5) * viewport.height;
            let sx2 = viewport.x + (p2.pos[0] / p2.pos[3] * 0.5 + 0.5) * viewport.width;
            let sy2 = viewport.y + (p2.pos[1] / p2.pos[3] * 0.5 + 0.5) * viewport.height;
            let det = (sx1 - sx0) * (sy2 - sy0) - (sy1 - sy0) * (sx2 - sx0);
            let is_front = match front_face {
                FrontFace::CounterClockwise => det < 0.0,
                FrontFace::Clockwise => det > 0.0,
            };
            let culled = match cull_mode {
                CullMode::None => false,
                CullMode::Front => is_front,
                CullMode::Back => !is_front,
                CullMode::FrontAndBack => true,
            };
            if !culled {
                if pipe.polygon_mode == sys::VK_POLYGON_MODE_LINE {
                    for (ea, eb) in [(tv0, tv1), (tv1, tv2), (tv2, tv0)] {
                        if let Some((q, _)) = clip_and_expand_line_vulkan_mode(
                            ea,
                            eb,
                            active_varyings,
                            viewport,
                            eff_line_width,
                            pipe.depth_clamp_enable,
                            clip_dist_count,
                            cull_dist_count,
                            pipe.line_rasterization_mode,
                            0.0,
                        ) {
                            self.submit_expanded_quad(
                                &q,
                                viewport,
                                clip_rect,
                                active_varyings,
                                rast_opts,
                                target_slot,
                            );
                        }
                    }
                } else {
                    for pv in [tv0, tv1, tv2] {
                        if let Some(q) = expand_point_vulkan(
                            pv,
                            viewport,
                            pipe.depth_clamp_enable,
                            clip_dist_count,
                            cull_dist_count,
                        ) {
                            self.submit_expanded_quad(
                                &q,
                                viewport,
                                clip_rect,
                                active_varyings,
                                rast_opts,
                                target_slot,
                            );
                        }
                    }
                }
            }
        }
    }

    /// Execute `gs.invocations` Geometry Shader invocations on a single assembled input primitive
    /// and submit all emitted output primitives (Points / LineStrip / TriangleStrip) with layered
    /// framebuffer routing.
    #[allow(clippy::too_many_arguments)]
    fn run_gs_on_primitive(
        &mut self,
        prim_verts: &[GsInVertex],
        in_prim_id: u32,
        pipe: &Arc<GraphicsPipelineState>,
        gs: &CompiledGeometryShader,
        desc_ptr_for_gs: *const DescriptorTable,
        out_verts: &mut [GsOutVertex],
        layer_slots: &mut [usize; 64],
        extra_layer_slots: &mut HashMap<u32, usize>,
        eff_rasterizer_discard: bool,
        eff_line_width: f32,
        eff_depth_bias_enable: bool,
        eff_bias_const: f32,
        eff_bias_clamp: f32,
        eff_bias_slope: f32,
        eff_blend_constants: [f32; 4],
        eff_depth_test: bool,
        eff_depth_write: bool,
        eff_depth_cmp: sys::VkCompareOp,
        eff_stencil_test: bool,
        eff_stencil_front: StencilFaceState,
        eff_stencil_back: StencilFaceState,
        viewport: &Viewport,
        clip_rect: PixelRect,
        cull_mode: CullMode,
        front_face: FrontFace,
        depth_res_r: f32,
        active_varyings: usize,
        clip_dist_count: usize,
        cull_dist_count: usize,
        wave_width: u32,
        clip_poly: &mut [ClipVertex],
        stats_on: bool,
    ) {
        let fb_layers = self.state.active_fb_layers.max(1);
        let invocations = gs.invocations.max(1);
        let mut gs_ctx = GeometryWaveContext::default();
        gs_ctx.in_verts = prim_verts.as_ptr();
        gs_ctx.in_vert_count = prim_verts.len() as u32;
        gs_ctx.in_prim_id = in_prim_id;
        gs_ctx.max_vertices = gs.max_vertices;
        gs_ctx.out_varying_count = active_varyings as u32;
        gs_ctx.out_buf = out_verts.as_mut_ptr();
        gs_ctx.out_cap = out_verts.len() as u32;
        gs_ctx.descriptors = desc_ptr_for_gs;
        gs_ctx.push_constants = self.state.push_constants.as_ptr();
        gs_ctx.push_constants_size = self.state.push_constants_size;
        gs_ctx.view_index = self.state.current_view_index;
        let default_gs_layer = if self.state.active_view_mask != 0 {
            self.state.current_view_index
        } else {
            0
        };

        for inv_id in 0..invocations {
            gs_ctx.invocation_id = inv_id;
            gs_ctx.out_len = 0;
            gs_ctx.emitted_verts = 0;
            gs_ctx.cur_pos = [0.0, 0.0, 0.0, 1.0];
            if active_varyings > 0 {
                gs_ctx.cur_attrs[..active_varyings].fill(0.0);
            }
            gs_ctx.cur_clip_dist = [0.0; 8];
            gs_ctx.cur_cull_dist = [0.0; 8];
            gs_ctx.cur_point_size = 1.0;
            gs_ctx.cur_prim_id = 0;
            gs_ctx.cur_layer = default_gs_layer;
            gs_ctx.cur_viewport_index = 0;

            unsafe {
                (gs.entry_fn)(&mut gs_ctx);
            }

            let view_ord = self.state.current_view_ord;
            if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                qp.add_stat(
                    qidx + view_ord,
                    sys::VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT,
                    1,
                );
            }

            let xfb_or_query_active =
                self.state.xfb_active || self.state.has_xfb_or_pgq_queries();
            let skip_rast = eff_rasterizer_discard || clip_rect.is_empty();
            let rast_stream = pipe.rasterization_stream as usize;
            if gs_ctx.out_len == 0
                || (skip_rast && !xfb_or_query_active && self.state.active_pipe_stats_query.is_none())
            {
                continue;
            }
            let emitted = &out_verts[..(gs_ctx.out_len as usize).min(out_verts.len())];
            let mut total_gs_prims = 0u64;
            let mut rast_stream_prims = 0u64;
            match gs.output_topology {
                GeomOutputTopology::Points => {
                    for v in emitted {
                        if v.is_end_prim != 0 {
                            continue;
                        }
                        let s = (v.stream as usize).min(3);
                        total_gs_prims += 1;
                        if xfb_or_query_active {
                            self.record_xfb_gs_verts(&gs.xfb, s, &[v]);
                        }
                        if s == rast_stream && !skip_rast {
                            rast_stream_prims += 1;
                            if v.layer < fb_layers {
                                let target_slot = self.acquire_layer_state_slot(
                                    v.layer,
                                    layer_slots,
                                    extra_layer_slots,
                                    pipe,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    clip_rect,
                                    wave_width,
                                );
                                let cv = Self::gs_out_to_clip_vertex(
                                    v,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                );
                                let rast_opts = RasterOptions {
                                    depth_clamp: pipe.depth_clamp_enable,
                                    depth_bias_enable: false,
                                    depth_bias_constant: 0.0,
                                    depth_bias_slope: 0.0,
                                    depth_bias_clamp: 0.0,
                                    depth_res_r,
                                    prim_id: v.prim_id,
                                    layer: v.layer,
                                    viewport_index: v.viewport_index,
                                };
                                if let Some(q) = expand_point_vulkan(
                                    &cv,
                                    viewport,
                                    pipe.depth_clamp_enable,
                                    clip_dist_count,
                                    cull_dist_count,
                                ) {
                                    self.submit_expanded_quad(
                                        &q,
                                        viewport,
                                        clip_rect,
                                        active_varyings,
                                        &rast_opts,
                                        target_slot,
                                    );
                                }
                            }
                        }
                    }
                }
                GeomOutputTopology::LineStrip => {
                    let mut prev_by_stream: [Option<&GsOutVertex>; 4] = [None; 4];
                    let mut gs_stipple = 0.0f32;
                    for v in emitted {
                        let s = (v.stream as usize).min(3);
                        if v.is_end_prim != 0 {
                            prev_by_stream[s] = None;
                            if s == rast_stream {
                                gs_stipple = 0.0;
                            }
                            continue;
                        }
                        if let Some(p0) = prev_by_stream[s] {
                            total_gs_prims += 1;
                            if xfb_or_query_active {
                                self.record_xfb_gs_verts(&gs.xfb, s, &[p0, v]);
                            }
                            if s == rast_stream && !skip_rast {
                                rast_stream_prims += 1;
                                let (prov, other) = if pipe.provoking_vertex_last {
                                    (v, p0)
                                } else {
                                    (p0, v)
                                };
                                if prov.layer < fb_layers {
                                    let target_slot = self.acquire_layer_state_slot(
                                        prov.layer,
                                        layer_slots,
                                        extra_layer_slots,
                                        pipe,
                                        eff_blend_constants,
                                        eff_depth_test,
                                        eff_depth_write,
                                        eff_depth_cmp,
                                        eff_stencil_test,
                                        eff_stencil_front,
                                        eff_stencil_back,
                                        clip_rect,
                                        wave_width,
                                    );
                                    let la = Self::gs_out_to_clip_vertex(
                                        prov,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let lb = Self::gs_out_to_clip_vertex(
                                        other,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let rast_opts = RasterOptions {
                                        depth_clamp: pipe.depth_clamp_enable,
                                        depth_bias_enable: false,
                                        depth_bias_constant: 0.0,
                                        depth_bias_slope: 0.0,
                                        depth_bias_clamp: 0.0,
                                        depth_res_r,
                                        prim_id: prov.prim_id,
                                        layer: prov.layer,
                                        viewport_index: prov.viewport_index,
                                    };
                                    if let Some((q, next_stip)) = clip_and_expand_line_vulkan_mode(
                                        &la,
                                        &lb,
                                        active_varyings,
                                        viewport,
                                        eff_line_width,
                                        pipe.depth_clamp_enable,
                                        clip_dist_count,
                                        cull_dist_count,
                                        pipe.line_rasterization_mode,
                                        gs_stipple,
                                    ) {
                                        gs_stipple = next_stip;
                                        self.submit_expanded_quad(
                                            &q,
                                            viewport,
                                            clip_rect,
                                            active_varyings,
                                            &rast_opts,
                                            target_slot,
                                        );
                                    }
                                }
                            }
                        }
                        prev_by_stream[s] = Some(v);
                    }
                }
                GeomOutputTopology::TriangleStrip => {
                    let mut tri_prev2: [Option<&GsOutVertex>; 4] = [None; 4];
                    let mut tri_prev1: [Option<&GsOutVertex>; 4] = [None; 4];
                    let mut tri_run_len: [usize; 4] = [0; 4];
                    for v in emitted {
                        let s = (v.stream as usize).min(3);
                        if v.is_end_prim != 0 {
                            tri_run_len[s] = 0;
                            tri_prev2[s] = None;
                            tri_prev1[s] = None;
                            continue;
                        }
                        let rl = tri_run_len[s];
                        if rl >= 2 {
                            let k = rl - 2;
                            let p0 = tri_prev2[s].unwrap();
                            let p1 = tri_prev1[s].unwrap();
                            let (a, b, c) = if (k & 1) == 0 {
                                if pipe.provoking_vertex_last {
                                    (v, p0, p1)
                                } else {
                                    (p0, p1, v)
                                }
                            } else if pipe.provoking_vertex_last {
                                (v, p1, p0)
                            } else {
                                (p0, v, p1)
                            };
                            total_gs_prims += 1;
                            if xfb_or_query_active {
                                let xfb_verts = if pipe.provoking_vertex_last {
                                    [b, c, a]
                                } else {
                                    [a, b, c]
                                };
                                self.record_xfb_gs_verts(&gs.xfb, s, &xfb_verts);
                            }
                            if s == rast_stream && !skip_rast {
                                rast_stream_prims += 1;
                                if a.layer < fb_layers {
                                    let target_slot = self.acquire_layer_state_slot(
                                        a.layer,
                                        layer_slots,
                                        extra_layer_slots,
                                        pipe,
                                        eff_blend_constants,
                                        eff_depth_test,
                                        eff_depth_write,
                                        eff_depth_cmp,
                                        eff_stencil_test,
                                        eff_stencil_front,
                                        eff_stencil_back,
                                        clip_rect,
                                        wave_width,
                                    );
                                    let tv0 = Self::gs_out_to_clip_vertex(
                                        a,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let tv1 = Self::gs_out_to_clip_vertex(
                                        b,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let tv2 = Self::gs_out_to_clip_vertex(
                                        c,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                    );
                                    let rast_opts = RasterOptions {
                                        depth_clamp: pipe.depth_clamp_enable,
                                        depth_bias_enable: eff_depth_bias_enable,
                                        depth_bias_constant: eff_bias_const,
                                        depth_bias_slope: eff_bias_slope,
                                        depth_bias_clamp: eff_bias_clamp,
                                        depth_res_r,
                                        prim_id: a.prim_id,
                                        layer: a.layer,
                                        viewport_index: a.viewport_index,
                                    };
                                    self.submit_gs_triangle(
                                        &tv0,
                                        &tv1,
                                        &tv2,
                                        pipe,
                                        viewport,
                                        clip_rect,
                                        cull_mode,
                                        front_face,
                                        eff_line_width,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                        &rast_opts,
                                        target_slot,
                                        clip_poly,
                                        stats_on,
                                    );
                                }
                            }
                        }
                        tri_prev2[s] = tri_prev1[s];
                        tri_prev1[s] = Some(v);
                        tri_run_len[s] = rl + 1;
                    }
                }
            }
            if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
                let qi = qidx + view_ord;
                qp.add_stat(
                    qi,
                    sys::VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT,
                    total_gs_prims,
                );
                if !eff_rasterizer_discard && rast_stream_prims > 0 {
                    qp.add_stat(
                        qi,
                        sys::VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT,
                        rast_stream_prims,
                    );
                    qp.add_stat(
                        qi,
                        sys::VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT,
                        rast_stream_prims,
                    );
                }
            }
        }
    }

    /// Execute a full draw call through VS -> Input Primitive Assembly (all 10 Vulkan topologies
    /// including adjacency + primitive restart) -> GS (`invocations` × `EmitVertex`/`EndPrimitive`)
    /// -> Output Primitive Assembly -> Clip/Setup/Layered Binning.
    #[allow(clippy::too_many_arguments)]
    fn execute_draw_with_gs(
        &mut self,
        pipe: &Arc<GraphicsPipelineState>,
        gs: &CompiledGeometryShader,
        state_slot: usize,
        desc_ptr_for_vs: *const DescriptorTable,
        vbs: &[ResolvedVertexBuffer; 16],
        ib_ptr: *const u8,
        ib_size: u64,
        indexed: bool,
        count: u32,
        instance_count: u32,
        first_elem: u32,
        vertex_offset: i32,
        first_instance: u32,
        draw_index: u32,
        base_vertex: i32,
        eff_topology: sys::VkPrimitiveTopology,
        eff_prim_restart: bool,
        eff_rasterizer_discard: bool,
        eff_line_width: f32,
        eff_depth_bias_enable: bool,
        eff_bias_const: f32,
        eff_bias_clamp: f32,
        eff_bias_slope: f32,
        eff_blend_constants: [f32; 4],
        eff_depth_test: bool,
        eff_depth_write: bool,
        eff_depth_cmp: sys::VkCompareOp,
        eff_stencil_test: bool,
        eff_stencil_front: StencilFaceState,
        eff_stencil_back: StencilFaceState,
        viewport: &Viewport,
        clip_rect: PixelRect,
        cull_mode: CullMode,
        front_face: FrontFace,
        depth_res_r: f32,
        active_varyings: usize,
        clip_dist_count: usize,
        cull_dist_count: usize,
        wave_width: u32,
        kill: crate::stats::KillStage,
        stats_on: bool,
    ) {
        #[inline(always)]
        unsafe fn read_index_val(
            ib_ptr: *const u8,
            ib_size: u64,
            elem_idx: u32,
            is_u16: bool,
            is_u8: bool,
        ) -> u32 {
            if is_u16 {
                let off = (elem_idx as u64) * 2;
                if off + 2 <= ib_size {
                    core::ptr::read_unaligned(ib_ptr.add(off as usize) as *const u16) as u32
                } else {
                    0
                }
            } else if is_u8 {
                let off = elem_idx as u64;
                if off < ib_size {
                    *ib_ptr.add(off as usize) as u32
                } else {
                    0
                }
            } else {
                let off = (elem_idx as u64) * 4;
                if off + 4 <= ib_size {
                    core::ptr::read_unaligned(ib_ptr.add(off as usize) as *const u32)
                } else {
                    0
                }
            }
        }

        let ib_is_u16 = self.state.bound_ib_type == sys::VK_INDEX_TYPE_UINT16 as u32;
        let ib_is_u8 = self.state.bound_ib_type == sys::VK_INDEX_TYPE_UINT8 as u32;
        let desc_ptr_for_gs: *const DescriptorTable =
            &*self.state.vs_scratch.gs_descriptors as *const DescriptorTable;
        let vs_to_gs_varyings = pipe.vs.output_varying_scalars.min(MAX_VARYING_SCALARS);
        let vs_clip_n = pipe.vs.clip_distance_count.min(8);
        let vs_cull_n = pipe.vs.cull_distance_count.min(8);

        let mut run_verts = core::mem::take(&mut self.state.vs_scratch.gs_run_verts);
        let mut out_verts = core::mem::take(&mut self.state.vs_scratch.gs_out_verts);
        let needed_out_cap = ((gs.max_vertices as usize) * 3 + 16).max(32);
        if out_verts.len() < needed_out_cap {
            out_verts.resize(needed_out_cap, GsOutVertex::default());
        }

        let mut layer_slots = [usize::MAX; 64];
        let base_layer = self.state.current_view_index as usize;
        if base_layer < layer_slots.len() {
            layer_slots[base_layer] = state_slot;
        }
        let mut extra_layer_slots: HashMap<u32, usize> = HashMap::new();
        let cp_clip_ptr = get_cp_clip_scratch();
        let clip_poly: &mut [ClipVertex] = unsafe { &mut (*cp_clip_ptr).clip_poly };

        // Helper closure-style macro to flush one contiguous vertex run (between restarts/instances)
        // through Vulkan §21.1 input primitive assembly and GS invocations.
        macro_rules! flush_gs_run {
            ($in_prim_id:expr) => {{
                let n = run_verts.len();
                if n > 0 && kill != crate::stats::KillStage::AfterVs {
                    match eff_topology {
                        sys::VK_PRIMITIVE_TOPOLOGY_POINT_LIST => {
                            for i in 0..n {
                                let prim = [run_verts[i]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST => {
                            let mut i = 0;
                            while i + 1 < n {
                                let prim = [run_verts[i], run_verts[i + 1]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                                i += 2;
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => {
                            for i in 0..n.saturating_sub(1) {
                                let prim = [run_verts[i], run_verts[i + 1]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => {
                            let mut i = 0;
                            while i + 3 < n {
                                let prim = [
                                    run_verts[i],
                                    run_verts[i + 1],
                                    run_verts[i + 2],
                                    run_verts[i + 3],
                                ];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                                i += 4;
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => {
                            for i in 0..n.saturating_sub(3) {
                                let prim = [
                                    run_verts[i],
                                    run_verts[i + 1],
                                    run_verts[i + 2],
                                    run_verts[i + 3],
                                ];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => {
                            let mut i = 0;
                            while i + 2 < n {
                                let prim = [run_verts[i], run_verts[i + 1], run_verts[i + 2]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                                i += 3;
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => {
                            for p in 0..n.saturating_sub(2) {
                                // Vulkan §21.1.7: even -> (p, p+1, p+2), odd -> (p+1, p, p+2).
                                let prim = if (p & 1) == 0 {
                                    [run_verts[p], run_verts[p + 1], run_verts[p + 2]]
                                } else {
                                    [run_verts[p + 1], run_verts[p], run_verts[p + 2]]
                                };
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => {
                            for p in 0..n.saturating_sub(2) {
                                // Vulkan §21.1.8: triangle p uses (p+1, p+2, 0).
                                let prim = [run_verts[p + 1], run_verts[p + 2], run_verts[0]];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => {
                            let mut i = 0;
                            while i + 5 < n {
                                let prim = [
                                    run_verts[i],
                                    run_verts[i + 1],
                                    run_verts[i + 2],
                                    run_verts[i + 3],
                                    run_verts[i + 4],
                                    run_verts[i + 5],
                                ];
                                self.run_gs_on_primitive(
                                    &prim,
                                    $in_prim_id,
                                    pipe,
                                    gs,
                                    desc_ptr_for_gs,
                                    &mut out_verts,
                                    &mut layer_slots,
                                    &mut extra_layer_slots,
                                    eff_rasterizer_discard,
                                    eff_line_width,
                                    eff_depth_bias_enable,
                                    eff_bias_const,
                                    eff_bias_clamp,
                                    eff_bias_slope,
                                    eff_blend_constants,
                                    eff_depth_test,
                                    eff_depth_write,
                                    eff_depth_cmp,
                                    eff_stencil_test,
                                    eff_stencil_front,
                                    eff_stencil_back,
                                    viewport,
                                    clip_rect,
                                    cull_mode,
                                    front_face,
                                    depth_res_r,
                                    active_varyings,
                                    clip_dist_count,
                                    cull_dist_count,
                                    wave_width,
                                    clip_poly,
                                    stats_on,
                                );
                                $in_prim_id = $in_prim_id.wrapping_add(1);
                                i += 6;
                            }
                        }
                        sys::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => {
                            if n >= 6 {
                                let num_tris = (n - 4) / 2;
                                for p in 0..num_tris {
                                    let i = 2 * p;
                                    let v0 = i;
                                    let v2 = i + 2;
                                    let v4 = i + 4;
                                    let a01 = if p == 0 { 1 } else { i - 2 };
                                    let a12 = if i + 7 < n { i + 6 } else { i + 5 };
                                    let a20 = i + 3;
                                    // Vulkan §21.1.12 Table "Triangle Strips With Adjacency".
                                    let prim = if (p & 1) == 0 {
                                        [
                                            run_verts[v0],
                                            run_verts[a01],
                                            run_verts[v2],
                                            run_verts[a12],
                                            run_verts[v4],
                                            run_verts[a20],
                                        ]
                                    } else {
                                        [
                                            run_verts[v2],
                                            run_verts[a01],
                                            run_verts[v0],
                                            run_verts[a20],
                                            run_verts[v4],
                                            run_verts[a12],
                                        ]
                                    };
                                    self.run_gs_on_primitive(
                                        &prim,
                                        $in_prim_id,
                                        pipe,
                                        gs,
                                        desc_ptr_for_gs,
                                        &mut out_verts,
                                        &mut layer_slots,
                                        &mut extra_layer_slots,
                                        eff_rasterizer_discard,
                                        eff_line_width,
                                        eff_depth_bias_enable,
                                        eff_bias_const,
                                        eff_bias_clamp,
                                        eff_bias_slope,
                                        eff_blend_constants,
                                        eff_depth_test,
                                        eff_depth_write,
                                        eff_depth_cmp,
                                        eff_stencil_test,
                                        eff_stencil_front,
                                        eff_stencil_back,
                                        viewport,
                                        clip_rect,
                                        cull_mode,
                                        front_face,
                                        depth_res_r,
                                        active_varyings,
                                        clip_dist_count,
                                        cull_dist_count,
                                        wave_width,
                                        clip_poly,
                                        stats_on,
                                    );
                                    $in_prim_id = $in_prim_id.wrapping_add(1);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                run_verts.clear();
            }};
        }

        for inst_off in 0..instance_count {
            let instance_idx = first_instance.wrapping_add(inst_off);
            let mut in_prim_id = 0u32;
            run_verts.clear();

            let mut elem = 0u32;
            while elem < count {
                let lanes = ((count - elem) as usize).min(wave_width as usize);
                let mut exec_mask = if lanes == 64 {
                    u64::MAX
                } else {
                    (1u64 << lanes) - 1
                };
                let mut restart_mask = 0u64;

                for lane in 0..lanes {
                    let e = first_elem + elem + (lane as u32);
                    let vidx = if indexed {
                        let raw_u32 =
                            unsafe { read_index_val(ib_ptr, ib_size, e, ib_is_u16, ib_is_u8) };
                        let is_restart = eff_prim_restart
                            && ((ib_is_u16 && raw_u32 == 0xFFFF)
                                || (ib_is_u8 && raw_u32 == 0xFF)
                                || (!ib_is_u16 && !ib_is_u8 && raw_u32 == 0xFFFF_FFFF));
                        if is_restart {
                            restart_mask |= 1u64 << lane;
                            exec_mask &= !(1u64 << lane);
                            0
                        } else {
                            (raw_u32 as i32).wrapping_add(vertex_offset)
                        }
                    } else {
                        e as i32
                    };
                    self.state.vs_scratch.vertex_indices.0[lane] = vidx;
                    self.state.vs_scratch.out_point_size.0[lane] = 1.0;
                }

                let t_vs = if stats_on { Some(Instant::now()) } else { None };
                let mut gs_vb_scratch = core::mem::MaybeUninit::uninit();
                let (eff_vbindings, eff_vattrs, eff_vattr_count) =
                    self.resolve_vertex_input(pipe, &mut gs_vb_scratch);
                let gs_vb_ptr = eff_vbindings as *const [Option<VertexBindingDesc>; 16];
                let gs_va_ptr = eff_vattrs as *const [Option<VertexAttrDesc>; 16];
                gather_vertex_inputs_soa_descs(
                    unsafe { &*gs_vb_ptr },
                    unsafe { &*gs_va_ptr },
                    eff_vattr_count,
                    vbs,
                    &self.state.vs_scratch.vertex_indices.0,
                    lanes,
                    first_instance,
                    inst_off,
                    pipe.vs.input_loc_mask,
                    pipe.vs.input_int_loc_mask,
                    &mut self.state.vs_scratch.in_attrs.0,
                );

                if exec_mask != 0 {
                    let mut vs_ctx = VertexWaveContext {
                        wave_width,
                        instance_index: instance_idx,
                        exec_mask,
                        vertex_indices: self.state.vs_scratch.vertex_indices.0.as_ptr(),
                        in_attrs: self.state.vs_scratch.in_attrs.0.as_ptr(),
                        out_pos: self.state.vs_scratch.out_pos.0.as_mut_ptr(),
                        out_attrs: self.state.vs_scratch.out_attrs.0.as_mut_ptr(),
                        descriptors: desc_ptr_for_vs,
                        push_constants: self.state.push_constants.as_ptr(),
                        push_constants_size: self.state.push_constants_size,
                        base_vertex,
                        base_instance: first_instance,
                        draw_index,
                        out_point_size: self.state.vs_scratch.out_point_size.0.as_mut_ptr(),
                        out_clip_dist: self.state.vs_scratch.out_clip_dist.0.as_mut_ptr(),
                        out_cull_dist: self.state.vs_scratch.out_cull_dist.0.as_mut_ptr(),
                        view_index: self.state.current_view_index,
                    };
                    unsafe {
                        (pipe.vs.entry_fn)(&mut vs_ctx);
                    }
                }
                if let Some(t0) = t_vs {
                    crate::stats::STATS
                        .verts
                        .fetch_add(lanes as u64, Ordering::Relaxed);
                    crate::stats::STATS
                        .cp_vs_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                for lane in 0..lanes {
                    if (restart_mask & (1u64 << lane)) != 0 {
                        flush_gs_run!(in_prim_id);
                        continue;
                    }
                    let mut gv = GsInVertex {
                        pos: [
                            self.state.vs_scratch.out_pos.0[lane],
                            self.state.vs_scratch.out_pos.0[64 + lane],
                            self.state.vs_scratch.out_pos.0[128 + lane],
                            self.state.vs_scratch.out_pos.0[192 + lane],
                        ],
                        point_size: self.state.vs_scratch.out_point_size.0[lane],
                        ..GsInVertex::default()
                    };
                    for c in 0..vs_to_gs_varyings {
                        gv.attrs[c] = self.state.vs_scratch.out_attrs.0[c * 64 + lane];
                    }
                    for c in 0..vs_clip_n {
                        gv.clip_dist[c] = self.state.vs_scratch.out_clip_dist.0[c * 64 + lane];
                    }
                    for c in 0..vs_cull_n {
                        gv.cull_dist[c] = self.state.vs_scratch.out_cull_dist.0[c * 64 + lane];
                    }
                    run_verts.push(gv);
                }

                elem += lanes as u32;
            }
            flush_gs_run!(in_prim_id);
        }

        self.state.vs_scratch.gs_run_verts = run_verts;
        self.state.vs_scratch.gs_out_verts = out_verts;
    }

    /// Publish all staged 64×64 super-tile `BinBlock`s to the lock-free `SuperTileScheduler`
    /// in one batched pass (single `in_flight` update + single `wake_all`).
    fn flush_pending_rast(&mut self) {
        let dirty_n = self.state.cp_dirty_count;
        if dirty_n == 0 {
            if self.state.cp_published_since_wake > 0 {
                self.state.cp_published_since_wake = 0;
                self.shared.scheduler.wake_all();
            }
            return;
        }
        let t_bin = if crate::stats::enabled() {
            Some(Instant::now())
        } else {
            None
        };

        // First count non-empty open blocks and add in-flight work BEFORE enqueuing so
        // `in_flight_tile_waves` can never momentarily hit 0 mid-flush.
        let mut published = 0u64;
        for i in 0..dirty_n {
            let st_idx = self.state.cp_dirty_sts[i] as usize;
            if self.state.cp_open_blocks[st_idx] != NONE_IDX {
                published += 1;
            }
        }
        if published > 0 {
            self.shared.graphics_arena.add_in_flight_work(published);
        }
        for i in 0..dirty_n {
            let st_idx = self.state.cp_dirty_sts[i] as usize;
            self.state.cp_dirty_bits[st_idx >> 6] &= !(1u64 << (st_idx & 63));
            let blk_idx = self.state.cp_open_blocks[st_idx];
            if blk_idx != NONE_IDX {
                self.state.cp_open_blocks[st_idx] = NONE_IDX;
                self.shared
                    .graphics_arena
                    .st_sched
                    .enqueue_block(st_idx, blk_idx);
            }
        }
        self.state.cp_dirty_count = 0;
        let wake = published > 0 || self.state.cp_published_since_wake > 0;
        self.state.cp_published_since_wake = 0;
        self.state.cp_staged_tris = 0;
        if wake {
            self.shared.scheduler.wake_all();
        }
        if let Some(t0) = t_bin {
            crate::stats::STATS
                .cp_bin_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    fn record_xfb_primitive<F>(
        &mut self,
        layout: &XfbLayout,
        stream: usize,
        vert_count: usize,
        read_u32: F,
    ) where
        F: Fn(usize, XfbSource) -> u32,
    {
        if stream >= 4 {
            return;
        }
        let view_ord = self.state.current_view_ord as usize;
        if let Some((ref qp, qidx)) = self.state.active_prim_gen_queries[stream] {
            let qi = qidx as usize + view_ord;
            if qi < qp.values.len() {
                qp.values[qi].fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Some((ref qp, qidx)) = self.state.active_xfb_queries[stream] {
            let base = (qidx as usize + view_ord) * 2;
            if base + 1 < qp.values.len() {
                qp.values[base + 1].fetch_add(1, Ordering::Relaxed);
            }
        }
        if !self.state.xfb_active || !layout.active {
            return;
        }
        let mut any_buf = false;
        for b in 0..4usize {
            if layout.buffer_used[b]
                && layout.buffer_stream[b] as usize == stream
                && layout.buffer_strides[b] > 0
            {
                any_buf = true;
                let need = (vert_count as u64).saturating_mul(layout.buffer_strides[b] as u64);
                if self.state.xfb_ptrs[b].is_null()
                    || self.state.xfb_cursors[b].saturating_add(need) > self.state.xfb_sizes[b]
                {
                    return;
                }
            }
        }
        if !any_buf {
            return;
        }
        for vi in 0..vert_count {
            for e in &layout.entries {
                if e.stream as usize != stream {
                    continue;
                }
                let b = e.buffer as usize;
                let stride = layout.buffer_strides[b] as u64;
                if stride == 0 {
                    continue;
                }
                let dst_off = self.state.xfb_cursors[b]
                    .saturating_add((vi as u64).saturating_mul(stride))
                    .saturating_add(e.offset as u64);
                if dst_off.saturating_add(e.size as u64) <= self.state.xfb_sizes[b] {
                    let bits = read_u32(vi, e.source);
                    unsafe {
                        let ptr = self.state.xfb_ptrs[b].add(dst_off as usize);
                        if e.size == 2 {
                            core::ptr::write_unaligned(ptr as *mut u16, bits as u16);
                        } else {
                            core::ptr::write_unaligned(ptr as *mut u32, bits);
                        }
                    }
                }
            }
        }
        for b in 0..4usize {
            if layout.buffer_used[b]
                && layout.buffer_stream[b] as usize == stream
                && layout.buffer_strides[b] > 0
            {
                self.state.xfb_cursors[b] = self.state.xfb_cursors[b]
                    .saturating_add((vert_count as u64).saturating_mul(layout.buffer_strides[b] as u64));
            }
        }
        if let Some((ref qp, qidx)) = self.state.active_xfb_queries[stream] {
            let base = (qidx as usize + view_ord) * 2;
            if base < qp.values.len() {
                qp.values[base].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_xfb_clip_verts(
        &mut self,
        layout: &XfbLayout,
        stream: usize,
        verts: &[&ClipVertex],
        prim_id: u32,
    ) {
        let view_idx = self.state.current_view_index;
        self.record_xfb_primitive(layout, stream, verts.len(), |vi, src| {
            let v = verts[vi];
            match src {
                XfbSource::Varying(s) => {
                    v.varyings.get(s as usize).copied().unwrap_or(0.0).to_bits()
                }
                XfbSource::Position(c) => v.pos[c as usize].to_bits(),
                XfbSource::PointSize => v.point_size.to_bits(),
                XfbSource::ClipDistance(c) => v.clip_dist[c as usize].to_bits(),
                XfbSource::CullDistance(c) => v.cull_dist[c as usize].to_bits(),
                XfbSource::PrimitiveId => prim_id,
                XfbSource::Layer => view_idx,
                XfbSource::ViewportIndex => 0,
            }
        });
    }

    fn record_xfb_gs_verts(
        &mut self,
        layout: &XfbLayout,
        stream: usize,
        verts: &[&GsOutVertex],
    ) {
        self.record_xfb_primitive(layout, stream, verts.len(), |vi, src| {
            let v = verts[vi];
            match src {
                XfbSource::Varying(s) => v.attrs.get(s as usize).copied().unwrap_or(0.0).to_bits(),
                XfbSource::Position(c) => v.pos[c as usize].to_bits(),
                XfbSource::PointSize => v.point_size.to_bits(),
                XfbSource::ClipDistance(c) => v.clip_dist[c as usize].to_bits(),
                XfbSource::CullDistance(c) => v.cull_dist[c as usize].to_bits(),
                XfbSource::PrimitiveId => v.prim_id,
                XfbSource::Layer => v.layer,
                XfbSource::ViewportIndex => v.viewport_index,
            }
        });
    }

    fn execute_draw_indirect(
        &mut self,
        indexed: bool,
        buffer_raw: u64,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        if draw_count == 0 {
            return;
        }
        if self.state.async_mem_write_dirty {
            self.flush_and_wait_idle();
        }
        let buf_h = GenHandle(buffer_raw);
        let (buf_ptr, buf_size) = {
            let bufs = self.shared.pools.buffers.lock().unwrap();
            match bufs.get(buf_h.slot(), buf_h.generation()) {
                Some(b) if !b.bound_ptr.is_null() => (b.bound_ptr as *const u8, b.bound_size),
                _ => return,
            }
        };
        self.execute_draw_indirect_ptr(indexed, buf_ptr, buf_size, offset, draw_count, stride as u64);
    }

    fn execute_draw_indirect_ptr(
        &mut self,
        indexed: bool,
        buf_ptr: *const u8,
        buf_size: u64,
        offset: u64,
        draw_count: u32,
        stride: u64,
    ) {
        let cmd_size: u64 = if indexed { 20 } else { 16 };
        let step = stride.max(cmd_size);
        for d in 0..draw_count {
            let off = offset.saturating_add((d as u64).saturating_mul(step));
            if off.saturating_add(cmd_size) > buf_size {
                break;
            }
            if indexed {
                let cmd = unsafe {
                    core::ptr::read_unaligned(
                        buf_ptr.add(off as usize) as *const sys::VkDrawIndexedIndirectCommand
                    )
                };
                self.execute_draw(
                    true,
                    cmd.indexCount,
                    cmd.instanceCount,
                    cmd.firstIndex,
                    cmd.vertexOffset,
                    cmd.firstInstance,
                    d,
                );
            } else {
                let cmd = unsafe {
                    core::ptr::read_unaligned(
                        buf_ptr.add(off as usize) as *const sys::VkDrawIndirectCommand
                    )
                };
                self.execute_draw(
                    false,
                    cmd.vertexCount,
                    cmd.instanceCount,
                    cmd.firstVertex,
                    0,
                    cmd.firstInstance,
                    d,
                );
            }
        }
    }

    fn dispatch_compute_base(&mut self, base_wg: [u32; 3], p: CmdDispatchPayload) {
        if p.group_count_x == 0 || p.group_count_y == 0 || p.group_count_z == 0 {
            return;
        }
        let Some(shader) = self.state.bound_compute_pipeline.clone() else {
            return;
        };
        self.state.gpu_work_dirty = true;
        self.state.async_mem_write_dirty = true;

        // If the fixed state ring wraps around, drain active workers before reusing slot 0.
        if self.state.next_state_slot >= STATE_RING_CAP {
            self.shared.scheduler.wait_all_idle();
            self.state.next_state_slot = 0;
        }
        let state_slot = self.state.next_state_slot;
        self.state.next_state_slot += 1;

        let wave_width = self.shared.wave_width.lanes() as u32;
        let local_size = shader.local_size;
        let wg_invocations = local_size[0]
            .saturating_mul(local_size[1])
            .saturating_mul(local_size[2])
            .max(1);
        let total_wgs = (p.group_count_x as u64)
            .saturating_mul(p.group_count_y as u64)
            .saturating_mul(p.group_count_z as u64);
        if crate::stats::profile_enabled() {
            crate::stats::record_compute_dispatch(
                shader.entry_fn as usize,
                local_size,
                shader.has_control_barrier,
                shader.spill_frame_bytes as u32,
                total_wgs,
            );
        }
        if let Some((ref qp, qidx)) = self.state.active_pipe_stats_query {
            qp.add_stat(
                qidx,
                sys::VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT,
                total_wgs.saturating_mul(wg_invocations as u64),
            );
        }

        unsafe {
            let dst_state = self.shared.arena.state_mut(state_slot);
            dst_state.shader = Some(Arc::clone(&shader));
            self.populate_descriptor_table(
                &self.state.bound_compute_sets,
                &self.state.bound_compute_dyn_offsets,
                self.state.push_desc_mask_comp,
                &self.state.push_desc_comp,
                &mut dst_state.descriptors,
                &mut dst_state.populated_buf_masks,
                &mut dst_state.populated_img_masks,
                &mut dst_state.populated_samp_masks,
                &mut dst_state.ext_desc_refs,
                &mut dst_state.inline_ubo_refs,
            );
            let comp_bm = dst_state.populated_buf_masks;
            let comp_im = dst_state.populated_img_masks;
            shader.resolve_sampler_sites(&mut dst_state.descriptors, &self.shared.sampler_cache);
            // Invalidate tracked color_packed/depth_packed/hiz if this compute dispatch binds an
            // image/buffer overlapping any tracked attachment (note: depth/stencil images cannot be
            // written via storage images in Vulkan, so sampled D32_S8 reads never invalidate Hi-Z!).
            let c_owner = self.shared.graphics_arena.color_packed.owner_ptr();
            let d_owner = self.shared.graphics_arena.depth_packed.owner_ptr();
            let h_owner = self.shared.graphics_arena.hiz.owner_ptr();
            let sd_any = self.shared.graphics_arena.subpass_dirty.any_tracked();
            let st_any = self.shared.graphics_arena.stencil_dirty.any_tracked();
            if (c_owner | d_owner | h_owner) != 0 || sd_any || st_any {
                for s in 0..MAX_DESCRIPTOR_SETS {
                    let mut im = comp_im[s];
                    while im != 0 {
                        let b = im.trailing_zeros() as usize;
                        im &= im - 1;
                        let img = &dst_state.descriptors.images[s][b];
                        let ip = img.ptr as usize;
                        if ip != 0 && img.write_texel_fn.is_some() {
                            if ip == c_owner {
                                self.shared.graphics_arena.color_packed.invalidate_all();
                            }
                            if sd_any {
                                self.shared
                                    .graphics_arena
                                    .subpass_dirty
                                    .invalidate_ptr(img.ptr);
                            }
                        }
                    }
                    let mut bm = comp_bm[s];
                    while bm != 0 {
                        let b = bm.trailing_zeros() as usize;
                        bm &= bm - 1;
                        let buf = &dst_state.descriptors.buffers[s][b];
                        let bp = buf.ptr as usize;
                        let bend = bp.saturating_add(buf.size as usize);
                        if bp != 0 {
                            if c_owner >= bp && c_owner < bend {
                                self.shared.graphics_arena.color_packed.invalidate_all();
                            }
                            if d_owner >= bp && d_owner < bend {
                                self.shared.graphics_arena.depth_packed.invalidate_all();
                            }
                            if h_owner >= bp && h_owner < bend {
                                self.shared.graphics_arena.hiz.invalidate_all();
                            }
                            if sd_any {
                                self.shared
                                    .graphics_arena
                                    .subpass_dirty
                                    .invalidate_range(bp, bend);
                            }
                            if st_any {
                                self.shared
                                    .graphics_arena
                                    .stencil_dirty
                                    .invalidate_range(bp, bend);
                            }
                        }
                    }
                }
            }
            dst_state.push_constants = self.state.push_constants_compute;
            dst_state.push_constants_size = self.state.push_constants_compute_size;
            dst_state.base_workgroups = base_wg;
            dst_state.num_workgroups = [p.group_count_x, p.group_count_y, p.group_count_z];
            dst_state.total_wgs = total_wgs;
            dst_state.wg_invocations = wg_invocations;
            dst_state.wave_width = wave_width;
            dst_state.next_wg.store(0, Ordering::Release);
        }

        let num_workers = self.shared.arena.num_workers();

        // Tier 0 wave fan-out: when there are fewer workgroups than worker cores AND the shader
        // uses neither `OpControlBarrier` nor Workgroup LDS, fan out individual waves across CUs.
        let use_tier0_wave_fanout = !shader.has_control_barrier
            && shader.workgroup_mem_bytes == 0
            && total_wgs < (num_workers as u64)
            && wg_invocations > wave_width;

        if !use_tier0_wave_fanout {
            // Dedicated CU workgroup-pull: enqueue at most `min(total_wgs, num_workers)` CU jobs.
            // Each worker pulls workgroups atomically from `state.next_wg` with O(1) queue pressure.
            let cu_jobs = (total_wgs as usize).min(num_workers).max(1);
            for _ in 0..cu_jobs {
                let mut stage_job = StageJob {
                    epoch: self.state.epoch,
                    stage: PipelineStage::BackendShader,
                    payload_index: CU_WORKGROUP_JOB_TAG | (state_slot as u32),
                    count: 1,
                };
                loop {
                    match self.shared.scheduler.enqueue(stage_job) {
                        Ok(()) => break,
                        Err(returned) => {
                            stage_job = returned;
                            self.shared.scheduler.wake_all();
                            if let Some(j) = self.shared.scheduler.backend_shader.try_pop() {
                                self.shared
                                    .arena
                                    .execute_backend_job(self.shared.arena.cp_cu_id(), j.payload_index);
                                self.shared.scheduler.finish_inline_job();
                            } else {
                                thread::yield_now();
                            }
                        }
                    }
                }
            }
            self.shared.scheduler.wake_all();
            return;
        }

        let mut pushed_since_wake = 0u32;
        for wz in 0..p.group_count_z {
            for wy in 0..p.group_count_y {
                for wx in 0..p.group_count_x {
                    let mut base = 0u32;
                    while base < wg_invocations {
                        let lanes = (wg_invocations - base).min(wave_width);
                        let exec_mask = if lanes == 64 {
                            u64::MAX
                        } else {
                            (1u64 << lanes) - 1
                        };
                        let wave_job = ComputeWaveJob {
                            state_slot: state_slot as u32,
                            workgroup_id: [
                                base_wg[0].wrapping_add(wx),
                                base_wg[1].wrapping_add(wy),
                                base_wg[2].wrapping_add(wz),
                            ],
                            local_linear_base: base,
                            exec_mask,
                        };

                        // Acquire a free wave slot; under backpressure help drain a job inline!
                        let slot = loop {
                            if let Some(s) = self.shared.arena.alloc_wave(wave_job) {
                                break s;
                            }
                            if let Some(j) = self.shared.scheduler.backend_shader.try_pop() {
                                self.shared
                                    .arena
                                    .execute_backend_job(self.shared.arena.cp_cu_id(), j.payload_index);
                                self.shared.scheduler.finish_inline_job();
                            } else {
                                thread::yield_now();
                            }
                        };

                        let mut stage_job = StageJob {
                            epoch: self.state.epoch,
                            stage: PipelineStage::BackendShader,
                            payload_index: slot,
                            count: 1,
                        };
                        loop {
                            match self.shared.scheduler.enqueue(stage_job) {
                                Ok(()) => break,
                                Err(returned) => {
                                    stage_job = returned;
                                    self.shared.scheduler.wake_all();
                                    thread::yield_now();
                                }
                            }
                        }

                        pushed_since_wake += 1;
                        if pushed_since_wake >= 16 {
                            self.shared.scheduler.wake_all();
                            pushed_since_wake = 0;
                        }
                        base += wave_width;
                    }
                }
            }
        }
        if pushed_since_wake > 0 {
            self.shared.scheduler.wake_all();
        }
    }
}

#[repr(C)]
pub struct VrooomQueue {
    pub header: DispatchableHeader,
    pub device: *mut VrooomDevice,
    pub family_index: u32,
    pub queue_index: u32,
}

pub struct DeviceMemoryReportCallback {
    pub callback: sys::PFN_vkDeviceMemoryReportCallbackEXT,
    pub user_data: *mut c_void,
}

unsafe impl Send for DeviceMemoryReportCallback {}
unsafe impl Sync for DeviceMemoryReportCallback {}

#[repr(C)]
pub struct VrooomDevice {
    pub header: DispatchableHeader,
    pub physical_device: *const VrooomPhysicalDevice,
    pub queue: Box<VrooomQueue>,
    pub protected_queue: Box<VrooomQueue>,
    pub cp_shared: Arc<CpShared>,
    pub cp_thread: Option<JoinHandle<()>>,
    pub _workers: WorkerPool,
    pub pools: Arc<DevicePools>,
    pub memory_report_callbacks: Vec<DeviceMemoryReportCallback>,
    pub disable_pipeline_binary_internal_cache: bool,
    pub enabled_extensions: std::collections::HashSet<String>,
}

impl VrooomDevice {
    pub fn create(physical_device: *const VrooomPhysicalDevice) -> Box<Self> {
        let cfg = SchedulerConfig::default();
        let wave_width = cfg.wave_width;
        let num_workers = cfg.worker_threads;
        let scheduler = DeviceScheduler::new(cfg);
        let arena = ComputeArena::new(num_workers);
        let graphics_arena = GraphicsArena::new();
        let pools = DevicePools::new();

        let arena_for_workers = Arc::clone(&arena);
        let gfx_for_jobs = Arc::clone(&graphics_arena);

        let gfx_for_tile_run = Arc::clone(&graphics_arena);
        let gfx_for_ready = Arc::clone(&graphics_arena);
        let gfx_for_pressure = Arc::clone(&graphics_arena);
        let gfx_for_flush = Arc::clone(&graphics_arena);

        let gfx_for_ready_relaxed = Arc::clone(&graphics_arena);
        let tile_hooks = TileWorkerHooks {
            run_one_tile: Arc::new(move |worker_id| gfx_for_tile_run.run_one_tile(worker_id)),
            has_ready_tiles: Arc::new(move || gfx_for_ready.has_ready_tiles()),
            has_ready_tiles_relaxed: Arc::new(move || gfx_for_ready_relaxed.has_ready_tiles_relaxed()),
            under_pressure: Arc::new(move || gfx_for_pressure.wave_pool_under_pressure()),
            flush_worker_caches: Arc::new(move |worker_id| {
                gfx_for_flush.flush_worker_caches(worker_id);
            }),
        };

        let workers = scheduler.spawn_workers_with_tiles(
            Arc::new(move |worker_id: usize, job: StageJob| match job.stage {
                PipelineStage::BackendShader => {
                    arena_for_workers.execute_backend_job(worker_id, job.payload_index);
                }
                PipelineStage::Geometry => {
                    let pt0 = if crate::stats::profile_enabled() {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    gfx_for_jobs.execute_geom_job(worker_id, job.payload_index);
                    if let Some(t0) = pt0 {
                        crate::stats::PROF
                            .worker_geom_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        crate::stats::PROF
                            .worker_geom_jobs
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                PipelineStage::Transfer => {
                    let pt0 = if crate::stats::profile_enabled() {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    gfx_for_jobs.execute_transfer_job(job.payload_index);
                    if let Some(t0) = pt0 {
                        crate::stats::PROF
                            .worker_transfer_ns
                            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        crate::stats::PROF
                            .worker_transfer_jobs
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                _ => {}
            }),
            Some(tile_hooks),
        );

        let jit_arena = JitArenaPool::new();
        let cp_shared = Arc::new(CpShared {
            submit_ring: BoundedRing::new_boxed(),
            shutdown: AtomicBool::new(false),
            next_epoch: AtomicU64::new(1),
            completed_epoch: AtomicU64::new(0),
            submitted_count: AtomicU64::new(0),
            completed_submit_seq: AtomicU64::new(0),
            idle_waiters: AtomicU32::new(0),
            cp_sleeping: AtomicBool::new(false),
            wake_notify: WakeNotify::new(),
            idle_lock: Mutex::new(0),
            idle_cv: Condvar::new(),
            scheduler: Arc::clone(&scheduler),
            arena: Arc::clone(&arena),
            graphics_arena: Arc::clone(&graphics_arena),
            pools: Arc::clone(&pools),
            jit_arena: Arc::clone(&jit_arena),
            sampler_cache: SamplerHelperCache::new_with_arena(jit_arena),
            wave_width,
            tokens_executed: AtomicU64::new(0),
            clock_origin: Instant::now(),
        });

        let cp_clone = Arc::clone(&cp_shared);
        let cp_thread = thread::Builder::new()
            .name("vrooom-cp".to_string())
            .spawn(move || {
                let cp_open_blocks: Box<[u32; MAX_SUPER_TILES]> = vec![NONE_IDX; MAX_SUPER_TILES]
                    .into_boxed_slice()
                    .try_into()
                    .unwrap();
                let cp_dirty_sts = unsafe { box_zeroed_array::<u16, MAX_SUPER_TILES>() };
                let cp_dirty_bits = unsafe { box_zeroed_array::<u64, { MAX_SUPER_TILES / 64 }>() };
                let mut cp_state = CpState {
                    epoch: 0,
                    next_state_slot: 0,
                    next_gfx_state_slot: 0,
                    cp_open_blocks,
                    cp_dirty_sts,
                    cp_dirty_bits,
                    cp_dirty_count: 0,
                    cp_published_since_wake: 0,
                    cp_staged_tris: 0,
                    gpu_work_dirty: false,
                    async_mem_write_dirty: false,
                    device_memory: Default::default(),
                    active_color0_discard_on_end: false,
                    active_depth_discard_on_end: false,
                    active_color0_direct_resolve_ok: false,
                    active_subpass_inputs_use_dirty_mask: false,
                    bound_compute_pipeline: None,
                    bound_graphics_pipeline: None,
                    bound_compute_pipe_handle: GenHandle::NULL,
                    bound_graphics_pipe_handle: GenHandle::NULL,
                    cached_pipe_epoch: 0,
                    bound_compute_sets: [GenHandle::NULL; MAX_DESCRIPTOR_SETS],
                    bound_compute_dyn_offsets: [[0; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
                    bound_compute_dyn_mask: 0,
                    bound_graphics_sets: [GenHandle::NULL; MAX_DESCRIPTOR_SETS],
                    bound_graphics_dyn_offsets: [[0; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
                    bound_graphics_dyn_mask: 0,
                    gfx_state_dirty: true,
                    last_gfx_state_slot: None,
                    last_gfx_view_index: 0,
                    last_gfx_view_ord: 0,
                    cached_desc_epoch: 0,
                    cached_desc_buf_epoch: 0,
                    cached_gfx_set_versions: [0; MAX_DESCRIPTOR_SETS],
                    push_desc_gfx: core::array::from_fn(|_| DescriptorSetState::default()),
                    push_desc_comp: core::array::from_fn(|_| DescriptorSetState::default()),
                    push_desc_layout_gfx: [0; MAX_DESCRIPTOR_SETS],
                    push_desc_layout_comp: [0; MAX_DESCRIPTOR_SETS],
                    push_desc_mask_gfx: 0,
                    push_desc_mask_comp: 0,
                    push_inline_gfx: Box::new([[0u8; MAX_INLINE_UBO_SLAB_BYTES]; MAX_DESCRIPTOR_SETS]),
                    push_inline_comp: Box::new([[0u8; MAX_INLINE_UBO_SLAB_BYTES]; MAX_DESCRIPTOR_SETS]),
                    push_constants: [0u8; MAX_PUSH_CONSTANT_BYTES],
                    push_constants_size: 0,
                    push_constants_compute: [0u8; MAX_PUSH_CONSTANT_BYTES],
                    push_constants_compute_size: 0,
                    bound_vb_handles: [GenHandle::NULL; 16],
                    bound_vb_addrs: [0; 16],
                    bound_vb_offsets: [0; 16],
                    bound_vb_sizes: [u64::MAX; 16],
                    dynamic_vb_strides: [None; 16],
                    dynamic_vertex_bindings: [None; 16],
                    dynamic_vertex_attrs: [None; 16],
                    dynamic_vertex_attr_count: 0,
                    bound_ib_handle: GenHandle::NULL,
                    bound_ib_addr: 0,
                    bound_ib_offset: 0,
                    bound_ib_size: u64::MAX,
                    bound_ib_type: sys::VK_INDEX_TYPE_UINT32 as u32,
                    cached_vbs: [ResolvedVertexBuffer::default(); 16],
                    cached_ib: ResolvedVertexBuffer::default(),
                    cached_buf_epoch: 0,
                    vb_dirty_mask: 0,
                    ib_dirty: false,
                    dynamic_viewport: None,
                    dynamic_scissor: None,
                    dynamic_cull_mode: None,
                    dynamic_front_face: None,
                    dynamic_blend_constants: None,
                    dynamic_line_width: None,
                    dynamic_line_stipple: None,
                    dynamic_line_stipple_enable: None,
                    dynamic_color_att_locations: None,
                    dynamic_depth_bias: None,
                    dynamic_topology: None,
                    dynamic_depth_test_enable: None,
                    dynamic_depth_write_enable: None,
                    dynamic_depth_compare_op: None,
                    dynamic_stencil_test_enable: None,
                    dynamic_stencil_cmp_mask_front: None,
                    dynamic_stencil_cmp_mask_back: None,
                    dynamic_stencil_write_mask_front: None,
                    dynamic_stencil_write_mask_back: None,
                    dynamic_stencil_ref_front: None,
                    dynamic_stencil_ref_back: None,
                    dynamic_stencil_op_front: None,
                    dynamic_stencil_op_back: None,
                    dynamic_rasterizer_discard_enable: None,
                    dynamic_depth_bias_enable: None,
                    dynamic_primitive_restart_enable: None,
                    dynamic_logic_op: None,
                    dynamic_depth_bounds_test_enable: None,
                    dynamic_depth_bounds: None,
                    dynamic_sample_locations: None,
                    subpass_sample_locations: [None; MAX_SUBPASSES],
                    active_colors: [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS],
                    active_color_views: [GenHandle::NULL; MAX_COLOR_ATTACHMENTS],
                    active_color_resolves: [ActiveAttachment::default(); MAX_COLOR_ATTACHMENTS],
                    active_color_resolve_views: [GenHandle::NULL; MAX_COLOR_ATTACHMENTS],
                    active_color_resolve_modes: [sys::VK_RESOLVE_MODE_NONE; MAX_COLOR_ATTACHMENTS],
                    active_color_cache_plans: [ColorCachePlan::UNCACHED; MAX_COLOR_ATTACHMENTS],
                    active_depth_cache_disabled: false,
                    active_has_uncached_rt: false,
                    active_color_count: 0,
                    active_depth: ActiveAttachment::default(),
                    active_depth_enabled: false,
                    active_stencil_enabled: false,
                    active_depth_resolve: ActiveAttachment::default(),
                    active_stencil_resolve: ActiveAttachment::default(),
                    active_depth_resolve_mode: sys::VK_RESOLVE_MODE_NONE,
                    active_stencil_resolve_mode: sys::VK_RESOLVE_MODE_NONE,
                    active_rp: None,
                    active_fb: None,
                    active_fb_layers: 1,
                    active_view_mask: 0,
                    current_view_index: 0,
                    current_view_ord: 0,
                    active_subpass: 0,
                    active_occlusion_query: None,
                    active_pipe_stats_query: None,
                    active_prim_gen_queries: [None, None, None, None],
                    active_xfb_queries: [None, None, None, None],
                    xfb_active: false,
                    xfb_ptrs: [core::ptr::null_mut(); 4],
                    xfb_sizes: [0; 4],
                    xfb_cursors: [0; 4],
                    render_area: PixelRect::default(),
                    vs_scratch: VsScratch::new(),
                    exec_cmd_depth: 0,
                };
                let pkt_waits_ready = |pkt: &SubmitPacket| -> bool {
                    for i in 0..pkt.wait_sem_count {
                        if let Some(ref sem) = pkt.wait_semaphores[i] {
                            if sem.is_timeline() {
                                if sem.get_counter_value() < pkt.wait_values[i] {
                                    return false;
                                }
                            } else if !sem.is_binary_ready_nonblocking() {
                                return false;
                            }
                        }
                    }
                    for (sem, val) in &pkt.extra_waits {
                        if sem.is_timeline() {
                            if sem.get_counter_value() < *val {
                                return false;
                            }
                        } else if !sem.is_binary_ready_nonblocking() {
                            return false;
                        }
                    }
                    true
                };
                let mut deferred: Vec<SubmitPacket> = Vec::new();
                let mut completed_seqs: std::collections::BTreeSet<u64> =
                    std::collections::BTreeSet::new();
                let mut contiguous_retired: u64 = 0;
                while !cp_clone.shutdown.load(Ordering::Acquire) {
                    // Drain newly arrived submits into `deferred` whenever deferred is non-empty
                    // or a newly popped packet's waits (timeline OR binary) aren't yet ready.
                    let next_pkt: Option<SubmitPacket> = if deferred.is_empty() {
                        if let Some(pkt) = cp_clone.submit_ring.try_pop() {
                            if !pkt_waits_ready(&pkt) {
                                deferred.push(pkt);
                                None
                            } else {
                                Some(pkt)
                            }
                        } else {
                            None
                        }
                    } else {
                        while let Some(pkt) = cp_clone.submit_ring.try_pop() {
                            deferred.push(pkt);
                        }
                        // Strict per-queue FIFO: a later submit on the same `queue_index`
                        // can NEVER leapfrog an earlier blocked submit (including submitCount==0).
                        let mut blocked_queues: u64 = 0;
                        let mut ready_idx: Option<usize> = None;
                        for (idx, pkt) in deferred.iter().enumerate() {
                            let qbit = 1u64 << (pkt.queue_index & 63);
                            if (blocked_queues & qbit) != 0 {
                                continue;
                            }
                            if pkt_waits_ready(pkt) {
                                ready_idx = Some(idx);
                                break;
                            }
                            blocked_queues |= qbit;
                        }
                        ready_idx.map(|idx| deferred.remove(idx))
                    };
                    if let Some(pkt) = next_pkt {
                        let sub_prof_t0 = if crate::stats::profile_enabled() {
                            Some(Instant::now())
                        } else {
                            None
                        };
                        let wsem_t0 = sub_prof_t0;
                        for i in 0..pkt.wait_sem_count {
                            if let Some(ref sem) = pkt.wait_semaphores[i] {
                                if !sem.is_timeline() {
                                    sem.wait_and_consume(&cp_clone.shutdown);
                                }
                            }
                        }
                        for (sem, _) in &pkt.extra_waits {
                            if !sem.is_timeline() {
                                sem.wait_and_consume(&cp_clone.shutdown);
                            }
                        }
                        if let Some(t0) = wsem_t0 {
                            crate::stats::PROF
                                .cp_wait_sem_ns
                                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        cp_state.epoch = pkt.epoch;
                        let has_cmds = pkt.cmd_count > 0 || !pkt.extra_cmds.is_empty();
                        // O(1) generation bump at submission boundary so any external CPU/GPU
                        // updates between vkQueueSubmit calls are always visible without stale tiles.
                        if has_cmds {
                            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                        }
                        let mut executed = 0u64;
                        if has_cmds {
                            let mut sink = CpTokenSink {
                                shared: &cp_clone,
                                state: &mut cp_state,
                            };
                            for i in 0..pkt.cmd_count {
                                let cb_ptr = pkt.cmd_buffers[i];
                                if !cb_ptr.is_null() {
                                    let cb = unsafe { &*cb_ptr };
                                    if !cb.tokens.is_empty() {
                                        executed += execute_chunk_threaded(&cb.tokens, &mut sink);
                                    }
                                }
                            }
                            for &cb_ptr in &pkt.extra_cmds {
                                if !cb_ptr.is_null() {
                                    let cb = unsafe { &*cb_ptr };
                                    if !cb.tokens.is_empty() {
                                        executed += execute_chunk_threaded(&cb.tokens, &mut sink);
                                    }
                                }
                            }
                            sink.flush_pending_rast();
                        }
                        if cp_state.gpu_work_dirty
                            || cp_state.cp_dirty_count > 0
                            || cp_state.cp_published_since_wake > 0
                            || cp_clone.graphics_arena.screen_cache.has_dirty()
                            || cp_clone.graphics_arena.fast_clear.color.is_active()
                            || cp_clone.graphics_arena.fast_clear.depth.is_active()
                        {
                            cp_clone.graphics_arena.flush_worker_caches(CP_WORKER_ID);
                            // Drain all compute, raster, and fragment tile waves spawned by this
                            // submission before retiring the epoch and signaling semaphores/VkFence.
                            let prof_t0 = if crate::stats::profile_enabled() {
                                Some(Instant::now())
                            } else {
                                None
                            };
                            cp_clone.wait_all_work_idle();
                            // Safe quiescent point: advance double-buffered JIT/sampler retirement epochs.
                            cp_clone.sampler_cache.advance_epoch();
                            cp_clone.jit_arena.advance_epoch();
                            if let Some(t0) = prof_t0 {
                                crate::stats::PROF
                                    .cp_wait_submit_ns
                                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                crate::stats::PROF
                                    .cp_wait_submit_calls
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            {
                                let sink = CpTokenSink {
                                    shared: &cp_clone,
                                    state: &mut cp_state,
                                };
                                sink.flush_screen_tile_caches(ScreenCacheFlushOpts::default());
                            }
                            cp_state.active_color0_direct_resolve_ok = false;
                            cp_state.active_subpass_inputs_use_dirty_mask = false;
                            unsafe {
                                cp_clone.graphics_arena.fast_clear.resolve_all();
                            }
                            cp_state.gpu_work_dirty = false;
                            cp_state.async_mem_write_dirty = false;
                        }
                        cp_state.next_state_slot = 0;
                        cp_state.next_gfx_state_slot = 0;
                        cp_state.gfx_state_dirty = true;
                        cp_state.last_gfx_state_slot = None;

                        cp_clone
                            .tokens_executed
                            .fetch_add(executed, Ordering::Release);
                        cp_clone
                            .completed_epoch
                            .fetch_max(pkt.epoch, Ordering::AcqRel);
                        if let Some(t0) = sub_prof_t0 {
                            crate::stats::PROF
                                .cp_submit_wall_ns
                                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            crate::stats::PROF.cp_submits.fetch_add(1, Ordering::Relaxed);
                        }
                        for i in 0..pkt.signal_sem_count {
                            if let Some(ref sem) = pkt.signal_semaphores[i] {
                                if sem.is_timeline() {
                                    sem.signal_timeline(pkt.signal_values[i]);
                                } else {
                                    sem.signal();
                                }
                            }
                        }
                        for (sem, val) in &pkt.extra_signals {
                            if sem.is_timeline() {
                                sem.signal_timeline(*val);
                            } else {
                                sem.signal();
                            }
                        }
                        if let Some(fence) = pkt.fence {
                            fence.signal();
                        }
                        // Advance `idle_lock` strictly along the contiguous retired submit_seq
                        // watermark so `vkDeviceWaitIdle` can never return while an earlier
                        // deferred submit on another queue still holds raw command buffer ptrs.
                        if pkt.submit_seq == contiguous_retired + 1 {
                            contiguous_retired += 1;
                            while completed_seqs.remove(&(contiguous_retired + 1)) {
                                contiguous_retired += 1;
                            }
                        } else if pkt.submit_seq > contiguous_retired + 1 {
                            completed_seqs.insert(pkt.submit_seq);
                        }
                        cp_clone
                            .completed_submit_seq
                            .store(contiguous_retired, Ordering::Release);
                        core::sync::atomic::fence(Ordering::SeqCst);
                        if cp_clone.idle_waiters.load(Ordering::Relaxed) > 0 {
                            let mut idle = cp_clone.idle_lock.lock().unwrap();
                            if contiguous_retired > *idle {
                                *idle = contiguous_retired;
                                cp_clone.idle_cv.notify_all();
                            }
                        }
                        continue;
                    }
                    let seq = cp_clone.wake_notify.lock.lock().unwrap();
                    cp_clone.cp_sleeping.store(true, Ordering::SeqCst);
                    if !cp_clone.shutdown.load(Ordering::Acquire)
                        && cp_clone.submit_ring.approx_len() == 0
                    {
                        if deferred.is_empty() {
                            let guard = cp_clone.wake_notify.cv.wait(seq).unwrap();
                            drop(guard);
                        } else {
                            let (guard, _) = cp_clone
                                .wake_notify
                                .cv
                                .wait_timeout(seq, Duration::from_millis(1))
                                .unwrap();
                            drop(guard);
                        }
                    }
                    cp_clone.cp_sleeping.store(false, Ordering::Relaxed);
                }
            })
            .expect("failed to spawn vrooom command processor thread");

        let queue = Box::new(VrooomQueue {
            header: DispatchableHeader::new(),
            device: core::ptr::null_mut(),
            family_index: 0,
            queue_index: 0,
        });
        let protected_queue = Box::new(VrooomQueue {
            header: DispatchableHeader::new(),
            device: core::ptr::null_mut(),
            family_index: 0,
            queue_index: 1,
        });

        let mut dev = Box::new(VrooomDevice {
            header: DispatchableHeader::new(),
            physical_device,
            queue,
            protected_queue,
            cp_shared,
            cp_thread: Some(cp_thread),
            _workers: workers,
            pools,
            memory_report_callbacks: Vec::new(),
            disable_pipeline_binary_internal_cache: false,
            enabled_extensions: std::collections::HashSet::new(),
        });
        let dev_ptr: *mut VrooomDevice = &mut *dev;
        dev.queue.device = dev_ptr;
        dev.protected_queue.device = dev_ptr;
        dev
    }
}

impl Drop for VrooomDevice {
    fn drop(&mut self) {
        self.cp_shared.shutdown.store(true, Ordering::Release);
        self.cp_shared.wake_notify.notify_all();
        if let Some(h) = self.cp_thread.take() {
            let _ = h.join();
        }
        // Release hot shader/sampler caches and advance double-buffered retirement epochs
        // so all JIT slabs unmap cleanly on device destruction.
        self.cp_shared.sampler_cache.advance_epoch();
        self.cp_shared.sampler_cache.advance_epoch();
        self.cp_shared.jit_arena.advance_epoch();
        self.cp_shared.jit_arena.advance_epoch();
        self.cp_shared.jit_arena.clear_hot_shader_caches();
        if crate::stats::profile_enabled() {
            crate::stats::prof_touch_origin(self.cp_shared.scheduler.config.worker_threads);
            crate::stats::prof_add_sched_idle(
                self.cp_shared.scheduler.worker_spin_ns.load(Ordering::Relaxed),
                self.cp_shared.scheduler.worker_sleep_ns.load(Ordering::Relaxed),
                self.cp_shared.scheduler.worker_sleep_count.load(Ordering::Relaxed),
            );
        }
        vrooom_jit::SharedCachePool::discard_idle_textures_if_init();
        crate::stats::dump_profile();
        vrooom_jit::hist::dump_workload_histograms_on_drop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_wait_many_any_wakes_immediately_and_shared_deadline() {
        let wake = WakeNotify::new();
        let f0 = Arc::new(FenceState::new_with_export_and_wake(
            false,
            0,
            Some(Arc::clone(&wake)),
        ));
        let f1 = Arc::new(FenceState::new_with_export_and_wake(
            false,
            0,
            Some(Arc::clone(&wake)),
        ));
        let f1_sig = Arc::clone(&f1);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            f1_sig.signal();
        });
        let t0 = Instant::now();
        // wait_all = false MUST wake promptly when f1 signals while f0 stays unsignaled!
        let ok_any = FenceState::wait_many(
            &[Arc::clone(&f0), Arc::clone(&f1)],
            false,
            5_000_000_000,
            &wake,
        );
        let elapsed_any = t0.elapsed();
        handle.join().unwrap();
        assert!(ok_any, "wait_many(wait_all=false) must succeed when fence 1 signals");
        assert!(
            elapsed_any < Duration::from_secs(2),
            "wait_many(wait_all=false) stalled waiting on fence 0: {elapsed_any:?}"
        );

        // wait_all = true with f0 still unsignaled must respect shared deadline and return false.
        let t1 = Instant::now();
        let ok_all = FenceState::wait_many(
            &[Arc::clone(&f0), Arc::clone(&f1)],
            true,
            25_000_000, // 25ms
            &wake,
        );
        assert!(!ok_all);
        assert!(t1.elapsed() < Duration::from_secs(1));
    }
}
