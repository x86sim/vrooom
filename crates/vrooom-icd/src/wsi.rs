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

//! Window System Integration (WSI) & `VK_KHR_swapchain` for VROOOM:
//! - Priority 1: Wayland (`zwp_linux_dmabuf_v1` via zero-copy `/dev/udmabuf` with
//!   automatic `wl_shm` fallback, or forced `wl_shm` via `VROOOM_WSI_SHM=1`).
//! - Priority 2: Headless (`VK_EXT_headless_surface`) backed by page-aligned `mmap`.

use core::ffi::c_void;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(all(not(target_os = "android"), feature = "wsi"))]
use std::sync::OnceLock;
use std::sync::{Arc, Condvar, Mutex};
use vrooom_sched::PoisonExt;

use crate::device::FenceState;
use vrooom_vk::{sys, GenHandle};

pub const VK_KHR_XLIB_SURFACE_EXTENSION_NAME: &str = "VK_KHR_xlib_surface";
pub const VK_KHR_XLIB_SURFACE_SPEC_VERSION: u32 = 6;

/// Bit-exact `VkIcdSurfaceXlib` layout from Khronos `vk_icd.h` (64-bit LP64).
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkIcdSurfaceXlib {
    pub base: sys::VkIcdSurfaceBase,
    pub dpy: *mut c_void,
    pub window: libc::c_ulong,
}

/// Bit-exact `VkXlibSurfaceCreateInfoKHR` layout from Khronos `vulkan_xlib.h` (64-bit LP64).
#[allow(dead_code)]
#[repr(C)]
#[derive(Copy, Clone)]
pub(crate) struct VkXlibSurfaceCreateInfoKHR {
    pub s_type: sys::VkStructureType,
    pub p_next: *const c_void,
    pub flags: sys::VkFlags,
    pub dpy: *mut c_void,
    pub window: libc::c_ulong,
}

/// Resolve an Xlib `Display*` to its underlying `xcb_connection_t*` via `XGetXCBConnection`
/// from `libX11-xcb.so.1` (loaded dynamically so no extra link-time Xlib dependency is required).
#[cfg(all(not(target_os = "android"), feature = "wsi"))]
pub unsafe fn xlib_display_to_xcb(dpy: *mut c_void) -> *mut sys::xcb_connection_t {
    if dpy.is_null() {
        return core::ptr::null_mut();
    }
    type XGetXcbConnFn = unsafe extern "C" fn(*mut c_void) -> *mut sys::xcb_connection_t;
    static FN_CACHE: OnceLock<Option<XGetXcbConnFn>> = OnceLock::new();
    let func = *FN_CACHE.get_or_init(|| {
        let mut sym = libc::dlsym(libc::RTLD_DEFAULT, c"XGetXCBConnection".as_ptr());
        if sym.is_null() {
            let handle = libc::dlopen(
                c"libX11-xcb.so.1".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            );
            if !handle.is_null() {
                sym = libc::dlsym(handle, c"XGetXCBConnection".as_ptr());
            }
        }
        if sym.is_null() {
            None
        } else {
            Some(core::mem::transmute::<*mut c_void, XGetXcbConnFn>(sym))
        }
    });
    match func {
        Some(f) => f(dpy),
        None => core::ptr::null_mut(),
    }
}

pub const MAX_SWAPCHAINS: usize = 32;
pub const MAX_SWAPCHAIN_IMAGES: usize = 8;

#[cfg(all(not(target_os = "android"), feature = "wsi"))]
#[repr(C)]
struct VrooomWlSwapchain {
    _opaque: [u8; 0],
}

#[cfg(all(not(target_os = "android"), feature = "wsi"))]
#[repr(C)]
struct VrooomXcbSwapchain {
    _opaque: [u8; 0],
}

#[cfg(all(not(target_os = "android"), feature = "wsi"))]
extern "C" {
    fn vrooom_xcb_get_window_size(
        conn: *mut sys::xcb_connection_t,
        window: sys::xcb_window_t,
        out_w: *mut u32,
        out_h: *mut u32,
    ) -> i32;

    fn vrooom_xcb_query_present_supported(
        conn: *mut sys::xcb_connection_t,
        window: sys::xcb_window_t,
        force_no_present: i32,
    ) -> i32;

    fn vrooom_xcb_swapchain_create(
        conn: *mut sys::xcb_connection_t,
        window: sys::xcb_window_t,
        width: u32,
        height: u32,
        vk_format: u32,
        image_count: u32,
        has_scaling: i32,
        present_mode: i32,
        force_no_present: i32,
    ) -> *mut VrooomXcbSwapchain;

    fn vrooom_xcb_swapchain_destroy(sc: *mut VrooomXcbSwapchain);

    fn vrooom_xcb_swapchain_using_shm(sc: *const VrooomXcbSwapchain) -> i32;

    fn vrooom_xcb_swapchain_using_present(sc: *const VrooomXcbSwapchain) -> i32;

    fn vrooom_xcb_swapchain_set_present_mode(sc: *mut VrooomXcbSwapchain, present_mode: i32);

    fn vrooom_xcb_swapchain_get_image(
        sc: *const VrooomXcbSwapchain,
        index: u32,
        out_ptr: *mut *mut c_void,
        out_size: *mut usize,
        out_stride: *mut u32,
    ) -> u32;

    fn vrooom_xcb_swapchain_try_acquire(
        sc: *mut VrooomXcbSwapchain,
        out_index: *mut u32,
        out_fd: *mut i32,
        out_presented_count: *mut u32,
        out_event_epoch: *mut u64,
        out_has_pending_seq: *mut i32,
    ) -> i32;

    fn vrooom_xcb_swapchain_probe_liveness(sc: *mut VrooomXcbSwapchain) -> i32;

    fn vrooom_xcb_swapchain_get_progress(
        sc: *mut VrooomXcbSwapchain,
        out_completed_sbc: *mut u32,
        out_idle_serials: *mut u32,
        out_fd: *mut i32,
        out_event_epoch: *mut u64,
    ) -> i32;

    fn vrooom_xcb_swapchain_release(sc: *mut VrooomXcbSwapchain, index: u32);

    fn vrooom_xcb_swapchain_present(
        sc: *mut VrooomXcbSwapchain,
        index: u32,
        out_serial: *mut u32,
    ) -> i32;
}

#[cfg(all(not(target_os = "android"), feature = "wsi"))]
pub unsafe fn xcb_query_present_supported(
    conn: *mut sys::xcb_connection_t,
    window: sys::xcb_window_t,
) -> bool {
    let force_no_present = i32::from(
        std::env::var("VROOOM_WSI_NO_PRESENT")
            .ok()
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
    );
    vrooom_xcb_query_present_supported(conn, window, force_no_present) != 0
}

#[cfg(all(not(target_os = "android"), feature = "wsi"))]
pub unsafe fn xcb_get_window_size(
    conn: *mut sys::xcb_connection_t,
    window: sys::xcb_window_t,
) -> Option<(u32, u32)> {
    let mut w = 0u32;
    let mut h = 0u32;
    if vrooom_xcb_get_window_size(conn, window, &mut w, &mut h) != 0 {
        Some((w.max(1), h.max(1)))
    } else {
        None
    }
}

#[cfg(all(not(target_os = "android"), feature = "wsi"))]
extern "C" {
    fn vrooom_wl_swapchain_create(
        dpy: *mut sys::wl_display,
        surface: *mut sys::wl_surface,
        width: u32,
        height: u32,
        vk_format: u32,
        image_count: u32,
        use_vsync: i32,
        opaque: i32,
        force_shm: i32,
    ) -> *mut VrooomWlSwapchain;

    fn vrooom_wl_swapchain_destroy(sc: *mut VrooomWlSwapchain);

    fn vrooom_wl_swapchain_using_dmabuf(sc: *const VrooomWlSwapchain) -> i32;

    fn vrooom_wl_swapchain_get_image(
        sc: *const VrooomWlSwapchain,
        index: u32,
        out_ptr: *mut *mut c_void,
        out_size: *mut usize,
        out_stride: *mut u32,
    ) -> u32;

    fn vrooom_wl_swapchain_acquire(
        sc: *mut VrooomWlSwapchain,
        timeout_ns: u64,
        out_index: *mut u32,
    ) -> i32;

    fn vrooom_wl_swapchain_release(sc: *mut VrooomWlSwapchain, index: u32);

    fn vrooom_wl_swapchain_present(sc: *mut VrooomWlSwapchain, index: u32) -> i32;

    fn vrooom_wl_query_surface_formats(dpy: *mut sys::wl_display, force_shm: i32) -> u32;
}

/// Query supported Wayland surface format family bitmask:
/// bit 0 = BGRA8, bit 1 = RGBA8, bit 2 = A2B10G10R10, bit 3 = R16G16B16A16_SFLOAT.
#[cfg(all(not(target_os = "android"), feature = "wsi"))]
pub unsafe fn wl_query_surface_formats(dpy: *mut sys::wl_display) -> u32 {
    if dpy.is_null() {
        return 0xFu32;
    }
    let force_shm = std::env::var("VROOOM_WSI_SHM")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    vrooom_wl_query_surface_formats(dpy, i32::from(force_shm))
}

pub struct SwapchainImageMemory {
    pub ptr: *mut u8,
    pub size: usize,
    pub stride: u32,
}

struct HeadlessSwapchain {
    ptrs: [*mut u8; MAX_SWAPCHAIN_IMAGES],
    sizes: [usize; MAX_SWAPCHAIN_IMAGES],
    count: usize,
    next_idx: usize,
}

impl Drop for HeadlessSwapchain {
    fn drop(&mut self) {
        for i in 0..self.count {
            if !self.ptrs[i].is_null() && self.sizes[i] > 0 {
                unsafe {
                    libc::munmap(self.ptrs[i] as *mut c_void, self.sizes[i]);
                }
            }
        }
    }
}

#[cfg(target_os = "android")]
struct AndroidWindowSwapchain {
    window: *mut crate::android::ANativeWindow,
    ptrs: [*mut u8; MAX_SWAPCHAIN_IMAGES],
    sizes: [usize; MAX_SWAPCHAIN_IMAGES],
    bpp: usize,
    stride: u32,
    width: u32,
    height: u32,
    count: usize,
    next_idx: usize,
}

#[cfg(target_os = "android")]
impl Drop for AndroidWindowSwapchain {
    fn drop(&mut self) {
        for i in 0..self.count {
            if !self.ptrs[i].is_null() && self.sizes[i] > 0 {
                unsafe {
                    libc::munmap(self.ptrs[i] as *mut c_void, self.sizes[i]);
                }
            }
        }
        if !self.window.is_null() {
            unsafe { crate::android::ANativeWindow_release(self.window) };
            self.window = core::ptr::null_mut();
        }
    }
}

enum SwapchainBackend {
    #[cfg(all(not(target_os = "android"), feature = "wsi"))]
    Wayland(*mut VrooomWlSwapchain),
    #[cfg(all(not(target_os = "android"), feature = "wsi"))]
    Xcb(*mut VrooomXcbSwapchain),
    #[cfg(target_os = "android")]
    Android(AndroidWindowSwapchain),
    Headless(HeadlessSwapchain),
    /// Explicitly torn down during `vkDestroySwapchainKHR` before returning to the app
    /// so cloned `Arc<SwapchainState>` holders (e.g. `pump_xpresent_swapchains`) can
    /// never touch freed native WSI handles (`xcb_connection_t *` / `wl_display *`).
    Destroyed,
}

impl Drop for SwapchainBackend {
    fn drop(&mut self) {
        match *self {
            #[cfg(all(not(target_os = "android"), feature = "wsi"))]
            Self::Wayland(ptr) => {
                if !ptr.is_null() {
                    unsafe {
                        vrooom_wl_swapchain_destroy(ptr);
                    }
                }
            }
            #[cfg(all(not(target_os = "android"), feature = "wsi"))]
            Self::Xcb(ptr) => {
                if !ptr.is_null() {
                    unsafe {
                        vrooom_xcb_swapchain_destroy(ptr);
                    }
                }
            }
            #[cfg(target_os = "android")]
            Self::Android(_) => {}
            Self::Headless(_) | Self::Destroyed => {}
        }
    }
}

#[derive(Default)]
pub struct SwapchainTimingState {
    pub last_present_id: u64,
    pub last_present_time_ns: u64,
    pub past_google: VecDeque<sys::VkPastPresentationTimingGOOGLE>,
    pub destroyed: bool,
    /// Pending XPresent `(serial, vk_present_id)` pairs awaiting `COMPLETE_NOTIFY`.
    pub pending_present_ids: VecDeque<(u32, u64)>,
    /// Pending XPresent `(serial, image_idx, fence, device_counter)` awaiting `IDLE`/`COMPLETE`.
    pub pending_present_fences: VecDeque<(u32, usize, Arc<FenceState>, Arc<AtomicUsize>)>,
}

impl SwapchainTimingState {
    fn signal_all_pending_fences(&mut self) {
        while let Some((_, _, fence, counter)) = self.pending_present_fences.pop_front() {
            fence.signal();
            counter.fetch_sub(1, Ordering::AcqRel);
        }
        // Drop uncompleted present IDs WITHOUT advancing `last_present_id`, so
        // `vkWaitForPresentKHR` returns `OUT_OF_DATE` / `SURFACE_LOST` rather than
        // falsely succeeding on an uncompleted present.
        self.pending_present_ids.clear();
    }
}

pub struct SwapchainState {
    pub width: u32,
    pub height: u32,
    pub format: sys::VkFormat,
    pub image_count: usize,
    pub image_handles: [GenHandle; MAX_SWAPCHAIN_IMAGES],
    /// Backing `(base_va, byte_size)` spans for each swapchain image, retained directly on
    /// `SwapchainState` so `vkDestroySwapchainKHR` always scrubs them even if a client
    /// prematurely called `vkDestroyImage` on a swapchain image handle.
    pub image_spans: [(u64, u64); MAX_SWAPCHAIN_IMAGES],
    pub using_dmabuf: bool,
    pub using_present: bool,
    backend: Mutex<SwapchainBackend>,
    acquire_cv: Condvar,
    pub timing: Mutex<SwapchainTimingState>,
    present_cv: Condvar,
}

impl Drop for SwapchainState {
    fn drop(&mut self) {
        if let Ok(mut t) = self.timing.lock() {
            t.destroyed = true;
            t.signal_all_pending_fences();
            self.present_cv.notify_all();
        }
        self.acquire_cv.notify_all();
    }
}

unsafe impl Send for SwapchainState {}
unsafe impl Sync for SwapchainState {}

impl SwapchainState {
    #[cfg(all(not(target_os = "android"), feature = "wsi"))]
    pub unsafe fn create_wayland(
        dpy: *mut sys::wl_display,
        surface: *mut sys::wl_surface,
        width: u32,
        height: u32,
        format: sys::VkFormat,
        requested_count: u32,
        present_mode: sys::VkPresentModeKHR,
        composite_alpha: sys::VkCompositeAlphaFlagBitsKHR,
    ) -> Option<(Self, Vec<SwapchainImageMemory>)> {
        let count = requested_count.clamp(2, MAX_SWAPCHAIN_IMAGES as u32);
        let use_vsync = i32::from(
            present_mode == sys::VK_PRESENT_MODE_FIFO_KHR
                || present_mode == sys::VK_PRESENT_MODE_FIFO_RELAXED_KHR
                || present_mode == sys::VK_PRESENT_MODE_FIFO_LATEST_READY_KHR,
        );
        let opaque = i32::from(composite_alpha == sys::VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR);
        let force_shm = i32::from(
            std::env::var("VROOOM_WSI_SHM")
                .ok()
                .as_deref()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
        );

        let raw = vrooom_wl_swapchain_create(
            dpy,
            surface,
            width,
            height,
            format as u32,
            count,
            use_vsync,
            opaque,
            force_shm,
        );
        if raw.is_null() {
            return None;
        }
        let using_dmabuf = vrooom_wl_swapchain_using_dmabuf(raw) != 0;

        let mut mems = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let mut size: usize = 0;
            let mut stride: u32 = 0;
            if vrooom_wl_swapchain_get_image(raw, i, &mut ptr, &mut size, &mut stride) == 0
                || ptr.is_null()
            {
                vrooom_wl_swapchain_destroy(raw);
                return None;
            }
            mems.push(SwapchainImageMemory {
                ptr: ptr as *mut u8,
                size,
                stride,
            });
        }

        let sc = Self {
            width,
            height,
            format,
            image_count: count as usize,
            image_handles: [GenHandle::NULL; MAX_SWAPCHAIN_IMAGES],
            image_spans: [(0, 0); MAX_SWAPCHAIN_IMAGES],
            using_dmabuf,
            using_present: false,
            backend: Mutex::new(SwapchainBackend::Wayland(raw)),
            acquire_cv: Condvar::new(),
            timing: Mutex::new(SwapchainTimingState::default()),
            present_cv: Condvar::new(),
        };
        Some((sc, mems))
    }

    #[cfg(all(not(target_os = "android"), feature = "wsi"))]
    pub unsafe fn create_xcb(
        conn: *mut sys::xcb_connection_t,
        window: sys::xcb_window_t,
        width: u32,
        height: u32,
        format: sys::VkFormat,
        requested_count: u32,
        has_scaling: bool,
        present_mode: sys::VkPresentModeKHR,
    ) -> Option<(Self, Vec<SwapchainImageMemory>)> {
        let count = requested_count.clamp(2, MAX_SWAPCHAIN_IMAGES as u32);
        let force_no_present = i32::from(
            std::env::var("VROOOM_WSI_NO_PRESENT")
                .ok()
                .as_deref()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
        );
        let raw = vrooom_xcb_swapchain_create(
            conn,
            window,
            width,
            height,
            format as u32,
            count,
            i32::from(has_scaling),
            present_mode as i32,
            force_no_present,
        );
        if raw.is_null() {
            return None;
        }
        let using_shm = vrooom_xcb_swapchain_using_shm(raw) != 0;
        let using_present = vrooom_xcb_swapchain_using_present(raw) != 0;

        let mut mems = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let mut size: usize = 0;
            let mut stride: u32 = 0;
            if vrooom_xcb_swapchain_get_image(raw, i, &mut ptr, &mut size, &mut stride) == 0
                || ptr.is_null()
            {
                vrooom_xcb_swapchain_destroy(raw);
                return None;
            }
            mems.push(SwapchainImageMemory {
                ptr: ptr as *mut u8,
                size,
                stride,
            });
        }

        let sc = Self {
            width,
            height,
            format,
            image_count: count as usize,
            image_handles: [GenHandle::NULL; MAX_SWAPCHAIN_IMAGES],
            image_spans: [(0, 0); MAX_SWAPCHAIN_IMAGES],
            using_dmabuf: using_shm,
            using_present,
            backend: Mutex::new(SwapchainBackend::Xcb(raw)),
            acquire_cv: Condvar::new(),
            timing: Mutex::new(SwapchainTimingState::default()),
            present_cv: Condvar::new(),
        };
        Some((sc, mems))
    }

    #[cfg(target_os = "android")]
    pub unsafe fn create_android(
        window: *mut crate::android::ANativeWindow,
        width: u32,
        height: u32,
        format: sys::VkFormat,
        requested_count: u32,
    ) -> Option<(Self, Vec<SwapchainImageMemory>)> {
        if window.is_null() {
            return None;
        }
        let ahb_fmt = crate::android::vk_format_to_ahb_format(format) as i32;
        if crate::android::ANativeWindow_setBuffersGeometry(
            window,
            width as i32,
            height as i32,
            ahb_fmt,
        ) != 0
        {
            return None;
        }
        let count = (requested_count.clamp(2, MAX_SWAPCHAIN_IMAGES as u32)) as usize;
        let bpp = vrooom_vk::formats::format_info(format)
            .map(|fi| fi.block_size.max(1) as u32)
            .unwrap_or(4);
        let stride = (width.checked_mul(bpp)?.checked_add(63)? & !63).max(64);
        let raw_bytes = (stride as usize).checked_mul(height as usize)?;
        let alloc_size = crate::device::try_align_up_page(raw_bytes)?;
        // Acquire window reference only after fallible geometry/size checks succeed, so
        // `AndroidWindowSwapchain`'s `Drop` impl always balances `ANativeWindow_acquire`.
        crate::android::ANativeWindow_acquire(window);
        let mut aw = AndroidWindowSwapchain {
            window,
            ptrs: [core::ptr::null_mut(); MAX_SWAPCHAIN_IMAGES],
            sizes: [0; MAX_SWAPCHAIN_IMAGES],
            bpp: bpp as usize,
            stride,
            width,
            height,
            count: 0,
            next_idx: 0,
        };
        let mut mems = Vec::with_capacity(count);
        for i in 0..count {
            let ptr = libc::mmap(
                core::ptr::null_mut(),
                alloc_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return None;
            }
            aw.ptrs[i] = ptr as *mut u8;
            aw.sizes[i] = alloc_size;
            aw.count = i + 1;
            mems.push(SwapchainImageMemory {
                ptr: ptr as *mut u8,
                size: alloc_size,
                stride,
            });
        }
        let sc = Self {
            width,
            height,
            format,
            image_count: count,
            image_handles: [GenHandle::NULL; MAX_SWAPCHAIN_IMAGES],
            image_spans: [(0, 0); MAX_SWAPCHAIN_IMAGES],
            using_dmabuf: false,
            using_present: false,
            backend: Mutex::new(SwapchainBackend::Android(aw)),
            acquire_cv: Condvar::new(),
            timing: Mutex::new(SwapchainTimingState::default()),
            present_cv: Condvar::new(),
        };
        Some((sc, mems))
    }

    pub fn create_headless(
        width: u32,
        height: u32,
        format: sys::VkFormat,
        requested_count: u32,
    ) -> Option<(Self, Vec<SwapchainImageMemory>)> {
        let count = (requested_count.clamp(2, MAX_SWAPCHAIN_IMAGES as u32)) as usize;
        let bpp = vrooom_vk::formats::format_info(format)
            .map(|fi| fi.block_size.max(1) as u32)
            .unwrap_or(4);
        let stride = (width.checked_mul(bpp)?.checked_add(63)? & !63).max(64);
        let raw_bytes = (stride as usize).checked_mul(height as usize)?;
        let alloc_size = crate::device::try_align_up_page(raw_bytes)?;

        let mut hl = HeadlessSwapchain {
            ptrs: [core::ptr::null_mut(); MAX_SWAPCHAIN_IMAGES],
            sizes: [0; MAX_SWAPCHAIN_IMAGES],
            count: 0,
            next_idx: 0,
        };
        let mut mems = Vec::with_capacity(count);
        for i in 0..count {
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
            hl.ptrs[i] = ptr as *mut u8;
            hl.sizes[i] = alloc_size;
            hl.count = i + 1;
            mems.push(SwapchainImageMemory {
                ptr: ptr as *mut u8,
                size: alloc_size,
                stride,
            });
        }

        let sc = Self {
            width,
            height,
            format,
            image_count: count,
            image_handles: [GenHandle::NULL; MAX_SWAPCHAIN_IMAGES],
            image_spans: [(0, 0); MAX_SWAPCHAIN_IMAGES],
            using_dmabuf: false,
            using_present: false,
            backend: Mutex::new(SwapchainBackend::Headless(hl)),
            acquire_cv: Condvar::new(),
            timing: Mutex::new(SwapchainTimingState::default()),
            present_cv: Condvar::new(),
        };
        Some((sc, mems))
    }

    #[cfg(all(not(target_os = "android"), feature = "wsi"))]
    #[inline]
    fn serial_reached(cur: u32, target: u32) -> bool {
        cur != 0 && cur.wrapping_sub(target) < 0x8000_0000
    }

    /// Pump non-blocking XPresent events and advance `VK_KHR_present_wait` /
    /// `VkSwapchainPresentFenceInfoKHR` state without nesting `backend` and `timing` locks.
    pub fn pump_xpresent_progress(&self) -> (i32, i32, u64) {
        #[cfg(all(not(target_os = "android"), feature = "wsi"))]
        {
            if !self.using_present {
                return (0, -1, 0);
            }
            let mut completed_sbc = 0u32;
            let mut idle_serials = [0u32; MAX_SWAPCHAIN_IMAGES];
            let mut fd = -1i32;
            let mut epoch = 0u64;
            let rc = {
                let mut guard = self.backend.lock().unpoisoned();
                match &mut *guard {
                    SwapchainBackend::Xcb(raw) => unsafe {
                        vrooom_xcb_swapchain_get_progress(
                            *raw,
                            &mut completed_sbc,
                            idle_serials.as_mut_ptr(),
                            &mut fd,
                            &mut epoch,
                        )
                    },
                    SwapchainBackend::Destroyed => 2,
                    _ => 0,
                }
            };
            let mut t = self.timing.lock().unpoisoned();
            let err_or_dead = rc != 0 || t.destroyed;
            let mut notify_present = false;
            while let Some(&(ser, pid)) = t.pending_present_ids.front() {
                if Self::serial_reached(completed_sbc, ser) {
                    t.pending_present_ids.pop_front();
                    if pid > t.last_present_id {
                        t.last_present_id = pid;
                        notify_present = true;
                    }
                } else {
                    break;
                }
            }
            if err_or_dead && !t.pending_present_ids.is_empty() {
                // Do not advance `last_present_id` on SURFACE_LOST / OUT_OF_DATE / destroy;
                // wake waiters so they observe the error instead of returning false VK_SUCCESS.
                t.pending_present_ids.clear();
                notify_present = true;
            }
            if notify_present {
                self.present_cv.notify_all();
            }
            let mut idx = 0usize;
            while idx < t.pending_present_fences.len() {
                let (ser, img_idx, _, _) = &t.pending_present_fences[idx];
                let img_idle = idle_serials.get(*img_idx).copied().unwrap_or(0);
                if err_or_dead
                    || Self::serial_reached(img_idle, *ser)
                    || Self::serial_reached(completed_sbc, *ser)
                {
                    if let Some((_, _, fence, counter)) = t.pending_present_fences.remove(idx) {
                        fence.signal();
                        counter.fetch_sub(1, Ordering::AcqRel);
                    }
                } else {
                    idx += 1;
                }
            }
            (rc, fd, epoch)
        }
        #[cfg(not(all(not(target_os = "android"), feature = "wsi")))]
        {
            (0, -1, 0)
        }
    }

    /// Issue a synchronous X11 liveness probe (`xcb_get_geometry`) if the XPresent backend is live.
    pub fn probe_xpresent_liveness(&self) -> i32 {
        #[cfg(all(not(target_os = "android"), feature = "wsi"))]
        {
            if !self.using_present {
                return 0;
            }
            let mut guard = self.backend.lock().unpoisoned();
            match &mut *guard {
                SwapchainBackend::Xcb(raw) => unsafe { vrooom_xcb_swapchain_probe_liveness(*raw) },
                SwapchainBackend::Destroyed => 2,
                _ => 0,
            }
        }
        #[cfg(not(all(not(target_os = "android"), feature = "wsi")))]
        {
            0
        }
    }

    pub fn acquire_next_image(&self, timeout_ns: u64) -> Result<u32, sys::VkResult> {
        #[cfg(all(not(target_os = "android"), feature = "wsi"))]
        if self.using_present {
            let start = std::time::Instant::now();
            let deadline = if timeout_ns == 0 || timeout_ns == u64::MAX {
                None
            } else {
                start.checked_add(std::time::Duration::from_nanos(timeout_ns))
            };
            let mut empty_spins = 0u32;
            let mut last_progress = start;
            loop {
                let mut idx = 0u32;
                let mut fd = -1i32;
                let mut presented = 0u32;
                let mut epoch_before = 0u64;
                let rc = {
                    let mut guard = self.backend.lock().unpoisoned();
                    let rc = match &mut *guard {
                        SwapchainBackend::Xcb(raw) => unsafe {
                            vrooom_xcb_swapchain_try_acquire(
                                *raw,
                                &mut idx,
                                &mut fd,
                                &mut presented,
                                &mut epoch_before,
                                core::ptr::null_mut(),
                            )
                        },
                        SwapchainBackend::Destroyed => 2,
                        _ => -1,
                    };
                    if rc == 3 && presented == 0 {
                        if timeout_ns == 0 {
                            return Err(sys::VK_NOT_READY);
                        }
                        if self.timing.lock().unpoisoned().destroyed {
                            return Err(sys::VK_ERROR_OUT_OF_DATE_KHR);
                        }
                        // All images are currently acquired by the app; release `backend` lock
                        // while waiting for another thread to present or release an image.
                        if let Some(dl) = deadline {
                            let now = std::time::Instant::now();
                            if now >= dl {
                                return Err(sys::VK_TIMEOUT);
                            }
                            let _ = self
                                .acquire_cv
                                .wait_timeout(guard, dl.saturating_duration_since(now))
                                .unpoisoned();
                            last_progress = std::time::Instant::now();
                            continue;
                        } else {
                            drop(self.acquire_cv.wait(guard).unpoisoned());
                            last_progress = std::time::Instant::now();
                            continue;
                        }
                    }
                    rc
                };

                // Keep present_wait / present_fence progress synced after pumping XCB events.
                if rc == 0 || rc == 2 || rc == -2 {
                    let _ = self.pump_xpresent_progress();
                }

                match rc {
                    0 => return Ok(idx),
                    2 => return Err(sys::VK_ERROR_OUT_OF_DATE_KHR),
                    -2 => return Err(sys::VK_ERROR_SURFACE_LOST_KHR),
                    3 => {
                        if timeout_ns == 0 {
                            return Err(sys::VK_NOT_READY);
                        }
                        if self.timing.lock().unpoisoned().destroyed {
                            return Err(sys::VK_ERROR_OUT_OF_DATE_KHR);
                        }
                        let mut wait_ms = 5i32;
                        let mut rem_ns = u64::MAX;
                        if let Some(dl) = deadline {
                            let now = std::time::Instant::now();
                            if now >= dl {
                                return Err(sys::VK_TIMEOUT);
                            }
                            rem_ns = dl
                                .saturating_duration_since(now)
                                .as_nanos()
                                .min(u64::MAX as u128) as u64;
                            let rem_ms =
                                (rem_ns / 1_000_000) + u64::from((rem_ns % 1_000_000) != 0);
                            wait_ms = rem_ms.clamp(1, 5) as i32;
                        }
                        // Run periodic liveness probe BEFORE `poll()` so frequent signals (`EINTR`)
                        // can never starve detection of a destroyed/resized X11 window.
                        if presented > 0
                            && last_progress.elapsed() >= std::time::Duration::from_millis(50)
                        {
                            let probe_rc = self.probe_xpresent_liveness();
                            if probe_rc != 0 {
                                let _ = self.pump_xpresent_progress();
                                return Err(if probe_rc == -2 {
                                    sys::VK_ERROR_SURFACE_LOST_KHR
                                } else {
                                    sys::VK_ERROR_OUT_OF_DATE_KHR
                                });
                            }
                            last_progress = std::time::Instant::now();
                        }
                        // Poll the XCB socket WITHOUT holding `self.backend` so concurrent
                        // `vkQueuePresentKHR` / `vkReleaseSwapchainImagesKHR` never deadlock.
                        if fd < 0 {
                            return Err(sys::VK_ERROR_SURFACE_LOST_KHR);
                        }
                        let mut pfd = libc::pollfd {
                            fd,
                            events: libc::POLLIN,
                            revents: 0,
                        };
                        let pr = unsafe { libc::poll(&mut pfd, 1, wait_ms) };
                        if pr < 0 {
                            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                            if err == libc::EINTR {
                                continue;
                            }
                            return Err(sys::VK_ERROR_SURFACE_LOST_KHR);
                        }
                        if pr > 0 && (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) != 0 {
                            return Err(sys::VK_ERROR_SURFACE_LOST_KHR);
                        }
                        let (prc, _, epoch_after) = self.pump_xpresent_progress();
                        if prc == -2 {
                            return Err(sys::VK_ERROR_SURFACE_LOST_KHR);
                        }
                        if prc == 2 {
                            return Err(sys::VK_ERROR_OUT_OF_DATE_KHR);
                        }
                        if epoch_after != epoch_before {
                            empty_spins = 0;
                            last_progress = std::time::Instant::now();
                        } else if pr > 0 {
                            empty_spins = empty_spins.saturating_add(1);
                            if empty_spins >= 2 {
                                let sleep_ns = rem_ns.min(500_000);
                                std::thread::sleep(std::time::Duration::from_nanos(sleep_ns));
                            }
                        }
                    }
                    _ => return Err(sys::VK_ERROR_OUT_OF_DATE_KHR),
                }
            }
        }

        let mut guard = self.backend.lock().unpoisoned();
        let _ = timeout_ns;
        match &mut *guard {
            #[cfg(all(not(target_os = "android"), feature = "wsi"))]
            SwapchainBackend::Wayland(raw) => {
                let mut idx = 0u32;
                let rc = unsafe { vrooom_wl_swapchain_acquire(*raw, timeout_ns, &mut idx) };
                match rc {
                    0 => Ok(idx),
                    1 => Err(sys::VK_TIMEOUT),
                    _ => Err(sys::VK_ERROR_OUT_OF_DATE_KHR),
                }
            }
            #[cfg(all(not(target_os = "android"), feature = "wsi"))]
            SwapchainBackend::Xcb(raw) => {
                let mut idx = 0u32;
                let rc = unsafe {
                    vrooom_xcb_swapchain_try_acquire(
                        *raw,
                        &mut idx,
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                    )
                };
                match rc {
                    0 => Ok(idx),
                    -2 => Err(sys::VK_ERROR_SURFACE_LOST_KHR),
                    _ => Err(sys::VK_ERROR_OUT_OF_DATE_KHR),
                }
            }
            #[cfg(target_os = "android")]
            SwapchainBackend::Android(aw) => {
                let idx = aw.next_idx as u32;
                aw.next_idx = (aw.next_idx + 1) % aw.count;
                Ok(idx)
            }
            SwapchainBackend::Headless(hl) => {
                let idx = hl.next_idx as u32;
                hl.next_idx = (hl.next_idx + 1) % hl.count;
                Ok(idx)
            }
            SwapchainBackend::Destroyed => Err(sys::VK_ERROR_OUT_OF_DATE_KHR),
        }
    }

    pub fn present_with_serial(&self, image_index: u32) -> (sys::VkResult, u32) {
        if (image_index as usize) >= self.image_count {
            return (sys::VK_ERROR_OUT_OF_DATE_KHR, 0);
        }
        let mut guard = self.backend.lock().unpoisoned();
        let res = match &mut *guard {
            #[cfg(all(not(target_os = "android"), feature = "wsi"))]
            SwapchainBackend::Wayland(raw) => {
                let rc = unsafe { vrooom_wl_swapchain_present(*raw, image_index) };
                if rc == 0 {
                    (sys::VK_SUCCESS, 0)
                } else {
                    (sys::VK_ERROR_OUT_OF_DATE_KHR, 0)
                }
            }
            #[cfg(all(not(target_os = "android"), feature = "wsi"))]
            SwapchainBackend::Xcb(raw) => {
                let mut serial = 0u32;
                let rc = unsafe { vrooom_xcb_swapchain_present(*raw, image_index, &mut serial) };
                match rc {
                    0 => (sys::VK_SUCCESS, serial),
                    -2 => (sys::VK_ERROR_SURFACE_LOST_KHR, 0),
                    _ => (sys::VK_ERROR_OUT_OF_DATE_KHR, 0),
                }
            }
            #[cfg(target_os = "android")]
            SwapchainBackend::Android(aw) => {
                let idx = image_index as usize;
                let src = aw.ptrs[idx];
                if !aw.window.is_null() && !src.is_null() {
                    unsafe {
                        let mut buf: crate::android::ANativeWindowBuffer = core::mem::zeroed();
                        if crate::android::ANativeWindow_lock(
                            aw.window,
                            &mut buf,
                            core::ptr::null_mut(),
                        ) == 0
                        {
                            if !buf.bits.is_null() && buf.width > 0 && buf.height > 0 {
                                let copy_w = (aw.width as usize).min(buf.width as usize);
                                let copy_h = (aw.height as usize).min(buf.height as usize);
                                let bpp = aw.bpp.max(1);
                                let buf_vk_fmt =
                                    crate::android::ahb_format_to_vk_format(buf.format as u32);
                                let buf_bpp = vrooom_vk::formats::format_info(buf_vk_fmt)
                                    .map(|f| f.block_size as usize)
                                    .unwrap_or(0);
                                if buf_bpp == bpp {
                                    let dst_stride = (buf.stride.max(buf.width) as usize)
                                        .saturating_mul(buf_bpp);
                                    let src_stride = aw.stride as usize;
                                    let row_bytes = (copy_w.saturating_mul(bpp))
                                        .min(src_stride)
                                        .min(dst_stride);
                                    let dst_base = buf.bits as *mut u8;
                                    for y in 0..copy_h {
                                        core::ptr::copy_nonoverlapping(
                                            src.add(y * src_stride),
                                            dst_base.add(y * dst_stride),
                                            row_bytes,
                                        );
                                    }
                                }
                            }
                            let _ = crate::android::ANativeWindow_unlockAndPost(aw.window);
                        }
                    }
                }
                (sys::VK_SUCCESS, 0)
            }
            SwapchainBackend::Headless(_) => (sys::VK_SUCCESS, 0),
            SwapchainBackend::Destroyed => (sys::VK_ERROR_OUT_OF_DATE_KHR, 0),
        };
        // Notify while holding `self.backend` lock so `acquire_next_image` cannot miss a wakeup.
        self.acquire_cv.notify_all();
        drop(guard);
        res
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_present_with_fence(
        &self,
        image_index: u32,
        present_serial: u32,
        present_id: Option<u64>,
        google_time: Option<(u32, u64)>,
        present_fence: Option<(Arc<FenceState>, Arc<AtomicUsize>)>,
        now_ns: u64,
    ) {
        let defer_to_xpresent = self.using_present && present_serial != 0;
        {
            let mut t = self.timing.lock().unpoisoned();
            if defer_to_xpresent {
                if let Some(id) = present_id {
                    t.pending_present_ids.push_back((present_serial, id));
                }
                if let Some((fence, counter)) = present_fence {
                    counter.fetch_add(1, Ordering::AcqRel);
                    t.pending_present_fences.push_back((
                        present_serial,
                        image_index as usize,
                        fence,
                        counter,
                    ));
                }
            } else {
                if let Some(id) = present_id {
                    if id > t.last_present_id {
                        t.last_present_id = id;
                        self.present_cv.notify_all();
                    }
                }
                if let Some((fence, _)) = present_fence {
                    fence.signal();
                }
            }
            let mut actual_present = now_ns.max(t.last_present_time_ns);
            if let Some((gid, desired)) = google_time {
                if t.past_google.len() >= 64 {
                    t.past_google.pop_front();
                }
                let actual = actual_present.max(desired);
                actual_present = actual;
                t.past_google
                    .push_back(sys::VkPastPresentationTimingGOOGLE {
                        presentID: gid,
                        desiredPresentTime: desired,
                        actualPresentTime: actual,
                        earliestPresentTime: actual,
                        presentMargin: 1_000_000,
                    });
            }
            t.last_present_time_ns = actual_present;
        }
        if defer_to_xpresent {
            let _ = self.pump_xpresent_progress();
        }
    }

    pub fn mark_destroyed(&self) {
        // Lock `backend` before `timing` (matching `acquire_next_image` lock order) and
        // notify `acquire_cv` under `backend` so no concurrent waiter can miss destruction.
        let bg = self.backend.lock().unpoisoned();
        {
            let mut g = self.timing.lock().unpoisoned();
            g.destroyed = true;
            g.signal_all_pending_fences();
            self.present_cv.notify_all();
        }
        self.acquire_cv.notify_all();
        drop(bg);
    }

    /// Synchronously destroy the native WSI backend under `self.backend.lock()` before
    /// `vkDestroySwapchainKHR` returns. Any concurrent thread that cloned `Arc<SwapchainState>`
    /// (e.g. `pump_xpresent_swapchains` / `probe_xpresent_swapchains_liveness`) will observe
    /// `SwapchainBackend::Destroyed` and can never dereference a freed `xcb_connection_t *`.
    pub fn teardown_backend(&self) {
        let mut bg = self.backend.lock().unpoisoned();
        let prev = core::mem::replace(&mut *bg, SwapchainBackend::Destroyed);
        self.acquire_cv.notify_all();
        drop(prev);
        drop(bg);
    }

    pub fn wait_for_present(&self, present_id: u64, timeout_ns: u64) -> sys::VkResult {
        if present_id == 0 {
            return sys::VK_SUCCESS;
        }
        #[cfg(all(not(target_os = "android"), feature = "wsi"))]
        if self.using_present {
            let start = std::time::Instant::now();
            let deadline = if timeout_ns == 0 || timeout_ns == u64::MAX {
                None
            } else {
                start.checked_add(std::time::Duration::from_nanos(timeout_ns))
            };
            let mut empty_spins = 0u32;
            let mut last_progress = start;
            loop {
                let (prc, fd, epoch_before) = self.pump_xpresent_progress();
                {
                    let g = self.timing.lock().unpoisoned();
                    if g.last_present_id >= present_id {
                        return sys::VK_SUCCESS;
                    }
                    if g.destroyed || prc == 2 {
                        return sys::VK_ERROR_OUT_OF_DATE_KHR;
                    }
                    if prc == -2 {
                        return sys::VK_ERROR_SURFACE_LOST_KHR;
                    }
                }
                if timeout_ns == 0 {
                    return sys::VK_TIMEOUT;
                }
                let mut wait_ms = 5i32;
                let mut rem_ns = u64::MAX;
                if let Some(dl) = deadline {
                    let now = std::time::Instant::now();
                    if now >= dl {
                        return sys::VK_TIMEOUT;
                    }
                    rem_ns = dl
                        .saturating_duration_since(now)
                        .as_nanos()
                        .min(u64::MAX as u128) as u64;
                    let rem_ms = (rem_ns / 1_000_000) + u64::from((rem_ns % 1_000_000) != 0);
                    wait_ms = rem_ms.clamp(1, 5) as i32;
                }
                if last_progress.elapsed() >= std::time::Duration::from_millis(50) {
                    let probe_rc = self.probe_xpresent_liveness();
                    if probe_rc != 0 {
                        let _ = self.pump_xpresent_progress();
                        if self.timing.lock().unpoisoned().last_present_id >= present_id {
                            return sys::VK_SUCCESS;
                        }
                        return if probe_rc == -2 {
                            sys::VK_ERROR_SURFACE_LOST_KHR
                        } else {
                            sys::VK_ERROR_OUT_OF_DATE_KHR
                        };
                    }
                    last_progress = std::time::Instant::now();
                }
                if fd < 0 {
                    return sys::VK_ERROR_SURFACE_LOST_KHR;
                }
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let pr = unsafe { libc::poll(&mut pfd, 1, wait_ms) };
                if pr < 0 {
                    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                    if err == libc::EINTR {
                        continue;
                    }
                    return sys::VK_ERROR_SURFACE_LOST_KHR;
                }
                if pr > 0 && (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) != 0 {
                    return sys::VK_ERROR_SURFACE_LOST_KHR;
                }
                let (_, _, epoch_after) = self.pump_xpresent_progress();
                if epoch_after != epoch_before {
                    empty_spins = 0;
                    last_progress = std::time::Instant::now();
                } else if pr > 0 {
                    empty_spins = empty_spins.saturating_add(1);
                    if empty_spins >= 2 {
                        std::thread::sleep(std::time::Duration::from_nanos(rem_ns.min(500_000)));
                    }
                }
            }
        }

        let mut g = self.timing.lock().unpoisoned();
        if g.last_present_id >= present_id {
            return sys::VK_SUCCESS;
        }
        if timeout_ns == 0 {
            return sys::VK_TIMEOUT;
        }
        if timeout_ns == u64::MAX {
            while g.last_present_id < present_id && !g.destroyed {
                g = self.present_cv.wait(g).unpoisoned();
            }
            return if g.last_present_id >= present_id {
                sys::VK_SUCCESS
            } else {
                sys::VK_ERROR_OUT_OF_DATE_KHR
            };
        }
        let dur = std::time::Duration::from_nanos(timeout_ns);
        let (guard, _) = self
            .present_cv
            .wait_timeout_while(g, dur, |st| {
                st.last_present_id < present_id && !st.destroyed
            })
            .unpoisoned();
        if guard.last_present_id >= present_id {
            sys::VK_SUCCESS
        } else if guard.destroyed {
            sys::VK_ERROR_OUT_OF_DATE_KHR
        } else {
            sys::VK_TIMEOUT
        }
    }

    pub fn set_present_mode(&self, present_mode: sys::VkPresentModeKHR) {
        #[cfg(all(not(target_os = "android"), feature = "wsi"))]
        {
            let mut guard = self.backend.lock().unpoisoned();
            if let SwapchainBackend::Xcb(raw) = &mut *guard {
                unsafe {
                    vrooom_xcb_swapchain_set_present_mode(*raw, present_mode as i32);
                }
            }
        }
        let _ = present_mode;
    }

    pub fn release_images(&self, indices: &[u32]) {
        #[cfg(all(not(target_os = "android"), feature = "wsi"))]
        {
            let mut guard = self.backend.lock().unpoisoned();
            match &mut *guard {
                SwapchainBackend::Wayland(raw) => {
                    for &idx in indices {
                        unsafe {
                            vrooom_wl_swapchain_release(*raw, idx);
                        }
                    }
                }
                SwapchainBackend::Xcb(raw) => {
                    for &idx in indices {
                        unsafe {
                            vrooom_xcb_swapchain_release(*raw, idx);
                        }
                    }
                }
                SwapchainBackend::Headless(_) | SwapchainBackend::Destroyed => {}
            }
            self.acquire_cv.notify_all();
        }
        let _ = indices;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn xlib_surface_abi_layouts_and_null_display() {
        assert_eq!(offset_of!(VkIcdSurfaceXlib, base), 0);
        assert_eq!(offset_of!(VkIcdSurfaceXlib, dpy), 8);
        assert_eq!(offset_of!(VkIcdSurfaceXlib, window), 16);
        assert_eq!(size_of::<VkIcdSurfaceXlib>(), 24);

        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, s_type), 0);
        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, p_next), 8);
        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, flags), 16);
        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, dpy), 24);
        assert_eq!(offset_of!(VkXlibSurfaceCreateInfoKHR, window), 32);
        assert_eq!(size_of::<VkXlibSurfaceCreateInfoKHR>(), 40);

        #[cfg(all(not(target_os = "android"), feature = "wsi"))]
        unsafe {
            assert!(xlib_display_to_xcb(core::ptr::null_mut()).is_null());
        }
    }
}
