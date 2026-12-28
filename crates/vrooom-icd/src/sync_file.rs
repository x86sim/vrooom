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

//! Linux / Android `sync_file` (`<linux/sync_file.h>`) fence interop.
//!
//! Works identically on Android kernels (real `dma_fence` `sync_file` FDs from
//! SurfaceFlinger / HWC / Gralloc / MediaCodec) and desktop Linux kernels
//! (falling back gracefully to `eventfd` / `poll(2)` for host Vulkan CTS).

use core::ffi::{c_int, c_ulong, c_void};

const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;
const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

#[inline]
const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> c_ulong {
    (((dir) << IOC_DIRSHIFT)
        | ((ty as u32) << IOC_TYPESHIFT)
        | ((nr as u32) << IOC_NRSHIFT)
        | ((size as u32) << IOC_SIZESHIFT)) as c_ulong
}

pub const SYNC_IOC_MAGIC: u8 = b'>';

/// `struct sync_merge_data` from `<linux/sync_file.h>` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SyncMergeData {
    pub name: [u8; 32],
    pub fd2: i32,
    pub fence: i32,
    pub flags: u32,
    pub pad: u32,
}

/// `struct sync_fence_info` from `<linux/sync_file.h>` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SyncFenceInfo {
    pub obj_name: [u8; 32],
    pub driver_name: [u8; 32],
    pub status: i32,
    pub flags: u32,
    pub timestamp_ns: u64,
}

/// `struct sync_file_info` from `<linux/sync_file.h>` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SyncFileInfo {
    pub name: [u8; 32],
    pub status: i32,
    pub flags: u32,
    pub num_fences: u32,
    pub pad: u32,
    pub sync_fence_info: u64,
}

/// `struct sync_set_deadline` from `<linux/sync_file.h>` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SyncSetDeadline {
    pub deadline_ns: u64,
    pub pad: u64,
}

pub const SYNC_IOC_MERGE: c_ulong = ioc(
    IOC_READ | IOC_WRITE,
    SYNC_IOC_MAGIC,
    3,
    core::mem::size_of::<SyncMergeData>(),
);

pub const SYNC_IOC_FILE_INFO: c_ulong = ioc(
    IOC_READ | IOC_WRITE,
    SYNC_IOC_MAGIC,
    4,
    core::mem::size_of::<SyncFileInfo>(),
);

pub const SYNC_IOC_SET_DEADLINE: c_ulong = ioc(
    IOC_WRITE,
    SYNC_IOC_MAGIC,
    5,
    core::mem::size_of::<SyncSetDeadline>(),
);

#[cfg(target_env = "gnu")]
type IoctlRequest = c_ulong;
#[cfg(not(target_env = "gnu"))]
type IoctlRequest = c_int;

/// Queries `SYNC_IOC_FILE_INFO` on `fd`. Returns `Some(info)` iff `fd` is a kernel `sync_file`.
pub fn sync_file_info(fd: c_int) -> Option<SyncFileInfo> {
    if fd < 0 {
        return None;
    }
    let mut info = SyncFileInfo::default();
    loop {
        let rc = unsafe {
            libc::ioctl(
                fd,
                SYNC_IOC_FILE_INFO as IoctlRequest,
                (&mut info as *mut SyncFileInfo) as *mut c_void,
            )
        };
        if rc == 0 {
            return Some(info);
        }
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err != libc::EINTR {
            return None;
        }
    }
}

/// Returns `true` if `fd` is a real kernel `sync_file` descriptor.
#[inline]
pub fn is_sync_file(fd: c_int) -> bool {
    sync_file_info(fd).is_some()
}

/// Non-blocking check whether a `sync_file` or `eventfd` is signaled.
/// Per Android / Vulkan `SYNC_FD` rules, `fd < 0` (`-1`) means already signaled.
pub fn sync_file_is_signaled(fd: c_int) -> bool {
    if fd < 0 {
        return true;
    }
    if let Some(info) = sync_file_info(fd) {
        // status: 0 = active (unsignaled), 1 = signaled, < 0 = error (treated as signaled).
        return info.status != 0;
    }
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
        if rc < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err == libc::EINTR {
                continue;
            }
            return false;
        }
        return rc > 0 && (pfd.revents & (libc::POLLIN | libc::POLLERR | libc::POLLHUP)) != 0;
    }
}

/// Waits up to `timeout_ms` milliseconds (`-1` = infinite) for a `sync_file` or `eventfd`
/// to become signaled. Retries automatically on `EINTR`.
/// Per Android / Vulkan `SYNC_FD` rules, `fd < 0` returns `true` immediately.
pub fn sync_file_wait(fd: c_int, timeout_ms: c_int) -> bool {
    if fd < 0 {
        return true;
    }
    let deadline = if timeout_ms > 0 {
        Some(std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms as u64))
    } else {
        None
    };
    loop {
        let rem_ms = match deadline {
            None => timeout_ms,
            Some(dl) => {
                let now = std::time::Instant::now();
                if now >= dl {
                    0
                } else {
                    let ceil_ms = (dl - now).as_nanos().div_ceil(1_000_000);
                    ceil_ms.clamp(1, i32::MAX as u128) as c_int
                }
            }
        };
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
        if rc > 0 {
            return (pfd.revents & (libc::POLLIN | libc::POLLERR | libc::POLLHUP)) != 0;
        }
        if rc == 0 {
            return false;
        }
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err == libc::EINTR {
            if timeout_ms == 0 {
                return false;
            }
            continue;
        }
        return false;
    }
}

/// Merges two sync FDs using `SYNC_IOC_MERGE` (with graceful `dup`/wait fallback when one
/// operand is `-1` or not a kernel `sync_file`). Caller owns the returned FD.
pub fn sync_file_merge(name: &str, fd1: c_int, fd2: c_int) -> Option<c_int> {
    if fd1 < 0 && fd2 < 0 {
        return Some(-1);
    }
    if fd1 < 0 {
        let d = unsafe { libc::fcntl(fd2, libc::F_DUPFD_CLOEXEC, 0) };
        return (d >= 0).then_some(d);
    }
    if fd2 < 0 {
        let d = unsafe { libc::fcntl(fd1, libc::F_DUPFD_CLOEXEC, 0) };
        return (d >= 0).then_some(d);
    }
    let mut data = SyncMergeData {
        name: [0u8; 32],
        fd2,
        fence: -1,
        flags: 0,
        pad: 0,
    };
    let bytes = name.as_bytes();
    let n = bytes.len().min(31);
    data.name[..n].copy_from_slice(&bytes[..n]);
    let rc = loop {
        let r = unsafe {
            libc::ioctl(
                fd1,
                SYNC_IOC_MERGE as IoctlRequest,
                (&mut data as *mut SyncMergeData) as *mut c_void,
            )
        };
        if r < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err == libc::EINTR {
                continue;
            }
        }
        break r;
    };
    if rc == 0 && data.fence >= 0 {
        return Some(data.fence);
    }
    // Non-sync_file fallback: wait both; on Android return `-1` (signaled sync_file sentinel),
    // never an eventfd (which breaks libui::Fence / drm_hwcomposer).
    let _ = sync_file_wait(fd1, 5000);
    let _ = sync_file_wait(fd2, 5000);
    #[cfg(target_os = "android")]
    {
        Some(-1)
    }
    #[cfg(not(target_os = "android"))]
    {
        create_signaled_eventfd()
    }
}

/// Hints a `CLOCK_MONOTONIC` deadline on a kernel `sync_file` via `SYNC_IOC_SET_DEADLINE`.
pub fn sync_file_set_deadline(fd: c_int, deadline_ns: u64) -> bool {
    if fd < 0 {
        return false;
    }
    let mut data = SyncSetDeadline {
        deadline_ns,
        pad: 0,
    };
    loop {
        let rc = unsafe {
            libc::ioctl(
                fd,
                SYNC_IOC_SET_DEADLINE as IoctlRequest,
                (&mut data as *mut SyncSetDeadline) as *mut c_void,
            )
        };
        if rc == 0 {
            return true;
        }
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err != libc::EINTR {
            return false;
        }
    }
}

/// Creates a newly signaled non-blocking `eventfd` (`CLOEXEC`).
pub fn create_signaled_eventfd() -> Option<c_int> {
    let efd = unsafe { libc::eventfd(1, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    (efd >= 0).then_some(efd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_file_abi_sizes_and_ioctls_match_linux_uapi() {
        assert_eq!(core::mem::size_of::<SyncMergeData>(), 48);
        assert_eq!(core::mem::size_of::<SyncFenceInfo>(), 80);
        assert_eq!(core::mem::size_of::<SyncFileInfo>(), 56);
        assert_eq!(core::mem::size_of::<SyncSetDeadline>(), 16);
        assert_eq!(SYNC_IOC_MERGE, 0xC030_3E03);
        assert_eq!(SYNC_IOC_FILE_INFO, 0xC038_3E04);
        assert_eq!(SYNC_IOC_SET_DEADLINE, 0x4010_3E05);
    }

    #[test]
    fn sync_file_negative_fd_and_eventfd_roundtrip() {
        // -1 is always signaled per Android/Vulkan SYNC_FD semantics.
        assert!(sync_file_is_signaled(-1));
        assert!(sync_file_wait(-1, 0));
        assert_eq!(sync_file_merge("both_neg", -1, -1), Some(-1));

        // Unsignaled eventfd -> poll returns false, write(1) -> signaled, merge works.
        let efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        assert!(efd >= 0);
        assert!(!is_sync_file(efd));
        assert!(!sync_file_is_signaled(efd));
        assert!(!sync_file_wait(efd, 0));

        let val: u64 = 1;
        let wr = unsafe { libc::write(efd, &val as *const u64 as *const c_void, 8) };
        assert_eq!(wr, 8);
        assert!(sync_file_is_signaled(efd));
        assert!(sync_file_wait(efd, 10));

        let merged = sync_file_merge("test_merge", efd, -1).expect("merge with -1");
        assert!(merged >= 0 && merged != efd);
        assert!(sync_file_is_signaled(merged));
        unsafe {
            libc::close(merged);
            libc::close(efd);
        }
    }
}
