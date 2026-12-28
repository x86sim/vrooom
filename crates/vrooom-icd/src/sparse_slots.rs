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

//! Zero-initialized descriptor arrays of a fixed length, for sets with more slots than the inline
//! tables hold. Only slots that were written take memory, so an array can be as long as its layout
//! declares (bindless sets declare hundreds of thousands).

use core::sync::atomic::{AtomicPtr, Ordering};
use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};

/// A type whose all-zero bytes are its unwritten value.
///
/// # Safety
/// All-zero bytes must be a valid `Self`.
pub unsafe trait ZeroSlot: Copy {}

// SAFETY: null pointers, `None` functions, zero integers and floats.
unsafe impl ZeroSlot for vrooom_jit::DescriptorBufferBinding {}
unsafe impl ZeroSlot for vrooom_jit::DescriptorImageBinding {}
unsafe impl ZeroSlot for vrooom_jit::DescriptorSamplerBinding {}
unsafe impl ZeroSlot for u64 {}
unsafe impl ZeroSlot for bool {}

/// `cap` slots, allocated at the first write and written in place while draws in flight read other
/// slots. Vulkan leaves that to the application: a descriptor a pending command buffer uses must
/// not be updated (`VUID-vkUpdateDescriptorSets-None-03047`), with update-after-bind and
/// update-unused-while-pending bindings too.
pub struct SparseSlots<T: ZeroSlot> {
    base: AtomicPtr<T>,
    cap: usize,
}

// SAFETY: plain data; writers are externally synchronized per set (Vulkan §14.2.5).
unsafe impl<T: ZeroSlot> Send for SparseSlots<T> {}
unsafe impl<T: ZeroSlot> Sync for SparseSlots<T> {}

impl<T: ZeroSlot> SparseSlots<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            base: AtomicPtr::new(core::ptr::null_mut()),
            cap,
        }
    }

    fn layout(&self) -> Layout {
        Layout::array::<T>(self.cap).expect("descriptor array size")
    }

    /// Null until the first write.
    pub fn as_ptr(&self) -> *const T {
        self.base.load(Ordering::Acquire)
    }

    /// 0 until the first write, then the whole capacity.
    pub fn len(&self) -> usize {
        if self.as_ptr().is_null() {
            0
        } else {
            self.cap
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_slice(&self) -> &[T] {
        let p = self.as_ptr();
        if p.is_null() {
            &[]
        } else {
            // SAFETY: non-null base was allocated for `self.cap` elements of `T` (Copy, zero-valid).
            unsafe { core::slice::from_raw_parts(p, self.cap) }
        }
    }

    pub fn get(&self, slot: usize) -> Option<T> {
        // SAFETY: in bounds of the allocation, which starts zeroed.
        (slot < self.len()).then(|| unsafe { self.as_ptr().add(slot).read() })
    }

    /// The caller is the set's only writer. Slots past the capacity are ignored.
    pub fn set(&self, slot: usize, value: T) {
        if slot >= self.cap || core::mem::size_of::<T>() == 0 {
            return;
        }
        let mut base = self.base.load(Ordering::Acquire);
        if base.is_null() {
            let layout = self.layout();
            // SAFETY: the size is not 0 (`cap > slot`). Large zeroed blocks are fresh pages, which
            // take memory only once written.
            base = unsafe { alloc_zeroed(layout) } as *mut T;
            if base.is_null() {
                handle_alloc_error(layout);
            }
            self.base.store(base, Ordering::Release);
        }
        // SAFETY: in bounds.
        unsafe { base.add(slot).write(value) };
    }

    /// A copy of the first `n` slots, for a snapshot to change.
    #[cfg(test)]
    pub fn copy_prefix(&self, n: usize) -> Self {
        let copy = Self::new(self.cap);
        for slot in 0..n.min(self.len()) {
            copy.set(slot, self.get(slot).unwrap());
        }
        copy
    }
}

impl<T: ZeroSlot> Drop for SparseSlots<T> {
    fn drop(&mut self) {
        let base = *self.base.get_mut();
        if !base.is_null() {
            // SAFETY: allocated in `set` with this layout.
            unsafe { dealloc(base as *mut u8, self.layout()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_start_unwritten_and_are_written_in_place() {
        let s = SparseSlots::<u64>::new(1 << 20);
        assert_eq!((s.len(), s.get(0), s.as_ptr().is_null()), (0, None, true));
        s.set(1 << 20, 1);
        assert_eq!(s.len(), 0);
        s.set((1 << 20) - 1, 7);
        let base = s.as_ptr();
        s.set(3, 9);
        assert_eq!(s.as_ptr(), base);
        assert_eq!((s.get(3), s.get(4)), (Some(9), Some(0)));
        assert_eq!((s.get((1 << 20) - 1), s.get(1 << 20)), (Some(7), None));
        let copy = s.copy_prefix(4);
        copy.set(3, 1);
        assert_eq!((copy.get(3), s.get(3)), (Some(1), Some(9)));
    }
}
