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

//! VROOOM — Vulkan Rust Out-of-Order Machine (`libvulkan_vrooom.so`).
//!
//! Implements the Khronos Vulkan Loader <-> ICD v7 interface (`vk_icd.h`) backed
//! by VROOOM's zero-dynamic-allocation pools, bounded rings, per-device Command
//! Processor thread, Cranelift wide-wave SIMD JIT, and adaptive multicore pool.

pub mod android;
mod depth_stencil;
mod device;
mod fs_versions;
mod graphics;
mod pipeline_bin;
mod rop;
mod sparse_slots;
mod stats;
pub mod sync_file;
mod wsi;

use core::ffi::{c_char, c_void, CStr};
use core::sync::atomic::{AtomicU32, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use depth_stencil::StencilFaceState;
use device::{
    execute_as_cmd_job, resolve_as_ptr_size, resolve_as_ptr_size_lockfree,
    resolve_as_ptr_size_with_bufs, vk_cull_mode_to_rast, vk_front_face_to_rast,
    AccelerationStructureState, AsBuildEntry, AsCmdJob, BufferState, CommandPoolState,
    DeferredOperationState, DescriptorPoolState, DescriptorSetLayoutState, DescriptorSetState,
    DescriptorUpdateTemplateState, DeviceMemoryReportCallback, DeviceMemoryState, EventState,
    FenceState, PipelineBinaryState, PipelineCacheState, PipelineLayoutState, PipelineState,
    PrivateDataSlotState, QueryPoolState, SamplerState, SemaphoreState, ShaderModuleState,
    SubmitPacket, VrooomCommandBuffer, VrooomDevice, VrooomQueue, MAX_INLINE_UBO_SLAB_BYTES,
    SUBMIT_INLINE_CMDS,
};
use graphics::{
    BufferViewState, ColorBlendState, DescriptorSetExtStorage, FramebufferState,
    GraphicsPipelineLibraryPart, GraphicsPipelineState, ImageState, ImageViewState, RawStageDesc,
    RenderPassState, SubpassState,
    VertexAttrDesc, VertexBindingDesc, DYN_BLEND_CONSTANTS, DYN_CULL_MODE, DYN_DEPTH_BIAS, DYN_DEPTH_BIAS_ENABLE,
    DYN_DEPTH_COMPARE_OP, DYN_DEPTH_TEST_ENABLE, DYN_DEPTH_WRITE_ENABLE, DYN_DEPTH_BOUNDS,
    DYN_DEPTH_BOUNDS_TEST_ENABLE, DYN_FRONT_FACE, DYN_LINE_STIPPLE, DYN_LINE_STIPPLE_ENABLE_EXT,
    DYN_LINE_WIDTH, DYN_LOGIC_OP_EXT,
    DYN_PATCH_CONTROL_POINTS_EXT, DYN_PRIMITIVE_RESTART_ENABLE, DYN_PRIMITIVE_TOPOLOGY,
    DYN_RASTERIZER_DISCARD_ENABLE, DYN_SAMPLE_LOCATIONS_EXT, DYN_SCISSOR,
    DYN_STENCIL_COMPARE_MASK, DYN_STENCIL_OP, DYN_STENCIL_REFERENCE, DYN_STENCIL_TEST_ENABLE,
    DYN_STENCIL_WRITE_MASK, DYN_VERTEX_INPUT_BINDING_STRIDE, DYN_VERTEX_INPUT_EXT, DYN_VIEWPORT,
    MAX_COLOR_ATTACHMENTS,
};
use wsi::SwapchainState;
use vrooom_cmd::{
    ClearAttachmentEntry, CmdAsJobPayload, CmdBeginRenderPassPayload, CmdBeginRenderingPayload,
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
    CmdFillMemoryPayload, CmdPipelineBarrierPayload, CmdPushConstantsPayload,
    CmdPushDescriptorSetHeader, CmdQueryPayload, CmdResolveImagePayload, CmdSetDepthBiasPayload,
    CmdSetDepthBoundsPayload, CmdSetLineStipplePayload, CmdSetRenderingAttachmentLocationsPayload,
    CmdSetSampleLocationsPayload, CmdSetScissorPayload, CmdSetStencilFaceValPayload,
    CmdSetStencilOpPayload, CmdSetVertexInputPayload, CmdSetViewportPayload,
    CmdTransformFeedbackCounterPayload, CmdUpdateBufferHeader, CmdUpdateMemoryHeader,
    CmdWaitEventsPayload, DynVertexAttr, DynVertexBinding, PushDescriptorWriteEntry, TokenChunk,
};
use vrooom_jit::{
    astc, code_cache, compile_compute_shader_in_arena, compile_fragment_shader_in_arena,
    compile_geometry_shader_in_arena, compile_vertex_shader_in_arena, etc2, ycbcr, CompileError,
    DescriptorBufferBinding, DescriptorImageBinding, DescriptorSamplerBinding,
    MAX_BINDINGS_PER_SET, MAX_DESCRIPTOR_SETS, MAX_PUSH_CONSTANT_BYTES,
};
use vrooom_rast::{PixelRect, SampleLocations, Viewport};
use vrooom_sched::{WaveWidth, MAX_FB_DIM};
use vrooom_spirv::SpirvModuleView;
use vrooom_vk::cmd_opcodes::CmdOpcode;
use vrooom_vk::dispatch::{self, VulkanDriver};
use vrooom_vk::formats::{format_info, NumericFormat};
use vrooom_vk::handles::HandleKind;
use vrooom_vk::{
    sys, vk_make_api_version, walk_pnext, walk_pnext_mut, write_vk_string, DispatchableHeader,
    GenHandle,
};

/// Highest Vulkan API version advertised by VROOOM.
pub const VROOOM_API_VERSION: u32 = vk_make_api_version(0, 1, 4, dispatch::VK_HEADER_VERSION);
pub const VROOOM_DRIVER_VERSION: u32 = vk_make_api_version(0, 0, 1, 0);
/// Google PCI-SIG vendor ID (distinct from SwiftShader's 0xC0DE deviceID and Mesa's 0x10005,
/// preventing Chromium from matching ancient Mesa `< 19.3.5` GPU driver bug workarounds against
/// VROOOM's 0.1.0 driverVersion).
pub const VROOOM_VENDOR_ID: u32 = 0x1AE0;
pub const VROOOM_DEVICE_ID: u32 = 0x5652_0001; // "VR"01

static NEGOTIATED_ICD_VERSION: AtomicU32 =
    AtomicU32::new(sys::CURRENT_LOADER_ICD_INTERFACE_VERSION);

const INSTANCE_EXTENSIONS: &[&str] = &[
    // On Android, `libvulkan.so` provides WSI surface extensions directly on top of
    // `VK_ANDROID_native_buffer`, so the ICD must not advertise duplicate WSI extensions.
    #[cfg(not(target_os = "android"))]
    "VK_KHR_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_wayland_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_xcb_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_xlib_surface",
    "VK_EXT_headless_surface",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_get_surface_capabilities2",
    "VK_KHR_get_physical_device_properties2",
    "VK_KHR_external_memory_capabilities",
    "VK_KHR_external_semaphore_capabilities",
    "VK_KHR_external_fence_capabilities",
    "VK_KHR_device_group_creation",
    "VK_EXT_debug_utils",
    "VK_EXT_debug_report",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_surface_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_surface_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_swapchain_colorspace",
    "VK_GOOGLE_surfaceless_query",
];

const DEVICE_EXTENSIONS: &[&str] = &[
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_incremental_present",
    "VK_KHR_external_memory",
    "VK_KHR_external_memory_fd",
    "VK_EXT_external_memory_dma_buf",
    "VK_EXT_external_memory_host",
    "VK_EXT_image_drm_format_modifier",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_semaphore_fd",
    "VK_EXT_provoking_vertex",
    "VK_EXT_sample_locations",
    "VK_KHR_image_format_list",
    "VK_KHR_create_renderpass2",
    "VK_KHR_depth_stencil_resolve",
    "VK_KHR_dynamic_rendering",
    "VK_KHR_synchronization2",
    "VK_KHR_driver_properties",
    "VK_KHR_maintenance1",
    "VK_KHR_maintenance2",
    "VK_KHR_maintenance3",
    "VK_KHR_maintenance4",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_bind_memory2",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_shader_draw_parameters",
    "VK_KHR_shader_float_controls",
    "VK_KHR_spirv_1_4",
    "VK_KHR_buffer_device_address",
    "VK_KHR_8bit_storage",
    "VK_KHR_16bit_storage",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_shader_atomic_int64",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_uniform_buffer_standard_layout",
    "VK_EXT_scalar_block_layout",
    "VK_EXT_host_query_reset",
    "VK_EXT_shader_demote_to_helper_invocation",
    "VK_KHR_shader_terminate_invocation",
    "VK_KHR_format_feature_flags2",
    "VK_KHR_copy_commands2",
    "VK_KHR_draw_indirect_count",
    "VK_KHR_sampler_mirror_clamp_to_edge",
    "VK_KHR_sampler_ycbcr_conversion",
    "VK_EXT_shader_stencil_export",
    "VK_EXT_index_type_uint8",
    "VK_KHR_index_type_uint8",
    "VK_EXT_primitive_topology_list_restart",
    "VK_EXT_4444_formats",
    "VK_EXT_depth_clip_control",
    "VK_EXT_custom_border_color",
    "VK_EXT_border_color_swizzle",
    "VK_EXT_extended_dynamic_state",
    "VK_EXT_extended_dynamic_state2",
    "VK_EXT_vertex_input_dynamic_state",
    "VK_KHR_calibrated_timestamps",
    "VK_EXT_calibrated_timestamps",
    "VK_KHR_map_memory2",
    "VK_KHR_load_store_op_none",
    "VK_EXT_load_store_op_none",
    "VK_KHR_descriptor_update_template",
    "VK_EXT_separate_stencil_usage",
    "VK_KHR_relaxed_block_layout",
    "VK_KHR_pipeline_executable_properties",
    "VK_KHR_device_group",
    "VK_EXT_queue_family_foreign",
    "VK_EXT_external_memory_acquire_unmodified",
    "VK_EXT_image_2d_view_of_3d",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_imageless_framebuffer",
    "VK_KHR_separate_depth_stencil_layouts",
    "VK_KHR_vulkan_memory_model",
    "VK_EXT_private_data",
    "VK_EXT_pipeline_creation_cache_control",
    "VK_EXT_pipeline_creation_feedback",
    "VK_KHR_global_priority",
    "VK_EXT_global_priority",
    "VK_EXT_global_priority_query",
    "VK_KHR_zero_initialize_workgroup_memory",
    "VK_KHR_push_descriptor",
    "VK_EXT_inline_uniform_block",
    "VK_KHR_vertex_attribute_divisor",
    "VK_EXT_vertex_attribute_divisor",
    "VK_KHR_line_rasterization",
    "VK_EXT_line_rasterization",
    "VK_IMG_relaxed_line_rasterization",
    "VK_KHR_dynamic_rendering_local_read",
    "VK_EXT_host_image_copy",
    "VK_EXT_subgroup_size_control",
    "VK_EXT_image_robustness",
    "VK_EXT_pipeline_robustness",
    // Re-enable alongside VK_EXT_transform_feedback in Stage 3 (spec extension dependency):
    "VK_EXT_primitives_generated_query",
    "VK_EXT_pipeline_protected_access",
    "VK_KHR_maintenance5",
    "VK_KHR_maintenance6",
    "VK_KHR_maintenance7",
    "VK_KHR_maintenance8",
    "VK_KHR_maintenance9",
    "VK_KHR_maintenance10",
    "VK_KHR_maintenance11",
    "VK_KHR_extended_flags",
    "VK_KHR_pipeline_library",
    "VK_EXT_graphics_pipeline_library",
    "VK_KHR_pipeline_binary",
    "VK_KHR_device_fault",
    "VK_EXT_device_fault",
    "VK_EXT_device_memory_report",
    "VK_EXT_device_address_binding_report",
    "VK_EXT_image_compression_control",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_image_compression_control_swapchain",
    "VK_KHR_external_fence",
    "VK_KHR_external_fence_fd",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_swapchain_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain_maintenance1",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_swapchain_mutable_format",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_hdr_metadata",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_present_mode_fifo_latest_ready",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_mode_fifo_latest_ready",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_id",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_id2",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_wait",
    #[cfg(not(target_os = "android"))]
    "VK_KHR_present_wait2",
    #[cfg(not(target_os = "android"))]
    "VK_EXT_present_timing",
    #[cfg(not(target_os = "android"))]
    "VK_GOOGLE_display_timing",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_shader_expect_assume",
    "VK_KHR_shader_float_controls2",
    "VK_KHR_shader_subgroup_rotate",
    "VK_KHR_shader_maximal_reconvergence",
    "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_KHR_shader_quad_control",
    "VK_KHR_compute_shader_derivatives",
    "VK_KHR_workgroup_memory_explicit_layout",
    "VK_KHR_variable_pointers",
    "VK_KHR_multiview",
    "VK_KHR_device_address_commands",
    "VK_EXT_transform_feedback",
    "VK_EXT_descriptor_indexing",
    "VK_KHR_deferred_host_operations",
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
    #[cfg(target_os = "android")]
    "VK_ANDROID_native_buffer",
    #[cfg(target_os = "android")]
    "VK_ANDROID_external_memory_android_hardware_buffer",
    #[cfg(target_os = "android")]
    "VK_ANDROID_external_format_resolve",
];

const HOST_IMAGE_COPY_LAYOUTS: &[sys::VkImageLayout] = &[
    sys::VK_IMAGE_LAYOUT_GENERAL,
    sys::VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
    sys::VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
    sys::VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
];

fn is_supported_extension(name: &str) -> bool {
    INSTANCE_EXTENSIONS.contains(&name) || DEVICE_EXTENSIONS.contains(&name)
}

// ============================================================================
// Dispatchable Instance / PhysicalDevice & WSI Surface Union
// ============================================================================

#[repr(C)]
pub struct VrooomPhysicalDevice {
    header: DispatchableHeader,
    instance: *mut VrooomInstance,
    wave_width: WaveWidth,
}

struct DebugUtilsMessengerEntry {
    id: u64,
    severity: sys::VkDebugUtilsMessageSeverityFlagsEXT,
    msg_type: sys::VkDebugUtilsMessageTypeFlagsEXT,
    callback: sys::PFN_vkDebugUtilsMessengerCallbackEXT,
    user_data: *mut c_void,
}
unsafe impl Send for DebugUtilsMessengerEntry {}

struct DebugReportCallbackEntry {
    id: u64,
    flags: sys::VkDebugReportFlagsEXT,
    callback: sys::PFN_vkDebugReportCallbackEXT,
    user_data: *mut c_void,
}
unsafe impl Send for DebugReportCallbackEntry {}

#[repr(C)]
pub struct VrooomInstance {
    header: DispatchableHeader,
    #[allow(dead_code)]
    api_version: u32,
    physical_device: Box<VrooomPhysicalDevice>,
    debug_messengers: Mutex<Vec<DebugUtilsMessengerEntry>>,
    debug_messenger_count: AtomicU32,
    debug_reports: Mutex<Vec<DebugReportCallbackEntry>>,
    next_debug_id: core::sync::atomic::AtomicU64,
    enabled_extensions: std::collections::HashSet<String>,
}

/// ICD-owned surface union whose first field is `VkIcdSurfaceBase` at offset 0 per `vk_icd.h`.
#[repr(C)]
pub(crate) union VrooomSurface {
    pub(crate) base: sys::VkIcdSurfaceBase,
    pub(crate) headless: sys::VkIcdSurfaceHeadless,
    pub(crate) wayland: sys::VkIcdSurfaceWayland,
    pub(crate) xcb: sys::VkIcdSurfaceXcb,
    pub(crate) xlib: wsi::VkIcdSurfaceXlib,
    pub(crate) android: android::VkIcdSurfaceAndroid,
}

#[cfg(not(target_os = "android"))]
unsafe extern "system" fn trampoline_vk_create_xlib_surface_khr(
    _instance: sys::VkInstance,
    p_create_info: *const wsi::VkXlibSurfaceCreateInfoKHR,
    _p_allocator: *const sys::VkAllocationCallbacks,
    p_surface: *mut sys::VkSurfaceKHR,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_create_info.is_null() || p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        if info.dpy.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let surf = Box::new(VrooomSurface {
            xlib: wsi::VkIcdSurfaceXlib {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_XLIB,
                },
                dpy: info.dpy,
                window: info.window,
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }))
    .unwrap_or_else(|_| {
        eprintln!("[vrooom] PANIC caught at FFI boundary in vkCreateXlibSurfaceKHR");
        sys::VK_ERROR_UNKNOWN
    })
}

#[cfg(not(target_os = "android"))]
unsafe extern "system" fn trampoline_vk_get_physical_device_xlib_presentation_support_khr(
    _physical_device: sys::VkPhysicalDevice,
    queue_family_index: u32,
    dpy: *mut c_void,
    _visual_id: libc::c_ulong,
) -> sys::VkBool32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if queue_family_index == 0 && !wsi::xlib_display_to_xcb(dpy).is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!(
            "[vrooom] PANIC caught at FFI boundary in vkGetPhysicalDeviceXlibPresentationSupportKHR"
        );
        sys::VK_FALSE
    })
}

// ============================================================================
// Mandatory Vulkan Loader <-> ICD v7 Exports
// ============================================================================

#[no_mangle]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    p_supported_version: *mut u32,
) -> sys::VkResult {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_supported_version.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let requested = *p_supported_version;
        if requested == 0 {
            return sys::VK_ERROR_INCOMPATIBLE_DRIVER;
        }
        let negotiated = requested.min(sys::CURRENT_LOADER_ICD_INTERFACE_VERSION);
        *p_supported_version = negotiated;
        NEGOTIATED_ICD_VERSION.store(negotiated, Ordering::Release);
        sys::VK_SUCCESS
    }))
    .unwrap_or(sys::VK_ERROR_INITIALIZATION_FAILED)
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    _instance: sys::VkInstance,
    p_name: *const c_char,
) -> sys::PFN_vkVoidFunction {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };
        #[cfg(not(target_os = "android"))]
        if name == "vkGetPhysicalDeviceXlibPresentationSupportKHR"
            && is_supported_extension(wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME)
        {
            return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                trampoline_vk_get_physical_device_xlib_presentation_support_khr as *const c_void,
            );
        }
        dispatch::lookup_physical_device_proc::<VrooomDriver>(
            name,
            VROOOM_API_VERSION,
            is_supported_extension,
        )
    }))
    .unwrap_or(None)
}

#[no_mangle]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    instance: sys::VkInstance,
    p_name: *const c_char,
) -> sys::PFN_vkVoidFunction {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };

        match name {
            "vk_icdNegotiateLoaderICDInterfaceVersion" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdNegotiateLoaderICDInterfaceVersion as *const c_void,
                );
            }
            "vk_icdGetPhysicalDeviceProcAddr" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdGetPhysicalDeviceProcAddr as *const c_void,
                );
            }
            "vkGetInstanceProcAddr" => {
                return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                    vk_icdGetInstanceProcAddr as *const c_void,
                );
            }
            _ => {}
        }

        if instance.is_null() {
            dispatch::lookup_global_proc::<VrooomDriver>(
                name,
                VROOOM_API_VERSION,
                is_supported_extension,
            )
        } else {
            #[cfg(target_os = "android")]
            if let Some(f) = android::lookup_android_instance_proc(name)
                .or_else(|| android::lookup_android_device_proc(name, is_supported_extension))
            {
                return Some(f);
            }
            #[cfg(not(target_os = "android"))]
            if is_supported_extension(wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME) {
                match name {
                    "vkCreateXlibSurfaceKHR" => {
                        return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                            trampoline_vk_create_xlib_surface_khr as *const c_void,
                        );
                    }
                    "vkGetPhysicalDeviceXlibPresentationSupportKHR" => {
                        return core::mem::transmute::<*const c_void, sys::PFN_vkVoidFunction>(
                            trampoline_vk_get_physical_device_xlib_presentation_support_khr
                                as *const c_void,
                        );
                    }
                    _ => {}
                }
            }
            dispatch::lookup_instance_proc::<VrooomDriver>(
                name,
                VROOOM_API_VERSION,
                is_supported_extension,
            )
        }
    }))
    .unwrap_or(None)
}

/// Extract `VkSpecializationInfo` map entries into a `SpecId -> raw_u64_bits` map.
unsafe fn extract_spec_overrides(
    p_spec_info: *const sys::VkSpecializationInfo,
) -> HashMap<u32, u64> {
    let mut map = HashMap::new();
    if p_spec_info.is_null() {
        return map;
    }
    let si = &*p_spec_info;
    if si.pMapEntries.is_null() || si.pData.is_null() || si.mapEntryCount == 0 {
        return map;
    }
    let data = core::slice::from_raw_parts(si.pData as *const u8, si.dataSize);
    for i in 0..si.mapEntryCount as usize {
        let e = &*si.pMapEntries.add(i);
        let off = e.offset as usize;
        let sz = e.size;
        if off.saturating_add(sz) > data.len() || sz == 0 {
            continue;
        }
        let mut buf = [0u8; 8];
        let copy_n = sz.min(8);
        buf[..copy_n].copy_from_slice(&data[off..off + copy_n]);
        map.insert(e.constantID, u64::from_le_bytes(buf));
    }
    map
}

// ============================================================================
// Physical Device Descriptor Helpers
// ============================================================================

/// Zero-initializes a Vulkan `pNext` output struct `T` while preserving its
/// `sType` and `pNext` chain header (`VkBaseOutStructure`).
#[inline]
unsafe fn zero_out_struct<'a, T>(node: *mut sys::VkBaseOutStructure) -> &'a mut T {
    let s_type = (*node).sType;
    let p_next = (*node).pNext;
    core::ptr::write_bytes(node as *mut u8, 0, core::mem::size_of::<T>());
    (*node).sType = s_type;
    (*node).pNext = p_next;
    &mut *(node as *mut T)
}

fn fill_physical_device_properties(
    pd: &VrooomPhysicalDevice,
    props: &mut sys::VkPhysicalDeviceProperties,
) {
    *props = sys::VkPhysicalDeviceProperties::default();
    props.apiVersion = VROOOM_API_VERSION;
    props.driverVersion = VROOOM_DRIVER_VERSION;
    props.vendorID = VROOOM_VENDOR_ID;
    props.deviceID = VROOOM_DEVICE_ID;
    props.deviceType = sys::VK_PHYSICAL_DEVICE_TYPE_CPU;
    write_vk_string(
        &mut props.deviceName,
        &format!(
            "VROOOM (Vulkan Rust Out-of-Order Machine, W={})",
            pd.wave_width.lanes()
        ),
    );
    props.pipelineCacheUUID = *b"VROOOM-PIPE-0001";

    let l = &mut props.limits;
    l.maxImageDimension1D = 16384;
    l.maxImageDimension2D = 16384;
    l.maxImageDimension3D = 2048;
    l.maxImageDimensionCube = 16384;
    l.maxImageArrayLayers = 2048;
    l.maxTexelBufferElements = 128 * 1024 * 1024;
    l.maxUniformBufferRange = 65536;
    l.maxStorageBufferRange = 1 << 30;
    l.maxPushConstantsSize = MAX_PUSH_CONSTANT_BYTES as u32;
    l.maxMemoryAllocationCount = 4096;
    l.maxSamplerAllocationCount = 4096;
    l.bufferImageGranularity = 64;
    l.maxBoundDescriptorSets = MAX_DESCRIPTOR_SETS as u32;
    l.maxPerStageDescriptorSamplers = 128;
    l.maxPerStageDescriptorUniformBuffers = 64;
    l.maxPerStageDescriptorStorageBuffers = 64;
    l.maxPerStageDescriptorSampledImages = 128;
    l.maxPerStageDescriptorStorageImages = 64;
    l.maxPerStageDescriptorInputAttachments = 8;
    l.maxPerStageResources = 512;
    l.maxDescriptorSetSamplers = 512;
    l.maxDescriptorSetUniformBuffers = 256;
    l.maxDescriptorSetUniformBuffersDynamic = 16;
    l.maxDescriptorSetStorageBuffers = 256;
    l.maxDescriptorSetStorageBuffersDynamic = 16;
    l.maxDescriptorSetSampledImages = 512;
    l.maxDescriptorSetStorageImages = 256;
    l.maxDescriptorSetInputAttachments = 8;
    l.maxVertexInputAttributes = 16;
    l.maxVertexInputBindings = 16;
    l.maxVertexInputAttributeOffset = 2047;
    l.maxVertexInputBindingStride = 2048;
    l.maxVertexOutputComponents = 128;
    l.maxGeometryShaderInvocations = 128;
    l.maxGeometryInputComponents = 128;
    l.maxGeometryOutputComponents = 128;
    l.maxGeometryOutputVertices = 256;
    l.maxGeometryTotalOutputComponents = 1024;
    l.maxFragmentInputComponents = 128;
    l.maxFragmentOutputAttachments = 8;
    l.maxFragmentDualSrcAttachments = 1;
    l.maxFragmentCombinedOutputResources = 16;
    l.maxComputeSharedMemorySize = 65536;
    l.maxComputeWorkGroupCount = [65535, 65535, 65535];
    l.maxComputeWorkGroupInvocations = 1024;
    l.maxComputeWorkGroupSize = [1024, 1024, 64];
    l.subPixelPrecisionBits = 8;
    l.subTexelPrecisionBits = 8;
    l.mipmapPrecisionBits = 8;
    l.maxDrawIndexedIndexValue = u32::MAX;
    l.maxDrawIndirectCount = 1 << 20;
    l.maxSamplerLodBias = 16.0;
    l.maxSamplerAnisotropy = 16.0;
    l.maxViewports = 1;
    l.maxViewportDimensions = [MAX_FB_DIM, MAX_FB_DIM];
    l.viewportBoundsRange = [-32768.0, 32767.0];
    l.viewportSubPixelBits = 8;
    l.minMemoryMapAlignment = 64;
    l.minTexelBufferOffsetAlignment = 64;
    l.minUniformBufferOffsetAlignment = 64;
    l.minStorageBufferOffsetAlignment = 64;
    l.minTexelOffset = -8;
    l.maxTexelOffset = 7;
    l.minTexelGatherOffset = -32;
    l.maxTexelGatherOffset = 31;
    l.minInterpolationOffset = -0.5;
    l.maxInterpolationOffset = 0.5;
    l.subPixelInterpolationOffsetBits = 4;
    l.maxFramebufferWidth = MAX_FB_DIM;
    l.maxFramebufferHeight = MAX_FB_DIM;
    l.maxFramebufferLayers = 2048;
    let msaa_counts = sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT;
    l.framebufferColorSampleCounts = msaa_counts;
    l.framebufferDepthSampleCounts = msaa_counts;
    l.framebufferStencilSampleCounts = msaa_counts;
    l.framebufferNoAttachmentsSampleCounts = msaa_counts;
    l.maxColorAttachments = 8;
    l.sampledImageColorSampleCounts = msaa_counts;
    l.sampledImageIntegerSampleCounts = msaa_counts;
    l.sampledImageDepthSampleCounts = msaa_counts;
    l.sampledImageStencilSampleCounts = msaa_counts;
    l.storageImageSampleCounts = msaa_counts;
    l.maxSampleMaskWords = 1;
    l.timestampComputeAndGraphics = sys::VK_TRUE;
    l.timestampPeriod = 1.0;
    l.maxClipDistances = 8;
    l.maxCullDistances = 8;
    l.maxCombinedClipAndCullDistances = 8;
    l.discreteQueuePriorities = 2;
    l.pointSizeRange = [1.0, 512.0];
    l.lineWidthRange = [1.0, 64.0];
    l.pointSizeGranularity = 0.125;
    l.lineWidthGranularity = 0.125;
    l.strictLines = sys::VK_FALSE;
    l.standardSampleLocations = sys::VK_TRUE;
    l.optimalBufferCopyOffsetAlignment = 64;
    l.optimalBufferCopyRowPitchAlignment = 64;
    l.nonCoherentAtomSize = 64;
}

fn fill_physical_device_features(features: &mut sys::VkPhysicalDeviceFeatures) {
    *features = sys::VkPhysicalDeviceFeatures::default();
    features.robustBufferAccess = sys::VK_TRUE;
    features.fullDrawIndexUint32 = sys::VK_TRUE;
    features.imageCubeArray = sys::VK_TRUE;
    features.independentBlend = sys::VK_TRUE;
    features.geometryShader = sys::VK_TRUE;
    features.sampleRateShading = sys::VK_TRUE;
    features.dualSrcBlend = sys::VK_TRUE;
    features.logicOp = sys::VK_TRUE;
    features.multiDrawIndirect = sys::VK_TRUE;
    features.drawIndirectFirstInstance = sys::VK_TRUE;
    features.depthClamp = sys::VK_TRUE;
    features.depthBiasClamp = sys::VK_TRUE;
    features.fillModeNonSolid = sys::VK_TRUE;
    features.wideLines = sys::VK_TRUE;
    features.largePoints = sys::VK_TRUE;
    features.alphaToOne = sys::VK_TRUE;
    features.samplerAnisotropy = sys::VK_TRUE;
    features.textureCompressionETC2 = sys::VK_TRUE;
    features.textureCompressionASTC_LDR = sys::VK_TRUE;
    features.occlusionQueryPrecise = sys::VK_TRUE;
    features.pipelineStatisticsQuery = sys::VK_TRUE;
    features.fragmentStoresAndAtomics = sys::VK_TRUE;
    features.vertexPipelineStoresAndAtomics = sys::VK_TRUE;
    features.shaderImageGatherExtended = sys::VK_TRUE;
    features.shaderStorageImageExtendedFormats = sys::VK_TRUE;
    features.shaderStorageImageMultisample = sys::VK_TRUE;
    features.shaderStorageImageReadWithoutFormat = sys::VK_TRUE;
    features.shaderStorageImageWriteWithoutFormat = sys::VK_TRUE;
    features.shaderUniformBufferArrayDynamicIndexing = sys::VK_TRUE;
    features.shaderSampledImageArrayDynamicIndexing = sys::VK_TRUE;
    features.shaderStorageBufferArrayDynamicIndexing = sys::VK_TRUE;
    features.shaderStorageImageArrayDynamicIndexing = sys::VK_TRUE;
    features.shaderClipDistance = sys::VK_TRUE;
    features.shaderCullDistance = sys::VK_TRUE;
    features.shaderTessellationAndGeometryPointSize = sys::VK_TRUE;
    features.shaderInt64 = sys::VK_TRUE;
    features.shaderInt16 = sys::VK_TRUE;
}

/// Populate a `VkPhysicalDevice*Features*` `pNext` node with VROOOM's supported feature flags.
/// Returns `Some(end_byte_offset)` (exclusive end of the last `VkBool32` field, excluding trailing
/// struct padding) when `(*node).sType` is a recognized feature struct, or `None` otherwise.
unsafe fn fill_feature_struct_node(node: *mut sys::VkBaseOutStructure) -> Option<usize> {
    macro_rules! feat_end {
        ($ty:ty, $last:ident) => {
            Some(core::mem::offset_of!($ty, $last) + core::mem::size_of::<sys::VkBool32>())
        };
    }
    match (*node).sType {
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceSynchronization2Features>(node);
            f.synchronization2 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceSynchronization2Features, synchronization2)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDynamicRenderingFeatures>(node);
            f.dynamicRendering = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceDynamicRenderingFeatures, dynamicRendering)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceBufferDeviceAddressFeatures>(node);
            f.bufferDeviceAddress = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceBufferDeviceAddressFeatures,
                bufferDeviceAddressMultiDevice
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevice8BitStorageFeatures>(node);
            f.storageBuffer8BitAccess = sys::VK_TRUE;
            f.uniformAndStorageBuffer8BitAccess = sys::VK_TRUE;
            f.storagePushConstant8 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevice8BitStorageFeatures, storagePushConstant8)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevice16BitStorageFeatures>(node);
            f.storageBuffer16BitAccess = sys::VK_TRUE;
            f.uniformAndStorageBuffer16BitAccess = sys::VK_TRUE;
            f.storagePushConstant16 = sys::VK_TRUE;
            f.storageInputOutput16 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevice16BitStorageFeatures, storageInputOutput16)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderFloat16Int8Features>(node);
            f.shaderFloat16 = sys::VK_TRUE;
            f.shaderInt8 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderFloat16Int8Features, shaderInt8)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderDrawParametersFeatures>(node);
            f.shaderDrawParameters = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderDrawParametersFeatures, shaderDrawParameters)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderAtomicInt64Features>(node);
            f.shaderBufferInt64Atomics = sys::VK_TRUE;
            f.shaderSharedInt64Atomics = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderAtomicInt64Features, shaderSharedInt64Atomics)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceScalarBlockLayoutFeatures>(node);
            f.scalarBlockLayout = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceScalarBlockLayoutFeatures, scalarBlockLayout)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceUniformBufferStandardLayoutFeatures>(node);
            f.uniformBufferStandardLayout = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceUniformBufferStandardLayoutFeatures,
                uniformBufferStandardLayout
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures>(node);
            f.shaderSubgroupExtendedTypes = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures,
                shaderSubgroupExtendedTypes
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceHostQueryResetFeatures>(node);
            f.hostQueryReset = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceHostQueryResetFeatures, hostQueryReset)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures,
            >(node);
            f.shaderDemoteToHelperInvocation = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures,
                shaderDemoteToHelperInvocation
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceShaderTerminateInvocationFeatures>(node);
            f.shaderTerminateInvocation = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderTerminateInvocationFeatures,
                shaderTerminateInvocation
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance4Features>(node);
            f.maintenance4 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance4Features, maintenance4)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceProvokingVertexFeaturesEXT>(node);
            f.provokingVertexLast = sys::VK_TRUE;
            f.transformFeedbackPreservesProvokingVertex = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceProvokingVertexFeaturesEXT,
                transformFeedbackPreservesProvokingVertex
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceTransformFeedbackFeaturesEXT>(node);
            f.transformFeedback = sys::VK_TRUE;
            f.geometryStreams = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceTransformFeedbackFeaturesEXT,
                geometryStreams
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMultiviewFeatures>(node);
            f.multiview = sys::VK_TRUE;
            f.multiviewGeometryShader = sys::VK_TRUE;
            f.multiviewTessellationShader = sys::VK_FALSE;
            feat_end!(sys::VkPhysicalDeviceMultiviewFeatures, multiviewTessellationShader)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR>(node);
            f.deviceAddressCommands = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR,
                deviceAddressCommands
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceProtectedMemoryFeatures>(node);
            f.protectedMemory = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceProtectedMemoryFeatures, protectedMemory)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceSamplerYcbcrConversionFeatures>(node);
            f.samplerYcbcrConversion = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceSamplerYcbcrConversionFeatures, samplerYcbcrConversion)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVariablePointersFeatures>(node);
            f.variablePointersStorageBuffer = sys::VK_TRUE;
            f.variablePointers = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVariablePointersFeatures, variablePointers)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDescriptorIndexingFeatures>(node);
            f.shaderInputAttachmentArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderUniformTexelBufferArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderStorageTexelBufferArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderUniformBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderSampledImageArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageImageArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderInputAttachmentArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderUniformTexelBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageTexelBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.descriptorBindingUniformBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingSampledImageUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageImageUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingUniformTexelBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageTexelBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingUpdateUnusedWhilePending = sys::VK_TRUE;
            f.descriptorBindingPartiallyBound = sys::VK_TRUE;
            f.descriptorBindingVariableDescriptorCount = sys::VK_TRUE;
            f.runtimeDescriptorArray = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceDescriptorIndexingFeatures, runtimeDescriptorArray)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceImagelessFramebufferFeatures>(node);
            f.imagelessFramebuffer = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceImagelessFramebufferFeatures, imagelessFramebuffer)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures>(node);
            f.separateDepthStencilLayouts = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures,
                separateDepthStencilLayouts
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceTimelineSemaphoreFeatures>(node);
            f.timelineSemaphore = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceTimelineSemaphoreFeatures, timelineSemaphore)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkanMemoryModelFeatures>(node);
            f.vulkanMemoryModel = sys::VK_TRUE;
            f.vulkanMemoryModelDeviceScope = sys::VK_TRUE;
            f.vulkanMemoryModelAvailabilityVisibilityChains = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceVulkanMemoryModelFeatures,
                vulkanMemoryModelAvailabilityVisibilityChains
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceImageRobustnessFeatures>(node);
            f.robustImageAccess = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceImageRobustnessFeatures, robustImageAccess)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceInlineUniformBlockFeatures>(node);
            f.inlineUniformBlock = sys::VK_TRUE;
            f.descriptorBindingInlineUniformBlockUpdateAfterBind = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceInlineUniformBlockFeatures,
                descriptorBindingInlineUniformBlockUpdateAfterBind
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDevicePipelineCreationCacheControlFeatures>(node);
            f.pipelineCreationCacheControl = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePipelineCreationCacheControlFeatures,
                pipelineCreationCacheControl
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePrivateDataFeatures>(node);
            f.privateData = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePrivateDataFeatures, privateData)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceShaderIntegerDotProductFeatures>(node);
            f.shaderIntegerDotProduct = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderIntegerDotProductFeatures,
                shaderIntegerDotProduct
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceSubgroupSizeControlFeatures>(node);
            f.subgroupSizeControl = sys::VK_TRUE;
            f.computeFullSubgroups = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceSubgroupSizeControlFeatures, computeFullSubgroups)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceAccelerationStructureFeaturesKHR>(node);
            f.accelerationStructure = sys::VK_TRUE;
            f.accelerationStructureCaptureReplay = sys::VK_FALSE;
            f.accelerationStructureIndirectBuild = sys::VK_TRUE;
            f.accelerationStructureHostCommands = sys::VK_TRUE;
            f.descriptorBindingAccelerationStructureUpdateAfterBind = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceAccelerationStructureFeaturesKHR,
                descriptorBindingAccelerationStructureUpdateAfterBind
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceRayQueryFeaturesKHR>(node);
            f.rayQuery = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceRayQueryFeaturesKHR, rayQuery)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES => {
            let _ = zero_out_struct::<sys::VkPhysicalDeviceTextureCompressionASTCHDRFeatures>(node);
            feat_end!(
                sys::VkPhysicalDeviceTextureCompressionASTCHDRFeatures,
                textureCompressionASTC_HDR
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures,
            >(node);
            f.shaderZeroInitializeWorkgroupMemory = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures,
                shaderZeroInitializeWorkgroupMemory
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceDynamicRenderingLocalReadFeatures>(node);
            f.dynamicRenderingLocalRead = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceDynamicRenderingLocalReadFeatures,
                dynamicRenderingLocalRead
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceGlobalPriorityQueryFeatures>(node);
            f.globalPriorityQuery = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceGlobalPriorityQueryFeatures, globalPriorityQuery)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceIndexTypeUint8Features>(node);
            f.indexTypeUint8 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceIndexTypeUint8Features, indexTypeUint8)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT => {
            let f = zero_out_struct::<
                sys::VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT,
            >(node);
            f.primitiveTopologyListRestart = sys::VK_TRUE;
            f.primitiveTopologyPatchListRestart = sys::VK_FALSE;
            feat_end!(
                sys::VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT,
                primitiveTopologyPatchListRestart
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDevice4444FormatsFeaturesEXT>(node);
            f.formatA4R4G4B4 = sys::VK_TRUE;
            f.formatA4B4G4R4 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevice4444FormatsFeaturesEXT, formatA4B4G4R4)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDepthClipControlFeaturesEXT>(node);
            f.depthClipControl = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceDepthClipControlFeaturesEXT, depthClipControl)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceCustomBorderColorFeaturesEXT>(node);
            f.customBorderColors = sys::VK_TRUE;
            f.customBorderColorWithoutFormat = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceCustomBorderColorFeaturesEXT,
                customBorderColorWithoutFormat
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceBorderColorSwizzleFeaturesEXT>(node);
            f.borderColorSwizzle = sys::VK_TRUE;
            f.borderColorSwizzleFromImage = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceBorderColorSwizzleFeaturesEXT,
                borderColorSwizzleFromImage
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceExtendedDynamicStateFeaturesEXT>(node);
            f.extendedDynamicState = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceExtendedDynamicStateFeaturesEXT,
                extendedDynamicState
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceExtendedDynamicState2FeaturesEXT>(node);
            f.extendedDynamicState2 = sys::VK_TRUE;
            f.extendedDynamicState2LogicOp = sys::VK_TRUE;
            f.extendedDynamicState2PatchControlPoints = sys::VK_FALSE;
            feat_end!(
                sys::VkPhysicalDeviceExtendedDynamicState2FeaturesEXT,
                extendedDynamicState2PatchControlPoints
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT>(
                node,
            );
            f.vertexInputDynamicState = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT,
                vertexInputDynamicState
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR>(
                node,
            );
            f.pipelineExecutableInfo = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR,
                pipelineExecutableInfo
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceImage2DViewOf3DFeaturesEXT>(node);
            f.image2DViewOf3D = sys::VK_TRUE;
            f.sampler2DViewOf3D = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceImage2DViewOf3DFeaturesEXT,
                sampler2DViewOf3D
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceLineRasterizationFeatures>(node);
            f.rectangularLines = sys::VK_TRUE;
            f.bresenhamLines = sys::VK_TRUE;
            f.stippledRectangularLines = sys::VK_TRUE;
            f.stippledBresenhamLines = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceLineRasterizationFeatures, stippledSmoothLines)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance5Features>(node);
            f.maintenance5 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance5Features, maintenance5)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance6Features>(node);
            f.maintenance6 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance6Features, maintenance6)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePipelineRobustnessFeatures>(node);
            f.pipelineRobustness = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePipelineRobustnessFeatures, pipelineRobustness)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePipelineProtectedAccessFeatures>(node);
            f.pipelineProtectedAccess = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePipelineProtectedAccessFeatures,
                pipelineProtectedAccess
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT => {
            let f =
                zero_out_struct::<sys::VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT>(node);
            f.primitivesGeneratedQuery = sys::VK_TRUE;
            f.primitivesGeneratedQueryWithRasterizerDiscard = sys::VK_TRUE;
            f.primitivesGeneratedQueryWithNonZeroStreams = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT,
                primitivesGeneratedQueryWithNonZeroStreams
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance7FeaturesKHR>(node);
            f.maintenance7 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance7FeaturesKHR, maintenance7)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance8FeaturesKHR>(node);
            f.maintenance8 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance8FeaturesKHR, maintenance8)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance9FeaturesKHR>(node);
            f.maintenance9 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance9FeaturesKHR, maintenance9)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance10FeaturesKHR>(node);
            f.maintenance10 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance10FeaturesKHR, maintenance10)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_11_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceMaintenance11FeaturesKHR>(node);
            f.maintenance11 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceMaintenance11FeaturesKHR, maintenance11)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_FLAGS_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceExtendedFlagsFeaturesKHR>(node);
            f.extendedFlags = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceExtendedFlagsFeaturesKHR, extendedFlags)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>(node);
            f.graphicsPipelineLibrary = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT,
                graphicsPipelineLibrary
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePipelineBinaryFeaturesKHR>(node);
            f.pipelineBinaries = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePipelineBinaryFeaturesKHR, pipelineBinaries)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceFaultFeaturesKHR>(node);
            f.deviceFault = sys::VK_TRUE;
            f.deviceFaultVendorBinary = sys::VK_FALSE;
            f.deviceFaultReportMasked = sys::VK_FALSE;
            f.deviceFaultDeviceLostOnMasked = sys::VK_FALSE;
            feat_end!(
                sys::VkPhysicalDeviceFaultFeaturesKHR,
                deviceFaultDeviceLostOnMasked
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceFaultFeaturesEXT>(node);
            f.deviceFault = sys::VK_TRUE;
            f.deviceFaultVendorBinary = sys::VK_FALSE;
            feat_end!(sys::VkPhysicalDeviceFaultFeaturesEXT, deviceFaultVendorBinary)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_MEMORY_REPORT_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceDeviceMemoryReportFeaturesEXT>(node);
            f.deviceMemoryReport = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceDeviceMemoryReportFeaturesEXT,
                deviceMemoryReport
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceAddressBindingReportFeaturesEXT>(node);
            f.reportAddressBinding = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceAddressBindingReportFeaturesEXT,
                reportAddressBinding
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceImageCompressionControlFeaturesEXT>(node);
            f.imageCompressionControl = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceImageCompressionControlFeaturesEXT,
                imageCompressionControl
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_SWAPCHAIN_FEATURES_EXT => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceImageCompressionControlSwapchainFeaturesEXT,
            >(node);
            f.imageCompressionControlSwapchain = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceImageCompressionControlSwapchainFeaturesEXT,
                imageCompressionControlSwapchain
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR>(node);
            f.swapchainMaintenance1 = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR,
                swapchainMaintenance1
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_MODE_FIFO_LATEST_READY_FEATURES_KHR => {
            let f = zero_out_struct::<
                sys::VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR,
            >(node);
            f.presentModeFifoLatestReady = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR,
                presentModeFifoLatestReady
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentIdFeaturesKHR>(node);
            f.presentId = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePresentIdFeaturesKHR, presentId)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentId2FeaturesKHR>(node);
            f.presentId2 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePresentId2FeaturesKHR, presentId2)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentWaitFeaturesKHR>(node);
            f.presentWait = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePresentWaitFeaturesKHR, presentWait)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_2_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentWait2FeaturesKHR>(node);
            f.presentWait2 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDevicePresentWait2FeaturesKHR, presentWait2)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT => {
            let f = zero_out_struct::<sys::VkPhysicalDevicePresentTimingFeaturesEXT>(node);
            f.presentTiming = sys::VK_TRUE;
            f.presentAtAbsoluteTime = sys::VK_TRUE;
            f.presentAtRelativeTime = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDevicePresentTimingFeaturesEXT,
                presentAtRelativeTime
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderExpectAssumeFeatures>(node);
            f.shaderExpectAssume = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderExpectAssumeFeatures, shaderExpectAssume)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderFloatControls2Features>(node);
            f.shaderFloatControls2 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderFloatControls2Features, shaderFloatControls2)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderSubgroupRotateFeatures>(node);
            f.shaderSubgroupRotate = sys::VK_TRUE;
            f.shaderSubgroupRotateClustered = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderSubgroupRotateFeatures,
                shaderSubgroupRotateClustered
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR>(node);
            f.shaderMaximalReconvergence = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR,
                shaderMaximalReconvergence
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR,
            >(node);
            f.shaderSubgroupUniformControlFlow = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR,
                shaderSubgroupUniformControlFlow
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceShaderQuadControlFeaturesKHR>(node);
            f.shaderQuadControl = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceShaderQuadControlFeaturesKHR, shaderQuadControl)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR>(node);
            f.computeDerivativeGroupQuads = sys::VK_TRUE;
            f.computeDerivativeGroupLinear = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR,
                computeDerivativeGroupLinear
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR => {
            let f = zero_out_struct::<
                sys::VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
            >(node);
            f.workgroupMemoryExplicitLayout = sys::VK_TRUE;
            f.workgroupMemoryExplicitLayoutScalarBlockLayout = sys::VK_TRUE;
            f.workgroupMemoryExplicitLayout8BitAccess = sys::VK_TRUE;
            f.workgroupMemoryExplicitLayout16BitAccess = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
                workgroupMemoryExplicitLayout16BitAccess
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVertexAttributeDivisorFeatures>(node);
            f.vertexAttributeInstanceRateDivisor = sys::VK_TRUE;
            f.vertexAttributeInstanceRateZeroDivisor = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceVertexAttributeDivisorFeatures,
                vertexAttributeInstanceRateZeroDivisor
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkan11Features>(node);
            f.storageBuffer16BitAccess = sys::VK_TRUE;
            f.uniformAndStorageBuffer16BitAccess = sys::VK_TRUE;
            f.storagePushConstant16 = sys::VK_TRUE;
            f.storageInputOutput16 = sys::VK_TRUE;
            f.multiview = sys::VK_TRUE;
            f.multiviewGeometryShader = sys::VK_TRUE;
            f.variablePointersStorageBuffer = sys::VK_TRUE;
            f.variablePointers = sys::VK_TRUE;
            f.protectedMemory = sys::VK_TRUE;
            f.samplerYcbcrConversion = sys::VK_TRUE;
            f.shaderDrawParameters = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVulkan11Features, shaderDrawParameters)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkan12Features>(node);
            f.samplerMirrorClampToEdge = sys::VK_TRUE;
            f.drawIndirectCount = sys::VK_TRUE;
            f.storageBuffer8BitAccess = sys::VK_TRUE;
            f.uniformAndStorageBuffer8BitAccess = sys::VK_TRUE;
            f.storagePushConstant8 = sys::VK_TRUE;
            f.shaderBufferInt64Atomics = sys::VK_TRUE;
            f.shaderSharedInt64Atomics = sys::VK_TRUE;
            f.shaderFloat16 = sys::VK_TRUE;
            f.shaderInt8 = sys::VK_TRUE;
            f.descriptorIndexing = sys::VK_TRUE;
            f.shaderInputAttachmentArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderUniformTexelBufferArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderStorageTexelBufferArrayDynamicIndexing = sys::VK_TRUE;
            f.shaderUniformBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderSampledImageArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageImageArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderInputAttachmentArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderUniformTexelBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.shaderStorageTexelBufferArrayNonUniformIndexing = sys::VK_TRUE;
            f.descriptorBindingUniformBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingSampledImageUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageImageUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingUniformTexelBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingStorageTexelBufferUpdateAfterBind = sys::VK_TRUE;
            f.descriptorBindingUpdateUnusedWhilePending = sys::VK_TRUE;
            f.descriptorBindingPartiallyBound = sys::VK_TRUE;
            f.descriptorBindingVariableDescriptorCount = sys::VK_TRUE;
            f.runtimeDescriptorArray = sys::VK_TRUE;
            f.scalarBlockLayout = sys::VK_TRUE;
            f.imagelessFramebuffer = sys::VK_TRUE;
            f.uniformBufferStandardLayout = sys::VK_TRUE;
            f.shaderSubgroupExtendedTypes = sys::VK_TRUE;
            f.separateDepthStencilLayouts = sys::VK_TRUE;
            f.hostQueryReset = sys::VK_TRUE;
            f.timelineSemaphore = sys::VK_TRUE;
            f.bufferDeviceAddress = sys::VK_TRUE;
            f.vulkanMemoryModel = sys::VK_TRUE;
            f.vulkanMemoryModelDeviceScope = sys::VK_TRUE;
            f.vulkanMemoryModelAvailabilityVisibilityChains = sys::VK_TRUE;
            f.subgroupBroadcastDynamicId = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVulkan12Features, subgroupBroadcastDynamicId)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RELAXED_LINE_RASTERIZATION_FEATURES_IMG => {
            let f =
                zero_out_struct::<sys::VkPhysicalDeviceRelaxedLineRasterizationFeaturesIMG>(node);
            f.relaxedLineRasterization = sys::VK_TRUE;
            feat_end!(
                sys::VkPhysicalDeviceRelaxedLineRasterizationFeaturesIMG,
                relaxedLineRasterization
            )
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceHostImageCopyFeatures>(node);
            f.hostImageCopy = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceHostImageCopyFeatures, hostImageCopy)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkan13Features>(node);
            f.robustImageAccess = sys::VK_TRUE;
            f.inlineUniformBlock = sys::VK_TRUE;
            f.descriptorBindingInlineUniformBlockUpdateAfterBind = sys::VK_TRUE;
            f.pipelineCreationCacheControl = sys::VK_TRUE;
            f.privateData = sys::VK_TRUE;
            f.shaderDemoteToHelperInvocation = sys::VK_TRUE;
            f.shaderTerminateInvocation = sys::VK_TRUE;
            f.subgroupSizeControl = sys::VK_TRUE;
            f.computeFullSubgroups = sys::VK_TRUE;
            f.shaderZeroInitializeWorkgroupMemory = sys::VK_TRUE;
            f.synchronization2 = sys::VK_TRUE;
            f.dynamicRendering = sys::VK_TRUE;
            f.shaderIntegerDotProduct = sys::VK_TRUE;
            f.maintenance4 = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVulkan13Features, maintenance4)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES => {
            let f = zero_out_struct::<sys::VkPhysicalDeviceVulkan14Features>(node);
            f.globalPriorityQuery = sys::VK_TRUE;
            f.shaderSubgroupRotate = sys::VK_TRUE;
            f.shaderSubgroupRotateClustered = sys::VK_TRUE;
            f.shaderFloatControls2 = sys::VK_TRUE;
            f.shaderExpectAssume = sys::VK_TRUE;
            f.rectangularLines = sys::VK_TRUE;
            f.bresenhamLines = sys::VK_TRUE;
            f.stippledRectangularLines = sys::VK_TRUE;
            f.stippledBresenhamLines = sys::VK_TRUE;
            f.vertexAttributeInstanceRateDivisor = sys::VK_TRUE;
            f.vertexAttributeInstanceRateZeroDivisor = sys::VK_TRUE;
            f.indexTypeUint8 = sys::VK_TRUE;
            f.dynamicRenderingLocalRead = sys::VK_TRUE;
            f.maintenance5 = sys::VK_TRUE;
            f.maintenance6 = sys::VK_TRUE;
            f.pipelineProtectedAccess = sys::VK_TRUE;
            f.pipelineRobustness = sys::VK_TRUE;
            f.hostImageCopy = sys::VK_TRUE;
            f.pushDescriptor = sys::VK_TRUE;
            feat_end!(sys::VkPhysicalDeviceVulkan14Features, pushDescriptor)
        }
        sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FORMAT_RESOLVE_FEATURES_ANDROID => {
            let f = zero_out_struct::<android::VkPhysicalDeviceExternalFormatResolveFeaturesANDROID>(
                node,
            );
            f.external_format_resolve = sys::VK_TRUE;
            feat_end!(
                android::VkPhysicalDeviceExternalFormatResolveFeaturesANDROID,
                external_format_resolve
            )
        }
        _ => None,
    }
}

unsafe fn check_core_features_supported(req: &sys::VkPhysicalDeviceFeatures) -> bool {
    let mut sup = sys::VkPhysicalDeviceFeatures::default();
    fill_physical_device_features(&mut sup);
    let n = core::mem::size_of::<sys::VkPhysicalDeviceFeatures>() / core::mem::size_of::<u32>();
    let rp = req as *const sys::VkPhysicalDeviceFeatures as *const u32;
    let sp = &sup as *const sys::VkPhysicalDeviceFeatures as *const u32;
    for i in 0..n {
        if *rp.add(i) != 0 && *sp.add(i) == 0 {
            return false;
        }
    }
    true
}

unsafe fn validate_device_create_features(ci: &sys::VkDeviceCreateInfo) -> bool {
    if !ci.pEnabledFeatures.is_null() && !check_core_features_supported(&*ci.pEnabledFeatures) {
        return false;
    }
    let mut ok = true;
    walk_pnext(ci.pNext, |node| {
        if !ok {
            return;
        }
        if (*node).sType == sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 {
            let f2 = &*(node as *const sys::VkPhysicalDeviceFeatures2);
            if !check_core_features_supported(&f2.features) {
                ok = false;
            }
            return;
        }
        let mut scratch = [0u64; 64]; // 512 bytes, 8-byte aligned
        let out_node = scratch.as_mut_ptr() as *mut sys::VkBaseOutStructure;
        (*out_node).sType = (*node).sType;
        (*out_node).pNext = core::ptr::null_mut();
        if let Some(end_byte) = fill_feature_struct_node(out_node) {
            let start = core::mem::size_of::<sys::VkBaseOutStructure>();
            debug_assert!(end_byte <= core::mem::size_of_val(&scratch));
            let count = (end_byte - start) / core::mem::size_of::<u32>();
            let req_ptr = (node as *const u8).add(start) as *const u32;
            let sup_ptr = (out_node as *const u8).add(start) as *const u32;
            for i in 0..count {
                if *req_ptr.add(i) != 0 && *sup_ptr.add(i) == 0 {
                    ok = false;
                    break;
                }
            }
        }
    });
    ok
}

struct PipeExecInfo {
    stage: sys::VkShaderStageFlags,
    name: &'static str,
    description: &'static str,
    stats: Vec<(&'static str, &'static str, u64)>,
    summary: String,
}

fn collect_pipeline_executables(ps: &PipelineState, wave_lanes: u32) -> Vec<PipeExecInfo> {
    let mut out = Vec::new();
    if let Some(ref cs) = ps.compute {
        out.push(PipeExecInfo {
            stage: sys::VK_SHADER_STAGE_COMPUTE_BIT,
            name: "Compute Shader",
            description: "VROOOM Cranelift SIMD compute wave kernel",
            stats: vec![
                ("SIMD Wave Lanes", "Number of lanes executed per SIMD wave", wave_lanes as u64),
                (
                    "Workgroup Shared Memory Bytes",
                    "LDS bytes allocated per workgroup",
                    cs.workgroup_mem_bytes as u64,
                ),
                (
                    "Coroutine Spill Frame Bytes",
                    "Barrier coroutine spill slab bytes per invocation",
                    cs.spill_frame_bytes as u64,
                ),
                (
                    "Texture Sample Sites",
                    "Number of specialized texture sampling sites",
                    cs.sample_sites.len() as u64,
                ),
            ],
            summary: format!(
                "VROOOM Compute Kernel: local_size={:?}, wave_lanes={}, lds_bytes={}, spill_bytes={}, barrier={}, sample_sites={}\n",
                cs.local_size,
                wave_lanes,
                cs.workgroup_mem_bytes,
                cs.spill_frame_bytes,
                cs.has_control_barrier,
                cs.sample_sites.len(),
            ),
        });
    }
    if let Some(ref gfx) = ps.graphics {
        out.push(PipeExecInfo {
            stage: sys::VK_SHADER_STAGE_VERTEX_BIT,
            name: "Vertex Shader",
            description: "VROOOM Cranelift SIMD vertex wave kernel",
            stats: vec![
                ("SIMD Wave Lanes", "Number of lanes executed per SIMD wave", wave_lanes as u64),
                (
                    "Output Varying Scalars",
                    "Number of scalar varying outputs written by vertex shader",
                    gfx.vs.output_varying_scalars as u64,
                ),
                (
                    "Texture Sample Sites",
                    "Number of specialized texture sampling sites",
                    gfx.vs.sample_sites.len() as u64,
                ),
            ],
            summary: format!(
                "VROOOM Vertex Kernel: wave_lanes={}, output_varyings={}, clip_dists={}, cull_dists={}, sample_sites={}\n",
                wave_lanes,
                gfx.vs.output_varying_scalars,
                gfx.vs.clip_distance_count,
                gfx.vs.cull_distance_count,
                gfx.vs.sample_sites.len(),
            ),
        });
        if let Some(ref gs) = gfx.gs {
            out.push(PipeExecInfo {
                stage: sys::VK_SHADER_STAGE_GEOMETRY_BIT,
                name: "Geometry Shader",
                description: "VROOOM Cranelift geometry shader kernel",
                stats: vec![
                    ("Max Output Vertices", "Maximum vertices emitted per invocation", gs.max_vertices as u64),
                    ("Invocations", "Number of geometry shader invocations per primitive", gs.invocations as u64),
                    (
                        "Output Varying Scalars",
                        "Number of scalar varying outputs written by geometry shader",
                        gs.output_varying_scalars as u64,
                    ),
                ],
                summary: format!(
                    "VROOOM Geometry Kernel: max_vertices={}, invocations={}, output_varyings={}, sample_sites={}\n",
                    gs.max_vertices,
                    gs.invocations,
                    gs.output_varying_scalars,
                    gs.sample_sites.len(),
                ),
            });
        }
        if let Some(ref fs) = gfx.fs {
            out.push(PipeExecInfo {
                stage: sys::VK_SHADER_STAGE_FRAGMENT_BIT,
                name: "Fragment Shader",
                description: "VROOOM Cranelift SIMD fragment wave kernel",
                stats: vec![
                    ("SIMD Wave Lanes", "Number of lanes executed per SIMD wave", wave_lanes as u64),
                    (
                        "Input Varying Scalars",
                        "Number of scalar varying inputs read by fragment shader",
                        fs.input_varying_scalars as u64,
                    ),
                    (
                        "Texture Sample Sites",
                        "Number of specialized texture sampling sites",
                        fs.sample_sites.len() as u64,
                    ),
                ],
                summary: format!(
                    "VROOOM Fragment Kernel: wave_lanes={}, input_varyings={}, fast_affine={}, discard={}, writes_depth={}, writes_sref={}, sample_sites={}\n",
                    wave_lanes,
                    fs.input_varying_scalars,
                    fs.fast_affine_nodepth_fn.is_some(),
                    fs.uses_discard,
                    fs.writes_depth,
                    fs.writes_stencil_ref,
                    fs.sample_sites.len(),
                ),
            });
        }
    }
    out
}

fn is_supported_depth_stencil_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_D16_UNORM
            | sys::VK_FORMAT_X8_D24_UNORM_PACK32
            | sys::VK_FORMAT_D32_SFLOAT
            | sys::VK_FORMAT_S8_UINT
            | sys::VK_FORMAT_D16_UNORM_S8_UINT
            | sys::VK_FORMAT_D24_UNORM_S8_UINT
            | sys::VK_FORMAT_D32_SFLOAT_S8_UINT
    )
}

fn is_supported_color_image_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_R8_SNORM
            | sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8_SRGB
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8_SNORM
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8_SRGB
            | sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_SNORM
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_R8G8B8A8_SRGB
            | sys::VK_FORMAT_B8G8R8A8_UNORM
            | sys::VK_FORMAT_B8G8R8A8_SNORM
            | sys::VK_FORMAT_B8G8R8A8_SRGB
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SRGB_PACK32
            | sys::VK_FORMAT_R4G4B4A4_UNORM_PACK16
            | sys::VK_FORMAT_B4G4R4A4_UNORM_PACK16
            | sys::VK_FORMAT_A4R4G4B4_UNORM_PACK16
            | sys::VK_FORMAT_A4B4G4R4_UNORM_PACK16
            | sys::VK_FORMAT_R5G6B5_UNORM_PACK16
            | sys::VK_FORMAT_B5G6R5_UNORM_PACK16
            | sys::VK_FORMAT_R5G5B5A1_UNORM_PACK16
            | sys::VK_FORMAT_B5G5R5A1_UNORM_PACK16
            | sys::VK_FORMAT_A1R5G5B5_UNORM_PACK16
            | sys::VK_FORMAT_A1B5G5R5_UNORM_PACK16
            | sys::VK_FORMAT_A8_UNORM
            | sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_B10G11R11_UFLOAT_PACK32
            | sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
            | sys::VK_FORMAT_R16_UNORM
            | sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16_SFLOAT
            | sys::VK_FORMAT_R16G16_UNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16_SFLOAT
            | sys::VK_FORMAT_R16G16B16A16_UNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM
            | sys::VK_FORMAT_R16G16B16A16_UINT
            | sys::VK_FORMAT_R16G16B16A16_SINT
            | sys::VK_FORMAT_R16G16B16A16_SFLOAT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32_SFLOAT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32_SFLOAT
            | sys::VK_FORMAT_R32G32B32A32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
            | sys::VK_FORMAT_R32G32B32A32_SFLOAT
    )
}

fn is_supported_vertex_format(format: sys::VkFormat) -> bool {
    matches!(
        format,
        sys::VK_FORMAT_R8_UNORM
            | sys::VK_FORMAT_R8_SNORM
            | sys::VK_FORMAT_R8_USCALED
            | sys::VK_FORMAT_R8_SSCALED
            | sys::VK_FORMAT_R8_UINT
            | sys::VK_FORMAT_R8_SINT
            | sys::VK_FORMAT_R8G8_UNORM
            | sys::VK_FORMAT_R8G8_SNORM
            | sys::VK_FORMAT_R8G8_USCALED
            | sys::VK_FORMAT_R8G8_SSCALED
            | sys::VK_FORMAT_R8G8_UINT
            | sys::VK_FORMAT_R8G8_SINT
            | sys::VK_FORMAT_R8G8B8_UNORM
            | sys::VK_FORMAT_R8G8B8_SNORM
            | sys::VK_FORMAT_R8G8B8_USCALED
            | sys::VK_FORMAT_R8G8B8_SSCALED
            | sys::VK_FORMAT_R8G8B8_UINT
            | sys::VK_FORMAT_R8G8B8_SINT
            | sys::VK_FORMAT_R8G8B8A8_UNORM
            | sys::VK_FORMAT_R8G8B8A8_SNORM
            | sys::VK_FORMAT_R8G8B8A8_USCALED
            | sys::VK_FORMAT_R8G8B8A8_SSCALED
            | sys::VK_FORMAT_R8G8B8A8_UINT
            | sys::VK_FORMAT_R8G8B8A8_SINT
            | sys::VK_FORMAT_B8G8R8A8_UNORM
            | sys::VK_FORMAT_A8B8G8R8_UNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SNORM_PACK32
            | sys::VK_FORMAT_A8B8G8R8_UINT_PACK32
            | sys::VK_FORMAT_A8B8G8R8_SINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UNORM_PACK32
            | sys::VK_FORMAT_A2R10G10B10_SNORM_PACK32
            | sys::VK_FORMAT_A2R10G10B10_UINT_PACK32
            | sys::VK_FORMAT_A2R10G10B10_SINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32
            | sys::VK_FORMAT_A2B10G10R10_SNORM_PACK32
            | sys::VK_FORMAT_A2B10G10R10_UINT_PACK32
            | sys::VK_FORMAT_A2B10G10R10_SINT_PACK32
            | sys::VK_FORMAT_R16_UNORM
            | sys::VK_FORMAT_R16_SNORM
            | sys::VK_FORMAT_R16_USCALED
            | sys::VK_FORMAT_R16_SSCALED
            | sys::VK_FORMAT_R16_UINT
            | sys::VK_FORMAT_R16_SINT
            | sys::VK_FORMAT_R16_SFLOAT
            | sys::VK_FORMAT_R16G16_UNORM
            | sys::VK_FORMAT_R16G16_SNORM
            | sys::VK_FORMAT_R16G16_USCALED
            | sys::VK_FORMAT_R16G16_SSCALED
            | sys::VK_FORMAT_R16G16_UINT
            | sys::VK_FORMAT_R16G16_SINT
            | sys::VK_FORMAT_R16G16_SFLOAT
            | sys::VK_FORMAT_R16G16B16_UNORM
            | sys::VK_FORMAT_R16G16B16_SNORM
            | sys::VK_FORMAT_R16G16B16_USCALED
            | sys::VK_FORMAT_R16G16B16_SSCALED
            | sys::VK_FORMAT_R16G16B16_UINT
            | sys::VK_FORMAT_R16G16B16_SINT
            | sys::VK_FORMAT_R16G16B16_SFLOAT
            | sys::VK_FORMAT_R16G16B16A16_UNORM
            | sys::VK_FORMAT_R16G16B16A16_SNORM
            | sys::VK_FORMAT_R16G16B16A16_USCALED
            | sys::VK_FORMAT_R16G16B16A16_SSCALED
            | sys::VK_FORMAT_R16G16B16A16_UINT
            | sys::VK_FORMAT_R16G16B16A16_SINT
            | sys::VK_FORMAT_R16G16B16A16_SFLOAT
            | sys::VK_FORMAT_R32_UINT
            | sys::VK_FORMAT_R32_SINT
            | sys::VK_FORMAT_R32_SFLOAT
            | sys::VK_FORMAT_R32G32_UINT
            | sys::VK_FORMAT_R32G32_SINT
            | sys::VK_FORMAT_R32G32_SFLOAT
            | sys::VK_FORMAT_R32G32B32_UINT
            | sys::VK_FORMAT_R32G32B32_SINT
            | sys::VK_FORMAT_R32G32B32_SFLOAT
            | sys::VK_FORMAT_R32G32B32A32_UINT
            | sys::VK_FORMAT_R32G32B32A32_SINT
            | sys::VK_FORMAT_R32G32B32A32_SFLOAT
    )
}

fn compute_format_properties(format: sys::VkFormat) -> sys::VkFormatProperties {
    let mut out = sys::VkFormatProperties::default();
    let fmt_u32 = format as u32;

    if etc2::is_etc2_eac_format(fmt_u32) || astc::is_astc_ldr_format(fmt_u32) {
        let flags = sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        out.linearTilingFeatures = flags;
        out.optimalTilingFeatures = flags;
        return out;
    }

    if ycbcr::is_supported_ycbcr_format(fmt_u32) {
        let mut flags = sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT
            | sys::VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT
            | sys::VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT
            | sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
        if ycbcr::ycbcr_plane_count(fmt_u32) > 1 {
            flags |= sys::VK_FORMAT_FEATURE_DISJOINT_BIT;
        }
        out.linearTilingFeatures = flags;
        out.optimalTilingFeatures = flags;
        return out;
    }

    let Some(info) = format_info(format) else {
        return out;
    };
    if info.is_compressed || info.plane_count != 1 {
        return out;
    }

    if is_supported_depth_stencil_format(format) {
        let mut flags = sys::VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if info.is_depth || info.is_stencil {
            flags |= sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        }
        out.linearTilingFeatures = flags;
        out.optimalTilingFeatures = flags;
        return out;
    }

    if is_supported_color_image_format(format) {
        let is_int = matches!(
            info.components[0].numeric,
            NumericFormat::UInt | NumericFormat::SInt
        );
        let is_srgb = info.is_srgb;
        let is_e5b9 = format == sys::VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        let is_32bit_atomic = matches!(format, sys::VK_FORMAT_R32_UINT | sys::VK_FORMAT_R32_SINT);

        let mut img_flags = sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | sys::VK_FORMAT_FEATURE_BLIT_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
            | sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if !is_e5b9 {
            img_flags |= sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
                | sys::VK_FORMAT_FEATURE_BLIT_DST_BIT;
        }
        if !is_int {
            img_flags |= sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            if !is_e5b9 {
                img_flags |= sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
            }
        }
        if !is_srgb && !is_e5b9 {
            img_flags |= sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
            if is_32bit_atomic {
                img_flags |= sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
            }
        }
        out.linearTilingFeatures = img_flags;
        out.optimalTilingFeatures = img_flags;

        if !is_srgb && !is_e5b9 {
            out.bufferFeatures |= sys::VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT
                | sys::VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
            if is_32bit_atomic {
                out.bufferFeatures |= sys::VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
            }
        }
    }

    if is_supported_vertex_format(format) {
        out.bufferFeatures |= sys::VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    }
    if vrooom_jit::rt::is_supported_as_vertex_format(format as u32) {
        out.bufferFeatures |= sys::VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR;
    }

    out
}

fn fill_queue_family_properties(props: &mut sys::VkQueueFamilyProperties) {
    *props = sys::VkQueueFamilyProperties {
        queueFlags: sys::VK_QUEUE_GRAPHICS_BIT
            | sys::VK_QUEUE_COMPUTE_BIT
            | sys::VK_QUEUE_TRANSFER_BIT
            | sys::VK_QUEUE_PROTECTED_BIT,
        queueCount: 2,
        timestampValidBits: 64,
        minImageTransferGranularity: sys::VkExtent3D {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
}

fn fill_memory_properties(props: &mut sys::VkPhysicalDeviceMemoryProperties) {
    *props = sys::VkPhysicalDeviceMemoryProperties::default();
    props.memoryHeapCount = 1;
    props.memoryHeaps[0] = sys::VkMemoryHeap {
        size: 8u64 * 1024 * 1024 * 1024,
        flags: sys::VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
    };
    props.memoryTypeCount = 2;
    props.memoryTypes[0] = sys::VkMemoryType {
        propertyFlags: sys::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | sys::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | sys::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | sys::VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        heapIndex: 0,
    };
    props.memoryTypes[1] = sys::VkMemoryType {
        propertyFlags: sys::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | sys::VK_MEMORY_PROPERTY_PROTECTED_BIT,
        heapIndex: 0,
    };
}

fn enumerate_extensions(
    list: &[&str],
    p_property_count: *mut u32,
    p_properties: *mut sys::VkExtensionProperties,
) -> sys::VkResult {
    if p_property_count.is_null() {
        return sys::VK_ERROR_INITIALIZATION_FAILED;
    }
    let total = list.len() as u32;
    if p_properties.is_null() {
        unsafe { *p_property_count = total };
        return sys::VK_SUCCESS;
    }
    let cap = unsafe { *p_property_count };
    let count = cap.min(total);
    for (i, &ext_name) in list.iter().take(count as usize).enumerate() {
        let spec_version = vrooom_vk::extensions::extension_meta(ext_name)
            .map(|m| m.spec_version)
            .or_else(|| {
                (ext_name == wsi::VK_KHR_XLIB_SURFACE_EXTENSION_NAME)
                    .then_some(wsi::VK_KHR_XLIB_SURFACE_SPEC_VERSION)
            })
            .or_else(|| android::android_extension_spec_version(ext_name))
            .unwrap_or(1);
        let slot = unsafe { &mut *p_properties.add(i) };
        *slot = sys::VkExtensionProperties::default();
        write_vk_string(&mut slot.extensionName, ext_name);
        slot.specVersion = spec_version;
    }
    unsafe { *p_property_count = count };
    if count < total {
        sys::VK_INCOMPLETE
    } else {
        sys::VK_SUCCESS
    }
}

#[inline]
fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn hash_compute_pipeline_key(
    words: &[u32],
    entry_name: &str,
    spec_key: &[(u32, u64)],
    binding_remap: &[(u32, u32, u32)],
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_update(&mut h, b"COMP");
    for &w in words {
        fnv1a_update(&mut h, &w.to_le_bytes());
    }
    fnv1a_update(&mut h, entry_name.as_bytes());
    for &(k, v) in spec_key {
        fnv1a_update(&mut h, &k.to_le_bytes());
        fnv1a_update(&mut h, &v.to_le_bytes());
    }
    for &(s, b, d) in binding_remap {
        fnv1a_update(&mut h, &s.to_le_bytes());
        fnv1a_update(&mut h, &b.to_le_bytes());
        fnv1a_update(&mut h, &d.to_le_bytes());
    }
    h
}

/// Extract SPIR-V words for a pipeline shader stage, supporting both an explicit
/// `VkShaderModule` handle and a `VK_KHR_maintenance5` inline `VkShaderModuleCreateInfo`
/// chained in `st.pNext` when `st.module == VK_NULL_HANDLE`.
unsafe fn extract_stage_spirv_words(
    dev: &VrooomDevice,
    st: &sys::VkPipelineShaderStageCreateInfo,
) -> Option<(Option<GenHandle>, Vec<u32>)> {
    if !st.module.is_null() {
        let sm_h = GenHandle::from_raw_handle(st.module);
        let sms = dev.pools.shader_modules.lock().unwrap();
        let sm = sms.get(sm_h.slot(), sm_h.generation())?;
        return Some((Some(sm_h), sm.words.clone()));
    }
    let mut inline_words: Option<Vec<u32>> = None;
    walk_pnext(st.pNext, |node| {
        if (*node).sType == sys::VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO {
            let ci = &*(node as *const sys::VkShaderModuleCreateInfo);
            if !ci.pCode.is_null() && ci.codeSize >= 4 && (ci.codeSize % 4) == 0 {
                let n = ci.codeSize / 4;
                inline_words = Some(core::slice::from_raw_parts(ci.pCode, n).to_vec());
            }
        }
    });
    inline_words.map(|w| (None, w))
}

unsafe fn extract_pipeline_create_flags2(
    flags: sys::VkPipelineCreateFlags,
    p_next: *const c_void,
) -> sys::VkPipelineCreateFlags2 {
    let mut out = flags as u64;
    walk_pnext(p_next, |node| {
        if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO {
            let f2 = &*(node as *const sys::VkPipelineCreateFlags2CreateInfo);
            out = f2.flags;
        }
    });
    out
}

#[inline]
unsafe fn emit_device_memory_report(
    dev: &VrooomDevice,
    event_type: sys::VkDeviceMemoryReportEventTypeEXT,
    memory_object_id: u64,
    size: u64,
    object_type: sys::VkObjectType,
    object_handle: u64,
    heap_index: u32,
) {
    if dev.memory_report_callbacks.is_empty() {
        return;
    }
    let data = sys::VkDeviceMemoryReportCallbackDataEXT {
        sType: sys::VK_STRUCTURE_TYPE_DEVICE_MEMORY_REPORT_CALLBACK_DATA_EXT,
        pNext: core::ptr::null_mut(),
        flags: 0,
        type_: event_type,
        memoryObjectId: memory_object_id,
        size,
        objectType: object_type,
        objectHandle: object_handle,
        heapIndex: heap_index,
    };
    for cb in &dev.memory_report_callbacks {
        if let Some(f) = cb.callback {
            f(&data, cb.user_data);
        }
    }
}

#[inline]
unsafe fn emit_address_binding_report(
    dev: &VrooomDevice,
    base_address: u64,
    size: u64,
    binding_type: sys::VkDeviceAddressBindingTypeEXT,
    object_type: sys::VkObjectType,
    object_handle: u64,
) {
    if dev.physical_device.is_null() {
        return;
    }
    let pd = &*dev.physical_device;
    if pd.instance.is_null() {
        return;
    }
    let inst = &*pd.instance;
    if inst.debug_messenger_count.load(Ordering::Relaxed) == 0 {
        return;
    }
    let targets: Vec<(sys::PFN_vkDebugUtilsMessengerCallbackEXT, *mut c_void)> = {
        let guard = inst.debug_messengers.lock().unwrap();
        guard
            .iter()
            .filter(|e| {
                (e.msg_type & sys::VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT) != 0
                    && (e.severity & sys::VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) != 0
            })
            .map(|e| (e.callback, e.user_data))
            .collect()
    };
    if targets.is_empty() {
        return;
    }
    let ab_data = sys::VkDeviceAddressBindingCallbackDataEXT {
        sType: sys::VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT,
        pNext: core::ptr::null_mut(),
        flags: 0,
        baseAddress: base_address,
        size,
        bindingType: binding_type,
    };
    let obj_info = sys::VkDebugUtilsObjectNameInfoEXT {
        sType: sys::VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
        pNext: core::ptr::null(),
        objectType: object_type,
        objectHandle: object_handle,
        pObjectName: core::ptr::null(),
    };
    let msg_id = c"VROOOM-ADDRESS-BINDING";
    let msg = c"Device address binding report";
    let cb_data = sys::VkDebugUtilsMessengerCallbackDataEXT {
        sType: sys::VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
        pNext: &ab_data as *const _ as *const c_void,
        flags: 0,
        pMessageIdName: msg_id.as_ptr(),
        messageIdNumber: 0,
        pMessage: msg.as_ptr(),
        queueLabelCount: 0,
        pQueueLabels: core::ptr::null(),
        cmdBufLabelCount: 0,
        pCmdBufLabels: core::ptr::null(),
        objectCount: 1,
        pObjects: &obj_info,
    };
    for (cb, ud) in targets {
        if let Some(f) = cb {
            let _ = f(
                sys::VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT,
                sys::VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT,
                &cb_data,
                ud,
            );
        }
    }
}

fn apply_drm_modifier_explicit_layout(img: &mut ImageState, layouts: &[sys::VkSubresourceLayout]) {
    if img.plane_count <= 1 {
        if let Some(l0) = layouts.first() {
            let row_pitch = (l0.rowPitch as u32).max(img.mip_strides[0]);
            img.mip_offsets[0] = l0.offset;
            img.mip_strides[0] = row_pitch;
            let req = l0
                .offset
                .saturating_add((row_pitch as u64).saturating_mul(img.height as u64));
            img.alloc_size = img.alloc_size.max(req);
            img.layer_stride = img.alloc_size;
        }
    } else {
        let mut total_end = img.alloc_size;
        for (pi, lp) in layouts.iter().enumerate().take(img.plane_count as usize) {
            if pi < 3 {
                let ph = if pi == 0 {
                    img.height
                } else {
                    img.height.div_ceil(img.chroma_div_y.max(1) as u32)
                };
                let pitch = (lp.rowPitch as u32).max(img.plane_strides[pi]);
                img.plane_offsets[pi] = lp.offset;
                img.plane_strides[pi] = pitch;
                let psz = (pitch as u64).saturating_mul(ph as u64);
                img.plane_layer_strides[pi] = psz;
                img.plane_alloc_sizes[pi] = img.plane_alloc_sizes[pi].max(psz);
                total_end = total_end.max(lp.offset.saturating_add(psz));
            }
        }
        // Plane 0 is sampled with the mip 0 stride; its offset is already part of plane_ptrs[0].
        img.mip_strides[0] = img.plane_strides[0];
        img.layer_stride = img.plane_layer_strides[0];
        img.alloc_size = total_end;
    }
}

unsafe fn check_image_compression_control(_p_next: *const c_void) -> sys::VkResult {
    // Software driver creates all images uncompressed (`VK_IMAGE_COMPRESSION_DISABLED_EXT`);
    // per VK_EXT_image_compression_control, explicit/default fixed-rate requests fall back to
    // uncompressed cleanly rather than failing creation.
    sys::VK_SUCCESS
}

const GPL_ALL_SUBSETS: sys::VkGraphicsPipelineLibraryFlagsEXT =
    sys::VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT
        | sys::VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT
        | sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT
        | sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;

/// Extract a canonical uncompiled `GraphicsPipelineLibraryPart` from a
/// `VkGraphicsPipelineCreateInfo` (merging any referenced `VkPipelineLibraryCreateInfoKHR`
/// libraries), without running Cranelift. Used by both `vkCreateGraphicsPipelines` and
/// `vkGetPipelineKeyKHR`.
unsafe fn extract_graphics_part_uncompiled(
    dev: &VrooomDevice,
    ci: &sys::VkGraphicsPipelineCreateInfo,
    is_library: bool,
) -> Result<(GraphicsPipelineLibraryPart, [Option<GenHandle>; 3]), sys::VkResult> {
    let mut gpl_flags: sys::VkGraphicsPipelineLibraryFlagsEXT = 0;
    let mut lib_handles: Vec<GenHandle> = Vec::new();
    let mut color_att_locs_ci: Option<[u32; MAX_COLOR_ATTACHMENTS]> = None;

    walk_pnext(ci.pNext, |node| match (*node).sType {
        sys::VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT => {
            let gpl = &*(node as *const sys::VkGraphicsPipelineLibraryCreateInfoEXT);
            gpl_flags = gpl.flags;
        }
        sys::VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR => {
            let pl = &*(node as *const sys::VkPipelineLibraryCreateInfoKHR);
            if !pl.pLibraries.is_null() {
                for k in 0..pl.libraryCount as usize {
                    lib_handles.push(GenHandle::from_raw_handle(*pl.pLibraries.add(k)));
                }
            }
        }
        sys::VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO => {
            let info = &*(node as *const sys::VkRenderingAttachmentLocationInfo);
            let mut locs = [0u32, 1, 2, 3, 4, 5, 6, 7];
            if !info.pColorAttachmentLocations.is_null() {
                let cnt = (info.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                for k in 0..cnt {
                    locs[k] = *info.pColorAttachmentLocations.add(k);
                }
            }
            color_att_locs_ci = Some(locs);
        }
        _ => {}
    });

    let mut part = GraphicsPipelineLibraryPart::default();
    if !lib_handles.is_empty() {
        let pipes = dev.pools.pipelines.lock().unwrap();
        for lh in &lib_handles {
            if let Some(ps) = pipes.get(lh.slot(), lh.generation()) {
                if let Some(ref gl) = ps.graphics_library {
                    part.merge_from(gl);
                }
            }
        }
    }

    let own_flags = if is_library {
        if gpl_flags != 0 {
            gpl_flags
        } else if lib_handles.is_empty() {
            GPL_ALL_SUBSETS
        } else {
            0
        }
    } else if lib_handles.is_empty() {
        GPL_ALL_SUBSETS
    } else {
        GPL_ALL_SUBSETS & !part.flags
    };
    part.flags |= own_flags;

    if !ci.layout.is_null() {
        let pl_h = GenHandle::from_raw_handle(ci.layout);
        let pls = dev.pools.pipeline_layouts.lock().unwrap();
        if let Some(pl) = pls.get(pl_h.slot(), pl_h.generation()) {
            for &entry in &pl.binding_remap {
                if !part.binding_remap.contains(&entry) {
                    part.binding_remap.push(entry);
                }
            }
        }
    }

    // Dynamic states always accumulate across libraries and final pipeline.
    if !ci.pDynamicState.is_null() {
        let ds = &*ci.pDynamicState;
        if !ds.pDynamicStates.is_null() {
            for k in 0..ds.dynamicStateCount as usize {
                match *ds.pDynamicStates.add(k) {
                    sys::VK_DYNAMIC_STATE_VIEWPORT | sys::VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT => {
                        part.dynamic_state_mask |= DYN_VIEWPORT
                    }
                    sys::VK_DYNAMIC_STATE_SCISSOR | sys::VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT => {
                        part.dynamic_state_mask |= DYN_SCISSOR
                    }
                    sys::VK_DYNAMIC_STATE_LINE_WIDTH => part.dynamic_state_mask |= DYN_LINE_WIDTH,
                    sys::VK_DYNAMIC_STATE_DEPTH_BIAS => part.dynamic_state_mask |= DYN_DEPTH_BIAS,
                    sys::VK_DYNAMIC_STATE_BLEND_CONSTANTS => {
                        part.dynamic_state_mask |= DYN_BLEND_CONSTANTS
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK => {
                        part.dynamic_state_mask |= DYN_STENCIL_COMPARE_MASK
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_WRITE_MASK => {
                        part.dynamic_state_mask |= DYN_STENCIL_WRITE_MASK
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_REFERENCE => {
                        part.dynamic_state_mask |= DYN_STENCIL_REFERENCE
                    }
                    sys::VK_DYNAMIC_STATE_CULL_MODE => part.dynamic_state_mask |= DYN_CULL_MODE,
                    sys::VK_DYNAMIC_STATE_FRONT_FACE => part.dynamic_state_mask |= DYN_FRONT_FACE,
                    sys::VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY => {
                        part.dynamic_state_mask |= DYN_PRIMITIVE_TOPOLOGY
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE => {
                        part.dynamic_state_mask |= DYN_DEPTH_TEST_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE => {
                        part.dynamic_state_mask |= DYN_DEPTH_WRITE_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_COMPARE_OP => {
                        part.dynamic_state_mask |= DYN_DEPTH_COMPARE_OP
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE => {
                        part.dynamic_state_mask |= DYN_STENCIL_TEST_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_STENCIL_OP => part.dynamic_state_mask |= DYN_STENCIL_OP,
                    sys::VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE => {
                        part.dynamic_state_mask |= DYN_RASTERIZER_DISCARD_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE => {
                        part.dynamic_state_mask |= DYN_DEPTH_BIAS_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE => {
                        part.dynamic_state_mask |= DYN_PRIMITIVE_RESTART_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT => {
                        part.dynamic_state_mask |= DYN_SAMPLE_LOCATIONS_EXT
                    }
                    sys::VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE => {
                        part.dynamic_state_mask |= DYN_VERTEX_INPUT_BINDING_STRIDE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE => {
                        part.dynamic_state_mask |= DYN_DEPTH_BOUNDS_TEST_ENABLE
                    }
                    sys::VK_DYNAMIC_STATE_DEPTH_BOUNDS => {
                        part.dynamic_state_mask |= DYN_DEPTH_BOUNDS
                    }
                    sys::VK_DYNAMIC_STATE_LOGIC_OP_EXT => {
                        part.dynamic_state_mask |= DYN_LOGIC_OP_EXT
                    }
                    sys::VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT => {
                        part.dynamic_state_mask |= DYN_PATCH_CONTROL_POINTS_EXT
                    }
                    sys::VK_DYNAMIC_STATE_VERTEX_INPUT_EXT => {
                        part.dynamic_state_mask |= DYN_VERTEX_INPUT_EXT
                    }
                    sys::VK_DYNAMIC_STATE_LINE_STIPPLE => {
                        part.dynamic_state_mask |= DYN_LINE_STIPPLE
                    }
                    sys::VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT => {
                        part.dynamic_state_mask |= DYN_LINE_STIPPLE_ENABLE_EXT
                    }
                    _ => {}
                }
            }
        }
    }

    let mut stage_sm_handles: [Option<GenHandle>; 3] = [None; 3];
    let has_pre_rast =
        (own_flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT) != 0;
    let has_fs = (own_flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT) != 0;
    let has_vi =
        (own_flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT) != 0;
    let has_fo =
        (own_flags & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT) != 0;

    if (has_pre_rast || has_fs) && !ci.pStages.is_null() {
        for s in 0..ci.stageCount as usize {
            let st = &*ci.pStages.add(s);
            if st.stage != sys::VK_SHADER_STAGE_VERTEX_BIT
                && st.stage != sys::VK_SHADER_STAGE_GEOMETRY_BIT
                && st.stage != sys::VK_SHADER_STAGE_FRAGMENT_BIT
            {
                return Err(sys::VK_ERROR_FEATURE_NOT_PRESENT);
            }
        }
        for s in 0..ci.stageCount as usize {
            let st = &*ci.pStages.add(s);
            let Some((sm_h_opt, words)) = extract_stage_spirv_words(dev, st) else {
                return Err(sys::VK_ERROR_INITIALIZATION_FAILED);
            };
            let entry_name = if st.pName.is_null() {
                "main".to_string()
            } else {
                CStr::from_ptr(st.pName)
                    .to_str()
                    .unwrap_or("main")
                    .to_string()
            };
            let spec_map = extract_spec_overrides(st.pSpecializationInfo);
            let mut spec_overrides: Vec<(u32, u64)> =
                spec_map.iter().map(|(&k, &v)| (k, v)).collect();
            spec_overrides.sort_unstable_by_key(|&(k, _)| k);
            let raw = RawStageDesc {
                words,
                entry_name,
                spec_overrides,
            };
            if st.stage == sys::VK_SHADER_STAGE_VERTEX_BIT && has_pre_rast {
                part.vs_raw = Some(raw);
                part.vs = None;
                stage_sm_handles[0] = sm_h_opt;
            } else if st.stage == sys::VK_SHADER_STAGE_GEOMETRY_BIT && has_pre_rast {
                part.gs_raw = Some(raw);
                part.gs = None;
                stage_sm_handles[1] = sm_h_opt;
            } else if st.stage == sys::VK_SHADER_STAGE_FRAGMENT_BIT && has_fs {
                part.fs_raw = Some(raw);
                part.fs = None;
                stage_sm_handles[2] = sm_h_opt;
            }
        }
    }

    if has_vi {
        part.vertex_bindings = [None; 16];
        part.vertex_attrs = [None; 16];
        part.vertex_attr_count = 0;
        if !ci.pVertexInputState.is_null() {
            let vi = &*ci.pVertexInputState;
            if !vi.pVertexBindingDescriptions.is_null() {
                for b in 0..vi.vertexBindingDescriptionCount as usize {
                    let d = &*vi.pVertexBindingDescriptions.add(b);
                    if (d.binding as usize) < 16 {
                        part.vertex_bindings[d.binding as usize] = Some(VertexBindingDesc {
                            binding: d.binding,
                            stride: d.stride,
                            input_rate: d.inputRate,
                            divisor: 1,
                        });
                    }
                }
            }
            if !vi.pVertexAttributeDescriptions.is_null() {
                for a in 0..(vi.vertexAttributeDescriptionCount as usize).min(16) {
                    let d = &*vi.pVertexAttributeDescriptions.add(a);
                    part.vertex_attrs[part.vertex_attr_count] = Some(VertexAttrDesc {
                        location: d.location,
                        binding: d.binding,
                        format: d.format,
                        offset: d.offset,
                    });
                    part.vertex_attr_count += 1;
                }
            }
            walk_pnext(vi.pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO
                {
                    let div =
                        &*(node as *const sys::VkPipelineVertexInputDivisorStateCreateInfo);
                    if !div.pVertexBindingDivisors.is_null() {
                        for k in 0..div.vertexBindingDivisorCount as usize {
                            let d = &*div.pVertexBindingDivisors.add(k);
                            if (d.binding as usize) < 16 {
                                if let Some(ref mut vb) = part.vertex_bindings[d.binding as usize] {
                                    vb.divisor = d.divisor;
                                }
                            }
                        }
                    }
                }
            });
        }
        if !ci.pInputAssemblyState.is_null() {
            let ia = &*ci.pInputAssemblyState;
            part.topology = ia.topology;
            part.primitive_restart_enable = ia.primitiveRestartEnable != 0;
        }
    }

    if has_pre_rast {
        if !ci.pRasterizationState.is_null() {
            let rs = &*ci.pRasterizationState;
            let mut pv_last = false;
            let mut rast_stream = 0u32;
            let mut l_mode = 0u32;
            let mut l_stip_en = false;
            let mut l_stip_fac = 1u32;
            let mut l_stip_pat = 0xFFFFu16;
            walk_pnext(rs.pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT
                {
                    let pv = &*(node
                        as *const sys::VkPipelineRasterizationProvokingVertexStateCreateInfoEXT);
                    pv_last =
                        pv.provokingVertexMode == sys::VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
                } else if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT
                {
                    let st = &*(node
                        as *const sys::VkPipelineRasterizationStateStreamCreateInfoEXT);
                    rast_stream = st.rasterizationStream;
                } else if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO
                {
                    let ls = &*(node as *const sys::VkPipelineRasterizationLineStateCreateInfo);
                    l_mode = ls.lineRasterizationMode as u32;
                    l_stip_en = ls.stippledLineEnable != 0;
                    l_stip_fac = ls.lineStippleFactor.max(1);
                    l_stip_pat = ls.lineStipplePattern;
                }
            });
            part.cull_mode = vk_cull_mode_to_rast(rs.cullMode);
            part.front_face = vk_front_face_to_rast(rs.frontFace);
            part.polygon_mode = rs.polygonMode;
            part.rasterizer_discard_enable = rs.rasterizerDiscardEnable != 0;
            part.depth_clamp_enable = rs.depthClampEnable != 0;
            part.depth_bias_enable = rs.depthBiasEnable != 0;
            part.depth_bias_constant = rs.depthBiasConstantFactor;
            part.depth_bias_clamp = rs.depthBiasClamp;
            part.depth_bias_slope = rs.depthBiasSlopeFactor;
            part.line_width = rs.lineWidth.max(1.0);
            part.line_rasterization_mode = l_mode;
            part.stippled_line_enable = l_stip_en;
            part.line_stipple_factor = l_stip_fac;
            part.line_stipple_pattern = l_stip_pat;
            part.provoking_vertex_last = pv_last;
            part.rasterization_stream = rast_stream;
        }
        let dyn_viewport = (part.dynamic_state_mask & DYN_VIEWPORT) != 0;
        let dyn_scissor = (part.dynamic_state_mask & DYN_SCISSOR) != 0;
        if !ci.pViewportState.is_null() {
            let vps = &*ci.pViewportState;
            let mut neg_one = false;
            walk_pnext(vps.pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT
                {
                    let dcc =
                        &*(node as *const sys::VkPipelineViewportDepthClipControlCreateInfoEXT);
                    neg_one = dcc.negativeOneToOne != 0;
                }
            });
            part.negative_one_to_one = neg_one;
            if !dyn_viewport && vps.viewportCount > 0 && !vps.pViewports.is_null() {
                let vp = &*vps.pViewports;
                part.static_viewport = Some(Viewport {
                    x: vp.x,
                    y: vp.y,
                    width: vp.width,
                    height: vp.height,
                    min_depth: vp.minDepth,
                    max_depth: vp.maxDepth,
                    negative_one_to_one: neg_one,
                });
            }
            if !dyn_scissor && vps.scissorCount > 0 && !vps.pScissors.is_null() {
                let sc = &*vps.pScissors;
                part.static_scissor = Some(PixelRect {
                    min_x: sc.offset.x,
                    min_y: sc.offset.y,
                    max_x: sc.offset.x.saturating_add(sc.extent.width as i32),
                    max_y: sc.offset.y.saturating_add(sc.extent.height as i32),
                });
            }
        }
    }

    let parse_multisample = |ms: &sys::VkPipelineMultisampleStateCreateInfo, dyn_sl: bool| {
        let rsamp = if ms.rasterizationSamples >= sys::VK_SAMPLE_COUNT_4_BIT {
            4u32
        } else {
            1u32
        };
        let smask = if !ms.pSampleMask.is_null() {
            *ms.pSampleMask
        } else {
            u32::MAX
        };
        let mut sl_enable = false;
        let mut sl_static = None;
        walk_pnext(ms.pNext, |node| {
            if (*node).sType
                == sys::VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT
            {
                let psl = &*(node as *const sys::VkPipelineSampleLocationsStateCreateInfoEXT);
                sl_enable = psl.sampleLocationsEnable != 0;
                if sl_enable && !dyn_sl {
                    let sli = &psl.sampleLocationsInfo;
                    let n = sli.sampleLocationsPerPixel.clamp(1, 4) as u8;
                    if !sli.pSampleLocations.is_null() && sli.sampleLocationsCount > 0 {
                        let cnt = (sli.sampleLocationsCount as usize).min(4);
                        let mut coords = [(0.5f32, 0.5f32); 4];
                        for k in 0..cnt {
                            let loc = &*sli.pSampleLocations.add(k);
                            coords[k] = (loc.x, loc.y);
                        }
                        sl_static = Some(SampleLocations::from_f32(n, &coords[..cnt]));
                    }
                }
            }
        });
        (
            rsamp,
            ms.sampleShadingEnable != 0,
            ms.minSampleShading,
            smask,
            ms.alphaToCoverageEnable != 0,
            ms.alphaToOneEnable != 0,
            sl_enable,
            sl_static,
        )
    };
    let dyn_sl = (part.dynamic_state_mask & DYN_SAMPLE_LOCATIONS_EXT) != 0;

    if has_fs {
        if !ci.pDepthStencilState.is_null() {
            let dss = &*ci.pDepthStencilState;
            part.depth_test_enable = dss.depthTestEnable != 0;
            part.depth_write_enable = dss.depthWriteEnable != 0;
            part.depth_compare_op = dss.depthCompareOp;
            part.stencil_test_enable = dss.stencilTestEnable != 0;
            part.stencil_front = StencilFaceState::from(&dss.front);
            part.stencil_back = StencilFaceState::from(&dss.back);
        }
        if !ci.pMultisampleState.is_null() {
            let (rsamp, ss_en, min_ss, smask, _, _, sl_en, sl_st) =
                parse_multisample(&*ci.pMultisampleState, dyn_sl);
            part.has_fs_multisample = true;
            part.fs_rasterization_samples = rsamp;
            part.fs_sample_shading_enable = ss_en;
            part.fs_min_sample_shading = min_ss;
            part.fs_sample_mask = smask;
            part.fs_sample_locations_enable = sl_en;
            part.fs_static_sample_locations = sl_st;
        }
    }

    if has_fo {
        let dyn_blend_constants = (part.dynamic_state_mask & DYN_BLEND_CONSTANTS) != 0;
        part.blends = [ColorBlendState::default(); MAX_COLOR_ATTACHMENTS];
        part.color_blend_count = 0;
        part.logic_op_enable = false;
        part.logic_op = sys::VK_LOGIC_OP_COPY;
        part.static_blend_constants = if dyn_blend_constants {
            None
        } else {
            Some([0.0f32; 4])
        };
        if !ci.pColorBlendState.is_null() {
            let cbs = &*ci.pColorBlendState;
            part.logic_op_enable = cbs.logicOpEnable != 0;
            part.logic_op = cbs.logicOp;
            if !dyn_blend_constants {
                part.static_blend_constants = Some(cbs.blendConstants);
            }
            if cbs.attachmentCount > 0 && !cbs.pAttachments.is_null() {
                part.color_blend_count =
                    (cbs.attachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                for bi in 0..part.color_blend_count {
                    let att = &*cbs.pAttachments.add(bi);
                    part.blends[bi] = ColorBlendState {
                        enable: att.blendEnable != 0,
                        src_color: att.srcColorBlendFactor,
                        dst_color: att.dstColorBlendFactor,
                        color_op: att.colorBlendOp,
                        src_alpha: att.srcAlphaBlendFactor,
                        dst_alpha: att.dstAlphaBlendFactor,
                        alpha_op: att.alphaBlendOp,
                        write_mask: att.colorWriteMask,
                    };
                }
            }
        }
        if !ci.pMultisampleState.is_null() {
            let (rsamp, ss_en, min_ss, smask, a2c, a2o, sl_en, sl_st) =
                parse_multisample(&*ci.pMultisampleState, dyn_sl);
            part.rasterization_samples = rsamp;
            part.sample_shading_enable = ss_en;
            part.min_sample_shading = min_ss;
            part.sample_mask = smask;
            part.alpha_to_coverage_enable = a2c;
            part.alpha_to_one_enable = a2o;
            part.sample_locations_enable = sl_en;
            part.static_sample_locations = sl_st;
        }
        if color_att_locs_ci.is_some() {
            part.color_attachment_locations = color_att_locs_ci;
        }
    } else if color_att_locs_ci.is_some() {
        part.color_attachment_locations = color_att_locs_ci;
    }

    Ok((part, stage_sm_handles))
}

/// Compute a deterministic 256-bit `VK_KHR_pipeline_binary` key for any
/// `VkPipelineCreateInfoKHR` (compute or graphics).
unsafe fn compute_pipeline_key_from_create_info(
    dev: &VrooomDevice,
    p_pipeline_create_info: *const sys::VkPipelineCreateInfoKHR,
) -> Option<[u8; 32]> {
    if p_pipeline_create_info.is_null() {
        return Some(pipeline_bin::GLOBAL_PIPELINE_BINARY_KEY);
    }
    let mut key_out: Option<[u8; 32]> = None;
    walk_pnext((*p_pipeline_create_info).pNext, |node| {
        if key_out.is_some() {
            return;
        }
        if (*node).sType == sys::VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO {
            let ci = &*(node as *const sys::VkComputePipelineCreateInfo);
            if let Some((_, words)) = extract_stage_spirv_words(dev, &ci.stage) {
                let entry_name = if ci.stage.pName.is_null() {
                    "main"
                } else {
                    CStr::from_ptr(ci.stage.pName).to_str().unwrap_or("main")
                };
                let spec_map = extract_spec_overrides(ci.stage.pSpecializationInfo);
                let mut spec_key: Vec<(u32, u64)> =
                    spec_map.iter().map(|(&k, &v)| (k, v)).collect();
                spec_key.sort_unstable_by_key(|&(k, _)| k);
                let binding_remap: Vec<(u32, u32, u32)> = {
                    let pl_h = GenHandle::from_raw_handle(ci.layout);
                    let pls = dev.pools.pipeline_layouts.lock().unwrap();
                    pls.get(pl_h.slot(), pl_h.generation())
                        .map(|pl| pl.binding_remap.clone())
                        .unwrap_or_default()
                };
                let data = pipeline_bin::serialize_compute_binary(
                    &words,
                    entry_name,
                    &spec_key,
                    &binding_remap,
                );
                key_out = Some(pipeline_bin::hash_256(b"CMP", &data));
            }
        } else if (*node).sType == sys::VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO {
            let ci = &*(node as *const sys::VkGraphicsPipelineCreateInfo);
            let pipe_flags = extract_pipeline_create_flags2(ci.flags, ci.pNext);
            let is_lib = (pipe_flags & sys::VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;
            if let Ok((part, _)) = extract_graphics_part_uncompiled(dev, ci, is_lib) {
                let data = pipeline_bin::serialize_graphics_binary(&part);
                key_out = Some(pipeline_bin::hash_256(b"GFX", &data));
            }
        }
    });
    key_out
}

unsafe fn hash_graphics_pipeline_key(
    dev: &VrooomDevice,
    ci: &sys::VkGraphicsPipelineCreateInfo,
    binding_remap: &[(u32, u32, u32)],
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_update(&mut h, b"GRFX");
    fnv1a_update(&mut h, &ci.subpass.to_le_bytes());
    if !ci.pStages.is_null() {
        for s in 0..ci.stageCount as usize {
            let st = &*ci.pStages.add(s);
            fnv1a_update(&mut h, &(st.stage as u32).to_le_bytes());
            if let Some((_, words)) = extract_stage_spirv_words(dev, st) {
                for &w in &words {
                    fnv1a_update(&mut h, &w.to_le_bytes());
                }
            }
            if !st.pName.is_null() {
                fnv1a_update(&mut h, CStr::from_ptr(st.pName).to_bytes());
            }
            let spec = extract_spec_overrides(st.pSpecializationInfo);
            let mut sk: Vec<(u32, u64)> = spec.iter().map(|(&k, &v)| (k, v)).collect();
            sk.sort_unstable_by_key(|&(k, _)| k);
            for (k, v) in sk {
                fnv1a_update(&mut h, &k.to_le_bytes());
                fnv1a_update(&mut h, &v.to_le_bytes());
            }
        }
    }
    if !ci.pInputAssemblyState.is_null() {
        let ia = &*ci.pInputAssemblyState;
        fnv1a_update(&mut h, &(ia.topology as u32).to_le_bytes());
        fnv1a_update(&mut h, &ia.primitiveRestartEnable.to_le_bytes());
    }
    if !ci.pRasterizationState.is_null() {
        let rs = &*ci.pRasterizationState;
        fnv1a_update(&mut h, &(rs.polygonMode as u32).to_le_bytes());
        fnv1a_update(&mut h, &rs.cullMode.to_le_bytes());
        fnv1a_update(&mut h, &(rs.frontFace as u32).to_le_bytes());
        fnv1a_update(&mut h, &rs.rasterizerDiscardEnable.to_le_bytes());
    }
    if !ci.pMultisampleState.is_null() {
        let ms = &*ci.pMultisampleState;
        fnv1a_update(&mut h, &(ms.rasterizationSamples as u32).to_le_bytes());
        fnv1a_update(&mut h, &ms.sampleShadingEnable.to_le_bytes());
    }
    if !ci.pDepthStencilState.is_null() {
        let ds = &*ci.pDepthStencilState;
        fnv1a_update(&mut h, &ds.depthTestEnable.to_le_bytes());
        fnv1a_update(&mut h, &ds.depthWriteEnable.to_le_bytes());
        fnv1a_update(&mut h, &(ds.depthCompareOp as u32).to_le_bytes());
        fnv1a_update(&mut h, &ds.stencilTestEnable.to_le_bytes());
    }
    if !ci.pColorBlendState.is_null() {
        let cb = &*ci.pColorBlendState;
        fnv1a_update(&mut h, &cb.logicOpEnable.to_le_bytes());
        fnv1a_update(&mut h, &cb.attachmentCount.to_le_bytes());
        if !cb.pAttachments.is_null() {
            for i in 0..cb.attachmentCount as usize {
                let a = &*cb.pAttachments.add(i);
                fnv1a_update(&mut h, &a.blendEnable.to_le_bytes());
                fnv1a_update(&mut h, &(a.srcColorBlendFactor as u32).to_le_bytes());
                fnv1a_update(&mut h, &(a.dstColorBlendFactor as u32).to_le_bytes());
                fnv1a_update(&mut h, &a.colorWriteMask.to_le_bytes());
            }
        }
    }
    if !ci.pDynamicState.is_null() && !(*ci.pDynamicState).pDynamicStates.is_null() {
        let ds = &*ci.pDynamicState;
        for i in 0..ds.dynamicStateCount as usize {
            fnv1a_update(&mut h, &((*ds.pDynamicStates.add(i)) as u32).to_le_bytes());
        }
    }
    for &(s, b, d) in binding_remap {
        fnv1a_update(&mut h, &s.to_le_bytes());
        fnv1a_update(&mut h, &b.to_le_bytes());
        fnv1a_update(&mut h, &d.to_le_bytes());
    }
    h
}

unsafe fn fill_pipeline_creation_feedback(
    p_next: *const c_void,
    cache_hit: bool,
    total_ns: u64,
    stage_ns: &[u64],
) {
    let flags = sys::VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT
        | if cache_hit {
            sys::VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT
        } else {
            0
        };
    walk_pnext(p_next, |node| {
        if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO {
            let fb = &*(node as *const sys::VkPipelineCreationFeedbackCreateInfo);
            if !fb.pPipelineCreationFeedback.is_null() {
                (*fb.pPipelineCreationFeedback).flags = flags;
                (*fb.pPipelineCreationFeedback).duration = total_ns;
            }
            if !fb.pPipelineStageCreationFeedbacks.is_null() {
                for i in 0..fb.pipelineStageCreationFeedbackCount as usize {
                    let sfb = &mut *fb.pPipelineStageCreationFeedbacks.add(i);
                    sfb.flags = flags;
                    sfb.duration = stage_ns.get(i).copied().unwrap_or(total_ns);
                }
            }
        }
    });
}

// ============================================================================
// VrooomDriver Trait Implementation (Milestones 0 + 1)
// ============================================================================

pub struct VrooomDriver;

impl VulkanDriver for VrooomDriver {
    // ------------------------------------------------------------------------
    // Global Entrypoints
    // ------------------------------------------------------------------------

    unsafe fn enumerate_instance_version(p_api_version: *mut u32) -> sys::VkResult {
        if p_api_version.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        *p_api_version = VROOOM_API_VERSION;
        sys::VK_SUCCESS
    }

    unsafe fn enumerate_instance_extension_properties(
        _p_layer_name: *const c_char,
        p_property_count: *mut u32,
        p_properties: *mut sys::VkExtensionProperties,
    ) -> sys::VkResult {
        enumerate_extensions(INSTANCE_EXTENSIONS, p_property_count, p_properties)
    }

    unsafe fn enumerate_instance_layer_properties(
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkLayerProperties,
    ) -> sys::VkResult {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
        sys::VK_SUCCESS
    }

    unsafe fn create_instance(
        p_create_info: *const sys::VkInstanceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_instance: *mut sys::VkInstance,
    ) -> sys::VkResult {
        if p_instance.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let requested_api =
            if !p_create_info.is_null() && !(*p_create_info).pApplicationInfo.is_null() {
                let v = (*(*p_create_info).pApplicationInfo).apiVersion;
                if v == 0 {
                    vrooom_vk::VK_API_VERSION_1_0
                } else {
                    v
                }
            } else {
                vrooom_vk::VK_API_VERSION_1_0
            };

        let mut enabled_inst_exts = std::collections::HashSet::new();
        if !p_create_info.is_null() {
            let ci = &*p_create_info;
            if ci.enabledExtensionCount > 0 && !ci.ppEnabledExtensionNames.is_null() {
                let names = core::slice::from_raw_parts(
                    ci.ppEnabledExtensionNames,
                    ci.enabledExtensionCount as usize,
                );
                for &p in names {
                    if !p.is_null() {
                        if let Ok(s) = CStr::from_ptr(p).to_str() {
                            enabled_inst_exts.insert(s.to_owned());
                        }
                    }
                }
            }
        }
        let pd = Box::new(VrooomPhysicalDevice {
            header: DispatchableHeader::new(),
            instance: core::ptr::null_mut(),
            wave_width: WaveWidth::from_env(),
        });
        let mut inst = Box::new(VrooomInstance {
            header: DispatchableHeader::new(),
            api_version: requested_api,
            physical_device: pd,
            debug_messengers: Mutex::new(Vec::new()),
            debug_messenger_count: AtomicU32::new(0),
            debug_reports: Mutex::new(Vec::new()),
            next_debug_id: core::sync::atomic::AtomicU64::new(1),
            enabled_extensions: enabled_inst_exts,
        });
        let inst_ptr: *mut VrooomInstance = &mut *inst;
        inst.physical_device.instance = inst_ptr;

        *p_instance = Box::into_raw(inst) as sys::VkInstance;
        sys::VK_SUCCESS
    }

    unsafe fn destroy_instance(
        instance: sys::VkInstance,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if !instance.is_null() {
            drop(Box::from_raw(instance as *mut VrooomInstance));
        }
    }

    unsafe fn get_instance_proc_addr(
        instance: sys::VkInstance,
        p_name: *const c_char,
    ) -> sys::PFN_vkVoidFunction {
        vk_icdGetInstanceProcAddr(instance, p_name)
    }

    // ------------------------------------------------------------------------
    // Physical Device Queries
    // ------------------------------------------------------------------------

    unsafe fn enumerate_physical_devices(
        instance: sys::VkInstance,
        p_physical_device_count: *mut u32,
        p_physical_devices: *mut sys::VkPhysicalDevice,
    ) -> sys::VkResult {
        if instance.is_null() || p_physical_device_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const VrooomInstance);
        if p_physical_devices.is_null() {
            *p_physical_device_count = 1;
            return sys::VK_SUCCESS;
        }
        if *p_physical_device_count == 0 {
            return sys::VK_INCOMPLETE;
        }
        *p_physical_devices = (&*inst.physical_device as *const VrooomPhysicalDevice
            as *mut VrooomPhysicalDevice) as sys::VkPhysicalDevice;
        *p_physical_device_count = 1;
        sys::VK_SUCCESS
    }

    unsafe fn enumerate_physical_device_groups(
        instance: sys::VkInstance,
        p_physical_device_group_count: *mut u32,
        p_physical_device_group_properties: *mut sys::VkPhysicalDeviceGroupProperties,
    ) -> sys::VkResult {
        if instance.is_null() || p_physical_device_group_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const VrooomInstance);
        if p_physical_device_group_properties.is_null() {
            *p_physical_device_group_count = 1;
            return sys::VK_SUCCESS;
        }
        if *p_physical_device_group_count == 0 {
            return sys::VK_INCOMPLETE;
        }
        let grp = &mut *p_physical_device_group_properties;
        grp.sType = sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
        grp.physicalDeviceCount = 1;
        grp.physicalDevices[0] = (&*inst.physical_device as *const VrooomPhysicalDevice
            as *mut VrooomPhysicalDevice) as sys::VkPhysicalDevice;
        grp.subsetAllocation = sys::VK_FALSE;
        *p_physical_device_group_count = 1;
        sys::VK_SUCCESS
    }

    unsafe fn enumerate_device_extension_properties(
        _physical_device: sys::VkPhysicalDevice,
        _p_layer_name: *const c_char,
        p_property_count: *mut u32,
        p_properties: *mut sys::VkExtensionProperties,
    ) -> sys::VkResult {
        enumerate_extensions(DEVICE_EXTENSIONS, p_property_count, p_properties)
    }

    unsafe fn enumerate_device_layer_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkLayerProperties,
    ) -> sys::VkResult {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_tool_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_tool_count: *mut u32,
        _p_tool_properties: *mut sys::VkPhysicalDeviceToolProperties,
    ) -> sys::VkResult {
        if !p_tool_count.is_null() {
            *p_tool_count = 0;
        }
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_properties(
        physical_device: sys::VkPhysicalDevice,
        p_properties: *mut sys::VkPhysicalDeviceProperties,
    ) {
        if physical_device.is_null() || p_properties.is_null() {
            return;
        }
        let pd = &*(physical_device as *const VrooomPhysicalDevice);
        fill_physical_device_properties(pd, &mut *p_properties);
    }

    unsafe fn get_physical_device_properties2(
        physical_device: sys::VkPhysicalDevice,
        p_properties: *mut sys::VkPhysicalDeviceProperties2,
    ) {
        if physical_device.is_null() || p_properties.is_null() {
            return;
        }
        let pd = &*(physical_device as *const VrooomPhysicalDevice);
        let out = &mut *p_properties;
        fill_physical_device_properties(pd, &mut out.properties);

        let subgroup_stages = sys::VK_SHADER_STAGE_VERTEX_BIT
            | sys::VK_SHADER_STAGE_GEOMETRY_BIT
            | sys::VK_SHADER_STAGE_FRAGMENT_BIT
            | sys::VK_SHADER_STAGE_COMPUTE_BIT;
        let subgroup_ops = sys::VK_SUBGROUP_FEATURE_BASIC_BIT
            | sys::VK_SUBGROUP_FEATURE_VOTE_BIT
            | sys::VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
            | sys::VK_SUBGROUP_FEATURE_BALLOT_BIT
            | sys::VK_SUBGROUP_FEATURE_SHUFFLE_BIT
            | sys::VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT
            | sys::VK_SUBGROUP_FEATURE_CLUSTERED_BIT
            | sys::VK_SUBGROUP_FEATURE_QUAD_BIT
            | sys::VK_SUBGROUP_FEATURE_ROTATE_BIT
            | sys::VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT;
        let drv_info = format!(
            "Vulkan Rust Out-of-Order Machine v0.1 (Cranelift Wave={})",
            pd.wave_width.lanes()
        );

        walk_pnext_mut(out.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES => {
                let dp = zero_out_struct::<sys::VkPhysicalDeviceDriverProperties>(node);
                // Unregistered (0) until a dedicated VkDriverId is registered with Khronos.
                dp.driverID = 0;
                write_vk_string(&mut dp.driverName, "VROOOM");
                write_vk_string(&mut dp.driverInfo, &drv_info);
                dp.conformanceVersion = sys::VkConformanceVersion {
                    major: 0,
                    minor: 0,
                    subminor: 0,
                    patch: 0,
                };
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                let sp = zero_out_struct::<sys::VkPhysicalDeviceSubgroupProperties>(node);
                sp.subgroupSize = 4;
                sp.supportedStages = subgroup_stages;
                sp.supportedOperations = subgroup_ops;
                sp.quadOperationsInAllStages = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES => {
                let idp = zero_out_struct::<sys::VkPhysicalDeviceIDProperties>(node);
                idp.deviceUUID = *b"VROOOM-DEV-00001";
                idp.driverUUID = *b"VROOOM-DRV-00001";
                idp.deviceLUIDValid = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES => {
                let mp = zero_out_struct::<sys::VkPhysicalDeviceMultiviewProperties>(node);
                mp.maxMultiviewViewCount = 6;
                mp.maxMultiviewInstanceIndex = (1u32 << 27) - 1;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES => {
                let _ = zero_out_struct::<sys::VkPhysicalDeviceProtectedMemoryProperties>(node);
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => {
                let mp = zero_out_struct::<sys::VkPhysicalDeviceMaintenance3Properties>(node);
                mp.maxPerSetDescriptors = 1024;
                mp.maxMemoryAllocationSize = 2u64 * 1024 * 1024 * 1024;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES => {
                let pp = zero_out_struct::<sys::VkPhysicalDevicePointClippingProperties>(node);
                pp.pointClippingBehavior = sys::VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES => {
                let fc = zero_out_struct::<sys::VkPhysicalDeviceFloatControlsProperties>(node);
                fc.denormBehaviorIndependence = sys::VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
                fc.roundingModeIndependence = sys::VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
                fc.shaderSignedZeroInfNanPreserveFloat16 = sys::VK_TRUE;
                fc.shaderSignedZeroInfNanPreserveFloat32 = sys::VK_TRUE;
                fc.shaderRoundingModeRTEFloat32 = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES => {
                let di =
                    zero_out_struct::<sys::VkPhysicalDeviceDescriptorIndexingProperties>(node);
                di.maxUpdateAfterBindDescriptorsInAllPools = 500_000;
                di.shaderUniformBufferArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.shaderSampledImageArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.shaderStorageBufferArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.shaderStorageImageArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.shaderInputAttachmentArrayNonUniformIndexingNative = sys::VK_TRUE;
                di.robustBufferAccessUpdateAfterBind = sys::VK_TRUE;
                di.quadDivergentImplicitLod = sys::VK_TRUE;
                di.maxPerStageDescriptorUpdateAfterBindSamplers = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindUniformBuffers = 64;
                di.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindSampledImages = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindStorageImages = 500_000;
                di.maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
                di.maxPerStageUpdateAfterBindResources = 500_000;
                di.maxDescriptorSetUpdateAfterBindSamplers = 500_000;
                di.maxDescriptorSetUpdateAfterBindUniformBuffers = 256;
                di.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16;
                di.maxDescriptorSetUpdateAfterBindStorageBuffers = 500_000;
                di.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
                di.maxDescriptorSetUpdateAfterBindSampledImages = 500_000;
                di.maxDescriptorSetUpdateAfterBindStorageImages = 500_000;
                di.maxDescriptorSetUpdateAfterBindInputAttachments = 8;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES => {
                let _ =
                    zero_out_struct::<sys::VkPhysicalDeviceSamplerFilterMinmaxProperties>(node);
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES => {
                let tp = zero_out_struct::<sys::VkPhysicalDeviceTimelineSemaphoreProperties>(node);
                tp.maxTimelineSemaphoreValueDifference = u64::MAX;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES => {
                let dr = zero_out_struct::<sys::VkPhysicalDeviceDepthStencilResolveProperties>(node);
                dr.supportedDepthResolveModes = sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                    | sys::VK_RESOLVE_MODE_AVERAGE_BIT
                    | sys::VK_RESOLVE_MODE_MIN_BIT
                    | sys::VK_RESOLVE_MODE_MAX_BIT;
                dr.supportedStencilResolveModes = sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                    | sys::VK_RESOLVE_MODE_MIN_BIT
                    | sys::VK_RESOLVE_MODE_MAX_BIT;
                dr.independentResolveNone = sys::VK_TRUE;
                dr.independentResolve = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT => {
                let p = zero_out_struct::<sys::VkPhysicalDeviceExternalMemoryHostPropertiesEXT>(node);
                p.minImportedHostPointerAlignment = device::host_page_size() as sys::VkDeviceSize;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT => {
                let sl =
                    zero_out_struct::<sys::VkPhysicalDeviceSampleLocationsPropertiesEXT>(node);
                sl.sampleLocationSampleCounts =
                    sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT;
                sl.maxSampleLocationGridSize = sys::VkExtent2D {
                    width: 1,
                    height: 1,
                };
                sl.sampleLocationCoordinateRange = [0.0, 15.0 / 16.0];
                sl.sampleLocationSubPixelBits = 4;
                sl.variableSampleLocations = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT => {
                let p =
                    zero_out_struct::<sys::VkPhysicalDeviceCustomBorderColorPropertiesEXT>(node);
                p.maxCustomBorderColorSamplers = 4096;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES => {
                let sc = zero_out_struct::<sys::VkPhysicalDeviceSubgroupSizeControlProperties>(node);
                sc.minSubgroupSize = 4;
                sc.maxSubgroupSize = 4;
                sc.maxComputeWorkgroupSubgroups = 256;
                sc.requiredSubgroupSizeStages = subgroup_stages;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR => {
                let p = zero_out_struct::<sys::VkPhysicalDeviceAccelerationStructurePropertiesKHR>(
                    node,
                );
                p.maxGeometryCount = 1u64 << 24;
                p.maxInstanceCount = 1u64 << 24;
                p.maxPrimitiveCount = 1u64 << 29;
                p.maxPerStageDescriptorAccelerationStructures = 500_000;
                p.maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 500_000;
                p.maxDescriptorSetAccelerationStructures = 500_000;
                p.maxDescriptorSetUpdateAfterBindAccelerationStructures = 500_000;
                p.minAccelerationStructureScratchOffsetAlignment = 256;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES => {
                let iu = zero_out_struct::<sys::VkPhysicalDeviceInlineUniformBlockProperties>(node);
                iu.maxInlineUniformBlockSize = 256;
                iu.maxPerStageDescriptorInlineUniformBlocks = 4;
                iu.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4;
                iu.maxDescriptorSetInlineUniformBlocks = 4;
                iu.maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES => {
                let idp = zero_out_struct::<sys::VkPhysicalDeviceShaderIntegerDotProductProperties>(
                    node,
                );
                idp.integerDotProduct8BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct8BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct8BitMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProduct4x8BitPackedUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct4x8BitPackedSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct4x8BitPackedMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProduct16BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct16BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct16BitMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProduct32BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct32BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct32BitMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProduct64BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct64BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProduct64BitMixedSignednessAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating8BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating16BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating32BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating64BitSignedAccelerated = sys::VK_TRUE;
                idp.integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR => {
                let csd = zero_out_struct::<
                    sys::VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR,
                >(node);
                csd.meshAndTaskShaderDerivatives = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES => {
                let tb = zero_out_struct::<sys::VkPhysicalDeviceTexelBufferAlignmentProperties>(node);
                tb.storageTexelBufferOffsetAlignmentBytes = 64;
                tb.storageTexelBufferOffsetSingleTexelAlignment = sys::VK_TRUE;
                tb.uniformTexelBufferOffsetAlignmentBytes = 64;
                tb.uniformTexelBufferOffsetSingleTexelAlignment = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES => {
                let m4 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance4Properties>(node);
                m4.maxBufferSize = 1u64 << 30;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES => {
                let m5 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance5Properties>(node);
                m5.earlyFragmentMultisampleCoverageAfterSampleCounting = sys::VK_TRUE;
                m5.earlyFragmentSampleMaskTestBeforeSampleCounting = sys::VK_FALSE;
                m5.depthStencilSwizzleOneSupport = sys::VK_TRUE;
                m5.polygonModePointSize = sys::VK_TRUE;
                m5.nonStrictSinglePixelWideLinesUseParallelogram = sys::VK_TRUE;
                m5.nonStrictWideLinesUseParallelogram = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES => {
                let m6 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance6Properties>(node);
                m6.blockTexelViewCompatibleMultipleLayers = sys::VK_TRUE;
                m6.maxCombinedImageSamplerDescriptorCount = 1;
                m6.fragmentShadingRateClampCombinerInputs = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR => {
                let m7 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance7PropertiesKHR>(node);
                m7.robustFragmentShadingRateAttachmentAccess = sys::VK_FALSE;
                m7.separateDepthStencilAttachmentAccess = sys::VK_TRUE;
                m7.maxDescriptorSetTotalUniformBuffersDynamic = 16;
                m7.maxDescriptorSetTotalStorageBuffersDynamic = 16;
                m7.maxDescriptorSetTotalBuffersDynamic = 32;
                m7.maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = 16;
                m7.maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = 16;
                m7.maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = 32;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_PROPERTIES_KHR => {
                let m9 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance9PropertiesKHR>(node);
                m9.image2DViewOf3DSparse = sys::VK_FALSE;
                m9.defaultVertexAttributeValue =
                    sys::VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ONE_KHR;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_10_PROPERTIES_KHR => {
                let m10 = zero_out_struct::<sys::VkPhysicalDeviceMaintenance10PropertiesKHR>(node);
                m10.rgba4OpaqueBlackSwizzled = sys::VK_FALSE;
                m10.resolveSrgbFormatAppliesTransferFunction = sys::VK_TRUE;
                m10.resolveSrgbFormatSupportsTransferFunctionControl = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT => {
                let gpl =
                    zero_out_struct::<sys::VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT>(
                        node,
                    );
                gpl.graphicsPipelineLibraryFastLinking = sys::VK_TRUE;
                gpl.graphicsPipelineLibraryIndependentInterpolationDecoration = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR => {
                let pb = zero_out_struct::<sys::VkPhysicalDevicePipelineBinaryPropertiesKHR>(node);
                pb.pipelineBinaryInternalCache = sys::VK_TRUE;
                pb.pipelineBinaryInternalCacheControl = sys::VK_TRUE;
                pb.pipelineBinaryPrefersInternalCache = sys::VK_FALSE;
                pb.pipelineBinaryPrecompiledInternalCache = sys::VK_FALSE;
                pb.pipelineBinaryCompressedData = sys::VK_FALSE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_PROPERTIES_KHR => {
                let fp = zero_out_struct::<sys::VkPhysicalDeviceFaultPropertiesKHR>(node);
                fp.maxDeviceFaultCount = 1;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES => {
                let p = zero_out_struct::<sys::VkPhysicalDevicePushDescriptorProperties>(node);
                p.maxPushDescriptors = 32;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES => {
                let raw = &*(node as *const sys::VkPhysicalDeviceHostImageCopyProperties);
                let src_cnt = raw.copySrcLayoutCount;
                let src_ptr = raw.pCopySrcLayouts;
                let dst_cnt = raw.copyDstLayoutCount;
                let dst_ptr = raw.pCopyDstLayouts;
                let hic = zero_out_struct::<sys::VkPhysicalDeviceHostImageCopyProperties>(node);
                hic.optimalTilingLayoutUUID = *b"VROOOM-OPT-00001";
                hic.identicalMemoryTypeRequirements = sys::VK_TRUE;
                hic.pCopySrcLayouts = src_ptr;
                hic.pCopyDstLayouts = dst_ptr;
                if src_ptr.is_null() {
                    hic.copySrcLayoutCount = HOST_IMAGE_COPY_LAYOUTS.len() as u32;
                } else {
                    let n = (src_cnt as usize).min(HOST_IMAGE_COPY_LAYOUTS.len());
                    for k in 0..n {
                        *src_ptr.add(k) = HOST_IMAGE_COPY_LAYOUTS[k];
                    }
                    hic.copySrcLayoutCount = n as u32;
                }
                if dst_ptr.is_null() {
                    hic.copyDstLayoutCount = HOST_IMAGE_COPY_LAYOUTS.len() as u32;
                } else {
                    let n = (dst_cnt as usize).min(HOST_IMAGE_COPY_LAYOUTS.len());
                    for k in 0..n {
                        *dst_ptr.add(k) = HOST_IMAGE_COPY_LAYOUTS[k];
                    }
                    hic.copyDstLayoutCount = n as u32;
                }
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_PROPERTIES => {
                let pr = zero_out_struct::<sys::VkPhysicalDevicePipelineRobustnessProperties>(node);
                pr.defaultRobustnessStorageBuffers =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                pr.defaultRobustnessUniformBuffers =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                pr.defaultRobustnessVertexInputs =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                pr.defaultRobustnessImages =
                    sys::VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES => {
                let lr = zero_out_struct::<sys::VkPhysicalDeviceLineRasterizationProperties>(node);
                lr.lineSubPixelPrecisionBits = 8;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES => {
                let vd =
                    zero_out_struct::<sys::VkPhysicalDeviceVertexAttributeDivisorProperties>(node);
                vd.maxVertexAttribDivisor = u32::MAX;
                vd.supportsNonZeroFirstInstance = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT => {
                let vd =
                    zero_out_struct::<sys::VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT>(
                        node,
                    );
                vd.maxVertexAttribDivisor = u32::MAX;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT => {
                let pv =
                    zero_out_struct::<sys::VkPhysicalDeviceProvokingVertexPropertiesEXT>(node);
                pv.provokingVertexModePerPipeline = sys::VK_TRUE;
                pv.transformFeedbackPreservesTriangleFanProvokingVertex = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT => {
                let tf =
                    zero_out_struct::<sys::VkPhysicalDeviceTransformFeedbackPropertiesEXT>(node);
                tf.maxTransformFeedbackStreams = 4;
                tf.maxTransformFeedbackBuffers = 4;
                tf.maxTransformFeedbackBufferSize = 1u64 << 30;
                tf.maxTransformFeedbackStreamDataSize = 512;
                tf.maxTransformFeedbackBufferDataSize = 512;
                tf.maxTransformFeedbackBufferDataStride = 2048;
                tf.transformFeedbackQueries = sys::VK_TRUE;
                tf.transformFeedbackStreamsLinesTriangles = sys::VK_TRUE;
                tf.transformFeedbackRasterizationStreamSelect = sys::VK_TRUE;
                tf.transformFeedbackDraw = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES => {
                let p11 = zero_out_struct::<sys::VkPhysicalDeviceVulkan11Properties>(node);
                p11.deviceUUID = *b"VROOOM-DEV-00001";
                p11.driverUUID = *b"VROOOM-DRV-00001";
                p11.deviceLUIDValid = sys::VK_FALSE;
                p11.subgroupSize = 4;
                p11.subgroupSupportedStages = subgroup_stages;
                p11.subgroupSupportedOperations = subgroup_ops;
                p11.subgroupQuadOperationsInAllStages = sys::VK_TRUE;
                p11.pointClippingBehavior = sys::VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
                p11.maxMultiviewViewCount = 6;
                p11.maxMultiviewInstanceIndex = (1u32 << 27) - 1;
                p11.protectedNoFault = sys::VK_FALSE;
                p11.maxPerSetDescriptors = 1024;
                p11.maxMemoryAllocationSize = 2u64 * 1024 * 1024 * 1024;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES => {
                let p12 = zero_out_struct::<sys::VkPhysicalDeviceVulkan12Properties>(node);
                // Unregistered (0) until a dedicated VkDriverId is registered with Khronos.
                p12.driverID = 0;
                write_vk_string(&mut p12.driverName, "VROOOM");
                write_vk_string(&mut p12.driverInfo, &drv_info);
                p12.conformanceVersion = sys::VkConformanceVersion {
                    major: 0,
                    minor: 0,
                    subminor: 0,
                    patch: 0,
                };
                p12.denormBehaviorIndependence =
                    sys::VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
                p12.roundingModeIndependence =
                    sys::VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
                p12.shaderSignedZeroInfNanPreserveFloat16 = sys::VK_TRUE;
                p12.shaderSignedZeroInfNanPreserveFloat32 = sys::VK_TRUE;
                p12.shaderRoundingModeRTEFloat32 = sys::VK_TRUE;
                p12.maxUpdateAfterBindDescriptorsInAllPools = 500_000;
                p12.shaderUniformBufferArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.shaderSampledImageArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.shaderStorageBufferArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.shaderStorageImageArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.shaderInputAttachmentArrayNonUniformIndexingNative = sys::VK_TRUE;
                p12.robustBufferAccessUpdateAfterBind = sys::VK_TRUE;
                p12.quadDivergentImplicitLod = sys::VK_TRUE;
                p12.maxPerStageDescriptorUpdateAfterBindSamplers = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindUniformBuffers = 64;
                p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindSampledImages = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindStorageImages = 500_000;
                p12.maxPerStageDescriptorUpdateAfterBindInputAttachments = 8;
                p12.maxPerStageUpdateAfterBindResources = 500_000;
                p12.maxDescriptorSetUpdateAfterBindSamplers = 500_000;
                p12.maxDescriptorSetUpdateAfterBindUniformBuffers = 256;
                p12.maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16;
                p12.maxDescriptorSetUpdateAfterBindStorageBuffers = 500_000;
                p12.maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 16;
                p12.maxDescriptorSetUpdateAfterBindSampledImages = 500_000;
                p12.maxDescriptorSetUpdateAfterBindStorageImages = 500_000;
                p12.maxDescriptorSetUpdateAfterBindInputAttachments = 8;
                p12.supportedDepthResolveModes = sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                    | sys::VK_RESOLVE_MODE_AVERAGE_BIT
                    | sys::VK_RESOLVE_MODE_MIN_BIT
                    | sys::VK_RESOLVE_MODE_MAX_BIT;
                p12.supportedStencilResolveModes = sys::VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
                    | sys::VK_RESOLVE_MODE_MIN_BIT
                    | sys::VK_RESOLVE_MODE_MAX_BIT;
                p12.independentResolveNone = sys::VK_TRUE;
                p12.independentResolve = sys::VK_TRUE;
                p12.maxTimelineSemaphoreValueDifference = u64::MAX;
                p12.framebufferIntegerColorSampleCounts =
                    sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES => {
                let p13 = zero_out_struct::<sys::VkPhysicalDeviceVulkan13Properties>(node);
                p13.minSubgroupSize = 4;
                p13.maxSubgroupSize = 4;
                p13.maxComputeWorkgroupSubgroups = 256;
                p13.requiredSubgroupSizeStages = subgroup_stages;
                p13.maxInlineUniformBlockSize = 256;
                p13.maxPerStageDescriptorInlineUniformBlocks = 4;
                p13.maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4;
                p13.maxDescriptorSetInlineUniformBlocks = 4;
                p13.maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4;
                p13.maxInlineUniformTotalSize = MAX_INLINE_UBO_SLAB_BYTES as u32;
                p13.integerDotProduct8BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct8BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct8BitMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProduct4x8BitPackedUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct4x8BitPackedSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct4x8BitPackedMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProduct16BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct16BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct16BitMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProduct32BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct32BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct32BitMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProduct64BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct64BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProduct64BitMixedSignednessAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating8BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating16BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating32BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating64BitSignedAccelerated = sys::VK_TRUE;
                p13.integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated =
                    sys::VK_TRUE;
                p13.storageTexelBufferOffsetAlignmentBytes = 64;
                p13.storageTexelBufferOffsetSingleTexelAlignment = sys::VK_TRUE;
                p13.uniformTexelBufferOffsetAlignmentBytes = 64;
                p13.uniformTexelBufferOffsetSingleTexelAlignment = sys::VK_TRUE;
                p13.maxBufferSize = 1u64 << 30;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES => {
                let raw = &*(node as *const sys::VkPhysicalDeviceVulkan14Properties);
                let src_cnt = raw.copySrcLayoutCount;
                let src_ptr = raw.pCopySrcLayouts;
                let dst_cnt = raw.copyDstLayoutCount;
                let dst_ptr = raw.pCopyDstLayouts;
                let p14 = zero_out_struct::<sys::VkPhysicalDeviceVulkan14Properties>(node);
                p14.lineSubPixelPrecisionBits = 8;
                p14.maxVertexAttribDivisor = u32::MAX;
                p14.supportsNonZeroFirstInstance = sys::VK_TRUE;
                p14.maxPushDescriptors = 32;
                p14.dynamicRenderingLocalReadDepthStencilAttachments = sys::VK_TRUE;
                p14.dynamicRenderingLocalReadMultisampledAttachments = sys::VK_TRUE;
                p14.earlyFragmentMultisampleCoverageAfterSampleCounting = sys::VK_TRUE;
                p14.earlyFragmentSampleMaskTestBeforeSampleCounting = sys::VK_FALSE;
                p14.depthStencilSwizzleOneSupport = sys::VK_TRUE;
                p14.polygonModePointSize = sys::VK_TRUE;
                p14.nonStrictSinglePixelWideLinesUseParallelogram = sys::VK_TRUE;
                p14.nonStrictWideLinesUseParallelogram = sys::VK_TRUE;
                p14.blockTexelViewCompatibleMultipleLayers = sys::VK_TRUE;
                p14.maxCombinedImageSamplerDescriptorCount = 1;
                p14.fragmentShadingRateClampCombinerInputs = sys::VK_FALSE;
                p14.defaultRobustnessStorageBuffers =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                p14.defaultRobustnessUniformBuffers =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                p14.defaultRobustnessVertexInputs =
                    sys::VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
                p14.defaultRobustnessImages =
                    sys::VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS;
                p14.optimalTilingLayoutUUID = *b"VROOOM-OPT-00001";
                p14.identicalMemoryTypeRequirements = sys::VK_TRUE;
                p14.pCopySrcLayouts = src_ptr;
                p14.pCopyDstLayouts = dst_ptr;
                if src_ptr.is_null() {
                    p14.copySrcLayoutCount = HOST_IMAGE_COPY_LAYOUTS.len() as u32;
                } else {
                    let n = (src_cnt as usize).min(HOST_IMAGE_COPY_LAYOUTS.len());
                    for k in 0..n {
                        *src_ptr.add(k) = HOST_IMAGE_COPY_LAYOUTS[k];
                    }
                    p14.copySrcLayoutCount = n as u32;
                }
                if dst_ptr.is_null() {
                    p14.copyDstLayoutCount = HOST_IMAGE_COPY_LAYOUTS.len() as u32;
                } else {
                    let n = (dst_cnt as usize).min(HOST_IMAGE_COPY_LAYOUTS.len());
                    for k in 0..n {
                        *dst_ptr.add(k) = HOST_IMAGE_COPY_LAYOUTS[k];
                    }
                    p14.copyDstLayoutCount = n as u32;
                }
            }
            android::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENTATION_PROPERTIES_ANDROID => {
                let pp =
                    zero_out_struct::<android::VkPhysicalDevicePresentationPropertiesANDROID>(node);
                pp.shared_image = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FORMAT_RESOLVE_PROPERTIES_ANDROID => {
                let rp = zero_out_struct::<
                    android::VkPhysicalDeviceExternalFormatResolvePropertiesANDROID,
                >(node);
                rp.null_color_attachment_with_external_format_resolve = sys::VK_FALSE;
                rp.external_format_resolve_chroma_offset_x = sys::VK_CHROMA_LOCATION_MIDPOINT;
                rp.external_format_resolve_chroma_offset_y = sys::VK_CHROMA_LOCATION_MIDPOINT;
            }
            _ => {}
        });
    }

    unsafe fn get_physical_device_features(
        _physical_device: sys::VkPhysicalDevice,
        p_features: *mut sys::VkPhysicalDeviceFeatures,
    ) {
        if !p_features.is_null() {
            fill_physical_device_features(&mut *p_features);
        }
    }

    unsafe fn get_physical_device_features2(
        _physical_device: sys::VkPhysicalDevice,
        p_features: *mut sys::VkPhysicalDeviceFeatures2,
    ) {
        if p_features.is_null() {
            return;
        }
        let out = &mut *p_features;
        fill_physical_device_features(&mut out.features);
        walk_pnext_mut(out.pNext, |node| {
            let _ = fill_feature_struct_node(node);
        });
    }

    unsafe fn get_physical_device_queue_family_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_queue_family_property_count: *mut u32,
        p_queue_family_properties: *mut sys::VkQueueFamilyProperties,
    ) {
        if p_queue_family_property_count.is_null() {
            return;
        }
        if p_queue_family_properties.is_null() {
            *p_queue_family_property_count = 1;
            return;
        }
        if *p_queue_family_property_count >= 1 {
            fill_queue_family_properties(&mut *p_queue_family_properties);
            *p_queue_family_property_count = 1;
        }
    }

    unsafe fn get_physical_device_queue_family_properties2(
        _physical_device: sys::VkPhysicalDevice,
        p_queue_family_property_count: *mut u32,
        p_queue_family_properties: *mut sys::VkQueueFamilyProperties2,
    ) {
        if p_queue_family_property_count.is_null() {
            return;
        }
        if p_queue_family_properties.is_null() {
            *p_queue_family_property_count = 1;
            return;
        }
        if *p_queue_family_property_count >= 1 {
            fill_queue_family_properties(&mut (*p_queue_family_properties).queueFamilyProperties);
            walk_pnext_mut((*p_queue_family_properties).pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES {
                    let gp = zero_out_struct::<sys::VkQueueFamilyGlobalPriorityProperties>(node);
                    gp.priorityCount = 4;
                    gp.priorities[0] = sys::VK_QUEUE_GLOBAL_PRIORITY_LOW;
                    gp.priorities[1] = sys::VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
                    gp.priorities[2] = sys::VK_QUEUE_GLOBAL_PRIORITY_HIGH;
                    gp.priorities[3] = sys::VK_QUEUE_GLOBAL_PRIORITY_REALTIME;
                } else if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR
                {
                    let og = zero_out_struct::<
                        sys::VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR,
                    >(node);
                    og.optimalImageTransferGranularity = sys::VkExtent3D {
                        width: 1,
                        height: 1,
                        depth: 1,
                    };
                }
            });
            *p_queue_family_property_count = 1;
        }
    }

    unsafe fn get_physical_device_memory_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_memory_properties: *mut sys::VkPhysicalDeviceMemoryProperties,
    ) {
        if !p_memory_properties.is_null() {
            fill_memory_properties(&mut *p_memory_properties);
        }
    }

    unsafe fn get_physical_device_memory_properties2(
        _physical_device: sys::VkPhysicalDevice,
        p_memory_properties: *mut sys::VkPhysicalDeviceMemoryProperties2,
    ) {
        if !p_memory_properties.is_null() {
            fill_memory_properties(&mut (*p_memory_properties).memoryProperties);
        }
    }

    unsafe fn get_physical_device_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        p_format_properties: *mut sys::VkFormatProperties,
    ) {
        if p_format_properties.is_null() {
            return;
        }
        *p_format_properties = compute_format_properties(format);
    }

    unsafe fn get_physical_device_format_properties2(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        p_format_properties: *mut sys::VkFormatProperties2,
    ) {
        if p_format_properties.is_null() {
            return;
        }
        let props = compute_format_properties(format);
        (*p_format_properties).formatProperties = props;
        let is_depth_fmt = format_info(format).map(|fi| fi.is_depth).unwrap_or(false);
        let is_ycbcr_fmt = ycbcr::is_supported_ycbcr_format(format as u32);
        let extra_img_2 = |f: u32| -> u64 {
            let mut bits = if f != 0 && !is_ycbcr_fmt {
                sys::VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT
            } else {
                0
            };
            if (f & sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0 {
                bits |= sys::VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT
                    | sys::VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
            }
            if is_depth_fmt && (f & sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 {
                bits |= sys::VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
            }
            bits
        };
        let extra_buf_2 = |f: u32| -> u64 {
            if (f & sys::VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT) != 0 {
                sys::VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT
                    | sys::VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT
            } else {
                0
            }
        };
        let lin64 = (props.linearTilingFeatures as u64) | extra_img_2(props.linearTilingFeatures);
        let opt64 = (props.optimalTilingFeatures as u64) | extra_img_2(props.optimalTilingFeatures);
        let buf64 = (props.bufferFeatures as u64) | extra_buf_2(props.bufferFeatures);
        walk_pnext_mut((*p_format_properties).pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 => {
                let fp3 = &mut *(node as *mut sys::VkFormatProperties3);
                fp3.linearTilingFeatures = lin64;
                fp3.optimalTilingFeatures = opt64;
                fp3.bufferFeatures = buf64;
            }
            sys::VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_4_KHR => {
                let fp4 = &mut *(node as *mut sys::VkFormatProperties4KHR);
                fp4.linearTilingFeatures = lin64;
                fp4.optimalTilingFeatures = opt64;
                fp4.bufferFeatures = buf64;
            }
            sys::VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT => {
                let list = &mut *(node as *mut sys::VkDrmFormatModifierPropertiesListEXT);
                if props.linearTilingFeatures == 0 {
                    list.drmFormatModifierCount = 0;
                } else if list.pDrmFormatModifierProperties.is_null() {
                    list.drmFormatModifierCount = 1;
                } else if list.drmFormatModifierCount >= 1 {
                    *list.pDrmFormatModifierProperties = sys::VkDrmFormatModifierPropertiesEXT {
                        drmFormatModifier: 0, // DRM_FORMAT_MOD_LINEAR
                        drmFormatModifierPlaneCount: 1,
                        drmFormatModifierTilingFeatures: props.linearTilingFeatures,
                    };
                    list.drmFormatModifierCount = 1;
                }
            }
            sys::VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT => {
                let list = &mut *(node as *mut sys::VkDrmFormatModifierPropertiesList2EXT);
                if props.linearTilingFeatures == 0 {
                    list.drmFormatModifierCount = 0;
                } else if list.pDrmFormatModifierProperties.is_null() {
                    list.drmFormatModifierCount = 1;
                } else if list.drmFormatModifierCount >= 1 {
                    *list.pDrmFormatModifierProperties = sys::VkDrmFormatModifierProperties2EXT {
                        drmFormatModifier: 0, // DRM_FORMAT_MOD_LINEAR
                        drmFormatModifierPlaneCount: 1,
                        drmFormatModifierTilingFeatures: (props.linearTilingFeatures as u64)
                            | sys::VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT,
                    };
                    list.drmFormatModifierCount = 1;
                }
            }
            _ => {}
        });
    }

    unsafe fn get_physical_device_image_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        format: sys::VkFormat,
        type_: sys::VkImageType,
        tiling: sys::VkImageTiling,
        usage: sys::VkImageUsageFlags,
        flags: sys::VkImageCreateFlags,
        p_image_format_properties: *mut sys::VkImageFormatProperties,
    ) -> sys::VkResult {
        if p_image_format_properties.is_null() {
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let fp = compute_format_properties(format);
        let feat = match tiling {
            sys::VK_IMAGE_TILING_LINEAR => fp.linearTilingFeatures,
            sys::VK_IMAGE_TILING_OPTIMAL | sys::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT => {
                fp.optimalTilingFeatures
            }
            _ => 0,
        };
        if feat == 0 {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let fmt_u32 = format as u32;
        let is_compressed = etc2::is_etc2_eac_format(fmt_u32) || astc::is_astc_ldr_format(fmt_u32);
        let is_ycbcr = ycbcr::is_supported_ycbcr_format(fmt_u32);
        let is_multiplane = is_ycbcr && ycbcr::ycbcr_plane_count(fmt_u32) > 1;
        let extended_usage = (flags & sys::VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0;

        // Disjoint bit is only valid on multi-plane formats.
        if (flags & sys::VK_IMAGE_CREATE_DISJOINT_BIT) != 0 && !is_multiplane {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        // YCbCr formats only support 2D non-cube images (and multi-plane is 2D only).
        if is_ycbcr
            && (type_ != sys::VK_IMAGE_TYPE_2D
                || (flags & sys::VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0)
        {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        // Check required usage bits against format feature flags (unless EXTENDED_USAGE is set).
        if !extended_usage {
            let mut req = 0u32;
            if (usage & sys::VK_IMAGE_USAGE_SAMPLED_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_STORAGE_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0 {
                req |= sys::VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
            }
            if (usage & sys::VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0
                && (feat
                    & (sys::VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
                        | sys::VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
                    == 0
            {
                *p_image_format_properties = sys::VkImageFormatProperties::default();
                return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            if (feat & req) != req {
                *p_image_format_properties = sys::VkImageFormatProperties::default();
                return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        // Sparse images are not supported
        if (flags
            & (sys::VK_IMAGE_CREATE_SPARSE_BINDING_BIT
                | sys::VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT
                | sys::VK_IMAGE_CREATE_SPARSE_ALIASED_BIT))
            != 0
        {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        // Cube compatible requires 2D
        if (flags & sys::VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0
            && type_ != sys::VK_IMAGE_TYPE_2D
        {
            *p_image_format_properties = sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let (max_extent, max_mips, max_layers) = match type_ {
            sys::VK_IMAGE_TYPE_1D => (
                sys::VkExtent3D {
                    width: 16384,
                    height: 1,
                    depth: 1,
                },
                15,
                2048,
            ),
            sys::VK_IMAGE_TYPE_2D => (
                sys::VkExtent3D {
                    width: 16384,
                    height: 16384,
                    depth: 1,
                },
                if is_multiplane { 1 } else { 15 },
                2048,
            ),
            sys::VK_IMAGE_TYPE_3D => (
                sys::VkExtent3D {
                    width: 2048,
                    height: 2048,
                    depth: 2048,
                },
                12,
                1,
            ),
            _ => {
                *p_image_format_properties = sys::VkImageFormatProperties::default();
                return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        };
        let supports_4x = type_ == sys::VK_IMAGE_TYPE_2D
            && !is_compressed
            && !is_ycbcr
            && tiling != sys::VK_IMAGE_TILING_LINEAR
            && (flags & sys::VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) == 0;
        *p_image_format_properties = sys::VkImageFormatProperties {
            maxExtent: max_extent,
            maxMipLevels: max_mips,
            maxArrayLayers: max_layers,
            sampleCounts: if supports_4x {
                sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT
            } else {
                sys::VK_SAMPLE_COUNT_1_BIT
            },
            maxResourceSize: 1u64 << 31,
        };
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_multisample_properties_ext(
        _physical_device: sys::VkPhysicalDevice,
        samples: sys::VkSampleCountFlagBits,
        p_multisample_properties: *mut sys::VkMultisamplePropertiesEXT,
    ) {
        if p_multisample_properties.is_null() {
            return;
        }
        let supported = (samples & (sys::VK_SAMPLE_COUNT_1_BIT | sys::VK_SAMPLE_COUNT_4_BIT)) != 0;
        (*p_multisample_properties).maxSampleLocationGridSize = if supported {
            sys::VkExtent2D {
                width: 1,
                height: 1,
            }
        } else {
            sys::VkExtent2D {
                width: 0,
                height: 0,
            }
        };
    }

    unsafe fn get_physical_device_image_format_properties2(
        physical_device: sys::VkPhysicalDevice,
        p_image_format_info: *const sys::VkPhysicalDeviceImageFormatInfo2,
        p_image_format_properties: *mut sys::VkImageFormatProperties2,
    ) -> sys::VkResult {
        if p_image_format_info.is_null() || p_image_format_properties.is_null() {
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        let info = &*p_image_format_info;
        let mut eff_usage = info.usage as u64;
        let mut eff_flags = info.flags as u64;
        let mut stencil_usage = 0u64;
        let mut has_stencil_usage2 = false;
        let mut bad_drm_modifier = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR => {
                let u2 = &*(node as *const sys::VkImageUsageFlags2CreateInfoKHR);
                eff_usage = u2.usage;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR => {
                let f2 = &*(node as *const sys::VkImageCreateFlags2CreateInfoKHR);
                eff_flags = f2.flags;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_2_CREATE_INFO_KHR => {
                let su2 = &*(node as *const sys::VkImageStencilUsage2CreateInfoKHR);
                stencil_usage = su2.stencilUsage;
                has_stencil_usage2 = true;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO => {
                if !has_stencil_usage2 {
                    let su = &*(node as *const sys::VkImageStencilUsageCreateInfo);
                    stencil_usage = su.stencilUsage as u64;
                }
            }
            sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT => {
                let mi = &*(node as *const sys::VkPhysicalDeviceImageDrmFormatModifierInfoEXT);
                // VROOOM only supports DRM_FORMAT_MOD_LINEAR (0); reject tiled/GPU modifiers.
                if info.tiling == sys::VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT
                    && mi.drmFormatModifier != 0
                {
                    bad_drm_modifier = true;
                }
            }
            _ => {}
        });
        if bad_drm_modifier {
            (*p_image_format_properties).imageFormatProperties =
                sys::VkImageFormatProperties::default();
            return sys::VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        eff_usage |= stencil_usage;
        let res = Self::get_physical_device_image_format_properties(
            physical_device,
            info.format,
            info.type_,
            info.tiling,
            eff_usage as u32,
            eff_flags as u32,
            &mut (*p_image_format_properties).imageFormatProperties,
        );
        if res != sys::VK_SUCCESS {
            return res;
        }
        let mut req_handle_type: sys::VkExternalMemoryHandleTypeFlagBits = 0;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO {
                let ext = &*(node as *const sys::VkPhysicalDeviceExternalImageFormatInfo);
                req_handle_type = ext.handleType;
            }
        });
        #[cfg(target_os = "android")]
        let supported_types = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        #[cfg(not(target_os = "android"))]
        let supported_types = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        walk_pnext_mut((*p_image_format_properties).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES {
                let out = &mut *(node as *mut sys::VkExternalImageFormatProperties);
                if req_handle_type == 0 || (req_handle_type & supported_types) != 0 {
                    let is_ahb = req_handle_type
                        == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
                    let feats = sys::VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT
                        | sys::VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT
                        | if is_ahb {
                            sys::VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT
                        } else {
                            0
                        };
                    out.externalMemoryProperties = sys::VkExternalMemoryProperties {
                        externalMemoryFeatures: feats,
                        exportFromImportedHandleTypes: if is_ahb {
                            req_handle_type
                        } else {
                            supported_types
                        },
                        compatibleHandleTypes: if is_ahb {
                            req_handle_type
                        } else {
                            supported_types
                        },
                    };
                } else {
                    out.externalMemoryProperties = sys::VkExternalMemoryProperties::default();
                }
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_USAGE_ANDROID {
                let out = &mut *(node as *mut android::VkAndroidHardwareBufferUsageANDROID);
                out.android_hardware_buffer_usage =
                    android::ahb_usage_from_vk_image_usage(eff_flags as u32, eff_usage as u32);
            } else if (*node).sType
                == sys::VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY
            {
                let out = &mut *(node as *mut sys::VkHostImageCopyDevicePerformanceQuery);
                out.optimalDeviceAccess = sys::VK_TRUE;
                out.identicalMemoryLayout = sys::VK_TRUE;
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT {
                let ic = &mut *(node as *mut sys::VkImageCompressionPropertiesEXT);
                ic.imageCompressionFlags = sys::VK_IMAGE_COMPRESSION_DISABLED_EXT;
                ic.imageCompressionFixedRateFlags = sys::VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
            } else if (*node).sType
                == sys::VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES
            {
                let yp = &mut *(node as *mut sys::VkSamplerYcbcrConversionImageFormatProperties);
                yp.combinedImageSamplerDescriptorCount = 1;
            }
        });
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_external_buffer_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_buffer_info: *const sys::VkPhysicalDeviceExternalBufferInfo,
        p_external_buffer_properties: *mut sys::VkExternalBufferProperties,
    ) {
        if p_external_buffer_info.is_null() || p_external_buffer_properties.is_null() {
            return;
        }
        let ht = (*p_external_buffer_info).handleType;
        #[cfg(target_os = "android")]
        let supported = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        #[cfg(not(target_os = "android"))]
        let supported = sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            | sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        let out = &mut (*p_external_buffer_properties).externalMemoryProperties;
        if ht == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT {
            *out = sys::VkExternalMemoryProperties {
                externalMemoryFeatures: sys::VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
                exportFromImportedHandleTypes: 0,
                compatibleHandleTypes: ht,
            };
        } else if (ht & supported) != 0 {
            *out = sys::VkExternalMemoryProperties {
                externalMemoryFeatures: sys::VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT
                    | sys::VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
                exportFromImportedHandleTypes: supported,
                compatibleHandleTypes: supported,
            };
        } else {
            *out = sys::VkExternalMemoryProperties::default();
        }
    }

    unsafe fn get_physical_device_external_semaphore_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_semaphore_info: *const sys::VkPhysicalDeviceExternalSemaphoreInfo,
        p_external_semaphore_properties: *mut sys::VkExternalSemaphoreProperties,
    ) {
        if p_external_semaphore_info.is_null() || p_external_semaphore_properties.is_null() {
            return;
        }
        let ht = (*p_external_semaphore_info).handleType;
        let mut is_timeline = false;
        walk_pnext((*p_external_semaphore_info).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO {
                let st = &*(node as *const sys::VkSemaphoreTypeCreateInfo);
                if st.semaphoreType == sys::VK_SEMAPHORE_TYPE_TIMELINE {
                    is_timeline = true;
                }
            }
        });
        let supported = if is_timeline {
            sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT
        } else {
            sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT
                | sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT
        };
        let out = &mut *p_external_semaphore_properties;
        if (ht & supported) != 0 {
            out.exportFromImportedHandleTypes = ht;
            out.compatibleHandleTypes = ht;
            out.externalSemaphoreFeatures = sys::VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT
                | sys::VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
        } else {
            out.exportFromImportedHandleTypes = 0;
            out.compatibleHandleTypes = 0;
            out.externalSemaphoreFeatures = 0;
        }
    }

    unsafe fn get_physical_device_external_fence_properties(
        _physical_device: sys::VkPhysicalDevice,
        p_external_fence_info: *const sys::VkPhysicalDeviceExternalFenceInfo,
        p_external_fence_properties: *mut sys::VkExternalFenceProperties,
    ) {
        if p_external_fence_properties.is_null() {
            return;
        }
        let out = &mut *p_external_fence_properties;
        let ht = if p_external_fence_info.is_null() {
            0
        } else {
            (*p_external_fence_info).handleType
        };
        // On desktop Linux, a pure-CPU Vulkan ICD has no kernel DRM/sw_sync producer for real
        // `sync_file` FDs. Advertising SYNC_FD on external fences on desktop Linux causes ANGLE to
        // enable EGL_ANDROID_native_fence_sync (which ANGLE explicitly disables for Lavapipe via
        // `!isLavapipe`), which in turn causes Chrome X11's OzoneImageBackingFactory to allocate
        // non-linear hardware-GPU GBM VRAM buffers via DRI3 and pass unmappable DMA-BUFs to VROOOM.
        // On Android, keep SYNC_FD enabled for VP_ANDROID_baseline_2022 / Android 18 compliance.
        #[cfg(target_os = "android")]
        let supported = ht == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT
            || ht == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
        #[cfg(not(target_os = "android"))]
        let supported = ht == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_OPAQUE_FD_BIT;
        if supported {
            out.exportFromImportedHandleTypes = ht;
            out.compatibleHandleTypes = ht;
            out.externalFenceFeatures = sys::VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT
                | sys::VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT;
        } else {
            out.exportFromImportedHandleTypes = 0;
            out.compatibleHandleTypes = 0;
            out.externalFenceFeatures = 0;
        }
    }

    unsafe fn get_physical_device_sparse_image_format_properties(
        _physical_device: sys::VkPhysicalDevice,
        _format: sys::VkFormat,
        _type: sys::VkImageType,
        _samples: sys::VkSampleCountFlagBits,
        _usage: sys::VkImageUsageFlags,
        _tiling: sys::VkImageTiling,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkSparseImageFormatProperties,
    ) {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
    }

    unsafe fn get_physical_device_sparse_image_format_properties2(
        _physical_device: sys::VkPhysicalDevice,
        _p_format_info: *const sys::VkPhysicalDeviceSparseImageFormatInfo2,
        p_property_count: *mut u32,
        _p_properties: *mut sys::VkSparseImageFormatProperties2,
    ) {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
    }

    // ------------------------------------------------------------------------
    // Device & Queue Lifecycle
    // ------------------------------------------------------------------------

    unsafe fn get_device_proc_addr(
        device: sys::VkDevice,
        p_name: *const c_char,
    ) -> sys::PFN_vkVoidFunction {
        if device.is_null() || p_name.is_null() {
            return None;
        }
        let Ok(name) = CStr::from_ptr(p_name).to_str() else {
            return None;
        };
        let dev = &*(device as *const VrooomDevice);
        let ext_enabled =
            |ext: &str| is_supported_extension(ext) && dev.enabled_extensions.contains(ext);
        #[cfg(target_os = "android")]
        if let Some(f) = android::lookup_android_device_proc(name, ext_enabled) {
            return Some(f);
        }
        dispatch::lookup_device_proc::<VrooomDriver>(
            name,
            VROOOM_API_VERSION,
            ext_enabled,
        )
    }

    unsafe fn create_device(
        physical_device: sys::VkPhysicalDevice,
        p_create_info: *const sys::VkDeviceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_device: *mut sys::VkDevice,
    ) -> sys::VkResult {
        if physical_device.is_null() || p_device.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        if !p_create_info.is_null() && !validate_device_create_features(&*p_create_info) {
            return sys::VK_ERROR_FEATURE_NOT_PRESENT;
        }
        let mut dev = VrooomDevice::create(physical_device as *const VrooomPhysicalDevice);
        let pd_ref = &*(physical_device as *const VrooomPhysicalDevice);
        if !pd_ref.instance.is_null() {
            dev.enabled_extensions
                .extend((*pd_ref.instance).enabled_extensions.iter().cloned());
        }
        if !p_create_info.is_null() {
            let ci = &*p_create_info;
            if ci.enabledExtensionCount > 0 && !ci.ppEnabledExtensionNames.is_null() {
                let names = core::slice::from_raw_parts(
                    ci.ppEnabledExtensionNames,
                    ci.enabledExtensionCount as usize,
                );
                for &p in names {
                    if !p.is_null() {
                        if let Ok(s) = CStr::from_ptr(p).to_str() {
                            dev.enabled_extensions.insert(s.to_owned());
                        }
                    }
                }
            }
            walk_pnext(ci.pNext, |node| match (*node).sType {
                sys::VK_STRUCTURE_TYPE_DEVICE_DEVICE_MEMORY_REPORT_CREATE_INFO_EXT => {
                    let info = &*(node as *const sys::VkDeviceDeviceMemoryReportCreateInfoEXT);
                    if info.pfnUserCallback.is_some() {
                        dev.memory_report_callbacks.push(DeviceMemoryReportCallback {
                            callback: info.pfnUserCallback,
                            user_data: info.pUserData,
                        });
                    }
                }
                sys::VK_STRUCTURE_TYPE_DEVICE_PIPELINE_BINARY_INTERNAL_CACHE_CONTROL_KHR => {
                    let cc =
                        &*(node as *const sys::VkDevicePipelineBinaryInternalCacheControlKHR);
                    dev.disable_pipeline_binary_internal_cache = cc.disableInternalCache != 0;
                }
                _ => {}
            });
        }
        *p_device = Box::into_raw(dev) as sys::VkDevice;
        sys::VK_SUCCESS
    }

    unsafe fn destroy_device(
        device: sys::VkDevice,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if !device.is_null() {
            let dev = Box::from_raw(device as *mut VrooomDevice);
            stats::dump_now(&dev.pools);
            drop(dev);
        }
    }

    unsafe fn get_device_queue(
        device: sys::VkDevice,
        _queue_family_index: u32,
        queue_index: u32,
        p_queue: *mut sys::VkQueue,
    ) {
        if device.is_null() || p_queue.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        if queue_index == 1 {
            *p_queue =
                (&*dev.protected_queue as *const VrooomQueue as *mut VrooomQueue) as sys::VkQueue;
        } else {
            *p_queue = (&*dev.queue as *const VrooomQueue as *mut VrooomQueue) as sys::VkQueue;
        }
    }

    unsafe fn get_device_queue2(
        device: sys::VkDevice,
        p_queue_info: *const sys::VkDeviceQueueInfo2,
        p_queue: *mut sys::VkQueue,
    ) {
        if device.is_null() || p_queue_info.is_null() || p_queue.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_queue_info;
        if (info.flags & sys::VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT) != 0 || info.queueIndex == 1 {
            *p_queue =
                (&*dev.protected_queue as *const VrooomQueue as *mut VrooomQueue) as sys::VkQueue;
        } else {
            *p_queue = (&*dev.queue as *const VrooomQueue as *mut VrooomQueue) as sys::VkQueue;
        }
    }

    unsafe fn queue_wait_idle(queue: sys::VkQueue) -> sys::VkResult {
        if queue.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const VrooomQueue);
        Self::device_wait_idle(q.device as sys::VkDevice)
    }

    unsafe fn device_wait_idle(device: sys::VkDevice) -> sys::VkResult {
        if device.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let target = dev.cp_shared.submitted_count.load(Ordering::Acquire);
        if dev.cp_shared.completed_submit_seq.load(Ordering::Acquire) >= target {
            return sys::VK_SUCCESS;
        }
        dev.cp_shared.idle_waiters.fetch_add(1, Ordering::SeqCst);
        let mut g = dev.cp_shared.idle_lock.lock().unwrap();
        while dev.cp_shared.completed_submit_seq.load(Ordering::Acquire) < target {
            g = dev.cp_shared.idle_cv.wait(g).unwrap();
        }
        drop(g);
        dev.cp_shared.idle_waiters.fetch_sub(1, Ordering::Relaxed);
        sys::VK_SUCCESS
    }

    // ------------------------------------------------------------------------
    // Device Memory ("Virtual VRAM" via page-aligned mmap)
    // ------------------------------------------------------------------------

    unsafe fn allocate_memory(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkMemoryAllocateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_memory: *mut sys::VkDeviceMemory,
    ) -> sys::VkResult {
        if device.is_null() || p_allocate_info.is_null() || p_memory.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_allocate_info;
        let mut import_fd: Option<i32> = None;
        let mut import_fd_handle_type: sys::VkExternalMemoryHandleTypeFlagBits = 0;
        let mut import_host: Option<*mut c_void> = None;
        #[cfg(target_os = "android")]
        let mut import_ahb: *mut android::AHardwareBuffer = core::ptr::null_mut();
        #[cfg(target_os = "android")]
        let mut dedicated_image: sys::VkImage = core::ptr::null_mut();
        let mut export_handle_types: u32 = 0;
        let mut exportable = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT => {
                let imp = &*(node as *const sys::VkImportMemoryHostPointerInfoEXT);
                if imp.handleType == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT {
                    import_host = Some(imp.pHostPointer);
                }
            }
            sys::VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR => {
                let imp = &*(node as *const sys::VkImportMemoryFdInfoKHR);
                if imp.fd >= 0 {
                    import_fd = Some(imp.fd);
                    import_fd_handle_type = imp.handleType;
                }
            }
            #[cfg(target_os = "android")]
            sys::VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID => {
                let imp = &*(node as *const android::VkImportAndroidHardwareBufferInfoANDROID);
                import_ahb = imp.buffer;
            }
            #[cfg(target_os = "android")]
            sys::VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO => {
                let ded = &*(node as *const sys::VkMemoryDedicatedAllocateInfo);
                dedicated_image = ded.image;
            }
            sys::VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO => {
                let exp = &*(node as *const sys::VkExportMemoryAllocateInfo);
                export_handle_types |= exp.handleTypes;
                if exp.handleTypes != 0 {
                    exportable = true;
                }
            }
            _ => {}
        });
        let _ = export_handle_types;
        #[cfg(target_os = "android")]
        let mem_ahb_opt = if !import_ahb.is_null() {
            match android::import_ahb_memory(import_ahb, info.allocationSize as usize) {
                Some(m) => Some(m),
                None => return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE,
            }
        } else if (export_handle_types
            & sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
            != 0
        {
            let (w, h, layers, fmt, usage) = if !dedicated_image.is_null() {
                let ih = GenHandle::from_raw_handle(dedicated_image);
                let imgs = dev.pools.images.lock().unwrap();
                imgs.get(ih.slot(), ih.generation())
                    .map(|img| {
                        (
                            img.width,
                            img.height,
                            img.array_layers,
                            img.format,
                            android::ahb_usage_from_vk_image_usage(0, img.usage),
                        )
                    })
                    .unwrap_or((0, 0, 1, sys::VK_FORMAT_UNDEFINED, 0))
            } else {
                (0, 0, 1, sys::VK_FORMAT_UNDEFINED, 0)
            };
            match android::allocate_exportable_ahb_memory(
                w,
                h,
                layers,
                fmt,
                usage,
                info.allocationSize as usize,
            ) {
                Some(m) => Some(m),
                None => return sys::VK_ERROR_OUT_OF_DEVICE_MEMORY,
            }
        } else {
            None
        };
        #[cfg(not(target_os = "android"))]
        let mem_ahb_opt: Option<DeviceMemoryState> = None;

        let mut mem = if let Some(m) = mem_ahb_opt {
            m
        } else if let Some(ptr) = import_host {
            match DeviceMemoryState::import_host(info.allocationSize as usize, ptr) {
                Some(m) => m,
                None => return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE,
            }
        } else if let Some(fd) = import_fd {
            match DeviceMemoryState::import_fd(info.allocationSize as usize, fd) {
                Some(mut m) => {
                    if import_fd_handle_type
                        == sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                    {
                        m.is_uncached_external = true;
                    }
                    m
                }
                None => {
                    emit_device_memory_report(
                        dev,
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
                        0,
                        info.allocationSize,
                        sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                        0,
                        0,
                    );
                    return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
                }
            }
        } else if exportable {
            match DeviceMemoryState::allocate_exportable(info.allocationSize as usize) {
                Some(m) => m,
                None => {
                    emit_device_memory_report(
                        dev,
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
                        0,
                        info.allocationSize,
                        sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                        0,
                        0,
                    );
                    return sys::VK_ERROR_OUT_OF_DEVICE_MEMORY;
                }
            }
        } else {
            match DeviceMemoryState::allocate(info.allocationSize as usize) {
                Some(m) => m,
                None => {
                    emit_device_memory_report(
                        dev,
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATION_FAILED_EXT,
                        0,
                        info.allocationSize,
                        sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                        0,
                        0,
                    );
                    return sys::VK_ERROR_OUT_OF_DEVICE_MEMORY;
                }
            }
        };
        if mem.memory_object_id == 0 {
            mem.memory_object_id = dev
                .pools
                .next_memory_object_id
                .fetch_add(1, Ordering::Relaxed);
        }
        let mem_id = mem.memory_object_id;
        let mem_ptr = mem.ptr as u64;
        let mem_size = mem.size as u64;
        let was_imported = mem.imported;
        let mut guard = dev.pools.memories.lock().unwrap();
        let (slot, gen) = match guard.try_insert(mem) {
            Ok(pair) => pair,
            Err(mut rejected) => {
                // Per Vulkan spec, if vkAllocateMemory fails, ownership of an imported FD
                // remains with the caller — clear `fd` before drop so we do not double-close it.
                if was_imported && import_fd.is_some() {
                    rejected.fd = None;
                }
                drop(rejected);
                stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
                stats::log_anomaly("pool", "memories pool exhausted!");
                return sys::VK_ERROR_TOO_MANY_OBJECTS;
            }
        };
        drop(guard);
        let raw_h = GenHandle::pack(HandleKind::DeviceMemory, slot, gen).0;
        *p_memory = GenHandle(raw_h).into_raw_handle();
        emit_device_memory_report(
            dev,
            if was_imported {
                sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_IMPORT_EXT
            } else {
                sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_ALLOCATE_EXT
            },
            mem_id,
            mem_size,
            sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
            raw_h,
            0,
        );
        emit_address_binding_report(
            dev,
            mem_ptr,
            mem_size,
            sys::VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT,
            sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
            raw_h,
        );
        sys::VK_SUCCESS
    }

    unsafe fn get_memory_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkMemoryGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        if device.is_null() || p_get_fd_info.is_null() || p_fd.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_get_fd_info;
        let h = GenHandle::from_raw_handle(info.memory);
        let guard = dev.pools.memories.lock().unwrap();
        let Some(mem) = guard.get(h.slot(), h.generation()) else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        match mem.export_fd(info.handleType) {
            Some(fd) => {
                *p_fd = fd;
                sys::VK_SUCCESS
            }
            None => sys::VK_ERROR_TOO_MANY_OBJECTS,
        }
    }

    unsafe fn get_memory_fd_properties_khr(
        _device: sys::VkDevice,
        _handle_type: sys::VkExternalMemoryHandleTypeFlagBits,
        fd: core::ffi::c_int,
        p_memory_fd_properties: *mut sys::VkMemoryFdPropertiesKHR,
    ) -> sys::VkResult {
        if fd < 0 || p_memory_fd_properties.is_null() {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        (*p_memory_fd_properties).memoryTypeBits = 1;
        sys::VK_SUCCESS
    }

    unsafe fn get_memory_host_pointer_properties_ext(
        _device: sys::VkDevice,
        handle_type: sys::VkExternalMemoryHandleTypeFlagBits,
        p_host_pointer: *const c_void,
        p_memory_host_pointer_properties: *mut sys::VkMemoryHostPointerPropertiesEXT,
    ) -> sys::VkResult {
        if handle_type != sys::VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
            || p_host_pointer.is_null()
            || p_memory_host_pointer_properties.is_null()
        {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }
        (*p_memory_host_pointer_properties).memoryTypeBits = 1;
        sys::VK_SUCCESS
    }

    unsafe fn get_image_drm_format_modifier_properties_ext(
        _device: sys::VkDevice,
        _image: sys::VkImage,
        p_properties: *mut sys::VkImageDrmFormatModifierPropertiesEXT,
    ) -> sys::VkResult {
        if p_properties.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        (*p_properties).drmFormatModifier = 0; // DRM_FORMAT_MOD_LINEAR
        sys::VK_SUCCESS
    }

    unsafe fn free_memory(
        device: sys::VkDevice,
        memory: sys::VkDeviceMemory,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || memory.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(memory);
        if h.matches_kind(HandleKind::DeviceMemory) {
            let removed = dev
                .pools
                .memories
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            if let Some(mem) = removed {
                let mem_id = mem.memory_object_id;
                let mem_ptr = mem.ptr as u64;
                let mem_size = mem.size as u64;
                let was_imported = mem.imported;
                if mem.is_uncached_external {
                    // Prevent VA-reuse ABA hazard if the kernel remaps a new dma-buf at this address.
                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                }
                dev.cp_shared.graphics_arena.bump_track_epoch();
                drop(mem);
                emit_address_binding_report(
                    dev,
                    mem_ptr,
                    mem_size,
                    sys::VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT,
                    sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                    h.0,
                );
                emit_device_memory_report(
                    dev,
                    if was_imported {
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_UNIMPORT_EXT
                    } else {
                        sys::VK_DEVICE_MEMORY_REPORT_EVENT_TYPE_FREE_EXT
                    },
                    mem_id,
                    mem_size,
                    sys::VK_OBJECT_TYPE_DEVICE_MEMORY,
                    h.0,
                    0,
                );
            }
        }
    }

    unsafe fn map_memory(
        device: sys::VkDevice,
        memory: sys::VkDeviceMemory,
        offset: sys::VkDeviceSize,
        _size: sys::VkDeviceSize,
        _flags: sys::VkMemoryMapFlags,
        pp_data: *mut *mut c_void,
    ) -> sys::VkResult {
        if device.is_null() || memory.is_null() || pp_data.is_null() {
            return sys::VK_ERROR_MEMORY_MAP_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(memory);
        let mut guard = dev.pools.memories.lock().unwrap();
        let Some(mem) = guard.get_mut(h.slot(), h.generation()) else {
            return sys::VK_ERROR_MEMORY_MAP_FAILED;
        };
        if (offset as usize) > mem.size {
            return sys::VK_ERROR_MEMORY_MAP_FAILED;
        }
        mem.mapped = true;
        *pp_data = mem.ptr.add(offset as usize) as *mut c_void;
        sys::VK_SUCCESS
    }

    unsafe fn unmap_memory(device: sys::VkDevice, memory: sys::VkDeviceMemory) {
        if device.is_null() || memory.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(memory);
        let mut guard = dev.pools.memories.lock().unwrap();
        if let Some(mem) = guard.get_mut(h.slot(), h.generation()) {
            mem.mapped = false;
            if mem.is_uncached_external {
                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            }
        }
    }

    unsafe fn map_memory2(
        device: sys::VkDevice,
        p_memory_map_info: *const sys::VkMemoryMapInfo,
        pp_data: *mut *mut c_void,
    ) -> sys::VkResult {
        if p_memory_map_info.is_null() {
            return sys::VK_ERROR_MEMORY_MAP_FAILED;
        }
        let info = &*p_memory_map_info;
        Self::map_memory(device, info.memory, info.offset, info.size, info.flags, pp_data)
    }

    unsafe fn unmap_memory2(
        device: sys::VkDevice,
        p_memory_unmap_info: *const sys::VkMemoryUnmapInfo,
    ) -> sys::VkResult {
        if p_memory_unmap_info.is_null() {
            return sys::VK_SUCCESS;
        }
        let info = &*p_memory_unmap_info;
        Self::unmap_memory(device, info.memory);
        sys::VK_SUCCESS
    }

    unsafe fn get_device_group_peer_memory_features(
        _device: sys::VkDevice,
        _heap_index: u32,
        _local_device_index: u32,
        _remote_device_index: u32,
        p_peer_memory_features: *mut sys::VkPeerMemoryFeatureFlags,
    ) {
        if !p_peer_memory_features.is_null() {
            *p_peer_memory_features = sys::VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT
                | sys::VK_PEER_MEMORY_FEATURE_COPY_DST_BIT
                | sys::VK_PEER_MEMORY_FEATURE_GENERIC_SRC_BIT
                | sys::VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT;
        }
    }

    unsafe fn cmd_set_device_mask(_command_buffer: sys::VkCommandBuffer, _device_mask: u32) {}

    unsafe fn get_physical_device_calibrateable_time_domains_khr(
        _physical_device: sys::VkPhysicalDevice,
        p_time_domain_count: *mut u32,
        p_time_domains: *mut sys::VkTimeDomainKHR,
    ) -> sys::VkResult {
        const DOMAINS: [sys::VkTimeDomainKHR; 3] = [
            sys::VK_TIME_DOMAIN_DEVICE_KHR,
            sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR,
            sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR,
        ];
        if p_time_domain_count.is_null() {
            return sys::VK_SUCCESS;
        }
        if p_time_domains.is_null() {
            *p_time_domain_count = DOMAINS.len() as u32;
            return sys::VK_SUCCESS;
        }
        let cap = *p_time_domain_count as usize;
        let n = cap.min(DOMAINS.len());
        for i in 0..n {
            *p_time_domains.add(i) = DOMAINS[i];
        }
        *p_time_domain_count = n as u32;
        if cap < DOMAINS.len() {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn get_calibrated_timestamps_khr(
        device: sys::VkDevice,
        timestamp_count: u32,
        p_timestamp_infos: *const sys::VkCalibratedTimestampInfoKHR,
        p_timestamps: *mut u64,
        p_max_deviation: *mut u64,
    ) -> sys::VkResult {
        if device.is_null() || p_timestamp_infos.is_null() || p_timestamps.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        #[inline]
        unsafe fn clock_ns(clk: libc::clockid_t) -> u64 {
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            libc::clock_gettime(clk, &mut ts);
            (ts.tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(ts.tv_nsec as u64)
        }
        let t_start = clock_ns(libc::CLOCK_MONOTONIC_RAW);
        for i in 0..timestamp_count as usize {
            let info = &*p_timestamp_infos.add(i);
            let val = match info.timeDomain {
                sys::VK_TIME_DOMAIN_DEVICE_KHR => {
                    dev.cp_shared.clock_origin.elapsed().as_nanos() as u64
                }
                sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR => clock_ns(libc::CLOCK_MONOTONIC),
                sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR => clock_ns(libc::CLOCK_MONOTONIC_RAW),
                _ => dev.cp_shared.clock_origin.elapsed().as_nanos() as u64,
            };
            *p_timestamps.add(i) = val;
        }
        let t_end = clock_ns(libc::CLOCK_MONOTONIC_RAW);
        if !p_max_deviation.is_null() {
            *p_max_deviation = t_end.saturating_sub(t_start);
        }
        sys::VK_SUCCESS
    }

    unsafe fn flush_mapped_memory_ranges(
        device: sys::VkDevice,
        memory_range_count: u32,
        p_memory_ranges: *const sys::VkMappedMemoryRange,
    ) -> sys::VkResult {
        core::sync::atomic::fence(Ordering::SeqCst);
        if !device.is_null() && !p_memory_ranges.is_null() && memory_range_count > 0 {
            let dev = &*(device as *const VrooomDevice);
            let mems = dev.pools.memories.lock().unwrap();
            let ranges = core::slice::from_raw_parts(p_memory_ranges, memory_range_count as usize);
            if ranges.iter().any(|r| {
                let h = GenHandle::from_raw_handle(r.memory);
                mems.get(h.slot(), h.generation())
                    .is_some_and(|m| m.is_uncached_external)
            }) {
                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            }
        }
        sys::VK_SUCCESS
    }

    unsafe fn invalidate_mapped_memory_ranges(
        device: sys::VkDevice,
        memory_range_count: u32,
        p_memory_ranges: *const sys::VkMappedMemoryRange,
    ) -> sys::VkResult {
        core::sync::atomic::fence(Ordering::SeqCst);
        if !device.is_null() && !p_memory_ranges.is_null() && memory_range_count > 0 {
            let dev = &*(device as *const VrooomDevice);
            let mems = dev.pools.memories.lock().unwrap();
            let ranges = core::slice::from_raw_parts(p_memory_ranges, memory_range_count as usize);
            if ranges.iter().any(|r| {
                let h = GenHandle::from_raw_handle(r.memory);
                mems.get(h.slot(), h.generation())
                    .is_some_and(|m| m.is_uncached_external)
            }) {
                vrooom_jit::SharedCachePool::invalidate_textures_if_init();
            }
        }
        sys::VK_SUCCESS
    }

    // ------------------------------------------------------------------------
    // Buffers
    // ------------------------------------------------------------------------

    unsafe fn create_buffer(
        device: sys::VkDevice,
        p_create_info: *const sys::VkBufferCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_buffer: *mut sys::VkBuffer,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_buffer.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let mut usage = info.usage;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO {
                let u2 = &*(node as *const sys::VkBufferUsageFlags2CreateInfo);
                usage = u2.usage as u32;
            }
        });
        let mut guard = dev.pools.buffers.lock().unwrap();
        let Some((slot, gen)) = guard.insert(BufferState {
            size: info.size,
            usage,
            bound_ptr: core::ptr::null_mut(),
            bound_size: 0,
            protected: (info.flags & sys::VK_BUFFER_CREATE_PROTECTED_BIT) != 0,
        }) else {
            stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
            stats::log_anomaly("pool", "buffers pool exhausted!");
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_buffer = GenHandle::pack(HandleKind::Buffer, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_buffer(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || buffer.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(buffer);
        if h.matches_kind(HandleKind::Buffer) {
            let removed = dev
                .pools
                .buffers
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            dev.pools.buffer_epoch.fetch_add(1, Ordering::Release);
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
            if let Some(b) = removed {
                if !b.bound_ptr.is_null() && b.bound_size > 0 {
                    emit_address_binding_report(
                        dev,
                        b.bound_ptr as u64,
                        b.bound_size,
                        sys::VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT,
                        sys::VK_OBJECT_TYPE_BUFFER,
                        h.0,
                    );
                }
            }
        }
    }

    unsafe fn get_buffer_memory_requirements(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        p_memory_requirements: *mut sys::VkMemoryRequirements,
    ) {
        if device.is_null() || buffer.is_null() || p_memory_requirements.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(buffer);
        let guard = dev.pools.buffers.lock().unwrap();
        let (size, protected) = guard
            .get(h.slot(), h.generation())
            .map(|b| (b.size, b.protected))
            .unwrap_or((0, false));
        let aligned = (size.max(64) + 63) & !63;
        *p_memory_requirements = sys::VkMemoryRequirements {
            size: aligned,
            alignment: 64,
            memoryTypeBits: if protected { 2 } else { 1 },
        };
    }

    unsafe fn get_buffer_memory_requirements2(
        device: sys::VkDevice,
        p_info: *const sys::VkBufferMemoryRequirementsInfo2,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        Self::get_buffer_memory_requirements(
            device,
            (*p_info).buffer,
            &mut (*p_memory_requirements).memoryRequirements,
        );
    }

    unsafe fn get_device_buffer_memory_requirements(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceBufferMemoryRequirements,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        if p_info.is_null() || p_memory_requirements.is_null() || (*p_info).pCreateInfo.is_null() {
            return;
        }
        let ci = &*(*p_info).pCreateInfo;
        let aligned = (ci.size.max(64) + 63) & !63;
        let protected = (ci.flags & sys::VK_BUFFER_CREATE_PROTECTED_BIT) != 0;
        (*p_memory_requirements).memoryRequirements = sys::VkMemoryRequirements {
            size: aligned,
            alignment: 64,
            memoryTypeBits: if protected { 2 } else { 1 },
        };
    }

    unsafe fn bind_buffer_memory(
        device: sys::VkDevice,
        buffer: sys::VkBuffer,
        memory: sys::VkDeviceMemory,
        memory_offset: sys::VkDeviceSize,
    ) -> sys::VkResult {
        if device.is_null() || buffer.is_null() || memory.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mem_h = GenHandle::from_raw_handle(memory);
        let (mem_ptr, mem_size) = {
            let mems = dev.pools.memories.lock().unwrap();
            let Some(m) = mems.get(mem_h.slot(), mem_h.generation()) else {
                return sys::VK_ERROR_INITIALIZATION_FAILED;
            };
            (m.ptr, m.size as u64)
        };
        let buf_h = GenHandle::from_raw_handle(buffer);
        let mut bufs = dev.pools.buffers.lock().unwrap();
        let Some(buf) = bufs.get_mut(buf_h.slot(), buf_h.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        if memory_offset > mem_size {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        buf.bound_ptr = mem_ptr.add(memory_offset as usize);
        buf.bound_size = buf.size.min(mem_size - memory_offset);
        let b_addr = buf.bound_ptr as u64;
        let b_sz = buf.bound_size;
        drop(bufs);
        dev.pools.buffer_epoch.fetch_add(1, Ordering::Release);
        if b_sz > 0 {
            emit_address_binding_report(
                dev,
                b_addr,
                b_sz,
                sys::VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT,
                sys::VK_OBJECT_TYPE_BUFFER,
                buf_h.0,
            );
        }
        sys::VK_SUCCESS
    }

    unsafe fn bind_buffer_memory2(
        device: sys::VkDevice,
        bind_info_count: u32,
        p_bind_infos: *const sys::VkBindBufferMemoryInfo,
    ) -> sys::VkResult {
        if p_bind_infos.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut first_err = sys::VK_SUCCESS;
        for i in 0..bind_info_count as usize {
            let info = &*p_bind_infos.add(i);
            let mut status_ptr: *mut sys::VkResult = core::ptr::null_mut();
            walk_pnext(info.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS {
                    let st = &*(node as *const sys::VkBindMemoryStatus);
                    status_ptr = st.pResult;
                }
            });
            let res = Self::bind_buffer_memory(device, info.buffer, info.memory, info.memoryOffset);
            if !status_ptr.is_null() {
                *status_ptr = res;
            }
            if res != sys::VK_SUCCESS && first_err == sys::VK_SUCCESS {
                first_err = res;
            }
        }
        first_err
    }

    // ------------------------------------------------------------------------
    // Images, ImageViews, RenderPasses & Framebuffers (Milestone 2)
    // ------------------------------------------------------------------------

    unsafe fn create_image(
        device: sys::VkDevice,
        p_create_info: *const sys::VkImageCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_image: *mut sys::VkImage,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_image.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let comp_res = check_image_compression_control(info.pNext);
        if comp_res != sys::VK_SUCCESS {
            return comp_res;
        }
        let mut eff_info = *info;
        let mut ext_fmt = 0u64;
        let mut native_buf: Option<android::VkNativeBufferANDROID> = None;
        let mut drm_explicit: Option<(u64, Vec<sys::VkSubresourceLayout>)> = None;
        let mut drm_modifier_unsupported = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID => {
                let ef = &*(node as *const android::VkExternalFormatANDROID);
                if ef.external_format != 0 {
                    ext_fmt = ef.external_format;
                    if eff_info.format == sys::VK_FORMAT_UNDEFINED {
                        eff_info.format =
                            android::external_format_to_internal_vk_format(ef.external_format);
                    }
                }
            }
            android::VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID => {
                native_buf = Some(*(node as *const android::VkNativeBufferANDROID));
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT => {
                let ei = &*(node as *const sys::VkImageDrmFormatModifierExplicitCreateInfoEXT);
                if ei.drmFormatModifier != 0 {
                    drm_modifier_unsupported = true;
                } else if ei.drmFormatModifierPlaneCount > 0 && !ei.pPlaneLayouts.is_null() {
                    let n = (ei.drmFormatModifierPlaneCount as usize).min(4);
                    let slice = core::slice::from_raw_parts(ei.pPlaneLayouts, n);
                    drm_explicit = Some((ei.drmFormatModifier, slice.to_vec()));
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT => {
                let li = &*(node as *const sys::VkImageDrmFormatModifierListCreateInfoEXT);
                if li.drmFormatModifierCount > 0 && !li.pDrmFormatModifiers.is_null() {
                    let mods = core::slice::from_raw_parts(
                        li.pDrmFormatModifiers,
                        li.drmFormatModifierCount as usize,
                    );
                    if !mods.contains(&0) {
                        drm_modifier_unsupported = true;
                    }
                }
            }
            _ => {}
        });
        if drm_modifier_unsupported {
            return sys::VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
        }
        let mut img = ImageState::new(&eff_info);
        img.external_format = ext_fmt;
        if let Some((_mod0, layouts)) = drm_explicit {
            apply_drm_modifier_explicit_layout(&mut img, &layouts);
        }
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR {
                let f2 = &*(node as *const sys::VkImageCreateFlags2CreateInfoKHR);
                img.protected = (f2.flags & (sys::VK_IMAGE_CREATE_PROTECTED_BIT as u64)) != 0;
            }
        });
        if let Some(nb) = native_buf {
            if nb.stride > 0 && img.plane_count <= 1 {
                let stride_bytes = (nb.stride as u32).saturating_mul(img.bpp.max(1));
                img.mip_strides[0] = stride_bytes;
                let sz = (stride_bytes as u64).saturating_mul(img.height as u64);
                img.alloc_size = img.alloc_size.max(sz);
                img.layer_stride = img.alloc_size;
            }
            if !nb.handle.is_null() {
                if let Some(mem) =
                    android::import_native_buffer_handle(nb.handle, img.alloc_size as usize)
                {
                    let ptr = mem.ptr;
                    let sz = mem.size as u64;
                    let uncached_ext = mem.is_uncached_external;
                    let mut mguard = dev.pools.memories.lock().unwrap();
                    if let Some((mslot, mgen)) = mguard.insert(mem) {
                        let mh = GenHandle::pack(HandleKind::DeviceMemory, mslot, mgen);
                        img.native_buffer_mem = Some(mh);
                        img.bound_mem = Some(mh);
                        img.bound_ptr = ptr;
                        img.bound_size = sz;
                        img.is_uncached_external = uncached_ext;
                    }
                }
            }
        }
        let mut guard = dev.pools.images.lock().unwrap();
        let Some((slot, gen)) = guard.insert(img) else {
            stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
            stats::log_anomaly("pool", "images pool exhausted!");
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_image = GenHandle::pack(HandleKind::Image, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_image(
        device: sys::VkDevice,
        image: sys::VkImage,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || image.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image);
        if h.matches_kind(HandleKind::Image) {
            let removed = dev
                .pools
                .images
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
            if let Some(img) = removed {
                if img.is_uncached_external {
                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                }
                dev.cp_shared.graphics_arena.bump_track_epoch();
                if let Some(mh) = img.native_buffer_mem {
                    let _ = dev
                        .pools
                        .memories
                        .lock()
                        .unwrap()
                        .remove(mh.slot(), mh.generation());
                }
                if !img.bound_ptr.is_null() && img.bound_size > 0 {
                    emit_address_binding_report(
                        dev,
                        img.bound_ptr as u64,
                        img.bound_size,
                        sys::VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT,
                        sys::VK_OBJECT_TYPE_IMAGE,
                        h.0,
                    );
                }
            }
        }
    }

    unsafe fn get_image_memory_requirements(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_memory_requirements: *mut sys::VkMemoryRequirements,
    ) {
        if device.is_null() || image.is_null() || p_memory_requirements.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image);
        let guard = dev.pools.images.lock().unwrap();
        let (size, protected) = guard
            .get(h.slot(), h.generation())
            .map(|img| (img.alloc_size, img.protected))
            .unwrap_or((0, false));
        let aligned = (size.max(64) + 63) & !63;
        *p_memory_requirements = sys::VkMemoryRequirements {
            size: aligned,
            alignment: 64,
            memoryTypeBits: if protected { 2 } else { 1 },
        };
    }

    unsafe fn get_image_memory_requirements2(
        device: sys::VkDevice,
        p_info: *const sys::VkImageMemoryRequirementsInfo2,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        if p_info.is_null() || p_memory_requirements.is_null() {
            return;
        }
        let info = &*p_info;
        let mut plane_aspect = 0u32;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO {
                let pi = &*(node as *const sys::VkImagePlaneMemoryRequirementsInfo);
                plane_aspect = pi.planeAspect;
            }
        });
        if plane_aspect != 0 && !device.is_null() && !info.image.is_null() {
            let dev = &*(device as *const VrooomDevice);
            let h = GenHandle::from_raw_handle(info.image);
            let guard = dev.pools.images.lock().unwrap();
            if let Some(img) = guard.get(h.slot(), h.generation()) {
                if img.plane_count > 1 {
                    if let Some(pl) = ImageState::plane_index_from_aspect(plane_aspect) {
                        if pl < img.plane_count as usize {
                            let sz = (img.plane_alloc_sizes[pl].max(64) + 63) & !63;
                            (*p_memory_requirements).memoryRequirements = sys::VkMemoryRequirements {
                                size: sz,
                                alignment: 64,
                                memoryTypeBits: if img.protected { 2 } else { 1 },
                            };
                            return;
                        }
                    }
                }
            }
        }
        Self::get_image_memory_requirements(
            device,
            info.image,
            &mut (*p_memory_requirements).memoryRequirements,
        );
    }

    unsafe fn get_device_image_memory_requirements(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceImageMemoryRequirements,
        p_memory_requirements: *mut sys::VkMemoryRequirements2,
    ) {
        if p_info.is_null() || p_memory_requirements.is_null() || (*p_info).pCreateInfo.is_null() {
            return;
        }
        let info = &*(*p_info).pCreateInfo;
        let mut eff_info = *info;
        let mut ext_fmt = 0u64;
        let mut native_buf: Option<android::VkNativeBufferANDROID> = None;
        let mut drm_explicit: Option<(u64, Vec<sys::VkSubresourceLayout>)> = None;
        let mut drm_modifier_unsupported = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID => {
                let ef = &*(node as *const android::VkExternalFormatANDROID);
                if ef.external_format != 0 {
                    ext_fmt = ef.external_format;
                    if eff_info.format == sys::VK_FORMAT_UNDEFINED {
                        eff_info.format =
                            android::external_format_to_internal_vk_format(ef.external_format);
                    }
                }
            }
            android::VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID => {
                native_buf = Some(*(node as *const android::VkNativeBufferANDROID));
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT => {
                let ei = &*(node as *const sys::VkImageDrmFormatModifierExplicitCreateInfoEXT);
                if ei.drmFormatModifier != 0 {
                    drm_modifier_unsupported = true;
                } else if ei.drmFormatModifierPlaneCount > 0 && !ei.pPlaneLayouts.is_null() {
                    let n = (ei.drmFormatModifierPlaneCount as usize).min(4);
                    let slice = core::slice::from_raw_parts(ei.pPlaneLayouts, n);
                    drm_explicit = Some((ei.drmFormatModifier, slice.to_vec()));
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT => {
                let li = &*(node as *const sys::VkImageDrmFormatModifierListCreateInfoEXT);
                if li.drmFormatModifierCount > 0 && !li.pDrmFormatModifiers.is_null() {
                    let mods = core::slice::from_raw_parts(
                        li.pDrmFormatModifiers,
                        li.drmFormatModifierCount as usize,
                    );
                    if !mods.contains(&0) {
                        drm_modifier_unsupported = true;
                    }
                }
            }
            _ => {}
        });
        if drm_modifier_unsupported {
            (*p_memory_requirements).memoryRequirements = sys::VkMemoryRequirements::default();
            return;
        }
        let mut img = ImageState::new(&eff_info);
        img.external_format = ext_fmt;
        if let Some((_mod0, layouts)) = drm_explicit {
            apply_drm_modifier_explicit_layout(&mut img, &layouts);
        }
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR {
                let f2 = &*(node as *const sys::VkImageCreateFlags2CreateInfoKHR);
                img.protected = (f2.flags & (sys::VK_IMAGE_CREATE_PROTECTED_BIT as u64)) != 0;
            }
        });
        if let Some(nb) = native_buf {
            if nb.stride > 0 && img.plane_count <= 1 {
                let stride_bytes = (nb.stride as u32).saturating_mul(img.bpp.max(1));
                img.mip_strides[0] = stride_bytes;
                let sz = (stride_bytes as u64).saturating_mul(img.height as u64);
                img.alloc_size = img.alloc_size.max(sz);
                img.layer_stride = img.alloc_size;
            }
        }
        let raw_size = if img.plane_count > 1 {
            if let Some(pl) = ImageState::plane_index_from_aspect((*p_info).planeAspect) {
                if pl < img.plane_count as usize {
                    img.plane_alloc_sizes[pl]
                } else {
                    img.alloc_size
                }
            } else {
                img.alloc_size
            }
        } else {
            img.alloc_size
        };
        let aligned = (raw_size.max(64) + 63) & !63;
        (*p_memory_requirements).memoryRequirements = sys::VkMemoryRequirements {
            size: aligned,
            alignment: 64,
            memoryTypeBits: if img.protected { 2 } else { 1 },
        };
    }

    unsafe fn get_device_image_sparse_memory_requirements(
        _device: sys::VkDevice,
        _p_info: *const sys::VkDeviceImageMemoryRequirements,
        p_sparse_memory_requirement_count: *mut u32,
        _p_sparse_memory_requirements: *mut sys::VkSparseImageMemoryRequirements2,
    ) {
        if !p_sparse_memory_requirement_count.is_null() {
            *p_sparse_memory_requirement_count = 0;
        }
    }

    unsafe fn get_image_subresource_layout(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_subresource: *const sys::VkImageSubresource,
        p_layout: *mut sys::VkSubresourceLayout,
    ) {
        if device.is_null() || image.is_null() || p_layout.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image);
        let guard = dev.pools.images.lock().unwrap();
        if let Some(img) = guard.get(h.slot(), h.generation()) {
            let (mip, layer, aspect) = if !p_subresource.is_null() {
                let sr = &*p_subresource;
                (sr.mipLevel, sr.arrayLayer, sr.aspectMask)
            } else {
                (0, 0, 0)
            };
            *p_layout = img.subresource_layout_for(mip, layer, aspect);
        }
    }

    unsafe fn get_image_subresource_layout2(
        device: sys::VkDevice,
        image: sys::VkImage,
        p_subresource: *const sys::VkImageSubresource2,
        p_layout: *mut sys::VkSubresourceLayout2,
    ) {
        if device.is_null() || image.is_null() || p_layout.is_null() {
            return;
        }
        let sub_ptr = if p_subresource.is_null() {
            core::ptr::null()
        } else {
            &(*p_subresource).imageSubresource as *const sys::VkImageSubresource
        };
        Self::get_image_subresource_layout(
            device,
            image,
            sub_ptr,
            &mut (*p_layout).subresourceLayout,
        );
        let subres_sz = (*p_layout).subresourceLayout.size;
        walk_pnext_mut((*p_layout).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SUBRESOURCE_HOST_MEMCPY_SIZE {
                let sz = &mut *(node as *mut sys::VkSubresourceHostMemcpySize);
                sz.size = subres_sz;
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT {
                let ic = &mut *(node as *mut sys::VkImageCompressionPropertiesEXT);
                ic.imageCompressionFlags = sys::VK_IMAGE_COMPRESSION_DISABLED_EXT;
                ic.imageCompressionFixedRateFlags = sys::VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
            }
        });
    }

    unsafe fn get_device_image_subresource_layout(
        _device: sys::VkDevice,
        p_info: *const sys::VkDeviceImageSubresourceInfo,
        p_layout: *mut sys::VkSubresourceLayout2,
    ) {
        if p_info.is_null() || p_layout.is_null() || (*p_info).pCreateInfo.is_null() {
            return;
        }
        let info = &*(*p_info).pCreateInfo;
        let mut eff_info = *info;
        let mut ext_fmt = 0u64;
        let mut native_buf: Option<android::VkNativeBufferANDROID> = None;
        let mut drm_explicit: Option<(u64, Vec<sys::VkSubresourceLayout>)> = None;
        let mut drm_modifier_unsupported = false;
        walk_pnext(info.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID => {
                let ef = &*(node as *const android::VkExternalFormatANDROID);
                if ef.external_format != 0 {
                    ext_fmt = ef.external_format;
                    if eff_info.format == sys::VK_FORMAT_UNDEFINED {
                        eff_info.format =
                            android::external_format_to_internal_vk_format(ef.external_format);
                    }
                }
            }
            android::VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID => {
                native_buf = Some(*(node as *const android::VkNativeBufferANDROID));
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT => {
                let ei = &*(node as *const sys::VkImageDrmFormatModifierExplicitCreateInfoEXT);
                if ei.drmFormatModifier != 0 {
                    drm_modifier_unsupported = true;
                } else if ei.drmFormatModifierPlaneCount > 0 && !ei.pPlaneLayouts.is_null() {
                    let n = (ei.drmFormatModifierPlaneCount as usize).min(4);
                    let slice = core::slice::from_raw_parts(ei.pPlaneLayouts, n);
                    drm_explicit = Some((ei.drmFormatModifier, slice.to_vec()));
                }
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT => {
                let li = &*(node as *const sys::VkImageDrmFormatModifierListCreateInfoEXT);
                if li.drmFormatModifierCount > 0 && !li.pDrmFormatModifiers.is_null() {
                    let mods = core::slice::from_raw_parts(
                        li.pDrmFormatModifiers,
                        li.drmFormatModifierCount as usize,
                    );
                    if !mods.contains(&0) {
                        drm_modifier_unsupported = true;
                    }
                }
            }
            _ => {}
        });
        if drm_modifier_unsupported {
            (*p_layout).subresourceLayout = sys::VkSubresourceLayout::default();
            return;
        }
        let mut img = ImageState::new(&eff_info);
        img.external_format = ext_fmt;
        if let Some((_mod0, layouts)) = drm_explicit {
            apply_drm_modifier_explicit_layout(&mut img, &layouts);
        }
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR {
                let f2 = &*(node as *const sys::VkImageCreateFlags2CreateInfoKHR);
                img.protected = (f2.flags & (sys::VK_IMAGE_CREATE_PROTECTED_BIT as u64)) != 0;
            }
        });
        if let Some(nb) = native_buf {
            if nb.stride > 0 && img.plane_count <= 1 {
                let stride_bytes = (nb.stride as u32).saturating_mul(img.bpp.max(1));
                img.mip_strides[0] = stride_bytes;
                let sz = (stride_bytes as u64).saturating_mul(img.height as u64);
                img.alloc_size = img.alloc_size.max(sz);
                img.layer_stride = img.alloc_size;
            }
        }
        let (mip, layer, aspect) = if !(*p_info).pSubresource.is_null() {
            let sr = &(*(*p_info).pSubresource).imageSubresource;
            (sr.mipLevel, sr.arrayLayer, sr.aspectMask)
        } else {
            (0, 0, 0)
        };
        let layout = img.subresource_layout_for(mip, layer, aspect);
        let subres_sz = layout.size;
        (*p_layout).subresourceLayout = layout;
        walk_pnext_mut((*p_layout).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SUBRESOURCE_HOST_MEMCPY_SIZE {
                let sz = &mut *(node as *mut sys::VkSubresourceHostMemcpySize);
                sz.size = subres_sz;
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_IMAGE_COMPRESSION_PROPERTIES_EXT {
                let ic = &mut *(node as *mut sys::VkImageCompressionPropertiesEXT);
                ic.imageCompressionFlags = sys::VK_IMAGE_COMPRESSION_DISABLED_EXT;
                ic.imageCompressionFixedRateFlags = sys::VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;
            }
        });
    }

    unsafe fn get_rendering_area_granularity(
        _device: sys::VkDevice,
        _p_rendering_area_info: *const sys::VkRenderingAreaInfo,
        p_granularity: *mut sys::VkExtent2D,
    ) {
        if !p_granularity.is_null() {
            *p_granularity = sys::VkExtent2D {
                width: 1,
                height: 1,
            };
        }
    }

    unsafe fn copy_memory_to_image(
        device: sys::VkDevice,
        p_copy_memory_to_image_info: *const sys::VkCopyMemoryToImageInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_copy_memory_to_image_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_copy_memory_to_image_info;
        let dst_h = GenHandle::from_raw_handle(info.dstImage);
        let img_opt = {
            let imgs = dev.pools.images.lock().unwrap();
            imgs.get(dst_h.slot(), dst_h.generation()).copied()
        };
        let Some(img) = img_opt else {
            return sys::VK_SUCCESS;
        };
        if img.bound_ptr.is_null() || info.pRegions.is_null() {
            return sys::VK_SUCCESS;
        }
        let is_memcpy = (info.flags & sys::VK_HOST_IMAGE_COPY_MEMCPY_BIT) != 0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            if r.pHostPointer.is_null() {
                continue;
            }
            let base_layer = r.imageSubresource.baseArrayLayer;
            let layer_count =
                if r.imageSubresource.layerCount == sys::VK_REMAINING_ARRAY_LAYERS as u32 {
                    img.array_layers.saturating_sub(base_layer)
                } else {
                    r.imageSubresource.layerCount
                };
            if is_memcpy {
                let mip = r
                    .imageSubresource
                    .mipLevel
                    .min(img.mip_levels.saturating_sub(1));
                let subres_bytes = img
                    .subresource_layout_for(mip, base_layer, r.imageSubresource.aspectMask)
                    .size;
                for l in 0..layer_count {
                    let layer = base_layer.saturating_add(l);
                    if layer >= img.array_layers {
                        break;
                    }
                    let dst_off = img.subresource_offset(mip, layer);
                    if dst_off.saturating_add(subres_bytes) <= img.bound_size {
                        core::ptr::copy_nonoverlapping(
                            (r.pHostPointer as *const u8)
                                .add((l as u64 * subres_bytes) as usize),
                            img.bound_ptr.add(dst_off as usize),
                            subres_bytes as usize,
                        );
                    }
                }
            } else {
                let host_buf = BufferState {
                    size: 1u64 << 40,
                    usage: 0,
                    bound_ptr: r.pHostPointer as *mut u8,
                    bound_size: 1u64 << 40,
                    protected: false,
                };
                let p = CmdCopyBufferToImagePayload {
                    src_buffer: 0,
                    dst_image: dst_h.0,
                    buffer_offset: 0,
                    buffer_row_length: r.memoryRowLength,
                    buffer_image_height: r.memoryImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: base_layer,
                    layer_count,
                    aspect_mask: r.imageSubresource.aspectMask,
                };
                graphics::copy_buffer_to_image(&host_buf, &img, &p);
            }
        }
        if img.is_uncached_external {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        }
        sys::VK_SUCCESS
    }

    unsafe fn copy_image_to_memory(
        device: sys::VkDevice,
        p_copy_image_to_memory_info: *const sys::VkCopyImageToMemoryInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_copy_image_to_memory_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_copy_image_to_memory_info;
        let src_h = GenHandle::from_raw_handle(info.srcImage);
        let img_opt = {
            let imgs = dev.pools.images.lock().unwrap();
            imgs.get(src_h.slot(), src_h.generation()).copied()
        };
        let Some(img) = img_opt else {
            return sys::VK_SUCCESS;
        };
        if img.bound_ptr.is_null() || info.pRegions.is_null() {
            return sys::VK_SUCCESS;
        }
        let is_memcpy = (info.flags & sys::VK_HOST_IMAGE_COPY_MEMCPY_BIT) != 0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            if r.pHostPointer.is_null() {
                continue;
            }
            let base_layer = r.imageSubresource.baseArrayLayer;
            let layer_count =
                if r.imageSubresource.layerCount == sys::VK_REMAINING_ARRAY_LAYERS as u32 {
                    img.array_layers.saturating_sub(base_layer)
                } else {
                    r.imageSubresource.layerCount
                };
            if is_memcpy {
                let mip = r
                    .imageSubresource
                    .mipLevel
                    .min(img.mip_levels.saturating_sub(1));
                let subres_bytes = img
                    .subresource_layout_for(mip, base_layer, r.imageSubresource.aspectMask)
                    .size;
                for l in 0..layer_count {
                    let layer = base_layer.saturating_add(l);
                    if layer >= img.array_layers {
                        break;
                    }
                    let src_off = img.subresource_offset(mip, layer);
                    if src_off.saturating_add(subres_bytes) <= img.bound_size {
                        core::ptr::copy_nonoverlapping(
                            img.bound_ptr.add(src_off as usize),
                            (r.pHostPointer as *mut u8).add((l as u64 * subres_bytes) as usize),
                            subres_bytes as usize,
                        );
                    }
                }
            } else {
                let host_buf = BufferState {
                    size: 1u64 << 40,
                    usage: 0,
                    bound_ptr: r.pHostPointer as *mut u8,
                    bound_size: 1u64 << 40,
                    protected: false,
                };
                let p = CmdCopyImageToBufferPayload {
                    src_image: src_h.0,
                    dst_buffer: 0,
                    buffer_offset: 0,
                    buffer_row_length: r.memoryRowLength,
                    buffer_image_height: r.memoryImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: base_layer,
                    layer_count,
                    aspect_mask: r.imageSubresource.aspectMask,
                };
                graphics::copy_image_to_buffer(&img, &host_buf, &p);
            }
        }
        sys::VK_SUCCESS
    }

    unsafe fn copy_image_to_image(
        device: sys::VkDevice,
        p_copy_image_to_image_info: *const sys::VkCopyImageToImageInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_copy_image_to_image_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_copy_image_to_image_info;
        let src_h = GenHandle::from_raw_handle(info.srcImage);
        let dst_h = GenHandle::from_raw_handle(info.dstImage);
        let (src_opt, dst_opt) = {
            let imgs = dev.pools.images.lock().unwrap();
            (
                imgs.get(src_h.slot(), src_h.generation()).copied(),
                imgs.get(dst_h.slot(), dst_h.generation()).copied(),
            )
        };
        let (Some(src_img), Some(dst_img)) = (src_opt, dst_opt) else {
            return sys::VK_SUCCESS;
        };
        if info.pRegions.is_null() {
            return sys::VK_SUCCESS;
        }
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let src_layers =
                if r.srcSubresource.layerCount == sys::VK_REMAINING_ARRAY_LAYERS as u32 {
                    src_img
                        .array_layers
                        .saturating_sub(r.srcSubresource.baseArrayLayer)
                } else {
                    r.srcSubresource.layerCount
                };
            let dst_layers =
                if r.dstSubresource.layerCount == sys::VK_REMAINING_ARRAY_LAYERS as u32 {
                    dst_img
                        .array_layers
                        .saturating_sub(r.dstSubresource.baseArrayLayer)
                } else {
                    r.dstSubresource.layerCount
                };
            let p = CmdCopyImagePayload {
                src_image: src_h.0,
                dst_image: dst_h.0,
                src_mip_level: r.srcSubresource.mipLevel,
                src_base_layer: r.srcSubresource.baseArrayLayer,
                dst_mip_level: r.dstSubresource.mipLevel,
                dst_base_layer: r.dstSubresource.baseArrayLayer,
                layer_count: src_layers,
                dst_layer_count: dst_layers,
                src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                extent: [r.extent.width, r.extent.height, r.extent.depth],
                src_aspect_mask: r.srcSubresource.aspectMask as u16,
                dst_aspect_mask: r.dstSubresource.aspectMask as u16,
            };
            graphics::copy_image(&src_img, &dst_img, &p);
        }
        if dst_img.is_uncached_external {
            vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        }
        sys::VK_SUCCESS
    }

    unsafe fn transition_image_layout(
        _device: sys::VkDevice,
        _transition_count: u32,
        _p_transitions: *const sys::VkHostImageLayoutTransitionInfo,
    ) -> sys::VkResult {
        // VROOOM images use a single linear host-coherent layout for all Vulkan image layouts.
        sys::VK_SUCCESS
    }

    unsafe fn bind_image_memory(
        device: sys::VkDevice,
        image: sys::VkImage,
        memory: sys::VkDeviceMemory,
        memory_offset: sys::VkDeviceSize,
    ) -> sys::VkResult {
        if device.is_null() || image.is_null() || memory.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mem_h = GenHandle::from_raw_handle(memory);
        let (
            mem_ptr,
            mem_size,
            ahb_planes,
            ahb_plane_count,
            ahb_stride_pixels,
            mem_uncached_ext,
        ) = {
            let mems = dev.pools.memories.lock().unwrap();
            let Some(m) = mems.get(mem_h.slot(), mem_h.generation()) else {
                return sys::VK_ERROR_INITIALIZATION_FAILED;
            };
            (
                m.ptr,
                m.size as u64,
                m.ahb_planes,
                m.ahb_plane_count,
                m.ahb_stride_pixels,
                m.is_uncached_external,
            )
        };
        let img_h = GenHandle::from_raw_handle(image);
        let mut imgs = dev.pools.images.lock().unwrap();
        let Some(img) = imgs.get_mut(img_h.slot(), img_h.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        if memory_offset > mem_size {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        img.bound_ptr = mem_ptr.add(memory_offset as usize);
        img.bound_size = img.alloc_size.min(mem_size - memory_offset);
        img.bound_mem = Some(mem_h);
        img.is_uncached_external = mem_uncached_ext;
        if ahb_plane_count > 0 && memory_offset == 0 {
            let cnt = (ahb_plane_count as usize).min(3);
            img.plane_count = cnt as u8;
            for p in 0..cnt {
                let (_, ph) = img.plane_dims(p);
                let plane_bytes = (ahb_planes[p].row_stride as u64)
                    .saturating_mul(ph.max(1) as u64)
                    .max(img.plane_alloc_sizes[p])
                    .min(mem_size);
                img.plane_ptrs[p] = ahb_planes[p].ptr;
                img.plane_strides[p] = ahb_planes[p].row_stride;
                img.plane_pixel_strides[p] = ahb_planes[p].pixel_stride.max(1);
                img.plane_sizes[p] = plane_bytes;
            }
            if ahb_planes[0].row_stride > 0 {
                img.mip_strides[0] = ahb_planes[0].row_stride;
            }
        } else if ahb_stride_pixels > 0 && img.plane_count <= 1 && memory_offset == 0 {
            let stride_bytes = ahb_stride_pixels.saturating_mul(img.bpp.max(1));
            img.mip_strides[0] = stride_bytes;
            let sz = (stride_bytes as u64).saturating_mul(img.height as u64);
            img.alloc_size = img.alloc_size.max(sz);
            img.layer_stride = img.alloc_size;
            img.bound_size = img.alloc_size.min(mem_size);
        } else if img.plane_count > 1 && !img.is_disjoint {
            for p in 0..img.plane_count as usize {
                let off = img.plane_offsets[p];
                if off <= img.bound_size {
                    img.plane_ptrs[p] = img.bound_ptr.add(off as usize);
                    img.plane_sizes[p] = img.plane_alloc_sizes[p].min(img.bound_size - off);
                }
            }
        }
        let i_addr = img.bound_ptr as u64;
        dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
        let i_sz = img.bound_size;
        drop(imgs);
        if i_sz > 0 {
            emit_address_binding_report(
                dev,
                i_addr,
                i_sz,
                sys::VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT,
                sys::VK_OBJECT_TYPE_IMAGE,
                img_h.0,
            );
        }
        sys::VK_SUCCESS
    }

    unsafe fn bind_image_memory2(
        device: sys::VkDevice,
        bind_info_count: u32,
        p_bind_infos: *const sys::VkBindImageMemoryInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_bind_infos.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut first_err = sys::VK_SUCCESS;
        for i in 0..bind_info_count as usize {
            let info = &*p_bind_infos.add(i);
            let mut plane_aspect = 0u32;
            let mut native_buf: Option<android::VkNativeBufferANDROID> = None;
            let mut swapchain_bind: Option<(sys::VkSwapchainKHR, u32)> = None;
            let mut status_ptr: *mut sys::VkResult = core::ptr::null_mut();
            walk_pnext(info.pNext, |node| match (*node).sType {
                sys::VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO => {
                    let pi = &*(node as *const sys::VkBindImagePlaneMemoryInfo);
                    plane_aspect = pi.planeAspect;
                }
                sys::VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR => {
                    let si = &*(node as *const sys::VkBindImageMemorySwapchainInfoKHR);
                    swapchain_bind = Some((si.swapchain, si.imageIndex));
                }
                android::VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID => {
                    native_buf = Some(*(node as *const android::VkNativeBufferANDROID));
                }
                sys::VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS => {
                    let st = &*(node as *const sys::VkBindMemoryStatus);
                    status_ptr = st.pResult;
                }
                _ => {}
            });
            let set_status = |res: sys::VkResult, first_err: &mut sys::VkResult| {
                if !status_ptr.is_null() {
                    *status_ptr = res;
                }
                if res != sys::VK_SUCCESS && *first_err == sys::VK_SUCCESS {
                    *first_err = res;
                }
            };
            if let Some((sc_raw, sc_idx)) = swapchain_bind {
                if info.image.is_null() || sc_raw.is_null() {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                }
                let sc_h = GenHandle::from_raw_handle(sc_raw);
                let sc_img_h = {
                    let scs = dev.pools.swapchains.lock().unwrap();
                    scs.get(sc_h.slot(), sc_h.generation()).and_then(|sc| {
                        let idx = sc_idx as usize;
                        (idx < sc.image_count).then_some(sc.image_handles[idx])
                    })
                };
                let Some(src_h) = sc_img_h else {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                };
                let dst_h = GenHandle::from_raw_handle(info.image);
                let mut imgs = dev.pools.images.lock().unwrap();
                let src_state = imgs.get(src_h.slot(), src_h.generation()).copied();
                if let (Some(src), Some(dst)) =
                    (src_state, imgs.get_mut(dst_h.slot(), dst_h.generation()))
                {
                    dst.bound_ptr = src.bound_ptr;
                    dst.bound_size = src.bound_size;
                    dst.mip_strides[0] = src.mip_strides[0];
                    dst.layer_stride = src.layer_stride;
                    dst.alloc_size = src.alloc_size;
                    dst.plane_ptrs = src.plane_ptrs;
                    dst.plane_sizes = src.plane_sizes;
                    dst.plane_strides = src.plane_strides;
                    dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                    set_status(sys::VK_SUCCESS, &mut first_err);
                } else {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                }
                continue;
            }
            if let Some(nb) = native_buf {
                if !info.image.is_null() && !nb.handle.is_null() {
                    let img_h = GenHandle::from_raw_handle(info.image);
                    let alloc_sz = {
                        let mut imgs = dev.pools.images.lock().unwrap();
                        if let Some(im) = imgs.get_mut(img_h.slot(), img_h.generation()) {
                            if nb.stride > 0 && im.plane_count <= 1 {
                                let stride_bytes = (nb.stride as u32).saturating_mul(im.bpp.max(1));
                                im.mip_strides[0] = stride_bytes;
                                let sz = (stride_bytes as u64).saturating_mul(im.height as u64);
                                im.alloc_size = im.alloc_size.max(sz);
                                im.layer_stride = im.alloc_size;
                            }
                            im.alloc_size as usize
                        } else {
                            crate::device::os_page_size()
                        }
                    };
                    if let Some(mem) = android::import_native_buffer_handle(nb.handle, alloc_sz) {
                        let ptr = mem.ptr;
                        let sz = mem.size as u64;
                        let uncached_ext = mem.is_uncached_external;
                        let mut mguard = dev.pools.memories.lock().unwrap();
                        if let Some((mslot, mgen)) = mguard.insert(mem) {
                            let new_mh = GenHandle::pack(HandleKind::DeviceMemory, mslot, mgen);
                            let mut imgs = dev.pools.images.lock().unwrap();
                            if let Some(img) = imgs.get_mut(img_h.slot(), img_h.generation()) {
                                if let Some(old_mh) = img.native_buffer_mem.replace(new_mh) {
                                    vrooom_jit::SharedCachePool::invalidate_textures_if_init();
                                    let _ = mguard.remove(old_mh.slot(), old_mh.generation());
                                }
                                img.bound_ptr = ptr;
                                img.bound_size = sz;
                                img.bound_mem = Some(new_mh);
                                img.is_uncached_external = uncached_ext;
                                dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                            }
                        }
                    }
                    set_status(sys::VK_SUCCESS, &mut first_err);
                    continue;
                }
            }
            if let Some(pl) = ImageState::plane_index_from_aspect(plane_aspect) {
                if info.image.is_null() || info.memory.is_null() {
                    set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                    continue;
                }
                let is_multiplane = {
                    let img_h = GenHandle::from_raw_handle(info.image);
                    let imgs = dev.pools.images.lock().unwrap();
                    imgs.get(img_h.slot(), img_h.generation())
                        .is_some_and(|im| im.plane_count > 1)
                };
                if is_multiplane {
                    let mem_h = GenHandle::from_raw_handle(info.memory);
                    let (mem_ptr, mem_size) = {
                        let mems = dev.pools.memories.lock().unwrap();
                        let Some(m) = mems.get(mem_h.slot(), mem_h.generation()) else {
                            set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                            continue;
                        };
                        (m.ptr, m.size as u64)
                    };
                    if info.memoryOffset > mem_size {
                        set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                        continue;
                    }
                    let img_h = GenHandle::from_raw_handle(info.image);
                    let mut imgs = dev.pools.images.lock().unwrap();
                    let Some(img) = imgs.get_mut(img_h.slot(), img_h.generation()) else {
                        set_status(sys::VK_ERROR_INITIALIZATION_FAILED, &mut first_err);
                        continue;
                    };
                    if pl < img.plane_count as usize {
                        let p_ptr = mem_ptr.add(info.memoryOffset as usize);
                        let p_sz = img.plane_alloc_sizes[pl].min(mem_size - info.memoryOffset);
                        img.plane_ptrs[pl] = p_ptr;
                        img.plane_sizes[pl] = p_sz;
                        if pl == 0 {
                            img.bound_ptr = p_ptr;
                            img.bound_size = p_sz;
                        }
                        dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
                    }
                    set_status(sys::VK_SUCCESS, &mut first_err);
                    continue;
                }
            }
            let res = Self::bind_image_memory(device, info.image, info.memory, info.memoryOffset);
            set_status(res, &mut first_err);
        }
        first_err
    }

    unsafe fn create_image_view(
        device: sys::VkDevice,
        p_create_info: *const sys::VkImageViewCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_view: *mut sys::VkImageView,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_view.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let sr = info.subresourceRange;
        let image_h = GenHandle::from_raw_handle(info.image);
        let mut view_state = ImageViewState {
            image: image_h,
            format: info.format,
            view_type: info.viewType,
            base_mip: sr.baseMipLevel,
            mip_count: sr.levelCount,
            base_layer: sr.baseArrayLayer,
            layer_count: sr.layerCount,
            aspect_mask: sr.aspectMask,
            swizzle: [
                if info.components.r == sys::VK_COMPONENT_SWIZZLE_R {
                    0
                } else {
                    info.components.r as u8
                },
                if info.components.g == sys::VK_COMPONENT_SWIZZLE_G {
                    0
                } else {
                    info.components.g as u8
                },
                if info.components.b == sys::VK_COMPONENT_SWIZZLE_B {
                    0
                } else {
                    info.components.b as u8
                },
                if info.components.a == sys::VK_COMPONENT_SWIZZLE_A {
                    0
                } else {
                    info.components.a as u8
                },
            ],
            cached_desc_binding: None,
        };
        {
            let imgs = dev.pools.images.lock().unwrap();
            if let Some(img) = imgs.get(image_h.slot(), image_h.generation()) {
                let is_bound = !img.bound_ptr.is_null()
                    || (img.plane_count > 1 && !img.plane_ptrs[0].is_null());
                if is_bound {
                    view_state.cached_desc_binding = Some(img.to_descriptor_binding(&view_state));
                }
            }
        }
        let mut guard = dev.pools.image_views.lock().unwrap();
        let Some((slot, gen)) = guard.insert(view_state) else {
            stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
            stats::log_anomaly("pool", "image_views pool exhausted!");
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_view = GenHandle::pack(HandleKind::ImageView, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_image_view(
        device: sys::VkDevice,
        image_view: sys::VkImageView,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || image_view.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(image_view);
        if h.matches_kind(HandleKind::ImageView) {
            dev.pools
                .image_views
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
        }
    }

    unsafe fn create_buffer_view(
        device: sys::VkDevice,
        p_create_info: *const sys::VkBufferViewCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_view: *mut sys::VkBufferView,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_view.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let bpp = format_info(info.format)
            .map(|f| f.block_size.max(1) as u32)
            .unwrap_or(4);
        let buf_h = GenHandle::from_raw_handle(info.buffer);
        let mut bv_state = BufferViewState {
            buffer: buf_h,
            format: info.format,
            offset: info.offset,
            range: info.range,
            bpp,
            cached_desc_binding: None,
        };
        {
            let bufs = dev.pools.buffers.lock().unwrap();
            if let Some(buf) = bufs.get(buf_h.slot(), buf_h.generation()) {
                if !buf.bound_ptr.is_null() {
                    bv_state.cached_desc_binding = Some(bv_state.to_descriptor_binding(buf));
                }
            }
        }
        let mut guard = dev.pools.buffer_views.lock().unwrap();
        let Some((slot, gen)) = guard.insert(bv_state) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_view = GenHandle::pack(HandleKind::BufferView, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_buffer_view(
        device: sys::VkDevice,
        buffer_view: sys::VkBufferView,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || buffer_view.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(buffer_view);
        if h.matches_kind(HandleKind::BufferView) {
            dev.pools
                .buffer_views
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
        }
    }

    unsafe fn get_buffer_device_address(
        device: sys::VkDevice,
        p_info: *const sys::VkBufferDeviceAddressInfo,
    ) -> sys::VkDeviceAddress {
        if device.is_null() || p_info.is_null() {
            return 0;
        }
        let dev = &*(device as *const VrooomDevice);
        let buf_h = GenHandle::from_raw_handle((*p_info).buffer);
        let bufs = dev.pools.buffers.lock().unwrap();
        bufs.get(buf_h.slot(), buf_h.generation())
            .map(|b| b.bound_ptr as u64)
            .unwrap_or(0)
    }

    unsafe fn create_render_pass(
        device: sys::VkDevice,
        p_create_info: *const sys::VkRenderPassCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_render_pass: *mut sys::VkRenderPass,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_render_pass.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let att_count = if info.pAttachments.is_null() {
            0
        } else {
            info.attachmentCount as usize
        };
        let mut rp = RenderPassState {
            attachment_count: att_count,
            attachment_load_ops: vec![sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE; att_count],
            attachment_store_ops: vec![sys::VK_ATTACHMENT_STORE_OP_STORE; att_count],
            attachment_stencil_load_ops: vec![sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE; att_count],
            attachment_stencil_store_ops: vec![sys::VK_ATTACHMENT_STORE_OP_STORE; att_count],
            attachment_is_depth_stencil: vec![false; att_count],
            attachment_used: vec![false; att_count],
            subpass_count: 0,
            subpasses: Vec::new(),
        };
        for i in 0..att_count {
            let att = &*info.pAttachments.add(i);
            rp.attachment_load_ops[i] = att.loadOp;
            rp.attachment_store_ops[i] = att.storeOp;
            rp.attachment_stencil_load_ops[i] = att.stencilLoadOp;
            rp.attachment_stencil_store_ops[i] = att.stencilStoreOp;
            rp.attachment_is_depth_stencil[i] = format_info(att.format)
                .map(|f| f.is_depth || f.is_stencil)
                .unwrap_or(false);
        }
        if info.subpassCount > 0 && !info.pSubpasses.is_null() {
            let sp_n = info.subpassCount as usize;
            rp.subpass_count = sp_n;
            rp.subpasses.resize(sp_n, SubpassState::default());
            for si in 0..sp_n {
                let sp = &*info.pSubpasses.add(si);
                let mut sp_state = SubpassState::default();
                if !sp.pColorAttachments.is_null() {
                    let n = (sp.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                    sp_state.color_count = n;
                    for loc in 0..n {
                        let cref = &*sp.pColorAttachments.add(loc);
                        if cref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                            && (cref.attachment as usize) < att_count
                        {
                            sp_state.color_attachment_indices[loc] = cref.attachment;
                        }
                        if !sp.pResolveAttachments.is_null() {
                            let rref = &*sp.pResolveAttachments.add(loc);
                            if rref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                                && (rref.attachment as usize) < att_count
                            {
                                sp_state.resolve_attachment_indices[loc] = rref.attachment;
                            }
                        }
                    }
                }
                if !sp.pInputAttachments.is_null() {
                    let n = (sp.inputAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                    sp_state.input_count = n;
                    for loc in 0..n {
                        let iref = &*sp.pInputAttachments.add(loc);
                        if iref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                            && (iref.attachment as usize) < att_count
                        {
                            sp_state.input_attachment_indices[loc] = iref.attachment;
                        }
                    }
                }
                if !sp.pDepthStencilAttachment.is_null() {
                    let dref = &*sp.pDepthStencilAttachment;
                    if dref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                        && (dref.attachment as usize) < att_count
                    {
                        sp_state.depth_attachment_index = Some(dref.attachment);
                    }
                }
                rp.subpasses[si] = sp_state;
            }
            walk_pnext(info.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO {
                    let mv = &*(node as *const sys::VkRenderPassMultiviewCreateInfo);
                    if !mv.pViewMasks.is_null() {
                        let n = (mv.subpassCount as usize).min(rp.subpass_count);
                        for si in 0..n {
                            rp.subpasses[si].view_mask = *mv.pViewMasks.add(si);
                        }
                    }
                }
            });
        } else {
            rp.subpass_count = 1;
            let mut sp0 = SubpassState::default();
            for i in 0..att_count {
                if rp.attachment_is_depth_stencil[i] && sp0.depth_attachment_index.is_none() {
                    sp0.depth_attachment_index = Some(i as u32);
                } else if !rp.attachment_is_depth_stencil[i]
                    && sp0.color_count < MAX_COLOR_ATTACHMENTS
                {
                    sp0.color_attachment_indices[sp0.color_count] = i as u32;
                    sp0.color_count += 1;
                }
            }
            rp.subpasses.push(sp0);
        }
        rp.recompute_used_attachments();
        let dev = &*(device as *const VrooomDevice);
        let mut guard = dev.pools.render_passes.lock().unwrap();
        let Some((slot, gen)) = guard.insert(Arc::new(rp)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_render_pass = GenHandle::pack(HandleKind::RenderPass, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn create_render_pass2(
        device: sys::VkDevice,
        p_create_info: *const sys::VkRenderPassCreateInfo2,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_render_pass: *mut sys::VkRenderPass,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_render_pass.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let att_count = if info.pAttachments.is_null() {
            0
        } else {
            info.attachmentCount as usize
        };
        let mut rp = RenderPassState {
            attachment_count: att_count,
            attachment_load_ops: vec![sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE; att_count],
            attachment_store_ops: vec![sys::VK_ATTACHMENT_STORE_OP_STORE; att_count],
            attachment_stencil_load_ops: vec![sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE; att_count],
            attachment_stencil_store_ops: vec![sys::VK_ATTACHMENT_STORE_OP_STORE; att_count],
            attachment_is_depth_stencil: vec![false; att_count],
            attachment_used: vec![false; att_count],
            subpass_count: 0,
            subpasses: Vec::new(),
        };
        for i in 0..att_count {
            let att = &*info.pAttachments.add(i);
            rp.attachment_load_ops[i] = att.loadOp;
            rp.attachment_store_ops[i] = att.storeOp;
            rp.attachment_stencil_load_ops[i] = att.stencilLoadOp;
            rp.attachment_stencil_store_ops[i] = att.stencilStoreOp;
            rp.attachment_is_depth_stencil[i] = format_info(att.format)
                .map(|f| f.is_depth || f.is_stencil)
                .unwrap_or(false);
        }
        if info.subpassCount > 0 && !info.pSubpasses.is_null() {
            let sp_n = info.subpassCount as usize;
            rp.subpass_count = sp_n;
            rp.subpasses.resize(sp_n, SubpassState::default());
            for si in 0..sp_n {
                let sp = &*info.pSubpasses.add(si);
                let mut sp_state = SubpassState::default();
                sp_state.view_mask = sp.viewMask;
                if !sp.pColorAttachments.is_null() {
                    let n = (sp.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                    sp_state.color_count = n;
                    for loc in 0..n {
                        let cref = &*sp.pColorAttachments.add(loc);
                        if cref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                            && (cref.attachment as usize) < att_count
                        {
                            sp_state.color_attachment_indices[loc] = cref.attachment;
                        }
                        if !sp.pResolveAttachments.is_null() {
                            let rref = &*sp.pResolveAttachments.add(loc);
                            if rref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                                && (rref.attachment as usize) < att_count
                            {
                                sp_state.resolve_attachment_indices[loc] = rref.attachment;
                            }
                        }
                    }
                }
                if !sp.pInputAttachments.is_null() {
                    let n = (sp.inputAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                    sp_state.input_count = n;
                    for loc in 0..n {
                        let iref = &*sp.pInputAttachments.add(loc);
                        if iref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                            && (iref.attachment as usize) < att_count
                        {
                            sp_state.input_attachment_indices[loc] = iref.attachment;
                        }
                    }
                }
                if !sp.pDepthStencilAttachment.is_null() {
                    let dref = &*sp.pDepthStencilAttachment;
                    if dref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                        && (dref.attachment as usize) < att_count
                    {
                        sp_state.depth_attachment_index = Some(dref.attachment);
                    }
                }
                walk_pnext(sp.pNext, |node| {
                    if (*node).sType
                        == sys::VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE
                    {
                        let dsr =
                            &*(node as *const sys::VkSubpassDescriptionDepthStencilResolve);
                        if !dsr.pDepthStencilResolveAttachment.is_null() {
                            let rref = &*dsr.pDepthStencilResolveAttachment;
                            if rref.attachment != sys::VK_ATTACHMENT_UNUSED as u32
                                && (rref.attachment as usize) < att_count
                            {
                                sp_state.depth_resolve_attachment_index = Some(rref.attachment);
                                sp_state.depth_resolve_mode = dsr.depthResolveMode;
                                sp_state.stencil_resolve_mode = dsr.stencilResolveMode;
                            }
                        }
                    }
                });
                rp.subpasses[si] = sp_state;
            }
        } else {
            rp.subpass_count = 1;
            let mut sp0 = SubpassState::default();
            for i in 0..att_count {
                if rp.attachment_is_depth_stencil[i] && sp0.depth_attachment_index.is_none() {
                    sp0.depth_attachment_index = Some(i as u32);
                } else if !rp.attachment_is_depth_stencil[i]
                    && sp0.color_count < MAX_COLOR_ATTACHMENTS
                {
                    sp0.color_attachment_indices[sp0.color_count] = i as u32;
                    sp0.color_count += 1;
                }
            }
            rp.subpasses.push(sp0);
        }
        rp.recompute_used_attachments();
        let dev = &*(device as *const VrooomDevice);
        let mut guard = dev.pools.render_passes.lock().unwrap();
        let Some((slot, gen)) = guard.insert(Arc::new(rp)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_render_pass = GenHandle::pack(HandleKind::RenderPass, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn get_render_area_granularity(
        _device: sys::VkDevice,
        _render_pass: sys::VkRenderPass,
        p_granularity: *mut sys::VkExtent2D,
    ) {
        if !p_granularity.is_null() {
            *p_granularity = sys::VkExtent2D {
                width: 1,
                height: 1,
            };
        }
    }

    unsafe fn destroy_render_pass(
        device: sys::VkDevice,
        render_pass: sys::VkRenderPass,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || render_pass.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(render_pass);
        if h.matches_kind(HandleKind::RenderPass) {
            dev.pools
                .render_passes
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn create_framebuffer(
        device: sys::VkDevice,
        p_create_info: *const sys::VkFramebufferCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_framebuffer: *mut sys::VkFramebuffer,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_framebuffer.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        if info.width > MAX_FB_DIM || info.height > MAX_FB_DIM {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        let mut attachments = Vec::new();
        let mut attachment_count = 0usize;
        let is_imageless = (info.flags & sys::VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0;
        if is_imageless {
            walk_pnext(info.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO {
                    let faci = &*(node as *const sys::VkFramebufferAttachmentsCreateInfo);
                    attachment_count = faci.attachmentImageInfoCount as usize;
                }
            });
            attachments.resize(attachment_count, GenHandle::NULL);
        } else if !info.pAttachments.is_null() {
            attachment_count = info.attachmentCount as usize;
            attachments.reserve_exact(attachment_count);
            for i in 0..attachment_count {
                attachments.push(GenHandle::from_raw_handle(*info.pAttachments.add(i)));
            }
        }
        let mut guard = dev.pools.framebuffers.lock().unwrap();
        let Some((slot, gen)) = guard.insert(Arc::new(FramebufferState {
            width: info.width,
            height: info.height,
            layers: info.layers.max(1),
            attachment_count,
            attachments,
        })) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_framebuffer = GenHandle::pack(HandleKind::Framebuffer, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_framebuffer(
        device: sys::VkDevice,
        framebuffer: sys::VkFramebuffer,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || framebuffer.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(framebuffer);
        if h.matches_kind(HandleKind::Framebuffer) {
            dev.pools
                .framebuffers
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    // ------------------------------------------------------------------------
    // Shader Modules, Descriptors & Compute / Graphics Pipelines (Cranelift JIT!)
    // ------------------------------------------------------------------------

    unsafe fn create_shader_module(
        device: sys::VkDevice,
        p_create_info: *const sys::VkShaderModuleCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_shader_module: *mut sys::VkShaderModule,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_shader_module.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        if info.pCode.is_null() || info.codeSize < 20 || (info.codeSize % 4) != 0 {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let word_count = info.codeSize / 4;
        let words = core::slice::from_raw_parts(info.pCode, word_count).to_vec();
        if SpirvModuleView::parse(&words).is_err() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut guard = dev.pools.shader_modules.lock().unwrap();
        let Some((slot, gen)) = guard.insert(ShaderModuleState::new(words)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_shader_module = GenHandle::pack(HandleKind::ShaderModule, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_shader_module(
        device: sys::VkDevice,
        shader_module: sys::VkShaderModule,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || shader_module.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(shader_module);
        if h.matches_kind(HandleKind::ShaderModule) {
            dev.pools
                .shader_modules
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn create_sampler(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSamplerCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_sampler: *mut sys::VkSampler,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_sampler.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let mut custom_border = [0u32; 4];
        let mut ycbcr_enable = 0u8;
        let mut ycbcr_model = 0u8;
        let mut ycbcr_range = 0u8;
        let mut ycbcr_x_chroma_offset = 0u8;
        let mut ycbcr_y_chroma_offset = 0u8;
        let mut ycbcr_chroma_filter = 0u8;
        let mut ycbcr_force_explicit = 0u8;
        let mut ycbcr_components = [0u8; 4];
        walk_pnext(ci.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT {
                let cb = &*(node as *const sys::VkSamplerCustomBorderColorCreateInfoEXT);
                custom_border = cb.customBorderColor.uint32;
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO {
                let yi = &*(node as *const sys::VkSamplerYcbcrConversionInfo);
                if !yi.conversion.is_null() {
                    let conv = &*(yi.conversion as *const sys::VkSamplerYcbcrConversionCreateInfo);
                    ycbcr_enable = 1;
                    ycbcr_model = conv.ycbcrModel as u8;
                    ycbcr_range = conv.ycbcrRange as u8;
                    ycbcr_x_chroma_offset = conv.xChromaOffset as u8;
                    ycbcr_y_chroma_offset = conv.yChromaOffset as u8;
                    ycbcr_chroma_filter = conv.chromaFilter as u8;
                    ycbcr_force_explicit = u8::from(conv.forceExplicitReconstruction != 0);
                    ycbcr_components = [
                        conv.components.r as u8,
                        conv.components.g as u8,
                        conv.components.b as u8,
                        conv.components.a as u8,
                    ];
                }
            }
        });
        let state = SamplerState(DescriptorSamplerBinding {
            mag_filter: ci.magFilter as u32,
            min_filter: ci.minFilter as u32,
            mipmap_mode: ci.mipmapMode as u32,
            address_u: ci.addressModeU as u32,
            address_v: ci.addressModeV as u32,
            address_w: ci.addressModeW as u32,
            border_color: ci.borderColor as u32,
            unnormalized: u32::from(ci.unnormalizedCoordinates != 0),
            compare_enable: u32::from(ci.compareEnable != 0),
            compare_op: ci.compareOp as u32,
            mip_lod_bias: ci.mipLodBias,
            min_lod: ci.minLod,
            max_lod: ci.maxLod,
            anisotropy_enable: u32::from(ci.anisotropyEnable != 0),
            max_anisotropy: ci.maxAnisotropy.clamp(1.0, 16.0),
            ycbcr_enable,
            ycbcr_model,
            ycbcr_range,
            ycbcr_x_chroma_offset,
            ycbcr_y_chroma_offset,
            ycbcr_chroma_filter,
            ycbcr_force_explicit,
            _ycbcr_pad: 0,
            ycbcr_components,
            custom_border,
        });
        let mut guard = dev.pools.samplers.lock().unwrap();
        let Some((slot, gen)) = guard.insert(state) else {
            return sys::VK_ERROR_TOO_MANY_OBJECTS;
        };
        *p_sampler = GenHandle::pack(HandleKind::Sampler, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_sampler(
        device: sys::VkDevice,
        sampler: sys::VkSampler,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || sampler.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(sampler);
        if h.matches_kind(HandleKind::Sampler) {
            dev.pools
                .samplers
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
        }
    }

    unsafe fn create_descriptor_set_layout(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorSetLayoutCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_set_layout: *mut sys::VkDescriptorSetLayout,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_set_layout.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let dsl_id = dev.pools.next_dsl_id.fetch_add(1, Ordering::Relaxed);
        let mut state = DescriptorSetLayoutState {
            id: dsl_id,
            binding_count: info.bindingCount,
            ..Default::default()
        };
        let mut binding_flags_ptr: *const sys::VkDescriptorBindingFlags = core::ptr::null();
        let mut binding_flags_cnt: usize = 0;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO
            {
                let bf = &*(node as *const sys::VkDescriptorSetLayoutBindingFlagsCreateInfo);
                if !bf.pBindingFlags.is_null() && bf.bindingCount > 0 {
                    binding_flags_ptr = bf.pBindingFlags;
                    binding_flags_cnt = bf.bindingCount as usize;
                }
            }
        });

        let mut dyn_list: Vec<u32> = Vec::new();
        if !info.pBindings.is_null() && info.bindingCount > 0 {
            let mut sorted_bindings: Vec<(
                sys::VkDescriptorSetLayoutBinding,
                sys::VkDescriptorBindingFlags,
            )> = Vec::with_capacity(info.bindingCount as usize);
            for i in 0..info.bindingCount as usize {
                let b = *info.pBindings.add(i);
                let fl = if i < binding_flags_cnt {
                    *binding_flags_ptr.add(i)
                } else {
                    0
                };
                sorted_bindings.push((b, fl));
            }
            sorted_bindings.sort_by_key(|(b, _)| b.binding);

            let mut used_mask: u16 = 0;
            let mut needs_remap = false;
            let mut total_slots_u64: u64 = 0;
            let mut has_var_binding = false;
            for &(b, fl) in &sorted_bindings {
                let is_inline = b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                let is_var = (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
                if is_var {
                    has_var_binding = true;
                }
                let slot_count = if is_inline {
                    if b.descriptorCount > 0 || is_var {
                        1u32
                    } else {
                        0u32
                    }
                } else {
                    b.descriptorCount
                };
                total_slots_u64 = total_slots_u64.saturating_add(slot_count as u64);
                if slot_count == 0 {
                    continue;
                }
                if !needs_remap {
                    if (b.binding as u64).saturating_add(slot_count as u64)
                        > MAX_BINDINGS_PER_SET as u64
                    {
                        needs_remap = true;
                    } else {
                        for e in 0..slot_count {
                            let bit = 1u16 << (b.binding + e);
                            if (used_mask & bit) != 0 {
                                needs_remap = true;
                                break;
                            }
                            used_mask |= bit;
                        }
                    }
                }
            }

            let use_ext = total_slots_u64 > MAX_BINDINGS_PER_SET as u64
                || sorted_bindings.len() > MAX_BINDINGS_PER_SET
                || has_var_binding;
            if use_ext {
                let mut ext_bindings: Vec<(u32, u32, u32)> =
                    Vec::with_capacity(sorted_bindings.len());
                let mut ext_imm: Vec<(u32, DescriptorSamplerBinding)> = Vec::new();
                let mut next_dense: usize = 0;
                let mut next_inline_off: usize = 0;
                let mut dense_bases: Vec<usize> = vec![0; sorted_bindings.len()];
                // Pass 1: assign dense slots for inline uniform blocks first so they always fit
                // inside `0..MAX_BINDINGS_PER_SET` (`inline_mask: u16`).
                for (idx_i, &(b, fl)) in sorted_bindings.iter().enumerate() {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let is_var =
                        (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
                    if is_inline && (b.descriptorCount > 0 || is_var) {
                        dense_bases[idx_i] = next_dense;
                        next_dense = next_dense.saturating_add(1);
                    }
                }
                // Pass 2: assign dense slots for all non-inline bindings in ascending `vk_binding` order.
                for (idx_i, &(b, _)) in sorted_bindings.iter().enumerate() {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    if !is_inline {
                        dense_bases[idx_i] = next_dense;
                        next_dense = next_dense.saturating_add(b.descriptorCount as usize);
                    }
                }
                let samplers_guard = dev.pools.samplers.lock().unwrap();
                for (idx_i, &(b, fl)) in sorted_bindings.iter().enumerate() {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let is_var =
                        (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
                    let slot_count = if is_inline {
                        if b.descriptorCount > 0 || is_var {
                            1usize
                        } else {
                            0usize
                        }
                    } else {
                        b.descriptorCount as usize
                    };
                    let base_slot = dense_bases[idx_i];
                    if is_var {
                        state.has_variable_count = true;
                        state.variable_binding = b.binding;
                        state.variable_base_slot = base_slot as u32;
                        state.variable_is_inline = is_inline;
                    }
                    if slot_count > 0 || is_var {
                        ext_bindings.push((b.binding, base_slot as u32, slot_count as u32));
                    }
                    if is_inline {
                        if (b.descriptorCount > 0 || is_var) && base_slot < MAX_BINDINGS_PER_SET {
                            let sz = (b.descriptorCount as usize).min(MAX_INLINE_UBO_SLAB_BYTES);
                            let aligned_off = (next_inline_off + 15) & !15;
                            if aligned_off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                                state.inline_offsets[base_slot] = aligned_off as u16;
                                state.inline_sizes[base_slot] = sz as u16;
                                if sz > 0 {
                                    state.inline_mask |= 1u16 << base_slot;
                                }
                                next_inline_off = aligned_off + sz;
                            }
                        }
                        continue;
                    }
                    let is_dyn = b.descriptorType == sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                        || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                    if is_dyn {
                        for e in 0..slot_count {
                            dyn_list.push((base_slot.saturating_add(e)) as u32);
                        }
                    }
                    if !b.pImmutableSamplers.is_null()
                        && (b.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                            || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    {
                        for e in 0..slot_count {
                            let idx = base_slot.saturating_add(e);
                            let sh = GenHandle::from_raw_handle(*b.pImmutableSamplers.add(e));
                            if let Some(s) = samplers_guard.get(sh.slot(), sh.generation()) {
                                if idx < MAX_BINDINGS_PER_SET {
                                    state.immutable_samplers[idx] = Some(s.0);
                                    state.has_immutable_samplers = true;
                                }
                                ext_imm.push((idx as u32, s.0));
                            }
                        }
                    }
                }
                state.total_slots = next_dense.min(u32::MAX as usize) as u32;
                state.ext_bindings = Some(Arc::new(ext_bindings));
                if !ext_imm.is_empty() {
                    state.ext_immutable_samplers = Some(Arc::new(ext_imm));
                }
            } else {
                let mut next_dense: usize = 0;
                let mut next_inline_off: usize = 0;
                let samplers_guard = dev.pools.samplers.lock().unwrap();
                for &(b, _) in &sorted_bindings {
                    let is_inline =
                        b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
                    let slot_count = if is_inline {
                        if b.descriptorCount > 0 {
                            1usize
                        } else {
                            0usize
                        }
                    } else {
                        b.descriptorCount as usize
                    };
                    let base_slot = if needs_remap {
                        if slot_count == 0 {
                            continue;
                        }
                        let base = next_dense;
                        if (state.sparse_count as usize) < MAX_BINDINGS_PER_SET
                            && base < MAX_BINDINGS_PER_SET
                        {
                            let clamped_cnt = slot_count.min(MAX_BINDINGS_PER_SET - base) as u8;
                            state.sparse_bindings[state.sparse_count as usize] =
                                (b.binding, base as u8, clamped_cnt);
                            state.sparse_count += 1;
                        }
                        next_dense = next_dense.saturating_add(slot_count);
                        base
                    } else {
                        b.binding as usize
                    };

                    if is_inline && b.descriptorCount > 0 && base_slot < MAX_BINDINGS_PER_SET {
                        let sz = (b.descriptorCount as usize).min(MAX_INLINE_UBO_SLAB_BYTES);
                        let aligned_off = (next_inline_off + 15) & !15;
                        if aligned_off.saturating_add(sz) <= MAX_INLINE_UBO_SLAB_BYTES {
                            state.inline_offsets[base_slot] = aligned_off as u16;
                            state.inline_sizes[base_slot] = sz as u16;
                            state.inline_mask |= 1u16 << base_slot;
                            next_inline_off = aligned_off + sz;
                        }
                        continue;
                    }

                    let is_dyn = b.descriptorType == sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                        || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
                    if is_dyn {
                        for e in 0..slot_count {
                            let idx = base_slot.saturating_add(e);
                            if idx < MAX_BINDINGS_PER_SET {
                                dyn_list.push(idx as u32);
                            }
                        }
                    }
                    if !b.pImmutableSamplers.is_null()
                        && (b.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                            || b.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                    {
                        for e in 0..slot_count {
                            let idx = base_slot.saturating_add(e);
                            if idx >= MAX_BINDINGS_PER_SET {
                                break;
                            }
                            let sh = GenHandle::from_raw_handle(*b.pImmutableSamplers.add(e));
                            if let Some(s) = samplers_guard.get(sh.slot(), sh.generation()) {
                                state.immutable_samplers[idx] = Some(s.0);
                                state.has_immutable_samplers = true;
                            }
                        }
                    }
                }
                state.total_slots = MAX_BINDINGS_PER_SET as u32;
            }
        }
        state.dynamic_count = dyn_list.len().min(MAX_BINDINGS_PER_SET);
        for (i, &b) in dyn_list.iter().take(state.dynamic_count).enumerate() {
            state.dynamic_bindings[i] = b;
        }
        if (info.flags & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT) != 0 {
            let mut retained = dev.pools.retained_push_layouts.lock().unwrap();
            if retained.len() >= 2048 {
                retained.clear();
            }
            retained.insert(dsl_id, Arc::new(state.clone()));
        }

        let mut guard = dev.pools.desc_set_layouts.lock().unwrap();
        let Some((slot, gen)) = guard.insert(state) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_set_layout =
            GenHandle::pack(HandleKind::DescriptorSetLayout, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn get_descriptor_set_layout_support(
        _device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorSetLayoutCreateInfo,
        p_support: *mut sys::VkDescriptorSetLayoutSupport,
    ) {
        if p_create_info.is_null() || p_support.is_null() {
            return;
        }
        let info = &*p_create_info;
        let is_uab = (info.flags & sys::VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT)
            != 0;
        let mut binding_flags_ptr: *const sys::VkDescriptorBindingFlags = core::ptr::null();
        let mut binding_flags_cnt: usize = 0;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO
            {
                let bf = &*(node as *const sys::VkDescriptorSetLayoutBindingFlagsCreateInfo);
                if !bf.pBindingFlags.is_null() && bf.bindingCount > 0 {
                    binding_flags_ptr = bf.pBindingFlags;
                    binding_flags_cnt = bf.bindingCount as usize;
                }
            }
        });

        let mut var_type: Option<sys::VkDescriptorType> = None;
        let mut other_same_type: u64 = 0;
        let mut other_total: u64 = 0;
        let mut other_inline_bytes: usize = 0;
        if !info.pBindings.is_null() && info.bindingCount > 0 {
            let mut var_idx: Option<usize> = None;
            for i in 0..info.bindingCount as usize {
                let fl = if i < binding_flags_cnt {
                    *binding_flags_ptr.add(i)
                } else {
                    0
                };
                if (fl & sys::VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0 {
                    var_idx = Some(i);
                    var_type = Some((*info.pBindings.add(i)).descriptorType);
                }
            }
            for i in 0..info.bindingCount as usize {
                if var_idx == Some(i) {
                    continue;
                }
                let b = &*info.pBindings.add(i);
                if b.descriptorType == sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK {
                    let aligned_off = (other_inline_bytes + 15) & !15;
                    other_inline_bytes = aligned_off.saturating_add(b.descriptorCount as usize);
                    other_total = other_total.saturating_add(1);
                } else {
                    other_total = other_total.saturating_add(b.descriptorCount as u64);
                    if var_type == Some(b.descriptorType) {
                        other_same_type = other_same_type.saturating_add(b.descriptorCount as u64);
                    }
                }
            }
        }

        let max_var_count: u32 = match var_type {
            None => 0,
            Some(sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) => {
                let aligned_off = (other_inline_bytes + 15) & !15;
                let rem = MAX_INLINE_UBO_SLAB_BYTES.saturating_sub(aligned_off);
                (rem.min(256) & !3) as u32
            }
            Some(dt) => {
                let set_cap: u64 = if is_uab { 500_000 } else { 1024 };
                let type_cap: u64 = match dt {
                    sys::VK_DESCRIPTOR_TYPE_SAMPLER
                    | sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                    | sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                    | sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER => {
                        if is_uab {
                            500_000
                        } else {
                            512
                        }
                    }
                    sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                    | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                    | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                        if is_uab {
                            500_000
                        } else {
                            256
                        }
                    }
                    sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => 256,
                    sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                    | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => 16,
                    sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => 8,
                    _ => {
                        if is_uab {
                            500_000
                        } else {
                            256
                        }
                    }
                };
                let by_set = set_cap.saturating_sub(other_total);
                let by_type = type_cap.saturating_sub(other_same_type);
                by_set.min(by_type).min(u32::MAX as u64) as u32
            }
        };

        (*p_support).supported = sys::VK_TRUE;
        walk_pnext_mut((*p_support).pNext, |node| {
            if (*node).sType
                == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT
            {
                let vs = &mut *(node
                    as *mut sys::VkDescriptorSetVariableDescriptorCountLayoutSupport);
                vs.maxVariableDescriptorCount = max_var_count;
            }
        });
    }

    unsafe fn destroy_descriptor_set_layout(
        device: sys::VkDevice,
        descriptor_set_layout: sys::VkDescriptorSetLayout,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || descriptor_set_layout.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(descriptor_set_layout);
        if h.matches_kind(HandleKind::DescriptorSetLayout) {
            dev.pools
                .desc_set_layouts
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn create_pipeline_layout(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineLayoutCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipeline_layout: *mut sys::VkPipelineLayout,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_pipeline_layout.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let mut binding_remap: Vec<(u32, u32, u32)> = Vec::new();
        let mut set_layouts: [Option<Arc<DescriptorSetLayoutState>>; MAX_DESCRIPTOR_SETS] =
            core::array::from_fn(|_| None);
        if !info.pSetLayouts.is_null() && info.setLayoutCount > 0 {
            let dsls = dev.pools.desc_set_layouts.lock().unwrap();
            for set_idx in 0..info.setLayoutCount as usize {
                let lh = GenHandle::from_raw_handle(*info.pSetLayouts.add(set_idx));
                if let Some(dsl) = dsls.get(lh.slot(), lh.generation()) {
                    if set_idx < MAX_DESCRIPTOR_SETS {
                        set_layouts[set_idx] = Some(Arc::new(dsl.clone()));
                    }
                    if let Some(ref ext_b) = dsl.ext_bindings {
                        for &(vk_b, dense_b, _) in ext_b.iter() {
                            if vk_b != dense_b {
                                binding_remap.push((set_idx as u32, vk_b, dense_b));
                            }
                        }
                    } else if dsl.sparse_count > 0 {
                        for k in 0..dsl.sparse_count as usize {
                            let (vk_b, dense_b, _) = dsl.sparse_bindings[k];
                            binding_remap.push((set_idx as u32, vk_b, dense_b as u32));
                        }
                    }
                }
            }
        }
        let mut guard = dev.pools.pipeline_layouts.lock().unwrap();
        let Some((slot, gen)) = guard.insert(PipelineLayoutState {
            set_layout_count: info.setLayoutCount,
            set_layouts,
            binding_remap,
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_pipeline_layout =
            GenHandle::pack(HandleKind::PipelineLayout, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_pipeline_layout(
        device: sys::VkDevice,
        pipeline_layout: sys::VkPipelineLayout,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || pipeline_layout.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(pipeline_layout);
        if h.matches_kind(HandleKind::PipelineLayout) {
            dev.pools
                .pipeline_layouts
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn create_descriptor_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_descriptor_pool: *mut sys::VkDescriptorPool,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_descriptor_pool.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let mut guard = dev.pools.desc_pools.lock().unwrap();
        let Some((slot, gen)) = guard.insert(DescriptorPoolState {
            max_sets: info.maxSets,
            allocated_sets: Vec::new(),
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_descriptor_pool =
            GenHandle::pack(HandleKind::DescriptorPool, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_descriptor_pool(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || descriptor_pool.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(descriptor_pool);
        if h.matches_kind(HandleKind::DescriptorPool) {
            let removed = dev
                .pools
                .desc_pools
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            if let Some(pool) = removed {
                if !pool.allocated_sets.is_empty() {
                    let mut sets = dev.pools.desc_sets.lock().unwrap();
                    for sh in pool.allocated_sets {
                        sets.remove_recycle(
                            sh.slot(),
                            sh.generation(),
                            DescriptorSetState::reset_for_reuse,
                        );
                    }
                    dev.pools.bump_desc_sets_epoch_locked();
                }
            }
        }
    }

    unsafe fn reset_descriptor_pool(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        _flags: sys::VkDescriptorPoolResetFlags,
    ) -> sys::VkResult {
        if device.is_null() || descriptor_pool.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(descriptor_pool);
        if h.matches_kind(HandleKind::DescriptorPool) {
            let mut pools = dev.pools.desc_pools.lock().unwrap();
            if let Some(pool) = pools.get_mut(h.slot(), h.generation()) {
                if !pool.allocated_sets.is_empty() {
                    let mut sets = dev.pools.desc_sets.lock().unwrap();
                    for sh in pool.allocated_sets.drain(..) {
                        sets.remove_recycle(
                            sh.slot(),
                            sh.generation(),
                            DescriptorSetState::reset_for_reuse,
                        );
                    }
                    dev.pools.bump_desc_sets_epoch_locked();
                }
            }
        }
        sys::VK_SUCCESS
    }

    unsafe fn allocate_descriptor_sets(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkDescriptorSetAllocateInfo,
        p_descriptor_sets: *mut sys::VkDescriptorSet,
    ) -> sys::VkResult {
        if device.is_null() || p_allocate_info.is_null() || p_descriptor_sets.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_allocate_info;
        let count = info.descriptorSetCount as usize;
        if count == 0 {
            return sys::VK_SUCCESS;
        }
        let pool_h = GenHandle::from_raw_handle(info.descriptorPool);
        let layouts = dev.pools.desc_set_layouts.lock().unwrap();
        let mut pools = dev.pools.desc_pools.lock().unwrap();
        let mut sets = dev.pools.desc_sets.lock().unwrap();
        let mut var_counts_ptr: *const u32 = core::ptr::null();
        let mut var_counts_len: usize = 0;
        if !info.pNext.is_null() {
            walk_pnext(info.pNext, |node| {
                if (*node).sType
                    == sys::VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO
                {
                    let vi =
                        &*(node as *const sys::VkDescriptorSetVariableDescriptorCountAllocateInfo);
                    if !vi.pDescriptorCounts.is_null() && vi.descriptorSetCount > 0 {
                        var_counts_ptr = vi.pDescriptorCounts;
                        var_counts_len = vi.descriptorSetCount as usize;
                    }
                }
            });
        }

        let mut pool_opt = if pool_h.matches_kind(HandleKind::DescriptorPool) {
            pools.get_mut(pool_h.slot(), pool_h.generation())
        } else {
            None
        };
        let prev_pool_len = pool_opt.as_ref().map_or(0, |p| p.allocated_sets.len());
        let mut fallback_handles: Vec<GenHandle> = if pool_opt.is_none() && count > 1 {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };

        for i in 0..count {
            let lh = if !info.pSetLayouts.is_null() {
                GenHandle::from_raw_handle(*info.pSetLayouts.add(i))
            } else {
                GenHandle::NULL
            };
            let layout_opt = if !lh.is_null() {
                layouts.get(lh.slot(), lh.generation())
            } else {
                None
            };
            let var_count_opt = if let Some(layout) = layout_opt {
                if layout.has_variable_count && i < var_counts_len {
                    Some(*var_counts_ptr.add(i))
                } else if layout.has_variable_count {
                    Some(0)
                } else {
                    None
                }
            } else {
                None
            };

            let Some((slot, gen)) = sets.alloc_reused(DescriptorSetState::default, |ds| {
                ds.layout = lh;
                if let Some(layout) = layout_opt {
                    ds.dynamic_count = layout.dynamic_count as u8;
                    if layout.dynamic_count > 0 {
                        ds.dynamic_bindings = layout.dynamic_bindings;
                    }
                    ds.sparse_count = layout.sparse_count;
                    if layout.sparse_count > 0 {
                        ds.sparse_bindings = layout.sparse_bindings;
                    }
                    ds.inline_mask = layout.inline_mask;
                    if layout.inline_mask != 0 {
                        ds.inline_offsets = layout.inline_offsets;
                        ds.inline_sizes = layout.inline_sizes;
                    }

                    let actual_total_slots: u32 = if let Some(var_cnt) = var_count_opt {
                        if layout.variable_is_inline {
                            let b_slot = layout.variable_base_slot as usize;
                            if b_slot < MAX_BINDINGS_PER_SET {
                                let off = ds.inline_offsets[b_slot] as usize;
                                let max_rem = MAX_INLINE_UBO_SLAB_BYTES.saturating_sub(off);
                                let sz = (var_cnt as usize).min(max_rem);
                                ds.inline_sizes[b_slot] = sz as u16;
                                if sz > 0 {
                                    ds.inline_mask |= 1u16 << b_slot;
                                } else {
                                    ds.inline_mask &= !(1u16 << b_slot);
                                }
                            }
                            ds.ext_bindings = layout.ext_bindings.clone();
                            layout.total_slots
                        } else {
                            if let Some(ref ext_b) = layout.ext_bindings {
                                let mut adj = (**ext_b).clone();
                                for entry in &mut adj {
                                    if entry.0 == layout.variable_binding {
                                        entry.2 = var_cnt;
                                    }
                                }
                                ds.ext_bindings = Some(Arc::new(adj));
                            }
                            layout.variable_base_slot.saturating_add(var_cnt)
                        }
                    } else {
                        if layout.ext_bindings.is_some() {
                            ds.ext_bindings = layout.ext_bindings.clone();
                        }
                        layout.total_slots
                    };

                    ds.total_slots = actual_total_slots;
                    if (actual_total_slots as usize) > MAX_BINDINGS_PER_SET {
                        ds.ext = Some(Arc::new(DescriptorSetExtStorage::new(actual_total_slots as usize)));
                    }
                    if let Some(ref ext_imm) = layout.ext_immutable_samplers {
                        for &(s_idx, imm) in ext_imm.iter() {
                            if (s_idx as usize) < ds.slot_capacity() {
                                ds.write_immutable_sampler(s_idx as usize, imm);
                            }
                        }
                    } else if layout.has_immutable_samplers {
                        for b in 0..MAX_BINDINGS_PER_SET {
                            if let Some(imm) = layout.immutable_samplers[b] {
                                ds.write_immutable_sampler(b, imm);
                            }
                        }
                    }
                    if ds.inline_mask != 0 {
                        ds.init_inline_ubo();
                    }
                }
            }) else {
                // Roll back any sets allocated earlier in this call per Vulkan spec.
                if let Some(ref mut pool) = pool_opt {
                    for prev in pool.allocated_sets.drain(prev_pool_len..) {
                        sets.remove_recycle(
                            prev.slot(),
                            prev.generation(),
                            DescriptorSetState::reset_for_reuse,
                        );
                    }
                } else {
                    for prev in fallback_handles {
                        sets.remove_recycle(
                            prev.slot(),
                            prev.generation(),
                            DescriptorSetState::reset_for_reuse,
                        );
                    }
                }
                stats::STATS.desc_sets_fail.fetch_add(1, Ordering::Relaxed);
                stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
                stats::log_anomaly("pool", "desc_sets pool exhausted!");
                return sys::VK_ERROR_OUT_OF_POOL_MEMORY;
            };
            let sh = GenHandle::pack(HandleKind::DescriptorSet, slot, gen);
            if let Some(ref mut pool) = pool_opt {
                pool.allocated_sets.push(sh);
            } else if count > 1 {
                fallback_handles.push(sh);
            }
            stats::STATS.desc_sets_alloc.fetch_add(1, Ordering::Relaxed);
            *p_descriptor_sets.add(i) = sh.into_raw_handle();
        }
        sys::VK_SUCCESS
    }

    unsafe fn free_descriptor_sets(
        device: sys::VkDevice,
        descriptor_pool: sys::VkDescriptorPool,
        descriptor_set_count: u32,
        p_descriptor_sets: *const sys::VkDescriptorSet,
    ) -> sys::VkResult {
        if device.is_null() || p_descriptor_sets.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let pool_h = GenHandle::from_raw_handle(descriptor_pool);
        let mut pools = dev.pools.desc_pools.lock().unwrap();
        let mut sets = dev.pools.desc_sets.lock().unwrap();
        let mut pool_opt = if pool_h.matches_kind(HandleKind::DescriptorPool) {
            pools.get_mut(pool_h.slot(), pool_h.generation())
        } else {
            None
        };
        for i in 0..descriptor_set_count as usize {
            let h = GenHandle::from_raw_handle(*p_descriptor_sets.add(i));
            if h.matches_kind(HandleKind::DescriptorSet) {
                sets.remove_recycle(
                    h.slot(),
                    h.generation(),
                    DescriptorSetState::reset_for_reuse,
                );
                if let Some(ref mut pool) = pool_opt {
                    if let Some(pos) = pool.allocated_sets.iter().position(|&x| x == h) {
                        pool.allocated_sets.swap_remove(pos);
                    }
                }
            }
        }
        if descriptor_set_count > 0 {
            dev.pools.bump_desc_sets_epoch_locked();
        }
        sys::VK_SUCCESS
    }

    unsafe fn update_descriptor_sets(
        device: sys::VkDevice,
        descriptor_write_count: u32,
        p_descriptor_writes: *const sys::VkWriteDescriptorSet,
        descriptor_copy_count: u32,
        p_descriptor_copies: *const sys::VkCopyDescriptorSet,
    ) {
        if device.is_null() {
            return;
        }
        let write_n = if p_descriptor_writes.is_null() {
            0
        } else {
            descriptor_write_count as usize
        };
        let copy_n = if p_descriptor_copies.is_null() {
            0
        } else {
            descriptor_copy_count as usize
        };
        if write_n == 0 && copy_n == 0 {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let pools = &dev.pools;

        // Lock-free updates using ConcurrentSlab: per Vulkan §14.2.5, host access to
        // `pDescriptorWrites[i].dstSet` and `pDescriptorCopies[i].dstSet` is externally
        // synchronized, and referenced buffers/views/samplers remain valid and immutable
        // for the duration of the call.
        for i in 0..write_n {
            let w = &*p_descriptor_writes.add(i);
            let set_h = GenHandle::from_raw_handle(w.dstSet);
            let Some(ds) = pools
                .desc_sets
                .get_mut_lockfree(set_h.slot(), set_h.generation())
            else {
                continue;
            };
            let fast_linear =
                ds.ext.is_none() && ds.ext_bindings.is_none() && ds.sparse_count == 0;
            let cnt = w.descriptorCount as usize;
            match w.descriptorType {
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    if w.pBufferInfo.is_null() {
                        continue;
                    }
                    if fast_linear {
                        let base = (w.dstBinding as usize).saturating_add(w.dstArrayElement as usize);
                        let end = base.saturating_add(cnt).min(MAX_BINDINGS_PER_SET);
                        for idx in base..end {
                            let bi = &*w.pBufferInfo.add(idx - base);
                            if bi.buffer.is_null() {
                                ds.buffers[idx] = DescriptorBufferBinding::default();
                                ds.buffer_avail_sizes[idx] = 0;
                                ds.buffer_whole_size[idx] = false;
                                ds.buffers_mask &= !(1u16 << idx);
                                continue;
                            }
                            let buf_h = GenHandle::from_raw_handle(bi.buffer);
                            if let Some(buf) =
                                pools.buffers.get_ref_lockfree(buf_h.slot(), buf_h.generation())
                            {
                                if !buf.bound_ptr.is_null() && bi.offset <= buf.bound_size {
                                    let avail = buf.bound_size - bi.offset;
                                    let whole = bi.range == u64::MAX;
                                    let range = if whole { avail } else { bi.range.min(avail) };
                                    ds.buffers[idx] = DescriptorBufferBinding {
                                        ptr: buf.bound_ptr.add(bi.offset as usize),
                                        size: range,
                                    };
                                    ds.buffer_avail_sizes[idx] = avail;
                                    ds.buffer_whole_size[idx] = whole;
                                    ds.buffers_mask |= 1u16 << idx;
                                }
                            }
                        }
                    } else {
                        let cap = ds.slot_capacity();
                        for d in 0..cnt {
                            let binding_idx = ds.map_binding(
                                w.dstBinding,
                                w.dstArrayElement.saturating_add(d as u32),
                            );
                            if binding_idx >= cap {
                                stats::STATS.binding_oob.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            let bi = &*w.pBufferInfo.add(d);
                            if bi.buffer.is_null() {
                                ds.write_buffer(
                                    binding_idx,
                                    DescriptorBufferBinding::default(),
                                    0,
                                    false,
                                );
                                continue;
                            }
                            let buf_h = GenHandle::from_raw_handle(bi.buffer);
                            if let Some(buf) =
                                pools.buffers.get_ref_lockfree(buf_h.slot(), buf_h.generation())
                            {
                                if !buf.bound_ptr.is_null() && bi.offset <= buf.bound_size {
                                    let avail = buf.bound_size - bi.offset;
                                    let whole = bi.range == u64::MAX;
                                    let range = if whole { avail } else { bi.range.min(avail) };
                                    ds.write_buffer(
                                        binding_idx,
                                        DescriptorBufferBinding {
                                            ptr: buf.bound_ptr.add(bi.offset as usize),
                                            size: range,
                                        },
                                        avail,
                                        whole,
                                    );
                                }
                            }
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                | sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                | sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                    if w.pImageInfo.is_null() {
                        continue;
                    }
                    let wants_img = w.descriptorType != sys::VK_DESCRIPTOR_TYPE_SAMPLER;
                    let wants_samp = w.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                        || w.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    if fast_linear {
                        let base = (w.dstBinding as usize).saturating_add(w.dstArrayElement as usize);
                        let end = base.saturating_add(cnt).min(MAX_BINDINGS_PER_SET);
                        for idx in base..end {
                            let ii = &*w.pImageInfo.add(idx - base);
                            if wants_img {
                                if ii.imageView.is_null() {
                                    ds.images[idx] = DescriptorImageBinding::default();
                                    ds.images_mask &= !(1u16 << idx);
                                } else {
                                    let vh = GenHandle::from_raw_handle(ii.imageView);
                                    if let Some(view) = pools
                                        .image_views
                                        .get_ref_lockfree(vh.slot(), vh.generation())
                                    {
                                        if let Some(ref binding) = view.cached_desc_binding {
                                            ds.images[idx] = *binding;
                                            if !binding.ptr.is_null() {
                                                ds.images_mask |= 1u16 << idx;
                                            } else {
                                                ds.images_mask &= !(1u16 << idx);
                                            }
                                        } else {
                                            let imgs = pools.images.lock().unwrap();
                                            if let Some(img) = imgs
                                                .get(view.image.slot(), view.image.generation())
                                            {
                                                let b = img.to_descriptor_binding(view);
                                                ds.images[idx] = b;
                                                if !b.ptr.is_null() {
                                                    ds.images_mask |= 1u16 << idx;
                                                } else {
                                                    ds.images_mask &= !(1u16 << idx);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if wants_samp && !ii.sampler.is_null() && !ds.has_immutable_sampler[idx]
                            {
                                let sh = GenHandle::from_raw_handle(ii.sampler);
                                if let Some(samp) = pools
                                    .samplers
                                    .get_ref_lockfree(sh.slot(), sh.generation())
                                {
                                    ds.samplers[idx] = samp.0;
                                    ds.samplers_mask |= 1u16 << idx;
                                }
                            }
                        }
                    } else {
                        let cap = ds.slot_capacity();
                        for d in 0..cnt {
                            let binding_idx = ds.map_binding(
                                w.dstBinding,
                                w.dstArrayElement.saturating_add(d as u32),
                            );
                            if binding_idx >= cap {
                                stats::STATS.binding_oob.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            let ii = &*w.pImageInfo.add(d);
                            if wants_img {
                                if ii.imageView.is_null() {
                                    ds.write_image_ref(
                                        binding_idx,
                                        &DescriptorImageBinding::default(),
                                    );
                                } else {
                                    let vh = GenHandle::from_raw_handle(ii.imageView);
                                    if let Some(view) = pools
                                        .image_views
                                        .get_ref_lockfree(vh.slot(), vh.generation())
                                    {
                                        if let Some(ref binding) = view.cached_desc_binding {
                                            ds.write_image_ref(binding_idx, binding);
                                        } else {
                                            let imgs = pools.images.lock().unwrap();
                                            if let Some(img) = imgs
                                                .get(view.image.slot(), view.image.generation())
                                            {
                                                let b = img.to_descriptor_binding(view);
                                                ds.write_image_ref(binding_idx, &b);
                                            }
                                        }
                                    }
                                }
                            }
                            if wants_samp && !ii.sampler.is_null() {
                                let sh = GenHandle::from_raw_handle(ii.sampler);
                                if let Some(samp) = pools
                                    .samplers
                                    .get_ref_lockfree(sh.slot(), sh.generation())
                                {
                                    ds.write_sampler_ref(binding_idx, &samp.0);
                                }
                            }
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    if w.pTexelBufferView.is_null() {
                        continue;
                    }
                    let cap = ds.slot_capacity();
                    for d in 0..cnt {
                        let binding_idx = if fast_linear {
                            (w.dstBinding as usize)
                                .saturating_add(w.dstArrayElement as usize)
                                .saturating_add(d)
                        } else {
                            ds.map_binding(
                                w.dstBinding,
                                w.dstArrayElement.saturating_add(d as u32),
                            )
                        };
                        if binding_idx >= cap {
                            break;
                        }
                        let bv_raw = *w.pTexelBufferView.add(d);
                        if bv_raw.is_null() {
                            ds.write_image_ref(binding_idx, &DescriptorImageBinding::default());
                            continue;
                        }
                        let bvh = GenHandle::from_raw_handle(bv_raw);
                        if let Some(bv) = pools
                            .buffer_views
                            .get_ref_lockfree(bvh.slot(), bvh.generation())
                        {
                            if let Some(ref binding) = bv.cached_desc_binding {
                                ds.write_image_ref(binding_idx, binding);
                            } else if let Some(buf) = pools
                                .buffers
                                .get_ref_lockfree(bv.buffer.slot(), bv.buffer.generation())
                            {
                                let b = bv.to_descriptor_binding(buf);
                                ds.write_image_ref(binding_idx, &b);
                            }
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => {
                    let mut inline_ptr: *const u8 = core::ptr::null();
                    let mut inline_size: usize = 0;
                    walk_pnext(w.pNext, |node| {
                        if (*node).sType
                            == sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK
                        {
                            let ib = &*(node
                                as *const sys::VkWriteDescriptorSetInlineUniformBlock);
                            inline_ptr = ib.pData as *const u8;
                            inline_size = ib.dataSize as usize;
                        }
                    });
                    if !inline_ptr.is_null() && inline_size > 0 {
                        let binding_idx = ds.map_binding(w.dstBinding, 0);
                        let copy_len = inline_size.min(cnt);
                        if copy_len > 0 {
                            let src = core::slice::from_raw_parts(inline_ptr, copy_len);
                            ds.write_inline_ubo(binding_idx, w.dstArrayElement as usize, src);
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    let mut as_ptr_arr: *const sys::VkAccelerationStructureKHR =
                        core::ptr::null();
                    let mut as_count: usize = 0;
                    walk_pnext(w.pNext, |node| {
                        if (*node).sType
                            == sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
                        {
                            let aw = &*(node
                                as *const sys::VkWriteDescriptorSetAccelerationStructureKHR);
                            as_ptr_arr = aw.pAccelerationStructures;
                            as_count = aw.accelerationStructureCount as usize;
                        }
                    });
                    if !as_ptr_arr.is_null() {
                        let accel_structs = pools.accel_structs.lock().unwrap();
                        let cap = ds.slot_capacity();
                        let n = as_count.min(cnt);
                        for d in 0..n {
                            let binding_idx = ds.map_binding(
                                w.dstBinding,
                                w.dstArrayElement.saturating_add(d as u32),
                            );
                            if binding_idx >= cap {
                                break;
                            }
                            let raw_as = *as_ptr_arr.add(d);
                            if raw_as.is_null() {
                                ds.write_buffer(
                                    binding_idx,
                                    DescriptorBufferBinding::default(),
                                    0,
                                    false,
                                );
                            } else {
                                let ash = GenHandle::from_raw_handle(raw_as);
                                if let Some(a) = accel_structs.get(ash.slot(), ash.generation()) {
                                    let (a_ptr, a_size) = resolve_as_ptr_size_lockfree(pools, a);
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
                                    ds.write_buffer(
                                        binding_idx,
                                        DescriptorBufferBinding::default(),
                                        0,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            ds.bump_version();
        }

        #[inline]
        fn apply_desc_copy(
            src_ref: &DescriptorSetState,
            dst: &mut DescriptorSetState,
            c: &sys::VkCopyDescriptorSet,
        ) {
            let fast_linear = src_ref.ext.is_none()
                && dst.ext.is_none()
                && src_ref.ext_bindings.is_none()
                && dst.ext_bindings.is_none()
                && src_ref.sparse_count == 0
                && dst.sparse_count == 0
                && src_ref.inline_mask == 0
                && dst.inline_mask == 0;
            if fast_linear {
                let s_base = (c.srcBinding as usize).saturating_add(c.srcArrayElement as usize);
                let d_base = (c.dstBinding as usize).saturating_add(c.dstArrayElement as usize);
                let n = (c.descriptorCount as usize)
                    .min(MAX_BINDINGS_PER_SET.saturating_sub(s_base))
                    .min(MAX_BINDINGS_PER_SET.saturating_sub(d_base));
                for d in 0..n {
                    dst.copy_slot_from(d_base + d, src_ref, s_base + d);
                }
                return;
            }
            let s0 = src_ref.map_binding(c.srcBinding, 0);
            let d0 = dst.map_binding(c.dstBinding, 0);
            if s0 < MAX_BINDINGS_PER_SET
                && d0 < MAX_BINDINGS_PER_SET
                && (src_ref.inline_mask & (1u16 << s0)) != 0
                && (dst.inline_mask & (1u16 << d0)) != 0
            {
                if let Some(ref src_slab) = src_ref.inline_ubo {
                    let s_base = src_ref.inline_offsets[s0] as usize;
                    let s_off = c.srcArrayElement as usize;
                    let d_off = c.dstArrayElement as usize;
                    let s_sz = src_ref.inline_sizes[s0] as usize;
                    let d_sz = dst.inline_sizes[d0] as usize;
                    if s_off < s_sz && d_off < d_sz {
                        let copy_len = (c.descriptorCount as usize)
                            .min(s_sz - s_off)
                            .min(d_sz - d_off);
                        if copy_len > 0
                            && s_base.saturating_add(s_off).saturating_add(copy_len)
                                <= MAX_INLINE_UBO_SLAB_BYTES
                        {
                            dst.write_inline_ubo(
                                d0,
                                d_off,
                                &src_slab[s_base + s_off..s_base + s_off + copy_len],
                            );
                        }
                    }
                }
                return;
            }
            let src_cap = src_ref.slot_capacity();
            let dst_cap = dst.slot_capacity();
            for d in 0..c.descriptorCount as usize {
                let s_idx = src_ref
                    .map_binding(c.srcBinding, c.srcArrayElement.saturating_add(d as u32));
                let d_idx =
                    dst.map_binding(c.dstBinding, c.dstArrayElement.saturating_add(d as u32));
                if s_idx >= src_cap || d_idx >= dst_cap {
                    break;
                }
                dst.copy_slot_from(d_idx, src_ref, s_idx);
            }
        }

        for i in 0..copy_n {
            let c = &*p_descriptor_copies.add(i);
            let src_h = GenHandle::from_raw_handle(c.srcSet);
            let dst_h = GenHandle::from_raw_handle(c.dstSet);
            if src_h.slot() != dst_h.slot() {
                if let (Some(src_ref), Some(dst_mut)) = (
                    pools
                        .desc_sets
                        .get_ref_lockfree(src_h.slot(), src_h.generation()),
                    pools
                        .desc_sets
                        .get_mut_lockfree(dst_h.slot(), dst_h.generation()),
                ) {
                    apply_desc_copy(src_ref, dst_mut, c);
                    dst_mut.bump_version();
                }
            } else if let Some(dst_mut) = pools
                .desc_sets
                .get_mut_lockfree(dst_h.slot(), dst_h.generation())
            {
                let src_copy = dst_mut.clone();
                apply_desc_copy(&src_copy, dst_mut, c);
                dst_mut.bump_version();
            }
        }
    }

    unsafe fn create_descriptor_update_template(
        device: sys::VkDevice,
        p_create_info: *const sys::VkDescriptorUpdateTemplateCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_descriptor_update_template: *mut sys::VkDescriptorUpdateTemplate,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_descriptor_update_template.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let mut entries_vec = Vec::with_capacity(ci.descriptorUpdateEntryCount as usize);
        if !ci.pDescriptorUpdateEntries.is_null() {
            for i in 0..ci.descriptorUpdateEntryCount as usize {
                entries_vec.push(*ci.pDescriptorUpdateEntries.add(i));
            }
        }
        let pipeline_layout = GenHandle::from_raw_handle(ci.pipelineLayout);
        let push_dsl_id = if pipeline_layout.matches_kind(HandleKind::PipelineLayout)
            && (ci.set as usize) < MAX_DESCRIPTOR_SETS
        {
            let dsl_opt = {
                let pls = dev.pools.pipeline_layouts.lock().unwrap();
                pls.get(pipeline_layout.slot(), pipeline_layout.generation())
                    .and_then(|pl| pl.set_layouts[ci.set as usize].clone())
            };
            if let Some(dsl_arc) = dsl_opt {
                let id = dsl_arc.id;
                dev.pools
                    .retained_push_layouts
                    .lock()
                    .unwrap()
                    .entry(id)
                    .or_insert(dsl_arc);
                id
            } else {
                0
            }
        } else {
            0
        };
        let mut guard = dev.pools.desc_update_templates.lock().unwrap();
        let Some((slot, gen)) = guard.insert(DescriptorUpdateTemplateState {
            entries: Arc::from(entries_vec),
            template_type: ci.templateType,
            pipeline_bind_point: ci.pipelineBindPoint,
            pipeline_layout,
            set: ci.set,
            push_dsl_id,
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_descriptor_update_template =
            GenHandle::pack(HandleKind::DescriptorUpdateTemplate, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_descriptor_update_template(
        device: sys::VkDevice,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || descriptor_update_template.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(descriptor_update_template);
        if h.matches_kind(HandleKind::DescriptorUpdateTemplate) {
            dev.pools
                .desc_update_templates
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn update_descriptor_set_with_template(
        device: sys::VkDevice,
        descriptor_set: sys::VkDescriptorSet,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        p_data: *const c_void,
    ) {
        if device.is_null()
            || descriptor_set.is_null()
            || descriptor_update_template.is_null()
            || p_data.is_null()
        {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let pools = &dev.pools;
        let tpl_h = GenHandle::from_raw_handle(descriptor_update_template);
        let Some(tpl) = pools
            .desc_update_templates
            .get_ref_lockfree(tpl_h.slot(), tpl_h.generation())
        else {
            return;
        };
        let entries = &*tpl.entries;
        if entries.is_empty() {
            return;
        }
        let set_h = GenHandle::from_raw_handle(descriptor_set);
        let Some(ds) = pools
            .desc_sets
            .get_mut_lockfree(set_h.slot(), set_h.generation())
        else {
            return;
        };
        let data_bytes = p_data as *const u8;
        let fast_linear = ds.ext.is_none() && ds.ext_bindings.is_none() && ds.sparse_count == 0;
        let cap = ds.slot_capacity();
        for entry in entries {
            let base = data_bytes.add(entry.offset);
            let cnt = entry.descriptorCount as usize;
            match entry.descriptorType {
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    if fast_linear {
                        let base_idx = (entry.dstBinding as usize)
                            .saturating_add(entry.dstArrayElement as usize);
                        let end = base_idx.saturating_add(cnt).min(MAX_BINDINGS_PER_SET);
                        for idx in base_idx..end {
                            let d = idx - base_idx;
                            let bi = &*(base.add(d * entry.stride)
                                as *const sys::VkDescriptorBufferInfo);
                            if bi.buffer.is_null() {
                                ds.buffers[idx] = DescriptorBufferBinding::default();
                                ds.buffer_avail_sizes[idx] = 0;
                                ds.buffer_whole_size[idx] = false;
                                ds.buffers_mask &= !(1u16 << idx);
                                continue;
                            }
                            let buf_h = GenHandle::from_raw_handle(bi.buffer);
                            if let Some(buf) =
                                pools.buffers.get_ref_lockfree(buf_h.slot(), buf_h.generation())
                            {
                                if !buf.bound_ptr.is_null() && bi.offset <= buf.bound_size {
                                    let avail = buf.bound_size - bi.offset;
                                    let whole = bi.range == u64::MAX;
                                    let range = if whole { avail } else { bi.range.min(avail) };
                                    ds.buffers[idx] = DescriptorBufferBinding {
                                        ptr: buf.bound_ptr.add(bi.offset as usize),
                                        size: range,
                                    };
                                    ds.buffer_avail_sizes[idx] = avail;
                                    ds.buffer_whole_size[idx] = whole;
                                    ds.buffers_mask |= 1u16 << idx;
                                }
                            }
                        }
                    } else {
                        for d in 0..cnt {
                            let binding_idx = ds.map_binding(
                                entry.dstBinding,
                                entry.dstArrayElement.saturating_add(d as u32),
                            );
                            if binding_idx >= cap {
                                break;
                            }
                            let bi = &*(base.add(d * entry.stride)
                                as *const sys::VkDescriptorBufferInfo);
                            if bi.buffer.is_null() {
                                ds.write_buffer(
                                    binding_idx,
                                    DescriptorBufferBinding::default(),
                                    0,
                                    false,
                                );
                                continue;
                            }
                            let buf_h = GenHandle::from_raw_handle(bi.buffer);
                            if let Some(buf) =
                                pools.buffers.get_ref_lockfree(buf_h.slot(), buf_h.generation())
                            {
                                if !buf.bound_ptr.is_null() && bi.offset <= buf.bound_size {
                                    let avail = buf.bound_size - bi.offset;
                                    let whole = bi.range == u64::MAX;
                                    let range = if whole { avail } else { bi.range.min(avail) };
                                    ds.write_buffer(
                                        binding_idx,
                                        DescriptorBufferBinding {
                                            ptr: buf.bound_ptr.add(bi.offset as usize),
                                            size: range,
                                        },
                                        avail,
                                        whole,
                                    );
                                }
                            }
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                | sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                | sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                    let wants_img = entry.descriptorType != sys::VK_DESCRIPTOR_TYPE_SAMPLER;
                    let wants_samp = entry.descriptorType == sys::VK_DESCRIPTOR_TYPE_SAMPLER
                        || entry.descriptorType == sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    if fast_linear {
                        let base_idx = (entry.dstBinding as usize)
                            .saturating_add(entry.dstArrayElement as usize);
                        let end = base_idx.saturating_add(cnt).min(MAX_BINDINGS_PER_SET);
                        for idx in base_idx..end {
                            let d = idx - base_idx;
                            let ii = &*(base.add(d * entry.stride)
                                as *const sys::VkDescriptorImageInfo);
                            if wants_img {
                                if ii.imageView.is_null() {
                                    ds.images[idx] = DescriptorImageBinding::default();
                                    ds.images_mask &= !(1u16 << idx);
                                } else {
                                    let vh = GenHandle::from_raw_handle(ii.imageView);
                                    if let Some(view) = pools
                                        .image_views
                                        .get_ref_lockfree(vh.slot(), vh.generation())
                                    {
                                        if let Some(ref binding) = view.cached_desc_binding {
                                            ds.images[idx] = *binding;
                                            if !binding.ptr.is_null() {
                                                ds.images_mask |= 1u16 << idx;
                                            } else {
                                                ds.images_mask &= !(1u16 << idx);
                                            }
                                        } else {
                                            let imgs = pools.images.lock().unwrap();
                                            if let Some(img) = imgs
                                                .get(view.image.slot(), view.image.generation())
                                            {
                                                let b = img.to_descriptor_binding(view);
                                                ds.images[idx] = b;
                                                if !b.ptr.is_null() {
                                                    ds.images_mask |= 1u16 << idx;
                                                } else {
                                                    ds.images_mask &= !(1u16 << idx);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if wants_samp && !ii.sampler.is_null() && !ds.has_immutable_sampler[idx]
                            {
                                let sh = GenHandle::from_raw_handle(ii.sampler);
                                if let Some(samp) = pools
                                    .samplers
                                    .get_ref_lockfree(sh.slot(), sh.generation())
                                {
                                    ds.samplers[idx] = samp.0;
                                    ds.samplers_mask |= 1u16 << idx;
                                }
                            }
                        }
                    } else {
                        for d in 0..cnt {
                            let binding_idx = ds.map_binding(
                                entry.dstBinding,
                                entry.dstArrayElement.saturating_add(d as u32),
                            );
                            if binding_idx >= cap {
                                break;
                            }
                            let ii = &*(base.add(d * entry.stride)
                                as *const sys::VkDescriptorImageInfo);
                            if wants_img {
                                if ii.imageView.is_null() {
                                    ds.write_image_ref(
                                        binding_idx,
                                        &DescriptorImageBinding::default(),
                                    );
                                } else {
                                    let vh = GenHandle::from_raw_handle(ii.imageView);
                                    if let Some(view) = pools
                                        .image_views
                                        .get_ref_lockfree(vh.slot(), vh.generation())
                                    {
                                        if let Some(ref binding) = view.cached_desc_binding {
                                            ds.write_image_ref(binding_idx, binding);
                                        } else {
                                            let imgs = pools.images.lock().unwrap();
                                            if let Some(img) = imgs
                                                .get(view.image.slot(), view.image.generation())
                                            {
                                                let b = img.to_descriptor_binding(view);
                                                ds.write_image_ref(binding_idx, &b);
                                            }
                                        }
                                    }
                                }
                            }
                            if wants_samp && !ii.sampler.is_null() {
                                let sh = GenHandle::from_raw_handle(ii.sampler);
                                if let Some(samp) = pools
                                    .samplers
                                    .get_ref_lockfree(sh.slot(), sh.generation())
                                {
                                    ds.write_sampler_ref(binding_idx, &samp.0);
                                }
                            }
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    for d in 0..cnt {
                        let binding_idx = if fast_linear {
                            (entry.dstBinding as usize)
                                .saturating_add(entry.dstArrayElement as usize)
                                .saturating_add(d)
                        } else {
                            ds.map_binding(
                                entry.dstBinding,
                                entry.dstArrayElement.saturating_add(d as u32),
                            )
                        };
                        if binding_idx >= cap {
                            break;
                        }
                        let bv_raw = *(base.add(d * entry.stride) as *const sys::VkBufferView);
                        if bv_raw.is_null() {
                            ds.write_image_ref(binding_idx, &DescriptorImageBinding::default());
                            continue;
                        }
                        let bvh = GenHandle::from_raw_handle(bv_raw);
                        if let Some(bv) = pools
                            .buffer_views
                            .get_ref_lockfree(bvh.slot(), bvh.generation())
                        {
                            if let Some(ref binding) = bv.cached_desc_binding {
                                ds.write_image_ref(binding_idx, binding);
                            } else if let Some(buf) = pools
                                .buffers
                                .get_ref_lockfree(bv.buffer.slot(), bv.buffer.generation())
                            {
                                let b = bv.to_descriptor_binding(buf);
                                ds.write_image_ref(binding_idx, &b);
                            }
                        }
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => {
                    let binding_idx = ds.map_binding(entry.dstBinding, 0);
                    if cnt > 0 {
                        let src = core::slice::from_raw_parts(base, cnt);
                        ds.write_inline_ubo(binding_idx, entry.dstArrayElement as usize, src);
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    let accel_structs = pools.accel_structs.lock().unwrap();
                    for d in 0..cnt {
                        let binding_idx = ds.map_binding(
                            entry.dstBinding,
                            entry.dstArrayElement.saturating_add(d as u32),
                        );
                        if binding_idx >= cap {
                            break;
                        }
                        let raw_as =
                            *(base.add(d * entry.stride) as *const sys::VkAccelerationStructureKHR);
                        if raw_as.is_null() {
                            ds.write_buffer(
                                binding_idx,
                                DescriptorBufferBinding::default(),
                                0,
                                false,
                            );
                        } else {
                            let ash = GenHandle::from_raw_handle(raw_as);
                            if let Some(a) = accel_structs.get(ash.slot(), ash.generation()) {
                                let (a_ptr, a_size) = resolve_as_ptr_size_lockfree(pools, a);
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
                                ds.write_buffer(
                                    binding_idx,
                                    DescriptorBufferBinding::default(),
                                    0,
                                    false,
                                );
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        ds.bump_version();
    }

    unsafe fn create_pipeline_cache(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineCacheCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipeline_cache: *mut sys::VkPipelineCache,
    ) -> sys::VkResult {
        if device.is_null() || p_pipeline_cache.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let cache = PipelineCacheState::default();
        if !p_create_info.is_null() {
            let ci = &*p_create_info;
            let hdr_sz = core::mem::size_of::<sys::VkPipelineCacheHeaderVersionOne>();
            if ci.initialDataSize >= hdr_sz + 8 && !ci.pInitialData.is_null() {
                let bytes = core::slice::from_raw_parts(
                    ci.pInitialData as *const u8,
                    ci.initialDataSize,
                );
                let mut hdr = sys::VkPipelineCacheHeaderVersionOne::default();
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    (&mut hdr as *mut sys::VkPipelineCacheHeaderVersionOne) as *mut u8,
                    hdr_sz,
                );
                if hdr.headerSize == hdr_sz as u32
                    && hdr.headerVersion == sys::VK_PIPELINE_CACHE_HEADER_VERSION_ONE
                    && hdr.vendorID == VROOOM_VENDOR_ID
                    && hdr.deviceID == VROOOM_DEVICE_ID
                    && hdr.pipelineCacheUUID == *b"VROOOM-PIPE-0001"
                {
                    let cnt = u64::from_le_bytes(bytes[hdr_sz..hdr_sz + 8].try_into().unwrap());
                    let max_cnt = ((bytes.len() - hdr_sz - 8) / 8) as u64;
                    let n = cnt.min(max_cnt) as usize;
                    let mut keys = cache.keys.lock().unwrap();
                    for k in 0..n {
                        let off = hdr_sz + 8 + k * 8;
                        let h = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                        keys.insert(h);
                    }
                    let mut shaders = cache.shaders.lock().unwrap();
                    for (hash, code) in code_cache::unpack_shaders(&bytes[hdr_sz + 8 + n * 8..]) {
                        dev.cp_shared.jit_arena.save_code(hash, code);
                        shaders.insert(hash);
                    }
                }
            }
        }
        let boxed = Box::new(cache);
        *p_pipeline_cache = Box::into_raw(boxed) as sys::VkPipelineCache;
        sys::VK_SUCCESS
    }

    unsafe fn destroy_pipeline_cache(
        _device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if !pipeline_cache.is_null() {
            drop(Box::from_raw(pipeline_cache as *mut PipelineCacheState));
        }
    }

    unsafe fn get_pipeline_cache_data(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        p_data_size: *mut usize,
        p_data: *mut c_void,
    ) -> sys::VkResult {
        if device.is_null() || p_data_size.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let hdr = sys::VkPipelineCacheHeaderVersionOne {
            headerSize: core::mem::size_of::<sys::VkPipelineCacheHeaderVersionOne>() as u32,
            headerVersion: sys::VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
            vendorID: VROOOM_VENDOR_ID,
            deviceID: VROOOM_DEVICE_ID,
            pipelineCacheUUID: *b"VROOOM-PIPE-0001",
        };
        let hdr_sz = core::mem::size_of::<sys::VkPipelineCacheHeaderVersionOne>();
        let mut sorted_keys: Vec<u64> = if !pipeline_cache.is_null() {
            let cache = &*(pipeline_cache as *const PipelineCacheState);
            cache.keys.lock().unwrap().iter().copied().collect()
        } else {
            Vec::new()
        };
        sorted_keys.sort_unstable();
        let shaders: Vec<code_cache::SavedShader> = if pipeline_cache.is_null() {
            Vec::new()
        } else {
            let cache = &*(pipeline_cache as *const PipelineCacheState);
            let hashes = cache.shaders.lock().unwrap();
            let arena = &dev.cp_shared.jit_arena;
            let versions = hashes.iter().flat_map(|h| fs_versions::FsVersions::saved(arena, h));
            let all: std::collections::BTreeSet<_> = hashes.iter().copied().chain(versions).collect();
            all.iter().filter_map(|h| Some((*h, arena.saved_code(h)?))).collect()
        };
        let code_off = hdr_sz + 8 + sorted_keys.len() * 8;
        let total_sz = code_off + code_cache::packed_len(&shaders);
        if p_data.is_null() {
            *p_data_size = total_sz;
            return sys::VK_SUCCESS;
        }
        if *p_data_size < hdr_sz {
            *p_data_size = 0;
            return sys::VK_INCOMPLETE;
        }
        let dst = core::slice::from_raw_parts_mut(p_data as *mut u8, *p_data_size);
        core::ptr::copy_nonoverlapping(
            (&hdr as *const sys::VkPipelineCacheHeaderVersionOne) as *const u8,
            dst.as_mut_ptr(),
            hdr_sz,
        );
        if *p_data_size < total_sz {
            if *p_data_size >= hdr_sz + 8 {
                let fit = ((*p_data_size - hdr_sz - 8) / 8).min(sorted_keys.len());
                dst[hdr_sz..hdr_sz + 8].copy_from_slice(&(fit as u64).to_le_bytes());
                for (k, &h) in sorted_keys.iter().take(fit).enumerate() {
                    let off = hdr_sz + 8 + k * 8;
                    dst[off..off + 8].copy_from_slice(&h.to_le_bytes());
                }
                *p_data_size = hdr_sz + 8 + fit * 8;
            } else {
                *p_data_size = hdr_sz;
            }
            return sys::VK_INCOMPLETE;
        }
        dst[hdr_sz..hdr_sz + 8].copy_from_slice(&(sorted_keys.len() as u64).to_le_bytes());
        for (k, &h) in sorted_keys.iter().enumerate() {
            let off = hdr_sz + 8 + k * 8;
            dst[off..off + 8].copy_from_slice(&h.to_le_bytes());
        }
        dst[code_off..total_sz].copy_from_slice(&code_cache::pack_shaders(&shaders));
        *p_data_size = total_sz;
        sys::VK_SUCCESS
    }

    unsafe fn merge_pipeline_caches(
        _device: sys::VkDevice,
        dst_cache: sys::VkPipelineCache,
        src_cache_count: u32,
        p_src_caches: *const sys::VkPipelineCache,
    ) -> sys::VkResult {
        if dst_cache.is_null() || p_src_caches.is_null() {
            return sys::VK_SUCCESS;
        }
        let dst = &*(dst_cache as *const PipelineCacheState);
        for i in 0..src_cache_count as usize {
            let src_raw = *p_src_caches.add(i);
            if src_raw.is_null() || src_raw == dst_cache {
                continue;
            }
            let src = &*(src_raw as *const PipelineCacheState);
            let src_keys: Vec<u64> = src.keys.lock().unwrap().iter().copied().collect();
            dst.keys.lock().unwrap().extend(src_keys);
            let src_shaders = src.shaders.lock().unwrap().clone();
            dst.shaders.lock().unwrap().extend(src_shaders);
        }
        sys::VK_SUCCESS
    }

    unsafe fn create_compute_pipelines(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        create_info_count: u32,
        p_create_infos: *const sys::VkComputePipelineCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipelines: *mut sys::VkPipeline,
    ) -> sys::VkResult {
        if device.is_null() || p_create_infos.is_null() || p_pipelines.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        for i in 0..create_info_count as usize {
            *p_pipelines.add(i) = core::ptr::null_mut();
        }
        let mut overall_res = sys::VK_SUCCESS;
        for i in 0..create_info_count as usize {
            let t_pipe = Instant::now();
            let ci = &*p_create_infos.add(i);
            let pipe_flags = extract_pipeline_create_flags2(ci.flags, ci.pNext);
            let mut bin_handles: Vec<GenHandle> = Vec::new();
            walk_pnext(ci.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR {
                    let bi = &*(node as *const sys::VkPipelineBinaryInfoKHR);
                    if !bi.pPipelineBinaries.is_null() {
                        for k in 0..bi.binaryCount as usize {
                            bin_handles.push(GenHandle::from_raw_handle(*bi.pPipelineBinaries.add(k)));
                        }
                    }
                }
            });

            let (sm_h_opt, words, entry_name, spec_key, spec_overrides, binding_remap, from_binary) =
                if !bin_handles.is_empty() {
                    let bh = bin_handles[0];
                    let data = {
                        let bins = dev.pools.pipeline_binaries.lock().unwrap();
                        bins.get(bh.slot(), bh.generation()).map(|b| b.data.clone())
                    };
                    let Some(bytes) = data else {
                        return sys::VK_ERROR_INITIALIZATION_FAILED;
                    };
                    let Some((w, en, sk, remap)) = pipeline_bin::deserialize_compute_binary(&bytes)
                    else {
                        return sys::VK_ERROR_INITIALIZATION_FAILED;
                    };
                    let smap: HashMap<u32, u64> = sk.iter().copied().collect();
                    (None, w, en, sk, smap, remap, true)
                } else {
                    let Some((sm_h_opt, words)) = extract_stage_spirv_words(dev, &ci.stage) else {
                        return sys::VK_ERROR_INITIALIZATION_FAILED;
                    };
                    let entry_name = if ci.stage.pName.is_null() {
                        "main".to_string()
                    } else {
                        CStr::from_ptr(ci.stage.pName)
                            .to_str()
                            .unwrap_or("main")
                            .to_string()
                    };
                    let spec_overrides = extract_spec_overrides(ci.stage.pSpecializationInfo);
                    let mut spec_key: Vec<(u32, u64)> =
                        spec_overrides.iter().map(|(&k, &v)| (k, v)).collect();
                    spec_key.sort_unstable_by_key(|&(k, _)| k);
                    let binding_remap: Vec<(u32, u32, u32)> = {
                        let pl_h = GenHandle::from_raw_handle(ci.layout);
                        let pls = dev.pools.pipeline_layouts.lock().unwrap();
                        pls.get(pl_h.slot(), pl_h.generation())
                            .map(|pl| pl.binding_remap.clone())
                            .unwrap_or_default()
                    };
                    (
                        sm_h_opt,
                        words,
                        entry_name,
                        spec_key,
                        spec_overrides,
                        binding_remap,
                        false,
                    )
                };

            let pipe_hash =
                hash_compute_pipeline_key(&words, &entry_name, &spec_key, &binding_remap);
            let cache_hit = if !from_binary && !pipeline_cache.is_null() {
                let cache = &*(pipeline_cache as *const PipelineCacheState);
                cache.keys.lock().unwrap().contains(&pipe_hash)
            } else {
                false
            };
            let fail_on_compile =
                (pipe_flags & sys::VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0;
            if fail_on_compile && !cache_hit && !from_binary {
                let ns = t_pipe.elapsed().as_nanos().max(1) as u64;
                fill_pipeline_creation_feedback(ci.pNext, false, ns, &[ns]);
                overall_res = sys::VK_PIPELINE_COMPILE_REQUIRED;
                if (pipe_flags & sys::VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) != 0 {
                    return overall_res;
                }
                continue;
            }
            let cache_key = (entry_name.clone(), spec_key.clone(), binding_remap.clone());
            let cached_cs = sm_h_opt.and_then(|sm_h| {
                let sms = dev.pools.shader_modules.lock().unwrap();
                sms.get(sm_h.slot(), sm_h.generation())
                    .and_then(|sm| sm.cs_cache.lock().unwrap().get(&cache_key).cloned())
            });
            let compiled = if let Some(c) = cached_cs {
                c
            } else {
                match compile_compute_shader_in_arena(
                    &dev.cp_shared.jit_arena,
                    &words,
                    &entry_name,
                    &spec_overrides,
                    &binding_remap,
                ) {
                    Ok(arc) => {
                        if let Some(sm_h) = sm_h_opt {
                            let sms = dev.pools.shader_modules.lock().unwrap();
                            if let Some(sm) = sms.get(sm_h.slot(), sm_h.generation()) {
                                sm.cs_cache
                                    .lock()
                                    .unwrap()
                                    .insert(cache_key, Arc::clone(&arc));
                            }
                        }
                        arc
                    }
                    Err(CompileError::OutOfMemory(msg)) => {
                        eprintln!("[vrooom] Cranelift compute shader OOM: {msg}");
                        return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                    }
                    Err(e) => {
                        eprintln!("[vrooom] Cranelift compute shader compile failed: {e:?}");
                        return sys::VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
            };
            let capture_data = (pipe_flags & sys::VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR) != 0;
            let captured_bin = if capture_data || !dev.disable_pipeline_binary_internal_cache {
                let data = pipeline_bin::serialize_compute_binary(
                    &words,
                    &entry_name,
                    &spec_key,
                    &binding_remap,
                );
                let key = pipeline_bin::hash_256(b"CMP", &data);
                if !dev.disable_pipeline_binary_internal_cache {
                    let mut pbc = dev.pools.pipeline_binary_cache.lock().unwrap();
                    if pbc.len() >= 512 {
                        pbc.clear();
                    }
                    pbc.insert(key, data.clone());
                }
                if capture_data {
                    Some(PipelineBinaryState { key, data })
                } else {
                    None
                }
            } else {
                None
            };
            let pipe_state = PipelineState {
                compute: Some(compiled),
                graphics: None,
                graphics_library: None,
                captured_binary: Mutex::new(captured_bin),
            };
            if !pipeline_cache.is_null() {
                let cache = &*(pipeline_cache as *const PipelineCacheState);
                cache.add_pipeline(pipe_hash, &pipe_state);
            }
            let mut pipes = dev.pools.pipelines.lock().unwrap();
            let Some((slot, gen)) = pipes.insert(pipe_state) else {
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            *p_pipelines.add(i) =
                GenHandle::pack(HandleKind::Pipeline, slot, gen).into_raw_handle();
            let ns = t_pipe.elapsed().as_nanos().max(1) as u64;
            fill_pipeline_creation_feedback(ci.pNext, cache_hit, ns, &[ns]);
        }
        overall_res
    }

    unsafe fn create_graphics_pipelines(
        device: sys::VkDevice,
        pipeline_cache: sys::VkPipelineCache,
        create_info_count: u32,
        p_create_infos: *const sys::VkGraphicsPipelineCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_pipelines: *mut sys::VkPipeline,
    ) -> sys::VkResult {
        if device.is_null() || p_create_infos.is_null() || p_pipelines.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        for i in 0..create_info_count as usize {
            *p_pipelines.add(i) = core::ptr::null_mut();
        }
        let pipe_t0 = if stats::enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut overall_res = sys::VK_SUCCESS;

        for i in 0..create_info_count as usize {
            let t_one = Instant::now();
            let ci = &*p_create_infos.add(i);
            let pipe_flags = extract_pipeline_create_flags2(ci.flags, ci.pNext);
            let is_library = (pipe_flags & sys::VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;

            let mut bin_handles: Vec<GenHandle> = Vec::new();
            walk_pnext(ci.pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR {
                    let bi = &*(node as *const sys::VkPipelineBinaryInfoKHR);
                    if !bi.pPipelineBinaries.is_null() {
                        for k in 0..bi.binaryCount as usize {
                            bin_handles.push(GenHandle::from_raw_handle(*bi.pPipelineBinaries.add(k)));
                        }
                    }
                }
            });

            let from_binary = !bin_handles.is_empty();
            let (mut part, stage_sm_handles) = if from_binary {
                let bh = bin_handles[0];
                let data = {
                    let bins = dev.pools.pipeline_binaries.lock().unwrap();
                    bins.get(bh.slot(), bh.generation()).map(|b| b.data.clone())
                };
                let Some(bytes) = data else {
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                let Some(p) = pipeline_bin::deserialize_graphics_binary(&bytes) else {
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                (p, [None; 3])
            } else {
                match extract_graphics_part_uncompiled(dev, ci, is_library) {
                    Ok(v) => v,
                    Err(e) => return e,
                }
            };

            let pipe_hash = hash_graphics_pipeline_key(dev, ci, &part.binding_remap);
            let cache_hit = if !from_binary && !pipeline_cache.is_null() {
                let cache = &*(pipeline_cache as *const PipelineCacheState);
                cache.keys.lock().unwrap().contains(&pipe_hash)
            } else {
                false
            };
            let fail_on_compile =
                (pipe_flags & sys::VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) != 0;
            if fail_on_compile && !cache_hit && !from_binary {
                let ns = t_one.elapsed().as_nanos().max(1) as u64;
                let stage_ns = vec![ns; ci.stageCount as usize];
                fill_pipeline_creation_feedback(ci.pNext, false, ns, &stage_ns);
                overall_res = sys::VK_PIPELINE_COMPILE_REQUIRED;
                if (pipe_flags & sys::VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT) != 0 {
                    return overall_res;
                }
                continue;
            }

            // Compile any uncompiled shader stage present in `part`.
            if part.vs.is_none() {
                if let Some(ref raw) = part.vs_raw {
                    let cache_key = (
                        raw.entry_name.clone(),
                        raw.spec_overrides.clone(),
                        part.binding_remap.clone(),
                    );
                    let cached = stage_sm_handles[0].and_then(|sm_h| {
                        let sms = dev.pools.shader_modules.lock().unwrap();
                        sms.get(sm_h.slot(), sm_h.generation())
                            .and_then(|sm| sm.vs_cache.lock().unwrap().get(&cache_key).cloned())
                    });
                    if let Some(c) = cached {
                        part.vs = Some(c);
                    } else {
                        let spec_map: HashMap<u32, u64> =
                            raw.spec_overrides.iter().copied().collect();
                        match compile_vertex_shader_in_arena(
                            &dev.cp_shared.jit_arena,
                            &raw.words,
                            &raw.entry_name,
                            &spec_map,
                            &part.binding_remap,
                        ) {
                            Ok(arc) => {
                                if let Some(sm_h) = stage_sm_handles[0] {
                                    let sms = dev.pools.shader_modules.lock().unwrap();
                                    if let Some(sm) = sms.get(sm_h.slot(), sm_h.generation()) {
                                        sm.vs_cache
                                            .lock()
                                            .unwrap()
                                            .insert(cache_key, Arc::clone(&arc));
                                    }
                                }
                                part.vs = Some(arc);
                            }
                            Err(CompileError::OutOfMemory(msg)) => {
                                eprintln!("[vrooom] Cranelift VS OOM: {msg}");
                                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                            }
                            Err(e) => {
                                eprintln!("[vrooom] Cranelift VS compile failed: {e:?}");
                                return sys::VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                }
            }
            if part.gs.is_none() {
                if let Some(ref raw) = part.gs_raw {
                    let cache_key = (
                        raw.entry_name.clone(),
                        raw.spec_overrides.clone(),
                        part.binding_remap.clone(),
                    );
                    let cached = stage_sm_handles[1].and_then(|sm_h| {
                        let sms = dev.pools.shader_modules.lock().unwrap();
                        sms.get(sm_h.slot(), sm_h.generation())
                            .and_then(|sm| sm.gs_cache.lock().unwrap().get(&cache_key).cloned())
                    });
                    if let Some(c) = cached {
                        part.gs = Some(c);
                    } else {
                        let spec_map: HashMap<u32, u64> =
                            raw.spec_overrides.iter().copied().collect();
                        match compile_geometry_shader_in_arena(
                            &dev.cp_shared.jit_arena,
                            &raw.words,
                            &raw.entry_name,
                            &spec_map,
                            &part.binding_remap,
                        ) {
                            Ok(arc) => {
                                if let Some(sm_h) = stage_sm_handles[1] {
                                    let sms = dev.pools.shader_modules.lock().unwrap();
                                    if let Some(sm) = sms.get(sm_h.slot(), sm_h.generation()) {
                                        sm.gs_cache
                                            .lock()
                                            .unwrap()
                                            .insert(cache_key, Arc::clone(&arc));
                                    }
                                }
                                part.gs = Some(arc);
                            }
                            Err(CompileError::OutOfMemory(msg)) => {
                                eprintln!("[vrooom] Cranelift GS OOM: {msg}");
                                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                            }
                            Err(e) => {
                                eprintln!("[vrooom] Cranelift GS compile failed: {e:?}");
                                return sys::VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                }
            }
            if part.fs.is_none() {
                if let Some(ref raw) = part.fs_raw {
                    let cache_key = (
                        raw.entry_name.clone(),
                        raw.spec_overrides.clone(),
                        part.binding_remap.clone(),
                    );
                    let cached = stage_sm_handles[2].and_then(|sm_h| {
                        let sms = dev.pools.shader_modules.lock().unwrap();
                        sms.get(sm_h.slot(), sm_h.generation())
                            .and_then(|sm| sm.fs_cache.lock().unwrap().get(&cache_key).cloned())
                    });
                    if let Some(c) = cached {
                        part.fs = Some(c);
                    } else {
                        let spec_map: HashMap<u32, u64> =
                            raw.spec_overrides.iter().copied().collect();
                        match compile_fragment_shader_in_arena(
                            &dev.cp_shared.jit_arena,
                            &raw.words,
                            &raw.entry_name,
                            &spec_map,
                            &part.binding_remap,
                        ) {
                            Ok(arc) => {
                                if let Some(sm_h) = stage_sm_handles[2] {
                                    let sms = dev.pools.shader_modules.lock().unwrap();
                                    if let Some(sm) = sms.get(sm_h.slot(), sm_h.generation()) {
                                        sm.fs_cache
                                            .lock()
                                            .unwrap()
                                            .insert(cache_key, Arc::clone(&arc));
                                    }
                                }
                                part.fs = Some(arc);
                            }
                            Err(CompileError::OutOfMemory(msg)) => {
                                eprintln!("[vrooom] Cranelift FS OOM: {msg}");
                                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                            }
                            Err(e) => {
                                eprintln!("[vrooom] Cranelift FS compile failed: {e:?}");
                                return sys::VK_ERROR_INITIALIZATION_FAILED;
                            }
                        }
                    }
                }
            }

            let capture_data = (pipe_flags & sys::VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR) != 0;
            let captured_bin = if capture_data || !dev.disable_pipeline_binary_internal_cache {
                let data = pipeline_bin::serialize_graphics_binary(&part);
                let key = pipeline_bin::hash_256(b"GFX", &data);
                if !dev.disable_pipeline_binary_internal_cache {
                    let mut pbc = dev.pools.pipeline_binary_cache.lock().unwrap();
                    if pbc.len() >= 512 {
                        pbc.clear();
                    }
                    pbc.insert(key, data.clone());
                }
                if capture_data {
                    Some(PipelineBinaryState { key, data })
                } else {
                    None
                }
            } else {
                None
            };

            let pipe_state = if is_library {
                PipelineState {
                    compute: None,
                    graphics: None,
                    graphics_library: Some(Arc::new(part)),
                    captured_binary: Mutex::new(captured_bin),
                }
            } else {
                let Some(vs) = part.vs.clone() else {
                    eprintln!("[vrooom] Graphics pipeline missing vertex shader stage");
                    return sys::VK_ERROR_INITIALIZATION_FAILED;
                };
                let rasterization_samples = if (part.flags
                    & sys::VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)
                    != 0
                {
                    part.rasterization_samples
                } else if part.has_fs_multisample {
                    part.fs_rasterization_samples
                } else {
                    1
                };
                let sample_shading_enable =
                    part.sample_shading_enable || part.fs_sample_shading_enable;
                let min_sample_shading = if part.fs_sample_shading_enable {
                    part.fs_min_sample_shading
                } else {
                    part.min_sample_shading
                };
                let sample_mask = if part.has_fs_multisample {
                    part.sample_mask & part.fs_sample_mask
                } else {
                    part.sample_mask
                };
                let sample_locations_enable =
                    part.sample_locations_enable || part.fs_sample_locations_enable;
                let static_sample_locations =
                    part.static_sample_locations.or(part.fs_static_sample_locations);
                let gfx_pipe = Arc::new(GraphicsPipelineState {
                    vs,
                    gs: part.gs.clone(),
                    fs: part.fs.clone(),
                    fs_versions: part.fs.as_ref().zip(part.fs_raw.as_ref()).and_then(|(fs, raw)| {
                        fs_versions::FsVersions::of(
                            &dev.cp_shared.jit_arena,
                            fs,
                            &raw.words,
                            &raw.entry_name,
                            &raw.spec_overrides,
                            &part.binding_remap,
                        )
                    }),
                    vertex_bindings: part.vertex_bindings,
                    vertex_attrs: part.vertex_attrs,
                    vertex_attr_count: part.vertex_attr_count,
                    cull_mode: part.cull_mode,
                    front_face: part.front_face,
                    polygon_mode: part.polygon_mode,
                    topology: part.topology,
                    primitive_restart_enable: part.primitive_restart_enable,
                    rasterizer_discard_enable: part.rasterizer_discard_enable,
                    depth_clamp_enable: part.depth_clamp_enable,
                    negative_one_to_one: part.negative_one_to_one,
                    depth_bias_enable: part.depth_bias_enable,
                    depth_bias_constant: part.depth_bias_constant,
                    depth_bias_clamp: part.depth_bias_clamp,
                    depth_bias_slope: part.depth_bias_slope,
                    line_width: part.line_width,
                    line_rasterization_mode: part.line_rasterization_mode,
                    stippled_line_enable: part.stippled_line_enable,
                    line_stipple_factor: part.line_stipple_factor,
                    line_stipple_pattern: part.line_stipple_pattern,
                    provoking_vertex_last: part.provoking_vertex_last,
                    rasterization_stream: part.rasterization_stream,
                    dynamic_state_mask: part.dynamic_state_mask,
                    static_viewport: part.static_viewport,
                    static_scissor: part.static_scissor,
                    depth_test_enable: part.depth_test_enable,
                    depth_write_enable: part.depth_write_enable,
                    depth_compare_op: part.depth_compare_op,
                    stencil_test_enable: part.stencil_test_enable,
                    stencil_front: part.stencil_front,
                    stencil_back: part.stencil_back,
                    color_blend_count: part.color_blend_count,
                    blends: part.blends,
                    color_attachment_locations: part.color_attachment_locations,
                    logic_op_enable: part.logic_op_enable,
                    logic_op: part.logic_op,
                    static_blend_constants: part.static_blend_constants,
                    rasterization_samples,
                    sample_shading_enable,
                    min_sample_shading,
                    sample_mask,
                    alpha_to_coverage_enable: part.alpha_to_coverage_enable,
                    alpha_to_one_enable: part.alpha_to_one_enable,
                    sample_locations_enable,
                    static_sample_locations,
                });
                PipelineState {
                    compute: None,
                    graphics: Some(gfx_pipe),
                    graphics_library: Some(Arc::new(part)),
                    captured_binary: Mutex::new(captured_bin),
                }
            };

            if !pipeline_cache.is_null() {
                let cache = &*(pipeline_cache as *const PipelineCacheState);
                cache.add_pipeline(pipe_hash, &pipe_state);
            }
            let mut pipes = dev.pools.pipelines.lock().unwrap();
            let Some((slot, gen)) = pipes.insert(pipe_state) else {
                stats::STATS.pool_errors.fetch_add(1, Ordering::Relaxed);
                stats::log_anomaly("pool", "pipelines pool exhausted!");
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            *p_pipelines.add(i) =
                GenHandle::pack(HandleKind::Pipeline, slot, gen).into_raw_handle();
            stats::STATS.pipe_creates.fetch_add(1, Ordering::Relaxed);
            let ns = t_one.elapsed().as_nanos().max(1) as u64;
            let stage_ns = vec![ns / (ci.stageCount.max(1) as u64).max(1); ci.stageCount as usize];
            fill_pipeline_creation_feedback(ci.pNext, cache_hit, ns, &stage_ns);
        }
        if let Some(t0) = pipe_t0 {
            stats::STATS
                .pipe_compile_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        overall_res
    }

    // ------------------------------------------------------------------------
    // Pipeline Binaries (`VK_KHR_pipeline_binary`) & Device Fault (`VK_KHR/EXT_device_fault`)
    // ------------------------------------------------------------------------

    unsafe fn get_pipeline_key_khr(
        device: sys::VkDevice,
        p_pipeline_create_info: *const sys::VkPipelineCreateInfoKHR,
        p_pipeline_key: *mut sys::VkPipelineBinaryKeyKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_pipeline_key.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let key = compute_pipeline_key_from_create_info(dev, p_pipeline_create_info)
            .unwrap_or(pipeline_bin::GLOBAL_PIPELINE_BINARY_KEY);
        (*p_pipeline_key).keySize = 32;
        (*p_pipeline_key).key = key;
        sys::VK_SUCCESS
    }

    unsafe fn create_pipeline_binaries_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkPipelineBinaryCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_binaries: *mut sys::VkPipelineBinaryHandlesInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_binaries.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let out = &mut *p_binaries;

        let mut blobs: Vec<PipelineBinaryState> = Vec::new();
        if !ci.pKeysAndDataInfo.is_null() {
            let kd = &*ci.pKeysAndDataInfo;
            if kd.binaryCount == 0 || kd.pPipelineBinaryKeys.is_null() || kd.pPipelineBinaryData.is_null() {
                out.pipelineBinaryCount = 0;
                return sys::VK_SUCCESS;
            }
            for k in 0..kd.binaryCount as usize {
                let bk = &*kd.pPipelineBinaryKeys.add(k);
                let bd = &*kd.pPipelineBinaryData.add(k);
                let data = if !bd.pData.is_null() && bd.dataSize > 0 {
                    core::slice::from_raw_parts(bd.pData as *const u8, bd.dataSize).to_vec()
                } else {
                    Vec::new()
                };
                blobs.push(PipelineBinaryState { key: bk.key, data });
            }
        } else if !ci.pipeline.is_null() {
            let ph = GenHandle::from_raw_handle(ci.pipeline);
            let pipes = dev.pools.pipelines.lock().unwrap();
            let Some(ps) = pipes.get(ph.slot(), ph.generation()) else {
                out.pipelineBinaryCount = 0;
                return sys::VK_PIPELINE_BINARY_MISSING_KHR;
            };
            let cap = ps.captured_binary.lock().unwrap().clone();
            match cap {
                Some(b) => blobs.push(b),
                None => {
                    out.pipelineBinaryCount = 0;
                    return sys::VK_PIPELINE_BINARY_MISSING_KHR;
                }
            }
        } else if !ci.pPipelineCreateInfo.is_null() {
            if dev.disable_pipeline_binary_internal_cache {
                out.pipelineBinaryCount = 0;
                return sys::VK_PIPELINE_BINARY_MISSING_KHR;
            }
            let Some(key) = compute_pipeline_key_from_create_info(dev, ci.pPipelineCreateInfo)
            else {
                out.pipelineBinaryCount = 0;
                return sys::VK_PIPELINE_BINARY_MISSING_KHR;
            };
            let cached = dev
                .pools
                .pipeline_binary_cache
                .lock()
                .unwrap()
                .get(&key)
                .cloned();
            match cached {
                Some(data) => blobs.push(PipelineBinaryState { key, data }),
                None => {
                    out.pipelineBinaryCount = 0;
                    return sys::VK_PIPELINE_BINARY_MISSING_KHR;
                }
            }
        } else {
            out.pipelineBinaryCount = 0;
            return sys::VK_PIPELINE_BINARY_MISSING_KHR;
        }

        let total = blobs.len() as u32;
        if out.pPipelineBinaries.is_null() {
            out.pipelineBinaryCount = total;
            return sys::VK_SUCCESS;
        }
        let cap = out.pipelineBinaryCount;
        let n = cap.min(total);
        let mut pool = dev.pools.pipeline_binaries.lock().unwrap();
        for (i, blob) in blobs.into_iter().take(n as usize).enumerate() {
            let Some((slot, gen)) = pool.insert(blob) else {
                out.pipelineBinaryCount = i as u32;
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            *out.pPipelineBinaries.add(i) =
                GenHandle::pack(HandleKind::PipelineBinaryKHR, slot, gen).into_raw_handle();
        }
        out.pipelineBinaryCount = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn destroy_pipeline_binary_khr(
        device: sys::VkDevice,
        pipeline_binary: sys::VkPipelineBinaryKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || pipeline_binary.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(pipeline_binary);
        if h.matches_kind(HandleKind::PipelineBinaryKHR) {
            dev.pools
                .pipeline_binaries
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn get_pipeline_binary_data_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkPipelineBinaryDataInfoKHR,
        p_pipeline_binary_key: *mut sys::VkPipelineBinaryKeyKHR,
        p_pipeline_binary_data_size: *mut usize,
        p_pipeline_binary_data: *mut c_void,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() || p_pipeline_binary_data_size.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let bh = GenHandle::from_raw_handle((*p_info).pipelineBinary);
        let pool = dev.pools.pipeline_binaries.lock().unwrap();
        let Some(bin) = pool.get(bh.slot(), bh.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        if !p_pipeline_binary_key.is_null() {
            (*p_pipeline_binary_key).keySize = 32;
            (*p_pipeline_binary_key).key = bin.key;
        }
        let needed = bin.data.len();
        if p_pipeline_binary_data.is_null() {
            *p_pipeline_binary_data_size = needed;
            return sys::VK_SUCCESS;
        }
        if *p_pipeline_binary_data_size < needed {
            *p_pipeline_binary_data_size = needed;
            return sys::VK_ERROR_NOT_ENOUGH_SPACE_KHR;
        }
        if needed > 0 {
            core::ptr::copy_nonoverlapping(
                bin.data.as_ptr(),
                p_pipeline_binary_data as *mut u8,
                needed,
            );
        }
        *p_pipeline_binary_data_size = needed;
        sys::VK_SUCCESS
    }

    unsafe fn release_captured_pipeline_data_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkReleaseCapturedPipelineDataInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let ph = GenHandle::from_raw_handle((*p_info).pipeline);
        let pipes = dev.pools.pipelines.lock().unwrap();
        if let Some(ps) = pipes.get(ph.slot(), ph.generation()) {
            *ps.captured_binary.lock().unwrap() = None;
        }
        sys::VK_SUCCESS
    }

    unsafe fn get_device_fault_reports_khr(
        _device: sys::VkDevice,
        timeout: u64,
        p_fault_counts: *mut u32,
        _p_fault_info: *mut sys::VkDeviceFaultInfoKHR,
    ) -> sys::VkResult {
        if !p_fault_counts.is_null() {
            *p_fault_counts = 0;
        }
        if timeout > 0 && timeout < u64::MAX {
            thread::sleep(Duration::from_nanos(timeout.min(10_000_000)));
        }
        sys::VK_TIMEOUT
    }

    unsafe fn get_device_fault_debug_info_khr(
        _device: sys::VkDevice,
        p_debug_info: *mut sys::VkDeviceFaultDebugInfoKHR,
    ) -> sys::VkResult {
        if !p_debug_info.is_null() {
            (*p_debug_info).vendorBinarySize = 0;
        }
        sys::VK_SUCCESS
    }

    unsafe fn get_device_fault_info_ext(
        _device: sys::VkDevice,
        p_fault_counts: *mut sys::VkDeviceFaultCountsEXT,
        p_fault_info: *mut sys::VkDeviceFaultInfoEXT,
    ) -> sys::VkResult {
        if !p_fault_counts.is_null() {
            (*p_fault_counts).addressInfoCount = 0;
            (*p_fault_counts).vendorInfoCount = 0;
            (*p_fault_counts).vendorBinarySize = 0;
        }
        if !p_fault_info.is_null() {
            write_vk_string(&mut (*p_fault_info).description, "No device faults");
        }
        sys::VK_SUCCESS
    }

    unsafe fn destroy_pipeline(
        device: sys::VkDevice,
        pipeline: sys::VkPipeline,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || pipeline.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(pipeline);
        if h.matches_kind(HandleKind::Pipeline) {
            dev.pools
                .pipelines
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            dev.pools.pipeline_epoch.fetch_add(1, Ordering::Release);
        }
    }

    unsafe fn get_pipeline_executable_properties_khr(
        device: sys::VkDevice,
        p_pipeline_info: *const sys::VkPipelineInfoKHR,
        p_executable_count: *mut u32,
        p_properties: *mut sys::VkPipelineExecutablePropertiesKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_pipeline_info.is_null() || p_executable_count.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle((*p_pipeline_info).pipeline);
        let execs = {
            let guard = dev.pools.pipelines.lock().unwrap();
            let Some(ps) = guard.get(h.slot(), h.generation()) else {
                *p_executable_count = 0;
                return sys::VK_SUCCESS;
            };
            collect_pipeline_executables(ps, dev.cp_shared.wave_width.lanes() as u32)
        };
        if p_properties.is_null() {
            *p_executable_count = execs.len() as u32;
            return sys::VK_SUCCESS;
        }
        let cap = *p_executable_count as usize;
        let n = cap.min(execs.len());
        for i in 0..n {
            let dst = &mut *p_properties.add(i);
            dst.stages = execs[i].stage;
            write_vk_string(&mut dst.name, execs[i].name);
            write_vk_string(&mut dst.description, execs[i].description);
            dst.subgroupSize = 4;
        }
        *p_executable_count = n as u32;
        if cap < execs.len() {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn get_pipeline_executable_statistics_khr(
        device: sys::VkDevice,
        p_executable_info: *const sys::VkPipelineExecutableInfoKHR,
        p_statistic_count: *mut u32,
        p_statistics: *mut sys::VkPipelineExecutableStatisticKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_executable_info.is_null() || p_statistic_count.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_executable_info;
        let h = GenHandle::from_raw_handle(info.pipeline);
        let execs = {
            let guard = dev.pools.pipelines.lock().unwrap();
            let Some(ps) = guard.get(h.slot(), h.generation()) else {
                *p_statistic_count = 0;
                return sys::VK_SUCCESS;
            };
            collect_pipeline_executables(ps, dev.cp_shared.wave_width.lanes() as u32)
        };
        let Some(exec) = execs.get(info.executableIndex as usize) else {
            *p_statistic_count = 0;
            return sys::VK_SUCCESS;
        };
        if p_statistics.is_null() {
            *p_statistic_count = exec.stats.len() as u32;
            return sys::VK_SUCCESS;
        }
        let cap = *p_statistic_count as usize;
        let n = cap.min(exec.stats.len());
        for i in 0..n {
            let dst = &mut *p_statistics.add(i);
            let (name, desc, val) = exec.stats[i];
            write_vk_string(&mut dst.name, name);
            write_vk_string(&mut dst.description, desc);
            dst.format = sys::VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
            dst.value = sys::VkPipelineExecutableStatisticValueKHR { u64_: val };
        }
        *p_statistic_count = n as u32;
        if cap < exec.stats.len() {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn get_pipeline_executable_internal_representations_khr(
        device: sys::VkDevice,
        p_executable_info: *const sys::VkPipelineExecutableInfoKHR,
        p_internal_representation_count: *mut u32,
        p_internal_representations: *mut sys::VkPipelineExecutableInternalRepresentationKHR,
    ) -> sys::VkResult {
        if device.is_null()
            || p_executable_info.is_null()
            || p_internal_representation_count.is_null()
        {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_executable_info;
        let h = GenHandle::from_raw_handle(info.pipeline);
        let execs = {
            let guard = dev.pools.pipelines.lock().unwrap();
            let Some(ps) = guard.get(h.slot(), h.generation()) else {
                *p_internal_representation_count = 0;
                return sys::VK_SUCCESS;
            };
            collect_pipeline_executables(ps, dev.cp_shared.wave_width.lanes() as u32)
        };
        let Some(exec) = execs.get(info.executableIndex as usize) else {
            *p_internal_representation_count = 0;
            return sys::VK_SUCCESS;
        };
        if p_internal_representations.is_null() {
            *p_internal_representation_count = 1;
            return sys::VK_SUCCESS;
        }
        if *p_internal_representation_count == 0 {
            return sys::VK_INCOMPLETE;
        }
        let dst = &mut *p_internal_representations;
        write_vk_string(&mut dst.name, "Cranelift JIT Kernel Summary");
        write_vk_string(
            &mut dst.description,
            "VROOOM Cranelift SIMD wave kernel metadata summary",
        );
        dst.isText = sys::VK_TRUE;
        let mut bytes = exec.summary.as_bytes().to_vec();
        bytes.push(0); // NUL-terminated text representation
        let mut result = sys::VK_SUCCESS;
        if dst.pData.is_null() {
            dst.dataSize = bytes.len();
        } else {
            let copy_len = dst.dataSize.min(bytes.len());
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.pData as *mut u8, copy_len);
            if copy_len < bytes.len() {
                if copy_len > 0 {
                    *(dst.pData as *mut u8).add(copy_len - 1) = 0;
                }
                result = sys::VK_INCOMPLETE;
            }
            dst.dataSize = copy_len;
        }
        *p_internal_representation_count = 1;
        result
    }

    // ------------------------------------------------------------------------
    // Command Pools, Command Buffers & Binary Token Recording
    // ------------------------------------------------------------------------

    unsafe fn create_command_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkCommandPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_command_pool: *mut sys::VkCommandPool,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_command_pool.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_create_info;
        let mut pools = dev.pools.command_pools.lock().unwrap();
        let Some((slot, gen)) = pools.insert(CommandPoolState {
            queue_family_index: info.queueFamilyIndex,
            flags: info.flags,
            allocated_cbs: Vec::new(),
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_command_pool = GenHandle::pack(HandleKind::CommandPool, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_command_pool(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || command_pool.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(command_pool);
        if h.matches_kind(HandleKind::CommandPool) {
            let removed = dev
                .pools
                .command_pools
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            if let Some(pool) = removed {
                // Per Vulkan spec, destroying a command pool frees all command buffers
                // allocated from it.
                for addr in pool.allocated_cbs {
                    if addr != 0 {
                        drop(Box::from_raw(addr as *mut VrooomCommandBuffer));
                    }
                }
            }
        }
    }

    unsafe fn reset_command_pool(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        _flags: sys::VkCommandPoolResetFlags,
    ) -> sys::VkResult {
        if device.is_null() || command_pool.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(command_pool);
        if h.matches_kind(HandleKind::CommandPool) {
            let addrs: Vec<usize> = {
                let pools = dev.pools.command_pools.lock().unwrap();
                pools
                    .get(h.slot(), h.generation())
                    .map(|p| p.allocated_cbs.clone())
                    .unwrap_or_default()
            };
            for addr in addrs {
                if addr != 0 {
                    let cb = &mut *(addr as *mut VrooomCommandBuffer);
                    cb.tokens.reset();
                    cb.as_jobs.clear();
                    cb.recording = false;
                }
            }
        }
        sys::VK_SUCCESS
    }

    unsafe fn allocate_command_buffers(
        device: sys::VkDevice,
        p_allocate_info: *const sys::VkCommandBufferAllocateInfo,
        p_command_buffers: *mut sys::VkCommandBuffer,
    ) -> sys::VkResult {
        if device.is_null() || p_allocate_info.is_null() || p_command_buffers.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_allocate_info;
        let pool_h = GenHandle::from_raw_handle(info.commandPool);
        let count = info.commandBufferCount as usize;
        let mut newly_alloc: Vec<*mut VrooomCommandBuffer> = Vec::new();
        if newly_alloc.try_reserve(count).is_err() {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        for _ in 0..count {
            let Some(tokens) = TokenChunk::try_new_with_dispatch(
                &crate::device::CP_DISPATCH_TABLE,
                crate::device::CP_END_SLAB_FN,
            ) else {
                for ptr in newly_alloc {
                    drop(Box::from_raw(ptr));
                }
                return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
            };
            let cb = Box::new(VrooomCommandBuffer {
                header: DispatchableHeader::new(),
                device: device as *mut VrooomDevice,
                pool_handle: pool_h,
                level: info.level,
                recording: false,
                tokens,
                as_jobs: Vec::new(),
            });
            newly_alloc.push(Box::into_raw(cb));
        }
        if pool_h.matches_kind(HandleKind::CommandPool) {
            let mut pools = dev.pools.command_pools.lock().unwrap();
            if let Some(pool) = pools.get_mut(pool_h.slot(), pool_h.generation()) {
                if pool.allocated_cbs.try_reserve(newly_alloc.len()).is_err() {
                    drop(pools);
                    for ptr in newly_alloc {
                        drop(Box::from_raw(ptr));
                    }
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                }
                for &ptr in &newly_alloc {
                    pool.allocated_cbs.push(ptr as usize);
                }
            }
        }
        for (i, ptr) in newly_alloc.into_iter().enumerate() {
            *p_command_buffers.add(i) = ptr as sys::VkCommandBuffer;
        }
        sys::VK_SUCCESS
    }

    unsafe fn free_command_buffers(
        device: sys::VkDevice,
        command_pool: sys::VkCommandPool,
        command_buffer_count: u32,
        p_command_buffers: *const sys::VkCommandBuffer,
    ) {
        if p_command_buffers.is_null() {
            return;
        }
        if !device.is_null() && !command_pool.is_null() {
            let dev = &*(device as *const VrooomDevice);
            let pool_h = GenHandle::from_raw_handle(command_pool);
            if pool_h.matches_kind(HandleKind::CommandPool) {
                let mut pools = dev.pools.command_pools.lock().unwrap();
                if let Some(pool) = pools.get_mut(pool_h.slot(), pool_h.generation()) {
                    for i in 0..command_buffer_count as usize {
                        let ptr = *p_command_buffers.add(i);
                        if !ptr.is_null() {
                            let addr = ptr as usize;
                            if let Some(pos) = pool.allocated_cbs.iter().position(|&x| x == addr) {
                                pool.allocated_cbs.swap_remove(pos);
                            }
                        }
                    }
                }
            }
        }
        for i in 0..command_buffer_count as usize {
            let ptr = *p_command_buffers.add(i);
            if !ptr.is_null() {
                drop(Box::from_raw(ptr as *mut VrooomCommandBuffer));
            }
        }
    }

    unsafe fn reset_command_buffer(
        command_buffer: sys::VkCommandBuffer,
        _flags: sys::VkCommandBufferResetFlags,
    ) -> sys::VkResult {
        if command_buffer.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.tokens.reset();
        cb.as_jobs.clear();
        cb.recording = false;
        sys::VK_SUCCESS
    }

    unsafe fn begin_command_buffer(
        command_buffer: sys::VkCommandBuffer,
        _p_begin_info: *const sys::VkCommandBufferBeginInfo,
    ) -> sys::VkResult {
        if command_buffer.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.tokens.reset();
        cb.as_jobs.clear();
        cb.recording = true;
        sys::VK_SUCCESS
    }

    unsafe fn end_command_buffer(command_buffer: sys::VkCommandBuffer) -> sys::VkResult {
        if command_buffer.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.recording = false;
        if cb.tokens.oom_or_overflow {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        sys::VK_SUCCESS
    }

    unsafe fn cmd_bind_pipeline(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        pipeline: sys::VkPipeline,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindPipeline,
            0,
            &CmdBindPipelinePayload {
                bind_point: pipeline_bind_point as u32,
                pipeline_handle: GenHandle::from_raw_handle(pipeline).0,
            },
        );
    }

    unsafe fn cmd_bind_descriptor_sets(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        _layout: sys::VkPipelineLayout,
        first_set: u32,
        descriptor_set_count: u32,
        p_descriptor_sets: *const sys::VkDescriptorSet,
        dynamic_offset_count: u32,
        p_dynamic_offsets: *const u32,
    ) {
        if command_buffer.is_null() || p_descriptor_sets.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let dyn_count = if p_dynamic_offsets.is_null() {
            0
        } else {
            dynamic_offset_count.min(32)
        };
        let mut payload = CmdBindDescriptorSetsPayload {
            bind_point: pipeline_bind_point as u32,
            first_set,
            set_count: descriptor_set_count.min(MAX_DESCRIPTOR_SETS as u32),
            dynamic_offset_count: dyn_count,
            sets: [0; 8],
            dynamic_offsets: [0; 32],
        };
        for i in 0..payload.set_count as usize {
            payload.sets[i] = GenHandle::from_raw_handle(*p_descriptor_sets.add(i)).0;
        }
        for i in 0..dyn_count as usize {
            payload.dynamic_offsets[i] = *p_dynamic_offsets.add(i);
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindDescriptorSets, 0, &payload);
    }

    unsafe fn cmd_push_constants(
        command_buffer: sys::VkCommandBuffer,
        _layout: sys::VkPipelineLayout,
        stage_flags: sys::VkShaderStageFlags,
        offset: u32,
        size: u32,
        p_values: *const c_void,
    ) {
        if command_buffer.is_null() || p_values.is_null() || size == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let copy_len = (size as usize).min(MAX_PUSH_CONSTANT_BYTES);
        let mut payload = CmdPushConstantsPayload {
            stage_flags,
            offset,
            size: copy_len as u32,
            data: [0u8; 256],
        };
        core::ptr::copy_nonoverlapping(p_values as *const u8, payload.data.as_mut_ptr(), copy_len);
        let _ = cb.tokens.push_pod(CmdOpcode::PushConstants, 0, &payload);
    }

    unsafe fn cmd_bind_descriptor_sets2(
        command_buffer: sys::VkCommandBuffer,
        p_bind_descriptor_sets_info: *const sys::VkBindDescriptorSetsInfo,
    ) {
        if command_buffer.is_null() || p_bind_descriptor_sets_info.is_null() {
            return;
        }
        let info = &*p_bind_descriptor_sets_info;
        let is_gfx = (info.stageFlags & sys::VK_SHADER_STAGE_ALL_GRAPHICS) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        let is_comp = (info.stageFlags & sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        if is_gfx {
            Self::cmd_bind_descriptor_sets(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_GRAPHICS,
                info.layout,
                info.firstSet,
                info.descriptorSetCount,
                info.pDescriptorSets,
                info.dynamicOffsetCount,
                info.pDynamicOffsets,
            );
        }
        if is_comp {
            Self::cmd_bind_descriptor_sets(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                info.layout,
                info.firstSet,
                info.descriptorSetCount,
                info.pDescriptorSets,
                info.dynamicOffsetCount,
                info.pDynamicOffsets,
            );
        }
    }

    unsafe fn cmd_push_constants2(
        command_buffer: sys::VkCommandBuffer,
        p_push_constants_info: *const sys::VkPushConstantsInfo,
    ) {
        if command_buffer.is_null() || p_push_constants_info.is_null() {
            return;
        }
        let info = &*p_push_constants_info;
        Self::cmd_push_constants(
            command_buffer,
            info.layout,
            info.stageFlags,
            info.offset,
            info.size,
            info.pValues,
        );
    }

    unsafe fn cmd_push_descriptor_set(
        command_buffer: sys::VkCommandBuffer,
        pipeline_bind_point: sys::VkPipelineBindPoint,
        layout: sys::VkPipelineLayout,
        set: u32,
        descriptor_write_count: u32,
        p_descriptor_writes: *const sys::VkWriteDescriptorSet,
    ) {
        if command_buffer.is_null() || p_descriptor_writes.is_null() || descriptor_write_count == 0
        {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        if cb.device.is_null() {
            return;
        }
        let dev = &*cb.device;
        let dsl_id = if !layout.is_null() && (set as usize) < MAX_DESCRIPTOR_SETS {
            let lh = GenHandle::from_raw_handle(layout);
            let dsl_opt = {
                let pls = dev.pools.pipeline_layouts.lock().unwrap();
                pls.get(lh.slot(), lh.generation())
                    .and_then(|pl| pl.set_layouts[set as usize].clone())
            };
            if let Some(dsl_arc) = dsl_opt {
                let id = dsl_arc.id;
                dev.pools
                    .retained_push_layouts
                    .lock()
                    .unwrap()
                    .entry(id)
                    .or_insert(dsl_arc);
                id
            } else {
                0
            }
        } else {
            0
        };

        let mut stack_entries = [PushDescriptorWriteEntry {
            dst_binding: 0,
            dst_array_elem: 0,
            desc_type: 0,
            kind: 0,
            handle_a: 0,
            handle_b: 0,
            offset: 0,
            range: 0,
        }; 16];
        let mut stack_len: usize = 0;
        let mut heap_entries: Vec<PushDescriptorWriteEntry> = Vec::new();
        let mut inline_blobs: Vec<u8> = Vec::new();
        let mut push_entry = |e: PushDescriptorWriteEntry| {
            if heap_entries.is_empty() && stack_len < stack_entries.len() {
                stack_entries[stack_len] = e;
                stack_len += 1;
            } else {
                if heap_entries.is_empty() {
                    heap_entries.reserve(stack_len + 16);
                    heap_entries.extend_from_slice(&stack_entries[..stack_len]);
                }
                heap_entries.push(e);
            }
        };
        for i in 0..descriptor_write_count as usize {
            let w = &*p_descriptor_writes.add(i);
            match w.descriptorType {
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    if w.pBufferInfo.is_null() {
                        continue;
                    }
                    for d in 0..w.descriptorCount as usize {
                        let bi = &*w.pBufferInfo.add(d);
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: w.dstBinding,
                            dst_array_elem: w.dstArrayElement.saturating_add(d as u32),
                            desc_type: w.descriptorType as u32,
                            kind: 0,
                            handle_a: GenHandle::from_raw_handle(bi.buffer).0,
                            handle_b: 0,
                            offset: bi.offset,
                            range: bi.range,
                        });
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                | sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                | sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                    if w.pImageInfo.is_null() {
                        continue;
                    }
                    for d in 0..w.descriptorCount as usize {
                        let ii = &*w.pImageInfo.add(d);
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: w.dstBinding,
                            dst_array_elem: w.dstArrayElement.saturating_add(d as u32),
                            desc_type: w.descriptorType as u32,
                            kind: 1,
                            handle_a: GenHandle::from_raw_handle(ii.imageView).0,
                            handle_b: GenHandle::from_raw_handle(ii.sampler).0,
                            offset: 0,
                            range: 0,
                        });
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    if w.pTexelBufferView.is_null() {
                        continue;
                    }
                    for d in 0..w.descriptorCount as usize {
                        let bv = *w.pTexelBufferView.add(d);
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: w.dstBinding,
                            dst_array_elem: w.dstArrayElement.saturating_add(d as u32),
                            desc_type: w.descriptorType as u32,
                            kind: 2,
                            handle_a: GenHandle::from_raw_handle(bv).0,
                            handle_b: 0,
                            offset: 0,
                            range: 0,
                        });
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => {
                    let mut inline_ptr: *const u8 = core::ptr::null();
                    let mut inline_size: usize = 0;
                    walk_pnext(w.pNext, |node| {
                        if (*node).sType
                            == sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK
                        {
                            let ib =
                                &*(node as *const sys::VkWriteDescriptorSetInlineUniformBlock);
                            inline_ptr = ib.pData as *const u8;
                            inline_size = ib.dataSize as usize;
                        }
                    });
                    if !inline_ptr.is_null() && inline_size > 0 {
                        let n = inline_size
                            .min(w.descriptorCount as usize)
                            .min(MAX_INLINE_UBO_SLAB_BYTES);
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: w.dstBinding,
                            dst_array_elem: w.dstArrayElement,
                            desc_type: w.descriptorType as u32,
                            kind: 3,
                            handle_a: 0,
                            handle_b: 0,
                            offset: 0,
                            range: n as u64,
                        });
                        inline_blobs.extend_from_slice(core::slice::from_raw_parts(inline_ptr, n));
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    let mut as_ptr_arr: *const sys::VkAccelerationStructureKHR = core::ptr::null();
                    let mut as_count: usize = 0;
                    walk_pnext(w.pNext, |node| {
                        if (*node).sType
                            == sys::VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
                        {
                            let aw = &*(node
                                as *const sys::VkWriteDescriptorSetAccelerationStructureKHR);
                            as_ptr_arr = aw.pAccelerationStructures;
                            as_count = aw.accelerationStructureCount as usize;
                        }
                    });
                    if !as_ptr_arr.is_null() {
                        let n = as_count.min(w.descriptorCount as usize);
                        for d in 0..n {
                            let raw_as = *as_ptr_arr.add(d);
                            push_entry(PushDescriptorWriteEntry {
                                dst_binding: w.dstBinding,
                                dst_array_elem: w.dstArrayElement.saturating_add(d as u32),
                                desc_type: w.descriptorType as u32,
                                kind: 4,
                                handle_a: GenHandle::from_raw_handle(raw_as).0,
                                handle_b: 0,
                                offset: 0,
                                range: 0,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        let entries_slice: &[PushDescriptorWriteEntry] = if heap_entries.is_empty() {
            &stack_entries[..stack_len]
        } else {
            &heap_entries
        };
        let hdr = CmdPushDescriptorSetHeader {
            bind_point: pipeline_bind_point as u32,
            set,
            layout: dsl_id,
            entry_count: entries_slice.len() as u32,
            _pad: 0,
        };
        let entry_bytes_len =
            entries_slice.len() * core::mem::size_of::<PushDescriptorWriteEntry>();
        if inline_blobs.is_empty() {
            let entry_bytes = if entry_bytes_len > 0 {
                core::slice::from_raw_parts(entries_slice.as_ptr() as *const u8, entry_bytes_len)
            } else {
                &[]
            };
            let _ = cb.tokens.push_pod_with_bytes(
                CmdOpcode::PushDescriptorSet,
                0,
                &hdr,
                entry_bytes,
            );
        } else {
            let mut extra = Vec::with_capacity(entry_bytes_len + inline_blobs.len());
            if entry_bytes_len > 0 {
                extra.extend_from_slice(core::slice::from_raw_parts(
                    entries_slice.as_ptr() as *const u8,
                    entry_bytes_len,
                ));
            }
            extra.extend_from_slice(&inline_blobs);
            let _ = cb
                .tokens
                .push_pod_with_bytes(CmdOpcode::PushDescriptorSet, 0, &hdr, &extra);
        }
    }

    unsafe fn cmd_push_descriptor_set2(
        command_buffer: sys::VkCommandBuffer,
        p_push_descriptor_set_info: *const sys::VkPushDescriptorSetInfo,
    ) {
        if command_buffer.is_null() || p_push_descriptor_set_info.is_null() {
            return;
        }
        let info = &*p_push_descriptor_set_info;
        let is_gfx = (info.stageFlags & sys::VK_SHADER_STAGE_ALL_GRAPHICS) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        let is_comp = (info.stageFlags & sys::VK_SHADER_STAGE_COMPUTE_BIT) != 0
            || info.stageFlags == sys::VK_SHADER_STAGE_ALL;
        if is_gfx {
            Self::cmd_push_descriptor_set(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_GRAPHICS,
                info.layout,
                info.set,
                info.descriptorWriteCount,
                info.pDescriptorWrites,
            );
        }
        if is_comp {
            Self::cmd_push_descriptor_set(
                command_buffer,
                sys::VK_PIPELINE_BIND_POINT_COMPUTE,
                info.layout,
                info.set,
                info.descriptorWriteCount,
                info.pDescriptorWrites,
            );
        }
    }

    unsafe fn cmd_push_descriptor_set_with_template(
        command_buffer: sys::VkCommandBuffer,
        descriptor_update_template: sys::VkDescriptorUpdateTemplate,
        layout: sys::VkPipelineLayout,
        set: u32,
        p_data: *const c_void,
    ) {
        if command_buffer.is_null() || descriptor_update_template.is_null() || p_data.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        if cb.device.is_null() {
            return;
        }
        let dev = &*cb.device;
        let tpl_h = GenHandle::from_raw_handle(descriptor_update_template);
        let Some(tpl) = dev
            .pools
            .desc_update_templates
            .get_ref_lockfree(tpl_h.slot(), tpl_h.generation())
        else {
            return;
        };
        let tpl_entries = &*tpl.entries;
        let tpl_bind_point = tpl.pipeline_bind_point;
        let tpl_layout = tpl.pipeline_layout;
        let tpl_set = tpl.set;
        let tpl_push_dsl_id = tpl.push_dsl_id;
        let eff_layout_h = if !layout.is_null() {
            GenHandle::from_raw_handle(layout)
        } else {
            tpl_layout
        };
        let eff_set = set;
        let dsl_id = if tpl_push_dsl_id != 0 && eff_layout_h == tpl_layout && eff_set == tpl_set {
            tpl_push_dsl_id
        } else if eff_layout_h.matches_kind(HandleKind::PipelineLayout)
            && (eff_set as usize) < MAX_DESCRIPTOR_SETS
        {
            let dsl_opt = {
                let pls = dev.pools.pipeline_layouts.lock().unwrap();
                pls.get(eff_layout_h.slot(), eff_layout_h.generation())
                    .and_then(|pl| pl.set_layouts[eff_set as usize].clone())
            };
            if let Some(dsl_arc) = dsl_opt {
                let id = dsl_arc.id;
                dev.pools
                    .retained_push_layouts
                    .lock()
                    .unwrap()
                    .entry(id)
                    .or_insert(dsl_arc);
                id
            } else {
                0
            }
        } else {
            0
        };

        let data_bytes = p_data as *const u8;
        let mut stack_entries = [PushDescriptorWriteEntry {
            dst_binding: 0,
            dst_array_elem: 0,
            desc_type: 0,
            kind: 0,
            handle_a: 0,
            handle_b: 0,
            offset: 0,
            range: 0,
        }; 16];
        let mut stack_len: usize = 0;
        let mut heap_entries: Vec<PushDescriptorWriteEntry> = Vec::new();
        let mut inline_blobs: Vec<u8> = Vec::new();
        let mut push_entry = |e: PushDescriptorWriteEntry| {
            if heap_entries.is_empty() && stack_len < stack_entries.len() {
                stack_entries[stack_len] = e;
                stack_len += 1;
            } else {
                if heap_entries.is_empty() {
                    heap_entries.reserve(stack_len + 16);
                    heap_entries.extend_from_slice(&stack_entries[..stack_len]);
                }
                heap_entries.push(e);
            }
        };
        for entry in tpl_entries.iter() {
            let base = data_bytes.add(entry.offset);
            match entry.descriptorType {
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    for d in 0..entry.descriptorCount as usize {
                        let bi =
                            &*(base.add(d * entry.stride) as *const sys::VkDescriptorBufferInfo);
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: entry.dstBinding,
                            dst_array_elem: entry.dstArrayElement.saturating_add(d as u32),
                            desc_type: entry.descriptorType as u32,
                            kind: 0,
                            handle_a: GenHandle::from_raw_handle(bi.buffer).0,
                            handle_b: 0,
                            offset: bi.offset,
                            range: bi.range,
                        });
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                | sys::VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | sys::VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                | sys::VK_DESCRIPTOR_TYPE_SAMPLER => {
                    for d in 0..entry.descriptorCount as usize {
                        let ii =
                            &*(base.add(d * entry.stride) as *const sys::VkDescriptorImageInfo);
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: entry.dstBinding,
                            dst_array_elem: entry.dstArrayElement.saturating_add(d as u32),
                            desc_type: entry.descriptorType as u32,
                            kind: 1,
                            handle_a: GenHandle::from_raw_handle(ii.imageView).0,
                            handle_b: GenHandle::from_raw_handle(ii.sampler).0,
                            offset: 0,
                            range: 0,
                        });
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | sys::VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    for d in 0..entry.descriptorCount as usize {
                        let bv = *(base.add(d * entry.stride) as *const sys::VkBufferView);
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: entry.dstBinding,
                            dst_array_elem: entry.dstArrayElement.saturating_add(d as u32),
                            desc_type: entry.descriptorType as u32,
                            kind: 2,
                            handle_a: GenHandle::from_raw_handle(bv).0,
                            handle_b: 0,
                            offset: 0,
                            range: 0,
                        });
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => {
                    let n = (entry.descriptorCount as usize).min(MAX_INLINE_UBO_SLAB_BYTES);
                    if n > 0 {
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: entry.dstBinding,
                            dst_array_elem: entry.dstArrayElement,
                            desc_type: entry.descriptorType as u32,
                            kind: 3,
                            handle_a: 0,
                            handle_b: 0,
                            offset: 0,
                            range: n as u64,
                        });
                        inline_blobs.extend_from_slice(core::slice::from_raw_parts(base, n));
                    }
                }
                sys::VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR => {
                    for d in 0..entry.descriptorCount as usize {
                        let raw_as =
                            *(base.add(d * entry.stride) as *const sys::VkAccelerationStructureKHR);
                        push_entry(PushDescriptorWriteEntry {
                            dst_binding: entry.dstBinding,
                            dst_array_elem: entry.dstArrayElement.saturating_add(d as u32),
                            desc_type: entry.descriptorType as u32,
                            kind: 4,
                            handle_a: GenHandle::from_raw_handle(raw_as).0,
                            handle_b: 0,
                            offset: 0,
                            range: 0,
                        });
                    }
                }
                _ => {}
            }
        }
        let entries_slice: &[PushDescriptorWriteEntry] = if heap_entries.is_empty() {
            &stack_entries[..stack_len]
        } else {
            &heap_entries
        };
        let hdr = CmdPushDescriptorSetHeader {
            bind_point: tpl_bind_point as u32,
            set: eff_set,
            layout: dsl_id,
            entry_count: entries_slice.len() as u32,
            _pad: 0,
        };
        let entry_bytes_len =
            entries_slice.len() * core::mem::size_of::<PushDescriptorWriteEntry>();
        if inline_blobs.is_empty() {
            let entry_bytes = if entry_bytes_len > 0 {
                core::slice::from_raw_parts(entries_slice.as_ptr() as *const u8, entry_bytes_len)
            } else {
                &[]
            };
            let _ = cb.tokens.push_pod_with_bytes(
                CmdOpcode::PushDescriptorSet,
                0,
                &hdr,
                entry_bytes,
            );
        } else {
            let mut extra = Vec::with_capacity(entry_bytes_len + inline_blobs.len());
            if entry_bytes_len > 0 {
                extra.extend_from_slice(core::slice::from_raw_parts(
                    entries_slice.as_ptr() as *const u8,
                    entry_bytes_len,
                ));
            }
            extra.extend_from_slice(&inline_blobs);
            let _ = cb
                .tokens
                .push_pod_with_bytes(CmdOpcode::PushDescriptorSet, 0, &hdr, &extra);
        }
    }

    unsafe fn cmd_push_descriptor_set_with_template2(
        command_buffer: sys::VkCommandBuffer,
        p_push_descriptor_set_with_template_info: *const sys::VkPushDescriptorSetWithTemplateInfo,
    ) {
        if command_buffer.is_null() || p_push_descriptor_set_with_template_info.is_null() {
            return;
        }
        let info = &*p_push_descriptor_set_with_template_info;
        Self::cmd_push_descriptor_set_with_template(
            command_buffer,
            info.descriptorUpdateTemplate,
            info.layout,
            info.set,
            info.pData,
        );
    }

    unsafe fn cmd_pipeline_barrier(
        command_buffer: sys::VkCommandBuffer,
        src_stage_mask: sys::VkPipelineStageFlags,
        dst_stage_mask: sys::VkPipelineStageFlags,
        _dependency_flags: sys::VkDependencyFlags,
        _memory_barrier_count: u32,
        _p_memory_barriers: *const sys::VkMemoryBarrier,
        _buffer_memory_barrier_count: u32,
        _p_buffer_memory_barriers: *const sys::VkBufferMemoryBarrier,
        image_memory_barrier_count: u32,
        p_image_memory_barriers: *const sys::VkImageMemoryBarrier,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let mut flags = 0u16;
        if (src_stage_mask & sys::VK_PIPELINE_STAGE_HOST_BIT) != 0 {
            flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
        } else if image_memory_barrier_count > 0 && !p_image_memory_barriers.is_null() {
            let barriers = core::slice::from_raw_parts(
                p_image_memory_barriers,
                image_memory_barrier_count as usize,
            );
            const QF_EXT: u32 = sys::VK_QUEUE_FAMILY_EXTERNAL as u32;
            const QF_FOREIGN: u32 = sys::VK_QUEUE_FAMILY_FOREIGN_EXT as u32;
            if barriers
                .iter()
                .any(|b| b.srcQueueFamilyIndex == QF_EXT || b.srcQueueFamilyIndex == QF_FOREIGN)
            {
                flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
            }
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::PipelineBarrier,
            flags,
            &CmdPipelineBarrierPayload {
                src_stage_mask: src_stage_mask as u64,
                dst_stage_mask: dst_stage_mask as u64,
            },
        );
    }

    unsafe fn cmd_pipeline_barrier2(
        command_buffer: sys::VkCommandBuffer,
        p_dependency_info: *const sys::VkDependencyInfo,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let mut flags = 0u16;
        if !p_dependency_info.is_null() {
            let dep = &*p_dependency_info;
            const QF_EXT: u32 = sys::VK_QUEUE_FAMILY_EXTERNAL as u32;
            const QF_FOREIGN: u32 = sys::VK_QUEUE_FAMILY_FOREIGN_EXT as u32;
            if dep.imageMemoryBarrierCount > 0 && !dep.pImageMemoryBarriers.is_null() {
                let barriers = core::slice::from_raw_parts(
                    dep.pImageMemoryBarriers,
                    dep.imageMemoryBarrierCount as usize,
                );
                if barriers.iter().any(|b| {
                    b.srcQueueFamilyIndex == QF_EXT
                        || b.srcQueueFamilyIndex == QF_FOREIGN
                        || (b.srcStageMask & (sys::VK_PIPELINE_STAGE_HOST_BIT as u64)) != 0
                }) {
                    flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
                }
            }
            if flags == 0 && dep.memoryBarrierCount > 0 && !dep.pMemoryBarriers.is_null() {
                let barriers = core::slice::from_raw_parts(
                    dep.pMemoryBarriers,
                    dep.memoryBarrierCount as usize,
                );
                if barriers.iter().any(|b| {
                    (b.srcStageMask & (sys::VK_PIPELINE_STAGE_HOST_BIT as u64)) != 0
                }) {
                    flags |= device::BARRIER_FLAG_EXTERNAL_ACQUIRE;
                }
            }
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::PipelineBarrier2,
            flags,
            &CmdPipelineBarrierPayload {
                src_stage_mask: !0u64,
                dst_stage_mask: !0u64,
            },
        );
    }

    unsafe fn cmd_copy_buffer(
        command_buffer: sys::VkCommandBuffer,
        src_buffer: sys::VkBuffer,
        dst_buffer: sys::VkBuffer,
        region_count: u32,
        p_regions: *const sys::VkBufferCopy,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(src_buffer).0;
        let dst_h = GenHandle::from_raw_handle(dst_buffer).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyBuffer,
                0,
                &CmdCopyBufferPayload {
                    src_buffer: src_h,
                    dst_buffer: dst_h,
                    src_offset: r.srcOffset,
                    dst_offset: r.dstOffset,
                    size: r.size,
                },
            );
        }
    }

    unsafe fn cmd_copy_buffer2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_buffer_info: *const sys::VkCopyBufferInfo2,
    ) {
        if command_buffer.is_null() || p_copy_buffer_info.is_null() {
            return;
        }
        let info = &*p_copy_buffer_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(info.srcBuffer).0;
        let dst_h = GenHandle::from_raw_handle(info.dstBuffer).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyBuffer2,
                0,
                &CmdCopyBufferPayload {
                    src_buffer: src_h,
                    dst_buffer: dst_h,
                    src_offset: r.srcOffset,
                    dst_offset: r.dstOffset,
                    size: r.size,
                },
            );
        }
    }

    unsafe fn cmd_fill_buffer(
        command_buffer: sys::VkCommandBuffer,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
        data: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::FillBuffer,
            0,
            &CmdFillBufferPayload {
                dst_buffer: GenHandle::from_raw_handle(dst_buffer).0,
                dst_offset,
                size,
                data,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_draw(
        command_buffer: sys::VkCommandBuffer,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::Draw,
            0,
            &CmdDrawPayload {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
        );
    }

    unsafe fn cmd_draw_indexed(
        command_buffer: sys::VkCommandBuffer,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexed,
            0,
            &CmdDrawIndexedPayload {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_begin_render_pass(
        command_buffer: sys::VkCommandBuffer,
        p_render_pass_begin: *const sys::VkRenderPassBeginInfo,
        _contents: sys::VkSubpassContents,
    ) {
        if command_buffer.is_null() || p_render_pass_begin.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let bi = &*p_render_pass_begin;
        let mut clear_values = [[0u32; 4]; 16];
        let total_clear_count = if bi.pClearValues.is_null() {
            0
        } else {
            bi.clearValueCount as usize
        };
        let inline_clear_count = total_clear_count.min(16);
        for i in 0..inline_clear_count {
            clear_values[i] = (*bi.pClearValues.add(i)).color.uint32;
        }
        let mut has_subpass_sample_locations = 0u32;
        let mut subpass_sample_loc_mask = 0u32;
        let mut subpass_sample_locs_count = [0u8; 8];
        let mut subpass_sample_locs = [[[0.5f32; 2]; 4]; 8];
        let mut override_attachment_count = 0u32;
        let mut override_attachments = [0u64; 16];
        let mut extra_override_attachments: Vec<u64> = Vec::new();
        walk_pnext(bi.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_RENDER_PASS_SAMPLE_LOCATIONS_BEGIN_INFO_EXT
            {
                let slbi = &*(node as *const sys::VkRenderPassSampleLocationsBeginInfoEXT);
                if !slbi.pPostSubpassSampleLocations.is_null() {
                    for k in 0..slbi.postSubpassSampleLocationsCount as usize {
                        let ssl = &*slbi.pPostSubpassSampleLocations.add(k);
                        let sp_i = ssl.subpassIndex as usize;
                        if sp_i >= 8 {
                            continue;
                        }
                        let sli = &ssl.sampleLocationsInfo;
                        if !sli.pSampleLocations.is_null() && sli.sampleLocationsCount > 0 {
                            let n = sli.sampleLocationsPerPixel.clamp(1, 4) as u8;
                            let cnt = (sli.sampleLocationsCount as usize).min(4);
                            for j in 0..cnt {
                                let loc = &*sli.pSampleLocations.add(j);
                                subpass_sample_locs[sp_i][j] = [loc.x, loc.y];
                            }
                            subpass_sample_locs_count[sp_i] = n;
                            subpass_sample_loc_mask |= 1u32 << sp_i;
                            has_subpass_sample_locations = 1;
                        }
                    }
                }
            } else if (*node).sType == sys::VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO {
                let abi = &*(node as *const sys::VkRenderPassAttachmentBeginInfo);
                if !abi.pAttachments.is_null() && abi.attachmentCount > 0 {
                    let cnt = abi.attachmentCount as usize;
                    override_attachment_count = cnt as u32;
                    for k in 0..cnt.min(16) {
                        override_attachments[k] =
                            GenHandle::from_raw_handle(*abi.pAttachments.add(k)).0;
                    }
                    if cnt > 16 {
                        extra_override_attachments.clear();
                        extra_override_attachments.reserve(cnt - 16);
                        for k in 16..cnt {
                            extra_override_attachments
                                .push(GenHandle::from_raw_handle(*abi.pAttachments.add(k)).0);
                        }
                    }
                }
            }
        });
        let payload = CmdBeginRenderPassPayload {
            render_pass: GenHandle::from_raw_handle(bi.renderPass).0,
            framebuffer: GenHandle::from_raw_handle(bi.framebuffer).0,
            render_area: [
                bi.renderArea.offset.x,
                bi.renderArea.offset.y,
                bi.renderArea.extent.width as i32,
                bi.renderArea.extent.height as i32,
            ],
            clear_value_count: total_clear_count as u32,
            has_subpass_sample_locations,
            clear_values,
            subpass_sample_loc_mask,
            override_attachment_count,
            override_attachments,
            subpass_sample_locs_count,
            subpass_sample_locs,
        };
        if total_clear_count > 16 || !extra_override_attachments.is_empty() {
            let extra_cv = total_clear_count.saturating_sub(16);
            let mut extra_bytes =
                Vec::with_capacity(extra_cv * 16 + extra_override_attachments.len() * 8);
            for i in 16..total_clear_count {
                let u = (*bi.pClearValues.add(i)).color.uint32;
                for word in u {
                    extra_bytes.extend_from_slice(&word.to_ne_bytes());
                }
            }
            for h in &extra_override_attachments {
                extra_bytes.extend_from_slice(&h.to_ne_bytes());
            }
            let _ = cb
                .tokens
                .push_pod_with_bytes(CmdOpcode::BeginRenderPass, 1, &payload, &extra_bytes);
        } else {
            let _ = cb.tokens.push_pod(CmdOpcode::BeginRenderPass, 0, &payload);
        }
    }

    unsafe fn cmd_begin_render_pass2(
        command_buffer: sys::VkCommandBuffer,
        p_render_pass_begin: *const sys::VkRenderPassBeginInfo,
        _p_subpass_begin_info: *const sys::VkSubpassBeginInfo,
    ) {
        Self::cmd_begin_render_pass(
            command_buffer,
            p_render_pass_begin,
            sys::VK_SUBPASS_CONTENTS_INLINE,
        );
    }

    unsafe fn cmd_next_subpass(
        command_buffer: sys::VkCommandBuffer,
        _contents: sys::VkSubpassContents,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::NextSubpass, 0, &());
    }

    unsafe fn cmd_next_subpass2(
        command_buffer: sys::VkCommandBuffer,
        _p_subpass_begin_info: *const sys::VkSubpassBeginInfo,
        _p_subpass_end_info: *const sys::VkSubpassEndInfo,
    ) {
        Self::cmd_next_subpass(command_buffer, sys::VK_SUBPASS_CONTENTS_INLINE);
    }

    unsafe fn cmd_end_render_pass(command_buffer: sys::VkCommandBuffer) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::EndRenderPass, 0, &());
    }

    unsafe fn cmd_end_render_pass2(
        command_buffer: sys::VkCommandBuffer,
        _p_subpass_end_info: *const sys::VkSubpassEndInfo,
    ) {
        Self::cmd_end_render_pass(command_buffer);
    }

    unsafe fn cmd_begin_rendering(
        command_buffer: sys::VkCommandBuffer,
        p_rendering_info: *const sys::VkRenderingInfo,
    ) {
        if command_buffer.is_null() || p_rendering_info.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let ri = &*p_rendering_info;
        let mut payload = CmdBeginRenderingPayload {
            color_image_views: [0; 8],
            color_resolve_views: [0; 8],
            color_resolve_modes: [sys::VK_RESOLVE_MODE_NONE as u32; 8],
            color_store_ops: [sys::VK_ATTACHMENT_STORE_OP_STORE as u32; 8],
            depth_image_view: 0,
            depth_resolve_view: 0,
            stencil_resolve_view: 0,
            depth_resolve_mode: sys::VK_RESOLVE_MODE_NONE as u32,
            stencil_resolve_mode: sys::VK_RESOLVE_MODE_NONE as u32,
            depth_store_op: sys::VK_ATTACHMENT_STORE_OP_STORE as u32,
            stencil_store_op: sys::VK_ATTACHMENT_STORE_OP_STORE as u32,
            render_area: [
                ri.renderArea.offset.x,
                ri.renderArea.offset.y,
                ri.renderArea.extent.width as i32,
                ri.renderArea.extent.height as i32,
            ],
            color_count: 0,
            color_load_ops: [sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32; 8],
            depth_load_op: sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32,
            stencil_load_op: sys::VK_ATTACHMENT_LOAD_OP_DONT_CARE as u32,
            clear_stencil: 0,
            clear_colors: [[0.0; 4]; 8],
            clear_depth: 1.0,
            has_depth: 0,
            has_stencil: 0,
            layer_count: ri.layerCount.max(1),
            rendering_flags: ri.flags,
            view_mask: ri.viewMask,
        };
        if ri.colorAttachmentCount > 0 && !ri.pColorAttachments.is_null() {
            let n = (ri.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
            payload.color_count = n as u32;
            for i in 0..n {
                let ca = &*ri.pColorAttachments.add(i);
                if !ca.imageView.is_null() {
                    payload.color_image_views[i] = GenHandle::from_raw_handle(ca.imageView).0;
                    payload.color_load_ops[i] = ca.loadOp as u32;
                    payload.color_store_ops[i] = ca.storeOp as u32;
                    payload.clear_colors[i] = ca.clearValue.color.float32;
                    if ca.resolveMode != sys::VK_RESOLVE_MODE_NONE && !ca.resolveImageView.is_null()
                    {
                        payload.color_resolve_views[i] =
                            GenHandle::from_raw_handle(ca.resolveImageView).0;
                        payload.color_resolve_modes[i] = ca.resolveMode as u32;
                    }
                }
            }
        }
        if !ri.pDepthAttachment.is_null() {
            let da = &*ri.pDepthAttachment;
            if !da.imageView.is_null() {
                payload.depth_image_view = GenHandle::from_raw_handle(da.imageView).0;
                payload.depth_load_op = da.loadOp as u32;
                payload.depth_store_op = da.storeOp as u32;
                payload.clear_depth = da.clearValue.depthStencil.depth;
                payload.clear_stencil = da.clearValue.depthStencil.stencil;
                payload.has_depth = 1;
                if da.resolveMode != sys::VK_RESOLVE_MODE_NONE && !da.resolveImageView.is_null() {
                    payload.depth_resolve_view =
                        GenHandle::from_raw_handle(da.resolveImageView).0;
                    payload.depth_resolve_mode = da.resolveMode as u32;
                }
            }
        }
        if !ri.pStencilAttachment.is_null() {
            let sa = &*ri.pStencilAttachment;
            if !sa.imageView.is_null() {
                if payload.has_depth == 0 {
                    payload.depth_image_view = GenHandle::from_raw_handle(sa.imageView).0;
                }
                payload.has_stencil = 1;
                payload.stencil_load_op = sa.loadOp as u32;
                payload.stencil_store_op = sa.storeOp as u32;
                payload.clear_stencil = sa.clearValue.depthStencil.stencil;
                if sa.resolveMode != sys::VK_RESOLVE_MODE_NONE && !sa.resolveImageView.is_null() {
                    payload.stencil_resolve_view =
                        GenHandle::from_raw_handle(sa.resolveImageView).0;
                    payload.stencil_resolve_mode = sa.resolveMode as u32;
                }
            }
        }
        let _ = cb.tokens.push_pod(CmdOpcode::BeginRendering, 0, &payload);
    }

    unsafe fn cmd_end_rendering(command_buffer: sys::VkCommandBuffer) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::EndRendering, 0, &());
    }

    unsafe fn cmd_end_rendering2_khr(
        command_buffer: sys::VkCommandBuffer,
        _p_rendering_end_info: *const sys::VkRenderingEndInfoKHR,
    ) {
        Self::cmd_end_rendering(command_buffer);
    }

    unsafe fn cmd_set_viewport(
        command_buffer: sys::VkCommandBuffer,
        _first_viewport: u32,
        viewport_count: u32,
        p_viewports: *const sys::VkViewport,
    ) {
        if command_buffer.is_null() || p_viewports.is_null() || viewport_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let vp = &*p_viewports;
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetViewport,
            0,
            &CmdSetViewportPayload {
                x: vp.x,
                y: vp.y,
                width: vp.width,
                height: vp.height,
                min_depth: vp.minDepth,
                max_depth: vp.maxDepth,
            },
        );
    }

    unsafe fn cmd_set_scissor(
        command_buffer: sys::VkCommandBuffer,
        _first_scissor: u32,
        scissor_count: u32,
        p_scissors: *const sys::VkRect2D,
    ) {
        if command_buffer.is_null() || p_scissors.is_null() || scissor_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let sc = &*p_scissors;
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetScissor,
            0,
            &CmdSetScissorPayload {
                x: sc.offset.x,
                y: sc.offset.y,
                width: sc.extent.width,
                height: sc.extent.height,
            },
        );
    }

    unsafe fn cmd_set_cull_mode(
        command_buffer: sys::VkCommandBuffer,
        cull_mode: sys::VkCullModeFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::SetCullMode, 0, &cull_mode);
    }

    unsafe fn cmd_set_front_face(
        command_buffer: sys::VkCommandBuffer,
        front_face: sys::VkFrontFace,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let raw = front_face as u32;
        let _ = cb.tokens.push_pod(CmdOpcode::SetFrontFace, 0, &raw);
    }

    unsafe fn cmd_set_blend_constants(
        command_buffer: sys::VkCommandBuffer,
        blend_constants: *const f32,
    ) {
        if command_buffer.is_null() || blend_constants.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let bc = [
            *blend_constants,
            *blend_constants.add(1),
            *blend_constants.add(2),
            *blend_constants.add(3),
        ];
        let _ = cb.tokens.push_pod(CmdOpcode::SetBlendConstants, 0, &bc);
    }

    unsafe fn cmd_set_line_width(command_buffer: sys::VkCommandBuffer, line_width: f32) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(CmdOpcode::SetLineWidth, 0, &line_width);
    }

    unsafe fn cmd_set_line_stipple(
        command_buffer: sys::VkCommandBuffer,
        line_stipple_factor: u32,
        line_stipple_pattern: u16,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetLineStipple,
            0,
            &CmdSetLineStipplePayload {
                factor: line_stipple_factor.max(1),
                pattern: line_stipple_pattern,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_set_line_stipple_enable_ext(
        command_buffer: sys::VkCommandBuffer,
        stippled_line_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetLineStippleEnableEXT, 0, &stippled_line_enable);
    }

    unsafe fn cmd_set_rendering_attachment_locations(
        command_buffer: sys::VkCommandBuffer,
        p_location_info: *const sys::VkRenderingAttachmentLocationInfo,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let mut payload = CmdSetRenderingAttachmentLocationsPayload {
            has_locations: 0,
            count: 0,
            locations: [0, 1, 2, 3, 4, 5, 6, 7],
        };
        if !p_location_info.is_null() {
            let info = &*p_location_info;
            if !info.pColorAttachmentLocations.is_null() {
                let cnt = (info.colorAttachmentCount as usize).min(MAX_COLOR_ATTACHMENTS);
                payload.has_locations = 1;
                payload.count = cnt as u32;
                for k in 0..cnt {
                    payload.locations[k] = *info.pColorAttachmentLocations.add(k);
                }
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetRenderingAttachmentLocations, 0, &payload);
    }

    unsafe fn cmd_set_rendering_input_attachment_indices(
        command_buffer: sys::VkCommandBuffer,
        _p_input_attachment_index_info: *const sys::VkRenderingInputAttachmentIndexInfo,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetRenderingInputAttachmentIndices, 0, &0u32);
    }

    unsafe fn cmd_set_depth_bias(
        command_buffer: sys::VkCommandBuffer,
        depth_bias_constant_factor: f32,
        depth_bias_clamp: f32,
        depth_bias_slope_factor: f32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetDepthBias,
            0,
            &CmdSetDepthBiasPayload {
                constant_factor: depth_bias_constant_factor,
                clamp: depth_bias_clamp,
                slope_factor: depth_bias_slope_factor,
            },
        );
    }

    unsafe fn cmd_set_stencil_compare_mask(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        compare_mask: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetStencilCompareMask,
            0,
            &CmdSetStencilFaceValPayload {
                face_mask,
                value: compare_mask,
            },
        );
    }

    unsafe fn cmd_set_stencil_write_mask(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        write_mask: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetStencilWriteMask,
            0,
            &CmdSetStencilFaceValPayload {
                face_mask,
                value: write_mask,
            },
        );
    }

    unsafe fn cmd_set_stencil_reference(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        reference: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetStencilReference,
            0,
            &CmdSetStencilFaceValPayload {
                face_mask,
                value: reference,
            },
        );
    }

    unsafe fn cmd_set_primitive_topology(
        command_buffer: sys::VkCommandBuffer,
        primitive_topology: sys::VkPrimitiveTopology,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let raw = primitive_topology as u32;
        let _ = cb.tokens.push_pod(CmdOpcode::SetPrimitiveTopology, 0, &raw);
    }

    unsafe fn cmd_set_viewport_with_count(
        command_buffer: sys::VkCommandBuffer,
        viewport_count: u32,
        p_viewports: *const sys::VkViewport,
    ) {
        Self::cmd_set_viewport(command_buffer, 0, viewport_count, p_viewports);
    }

    unsafe fn cmd_set_scissor_with_count(
        command_buffer: sys::VkCommandBuffer,
        scissor_count: u32,
        p_scissors: *const sys::VkRect2D,
    ) {
        Self::cmd_set_scissor(command_buffer, 0, scissor_count, p_scissors);
    }

    unsafe fn cmd_set_depth_test_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_test_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetDepthTestEnable, 0, &depth_test_enable);
    }

    unsafe fn cmd_set_depth_write_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_write_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetDepthWriteEnable, 0, &depth_write_enable);
    }

    unsafe fn cmd_set_depth_compare_op(
        command_buffer: sys::VkCommandBuffer,
        depth_compare_op: sys::VkCompareOp,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let raw = depth_compare_op as u32;
        let _ = cb.tokens.push_pod(CmdOpcode::SetDepthCompareOp, 0, &raw);
    }

    unsafe fn cmd_set_stencil_test_enable(
        command_buffer: sys::VkCommandBuffer,
        stencil_test_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetStencilTestEnable, 0, &stencil_test_enable);
    }

    unsafe fn cmd_set_stencil_op(
        command_buffer: sys::VkCommandBuffer,
        face_mask: sys::VkStencilFaceFlags,
        fail_op: sys::VkStencilOp,
        pass_op: sys::VkStencilOp,
        depth_fail_op: sys::VkStencilOp,
        compare_op: sys::VkCompareOp,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetStencilOp,
            0,
            &CmdSetStencilOpPayload {
                face_mask,
                fail_op: fail_op as u32,
                pass_op: pass_op as u32,
                depth_fail_op: depth_fail_op as u32,
                compare_op: compare_op as u32,
            },
        );
    }

    unsafe fn cmd_set_rasterizer_discard_enable(
        command_buffer: sys::VkCommandBuffer,
        rasterizer_discard_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetRasterizerDiscardEnable,
            0,
            &rasterizer_discard_enable,
        );
    }

    unsafe fn cmd_set_depth_bias_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_bias_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetDepthBiasEnable, 0, &depth_bias_enable);
    }

    unsafe fn cmd_set_primitive_restart_enable(
        command_buffer: sys::VkCommandBuffer,
        primitive_restart_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetPrimitiveRestartEnable,
            0,
            &primitive_restart_enable,
        );
    }

    unsafe fn cmd_set_depth_bounds(
        command_buffer: sys::VkCommandBuffer,
        min_depth_bounds: f32,
        max_depth_bounds: f32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetDepthBounds,
            0,
            &CmdSetDepthBoundsPayload {
                min_depth_bounds,
                max_depth_bounds,
            },
        );
    }

    unsafe fn cmd_set_depth_bounds_test_enable(
        command_buffer: sys::VkCommandBuffer,
        depth_bounds_test_enable: sys::VkBool32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetDepthBoundsTestEnable,
            0,
            &depth_bounds_test_enable,
        );
    }

    unsafe fn cmd_set_logic_op_ext(
        command_buffer: sys::VkCommandBuffer,
        logic_op: sys::VkLogicOp,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let raw = logic_op as u32;
        let _ = cb.tokens.push_pod(CmdOpcode::SetLogicOpEXT, 0, &raw);
    }

    unsafe fn cmd_set_patch_control_points_ext(
        command_buffer: sys::VkCommandBuffer,
        patch_control_points: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetPatchControlPointsEXT,
            0,
            &patch_control_points,
        );
    }

    unsafe fn cmd_set_vertex_input_ext(
        command_buffer: sys::VkCommandBuffer,
        vertex_binding_description_count: u32,
        p_vertex_binding_descriptions: *const sys::VkVertexInputBindingDescription2EXT,
        vertex_attribute_description_count: u32,
        p_vertex_attribute_descriptions: *const sys::VkVertexInputAttributeDescription2EXT,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let b_cnt = if p_vertex_binding_descriptions.is_null() {
            0
        } else {
            vertex_binding_description_count.min(16)
        };
        let a_cnt = if p_vertex_attribute_descriptions.is_null() {
            0
        } else {
            vertex_attribute_description_count.min(16)
        };
        let mut payload = CmdSetVertexInputPayload {
            binding_count: b_cnt,
            attr_count: a_cnt,
            bindings: [DynVertexBinding::default(); 16],
            attrs: [DynVertexAttr::default(); 16],
        };
        for i in 0..b_cnt as usize {
            let b = &*p_vertex_binding_descriptions.add(i);
            payload.bindings[i] = DynVertexBinding {
                binding: b.binding,
                stride: b.stride,
                input_rate: b.inputRate as u32,
                divisor: b.divisor,
            };
        }
        for i in 0..a_cnt as usize {
            let a = &*p_vertex_attribute_descriptions.add(i);
            payload.attrs[i] = DynVertexAttr {
                location: a.location,
                binding: a.binding,
                format: a.format as u32,
                offset: a.offset,
            };
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::SetVertexInputEXT, 0, &payload);
    }

    unsafe fn cmd_bind_vertex_buffers2(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
        p_sizes: *const sys::VkDeviceSize,
        p_strides: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(16);
        let mut payload = CmdBindVertexBuffers2Payload {
            first_binding,
            binding_count: count,
            has_sizes: u32::from(!p_sizes.is_null()),
            has_strides: u32::from(!p_strides.is_null()),
            buffers: [0; 16],
            offsets: [0; 16],
            sizes: [u64::MAX; 16],
            strides: [0; 16],
        };
        for i in 0..count as usize {
            payload.buffers[i] = GenHandle::from_raw_handle(*p_buffers.add(i)).0;
            payload.offsets[i] = *p_offsets.add(i);
            if !p_sizes.is_null() {
                payload.sizes[i] = *p_sizes.add(i);
            }
            if !p_strides.is_null() {
                payload.strides[i] = *p_strides.add(i);
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindVertexBuffers2, 0, &payload);
    }

    unsafe fn cmd_bind_vertex_buffers(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() || p_buffers.is_null() || p_offsets.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(16);
        let mut payload = CmdBindVertexBuffersPayload {
            first_binding,
            binding_count: count,
            buffers: [0; 16],
            offsets: [0; 16],
        };
        for i in 0..count as usize {
            payload.buffers[i] = GenHandle::from_raw_handle(*p_buffers.add(i)).0;
            payload.offsets[i] = *p_offsets.add(i);
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindVertexBuffers, 0, &payload);
    }

    unsafe fn cmd_bind_index_buffer(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        index_type: sys::VkIndexType,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindIndexBuffer,
            0,
            &CmdBindIndexBufferPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                size: u64::MAX,
                index_type: index_type as u32,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_bind_index_buffer2(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
        index_type: sys::VkIndexType,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindIndexBuffer2,
            0,
            &CmdBindIndexBufferPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                size,
                index_type: index_type as u32,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_copy_image_to_buffer(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_buffer: sys::VkBuffer,
        region_count: u32,
        p_regions: *const sys::VkBufferImageCopy,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(src_image).0;
        let buf_h = GenHandle::from_raw_handle(dst_buffer).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImageToBuffer,
                0,
                &CmdCopyImageToBufferPayload {
                    src_image: img_h,
                    dst_buffer: buf_h,
                    buffer_offset: r.bufferOffset,
                    buffer_row_length: r.bufferRowLength,
                    buffer_image_height: r.bufferImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [r.imageExtent.width, r.imageExtent.height, r.imageExtent.depth],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    unsafe fn cmd_copy_image_to_buffer2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_image_to_buffer_info: *const sys::VkCopyImageToBufferInfo2,
    ) {
        if command_buffer.is_null() || p_copy_image_to_buffer_info.is_null() {
            return;
        }
        let info = &*p_copy_image_to_buffer_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(info.srcImage).0;
        let buf_h = GenHandle::from_raw_handle(info.dstBuffer).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImageToBuffer2,
                0,
                &CmdCopyImageToBufferPayload {
                    src_image: img_h,
                    dst_buffer: buf_h,
                    buffer_offset: r.bufferOffset,
                    buffer_row_length: r.bufferRowLength,
                    buffer_image_height: r.bufferImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [r.imageExtent.width, r.imageExtent.height, r.imageExtent.depth],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    unsafe fn cmd_copy_buffer_to_image(
        command_buffer: sys::VkCommandBuffer,
        src_buffer: sys::VkBuffer,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkBufferImageCopy,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let buf_h = GenHandle::from_raw_handle(src_buffer).0;
        let img_h = GenHandle::from_raw_handle(dst_image).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyBufferToImage,
                0,
                &CmdCopyBufferToImagePayload {
                    src_buffer: buf_h,
                    dst_image: img_h,
                    buffer_offset: r.bufferOffset,
                    buffer_row_length: r.bufferRowLength,
                    buffer_image_height: r.bufferImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [r.imageExtent.width, r.imageExtent.height, r.imageExtent.depth],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    unsafe fn cmd_copy_buffer_to_image2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_buffer_to_image_info: *const sys::VkCopyBufferToImageInfo2,
    ) {
        if command_buffer.is_null() || p_copy_buffer_to_image_info.is_null() {
            return;
        }
        let info = &*p_copy_buffer_to_image_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let buf_h = GenHandle::from_raw_handle(info.srcBuffer).0;
        let img_h = GenHandle::from_raw_handle(info.dstImage).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyBufferToImage2,
                0,
                &CmdCopyBufferToImagePayload {
                    src_buffer: buf_h,
                    dst_image: img_h,
                    buffer_offset: r.bufferOffset,
                    buffer_row_length: r.bufferRowLength,
                    buffer_image_height: r.bufferImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [r.imageExtent.width, r.imageExtent.height, r.imageExtent.depth],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    unsafe fn cmd_copy_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageCopy,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(src_image).0;
        let dst_h = GenHandle::from_raw_handle(dst_image).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImage,
                0,
                &CmdCopyImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount,
                    dst_layer_count: r.dstSubresource.layerCount,
                    src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                    dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                    extent: [r.extent.width, r.extent.height, r.extent.depth],
                    src_aspect_mask: r.srcSubresource.aspectMask as u16,
                    dst_aspect_mask: r.dstSubresource.aspectMask as u16,
                },
            );
        }
    }

    unsafe fn cmd_copy_image2(
        command_buffer: sys::VkCommandBuffer,
        p_copy_image_info: *const sys::VkCopyImageInfo2,
    ) {
        if command_buffer.is_null() || p_copy_image_info.is_null() {
            return;
        }
        let info = &*p_copy_image_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(info.srcImage).0;
        let dst_h = GenHandle::from_raw_handle(info.dstImage).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImage2,
                0,
                &CmdCopyImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount,
                    dst_layer_count: r.dstSubresource.layerCount,
                    src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                    dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                    extent: [r.extent.width, r.extent.height, r.extent.depth],
                    src_aspect_mask: r.srcSubresource.aspectMask as u16,
                    dst_aspect_mask: r.dstSubresource.aspectMask as u16,
                },
            );
        }
    }

    unsafe fn cmd_blit_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageBlit,
        filter: sys::VkFilter,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(src_image).0;
        let dst_h = GenHandle::from_raw_handle(dst_image).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::BlitImage,
                0,
                &CmdBlitImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount.min(r.dstSubresource.layerCount),
                    filter: filter as u32,
                    src_offsets: [
                        [r.srcOffsets[0].x, r.srcOffsets[0].y, r.srcOffsets[0].z],
                        [r.srcOffsets[1].x, r.srcOffsets[1].y, r.srcOffsets[1].z],
                    ],
                    dst_offsets: [
                        [r.dstOffsets[0].x, r.dstOffsets[0].y, r.dstOffsets[0].z],
                        [r.dstOffsets[1].x, r.dstOffsets[1].y, r.dstOffsets[1].z],
                    ],
                },
            );
        }
    }

    unsafe fn cmd_blit_image2(
        command_buffer: sys::VkCommandBuffer,
        p_blit_image_info: *const sys::VkBlitImageInfo2,
    ) {
        if command_buffer.is_null() || p_blit_image_info.is_null() {
            return;
        }
        let info = &*p_blit_image_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(info.srcImage).0;
        let dst_h = GenHandle::from_raw_handle(info.dstImage).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::BlitImage2,
                0,
                &CmdBlitImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount.min(r.dstSubresource.layerCount),
                    filter: info.filter as u32,
                    src_offsets: [
                        [r.srcOffsets[0].x, r.srcOffsets[0].y, r.srcOffsets[0].z],
                        [r.srcOffsets[1].x, r.srcOffsets[1].y, r.srcOffsets[1].z],
                    ],
                    dst_offsets: [
                        [r.dstOffsets[0].x, r.dstOffsets[0].y, r.dstOffsets[0].z],
                        [r.dstOffsets[1].x, r.dstOffsets[1].y, r.dstOffsets[1].z],
                    ],
                },
            );
        }
    }

    unsafe fn cmd_resolve_image(
        command_buffer: sys::VkCommandBuffer,
        src_image: sys::VkImage,
        _src_image_layout: sys::VkImageLayout,
        dst_image: sys::VkImage,
        _dst_image_layout: sys::VkImageLayout,
        region_count: u32,
        p_regions: *const sys::VkImageResolve,
    ) {
        if command_buffer.is_null() || p_regions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(src_image).0;
        let dst_h = GenHandle::from_raw_handle(dst_image).0;
        for i in 0..region_count as usize {
            let r = &*p_regions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::ResolveImage,
                0,
                &CmdResolveImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount,
                    dst_layer_count: r.dstSubresource.layerCount,
                    src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                    dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                    extent: [r.extent.width, r.extent.height, r.extent.depth],
                    aspect_mask: r.srcSubresource.aspectMask,
                    resolve_mode: 0,
                    stencil_resolve_mode: 0,
                    resolve_flags: 0,
                    _pad3: 0,
                },
            );
        }
    }

    unsafe fn cmd_resolve_image2(
        command_buffer: sys::VkCommandBuffer,
        p_resolve_image_info: *const sys::VkResolveImageInfo2,
    ) {
        if command_buffer.is_null() || p_resolve_image_info.is_null() {
            return;
        }
        let info = &*p_resolve_image_info;
        if info.pRegions.is_null() {
            return;
        }
        let mut resolve_mode = 0u32;
        let mut stencil_resolve_mode = 0u32;
        let mut resolve_flags = 0u32;
        walk_pnext(info.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_RESOLVE_IMAGE_MODE_INFO_KHR {
                let mi = &*(node as *const sys::VkResolveImageModeInfoKHR);
                resolve_mode = mi.resolveMode as u32;
                stencil_resolve_mode = mi.stencilResolveMode as u32;
                resolve_flags = mi.flags;
            }
        });
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let src_h = GenHandle::from_raw_handle(info.srcImage).0;
        let dst_h = GenHandle::from_raw_handle(info.dstImage).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::ResolveImage2,
                0,
                &CmdResolveImagePayload {
                    src_image: src_h,
                    dst_image: dst_h,
                    src_mip_level: r.srcSubresource.mipLevel,
                    src_base_layer: r.srcSubresource.baseArrayLayer,
                    dst_mip_level: r.dstSubresource.mipLevel,
                    dst_base_layer: r.dstSubresource.baseArrayLayer,
                    layer_count: r.srcSubresource.layerCount,
                    dst_layer_count: r.dstSubresource.layerCount,
                    src_offset: [r.srcOffset.x, r.srcOffset.y, r.srcOffset.z],
                    dst_offset: [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z],
                    extent: [r.extent.width, r.extent.height, r.extent.depth],
                    aspect_mask: r.srcSubresource.aspectMask,
                    resolve_mode,
                    stencil_resolve_mode,
                    resolve_flags,
                    _pad3: 0,
                },
            );
        }
    }

    unsafe fn cmd_set_sample_locations_ext(
        command_buffer: sys::VkCommandBuffer,
        p_sample_locations_info: *const sys::VkSampleLocationsInfoEXT,
    ) {
        if command_buffer.is_null() || p_sample_locations_info.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let sli = &*p_sample_locations_info;
        let mut coords = [[0.5f32; 2]; 4];
        if !sli.pSampleLocations.is_null() {
            let cnt = (sli.sampleLocationsCount as usize).min(4);
            for i in 0..cnt {
                let loc = &*sli.pSampleLocations.add(i);
                coords[i] = [loc.x, loc.y];
            }
        }
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetSampleLocationsEXT,
            0,
            &CmdSetSampleLocationsPayload {
                samples_per_pixel: sli.sampleLocationsPerPixel.clamp(1, 4),
                _pad: 0,
                coords,
            },
        );
    }

    unsafe fn cmd_update_buffer(
        command_buffer: sys::VkCommandBuffer,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        data_size: sys::VkDeviceSize,
        p_data: *const c_void,
    ) {
        if command_buffer.is_null() || p_data.is_null() || data_size == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let buf_h = GenHandle::from_raw_handle(dst_buffer).0;
        let bytes = core::slice::from_raw_parts(p_data as *const u8, data_size as usize);
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let chunk = (bytes.len() - cursor).min(4096);
            let hdr = CmdUpdateBufferHeader {
                dst_buffer: buf_h,
                dst_offset: dst_offset + cursor as u64,
                data_size: chunk as u32,
                _pad: 0,
            };
            if !cb
                .tokens
                .push_pod_with_bytes(CmdOpcode::UpdateBuffer, 0, &hdr, &bytes[cursor..cursor + chunk])
            {
                break;
            }
            cursor += chunk;
        }
    }

    unsafe fn cmd_clear_color_image(
        command_buffer: sys::VkCommandBuffer,
        image: sys::VkImage,
        _image_layout: sys::VkImageLayout,
        p_color: *const sys::VkClearColorValue,
        range_count: u32,
        p_ranges: *const sys::VkImageSubresourceRange,
    ) {
        if command_buffer.is_null() || p_color.is_null() || p_ranges.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(image).0;
        let color = (*p_color).float32;
        for i in 0..range_count as usize {
            let r = &*p_ranges.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::ClearColorImage,
                0,
                &CmdClearColorImagePayload {
                    image: img_h,
                    color,
                    base_mip_level: r.baseMipLevel,
                    level_count: r.levelCount,
                    base_array_layer: r.baseArrayLayer,
                    layer_count: r.layerCount,
                },
            );
        }
    }

    unsafe fn cmd_clear_depth_stencil_image(
        command_buffer: sys::VkCommandBuffer,
        image: sys::VkImage,
        _image_layout: sys::VkImageLayout,
        p_depth_stencil: *const sys::VkClearDepthStencilValue,
        range_count: u32,
        p_ranges: *const sys::VkImageSubresourceRange,
    ) {
        if command_buffer.is_null() || p_depth_stencil.is_null() || p_ranges.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(image).0;
        let ds = &*p_depth_stencil;
        for i in 0..range_count as usize {
            let r = &*p_ranges.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::ClearDepthStencilImage,
                0,
                &CmdClearDepthStencilImagePayload {
                    image: img_h,
                    depth: ds.depth,
                    stencil: ds.stencil,
                    aspect_mask: r.aspectMask,
                    base_mip_level: r.baseMipLevel,
                    level_count: r.levelCount,
                    base_array_layer: r.baseArrayLayer,
                    layer_count: r.layerCount,
                },
            );
        }
    }

    unsafe fn cmd_clear_attachments(
        command_buffer: sys::VkCommandBuffer,
        attachment_count: u32,
        p_attachments: *const sys::VkClearAttachment,
        rect_count: u32,
        p_rects: *const sys::VkClearRect,
    ) {
        if command_buffer.is_null()
            || p_attachments.is_null()
            || p_rects.is_null()
            || attachment_count == 0
            || rect_count == 0
        {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let total_atts = attachment_count as usize;
        let total_rects = rect_count as usize;
        let mut att_base = 0usize;
        while att_base < total_atts {
            let a_chunk = (total_atts - att_base).min(9);
            let mut rect_base = 0usize;
            while rect_base < total_rects {
                let r_chunk = (total_rects - rect_base).min(16);
                let mut payload = CmdClearAttachmentsPayload {
                    attachment_count: a_chunk as u32,
                    rect_count: r_chunk as u32,
                    attachments: [ClearAttachmentEntry::default(); 9],
                    rects: [[0; 4]; 16],
                    rect_layers: [[0, 1]; 16],
                };
                for i in 0..a_chunk {
                    let a = &*p_attachments.add(att_base + i);
                    payload.attachments[i] = ClearAttachmentEntry {
                        aspect_mask: a.aspectMask,
                        color_attachment: a.colorAttachment,
                        clear_color: a.clearValue.color.float32,
                        clear_depth: a.clearValue.depthStencil.depth,
                        clear_stencil: a.clearValue.depthStencil.stencil,
                    };
                }
                for j in 0..r_chunk {
                    let r = &*p_rects.add(rect_base + j);
                    payload.rects[j] = [
                        r.rect.offset.x,
                        r.rect.offset.y,
                        r.rect.extent.width as i32,
                        r.rect.extent.height as i32,
                    ];
                    payload.rect_layers[j] = [r.baseArrayLayer, r.layerCount.max(1)];
                }
                let _ = cb.tokens.push_pod(CmdOpcode::ClearAttachments, 0, &payload);
                rect_base += r_chunk;
            }
            att_base += a_chunk;
        }
    }

    unsafe fn cmd_dispatch(
        command_buffer: sys::VkCommandBuffer,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::Dispatch,
            0,
            &CmdDispatchPayload {
                group_count_x,
                group_count_y,
                group_count_z,
            },
        );
    }

    unsafe fn cmd_dispatch_base(
        command_buffer: sys::VkCommandBuffer,
        base_group_x: u32,
        base_group_y: u32,
        base_group_z: u32,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DispatchBase,
            0,
            &CmdDispatchBasePayload {
                base_group_x,
                base_group_y,
                base_group_z,
                group_count_x,
                group_count_y,
                group_count_z,
            },
        );
    }

    unsafe fn cmd_dispatch_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DispatchIndirect,
            0,
            &CmdDispatchIndirectPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
            },
        );
    }

    unsafe fn cmd_draw_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirect,
            0,
            &CmdDrawIndirectPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                draw_count,
                stride,
            },
        );
    }

    unsafe fn cmd_draw_indexed_indirect(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexedIndirect,
            0,
            &CmdDrawIndirectPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                draw_count,
                stride,
            },
        );
    }

    unsafe fn cmd_draw_indirect_count(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        count_buffer: sys::VkBuffer,
        count_buffer_offset: sys::VkDeviceSize,
        max_draw_count: u32,
        stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirectCount,
            0,
            &CmdDrawIndirectCountPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                count_buffer: GenHandle::from_raw_handle(count_buffer).0,
                count_buffer_offset,
                max_draw_count,
                stride,
            },
        );
    }

    unsafe fn cmd_draw_indexed_indirect_count(
        command_buffer: sys::VkCommandBuffer,
        buffer: sys::VkBuffer,
        offset: sys::VkDeviceSize,
        count_buffer: sys::VkBuffer,
        count_buffer_offset: sys::VkDeviceSize,
        max_draw_count: u32,
        stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexedIndirectCount,
            0,
            &CmdDrawIndirectCountPayload {
                buffer: GenHandle::from_raw_handle(buffer).0,
                offset,
                count_buffer: GenHandle::from_raw_handle(count_buffer).0,
                count_buffer_offset,
                max_draw_count,
                stride,
            },
        );
    }

    // ------------------------------------------------------------------------
    // Secondary Command Buffers, Query Pools & Events
    // ------------------------------------------------------------------------

    unsafe fn cmd_execute_commands(
        command_buffer: sys::VkCommandBuffer,
        command_buffer_count: u32,
        p_command_buffers: *const sys::VkCommandBuffer,
    ) {
        if command_buffer.is_null() || p_command_buffers.is_null() || command_buffer_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let mut idx = 0usize;
        let total = command_buffer_count as usize;
        while idx < total {
            let chunk = (total - idx).min(32);
            let mut payload = CmdExecuteCommandsPayload {
                count: chunk as u32,
                _pad: 0,
                cbs: [0u64; 32],
            };
            for i in 0..chunk {
                payload.cbs[i] = *p_command_buffers.add(idx + i) as u64;
            }
            let _ = cb.tokens.push_pod(CmdOpcode::ExecuteCommands, 0, &payload);
            idx += chunk;
        }
    }

    unsafe fn create_query_pool(
        device: sys::VkDevice,
        p_create_info: *const sys::VkQueryPoolCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_query_pool: *mut sys::VkQueryPool,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_query_pool.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let ci = &*p_create_info;
        let dev = &*(device as *const VrooomDevice);
        let mut pools = dev.pools.query_pools.lock().unwrap();
        let Some((slot, gen)) = pools.insert(Arc::new(QueryPoolState::new(
            ci.queryType,
            ci.queryCount,
            ci.pipelineStatistics,
        ))) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_query_pool = GenHandle::pack(HandleKind::QueryPool, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_query_pool(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || query_pool.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(query_pool);
        if h.matches_kind(HandleKind::QueryPool) {
            let _ = dev
                .pools
                .query_pools
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn reset_query_pool(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        if device.is_null() || query_pool.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(query_pool);
        if h.matches_kind(HandleKind::QueryPool) {
            let qp_opt = dev
                .pools
                .query_pools
                .lock()
                .unwrap()
                .get(h.slot(), h.generation())
                .cloned();
            if let Some(qp) = qp_opt {
                qp.reset(first_query, query_count);
            }
        }
    }

    unsafe fn get_query_pool_results(
        device: sys::VkDevice,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        data_size: usize,
        p_data: *mut c_void,
        stride: sys::VkDeviceSize,
        flags: sys::VkQueryResultFlags,
    ) -> sys::VkResult {
        if device.is_null() || query_pool.is_null() || p_data.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(query_pool);
        if !h.matches_kind(HandleKind::QueryPool) {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let qp_opt = dev
            .pools
            .query_pools
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(qp) = qp_opt else {
            return sys::VK_ERROR_DEVICE_LOST;
        };
        if (flags & sys::VK_QUERY_RESULT_WAIT_BIT) != 0
            && !qp.all_available(first_query, query_count)
        {
            let _ = Self::device_wait_idle(device);
        }
        qp.write_results(
            first_query,
            query_count,
            p_data as *mut u8,
            data_size,
            stride,
            flags,
        )
    }

    unsafe fn cmd_reset_query_pool(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::ResetQueryPool,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query,
                query_count,
                flags: 0,
                index: 0,
            },
        );
    }

    unsafe fn cmd_begin_query(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        flags: sys::VkQueryControlFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BeginQuery,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags,
                index: 0,
            },
        );
    }

    unsafe fn cmd_end_query(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::EndQuery,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags: 0,
                index: 0,
            },
        );
    }

    unsafe fn cmd_begin_query_indexed_ext(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        flags: sys::VkQueryControlFlags,
        index: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BeginQueryIndexedEXT,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags,
                index,
            },
        );
    }

    unsafe fn cmd_end_query_indexed_ext(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        query: u32,
        index: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::EndQueryIndexedEXT,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags: 0,
                index,
            },
        );
    }

    unsafe fn cmd_write_timestamp(
        command_buffer: sys::VkCommandBuffer,
        _pipeline_stage: sys::VkPipelineStageFlagBits,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::WriteTimestamp,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags: 0,
                index: 0,
            },
        );
    }

    unsafe fn cmd_write_timestamp2(
        command_buffer: sys::VkCommandBuffer,
        _stage: sys::VkPipelineStageFlags2,
        query_pool: sys::VkQueryPool,
        query: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::WriteTimestamp2,
            0,
            &CmdQueryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                first_query: query,
                query_count: 1,
                flags: 0,
                index: 0,
            },
        );
    }

    unsafe fn cmd_copy_query_pool_results(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        dst_buffer: sys::VkBuffer,
        dst_offset: sys::VkDeviceSize,
        stride: sys::VkDeviceSize,
        flags: sys::VkQueryResultFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyQueryPoolResults,
            0,
            &CmdCopyQueryPoolResultsPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                dst_buffer: GenHandle::from_raw_handle(dst_buffer).0,
                dst_offset,
                stride,
                first_query,
                query_count,
                flags,
                _pad: 0,
            },
        );
    }

    // ---- VK_KHR_device_address_commands ----

    unsafe fn cmd_bind_index_buffer3_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkBindIndexBuffer3InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::BindIndexBuffer3KHR,
            0,
            &CmdBindIndexBuffer3Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                index_type: info.indexType as u32,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_bind_vertex_buffers3_khr(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_binding_infos: *const sys::VkBindVertexBuffer3InfoKHR,
    ) {
        if command_buffer.is_null() || p_binding_infos.is_null() || binding_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(16);
        let mut payload = CmdBindVertexBuffers3Payload {
            first_binding,
            binding_count: count,
            set_stride_mask: 0,
            _pad: 0,
            addresses: [0; 16],
            sizes: [0; 16],
            strides: [0; 16],
        };
        for i in 0..count as usize {
            let bi = &*p_binding_infos.add(i);
            payload.addresses[i] = bi.addressRange.address;
            payload.sizes[i] = bi.addressRange.size;
            payload.strides[i] = bi.addressRange.stride;
            if bi.setStride != 0 {
                payload.set_stride_mask |= 1u32 << i;
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindVertexBuffers3KHR, 0, &payload);
    }

    unsafe fn cmd_draw_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirect2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirect2KHR,
            0,
            &CmdDrawIndirect2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                stride: info.addressRange.stride,
                draw_count: info.drawCount,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_draw_indexed_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirect2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexedIndirect2KHR,
            0,
            &CmdDrawIndirect2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                stride: info.addressRange.stride,
                draw_count: info.drawCount,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_draw_indirect_count2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirectCount2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirectCount2KHR,
            0,
            &CmdDrawIndirectCount2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                stride: info.addressRange.stride,
                count_address: info.countAddressRange.address,
                count_size: info.countAddressRange.size,
                max_draw_count: info.maxDrawCount,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_draw_indexed_indirect_count2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDrawIndirectCount2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndexedIndirectCount2KHR,
            0,
            &CmdDrawIndirectCount2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
                stride: info.addressRange.stride,
                count_address: info.countAddressRange.address,
                count_size: info.countAddressRange.size,
                max_draw_count: info.maxDrawCount,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_dispatch_indirect2_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkDispatchIndirect2InfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DispatchIndirect2KHR,
            0,
            &CmdDispatchIndirect2Payload {
                address: info.addressRange.address,
                size: info.addressRange.size,
            },
        );
    }

    unsafe fn cmd_copy_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryInfoKHR,
    ) {
        if command_buffer.is_null() || p_copy_memory_info.is_null() {
            return;
        }
        let info = &*p_copy_memory_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyMemoryKHR,
                0,
                &CmdCopyMemoryPayload {
                    src_address: r.srcRange.address,
                    dst_address: r.dstRange.address,
                    size: r.srcRange.size.min(r.dstRange.size),
                },
            );
        }
    }

    unsafe fn cmd_copy_memory_to_image_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryImageInfoKHR,
    ) {
        if command_buffer.is_null() || p_copy_memory_info.is_null() {
            return;
        }
        let info = &*p_copy_memory_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(info.image).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyMemoryToImageKHR,
                0,
                &CmdCopyMemoryImagePayload {
                    image: img_h,
                    address: r.addressRange.address,
                    address_size: r.addressRange.size,
                    row_length: r.addressRowLength,
                    image_height: r.addressImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    unsafe fn cmd_copy_image_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_copy_memory_info: *const sys::VkCopyDeviceMemoryImageInfoKHR,
    ) {
        if command_buffer.is_null() || p_copy_memory_info.is_null() {
            return;
        }
        let info = &*p_copy_memory_info;
        if info.pRegions.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let img_h = GenHandle::from_raw_handle(info.image).0;
        for i in 0..info.regionCount as usize {
            let r = &*info.pRegions.add(i);
            let _ = cb.tokens.push_pod(
                CmdOpcode::CopyImageToMemoryKHR,
                0,
                &CmdCopyMemoryImagePayload {
                    image: img_h,
                    address: r.addressRange.address,
                    address_size: r.addressRange.size,
                    row_length: r.addressRowLength,
                    image_height: r.addressImageHeight,
                    image_offset: [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z],
                    image_extent: [
                        r.imageExtent.width,
                        r.imageExtent.height,
                        r.imageExtent.depth,
                    ],
                    mip_level: r.imageSubresource.mipLevel,
                    base_array_layer: r.imageSubresource.baseArrayLayer,
                    layer_count: r.imageSubresource.layerCount,
                    aspect_mask: r.imageSubresource.aspectMask,
                },
            );
        }
    }

    unsafe fn cmd_update_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_dst_range: *const sys::VkDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        data_size: sys::VkDeviceSize,
        p_data: *const c_void,
    ) {
        if command_buffer.is_null() || p_dst_range.is_null() || p_data.is_null() || data_size == 0 {
            return;
        }
        let range = &*p_dst_range;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let total = (data_size as usize).min(range.size as usize);
        let bytes = core::slice::from_raw_parts(p_data as *const u8, total);
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let chunk = (bytes.len() - cursor).min(4096);
            let hdr = CmdUpdateMemoryHeader {
                dst_address: range.address.wrapping_add(cursor as u64),
                dst_size: range.size.saturating_sub(cursor as u64),
                data_size: chunk as u32,
                _pad: 0,
            };
            if !cb.tokens.push_pod_with_bytes(
                CmdOpcode::UpdateMemoryKHR,
                0,
                &hdr,
                &bytes[cursor..cursor + chunk],
            ) {
                break;
            }
            cursor += chunk;
        }
    }

    unsafe fn cmd_fill_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_dst_range: *const sys::VkDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        data: u32,
    ) {
        if command_buffer.is_null() || p_dst_range.is_null() {
            return;
        }
        let range = &*p_dst_range;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::FillMemoryKHR,
            0,
            &CmdFillMemoryPayload {
                dst_address: range.address,
                size: range.size,
                data,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_copy_query_pool_results_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        query_pool: sys::VkQueryPool,
        first_query: u32,
        query_count: u32,
        p_dst_range: *const sys::VkStridedDeviceAddressRangeKHR,
        _dst_flags: sys::VkAddressCommandFlagsKHR,
        query_result_flags: sys::VkQueryResultFlags,
    ) {
        if command_buffer.is_null() || p_dst_range.is_null() {
            return;
        }
        let range = &*p_dst_range;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyQueryPoolResultsToMemoryKHR,
            0,
            &CmdCopyQueryPoolResultsToMemoryPayload {
                query_pool: GenHandle::from_raw_handle(query_pool).0,
                dst_address: range.address,
                dst_size: range.size,
                stride: range.stride,
                first_query,
                query_count,
                flags: query_result_flags,
                _pad: 0,
            },
        );
    }

    // ---- VK_EXT_transform_feedback (and VK_KHR_device_address_commands 2EXT variants) ----

    unsafe fn cmd_bind_transform_feedback_buffers_ext(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const sys::VkBuffer,
        p_offsets: *const sys::VkDeviceSize,
        p_sizes: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() || p_buffers.is_null() || p_offsets.is_null() || binding_count == 0
        {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(4);
        let mut payload = CmdBindTransformFeedbackBuffersPayload {
            first_binding,
            binding_count: count,
            is_addr: 0,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
            sizes: [u64::MAX; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = GenHandle::from_raw_handle(*p_buffers.add(i)).0;
            payload.offsets[i] = *p_offsets.add(i);
            if !p_sizes.is_null() {
                payload.sizes[i] = *p_sizes.add(i);
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindTransformFeedbackBuffersEXT, 0, &payload);
    }

    unsafe fn cmd_bind_transform_feedback_buffers2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_binding_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        if command_buffer.is_null() || p_binding_infos.is_null() || binding_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = binding_count.min(4);
        let mut payload = CmdBindTransformFeedbackBuffersPayload {
            first_binding,
            binding_count: count,
            is_addr: 1,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
            sizes: [0; 4],
        };
        for i in 0..count as usize {
            let bi = &*p_binding_infos.add(i);
            payload.buffers_or_addrs[i] = bi.addressRange.address;
            payload.sizes[i] = bi.addressRange.size;
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BindTransformFeedbackBuffers2EXT, 0, &payload);
    }

    unsafe fn cmd_begin_transform_feedback_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_buffer: u32,
        counter_buffer_count: u32,
        p_counter_buffers: *const sys::VkBuffer,
        p_counter_buffer_offsets: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = if p_counter_buffers.is_null() {
            0
        } else {
            counter_buffer_count.min(4)
        };
        let mut payload = CmdTransformFeedbackCounterPayload {
            first_counter: first_counter_buffer,
            counter_count: count,
            is_addr: 0,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = GenHandle::from_raw_handle(*p_counter_buffers.add(i)).0;
            if !p_counter_buffer_offsets.is_null() {
                payload.offsets[i] = *p_counter_buffer_offsets.add(i);
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BeginTransformFeedbackEXT, 0, &payload);
    }

    unsafe fn cmd_begin_transform_feedback2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_range: u32,
        counter_range_count: u32,
        p_counter_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = if p_counter_infos.is_null() {
            0
        } else {
            counter_range_count.min(4)
        };
        let mut payload = CmdTransformFeedbackCounterPayload {
            first_counter: first_counter_range,
            counter_count: count,
            is_addr: 1,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = (*p_counter_infos.add(i)).addressRange.address;
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::BeginTransformFeedback2EXT, 0, &payload);
    }

    unsafe fn cmd_end_transform_feedback_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_buffer: u32,
        counter_buffer_count: u32,
        p_counter_buffers: *const sys::VkBuffer,
        p_counter_buffer_offsets: *const sys::VkDeviceSize,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = if p_counter_buffers.is_null() {
            0
        } else {
            counter_buffer_count.min(4)
        };
        let mut payload = CmdTransformFeedbackCounterPayload {
            first_counter: first_counter_buffer,
            counter_count: count,
            is_addr: 0,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = GenHandle::from_raw_handle(*p_counter_buffers.add(i)).0;
            if !p_counter_buffer_offsets.is_null() {
                payload.offsets[i] = *p_counter_buffer_offsets.add(i);
            }
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::EndTransformFeedbackEXT, 0, &payload);
    }

    unsafe fn cmd_end_transform_feedback2_ext(
        command_buffer: sys::VkCommandBuffer,
        first_counter_range: u32,
        counter_range_count: u32,
        p_counter_infos: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let count = if p_counter_infos.is_null() {
            0
        } else {
            counter_range_count.min(4)
        };
        let mut payload = CmdTransformFeedbackCounterPayload {
            first_counter: first_counter_range,
            counter_count: count,
            is_addr: 1,
            _pad: 0,
            buffers_or_addrs: [0; 4],
            offsets: [0; 4],
        };
        for i in 0..count as usize {
            payload.buffers_or_addrs[i] = (*p_counter_infos.add(i)).addressRange.address;
        }
        let _ = cb
            .tokens
            .push_pod(CmdOpcode::EndTransformFeedback2EXT, 0, &payload);
    }

    unsafe fn cmd_draw_indirect_byte_count_ext(
        command_buffer: sys::VkCommandBuffer,
        instance_count: u32,
        first_instance: u32,
        counter_buffer: sys::VkBuffer,
        counter_buffer_offset: sys::VkDeviceSize,
        counter_offset: u32,
        vertex_stride: u32,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirectByteCountEXT,
            0,
            &CmdDrawIndirectByteCountPayload {
                instance_count,
                first_instance,
                counter_offset,
                vertex_stride,
                buffer_or_addr: GenHandle::from_raw_handle(counter_buffer).0,
                buffer_offset: counter_buffer_offset,
                is_addr: 0,
                _pad: 0,
            },
        );
    }

    unsafe fn cmd_draw_indirect_byte_count2_ext(
        command_buffer: sys::VkCommandBuffer,
        instance_count: u32,
        first_instance: u32,
        p_counter_info: *const sys::VkBindTransformFeedbackBuffer2InfoEXT,
        counter_offset: u32,
        vertex_stride: u32,
    ) {
        if command_buffer.is_null() || p_counter_info.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::DrawIndirectByteCount2EXT,
            0,
            &CmdDrawIndirectByteCountPayload {
                instance_count,
                first_instance,
                counter_offset,
                vertex_stride,
                buffer_or_addr: (*p_counter_info).addressRange.address,
                buffer_offset: 0,
                is_addr: 1,
                _pad: 0,
            },
        );
    }

    unsafe fn create_event(
        device: sys::VkDevice,
        _p_create_info: *const sys::VkEventCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_event: *mut sys::VkEvent,
    ) -> sys::VkResult {
        if device.is_null() || p_event.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut events = dev.pools.events.lock().unwrap();
        let Some((slot, gen)) = events.insert(Arc::new(EventState::new())) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_event = GenHandle::pack(HandleKind::Event, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_event(
        device: sys::VkDevice,
        event: sys::VkEvent,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || event.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(event);
        if h.matches_kind(HandleKind::Event) {
            let _ = dev
                .pools
                .events
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn get_event_status(device: sys::VkDevice, event: sys::VkEvent) -> sys::VkResult {
        if device.is_null() || event.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(event);
        if !h.matches_kind(HandleKind::Event) {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let ev_opt = dev
            .pools
            .events
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        match ev_opt {
            Some(ev) if ev.is_set() => sys::VK_EVENT_SET,
            Some(_) => sys::VK_EVENT_RESET,
            None => sys::VK_ERROR_DEVICE_LOST,
        }
    }

    unsafe fn set_event(device: sys::VkDevice, event: sys::VkEvent) -> sys::VkResult {
        if device.is_null() || event.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(event);
        if h.matches_kind(HandleKind::Event) {
            let ev_opt = dev
                .pools
                .events
                .lock()
                .unwrap()
                .get(h.slot(), h.generation())
                .cloned();
            if let Some(ev) = ev_opt {
                ev.set();
                return sys::VK_SUCCESS;
            }
        }
        sys::VK_ERROR_DEVICE_LOST
    }

    unsafe fn reset_event(device: sys::VkDevice, event: sys::VkEvent) -> sys::VkResult {
        if device.is_null() || event.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(event);
        if h.matches_kind(HandleKind::Event) {
            let ev_opt = dev
                .pools
                .events
                .lock()
                .unwrap()
                .get(h.slot(), h.generation())
                .cloned();
            if let Some(ev) = ev_opt {
                ev.reset();
                return sys::VK_SUCCESS;
            }
        }
        sys::VK_ERROR_DEVICE_LOST
    }

    unsafe fn cmd_set_event(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetEvent,
            0,
            &CmdEventPayload {
                event: GenHandle::from_raw_handle(event).0,
                stage_mask: stage_mask as u64,
            },
        );
    }

    unsafe fn cmd_set_event2(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        _p_dependency_info: *const sys::VkDependencyInfo,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::SetEvent2,
            0,
            &CmdEventPayload {
                event: GenHandle::from_raw_handle(event).0,
                stage_mask: 0,
            },
        );
    }

    unsafe fn cmd_reset_event(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::ResetEvent,
            0,
            &CmdEventPayload {
                event: GenHandle::from_raw_handle(event).0,
                stage_mask: stage_mask as u64,
            },
        );
    }

    unsafe fn cmd_reset_event2(
        command_buffer: sys::VkCommandBuffer,
        event: sys::VkEvent,
        stage_mask: sys::VkPipelineStageFlags2,
    ) {
        if command_buffer.is_null() {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let _ = cb.tokens.push_pod(
            CmdOpcode::ResetEvent2,
            0,
            &CmdEventPayload {
                event: GenHandle::from_raw_handle(event).0,
                stage_mask,
            },
        );
    }

    unsafe fn cmd_wait_events(
        command_buffer: sys::VkCommandBuffer,
        event_count: u32,
        p_events: *const sys::VkEvent,
        _src_stage_mask: sys::VkPipelineStageFlags,
        _dst_stage_mask: sys::VkPipelineStageFlags,
        _memory_barrier_count: u32,
        _p_memory_barriers: *const sys::VkMemoryBarrier,
        _buffer_memory_barrier_count: u32,
        _p_buffer_memory_barriers: *const sys::VkBufferMemoryBarrier,
        _image_memory_barrier_count: u32,
        _p_image_memory_barriers: *const sys::VkImageMemoryBarrier,
    ) {
        if command_buffer.is_null() || p_events.is_null() || event_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let mut idx = 0usize;
        let total = event_count as usize;
        while idx < total {
            let chunk = (total - idx).min(16);
            let mut payload = CmdWaitEventsPayload {
                event_count: chunk as u32,
                _pad: 0,
                events: [0u64; 16],
            };
            for i in 0..chunk {
                payload.events[i] = GenHandle::from_raw_handle(*p_events.add(idx + i)).0;
            }
            let _ = cb.tokens.push_pod(CmdOpcode::WaitEvents, 0, &payload);
            idx += chunk;
        }
    }

    unsafe fn cmd_wait_events2(
        command_buffer: sys::VkCommandBuffer,
        event_count: u32,
        p_events: *const sys::VkEvent,
        _p_dependency_infos: *const sys::VkDependencyInfo,
    ) {
        if command_buffer.is_null() || p_events.is_null() || event_count == 0 {
            return;
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        let mut idx = 0usize;
        let total = event_count as usize;
        while idx < total {
            let chunk = (total - idx).min(16);
            let mut payload = CmdWaitEventsPayload {
                event_count: chunk as u32,
                _pad: 0,
                events: [0u64; 16],
            };
            for i in 0..chunk {
                payload.events[i] = GenHandle::from_raw_handle(*p_events.add(idx + i)).0;
            }
            let _ = cb.tokens.push_pod(CmdOpcode::WaitEvents2, 0, &payload);
            idx += chunk;
        }
    }

    // ------------------------------------------------------------------------
    // Fences, Semaphores & Queue Submission
    // ------------------------------------------------------------------------

    unsafe fn create_semaphore(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSemaphoreCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_semaphore: *mut sys::VkSemaphore,
    ) -> sys::VkResult {
        if device.is_null() || p_semaphore.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut exportable = false;
        let mut is_timeline = false;
        let mut initial_value = 0u64;
        if !p_create_info.is_null() {
            walk_pnext((*p_create_info).pNext, |node| {
                if (*node).sType == sys::VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO {
                    let exp = &*(node as *const sys::VkExportSemaphoreCreateInfo);
                    if exp.handleTypes != 0 {
                        exportable = true;
                    }
                } else if (*node).sType == sys::VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO {
                    let st = &*(node as *const sys::VkSemaphoreTypeCreateInfo);
                    if st.semaphoreType == sys::VK_SEMAPHORE_TYPE_TIMELINE {
                        is_timeline = true;
                        initial_value = st.initialValue;
                    }
                }
            });
        }
        let dev = &*(device as *const VrooomDevice);
        let sem_state = if is_timeline {
            SemaphoreState::new_timeline(
                initial_value,
                exportable,
                Arc::clone(&dev.cp_shared.wake_notify),
            )
        } else {
            SemaphoreState::new_with_export_and_wake(
                exportable,
                Some(Arc::clone(&dev.cp_shared.wake_notify)),
            )
        };
        let mut sems = dev.pools.semaphores.lock().unwrap();
        let Some((slot, gen)) = sems.insert(Arc::new(sem_state)) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_semaphore = GenHandle::pack(HandleKind::Semaphore, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn get_semaphore_counter_value(
        device: sys::VkDevice,
        semaphore: sys::VkSemaphore,
        p_value: *mut u64,
    ) -> sys::VkResult {
        if device.is_null() || semaphore.is_null() || p_value.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(semaphore);
        let sems = dev.pools.semaphores.lock().unwrap();
        let Some(sem) = sems.get(h.slot(), h.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        *p_value = sem.get_counter_value();
        sys::VK_SUCCESS
    }

    unsafe fn signal_semaphore(
        device: sys::VkDevice,
        p_signal_info: *const sys::VkSemaphoreSignalInfo,
    ) -> sys::VkResult {
        if device.is_null() || p_signal_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_signal_info;
        let h = GenHandle::from_raw_handle(info.semaphore);
        let sem = {
            let sems = dev.pools.semaphores.lock().unwrap();
            sems.get(h.slot(), h.generation()).cloned()
        };
        let Some(sem) = sem else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        sem.signal_timeline(info.value);
        sys::VK_SUCCESS
    }

    unsafe fn wait_semaphores(
        device: sys::VkDevice,
        p_wait_info: *const sys::VkSemaphoreWaitInfo,
        timeout: u64,
    ) -> sys::VkResult {
        if device.is_null() || p_wait_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_wait_info;
        let count = info.semaphoreCount as usize;
        if count == 0 {
            return sys::VK_SUCCESS;
        }
        if info.pSemaphores.is_null() || info.pValues.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let wait_any = (info.flags & sys::VK_SEMAPHORE_WAIT_ANY_BIT) != 0;
        let mut stack_targets: [Option<(Arc<SemaphoreState>, u64)>; 8] = Default::default();
        let mut stack_len: usize = 0;
        let mut heap_targets: Vec<(Arc<SemaphoreState>, u64)> = if count > 8 {
            Vec::with_capacity(count)
        } else {
            Vec::new()
        };
        {
            let sems = dev.pools.semaphores.lock().unwrap();
            for i in 0..count {
                let h = GenHandle::from_raw_handle(*info.pSemaphores.add(i));
                let val = *info.pValues.add(i);
                if let Some(sem) = sems.get(h.slot(), h.generation()) {
                    if count <= 8 {
                        stack_targets[stack_len] = Some((Arc::clone(sem), val));
                        stack_len += 1;
                    } else {
                        heap_targets.push((Arc::clone(sem), val));
                    }
                }
            }
        }
        let check_ready = || -> bool {
            if count <= 8 {
                if wait_any {
                    stack_targets[..stack_len]
                        .iter()
                        .flatten()
                        .any(|(s, v)| s.get_counter_value() >= *v)
                } else {
                    stack_targets[..stack_len]
                        .iter()
                        .flatten()
                        .all(|(s, v)| s.get_counter_value() >= *v)
                }
            } else if wait_any {
                heap_targets.iter().any(|(s, v)| s.get_counter_value() >= *v)
            } else {
                heap_targets.iter().all(|(s, v)| s.get_counter_value() >= *v)
            }
        };
        if check_ready() {
            return sys::VK_SUCCESS;
        }
        if timeout == 0 {
            return sys::VK_TIMEOUT;
        }
        let any_external = if count <= 8 {
            stack_targets[..stack_len]
                .iter()
                .flatten()
                .any(|(s, _)| s.has_external_timeline())
        } else {
            heap_targets.iter().any(|(s, _)| s.has_external_timeline())
        };
        let mut seq = dev.cp_shared.wake_notify.lock.lock().unwrap();
        if check_ready() {
            return sys::VK_SUCCESS;
        }
        if timeout == u64::MAX {
            loop {
                if check_ready() {
                    return sys::VK_SUCCESS;
                }
                if any_external {
                    let (next_seq, _) = dev
                        .cp_shared
                        .wake_notify
                        .cv
                        .wait_timeout(seq, Duration::from_millis(1))
                        .unwrap();
                    seq = next_seq;
                } else {
                    seq = dev.cp_shared.wake_notify.cv.wait(seq).unwrap();
                }
            }
        }
        let deadline = Instant::now().checked_add(Duration::from_nanos(timeout));
        loop {
            if check_ready() {
                return sys::VK_SUCCESS;
            }
            let Some(dl) = deadline else {
                seq = dev.cp_shared.wake_notify.cv.wait(seq).unwrap();
                continue;
            };
            let now = Instant::now();
            if now >= dl {
                return sys::VK_TIMEOUT;
            }
            let rem = dl - now;
            let step = if any_external {
                rem.min(Duration::from_millis(1))
            } else {
                rem
            };
            let (next_seq, _) = dev
                .cp_shared
                .wake_notify
                .cv
                .wait_timeout(seq, step)
                .unwrap();
            seq = next_seq;
        }
    }

    unsafe fn get_semaphore_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkSemaphoreGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        if device.is_null() || p_get_fd_info.is_null() || p_fd.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_get_fd_info;
        let h = GenHandle::from_raw_handle(info.semaphore);
        let sem = {
            let sems = dev.pools.semaphores.lock().unwrap();
            sems.get(h.slot(), h.generation()).cloned()
        };
        let Some(sem) = sem else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        #[cfg(target_os = "android")]
        if info.handleType == sys::VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT {
            // Match Lavapipe (`lvp_pipe_export_sync_file`): wait for in-flight CPU work to
            // complete so returning `-1` (already-signaled sync_file) guarantees visibility.
            let _ = Self::device_wait_idle(device);
        }
        match sem.export_fd(info.handleType) {
            Some(fd) => {
                *p_fd = fd;
                sys::VK_SUCCESS
            }
            None => sys::VK_ERROR_TOO_MANY_OBJECTS,
        }
    }

    unsafe fn import_semaphore_fd_khr(
        device: sys::VkDevice,
        p_import_semaphore_fd_info: *const sys::VkImportSemaphoreFdInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_import_semaphore_fd_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_import_semaphore_fd_info;
        let h = GenHandle::from_raw_handle(info.semaphore);
        let sem = {
            let sems = dev.pools.semaphores.lock().unwrap();
            sems.get(h.slot(), h.generation()).cloned()
        };
        let Some(sem) = sem else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        let temporary = (info.flags & sys::VK_SEMAPHORE_IMPORT_TEMPORARY_BIT) != 0;
        sem.import_fd(info.fd, info.handleType, temporary);
        sys::VK_SUCCESS
    }

    unsafe fn create_sampler_ycbcr_conversion(
        _device: sys::VkDevice,
        p_create_info: *const sys::VkSamplerYcbcrConversionCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_ycbcr_conversion: *mut sys::VkSamplerYcbcrConversion,
    ) -> sys::VkResult {
        if p_create_info.is_null() || p_ycbcr_conversion.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut ci = *p_create_info;
        walk_pnext(ci.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID {
                let ef = &*(node as *const android::VkExternalFormatANDROID);
                if ef.external_format != 0 && ci.format == sys::VK_FORMAT_UNDEFINED {
                    ci.format = android::external_format_to_internal_vk_format(ef.external_format);
                }
            }
        });
        let boxed = Box::new(ci);
        *p_ycbcr_conversion = Box::into_raw(boxed) as sys::VkSamplerYcbcrConversion;
        sys::VK_SUCCESS
    }

    unsafe fn destroy_sampler_ycbcr_conversion(
        _device: sys::VkDevice,
        ycbcr_conversion: sys::VkSamplerYcbcrConversion,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if !ycbcr_conversion.is_null() {
            drop(Box::from_raw(
                ycbcr_conversion as *mut sys::VkSamplerYcbcrConversionCreateInfo,
            ));
        }
    }

    unsafe fn destroy_semaphore(
        device: sys::VkDevice,
        semaphore: sys::VkSemaphore,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || semaphore.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(semaphore);
        if h.matches_kind(HandleKind::Semaphore) {
            dev.pools
                .semaphores
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn create_fence(
        device: sys::VkDevice,
        p_create_info: *const sys::VkFenceCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_fence: *mut sys::VkFence,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_fence.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let signaled = (ci.flags & sys::VK_FENCE_CREATE_SIGNALED_BIT) != 0;
        let mut export_handle_types: sys::VkExternalFenceHandleTypeFlags = 0;
        walk_pnext(ci.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO {
                let exp = &*(node as *const sys::VkExportFenceCreateInfo);
                export_handle_types = exp.handleTypes;
            }
        });
        let mut fences = dev.pools.fences.lock().unwrap();
        let Some((slot, gen)) =
            fences.insert(Arc::new(FenceState::new_with_export_and_wake(
                signaled,
                export_handle_types,
                Some(Arc::clone(&dev.cp_shared.wake_notify)),
            )))
        else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_fence = GenHandle::pack(HandleKind::Fence, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn get_fence_fd_khr(
        device: sys::VkDevice,
        p_get_fd_info: *const sys::VkFenceGetFdInfoKHR,
        p_fd: *mut core::ffi::c_int,
    ) -> sys::VkResult {
        if device.is_null() || p_get_fd_info.is_null() || p_fd.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_get_fd_info;
        let h = GenHandle::from_raw_handle(info.fence);
        let f_opt = dev
            .pools
            .fences
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(f) = f_opt else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        #[cfg(target_os = "android")]
        if info.handleType == sys::VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT {
            // Match Lavapipe (`lvp_pipe_export_sync_file`): wait for in-flight CPU work to
            // complete so returning `-1` (already-signaled sync_file) guarantees visibility.
            let _ = Self::device_wait_idle(device);
        }
        match f.export_fd(info.handleType) {
            Some(fd) => {
                *p_fd = fd;
                sys::VK_SUCCESS
            }
            None => sys::VK_ERROR_TOO_MANY_OBJECTS,
        }
    }

    unsafe fn import_fence_fd_khr(
        device: sys::VkDevice,
        p_import_fence_fd_info: *const sys::VkImportFenceFdInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_import_fence_fd_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_import_fence_fd_info;
        let h = GenHandle::from_raw_handle(info.fence);
        let f_opt = dev
            .pools
            .fences
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(f) = f_opt else {
            return sys::VK_ERROR_INVALID_EXTERNAL_HANDLE;
        };
        let temporary = (info.flags & sys::VK_FENCE_IMPORT_TEMPORARY_BIT) != 0;
        if f.import_fd(info.fd, info.handleType, temporary) {
            sys::VK_SUCCESS
        } else {
            sys::VK_ERROR_INVALID_EXTERNAL_HANDLE
        }
    }

    unsafe fn destroy_fence(
        device: sys::VkDevice,
        fence: sys::VkFence,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || fence.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(fence);
        if h.matches_kind(HandleKind::Fence) {
            dev.pools
                .fences
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn get_fence_status(device: sys::VkDevice, fence: sys::VkFence) -> sys::VkResult {
        if device.is_null() || fence.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(fence);
        let fences = dev.pools.fences.lock().unwrap();
        match fences.get(h.slot(), h.generation()) {
            Some(f) if f.is_signaled() => sys::VK_SUCCESS,
            Some(_) => sys::VK_NOT_READY,
            None => sys::VK_ERROR_DEVICE_LOST,
        }
    }

    unsafe fn reset_fences(
        device: sys::VkDevice,
        fence_count: u32,
        p_fences: *const sys::VkFence,
    ) -> sys::VkResult {
        if device.is_null() || p_fences.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let fences = dev.pools.fences.lock().unwrap();
        for i in 0..fence_count as usize {
            let h = GenHandle::from_raw_handle(*p_fences.add(i));
            if let Some(f) = fences.get(h.slot(), h.generation()) {
                f.reset();
            }
        }
        sys::VK_SUCCESS
    }

    unsafe fn wait_for_fences(
        device: sys::VkDevice,
        fence_count: u32,
        p_fences: *const sys::VkFence,
        wait_all: sys::VkBool32,
        timeout: u64,
    ) -> sys::VkResult {
        if device.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        if fence_count == 0 {
            return sys::VK_SUCCESS;
        }
        if p_fences.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let dev = &*(device as *const VrooomDevice);
        let prof_t0 = if stats::profile_enabled() {
            stats::prof_touch_origin(dev.cp_shared.scheduler.config.worker_threads);
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut stack_list: [Option<Arc<FenceState>>; 8] = Default::default();
        let mut heap_list: Vec<Arc<FenceState>> = Vec::new();
        let mut stack_len = 0usize;
        {
            let fences = dev.pools.fences.lock().unwrap();
            let n = fence_count as usize;
            if n > 8 {
                heap_list.reserve(n);
            }
            for i in 0..n {
                let h = GenHandle::from_raw_handle(*p_fences.add(i));
                if let Some(f) = fences.get(h.slot(), h.generation()) {
                    if n <= 8 {
                        stack_list[stack_len] = Some(Arc::clone(f));
                        stack_len += 1;
                    } else {
                        heap_list.push(Arc::clone(f));
                    }
                }
            }
        }
        let ok = if (fence_count as usize) <= 8 {
            if stack_len == 1 {
                stack_list[0].as_ref().unwrap().wait_ns(timeout)
            } else {
                let slice: Vec<Arc<FenceState>> = stack_list[..stack_len]
                    .iter()
                    .filter_map(|o| o.clone())
                    .collect();
                FenceState::wait_many(&slice, wait_all != 0, timeout, &dev.cp_shared.wake_notify)
            }
        } else {
            FenceState::wait_many(&heap_list, wait_all != 0, timeout, &dev.cp_shared.wake_notify)
        };
        let res = if ok { sys::VK_SUCCESS } else { sys::VK_TIMEOUT };
        if let Some(t0) = prof_t0 {
            stats::PROF
                .fence_wait_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            stats::PROF.fence_waits.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    unsafe fn queue_submit(
        queue: sys::VkQueue,
        submit_count: u32,
        p_submits: *const sys::VkSubmitInfo,
        fence: sys::VkFence,
    ) -> sys::VkResult {
        if queue.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const VrooomQueue);
        let dev = &*q.device;
        stats::STATS.submits.fetch_add(submit_count as u64, Ordering::Relaxed);
        stats::maybe_dump(&dev.pools);

        let fence_arc = if !fence.is_null() {
            let h = GenHandle::from_raw_handle(fence);
            dev.pools
                .fences
                .lock()
                .unwrap()
                .get(h.slot(), h.generation())
                .cloned()
        } else {
            None
        };

        if submit_count == 0 {
            if let Some(f) = fence_arc {
                // Vulkan §6.4: a fence passed with submitCount == 0 must signal only after
                // all previously submitted work on this queue completes in FIFO order.
                let submit_seq = dev.cp_shared.submitted_count.fetch_add(1, Ordering::AcqRel) + 1;
                let mut pkt = SubmitPacket {
                    epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
                    submit_seq,
                    queue_index: q.queue_index,
                    cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
                    cmd_count: 0,
                    extra_cmds: Vec::new(),
                    wait_semaphores: Default::default(),
                    wait_values: [0; 8],
                    wait_sem_count: 0,
                    extra_waits: Vec::new(),
                    signal_semaphores: Default::default(),
                    signal_values: [0; 8],
                    signal_sem_count: 0,
                    extra_signals: Vec::new(),
                    fence: Some(f),
                };
                loop {
                    match dev.cp_shared.submit_ring.try_push(pkt) {
                        Ok(()) => break,
                        Err(returned) => {
                            pkt = returned;
                            dev.cp_shared.wake_notify.notify_all();
                            thread::yield_now();
                        }
                    }
                }
                dev.cp_shared.wake_notify.notify_all();
            }
            return sys::VK_SUCCESS;
        }
        if p_submits.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }

        let mut pushed_any = false;
        for s in 0..submit_count as usize {
            let sub = &*p_submits.add(s);
            let is_last = s + 1 == submit_count as usize;
            let has_waits = sub.waitSemaphoreCount > 0 && !sub.pWaitSemaphores.is_null();
            let has_signals = sub.signalSemaphoreCount > 0 && !sub.pSignalSemaphores.is_null();
            let has_fence = is_last && fence_arc.is_some();
            let total_cmds = if sub.pCommandBuffers.is_null() {
                0
            } else {
                sub.commandBufferCount as usize
            };
            if !has_waits && !has_signals && !has_fence {
                let mut all_empty = true;
                for i in 0..total_cmds {
                    let cb_ptr = *sub.pCommandBuffers.add(i) as *const VrooomCommandBuffer;
                    if !cb_ptr.is_null() && !(*cb_ptr).tokens.is_empty() {
                        all_empty = false;
                        break;
                    }
                }
                if all_empty {
                    continue;
                }
            }
            let mut tl_wait_vals: *const u64 = core::ptr::null();
            let mut tl_wait_cnt = 0usize;
            let mut tl_sig_vals: *const u64 = core::ptr::null();
            let mut tl_sig_cnt = 0usize;
            if !sub.pNext.is_null() {
                walk_pnext(sub.pNext, |node| {
                    if (*node).sType == sys::VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO {
                        let tsi = &*(node as *const sys::VkTimelineSemaphoreSubmitInfo);
                        tl_wait_vals = tsi.pWaitSemaphoreValues;
                        tl_wait_cnt = tsi.waitSemaphoreValueCount as usize;
                        tl_sig_vals = tsi.pSignalSemaphoreValues;
                        tl_sig_cnt = tsi.signalSemaphoreValueCount as usize;
                    }
                });
            }
            let mut wait_semaphores: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut wait_values = [0u64; 8];
            let mut wait_sem_count = 0usize;
            let mut extra_waits: Vec<(Arc<SemaphoreState>, u64)> = Vec::new();
            let mut signal_semaphores: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut signal_values = [0u64; 8];
            let mut signal_sem_count = 0usize;
            let mut extra_signals: Vec<(Arc<SemaphoreState>, u64)> = Vec::new();
            if has_waits || has_signals {
                let sems = dev.pools.semaphores.lock().unwrap();
                if has_waits {
                    let n = sub.waitSemaphoreCount as usize;
                    for i in 0..n {
                        let h = GenHandle::from_raw_handle(*sub.pWaitSemaphores.add(i));
                        let val = if !tl_wait_vals.is_null() && i < tl_wait_cnt {
                            *tl_wait_vals.add(i)
                        } else {
                            0
                        };
                        if let Some(sem) = sems.get(h.slot(), h.generation()) {
                            if wait_sem_count < 8 {
                                wait_semaphores[wait_sem_count] = Some(Arc::clone(sem));
                                wait_values[wait_sem_count] = val;
                                wait_sem_count += 1;
                            } else {
                                extra_waits.push((Arc::clone(sem), val));
                            }
                        }
                    }
                }
                if has_signals {
                    let n = sub.signalSemaphoreCount as usize;
                    for i in 0..n {
                        let h = GenHandle::from_raw_handle(*sub.pSignalSemaphores.add(i));
                        let val = if !tl_sig_vals.is_null() && i < tl_sig_cnt {
                            *tl_sig_vals.add(i)
                        } else {
                            0
                        };
                        if let Some(sem) = sems.get(h.slot(), h.generation()) {
                            if signal_sem_count < 8 {
                                signal_semaphores[signal_sem_count] = Some(Arc::clone(sem));
                                signal_values[signal_sem_count] = val;
                                signal_sem_count += 1;
                            } else {
                                extra_signals.push((Arc::clone(sem), val));
                            }
                        }
                    }
                }
            }
            let inline_cmds = total_cmds.min(SUBMIT_INLINE_CMDS);
            let mut extra_cmds = if total_cmds > SUBMIT_INLINE_CMDS {
                Vec::with_capacity(total_cmds - SUBMIT_INLINE_CMDS)
            } else {
                Vec::new()
            };
            let submit_seq = dev.cp_shared.submitted_count.fetch_add(1, Ordering::AcqRel) + 1;
            let mut pkt = SubmitPacket {
                epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
                submit_seq,
                queue_index: q.queue_index,
                cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
                cmd_count: inline_cmds,
                extra_cmds: Vec::new(),
                wait_semaphores,
                wait_values,
                wait_sem_count,
                extra_waits,
                signal_semaphores,
                signal_values,
                signal_sem_count,
                extra_signals,
                fence: if is_last { fence_arc.clone() } else { None },
            };
            if total_cmds > 0 {
                for i in 0..inline_cmds {
                    pkt.cmd_buffers[i] = *sub.pCommandBuffers.add(i) as *const VrooomCommandBuffer;
                }
                for i in inline_cmds..total_cmds {
                    extra_cmds.push(*sub.pCommandBuffers.add(i) as *const VrooomCommandBuffer);
                }
                pkt.extra_cmds = extra_cmds;
            }
            loop {
                match dev.cp_shared.submit_ring.try_push(pkt) {
                    Ok(()) => break,
                    Err(returned) => {
                        pkt = returned;
                        dev.cp_shared.wake_cp();
                        thread::yield_now();
                    }
                }
            }
            pushed_any = true;
        }
        if pushed_any {
            dev.cp_shared.wake_cp();
        }
        sys::VK_SUCCESS
    }

    unsafe fn queue_submit2(
        queue: sys::VkQueue,
        submit_count: u32,
        p_submits: *const sys::VkSubmitInfo2,
        fence: sys::VkFence,
    ) -> sys::VkResult {
        if queue.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const VrooomQueue);
        let dev = &*q.device;
        stats::STATS
            .submits
            .fetch_add(submit_count as u64, Ordering::Relaxed);
        stats::maybe_dump(&dev.pools);

        let fence_arc = if !fence.is_null() {
            let h = GenHandle::from_raw_handle(fence);
            dev.pools
                .fences
                .lock()
                .unwrap()
                .get(h.slot(), h.generation())
                .cloned()
        } else {
            None
        };

        if submit_count == 0 {
            if let Some(f) = fence_arc {
                // Vulkan §6.4: a fence passed with submitCount == 0 must signal only after
                // all previously submitted work on this queue completes in FIFO order.
                let submit_seq = dev.cp_shared.submitted_count.fetch_add(1, Ordering::AcqRel) + 1;
                let mut pkt = SubmitPacket {
                    epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
                    submit_seq,
                    queue_index: q.queue_index,
                    cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
                    cmd_count: 0,
                    extra_cmds: Vec::new(),
                    wait_semaphores: Default::default(),
                    wait_values: [0; 8],
                    wait_sem_count: 0,
                    extra_waits: Vec::new(),
                    signal_semaphores: Default::default(),
                    signal_values: [0; 8],
                    signal_sem_count: 0,
                    extra_signals: Vec::new(),
                    fence: Some(f),
                };
                loop {
                    match dev.cp_shared.submit_ring.try_push(pkt) {
                        Ok(()) => break,
                        Err(returned) => {
                            pkt = returned;
                            dev.cp_shared.wake_notify.notify_all();
                            thread::yield_now();
                        }
                    }
                }
                dev.cp_shared.wake_notify.notify_all();
            }
            return sys::VK_SUCCESS;
        }
        if p_submits.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }

        let mut pushed_any = false;
        for s in 0..submit_count as usize {
            let sub = &*p_submits.add(s);
            let is_last = s + 1 == submit_count as usize;
            let has_waits = sub.waitSemaphoreInfoCount > 0 && !sub.pWaitSemaphoreInfos.is_null();
            let has_signals =
                sub.signalSemaphoreInfoCount > 0 && !sub.pSignalSemaphoreInfos.is_null();
            let has_fence = is_last && fence_arc.is_some();
            let total_cmds = if sub.pCommandBufferInfos.is_null() {
                0
            } else {
                sub.commandBufferInfoCount as usize
            };
            if !has_waits && !has_signals && !has_fence {
                let mut all_empty = true;
                for i in 0..total_cmds {
                    let cb_info = &*sub.pCommandBufferInfos.add(i);
                    let cb_ptr = cb_info.commandBuffer as *const VrooomCommandBuffer;
                    if !cb_ptr.is_null() && !(*cb_ptr).tokens.is_empty() {
                        all_empty = false;
                        break;
                    }
                }
                if all_empty {
                    continue;
                }
            }
            let mut wait_semaphores: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut wait_values = [0u64; 8];
            let mut wait_sem_count = 0usize;
            let mut extra_waits: Vec<(Arc<SemaphoreState>, u64)> = Vec::new();
            let mut signal_semaphores: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut signal_values = [0u64; 8];
            let mut signal_sem_count = 0usize;
            let mut extra_signals: Vec<(Arc<SemaphoreState>, u64)> = Vec::new();
            if has_waits || has_signals {
                let sems = dev.pools.semaphores.lock().unwrap();
                if has_waits {
                    let n = sub.waitSemaphoreInfoCount as usize;
                    for i in 0..n {
                        let info = &*sub.pWaitSemaphoreInfos.add(i);
                        let h = GenHandle::from_raw_handle(info.semaphore);
                        if let Some(sem) = sems.get(h.slot(), h.generation()) {
                            if wait_sem_count < 8 {
                                wait_semaphores[wait_sem_count] = Some(Arc::clone(sem));
                                wait_values[wait_sem_count] = info.value;
                                wait_sem_count += 1;
                            } else {
                                extra_waits.push((Arc::clone(sem), info.value));
                            }
                        }
                    }
                }
                if has_signals {
                    let n = sub.signalSemaphoreInfoCount as usize;
                    for i in 0..n {
                        let info = &*sub.pSignalSemaphoreInfos.add(i);
                        let h = GenHandle::from_raw_handle(info.semaphore);
                        if let Some(sem) = sems.get(h.slot(), h.generation()) {
                            if signal_sem_count < 8 {
                                signal_semaphores[signal_sem_count] = Some(Arc::clone(sem));
                                signal_values[signal_sem_count] = info.value;
                                signal_sem_count += 1;
                            } else {
                                extra_signals.push((Arc::clone(sem), info.value));
                            }
                        }
                    }
                }
            }
            let inline_cmds = total_cmds.min(SUBMIT_INLINE_CMDS);
            let mut extra_cmds = if total_cmds > SUBMIT_INLINE_CMDS {
                Vec::with_capacity(total_cmds - SUBMIT_INLINE_CMDS)
            } else {
                Vec::new()
            };
            let submit_seq = dev.cp_shared.submitted_count.fetch_add(1, Ordering::AcqRel) + 1;
            let mut pkt = SubmitPacket {
                epoch: dev.cp_shared.next_epoch.fetch_add(1, Ordering::AcqRel),
                submit_seq,
                queue_index: q.queue_index,
                cmd_buffers: [core::ptr::null(); SUBMIT_INLINE_CMDS],
                cmd_count: inline_cmds,
                extra_cmds: Vec::new(),
                wait_semaphores,
                wait_values,
                wait_sem_count,
                extra_waits,
                signal_semaphores,
                signal_values,
                signal_sem_count,
                extra_signals,
                fence: if is_last { fence_arc.clone() } else { None },
            };
            if total_cmds > 0 {
                for i in 0..inline_cmds {
                    let cb_info = &*sub.pCommandBufferInfos.add(i);
                    pkt.cmd_buffers[i] = cb_info.commandBuffer as *const VrooomCommandBuffer;
                }
                for i in inline_cmds..total_cmds {
                    let cb_info = &*sub.pCommandBufferInfos.add(i);
                    extra_cmds.push(cb_info.commandBuffer as *const VrooomCommandBuffer);
                }
                pkt.extra_cmds = extra_cmds;
            }
            loop {
                match dev.cp_shared.submit_ring.try_push(pkt) {
                    Ok(()) => break,
                    Err(returned) => {
                        pkt = returned;
                        dev.cp_shared.wake_cp();
                        thread::yield_now();
                    }
                }
            }
            pushed_any = true;
        }
        if pushed_any {
            dev.cp_shared.wake_cp();
        }
        sys::VK_SUCCESS
    }

    // ------------------------------------------------------------------------
    // Private Data (`VK_EXT_private_data` / Vulkan 1.3)
    // ------------------------------------------------------------------------

    unsafe fn create_private_data_slot(
        device: sys::VkDevice,
        _p_create_info: *const sys::VkPrivateDataSlotCreateInfo,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_private_data_slot: *mut sys::VkPrivateDataSlot,
    ) -> sys::VkResult {
        if device.is_null() || p_private_data_slot.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut slots = dev.pools.private_data_slots.lock().unwrap();
        let Some((slot, gen)) = slots.insert(PrivateDataSlotState::default()) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_private_data_slot =
            GenHandle::pack(HandleKind::PrivateDataSlot, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_private_data_slot(
        device: sys::VkDevice,
        private_data_slot: sys::VkPrivateDataSlot,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || private_data_slot.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(private_data_slot);
        if h.matches_kind(HandleKind::PrivateDataSlot) {
            dev.pools
                .private_data_slots
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn set_private_data(
        device: sys::VkDevice,
        object_type: sys::VkObjectType,
        object_handle: u64,
        private_data_slot: sys::VkPrivateDataSlot,
        data: u64,
    ) -> sys::VkResult {
        if device.is_null() || private_data_slot.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(private_data_slot);
        let slots = dev.pools.private_data_slots.lock().unwrap();
        let Some(slot) = slots.get(h.slot(), h.generation()) else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        slot.entries
            .lock()
            .unwrap()
            .insert((object_type as u32, object_handle), data);
        sys::VK_SUCCESS
    }

    unsafe fn get_private_data(
        device: sys::VkDevice,
        object_type: sys::VkObjectType,
        object_handle: u64,
        private_data_slot: sys::VkPrivateDataSlot,
        p_data: *mut u64,
    ) {
        if p_data.is_null() {
            return;
        }
        *p_data = 0;
        if device.is_null() || private_data_slot.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(private_data_slot);
        let slots = dev.pools.private_data_slots.lock().unwrap();
        if let Some(slot) = slots.get(h.slot(), h.generation()) {
            if let Some(&val) = slot
                .entries
                .lock()
                .unwrap()
                .get(&(object_type as u32, object_handle))
            {
                *p_data = val;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Debug Utils (`VK_EXT_debug_utils`) & Debug Report (`VK_EXT_debug_report`)
    // ------------------------------------------------------------------------

    unsafe fn create_debug_utils_messenger_ext(
        instance: sys::VkInstance,
        p_create_info: *const sys::VkDebugUtilsMessengerCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_messenger: *mut sys::VkDebugUtilsMessengerEXT,
    ) -> sys::VkResult {
        if instance.is_null() || p_create_info.is_null() || p_messenger.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const VrooomInstance);
        let ci = &*p_create_info;
        let id = inst.next_debug_id.fetch_add(1, Ordering::AcqRel);
        inst.debug_messengers
            .lock()
            .unwrap()
            .push(DebugUtilsMessengerEntry {
                id,
                severity: ci.messageSeverity,
                msg_type: ci.messageType,
                callback: ci.pfnUserCallback,
                user_data: ci.pUserData,
            });
        inst.debug_messenger_count.fetch_add(1, Ordering::Release);
        *p_messenger = id as usize as sys::VkDebugUtilsMessengerEXT;
        sys::VK_SUCCESS
    }

    unsafe fn destroy_debug_utils_messenger_ext(
        instance: sys::VkInstance,
        messenger: sys::VkDebugUtilsMessengerEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if instance.is_null() || messenger.is_null() {
            return;
        }
        let inst = &*(instance as *const VrooomInstance);
        let id = messenger as usize as u64;
        let mut guard = inst.debug_messengers.lock().unwrap();
        guard.retain(|e| e.id != id);
        inst.debug_messenger_count
            .store(guard.len() as u32, Ordering::Release);
    }

    unsafe fn submit_debug_utils_message_ext(
        instance: sys::VkInstance,
        message_severity: sys::VkDebugUtilsMessageSeverityFlagBitsEXT,
        message_types: sys::VkDebugUtilsMessageTypeFlagsEXT,
        p_callback_data: *const sys::VkDebugUtilsMessengerCallbackDataEXT,
    ) {
        if instance.is_null() || p_callback_data.is_null() {
            return;
        }
        let inst = &*(instance as *const VrooomInstance);
        let targets: Vec<(sys::PFN_vkDebugUtilsMessengerCallbackEXT, *mut c_void)> = {
            let guard = inst.debug_messengers.lock().unwrap();
            guard
                .iter()
                .filter(|e| (e.severity & message_severity) != 0 && (e.msg_type & message_types) != 0)
                .map(|e| (e.callback, e.user_data))
                .collect()
        };
        for (cb, ud) in targets {
            if let Some(f) = cb {
                let _ = f(message_severity, message_types, p_callback_data, ud);
            }
        }
    }

    unsafe fn set_debug_utils_object_name_ext(
        _device: sys::VkDevice,
        _p_name_info: *const sys::VkDebugUtilsObjectNameInfoEXT,
    ) -> sys::VkResult {
        sys::VK_SUCCESS
    }

    unsafe fn set_debug_utils_object_tag_ext(
        _device: sys::VkDevice,
        _p_tag_info: *const sys::VkDebugUtilsObjectTagInfoEXT,
    ) -> sys::VkResult {
        sys::VK_SUCCESS
    }

    unsafe fn queue_begin_debug_utils_label_ext(
        _queue: sys::VkQueue,
        _p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
    }

    unsafe fn queue_end_debug_utils_label_ext(_queue: sys::VkQueue) {}

    unsafe fn queue_insert_debug_utils_label_ext(
        _queue: sys::VkQueue,
        _p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
    }

    unsafe fn cmd_begin_debug_utils_label_ext(
        _command_buffer: sys::VkCommandBuffer,
        _p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
    }

    unsafe fn cmd_end_debug_utils_label_ext(_command_buffer: sys::VkCommandBuffer) {}

    unsafe fn cmd_insert_debug_utils_label_ext(
        _command_buffer: sys::VkCommandBuffer,
        _p_label_info: *const sys::VkDebugUtilsLabelEXT,
    ) {
    }

    unsafe fn create_debug_report_callback_ext(
        instance: sys::VkInstance,
        p_create_info: *const sys::VkDebugReportCallbackCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_callback: *mut sys::VkDebugReportCallbackEXT,
    ) -> sys::VkResult {
        if instance.is_null() || p_create_info.is_null() || p_callback.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let inst = &*(instance as *const VrooomInstance);
        let ci = &*p_create_info;
        let id = inst.next_debug_id.fetch_add(1, Ordering::AcqRel);
        inst.debug_reports
            .lock()
            .unwrap()
            .push(DebugReportCallbackEntry {
                id,
                flags: ci.flags,
                callback: ci.pfnCallback,
                user_data: ci.pUserData,
            });
        *p_callback = id as usize as sys::VkDebugReportCallbackEXT;
        sys::VK_SUCCESS
    }

    unsafe fn destroy_debug_report_callback_ext(
        instance: sys::VkInstance,
        callback: sys::VkDebugReportCallbackEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if instance.is_null() || callback.is_null() {
            return;
        }
        let inst = &*(instance as *const VrooomInstance);
        let id = callback as usize as u64;
        inst.debug_reports.lock().unwrap().retain(|e| e.id != id);
    }

    unsafe fn debug_report_message_ext(
        instance: sys::VkInstance,
        flags: sys::VkDebugReportFlagsEXT,
        object_type: sys::VkDebugReportObjectTypeEXT,
        object: u64,
        location: usize,
        message_code: i32,
        p_layer_prefix: *const c_char,
        p_message: *const c_char,
    ) {
        if instance.is_null() {
            return;
        }
        let inst = &*(instance as *const VrooomInstance);
        let targets: Vec<(sys::PFN_vkDebugReportCallbackEXT, *mut c_void)> = {
            let guard = inst.debug_reports.lock().unwrap();
            guard
                .iter()
                .filter(|e| (e.flags & flags) != 0)
                .map(|e| (e.callback, e.user_data))
                .collect()
        };
        for (cb, ud) in targets {
            if let Some(f) = cb {
                let _ = f(
                    flags,
                    object_type,
                    object,
                    location,
                    message_code,
                    p_layer_prefix,
                    p_message,
                    ud,
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // WSI Surface Skeletons (Wayland Priority 1 + Headless Priority 2)
    // ------------------------------------------------------------------------

    unsafe fn create_headless_surface_ext(
        _instance: sys::VkInstance,
        _p_create_info: *const sys::VkHeadlessSurfaceCreateInfoEXT,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        if p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let surf = Box::new(VrooomSurface {
            headless: sys::VkIcdSurfaceHeadless {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_HEADLESS,
                },
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }

    unsafe fn create_wayland_surface_khr(
        _instance: sys::VkInstance,
        p_create_info: *const sys::VkWaylandSurfaceCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        if p_create_info.is_null() || p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let surf = Box::new(VrooomSurface {
            wayland: sys::VkIcdSurfaceWayland {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_WAYLAND,
                },
                display: info.display,
                surface: info.surface,
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }

    unsafe fn create_xcb_surface_khr(
        _instance: sys::VkInstance,
        p_create_info: *const sys::VkXcbSurfaceCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_surface: *mut sys::VkSurfaceKHR,
    ) -> sys::VkResult {
        if p_create_info.is_null() || p_surface.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_create_info;
        let surf = Box::new(VrooomSurface {
            xcb: sys::VkIcdSurfaceXcb {
                base: sys::VkIcdSurfaceBase {
                    platform: sys::VK_ICD_WSI_PLATFORM_XCB,
                },
                connection: info.connection,
                window: info.window,
            },
        });
        *p_surface = Box::into_raw(surf) as sys::VkSurfaceKHR;
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_xcb_presentation_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        connection: *mut sys::xcb_connection_t,
        _visual_id: sys::xcb_visualid_t,
    ) -> sys::VkBool32 {
        if queue_family_index == 0 && !connection.is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        }
    }

    unsafe fn destroy_surface_khr(
        _instance: sys::VkInstance,
        surface: sys::VkSurfaceKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if !surface.is_null() {
            let boxed = Box::from_raw(surface as *mut VrooomSurface);
            #[cfg(target_os = "android")]
            if boxed.base.platform == sys::VK_ICD_WSI_PLATFORM_ANDROID
                && !boxed.android.window.is_null()
            {
                android::ANativeWindow_release(boxed.android.window);
            }
            drop(boxed);
        }
    }

    unsafe fn get_physical_device_wayland_presentation_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        display: *mut sys::wl_display,
    ) -> sys::VkBool32 {
        if queue_family_index == 0 && !display.is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        }
    }

    unsafe fn get_physical_device_surface_support_khr(
        _physical_device: sys::VkPhysicalDevice,
        queue_family_index: u32,
        surface: sys::VkSurfaceKHR,
        p_supported: *mut sys::VkBool32,
    ) -> sys::VkResult {
        if p_supported.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        *p_supported = if queue_family_index == 0 && !surface.is_null() {
            sys::VK_TRUE
        } else {
            sys::VK_FALSE
        };
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_surface_capabilities_khr(
        _physical_device: sys::VkPhysicalDevice,
        surface: sys::VkSurfaceKHR,
        p_surface_capabilities: *mut sys::VkSurfaceCapabilitiesKHR,
    ) -> sys::VkResult {
        if surface.is_null() || p_surface_capabilities.is_null() {
            return sys::VK_ERROR_SURFACE_LOST_KHR;
        }
        let surf = &*(surface as *const VrooomSurface);
        #[cfg(not(target_os = "android"))]
        let cur_extent = if surf.base.platform == sys::VK_ICD_WSI_PLATFORM_XCB {
            if let Some((w, h)) = wsi::xcb_get_window_size(surf.xcb.connection, surf.xcb.window) {
                sys::VkExtent2D {
                    width: w,
                    height: h,
                }
            } else {
                sys::VkExtent2D {
                    width: u32::MAX,
                    height: u32::MAX,
                }
            }
        } else if surf.base.platform == sys::VK_ICD_WSI_PLATFORM_XLIB {
            let conn = wsi::xlib_display_to_xcb(surf.xlib.dpy);
            if let Some((w, h)) = wsi::xcb_get_window_size(conn, surf.xlib.window as sys::xcb_window_t)
            {
                sys::VkExtent2D {
                    width: w,
                    height: h,
                }
            } else {
                sys::VkExtent2D {
                    width: u32::MAX,
                    height: u32::MAX,
                }
            }
        } else {
            // Per VK_KHR_wayland_surface & VK_EXT_headless_surface, 0xFFFFFFFF lets the
            // application pick its window/xdg_toplevel extent when creating the swapchain.
            sys::VkExtent2D {
                width: u32::MAX,
                height: u32::MAX,
            }
        };
        #[cfg(target_os = "android")]
        let cur_extent = if surf.base.platform == sys::VK_ICD_WSI_PLATFORM_ANDROID
            && !surf.android.window.is_null()
        {
            let w = android::ANativeWindow_getWidth(surf.android.window);
            let h = android::ANativeWindow_getHeight(surf.android.window);
            if w > 0 && h > 0 {
                sys::VkExtent2D {
                    width: w as u32,
                    height: h as u32,
                }
            } else {
                sys::VkExtent2D {
                    width: u32::MAX,
                    height: u32::MAX,
                }
            }
        } else {
            sys::VkExtent2D {
                width: u32::MAX,
                height: u32::MAX,
            }
        };
        // Match Mesa's Wayland WSI (`WSI_WL_BUMPED_NUM_IMAGES = 4`) so compositors holding the
        // currently scanned-out buffer don't stall `vkAcquireNextImageKHR` in non-FIFO modes.
        #[cfg(not(target_os = "android"))]
        let min_image_count = if surf.base.platform == sys::VK_ICD_WSI_PLATFORM_WAYLAND {
            4
        } else {
            2
        };
        #[cfg(target_os = "android")]
        let min_image_count = 2;
        *p_surface_capabilities = sys::VkSurfaceCapabilitiesKHR {
            minImageCount: min_image_count,
            maxImageCount: wsi::MAX_SWAPCHAIN_IMAGES as u32,
            currentExtent: cur_extent,
            minImageExtent: sys::VkExtent2D {
                width: 1,
                height: 1,
            },
            maxImageExtent: sys::VkExtent2D {
                width: MAX_FB_DIM,
                height: MAX_FB_DIM,
            },
            maxImageArrayLayers: 1,
            supportedTransforms: sys::VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            currentTransform: sys::VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            supportedCompositeAlpha: sys::VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                | sys::VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            supportedUsageFlags: sys::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | sys::VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | sys::VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | sys::VK_IMAGE_USAGE_SAMPLED_BIT,
        };
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_surface_capabilities2_khr(
        physical_device: sys::VkPhysicalDevice,
        p_surface_info: *const sys::VkPhysicalDeviceSurfaceInfo2KHR,
        p_surface_capabilities: *mut sys::VkSurfaceCapabilities2KHR,
    ) -> sys::VkResult {
        if p_surface_info.is_null() || p_surface_capabilities.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let res = Self::get_physical_device_surface_capabilities_khr(
            physical_device,
            (*p_surface_info).surface,
            &mut (*p_surface_capabilities).surfaceCapabilities,
        );
        if res != sys::VK_SUCCESS {
            return res;
        }
        let caps = (*p_surface_capabilities).surfaceCapabilities;
        let mut queried_mode: Option<sys::VkPresentModeKHR> = None;
        walk_pnext((*p_surface_info).pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_KHR {
                let spm = &*(node as *const sys::VkSurfacePresentModeKHR);
                queried_mode = Some(spm.presentMode);
            }
        });
        const ALL_COMPAT_MODES: [sys::VkPresentModeKHR; 4] = [
            sys::VK_PRESENT_MODE_FIFO_KHR,
            sys::VK_PRESENT_MODE_IMMEDIATE_KHR,
            sys::VK_PRESENT_MODE_MAILBOX_KHR,
            sys::VK_PRESENT_MODE_FIFO_LATEST_READY_EXT,
        ];
        // Place the queried present mode first so truncated queries always include it.
        let mut compat_modes = [sys::VK_PRESENT_MODE_FIFO_KHR; 4];
        let mut compat_len = 0usize;
        if let Some(qm) = queried_mode {
            if ALL_COMPAT_MODES.contains(&qm) {
                compat_modes[compat_len] = qm;
                compat_len += 1;
            }
        }
        for &m in &ALL_COMPAT_MODES {
            if !compat_modes[..compat_len].contains(&m) {
                compat_modes[compat_len] = m;
                compat_len += 1;
            }
        }
        walk_pnext_mut((*p_surface_capabilities).pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR => {
                let sc = &mut *(node as *mut sys::VkSurfacePresentScalingCapabilitiesKHR);
                sc.supportedPresentScaling = sys::VK_PRESENT_SCALING_ONE_TO_ONE_BIT_KHR;
                sc.supportedPresentGravityX = sys::VK_PRESENT_GRAVITY_MIN_BIT_KHR;
                sc.supportedPresentGravityY = sys::VK_PRESENT_GRAVITY_MIN_BIT_KHR;
                sc.minScaledImageExtent = caps.minImageExtent;
                sc.maxScaledImageExtent = caps.maxImageExtent;
            }
            sys::VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR => {
                let pmc = &mut *(node as *mut sys::VkSurfacePresentModeCompatibilityKHR);
                if pmc.pPresentModes.is_null() {
                    pmc.presentModeCount = compat_len as u32;
                } else {
                    let n = (pmc.presentModeCount as usize).min(compat_len);
                    for k in 0..n {
                        *pmc.pPresentModes.add(k) = compat_modes[k];
                    }
                    pmc.presentModeCount = n as u32;
                }
            }
            sys::VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR => {
                let p = &mut *(node as *mut sys::VkSurfaceCapabilitiesPresentId2KHR);
                p.presentId2Supported = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR => {
                let p = &mut *(node as *mut sys::VkSurfaceCapabilitiesPresentWait2KHR);
                p.presentWait2Supported = sys::VK_TRUE;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT => {
                let pt = &mut *(node as *mut sys::VkPresentTimingSurfaceCapabilitiesEXT);
                pt.presentTimingSupported = sys::VK_TRUE;
                pt.presentAtAbsoluteTimeSupported = sys::VK_TRUE;
                pt.presentAtRelativeTimeSupported = sys::VK_TRUE;
                pt.presentStageQueries = sys::VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT
                    | sys::VK_PRESENT_STAGE_REQUEST_DEQUEUED_BIT_EXT
                    | sys::VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT
                    | sys::VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;
            }
            sys::VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR => {
                let u2 = &mut *(node as *mut sys::VkImageUsageFlags2CreateInfoKHR);
                u2.usage = caps.supportedUsageFlags as u64;
            }
            _ => {}
        });
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_surface_formats_khr(
        _physical_device: sys::VkPhysicalDevice,
        _surface: sys::VkSurfaceKHR,
        p_surface_format_count: *mut u32,
        p_surface_formats: *mut sys::VkSurfaceFormatKHR,
    ) -> sys::VkResult {
        if p_surface_format_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        const FORMATS: [sys::VkSurfaceFormatKHR; 10] = [
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_B8G8R8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_B8G8R8A8_SRGB,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_SRGB,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                colorSpace: sys::VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R16G16B16A16_SFLOAT,
                colorSpace: sys::VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_BT709_NONLINEAR_EXT,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                colorSpace: sys::VK_COLOR_SPACE_HDR10_ST2084_EXT,
            },
            sys::VkSurfaceFormatKHR {
                format: sys::VK_FORMAT_R8G8B8A8_UNORM,
                colorSpace: sys::VK_COLOR_SPACE_PASS_THROUGH_EXT,
            },
        ];
        let total = FORMATS.len() as u32;
        if p_surface_formats.is_null() {
            *p_surface_format_count = total;
            return sys::VK_SUCCESS;
        }
        let cap = *p_surface_format_count;
        let n = cap.min(total);
        for i in 0..n as usize {
            *p_surface_formats.add(i) = FORMATS[i];
        }
        *p_surface_format_count = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn get_physical_device_surface_formats2_khr(
        _physical_device: sys::VkPhysicalDevice,
        p_surface_info: *const sys::VkPhysicalDeviceSurfaceInfo2KHR,
        p_surface_format_count: *mut u32,
        p_surface_formats: *mut sys::VkSurfaceFormat2KHR,
    ) -> sys::VkResult {
        if p_surface_info.is_null() || p_surface_format_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let mut raw = [sys::VkSurfaceFormatKHR::default(); 16];
        let mut count = if p_surface_formats.is_null() {
            0
        } else {
            (*p_surface_format_count).min(16)
        };
        let res = Self::get_physical_device_surface_formats_khr(
            _physical_device,
            (*p_surface_info).surface,
            &mut count,
            if p_surface_formats.is_null() {
                core::ptr::null_mut()
            } else {
                raw.as_mut_ptr()
            },
        );
        if !p_surface_formats.is_null() {
            for i in 0..count as usize {
                (*p_surface_formats.add(i)).surfaceFormat = raw[i];
            }
        }
        *p_surface_format_count = count;
        res
    }

    unsafe fn get_physical_device_surface_present_modes_khr(
        _physical_device: sys::VkPhysicalDevice,
        surface: sys::VkSurfaceKHR,
        p_present_mode_count: *mut u32,
        p_present_modes: *mut sys::VkPresentModeKHR,
    ) -> sys::VkResult {
        if p_present_mode_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        const ALL_MODES: [sys::VkPresentModeKHR; 4] = [
            sys::VK_PRESENT_MODE_FIFO_KHR,
            sys::VK_PRESENT_MODE_IMMEDIATE_KHR,
            sys::VK_PRESENT_MODE_MAILBOX_KHR,
            sys::VK_PRESENT_MODE_FIFO_LATEST_READY_EXT,
        ];
        const SURFACELESS_MODES: [sys::VkPresentModeKHR; 1] = [sys::VK_PRESENT_MODE_FIFO_KHR];
        let modes: &[sys::VkPresentModeKHR] = if surface.is_null() {
            &SURFACELESS_MODES
        } else {
            &ALL_MODES
        };
        let total = modes.len() as u32;
        if p_present_modes.is_null() {
            *p_present_mode_count = total;
            return sys::VK_SUCCESS;
        }
        let cap = *p_present_mode_count;
        let n = cap.min(total);
        for i in 0..n as usize {
            *p_present_modes.add(i) = modes[i];
        }
        *p_present_mode_count = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn get_device_group_present_capabilities_khr(
        _device: sys::VkDevice,
        p_device_group_present_capabilities: *mut sys::VkDeviceGroupPresentCapabilitiesKHR,
    ) -> sys::VkResult {
        if p_device_group_present_capabilities.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let out = &mut *p_device_group_present_capabilities;
        out.presentMask = [0; 32];
        out.presentMask[0] = 1;
        out.modes = sys::VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
        sys::VK_SUCCESS
    }

    unsafe fn get_device_group_surface_present_modes_khr(
        _device: sys::VkDevice,
        _surface: sys::VkSurfaceKHR,
        p_modes: *mut sys::VkDeviceGroupPresentModeFlagsKHR,
    ) -> sys::VkResult {
        if p_modes.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        *p_modes = sys::VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
        sys::VK_SUCCESS
    }

    unsafe fn get_physical_device_present_rectangles_khr(
        _physical_device: sys::VkPhysicalDevice,
        _surface: sys::VkSurfaceKHR,
        p_rect_count: *mut u32,
        p_rects: *mut sys::VkRect2D,
    ) -> sys::VkResult {
        if p_rect_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        if p_rects.is_null() {
            *p_rect_count = 1;
            return sys::VK_SUCCESS;
        }
        if *p_rect_count == 0 {
            return sys::VK_INCOMPLETE;
        }
        *p_rects = sys::VkRect2D {
            offset: sys::VkOffset2D { x: 0, y: 0 },
            extent: sys::VkExtent2D {
                width: 1,
                height: 1,
            },
        };
        *p_rect_count = 1;
        sys::VK_SUCCESS
    }

    unsafe fn create_swapchain_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkSwapchainCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_swapchain: *mut sys::VkSwapchainKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_swapchain.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        if ci.surface.is_null() || ci.imageExtent.width == 0 || ci.imageExtent.height == 0 {
            return sys::VK_ERROR_SURFACE_LOST_KHR;
        }
        let comp_res = check_image_compression_control(ci.pNext);
        if comp_res != sys::VK_SUCCESS {
            return comp_res;
        }
        let mut has_scaling = false;
        walk_pnext(ci.pNext, |node| {
            if (*node).sType == sys::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_SCALING_CREATE_INFO_KHR {
                let sc = &*(node as *const sys::VkSwapchainPresentScalingCreateInfoKHR);
                if sc.scalingBehavior != 0 {
                    has_scaling = true;
                }
            }
        });
        let _ = has_scaling;
        let surf = &*(ci.surface as *const VrooomSurface);
        let created = match surf.base.platform {
            #[cfg(not(target_os = "android"))]
            sys::VK_ICD_WSI_PLATFORM_WAYLAND => SwapchainState::create_wayland(
                surf.wayland.display,
                surf.wayland.surface,
                ci.imageExtent.width,
                ci.imageExtent.height,
                ci.imageFormat,
                ci.minImageCount,
                ci.presentMode,
                ci.compositeAlpha,
            ),
            #[cfg(not(target_os = "android"))]
            sys::VK_ICD_WSI_PLATFORM_XCB => SwapchainState::create_xcb(
                surf.xcb.connection,
                surf.xcb.window,
                ci.imageExtent.width,
                ci.imageExtent.height,
                ci.imageFormat,
                ci.minImageCount,
                has_scaling,
            ),
            #[cfg(not(target_os = "android"))]
            sys::VK_ICD_WSI_PLATFORM_XLIB => {
                let conn = wsi::xlib_display_to_xcb(surf.xlib.dpy);
                SwapchainState::create_xcb(
                    conn,
                    surf.xlib.window as sys::xcb_window_t,
                    ci.imageExtent.width,
                    ci.imageExtent.height,
                    ci.imageFormat,
                    ci.minImageCount,
                    has_scaling,
                )
            }
            #[cfg(target_os = "android")]
            sys::VK_ICD_WSI_PLATFORM_ANDROID => SwapchainState::create_android(
                surf.android.window,
                ci.imageExtent.width,
                ci.imageExtent.height,
                ci.imageFormat,
                ci.minImageCount,
            ),
            sys::VK_ICD_WSI_PLATFORM_HEADLESS => SwapchainState::create_headless(
                ci.imageExtent.width,
                ci.imageExtent.height,
                ci.imageFormat,
                ci.minImageCount,
            ),
            _ => None,
        };
        let Some((mut sc, mems)) = created else {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        };
        if std::env::var_os("VROOOM_DEBUG_WSI").is_some() {
            eprintln!(
                "[vrooom-wsi] Created {}x{} swapchain ({} images, format={}, backend={})",
                sc.width,
                sc.height,
                sc.image_count,
                sc.format,
                match surf.base.platform {
                    sys::VK_ICD_WSI_PLATFORM_WAYLAND => {
                        if sc.using_dmabuf {
                            "udmabuf/zwp_linux_dmabuf_v1"
                        } else {
                            "wl_shm"
                        }
                    }
                    sys::VK_ICD_WSI_PLATFORM_XCB | sys::VK_ICD_WSI_PLATFORM_XLIB => {
                        if sc.using_dmabuf {
                            "xcb_shm"
                        } else {
                            "xcb_put_image"
                        }
                    }
                    _ => "headless",
                }
            );
        }

        // Register swapchain images directly in DevicePools.images backed by the zero-copy
        // udmabuf / wl_shm / headless mapped pointers!
        {
            let mut imgs = dev.pools.images.lock().unwrap();
            for (i, m) in mems.iter().enumerate() {
                let img_state = ImageState::new_swapchain(
                    sc.width,
                    sc.height,
                    sc.format,
                    m.stride,
                    m.ptr,
                    m.size as u64,
                    ci.imageUsage,
                );
                let Some((slot, gen)) = imgs.insert(img_state) else {
                    for prev in 0..i {
                        let h = sc.image_handles[prev];
                        imgs.remove(h.slot(), h.generation());
                    }
                    return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
                };
                sc.image_handles[i] = GenHandle::pack(HandleKind::Image, slot, gen);
            }
        }

        let img_handles = sc.image_handles;
        let img_cnt = sc.image_count;
        let mut scs = dev.pools.swapchains.lock().unwrap();
        let Some((slot, gen)) = scs.insert(Arc::new(sc)) else {
            drop(scs);
            let mut imgs = dev.pools.images.lock().unwrap();
            for &h in &img_handles[..img_cnt] {
                imgs.remove(h.slot(), h.generation());
            }
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_swapchain = GenHandle::pack(HandleKind::SwapchainKHR, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn get_swapchain_status_khr(
        _device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
    ) -> sys::VkResult {
        if swapchain.is_null() {
            sys::VK_ERROR_OUT_OF_DATE_KHR
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn destroy_swapchain_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || swapchain.is_null() {
            return;
        }
        let _ = Self::device_wait_idle(device);
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        if !h.matches_kind(HandleKind::SwapchainKHR) {
            return;
        }
        let removed = dev
            .pools
            .swapchains
            .lock()
            .unwrap()
            .remove(h.slot(), h.generation());
        if let Some(sc) = removed {
            let mut imgs = dev.pools.images.lock().unwrap();
            for i in 0..sc.image_count {
                let ih = sc.image_handles[i];
                imgs.remove(ih.slot(), ih.generation());
            }
        }
    }

    unsafe fn get_swapchain_images_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_image_count: *mut u32,
        p_swapchain_images: *mut sys::VkImage,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_swapchain_image_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let scs = dev.pools.swapchains.lock().unwrap();
        let Some(sc) = scs.get(h.slot(), h.generation()) else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let total = sc.image_count as u32;
        if p_swapchain_images.is_null() {
            *p_swapchain_image_count = total;
            return sys::VK_SUCCESS;
        }
        let cap = *p_swapchain_image_count;
        let n = cap.min(total);
        for i in 0..n as usize {
            *p_swapchain_images.add(i) = sc.image_handles[i].into_raw_handle();
        }
        *p_swapchain_image_count = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn acquire_next_image_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        timeout: u64,
        semaphore: sys::VkSemaphore,
        fence: sys::VkFence,
        p_image_index: *mut u32,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_image_index.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let sc_arc = {
            let h = GenHandle::from_raw_handle(swapchain);
            let scs = dev.pools.swapchains.lock().unwrap();
            scs.get(h.slot(), h.generation()).cloned()
        };
        let Some(sc) = sc_arc else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };

        let idx = match sc.acquire_next_image(timeout) {
            Ok(i) => i,
            Err(res) => return res,
        };
        vrooom_jit::SharedCachePool::invalidate_textures_if_init();
        *p_image_index = idx;

        if !semaphore.is_null() {
            let sh = GenHandle::from_raw_handle(semaphore);
            let sems = dev.pools.semaphores.lock().unwrap();
            if let Some(sem) = sems.get(sh.slot(), sh.generation()) {
                sem.signal();
            }
        }
        if !fence.is_null() {
            let fh = GenHandle::from_raw_handle(fence);
            let fences = dev.pools.fences.lock().unwrap();
            if let Some(f) = fences.get(fh.slot(), fh.generation()) {
                f.signal();
            }
        }
        sys::VK_SUCCESS
    }

    unsafe fn acquire_next_image2_khr(
        device: sys::VkDevice,
        p_acquire_info: *const sys::VkAcquireNextImageInfoKHR,
        p_image_index: *mut u32,
    ) -> sys::VkResult {
        if p_acquire_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let ai = &*p_acquire_info;
        Self::acquire_next_image_khr(
            device,
            ai.swapchain,
            ai.timeout,
            ai.semaphore,
            ai.fence,
            p_image_index,
        )
    }

    unsafe fn queue_present_khr(
        queue: sys::VkQueue,
        p_present_info: *const sys::VkPresentInfoKHR,
    ) -> sys::VkResult {
        if queue.is_null() || p_present_info.is_null() {
            return sys::VK_ERROR_DEVICE_LOST;
        }
        let q = &*(queue as *const VrooomQueue);
        let dev = &*q.device;
        let pi = &*p_present_info;
        let pres_t0 = if stats::enabled() || stats::profile_enabled() {
            stats::prof_touch_origin(dev.cp_shared.scheduler.config.worker_threads);
            Some(std::time::Instant::now())
        } else {
            None
        };
        stats::STATS.presents.fetch_add(1, Ordering::Relaxed);

        // Wait on all wait semaphores first (released by CP after wait_all_work_idle()).
        if pi.waitSemaphoreCount > 0 && !pi.pWaitSemaphores.is_null() {
            let n = pi.waitSemaphoreCount as usize;
            let mut stack_waits: [Option<Arc<SemaphoreState>>; 8] = Default::default();
            let mut extra_waits: Vec<Arc<SemaphoreState>> = Vec::new();
            let mut stack_len = 0usize;
            {
                let sems = dev.pools.semaphores.lock().unwrap();
                for i in 0..n {
                    let h = GenHandle::from_raw_handle(*pi.pWaitSemaphores.add(i));
                    if let Some(sem) = sems.get(h.slot(), h.generation()) {
                        if stack_len < 8 {
                            stack_waits[stack_len] = Some(Arc::clone(sem));
                            stack_len += 1;
                        } else {
                            extra_waits.push(Arc::clone(sem));
                        }
                    }
                }
            }
            for slot in &mut stack_waits[..stack_len] {
                if let Some(sem) = slot.take() {
                    sem.wait_and_consume(&dev.cp_shared.shutdown);
                }
            }
            for sem in extra_waits {
                sem.wait_and_consume(&dev.cp_shared.shutdown);
            }
        } else {
            let _ = Self::queue_wait_idle(queue);
        }
        let wsi_t0 = if let Some(t0) = pres_t0 {
            if stats::profile_enabled() {
                stats::PROF
                    .present_sem_ns
                    .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                stats::PROF.presents.fetch_add(1, Ordering::Relaxed);
            }
            Some(std::time::Instant::now())
        } else {
            None
        };

        let mut present_fences: *const sys::VkFence = core::ptr::null();
        let mut present_fence_cnt = 0usize;
        let mut present_ids: *const u64 = core::ptr::null();
        let mut present_id_cnt = 0usize;
        let mut google_times: *const sys::VkPresentTimeGOOGLE = core::ptr::null();
        let mut google_time_cnt = 0usize;
        let mut ext_timings: *const sys::VkPresentTimingInfoEXT = core::ptr::null();
        let mut ext_timing_cnt = 0usize;
        walk_pnext(pi.pNext, |node| match (*node).sType {
            sys::VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR => {
                let pf = &*(node as *const sys::VkSwapchainPresentFenceInfoKHR);
                present_fences = pf.pFences;
                present_fence_cnt = pf.swapchainCount as usize;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_ID_KHR => {
                let pid = &*(node as *const sys::VkPresentIdKHR);
                present_ids = pid.pPresentIds;
                present_id_cnt = pid.swapchainCount as usize;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR => {
                let pid = &*(node as *const sys::VkPresentId2KHR);
                present_ids = pid.pPresentIds;
                present_id_cnt = pid.swapchainCount as usize;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE => {
                let gt = &*(node as *const sys::VkPresentTimesInfoGOOGLE);
                google_times = gt.pTimes;
                google_time_cnt = gt.swapchainCount as usize;
            }
            sys::VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT => {
                let et = &*(node as *const sys::VkPresentTimingsInfoEXT);
                ext_timings = et.pTimingInfos;
                ext_timing_cnt = et.swapchainCount as usize;
            }
            _ => {}
        });

        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        let now_ns = (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64);

        let mut overall = sys::VK_SUCCESS;
        if !pi.pSwapchains.is_null() && !pi.pImageIndices.is_null() {
            for i in 0..pi.swapchainCount as usize {
                let sc_h = GenHandle::from_raw_handle(*pi.pSwapchains.add(i));
                let img_idx = *pi.pImageIndices.add(i);
                let sc_arc = {
                    let scs = dev.pools.swapchains.lock().unwrap();
                    scs.get(sc_h.slot(), sc_h.generation()).cloned()
                };
                let res = match sc_arc {
                    Some(sc) => {
                        let et = if !ext_timings.is_null() && i < ext_timing_cnt {
                            let e = &*ext_timings.add(i);
                            Some((e.flags, e.targetTime, e.timeDomainId, e.presentStageQueries))
                        } else {
                            None
                        };
                        if et.is_some_and(|(_, _, _, sm)| sm != 0) && sc.is_ext_timing_queue_full() {
                            sys::VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT
                        } else {
                            let r = sc.present(img_idx);
                            if r == sys::VK_SUCCESS {
                                let pid = if !present_ids.is_null() && i < present_id_cnt {
                                    let v = *present_ids.add(i);
                                    (v != 0).then_some(v)
                                } else {
                                    None
                                };
                                let gt = if !google_times.is_null() && i < google_time_cnt {
                                    let g = &*google_times.add(i);
                                    Some((g.presentID, g.desiredPresentTime))
                                } else {
                                    None
                                };
                                sc.record_present(pid, gt, et, now_ns);
                            }
                            r
                        }
                    }
                    None => sys::VK_ERROR_OUT_OF_DATE_KHR,
                };
                if !present_fences.is_null() && i < present_fence_cnt {
                    let fh_raw = *present_fences.add(i);
                    if !fh_raw.is_null() {
                        let fh = GenHandle::from_raw_handle(fh_raw);
                        let fences = dev.pools.fences.lock().unwrap();
                        if let Some(f) = fences.get(fh.slot(), fh.generation()) {
                            f.signal();
                        }
                    }
                }
                if !pi.pResults.is_null() {
                    *pi.pResults.add(i) = res;
                }
                if res != sys::VK_SUCCESS && overall == sys::VK_SUCCESS {
                    overall = res;
                }
            }
        }
        if let Some(wt0) = wsi_t0 {
            if stats::profile_enabled() {
                stats::PROF
                    .present_wsi_ns
                    .fetch_add(wt0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        if let Some(t0) = pres_t0 {
            stats::STATS
                .present_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        stats::maybe_dump(&dev.pools);
        overall
    }

    unsafe fn release_swapchain_images_khr(
        device: sys::VkDevice,
        p_release_info: *const sys::VkReleaseSwapchainImagesInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_release_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ri = &*p_release_info;
        let h = GenHandle::from_raw_handle(ri.swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        if !ri.pImageIndices.is_null() && ri.imageIndexCount > 0 {
            let indices =
                core::slice::from_raw_parts(ri.pImageIndices, ri.imageIndexCount as usize);
            sc.release_images(indices);
        }
        sys::VK_SUCCESS
    }

    unsafe fn set_hdr_metadata_ext(
        device: sys::VkDevice,
        swapchain_count: u32,
        p_swapchains: *const sys::VkSwapchainKHR,
        p_metadata: *const sys::VkHdrMetadataEXT,
    ) {
        if device.is_null() || p_swapchains.is_null() || p_metadata.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let scs = dev.pools.swapchains.lock().unwrap();
        for i in 0..swapchain_count as usize {
            let h = GenHandle::from_raw_handle(*p_swapchains.add(i));
            if let Some(sc) = scs.get(h.slot(), h.generation()) {
                sc.timing.lock().unwrap().hdr_metadata = Some(*p_metadata.add(i));
            }
        }
    }

    unsafe fn wait_for_present_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        present_id: u64,
        timeout: u64,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        match sc_opt {
            Some(sc) => sc.wait_for_present(present_id, timeout),
            None => sys::VK_ERROR_OUT_OF_DATE_KHR,
        }
    }

    unsafe fn wait_for_present2_khr(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_present_wait2_info: *const sys::VkPresentWait2InfoKHR,
    ) -> sys::VkResult {
        if p_present_wait2_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let info = &*p_present_wait2_info;
        Self::wait_for_present_khr(device, swapchain, info.presentId, info.timeout)
    }

    unsafe fn get_refresh_cycle_duration_google(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_display_timing_properties: *mut sys::VkRefreshCycleDurationGOOGLE,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_display_timing_properties.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        (*p_display_timing_properties).refreshDuration = 16_666_667; // 60 Hz
        sys::VK_SUCCESS
    }

    unsafe fn get_past_presentation_timing_google(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_presentation_timing_count: *mut u32,
        p_presentation_timings: *mut sys::VkPastPresentationTimingGOOGLE,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_presentation_timing_count.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let mut t = sc.timing.lock().unwrap();
        let total = t.past_google.len() as u32;
        if p_presentation_timings.is_null() {
            *p_presentation_timing_count = total;
            return sys::VK_SUCCESS;
        }
        let cap = *p_presentation_timing_count;
        let n = cap.min(total);
        for i in 0..n as usize {
            if let Some(rec) = t.past_google.pop_front() {
                *p_presentation_timings.add(i) = rec;
            }
        }
        *p_presentation_timing_count = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn set_swapchain_present_timing_queue_size_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        size: u32,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let mut t = sc.timing.lock().unwrap();
        t.timing_queue_size = (size as usize).min(65536);
        while t.past_ext.len() > t.timing_queue_size {
            t.past_ext.pop_front();
        }
        sys::VK_SUCCESS
    }

    unsafe fn get_swapchain_timing_properties_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_timing_properties: *mut sys::VkSwapchainTimingPropertiesEXT,
        p_swapchain_timing_properties_counter: *mut u64,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_swapchain_timing_properties.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let t = sc.timing.lock().unwrap();
        (*p_swapchain_timing_properties).refreshDuration = 16_666_667;
        (*p_swapchain_timing_properties).refreshInterval = 0;
        if !p_swapchain_timing_properties_counter.is_null() {
            *p_swapchain_timing_properties_counter = t.timing_props_counter;
        }
        sys::VK_SUCCESS
    }

    unsafe fn get_swapchain_time_domain_properties_ext(
        device: sys::VkDevice,
        swapchain: sys::VkSwapchainKHR,
        p_swapchain_time_domain_properties: *mut sys::VkSwapchainTimeDomainPropertiesEXT,
        p_time_domains_counter: *mut u64,
    ) -> sys::VkResult {
        if device.is_null() || swapchain.is_null() || p_swapchain_time_domain_properties.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let t = sc.timing.lock().unwrap();
        if !p_time_domains_counter.is_null() {
            *p_time_domains_counter = t.time_domains_counter;
        }
        const DOMAINS: [sys::VkTimeDomainKHR; 3] = [
            sys::VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT,
            sys::VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT,
            sys::VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT,
        ];
        const IDS: [u64; 3] = [1, 2, 3];
        let out = &mut *p_swapchain_time_domain_properties;
        if out.pTimeDomains.is_null() && out.pTimeDomainIds.is_null() {
            out.timeDomainCount = DOMAINS.len() as u32;
            return sys::VK_SUCCESS;
        }
        let cap = out.timeDomainCount as usize;
        let n = cap.min(DOMAINS.len());
        for i in 0..n {
            if !out.pTimeDomains.is_null() {
                *out.pTimeDomains.add(i) = DOMAINS[i];
            }
            if !out.pTimeDomainIds.is_null() {
                *out.pTimeDomainIds.add(i) = IDS[i];
            }
        }
        out.timeDomainCount = n as u32;
        if n < DOMAINS.len() {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    unsafe fn get_past_presentation_timing_ext(
        device: sys::VkDevice,
        p_past_presentation_timing_info: *const sys::VkPastPresentationTimingInfoEXT,
        p_past_presentation_timing_properties: *mut sys::VkPastPresentationTimingPropertiesEXT,
    ) -> sys::VkResult {
        if device.is_null()
            || p_past_presentation_timing_info.is_null()
            || p_past_presentation_timing_properties.is_null()
        {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_past_presentation_timing_info;
        let out = &mut *p_past_presentation_timing_properties;
        let h = GenHandle::from_raw_handle(info.swapchain);
        let sc_opt = dev
            .pools
            .swapchains
            .lock()
            .unwrap()
            .get(h.slot(), h.generation())
            .cloned();
        let Some(sc) = sc_opt else {
            return sys::VK_ERROR_OUT_OF_DATE_KHR;
        };
        let mut t = sc.timing.lock().unwrap();
        out.timingPropertiesCounter = t.timing_props_counter;
        out.timeDomainsCounter = t.time_domains_counter;
        let total = t.past_ext.len() as u32;
        if out.pPresentationTimings.is_null() {
            out.presentationTimingCount = total;
            return sys::VK_SUCCESS;
        }
        let cap = out.presentationTimingCount;
        let n = cap.min(total);
        const ALL_STAGES: [sys::VkPresentStageFlagBitsEXT; 4] = [
            sys::VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT,
            sys::VK_PRESENT_STAGE_REQUEST_DEQUEUED_BIT_EXT,
            sys::VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT,
            sys::VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT,
        ];
        let mut any_stage_query = false;
        for i in 0..n as usize {
            if (*out.pPresentationTimings.add(i)).pPresentStages.is_null() {
                any_stage_query = true;
                break;
            }
        }
        for i in 0..n as usize {
            let rec_opt = if any_stage_query {
                t.past_ext.get(i).cloned()
            } else {
                t.past_ext.pop_front()
            };
            if let Some(rec) = rec_opt {
                let dst = &mut *out.pPresentationTimings.add(i);
                dst.presentId = rec.present_id;
                dst.targetTime = rec.target_time;
                dst.timeDomain = rec.time_domain;
                dst.timeDomainId = rec.time_domain_id;
                dst.reportComplete = sys::VK_TRUE;
                let mut filled = 0u32;
                if !dst.pPresentStages.is_null() {
                    let max_st = dst.presentStageCount;
                    for &st_bit in &ALL_STAGES {
                        if (rec.stage_mask & st_bit) != 0 && filled < max_st {
                            *dst.pPresentStages.add(filled as usize) = sys::VkPresentStageTimeEXT {
                                stage: st_bit,
                                time: rec.time_ns,
                            };
                            filled += 1;
                        }
                    }
                } else {
                    for &st_bit in &ALL_STAGES {
                        if (rec.stage_mask & st_bit) != 0 {
                            filled += 1;
                        }
                    }
                }
                dst.presentStageCount = filled;
            }
        }
        out.presentationTimingCount = n;
        if n < total {
            sys::VK_INCOMPLETE
        } else {
            sys::VK_SUCCESS
        }
    }

    // ========================================================================
    // VK_KHR_deferred_host_operations
    // ========================================================================

    unsafe fn create_deferred_operation_khr(
        device: sys::VkDevice,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_deferred_operation: *mut sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_deferred_operation.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let mut ops = dev.pools.deferred_ops.lock().unwrap();
        let Some((slot, gen)) = ops.insert(Arc::new(DeferredOperationState::new())) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_deferred_operation =
            GenHandle::pack(HandleKind::DeferredOperationKHR, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_deferred_operation_khr(
        device: sys::VkDevice,
        operation: sys::VkDeferredOperationKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || operation.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(operation);
        if h.matches_kind(HandleKind::DeferredOperationKHR) {
            dev.pools
                .deferred_ops
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
        }
    }

    unsafe fn get_deferred_operation_max_concurrency_khr(
        _device: sys::VkDevice,
        _operation: sys::VkDeferredOperationKHR,
    ) -> u32 {
        // Synchronous completion: 0 means the deferred operation is already complete.
        0
    }

    unsafe fn get_deferred_operation_result_khr(
        device: sys::VkDevice,
        operation: sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        if device.is_null() || operation.is_null() {
            return sys::VK_SUCCESS;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(operation);
        let ops = dev.pools.deferred_ops.lock().unwrap();
        ops.get(h.slot(), h.generation())
            .map(|op| op.result.load(Ordering::Acquire))
            .unwrap_or(sys::VK_SUCCESS)
    }

    unsafe fn deferred_operation_join_khr(
        _device: sys::VkDevice,
        _operation: sys::VkDeferredOperationKHR,
    ) -> sys::VkResult {
        sys::VK_SUCCESS
    }

    // ========================================================================
    // VK_KHR_acceleration_structure
    // ========================================================================

    unsafe fn create_acceleration_structure_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkAccelerationStructureCreateInfoKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_acceleration_structure: *mut sys::VkAccelerationStructureKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_acceleration_structure.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let buf_h = GenHandle::from_raw_handle(ci.buffer);
        // Note: Vulkan permits calling `vkCreateAccelerationStructureKHR` on a `VkBuffer` whose
        // memory will be bound later via `vkBindBufferMemory` (`m_creationBufferUnbounded` in CTS).
        // When unbound, store `ptr = null` and resolve dynamically via `resolve_as_ptr_size`.
        let (ptr, as_size) = {
            let bufs = dev.pools.buffers.lock().unwrap();
            let Some(buf) = bufs.get(buf_h.slot(), buf_h.generation()) else {
                return sys::VK_ERROR_INITIALIZATION_FAILED;
            };
            if !buf.bound_ptr.is_null() && ci.offset <= buf.bound_size {
                (
                    buf.bound_ptr.add(ci.offset as usize),
                    ci.size.min(buf.bound_size - ci.offset),
                )
            } else {
                (core::ptr::null_mut(), ci.size)
            }
        };
        let mut pool = dev.pools.accel_structs.lock().unwrap();
        let Some((slot, gen)) = pool.insert(AccelerationStructureState {
            ptr,
            size: as_size,
            as_type: ci.type_ as u32,
            buffer: buf_h,
            offset: ci.offset,
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_acceleration_structure =
            GenHandle::pack(HandleKind::AccelerationStructureKHR, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn create_acceleration_structure2_khr(
        device: sys::VkDevice,
        p_create_info: *const sys::VkAccelerationStructureCreateInfo2KHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
        p_acceleration_structure: *mut sys::VkAccelerationStructureKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_create_info.is_null() || p_acceleration_structure.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let ci = &*p_create_info;
        let ptr = ci.addressRange.address as *mut u8;
        let as_size = ci.addressRange.size;
        let mut pool = dev.pools.accel_structs.lock().unwrap();
        let Some((slot, gen)) = pool.insert(AccelerationStructureState {
            ptr,
            size: as_size,
            as_type: ci.type_ as u32,
            buffer: GenHandle::NULL,
            offset: 0,
        }) else {
            return sys::VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        *p_acceleration_structure =
            GenHandle::pack(HandleKind::AccelerationStructureKHR, slot, gen).into_raw_handle();
        sys::VK_SUCCESS
    }

    unsafe fn destroy_acceleration_structure_khr(
        device: sys::VkDevice,
        acceleration_structure: sys::VkAccelerationStructureKHR,
        _p_allocator: *const sys::VkAllocationCallbacks,
    ) {
        if device.is_null() || acceleration_structure.is_null() {
            return;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle(acceleration_structure);
        if h.matches_kind(HandleKind::AccelerationStructureKHR) {
            dev.pools
                .accel_structs
                .lock()
                .unwrap()
                .remove(h.slot(), h.generation());
            dev.pools.descriptor_epoch.fetch_add(1, Ordering::Release);
        }
    }

    unsafe fn get_acceleration_structure_build_sizes_khr(
        _device: sys::VkDevice,
        _build_type: sys::VkAccelerationStructureBuildTypeKHR,
        p_build_info: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        p_max_primitive_counts: *const u32,
        p_size_info: *mut sys::VkAccelerationStructureBuildSizesInfoKHR,
    ) {
        if p_build_info.is_null() || p_size_info.is_null() {
            return;
        }
        let info = &*p_build_info;
        let mut total_prims = 0u64;
        if !p_max_primitive_counts.is_null() {
            for g in 0..info.geometryCount as usize {
                total_prims = total_prims.saturating_add(*p_max_primitive_counts.add(g) as u64);
            }
        }
        let is_tlas = info.type_ == sys::VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
            || (info.geometryCount > 0 && {
                let g0 = if !info.pGeometries.is_null() {
                    Some(&*info.pGeometries)
                } else if !info.ppGeometries.is_null() && !(*info.ppGeometries).is_null() {
                    Some(&**info.ppGeometries)
                } else {
                    None
                };
                g0.is_some_and(|g| g.geometryType == sys::VK_GEOMETRY_TYPE_INSTANCES_KHR)
            });
        let (as_size, build_scratch, update_scratch) =
            vrooom_jit::rt::calc_build_sizes(is_tlas, total_prims);
        let out = &mut *p_size_info;
        out.accelerationStructureSize = as_size;
        out.buildScratchSize = build_scratch;
        out.updateScratchSize = update_scratch;
    }

    unsafe fn get_acceleration_structure_device_address_khr(
        device: sys::VkDevice,
        p_info: *const sys::VkAccelerationStructureDeviceAddressInfoKHR,
    ) -> sys::VkDeviceAddress {
        if device.is_null() || p_info.is_null() {
            return 0;
        }
        let dev = &*(device as *const VrooomDevice);
        let h = GenHandle::from_raw_handle((*p_info).accelerationStructure);
        let a_opt = {
            let pool = dev.pools.accel_structs.lock().unwrap();
            pool.get(h.slot(), h.generation()).copied()
        };
        a_opt
            .map(|a| resolve_as_ptr_size(&dev.pools, &a).0 as u64)
            .unwrap_or(0)
    }

    unsafe fn get_device_acceleration_structure_compatibility_khr(
        _device: sys::VkDevice,
        p_version_info: *const sys::VkAccelerationStructureVersionInfoKHR,
        p_compatibility: *mut sys::VkAccelerationStructureCompatibilityKHR,
    ) {
        if p_compatibility.is_null() {
            return;
        }
        let ok = if p_version_info.is_null() {
            false
        } else {
            vrooom_jit::rt::is_version_compatible((*p_version_info).pVersionData)
        };
        *p_compatibility = if ok {
            sys::VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
        } else {
            sys::VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR
        };
    }

    unsafe fn cmd_build_acceleration_structures_khr(
        command_buffer: sys::VkCommandBuffer,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        pp_build_range_infos: *const *const sys::VkAccelerationStructureBuildRangeInfoKHR,
    ) {
        if command_buffer.is_null()
            || info_count == 0
            || p_infos.is_null()
            || pp_build_range_infos.is_null()
        {
            return;
        }
        let entries =
            collect_as_build_entries(info_count, p_infos, Some(pp_build_range_infos), None, false);
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Box::new(AsCmdJob::Build { entries }));
        let job_ptr = (&**cb.as_jobs.last().unwrap() as *const AsCmdJob) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::BuildAccelerationStructuresKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    unsafe fn cmd_build_acceleration_structures_indirect_khr(
        command_buffer: sys::VkCommandBuffer,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        p_indirect_device_addresses: *const sys::VkDeviceAddress,
        p_indirect_strides: *const u32,
        _pp_max_primitive_counts: *const *const u32,
    ) {
        if command_buffer.is_null()
            || info_count == 0
            || p_infos.is_null()
            || p_indirect_device_addresses.is_null()
            || p_indirect_strides.is_null()
        {
            return;
        }
        let entries = collect_as_build_entries(
            info_count,
            p_infos,
            None,
            Some((p_indirect_device_addresses, p_indirect_strides)),
            false,
        );
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Box::new(AsCmdJob::Build { entries }));
        let job_ptr = (&**cb.as_jobs.last().unwrap() as *const AsCmdJob) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::BuildAccelerationStructuresIndirectKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    unsafe fn cmd_copy_acceleration_structure_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyAccelerationStructureInfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Box::new(AsCmdJob::Copy {
            src: GenHandle::from_raw_handle(info.src),
            dst: GenHandle::from_raw_handle(info.dst),
            mode: info.mode as u32,
        }));
        let job_ptr = (&**cb.as_jobs.last().unwrap() as *const AsCmdJob) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyAccelerationStructureKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    unsafe fn cmd_copy_acceleration_structure_to_memory_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyAccelerationStructureToMemoryInfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Box::new(AsCmdJob::CopyToMemory {
            src: GenHandle::from_raw_handle(info.src),
            dst_addr: info.dst.deviceAddress,
        }));
        let job_ptr = (&**cb.as_jobs.last().unwrap() as *const AsCmdJob) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyAccelerationStructureToMemoryKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    unsafe fn cmd_copy_memory_to_acceleration_structure_khr(
        command_buffer: sys::VkCommandBuffer,
        p_info: *const sys::VkCopyMemoryToAccelerationStructureInfoKHR,
    ) {
        if command_buffer.is_null() || p_info.is_null() {
            return;
        }
        let info = &*p_info;
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Box::new(AsCmdJob::CopyFromMemory {
            src_addr: info.src.deviceAddress,
            dst: GenHandle::from_raw_handle(info.dst),
        }));
        let job_ptr = (&**cb.as_jobs.last().unwrap() as *const AsCmdJob) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::CopyMemoryToAccelerationStructureKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    unsafe fn cmd_write_acceleration_structures_properties_khr(
        command_buffer: sys::VkCommandBuffer,
        acceleration_structure_count: u32,
        p_acceleration_structures: *const sys::VkAccelerationStructureKHR,
        query_type: sys::VkQueryType,
        query_pool: sys::VkQueryPool,
        first_query: u32,
    ) {
        if command_buffer.is_null()
            || acceleration_structure_count == 0
            || p_acceleration_structures.is_null()
            || query_pool.is_null()
        {
            return;
        }
        let mut accel_structs = Vec::with_capacity(acceleration_structure_count as usize);
        for i in 0..acceleration_structure_count as usize {
            accel_structs.push(GenHandle::from_raw_handle(*p_acceleration_structures.add(i)));
        }
        let cb = &mut *(command_buffer as *mut VrooomCommandBuffer);
        cb.as_jobs.push(Box::new(AsCmdJob::WriteProperties {
            accel_structs,
            query_type,
            query_pool: GenHandle::from_raw_handle(query_pool),
            first_query,
        }));
        let job_ptr = (&**cb.as_jobs.last().unwrap() as *const AsCmdJob) as u64;
        let _ = cb.tokens.push_pod(
            CmdOpcode::WriteAccelerationStructuresPropertiesKHR,
            0,
            &CmdAsJobPayload { job_ptr },
        );
    }

    unsafe fn build_acceleration_structures_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        info_count: u32,
        p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
        pp_build_range_infos: *const *const sys::VkAccelerationStructureBuildRangeInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_infos.is_null() || pp_build_range_infos.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let entries =
            collect_as_build_entries(info_count, p_infos, Some(pp_build_range_infos), None, true);
        execute_as_cmd_job(&dev.pools, &AsCmdJob::Build { entries });
        finish_host_as_op(dev, deferred_operation)
    }

    unsafe fn copy_acceleration_structure_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyAccelerationStructureInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_info;
        execute_as_cmd_job(
            &dev.pools,
            &AsCmdJob::Copy {
                src: GenHandle::from_raw_handle(info.src),
                dst: GenHandle::from_raw_handle(info.dst),
                mode: info.mode as u32,
            },
        );
        finish_host_as_op(dev, deferred_operation)
    }

    unsafe fn copy_acceleration_structure_to_memory_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyAccelerationStructureToMemoryInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_info;
        execute_as_cmd_job(
            &dev.pools,
            &AsCmdJob::CopyToMemory {
                src: GenHandle::from_raw_handle(info.src),
                dst_addr: info.dst.hostAddress as u64,
            },
        );
        finish_host_as_op(dev, deferred_operation)
    }

    unsafe fn copy_memory_to_acceleration_structure_khr(
        device: sys::VkDevice,
        deferred_operation: sys::VkDeferredOperationKHR,
        p_info: *const sys::VkCopyMemoryToAccelerationStructureInfoKHR,
    ) -> sys::VkResult {
        if device.is_null() || p_info.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let info = &*p_info;
        execute_as_cmd_job(
            &dev.pools,
            &AsCmdJob::CopyFromMemory {
                src_addr: info.src.hostAddress as u64,
                dst: GenHandle::from_raw_handle(info.dst),
            },
        );
        finish_host_as_op(dev, deferred_operation)
    }

    unsafe fn write_acceleration_structures_properties_khr(
        device: sys::VkDevice,
        acceleration_structure_count: u32,
        p_acceleration_structures: *const sys::VkAccelerationStructureKHR,
        query_type: sys::VkQueryType,
        data_size: usize,
        p_data: *mut c_void,
        stride: usize,
    ) -> sys::VkResult {
        if device.is_null() || p_acceleration_structures.is_null() || p_data.is_null() {
            return sys::VK_ERROR_INITIALIZATION_FAILED;
        }
        let dev = &*(device as *const VrooomDevice);
        let bufs = dev.pools.buffers.lock().unwrap();
        let as_guard = dev.pools.accel_structs.lock().unwrap();
        let step = stride.max(core::mem::size_of::<u64>());
        let dst_bytes = p_data as *mut u8;
        for i in 0..acceleration_structure_count as usize {
            let off = i * step;
            if off + 8 > data_size {
                break;
            }
            let h = GenHandle::from_raw_handle(*p_acceleration_structures.add(i));
            let val = if let Some(a) = as_guard.get(h.slot(), h.generation()) {
                let (a_ptr, _) = resolve_as_ptr_size_with_bufs(a, &bufs);
                match query_type {
                    sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR
                    | sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR => {
                        vrooom_jit::rt::query_compacted_size(a_ptr)
                    }
                    sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR => {
                        vrooom_jit::rt::query_serialization_size(a_ptr)
                    }
                    sys::VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR => {
                        vrooom_jit::rt::query_serialization_blas_pointers(a_ptr)
                    }
                    _ => vrooom_jit::rt::query_compacted_size(a_ptr),
                }
            } else {
                0
            };
            core::ptr::write_unaligned(dst_bytes.add(off) as *mut u64, val);
        }
        sys::VK_SUCCESS
    }
}

unsafe fn finish_host_as_op(
    dev: &VrooomDevice,
    deferred_operation: sys::VkDeferredOperationKHR,
) -> sys::VkResult {
    if deferred_operation.is_null() {
        return sys::VK_SUCCESS;
    }
    let h = GenHandle::from_raw_handle(deferred_operation);
    if let Some(op) = dev
        .pools
        .deferred_ops
        .lock()
        .unwrap()
        .get(h.slot(), h.generation())
    {
        op.result.store(sys::VK_SUCCESS, Ordering::Release);
    }
    sys::VK_OPERATION_NOT_DEFERRED_KHR
}

unsafe fn collect_as_build_entries(
    info_count: u32,
    p_infos: *const sys::VkAccelerationStructureBuildGeometryInfoKHR,
    pp_ranges: Option<*const *const sys::VkAccelerationStructureBuildRangeInfoKHR>,
    indirect: Option<(*const sys::VkDeviceAddress, *const u32)>,
    is_host: bool,
) -> Vec<AsBuildEntry> {
    let read_const_addr = |u: sys::VkDeviceOrHostAddressConstKHR| -> u64 {
        if is_host {
            u.hostAddress as u64
        } else {
            u.deviceAddress
        }
    };
    let mut entries = Vec::with_capacity(info_count as usize);
    for i in 0..info_count as usize {
        let info = &*p_infos.add(i);
        let dst_as = GenHandle::from_raw_handle(info.dstAccelerationStructure);
        let range_base = pp_ranges.and_then(|pp| {
            let p = *pp.add(i);
            if p.is_null() {
                None
            } else {
                Some(p)
            }
        });
        let ind_opt = indirect.map(|(addrs, strides)| (*addrs.add(i), *strides.add(i)));
        let is_tlas = info.type_ == sys::VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        let mut blas_geoms = Vec::new();
        let mut tlas_geoms = Vec::new();

        for g in 0..info.geometryCount as usize {
            let geom_opt = if !info.pGeometries.is_null() {
                Some(&*info.pGeometries.add(g))
            } else if !info.ppGeometries.is_null() {
                let gp = *info.ppGeometries.add(g);
                if gp.is_null() {
                    None
                } else {
                    Some(&*gp)
                }
            } else {
                None
            };
            let Some(geom) = geom_opt else {
                continue;
            };
            let range = range_base
                .map(|rb| *rb.add(g))
                .unwrap_or_else(sys::VkAccelerationStructureBuildRangeInfoKHR::default);
            match geom.geometryType {
                sys::VK_GEOMETRY_TYPE_TRIANGLES_KHR => {
                    let t = geom.geometry.triangles;
                    blas_geoms.push(vrooom_jit::rt::BlasGeomInput::Triangles {
                        geometry_index: g as u32,
                        geometry_flags: geom.flags,
                        vertex_format: t.vertexFormat as u32,
                        vertex_data: read_const_addr(t.vertexData),
                        vertex_stride: t.vertexStride,
                        max_vertex: t.maxVertex,
                        index_type: t.indexType as u32,
                        index_data: read_const_addr(t.indexData),
                        transform_data: read_const_addr(t.transformData),
                        primitive_count: range.primitiveCount,
                        primitive_offset: range.primitiveOffset,
                        first_vertex: range.firstVertex,
                        transform_offset: range.transformOffset,
                    });
                }
                sys::VK_GEOMETRY_TYPE_AABBS_KHR => {
                    let a = geom.geometry.aabbs;
                    blas_geoms.push(vrooom_jit::rt::BlasGeomInput::Aabbs {
                        geometry_index: g as u32,
                        geometry_flags: geom.flags,
                        data: read_const_addr(a.data),
                        stride: a.stride,
                        primitive_count: range.primitiveCount,
                        primitive_offset: range.primitiveOffset,
                    });
                }
                sys::VK_GEOMETRY_TYPE_INSTANCES_KHR => {
                    let inst = geom.geometry.instances;
                    tlas_geoms.push(vrooom_jit::rt::TlasGeomInput {
                        data: read_const_addr(inst.data),
                        array_of_pointers: inst.arrayOfPointers != 0,
                        primitive_count: range.primitiveCount,
                        primitive_offset: range.primitiveOffset,
                    });
                }
                _ => {}
            }
        }
        let entry_is_tlas = is_tlas || (!tlas_geoms.is_empty() && blas_geoms.is_empty());
        entries.push(AsBuildEntry {
            dst_as,
            is_tlas: entry_is_tlas,
            is_host,
            build_flags: info.flags,
            blas_geoms,
            tlas_geoms,
            indirect: ind_opt,
        });
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_layout_sets_luma_stride_of_multiplane_image() {
        let mut info: sys::VkImageCreateInfo = unsafe { core::mem::zeroed() };
        info.imageType = sys::VK_IMAGE_TYPE_2D;
        info.format = sys::VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        info.extent = sys::VkExtent3D { width: 64, height: 32, depth: 1 };
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = sys::VK_SAMPLE_COUNT_1_BIT;
        let mut img = ImageState::new(&info);

        let plane = |offset, row_pitch| sys::VkSubresourceLayout {
            offset,
            size: 0,
            rowPitch: row_pitch,
            arrayPitch: 0,
            depthPitch: 0,
        };
        apply_drm_modifier_explicit_layout(&mut img, &[plane(4096, 256), plane(12288, 256)]);

        assert_eq!(img.plane_offsets[..2], [4096, 12288]);
        assert_eq!(img.plane_strides[..2], [256, 256]);
        assert_eq!(img.mip_strides[0], 256);
        assert_eq!(img.mip_offsets[0], 0);
        assert_eq!(img.layer_stride, 256 * 32);
        assert_eq!(img.alloc_size, 12288 + 256 * 16);
    }
}
