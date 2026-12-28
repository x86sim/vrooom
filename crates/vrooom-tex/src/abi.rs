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

//! Descriptor table, image/sampler binding descriptors, and quad/wave texture sampling ABIs.

pub const MAX_DESCRIPTOR_SETS: usize = 8;
pub const MAX_BINDINGS_PER_SET: usize = 16;
/// Dynamic uniform+storage buffers per set: the advertised
/// `maxDescriptorSet{Uniform,Storage}BuffersDynamic` limits (16 + 16). Distinct from
/// `MAX_BINDINGS_PER_SET`, which is only the inline descriptor-slot count.
pub const MAX_DYNAMIC_BUFFERS_PER_SET: usize = 32;
pub const MAX_PUSH_CONSTANT_BYTES: usize = 256;
pub const MAX_WAVE_LANES: usize = 64;
pub const MAX_MIP_LEVELS: usize = 16;
pub const MAX_SAMPLE_SITES: usize = 32;

/// Sentinel `DescriptorImageBinding.view_type` for `VkBufferView` texel buffers
/// (`VkImageViewType` uses 0..=6).
pub const VIEW_TYPE_BUFFER: u32 = 7;

/// Resolved storage/uniform buffer binding inside a `DescriptorTable`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct DescriptorBufferBinding {
    pub ptr: *mut u8,
    pub size: u64,
}

unsafe impl Send for DescriptorBufferBinding {}
unsafe impl Sync for DescriptorBufferBinding {}

/// Specialized per-format raw texel decode accessor (`*const u8 -> [f32; 4]`).
/// Pre-resolved once when binding an image/buffer view into `DescriptorImageBinding`.
pub type TexelReadFn = unsafe fn(*const u8) -> [f32; 4];

/// Specialized per-format raw texel encode accessor (`*mut u8, [f32; 4]`).
/// Pre-resolved once when binding an image/buffer view into `DescriptorImageBinding`.
pub type TexelWriteFn = unsafe fn(*mut u8, [f32; 4]);

/// `DescriptorImageBinding::layout_kind` values.
pub const IMG_LAYOUT_LINEAR: u8 = 0;
pub const IMG_LAYOUT_ETC2_EAC: u8 = 1;
pub const IMG_LAYOUT_ASTC_LDR: u8 = 2;
pub const IMG_LAYOUT_YCBCR_MULTIPLANE: u8 = 3;
pub const IMG_LAYOUT_YCBCR_PACKED422: u8 = 4;
pub const IMG_LAYOUT_BC: u8 = 5;

/// Bit 7 of `DescriptorImageBinding::chroma_flags`: marks a read-only uncached external texture
/// (`VM_IO` / `Normal-NC` / VRAM `dma-buf` / MTK GEM AHB) that should sample through the shared
/// 64 KiB 2D texture tile cache (`SharedCachePool`).
pub const IMG_CHROMA_UNCACHED_RO: u8 = 0x80;

/// Resolved sampled/storage image view descriptor inside a `DescriptorTable`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct DescriptorImageBinding {
    pub ptr: *mut u8,
    pub size: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub format: u32,
    pub bpp: u32,
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub view_type: u32,
    /// `VkComponentSwizzle` per channel `[r, g, b, a]` (0 = IDENTITY).
    pub swizzle: [u8; 4],
    /// `VkImageAspectFlags` from `VkImageViewCreateInfo::subresourceRange.aspectMask` (0 = default/color/depth).
    pub aspect_mask: u32,
    pub layer_stride: u64,
    pub mip_offsets: [u64; MAX_MIP_LEVELS],
    pub mip_strides: [u32; MAX_MIP_LEVELS],
    /// Pre-resolved const-generic texel decode accessor for `format`.
    pub read_texel_fn: Option<TexelReadFn>,
    /// Pre-resolved const-generic texel encode accessor for `format`.
    pub write_texel_fn: Option<TexelWriteFn>,
    /// Sample count (`1` or `4`) for multisampled images (`sampler2DMS` / `image2DMS`).
    pub samples: u32,
    /// Compressed block width/height (`1` for uncompressed) and special layout tag.
    pub block_w: u8,
    pub block_h: u8,
    pub layout_kind: u8,
    /// Multi-plane YCbCr flags: bit 0 = subsampled X, bit 1 = subsampled Y, bits 2..4 = plane_count.
    pub chroma_flags: u8,
    /// Byte stride between adjacent sample planes within a layer (`0` when `samples == 1`).
    pub sample_stride: u64,
    /// Extra plane base pointers (Plane 1, Plane 2) for multi-plane YCbCr formats.
    pub plane_ptrs: [*mut u8; 2],
    /// Extra plane byte capacities (Plane 1, Plane 2).
    pub plane_sizes: [u64; 2],
    /// Extra plane layer byte strides (Plane 1, Plane 2).
    pub plane_layer_strides: [u64; 2],
    /// Extra plane row byte strides (Plane 1, Plane 2).
    pub plane_strides: [u32; 2],
    /// Per-plane pixel byte strides (`[Y, Cb/UV, Cr, 0]`); `0` uses the format default.
    /// Required for Android `AHardwareBuffer_lockPlanes` semi-planar NV12/NV21/P010 layouts.
    pub plane_pixel_strides: [u8; 4],
}

impl Default for DescriptorImageBinding {
    fn default() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            size: 0,
            width: 0,
            height: 0,
            depth: 1,
            format: 0,
            bpp: 4,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            view_type: 1, // VK_IMAGE_VIEW_TYPE_2D
            swizzle: [0; 4],
            aspect_mask: 0,
            layer_stride: 0,
            mip_offsets: [0; MAX_MIP_LEVELS],
            mip_strides: [0; MAX_MIP_LEVELS],
            read_texel_fn: None,
            write_texel_fn: None,
            samples: 1,
            block_w: 1,
            block_h: 1,
            layout_kind: IMG_LAYOUT_LINEAR,
            chroma_flags: 0,
            sample_stride: 0,
            plane_ptrs: [core::ptr::null_mut(); 2],
            plane_sizes: [0; 2],
            plane_layer_strides: [0; 2],
            plane_strides: [0; 2],
            plane_pixel_strides: [0; 4],
        }
    }
}

unsafe impl Send for DescriptorImageBinding {}
unsafe impl Sync for DescriptorImageBinding {}

/// Resolved `VkSampler` parameters inside a `DescriptorTable`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct DescriptorSamplerBinding {
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mipmap_mode: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub border_color: u32,
    pub unnormalized: u32,
    pub compare_enable: u32,
    pub compare_op: u32,
    pub mip_lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub anisotropy_enable: u32,
    pub max_anisotropy: f32,
    /// `VkSamplerYcbcrConversion` parameters (`ycbcr_enable == 0` when unused).
    pub ycbcr_enable: u8,
    pub ycbcr_model: u8,
    pub ycbcr_range: u8,
    pub ycbcr_x_chroma_offset: u8,
    pub ycbcr_y_chroma_offset: u8,
    pub ycbcr_chroma_filter: u8,
    pub ycbcr_force_explicit: u8,
    /// Non-zero when `VkSamplerBorderColorComponentMappingCreateInfoEXT` was provided.
    pub border_swizzle_enable: u8,
    pub ycbcr_components: [u8; 4],
    /// Component mapping from `VkSamplerBorderColorComponentMappingCreateInfoEXT`.
    pub border_swizzle: [u8; 4],
    /// Raw 32-bit components from `VkSamplerCustomBorderColorCreateInfoEXT::customBorderColor`.
    pub custom_border: [u32; 4],
}

impl Default for DescriptorSamplerBinding {
    fn default() -> Self {
        Self {
            mag_filter: 0,
            min_filter: 0,
            mipmap_mode: 0,
            address_u: 0,
            address_v: 0,
            address_w: 0,
            border_color: 0,
            unnormalized: 0,
            compare_enable: 0,
            compare_op: 0,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 1000.0,
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            ycbcr_enable: 0,
            ycbcr_model: 0,
            ycbcr_range: 0,
            ycbcr_x_chroma_offset: 0,
            ycbcr_y_chroma_offset: 0,
            ycbcr_chroma_filter: 0,
            ycbcr_force_explicit: 0,
            border_swizzle_enable: 0,
            ycbcr_components: [0; 4],
            border_swizzle: [0; 4],
            custom_border: [0; 4],
        }
    }
}

/// 64-lane (entire 8×8 wave) SoA texture request and in-place response buffer.
///
/// Callers populate `data[0..4]` with input coordinates for active 2×2 quad strips:
/// - `data[0][0..64]`: `u` (or cube `rx`)
/// - `data[1][0..64]`: `v` (or cube `ry`, or `layer` for `1DArray`)
/// - `data[2][0..64]`: `w` / `layer` / cube `rz` (when `ARRAYED | DIM_3D | DIM_CUBE`)
/// - `data[3][0..64]`: per-lane `lod` / `bias` / `dref` (when per-lane extra is present)
///
/// The single-argument wave sampler overwrites `data[0..4]` in place with SoA `[R, G, B, A]` f32.
#[repr(C, align(16))]
pub struct TexWaveRequest {
    pub img: *const DescriptorImageBinding,
    pub samp: *const DescriptorSamplerBinding,
    pub lane_count: u32,
    pub flags: u32,
    pub lod_offset: f32,
    pub active_quad_mask: u16,
    pub _pad0: u16,
    pub _pad: [u32; 8],
    pub data: [[f32; MAX_WAVE_LANES]; 4],
}

const _: () = {
    assert!(core::mem::align_of::<TexWaveRequest>() == 16);
    assert!(core::mem::offset_of!(TexWaveRequest, data) == 64);
    assert!(core::mem::size_of::<TexWaveRequest>() == 64 + MAX_WAVE_LANES * 4 * 4);
};

/// Single-argument ABI for wave-batched texture sampling (`rdi = req`).
pub type WaveSampleFn = unsafe extern "C" fn(req: *mut TexWaveRequest);

/// Uniform ABI for every compiled specialized 4-lane (2×2 quad) texture sampler helper.
pub type SpecializedSampleFn = unsafe extern "C" fn(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
);

/// Default fallback matching `SpecializedSampleFn` (used for uninitialized slots or
/// complex/exotic mip+dref+sRGB formats until lowered inline).
pub unsafe extern "C" fn fallback_specialized_sample(
    desc: *const DescriptorTable,
    img_sb: u32,
    samp_sb: u32,
    u4: *const f32,
    v4: *const f32,
    extra4: *const f32,
    flags: u32,
    out_rgba4: *mut f32,
) {
    crate::texture::vrooom_sample_2d_quad(desc, img_sb, samp_sb, u4, v4, extra4, flags, out_rgba4);
}

/// Out-of-line extended descriptor arrays for descriptor sets with `> MAX_BINDINGS_PER_SET`
/// slots (`VK_EXT_descriptor_indexing`, runtime / variable descriptor arrays).
/// When `*_ptr` is null, the inline `[...; MAX_BINDINGS_PER_SET]` array on `DescriptorTable`
/// is used directly with zero extra indirection.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct DescriptorSetExt {
    pub buffers_ptr: *const DescriptorBufferBinding,
    pub images_ptr: *const DescriptorImageBinding,
    pub samplers_ptr: *const DescriptorSamplerBinding,
    pub buffers_len: u32,
    pub images_len: u32,
    pub samplers_len: u32,
    pub _pad: u32,
}

impl Default for DescriptorSetExt {
    fn default() -> Self {
        Self {
            buffers_ptr: core::ptr::null(),
            images_ptr: core::ptr::null(),
            samplers_ptr: core::ptr::null(),
            buffers_len: 0,
            images_len: 0,
            samplers_len: 0,
            _pad: 0,
        }
    }
}

unsafe impl Send for DescriptorSetExt {}
unsafe impl Sync for DescriptorSetExt {}

/// Immutable snapshot of bound descriptor buffers, images, samplers, and pre-resolved
/// specialized texture sampler function pointers passed to shader waves.
#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct DescriptorTable {
    pub buffers: [[DescriptorBufferBinding; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
    pub images: [[DescriptorImageBinding; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
    pub samplers: [[DescriptorSamplerBinding; MAX_BINDINGS_PER_SET]; MAX_DESCRIPTOR_SETS],
    /// Direct per-quad function pointers (`SpecializedSampleFn`) resolved once per draw/dispatch.
    pub site_fns: [usize; MAX_SAMPLE_SITES],
    /// Direct wave-batched single-arg function pointers (`WaveSampleFn`) resolved once per draw.
    pub site_wave_fns: [usize; MAX_SAMPLE_SITES],
    /// Optional out-of-line extended descriptor tables for sets exceeding 16 bindings.
    pub set_ext: [DescriptorSetExt; MAX_DESCRIPTOR_SETS],
}

impl Default for DescriptorTable {
    fn default() -> Self {
        Self {
            buffers: [[DescriptorBufferBinding::default(); MAX_BINDINGS_PER_SET];
                MAX_DESCRIPTOR_SETS],
            images: [[DescriptorImageBinding::default(); MAX_BINDINGS_PER_SET];
                MAX_DESCRIPTOR_SETS],
            samplers: [[DescriptorSamplerBinding::default(); MAX_BINDINGS_PER_SET];
                MAX_DESCRIPTOR_SETS],
            site_fns: [fallback_specialized_sample as *const () as usize; MAX_SAMPLE_SITES],
            site_wave_fns: [crate::texture::vrooom_sample_wave_fallback as *const () as usize;
                MAX_SAMPLE_SITES],
            set_ext: [DescriptorSetExt::default(); MAX_DESCRIPTOR_SETS],
        }
    }
}

unsafe impl Send for DescriptorTable {}
unsafe impl Sync for DescriptorTable {}
