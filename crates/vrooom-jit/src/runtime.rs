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

//! Runtime ABI structs and vectorized math helpers callable from Cranelift JIT code.

use vrooom_rast::{TriangleSetup, MAX_VARYING_SCALARS, Z_ORDER_QUAD_OFFSETS};
pub use vrooom_sched::WaveWidth;

pub const MAX_DESCRIPTOR_SETS: usize = 8;
pub const MAX_BINDINGS_PER_SET: usize = 16;
pub const MAX_PUSH_CONSTANT_BYTES: usize = 256;
pub const MAX_WAVE_LANES: usize = 64;
pub const MAX_MIP_LEVELS: usize = 16;
pub const MAX_SAMPLE_SITES: usize = 32;

/// Sentinel `DescriptorImageBinding.view_type` for `VkBufferView` texel buffers
/// (`VkImageViewType` uses 0..=6).
pub const VIEW_TYPE_BUFFER: u32 = 7;

/// Flattened 32-byte Z-order quad offset LUT `[ox0, oy0, ox1, oy1, ...]` for FS JIT.
pub static Z_QUAD_XY_LUT: [u8; 32] = {
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 16 {
        out[i * 2] = Z_ORDER_QUAD_OFFSETS[i].0;
        out[i * 2 + 1] = Z_ORDER_QUAD_OFFSETS[i].1;
        i += 1;
    }
    out
};

/// Aligned 128-byte f32 Z-order quad offset LUT `[ox0, oy0, ox1, oy1, ...]` for FS JIT
/// (`vbroadcastss` directly into `F32X4` with zero `u8->i32->f32` conversions or `insertlane`s!).
#[repr(C, align(64))]
pub struct AlignedZQuadF32Lut(pub [f32; 32]);

pub static Z_QUAD_F32_LUT: AlignedZQuadF32Lut = {
    let mut out = [0.0f32; 32];
    let mut i = 0;
    while i < 16 {
        out[i * 2] = Z_ORDER_QUAD_OFFSETS[i].0 as f32;
        out[i * 2 + 1] = Z_ORDER_QUAD_OFFSETS[i].1 as f32;
        i += 1;
    }
    AlignedZQuadF32Lut(out)
};

/// `FragmentWaveContext::flags` bit 0: caller will not read `out_depth`, so the FS
/// may skip per-quad `frag_z` interpolation and `out_depth` stores when unused.
pub const FS_FLAG_SKIP_DEPTH: u32 = 1 << 0;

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
    pub _ycbcr_pad: u8,
    pub ycbcr_components: [u8; 4],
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
            _ycbcr_pad: 0,
            ycbcr_components: [0; 4],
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
            site_fns: [crate::sampler_jit::fallback_specialized_sample as *const () as usize;
                MAX_SAMPLE_SITES],
            site_wave_fns: [crate::texture::vrooom_sample_wave_fallback as *const () as usize;
                MAX_SAMPLE_SITES],
            set_ext: [DescriptorSetExt::default(); MAX_DESCRIPTOR_SETS],
        }
    }
}

unsafe impl Send for DescriptorTable {}
unsafe impl Sync for DescriptorTable {}

/// Context struct passed to JIT-compiled Compute Shader waves (`W = 4 | 16 | 64`).
#[repr(C, align(64))]
pub struct ComputeWaveContext {
    pub wave_width: u32,
    pub local_linear_base: u32,
    pub exec_mask: u64,
    pub workgroup_id: [u32; 3],
    pub _pad0: u32,
    pub num_workgroups: [u32; 3],
    pub _pad1: u32,
    pub local_size: [u32; 3],
    pub _pad2: u32,
    pub descriptors: *const DescriptorTable,
    pub push_constants: *const u8,
    pub push_constants_size: u32,
    pub resume_phase: u32,
    /// Per-CU 64 KiB Workgroup shared memory (LDS) owned exclusively by this CU.
    pub workgroup_mem: *mut u8,
    pub workgroup_mem_size: u32,
    pub spill_stride: u32,
    /// Per-wave coroutine spill buffer on this CU for live SSA/locals across `OpControlBarrier`.
    pub spill_ptr: *mut u8,
}

/// Context struct passed to JIT-compiled Vertex Shader waves (`W = 4 | 16 | 64`).
///
/// All SOA arrays use stride `64` floats per scalar slot (`[slot * 64 + lane]`), so every
/// 4-lane SIMD strip (`strip*4 .. strip*4+4`) is a single 16-byte aligned `F32X4` load/store!
#[repr(C, align(64))]
pub struct VertexWaveContext {
    pub wave_width: u32,
    pub instance_index: u32,
    pub exec_mask: u64,
    /// Per-lane `gl_VertexIndex` values (`[i32; 64]`, 16-byte aligned).
    pub vertex_indices: *const i32,
    /// Gathered SOA vertex input attributes (`[MAX_VARYING_SCALARS * 64]`).
    pub in_attrs: *const f32,
    /// Output clip-space `gl_Position` SOA (`[4 * 64]`: X[64], Y[64], Z[64], W[64]).
    pub out_pos: *mut f32,
    /// Output vertex varyings SOA (`[MAX_VARYING_SCALARS * 64]`).
    pub out_attrs: *mut f32,
    pub descriptors: *const DescriptorTable,
    pub push_constants: *const u8,
    pub push_constants_size: u32,
    pub base_vertex: i32,
    pub base_instance: u32,
    pub draw_index: u32,
    /// Optional output `gl_PointSize` SOA (`[64]`, null-safe).
    pub out_point_size: *mut f32,
    /// Optional output `gl_ClipDistance` SOA (`[8 * 64]`, null-safe).
    pub out_clip_dist: *mut f32,
    /// Optional output `gl_CullDistance` SOA (`[8 * 64]`, null-safe).
    pub out_cull_dist: *mut f32,
    /// Active multiview `ViewIndex` (`0` when non-multiview).
    pub view_index: u32,
}

/// Context struct passed to JIT-compiled pull-model Fragment Shader waves (`W = 4 | 16 | 64`).
///
/// Every 4-lane strip is one Z-order 2×2 pixel quad `(ox, oy)` inside an 8×8 tile.
/// Varying inputs are pulled directly from `tri: *const TriangleSetup` via 2 FMAs and 0 divs!
#[repr(C, align(64))]
pub struct FragmentWaveContext {
    pub wave_width: u32,
    pub quad_base: u32,
    pub tile_px_x: i32,
    pub tile_px_y: i32,
    pub exec_mask: u64,
    /// Covered pixels (`live_mask`), updated in-place if shader executes `discard`/`OpKill`.
    pub live_mask: u64,
    /// Read-only reference to `TriangleSetup` inside `TriangleSetupPool`.
    pub tri: *const TriangleSetup,
    /// Pointer to `Z_QUAD_F32_LUT.0` (128 bytes: 16 `(ox, oy)` f32 pairs).
    pub z_lut: *const f32,
    /// Output color attachment 0 SOA (`[4 * 64]`: R[64], G[64], B[64], A[64]).
    pub out_color: *mut f32,
    /// Output fragment depth (`[64]`, initialized to interpolated `frag_z` unless `FS_FLAG_SKIP_DEPTH`).
    pub out_depth: *mut f32,
    pub descriptors: *const DescriptorTable,
    pub push_constants: *const u8,
    pub push_constants_size: u32,
    /// Bitmask of `FS_FLAG_*` wave hints (0 = default, always writes `out_depth`).
    pub flags: u32,
    /// Active sample index (`0..3`) for per-sample shading passes (`0` for pixel-rate).
    pub sample_id: u32,
    /// Active evaluation X/Y offset inside the pixel (`0.5, 0.5` for pixel-rate; `(sx, sy)` for sample-rate).
    pub sample_pos_x: f32,
    pub sample_pos_y: f32,
    /// Active MSAA sample positions `[x0, y0, x1, y1, x2, y2, x3, y3]` in `[0.0, 1.0)` (for `interpolateAtSample`).
    pub sample_locs_xy: [f32; 8],
    /// Optional per-lane `gl_SampleMaskIn[0]` (`[u32; 64]`, null -> `1 << sample_id`).
    pub sample_mask_in: *const u32,
    /// Optional per-lane `gl_SampleMask[0]` output (`[u32; 64]`, null-safe).
    pub sample_mask_out: *mut u32,
    /// Optional per-lane centroid X/Y delta relative to `(sample_pos_x, sample_pos_y)` (`[f32; 64]`, null -> `0.0`).
    pub centroid_dx: *const f32,
    pub centroid_dy: *const f32,
    /// Optional per-lane `FragStencilRefEXT` output (`[u32; 64]`, null-safe; `VK_EXT_shader_stencil_export`).
    pub out_stencil_ref: *mut u32,
    /// Active multiview `ViewIndex` (`0` when non-multiview).
    pub view_index: u32,
}

impl Default for FragmentWaveContext {
    fn default() -> Self {
        Self {
            wave_width: 64,
            quad_base: 0,
            tile_px_x: 0,
            tile_px_y: 0,
            exec_mask: 0,
            live_mask: 0,
            tri: core::ptr::null(),
            z_lut: Z_QUAD_F32_LUT.0.as_ptr(),
            out_color: core::ptr::null_mut(),
            out_depth: core::ptr::null_mut(),
            descriptors: core::ptr::null(),
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            flags: 0,
            sample_id: 0,
            sample_pos_x: 0.5,
            sample_pos_y: 0.5,
            sample_locs_xy: [0.375, 0.125, 0.875, 0.375, 0.125, 0.625, 0.625, 0.875],
            sample_mask_in: core::ptr::null(),
            sample_mask_out: core::ptr::null_mut(),
            centroid_dx: core::ptr::null(),
            centroid_dy: core::ptr::null(),
            out_stencil_ref: core::ptr::null_mut(),
            view_index: 0,
        }
    }
}

/// Single input vertex fed into a JIT-compiled Geometry Shader invocation.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GsInVertex {
    pub pos: [f32; 4],
    pub attrs: [f32; MAX_VARYING_SCALARS],
    pub clip_dist: [f32; 8],
    pub cull_dist: [f32; 8],
    pub point_size: f32,
    pub _pad: [u32; 3],
}

impl Default for GsInVertex {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0, 1.0],
            attrs: [0.0; MAX_VARYING_SCALARS],
            clip_dist: [0.0; 8],
            cull_dist: [0.0; 8],
            point_size: 1.0,
            _pad: [0; 3],
        }
    }
}

/// Single output vertex (or `EndPrimitive` strip-break marker when `is_end_prim != 0`)
/// emitted by a JIT-compiled Geometry Shader invocation.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct GsOutVertex {
    pub pos: [f32; 4],
    pub attrs: [f32; MAX_VARYING_SCALARS],
    pub clip_dist: [f32; 8],
    pub cull_dist: [f32; 8],
    pub point_size: f32,
    pub prim_id: u32,
    pub layer: u32,
    pub viewport_index: u32,
    pub is_end_prim: u32,
    pub stream: u32,
    pub _pad: [u32; 2],
}

impl Default for GsOutVertex {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0, 1.0],
            attrs: [0.0; MAX_VARYING_SCALARS],
            clip_dist: [0.0; 8],
            cull_dist: [0.0; 8],
            point_size: 1.0,
            prim_id: 0,
            layer: 0,
            viewport_index: 0,
            is_end_prim: 0,
            stream: 0,
            _pad: [0; 2],
        }
    }
}

/// Context struct passed to JIT-compiled Geometry Shader invocations (1 invocation per call).
#[repr(C, align(64))]
pub struct GeometryWaveContext {
    pub in_verts: *const GsInVertex,
    pub in_vert_count: u32,
    pub in_prim_id: u32,
    pub invocation_id: u32,
    pub max_vertices: u32,
    pub out_varying_count: u32,
    pub out_buf: *mut GsOutVertex,
    pub out_cap: u32,
    pub out_len: u32,
    pub emitted_verts: u32,
    pub _pad0: u32,
    pub descriptors: *const DescriptorTable,
    pub push_constants: *const u8,
    pub push_constants_size: u32,
    pub _pad1: u32,
    pub cur_pos: [f32; 4],
    pub cur_attrs: [f32; MAX_VARYING_SCALARS],
    pub cur_clip_dist: [f32; 8],
    pub cur_cull_dist: [f32; 8],
    pub cur_point_size: f32,
    pub cur_prim_id: u32,
    pub cur_layer: u32,
    pub cur_viewport_index: u32,
    pub view_index: u32,
}

impl Default for GeometryWaveContext {
    fn default() -> Self {
        Self {
            in_verts: core::ptr::null(),
            in_vert_count: 0,
            in_prim_id: 0,
            invocation_id: 0,
            max_vertices: 0,
            out_varying_count: 0,
            out_buf: core::ptr::null_mut(),
            out_cap: 0,
            out_len: 0,
            emitted_verts: 0,
            _pad0: 0,
            descriptors: core::ptr::null(),
            push_constants: core::ptr::null(),
            push_constants_size: 0,
            _pad1: 0,
            cur_pos: [0.0, 0.0, 0.0, 1.0],
            cur_attrs: [0.0; MAX_VARYING_SCALARS],
            cur_clip_dist: [0.0; 8],
            cur_cull_dist: [0.0; 8],
            cur_point_size: 1.0,
            cur_prim_id: 0,
            cur_layer: 0,
            cur_viewport_index: 0,
            view_index: 0,
        }
    }
}

/// Compute wave entrypoint: returns `0` when the wave completed, or `phase_id > 0`
/// when all strips in the wave yielded at `OpControlBarrier` #`phase_id`.
pub type ComputeWaveFn = unsafe extern "C" fn(ctx: *mut ComputeWaveContext) -> u32;
pub type VertexWaveFn = unsafe extern "C" fn(ctx: *mut VertexWaveContext);
pub type GeometryWaveFn = unsafe extern "C" fn(ctx: *mut GeometryWaveContext);
pub type FragmentWaveFn = unsafe extern "C" fn(ctx: *mut FragmentWaveContext);

/// Runtime helper invoked by JIT-compiled Geometry Shaders on `OpEmitVertex` / `OpEmitStreamVertex`.
pub extern "C" fn vrooom_gs_emit_vertex(ctx: *mut GeometryWaveContext, stream: u32) {
    if stream >= 4 || ctx.is_null() {
        return;
    }
    unsafe {
        let c = &mut *ctx;
        if c.emitted_verts >= c.max_vertices || c.out_len >= c.out_cap || c.out_buf.is_null() {
            return;
        }
        let dst = &mut *c.out_buf.add(c.out_len as usize);
        dst.pos = c.cur_pos;
        let n = (c.out_varying_count as usize).min(MAX_VARYING_SCALARS);
        if n > 0 {
            dst.attrs[..n].copy_from_slice(&c.cur_attrs[..n]);
        }
        dst.clip_dist = c.cur_clip_dist;
        dst.cull_dist = c.cur_cull_dist;
        dst.point_size = c.cur_point_size;
        dst.prim_id = c.cur_prim_id;
        dst.layer = c.cur_layer;
        dst.viewport_index = c.cur_viewport_index;
        dst.is_end_prim = 0;
        dst.stream = stream;
        c.out_len += 1;
        c.emitted_verts += 1;
    }
}

/// Runtime helper invoked by JIT-compiled Geometry Shaders on `OpEndPrimitive` / `OpEndStreamPrimitive`.
pub extern "C" fn vrooom_gs_end_primitive(ctx: *mut GeometryWaveContext, stream: u32) {
    if stream >= 4 || ctx.is_null() {
        return;
    }
    unsafe {
        let c = &mut *ctx;
        if c.out_len == 0 || c.out_len >= c.out_cap || c.out_buf.is_null() {
            return;
        }
        let prev = &*c.out_buf.add((c.out_len - 1) as usize);
        if prev.is_end_prim != 0 && prev.stream == stream {
            return;
        }
        let dst = &mut *c.out_buf.add(c.out_len as usize);
        dst.is_end_prim = 1;
        dst.stream = stream;
        c.out_len += 1;
    }
}

// ============================================================================
// Runtime Math Intrinsics Registered with Cranelift JITBuilder
// ============================================================================

pub extern "C" fn vrooom_sin_f32(x: f32) -> f32 {
    x.sin()
}
pub extern "C" fn vrooom_cos_f32(x: f32) -> f32 {
    x.cos()
}
pub extern "C" fn vrooom_tan_f32(x: f32) -> f32 {
    x.tan()
}
pub extern "C" fn vrooom_asin_f32(x: f32) -> f32 {
    x.asin()
}
pub extern "C" fn vrooom_acos_f32(x: f32) -> f32 {
    x.acos()
}
pub extern "C" fn vrooom_atan_f32(x: f32) -> f32 {
    x.atan()
}
pub extern "C" fn vrooom_atan2_f32(y: f32, x: f32) -> f32 {
    y.atan2(x)
}
pub extern "C" fn vrooom_exp_f32(x: f32) -> f32 {
    x.exp()
}
pub extern "C" fn vrooom_exp2_f32(x: f32) -> f32 {
    x.exp2()
}
pub extern "C" fn vrooom_log_f32(x: f32) -> f32 {
    x.ln()
}
pub extern "C" fn vrooom_log2_f32(x: f32) -> f32 {
    x.log2()
}
pub extern "C" fn vrooom_pow_f32(x: f32, y: f32) -> f32 {
    x.powf(y)
}
pub extern "C" fn vrooom_sinh_f32(x: f32) -> f32 {
    x.sinh()
}
pub extern "C" fn vrooom_cosh_f32(x: f32) -> f32 {
    // Match GLSL spec reference `(exp(x) + exp(-x)) / 2` so `|x| > ln(FLT_MAX)` overflows to +Inf.
    (x.exp() + (-x).exp()) * 0.5
}
pub extern "C" fn vrooom_tanh_f32(x: f32) -> f32 {
    x.tanh()
}
pub extern "C" fn vrooom_asinh_f32(x: f32) -> f32 {
    x.asinh()
}
pub extern "C" fn vrooom_acosh_f32(x: f32) -> f32 {
    x.acosh()
}
pub extern "C" fn vrooom_atanh_f32(x: f32) -> f32 {
    // Compute in f64 to avoid std `f32::atanh` cancellation error near x = -1 + eps.
    (x as f64).atanh() as f32
}
pub extern "C" fn vrooom_round_f32(x: f32) -> f32 {
    x.round()
}
pub extern "C" fn vrooom_round_even_f32(x: f32) -> f32 {
    x.round_ties_even()
}
pub extern "C" fn vrooom_frexp_sig_f32(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let mut bits = x.to_bits();
    let exp_raw = (bits >> 23) & 0xFF;
    if exp_raw == 0 {
        bits = (x * 16_777_216.0f32).to_bits();
    }
    f32::from_bits((bits & 0x807F_FFFF) | (126u32 << 23))
}
pub extern "C" fn vrooom_frexp_exp_f32(x: f32) -> i32 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let bits = x.to_bits();
    let exp_raw = ((bits >> 23) & 0xFF) as i32;
    if exp_raw == 0 {
        let nb = (x * 16_777_216.0f32).to_bits();
        (((nb >> 23) & 0xFF) as i32) - 126 - 24
    } else {
        exp_raw - 126
    }
}
pub extern "C" fn vrooom_ldexp_f32(x: f32, exp: i32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    if exp > 278 {
        return if x.is_sign_negative() {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if exp < -278 {
        return if x.is_sign_negative() { -0.0 } else { 0.0 };
    }
    ((x as f64) * (exp as f64).exp2()) as f32
}

/// Exact 192-bit saturating integer dot product with accumulate for one lane
/// (`OpSDotAccSat`, `OpUDotAccSat`, `OpSUDotAccSat` across 8/16/32/64-bit widths).
///
/// `flags`:
/// - bit 0: `a_signed`
/// - bit 1: `b_signed`
/// - bit 2: `acc_signed`
/// - bits 8..15: `res_width` (`8`, `16`, `32`, or `64`)
pub extern "C" fn vrooom_idot_accsat_64(
    a_ptr: *const u64,
    b_ptr: *const u64,
    acc: u64,
    count: u32,
    flags: u32,
) -> u64 {
    #[inline]
    fn add_u192(hi: &mut u64, lo: &mut u128, val: u128) {
        let (new_lo, carry) = lo.overflowing_add(val);
        *lo = new_lo;
        if carry {
            *hi = hi.wrapping_add(1);
        }
    }
    #[inline]
    fn sub_u192(a_hi: u64, a_lo: u128, b_hi: u64, b_lo: u128) -> (u64, u128) {
        let (lo, borrow) = a_lo.overflowing_sub(b_lo);
        let hi = a_hi.wrapping_sub(b_hi).wrapping_sub(u64::from(borrow));
        (hi, lo)
    }

    let a_signed = (flags & 1) != 0;
    let b_signed = (flags & 2) != 0;
    let acc_signed = (flags & 4) != 0;
    let res_w = ((flags >> 8) & 0xFF).clamp(8, 64);

    let mut pos_hi = 0u64;
    let mut pos_lo = 0u128;
    let mut neg_hi = 0u64;
    let mut neg_lo = 0u128;

    let n = (count as usize).min(16);
    for i in 0..n {
        let a = unsafe { *a_ptr.add(i) };
        let b = unsafe { *b_ptr.add(i) };
        let a_neg = a_signed && (a as i64) < 0;
        let b_neg = b_signed && (b as i64) < 0;
        let a_abs = if a_neg {
            (a as i64).unsigned_abs() as u128
        } else {
            a as u128
        };
        let b_abs = if b_neg {
            (b as i64).unsigned_abs() as u128
        } else {
            b as u128
        };
        let prod = a_abs * b_abs;
        if a_neg != b_neg {
            add_u192(&mut neg_hi, &mut neg_lo, prod);
        } else {
            add_u192(&mut pos_hi, &mut pos_lo, prod);
        }
    }

    if acc_signed && (acc as i64) < 0 {
        add_u192(&mut neg_hi, &mut neg_lo, (acc as i64).unsigned_abs() as u128);
    } else {
        add_u192(&mut pos_hi, &mut pos_lo, acc as u128);
    }

    if (pos_hi, pos_lo) >= (neg_hi, neg_lo) {
        let (d_hi, d_lo) = sub_u192(pos_hi, pos_lo, neg_hi, neg_lo);
        let max_v: u128 = if acc_signed {
            (1u128 << (res_w - 1)) - 1
        } else if res_w == 64 {
            u64::MAX as u128
        } else {
            (1u128 << res_w) - 1
        };
        if d_hi > 0 || d_lo >= max_v {
            max_v as u64
        } else {
            d_lo as u64
        }
    } else {
        if !acc_signed {
            return 0;
        }
        let (d_hi, d_lo) = sub_u192(neg_hi, neg_lo, pos_hi, pos_lo);
        let min_mag: u128 = 1u128 << (res_w - 1);
        let clamped = if d_hi > 0 || d_lo >= min_mag {
            min_mag
        } else {
            d_lo
        };
        let neg = (clamped as u64).wrapping_neg();
        if res_w < 64 {
            let shift = 64 - res_w;
            (((neg as i64) << shift) >> shift) as u64
        } else {
            neg
        }
    }
}

pub const RUNTIME_SYMBOLS: &[(&str, *const u8)] = &[
    ("vrooom_sin_f32", vrooom_sin_f32 as *const u8),
    ("vrooom_cos_f32", vrooom_cos_f32 as *const u8),
    ("vrooom_tan_f32", vrooom_tan_f32 as *const u8),
    ("vrooom_asin_f32", vrooom_asin_f32 as *const u8),
    ("vrooom_acos_f32", vrooom_acos_f32 as *const u8),
    ("vrooom_atan_f32", vrooom_atan_f32 as *const u8),
    ("vrooom_atan2_f32", vrooom_atan2_f32 as *const u8),
    ("vrooom_exp_f32", vrooom_exp_f32 as *const u8),
    ("vrooom_exp2_f32", vrooom_exp2_f32 as *const u8),
    ("vrooom_log_f32", vrooom_log_f32 as *const u8),
    ("vrooom_log2_f32", vrooom_log2_f32 as *const u8),
    ("vrooom_pow_f32", vrooom_pow_f32 as *const u8),
    ("vrooom_sinh_f32", vrooom_sinh_f32 as *const u8),
    ("vrooom_cosh_f32", vrooom_cosh_f32 as *const u8),
    ("vrooom_tanh_f32", vrooom_tanh_f32 as *const u8),
    ("vrooom_asinh_f32", vrooom_asinh_f32 as *const u8),
    ("vrooom_acosh_f32", vrooom_acosh_f32 as *const u8),
    ("vrooom_atanh_f32", vrooom_atanh_f32 as *const u8),
    ("vrooom_round_f32", vrooom_round_f32 as *const u8),
    ("vrooom_round_even_f32", vrooom_round_even_f32 as *const u8),
    ("vrooom_frexp_sig_f32", vrooom_frexp_sig_f32 as *const u8),
    ("vrooom_frexp_exp_f32", vrooom_frexp_exp_f32 as *const u8),
    ("vrooom_ldexp_f32", vrooom_ldexp_f32 as *const u8),
    (
        "vrooom_sample_2d_quad",
        crate::texture::vrooom_sample_2d_quad as *const u8,
    ),
    (
        "vrooom_sample_2d_quad_shared",
        crate::texture::vrooom_sample_2d_quad_shared as *const u8,
    ),
    #[cfg(target_arch = "x86_64")]
    (
        "vrooom_sample_2d_quad_planned",
        crate::texture::vrooom_sample_2d_quad_planned as *const u8,
    ),
    (
        "vrooom_image_fetch_quad",
        crate::texture::vrooom_image_fetch_quad as *const u8,
    ),
    (
        "vrooom_image_write_quad",
        crate::texture::vrooom_image_write_quad as *const u8,
    ),
    (
        "vrooom_image_query_size",
        crate::texture::vrooom_image_query_size as *const u8,
    ),
    (
        "vrooom_image_query_samples",
        crate::texture::vrooom_image_query_samples as *const u8,
    ),
    (
        "vrooom_image_gather_quad",
        crate::texture::vrooom_image_gather_quad as *const u8,
    ),
    (
        "vrooom_image_query_lod_quad",
        crate::texture::vrooom_image_query_lod_quad as *const u8,
    ),
    (
        "vrooom_sample_2d_quad_nu",
        crate::texture::vrooom_sample_2d_quad_nu as *const u8,
    ),
    (
        "vrooom_image_gather_quad_nu",
        crate::texture::vrooom_image_gather_quad_nu as *const u8,
    ),
    (
        "vrooom_image_query_lod_quad_nu",
        crate::texture::vrooom_image_query_lod_quad_nu as *const u8,
    ),
    (
        "vrooom_image_fetch_quad_nu",
        crate::texture::vrooom_image_fetch_quad_nu as *const u8,
    ),
    (
        "vrooom_image_write_quad_nu",
        crate::texture::vrooom_image_write_quad_nu as *const u8,
    ),
    (
        "vrooom_atomic_u32",
        crate::texture::vrooom_atomic_u32 as *const u8,
    ),
    (
        "vrooom_atomic_u64",
        crate::texture::vrooom_atomic_u64 as *const u8,
    ),
    (
        "vrooom_image_texel_ptr",
        crate::texture::vrooom_image_texel_ptr as *const u8,
    ),
    (
        "vrooom_f16_to_f32",
        crate::texture::vrooom_f16_to_f32 as *const u8,
    ),
    (
        "vrooom_f32_to_f16",
        crate::texture::vrooom_f32_to_f16 as *const u8,
    ),
    (
        "vrooom_f32_to_f16_rtz",
        crate::texture::vrooom_f32_to_f16_rtz as *const u8,
    ),
    (
        "vrooom_gs_emit_vertex",
        vrooom_gs_emit_vertex as *const u8,
    ),
    (
        "vrooom_gs_end_primitive",
        vrooom_gs_end_primitive as *const u8,
    ),
    (
        "vrooom_idot_accsat_64",
        vrooom_idot_accsat_64 as *const u8,
    ),
    (
        "vrooom_ray_query_zero_quad",
        crate::rt::vrooom_ray_query_zero_quad as *const u8,
    ),
    (
        "vrooom_ray_query_init_quad",
        crate::rt::vrooom_ray_query_init_quad as *const u8,
    ),
    (
        "vrooom_ray_query_proceed_quad",
        crate::rt::vrooom_ray_query_proceed_quad as *const u8,
    ),
    (
        "vrooom_ray_query_terminate_quad",
        crate::rt::vrooom_ray_query_terminate_quad as *const u8,
    ),
    (
        "vrooom_ray_query_confirm_quad",
        crate::rt::vrooom_ray_query_confirm_quad as *const u8,
    ),
    (
        "vrooom_ray_query_generate_quad",
        crate::rt::vrooom_ray_query_generate_quad as *const u8,
    ),
    (
        "vrooom_ray_query_get_quad",
        crate::rt::vrooom_ray_query_get_quad as *const u8,
    ),
];
