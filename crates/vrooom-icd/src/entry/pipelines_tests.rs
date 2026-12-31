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

//! Unit tests for the pipeline cache key in `pipelines.rs`.

use super::*;
use std::sync::OnceLock;
use sys::*;

#[test]
fn static_depth_bounds_hash_only_when_values_are_used() {
    assert!(static_depth_bounds_affect_pipeline_key(
        sys::VK_TRUE,
        false,
        false
    ));
    assert!(!static_depth_bounds_affect_pipeline_key(
        sys::VK_FALSE,
        false,
        false
    ));
    assert!(!static_depth_bounds_affect_pipeline_key(
        sys::VK_TRUE,
        true,
        false
    ));
    assert!(!static_depth_bounds_affect_pipeline_key(
        sys::VK_FALSE,
        true,
        true
    ));
    // Enable is dynamic, bounds values are still static: they can become live at draw time.
    assert!(static_depth_bounds_affect_pipeline_key(
        sys::VK_FALSE,
        false,
        true
    ));
}

type Edit = fn(&mut Desc);

const VI: u32 = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
const PRE: u32 = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
const FS: u32 = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
const FO: u32 = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;

/// Owned storage for one graphics pipeline create info. The baseline turns every optional
/// feature on, so that changing any of its values is visible to the pipeline.
struct Desc {
    flags: VkPipelineCreateFlags,
    render_pass: VkRenderPass,
    libraries: Vec<VkPipeline>,
    library_ci: VkPipelineLibraryCreateInfoKHR,
    gpl: VkGraphicsPipelineLibraryCreateInfoEXT,
    rendering: VkPipelineRenderingCreateInfo,
    color_formats: Vec<VkFormat>,
    locations: Vec<u32>,
    location_ci: VkRenderingAttachmentLocationInfo,
    bindings: Vec<VkVertexInputBindingDescription>,
    attrs: Vec<VkVertexInputAttributeDescription>,
    divisors: Vec<VkVertexInputBindingDivisorDescription>,
    divisor_ci: VkPipelineVertexInputDivisorStateCreateInfo,
    vi: VkPipelineVertexInputStateCreateInfo,
    ia: VkPipelineInputAssemblyStateCreateInfo,
    provoking: VkPipelineRasterizationProvokingVertexStateCreateInfoEXT,
    stream: VkPipelineRasterizationStateStreamCreateInfoEXT,
    line: VkPipelineRasterizationLineStateCreateInfo,
    depth_clip_state: VkPipelineRasterizationDepthClipStateCreateInfoEXT,
    rs: VkPipelineRasterizationStateCreateInfo,
    viewports: Vec<VkViewport>,
    scissors: Vec<VkRect2D>,
    depth_clip: VkPipelineViewportDepthClipControlCreateInfoEXT,
    vp: VkPipelineViewportStateCreateInfo,
    sample_mask: Option<u32>,
    sample_points: Vec<VkSampleLocationEXT>,
    sample_locations: VkPipelineSampleLocationsStateCreateInfoEXT,
    ms: VkPipelineMultisampleStateCreateInfo,
    ds: VkPipelineDepthStencilStateCreateInfo,
    blends: Vec<VkPipelineColorBlendAttachmentState>,
    cb: VkPipelineColorBlendStateCreateInfo,
    color_write_enables: [VkBool32; 1],
    color_write: VkPipelineColorWriteCreateInfoEXT,
    dyn_states: Vec<VkDynamicState>,
    dyn_ci: VkPipelineDynamicStateCreateInfo,
    remap: Vec<(u32, u32, u32)>,
    /// Chain the extension structs that carry default-valued state.
    chain_ext: bool,
    /// Pass NULL for every sub-state pointer.
    no_substates: bool,
}

fn face(reference: u32) -> VkStencilOpState {
    VkStencilOpState {
        failOp: VK_STENCIL_OP_KEEP,
        passOp: VK_STENCIL_OP_REPLACE,
        depthFailOp: VK_STENCIL_OP_KEEP,
        compareOp: VK_COMPARE_OP_EQUAL,
        compareMask: 0xFF,
        writeMask: 0xFF,
        reference,
    }
}

/// Aligned, non-null and unmapped: reading through it crashes.
fn dangling<T>() -> *const T {
    core::ptr::without_provenance(16)
}

fn opt_ptr<T>(v: &[T]) -> *const T {
    if v.is_empty() {
        core::ptr::null()
    } else {
        v.as_ptr()
    }
}

fn chain<T>(next: &mut *const c_void, node: &mut T, node_next: fn(&mut T) -> &mut *const c_void) {
    *node_next(node) = *next;
    *next = (node as *const T).cast();
}

impl Desc {
    fn baseline() -> Self {
        Self {
            flags: 0,
            render_pass: core::ptr::null_mut(),
            libraries: Vec::new(),
            library_ci: VkPipelineLibraryCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
                ..Default::default()
            },
            gpl: VkGraphicsPipelineLibraryCreateInfoEXT {
                sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
                ..Default::default()
            },
            rendering: VkPipelineRenderingCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                depthAttachmentFormat: VK_FORMAT_D32_SFLOAT,
                ..Default::default()
            },
            color_formats: vec![VK_FORMAT_R8G8B8A8_UNORM],
            locations: vec![0],
            location_ci: VkRenderingAttachmentLocationInfo {
                sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO,
                ..Default::default()
            },
            bindings: vec![VkVertexInputBindingDescription {
                binding: 0,
                stride: 32,
                inputRate: VK_VERTEX_INPUT_RATE_VERTEX,
            }],
            attrs: vec![VkVertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: VK_FORMAT_R32G32B32A32_SFLOAT,
                offset: 0,
            }],
            divisors: vec![VkVertexInputBindingDivisorDescription {
                binding: 0,
                divisor: 1,
            }],
            divisor_ci: VkPipelineVertexInputDivisorStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO,
                ..Default::default()
            },
            vi: VkPipelineVertexInputStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                ..Default::default()
            },
            ia: VkPipelineInputAssemblyStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                ..Default::default()
            },
            provoking: VkPipelineRasterizationProvokingVertexStateCreateInfoEXT {
                sType:
                    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
                ..Default::default()
            },
            stream: VkPipelineRasterizationStateStreamCreateInfoEXT {
                sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT,
                ..Default::default()
            },
            line: VkPipelineRasterizationLineStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO,
                stippledLineEnable: VK_TRUE,
                lineStippleFactor: 2,
                lineStipplePattern: 0x0F0F,
                ..Default::default()
            },
            depth_clip_state: VkPipelineRasterizationDepthClipStateCreateInfoEXT {
                sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
                depthClipEnable: VK_TRUE,
                ..Default::default()
            },
            rs: VkPipelineRasterizationStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                polygonMode: VK_POLYGON_MODE_FILL,
                cullMode: VK_CULL_MODE_BACK_BIT,
                frontFace: VK_FRONT_FACE_COUNTER_CLOCKWISE,
                depthBiasEnable: VK_TRUE,
                depthBiasConstantFactor: 1.0,
                depthBiasClamp: 0.5,
                depthBiasSlopeFactor: 2.0,
                lineWidth: 1.0,
                ..Default::default()
            },
            viewports: vec![VkViewport {
                width: 64.0,
                height: 64.0,
                maxDepth: 1.0,
                ..Default::default()
            }],
            scissors: vec![VkRect2D {
                extent: VkExtent2D {
                    width: 64,
                    height: 64,
                },
                ..Default::default()
            }],
            depth_clip: VkPipelineViewportDepthClipControlCreateInfoEXT {
                sType: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
                ..Default::default()
            },
            vp: VkPipelineViewportStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                ..Default::default()
            },
            sample_mask: Some(u32::MAX),
            sample_points: vec![VkSampleLocationEXT { x: 0.25, y: 0.75 }],
            sample_locations: VkPipelineSampleLocationsStateCreateInfoEXT {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT,
                sampleLocationsEnable: VK_TRUE,
                sampleLocationsInfo: VkSampleLocationsInfoEXT {
                    sType: VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT,
                    sampleLocationsPerPixel: VK_SAMPLE_COUNT_4_BIT,
                    ..Default::default()
                },
                ..Default::default()
            },
            ms: VkPipelineMultisampleStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                rasterizationSamples: VK_SAMPLE_COUNT_4_BIT,
                sampleShadingEnable: VK_TRUE,
                minSampleShading: 0.5,
                ..Default::default()
            },
            ds: VkPipelineDepthStencilStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                depthTestEnable: VK_TRUE,
                depthWriteEnable: VK_TRUE,
                depthCompareOp: VK_COMPARE_OP_LESS,
                depthBoundsTestEnable: VK_TRUE,
                stencilTestEnable: VK_TRUE,
                front: face(1),
                back: face(2),
                maxDepthBounds: 1.0,
                ..Default::default()
            },
            blends: vec![VkPipelineColorBlendAttachmentState {
                blendEnable: VK_TRUE,
                srcColorBlendFactor: VK_BLEND_FACTOR_SRC_ALPHA,
                dstColorBlendFactor: VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                colorBlendOp: VK_BLEND_OP_ADD,
                srcAlphaBlendFactor: VK_BLEND_FACTOR_ONE,
                dstAlphaBlendFactor: VK_BLEND_FACTOR_ZERO,
                alphaBlendOp: VK_BLEND_OP_ADD,
                colorWriteMask: 0xF,
            }],
            cb: VkPipelineColorBlendStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                logicOpEnable: VK_TRUE,
                logicOp: VK_LOGIC_OP_COPY,
                blendConstants: [0.1, 0.2, 0.3, 0.4],
                ..Default::default()
            },
            color_write_enables: [VK_TRUE],
            color_write: VkPipelineColorWriteCreateInfoEXT {
                sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT,
                attachmentCount: 1,
                ..Default::default()
            },
            dyn_states: Vec::new(),
            dyn_ci: VkPipelineDynamicStateCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                ..Default::default()
            },
            remap: vec![(0, 0, 0)],
            chain_ext: true,
            no_substates: false,
        }
    }

    /// Wire up the internal pointers and hand the create info to `f`.
    fn with_ci<R>(&mut self, f: impl FnOnce(&VkGraphicsPipelineCreateInfo) -> R) -> R {
        self.divisor_ci.vertexBindingDivisorCount = self.divisors.len() as u32;
        self.divisor_ci.pVertexBindingDivisors = opt_ptr(&self.divisors);
        self.vi.pNext = if self.divisors.is_empty() {
            core::ptr::null()
        } else {
            (&self.divisor_ci as *const VkPipelineVertexInputDivisorStateCreateInfo).cast()
        };
        self.vi.vertexBindingDescriptionCount = self.bindings.len() as u32;
        self.vi.pVertexBindingDescriptions = opt_ptr(&self.bindings);
        self.vi.vertexAttributeDescriptionCount = self.attrs.len() as u32;
        self.vi.pVertexAttributeDescriptions = opt_ptr(&self.attrs);

        let mut rs_next = core::ptr::null();
        let mut vp_next = core::ptr::null();
        let mut ms_next = core::ptr::null();
        let mut ci_next = core::ptr::null();
        if self.chain_ext {
            chain(&mut rs_next, &mut self.provoking, |s| &mut s.pNext);
            chain(&mut rs_next, &mut self.stream, |s| &mut s.pNext);
            chain(&mut rs_next, &mut self.line, |s| &mut s.pNext);
            chain(&mut rs_next, &mut self.depth_clip_state, |s| &mut s.pNext);
            chain(&mut vp_next, &mut self.depth_clip, |s| &mut s.pNext);
            self.sample_locations
                .sampleLocationsInfo
                .sampleLocationsCount = self.sample_points.len() as u32;
            self.sample_locations.sampleLocationsInfo.pSampleLocations =
                opt_ptr(&self.sample_points);
            chain(&mut ms_next, &mut self.sample_locations, |s| &mut s.pNext);
            self.location_ci.colorAttachmentCount = self.locations.len() as u32;
            self.location_ci.pColorAttachmentLocations = opt_ptr(&self.locations);
            chain(&mut ci_next, &mut self.location_ci, |s| &mut s.pNext);
        }
        self.rendering.colorAttachmentCount = self.color_formats.len() as u32;
        self.rendering.pColorAttachmentFormats = opt_ptr(&self.color_formats);
        chain(&mut ci_next, &mut self.rendering, |s| &mut s.pNext);
        if self.gpl.flags != 0 {
            chain(&mut ci_next, &mut self.gpl, |s| &mut s.pNext);
        }
        if !self.libraries.is_empty() {
            self.library_ci.libraryCount = self.libraries.len() as u32;
            self.library_ci.pLibraries = self.libraries.as_ptr();
            chain(&mut ci_next, &mut self.library_ci, |s| &mut s.pNext);
        }
        self.rs.pNext = rs_next;
        self.vp.pNext = vp_next;
        self.ms.pNext = ms_next;
        // A test may set counts with no array, so only overwrite from non-empty vectors.
        if !self.viewports.is_empty() {
            self.vp.viewportCount = self.viewports.len() as u32;
            self.vp.pViewports = self.viewports.as_ptr();
        }
        if !self.scissors.is_empty() {
            self.vp.scissorCount = self.scissors.len() as u32;
            self.vp.pScissors = self.scissors.as_ptr();
        }
        self.ms.pSampleMask = self
            .sample_mask
            .as_ref()
            .map_or(core::ptr::null(), |m| m as *const u32);
        if !self.blends.is_empty() {
            self.cb.attachmentCount = self.blends.len() as u32;
            self.cb.pAttachments = self.blends.as_ptr();
        }
        self.color_write.pColorWriteEnables = self.color_write_enables.as_ptr();
        if self.chain_ext {
            self.cb.pNext = (&self.color_write as *const VkPipelineColorWriteCreateInfoEXT).cast();
        } else {
            self.cb.pNext = core::ptr::null();
        }
        self.dyn_ci.dynamicStateCount = self.dyn_states.len() as u32;
        self.dyn_ci.pDynamicStates = opt_ptr(&self.dyn_states);

        let mut ci = VkGraphicsPipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            pNext: ci_next,
            flags: self.flags,
            renderPass: self.render_pass,
            ..Default::default()
        };
        if !self.no_substates {
            ci.pVertexInputState = &self.vi;
            ci.pInputAssemblyState = &self.ia;
            ci.pRasterizationState = &self.rs;
            ci.pViewportState = &self.vp;
            ci.pMultisampleState = &self.ms;
            ci.pDepthStencilState = &self.ds;
            ci.pColorBlendState = &self.cb;
            ci.pDynamicState = &self.dyn_ci;
        }
        f(&ci)
    }

    fn key(&mut self, dev: &VrooomDevice) -> u64 {
        let remap = self.remap.clone();
        self.with_ci(|ci| unsafe { hash_graphics_pipeline_key(dev, ci, &remap) })
    }
}

/// One device for every test: a device starts a command processor thread and a worker pool.
/// Tests stay isolated because each looks only at objects it created itself.
fn device() -> &'static VrooomDevice {
    struct Shared(Box<VrooomDevice>);
    // SAFETY: a `VkDevice` may be used from several threads at once. The tests only take shared
    // references, and the object pools they reach through them are behind mutexes.
    unsafe impl Send for Shared {}
    unsafe impl Sync for Shared {}
    static DEVICE: OnceLock<Shared> = OnceLock::new();
    &DEVICE
        .get_or_init(|| Shared(VrooomDevice::create(core::ptr::null())))
        .0
}

fn raw_device(dev: &VrooomDevice) -> VkDevice {
    (dev as *const VrooomDevice as *mut VrooomDevice).cast()
}

fn key_of(dev: &VrooomDevice, setup: Edit, edit: Edit) -> u64 {
    let mut d = Desc::baseline();
    setup(&mut d);
    edit(&mut d);
    d.key(dev)
}

/// Every edit must change the key. Reports all that did not.
fn assert_splits(dev: &VrooomDevice, setup: Edit, cases: &[(&str, Edit)]) {
    let base = key_of(dev, setup, |_| {});
    let missed: Vec<&str> = cases
        .iter()
        .filter(|(_, edit)| key_of(dev, setup, *edit) == base)
        .map(|&(name, _)| name)
        .collect();
    assert!(missed.is_empty(), "key ignores: {missed:?}");
}

/// No edit may change the key. Reports all that did.
fn assert_keeps(dev: &VrooomDevice, setup: Edit, cases: &[(&str, Edit)]) {
    let base = key_of(dev, setup, |_| {});
    let split: Vec<&str> = cases
        .iter()
        .filter(|(_, edit)| key_of(dev, setup, *edit) != base)
        .map(|&(name, _)| name)
        .collect();
    assert!(split.is_empty(), "key wrongly depends on: {split:?}");
}

const COLOR_BLEND_FIELDS: &[(&str, Edit)] = &[
    ("blendEnable", |d| d.blends[0].blendEnable = VK_FALSE),
    ("srcColorBlendFactor", |d| {
        d.blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE
    }),
    ("dstColorBlendFactor", |d| {
        d.blends[0].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO
    }),
    ("colorBlendOp", |d| {
        d.blends[0].colorBlendOp = VK_BLEND_OP_SUBTRACT
    }),
    ("srcAlphaBlendFactor", |d| {
        d.blends[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA
    }),
    ("dstAlphaBlendFactor", |d| {
        d.blends[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE
    }),
    ("alphaBlendOp", |d| {
        d.blends[0].alphaBlendOp = VK_BLEND_OP_MAX
    }),
    ("colorWriteMask", |d| d.blends[0].colorWriteMask = 0x7),
    ("colorWriteEnable", |d| d.color_write_enables[0] = VK_FALSE),
    ("logicOp", |d| d.cb.logicOp = VK_LOGIC_OP_XOR),
    ("logicOpEnable", |d| d.cb.logicOpEnable = VK_FALSE),
    ("blendConstants[0]", |d| d.cb.blendConstants[0] = 0.9),
    ("blendConstants[1]", |d| d.cb.blendConstants[1] = 0.9),
    ("blendConstants[2]", |d| d.cb.blendConstants[2] = 0.9),
    ("blendConstants[3]", |d| d.cb.blendConstants[3] = 0.9),
];

const MULTISAMPLE_FIELDS: &[(&str, Edit)] = &[
    ("rasterizationSamples", |d| {
        d.ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT
    }),
    ("sampleShadingEnable", |d| {
        d.ms.sampleShadingEnable = VK_FALSE
    }),
    ("minSampleShading", |d| d.ms.minSampleShading = 1.0),
    ("sampleMask", |d| d.sample_mask = Some(0x5)),
    ("alphaToCoverageEnable", |d| {
        d.ms.alphaToCoverageEnable = VK_TRUE
    }),
    ("alphaToOneEnable", |d| d.ms.alphaToOneEnable = VK_TRUE),
    ("sampleLocationsEnable", |d| {
        d.sample_locations.sampleLocationsEnable = VK_FALSE
    }),
    ("sampleLocationsPerPixel", |d| {
        d.sample_locations
            .sampleLocationsInfo
            .sampleLocationsPerPixel = VK_SAMPLE_COUNT_1_BIT
    }),
    ("sampleLocation.x", |d| d.sample_points[0].x = 0.5),
    ("sampleLocation.y", |d| d.sample_points[0].y = 0.5),
];

const DEPTH_STENCIL_FIELDS: &[(&str, Edit)] = &[
    ("depthTestEnable", |d| d.ds.depthTestEnable = VK_FALSE),
    ("depthWriteEnable", |d| d.ds.depthWriteEnable = VK_FALSE),
    ("depthCompareOp", |d| {
        d.ds.depthCompareOp = VK_COMPARE_OP_GREATER
    }),
    ("depthBoundsTestEnable", |d| {
        d.ds.depthBoundsTestEnable = VK_FALSE
    }),
    ("minDepthBounds", |d| d.ds.minDepthBounds = 0.25),
    ("maxDepthBounds", |d| d.ds.maxDepthBounds = 0.75),
    ("stencilTestEnable", |d| d.ds.stencilTestEnable = VK_FALSE),
    ("front.failOp", |d| d.ds.front.failOp = VK_STENCIL_OP_ZERO),
    ("front.passOp", |d| d.ds.front.passOp = VK_STENCIL_OP_INVERT),
    ("front.depthFailOp", |d| {
        d.ds.front.depthFailOp = VK_STENCIL_OP_ZERO
    }),
    ("front.compareOp", |d| {
        d.ds.front.compareOp = VK_COMPARE_OP_NOT_EQUAL
    }),
    ("front.compareMask", |d| d.ds.front.compareMask = 0x55),
    ("front.writeMask", |d| d.ds.front.writeMask = 0xAA),
    ("front.reference", |d| d.ds.front.reference = 7),
    ("back.failOp", |d| d.ds.back.failOp = VK_STENCIL_OP_ZERO),
    ("back.passOp", |d| d.ds.back.passOp = VK_STENCIL_OP_INVERT),
    ("back.depthFailOp", |d| {
        d.ds.back.depthFailOp = VK_STENCIL_OP_ZERO
    }),
    ("back.compareOp", |d| {
        d.ds.back.compareOp = VK_COMPARE_OP_NOT_EQUAL
    }),
    ("back.compareMask", |d| d.ds.back.compareMask = 0x33),
    ("back.writeMask", |d| d.ds.back.writeMask = 0xCC),
    ("back.reference", |d| d.ds.back.reference = 9),
];

const RASTERIZATION_FIELDS: &[(&str, Edit)] = &[
    ("polygonMode", |d| d.rs.polygonMode = VK_POLYGON_MODE_LINE),
    ("cullMode", |d| d.rs.cullMode = VK_CULL_MODE_FRONT_BIT),
    ("frontFace", |d| d.rs.frontFace = VK_FRONT_FACE_CLOCKWISE),
    ("rasterizerDiscardEnable", |d| {
        d.rs.rasterizerDiscardEnable = VK_TRUE
    }),
    ("depthClampEnable", |d| d.rs.depthClampEnable = VK_TRUE),
    ("depthBiasEnable", |d| d.rs.depthBiasEnable = VK_FALSE),
    ("depthBiasConstantFactor", |d| {
        d.rs.depthBiasConstantFactor = 3.5
    }),
    ("depthBiasClamp", |d| d.rs.depthBiasClamp = -0.25),
    ("depthBiasSlopeFactor", |d| d.rs.depthBiasSlopeFactor = 4.0),
    ("lineWidth", |d| d.rs.lineWidth = 2.5),
    ("provokingVertexMode", |d| {
        d.provoking.provokingVertexMode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
    }),
    ("rasterizationStream", |d| d.stream.rasterizationStream = 1),
    ("lineRasterizationMode", |d| {
        d.line.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_BRESENHAM
    }),
    ("stippledLineEnable", |d| {
        d.line.stippledLineEnable = VK_FALSE
    }),
    ("lineStippleFactor", |d| d.line.lineStippleFactor = 3),
    ("lineStipplePattern", |d| d.line.lineStipplePattern = 0x3333),
];

const VIEWPORT_FIELDS: &[(&str, Edit)] = &[
    ("viewport.x", |d| d.viewports[0].x = 1.0),
    ("viewport.y", |d| d.viewports[0].y = 1.0),
    ("viewport.width", |d| d.viewports[0].width = 32.0),
    ("viewport.height", |d| d.viewports[0].height = 32.0),
    ("viewport.minDepth", |d| d.viewports[0].minDepth = 0.25),
    ("viewport.maxDepth", |d| d.viewports[0].maxDepth = 0.75),
    ("scissor.offset.x", |d| d.scissors[0].offset.x = 1),
    ("scissor.offset.y", |d| d.scissors[0].offset.y = 1),
    ("scissor.extent.width", |d| d.scissors[0].extent.width = 32),
    ("scissor.extent.height", |d| {
        d.scissors[0].extent.height = 32
    }),
    ("negativeOneToOne", |d| {
        d.depth_clip.negativeOneToOne = VK_TRUE
    }),
];

const VERTEX_INPUT_FIELDS: &[(&str, Edit)] = &[
    ("binding.binding", |d| d.bindings[0].binding = 1),
    ("binding.stride", |d| d.bindings[0].stride = 64),
    ("binding.inputRate", |d| {
        d.bindings[0].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE
    }),
    ("attr.location", |d| d.attrs[0].location = 2),
    ("attr.binding", |d| d.attrs[0].binding = 1),
    ("attr.format", |d| {
        d.attrs[0].format = VK_FORMAT_R32G32_SFLOAT
    }),
    ("attr.offset", |d| d.attrs[0].offset = 16),
    ("divisor.binding", |d| d.divisors[0].binding = 2),
    ("divisor.divisor", |d| d.divisors[0].divisor = 4),
    ("topology", |d| {
        d.ia.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST
    }),
    ("primitiveRestartEnable", |d| {
        d.ia.primitiveRestartEnable = VK_TRUE
    }),
];

const RENDERING_FIELDS: &[(&str, Edit)] = &[
    ("viewMask", |d| d.rendering.viewMask = 0x3),
    ("colorFormat", |d| {
        d.color_formats[0] = VK_FORMAT_B8G8R8A8_SRGB
    }),
    ("depthFormat", |d| {
        d.rendering.depthAttachmentFormat = VK_FORMAT_D16_UNORM
    }),
    ("stencilFormat", |d| {
        d.rendering.stencilAttachmentFormat = VK_FORMAT_S8_UINT
    }),
    ("colorAttachmentLocation", |d| d.locations[0] = 1),
];

const OTHER_FIELDS: &[(&str, Edit)] = &[
    ("LIBRARY flag", |d| {
        d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR
    }),
    ("VIEW_INDEX_FROM_DEVICE_INDEX flag", |d| {
        d.flags = VK_PIPELINE_CREATE_VIEW_INDEX_FROM_DEVICE_INDEX_BIT
    }),
    ("binding_remap.set", |d| d.remap[0].0 = 1),
    ("binding_remap.binding", |d| d.remap[0].1 = 1),
    ("binding_remap.index", |d| d.remap[0].2 = 1),
    ("dynamic state with no static value here", |d| {
        d.dyn_states.push(VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT)
    }),
];

#[test]
fn pipeline_key_identical_inputs_match() {
    let dev = device();
    assert_eq!(Desc::baseline().key(dev), Desc::baseline().key(dev));
    // NULL pSampleMask means all samples.
    assert_keeps(
        dev,
        |_| {},
        &[("NULL pSampleMask", |d| d.sample_mask = None)],
    );
    // An absent extension struct means its default values.
    assert_keeps(
        dev,
        |d| {
            d.line.stippledLineEnable = VK_FALSE;
            d.line.lineStippleFactor = 1;
            d.line.lineStipplePattern = 0xFFFF;
            d.sample_locations.sampleLocationsEnable = VK_FALSE;
        },
        &[("absent default extension structs", |d| d.chain_ext = false)],
    );
}

#[test]
fn pipeline_key_distinguishes_color_blend_fields() {
    assert_splits(device(), |_| {}, COLOR_BLEND_FIELDS);
}

#[test]
fn pipeline_key_distinguishes_multisample_fields() {
    assert_splits(device(), |_| {}, MULTISAMPLE_FIELDS);
}

#[test]
fn pipeline_key_distinguishes_depth_stencil_fields() {
    assert_splits(device(), |_| {}, DEPTH_STENCIL_FIELDS);
}

#[test]
fn pipeline_key_distinguishes_rasterization_fields() {
    assert_splits(device(), |_| {}, RASTERIZATION_FIELDS);
}

#[test]
fn pipeline_key_distinguishes_viewport_fields() {
    assert_splits(device(), |_| {}, VIEWPORT_FIELDS);
}

#[test]
fn pipeline_key_distinguishes_vertex_input_fields() {
    assert_splits(device(), |_| {}, VERTEX_INPUT_FIELDS);
}

#[test]
fn pipeline_key_distinguishes_rendering_fields() {
    assert_splits(device(), |_| {}, RENDERING_FIELDS);
}

#[test]
fn pipeline_key_distinguishes_flags_layout_and_dynamic_list() {
    assert_splits(device(), |_| {}, OTHER_FIELDS);
}

#[test]
fn pipeline_key_ignores_probe_and_unconsumed_flags() {
    assert_keeps(
        device(),
        |_| {},
        &[
            ("FAIL_ON_PIPELINE_COMPILE_REQUIRED", |d| {
                d.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT
            }),
            ("EARLY_RETURN_ON_FAILURE", |d| {
                d.flags = VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT
            }),
            ("CAPTURE_DATA", |d| {
                d.flags = VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR as u32
            }),
            ("DERIVATIVE", |d| {
                d.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT
            }),
            ("DISABLE_OPTIMIZATION", |d| {
                d.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT
            }),
        ],
    );
}

/// A count or enable whose payload is skipped must still be keyed by itself.
#[test]
fn pipeline_key_distinguishes_enables_and_counts_without_payload() {
    let dev = device();
    assert_splits(
        dev,
        |d| d.dyn_states.push(VK_DYNAMIC_STATE_DEPTH_BIAS),
        &[("depthBiasEnable", |d| d.rs.depthBiasEnable = VK_FALSE)],
    );
    assert_splits(
        dev,
        |d| d.dyn_states.push(VK_DYNAMIC_STATE_DEPTH_BOUNDS),
        &[("depthBoundsTestEnable", |d| {
            d.ds.depthBoundsTestEnable = VK_FALSE
        })],
    );
    assert_splits(
        dev,
        |d| {
            d.dyn_states.extend([
                VK_DYNAMIC_STATE_STENCIL_OP,
                VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                VK_DYNAMIC_STATE_STENCIL_REFERENCE,
            ])
        },
        &[("stencilTestEnable", |d| d.ds.stencilTestEnable = VK_FALSE)],
    );
    assert_splits(
        dev,
        |d| d.dyn_states.push(VK_DYNAMIC_STATE_LOGIC_OP_EXT),
        &[("logicOpEnable", |d| d.cb.logicOpEnable = VK_FALSE)],
    );
    assert_splits(
        dev,
        |d| d.dyn_states.push(VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT),
        &[("sampleLocationsEnable", |d| {
            d.sample_locations.sampleLocationsEnable = VK_FALSE
        })],
    );
    assert_splits(
        dev,
        |d| d.dyn_states.push(VK_DYNAMIC_STATE_LINE_STIPPLE),
        &[("stippledLineEnable", |d| {
            d.line.stippledLineEnable = VK_FALSE
        })],
    );
    assert_splits(
        dev,
        |d| d.dyn_states.push(VK_DYNAMIC_STATE_VIEWPORT),
        &[("viewportCount", |d| d.viewports.push(Default::default()))],
    );
    assert_splits(
        dev,
        |d| d.dyn_states.push(VK_DYNAMIC_STATE_SCISSOR),
        &[("scissorCount", |d| d.scissors.push(Default::default()))],
    );
    // With only the rasterization state present, discard is the only difference.
    let rasterization_only = |discard| {
        let mut d = Desc::baseline();
        d.rs.rasterizerDiscardEnable = discard;
        d.with_ci(|ci| {
            let ci = VkGraphicsPipelineCreateInfo {
                pRasterizationState: ci.pRasterizationState,
                ..Default::default()
            };
            unsafe { hash_graphics_pipeline_key(dev, &ci, &[]) }
        })
    };
    assert_ne!(
        rasterization_only(VK_FALSE),
        rasterization_only(VK_TRUE),
        "key ignores: [\"rasterizerDiscardEnable\"]"
    );
    // NULL pAttachments is legal when all blend state is dynamic.
    assert_splits(
        dev,
        |d| {
            d.blends.clear();
            d.cb.attachmentCount = 1;
        },
        &[("attachmentCount", |d| d.cb.attachmentCount = 2)],
    );
}

#[test]
fn pipeline_key_ignores_values_of_disabled_features() {
    let dev = device();
    assert_keeps(
        dev,
        |d| d.rs.depthBiasEnable = VK_FALSE,
        &[
            ("depthBiasConstantFactor", |d| {
                d.rs.depthBiasConstantFactor = 9.0
            }),
            ("depthBiasClamp", |d| d.rs.depthBiasClamp = 9.0),
            ("depthBiasSlopeFactor", |d| d.rs.depthBiasSlopeFactor = 9.0),
        ],
    );
    assert_keeps(
        dev,
        |d| d.ds.depthBoundsTestEnable = VK_FALSE,
        &[("minDepthBounds", |d| d.ds.minDepthBounds = 0.5)],
    );
    assert_keeps(
        dev,
        |d| d.ds.stencilTestEnable = VK_FALSE,
        &[
            ("front.failOp", |d| d.ds.front.failOp = VK_STENCIL_OP_ZERO),
            ("back.reference", |d| d.ds.back.reference = 9),
        ],
    );
    assert_keeps(
        dev,
        |d| d.cb.logicOpEnable = VK_FALSE,
        &[("logicOp", |d| d.cb.logicOp = VK_LOGIC_OP_XOR)],
    );
    assert_keeps(
        dev,
        |d| d.ms.sampleShadingEnable = VK_FALSE,
        &[("minSampleShading", |d| d.ms.minSampleShading = 1.0)],
    );
    assert_keeps(
        dev,
        |d| d.sample_locations.sampleLocationsEnable = VK_FALSE,
        &[("sampleLocation.x", |d| d.sample_points[0].x = 0.5)],
    );
    assert_keeps(
        dev,
        |d| d.line.stippledLineEnable = VK_FALSE,
        &[
            ("lineStippleFactor", |d| d.line.lineStippleFactor = 3),
            ("lineStipplePattern", |d| d.line.lineStipplePattern = 0x3333),
        ],
    );
}

/// A statically disabled logic op can be enabled at draw time, so `logicOp` stays in the key.
#[test]
fn pipeline_key_keeps_logic_op_behind_dynamic_enable() {
    assert_splits(
        device(),
        |d| {
            d.cb.logicOpEnable = VK_FALSE;
            d.dyn_states.push(VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT);
        },
        &[("logicOp", |d| d.cb.logicOp = VK_LOGIC_OP_XOR)],
    );
}

/// When an enable is dynamic, the static values can still become live at draw time.
#[test]
fn pipeline_key_keeps_values_behind_dynamic_enables() {
    let dev = device();
    assert_splits(
        dev,
        |d| {
            d.rs.depthBiasEnable = VK_FALSE;
            d.dyn_states.push(VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE);
        },
        &[("depthBiasConstantFactor", |d| {
            d.rs.depthBiasConstantFactor = 9.0
        })],
    );
    assert_splits(
        dev,
        |d| {
            d.ds.depthBoundsTestEnable = VK_FALSE;
            d.dyn_states.push(VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE);
        },
        &[("minDepthBounds", |d| d.ds.minDepthBounds = 0.5)],
    );
    assert_splits(
        dev,
        |d| {
            d.ds.stencilTestEnable = VK_FALSE;
            d.dyn_states.push(VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE);
        },
        &[("front.failOp", |d| d.ds.front.failOp = VK_STENCIL_OP_ZERO)],
    );
    assert_splits(
        dev,
        |d| {
            d.line.stippledLineEnable = VK_FALSE;
            d.dyn_states.push(VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT);
        },
        &[("lineStippleFactor", |d| d.line.lineStippleFactor = 3)],
    );
}

/// Each dynamic state with an edit of the static value it replaces.
const DYNAMIC_STATE_VALUES: &[(VkDynamicState, &str, Edit)] = &[
    (VK_DYNAMIC_STATE_VIEWPORT, "VIEWPORT", |d| {
        d.viewports[0].width = 8.0
    }),
    (VK_DYNAMIC_STATE_SCISSOR, "SCISSOR", |d| {
        d.scissors[0].extent.width = 8
    }),
    (
        VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
        "VIEWPORT_WITH_COUNT",
        |d| d.viewports.push(Default::default()),
    ),
    (
        VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
        "SCISSOR_WITH_COUNT",
        |d| d.scissors.push(Default::default()),
    ),
    (VK_DYNAMIC_STATE_LINE_WIDTH, "LINE_WIDTH", |d| {
        d.rs.lineWidth = 2.0
    }),
    (VK_DYNAMIC_STATE_DEPTH_BIAS, "DEPTH_BIAS", |d| {
        d.rs.depthBiasClamp = 9.0
    }),
    (VK_DYNAMIC_STATE_BLEND_CONSTANTS, "BLEND_CONSTANTS", |d| {
        d.cb.blendConstants = [0.9; 4]
    }),
    (VK_DYNAMIC_STATE_DEPTH_BOUNDS, "DEPTH_BOUNDS", |d| {
        d.ds.minDepthBounds = 0.5
    }),
    (
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        "STENCIL_COMPARE_MASK",
        |d| d.ds.front.compareMask = 1,
    ),
    (
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        "STENCIL_WRITE_MASK",
        |d| d.ds.back.writeMask = 1,
    ),
    (
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        "STENCIL_REFERENCE",
        |d| d.ds.front.reference = 9,
    ),
    (VK_DYNAMIC_STATE_CULL_MODE, "CULL_MODE", |d| {
        d.rs.cullMode = VK_CULL_MODE_FRONT_BIT
    }),
    (VK_DYNAMIC_STATE_FRONT_FACE, "FRONT_FACE", |d| {
        d.rs.frontFace = VK_FRONT_FACE_CLOCKWISE
    }),
    (
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
        "PRIMITIVE_TOPOLOGY",
        |d| d.ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
    ),
    (
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        "DEPTH_TEST_ENABLE",
        |d| d.ds.depthTestEnable = VK_FALSE,
    ),
    (
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        "DEPTH_WRITE_ENABLE",
        |d| d.ds.depthWriteEnable = VK_FALSE,
    ),
    (VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, "DEPTH_COMPARE_OP", |d| {
        d.ds.depthCompareOp = VK_COMPARE_OP_GREATER
    }),
    (
        VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
        "DEPTH_BOUNDS_TEST_ENABLE",
        |d| d.ds.depthBoundsTestEnable = VK_FALSE,
    ),
    (
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        "STENCIL_TEST_ENABLE",
        |d| d.ds.stencilTestEnable = VK_FALSE,
    ),
    (VK_DYNAMIC_STATE_STENCIL_OP, "STENCIL_OP", |d| {
        d.ds.back.failOp = VK_STENCIL_OP_ZERO
    }),
    (
        VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
        "RASTERIZER_DISCARD_ENABLE",
        |d| d.rs.rasterizerDiscardEnable = VK_TRUE,
    ),
    (
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        "DEPTH_BIAS_ENABLE",
        |d| d.rs.depthBiasEnable = VK_FALSE,
    ),
    (
        VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
        "PRIMITIVE_RESTART_ENABLE",
        |d| d.ia.primitiveRestartEnable = VK_TRUE,
    ),
    (
        VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE,
        "VERTEX_INPUT_BINDING_STRIDE",
        |d| d.bindings[0].stride = 128,
    ),
    (VK_DYNAMIC_STATE_VERTEX_INPUT_EXT, "VERTEX_INPUT_EXT", |d| {
        d.attrs[0].offset = 16
    }),
    (VK_DYNAMIC_STATE_LOGIC_OP_EXT, "LOGIC_OP_EXT", |d| {
        d.cb.logicOp = VK_LOGIC_OP_XOR
    }),
    (
        VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT,
        "SAMPLE_LOCATIONS_EXT",
        |d| d.sample_points[0].x = 0.5,
    ),
    (VK_DYNAMIC_STATE_LINE_STIPPLE, "LINE_STIPPLE", |d| {
        d.line.lineStipplePattern = 0x3333
    }),
    (
        VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT,
        "LINE_STIPPLE_ENABLE_EXT",
        |d| d.line.stippledLineEnable = VK_FALSE,
    ),
    (
        VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
        "DEPTH_CLAMP_ENABLE_EXT",
        |d| d.rs.depthClampEnable = VK_TRUE,
    ),
    (VK_DYNAMIC_STATE_POLYGON_MODE_EXT, "POLYGON_MODE_EXT", |d| {
        d.rs.polygonMode = VK_POLYGON_MODE_LINE
    }),
    (
        VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
        "COLOR_WRITE_MASK_EXT",
        |d| d.blends[0].colorWriteMask = 0x7,
    ),
    (VK_DYNAMIC_STATE_SAMPLE_MASK_EXT, "SAMPLE_MASK_EXT", |d| {
        d.sample_mask = Some(0x5)
    }),
    (
        VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT,
        "ALPHA_TO_COVERAGE_ENABLE_EXT",
        |d| d.ms.alphaToCoverageEnable = VK_TRUE,
    ),
    (
        VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT,
        "ALPHA_TO_ONE_ENABLE_EXT",
        |d| d.ms.alphaToOneEnable = VK_TRUE,
    ),
    (
        VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT,
        "COLOR_WRITE_ENABLE_EXT",
        |d| d.color_write_enables[0] = VK_FALSE,
    ),
    (
        VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT,
        "LOGIC_OP_ENABLE_EXT",
        |d| d.cb.logicOpEnable = VK_FALSE,
    ),
    (
        VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
        "COLOR_BLEND_ENABLE_EXT",
        |d| d.blends[0].blendEnable = VK_FALSE,
    ),
    // All six fields at once: any one still hashed splits the key.
    (
        VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
        "COLOR_BLEND_EQUATION_EXT",
        |d| {
            let a = &mut d.blends[0];
            a.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            a.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            a.colorBlendOp = VK_BLEND_OP_SUBTRACT;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            a.alphaBlendOp = VK_BLEND_OP_MAX;
        },
    ),
    (
        VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT,
        "DEPTH_CLIP_ENABLE_EXT",
        |d| d.depth_clip_state.depthClipEnable = VK_FALSE,
    ),
    (
        VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT,
        "RASTERIZATION_SAMPLES_EXT",
        |d| d.ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    ),
    (
        VK_DYNAMIC_STATE_RASTERIZATION_STREAM_EXT,
        "RASTERIZATION_STREAM_EXT",
        |d| d.stream.rasterizationStream = 1,
    ),
    (
        VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT,
        "SAMPLE_LOCATIONS_ENABLE_EXT",
        |d| d.sample_locations.sampleLocationsEnable = VK_FALSE,
    ),
    (
        VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT,
        "PROVOKING_VERTEX_MODE_EXT",
        |d| d.provoking.provokingVertexMode = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT,
    ),
    (
        VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT,
        "LINE_RASTERIZATION_MODE_EXT",
        |d| d.line.lineRasterizationMode = VK_LINE_RASTERIZATION_MODE_BRESENHAM,
    ),
    (
        VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT,
        "DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT",
        |d| d.depth_clip.negativeOneToOne = VK_TRUE,
    ),
    (
        VK_DYNAMIC_STATE_ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT,
        "ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT",
        |d| d.flags |= VK_PIPELINE_CREATE_COLOR_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT,
    ),
];

#[test]
fn pipeline_key_ignores_static_values_of_dynamic_states() {
    let dev = device();
    let (mut split, mut vacuous) = (Vec::new(), Vec::new());
    for &(state, name, edit) in DYNAMIC_STATE_VALUES {
        let mut a = Desc::baseline();
        a.dyn_states.push(state);
        let mut b = Desc::baseline();
        b.dyn_states.push(state);
        edit(&mut b);
        if a.key(dev) != b.key(dev) {
            split.push(name);
        }
        // Control: without the dynamic state the same edit must change the key.
        if key_of(dev, |_| {}, edit) == Desc::baseline().key(dev) {
            vacuous.push(name);
        }
    }
    assert!(
        split.is_empty() && vacuous.is_empty(),
        "static value splits despite dynamic state: {split:?}; key ignores it: {vacuous:?}"
    );
}

/// Ignored create-info pointers may dangle, so the key must not follow them.
#[test]
fn pipeline_key_does_not_follow_ignored_pointers() {
    let dev = device();
    let mut d = Desc::baseline();
    d.dyn_states.extend([
        VK_DYNAMIC_STATE_VERTEX_INPUT_EXT,
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    ]);
    d.viewports.clear();
    d.scissors.clear();
    d.vp.viewportCount = 1;
    d.vp.scissorCount = 1;
    d.vp.pViewports = dangling();
    d.vp.pScissors = dangling();
    let remap = d.remap.clone();
    d.with_ci(|ci| {
        let mut ci = *ci;
        ci.pVertexInputState = dangling();
        unsafe { hash_graphics_pipeline_key(dev, &ci, &remap) }
    });
    // Fragment shader libraries ignore the rendering formats and the viewport state.
    let mut d = Desc::baseline();
    d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    d.gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
    d.with_ci(|ci| {
        let gpl = VkGraphicsPipelineLibraryCreateInfoEXT {
            sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            flags: VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
            ..Default::default()
        };
        let rendering = VkPipelineRenderingCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            pNext: (&gpl as *const VkGraphicsPipelineLibraryCreateInfoEXT).cast(),
            colorAttachmentCount: 4,
            pColorAttachmentFormats: dangling(),
            ..Default::default()
        };
        let mut ci = *ci;
        ci.pNext = (&rendering as *const VkPipelineRenderingCreateInfo).cast();
        ci.pViewportState = dangling();
        ci.pVertexInputState = dangling();
        unsafe { hash_graphics_pipeline_key(dev, &ci, &[]) }
    });
    // Without shader state the stages are ignored: libraries of the two interface subsets...
    for subset in [VI, FO] {
        let mut d = Desc::baseline();
        d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        d.gpl.flags = subset;
        d.with_ci(|ci| {
            let mut ci = *ci;
            ci.stageCount = 2;
            ci.pStages = dangling();
            unsafe { hash_graphics_pipeline_key(dev, &ci, &[]) }
        });
    }
    // ...and pipelines that only link, which ignore all the other state too.
    let mut d = Desc::baseline();
    d.libraries = [VI, PRE, FS, FO].map(|s| library(dev, s, |_| {})).to_vec();
    d.with_ci(|ci| {
        let ci = with_dangling_state(ci);
        unsafe { hash_graphics_pipeline_key(dev, &ci, &[]) }
    });
}

/// `ci` with the stages and every state pointer but the dynamic state made to dangle.
fn with_dangling_state(ci: &VkGraphicsPipelineCreateInfo) -> VkGraphicsPipelineCreateInfo {
    VkGraphicsPipelineCreateInfo {
        stageCount: 2,
        pStages: dangling(),
        pVertexInputState: dangling(),
        pInputAssemblyState: dangling(),
        pViewportState: dangling(),
        pRasterizationState: dangling(),
        pMultisampleState: dangling(),
        pDepthStencilState: dangling(),
        pColorBlendState: dangling(),
        ..*ci
    }
}

#[test]
fn pipeline_key_skips_state_outside_the_library_subset() {
    let dev = device();
    let groups: [(&str, &[(&str, Edit)]); 8] = [
        ("vertex input", VERTEX_INPUT_FIELDS),
        ("viewport", VIEWPORT_FIELDS),
        ("rasterization", RASTERIZATION_FIELDS),
        ("depth/stencil", DEPTH_STENCIL_FIELDS),
        ("multisample", MULTISAMPLE_FIELDS),
        ("color blend", COLOR_BLEND_FIELDS),
        ("color formats", &RENDERING_FIELDS[1..2]),
        ("ds formats", &RENDERING_FIELDS[2..4]),
    ];
    let subsets: [(Edit, &[&str]); 4] = [
        (
            |d| d.gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT,
            &["vertex input"],
        ),
        (
            |d| d.gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
            &["viewport", "rasterization"],
        ),
        (
            |d| d.gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
            &["depth/stencil", "multisample", "ds formats"],
        ),
        (
            |d| d.gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT,
            &["multisample", "color blend", "color formats", "ds formats"],
        ),
    ];
    for (subset, (setup, owned)) in subsets.into_iter().enumerate() {
        let mut library = Desc::baseline();
        library.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        setup(&mut library);
        let gpl_flags = library.gpl.flags;
        let base = library.key(dev);
        for &(group, cases) in &groups {
            for &(name, edit) in cases {
                let mut d = Desc::baseline();
                d.flags = library.flags;
                d.gpl.flags = gpl_flags;
                edit(&mut d);
                assert_eq!(
                    d.key(dev) != base,
                    owned.contains(&group),
                    "library subset {subset}, {group} field {name}"
                );
            }
        }
    }
}

#[test]
fn pipeline_key_distinguishes_library_subsets() {
    // Neither subset hashes any state here, so only the subset flags differ.
    assert_splits(
        device(),
        |d| {
            d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
            d.no_substates = true;
            d.gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
        },
        &[("gpl.flags", |d| {
            d.gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT
        })],
    );
}

#[test]
fn pipeline_key_handles_null_state() {
    let dev = device();
    // No sub-state at all.
    let mut a = Desc::baseline();
    a.no_substates = true;
    let mut b = Desc::baseline();
    b.no_substates = true;
    assert_eq!(a.key(dev), b.key(dev));
    // Counts with no array behind them.
    let empty: Edit = |d| {
        d.blends.clear();
        d.cb.attachmentCount = 2;
        d.viewports.clear();
        d.vp.viewportCount = 2;
        d.scissors.clear();
        d.vp.scissorCount = 2;
        d.color_formats.clear();
        d.sample_points.clear();
        d.locations.clear();
    };
    assert_eq!(key_of(dev, empty, |_| {}), key_of(dev, empty, |_| {}));
    // A color format count with a NULL array.
    Desc::baseline().with_ci(|ci| {
        let rendering = VkPipelineRenderingCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            colorAttachmentCount: 3,
            ..Default::default()
        };
        let mut ci = *ci;
        ci.pNext = (&rendering as *const VkPipelineRenderingCreateInfo).cast();
        unsafe { hash_graphics_pipeline_key(dev, &ci, &[]) }
    });
}

/// `[color, color, depth]` render pass whose subpass uses color `color_ref` and depth.
fn render_pass(
    dev: &VrooomDevice,
    formats: [VkFormat; 3],
    samples: VkSampleCountFlagBits,
    color_ref: u32,
    view_mask: u32,
) -> VkRenderPass {
    let attachments = formats.map(|format| VkAttachmentDescription {
        format,
        samples,
        ..Default::default()
    });
    let color = VkAttachmentReference {
        attachment: color_ref,
        layout: VK_IMAGE_LAYOUT_GENERAL,
    };
    let depth = VkAttachmentReference {
        attachment: 2,
        layout: VK_IMAGE_LAYOUT_GENERAL,
    };
    let subpass = VkSubpassDescription {
        colorAttachmentCount: 1,
        pColorAttachments: &color,
        pDepthStencilAttachment: &depth,
        ..Default::default()
    };
    let multiview = VkRenderPassMultiviewCreateInfo {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO,
        subpassCount: 1,
        pViewMasks: &view_mask,
        ..Default::default()
    };
    let ci = VkRenderPassCreateInfo {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        pNext: (&multiview as *const VkRenderPassMultiviewCreateInfo).cast(),
        attachmentCount: 3,
        pAttachments: attachments.as_ptr(),
        subpassCount: 1,
        pSubpasses: &subpass,
        ..Default::default()
    };
    let mut out = core::ptr::null_mut();
    let result = unsafe {
        VrooomDriver::create_render_pass(raw_device(dev), &ci, core::ptr::null(), &mut out)
    };
    assert_eq!(result, VK_SUCCESS);
    out
}

/// The same shape as `render_pass`, through `vkCreateRenderPass2`.
fn render_pass2(dev: &VrooomDevice, formats: [VkFormat; 3]) -> VkRenderPass {
    let attachments = formats.map(|format| VkAttachmentDescription2 {
        sType: VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2,
        format,
        samples: VK_SAMPLE_COUNT_1_BIT,
        ..Default::default()
    });
    let reference = |attachment| VkAttachmentReference2 {
        sType: VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2,
        attachment,
        layout: VK_IMAGE_LAYOUT_GENERAL,
        ..Default::default()
    };
    let (color, depth) = (reference(0), reference(2));
    let subpass = VkSubpassDescription2 {
        sType: VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2,
        colorAttachmentCount: 1,
        pColorAttachments: &color,
        pDepthStencilAttachment: &depth,
        ..Default::default()
    };
    let ci = VkRenderPassCreateInfo2 {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
        attachmentCount: 3,
        pAttachments: attachments.as_ptr(),
        subpassCount: 1,
        pSubpasses: &subpass,
        ..Default::default()
    };
    let mut out = core::ptr::null_mut();
    let result = unsafe {
        VrooomDriver::create_render_pass2(raw_device(dev), &ci, core::ptr::null(), &mut out)
    };
    assert_eq!(result, VK_SUCCESS);
    out
}

fn pass_key(dev: &VrooomDevice, pass: VkRenderPass, edit: Edit) -> u64 {
    let mut d = Desc::baseline();
    d.render_pass = pass;
    edit(&mut d);
    d.key(dev)
}

#[test]
fn pipeline_key_distinguishes_render_pass_attachments() {
    let dev = device();
    const RGBA: VkFormat = VK_FORMAT_R8G8B8A8_UNORM;
    const BGRA: VkFormat = VK_FORMAT_B8G8R8A8_UNORM;
    const D32: VkFormat = VK_FORMAT_D32_SFLOAT;
    const X1: VkSampleCountFlagBits = VK_SAMPLE_COUNT_1_BIT;
    let key = |pass| pass_key(dev, pass, |_| {});
    let base_pass = render_pass(dev, [RGBA, BGRA, D32], X1, 0, 0);
    let base = key(base_pass);
    // Compatible render passes share a key, whatever the handle or attachment numbering.
    assert_eq!(
        base,
        key(render_pass(dev, [RGBA, BGRA, D32], X1, 0, 0)),
        "same content"
    );
    assert_eq!(
        base,
        key(render_pass(dev, [BGRA, RGBA, D32], X1, 1, 0)),
        "renumbered"
    );
    // The dynamic rendering struct is ignored with a render pass.
    assert_eq!(
        base,
        pass_key(dev, base_pass, |d| d.color_formats[0] = VK_FORMAT_R16_UNORM),
        "ignored rendering formats"
    );
    let mut missed = Vec::new();
    for (name, other) in [
        (
            "color format",
            render_pass(dev, [BGRA, BGRA, D32], X1, 0, 0),
        ),
        (
            "color reference",
            render_pass(dev, [RGBA, BGRA, D32], X1, 1, 0),
        ),
        (
            "depth format",
            render_pass(dev, [RGBA, BGRA, VK_FORMAT_D16_UNORM], X1, 0, 0),
        ),
        (
            "samples",
            render_pass(dev, [RGBA, BGRA, D32], VK_SAMPLE_COUNT_4_BIT, 0, 0),
        ),
        ("viewMask", render_pass(dev, [RGBA, BGRA, D32], X1, 0, 0x3)),
    ] {
        if key(other) == base {
            missed.push(name);
        }
    }
    assert!(missed.is_empty(), "key ignores render pass: {missed:?}");
    // vkCreateRenderPass2 records the same formats.
    assert_eq!(
        base,
        key(render_pass2(dev, [RGBA, BGRA, D32])),
        "render pass 2"
    );
    assert_ne!(
        base,
        key(render_pass2(dev, [BGRA, BGRA, D32])),
        "render pass 2 format"
    );
    // With rasterization discarded the attachments are unused.
    let discard: Edit = |d| d.rs.rasterizerDiscardEnable = VK_TRUE;
    assert_eq!(
        pass_key(dev, base_pass, discard),
        pass_key(dev, render_pass(dev, [BGRA, BGRA, D32], X1, 0, 0), discard),
        "discard"
    );
}

fn create(dev: &VrooomDevice, cache: VkPipelineCache, d: &mut Desc) -> (VkResult, VkPipeline) {
    d.with_ci(|ci| create_ci(dev, cache, ci))
}

fn create_ci(
    dev: &VrooomDevice,
    cache: VkPipelineCache,
    ci: &VkGraphicsPipelineCreateInfo,
) -> (VkResult, VkPipeline) {
    let mut out = core::ptr::null_mut();
    let result = unsafe {
        VrooomDriver::create_graphics_pipelines(
            raw_device(dev),
            cache,
            1,
            ci,
            core::ptr::null(),
            &mut out,
        )
    };
    (result, out)
}

fn pipeline_cache(dev: &VrooomDevice) -> VkPipelineCache {
    let ci = VkPipelineCacheCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        ..Default::default()
    };
    let mut out = core::ptr::null_mut();
    let result = unsafe {
        VrooomDriver::create_pipeline_cache(raw_device(dev), &ci, core::ptr::null(), &mut out)
    };
    assert_eq!(result, VK_SUCCESS);
    out
}

/// A shader-less library of one subset, built from the baseline after `edit`.
fn library(dev: &VrooomDevice, subset: u32, edit: impl FnOnce(&mut Desc)) -> VkPipeline {
    let mut d = Desc::baseline();
    d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    d.gpl.flags = subset;
    edit(&mut d);
    let (result, pipeline) = create(dev, core::ptr::null_mut(), &mut d);
    assert_eq!(result, VK_SUCCESS);
    pipeline
}

#[test]
fn pipeline_key_distinguishes_linked_libraries() {
    let dev = device();
    let link = |libraries: &[VkPipeline]| {
        let mut d = Desc::baseline();
        d.no_substates = true;
        d.libraries = libraries.to_vec();
        d.key(dev)
    };
    let triangles = library(dev, VI, |_| {});
    let again = library(dev, VI, |_| {});
    let lines = library(dev, VI, |d| d.ia.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST);
    assert_eq!(
        link(&[triangles]),
        link(&[again]),
        "keys follow content, not handles"
    );
    assert_ne!(
        link(&[triangles]),
        link(&[lines]),
        "key ignores the linked library"
    );
}

/// Rasterizer discard from a linked library also makes later state ignored.
#[test]
fn pipeline_key_applies_library_rasterizer_discard() {
    let dev = device();
    let discarding = library(dev, PRE, |d| d.rs.rasterizerDiscardEnable = VK_TRUE);
    let drawing = library(dev, PRE, |_| {});
    let link = |library: VkPipeline, edit: Edit| {
        let mut d = Desc::baseline();
        d.libraries = vec![library];
        edit(&mut d);
        d.key(dev)
    };
    let change: Edit = |d| d.blends[0].colorBlendOp = VK_BLEND_OP_SUBTRACT;
    assert_eq!(link(discarding, |_| {}), link(discarding, change));
    assert_ne!(link(drawing, |_| {}), link(drawing, change));
}

/// Calls `f` with a baseline create info that links `libraries` and reads one color format from
/// `formats`.
fn with_color_formats<R>(
    libraries: &[VkPipeline],
    discard: VkBool32,
    formats: *const VkFormat,
    f: impl FnOnce(&VkGraphicsPipelineCreateInfo) -> R,
) -> R {
    let mut d = Desc::baseline();
    d.rs.rasterizerDiscardEnable = discard;
    d.with_ci(|ci| {
        let library_ci = VkPipelineLibraryCreateInfoKHR {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
            libraryCount: libraries.len() as u32,
            pLibraries: libraries.as_ptr(),
            ..Default::default()
        };
        let rendering = VkPipelineRenderingCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            pNext: (&library_ci as *const VkPipelineLibraryCreateInfoKHR).cast(),
            colorAttachmentCount: 1,
            pColorAttachmentFormats: formats,
            ..Default::default()
        };
        let mut ci = *ci;
        ci.pNext = (&rendering as *const VkPipelineRenderingCreateInfo).cast();
        f(&ci)
    })
}

/// Static rasterizer discard, whether the create info or a linked library sets it, makes the
/// color formats ignored.
#[test]
fn pipeline_key_does_not_follow_formats_under_rasterizer_discard() {
    let dev = device();
    let discarding = library(dev, PRE, |d| d.rs.rasterizerDiscardEnable = VK_TRUE);
    for (libraries, discard) in [(&[][..], VK_TRUE), (&[discarding][..], VK_FALSE)] {
        let key = |formats| {
            with_color_formats(libraries, discard, formats, |ci| unsafe {
                hash_graphics_pipeline_key(dev, ci, &[])
            })
        };
        assert_eq!(key(dangling()), key(&VK_FORMAT_B8G8R8A8_SRGB));
    }
}

#[test]
fn pipeline_extraction_does_not_follow_formats_under_rasterizer_discard() {
    let dev = device();
    let discarding = library(dev, PRE, |d| d.rs.rasterizerDiscardEnable = VK_TRUE);
    for (libraries, discard) in [(&[][..], VK_TRUE), (&[discarding][..], VK_FALSE)] {
        with_color_formats(libraries, discard, dangling(), |ci| unsafe {
            let Ok((part, _)) = extract_graphics_part_uncompiled(dev, ci, false) else {
                panic!("extraction failed");
            };
            assert!(part.rasterizer_discard_enable);
        });
    }
}

/// A create info that only links libraries supplies no state, so its dynamic state list is
/// ignored and the libraries' own dynamic states stand.
#[test]
fn pipeline_ignores_dynamic_states_of_a_link_only_create_info() {
    let dev = device();
    let libraries = [VI, PRE, FS, FO].map(|subset| {
        library(dev, subset, |d| {
            if subset == PRE {
                d.dyn_states = vec![VK_DYNAMIC_STATE_LINE_WIDTH];
            }
        })
    });
    // The key and the dynamic states as extraction sees them.
    let link = |flags: u32, dyn_states: &[VkDynamicState]| {
        let mut d = Desc::baseline();
        d.flags = flags;
        d.libraries = libraries.to_vec();
        d.dyn_states = dyn_states.to_vec();
        d.with_ci(|ci| unsafe {
            let is_library = flags == VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
            let Ok((part, _)) = extract_graphics_part_uncompiled(dev, ci, is_library) else {
                panic!("extraction failed");
            };
            (
                hash_graphics_pipeline_key(dev, ci, &[]),
                part.dynamic_state_mask,
            )
        })
    };
    // An executable pipeline, and a library that only combines others.
    for flags in [0, VK_PIPELINE_CREATE_LIBRARY_BIT_KHR] {
        let plain = link(flags, &[]);
        assert_eq!(plain.1, DYN_LINE_WIDTH);
        assert_eq!(
            link(flags, &[VK_DYNAMIC_STATE_VIEWPORT]),
            plain,
            "{flags:#x}"
        );
    }
}

/// Extraction merges the dynamic states of linked libraries, so the key follows them.
#[test]
fn pipeline_key_follows_library_dynamic_states() {
    let dev = device();
    let plain = library(dev, VI, |_| {});
    let declaring = |state| library(dev, VI, |d| d.dyn_states = vec![state]);
    let key = |linked: VkPipeline, setup: Edit, edit: Edit| {
        let mut d = Desc::baseline();
        d.libraries = vec![linked];
        setup(&mut d);
        edit(&mut d);
        d.key(dev)
    };

    let (mut split, mut vacuous) = (Vec::new(), Vec::new());

    // A dynamic enable from the library puts the values behind a static "off" to use.
    let gates: [(VkDynamicState, Edit, Edit); 5] = [
        (
            VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE,
            |d| d.rs.rasterizerDiscardEnable = VK_TRUE,
            |d| d.blends[0].colorBlendOp = VK_BLEND_OP_SUBTRACT,
        ),
        (
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
            |d| d.rs.depthBiasEnable = VK_FALSE,
            |d| d.rs.depthBiasConstantFactor = 9.0,
        ),
        (
            VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT,
            |d| d.line.stippledLineEnable = VK_FALSE,
            |d| d.line.lineStippleFactor = 3,
        ),
        (
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
            |d| d.ds.stencilTestEnable = VK_FALSE,
            |d| d.ds.front.failOp = VK_STENCIL_OP_ZERO,
        ),
        (
            VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE,
            |d| d.ds.depthBoundsTestEnable = VK_FALSE,
            |d| d.ds.minDepthBounds = 0.5,
        ),
    ];
    for (state, off, edit) in gates {
        let linked = declaring(state);
        assert_eq!(key(plain, off, |_| {}), key(plain, off, edit), "{state:?}");
        assert_ne!(
            key(linked, off, |_| {}),
            key(linked, off, edit),
            "{state:?}"
        );
    }

    // A value the library makes dynamic does not split the key.
    for &(state, name, edit) in DYNAMIC_STATE_VALUES {
        // The library must leave the edited state to the pipeline that links it.
        let subset = match state {
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY
            | VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE
            | VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE
            | VK_DYNAMIC_STATE_VERTEX_INPUT_EXT => FO,
            _ => VI,
        };
        let plain = library(dev, subset, |_| {});
        let linked = library(dev, subset, |d| d.dyn_states = vec![state]);
        if key(plain, |_| {}, |_| {}) == key(plain, |_| {}, edit) {
            vacuous.push(name);
        }
        if key(linked, |_| {}, |_| {}) != key(linked, |_| {}, edit) {
            split.push(name);
        }
    }
    assert!(
        split.is_empty() && vacuous.is_empty(),
        "static value splits despite the library: {split:?}; key ignores it: {vacuous:?}"
    );

    // A library cannot know what the pipeline linking it makes dynamic.
    let fragment_library = |edit: Edit| {
        let mut d = Desc::baseline();
        d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        d.gpl.flags = FS;
        d.ds.stencilTestEnable = VK_FALSE;
        edit(&mut d);
        d.key(dev)
    };
    assert_ne!(
        fragment_library(|_| {}),
        fragment_library(|d| d.ds.front.failOp = VK_STENCIL_OP_ZERO)
    );
}

/// When linking, absent color locations inherit the library's, unlike explicit identity.
#[test]
fn pipeline_key_distinguishes_inherited_color_locations() {
    let dev = device();
    let swapped = library(dev, FO, |d| d.locations = vec![1, 0]);
    // With these two off, `chain_ext` only decides whether identity locations are given.
    let key = |libraries: &[VkPipeline], chain_ext: bool| {
        let mut d = Desc::baseline();
        d.libraries = libraries.to_vec();
        d.line.stippledLineEnable = VK_FALSE;
        d.sample_locations.sampleLocationsEnable = VK_FALSE;
        d.chain_ext = chain_ext;
        d.key(dev)
    };
    assert_eq!(key(&[], true), key(&[], false));
    assert_ne!(key(&[swapped], true), key(&[swapped], false));
}

/// The application-visible effect: a probe must not report a cache hit for other state.
#[test]
fn pipeline_key_fail_on_compile_required_probe() {
    let dev = device();
    let cache = pipeline_cache(dev);
    let mut d = Desc::baseline();
    d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    d.gpl.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
    assert_eq!(create(dev, cache, &mut d).0, VK_SUCCESS);
    d.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    assert_eq!(
        create(dev, cache, &mut d).0,
        VK_SUCCESS,
        "same state is a hit"
    );
    d.blends[0].alphaBlendOp = VK_BLEND_OP_MAX;
    assert_eq!(create(dev, cache, &mut d).0, VK_PIPELINE_COMPILE_REQUIRED);
}

/// Runs `f` on `ci` with a vertex and a fragment stage whose modules are given inline.
fn with_stages<R>(
    ci: &VkGraphicsPipelineCreateInfo,
    words: [u32; 2],
    f: impl FnOnce(&VkGraphicsPipelineCreateInfo) -> R,
) -> R {
    let modules = words.each_ref().map(|word| VkShaderModuleCreateInfo {
        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        codeSize: 4,
        pCode: word,
        ..Default::default()
    });
    let stage = |i: usize, stage| VkPipelineShaderStageCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        pNext: (&modules[i] as *const VkShaderModuleCreateInfo).cast(),
        stage,
        pName: c"main".as_ptr(),
        ..Default::default()
    };
    let stages = [
        stage(0, VK_SHADER_STAGE_VERTEX_BIT),
        stage(1, VK_SHADER_STAGE_FRAGMENT_BIT),
    ];
    f(&VkGraphicsPipelineCreateInfo {
        stageCount: 2,
        pStages: stages.as_ptr(),
        ..*ci
    })
}

/// Libraries of one subset may share a create info that lists the stages of every subset.
#[test]
fn pipeline_key_skips_stages_outside_the_library_subset() {
    let dev = device();
    for (subset, vertex, fragment) in [
        (VI, false, false),
        (PRE, true, false),
        (FS, false, true),
        (FO, false, false),
        (PRE | FS, true, true),
    ] {
        let key = |words| {
            let mut d = Desc::baseline();
            d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
            d.gpl.flags = subset;
            d.with_ci(|ci| {
                with_stages(ci, words, |ci| unsafe {
                    hash_graphics_pipeline_key(dev, ci, &[])
                })
            })
        };
        let base = key([1, 2]);
        assert_eq!(key([3, 2]) != base, vertex, "subset {subset}: vertex stage");
        assert_eq!(
            key([1, 3]) != base,
            fragment,
            "subset {subset}: fragment stage"
        );
    }
}

/// Render pass with one subpass that uses a color or a depth attachment, or neither.
fn sparse_render_pass(dev: &VrooomDevice, color: bool, depth: bool) -> VkRenderPass {
    let attachments =
        [VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT].map(|format| VkAttachmentDescription {
            format,
            samples: VK_SAMPLE_COUNT_1_BIT,
            ..Default::default()
        });
    let reference = |used, attachment| VkAttachmentReference {
        attachment: if used {
            attachment
        } else {
            VK_ATTACHMENT_UNUSED as u32
        },
        layout: VK_IMAGE_LAYOUT_GENERAL,
    };
    let (color, depth) = (reference(color, 0), reference(depth, 1));
    let subpass = VkSubpassDescription {
        colorAttachmentCount: 1,
        pColorAttachments: &color,
        pDepthStencilAttachment: &depth,
        ..Default::default()
    };
    let ci = VkRenderPassCreateInfo {
        sType: VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        attachmentCount: 2,
        pAttachments: attachments.as_ptr(),
        subpassCount: 1,
        pSubpasses: &subpass,
        ..Default::default()
    };
    let mut out = core::ptr::null_mut();
    let result = unsafe {
        VrooomDriver::create_render_pass(raw_device(dev), &ci, core::ptr::null(), &mut out)
    };
    assert_eq!(result, VK_SUCCESS);
    out
}

/// Depth/stencil and color blend state count only with an attachment they can act on.
#[test]
fn pipeline_key_ignores_state_of_missing_attachments() {
    let dev = device();
    let no_depth: Edit = |d| d.rendering.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    assert_keeps(dev, no_depth, DEPTH_STENCIL_FIELDS);
    assert_splits(dev, no_depth, COLOR_BLEND_FIELDS);
    let no_color: Edit = |d| d.color_formats[0] = VK_FORMAT_UNDEFINED;
    assert_keeps(dev, no_color, COLOR_BLEND_FIELDS);
    assert_splits(dev, no_color, DEPTH_STENCIL_FIELDS);
    assert_keeps(dev, |d| d.color_formats.clear(), COLOR_BLEND_FIELDS);
    // A stencil format alone is enough, and so is one color attachment of several.
    assert_splits(
        dev,
        |d| {
            d.rendering.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
            d.rendering.stencilAttachmentFormat = VK_FORMAT_S8_UINT;
        },
        DEPTH_STENCIL_FIELDS,
    );
    assert_splits(
        dev,
        |d| d.color_formats.insert(0, VK_FORMAT_UNDEFINED),
        COLOR_BLEND_FIELDS,
    );
    // A fragment shader library ignores the formats, so they cannot rule its state out.
    assert_splits(
        dev,
        |d| {
            d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
            d.gpl.flags = FS;
            d.rendering.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
        },
        DEPTH_STENCIL_FIELDS,
    );
    // Render passes follow the attachments the subpass uses.
    for (color, depth) in [(true, false), (false, true), (false, false)] {
        let pass = sparse_render_pass(dev, color, depth);
        for (cases, used) in [(COLOR_BLEND_FIELDS, color), (DEPTH_STENCIL_FIELDS, depth)] {
            for &(name, edit) in cases {
                assert_eq!(
                    pass_key(dev, pass, edit) != pass_key(dev, pass, |_| {}),
                    used,
                    "color {color}, depth {depth}: {name}"
                );
            }
        }
    }
}

/// A library that gives neither a render pass nor rendering info keys the state it carries.
#[test]
fn pipeline_key_keeps_library_state_without_rendering_info() {
    let key = |edit: Edit| {
        let mut d = Desc::baseline();
        edit(&mut d);
        d.with_ci(|ci| {
            let gpl = VkGraphicsPipelineLibraryCreateInfoEXT {
                sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
                flags: FS | FO,
                ..Default::default()
            };
            let ci = VkGraphicsPipelineCreateInfo {
                pNext: (&gpl as *const VkGraphicsPipelineLibraryCreateInfoEXT).cast(),
                flags: VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
                ..*ci
            };
            unsafe { hash_graphics_pipeline_key(device(), &ci, &[]) }
        })
    };
    for &(name, edit) in DEPTH_STENCIL_FIELDS.iter().chain(COLOR_BLEND_FIELDS) {
        assert_ne!(key(edit), key(|_| {}), "{name}");
    }
}

/// `vkCreateGraphicsPipelines` as a whole must not read state it has no use for.
#[test]
fn pipeline_create_does_not_follow_unused_attachment_state() {
    let mut d = Desc::baseline();
    d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    d.gpl.flags = FS | FO;
    d.rendering.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    d.color_formats[0] = VK_FORMAT_UNDEFINED;
    let result = d.with_ci(|ci| {
        create_ci(
            device(),
            core::ptr::null_mut(),
            &VkGraphicsPipelineCreateInfo {
                pDepthStencilState: dangling(),
                pColorBlendState: dangling(),
                ..*ci
            },
        )
    });
    assert_eq!(result.0, VK_SUCCESS);
}

#[test]
fn pipeline_create_does_not_follow_dynamic_vertex_input() {
    let mut d = Desc::baseline();
    d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    d.gpl.flags = VI;
    d.dyn_states.push(VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
    let result = d.with_ci(|ci| {
        create_ci(
            device(),
            core::ptr::null_mut(),
            &VkGraphicsPipelineCreateInfo {
                pStages: dangling(),
                stageCount: 2,
                pVertexInputState: dangling(),
                ..*ci
            },
        )
    });
    assert_eq!(result.0, VK_SUCCESS);
}

/// `VkPipelineCreateFlags2CreateInfo` replaces `VkGraphicsPipelineCreateInfo::flags`.
#[test]
fn pipeline_key_follows_create_flags2() {
    let dev = device();
    const VIEW_INDEX: u32 = VK_PIPELINE_CREATE_VIEW_INDEX_FROM_DEVICE_INDEX_BIT;
    // The key, and the flag as extraction sees it.
    let view_index = |flags: u32, flags2: Option<u64>| {
        let mut d = Desc::baseline();
        d.flags = flags;
        d.with_ci(|ci| {
            let mut ci = *ci;
            let node = VkPipelineCreateFlags2CreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
                pNext: ci.pNext,
                flags: flags2.unwrap_or_default(),
            };
            if flags2.is_some() {
                ci.pNext = (&node as *const VkPipelineCreateFlags2CreateInfo).cast();
            }
            unsafe {
                let Ok((part, _)) = extract_graphics_part_uncompiled(dev, &ci, false) else {
                    panic!("extraction failed");
                };
                assert_eq!(
                    part.pre_raster_view_index_from_device_index,
                    part.frag_view_index_from_device_index
                );
                (
                    hash_graphics_pipeline_key(dev, &ci, &[]),
                    part.frag_view_index_from_device_index,
                )
            }
        })
    };
    let (off, on) = (view_index(0, None), view_index(VIEW_INDEX, None));
    assert_eq!((off.1, on.1), (false, true));
    assert_eq!(view_index(0, Some(VIEW_INDEX.into())), on, "set by flags2");
    assert_eq!(view_index(VIEW_INDEX, Some(0)), off, "cleared by flags2");
}

/// With blend enable, equation and write mask all dynamic, `pAttachments` is ignored.
#[test]
fn pipeline_ignores_attachments_when_all_blend_state_is_dynamic() {
    let dev = device();
    let mut d = Desc::baseline();
    d.dyn_states.extend([
        VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
        VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
        VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
    ]);
    d.blends.clear();
    d.cb.attachmentCount = 1;
    d.cb.pAttachments = dangling();
    let one = d.key(dev);
    d.cb.attachmentCount = 2;
    assert_eq!(d.key(dev), one, "the unread attachmentCount splits the key");
    d.with_ci(|ci| unsafe { assert!(extract_graphics_part_uncompiled(dev, ci, false).is_ok()) });
}

/// The dynamic states are a set, limited to those the driver tracks.
#[test]
fn pipeline_key_ignores_dynamic_state_order() {
    assert_keeps(
        device(),
        |d| {
            d.dyn_states
                .extend([VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR])
        },
        &[
            ("order", |d| d.dyn_states.reverse()),
            ("repetition", |d| {
                d.dyn_states.push(VK_DYNAMIC_STATE_VIEWPORT)
            }),
            ("untracked state", |d| {
                d.dyn_states
                    .push(VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT)
            }),
        ],
    );
}

/// Array elements past what extraction reads do not reach the pipeline.
#[test]
fn pipeline_key_clamps_arrays_like_extraction() {
    let dev = device();
    let long: Edit = |d| {
        d.attrs = vec![d.attrs[0]; 17];
        d.blends = vec![d.blends[0]; MAX_COLOR_ATTACHMENTS + 1];
    };
    assert_keeps(
        dev,
        long,
        &[
            ("attribute 16", |d| d.attrs[16].offset = 16),
            ("blend attachment 8", |d| {
                d.blends[MAX_COLOR_ATTACHMENTS].colorWriteMask = 0
            }),
        ],
    );
    assert_splits(
        dev,
        long,
        &[
            ("attribute 15", |d| d.attrs[15].offset = 16),
            ("blend attachment 7", |d| {
                d.blends[MAX_COLOR_ATTACHMENTS - 1].colorWriteMask = 0
            }),
        ],
    );
}

/// The sample mask has one word per 32 samples, so none for a sample count of 0.
#[test]
fn pipeline_key_does_not_read_an_empty_sample_mask() {
    Desc::baseline().with_ci(|ci| {
        let ms = VkPipelineMultisampleStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            pSampleMask: dangling(),
            ..Default::default()
        };
        let ci = VkGraphicsPipelineCreateInfo {
            pMultisampleState: &ms,
            ..*ci
        };
        unsafe { hash_graphics_pipeline_key(device(), &ci, &[]) }
    });
}

/// Creates a vertex input library from the captured binary of another. Returns the content key
/// of the new library, the binary data, and the keys left in the pipeline cache.
fn create_from_binary(
    edit_ci: impl FnOnce(&VkGraphicsPipelineCreateInfo) -> VkGraphicsPipelineCreateInfo,
) -> (u64, Vec<u8>, Vec<u64>) {
    let dev = device();
    let source = library(dev, VI, |d| {
        d.flags |= VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR as u32
    });
    let binary_ci = VkPipelineBinaryCreateInfoKHR {
        sType: VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
        pipeline: source,
        ..Default::default()
    };
    let mut binary: VkPipelineBinaryKHR = core::ptr::null_mut();
    let mut handles = VkPipelineBinaryHandlesInfoKHR {
        sType: VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
        pipelineBinaryCount: 1,
        pPipelineBinaries: &mut binary,
        ..Default::default()
    };
    let result = unsafe {
        VrooomDriver::create_pipeline_binaries_khr(
            raw_device(dev),
            &binary_ci,
            core::ptr::null(),
            &mut handles,
        )
    };
    assert_eq!(result, VK_SUCCESS);
    let cache = pipeline_cache(dev);
    let mut d = Desc::baseline();
    d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    let (result, pipeline) = d.with_ci(|ci| {
        let info = VkPipelineBinaryInfoKHR {
            sType: VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR,
            binaryCount: 1,
            pPipelineBinaries: &binary,
            ..Default::default()
        };
        let mut ci = edit_ci(ci);
        ci.pNext = (&info as *const VkPipelineBinaryInfoKHR).cast();
        create_ci(dev, cache, &ci)
    });
    assert_eq!(result, VK_SUCCESS);

    let handle = GenHandle::from_raw_handle(pipeline);
    let pipes = dev.pools.pipelines.lock().unpoisoned();
    let state = pipes.get(handle.slot(), handle.generation()).unwrap();
    let key = state.graphics_library.as_ref().unwrap().cache_key;
    let handle = GenHandle::from_raw_handle(binary);
    let binaries = dev.pools.pipeline_binaries.lock().unpoisoned();
    let data = &binaries
        .get(handle.slot(), handle.generation())
        .unwrap()
        .data;
    let handle = GenHandle::from_raw_handle(cache);
    let caches = dev.pools.pipeline_caches.lock().unpoisoned();
    let cache = caches.get(handle.slot(), handle.generation()).unwrap();
    let keys = cache.keys.lock().unpoisoned().iter().copied().collect();
    (key, data.clone(), keys)
}

/// The create info does not describe a pipeline made from a binary, so it must not be cached.
#[test]
fn pipeline_from_binary_is_keyed_by_the_binary() {
    let (key, data, cached) = create_from_binary(|ci| *ci);
    assert!(cached.is_empty(), "cached a key for the create info");
    let mut expected = 0xcbf2_9ce4_8422_2325;
    fnv1a_update(&mut expected, &data);
    assert_eq!(key, expected);
}

#[test]
fn pipeline_from_binary_does_not_follow_the_create_info() {
    create_from_binary(with_dangling_state);
}

#[test]
fn previous_pipeline_revision_is_not_reused() {
    let dev = device();

    let mut key = VkPipelineBinaryKeyKHR::default();
    let result =
        unsafe { VrooomDriver::get_pipeline_key_khr(raw_device(dev), core::ptr::null(), &mut key) };
    assert_eq!(result, VK_SUCCESS);
    assert!(!key.key.ends_with(b"-V07"), "global key still at V07");

    // Keys imported from a cache blob holding one key, written under `uuid`.
    let imported = |uuid: [u8; 16]| {
        let header = [32, 1, VROOOM_VENDOR_ID, VROOOM_DEVICE_ID];
        let mut blob: Vec<u8> = header.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        blob.extend_from_slice(&uuid);
        blob.extend([1u64, 42].iter().flat_map(|w| w.to_le_bytes()));
        let ci = VkPipelineCacheCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            initialDataSize: blob.len(),
            pInitialData: blob.as_ptr().cast(),
            ..Default::default()
        };
        let mut cache = core::ptr::null_mut();
        let mut size = 0;
        unsafe {
            let device = raw_device(dev);
            let null = core::ptr::null();
            let result = VrooomDriver::create_pipeline_cache(device, &ci, null, &mut cache);
            assert_eq!(result, VK_SUCCESS);
            let data = core::ptr::null_mut();
            VrooomDriver::get_pipeline_cache_data(device, cache, &mut size, data);
            VrooomDriver::destroy_pipeline_cache(device, cache, null);
        }
        (size - 32 - 8) / 8
    };
    let mut previous = VROOOM_PIPELINE_CACHE_UUID;
    previous[13..].copy_from_slice(b"B07");
    assert_eq!(imported(VROOOM_PIPELINE_CACHE_UUID), 1);
    assert_eq!(imported(previous), 0, "B07 cache data was accepted");
}

#[test]
fn color_write_disable_bits_stops_at_the_attachment_limit() {
    let mut enables = [VK_TRUE; MAX_COLOR_ATTACHMENTS + 1];
    enables[MAX_COLOR_ATTACHMENTS] = VK_FALSE;
    assert_eq!(color_write_disable_bits(&enables), 0);
}

#[test]
fn gpl_disabled_sample_locations_ignores_dangling_ptr_and_omitted_rendering_marks_unused() {
    let dev = device();
    // 1. GPL fragment-output library with sampleLocationsEnable = VK_FALSE and dangling
    //    pSampleLocations must not dereference pSampleLocations in either key hashing or extraction.
    let mut d = Desc::baseline();
    d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
    d.gpl.flags = FO;
    d.sample_locations.sampleLocationsEnable = VK_FALSE;
    d.sample_locations
        .sampleLocationsInfo
        .sampleLocationsPerPixel = VK_SAMPLE_COUNT_4_BIT;
    d.sample_locations.sampleLocationsInfo.sampleLocationsCount = 4;
    d.sample_points.clear();
    let mut ms = d.ms;
    let mut sl = d.sample_locations;
    sl.sampleLocationsInfo.pSampleLocations = dangling();
    ms.pNext = (&sl as *const VkPipelineSampleLocationsStateCreateInfoEXT).cast();
    let ci = VkGraphicsPipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        pNext: (&d.gpl as *const VkGraphicsPipelineLibraryCreateInfoEXT).cast(),
        flags: VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
        pMultisampleState: &ms,
        ..Default::default()
    };
    let _k = unsafe { hash_graphics_pipeline_key(dev, &ci, &[]) };
    let (part, _) = unsafe { extract_graphics_part_uncompiled(dev, &ci, true) }.unwrap();
    assert!(!part.sample_locations_enable);
    assert!(part.static_sample_locations.is_none());
    // 2. GPL fragment-output library with renderPass == NULL and omitted
    //    VkPipelineRenderingCreateInfo must mark dynamic rendering with all attachments unused.
    assert!(part.is_dynamic_rendering);
    assert_eq!(part.dyn_color_format_mask, 0);
    assert!(!part.dyn_has_depth_format);
    assert!(!part.dyn_has_stencil_format);
}

#[test]
fn gpl_fs_depth_stencil_rendering_formats_survive_omitted_fo_link_and_affect_key() {
    let dev = device();
    let gpl_fs = VkGraphicsPipelineLibraryCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
        pNext: core::ptr::null(),
        flags: FS,
    };
    let rend_fs = VkPipelineRenderingCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        pNext: (&gpl_fs as *const VkGraphicsPipelineLibraryCreateInfoEXT).cast(),
        viewMask: 0,
        colorAttachmentCount: 1,
        pColorAttachmentFormats: dangling(), // ignored for FS-only libraries
        depthAttachmentFormat: VK_FORMAT_D32_SFLOAT,
        stencilAttachmentFormat: VK_FORMAT_S8_UINT,
    };
    let rend_fs_none = VkPipelineRenderingCreateInfo {
        depthAttachmentFormat: VK_FORMAT_UNDEFINED,
        stencilAttachmentFormat: VK_FORMAT_UNDEFINED,
        ..rend_fs
    };
    let ci_fs = VkGraphicsPipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        pNext: (&rend_fs as *const VkPipelineRenderingCreateInfo).cast(),
        flags: VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
        ..Default::default()
    };
    let ci_fs_none = VkGraphicsPipelineCreateInfo {
        pNext: (&rend_fs_none as *const VkPipelineRenderingCreateInfo).cast(),
        ..ci_fs
    };
    let k1 = unsafe { hash_graphics_pipeline_key(dev, &ci_fs, &[]) };
    let k2 = unsafe { hash_graphics_pipeline_key(dev, &ci_fs_none, &[]) };
    assert_ne!(
        k1, k2,
        "FS library depth/stencil rendering formats must affect pipeline cache key"
    );

    let (part_fs, _) = unsafe { extract_graphics_part_uncompiled(dev, &ci_fs, true) }.unwrap();
    assert!(part_fs.is_dynamic_rendering);
    assert!(part_fs.fs_dyn_has_depth_format);
    assert!(part_fs.fs_dyn_has_stencil_format);

    // Fragment-output library omitting VkPipelineRenderingCreateInfo.
    let gpl_fo = VkGraphicsPipelineLibraryCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
        pNext: core::ptr::null(),
        flags: FO,
    };
    let ci_fo = VkGraphicsPipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        pNext: (&gpl_fo as *const VkGraphicsPipelineLibraryCreateInfoEXT).cast(),
        flags: VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
        ..Default::default()
    };
    let (part_fo, _) = unsafe { extract_graphics_part_uncompiled(dev, &ci_fo, true) }.unwrap();
    assert!(!part_fo.dyn_has_depth_format);
    assert!(!part_fo.dyn_has_stencil_format);

    // Linking in either order preserves FS depth/stencil formats.
    for (first, second) in [(&part_fs, &part_fo), (&part_fo, &part_fs)] {
        let mut linked = GraphicsPipelineLibraryPart::default();
        linked.merge_from(first);
        linked.merge_from(second);
        assert!(linked.is_dynamic_rendering);
        assert!(linked.dyn_has_depth_format || linked.fs_dyn_has_depth_format);
        assert!(linked.dyn_has_stencil_format || linked.fs_dyn_has_stencil_format);
    }

    // Pipeline binary round-trip preserves fs_dyn_has_* flags.
    let bin = crate::pipeline_bin::serialize_graphics_binary(&part_fs);
    let dec = crate::pipeline_bin::deserialize_graphics_binary(&bin).expect("valid binary");
    assert!(dec.fs_dyn_has_depth_format);
    assert!(dec.fs_dyn_has_stencil_format);
}

#[test]
fn precomputed_spirv_hash_matches_inline_module_and_gates_pipeline_binary_cache() {
    let dev = device();
    // 1. ShaderModule precomputed FNV-1a hash matches inline maintenance5 module (aligned + unaligned).
    let spv_words: [u32; 7] = [0x0723_0203, 0x0001_0500, 0, 1, 0, (2 << 16) | 17, 1];
    let sm_ci = VkShaderModuleCreateInfo {
        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: core::ptr::null(),
        flags: 0,
        codeSize: core::mem::size_of_val(&spv_words),
        pCode: spv_words.as_ptr(),
    };
    let mut sm: VkShaderModule = core::ptr::null_mut();
    assert_eq!(
        unsafe {
            VrooomDriver::create_shader_module(raw_device(dev), &sm_ci, core::ptr::null(), &mut sm)
        },
        VK_SUCCESS
    );

    let stage_sm = VkPipelineShaderStageCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        stage: VK_SHADER_STAGE_VERTEX_BIT,
        module: sm,
        pName: c"main".as_ptr(),
        ..Default::default()
    };
    let stage_inline = VkPipelineShaderStageCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        pNext: (&sm_ci as *const VkShaderModuleCreateInfo).cast(),
        stage: VK_SHADER_STAGE_VERTEX_BIT,
        module: core::ptr::null_mut(),
        pName: c"main".as_ptr(),
        ..Default::default()
    };
    // Unaligned copy of the exact same SPIR-V bytes.
    let mut unaligned_buf = vec![0u8; core::mem::size_of_val(&spv_words) + 1];
    unsafe {
        core::ptr::copy_nonoverlapping(
            spv_words.as_ptr() as *const u8,
            unaligned_buf.as_mut_ptr().add(1),
            core::mem::size_of_val(&spv_words),
        );
    }
    let sm_ci_unaligned = VkShaderModuleCreateInfo {
        pCode: unsafe { unaligned_buf.as_ptr().add(1) as *const u32 },
        ..sm_ci
    };
    let stage_inline_unaligned = VkPipelineShaderStageCreateInfo {
        pNext: (&sm_ci_unaligned as *const VkShaderModuleCreateInfo).cast(),
        ..stage_inline
    };
    let h_sm = unsafe { extract_stage_spirv_hash(dev, &stage_sm) }.expect("sm hash");
    let h_in = unsafe { extract_stage_spirv_hash(dev, &stage_inline) }.expect("inline hash");
    let h_un =
        unsafe { extract_stage_spirv_hash(dev, &stage_inline_unaligned) }.expect("unaligned hash");
    assert_eq!(h_sm, h_in);
    assert_eq!(h_sm, h_un);
    assert_eq!(h_sm, fnv1a_words(&spv_words));

    unsafe {
        VrooomDriver::destroy_shader_module(raw_device(dev), sm, core::ptr::null());
    }

    // 2. When `VK_KHR_pipeline_binary` is NOT enabled on the device, creating a pipeline without
    //    CAPTURE_DATA_BIT_KHR does not populate `pipeline_binary_cache` (avoids serialize + SHA-256).
    dev.pools.pipeline_binary_cache.lock().unpoisoned().clear();
    assert!(!dev.pipeline_binary_enabled);
    let _lib = library(dev, VI, |_| {});
    assert!(
        dev.pools
            .pipeline_binary_cache
            .lock()
            .unpoisoned()
            .is_empty(),
        "pipeline_binary_cache must stay empty when VK_KHR_pipeline_binary is not enabled"
    );
}

#[test]
fn pipeline_binary_internal_cache_enabled_vs_disabled() {
    let mut inst: VkInstance = core::ptr::null_mut();
    let app_info = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        apiVersion: (1u32 << 22) | (4u32 << 12),
        ..Default::default()
    };
    let inst_ci = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pApplicationInfo: &app_info,
        ..Default::default()
    };
    assert_eq!(
        unsafe { VrooomDriver::create_instance(&inst_ci, core::ptr::null(), &mut inst) },
        VK_SUCCESS
    );
    let mut pd_count = 1u32;
    let mut pd: VkPhysicalDevice = core::ptr::null_mut();
    assert_eq!(
        unsafe { VrooomDriver::enumerate_physical_devices(inst, &mut pd_count, &mut pd) },
        VK_SUCCESS
    );
    assert_eq!(pd_count, 1);

    let ext_name = c"VK_KHR_pipeline_binary".as_ptr();
    let prio = 1.0f32;
    let qci = VkDeviceQueueCreateInfo {
        sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        queueFamilyIndex: 0,
        queueCount: 1,
        pQueuePriorities: &prio,
        ..Default::default()
    };

    for disable_internal_cache in [false, true] {
        let mut pb_feat = VkPhysicalDevicePipelineBinaryFeaturesKHR {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR,
            pipelineBinaries: VK_TRUE,
            ..Default::default()
        };
        let mut cache_ctrl = VkDevicePipelineBinaryInternalCacheControlKHR {
            sType: VK_STRUCTURE_TYPE_DEVICE_PIPELINE_BINARY_INTERNAL_CACHE_CONTROL_KHR,
            pNext: (&mut pb_feat as *mut VkPhysicalDevicePipelineBinaryFeaturesKHR).cast(),
            disableInternalCache: u32::from(disable_internal_cache),
        };
        let dev_ci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: (&mut cache_ctrl as *mut VkDevicePipelineBinaryInternalCacheControlKHR).cast(),
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &qci,
            enabledExtensionCount: 1,
            ppEnabledExtensionNames: &ext_name,
            ..Default::default()
        };
        let mut vk_dev: VkDevice = core::ptr::null_mut();
        assert_eq!(
            unsafe { VrooomDriver::create_device(pd, &dev_ci, core::ptr::null(), &mut vk_dev) },
            VK_SUCCESS
        );
        let dev_ref = unsafe { &*(vk_dev as *const VrooomDevice) };
        assert!(dev_ref.pipeline_binary_enabled);
        assert_eq!(
            dev_ref.disable_pipeline_binary_internal_cache,
            disable_internal_cache
        );

        let mut d = Desc::baseline();
        d.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        d.gpl.flags = VI;
        let (create_res, pipe) = d.with_ci(|ci| create_ci(dev_ref, core::ptr::null_mut(), ci));
        assert_eq!(create_res, VK_SUCCESS);

        let lookup_res = d.with_ci(|gfx_ci| {
            let p_ci = VkPipelineCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_PIPELINE_CREATE_INFO_KHR,
                pNext: (gfx_ci as *const VkGraphicsPipelineCreateInfo)
                    .cast_mut()
                    .cast(),
            };
            let bin_ci = VkPipelineBinaryCreateInfoKHR {
                sType: VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
                pPipelineCreateInfo: &p_ci,
                ..Default::default()
            };
            let mut bin: VkPipelineBinaryKHR = core::ptr::null_mut();
            let mut handles = VkPipelineBinaryHandlesInfoKHR {
                sType: VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
                pipelineBinaryCount: 1,
                pPipelineBinaries: &mut bin,
                ..Default::default()
            };
            let res = unsafe {
                VrooomDriver::create_pipeline_binaries_khr(
                    vk_dev,
                    &bin_ci,
                    core::ptr::null(),
                    &mut handles,
                )
            };
            if res == VK_SUCCESS {
                assert_eq!(handles.pipelineBinaryCount, 1);
                assert!(!bin.is_null());
                unsafe {
                    VrooomDriver::destroy_pipeline_binary_khr(vk_dev, bin, core::ptr::null());
                }
            }
            res
        });

        if disable_internal_cache {
            assert_eq!(lookup_res, VK_PIPELINE_BINARY_MISSING_KHR);
            assert!(dev_ref
                .pools
                .pipeline_binary_cache
                .lock()
                .unpoisoned()
                .is_empty());
        } else {
            assert_eq!(lookup_res, VK_SUCCESS);
            assert!(!dev_ref
                .pools
                .pipeline_binary_cache
                .lock()
                .unpoisoned()
                .is_empty());
        }

        unsafe {
            VrooomDriver::destroy_pipeline(vk_dev, pipe, core::ptr::null());
            VrooomDriver::destroy_device(vk_dev, core::ptr::null());
        }
    }

    unsafe {
        VrooomDriver::destroy_instance(inst, core::ptr::null());
    }
}
