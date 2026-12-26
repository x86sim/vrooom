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

// End-to-end test for VROOOM const-generic ROP accessors, sRGB LUTs,
// all 16 VkLogicOp modes, blend modes + vkCmdSetBlendConstants,
// Depth/Stencil wave accessors (D24S8/D32F/D16 + Stencil), and
// const-generic Storage Image / Storage Texel Buffer accessors.
//
// Linked against the real Khronos Vulkan Loader (libvulkan.so.1).
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define VK_CHECK(call)                                                         \
    do {                                                                       \
        VkResult _res = (call);                                                \
        if (_res != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s returned %d\n", #call, _res);            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_EQ(actual, expected, label)                                      \
    do {                                                                       \
        uint32_t _a = (uint32_t)(actual), _e = (uint32_t)(expected);           \
        if (_a != _e) {                                                        \
            fprintf(stderr, "FAIL [%s]: got %u (0x%X), expected %u (0x%X)\n",  \
                    (label), _a, _a, _e, _e);                                  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_NEAR_U8(actual, expected, tol, label)                            \
    do {                                                                       \
        int _a = (int)(actual), _e = (int)(expected);                          \
        if (abs(_a - _e) > (int)(tol)) {                                       \
            fprintf(stderr, "FAIL [%s]: got %d, expected %d (tol %d)\n",       \
                    (label), _a, _e, (int)(tol));                              \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_NEAR_F(actual, expected, eps, label)                             \
    do {                                                                       \
        float _a = (actual), _e = (expected);                                  \
        if (fabsf(_a - _e) > (eps)) {                                          \
            fprintf(stderr, "FAIL [%s]: got %f, expected %f (eps %f)\n",       \
                    (label), _a, _e, (eps));                                   \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint32_t* read_spv(const char* path, size_t* out_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(sz > 0 && (sz % 4) == 0);
    uint32_t* buf = (uint32_t*)malloc((size_t)sz);
    assert(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static VkShaderModule load_shader(VkDevice dev, const char* path) {
    size_t sz = 0;
    uint32_t* code = read_spv(path, &sz);
    VkShaderModuleCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sz,
        .pCode = code,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    assert(vkCreateShaderModule(dev, &ci, NULL, &sm) == VK_SUCCESS);
    free(code);
    return sm;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0 && mant == 0) {
        bits = sign;
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static uint16_t f32_to_f16(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp < -14) return sign;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (((uint16_t)(exp + 15)) << 10) | (uint16_t)(mant >> 13));
}

static uint8_t linear_to_srgb_ref(float v) {
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    float s = (v <= 0.0031308f) ? (v * 12.92f) : (1.055f * powf(v, 1.0f / 2.4f) - 0.055f);
    int q = (int)(s * 255.0f + 0.5f);
    if (q < 0) q = 0;
    if (q > 255) q = 255;
    return (uint8_t)q;
}

static uint32_t eval_logic_op_ref(VkLogicOp op, uint32_t s, uint32_t d) {
    switch (op) {
        case VK_LOGIC_OP_CLEAR: return 0u;
        case VK_LOGIC_OP_AND: return s & d;
        case VK_LOGIC_OP_AND_REVERSE: return s & ~d;
        case VK_LOGIC_OP_COPY: return s;
        case VK_LOGIC_OP_AND_INVERTED: return ~s & d;
        case VK_LOGIC_OP_NO_OP: return d;
        case VK_LOGIC_OP_XOR: return s ^ d;
        case VK_LOGIC_OP_OR: return s | d;
        case VK_LOGIC_OP_NOR: return ~(s | d);
        case VK_LOGIC_OP_EQUIVALENT: return ~(s ^ d);
        case VK_LOGIC_OP_INVERT: return ~d;
        case VK_LOGIC_OP_OR_REVERSE: return s | ~d;
        case VK_LOGIC_OP_COPY_INVERTED: return ~s;
        case VK_LOGIC_OP_OR_INVERTED: return ~s | d;
        case VK_LOGIC_OP_NAND: return ~(s & d);
        case VK_LOGIC_OP_SET: return 0xFFFFFFFFu;
        default: return s;
    }
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void* mapped;
} BufAlloc;

static BufAlloc create_buf(VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage) {
    BufAlloc b = {0};
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    assert(vkCreateBuffer(dev, &bci, NULL, &b.buf) == VK_SUCCESS);
    VkMemoryRequirements req = {0};
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    assert(vkAllocateMemory(dev, &mai, NULL, &b.mem) == VK_SUCCESS);
    assert(vkBindBufferMemory(dev, b.buf, b.mem, 0) == VK_SUCCESS);
    assert(vkMapMemory(dev, b.mem, 0, size, 0, &b.mapped) == VK_SUCCESS);
    memset(b.mapped, 0, (size_t)size);
    return b;
}

static void destroy_buf(VkDevice dev, BufAlloc* b) {
    vkUnmapMemory(dev, b->mem);
    vkDestroyBuffer(dev, b->buf, NULL);
    vkFreeMemory(dev, b->mem, NULL);
}

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
} ImgAlloc;

static ImgAlloc create_img2d(VkDevice dev, uint32_t w, uint32_t h, VkFormat fmt,
                             VkImageUsageFlags usage, VkImageAspectFlags aspect) {
    ImgAlloc im = {0};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    assert(vkCreateImage(dev, &ici, NULL, &im.img) == VK_SUCCESS);
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(dev, im.img, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    assert(vkAllocateMemory(dev, &mai, NULL, &im.mem) == VK_SUCCESS);
    assert(vkBindImageMemory(dev, im.img, im.mem, 0) == VK_SUCCESS);
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = im.img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    assert(vkCreateImageView(dev, &vci, NULL, &im.view) == VK_SUCCESS);
    return im;
}

static void destroy_img(VkDevice dev, ImgAlloc* im) {
    vkDestroyImageView(dev, im->view, NULL);
    vkDestroyImage(dev, im->img, NULL);
    vkFreeMemory(dev, im->mem, NULL);
}

static void copy_img_to_buf(VkCommandBuffer cb, VkImage img, VkBuffer buf, uint32_t w, uint32_t h) {
    VkBufferImageCopy region = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { w, h, 1 },
    };
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);
}

static void copy_buf_to_img(VkCommandBuffer cb, VkBuffer buf, VkImage img, uint32_t w, uint32_t h) {
    VkBufferImageCopy region = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { w, h, 1 },
    };
    vkCmdCopyBufferToImage(cb, buf, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

static void submit_and_wait(VkQueue q, VkCommandBuffer cb) {
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    assert(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
    assert(vkQueueWaitIdle(q) == VK_SUCCESS);
}

typedef struct {
    float c0[4];
    float c1[4];
    float c2[4];
    float z;
} PushColor;

static VkPipeline make_gfx_pipe(
    VkDevice dev,
    VkPipelineLayout layout,
    VkRenderPass rp,
    VkShaderModule vs,
    VkShaderModule fs,
    uint32_t width,
    uint32_t height,
    uint32_t att_count,
    const VkPipelineColorBlendAttachmentState* atts,
    VkBool32 logic_op_enable,
    VkLogicOp logic_op,
    const float blend_constants[4],
    VkBool32 dyn_blend_constants,
    const VkPipelineDepthStencilStateCreateInfo* ds_opt
) {
    VkPipelineShaderStageCreateInfo stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fs,
            .pName = "main",
        },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
    VkRect2D sc = { {0, 0}, {width, height} };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &vp,
        .scissorCount = 1,
        .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .logicOpEnable = logic_op_enable,
        .logicOp = logic_op,
        .attachmentCount = att_count,
        .pAttachments = atts,
    };
    if (blend_constants) {
        memcpy(cbs.blendConstants, blend_constants, 16);
    }
    VkDynamicState dyn_states[1] = { VK_DYNAMIC_STATE_BLEND_CONSTANTS };
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = dyn_blend_constants ? 1u : 0u,
        .pDynamicStates = dyn_states,
    };
    VkGraphicsPipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = ds_opt,
        .pColorBlendState = &cbs,
        .pDynamicState = dyn_blend_constants ? &dyn : NULL,
        .layout = layout,
        .renderPass = rp,
        .subpass = 0,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    assert(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe) == VK_SUCCESS);
    return pipe;
}

int main(int argc, char** argv) {
    const char* spv_dir = argc > 1 ? argv[1] : getenv("VROOOM_SPV_DIR");
    if (!spv_dir || !spv_dir[0]) spv_dir = "/tmp";
    const uint32_t W = 16, H = 16;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "rop_accessors_smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t phys_cnt = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &phys_cnt, &phys));

    VkPhysicalDeviceFeatures feats = {0};
    vkGetPhysicalDeviceFeatures(phys, &feats);
    CHECK_EQ(feats.logicOp, VK_TRUE, "features.logicOp");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceFeatures enable_feats = { .logicOp = VK_TRUE, .independentBlend = VK_TRUE };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .pEnabledFeatures = &enable_feats,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    char spv_path[512];
    snprintf(spv_path, sizeof(spv_path), "%s/rop_test.vert.spv", spv_dir);
    VkShaderModule vs_mod = load_shader(dev, spv_path);
    snprintf(spv_path, sizeof(spv_path), "%s/rop_test.frag.spv", spv_dir);
    VkShaderModule fs_mod = load_shader(dev, spv_path);
    snprintf(spv_path, sizeof(spv_path), "%s/rop_uint.frag.spv", spv_dir);
    VkShaderModule fs_uint_mod = load_shader(dev, spv_path);
    snprintf(spv_path, sizeof(spv_path), "%s/storage_accessor.comp.spv", spv_dir);
    VkShaderModule cs_mod = load_shader(dev, spv_path);

    VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PushColor),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc_range,
    };
    VkPipelineLayout gfx_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &gfx_layout));

    // =========================================================================
    // TEST 1: All 16 VkLogicOp modes on R8G8B8A8_UNORM + writeMask + blend
    //         mutual exclusion + R16G16B16A16_SFLOAT & B8G8R8A8_SRGB exclusion
    // =========================================================================
    {
        ImgAlloc rt_unorm = create_img2d(dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        ImgAlloc rt_f16 = create_img2d(dev, W, H, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        ImgAlloc rt_srgb = create_img2d(dev, W, H, VK_FORMAT_B8G8R8A8_SRGB,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);

        VkAttachmentDescription descs[3] = {
            {
                .format = VK_FORMAT_R8G8B8A8_UNORM,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            },
            {
                .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            },
            {
                .format = VK_FORMAT_B8G8R8A8_SRGB,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            },
        };
        VkAttachmentReference refs[3] = {
            { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
            { 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
            { 2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        };
        VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 3,
            .pColorAttachments = refs,
        };
        VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 3,
            .pAttachments = descs,
            .subpassCount = 1,
            .pSubpasses = &sub,
        };
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));

        VkImageView views[3] = { rt_unorm.view, rt_f16.view, rt_srgb.view };
        VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = rp,
            .attachmentCount = 3,
            .pAttachments = views,
            .width = W,
            .height = H,
            .layers = 1,
        };
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));

        BufAlloc rb_unorm = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        BufAlloc rb_f16 = create_buf(dev, W * H * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        BufAlloc rb_srgb = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        const uint8_t dst_b[4] = { 0x5Au, 0xA5u, 0x3Cu, 0xF0u };
        const uint8_t src_b[4] = { 0xF0u, 0x0Fu, 0xCCu, 0x55u };

        // Deliberately enable blending alongside logicOp to prove logicOp wins!
        VkPipelineColorBlendAttachmentState atts[3] = {
            {
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                .colorBlendOp = VK_BLEND_OP_ADD,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                .alphaBlendOp = VK_BLEND_OP_ADD,
                // R|G|B only: Alpha must remain untouched (0xF0)!
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT,
            },
            {
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                .colorBlendOp = VK_BLEND_OP_ADD,
                .colorWriteMask = 0xFu,
            },
            {
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                .colorBlendOp = VK_BLEND_OP_ADD,
                .colorWriteMask = 0xFu,
            },
        };

        for (int op = VK_LOGIC_OP_CLEAR; op <= VK_LOGIC_OP_SET; op++) {
            VkPipeline pipe = make_gfx_pipe(
                dev, gfx_layout, rp, vs_mod, fs_mod, W, H, 3, atts,
                VK_TRUE, (VkLogicOp)op, NULL, VK_FALSE, NULL);

            VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            VK_CHECK(vkResetCommandBuffer(cb, 0));
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));

            VkClearValue clears[3] = {
                { .color = { .float32 = { dst_b[0] / 255.0f, dst_b[1] / 255.0f, dst_b[2] / 255.0f, dst_b[3] / 255.0f } } },
                { .color = { .float32 = { 0.1f, 0.2f, 0.3f, 0.4f } } },
                { .color = { .float32 = { 0.1f, 0.2f, 0.3f, 0.4f } } },
            };
            VkRenderPassBeginInfo rpbi = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = rp,
                .framebuffer = fb,
                .renderArea = { {0, 0}, {W, H} },
                .clearValueCount = 3,
                .pClearValues = clears,
            };
            vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

            PushColor pc = {
                .c0 = { src_b[0] / 255.0f, src_b[1] / 255.0f, src_b[2] / 255.0f, src_b[3] / 255.0f },
                .c1 = { 1.5f, -0.75f, 0.25f, 0.5f },
                .c2 = { 0.5f, 0.25f, 0.1f, 0.75f },
                .z = 0.5f,
            };
            vkCmdPushConstants(cb, gfx_layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(pc), &pc);
            vkCmdDraw(cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(cb);

            copy_img_to_buf(cb, rt_unorm.img, rb_unorm.buf, W, H);
            copy_img_to_buf(cb, rt_f16.img, rb_f16.buf, W, H);
            copy_img_to_buf(cb, rt_srgb.img, rb_srgb.buf, W, H);
            VK_CHECK(vkEndCommandBuffer(cb));
            submit_and_wait(queue, cb);

            // Check center pixel (7, 7) on all 3 targets
            const size_t px_idx = 7 * W + 7;
            const uint8_t* p0 = ((const uint8_t*)rb_unorm.mapped) + px_idx * 4;
            for (int c = 0; c < 3; c++) {
                uint8_t exp_c = (uint8_t)(eval_logic_op_ref((VkLogicOp)op, src_b[c], dst_b[c]) & 0xFFu);
                CHECK_EQ(p0[c], exp_c, "logicOp R8G8B8A8_UNORM RGB");
            }
            CHECK_EQ(p0[3], dst_b[3], "logicOp R8G8B8A8_UNORM alpha masked");

            // Float RT ignores logicOp & blending (direct unblended write)
            const uint16_t* p1 = ((const uint16_t*)rb_f16.mapped) + px_idx * 4;
            CHECK_NEAR_F(f16_to_f32(p1[0]), 1.5f, 0.01f, "logicOp float exclusion R");
            CHECK_NEAR_F(f16_to_f32(p1[1]), -0.75f, 0.01f, "logicOp float exclusion G");
            CHECK_NEAR_F(f16_to_f32(p1[2]), 0.25f, 0.01f, "logicOp float exclusion B");
            CHECK_NEAR_F(f16_to_f32(p1[3]), 0.5f, 0.01f, "logicOp float exclusion A");

            // sRGB BGRA RT ignores logicOp & blending (direct unblended sRGB write)
            const uint8_t* p2 = ((const uint8_t*)rb_srgb.mapped) + px_idx * 4;
            CHECK_NEAR_U8(p2[0], linear_to_srgb_ref(0.1f), 1, "logicOp sRGB exclusion B");
            CHECK_NEAR_U8(p2[1], linear_to_srgb_ref(0.25f), 1, "logicOp sRGB exclusion G");
            CHECK_NEAR_U8(p2[2], linear_to_srgb_ref(0.5f), 1, "logicOp sRGB exclusion R");
            CHECK_NEAR_U8(p2[3], (uint8_t)(0.75f * 255.0f + 0.5f), 1, "logicOp sRGB exclusion A");

            vkDestroyPipeline(dev, pipe, NULL);
        }

        destroy_buf(dev, &rb_unorm);
        destroy_buf(dev, &rb_f16);
        destroy_buf(dev, &rb_srgb);
        vkDestroyFramebuffer(dev, fb, NULL);
        vkDestroyRenderPass(dev, rp, NULL);
        destroy_img(dev, &rt_unorm);
        destroy_img(dev, &rt_f16);
        destroy_img(dev, &rt_srgb);
        printf("  [PASS] Test 1: All 16 VkLogicOp modes + writeMask + blend/float/sRGB exclusion\n");
    }

    // =========================================================================
    // TEST 2: VkLogicOp on R32_UINT integer attachment
    // =========================================================================
    {
        ImgAlloc rt_u32 = create_img2d(dev, W, H, VK_FORMAT_R32_UINT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        VkAttachmentDescription desc = {
            .format = VK_FORMAT_R32_UINT,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        VkAttachmentReference ref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &ref,
        };
        VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &desc,
            .subpassCount = 1,
            .pSubpasses = &sub,
        };
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));
        VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = rp,
            .attachmentCount = 1,
            .pAttachments = &rt_u32.view,
            .width = W,
            .height = H,
            .layers = 1,
        };
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));
        BufAlloc rb = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        const VkLogicOp test_ops[3] = { VK_LOGIC_OP_XOR, VK_LOGIC_OP_NAND, VK_LOGIC_OP_AND_INVERTED };
        const uint32_t d_val = 0xDEADBEEFu;
        const uint32_t s_val = 0x0F0F55AAu;
        VkPipelineColorBlendAttachmentState att = { .colorWriteMask = 0xFu };

        for (int i = 0; i < 3; i++) {
            VkPipeline pipe = make_gfx_pipe(
                dev, gfx_layout, rp, vs_mod, fs_uint_mod, W, H, 1, &att,
                VK_TRUE, test_ops[i], NULL, VK_FALSE, NULL);
            VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            VK_CHECK(vkResetCommandBuffer(cb, 0));
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            VkClearValue clr = { .color = { .uint32 = { d_val, 0u, 0u, 0u } } };
            VkRenderPassBeginInfo rpbi = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = rp,
                .framebuffer = fb,
                .renderArea = { {0, 0}, {W, H} },
                .clearValueCount = 1,
                .pClearValues = &clr,
            };
            vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            PushColor pc = { .z = 0.5f };
            uint32_t u4[4] = { s_val, 0u, 0u, 1u };
            memcpy(pc.c0, u4, 16);
            vkCmdPushConstants(cb, gfx_layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(pc), &pc);
            vkCmdDraw(cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(cb);
            copy_img_to_buf(cb, rt_u32.img, rb.buf, W, H);
            VK_CHECK(vkEndCommandBuffer(cb));
            submit_and_wait(queue, cb);

            const uint32_t* out = (const uint32_t*)rb.mapped;
            CHECK_EQ(out[7 * W + 7], eval_logic_op_ref(test_ops[i], s_val, d_val), "R32_UINT logicOp");
            vkDestroyPipeline(dev, pipe, NULL);
        }

        destroy_buf(dev, &rb);
        vkDestroyFramebuffer(dev, fb, NULL);
        vkDestroyRenderPass(dev, rp, NULL);
        destroy_img(dev, &rt_u32);
        printf("  [PASS] Test 2: VkLogicOp (XOR/NAND/AND_INVERTED) on R32_UINT\n");
    }

    // =========================================================================
    // TEST 3: All Color RT Blend Modes (OpaqueFullMask, OpaqueMasked,
    //         AlphaOver, PremulAlphaOver, Additive, Static & Dynamic
    //         blendConstants, SRC_ALPHA_SATURATE, MIN, MAX)
    // =========================================================================
    {
        ImgAlloc rt = create_img2d(dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        VkAttachmentDescription desc = {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        VkAttachmentReference ref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &ref,
        };
        VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &desc,
            .subpassCount = 1,
            .pSubpasses = &sub,
        };
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));
        VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = rp,
            .attachmentCount = 1,
            .pAttachments = &rt.view,
            .width = W,
            .height = H,
            .layers = 1,
        };
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));
        BufAlloc rb = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        typedef struct {
            const char* name;
            VkPipelineColorBlendAttachmentState att;
            float static_bc[4];
            VkBool32 dyn_bc;
            float set_bc[4];
            float dst[4];
            float src[4];
            float exp[4];
        } BlendCase;

        const BlendCase cases[] = {
            {
                "OpaqueFullMask",
                { .blendEnable = VK_FALSE, .colorWriteMask = 0xFu },
                {0}, VK_FALSE, {0},
                { 0.1f, 0.2f, 0.3f, 0.4f },
                { 0.8f, 0.6f, 0.4f, 0.9f },
                { 0.8f, 0.6f, 0.4f, 0.9f },
            },
            {
                "OpaqueMasked_RB",
                { .blendEnable = VK_FALSE, .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_B_BIT },
                {0}, VK_FALSE, {0},
                { 0.1f, 0.2f, 0.3f, 0.4f },
                { 0.8f, 0.6f, 0.9f, 0.7f },
                { 0.8f, 0.2f, 0.9f, 0.4f },
            },
            {
                "AlphaOver",
                {
                    .blendEnable = VK_TRUE,
                    .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
                    .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    .colorBlendOp = VK_BLEND_OP_ADD,
                    .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                    .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    .alphaBlendOp = VK_BLEND_OP_ADD,
                    .colorWriteMask = 0xFu,
                },
                {0}, VK_FALSE, {0},
                { 0.2f, 0.4f, 0.8f, 0.6f },
                { 0.8f, 0.2f, 0.0f, 0.5f },
                // RGB = 0.5*src + 0.5*dst, A = 0.5 + 0.5*0.6 = 0.8
                { 0.5f, 0.3f, 0.4f, 0.8f },
            },
            {
                "PremulAlphaOver",
                {
                    .blendEnable = VK_TRUE,
                    .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
                    .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    .colorBlendOp = VK_BLEND_OP_ADD,
                    .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                    .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    .alphaBlendOp = VK_BLEND_OP_ADD,
                    .colorWriteMask = 0xFu,
                },
                {0}, VK_FALSE, {0},
                { 0.4f, 0.6f, 0.8f, 1.0f },
                { 0.3f, 0.2f, 0.1f, 0.5f },
                { 0.5f, 0.5f, 0.5f, 1.0f },
            },
            {
                "Additive",
                {
                    .blendEnable = VK_TRUE,
                    .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
                    .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
                    .colorBlendOp = VK_BLEND_OP_ADD,
                    .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                    .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                    .alphaBlendOp = VK_BLEND_OP_ADD,
                    .colorWriteMask = 0xFu,
                },
                {0}, VK_FALSE, {0},
                { 0.2f, 0.3f, 0.4f, 0.5f },
                { 0.5f, 0.4f, 0.3f, 0.2f },
                { 0.7f, 0.7f, 0.7f, 0.7f },
            },
            {
                "StaticBlendConstants",
                {
                    .blendEnable = VK_TRUE,
                    .srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR,
                    .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
                    .colorBlendOp = VK_BLEND_OP_ADD,
                    .srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA,
                    .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
                    .alphaBlendOp = VK_BLEND_OP_ADD,
                    .colorWriteMask = 0xFu,
                },
                { 0.25f, 0.5f, 0.75f, 0.5f }, VK_FALSE, {0},
                { 0.0f, 0.2f, 0.4f, 0.2f },
                { 0.8f, 0.6f, 0.8f, 0.8f },
                { 0.2f, 0.4f, 0.7f, 0.5f },
            },
            {
                "DynamicBlendConstants",
                {
                    .blendEnable = VK_TRUE,
                    .srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR,
                    .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
                    .colorBlendOp = VK_BLEND_OP_ADD,
                    .srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA,
                    .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
                    .alphaBlendOp = VK_BLEND_OP_ADD,
                    .colorWriteMask = 0xFu,
                },
                { 0.0f, 0.0f, 0.0f, 0.0f }, VK_TRUE, { 0.75f, 0.25f, 0.5f, 0.25f },
                { 0.2f, 0.8f, 0.2f, 0.8f },
                { 1.0f, 0.0f, 0.6f, 0.0f },
                { 0.8f, 0.6f, 0.4f, 0.6f },
            },
            {
                "SrcAlphaSaturate",
                {
                    .blendEnable = VK_TRUE,
                    .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
                    .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
                    .colorBlendOp = VK_BLEND_OP_ADD,
                    .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                    .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                    .alphaBlendOp = VK_BLEND_OP_ADD,
                    .colorWriteMask = 0xFu,
                },
                {0}, VK_FALSE, {0},
                // f = min(src.a=0.8, 1 - dst.a=0.3) = 0.3
                { 0.2f, 0.1f, 0.4f, 0.7f },
                { 1.0f, 0.5f, 0.5f, 0.8f },
                { 0.5f, 0.25f, 0.55f, 0.8f },
            },
            {
                "BlendOpMin_IgnoresFactors",
                {
                    .blendEnable = VK_TRUE,
                    .srcColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                    .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
                    .colorBlendOp = VK_BLEND_OP_MIN,
                    .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                    .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
                    .alphaBlendOp = VK_BLEND_OP_MAX,
                    .colorWriteMask = 0xFu,
                },
                {0}, VK_FALSE, {0},
                { 0.2f, 0.8f, 0.5f, 0.3f },
                { 0.7f, 0.3f, 0.5f, 0.9f },
                { 0.2f, 0.3f, 0.5f, 0.9f },
            },
        };

        const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
        for (size_t i = 0; i < n_cases; i++) {
            const BlendCase* c = &cases[i];
            VkPipeline pipe = make_gfx_pipe(
                dev, gfx_layout, rp, vs_mod, fs_mod, W, H, 1, &c->att,
                VK_FALSE, VK_LOGIC_OP_COPY, c->static_bc, c->dyn_bc, NULL);

            VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            VK_CHECK(vkResetCommandBuffer(cb, 0));
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            VkClearValue clr = { .color = { .float32 = { c->dst[0], c->dst[1], c->dst[2], c->dst[3] } } };
            VkRenderPassBeginInfo rpbi = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = rp,
                .framebuffer = fb,
                .renderArea = { {0, 0}, {W, H} },
                .clearValueCount = 1,
                .pClearValues = &clr,
            };
            vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            if (c->dyn_bc) {
                vkCmdSetBlendConstants(cb, c->set_bc);
            }
            PushColor pc = {
                .c0 = { c->src[0], c->src[1], c->src[2], c->src[3] },
                .z = 0.5f,
            };
            vkCmdPushConstants(cb, gfx_layout,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0, sizeof(pc), &pc);
            vkCmdDraw(cb, 3, 1, 0, 0);
            vkCmdEndRenderPass(cb);
            copy_img_to_buf(cb, rt.img, rb.buf, W, H);
            VK_CHECK(vkEndCommandBuffer(cb));
            submit_and_wait(queue, cb);

            const uint8_t* px = ((const uint8_t*)rb.mapped) + (7 * W + 7) * 4;
            for (int ch = 0; ch < 4; ch++) {
                uint8_t exp_u8 = (uint8_t)(c->exp[ch] * 255.0f + 0.5f);
                CHECK_NEAR_U8(px[ch], exp_u8, 2, c->name);
            }
            vkDestroyPipeline(dev, pipe, NULL);
        }

        destroy_buf(dev, &rb);
        vkDestroyFramebuffer(dev, fb, NULL);
        vkDestroyRenderPass(dev, rp, NULL);
        destroy_img(dev, &rt);
        printf("  [PASS] Test 3: All 9 Color RT blend modes + static/dynamic vkCmdSetBlendConstants\n");
    }

    // =========================================================================
    // TEST 4: B8G8R8A8_SRGB linear-space AlphaOver blend via L1 sRGB LUTs
    // =========================================================================
    {
        ImgAlloc rt_srgb = create_img2d(dev, W, H, VK_FORMAT_B8G8R8A8_SRGB,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        VkAttachmentDescription desc = {
            .format = VK_FORMAT_B8G8R8A8_SRGB,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        VkAttachmentReference ref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1,
            .pColorAttachments = &ref,
        };
        VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &desc,
            .subpassCount = 1,
            .pSubpasses = &sub,
        };
        VkRenderPass rp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));
        VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = rp,
            .attachmentCount = 1,
            .pAttachments = &rt_srgb.view,
            .width = W,
            .height = H,
            .layers = 1,
        };
        VkFramebuffer fb = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));
        BufAlloc rb = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        VkPipelineColorBlendAttachmentState att = {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = 0xFu,
        };
        VkPipeline pipe = make_gfx_pipe(
            dev, gfx_layout, rp, vs_mod, fs_mod, W, H, 1, &att,
            VK_FALSE, VK_LOGIC_OP_COPY, NULL, VK_FALSE, NULL);

        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        VkClearValue clr = { .color = { .float32 = { 0.5f, 0.25f, 0.1f, 1.0f } } };
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp,
            .framebuffer = fb,
            .renderArea = { {0, 0}, {W, H} },
            .clearValueCount = 1,
            .pClearValues = &clr,
        };
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        PushColor pc = { .c0 = { 1.0f, 0.0f, 0.5f, 0.5f }, .z = 0.5f };
        vkCmdPushConstants(cb, gfx_layout,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(pc), &pc);
        vkCmdDraw(cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(cb);
        copy_img_to_buf(cb, rt_srgb.img, rb.buf, W, H);
        VK_CHECK(vkEndCommandBuffer(cb));
        submit_and_wait(queue, cb);

        // Linear blend: R = 0.5*1.0 + 0.5*0.5 = 0.75, G = 0.125, B = 0.30, A = 1.0
        const uint8_t* px = ((const uint8_t*)rb.mapped) + (7 * W + 7) * 4;
        CHECK_NEAR_U8(px[0], linear_to_srgb_ref(0.30f), 2, "B8G8R8A8_SRGB blend B");
        CHECK_NEAR_U8(px[1], linear_to_srgb_ref(0.125f), 2, "B8G8R8A8_SRGB blend G");
        CHECK_NEAR_U8(px[2], linear_to_srgb_ref(0.75f), 2, "B8G8R8A8_SRGB blend R");
        CHECK_EQ(px[3], 255u, "B8G8R8A8_SRGB blend A");

        vkDestroyPipeline(dev, pipe, NULL);
        destroy_buf(dev, &rb);
        vkDestroyFramebuffer(dev, fb, NULL);
        vkDestroyRenderPass(dev, rp, NULL);
        destroy_img(dev, &rt_srgb);
        printf("  [PASS] Test 4: B8G8R8A8_SRGB linear-space blend via L1 sRGB LUTs\n");
    }

    // =========================================================================
    // TEST 5: Const-generic Depth & Stencil wave accessors (D24S8, D32F, D16)
    // =========================================================================
    {
        const VkFormat ds_fmts[3] = {
            VK_FORMAT_D24_UNORM_S8_UINT,
            VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_D16_UNORM,
        };
        for (int f = 0; f < 3; f++) {
            const VkFormat dfmt = ds_fmts[f];
            const VkImageAspectFlags dasp = (dfmt == VK_FORMAT_D24_UNORM_S8_UINT)
                ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                : VK_IMAGE_ASPECT_DEPTH_BIT;
            ImgAlloc rt = create_img2d(dev, W, H, VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
            ImgAlloc ds = create_img2d(dev, W, H, dfmt,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, dasp);

            VkAttachmentDescription descs[2] = {
                {
                    .format = VK_FORMAT_R8G8B8A8_UNORM,
                    .samples = VK_SAMPLE_COUNT_1_BIT,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                },
                {
                    .format = dfmt,
                    .samples = VK_SAMPLE_COUNT_1_BIT,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                },
            };
            VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
            VkAttachmentReference dref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
            VkSubpassDescription sub = {
                .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                .colorAttachmentCount = 1,
                .pColorAttachments = &cref,
                .pDepthStencilAttachment = &dref,
            };
            VkRenderPassCreateInfo rpci = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                .attachmentCount = 2,
                .pAttachments = descs,
                .subpassCount = 1,
                .pSubpasses = &sub,
            };
            VkRenderPass rp = VK_NULL_HANDLE;
            VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));
            VkImageView views[2] = { rt.view, ds.view };
            VkFramebufferCreateInfo fbci = {
                .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                .renderPass = rp,
                .attachmentCount = 2,
                .pAttachments = views,
                .width = W,
                .height = H,
                .layers = 1,
            };
            VkFramebuffer fb = VK_NULL_HANDLE;
            VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));
            BufAlloc rb = create_buf(dev, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

            VkPipelineColorBlendAttachmentState att = { .colorWriteMask = 0xFu };

            // Pipe A: Depth LESS + write=TRUE (writes z=0.5, green)
            VkPipelineDepthStencilStateCreateInfo ds_less_w = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = VK_TRUE,
                .depthWriteEnable = VK_TRUE,
                .depthCompareOp = VK_COMPARE_OP_LESS,
            };
            VkPipeline p_less_w = make_gfx_pipe(dev, gfx_layout, rp, vs_mod, fs_mod, W, H, 1, &att,
                VK_FALSE, VK_LOGIC_OP_COPY, NULL, VK_FALSE, &ds_less_w);

            // Pipe B: Depth LESS + write=FALSE (draws z=0.25 blue, must NOT overwrite depth=0.5!)
            VkPipelineDepthStencilStateCreateInfo ds_less_now = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = VK_TRUE,
                .depthWriteEnable = VK_FALSE,
                .depthCompareOp = VK_COMPARE_OP_LESS,
            };
            VkPipeline p_less_now = make_gfx_pipe(dev, gfx_layout, rp, vs_mod, fs_mod, W, H, 1, &att,
                VK_FALSE, VK_LOGIC_OP_COPY, NULL, VK_FALSE, &ds_less_now);

            // Pipe C: Depth LESS + write=TRUE (draws z=0.40 yellow; passes ONLY if Pipe B didn't write 0.25!)
            // And then Pipe D: draws z=0.60 red (must be rejected against 0.40!).

            // Optional stencil pipelines when format has stencil (D24S8)
            VkPipeline p_st_write = VK_NULL_HANDLE;
            VkPipeline p_st_eq_pass = VK_NULL_HANDLE;
            VkPipeline p_st_eq_fail = VK_NULL_HANDLE;
            if (dfmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                VkStencilOpState st_rep = {
                    .failOp = VK_STENCIL_OP_KEEP,
                    .passOp = VK_STENCIL_OP_REPLACE,
                    .depthFailOp = VK_STENCIL_OP_KEEP,
                    .compareOp = VK_COMPARE_OP_ALWAYS,
                    .compareMask = 0xFF,
                    .writeMask = 0xFF,
                    .reference = 0x37,
                };
                VkPipelineDepthStencilStateCreateInfo ds_sw = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                    .depthTestEnable = VK_TRUE,
                    .depthWriteEnable = VK_FALSE,
                    .depthCompareOp = VK_COMPARE_OP_ALWAYS,
                    .stencilTestEnable = VK_TRUE,
                    .front = st_rep,
                    .back = st_rep,
                };
                p_st_write = make_gfx_pipe(dev, gfx_layout, rp, vs_mod, fs_mod, W, H, 1, &att,
                    VK_FALSE, VK_LOGIC_OP_COPY, NULL, VK_FALSE, &ds_sw);

                VkStencilOpState st_eq_ok = st_rep;
                st_eq_ok.passOp = VK_STENCIL_OP_KEEP;
                st_eq_ok.compareOp = VK_COMPARE_OP_EQUAL;
                st_eq_ok.reference = 0x37;
                ds_sw.front = st_eq_ok;
                ds_sw.back = st_eq_ok;
                p_st_eq_pass = make_gfx_pipe(dev, gfx_layout, rp, vs_mod, fs_mod, W, H, 1, &att,
                    VK_FALSE, VK_LOGIC_OP_COPY, NULL, VK_FALSE, &ds_sw);

                VkStencilOpState st_eq_no = st_eq_ok;
                st_eq_no.reference = 0x12;
                ds_sw.front = st_eq_no;
                ds_sw.back = st_eq_no;
                p_st_eq_fail = make_gfx_pipe(dev, gfx_layout, rp, vs_mod, fs_mod, W, H, 1, &att,
                    VK_FALSE, VK_LOGIC_OP_COPY, NULL, VK_FALSE, &ds_sw);
            }

            VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            VK_CHECK(vkResetCommandBuffer(cb, 0));
            VK_CHECK(vkBeginCommandBuffer(cb, &bi));
            VkClearValue clears[2] = {
                { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } },
                { .depthStencil = { .depth = 1.0f, .stencil = 0u } },
            };
            VkRenderPassBeginInfo rpbi = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = rp,
                .framebuffer = fb,
                .renderArea = { {0, 0}, {W, H} },
                .clearValueCount = 2,
                .pClearValues = clears,
            };
            vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

            // 1) Draw z=0.50 green (passes < 1.0, writes 0.50)
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_less_w);
            PushColor pc = { .c0 = { 0.0f, 1.0f, 0.0f, 1.0f }, .z = 0.50f };
            vkCmdPushConstants(cb, gfx_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDraw(cb, 3, 1, 0, 0);

            // 2) Draw z=0.25 blue with depthWrite=FALSE (passes < 0.50, leaves Z at 0.50!)
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_less_now);
            pc = (PushColor){ .c0 = { 0.0f, 0.0f, 1.0f, 1.0f }, .z = 0.25f };
            vkCmdPushConstants(cb, gfx_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDraw(cb, 3, 1, 0, 0);

            // 3) Draw z=0.40 yellow with depthWrite=TRUE (passes < 0.50! would fail if step 2 wrote 0.25)
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_less_w);
            pc = (PushColor){ .c0 = { 1.0f, 1.0f, 0.0f, 1.0f }, .z = 0.40f };
            vkCmdPushConstants(cb, gfx_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDraw(cb, 3, 1, 0, 0);

            // 4) Draw z=0.60 red (MUST be rejected against 0.40 -> stays yellow!)
            pc = (PushColor){ .c0 = { 1.0f, 0.0f, 0.0f, 1.0f }, .z = 0.60f };
            vkCmdPushConstants(cb, gfx_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDraw(cb, 3, 1, 0, 0);

            if (dfmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                // Write stencil 0x37 (magenta)
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_st_write);
                pc = (PushColor){ .c0 = { 1.0f, 0.0f, 1.0f, 1.0f }, .z = 0.9f };
                vkCmdPushConstants(cb, gfx_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdDraw(cb, 3, 1, 0, 0);

                // Stencil == 0x37 -> passes! (cyan)
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_st_eq_pass);
                pc = (PushColor){ .c0 = { 0.0f, 1.0f, 1.0f, 1.0f }, .z = 0.9f };
                vkCmdPushConstants(cb, gfx_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdDraw(cb, 3, 1, 0, 0);

                // Stencil == 0x12 -> fails! (red must NOT overwrite cyan)
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p_st_eq_fail);
                pc = (PushColor){ .c0 = { 1.0f, 0.0f, 0.0f, 1.0f }, .z = 0.9f };
                vkCmdPushConstants(cb, gfx_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdDraw(cb, 3, 1, 0, 0);
            }

            vkCmdEndRenderPass(cb);
            copy_img_to_buf(cb, rt.img, rb.buf, W, H);
            VK_CHECK(vkEndCommandBuffer(cb));
            submit_and_wait(queue, cb);

            const uint8_t* px = ((const uint8_t*)rb.mapped) + (7 * W + 7) * 4;
            if (dfmt == VK_FORMAT_D24_UNORM_S8_UINT) {
                CHECK_EQ(px[0], 0u, "D24S8 stencil pass R");
                CHECK_EQ(px[1], 255u, "D24S8 stencil pass G");
                CHECK_EQ(px[2], 255u, "D24S8 stencil pass B");
                vkDestroyPipeline(dev, p_st_write, NULL);
                vkDestroyPipeline(dev, p_st_eq_pass, NULL);
                vkDestroyPipeline(dev, p_st_eq_fail, NULL);
            } else {
                // Yellow (255, 255, 0)
                CHECK_EQ(px[0], 255u, "D32F/D16 depth wave R");
                CHECK_EQ(px[1], 255u, "D32F/D16 depth wave G");
                CHECK_EQ(px[2], 0u, "D32F/D16 depth wave B");
            }

            vkDestroyPipeline(dev, p_less_w, NULL);
            vkDestroyPipeline(dev, p_less_now, NULL);
            destroy_buf(dev, &rb);
            vkDestroyFramebuffer(dev, fb, NULL);
            vkDestroyRenderPass(dev, rp, NULL);
            destroy_img(dev, &rt);
            destroy_img(dev, &ds);
        }
        printf("  [PASS] Test 5: Const-generic Depth/Stencil wave accessors (D24S8 + Stencil, D32F, D16)\n");
    }

    // =========================================================================
    // TEST 6: Const-generic Storage Image & Storage Texel Buffer accessors
    // =========================================================================
    {
        const uint32_t SW = 8, SH = 8;
        ImgAlloc im_rgba8 = create_img2d(dev, SW, SH, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        ImgAlloc im_rgba16f = create_img2d(dev, SW, SH, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        ImgAlloc im_rgba32f = create_img2d(dev, SW, SH, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        ImgAlloc im_r32ui = create_img2d(dev, SW, SH, VK_FORMAT_R32_UINT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);

        BufAlloc st_rgba8 = create_buf(dev, SW * SH * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        BufAlloc st_rgba16f = create_buf(dev, SW * SH * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        BufAlloc st_rgba32f = create_buf(dev, SW * SH * 16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        BufAlloc st_r32ui = create_buf(dev, SW * SH * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        BufAlloc texel_buf = create_buf(dev, SW * SH * 16, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT);

        VkBufferViewCreateInfo bvci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .buffer = texel_buf.buf,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .offset = 0,
            .range = VK_WHOLE_SIZE,
        };
        VkBufferView texel_view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateBufferView(dev, &bvci, NULL, &texel_view));

        uint8_t* p8 = (uint8_t*)st_rgba8.mapped;
        uint16_t* p16 = (uint16_t*)st_rgba16f.mapped;
        float* p32 = (float*)st_rgba32f.mapped;
        uint32_t* pu = (uint32_t*)st_r32ui.mapped;
        float* ptb = (float*)texel_buf.mapped;
        for (uint32_t i = 0; i < SW * SH; i++) {
            p8[i * 4 + 0] = 51u;  // 0.2 -> 0.8 (204)
            p8[i * 4 + 1] = 204u; // 0.8 -> 0.4 (102)
            p8[i * 4 + 2] = 64u;  // ~0.25 -> ~0.50 (128)
            p8[i * 4 + 3] = 255u;

            p16[i * 4 + 0] = f32_to_f16(1.5f);  // -> 3.25
            p16[i * 4 + 1] = f32_to_f16(0.75f); // -> -0.25
            p16[i * 4 + 2] = f32_to_f16(4.0f);  // -> 2.0
            p16[i * 4 + 3] = f32_to_f16(1.0f);

            p32[i * 4 + 0] = 10.0f;
            p32[i * 4 + 1] = 20.0f;
            p32[i * 4 + 2] = 1.25f;
            p32[i * 4 + 3] = -5.5f;

            pu[i] = 0x12340000u + i;

            ptb[i * 4 + 0] = 3.0f + (float)i;
            ptb[i * 4 + 1] = 7.0f;
            ptb[i * 4 + 2] = 0.0f;
            ptb[i * 4 + 3] = 0.0f;
        }

        VkDescriptorSetLayoutBinding bindings[5] = {
            { 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
            { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
            { 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
            { 4, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        };
        VkDescriptorSetLayoutCreateInfo dslci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 5,
            .pBindings = bindings,
        };
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

        VkPipelineLayoutCreateInfo cplci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &dsl,
        };
        VkPipelineLayout cs_layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(dev, &cplci, NULL, &cs_layout));

        VkComputePipelineCreateInfo cp_ci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = cs_mod,
                .pName = "main",
            },
            .layout = cs_layout,
        };
        VkPipeline cs_pipe = VK_NULL_HANDLE;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp_ci, NULL, &cs_pipe));

        VkDescriptorPoolSize psizes[2] = {
            { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4 },
            { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1 },
        };
        VkDescriptorPoolCreateInfo dpci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 2,
            .pPoolSizes = psizes,
        };
        VkDescriptorPool dpool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dpool,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl,
        };
        VkDescriptorSet dset = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

        VkDescriptorImageInfo dii[4] = {
            { .imageView = im_rgba8.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
            { .imageView = im_rgba16f.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
            { .imageView = im_rgba32f.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
            { .imageView = im_r32ui.view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
        };
        VkWriteDescriptorSet writes[5] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dii[0] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dii[1] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dii[2] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dii[3] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, .pTexelBufferView = &texel_view },
        };
        vkUpdateDescriptorSets(dev, 5, writes, 0, NULL);

        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
        copy_buf_to_img(cb, st_rgba8.buf, im_rgba8.img, SW, SH);
        copy_buf_to_img(cb, st_rgba16f.buf, im_rgba16f.img, SW, SH);
        copy_buf_to_img(cb, st_rgba32f.buf, im_rgba32f.img, SW, SH);
        copy_buf_to_img(cb, st_r32ui.buf, im_r32ui.img, SW, SH);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_layout, 0, 1, &dset, 0, NULL);
        vkCmdDispatch(cb, 1, 1, 1);

        copy_img_to_buf(cb, im_rgba8.img, st_rgba8.buf, SW, SH);
        copy_img_to_buf(cb, im_rgba16f.img, st_rgba16f.buf, SW, SH);
        copy_img_to_buf(cb, im_rgba32f.img, st_rgba32f.buf, SW, SH);
        copy_img_to_buf(cb, im_r32ui.img, st_r32ui.buf, SW, SH);
        VK_CHECK(vkEndCommandBuffer(cb));
        submit_and_wait(queue, cb);

        for (uint32_t y = 0; y < SH; y++) {
            for (uint32_t x = 0; x < SW; x++) {
                uint32_t idx = y * SW + x;
                CHECK_NEAR_U8(p8[idx * 4 + 0], 204u, 1, "storage rgba8 R");
                CHECK_NEAR_U8(p8[idx * 4 + 1], 102u, 1, "storage rgba8 G");
                CHECK_NEAR_U8(p8[idx * 4 + 2], 128u, 1, "storage rgba8 B");
                CHECK_EQ(p8[idx * 4 + 3], 255u, "storage rgba8 A");

                CHECK_NEAR_F(f16_to_f32(p16[idx * 4 + 0]), 3.25f, 0.01f, "storage rgba16f R");
                CHECK_NEAR_F(f16_to_f32(p16[idx * 4 + 1]), -0.25f, 0.01f, "storage rgba16f G");
                CHECK_NEAR_F(f16_to_f32(p16[idx * 4 + 2]), 2.0f, 0.01f, "storage rgba16f B");
                CHECK_NEAR_F(f16_to_f32(p16[idx * 4 + 3]), 1.0f, 0.01f, "storage rgba16f A");

                CHECK_NEAR_F(p32[idx * 4 + 0], 10.0f + (float)x, 1e-4f, "storage rgba32f R");
                CHECK_NEAR_F(p32[idx * 4 + 1], 20.0f + (float)y, 1e-4f, "storage rgba32f G");
                CHECK_NEAR_F(p32[idx * 4 + 2], 3.75f, 1e-4f, "storage rgba32f B");
                CHECK_NEAR_F(p32[idx * 4 + 3], -5.5f, 1e-4f, "storage rgba32f A");

                uint32_t exp_u = ((0x12340000u + idx) ^ 0xA5A50000u) + idx;
                CHECK_EQ(pu[idx], exp_u, "storage r32ui");

                CHECK_NEAR_F(ptb[idx * 4 + 0], 2.0f * (3.0f + (float)idx), 1e-4f, "storage texelbuf R");
                CHECK_NEAR_F(ptb[idx * 4 + 1], 8.0f, 1e-4f, "storage texelbuf G");
                CHECK_NEAR_F(ptb[idx * 4 + 2], (float)idx, 1e-4f, "storage texelbuf B");
                CHECK_NEAR_F(ptb[idx * 4 + 3], 1.0f, 1e-4f, "storage texelbuf A");
            }
        }

        vkDestroyDescriptorPool(dev, dpool, NULL);
        vkDestroyPipeline(dev, cs_pipe, NULL);
        vkDestroyPipelineLayout(dev, cs_layout, NULL);
        vkDestroyDescriptorSetLayout(dev, dsl, NULL);
        vkDestroyBufferView(dev, texel_view, NULL);
        destroy_buf(dev, &texel_buf);
        destroy_buf(dev, &st_rgba8);
        destroy_buf(dev, &st_rgba16f);
        destroy_buf(dev, &st_rgba32f);
        destroy_buf(dev, &st_r32ui);
        destroy_img(dev, &im_rgba8);
        destroy_img(dev, &im_rgba16f);
        destroy_img(dev, &im_rgba32f);
        destroy_img(dev, &im_r32ui);
        printf("  [PASS] Test 6: Const-generic Storage Image (RGBA8/RGBA16F/RGBA32F/R32UI) & TexelBuffer\n");
    }

    vkDestroyPipelineLayout(dev, gfx_layout, NULL);
    vkDestroyShaderModule(dev, vs_mod, NULL);
    vkDestroyShaderModule(dev, fs_mod, NULL);
    vkDestroyShaderModule(dev, fs_uint_mod, NULL);
    vkDestroyShaderModule(dev, cs_mod, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("ALL ROP ACCESSORS, LOGIC OP, SRGB LUT & STORAGE ACCESSOR TESTS PASSED!\n");
    return 0;
}
