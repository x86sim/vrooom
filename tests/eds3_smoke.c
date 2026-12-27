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

// VK_EXT_extended_dynamic_state3 subset: only depthClampEnable and
// polygonMode are advertised and wired. Dynamic values must override the
// static pipeline state on the next draw, and a fresh command buffer that
// never sets them must fall back to the static state (no stale leak).
#include <stddef.h>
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

#define W 64
#define H 64

typedef struct {
    float x, y;
    float r, g, b;
} Vertex;

static uint32_t* read_spv(const char* path, size_t* out_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V file: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t* buf = (uint32_t*)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed to read SPIR-V file: %s\n", path);
        exit(1);
    }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

typedef struct {
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
} ImageAlloc;

static ImageAlloc create_image_2d(VkDevice dev, VkFormat fmt, VkImageUsageFlags usage,
                                  VkImageAspectFlags aspect) {
    ImageAlloc out = {0};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {W, H, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkMemoryRequirements req = {0};
    if (vkCreateImage(dev, &ici, NULL, &out.image) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateImage\n");
        exit(1);
    }
    vkGetImageMemoryRequirements(dev, out.image, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &out.mem) != VK_SUCCESS ||
        vkBindImageMemory(dev, out.image, out.mem, 0) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: image memory\n");
        exit(1);
    }
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {aspect, 0, 1, 0, 1},
    };
    if (vkCreateImageView(dev, &ivci, NULL, &out.view) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateImageView\n");
        exit(1);
    }
    return out;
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
    VkMemoryRequirements req = {0};
    if (vkCreateBuffer(dev, &bci, NULL, &b.buf) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateBuffer\n");
        exit(1);
    }
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    if (vkAllocateMemory(dev, &mai, NULL, &b.mem) != VK_SUCCESS ||
        vkBindBufferMemory(dev, b.buf, b.mem, 0) != VK_SUCCESS ||
        vkMapMemory(dev, b.mem, 0, size, 0, &b.mapped) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: buffer memory\n");
        exit(1);
    }
    return b;
}

static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer cb;
static VkPipeline pipeline;
static VkPipeline pipeline_static;
static VkPipelineLayout pipe_layout;
static BufAlloc vb;
static BufAlloc readback;
static ImageAlloc color_img;
static ImageAlloc depth_img;
static PFN_vkCmdSetPolygonModeEXT pfn_set_polygon_mode;
static PFN_vkCmdSetDepthClampEnableEXT pfn_set_depth_clamp;

// One cleared draw. set_polygon/set_clamp < 0 means: do not set the dynamic
// state in this command buffer at all.
static int draw_case(int set_polygon, int set_clamp, float z, const char* name,
                     int expect_center_lit, int expect_any_lit) {
    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = color_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}},
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = depth_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
        .pDepthAttachment = &depth_att,
    };
    VkBufferImageCopy region = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {W, H, 1},
    };
    VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkDeviceSize vb_off = 0;

    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(
        cb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      set_polygon == -2 ? pipeline_static : pipeline);
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &vb_off);
    vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z);
    if (set_polygon >= 0) {
        pfn_set_polygon_mode(cb, (VkPolygonMode)set_polygon);
    }
    if (set_clamp >= 0) {
        pfn_set_depth_clamp(cb, set_clamp ? VK_TRUE : VK_FALSE);
    }
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    vkCmdCopyImageToBuffer(cb, color_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buf, 1, &region);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    vkDestroyFence(dev, fence, NULL);

    const uint8_t* rgba = (const uint8_t*)readback.mapped;
    const uint8_t* center = rgba + ((size_t)(H / 2) * W + W / 2) * 4;
    int center_lit = (center[0] + center[1] + center[2]) > 0;
    long lit = 0;
    for (int i = 0; i < W * H; i++) {
        if (rgba[i * 4] + rgba[i * 4 + 1] + rgba[i * 4 + 2] > 0) {
            lit++;
        }
    }
    printf("case %-28s center_lit=%d lit_pixels=%ld\n", name, center_lit, lit);
    if (center_lit != expect_center_lit || (lit > 0) != expect_any_lit) {
        fprintf(stderr, "FAIL: %s center_lit=%d (want %d) lit=%ld (want any=%d)\n", name,
                center_lit, expect_center_lit, lit, expect_any_lit);
        return 1;
    }
    return 0;
}

// Same render pass, same pipeline: LINE then FILL. A stale GraphicsDrawState
// slot (missing gfx_state_dirty on SetPolygonModeEXT) leaves center empty.
static int draw_toggle_case(void) {
    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = color_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.color = {.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}},
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = depth_img.view,
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {W, H}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
        .pDepthAttachment = &depth_att,
    };
    VkBufferImageCopy region = {
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {W, H, 1},
    };
    VkViewport vp = {0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkDeviceSize vb_off = 0;
    float z = 0.5f;
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(
        cb, &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}));
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdSetViewport(cb, 0, 1, &vp);
    vkCmdSetScissor(cb, 0, 1, &sc);
    vkCmdBindVertexBuffers(cb, 0, 1, &vb.buf, &vb_off);
    vkCmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float), &z);
    pfn_set_depth_clamp(cb, VK_FALSE);
    pfn_set_polygon_mode(cb, VK_POLYGON_MODE_LINE);
    vkCmdDraw(cb, 3, 1, 0, 0);
    pfn_set_polygon_mode(cb, VK_POLYGON_MODE_FILL);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    vkCmdCopyImageToBuffer(cb, color_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buf, 1, &region);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    vkDestroyFence(dev, fence, NULL);
    const uint8_t* rgba = (const uint8_t*)readback.mapped;
    const uint8_t* center = rgba + ((size_t)(H / 2) * W + W / 2) * 4;
    int center_lit = (center[0] + center[1] + center[2]) > 0;
    printf("case %-28s center_lit=%d\n", "toggle_line_to_fill_same_rp", center_lit);
    if (!center_lit) {
        fprintf(stderr, "FAIL: toggle_line_to_fill_same_rp center empty (stale slot)\n");
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <tri.vert.spv> <tri.frag.spv>\n", argv[0]);
        return 1;
    }
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_eds3_smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t pd_count = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, &pd));

    // Extension must be enumerated and exactly the two wired feature bits set.
    uint32_t ext_count = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, NULL));
    VkExtensionProperties* exts = calloc(ext_count, sizeof(*exts));
    VK_CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, exts));
    int found_ext = 0;
    for (uint32_t i = 0; i < ext_count; i++) {
        if (strcmp(exts[i].extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) == 0) {
            found_ext = 1;
        }
    }
    free(exts);
    if (!found_ext) {
        fprintf(stderr, "FAIL: VK_EXT_extended_dynamic_state3 not enumerated\n");
        return 1;
    }
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
    };
    VkPhysicalDeviceFeatures2 feats2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &eds3,
    };
    vkGetPhysicalDeviceFeatures2(pd, &feats2);
    // Every field after sType/pNext is a VkBool32; count the TRUE ones.
    const VkBool32* bits = (const VkBool32*)((const char*)&eds3 + offsetof(
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
        extendedDynamicState3TessellationDomainOrigin));
    size_t nbits =
        (offsetof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                  extendedDynamicState3ShadingRateImageEnable) +
         sizeof(VkBool32) -
         offsetof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                  extendedDynamicState3TessellationDomainOrigin)) /
        sizeof(VkBool32);
    size_t ntrue = 0;
    for (size_t i = 0; i < nbits; i++) {
        ntrue += bits[i] == VK_TRUE;
    }
    VkPhysicalDeviceProperties pd_props;
    vkGetPhysicalDeviceProperties(pd, &pd_props);
    int is_vrooom = strstr(pd_props.deviceName, "VROOOM") != NULL;
    if (eds3.extendedDynamicState3DepthClampEnable != VK_TRUE ||
        eds3.extendedDynamicState3PolygonMode != VK_TRUE || (is_vrooom && ntrue != 2)) {
        fprintf(stderr,
                "FAIL: EDS3 features depthClamp=%u polygonMode=%u true_bits=%zu (want 1/1/2)\n",
                eds3.extendedDynamicState3DepthClampEnable,
                eds3.extendedDynamicState3PolygonMode, ntrue);
        return 1;
    }

    VkPhysicalDeviceExtendedDynamicState3PropertiesEXT eds3_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT,
        .dynamicPrimitiveTopologyUnrestricted = (VkBool32)0x5a5a5a5a,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &eds3_props,
    };
    vkGetPhysicalDeviceProperties2(pd, &props2);
    if (eds3_props.dynamicPrimitiveTopologyUnrestricted != VK_TRUE &&
        eds3_props.dynamicPrimitiveTopologyUnrestricted != VK_FALSE) {
        fprintf(stderr, "FAIL: EDS3 properties sentinel retained %u\n",
                eds3_props.dynamicPrimitiveTopologyUnrestricted);
        return 1;
    }
    if (is_vrooom && eds3_props.dynamicPrimitiveTopologyUnrestricted != VK_FALSE) {
        fprintf(stderr, "FAIL: VROOOM EDS3 dynamicPrimitiveTopologyUnrestricted want FALSE\n");
        return 1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceDynamicRenderingFeatures drf = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
        .dynamicRendering = VK_TRUE,
    };
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3_on = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
        .pNext = &drf,
        .extendedDynamicState3DepthClampEnable = VK_TRUE,
        .extendedDynamicState3PolygonMode = VK_TRUE,
    };
    VkPhysicalDeviceFeatures enabled = {0};
    enabled.depthClamp = VK_TRUE;
    enabled.fillModeNonSolid = VK_TRUE;
    const char* dev_exts[] = {VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &eds3_on,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
        .pEnabledFeatures = &enabled,
    };
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, 0, 0, &queue);
    pfn_set_polygon_mode =
        (PFN_vkCmdSetPolygonModeEXT)vkGetDeviceProcAddr(dev, "vkCmdSetPolygonModeEXT");
    pfn_set_depth_clamp =
        (PFN_vkCmdSetDepthClampEnableEXT)vkGetDeviceProcAddr(dev, "vkCmdSetDepthClampEnableEXT");
    if (!pfn_set_polygon_mode || !pfn_set_depth_clamp) {
        fprintf(stderr, "FAIL: EDS3 entry points not resolved\n");
        return 1;
    }

    color_img = create_image_2d(dev, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    depth_img = create_image_2d(dev, VK_FORMAT_D32_SFLOAT,
                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                VK_IMAGE_ASPECT_DEPTH_BIT);
    readback = create_buf(dev, (VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const Vertex verts[3] = {
        {0.0f, -0.8f, 1.0f, 0.0f, 0.0f},
        {-0.8f, 0.8f, 0.0f, 1.0f, 0.0f},
        {0.8f, 0.8f, 0.0f, 0.0f, 1.0f},
    };
    vb = create_buf(dev, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vb.mapped, verts, sizeof(verts));

    size_t vs_sz = 0, fs_sz = 0;
    uint32_t* vs_code = read_spv(argv[1], &vs_sz);
    uint32_t* fs_code = read_spv(argv[2], &fs_sz);
    VkShaderModuleCreateInfo vs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = vs_sz,
        .pCode = vs_code,
    };
    VkShaderModuleCreateInfo fs_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = fs_sz,
        .pCode = fs_code,
    };
    VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &vs_ci, NULL, &vs_mod));
    VK_CHECK(vkCreateShaderModule(dev, &fs_ci, NULL, &fs_mod));
    free(vs_code);
    free(fs_code);

    VkPushConstantRange pcr = {VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float)};
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pipe_layout));

    VkPipelineShaderStageCreateInfo stages[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs_mod,
         .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs_mod,
         .pName = "main"},
    };
    VkVertexInputBindingDescription vbind = {0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[2] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8},
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    // Static state is FILL + depthClamp off; dynamic state must override both.
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .depthClampEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineDepthStencilStateCreateInfo dss = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_FALSE,
        .depthWriteEnable = VK_FALSE,
        .depthCompareOp = VK_COMPARE_OP_ALWAYS,
    };
    VkPipelineColorBlendAttachmentState cba = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };
    VkDynamicState dyn_states[4] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
        VK_DYNAMIC_STATE_POLYGON_MODE_EXT,
    };
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 4,
        .pDynamicStates = dyn_states,
    };
    VkFormat color_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &color_fmt,
        .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &prci,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &dss,
        .pColorBlendState = &cbs,
        .pDynamicState = &dyn,
        .layout = pipe_layout,
    };
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline));
    // Second pipeline with only viewport/scissor dynamic: CB isolation is
    // tested spec-validly (no unset EDS3 dynamic draw, VUID 07620/07621).
    VkDynamicState dyn_static[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn2 = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dyn_static,
    };
    gpci.pDynamicState = &dyn2;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipeline_static));

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cmd_pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    int rc = 0;
    // polygonMode: LINE and POINT leave the center empty, FILL covers it.
    rc |= draw_case(VK_POLYGON_MODE_LINE, 0, 0.5f, "polygon_line", 0, 1);
    rc |= draw_case(VK_POLYGON_MODE_POINT, 0, 0.5f, "polygon_point", 0, 1);
    rc |= draw_case(VK_POLYGON_MODE_FILL, 0, 0.5f, "polygon_fill", 1, 1);
    // depthClampEnable: z=1.5 is beyond the far plane; clamped draws, unclamped clips.
    rc |= draw_case(VK_POLYGON_MODE_FILL, 1, 1.5f, "depth_clamp_on_z1.5", 1, 1);
    rc |= draw_case(VK_POLYGON_MODE_FILL, 0, 1.5f, "depth_clamp_off_z1.5", 0, 0);
    // Stale/unset: previous command buffer set LINE + clamp on; a fresh one
    // that sets neither must use the static FILL + clamp off.
    rc |= draw_case(VK_POLYGON_MODE_LINE, 1, 0.5f, "set_line_clamp_on", 0, 1);
    rc |= draw_toggle_case();
    rc |= draw_case(-2, -1, 0.5f, "static_pipe_after_dynamic", 1, 1);
    rc |= draw_case(-2, -1, 1.5f, "static_pipe_noclamp", 0, 0);
    if (rc != 0) {
        return 1;
    }
    vkDestroyPipeline(dev, pipeline, NULL);
    vkDestroyPipeline(dev, pipeline_static, NULL);
    vkDestroyPipelineLayout(dev, pipe_layout, NULL);
    vkDestroyShaderModule(dev, vs_mod, NULL);
    vkDestroyShaderModule(dev, fs_mod, NULL);
    vkDestroyCommandPool(dev, cmd_pool, NULL);
    vkDestroyImageView(dev, color_img.view, NULL);
    vkDestroyImage(dev, color_img.image, NULL);
    vkFreeMemory(dev, color_img.mem, NULL);
    vkDestroyImageView(dev, depth_img.view, NULL);
    vkDestroyImage(dev, depth_img.image, NULL);
    vkFreeMemory(dev, depth_img.mem, NULL);
    vkUnmapMemory(dev, vb.mem);
    vkDestroyBuffer(dev, vb.buf, NULL);
    vkFreeMemory(dev, vb.mem, NULL);
    vkUnmapMemory(dev, readback.mem);
    vkDestroyBuffer(dev, readback.buf, NULL);
    vkFreeMemory(dev, readback.mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("PASS: EDS3 depthClampEnable + polygonMode dynamic state\n");
    return 0;
}
