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

// VK_EXT_multi_draw: every case compares the vertex/geometry shader's SSBO
// writes with a CPU model of "drawCount separate draws, DrawIndex = position".
// The draw arrays end 4 bytes before a PROT_NONE page and are unmapped after
// recording. Every case is valid usage, so this runs on any driver and under the
// validation layers; multi_draw_tests.rs covers what VROOOM does with invalid usage.
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CHECK(x)                                                               \
    do {                                                                       \
        if (!(x)) {                                                            \
            fprintf(stderr, "FAIL: line %d: %s\n", __LINE__, #x);              \
            exit(1);                                                           \
        }                                                                      \
    } while (0)
#define VK_CHECK(x) CHECK((x) == VK_SUCCESS)

#define SLOTS 16384
#define STRIP_FIRST 4096 // index buffer: identity below, then a restart strip
enum { POINTS, STRIP, STRIP_GS, PIPES };

typedef struct {
    const char* name;
    int pipe, indexed, secondary;
    uint32_t draws, instances, stride, first, step, count;
    uint32_t empty_every;         // every n-th element has a zero count (0: none)
    int32_t elem_offset;          // element i holds vertexOffset = elem_offset + i
    const int32_t* vertex_offset; // pVertexOffset
} Case;

static VkPhysicalDevice pd;
static VkDevice dev;
static VkQueue queue;
static VkCommandBuffer primary, secondary;
static VkPipeline pipes[PIPES];
static VkPipelineLayout layout;
static VkDescriptorSet set;
static VkBuffer index_buf;
static uint32_t* out_map;
static int is_llvmpipe;
static PFN_vkCmdDrawMultiEXT draw_multi;
static PFN_vkCmdDrawMultiIndexedEXT draw_multi_indexed;

static uint32_t find_host_mem_type(uint32_t type_bits) {
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    CHECK(!"host-visible, coherent memory type");
    return 0;
}

static void* create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer* buf) {
    VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage};
    VkMemoryRequirements req;
    VkDeviceMemory mem;
    void* map;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, buf));
    vkGetBufferMemoryRequirements(dev, *buf, &req);
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
                                .memoryTypeIndex = find_host_mem_type(req.memoryTypeBits)};
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &mem));
    VK_CHECK(vkBindBufferMemory(dev, *buf, mem, 0));
    VK_CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &map));
    return map;
}

static VkShaderModule load_shader(const char* path) {
    static uint32_t code[4096];
    FILE* f = fopen(path, "rb");
    CHECK(f);
    size_t n = fread(code, 1, sizeof(code), f);
    fclose(f);
    CHECK(n > 0 && n < sizeof(code) && (n & 3) == 0);
    VkShaderModuleCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n, .pCode = code};
    VkShaderModule m;
    VK_CHECK(vkCreateShaderModule(dev, &ci, NULL, &m));
    return m;
}

static uint32_t elem_count(const Case* c, uint32_t i) {
    return c->empty_every && i % c->empty_every == c->empty_every - 1 ? 0 : c->count;
}

static void record_draws(VkCommandBuffer cb, const Case* c) {
    VkDeviceSize zero = 0;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipes[c->pipe]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, NULL);
    vkCmdBindIndexBuffer(cb, index_buf, zero, VK_INDEX_TYPE_UINT32);

    size_t elem = c->indexed ? sizeof(VkMultiDrawIndexedInfoEXT) : sizeof(VkMultiDrawInfoEXT);
    size_t size = (c->draws ? (size_t)(c->draws - 1) * c->stride + elem : 0) + 4;
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t len = (size + page - 1) / page * page + page;
    uint8_t* map = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(map != MAP_FAILED);
    CHECK(mprotect(map + len - page, page, PROT_NONE) == 0);
    uint8_t* infos = map + len - page - size;
    for (uint32_t i = 0; i < c->draws; i++) {
        uint32_t info[3] = {c->first + i * c->step, elem_count(c, i), (uint32_t)(c->elem_offset + (int32_t)i)};
        memcpy(infos + (size_t)i * c->stride, info, elem);
    }
    if (c->indexed) {
        draw_multi_indexed(cb, c->draws, (const void*)infos, c->instances, 3, c->stride, c->vertex_offset);
    } else {
        draw_multi(cb, c->draws, (const void*)infos, c->instances, 3, c->stride);
    }
    CHECK(munmap(map, len) == 0);
    // drawCount 0 records nothing and needs no array.
    draw_multi(cb, 0, NULL, 2, 3, 8);
    draw_multi_indexed(cb, 0, NULL, 2, 3, 12, NULL);
}

static int run_case(const Case* c) {
    // llvmpipe (Mesa 25.2) reports DrawIndex 0 for every draw under primitive restart.
    if (is_llvmpipe && c->pipe != POINTS) {
        printf("case %-28s skipped on llvmpipe\n", c->name);
        return 0;
    }
    VkCommandBufferInheritanceRenderingInfo iri = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkCommandBufferInheritanceInfo inherit = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, .pNext = &iri};
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                          .flags = c->secondary ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : 0,
                          .renderArea = {{0, 0}, {16, 16}},
                          .layerCount = 1};
    memset(out_map, 0, SLOTS * 4);
    VK_CHECK(vkBeginCommandBuffer(primary, &begin));
    vkCmdBeginRendering(primary, &ri);
    if (c->secondary) {
        begin.flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        begin.pInheritanceInfo = &inherit;
        VK_CHECK(vkBeginCommandBuffer(secondary, &begin));
        record_draws(secondary, c);
        VK_CHECK(vkEndCommandBuffer(secondary));
        vkCmdExecuteCommands(primary, 1, &secondary);
    } else {
        record_draws(primary, c);
    }
    vkCmdEndRendering(primary);
    VK_CHECK(vkEndCommandBuffer(primary));
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &primary};
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    static uint32_t want[SLOTS];
    memset(want, 0, sizeof(want));
    for (uint32_t i = 0; i < c->draws; i++) {
        if (elem_count(c, i) == 0) continue;
        uint32_t top = c->first + i * c->step;
        if (c->indexed) {
            int32_t off = c->vertex_offset ? *c->vertex_offset : c->elem_offset + (int32_t)i;
            top = (c->first == STRIP_FIRST ? 6 : top) + (uint32_t)off;
        }
        for (uint32_t k = 0; k < c->instances; k++) {
            want[i * 2 + k] = top + 1;
            if (c->pipe == STRIP_GS) want[8192 + i * 2 + k] = 3;
        }
    }
    for (uint32_t i = 0; i < SLOTS; i++) {
        if (out_map[i] != want[i]) {
            printf("case %-28s FAIL slot %u got %u want %u\n", c->name, i, out_map[i], want[i]);
            return 1;
        }
    }
    printf("case %-28s ok\n", c->name);
    return 0;
}

int main(int argc, char** argv) {
    CHECK(argc == 3);
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst;
    uint32_t n = 1;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));
    CHECK(vkEnumeratePhysicalDevices(inst, &n, &pd) >= 0 && n == 1);

    VkPhysicalDeviceMultiDrawPropertiesEXT mdp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &mdp};
    VkPhysicalDeviceMultiDrawFeaturesEXT mdf = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT};
    VkPhysicalDeviceVulkan13Features f13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &mdf};
    VkPhysicalDeviceVulkan11Features f11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f13};
    VkPhysicalDeviceFeatures2 feats = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11};
    vkGetPhysicalDeviceProperties2(pd, &props);
    vkGetPhysicalDeviceFeatures2(pd, &feats);
    is_llvmpipe = strstr(props.properties.deviceName, "llvmpipe") != NULL;
    printf("multiDraw=%u maxMultiDrawCount=%u\n", mdf.multiDraw, mdp.maxMultiDrawCount);
    CHECK(mdf.multiDraw && mdp.maxMultiDrawCount >= 1024);

    float prio = 1.0f;
    const char* ext = VK_EXT_MULTI_DRAW_EXTENSION_NAME;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &feats, .queueCreateInfoCount = 1,
                              .pQueueCreateInfos = &qci, .enabledExtensionCount = 1, .ppEnabledExtensionNames = &ext};
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, 0, 0, &queue);
    draw_multi = (PFN_vkCmdDrawMultiEXT)vkGetDeviceProcAddr(dev, "vkCmdDrawMultiEXT");
    draw_multi_indexed = (PFN_vkCmdDrawMultiIndexedEXT)vkGetDeviceProcAddr(dev, "vkCmdDrawMultiIndexedEXT");
    CHECK(draw_multi && draw_multi_indexed);

    VkBuffer out_buf;
    out_map = create_buffer(SLOTS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out_buf);
    uint32_t* idx = create_buffer((STRIP_FIRST + 8) * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &index_buf);
    for (uint32_t i = 0; i < STRIP_FIRST; i++) idx[i] = i;
    memcpy(idx + STRIP_FIRST, (uint32_t[]){0, 1, 2, 3, UINT32_MAX, 4, 5, 6}, 32);

    VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT;
    VkDescriptorSetLayoutBinding bind = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stages, NULL};
    VkDescriptorSetLayoutCreateInfo slci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &bind};
    VkDescriptorSetLayout sl;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &slci, NULL, &sl));
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sl};
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    VkDescriptorPool dp;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
    VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &sl};
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &set));
    VkDescriptorBufferInfo dbi = {out_buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1,
                                  .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi};
    vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);

    VkPipelineShaderStageCreateInfo ss[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = load_shader(argv[1]), .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_GEOMETRY_BIT, .module = load_shader(argv[2]), .pName = "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .rasterizerDiscardEnable = VK_TRUE, .lineWidth = 1.0f};
    VkPipelineRenderingCreateInfo prci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    for (int i = 0; i < PIPES; i++) {
        VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = i == POINTS ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
            .primitiveRestartEnable = i != POINTS};
        VkGraphicsPipelineCreateInfo gp = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &prci,
            .stageCount = i == STRIP_GS ? 2 : 1, .pStages = ss, .pVertexInputState = &vi,
            .pInputAssemblyState = &ia, .pRasterizationState = &rs, .layout = layout};
        VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, NULL, &pipes[i]));
    }

    VkCommandPoolCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool pool;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));
    VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1};
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &primary));
    cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &secondary));

    static const int32_t replace = 1000;
    uint32_t max = mdp.maxMultiDrawCount < 4096 ? mdp.maxMultiDrawCount : 4096;
    uint32_t many = max < 1500 ? max : 1500; // more than one of VROOOM's 1024-draw tokens
    // name, pipe, indexed, secondary, draws, instances, stride, first, step, count, empty_every, elem_offset, pVertexOffset
    const Case cases[] = {
        {"max_draw_count", POINTS, 0, 0, max, 2, 8, 7, 1, 1, 0, 0, NULL},
        {"indexed_split_secondary", POINTS, 1, 1, many, 2, 12, 7, 1, 1, 0, 100, NULL},
        {"wide_stride", POINTS, 0, 0, 5, 2, 20, 7, 3, 1, 0, 0, NULL},
        {"indexed_wide_stride", POINTS, 1, 0, 5, 2, 20, 7, 3, 1, 0, 100, NULL},
        {"stride_zero_single_draw", POINTS, 0, 0, 1, 2, 0, 7, 1, 1, 0, 0, NULL},
        {"indexed_stride_zero", POINTS, 1, 0, 1, 2, 0, 7, 1, 1, 0, 100, NULL},
        {"vertex_offset_replaces", POINTS, 1, 0, 5, 2, 12, 7, 3, 1, 0, 100, &replace},
        {"vertex_offset_secondary", POINTS, 1, 1, many, 2, 12, 7, 1, 1, 0, 100, &replace},
        {"empty_draws_keep_index", POINTS, 0, 0, many, 2, 8, 7, 1, 1, 3, 0, NULL},
        {"indexed_empty_draws", POINTS, 1, 0, many, 2, 12, 7, 1, 1, 3, 100, NULL},
        {"primitive_restart", STRIP, 1, 0, 3, 2, 12, STRIP_FIRST, 0, 8, 0, 10, NULL},
        {"geometry_restart", STRIP_GS, 1, 0, many, 2, 12, STRIP_FIRST, 0, 8, 0, 10, NULL},
        {"geometry_restart_secondary", STRIP_GS, 1, 1, 3, 2, 12, STRIP_FIRST, 0, 8, 0, 0, &replace},
        {"instance_count_zero", POINTS, 0, 0, 5, 0, 8, 7, 1, 1, 0, 0, NULL},
        {"indexed_instance_count_zero", POINTS, 1, 0, 5, 0, 12, 7, 1, 1, 0, 100, NULL},
        {"draw_count_zero", POINTS, 0, 0, 0, 2, 8, 7, 1, 1, 0, 0, NULL},
    };
    int failed = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) failed += run_case(&cases[i]);
    printf("%s: multi_draw_smoke (%d failed)\n", failed ? "FAIL" : "PASS", failed);
    return failed != 0;
}
