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

// End-to-end Milestone 3e Vulkan 1.3 Compute Unit Array, 64 KiB LDS,
// OpControlBarrier Coroutines, Workgroup Atomics, and Subgroup Ops smoke test.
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

#define CHECK_NEAR(actual, expected, eps, label)                               \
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

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <workgroup_subgroup.comp.spv> <workgroup_1024.comp.spv> [workgroup_subgroup_var.comp.spv]\n", argv[0]);
        return 2;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom-workgroup-subgroup-smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t pd_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, NULL));
    assert(pd_count >= 1);
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    pd_count = 1;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, &pd));

    // Verify Milestone 3e limits, subgroup properties, subgroup size control, and Vulkan 1.2/1.3 features.
    VkPhysicalDeviceSubgroupSizeControlProperties sg_sc_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    };
    VkPhysicalDeviceSubgroupProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = &sg_sc_props,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props,
    };
    vkGetPhysicalDeviceProperties2(pd, &props2);

    printf("Device: %s\n", props2.properties.deviceName);
    int is_vrooom = strstr(props2.properties.deviceName, "VROOOM") != NULL;
    CHECK_EQ(props2.properties.limits.maxComputeSharedMemorySize, 65536, "maxComputeSharedMemorySize");
    CHECK_EQ(props2.properties.limits.maxComputeWorkGroupInvocations, 1024, "maxComputeWorkGroupInvocations");
    CHECK_EQ(props2.properties.limits.maxComputeWorkGroupSize[0], 1024, "maxComputeWorkGroupSize[0]");
    CHECK_EQ(props2.properties.limits.maxComputeWorkGroupSize[1], 1024, "maxComputeWorkGroupSize[1]");
    CHECK_EQ(props2.properties.limits.maxComputeWorkGroupSize[2], 64, "maxComputeWorkGroupSize[2]");
    CHECK_EQ(sg_props.subgroupSize, 4, "subgroupSize");
    CHECK_EQ(sg_props.quadOperationsInAllStages, VK_TRUE, "quadOperationsInAllStages");
    VkSubgroupFeatureFlags req_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT
        | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT
        | VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT
        | VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
    CHECK_EQ(sg_props.supportedOperations & req_ops, req_ops, "supportedOperations");
    if (is_vrooom) {
        CHECK_EQ(sg_sc_props.minSubgroupSize, 4, "minSubgroupSize");
        CHECK_EQ(sg_sc_props.maxSubgroupSize, 64, "maxSubgroupSize");
        CHECK_EQ(sg_sc_props.maxComputeWorkgroupSubgroups, 256, "maxComputeWorkgroupSubgroups");
        CHECK_EQ((sg_sc_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0, 1,
                 "requiredSubgroupSizeStages COMPUTE");
    }

    VkPhysicalDeviceSubgroupSizeControlFeatures sg_sc_feats = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &sg_sc_feats,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f12,
    };
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    CHECK_EQ(f12.shaderSubgroupExtendedTypes, VK_TRUE, "shaderSubgroupExtendedTypes");
    CHECK_EQ(f12.subgroupBroadcastDynamicId, VK_TRUE, "subgroupBroadcastDynamicId");
    if (is_vrooom) {
        CHECK_EQ(sg_sc_feats.subgroupSizeControl, VK_TRUE, "subgroupSizeControl");
        CHECK_EQ(sg_sc_feats.computeFullSubgroups, VK_TRUE, "computeFullSubgroups");
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkPhysicalDeviceSubgroupSizeControlFeatures enable_sg_sc = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
        .subgroupSizeControl = sg_sc_feats.subgroupSizeControl,
        .computeFullSubgroups = sg_sc_feats.computeFullSubgroups,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &enable_sg_sc,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // =========================================================================
    // Test 1: 16x16 Shared Tile Transpose (64 WGs), Shared Atomics, & Subgroups
    // =========================================================================
    const uint32_t W = 256, H = 64;
    BufAlloc in_mat = create_buf(dev, (VkDeviceSize)W * H * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufAlloc out_mat = create_buf(dev, (VkDeviceSize)W * H * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    const size_t res_bytes = (64 * 8 + 48 + 8) * sizeof(uint32_t);
    BufAlloc res_buf = create_buf(dev, res_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    float* src_f = (float*)in_mat.mapped;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            src_f[y * W + x] = (float)(y * 1000u + x) + 0.25f;
        }
    }

    VkDescriptorSetLayoutBinding bindings1[3] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo dslci1 = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings1,
    };
    VkDescriptorSetLayout dsl1 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci1, NULL, &dsl1));

    VkPushConstantRange pcr1 = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 12,
    };
    VkPipelineLayoutCreateInfo plci1 = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl1,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr1,
    };
    VkPipelineLayout pl1 = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci1, NULL, &pl1));

    size_t spv1_sz = 0;
    uint32_t* spv1 = read_spv(argv[1], &spv1_sz);
    VkShaderModuleCreateInfo smci1 = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv1_sz,
        .pCode = spv1,
    };
    VkShaderModule sm1 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci1, NULL, &sm1));
    free(spv1);

    VkComputePipelineCreateInfo cpci1 = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm1,
            .pName = "main",
        },
        .layout = pl1,
    };
    VkPipeline pipe1 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci1, NULL, &pipe1));

    // =========================================================================
    // Test 2: local_size_x = 1024 + Full 64 KiB LDS + 256 WGs CU Pull
    // =========================================================================
    const size_t out2_bytes = (256 + 256) * sizeof(uint32_t);
    BufAlloc out2_buf = create_buf(dev, out2_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    VkDescriptorSetLayoutBinding bindings2[1] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo dslci2 = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = bindings2,
    };
    VkDescriptorSetLayout dsl2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci2, NULL, &dsl2));

    VkPipelineLayoutCreateInfo plci2 = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl2,
    };
    VkPipelineLayout pl2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci2, NULL, &pl2));

    size_t spv2_sz = 0;
    uint32_t* spv2 = read_spv(argv[2], &spv2_sz);
    VkShaderModuleCreateInfo smci2 = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv2_sz,
        .pCode = spv2,
    };
    VkShaderModule sm2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci2, NULL, &sm2));
    free(spv2);

    VkComputePipelineCreateInfo cpci2 = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm2,
            .pName = "main",
        },
        .layout = pl2,
    };
    VkPipeline pipe2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci2, NULL, &pipe2));

    // Descriptor pool & sets
    VkDescriptorPoolSize pool_sz = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 8 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 4,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_sz,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));

    VkDescriptorSetLayout dsls[2] = { dsl1, dsl2 };
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 2,
        .pSetLayouts = dsls,
    };
    VkDescriptorSet dsets[2] = {0};
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, dsets));

    VkDescriptorBufferInfo dbis[4] = {
        { .buffer = in_mat.buf, .offset = 0, .range = VK_WHOLE_SIZE },
        { .buffer = out_mat.buf, .offset = 0, .range = VK_WHOLE_SIZE },
        { .buffer = res_buf.buf, .offset = 0, .range = VK_WHOLE_SIZE },
        { .buffer = out2_buf.buf, .offset = 0, .range = VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet writes[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[0], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[0], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[0], .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[2] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dsets[1], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[3] },
    };
    vkUpdateDescriptorSets(dev, 4, writes, 0, NULL);

    // Command pool & buffer
    VkCommandPoolCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cp_ci, NULL, &cmd_pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));

    uint32_t pc_vals[3] = { W, H, 3u };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe1);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl1, 0, 1, &dsets[0], 0, NULL);
    vkCmdPushConstants(cmd, pl1, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_vals), pc_vals);
    vkCmdDispatch(cmd, W / 16u, H / 16u, 1u); // 16 x 4 = 64 WGs

    VkMemoryBarrier mbar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mbar, 0, NULL, 0, NULL);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe2);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl2, 0, 1, &dsets[1], 0, NULL);
    vkCmdDispatch(cmd, 256u, 1u, 1u); // 256 WGs * 1024 invocations = 262,144 invocations!

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    // =========================================================================
    // Verify Test 1a: 256x64 -> 64x256 Shared-Memory Tile Transpose
    // =========================================================================
    const float* dst_f = (const float*)out_mat.mapped;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            float expected = (float)(y * 1000u + x) + 0.25f;
            float actual = dst_f[x * H + y];
            if (actual != expected) {
                fprintf(stderr, "FAIL [transpose (%u,%u)]: got %f, expected %f\n", x, y, actual, expected);
                return 1;
            }
        }
    }
    printf("PASS: 256x64 -> 64x256 2D shared-memory tile transpose (64 WGs x 256 threads)\n");

    // =========================================================================
    // Verify Test 1b: Per-Workgroup Shared Atomics & Shared Struct (all 64 WGs)
    // =========================================================================
    const uint32_t* wg_at = (const uint32_t*)res_buf.mapped;
    for (uint32_t wg = 0; wg < 64u; ++wg) {
        uint32_t base = wg * 8u;
        CHECK_EQ(wg_at[base + 0u], 0xCAFE0000u | wg, "shared struct tag");
        CHECK_EQ(wg_at[base + 1u], 256u * 257u / 2u, "shared atomicAdd sum(1..256)");
        CHECK_EQ(wg_at[base + 2u], 255u + wg, "shared atomicMax");
        CHECK_EQ(wg_at[base + 3u], 10u + wg, "shared atomicMin");
        CHECK_EQ(wg_at[base + 4u], 0xFFFF00FFu, "shared atomicAnd");
        CHECK_EQ(wg_at[base + 5u], 0xFFFFFFFFu, "shared atomicOr");
        CHECK_EQ(wg_at[base + 6u], 0x12340000u | wg, "shared atomicXor");
        if (wg_at[base + 7u] < 1000u || wg_at[base + 7u] >= 1256u) {
            fprintf(stderr, "FAIL [shared atomicCompSwap wg %u]: got %u\n", wg, wg_at[base + 7u]);
            return 1;
        }
    }
    printf("PASS: Workgroup shared atomics & undecorated shared struct across all 64 WGs\n");

    // =========================================================================
    // Verify Test 1c: Exhaustive Subgroup Operations
    // =========================================================================
    const uint32_t* sg = wg_at + 64u * 8u;
    const float* sgf = (const float*)(sg + 48u);
    CHECK_EQ(sg[0], 4u, "gl_SubgroupSize");
    CHECK_EQ(sg[1], 64u, "gl_NumSubgroups");
    CHECK_EQ(sg[2], 0u, "gl_SubgroupID (lid 0)");
    CHECK_EQ(sg[3], 0u, "gl_SubgroupInvocationID (lid 0)");
    CHECK_EQ(sg[4], 1u, "subgroupElect (lane 0)");
    CHECK_EQ(sg[5], 1u, "subgroupAll (true)");
    CHECK_EQ(sg[6], 0u, "subgroupAll (false)");
    CHECK_EQ(sg[7], 1u, "subgroupAny (true)");
    CHECK_EQ(sg[8], 0u, "subgroupAny (false)");
    CHECK_EQ(sg[9], 1u, "subgroupAllEqual (true)");
    CHECK_EQ(sg[10], 0u, "subgroupAllEqual (false)");
    CHECK_EQ(sg[11], 0xCu, "subgroupBallot(sl >= 2)");
    CHECK_EQ(sg[12], 0u, "subgroupInverseBallot (lane 0)");
    CHECK_EQ(sg[13], 1u, "subgroupBallotBitExtract (bit 3)");
    CHECK_EQ(sg[14], 0u, "subgroupBallotBitExtract (bit 2)");
    CHECK_EQ(sg[15], 3u, "subgroupBallotBitCount(0xD)");
    CHECK_EQ(sg[16], 2u, "subgroupBallotFindLSB(0xC)");
    CHECK_EQ(sg[17], 3u, "subgroupBallotFindMSB(0xC)");
    CHECK_EQ(sg[18], 12u, "subgroupBroadcast static");
    CHECK_EQ(sg[19], 13u, "subgroupBroadcast dynamic");
    CHECK_EQ(sg[20], 33u, "subgroupShuffle");
    CHECK_EQ(sg[21], 41u, "subgroupShuffleXor");
    CHECK_EQ(sg[22], 10u, "subgroupAdd uint");
    CHECK_EQ(sg[23], 24u, "subgroupMul uint");
    CHECK_EQ(sg[24], 5u, "subgroupMin uint");
    CHECK_EQ(sg[25], 8u, "subgroupMax uint");
    CHECK_EQ(sg[26], 0xF0u, "subgroupAnd");
    CHECK_EQ(sg[27], 0xFu, "subgroupOr");
    CHECK_EQ(sg[28], 18u, "subgroupXor");
    CHECK_EQ(sg[29], 72u, "subgroupQuadBroadcast");
    CHECK_EQ(sg[30], 81u, "subgroupQuadSwapHorizontal");
    CHECK_EQ(sg[31], 82u, "subgroupQuadSwapVertical");
    CHECK_EQ(sg[32], 83u, "subgroupQuadSwapDiagonal");
    CHECK_EQ(sg[33], 5u, "divergent subgroupBallot");
    CHECK_EQ(sg[34], 22u, "divergent subgroupAdd");
    CHECK_EQ(sg[35], 1u, "divergent subgroupAll");
    CHECK_EQ(sg[36], 0u, "divergent subgroupAny");
    CHECK_EQ(sg[37], 0u, "subgroupElect (lane 1)");
    CHECK_EQ(sg[38], 1u, "subgroupInverseBallot (lane 1)");
    CHECK_EQ(sg[39], 63u, "subgroupShuffleDown (lane 1, delta 2)");
    CHECK_EQ(sg[40], 21u, "divergent subgroupBroadcastFirst");
    CHECK_EQ(sg[41], 2u, "subgroupBallotInclusiveBitCount (lane 2)");
    CHECK_EQ(sg[42], 1u, "subgroupBallotExclusiveBitCount (lane 2)");
    CHECK_EQ(sg[43], 51u, "subgroupShuffleUp (lane 2, delta 1)");
    CHECK_EQ(sg[44], 4u | (3u << 8u) | (7u << 16u) | (8u << 24u), "Subgroup{Eq,Lt,Le,Gt}Mask (lane 2)");
    CHECK_EQ(sg[45], 12u | (7u << 8u) | (6u << 16u) | (3u << 24u), "SubgroupGeMask + ClusteredAdd + Inc/ExcAdd (lane 2)");
    CHECK_EQ(sg[46], 5u, "gl_SubgroupID (lid 23)");
    CHECK_EQ(sg[47], 3u, "gl_SubgroupInvocationID (lid 23)");
    CHECK_NEAR(sgf[0], 8.0f, 1e-5f, "subgroupAdd float");
    CHECK_NEAR(sgf[1], 6.0f, 1e-5f, "subgroupInclusiveAdd float (lane 2)");
    CHECK_NEAR(sgf[2], 3.0f, 1e-5f, "subgroupExclusiveAdd float (lane 2)");
    CHECK_NEAR(sgf[3], -1.5f, 1e-5f, "subgroupMin float");
    CHECK_NEAR(sgf[4], 1.5f, 1e-5f, "subgroupMax float");
    printf("PASS: All Subgroup ops (Basic/Vote/Arithmetic/Ballot/Shuffle/Clustered/Quad + divergent)\n");

    // =========================================================================
    // Verify Test 2: 256 WGs * 1024 Invocations * 64 KiB LDS + Loop Barrier
    // =========================================================================
    const uint32_t* sums2 = (const uint32_t*)out2_buf.mapped;
    const uint32_t* checks2 = sums2 + 256u;
    for (uint32_t wg = 0; wg < 256u; ++wg) {
        uint32_t expected_sum = 1024u * (wg + 1u) + (1023u * 1024u / 2u);
        CHECK_EQ(sums2[wg], expected_sum, "1024-thread tree reduction sum");
        CHECK_EQ(checks2[wg], 0x900D0000u | wg, "64 KiB LDS isolation & far-end read");
    }
    printf("PASS: 256 WGs x 1024 threads x 64 KiB LDS + 10-step barrier-in-loop reduction\n");

    // =========================================================================
    // Test 3: VK_EXT_subgroup_size_control (requiredSubgroupSize 4/8/16/32/64 +
    //         ALLOW_VARYING_SUBGROUP_SIZE_BIT + barrier + do-while loop)
    // =========================================================================
    if (argc >= 4 && sg_sc_feats.subgroupSizeControl == VK_TRUE) {
        size_t spv3_sz = 0;
        uint32_t* spv3 = read_spv(argv[3], &spv3_sz);
        VkShaderModuleCreateInfo smci3 = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = spv3_sz,
            .pCode = spv3,
        };
        VkShaderModule sm3 = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(dev, &smci3, NULL, &sm3));
        free(spv3);

        BufAlloc out3_buf = create_buf(dev, 16 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        VkDescriptorSetAllocateInfo dsai3 = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = dpool,
            .descriptorSetCount = 1,
            .pSetLayouts = &dsl2,
        };
        VkDescriptorSet dset3 = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(dev, &dsai3, &dset3));
        VkDescriptorBufferInfo dbi3 = { .buffer = out3_buf.buf, .offset = 0, .range = VK_WHOLE_SIZE };
        VkWriteDescriptorSet write3 = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = dset3,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbi3,
        };
        vkUpdateDescriptorSets(dev, 1, &write3, 0, NULL);

        // 0 = ALLOW_VARYING_SUBGROUP_SIZE_BIT; non-zero = explicit requiredSubgroupSize.
        const uint32_t test_sizes[6] = { 4, 8, 16, 32, 64, 0 };
        for (size_t idx = 0; idx < 6; ++idx) {
            uint32_t req_sz = test_sizes[idx];
            if (req_sz != 0
                && ((sg_sc_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0
                    || req_sz < sg_sc_props.minSubgroupSize
                    || req_sz > sg_sc_props.maxSubgroupSize)) {
                continue;
            }
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_info = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                .requiredSubgroupSize = req_sz,
            };
            VkPipelineShaderStageCreateFlags stage_flags = req_sz != 0
                ? (sg_sc_feats.computeFullSubgroups == VK_TRUE
                    ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
                    : 0)
                : VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
            VkComputePipelineCreateInfo cpci3 = {
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .stage = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .pNext = req_sz != 0 ? &req_info : NULL,
                    .flags = stage_flags,
                    .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                    .module = sm3,
                    .pName = "main",
                },
                .layout = pl2,
            };
            VkPipeline pipe3 = VK_NULL_HANDLE;
            VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci3, NULL, &pipe3));

            memset(out3_buf.mapped, 0, 16 * sizeof(uint32_t));
            VK_CHECK(vkResetCommandPool(dev, cmd_pool, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi));
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe3);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl2, 0, 1, &dset3, 0, NULL);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            VK_CHECK(vkEndCommandBuffer(cmd));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            VK_CHECK(vkQueueWaitIdle(queue));

            const uint32_t* v = (const uint32_t*)out3_buf.mapped;
            uint32_t sg_sz = v[0];
            if (req_sz != 0) {
                CHECK_EQ(sg_sz, req_sz, "variable gl_SubgroupSize");
            } else {
                if (sg_sz < sg_sc_props.minSubgroupSize || sg_sz > sg_sc_props.maxSubgroupSize || (sg_sz & (sg_sz - 1u)) != 0u) {
                    fprintf(stderr, "FAIL [ALLOW_VARYING gl_SubgroupSize]: got %u\n", sg_sz);
                    return 1;
                }
            }
            uint32_t num_sg = 128u / sg_sz;
            uint32_t exp_sum = sg_sz * (sg_sz + 1u) / 2u;
            uint32_t exp_bal_x = (sg_sz >= 32u) ? 0x55555555u : (0x55555555u & ((1u << sg_sz) - 1u));
            uint32_t exp_bal_y = (sg_sz == 64u) ? 0x55555555u : 0u;
            CHECK_EQ(v[1], num_sg, "variable gl_NumSubgroups");
            CHECK_EQ(v[2], exp_sum, "variable subgroupAdd");
            CHECK_EQ(v[3], exp_bal_x, "variable subgroupBallot.x");
            CHECK_EQ(v[4], exp_bal_y, "variable subgroupBallot.y");
            CHECK_EQ(v[5], 100u + sg_sz - 1u, "variable subgroupBroadcast");
            CHECK_EQ(v[6], 200u + sg_sz - 1u, "variable subgroupShuffleXor");
            CHECK_EQ(v[7], num_sg * exp_sum, "variable barrier total_wg");
            CHECK_EQ(v[8], 2u * sg_sz, "variable do-while subgroupAdd");
            CHECK_EQ(v[9], exp_sum, "variable subgroupInclusiveAdd (last lane)");
            CHECK_EQ(v[10], 0u, "variable sg_id (sg 0)");
            CHECK_EQ(v[11], sg_sz - 1u, "variable lane (sg 0 last)");
            CHECK_EQ(v[12], num_sg - 1u, "variable sg_id (lid 127)");
            CHECK_EQ(v[13], sg_sz - 1u, "variable lane (lid 127)");

            vkDestroyPipeline(dev, pipe3, NULL);
        }
        destroy_buf(dev, &out3_buf);
        vkDestroyShaderModule(dev, sm3, NULL);
        printf("PASS: VK_EXT_subgroup_size_control (required 4/8/16/32/64 + ALLOW_VARYING + barrier + do-while)\n");
    }

    vkDestroyCommandPool(dev, cmd_pool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyPipeline(dev, pipe1, NULL);
    vkDestroyPipeline(dev, pipe2, NULL);
    vkDestroyShaderModule(dev, sm1, NULL);
    vkDestroyShaderModule(dev, sm2, NULL);
    vkDestroyPipelineLayout(dev, pl1, NULL);
    vkDestroyPipelineLayout(dev, pl2, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl1, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl2, NULL);
    destroy_buf(dev, &in_mat);
    destroy_buf(dev, &out_mat);
    destroy_buf(dev, &res_buf);
    destroy_buf(dev, &out2_buf);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    printf("ALL MILESTONE 3e CHECKS PASSED!\n");
    return 0;
}
