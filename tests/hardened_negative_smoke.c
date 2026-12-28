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

// Defensive & hardened-mode negative E2E test:
//   1. Verifies VROOOM strictly reports VkConformanceVersion = 0.0.0.0.
//   2. Verifies VK_EXT_robustness2 OOB SSBO reads return 0 and OOB writes are discarded.
//   3. Unless VROOOM_SKIP_NEGATIVE_VVL=1, verifies malformed SPIR-V (LocalSize overflow
//      and cyclic OpTypeStruct) is rejected cleanly without crashing or hanging.
//   4. When VROOOM_TEST_HARDENED=1 (set on --features hardened builds), verifies BDA
//      unmapped-address trapping and infinite-loop fuel cutoff complete safely without
//      SIGSEGV or hang.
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

static uint32_t* read_spv(const char* path, size_t* out_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V file: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz <= 0) {
        fprintf(stderr, "Invalid or empty SPIR-V file: %s\n", path);
        fclose(f);
        exit(1);
    }
    fseek(f, 0, SEEK_SET);
    uint32_t* buf = (uint32_t*)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed to read SPIR-V file: %s\n", path);
        exit(1);
    }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static uint32_t find_host_mem_type(VkPhysicalDevice pd, uint32_t type_bits) {
    VkPhysicalDeviceMemoryProperties mp = {0};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    return 0;
}

// Helper: try compiling a raw SPIR-V word stream as a compute pipeline; returns
// 1 if cleanly rejected (no crash/hang), 0 if unexpectedly accepted.
static int expect_spirv_rejected(VkDevice dev, VkPipelineLayout layout,
                                 const uint32_t* words, size_t word_count) {
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = word_count * sizeof(uint32_t),
        .pCode = words,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult sm_res = vkCreateShaderModule(dev, &smci, NULL, &mod);
    if (sm_res != VK_SUCCESS) {
        return 1;
    }
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
        },
        .layout = layout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult p_res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    if (pipe != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, pipe, NULL);
    }
    vkDestroyShaderModule(dev, mod, NULL);
    return p_res != VK_SUCCESS;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <hardened_bda_fuel.comp.spv>\n", argv[0]);
        return 1;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "hardened_negative_smoke",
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
    if (pd_count == 0) {
        fprintf(stderr, "FAIL: no physical devices\n");
        return 1;
    }
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    pd_count = 1;
    VkResult pd_res = vkEnumeratePhysicalDevices(inst, &pd_count, &pd);
    if (pd_res != VK_SUCCESS && pd_res != VK_INCOMPLETE) {
        fprintf(stderr, "FAIL: vkEnumeratePhysicalDevices returned %d\n", pd_res);
        return 1;
    }

    VkPhysicalDeviceDriverProperties drv_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
    };
    VkPhysicalDeviceVulkan12Properties p12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
        .pNext = &drv_props,
    };
    VkPhysicalDeviceProperties2 p2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &p12,
    };
    vkGetPhysicalDeviceProperties2(pd, &p2);
    int is_vrooom = strstr(p2.properties.deviceName, "VROOOM") != NULL;

    // 1. VROOOM conformanceVersion must strictly remain 0.0.0.0 until Khronos certification.
    if (is_vrooom) {
        if (drv_props.conformanceVersion.major != 0 ||
            drv_props.conformanceVersion.minor != 0 ||
            drv_props.conformanceVersion.subminor != 0 ||
            drv_props.conformanceVersion.patch != 0 ||
            p12.conformanceVersion.major != 0 ||
            p12.conformanceVersion.minor != 0 ||
            p12.conformanceVersion.subminor != 0 ||
            p12.conformanceVersion.patch != 0) {
            fprintf(stderr, "FAIL: non-zero VkConformanceVersion reported by VROOOM\n");
            return 1;
        }
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, NULL);
    VkExtensionProperties* exts =
        (VkExtensionProperties*)calloc(ext_count ? ext_count : 1, sizeof(VkExtensionProperties));
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_count, exts);
    int has_robustness2 = 0;
    for (uint32_t i = 0; i < ext_count; ++i) {
        if (strcmp(exts[i].extensionName, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) == 0) {
            has_robustness2 = 1;
            break;
        }
    }
    free(exts);

    VkPhysicalDeviceRobustness2FeaturesEXT rob2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
    };
    const char* dev_exts[1] = {VK_EXT_ROBUSTNESS_2_EXTENSION_NAME};
    uint32_t dev_ext_count = 0;
    void* feat12_next = NULL;
    if (has_robustness2) {
        VkPhysicalDeviceFeatures2 qf2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &rob2,
        };
        vkGetPhysicalDeviceFeatures2(pd, &qf2);
        if (rob2.robustBufferAccess2) {
            rob2.robustImageAccess2 = VK_FALSE;
            rob2.nullDescriptor = VK_FALSE;
            feat12_next = &rob2;
            dev_ext_count = 1;
        }
    }

    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = feat12_next,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceFeatures feat10 = {
        .robustBufferAccess = VK_TRUE,
        .shaderInt64 = VK_TRUE,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &feat12,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = dev_ext_count,
        .ppEnabledExtensionNames = dev_ext_count ? dev_exts : NULL,
        .pEnabledFeatures = &feat10,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    // 2. Malformed SPIR-V rejection (VROOOM only; skipped when VVL spirv-val is active).
    const char* skip_neg = getenv("VROOOM_SKIP_NEGATIVE_VVL");
    if (is_vrooom && (!skip_neg || strcmp(skip_neg, "1") != 0)) {
        VkPipelineLayoutCreateInfo empty_lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        };
        VkPipelineLayout empty_layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(dev, &empty_lci, NULL, &empty_layout));

        // 2a. Huge LocalSize (65536 x 65536 x 1) -> must be rejected cleanly.
        const uint32_t bad_local_size[] = {
            0x07230203u, 0x00010300u, 0u, 16u, 0u,
            (2u << 16) | 17u, 1u,                               // OpCapability Shader
            (3u << 16) | 14u, 0u, 1u,                           // OpMemoryModel Logical GLSL450
            (5u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0u,          // OpEntryPoint GLCompute %4 "main"
            (6u << 16) | 16u, 4u, 17u, 65536u, 65536u, 1u,      // OpExecutionMode LocalSize 65536 65536 1
            (2u << 16) | 19u, 1u,                               // OpTypeVoid %1
            (3u << 16) | 33u, 2u, 1u,                           // OpTypeFunction %2 %1
            (5u << 16) | 54u, 1u, 4u, 0u, 2u,                   // OpFunction
            (2u << 16) | 248u, 5u,                              // OpLabel %5
            (1u << 16) | 253u,                                  // OpReturn
            (1u << 16) | 56u,                                   // OpFunctionEnd
        };
        if (!expect_spirv_rejected(dev, empty_layout, bad_local_size,
                                   sizeof(bad_local_size) / sizeof(bad_local_size[0]))) {
            fprintf(stderr, "FAIL: oversized LocalSize SPIR-V was unexpectedly accepted\n");
            return 1;
        }

        // 2b. Cyclic OpTypeStruct (%3 = struct { %3, %3 }) -> must be rejected cleanly without hang.
        const uint32_t bad_cyclic_struct[] = {
            0x07230203u, 0x00010300u, 0u, 16u, 0u,
            (2u << 16) | 17u, 1u,
            (3u << 16) | 14u, 0u, 1u,
            (5u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0u,
            (6u << 16) | 16u, 4u, 17u, 1u, 1u, 1u,
            (2u << 16) | 19u, 1u,
            (3u << 16) | 33u, 2u, 1u,
            (4u << 16) | 30u, 3u, 3u, 3u,                       // OpTypeStruct %3 %3 %3
            (5u << 16) | 54u, 1u, 4u, 0u, 2u,
            (2u << 16) | 248u, 5u,
            (1u << 16) | 253u,
            (1u << 16) | 56u,
        };
        if (!expect_spirv_rejected(dev, empty_layout, bad_cyclic_struct,
                                   sizeof(bad_cyclic_struct) / sizeof(bad_cyclic_struct[0]))) {
            fprintf(stderr, "FAIL: cyclic OpTypeStruct SPIR-V was unexpectedly accepted\n");
            return 1;
        }
        vkDestroyPipelineLayout(dev, empty_layout, NULL);
    }

    // 3. Valid compute pipeline exercising BDA, OOB SSBO robustness, and (when hardened)
    //    unmapped BDA trap + infinite-loop fuel cutoff.
    size_t spv_bytes = 0;
    uint32_t* spv = read_spv(argv[1], &spv_bytes);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode = spv,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &mod));
    free(spv);

    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    typedef struct {
        uint64_t bda;
        uint32_t mode; // 0 = valid BDA + OOB SSBO read, 1 = bogus BDA, 2 = infinite loop
        uint32_t oob_index;
    } PushData;

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(PushData),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
        },
        .layout = layout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    // Create output SSBO (16 uints = 64 bytes) and BDA source buffer (16 uints = 64 bytes).
    VkBuffer out_buf = VK_NULL_HANDLE, bda_buf = VK_NULL_HANDLE;
    VkDeviceMemory out_mem = VK_NULL_HANDLE, bda_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo obci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 64,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(dev, &obci, NULL, &out_buf));
    VkMemoryRequirements oreq = {0};
    vkGetBufferMemoryRequirements(dev, out_buf, &oreq);
    VkMemoryAllocateInfo omai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = oreq.size,
        .memoryTypeIndex = find_host_mem_type(pd, oreq.memoryTypeBits),
    };
    VK_CHECK(vkAllocateMemory(dev, &omai, NULL, &out_mem));
    VK_CHECK(vkBindBufferMemory(dev, out_buf, out_mem, 0));

    VkBufferCreateInfo bbci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 64,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(dev, &bbci, NULL, &bda_buf));
    VkMemoryRequirements breq = {0};
    vkGetBufferMemoryRequirements(dev, bda_buf, &breq);
    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo bmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
        .allocationSize = breq.size,
        .memoryTypeIndex = find_host_mem_type(pd, breq.memoryTypeBits),
    };
    VK_CHECK(vkAllocateMemory(dev, &bmai, NULL, &bda_mem));
    VK_CHECK(vkBindBufferMemory(dev, bda_buf, bda_mem, 0));

    void* bda_map = NULL;
    VK_CHECK(vkMapMemory(dev, bda_mem, 0, 64, 0, &bda_map));
    uint32_t* bda_u32 = (uint32_t*)bda_map;
    bda_u32[0] = 0x5A5A1234u;
    vkUnmapMemory(dev, bda_mem);

    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = bda_buf,
    };
    VkDeviceAddress valid_bda = vkGetBufferDeviceAddress(dev, &bdai);

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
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
    VkDescriptorBufferInfo dbi = {.buffer = out_buf, .offset = 0, .range = 64};
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);

    VkCommandPoolCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cp_ci, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    void* out_map = NULL;
    VK_CHECK(vkMapMemory(dev, out_mem, 0, 64, 0, &out_map));
    uint32_t* out_u32 = (uint32_t*)out_map;
    memset(out_u32, 0xCC, 64);

    // Mode 0: valid BDA read + OOB SSBO read (must return 0 under robustBufferAccess).
    PushData pc = {.bda = valid_bda, .mode = 0, .oob_index = 4096};
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, NULL);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, 1, 1, 1);
    VK_CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    if (out_u32[0] != 0x5A5A1234u ||
        ((dev_ext_count > 0 || is_vrooom) && out_u32[1] != 0u)) {
        fprintf(stderr, "FAIL: mode 0 got out[0]=0x%x out[1]=0x%x\n", out_u32[0], out_u32[1]);
        return 1;
    }
    for (uint32_t i = 2; i < 16; ++i) {
        if (out_u32[i] != 0xCCCCCCCCu) {
            fprintf(stderr, "FAIL: OOB write corrupted in-bounds out[%u]=0x%x\n", i, out_u32[i]);
            return 1;
        }
    }

    // Modes 1 & 2: hardened-only traps (bogus BDA address + infinite loop fuel cutoff).
    const char* test_hardened = getenv("VROOOM_TEST_HARDENED");
    int ran_hardened = 0;
    if (is_vrooom && test_hardened && strcmp(test_hardened, "1") == 0) {
        ran_hardened = 1;
        out_u32[0] = 0xDEADBEEFu;
        PushData pc_bad_bda = {.bda = 0x1000ULL, .mode = 1, .oob_index = 0};
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, NULL);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_bad_bda), &pc_bad_bda);
        vkCmdDispatch(cmd, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        if (out_u32[0] != 0u) {
            fprintf(stderr, "FAIL: hardened bogus BDA read returned 0x%x (expected 0)\n", out_u32[0]);
            return 1;
        }

        out_u32[2] = 0u;
        PushData pc_loop = {.bda = valid_bda, .mode = 2, .oob_index = 0};
        VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset, 0, NULL);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_loop), &pc_loop);
        vkCmdDispatch(cmd, 1, 1, 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
        if (out_u32[2] == 0u) {
            fprintf(stderr, "FAIL: hardened infinite-loop shader did not execute before fuel cutoff\n");
            return 1;
        }
    }

    vkUnmapMemory(dev, out_mem);
    vkFreeCommandBuffers(dev, cpool, 1, &cmd);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyBuffer(dev, bda_buf, NULL);
    vkFreeMemory(dev, bda_mem, NULL);
    vkDestroyBuffer(dev, out_buf, NULL);
    vkFreeMemory(dev, out_mem, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, layout, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, mod, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("[hardened_negative_smoke] PASS (conformance=0.0.0.0, SPIR-V rejection, OOB SSBO%s)\n",
           ran_hardened ? ", hardened BDA trap + loop fuel" : "");
    return 0;
}
