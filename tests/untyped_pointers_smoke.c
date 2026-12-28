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

// End-to-end test of VK_KHR_shader_untyped_pointers: the extension and its feature are reported
// together, a device can be created with them, and a compute shader that only uses untyped
// pointers gives the right results.
//
// glslang cannot emit these instructions, so the shader is embedded below its assembly. To
// rebuild it: spirv-as --target-env spv1.6 --preserve-numeric-ids, then zero the generator word.
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

#ifndef VK_KHR_shader_untyped_pointers
#define VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME "VK_KHR_shader_untyped_pointers"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR                 \
    ((VkStructureType)1000387000)
typedef struct VkPhysicalDeviceShaderUntypedPointersFeaturesKHR {
    VkStructureType sType;
    void* pNext;
    VkBool32 shaderUntypedPointers;
} VkPhysicalDeviceShaderUntypedPointersFeaturesKHR;
#endif

#define VK_CHECK(call)                                                         \
    do {                                                                       \
        VkResult _res = (call);                                                \
        if (_res != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s returned %d\n", #call, _res);            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL: " __VA_ARGS__);                             \
            fputc('\n', stderr);                                               \
            return 1;                                                          \
        }                                                                      \
    } while (0)

//                OpCapability Shader
//                OpCapability Int8
//                OpCapability StorageBuffer8BitAccess
//                OpCapability UntypedPointersKHR
//                OpExtension "SPV_KHR_untyped_pointers"
//                OpMemoryModel Logical GLSL450
//                OpEntryPoint GLCompute %main "main" %gid %in %out %res
//                OpExecutionMode %main LocalSize 64 1 1
//                OpDecorate %gid BuiltIn GlobalInvocationId
//                OpDecorate %bytes ArrayStride 1
//                OpDecorate %words ArrayStride 4
//                OpDecorate %Words Block
//                OpMemberDecorate %Words 0 Offset 0
//                OpDecorate %in DescriptorSet 0
//                OpDecorate %in Binding 0
//                OpDecorate %out DescriptorSet 0
//                OpDecorate %out Binding 1
//                OpDecorate %res DescriptorSet 0
//                OpDecorate %res Binding 2
//        %void = OpTypeVoid
//          %fn = OpTypeFunction %void
//        %uint = OpTypeInt 32 0
//       %uchar = OpTypeInt 8 0
//       %uvec3 = OpTypeVector %uint 3
// %ptr_in_uvec3 = OpTypePointer Input %uvec3
//         %gid = OpVariable %ptr_in_uvec3 Input
//          %u0 = OpConstant %uint 0
//          %u1 = OpConstant %uint 1
//         %u16 = OpConstant %uint 16
//         %u17 = OpConstant %uint 17
//        %u256 = OpConstant %uint 256
//        %u257 = OpConstant %uint 257
//       %bytes = OpTypeRuntimeArray %uchar
//       %words = OpTypeRuntimeArray %uint
//       %Words = OpTypeStruct %words
//         %ptr = OpTypeUntypedPointerKHR StorageBuffer
//          %in = OpUntypedVariableKHR %ptr StorageBuffer %Words
//         %out = OpUntypedVariableKHR %ptr StorageBuffer %Words
//         %res = OpUntypedVariableKHR %ptr StorageBuffer %Words
//        %main = OpFunction %void None %fn
//       %entry = OpLabel
//          %id = OpLoad %uvec3 %gid
//           %i = OpCompositeExtract %uint %id 0
//         %len = OpUMod %uint %i %u17
//         %off = OpIMul %uint %i %u16
//         %src = OpUntypedAccessChainKHR %ptr %bytes %in %off
//         %dst = OpUntypedAccessChainKHR %ptr %bytes %out %off
//                OpCopyMemorySized %dst %src %len
//          %pb = OpUntypedAccessChainKHR %ptr %bytes %in %i
//           %b = OpLoad %uchar %pb
//           %w = OpUConvert %uint %b
//          %pr = OpUntypedAccessChainKHR %ptr %Words %res %u0 %i
//                OpStore %pr %w
//       %total = OpUntypedAccessChainKHR %ptr %Words %res %u0 %u256
//         %old = OpAtomicIAdd %uint %total %u1 %u0 %len
//          %pl = OpUntypedAccessChainKHR %ptr %Words %res %u0 %u257
//      %length = OpUntypedArrayLengthKHR %uint %Words %in 0
//                OpStore %pl %length
//                OpReturn
//                OpFunctionEnd
static const uint32_t kShader[] = {
    0x07230203, 0x00010600, 0x00000000, 0x00000025, 0x00000000, 0x00020011,
    0x00000001, 0x00020011, 0x00000027, 0x00020011, 0x00001160, 0x00020011,
    0x00001179, 0x0008000a, 0x5f565053, 0x5f52484b, 0x79746e75, 0x5f646570,
    0x6e696f70, 0x73726574, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000005, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
    0x00000003, 0x00000004, 0x00000005, 0x00060010, 0x00000001, 0x00000011,
    0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x00000002, 0x0000000b,
    0x0000001c, 0x00040047, 0x00000006, 0x00000006, 0x00000001, 0x00040047,
    0x00000007, 0x00000006, 0x00000004, 0x00030047, 0x00000008, 0x00000002,
    0x00050048, 0x00000008, 0x00000000, 0x00000023, 0x00000000, 0x00040047,
    0x00000003, 0x00000022, 0x00000000, 0x00040047, 0x00000003, 0x00000021,
    0x00000000, 0x00040047, 0x00000004, 0x00000022, 0x00000000, 0x00040047,
    0x00000004, 0x00000021, 0x00000001, 0x00040047, 0x00000005, 0x00000022,
    0x00000000, 0x00040047, 0x00000005, 0x00000021, 0x00000002, 0x00020013,
    0x00000009, 0x00030021, 0x0000000a, 0x00000009, 0x00040015, 0x0000000b,
    0x00000020, 0x00000000, 0x00040015, 0x0000000c, 0x00000008, 0x00000000,
    0x00040017, 0x0000000d, 0x0000000b, 0x00000003, 0x00040020, 0x0000000e,
    0x00000001, 0x0000000d, 0x0004003b, 0x0000000e, 0x00000002, 0x00000001,
    0x0004002b, 0x0000000b, 0x0000000f, 0x00000000, 0x0004002b, 0x0000000b,
    0x00000010, 0x00000001, 0x0004002b, 0x0000000b, 0x00000011, 0x00000010,
    0x0004002b, 0x0000000b, 0x00000012, 0x00000011, 0x0004002b, 0x0000000b,
    0x00000013, 0x00000100, 0x0004002b, 0x0000000b, 0x00000014, 0x00000101,
    0x0003001d, 0x00000006, 0x0000000c, 0x0003001d, 0x00000007, 0x0000000b,
    0x0003001e, 0x00000008, 0x00000007, 0x00031141, 0x00000015, 0x0000000c,
    0x00051142, 0x00000015, 0x00000003, 0x0000000c, 0x00000008, 0x00051142,
    0x00000015, 0x00000004, 0x0000000c, 0x00000008, 0x00051142, 0x00000015,
    0x00000005, 0x0000000c, 0x00000008, 0x00050036, 0x00000009, 0x00000001,
    0x00000000, 0x0000000a, 0x000200f8, 0x00000016, 0x0004003d, 0x0000000d,
    0x00000017, 0x00000002, 0x00050051, 0x0000000b, 0x00000018, 0x00000017,
    0x00000000, 0x00050089, 0x0000000b, 0x00000019, 0x00000018, 0x00000012,
    0x00050084, 0x0000000b, 0x0000001a, 0x00000018, 0x00000011, 0x00061143,
    0x00000015, 0x0000001b, 0x00000006, 0x00000003, 0x0000001a, 0x00061143,
    0x00000015, 0x0000001c, 0x00000006, 0x00000004, 0x0000001a, 0x00040040,
    0x0000001c, 0x0000001b, 0x00000019, 0x00061143, 0x00000015, 0x0000001d,
    0x00000006, 0x00000003, 0x00000018, 0x0004003d, 0x0000000c, 0x0000001e,
    0x0000001d, 0x00040071, 0x0000000b, 0x0000001f, 0x0000001e, 0x00071143,
    0x00000015, 0x00000020, 0x00000008, 0x00000005, 0x0000000f, 0x00000018,
    0x0003003e, 0x00000020, 0x0000001f, 0x00071143, 0x00000015, 0x00000021,
    0x00000008, 0x00000005, 0x0000000f, 0x00000013, 0x000700ea, 0x0000000b,
    0x00000022, 0x00000021, 0x00000010, 0x0000000f, 0x00000019, 0x00071143,
    0x00000015, 0x00000023, 0x00000008, 0x00000005, 0x0000000f, 0x00000014,
    0x00061149, 0x0000000b, 0x00000024, 0x00000008, 0x00000003, 0x00000000,
    0x0003003e, 0x00000023, 0x00000024, 0x000100fd, 0x00010038,
};

enum {
    INVOCATIONS = 256,
    RECORD = 16,
    IN_BYTES = INVOCATIONS * RECORD,
    // Each buffer gets its own range of one allocation.
    IN_OFFSET = 0,
    OUT_OFFSET = 4096,
    RES_OFFSET = 8192,
    TOTAL_BYTES = 12288,
};

static int has_extension(VkPhysicalDevice pd) {
    static VkExtensionProperties exts[1024];
    uint32_t count = 1024;
    if (vkEnumerateDeviceExtensionProperties(pd, NULL, &count, exts) != VK_SUCCESS) {
        return 0;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(exts[i].extensionName, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME) == 0) {
            return 1;
        }
    }
    return 0;
}

int main(void) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom_untyped_pointers_smoke",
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

    // Extension and feature go together.
    VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untyped = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR,
    };
    VkPhysicalDeviceFeatures2 supported = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &untyped,
    };
    vkGetPhysicalDeviceFeatures2(pd, &supported);
    int ext = has_extension(pd);
    CHECK(ext == (untyped.shaderUntypedPointers == VK_TRUE),
          "extension reported: %d, shaderUntypedPointers: %u", ext, untyped.shaderUntypedPointers);
    if (!ext) {
        // Lavapipe and other drivers this suite is compared with may not have it.
        printf("[untyped_pointers] SKIP: not supported by this driver\n");
        vkDestroyInstance(inst, NULL);
        return 0;
    }

    VkPhysicalDeviceVulkan12Features v12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &untyped,
        .storageBuffer8BitAccess = VK_TRUE,
        .shaderInt8 = VK_TRUE,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char* ext_name = VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME;
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &v12,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = &ext_name,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = TOTAL_BYTES,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(pd, &mem_props);
    const VkMemoryPropertyFlags host =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t mem_type = 0;
    while (mem_type < mem_props.memoryTypeCount &&
           (!(req.memoryTypeBits >> mem_type & 1) ||
            (mem_props.memoryTypes[mem_type].propertyFlags & host) != host)) {
        ++mem_type;
    }
    CHECK(mem_type < mem_props.memoryTypeCount, "no host-coherent memory type");
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_type,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &mem));
    VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));
    void* mapped = NULL;
    VK_CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    uint8_t* in = (uint8_t*)mapped + IN_OFFSET;
    uint8_t* out = (uint8_t*)mapped + OUT_OFFSET;
    uint32_t* res = (uint32_t*)((uint8_t*)mapped + RES_OFFSET);
    for (uint32_t i = 0; i < IN_BYTES; ++i) {
        in[i] = (uint8_t)(i % 251 + 1);
    }
    memset(out, 0xff, IN_BYTES);
    memset(res, 0, TOTAL_BYTES - RES_OFFSET);

    VkDescriptorSetLayoutBinding bindings[3];
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dsl_ci, NULL, &dsl));
    VkPipelineLayoutCreateInfo pl_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &pl_ci, NULL, &pl));

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(kShader),
        .pCode = kShader,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    VkComputePipelineCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = sm,
                .pName = "main",
            },
        .layout = pl,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp_ci, NULL, &pipe));

    VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dp_ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dp_ci, NULL, &pool));
    VkDescriptorSetAllocateInfo ds_ai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &ds_ai, &set));
    VkDescriptorBufferInfo infos[3] = {
        {buf, IN_OFFSET, IN_BYTES},
        {buf, OUT_OFFSET, IN_BYTES},
        {buf, RES_OFFSET, TOTAL_BYTES - RES_OFFSET},
    };
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    };
    for (uint32_t i = 0; i < 3; ++i) {
        write.dstBinding = i;
        write.pBufferInfo = &infos[i];
        vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
    }

    VkCommandPoolCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cb, &begin));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, NULL);
    vkCmdDispatch(cb, INVOCATIONS / 64, 1, 1);
    VkMemoryBarrier to_host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                         1, &to_host, 0, NULL, 0, NULL);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    // Invocation i copied its first i % 17 bytes and read byte i of the input as a uchar.
    uint32_t total = 0;
    for (uint32_t i = 0; i < INVOCATIONS; ++i) {
        uint32_t len = i % 17;
        total += len;
        for (uint32_t b = 0; b < RECORD; ++b) {
            uint32_t at = i * RECORD + b;
            uint8_t want = b < len ? in[at] : 0xff;
            CHECK(out[at] == want, "invocation %u, byte %u: got %u, expected %u", i, b, out[at],
                  want);
        }
        CHECK(res[i] == in[i], "uchar load %u: got %u, expected %u", i, res[i], in[i]);
    }
    CHECK(res[256] == total, "atomic total: got %u, expected %u", res[256], total);
    CHECK(res[257] == IN_BYTES / 4, "array length: got %u, expected %u", res[257], IN_BYTES / 4);
    printf("[untyped_pointers] PASS! %u invocations copied %u bytes\n", INVOCATIONS, total);

    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, pool, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyBuffer(dev, buf, NULL);
    vkFreeMemory(dev, mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
