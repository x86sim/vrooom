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

// End-to-end Milestone 3d Vulkan 1.3 Texture & Buffer Gaps smoke test:
// - 1D, 3D (trilinear), Cube, CubeArray sampling & textureSize
// - VkComponentMapping swizzle
// - RGBA16F, RGBA8_SNORM, A2B10G10R10_UNORM, B10G11R11_UFLOAT formats
// - textureGrad, textureProjLod, textureGather, textureQueryLod
// - VkBufferView (UNIFORM_TEXEL_BUFFER + STORAGE_TEXEL_BUFFER)
// - VK_KHR_buffer_device_address + 8/16/64-bit & f16 buffer ops + BDA atomics
// - vkCmdDispatchIndirect, vkCmdDrawIndirect, vkCmdDrawIndexedIndirect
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

static uint16_t f32_to_f16(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp < -14) return sign;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (((uint16_t)(exp + 15)) << 10) | (uint16_t)(mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = (exp == 0 && mant == 0)
        ? sign
        : (sign | ((exp + 112u) << 23) | (mant << 13));
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static uint32_t encode_ufloat_n(float v, uint32_t mant_bits) {
    if (v <= 0.0f) return 0;
    uint16_t h = f32_to_f16(v);
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    return (exp << mant_bits) | (mant >> (10u - mant_bits));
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
    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
            ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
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
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
} ImgAlloc;

static ImgAlloc create_img(
    VkDevice dev, VkImageType itype, VkImageViewType vtype,
    uint32_t w, uint32_t h, uint32_t d, uint32_t mips, uint32_t layers,
    VkFormat fmt, VkImageCreateFlags flags, VkImageUsageFlags usage,
    VkComponentMapping swizzle) {
    ImgAlloc out = {0};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = flags,
        .imageType = itype,
        .format = fmt,
        .extent = {w, h, d},
        .mipLevels = mips,
        .arrayLayers = layers,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    assert(vkCreateImage(dev, &ici, NULL, &out.image) == VK_SUCCESS);
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(dev, out.image, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = 0,
    };
    assert(vkAllocateMemory(dev, &mai, NULL, &out.mem) == VK_SUCCESS);
    assert(vkBindImageMemory(dev, out.image, out.mem, 0) == VK_SUCCESS);
    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out.image,
        .viewType = vtype,
        .format = fmt,
        .components = swizzle,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = mips,
            .baseArrayLayer = 0,
            .layerCount = layers,
        },
    };
    assert(vkCreateImageView(dev, &ivci, NULL, &out.view) == VK_SUCCESS);
    return out;
}

static void destroy_img(VkDevice dev, ImgAlloc* img) {
    vkDestroyImageView(dev, img->view, NULL);
    vkDestroyImage(dev, img->image, NULL);
    vkFreeMemory(dev, img->mem, NULL);
}

// Host structs matching scalar layout of PayloadTail & BdaNode in tex_buf_gaps.comp
typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t atomic_acc;
    uint32_t pad;
} HostPayloadTail;

typedef struct __attribute__((packed)) {
    uint8_t  b8;
    uint8_t  pad0;
    int16_t  s16;
    uint16_t f16;
    uint16_t pad1;
    uint64_t u64;
    uint64_t tail_addr;
} HostBdaNode;

_Static_assert(sizeof(HostBdaNode) == 24, "HostBdaNode size must be 24 bytes");

int main(int argc, char** argv) {
    const char* spv_dir = argc > 1 ? argv[1] : getenv("VROOOM_SPV_DIR");
    if (!spv_dir || !spv_dir[0]) spv_dir = "/tmp";
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "vrooom-tex-buf-gaps-smoke",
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
    assert(pd_count >= 1);

    // Query Vulkan 1.2 + 1.3 features (BDA, 8-bit, 16-bit, float16, dynamic rendering)
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &f13,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f12,
    };
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    assert(f2.features.imageCubeArray == VK_TRUE);
    assert(f2.features.shaderInt64 == VK_TRUE);
    assert(f2.features.shaderInt16 == VK_TRUE);
    assert(f12.bufferDeviceAddress == VK_TRUE);
    assert(f12.storageBuffer8BitAccess == VK_TRUE);
    assert(f12.shaderFloat16 == VK_TRUE);
    assert(f12.shaderInt8 == VK_TRUE);
    assert(f13.dynamicRendering == VK_TRUE);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char* dev_exts[] = { "VK_KHR_buffer_device_address" };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkComponentMapping id_swiz = {0, 0, 0, 0};
    VkComponentMapping bgra1_swiz = {
        VK_COMPONENT_SWIZZLE_B,
        VK_COMPONENT_SWIZZLE_G,
        VK_COMPONENT_SWIZZLE_R,
        VK_COMPONENT_SWIZZLE_ONE,
    };

    // 1. 1D texture (2x1 RGBA8): [Red(1,0,0,1), Green(0,1,0,1)]
    ImgAlloc tex1d = create_img(dev, VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D,
        2, 1, 1, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, 0,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 2. 3D texture (2x2x2 RGBA8): z=0 slice is (1,0,0,1), z=1 slice is (0,0,1,1) -> center = (0.5,0,0.5,1)
    ImgAlloc tex3d = create_img(dev, VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D,
        2, 2, 2, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, 0,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 3. Cube texture (2x2x6 RGBA8): face 0 (+X) = (1, 0.5, 0, 1), face 5 (-Z) = (0, 0, 0.75, 1)
    ImgAlloc tex_cube = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE,
        2, 2, 1, 1, 6, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 4. CubeArray texture (2x2x12 RGBA8): cube0 +Y (layer 2) = (0.2, 0.8, 0, 1), cube1 +Y (layer 8) = (0.9, 0, 0.6, 1)
    ImgAlloc tex_cube_arr = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
        2, 2, 1, 1, 12, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 5. Swizzled 2D RGBA8 texture: raw (51, 102, 204, 153) = (0.2, 0.4, 0.8, 0.6) -> BGRA1 = (0.8, 0.4, 0.2, 1.0)
    ImgAlloc tex_swiz = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        2, 2, 1, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, 0,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, bgra1_swiz);
    // 6. RGBA16F mipmapped texture (4x4, 3 mips): mip0 = (2.5, -1.5, 0.25, 4.0), mip1 = (6.0, 7.0, 8.0, 9.0)
    ImgAlloc tex_f16 = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        4, 4, 1, 3, 1, VK_FORMAT_R16G16B16A16_SFLOAT, 0,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 7. RGBA8_SNORM (2x2): (-127, 64, -64, 127) -> (-1.0, 0.5039, -0.5039, 1.0)
    ImgAlloc tex_snorm = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        2, 2, 1, 1, 1, VK_FORMAT_R8G8B8A8_SNORM, 0,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 8. A2B10G10R10_UNORM (2x2): R=1023, G=512, B=256, A=2 -> (1.0, 0.5005, 0.2502, 0.6667)
    ImgAlloc tex_a2b10 = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        2, 2, 1, 1, 1, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 0,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 9. B10G11R11_UFLOAT (2x2): (1.5, 2.25, 3.5)
    ImgAlloc tex_b10g11 = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        2, 2, 1, 1, 1, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 10. Gather 2x2 R32_SFLOAT: [1, 2; 3, 4]
    ImgAlloc tex_gather = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        2, 2, 1, 1, 1, VK_FORMAT_R32_SFLOAT, 0,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, id_swiz);
    // 11. RGBA16F color render target (16x16) for indirect draw tests!
    ImgAlloc rt_f16 = create_img(dev, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D,
        16, 16, 1, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, 0,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, id_swiz);

    // Staging buffer for all texture uploads
    BufAlloc staging = create_buf(dev, 8192, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    uint8_t* sp = (uint8_t*)staging.mapped;
    uint32_t off_1d = 0;
    uint8_t d1d[8] = { 255, 0, 0, 255,  0, 255, 0, 255 };
    memcpy(sp + off_1d, d1d, sizeof(d1d));

    uint32_t off_3d = 64;
    for (int i = 0; i < 4; ++i) {
        sp[off_3d + i * 4 + 0] = 255; sp[off_3d + i * 4 + 1] = 0;
        sp[off_3d + i * 4 + 2] = 0;   sp[off_3d + i * 4 + 3] = 255;
    }
    for (int i = 4; i < 8; ++i) {
        sp[off_3d + i * 4 + 0] = 0;   sp[off_3d + i * 4 + 1] = 0;
        sp[off_3d + i * 4 + 2] = 255; sp[off_3d + i * 4 + 3] = 255;
    }

    uint32_t off_cube = 256;
    for (int face = 0; face < 6; ++face) {
        uint8_t r = (face == 0) ? 255 : 0;
        uint8_t g = (face == 0) ? 128 : 0;
        uint8_t b = (face == 5) ? 191 : 0;
        for (int p = 0; p < 4; ++p) {
            size_t o = off_cube + (size_t)(face * 16 + p * 4);
            sp[o + 0] = r; sp[o + 1] = g; sp[o + 2] = b; sp[o + 3] = 255;
        }
    }

    uint32_t off_cube_arr = 512;
    for (int l = 0; l < 12; ++l) {
        uint8_t r = (l == 2) ? 51 : (l == 8) ? 230 : 0;
        uint8_t g = (l == 2) ? 204 : 0;
        uint8_t b = (l == 8) ? 153 : 0;
        for (int p = 0; p < 4; ++p) {
            size_t o = off_cube_arr + (size_t)(l * 16 + p * 4);
            sp[o + 0] = r; sp[o + 1] = g; sp[o + 2] = b; sp[o + 3] = 255;
        }
    }

    uint32_t off_swiz = 1024;
    for (int p = 0; p < 4; ++p) {
        size_t o = off_swiz + (size_t)(p * 4);
        sp[o + 0] = 51; sp[o + 1] = 102; sp[o + 2] = 204; sp[o + 3] = 153;
    }

    uint32_t off_f16_m0 = 1280;
    uint16_t m0_px[4] = { f32_to_f16(2.5f), f32_to_f16(-1.5f), f32_to_f16(0.25f), f32_to_f16(4.0f) };
    for (int p = 0; p < 16; ++p) memcpy(sp + off_f16_m0 + p * 8, m0_px, 8);
    uint32_t off_f16_m1 = 1536;
    uint16_t m1_px[4] = { f32_to_f16(6.0f), f32_to_f16(7.0f), f32_to_f16(8.0f), f32_to_f16(9.0f) };
    for (int p = 0; p < 4; ++p) memcpy(sp + off_f16_m1 + p * 8, m1_px, 8);

    uint32_t off_snorm = 1792;
    int8_t sn_px[4] = { -127, 64, -64, 127 };
    for (int p = 0; p < 4; ++p) memcpy(sp + off_snorm + p * 4, sn_px, 4);

    uint32_t off_a2b10 = 2048;
    uint32_t a2b10_px = 1023u | (512u << 10) | (256u << 20) | (2u << 30);
    for (int p = 0; p < 4; ++p) memcpy(sp + off_a2b10 + p * 4, &a2b10_px, 4);

    uint32_t off_b10g11 = 2304;
    uint32_t b10g11_px = encode_ufloat_n(1.5f, 6)
        | (encode_ufloat_n(2.25f, 6) << 11)
        | (encode_ufloat_n(3.5f, 5) << 22);
    for (int p = 0; p < 4; ++p) memcpy(sp + off_b10g11 + p * 4, &b10g11_px, 4);

    uint32_t off_gather = 2560;
    float gather_px[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    memcpy(sp + off_gather, gather_px, sizeof(gather_px));

    // Uniform + storage texel buffers (VkBufferView)
    BufAlloc tb_in = create_buf(dev, 64, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT);
    float tb_in_vals[8] = { 1.0f, 2.0f, 3.0f, 4.0f,  10.0f, 20.0f, 30.0f, 40.0f };
    memcpy(tb_in.mapped, tb_in_vals, sizeof(tb_in_vals));
    BufAlloc tb_out = create_buf(dev, 64, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT);

    VkBufferView bv_in = VK_NULL_HANDLE, bv_out = VK_NULL_HANDLE;
    VkBufferViewCreateInfo bvci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
        .buffer = tb_in.buf,
        .format = VK_FORMAT_R32G32B32A32_SFLOAT,
        .offset = 0,
        .range = 64,
    };
    VK_CHECK(vkCreateBufferView(dev, &bvci, NULL, &bv_in));
    bvci.buffer = tb_out.buf;
    VK_CHECK(vkCreateBufferView(dev, &bvci, NULL, &bv_out));

    // Output SSBO, Indirect Dispatch Buffer, Indirect Draw Buffers, Index Buffer, Readback Buffer
    BufAlloc out_ssbo = create_buf(dev, 16 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufAlloc disp_ind = create_buf(dev, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    VkDispatchIndirectCommand disp_cmd = { 1, 1, 1 };
    memcpy(disp_ind.mapped, &disp_cmd, sizeof(disp_cmd));

    BufAlloc draw_ind = create_buf(dev, 64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    BufAlloc draw_idx_ind = create_buf(dev, 64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    VkDrawIndexedIndirectCommand idx_cmd = {
        .indexCount = 6,
        .instanceCount = 1,
        .firstIndex = 0,
        .vertexOffset = 3,
        .firstInstance = 0,
    };
    memcpy(draw_idx_ind.mapped, &idx_cmd, sizeof(idx_cmd));

    BufAlloc ib = create_buf(dev, 64, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    uint16_t indices[6] = { 0, 1, 2, 0, 2, 3 };
    memcpy(ib.mapped, indices, sizeof(indices));

    BufAlloc rt_readback = create_buf(dev, 16 * 16 * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // BDA buffers (PayloadTail + array of 2 BdaNodes)
    BufAlloc bda_tail = create_buf(dev, 64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    BufAlloc bda_nodes = create_buf(dev, 64,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);

    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = bda_tail.buf,
    };
    uint64_t tail_addr = vkGetBufferDeviceAddress(dev, &bdai);
    bdai.buffer = bda_nodes.buf;
    uint64_t nodes_addr = vkGetBufferDeviceAddress(dev, &bdai);
    assert(tail_addr != 0 && nodes_addr != 0);

    HostPayloadTail* h_tail = (HostPayloadTail*)bda_tail.mapped;
    h_tail->magic = 0x0000000100001000ULL;
    h_tail->atomic_acc = 100u;

    HostBdaNode* h_nodes = (HostBdaNode*)bda_nodes.mapped;
    h_nodes[0].b8 = 200;
    h_nodes[0].s16 = -500;
    h_nodes[0].f16 = f32_to_f16(3.5f);
    h_nodes[0].u64 = 0x0000000200000234ULL;
    h_nodes[0].tail_addr = tail_addr;

    h_nodes[1].b8 = 77;
    h_nodes[1].s16 = -123;
    h_nodes[1].f16 = f32_to_f16(1.25f);
    h_nodes[1].u64 = 0;
    h_nodes[1].tail_addr = 0;

    // Linear + nearest samplers
    VkSampler samp_linear = VK_NULL_HANDLE;
    VkSamplerCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxLod = 10.0f,
    };
    VK_CHECK(vkCreateSampler(dev, &sci, NULL, &samp_linear));

    // Compute descriptor set layout (bindings 0..13)
    VkDescriptorSetLayoutBinding cs_binds[14] = {0};
    for (uint32_t b = 0; b <= 9; ++b) {
        cs_binds[b].binding = b;
        cs_binds[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        cs_binds[b].descriptorCount = 1;
        cs_binds[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    cs_binds[10] = (VkDescriptorSetLayoutBinding){ 10, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    cs_binds[11] = (VkDescriptorSetLayoutBinding){ 11, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    cs_binds[12] = (VkDescriptorSetLayoutBinding){ 12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    cs_binds[13] = (VkDescriptorSetLayoutBinding){ 13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };

    VkDescriptorSetLayout cs_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 14,
        .pBindings = cs_binds,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &cs_dsl));

    VkDescriptorSetLayoutBinding fs_bind = {
        0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL
    };
    VkDescriptorSetLayout fs_dsl = VK_NULL_HANDLE;
    dslci.bindingCount = 1;
    dslci.pBindings = &fs_bind;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &fs_dsl));

    VkDescriptorPoolSize pool_sizes[4] = {
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 2 },
        { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 2 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 },
    };
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 4,
        .poolSizeCount = 4,
        .pPoolSizes = pool_sizes,
    };
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));

    VkDescriptorSet cs_ds = VK_NULL_HANDLE, fs_ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp,
        .descriptorSetCount = 1,
        .pSetLayouts = &cs_dsl,
    };
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &cs_ds));
    dsai.pSetLayouts = &fs_dsl;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &fs_ds));

    VkImageView cs_views[10] = {
        tex1d.view, tex3d.view, tex_cube.view, tex_cube_arr.view, tex_swiz.view,
        tex_f16.view, tex_snorm.view, tex_a2b10.view, tex_b10g11.view, tex_gather.view,
    };
    VkDescriptorImageInfo img_infos[10];
    VkWriteDescriptorSet writes[15] = {0};
    for (uint32_t b = 0; b < 10; ++b) {
        img_infos[b] = (VkDescriptorImageInfo){
            .sampler = samp_linear,
            .imageView = cs_views[b],
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        writes[b] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = cs_ds,
            .dstBinding = b,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &img_infos[b],
        };
    }
    writes[10] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = cs_ds,
        .dstBinding = 10,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
        .pTexelBufferView = &bv_in,
    };
    writes[11] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = cs_ds,
        .dstBinding = 11,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
        .pTexelBufferView = &bv_out,
    };
    VkDescriptorBufferInfo bi_out = { out_ssbo.buf, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo bi_ind = { draw_ind.buf, 0, VK_WHOLE_SIZE };
    writes[12] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = cs_ds,
        .dstBinding = 12,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &bi_out,
    };
    writes[13] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = cs_ds,
        .dstBinding = 13,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &bi_ind,
    };
    writes[14] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = fs_ds,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &img_infos[5], // tex_f16 (4x4, 3 mips)
    };
    vkUpdateDescriptorSets(dev, 15, writes, 0, NULL);

    // Pipelines
    char spv_path[512];
    size_t cs_sz = 0, vs_sz = 0, fs_sz = 0;
    snprintf(spv_path, sizeof(spv_path), "%s/tex_buf_gaps.comp.spv", spv_dir);
    uint32_t* cs_spv = read_spv(spv_path, &cs_sz);
    snprintf(spv_path, sizeof(spv_path), "%s/indirect_tri.vert.spv", spv_dir);
    uint32_t* vs_spv = read_spv(spv_path, &vs_sz);
    snprintf(spv_path, sizeof(spv_path), "%s/indirect_tri.frag.spv", spv_dir);
    uint32_t* fs_spv = read_spv(spv_path, &fs_sz);

    VkShaderModule cs_mod, vs_mod, fs_mod;
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smci.codeSize = cs_sz; smci.pCode = cs_spv; VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &cs_mod));
    smci.codeSize = vs_sz; smci.pCode = vs_spv; VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &vs_mod));
    smci.codeSize = fs_sz; smci.pCode = fs_spv; VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &fs_mod));

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 };
    VkPipelineLayout cs_pl = VK_NULL_HANDLE, gfx_pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &cs_dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &cs_pl));
    plci.pSetLayouts = &fs_dsl;
    plci.pushConstantRangeCount = 0;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &gfx_pl));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = cs_mod,
            .pName = "main",
        },
        .layout = cs_pl,
    };
    VkPipeline cs_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &cs_pipe));

    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main" },
    };
    VkPipelineVertexInputStateCreateInfo vis = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ias = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = { 0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f };
    VkRect2D sc = { {0, 0}, {16, 16} };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xF };
    VkPipelineColorBlendStateCreateInfo cbs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba,
    };
    VkFormat rt_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkPipelineRenderingCreateInfo prci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &rt_fmt,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &prci,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vis,
        .pInputAssemblyState = &ias,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pColorBlendState = &cbs,
        .layout = gfx_pl,
    };
    VkPipeline gfx_pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &gfx_pipe));

    // Command pool & buffer
    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cmdpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    VK_CHECK(vkCreateCommandPool(dev, &cmdpci, NULL, &cp));
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    VkCommandBufferBeginInfo cbbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));

    // Upload all textures via vkCmdCopyBufferToImage (including 3D depth slices & Cube/CubeArray layers!)
    VkBufferImageCopy r = {0};
    r.imageSubresource = (VkImageSubresourceLayers){ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    r.bufferOffset = off_1d; r.imageExtent = (VkExtent3D){ 2, 1, 1 };
    vkCmdCopyBufferToImage(cb, staging.buf, tex1d.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    r.bufferOffset = off_3d; r.imageExtent = (VkExtent3D){ 2, 2, 2 };
    vkCmdCopyBufferToImage(cb, staging.buf, tex3d.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    r.bufferOffset = off_cube; r.imageExtent = (VkExtent3D){ 2, 2, 1 }; r.imageSubresource.layerCount = 6;
    vkCmdCopyBufferToImage(cb, staging.buf, tex_cube.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    r.bufferOffset = off_cube_arr; r.imageExtent = (VkExtent3D){ 2, 2, 1 }; r.imageSubresource.layerCount = 12;
    vkCmdCopyBufferToImage(cb, staging.buf, tex_cube_arr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    r.imageSubresource.layerCount = 1;
    r.bufferOffset = off_swiz; r.imageExtent = (VkExtent3D){ 2, 2, 1 };
    vkCmdCopyBufferToImage(cb, staging.buf, tex_swiz.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    r.bufferOffset = off_f16_m0; r.imageExtent = (VkExtent3D){ 4, 4, 1 }; r.imageSubresource.mipLevel = 0;
    vkCmdCopyBufferToImage(cb, staging.buf, tex_f16.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    r.bufferOffset = off_f16_m1; r.imageExtent = (VkExtent3D){ 2, 2, 1 }; r.imageSubresource.mipLevel = 1;
    vkCmdCopyBufferToImage(cb, staging.buf, tex_f16.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    r.imageSubresource.mipLevel = 0;

    r.bufferOffset = off_snorm; r.imageExtent = (VkExtent3D){ 2, 2, 1 };
    vkCmdCopyBufferToImage(cb, staging.buf, tex_snorm.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    r.bufferOffset = off_a2b10; r.imageExtent = (VkExtent3D){ 2, 2, 1 };
    vkCmdCopyBufferToImage(cb, staging.buf, tex_a2b10.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    r.bufferOffset = off_b10g11; r.imageExtent = (VkExtent3D){ 2, 2, 1 };
    vkCmdCopyBufferToImage(cb, staging.buf, tex_b10g11.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    r.bufferOffset = off_gather; r.imageExtent = (VkExtent3D){ 2, 2, 1 };
    vkCmdCopyBufferToImage(cb, staging.buf, tex_gather.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);

    // Compute pass via vkCmdDispatchIndirect!
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cs_pl, 0, 1, &cs_ds, 0, NULL);
    vkCmdPushConstants(cb, cs_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &nodes_addr);
    vkCmdDispatchIndirect(cb, disp_ind.buf, 0);

    // Dynamic rendering graphics pass onto RGBA16F target using vkCmdDrawIndirect + vkCmdDrawIndexedIndirect!
    VkRenderingAttachmentInfo color_att = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = rt_f16.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } } },
    };
    VkRenderingInfo ri = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = { {0, 0}, {16, 16} },
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_att,
    };
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pl, 0, 1, &fs_ds, 0, NULL);
    // Draw 1: Fullscreen triangle with parameters written by compute shader!
    vkCmdDrawIndirect(cb, draw_ind.buf, 0, 1, sizeof(VkDrawIndirectCommand));
    // Draw 2: Center quad [4..12, 4..12] via vkCmdDrawIndexedIndirect!
    vkCmdBindIndexBuffer(cb, ib.buf, 0, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexedIndirect(cb, draw_idx_ind.buf, 0, 1, sizeof(VkDrawIndexedIndirectCommand));
    vkCmdEndRendering(cb);

    r.bufferOffset = 0; r.imageExtent = (VkExtent3D){ 16, 16, 1 };
    vkCmdCopyImageToBuffer(cb, rt_f16.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rt_readback.buf, 1, &r);

    VK_CHECK(vkEndCommandBuffer(cb));

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue));

    // Verify all 16 compute results!
    const float* res = (const float*)out_ssbo.mapped;
    // 0: 1D linear midway between Red and Green -> (0.5, 0.5, 0, 1)
    CHECK_NEAR(res[0 * 4 + 0], 0.5f, 1e-3f, "1D.r");
    CHECK_NEAR(res[0 * 4 + 1], 0.5f, 1e-3f, "1D.g");
    CHECK_NEAR(res[0 * 4 + 2], 0.0f, 1e-3f, "1D.b");
    // 1: 3D trilinear midway between Red (z=0) and Blue (z=1) -> (0.5, 0, 0.5, 1)
    CHECK_NEAR(res[1 * 4 + 0], 0.5f, 1e-3f, "3D.r");
    CHECK_NEAR(res[1 * 4 + 1], 0.0f, 1e-3f, "3D.g");
    CHECK_NEAR(res[1 * 4 + 2], 0.5f, 1e-3f, "3D.b");
    // 2: Cube +X (1, 0.5, 0, 1) and -Z (0, 0, 191/255, 1)
    CHECK_NEAR(res[2 * 4 + 0], 1.0f, 1e-2f, "Cube.+X.r");
    CHECK_NEAR(res[2 * 4 + 1], 128.0f / 255.0f, 1e-2f, "Cube.+X.g");
    CHECK_NEAR(res[2 * 4 + 2], 191.0f / 255.0f, 1e-2f, "Cube.-Z.b");
    // 3: CubeArray layer 0 (+Y) & layer 1 (+Y)
    CHECK_NEAR(res[3 * 4 + 0], 51.0f / 255.0f, 1e-2f, "CubeArr.0.r");
    CHECK_NEAR(res[3 * 4 + 1], 204.0f / 255.0f, 1e-2f, "CubeArr.0.g");
    CHECK_NEAR(res[3 * 4 + 2], 230.0f / 255.0f, 1e-2f, "CubeArr.1.r");
    CHECK_NEAR(res[3 * 4 + 3], 153.0f / 255.0f, 1e-2f, "CubeArr.1.b");
    // 4: Swizzle BGRA1 -> (0.8, 0.4, 0.2, 1.0)
    CHECK_NEAR(res[4 * 4 + 0], 0.8f, 1e-2f, "Swiz.r");
    CHECK_NEAR(res[4 * 4 + 1], 0.4f, 1e-2f, "Swiz.g");
    CHECK_NEAR(res[4 * 4 + 2], 0.2f, 1e-2f, "Swiz.b");
    CHECK_NEAR(res[4 * 4 + 3], 1.0f, 1e-4f, "Swiz.a");
    // 5: RGBA16F HDR
    CHECK_NEAR(res[5 * 4 + 0], 2.5f, 1e-3f, "F16.r");
    CHECK_NEAR(res[5 * 4 + 1], -1.5f, 1e-3f, "F16.g");
    CHECK_NEAR(res[5 * 4 + 2], 0.25f, 1e-3f, "F16.b");
    CHECK_NEAR(res[5 * 4 + 3], 4.0f, 1e-3f, "F16.a");
    // 6: RGBA8_SNORM
    CHECK_NEAR(res[6 * 4 + 0], -1.0f, 1e-2f, "SNORM.r");
    CHECK_NEAR(res[6 * 4 + 1], 64.0f / 127.0f, 1e-2f, "SNORM.g");
    CHECK_NEAR(res[6 * 4 + 2], -64.0f / 127.0f, 1e-2f, "SNORM.b");
    CHECK_NEAR(res[6 * 4 + 3], 1.0f, 1e-2f, "SNORM.a");
    // 7: A2B10G10R10_UNORM
    CHECK_NEAR(res[7 * 4 + 0], 1.0f, 1e-3f, "A2B10.r");
    CHECK_NEAR(res[7 * 4 + 1], 512.0f / 1023.0f, 1e-3f, "A2B10.g");
    CHECK_NEAR(res[7 * 4 + 2], 256.0f / 1023.0f, 1e-3f, "A2B10.b");
    CHECK_NEAR(res[7 * 4 + 3], 2.0f / 3.0f, 1e-3f, "A2B10.a");
    // 8: B10G11R11_UFLOAT
    CHECK_NEAR(res[8 * 4 + 0], 1.5f, 1e-2f, "B10G11.r");
    CHECK_NEAR(res[8 * 4 + 1], 2.25f, 1e-2f, "B10G11.g");
    CHECK_NEAR(res[8 * 4 + 2], 3.5f, 1e-2f, "B10G11.b");
    // 9: textureGather CCW order (3, 4, 2, 1)
    CHECK_NEAR(res[9 * 4 + 0], 3.0f, 1e-4f, "Gather.r");
    CHECK_NEAR(res[9 * 4 + 1], 4.0f, 1e-4f, "Gather.g");
    CHECK_NEAR(res[9 * 4 + 2], 2.0f, 1e-4f, "Gather.b");
    CHECK_NEAR(res[9 * 4 + 3], 1.0f, 1e-4f, "Gather.a");
    // 10: textureGrad selecting mip 1 (6, 7, 8, 9)
    CHECK_NEAR(res[10 * 4 + 0], 6.0f, 1e-3f, "Grad.r");
    CHECK_NEAR(res[10 * 4 + 1], 7.0f, 1e-3f, "Grad.g");
    CHECK_NEAR(res[10 * 4 + 2], 8.0f, 1e-3f, "Grad.b");
    CHECK_NEAR(res[10 * 4 + 3], 9.0f, 1e-3f, "Grad.a");
    // 11: textureProjLod == swizzled (0.8, 0.4, 0.2, 1.0)
    CHECK_NEAR(res[11 * 4 + 0], 0.8f, 1e-2f, "Proj.r");
    CHECK_NEAR(res[11 * 4 + 1], 0.4f, 1e-2f, "Proj.g");
    CHECK_NEAR(res[11 * 4 + 2], 0.2f, 1e-2f, "Proj.b");
    // 12: BufferView texelFetch + imageStore -> (11, 22, 33, 44)
    const float* tb_out_f = (const float*)tb_out.mapped;
    for (int c = 0; c < 4; ++c) {
        CHECK_NEAR(res[12 * 4 + c], (float)((c + 1) * 11), 1e-4f, "TexelBuf.ssbo");
        CHECK_NEAR(tb_out_f[c], (float)((c + 1) * 11), 1e-4f, "TexelBuf.out");
    }
    // 13: BDA reads + writes + pointer chasing + 8/16/64-bit + BDA atomic!
    CHECK_NEAR(res[13 * 4 + 0], 200.0f, 1e-4f, "BDA.v8");
    CHECK_NEAR(res[13 * 4 + 1], -500.0f, 1e-4f, "BDA.v16");
    CHECK_NEAR(res[13 * 4 + 2], 3.5f, 1e-3f, "BDA.vf16");
    CHECK_NEAR(res[13 * 4 + 3], (float)0x1234u, 1e-3f, "BDA.v64lo");
    assert(h_nodes[0].b8 == 205);
    assert(h_nodes[0].s16 == -510);
    CHECK_NEAR(f16_to_f32(h_nodes[0].f16), 7.0f, 1e-3f, "BDA.f16_written");
    assert(h_nodes[0].u64 == 0x0000000300001234ULL);
    assert(h_tail->atomic_acc == 142u);
    // 14: BDA array indexing (base_node[1])
    CHECK_NEAR(res[14 * 4 + 0], 77.0f, 1e-4f, "BDA[1].b8");
    CHECK_NEAR(res[14 * 4 + 1], -123.0f, 1e-4f, "BDA[1].s16");
    CHECK_NEAR(res[14 * 4 + 2], 1.25f, 1e-3f, "BDA[1].f16");
    // 15: textureSize on 3D (depth=2), CubeArray (layers/6=2), Buffer (4 texels)
    CHECK_NEAR(res[15 * 4 + 0], 2.0f, 1e-4f, "Size.3d.z");
    CHECK_NEAR(res[15 * 4 + 1], 2.0f, 1e-4f, "Size.cubearr.z");
    CHECK_NEAR(res[15 * 4 + 2], 4.0f, 1e-4f, "Size.buf");

    // Verify RGBA16F indirect graphics render target!
    const uint16_t* rt = (const uint16_t*)rt_readback.mapped;
    // Corner pixel (1,1): covered only by Draw 1 (vkCmdDrawIndirect) -> (0.25, 0.75, 0.0, 1.5)
    size_t corner = (1 * 16 + 1) * 4;
    CHECK_NEAR(f16_to_f32(rt[corner + 0]), 0.25f, 1e-2f, "DrawInd.r");
    CHECK_NEAR(f16_to_f32(rt[corner + 1]), 0.75f, 1e-2f, "DrawInd.g");
    CHECK_NEAR(f16_to_f32(rt[corner + 2]), 0.0f, 1e-2f, "DrawInd.qlod");
    CHECK_NEAR(f16_to_f32(rt[corner + 3]), 1.5f, 1e-2f, "DrawInd.a");
    // Center pixel (8,8): overwritten by Draw 2 (vkCmdDrawIndexedIndirect) -> (0.9, 0.1, 0.0, 1.5)
    size_t center = (8 * 16 + 8) * 4;
    CHECK_NEAR(f16_to_f32(rt[center + 0]), 0.9f, 1e-2f, "DrawIdxInd.r");
    CHECK_NEAR(f16_to_f32(rt[center + 1]), 0.1f, 1e-2f, "DrawIdxInd.g");
    CHECK_NEAR(f16_to_f32(rt[center + 3]), 1.5f, 1e-2f, "DrawIdxInd.a");

    printf("PASS: tex_buf_gaps_smoke (1D/3D/Cube/CubeArr/Swizzle/f16/SNORM/10b/11b/Gather/Grad/Proj/QueryLod/BufferView/BDA/8-16-64b/Indirect)!\n");

    free(cs_spv); free(vs_spv); free(fs_spv);
    vkDestroyCommandPool(dev, cp, NULL);
    vkDestroyPipeline(dev, cs_pipe, NULL);
    vkDestroyPipeline(dev, gfx_pipe, NULL);
    vkDestroyPipelineLayout(dev, cs_pl, NULL);
    vkDestroyPipelineLayout(dev, gfx_pl, NULL);
    vkDestroyShaderModule(dev, cs_mod, NULL);
    vkDestroyShaderModule(dev, vs_mod, NULL);
    vkDestroyShaderModule(dev, fs_mod, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyDescriptorSetLayout(dev, cs_dsl, NULL);
    vkDestroyDescriptorSetLayout(dev, fs_dsl, NULL);
    vkDestroySampler(dev, samp_linear, NULL);
    vkDestroyBufferView(dev, bv_in, NULL);
    vkDestroyBufferView(dev, bv_out, NULL);
    destroy_buf(dev, &staging);
    destroy_buf(dev, &tb_in);
    destroy_buf(dev, &tb_out);
    destroy_buf(dev, &out_ssbo);
    destroy_buf(dev, &disp_ind);
    destroy_buf(dev, &draw_ind);
    destroy_buf(dev, &draw_idx_ind);
    destroy_buf(dev, &ib);
    destroy_buf(dev, &rt_readback);
    destroy_buf(dev, &bda_tail);
    destroy_buf(dev, &bda_nodes);
    destroy_img(dev, &tex1d);
    destroy_img(dev, &tex3d);
    destroy_img(dev, &tex_cube);
    destroy_img(dev, &tex_cube_arr);
    destroy_img(dev, &tex_swiz);
    destroy_img(dev, &tex_f16);
    destroy_img(dev, &tex_snorm);
    destroy_img(dev, &tex_a2b10);
    destroy_img(dev, &tex_b10g11);
    destroy_img(dev, &tex_gather);
    destroy_img(dev, &rt_f16);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return 0;
}
