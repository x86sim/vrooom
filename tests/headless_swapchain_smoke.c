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

// End-to-end headless swapchain lifecycle test:
//   create VK_EXT_headless_surface -> query capabilities/formats/modes ->
//   create 64x64 swapchain -> acquire -> clear -> copy readback -> verify ->
//   present -> recreate/resize 96x48 with oldSwapchain -> acquire -> clear ->
//   verify -> present -> destroy cleanly.
// Also exercises VK_EXT_border_color_swizzle sampler creation when supported.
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

static int has_instance_ext(const char* name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(NULL, &count, NULL) != VK_SUCCESS) {
        return 0;
    }
    VkExtensionProperties* exts =
        (VkExtensionProperties*)calloc(count ? count : 1, sizeof(VkExtensionProperties));
    if (!exts) return 0;
    vkEnumerateInstanceExtensionProperties(NULL, &count, exts);
    int found = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) {
            found = 1;
            break;
        }
    }
    free(exts);
    return found;
}

static int has_device_ext(VkPhysicalDevice pd, const char* name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, NULL, &count, NULL) != VK_SUCCESS) {
        return 0;
    }
    VkExtensionProperties* exts =
        (VkExtensionProperties*)calloc(count ? count : 1, sizeof(VkExtensionProperties));
    if (!exts) return 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &count, exts);
    int found = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) {
            found = 1;
            break;
        }
    }
    free(exts);
    return found;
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

static int run_swapchain_pass(
    VkPhysicalDevice pd,
    VkDevice dev,
    VkQueue queue,
    VkCommandPool pool,
    VkSwapchainKHR swapchain,
    uint32_t width,
    uint32_t height,
    const float clear_rgba[4],
    const uint8_t expect_rgba[4]) {
    uint32_t img_count = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &img_count, NULL));
    if (img_count < 2) {
        fprintf(stderr, "FAIL: swapchain image count %u < 2\n", img_count);
        return 1;
    }
    VkImage* images = (VkImage*)calloc(img_count, sizeof(VkImage));
    VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &img_count, images));

    VkDeviceSize rb_size = (VkDeviceSize)width * height * 4;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = rb_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer rb_buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &rb_buf));
    VkMemoryRequirements req = {0};
    vkGetBufferMemoryRequirements(dev, rb_buf, &req);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = find_host_mem_type(pd, req.memoryTypeBits),
    };
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &rb_mem));
    VK_CHECK(vkBindBufferMemory(dev, rb_buf, rb_mem, 0));

    VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore acq_sem = VK_NULL_HANDLE;
    VkSemaphore ren_sem = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &acq_sem));
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &ren_sem));

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));

    uint32_t img_idx = UINT32_MAX;
    VK_CHECK(vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq_sem, VK_NULL_HANDLE, &img_idx));
    if (img_idx >= img_count) {
        fprintf(stderr, "FAIL: acquired out-of-range image index %u/%u\n", img_idx, img_count);
        return 1;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    VkImageSubresourceRange range = {
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    VkImageMemoryBarrier to_dst = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = images[img_idx],
        .subresourceRange = range,
    };
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, NULL, 0, NULL, 1, &to_dst);

    VkClearColorValue ccv = {0};
    memcpy(ccv.float32, clear_rgba, sizeof(ccv.float32));
    vkCmdClearColorImage(cmd, images[img_idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &ccv, 1, &range);

    VkImageMemoryBarrier to_src = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = images[img_idx],
        .subresourceRange = range,
    };
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, NULL, 0, NULL, 1, &to_src);

    VkBufferImageCopy region = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {width, height, 1},
    };
    vkCmdCopyImageToBuffer(
        cmd, images[img_idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &region);

    VkImageMemoryBarrier to_pres = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .dstAccessMask = 0,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = images[img_idx],
        .subresourceRange = range,
    };
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0, 0, NULL, 0, NULL, 1, &to_pres);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &acq_sem,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &ren_sem,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

    void* mapped = NULL;
    VK_CHECK(vkMapMemory(dev, rb_mem, 0, rb_size, 0, &mapped));
    const uint8_t* px = (const uint8_t*)mapped;
    for (uint32_t i = 0; i < width * height; ++i) {
        for (int c = 0; c < 4; ++c) {
            int diff = (int)px[i * 4 + c] - (int)expect_rgba[c];
            if (diff < -1 || diff > 1) {
                fprintf(
                    stderr,
                    "FAIL: %ux%u pixel %u ch %d got %u expected %u\n",
                    width, height, i, c, px[i * 4 + c], expect_rgba[c]);
                vkUnmapMemory(dev, rb_mem);
                return 1;
            }
        }
    }
    vkUnmapMemory(dev, rb_mem);

    VkPresentInfoKHR pi = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &ren_sem,
        .swapchainCount = 1,
        .pSwapchains = &swapchain,
        .pImageIndices = &img_idx,
    };
    VK_CHECK(vkQueuePresentKHR(queue, &pi));
    VK_CHECK(vkQueueWaitIdle(queue));

    vkFreeCommandBuffers(dev, pool, 1, &cmd);
    vkDestroyFence(dev, fence, NULL);
    vkDestroySemaphore(dev, ren_sem, NULL);
    vkDestroySemaphore(dev, acq_sem, NULL);
    vkDestroyBuffer(dev, rb_buf, NULL);
    vkFreeMemory(dev, rb_mem, NULL);
    free(images);
    return 0;
}

int main(void) {
    if (!has_instance_ext(VK_KHR_SURFACE_EXTENSION_NAME) ||
        !has_instance_ext(VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME)) {
        printf("[headless_swapchain_smoke] SKIP: VK_EXT_headless_surface unavailable\n");
        return 0;
    }

    const char* inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "headless_swapchain_smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_exts,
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
    VkPhysicalDeviceProperties pd_props = {0};
    vkGetPhysicalDeviceProperties(pd, &pd_props);
    int is_vrooom = strstr(pd_props.deviceName, "VROOOM") != NULL;

    PFN_vkCreateHeadlessSurfaceEXT pfn_create_headless =
        (PFN_vkCreateHeadlessSurfaceEXT)vkGetInstanceProcAddr(inst, "vkCreateHeadlessSurfaceEXT");
    if (!pfn_create_headless) {
        fprintf(stderr, "FAIL: vkCreateHeadlessSurfaceEXT not resolved\n");
        return 1;
    }
    VkHeadlessSurfaceCreateInfoEXT hsci = {
        .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VK_CHECK(pfn_create_headless(inst, &hsci, NULL, &surface));

    VkBool32 supported = VK_FALSE;
    VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pd, 0, surface, &supported));
    if (!supported) {
        fprintf(stderr, "FAIL: queue family 0 does not support headless surface\n");
        return 1;
    }

    VkSurfaceCapabilitiesKHR caps = {0};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface, &caps));
    if (caps.minImageCount < (is_vrooom ? 2u : 1u) || caps.maxImageExtent.width < 96) {
        fprintf(stderr, "FAIL: unexpected surface caps minImg=%u maxW=%u\n",
                caps.minImageCount, caps.maxImageExtent.width);
        return 1;
    }

    uint32_t fmt_count = 0;
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface, &fmt_count, NULL));
    if (fmt_count == 0) {
        fprintf(stderr, "FAIL: zero surface formats\n");
        return 1;
    }
    uint32_t mode_count = 0;
    VK_CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface, &mode_count, NULL));
    if (mode_count == 0) {
        fprintf(stderr, "FAIL: zero present modes\n");
        return 1;
    }

    int has_border_swizzle = has_device_ext(pd, VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME);
    const char* dev_exts[2] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, NULL};
    uint32_t dev_ext_count = 1;
    VkPhysicalDeviceBorderColorSwizzleFeaturesEXT bcs_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT,
    };
    void* dev_pnext = NULL;
    if (has_border_swizzle) {
        VkPhysicalDeviceFeatures2 f2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &bcs_feat,
        };
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        if (bcs_feat.borderColorSwizzle) {
            dev_exts[dev_ext_count++] = VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME;
            dev_pnext = &bcs_feat;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = dev_pnext,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = dev_ext_count,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    if (dev_pnext != NULL) {
        VkSamplerBorderColorComponentMappingCreateInfoEXT map_ci = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
            .components = {
                VK_COMPONENT_SWIZZLE_B,
                VK_COMPONENT_SWIZZLE_G,
                VK_COMPONENT_SWIZZLE_R,
                VK_COMPONENT_SWIZZLE_A,
            },
            .srgb = VK_FALSE,
        };
        VkSamplerCreateInfo samp_ci = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .pNext = &map_ci,
            .magFilter = VK_FILTER_NEAREST,
            .minFilter = VK_FILTER_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
        };
        VkSampler samp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateSampler(dev, &samp_ci, NULL, &samp));
        vkDestroySampler(dev, samp, NULL);
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));

    uint32_t desired_imgs = caps.minImageCount < 2u ? 2u : caps.minImageCount;
    if (caps.maxImageCount > 0 && desired_imgs > caps.maxImageCount) {
        desired_imgs = caps.maxImageCount;
    }
    VkSwapchainCreateInfoKHR swci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface,
        .minImageCount = desired_imgs,
        .imageFormat = VK_FORMAT_R8G8B8A8_UNORM,
        .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
        .imageExtent = {64, 64},
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
        .oldSwapchain = VK_NULL_HANDLE,
    };
    VkSwapchainKHR sc1 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &swci, NULL, &sc1));

    const float c1[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    const uint8_t e1[4] = {64, 128, 191, 255};
    if (run_swapchain_pass(pd, dev, queue, pool, sc1, 64, 64, c1, e1) != 0) {
        return 1;
    }

    // Resize / recreate swapchain passing oldSwapchain.
    swci.imageExtent.width = 96;
    swci.imageExtent.height = 48;
    swci.oldSwapchain = sc1;
    VkSwapchainKHR sc2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &swci, NULL, &sc2));
    vkDestroySwapchainKHR(dev, sc1, NULL);

    const float c2[4] = {1.0f, 0.25f, 0.0f, 1.0f};
    const uint8_t e2[4] = {255, 64, 0, 255};
    if (run_swapchain_pass(pd, dev, queue, pool, sc2, 96, 48, c2, e2) != 0) {
        return 1;
    }

    vkDestroySwapchainKHR(dev, sc2, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroySurfaceKHR(inst, surface, NULL);
    vkDestroyInstance(inst, NULL);
    printf("[headless_swapchain_smoke] PASS (create -> render -> present -> resize -> destroy)\n");
    return 0;
}
