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

// End-to-end X11/XCB MIT-SHM + XPresent swapchain lifecycle & pixel verification test:
//   1. Creates a 300x200 XCB window (intentionally non-16px-aligned to test stride > width).
//   2. Exercises IMMEDIATE mode (30 async presents), verifies exact rendered pixel readback
//      via xcb_get_image, and verifies zero Present events leak into the app's XCB event queue.
//   3. Exercises vkReleaseSwapchainImagesKHR + VK_NOT_READY / VK_TIMEOUT when all images are
//      acquired (under XPresent).
//   4. Exercises FIFO mode + dynamic present-mode switching (VkSwapchainPresentModeInfoKHR).
//   5. Resizes the window to 400x300, verifies VK_ERROR_OUT_OF_DATE_KHR, recreates swapchain
//      with oldSwapchain while old is still alive, renders & verifies pixel readback, and cleans up.
//
// Build & run under Xvfb (or an active X11 DISPLAY):
//   cc -O2 -Wall -Wextra -Ithird_party/Vulkan-Headers/include tests/xcb_present_smoke.c -lvulkan -lxcb -o /tmp/xcb_present_smoke
//   xvfb-run -a env VK_DRIVER_FILES=$PWD/vrooom_icd_release.json VROOOM_DEBUG_WSI=1 /tmp/xcb_present_smoke
#define VK_USE_PLATFORM_XCB_KHR
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <xcb/xcb.h>

#define VK_CHECK(call)                                                         \
    do {                                                                       \
        VkResult _res = (call);                                                \
        if (_res != VK_SUCCESS) {                                              \
            fprintf(stderr, "FAIL: %s returned %d\n", #call, _res);            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static int clear_and_present(
    VkDevice dev,
    VkQueue queue,
    VkCommandBuffer cmd,
    VkFence fence,
    VkSwapchainKHR sc,
    VkImage img,
    uint32_t img_idx,
    const float rgba[4],
    const VkSwapchainPresentModeInfoKHR *mode_info,
    VkResult *out_present_res) {
    VK_CHECK(vkResetFences(dev, 1, &fence));
    VK_CHECK(vkResetCommandBuffer(cmd, 0));

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    VkImageMemoryBarrier to_dst = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, NULL, 0, NULL, 1, &to_dst);

    VkClearColorValue cv = {.float32 = {rgba[0], rgba[1], rgba[2], rgba[3]}};
    VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &range);

    VkImageMemoryBarrier to_pres = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = 0,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0, 0, NULL, 0, NULL, 1, &to_pres);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

    VkPresentInfoKHR pi = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .pNext = mode_info,
        .swapchainCount = 1,
        .pSwapchains = &sc,
        .pImageIndices = &img_idx,
    };
    VkResult pr = vkQueuePresentKHR(queue, &pi);
    if (out_present_res) *out_present_res = pr;
    return 0;
}

static int verify_window_pixel(
    xcb_connection_t *conn,
    xcb_window_t win,
    int16_t x,
    int16_t y,
    uint8_t exp_r,
    uint8_t exp_g,
    uint8_t exp_b) {
    // Allow async XPresent copy to complete on the X server before readback.
    for (int attempt = 0; attempt < 40; ++attempt) {
        free(xcb_get_input_focus_reply(conn, xcb_get_input_focus(conn), NULL));
        xcb_get_image_reply_t *gi = xcb_get_image_reply(
            conn,
            xcb_get_image(conn, XCB_IMAGE_FORMAT_Z_PIXMAP, win, x, y, 1, 1, ~0u),
            NULL);
        if (gi) {
            uint32_t px = *(const uint32_t *)xcb_get_image_data(gi);
            free(gi);
            uint8_t b = (uint8_t)(px & 0xFFu);
            uint8_t g = (uint8_t)((px >> 8) & 0xFFu);
            uint8_t r = (uint8_t)((px >> 16) & 0xFFu);
            if (abs((int)r - (int)exp_r) <= 2 &&
                abs((int)g - (int)exp_g) <= 2 &&
                abs((int)b - (int)exp_b) <= 2) {
                return 0;
            }
            if (attempt == 39) {
                fprintf(stderr,
                        "FAIL: pixel (%d,%d) got RGB(%u,%u,%u) expected RGB(%u,%u,%u)\n",
                        x, y, r, g, b, exp_r, exp_g, exp_b);
                return 1;
            }
        }
        usleep(5000);
    }
    fprintf(stderr, "FAIL: xcb_get_image failed at (%d,%d)\n", x, y);
    return 1;
}

static int check_no_leaked_xge_events(xcb_connection_t *conn) {
    xcb_generic_event_t *ev;
    while ((ev = xcb_poll_for_event(conn)) != NULL) {
        uint8_t rt = ev->response_type & 0x7Fu;
        free(ev);
        if (rt == XCB_GE_GENERIC) {
            fprintf(stderr, "FAIL: XCB Present XGE event leaked into application queue!\n");
            return 1;
        }
    }
    return 0;
}

int main(void) {
    int screen_num = 0;
    xcb_connection_t *conn = xcb_connect(NULL, &screen_num);
    if (!conn || xcb_connection_has_error(conn)) {
        fprintf(stderr, "FAIL: cannot connect to X11 DISPLAY (run under xvfb-run -a)\n");
        return 1;
    }

    const xcb_setup_t *setup = xcb_get_setup(conn);
    xcb_screen_iterator_t it = xcb_setup_roots_iterator(setup);
    for (int i = 0; i < screen_num; ++i) xcb_screen_next(&it);
    xcb_screen_t *screen = it.data;

    // 300x200: intentionally non-16px-aligned width (300*4 = 1200 -> 64B-aligned stride 1216).
    const uint32_t init_w = 300, init_h = 200;
    xcb_window_t win = xcb_generate_id(conn);
    uint32_t win_vals[2] = {screen->black_pixel, XCB_EVENT_MASK_STRUCTURE_NOTIFY};
    xcb_create_window(
        conn, XCB_COPY_FROM_PARENT, win, screen->root,
        0, 0, (uint16_t)init_w, (uint16_t)init_h, 0,
        XCB_WINDOW_CLASS_INPUT_OUTPUT, screen->root_visual,
        XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK, win_vals);
    xcb_map_window(conn, win);
    xcb_flush(conn);
    free(xcb_get_input_focus_reply(conn, xcb_get_input_focus(conn), NULL));

    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_XCB_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "xcb_present_smoke",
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

    uint32_t pd_count = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, &pd));
    if (pd_count == 0) {
        fprintf(stderr, "FAIL: no physical device\n");
        return 1;
    }

    VkXcbSurfaceCreateInfoKHR sci = {
        .sType = VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR,
        .connection = conn,
        .window = win,
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VK_CHECK(vkCreateXcbSurfaceKHR(inst, &sci, NULL, &surface));

    VkBool32 supported = VK_FALSE;
    VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pd, 0, surface, &supported));
    if (!supported) {
        fprintf(stderr, "FAIL: queue family 0 does not support XCB surface\n");
        return 1;
    }

    VkSurfaceCapabilitiesKHR caps = {0};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface, &caps));
    if (caps.currentExtent.width != init_w || caps.currentExtent.height != init_h) {
        fprintf(stderr, "FAIL: unexpected currentExtent %ux%u (expected %ux%u)\n",
                caps.currentExtent.width, caps.currentExtent.height, init_w, init_h);
        return 1;
    }

    // Check optional VK_KHR_swapchain_maintenance1 support for release/mode-switch tests.
    uint32_t ext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, NULL);
    VkExtensionProperties *exts =
        (VkExtensionProperties *)calloc(ext_cnt ? ext_cnt : 1, sizeof(*exts));
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, exts);
    int has_maint1 = 0;
    for (uint32_t i = 0; i < ext_cnt; ++i) {
        if (strcmp(exts[i].extensionName, VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME) == 0) {
            has_maint1 = 1;
            break;
        }
    }
    free(exts);

    const char *dev_exts[2] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME,
    };
    VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR maint1_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR,
        .swapchainMaintenance1 = VK_TRUE,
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
        .pNext = has_maint1 ? &maint1_feat : NULL,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = has_maint1 ? 2u : 1u,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));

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
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));

    // Phase 1: IMMEDIATE mode, 3 images, 30 async presents + pixel verification.
    VkSwapchainCreateInfoKHR swci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface,
        .minImageCount = 3,
        .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
        .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
        .imageExtent = {init_w, init_h},
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR,
        .clipped = VK_TRUE,
    };
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &swci, NULL, &sc));

    uint32_t img_count = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(dev, sc, &img_count, NULL));
    VkImage images[8] = {0};
    if (img_count < 3 || img_count > 8) {
        fprintf(stderr, "FAIL: unexpected swapchain image count %u\n", img_count);
        return 1;
    }
    VK_CHECK(vkGetSwapchainImagesKHR(dev, sc, &img_count, images));

    const float col_a[4] = {0.20f, 0.60f, 0.80f, 1.0f}; // RGB(51, 153, 204)
    const float col_b[4] = {0.80f, 0.20f, 0.40f, 1.0f}; // RGB(204, 51, 102)
    for (int f = 0; f < 30; ++f) {
        uint32_t idx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, sc, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &idx));
        VkResult pr = VK_SUCCESS;
        const float *col = (f == 29) ? col_a : ((f & 1) ? col_b : col_a);
        if (clear_and_present(dev, queue, cmd, fence, sc, images[idx], idx, col, NULL, &pr) != 0) {
            return 1;
        }
        if (pr != VK_SUCCESS) {
            fprintf(stderr, "FAIL: IMMEDIATE present frame %d returned %d\n", f, pr);
            return 1;
        }
    }
    if (verify_window_pixel(conn, win, 15, 25, 51, 153, 204) != 0) return 1;
    if (verify_window_pixel(conn, win, 299, 199, 51, 153, 204) != 0) return 1;
    if (check_no_leaked_xge_events(conn) != 0) return 1;
    printf("PASS: Phase 1 (IMMEDIATE 30 frames, 300x200 readback, zero XGE leak)\n");

    // Phase 2: vkReleaseSwapchainImagesKHR + exhaustion check (when Present tracking is active).
    const char *no_pres_env = getenv("VROOOM_WSI_NO_PRESENT");
    int expect_present = !(no_pres_env && (strcmp(no_pres_env, "1") == 0));
    if (has_maint1) {
        PFN_vkReleaseSwapchainImagesKHR pfn_release =
            (PFN_vkReleaseSwapchainImagesKHR)vkGetDeviceProcAddr(dev, "vkReleaseSwapchainImagesKHR");
        if (pfn_release) {
            uint32_t held[8] = {0};
            for (uint32_t i = 0; i < img_count; ++i) {
                VK_CHECK(vkAcquireNextImageKHR(
                    dev, sc, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &held[i]));
            }
            if (expect_present) {
                uint32_t extra = 0;
                VkResult r0 = vkAcquireNextImageKHR(dev, sc, 0, VK_NULL_HANDLE, VK_NULL_HANDLE, &extra);
                if (r0 != VK_NOT_READY) {
                    fprintf(stderr, "FAIL: expected VK_NOT_READY with timeout=0 when all acquired, got %d\n", r0);
                    return 1;
                }
                VkResult r1 = vkAcquireNextImageKHR(dev, sc, 1000000ULL, VK_NULL_HANDLE, VK_NULL_HANDLE, &extra);
                if (r1 != VK_TIMEOUT) {
                    fprintf(stderr, "FAIL: expected VK_TIMEOUT with timeout=1ms when all acquired, got %d\n", r1);
                    return 1;
                }
            }
            VkReleaseSwapchainImagesInfoKHR ri = {
                .sType = VK_STRUCTURE_TYPE_RELEASE_SWAPCHAIN_IMAGES_INFO_KHR,
                .swapchain = sc,
                .imageIndexCount = img_count,
                .pImageIndices = held,
            };
            VK_CHECK(pfn_release(dev, &ri));
            // Verify we can immediately re-acquire after release.
            uint32_t reidx = 0;
            VK_CHECK(vkAcquireNextImageKHR(dev, sc, 0, VK_NULL_HANDLE, VK_NULL_HANDLE, &reidx));
            VkResult pr = VK_SUCCESS;
            if (clear_and_present(dev, queue, cmd, fence, sc, images[reidx], reidx, col_b, NULL, &pr) != 0) {
                return 1;
            }
            if (pr != VK_SUCCESS) {
                fprintf(stderr, "FAIL: present after release returned %d\n", pr);
                return 1;
            }
            if (verify_window_pixel(conn, win, 10, 10, 204, 51, 102) != 0) return 1;
            printf("PASS: Phase 2 (vkReleaseSwapchainImagesKHR + exhaustion check)\n");
        }
    }

    // Phase 3: Dynamic switch to FIFO mode + 3 paced frames.
    VkPresentModeKHR fifo_mode = VK_PRESENT_MODE_FIFO_KHR;
    VkSwapchainPresentModeInfoKHR pmi = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR,
        .swapchainCount = 1,
        .pPresentModes = &fifo_mode,
    };
    const float col_c[4] = {0.10f, 0.80f, 0.30f, 1.0f}; // RGB(26, 204, 77)
    for (int f = 0; f < 3; ++f) {
        uint32_t idx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, sc, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &idx));
        VkResult pr = VK_SUCCESS;
        if (clear_and_present(dev, queue, cmd, fence, sc, images[idx], idx, col_c,
                              has_maint1 ? &pmi : NULL, &pr) != 0) {
            return 1;
        }
        if (pr != VK_SUCCESS) {
            fprintf(stderr, "FAIL: FIFO present frame %d returned %d\n", f, pr);
            return 1;
        }
    }
    if (verify_window_pixel(conn, win, 50, 50, 26, 204, 77) != 0) return 1;
    printf("PASS: Phase 3 (FIFO mode + readback)\n");

    // Phase 4: Window resize -> VK_ERROR_OUT_OF_DATE_KHR -> recreate with oldSwapchain.
    const uint32_t new_w = 400, new_h = 300;
    uint32_t rw[2] = {new_w, new_h};
    xcb_configure_window(conn, win, XCB_CONFIG_WINDOW_WIDTH | XCB_CONFIG_WINDOW_HEIGHT, rw);
    xcb_flush(conn);
    free(xcb_get_input_focus_reply(conn, xcb_get_input_focus(conn), NULL));

    int got_ood = 0;
    for (int attempt = 0; attempt < 20 && !got_ood; ++attempt) {
        uint32_t idx = 0;
        VkResult ar = vkAcquireNextImageKHR(dev, sc, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &idx);
        if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
            got_ood = 1;
            break;
        }
        if (ar != VK_SUCCESS) {
            fprintf(stderr, "FAIL: unexpected acquire error after resize: %d\n", ar);
            return 1;
        }
        VkResult pr = VK_SUCCESS;
        if (clear_and_present(dev, queue, cmd, fence, sc, images[idx], idx, col_a, NULL, &pr) != 0) {
            return 1;
        }
        if (pr == VK_ERROR_OUT_OF_DATE_KHR) {
            got_ood = 1;
            break;
        }
        usleep(5000);
    }
    if (!got_ood) {
        fprintf(stderr, "FAIL: window resize 300x200 -> 400x300 did not trigger VK_ERROR_OUT_OF_DATE_KHR\n");
        return 1;
    }

    VkSwapchainCreateInfoKHR swci2 = swci;
    swci2.imageExtent.width = new_w;
    swci2.imageExtent.height = new_h;
    swci2.oldSwapchain = sc;
    VkSwapchainKHR sc2 = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(dev, &swci2, NULL, &sc2));
    // Destroy old swapchain AFTER creating new swapchain (exercises concurrent special-event IDs).
    vkDestroySwapchainKHR(dev, sc, NULL);

    uint32_t img_count2 = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(dev, sc2, &img_count2, NULL));
    VkImage images2[8] = {0};
    VK_CHECK(vkGetSwapchainImagesKHR(dev, sc2, &img_count2, images2));
    const float col_d[4] = {0.90f, 0.70f, 0.10f, 1.0f}; // RGB(230, 179, 26)
    for (int f = 0; f < 10; ++f) {
        uint32_t idx = 0;
        VK_CHECK(vkAcquireNextImageKHR(dev, sc2, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &idx));
        VkResult pr = VK_SUCCESS;
        if (clear_and_present(dev, queue, cmd, fence, sc2, images2[idx], idx, col_d, NULL, &pr) != 0) {
            return 1;
        }
        if (pr != VK_SUCCESS) {
            fprintf(stderr, "FAIL: recreated swapchain present frame %d returned %d\n", f, pr);
            return 1;
        }
    }
    if (verify_window_pixel(conn, win, 390, 290, 230, 179, 26) != 0) return 1;
    if (check_no_leaked_xge_events(conn) != 0) return 1;
    printf("PASS: Phase 4 (resize -> OUT_OF_DATE -> recreate with oldSwapchain -> 400x300 readback)\n");

    vkDeviceWaitIdle(dev);
    vkDestroySwapchainKHR(dev, sc2, NULL);
    vkDestroyFence(dev, fence, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroySurfaceKHR(inst, surface, NULL);
    vkDestroyInstance(inst, NULL);
    xcb_destroy_window(conn, win);
    xcb_flush(conn);
    xcb_disconnect(conn);
    printf("ALL XCB PRESENT SMOKE TESTS PASSED\n");
    return 0;
}
