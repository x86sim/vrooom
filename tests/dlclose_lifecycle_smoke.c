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

// End-to-end dlopen / dlclose + Perfetto/hist .fini_array teardown lifecycle test.
// Loads the ICD shared library directly via dlopen(), runs a minimal Vulkan
// instance + device + queue fill-buffer cycle on a dedicated joined worker thread
// (so any thread-local state created during submission tears down before dlclose),
// destroys all handles, and calls dlclose() 3 consecutive times to verify clean
// .fini_array destructor shutdown (Perfetto writer & hist registry teardown).
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

typedef VkResult(VKAPI_PTR* PFN_vk_icdNegotiateLoaderICDInterfaceVersion)(uint32_t*);

static int extract_library_path_from_file(const char* icd_json_path, char* out, size_t out_cap) {
    FILE* f = fopen(icd_json_path, "rb");
    if (!f) return 0;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';

    const char* key = strstr(buf, "\"library_path\"");
    if (!key) return 0;
    const char* colon = strchr(key, ':');
    if (!colon) return 0;
    const char* q1 = strchr(colon, '"');
    if (!q1) return 0;
    q1++;
    const char* q2 = strchr(q1, '"');
    if (!q2) return 0;
    size_t len = (size_t)(q2 - q1);
    if (len == 0 || len >= out_cap) return 0;

    char raw[1024];
    if (len >= sizeof(raw)) return 0;
    memcpy(raw, q1, len);
    raw[len] = '\0';

    // Resolve relative library_path (e.g. "./libvulkan_vrooom.so") against the JSON's directory.
    if (raw[0] != '/' && strchr(raw, '/') != NULL) {
        const char* slash = strrchr(icd_json_path, '/');
        if (slash) {
            size_t dir_len = (size_t)(slash - icd_json_path);
            int written = snprintf(out, out_cap, "%.*s/%s", (int)dir_len, icd_json_path, raw);
            return written > 0 && (size_t)written < out_cap;
        }
    }
    memcpy(out, raw, len + 1);
    return 1;
}

static int extract_library_path(const char* icd_env, char* out, size_t out_cap) {
    const char* p = icd_env;
    while (p && *p) {
        const char* sep = strchr(p, ':');
        size_t item_len = sep ? (size_t)(sep - p) : strlen(p);
        if (item_len > 0 && item_len < 1024) {
            char json_path[1024];
            memcpy(json_path, p, item_len);
            json_path[item_len] = '\0';
            if (extract_library_path_from_file(json_path, out, out_cap)) {
                return 1;
            }
        }
        p = sep ? sep + 1 : NULL;
    }
    return 0;
}

typedef struct {
    void* handle;
    int iter;
    int status;
} WorkerArgs;

static void* run_vk_cycle_worker(void* arg) {
    WorkerArgs* a = (WorkerArgs*)arg;
    a->status = 1;

    PFN_vk_icdNegotiateLoaderICDInterfaceVersion negotiate =
        (PFN_vk_icdNegotiateLoaderICDInterfaceVersion)dlsym(
            a->handle, "vk_icdNegotiateLoaderICDInterfaceVersion");
    PFN_vkGetInstanceProcAddr gipa =
        (PFN_vkGetInstanceProcAddr)dlsym(a->handle, "vk_icdGetInstanceProcAddr");
    if (!negotiate || !gipa) {
        fprintf(stderr, "FAIL: missing vk_icd* symbols iter=%d\n", a->iter);
        return NULL;
    }

    uint32_t ver = 7;
    if (negotiate(&ver) != VK_SUCCESS || ver == 0) {
        fprintf(stderr, "FAIL: negotiate failed iter=%d ver=%u\n", a->iter, ver);
        return NULL;
    }

    PFN_vkCreateInstance create_inst =
        (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create_inst) {
        fprintf(stderr, "FAIL: vkCreateInstance missing\n");
        return NULL;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "dlclose_lifecycle_smoke",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    if (create_inst(&ici, NULL, &inst) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateInstance failed iter=%d\n", a->iter);
        return NULL;
    }

#define LOAD_INST(fn) (PFN_##fn)gipa(inst, #fn)
    PFN_vkEnumeratePhysicalDevices enum_pds = LOAD_INST(vkEnumeratePhysicalDevices);
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
        LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    PFN_vkCreateDevice create_dev = LOAD_INST(vkCreateDevice);
    PFN_vkGetDeviceProcAddr gdpa = LOAD_INST(vkGetDeviceProcAddr);
    PFN_vkDestroyInstance destroy_inst = LOAD_INST(vkDestroyInstance);
#undef LOAD_INST
    if (!enum_pds || !get_mem_props || !create_dev || !gdpa || !destroy_inst) {
        fprintf(stderr, "FAIL: missing core instance proc\n");
        if (destroy_inst) destroy_inst(inst, NULL);
        return NULL;
    }

    uint32_t pd_count = 1;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkResult pd_res = enum_pds(inst, &pd_count, &pd);
    if ((pd_res != VK_SUCCESS && pd_res != VK_INCOMPLETE) || pd_count < 1) {
        fprintf(stderr, "FAIL: vkEnumeratePhysicalDevices failed iter=%d\n", a->iter);
        destroy_inst(inst, NULL);
        return NULL;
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
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = VK_NULL_HANDLE;
    if (create_dev(pd, &dci, NULL, &dev) != VK_SUCCESS) {
        fprintf(stderr, "FAIL: vkCreateDevice failed iter=%d\n", a->iter);
        destroy_inst(inst, NULL);
        return NULL;
    }

#define LOAD_DEV(fn) (PFN_##fn)gdpa(dev, #fn)
    PFN_vkGetDeviceQueue get_queue = LOAD_DEV(vkGetDeviceQueue);
    PFN_vkCreateBuffer create_buf = LOAD_DEV(vkCreateBuffer);
    PFN_vkGetBufferMemoryRequirements get_buf_reqs = LOAD_DEV(vkGetBufferMemoryRequirements);
    PFN_vkAllocateMemory alloc_mem = LOAD_DEV(vkAllocateMemory);
    PFN_vkBindBufferMemory bind_buf = LOAD_DEV(vkBindBufferMemory);
    PFN_vkMapMemory map_mem = LOAD_DEV(vkMapMemory);
    PFN_vkUnmapMemory unmap_mem = LOAD_DEV(vkUnmapMemory);
    PFN_vkCreateCommandPool create_cpool = LOAD_DEV(vkCreateCommandPool);
    PFN_vkAllocateCommandBuffers alloc_cbs = LOAD_DEV(vkAllocateCommandBuffers);
    PFN_vkBeginCommandBuffer begin_cb = LOAD_DEV(vkBeginCommandBuffer);
    PFN_vkCmdFillBuffer cmd_fill = LOAD_DEV(vkCmdFillBuffer);
    PFN_vkEndCommandBuffer end_cb = LOAD_DEV(vkEndCommandBuffer);
    PFN_vkQueueSubmit queue_submit = LOAD_DEV(vkQueueSubmit);
    PFN_vkQueueWaitIdle queue_wait = LOAD_DEV(vkQueueWaitIdle);
    PFN_vkDeviceWaitIdle dev_wait = LOAD_DEV(vkDeviceWaitIdle);
    PFN_vkFreeCommandBuffers free_cbs = LOAD_DEV(vkFreeCommandBuffers);
    PFN_vkDestroyCommandPool destroy_cpool = LOAD_DEV(vkDestroyCommandPool);
    PFN_vkDestroyBuffer destroy_buf = LOAD_DEV(vkDestroyBuffer);
    PFN_vkFreeMemory free_mem = LOAD_DEV(vkFreeMemory);
    PFN_vkDestroyDevice destroy_dev = LOAD_DEV(vkDestroyDevice);
#undef LOAD_DEV
    if (!get_queue || !create_buf || !get_buf_reqs || !alloc_mem || !bind_buf ||
        !map_mem || !unmap_mem || !create_cpool || !alloc_cbs || !begin_cb ||
        !cmd_fill || !end_cb || !queue_submit || !queue_wait || !dev_wait ||
        !free_cbs || !destroy_cpool || !destroy_buf || !free_mem || !destroy_dev) {
        fprintf(stderr, "FAIL: missing core device proc\n");
        if (destroy_dev) destroy_dev(dev, NULL);
        destroy_inst(inst, NULL);
        return NULL;
    }

    VkQueue queue = VK_NULL_HANDLE;
    get_queue(dev, 0, 0, &queue);

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 256,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    int ok = 0;

    if (create_buf(dev, &bci, NULL, &buf) == VK_SUCCESS) {
        VkMemoryRequirements reqs = {0};
        get_buf_reqs(dev, buf, &reqs);
        VkPhysicalDeviceMemoryProperties mp = {0};
        get_mem_props(pd, &mp);
        uint32_t mem_idx = 0;
        const VkMemoryPropertyFlags want =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((reqs.memoryTypeBits & (1u << i)) &&
                (mp.memoryTypes[i].propertyFlags & want) == want) {
                mem_idx = i;
                break;
            }
        }
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = reqs.size,
            .memoryTypeIndex = mem_idx,
        };
        if (alloc_mem(dev, &mai, NULL, &mem) == VK_SUCCESS &&
            bind_buf(dev, buf, mem, 0) == VK_SUCCESS) {
            VkCommandPoolCreateInfo cpci = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                .queueFamilyIndex = 0,
            };
            if (create_cpool(dev, &cpci, NULL, &cpool) == VK_SUCCESS) {
                VkCommandBufferAllocateInfo cbai = {
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    .commandPool = cpool,
                    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    .commandBufferCount = 1,
                };
                if (alloc_cbs(dev, &cbai, &cb) == VK_SUCCESS) {
                    VkCommandBufferBeginInfo bi = {
                        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    };
                    uint32_t fill_val = 0xA5000000u | (uint32_t)a->iter;
                    if (begin_cb(cb, &bi) == VK_SUCCESS) {
                        cmd_fill(cb, buf, 0, 256, fill_val);
                        if (end_cb(cb) == VK_SUCCESS) {
                            VkSubmitInfo si = {
                                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                .commandBufferCount = 1,
                                .pCommandBuffers = &cb,
                            };
                            if (queue_submit(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS &&
                                queue_wait(queue) == VK_SUCCESS) {
                                void* mapped = NULL;
                                if (map_mem(dev, mem, 0, 256, 0, &mapped) == VK_SUCCESS && mapped) {
                                    uint32_t got = ((const uint32_t*)mapped)[0];
                                    unmap_mem(dev, mem);
                                    if (got == fill_val) {
                                        ok = 1;
                                    } else {
                                        fprintf(stderr, "FAIL: fill_buffer iter=%d got=0x%x expected=0x%x\n",
                                                a->iter, got, fill_val);
                                    }
                                }
                            }
                        }
                    }
                    free_cbs(dev, cpool, 1, &cb);
                }
                destroy_cpool(dev, cpool, NULL);
            }
        }
        if (buf != VK_NULL_HANDLE) destroy_buf(dev, buf, NULL);
        if (mem != VK_NULL_HANDLE) free_mem(dev, mem, NULL);
    }

    dev_wait(dev);
    destroy_dev(dev, NULL);
    destroy_inst(inst, NULL);
    a->status = ok ? 0 : 1;
    return NULL;
}

int main(void) {
    char so_path[1024] = {0};
    const char* icd_env = getenv("VK_DRIVER_FILES");
    if (!icd_env || !icd_env[0]) {
        icd_env = getenv("VK_ICD_FILENAMES");
    }
    if (!icd_env || !extract_library_path(icd_env, so_path, sizeof(so_path))) {
        printf("[dlclose_lifecycle_smoke] SKIP: could not resolve library_path from VK_DRIVER_FILES\n");
        return 0;
    }
    // Only test direct dlopen/dlclose on VROOOM's own ICD library (skip Lavapipe/system ICDs
    // that link LLVM global constructors not designed for repeated dlclose).
    if (!strstr(so_path, "vrooom")) {
        printf("[dlclose_lifecycle_smoke] SKIP: non-VROOOM ICD (%s)\n", so_path);
        return 0;
    }

    for (int iter = 0; iter < 3; ++iter) {
        void* handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            fprintf(stderr, "FAIL: dlopen(%s) iter=%d failed: %s\n", so_path, iter, dlerror());
            return 1;
        }
        WorkerArgs w = {.handle = handle, .iter = iter, .status = 1};
        pthread_t th;
        if (pthread_create(&th, NULL, run_vk_cycle_worker, &w) != 0) {
            fprintf(stderr, "FAIL: pthread_create failed iter=%d\n", iter);
            dlclose(handle);
            return 1;
        }
        pthread_join(th, NULL);
        if (w.status != 0) {
            dlclose(handle);
            return 1;
        }
        if (dlclose(handle) != 0) {
            fprintf(stderr, "FAIL: dlclose iter=%d failed: %s\n", iter, dlerror());
            return 1;
        }
    }

    printf("[dlclose_lifecycle_smoke] PASS (3x dlopen -> threaded fill-buffer submit -> dlclose)\n");
    return 0;
}
