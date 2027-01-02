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

// Built instead of wsi_wayland.c and wsi_xcb.c with VROOOM_WSI=none: a driver without window systems, for programs that
// only render to images and for machines without the Wayland and X11 libraries. Windows report no size and swapchains
// on them fail to be created, so the other functions are never reached.

#include <stddef.h>
#include <stdint.h>

int32_t vrooom_xcb_get_window_size(void) { return 0; }
void *vrooom_xcb_swapchain_create(void) { return NULL; }
void vrooom_xcb_swapchain_destroy(void) {}
int32_t vrooom_xcb_swapchain_using_shm(void) { return 0; }
uint32_t vrooom_xcb_swapchain_get_image(void) { return 0; }
int32_t vrooom_xcb_query_present_supported(void) { return 0; }
int32_t vrooom_xcb_swapchain_using_present(void) { return 0; }
void vrooom_xcb_swapchain_set_present_mode(void) {}
int32_t vrooom_xcb_swapchain_try_acquire(void) { return -1; }
int32_t vrooom_xcb_swapchain_probe_liveness(void) { return -1; }
int32_t vrooom_xcb_swapchain_get_progress(void) { return -1; }
void vrooom_xcb_swapchain_release(void) {}
int32_t vrooom_xcb_swapchain_present(void) { return -1; }

void *vrooom_wl_swapchain_create(void) { return NULL; }
void vrooom_wl_swapchain_destroy(void) {}
int32_t vrooom_wl_swapchain_using_dmabuf(void) { return 0; }
uint32_t vrooom_wl_swapchain_get_image(void) { return 0; }
int32_t vrooom_wl_swapchain_acquire(void) { return -1; }
void vrooom_wl_swapchain_release(void) {}
int32_t vrooom_wl_swapchain_present(void) { return -1; }
uint32_t vrooom_wl_query_surface_formats(void) { return 1u; }
