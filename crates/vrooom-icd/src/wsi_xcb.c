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

// X11/XCB WSI backend for VROOOM (`VK_KHR_xcb_surface` + `VK_KHR_xlib_surface` + `VK_KHR_swapchain`):
// - Priority 1: Async MIT-SHM Pixmaps + XPresent (`xcb_shm_create_pixmap` + `xcb_present_pixmap`)
//   using an ICD-private XCB special event queue (`xcb_register_for_special_xge`) so we NEVER
//   steal events from the application's XCB/Xlib event queue and NEVER block on a synchronous
//   X11 round-trip per present.
// - Priority 2: MIT-SHM `xcb_shm_put_image` fallback when XPresent or shared pixmaps are
//   unavailable (or disabled via `VROOOM_WSI_NO_PRESENT=1`).
// - Priority 3: Chunked `xcb_put_image` fallback when MIT-SHM is unavailable or pixel-format
//   conversion (RGBA swizzle, FP16, A2B10G10R10, depth-30) is required.
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/shm.h>
#include <time.h>
#include <unistd.h>
#include <xcb/shm.h>
#include <xcb/xcb.h>
#include <xcb/xcbext.h>
#ifdef VROOOM_HAVE_XCB_PRESENT
#include <xcb/present.h>
#ifndef XCB_PRESENT_CAPABILITY_ASYNC_MAY_TEAR
#define XCB_PRESENT_CAPABILITY_ASYNC_MAY_TEAR 8u
#endif
#ifndef XCB_PRESENT_OPTION_ASYNC_MAY_TEAR
#define XCB_PRESENT_OPTION_ASYNC_MAY_TEAR 16u
#endif
#define VROOOM_PRESENT_WINDOW_DESTROYED 1u
#endif

#define VROOOM_MAX_WSI_IMAGES 8
#define VK_FORMAT_R8G8B8A8_UNORM 37u
#define VK_FORMAT_R8G8B8A8_SRGB 43u
#define VK_FORMAT_A2B10G10R10_UNORM_PACK32 64u
#define VK_FORMAT_R16G16B16A16_SFLOAT 97u

#define VROOOM_PRESENT_MODE_IMMEDIATE 0
#define VROOOM_PRESENT_MODE_MAILBOX 1
#define VROOOM_PRESENT_MODE_FIFO 2
#define VROOOM_PRESENT_MODE_FIFO_RELAXED 3
#define VROOOM_PRESENT_MODE_FIFO_LATEST_READY 1000361000

#define VROOOM_XCB_IMG_IDLE 0u
#define VROOOM_XCB_IMG_ACQUIRED 1u
#define VROOOM_XCB_IMG_PRESENTED 2u

// Return codes shared with Rust (`wsi.rs`):
//  0  = VK_SUCCESS
//  1  = VK_TIMEOUT
//  2  = VK_ERROR_OUT_OF_DATE_KHR
//  3  = VK_NOT_READY
// -2  = VK_ERROR_SURFACE_LOST_KHR
// -1  = generic error (mapped to VK_ERROR_OUT_OF_DATE_KHR)

static inline uint8_t f16_to_u8_clamped(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (sign || (exp == 0 && mant == 0)) return 0u;
    if (exp == 31u) return mant ? 0u : 255u;
    uint32_t bits;
    if (exp == 0) {
        float f = (float)mant * (1.0f / (float)(1u << 24));
        int v = (int)(f * 255.0f + 0.5f);
        return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }
    bits = ((exp + 112u) << 23) | (mant << 13);
    float f;
    memcpy(&f, &bits, sizeof(f));
    if (f <= 0.0f) return 0u;
    if (f >= 1.0f) return 255u;
    return (uint8_t)(f * 255.0f + 0.5f);
}

#ifdef VROOOM_HAVE_XCB_PRESENT
static uint64_t xcb_mono_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

typedef struct {
    void *mapped_ptr;
    size_t mapped_size;
    uint32_t stride;
    int shmid;
    xcb_shm_seg_t shmseg;
    xcb_pixmap_t pixmap;
    int is_shm;
    uint8_t state;
#ifdef VROOOM_HAVE_XCB_PRESENT
    unsigned int present_seq;
    int has_present_seq;
    uint32_t last_present_serial;
    uint32_t last_idle_serial;
#endif
} VrooomXcbImage;

typedef struct {
    xcb_connection_t *conn;
    xcb_window_t window;
    xcb_gcontext_t gc;
    uint8_t depth;
    uint32_t width;
    uint32_t height;
    uint32_t init_win_w;
    uint32_t init_win_h;
    uint32_t bpp;
    uint32_t stride;
    uint32_t image_count;
    uint32_t next_idx;
    int present_mode;
    int needs_rb_swizzle;
    int is_a2b10g10r10;
    int is_fp16;
    int using_shm;
    int using_present;
    int has_scaling;
    uint32_t max_req_bytes;
    uint8_t *swizzle_buf;
    size_t swizzle_cap;
#ifdef VROOOM_HAVE_XCB_PRESENT
    xcb_present_event_t event_id;
    xcb_special_event_t *special_event;
    uint32_t present_caps;
    uint32_t send_sbc;
    uint32_t completed_sbc;
    uint32_t presented_count;
    uint64_t event_epoch;
    uint64_t last_present_msc;
    uint64_t next_target_msc;
    int has_last_msc;
    int out_of_date;
    int surface_lost;
#endif
    VrooomXcbImage images[VROOOM_MAX_WSI_IMAGES];
} VrooomXcbSwapchain;

int vrooom_xcb_get_window_size(
    xcb_connection_t *conn,
    xcb_window_t window,
    uint32_t *out_w,
    uint32_t *out_h) {
    if (!conn || !window || xcb_connection_has_error(conn)) {
        return 0;
    }
    xcb_get_geometry_cookie_t cookie = xcb_get_geometry(conn, window);
    xcb_get_geometry_reply_t *reply = xcb_get_geometry_reply(conn, cookie, NULL);
    if (!reply) {
        return 0;
    }
    if (out_w) *out_w = reply->width > 0 ? reply->width : 1;
    if (out_h) *out_h = reply->height > 0 ? reply->height : 1;
    free(reply);
    return 1;
}

static int xcb_query_shm(xcb_connection_t *conn, int *out_shared_pixmaps) {
    if (out_shared_pixmaps) *out_shared_pixmaps = 0;
    const xcb_query_extension_reply_t *ext = xcb_get_extension_data(conn, &xcb_shm_id);
    if (!ext || !ext->present) {
        return 0;
    }
    xcb_shm_query_version_cookie_t cookie = xcb_shm_query_version(conn);
    xcb_shm_query_version_reply_t *reply =
        xcb_shm_query_version_reply(conn, cookie, NULL);
    if (!reply) {
        return 0;
    }
    int ok = (reply->major_version > 0);
    if (ok && out_shared_pixmaps) {
        *out_shared_pixmaps =
            (reply->shared_pixmaps != 0 &&
             reply->pixmap_format == XCB_IMAGE_FORMAT_Z_PIXMAP);
    }
    free(reply);
    return ok;
}

#ifdef VROOOM_HAVE_XCB_PRESENT
static int xcb_query_present(
    xcb_connection_t *conn, xcb_window_t window, uint32_t *out_caps) {
    if (out_caps) *out_caps = 0;
    const xcb_query_extension_reply_t *ext = xcb_get_extension_data(conn, &xcb_present_id);
    if (!ext || !ext->present) {
        return 0;
    }
    // Request Present 1.4 so servers supporting `ASYNC_MAY_TEAR` advertise it.
    xcb_present_query_version_cookie_t vc = xcb_present_query_version(conn, 1, 4);
    xcb_present_query_version_reply_t *vr =
        xcb_present_query_version_reply(conn, vc, NULL);
    if (!vr) {
        return 0;
    }
    int ok = (vr->major_version >= 1);
    free(vr);
    if (!ok) {
        return 0;
    }
    xcb_present_query_capabilities_cookie_t cc =
        xcb_present_query_capabilities(conn, window);
    xcb_present_query_capabilities_reply_t *cr =
        xcb_present_query_capabilities_reply(conn, cc, NULL);
    if (cr) {
        if (out_caps) *out_caps = cr->capabilities;
        free(cr);
    }
    return 1;
}

int vrooom_xcb_query_present_supported(
    xcb_connection_t *conn, xcb_window_t window, int force_no_present) {
    if (force_no_present || !conn || !window || xcb_connection_has_error(conn)) {
        return 0;
    }
    int shared_pixmaps = 0;
    if (!xcb_query_shm(conn, &shared_pixmaps) || !shared_pixmaps) {
        return 0;
    }
    return xcb_query_present(conn, window, NULL);
}

static inline int xcb_serial_newer(uint32_t candidate, uint32_t current) {
    return candidate != 0 && (current == 0 || (int32_t)(candidate - current) > 0);
}

static void handle_present_event(
    VrooomXcbSwapchain *sc, const xcb_generic_event_t *raw_ev) {
    if (!raw_ev) return;
    sc->event_epoch++;
    const xcb_present_generic_event_t *ev = (const xcb_present_generic_event_t *)raw_ev;
    switch (ev->evtype) {
    case XCB_PRESENT_EVENT_CONFIGURE_NOTIFY: {
        const xcb_present_configure_notify_event_t *cfg =
            (const xcb_present_configure_notify_event_t *)raw_ev;
        if (cfg->pixmap_flags & VROOOM_PRESENT_WINDOW_DESTROYED) {
            sc->surface_lost = 1;
        } else if (!sc->has_scaling &&
                   (cfg->width != sc->init_win_w || cfg->height != sc->init_win_h)) {
            sc->out_of_date = 1;
        }
        break;
    }
    case XCB_PRESENT_EVENT_IDLE_NOTIFY: {
        const xcb_present_idle_notify_event_t *idle =
            (const xcb_present_idle_notify_event_t *)raw_ev;
        for (uint32_t i = 0; i < sc->image_count; i++) {
            VrooomXcbImage *img = &sc->images[i];
            if (img->pixmap == idle->pixmap) {
                if (img->has_present_seq) {
                    xcb_discard_reply(sc->conn, img->present_seq);
                    img->has_present_seq = 0;
                }
                if (xcb_serial_newer(idle->serial, img->last_idle_serial)) {
                    img->last_idle_serial = idle->serial;
                } else if (xcb_serial_newer(img->last_present_serial, img->last_idle_serial)) {
                    img->last_idle_serial = img->last_present_serial;
                }
                if (img->state == VROOOM_XCB_IMG_PRESENTED) {
                    img->state = VROOOM_XCB_IMG_IDLE;
                    if (sc->presented_count > 0) {
                        sc->presented_count--;
                    }
                }
                break;
            }
        }
        break;
    }
    case XCB_PRESENT_EVENT_COMPLETE_NOTIFY: {
        const xcb_present_complete_notify_event_t *comp =
            (const xcb_present_complete_notify_event_t *)raw_ev;
        if (comp->kind == XCB_PRESENT_COMPLETE_KIND_PIXMAP) {
            if (xcb_serial_newer(comp->serial, sc->completed_sbc)) {
                sc->completed_sbc = comp->serial;
            }
            sc->last_present_msc = comp->msc;
            sc->has_last_msc = 1;
            if (sc->next_target_msc <= comp->msc) {
                sc->next_target_msc = comp->msc + 1ULL;
            }
        }
        break;
    }
    default:
        break;
    }
}

static void check_pending_present_replies(VrooomXcbSwapchain *sc) {
    if (!sc->conn || xcb_connection_has_error(sc->conn)) {
        return;
    }
    for (uint32_t i = 0; i < sc->image_count; i++) {
        VrooomXcbImage *img = &sc->images[i];
        if (!img->has_present_seq) continue;
        void *rep = NULL;
        xcb_generic_error_t *err = NULL;
        if (xcb_poll_for_reply(sc->conn, img->present_seq, &rep, &err)) {
            free(rep);
            img->has_present_seq = 0;
            sc->event_epoch++;
            if (err) {
                uint8_t code = err->error_code;
                free(err);
                if (code == XCB_WINDOW || code == XCB_DRAWABLE) {
                    sc->surface_lost = 1;
                } else {
                    sc->out_of_date = 1;
                }
                if (img->state == VROOOM_XCB_IMG_PRESENTED) {
                    img->state = VROOOM_XCB_IMG_IDLE;
                    if (sc->presented_count > 0) {
                        sc->presented_count--;
                    }
                }
            }
        }
    }
}

static void pump_present_events_nonblock(VrooomXcbSwapchain *sc) {
    if (!sc->special_event || xcb_connection_has_error(sc->conn)) {
        return;
    }
    xcb_generic_event_t *ev;
    while ((ev = xcb_poll_for_special_event(sc->conn, sc->special_event)) != NULL) {
        handle_present_event(sc, ev);
        free(ev);
    }
    check_pending_present_replies(sc);
}

static void teardown_present_state(VrooomXcbSwapchain *sc) {
    // Unsubscribe from XPresent events AND sync via `xcb_request_check` BEFORE unregistering
    // the private special event queue so in-flight Present XGE events cannot leak into the
    // application's queue and `BadWindow` on destroyed windows never hits Xlib's XErrorHandler.
    if (sc->event_id && sc->conn && !xcb_connection_has_error(sc->conn)) {
        xcb_void_cookie_t c = xcb_present_select_input_checked(
            sc->conn, sc->event_id, sc->window, XCB_PRESENT_EVENT_MASK_NO_EVENT);
        xcb_generic_error_t *err = xcb_request_check(sc->conn, c);
        free(err);
        sc->event_id = 0;
    }
    if (sc->special_event && sc->conn) {
        xcb_generic_event_t *ev;
        while ((ev = xcb_poll_for_special_event(sc->conn, sc->special_event)) != NULL) {
            free(ev);
        }
        xcb_unregister_for_special_event(sc->conn, sc->special_event);
        sc->special_event = NULL;
    }
    for (uint32_t i = 0; i < sc->image_count; i++) {
        if (sc->images[i].has_present_seq && sc->conn) {
            xcb_discard_reply(sc->conn, sc->images[i].present_seq);
            sc->images[i].has_present_seq = 0;
        }
        if (sc->images[i].pixmap && sc->conn && !xcb_connection_has_error(sc->conn)) {
            xcb_free_pixmap(sc->conn, sc->images[i].pixmap);
        }
        sc->images[i].pixmap = 0;
        sc->images[i].state = VROOOM_XCB_IMG_IDLE;
    }
    sc->using_present = 0;
    sc->presented_count = 0;
}
#else
int vrooom_xcb_query_present_supported(
    xcb_connection_t *conn, xcb_window_t window, int force_no_present) {
    (void)conn;
    (void)window;
    (void)force_no_present;
    return 0;
}
#endif

static void destroy_xcb_image(xcb_connection_t *conn, VrooomXcbImage *img) {
    if (img->pixmap && conn && !xcb_connection_has_error(conn)) {
        xcb_free_pixmap(conn, img->pixmap);
    }
    if (img->is_shm) {
        if (img->shmseg && conn && !xcb_connection_has_error(conn)) {
            xcb_shm_detach(conn, img->shmseg);
        }
        if (img->mapped_ptr && img->mapped_ptr != (void *)-1) {
            shmdt(img->mapped_ptr);
        }
        if (img->shmid >= 0) {
            shmctl(img->shmid, IPC_RMID, NULL);
        }
    } else if (img->mapped_ptr && img->mapped_size > 0) {
        munmap(img->mapped_ptr, img->mapped_size);
    }
    memset(img, 0, sizeof(*img));
    img->shmid = -1;
}

void vrooom_xcb_swapchain_destroy(VrooomXcbSwapchain *sc) {
    if (!sc) return;
#ifdef VROOOM_HAVE_XCB_PRESENT
    teardown_present_state(sc);
#endif
    for (uint32_t i = 0; i < sc->image_count; i++) {
        destroy_xcb_image(sc->conn, &sc->images[i]);
    }
    if (sc->gc && sc->conn && !xcb_connection_has_error(sc->conn)) {
        xcb_free_gc(sc->conn, sc->gc);
    }
    if (sc->conn && !xcb_connection_has_error(sc->conn)) {
        xcb_flush(sc->conn);
    }
    free(sc->swizzle_buf);
    free(sc);
}

VrooomXcbSwapchain *vrooom_xcb_swapchain_create(
    xcb_connection_t *conn,
    xcb_window_t window,
    uint32_t width,
    uint32_t height,
    uint32_t vk_format,
    uint32_t image_count,
    int has_scaling,
    int present_mode,
    int force_no_present) {
    if (!conn || !window || width == 0 || height == 0 || xcb_connection_has_error(conn)) {
        return NULL;
    }
    if (image_count < 2) image_count = 2;
    if (image_count > VROOOM_MAX_WSI_IMAGES) image_count = VROOOM_MAX_WSI_IMAGES;

    xcb_get_geometry_cookie_t gc_cookie = xcb_get_geometry(conn, window);
    xcb_get_geometry_reply_t *geom = xcb_get_geometry_reply(conn, gc_cookie, NULL);
    if (!geom) {
        return NULL;
    }
    uint8_t depth = geom->depth > 0 ? geom->depth : 24;
    uint32_t init_win_w = geom->width > 0 ? geom->width : width;
    uint32_t init_win_h = geom->height > 0 ? geom->height : height;
    free(geom);

    int is_fp16 = (vk_format == VK_FORMAT_R16G16B16A16_SFLOAT);
    int is_a2b10g10r10 = (vk_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    uint32_t bpp = is_fp16 ? 8u : 4u;
    uint64_t stride64 = (((uint64_t)width * (uint64_t)bpp) + 63ULL) & ~63ULL;
    if (stride64 < 64ULL) stride64 = 64ULL;
    if (stride64 > (uint64_t)UINT32_MAX || width > 0x7FFFu || height > 0x7FFFu) {
        return NULL;
    }

    VrooomXcbSwapchain *sc = (VrooomXcbSwapchain *)calloc(1, sizeof(*sc));
    if (!sc) return NULL;
    sc->conn = conn;
    sc->window = window;
    sc->depth = depth;
    sc->width = width;
    sc->height = height;
    sc->init_win_w = init_win_w;
    sc->init_win_h = init_win_h;
    sc->bpp = bpp;
    sc->stride = (uint32_t)stride64;
    sc->image_count = image_count;
    sc->present_mode = present_mode;
    sc->has_scaling = has_scaling;
    sc->is_a2b10g10r10 = is_a2b10g10r10;
    sc->is_fp16 = is_fp16;
    sc->needs_rb_swizzle =
        (vk_format == VK_FORMAT_R8G8B8A8_UNORM || vk_format == VK_FORMAT_R8G8B8A8_SRGB);

    uint32_t max_req_words = xcb_get_maximum_request_length(conn);
    sc->max_req_bytes = (max_req_words > 64u) ? (max_req_words * 4u - 256u) : 65536u;
    if (sc->max_req_bytes > 4u * 1024u * 1024u) {
        sc->max_req_bytes = 4u * 1024u * 1024u;
    }

    sc->gc = xcb_generate_id(conn);
    uint32_t gc_vals[1] = {0}; // graphics_exposures = 0
    xcb_create_gc(conn, sc->gc, window, XCB_GC_GRAPHICS_EXPOSURES, gc_vals);

    long ps_raw = sysconf(_SC_PAGESIZE);
    size_t page_sz = (ps_raw > 0) ? (size_t)ps_raw : 4096u;
    uint64_t raw_bytes64 = stride64 * (uint64_t)height;
    uint64_t alloc64 = (raw_bytes64 + (uint64_t)page_sz - 1ULL) & ~((uint64_t)page_sz - 1ULL);
    if (alloc64 == 0 || alloc64 > (uint64_t)SIZE_MAX) {
        vrooom_xcb_swapchain_destroy(sc);
        return NULL;
    }
    size_t alloc_size = (size_t)alloc64;

    // MIT-SHM works zero-copy only when the pixel layout matches the window's native X11 depth.
    // A2B10G10R10 requires software channel conversion on 24/32-bit X11 visuals (and RGB10A2
    // bit-repacking on 30-bit BGR10 visuals).
    int shm_shared_pixmaps = 0;
    int zero_copy_layout = (!sc->needs_rb_swizzle) && (!sc->is_fp16) && (!sc->is_a2b10g10r10)
                           && (depth == 24 || depth == 32)
                           && ((sc->stride / 4u) <= 0xFFFFu);
    int try_shm = zero_copy_layout && xcb_query_shm(conn, &shm_shared_pixmaps);
    sc->using_shm = try_shm;

    int try_present = 0;
#ifdef VROOOM_HAVE_XCB_PRESENT
    // When `has_scaling` is active and stride > width * 4, an XPresent shared pixmap would be
    // wider than `sc->width` and could blit right-edge padding onto a larger window; fall back
    // to `xcb_shm_put_image` (which explicitly clips to `src_w = sc->width`) in that case.
    int pixmap_clip_safe = (!sc->has_scaling) || (sc->stride == sc->width * 4u);
    if (!force_no_present && try_shm && shm_shared_pixmaps && pixmap_clip_safe) {
        try_present = xcb_query_present(conn, window, &sc->present_caps);
    }
#else
    (void)force_no_present;
    (void)shm_shared_pixmaps;
#endif

    int all_pixmaps_ok = try_present;
    for (uint32_t i = 0; i < image_count; i++) {
        VrooomXcbImage *img = &sc->images[i];
        img->shmid = -1;
        img->stride = sc->stride;
        img->mapped_size = alloc_size;
        img->state = VROOOM_XCB_IMG_IDLE;

        int shm_ok = 0;
        if (try_shm) {
            int shmid = shmget(IPC_PRIVATE, alloc_size, IPC_CREAT | 0600);
            if (shmid >= 0) {
                void *ptr = shmat(shmid, NULL, 0);
                if (ptr != (void *)-1) {
                    xcb_shm_seg_t seg = xcb_generate_id(conn);
                    xcb_void_cookie_t ac = xcb_shm_attach_checked(conn, seg, (uint32_t)shmid, 0);
                    xcb_generic_error_t *err = xcb_request_check(conn, ac);
                    // Mark segment for auto-removal as soon as server & client detach.
                    shmctl(shmid, IPC_RMID, NULL);
                    if (!err) {
                        img->mapped_ptr = ptr;
                        img->shmid = -1; // already marked IPC_RMID
                        img->shmseg = seg;
                        img->is_shm = 1;
                        shm_ok = 1;

#ifdef VROOOM_HAVE_XCB_PRESENT
                        if (all_pixmaps_ok) {
                            xcb_pixmap_t pix = xcb_generate_id(conn);
                            xcb_void_cookie_t pc = xcb_shm_create_pixmap_checked(
                                conn,
                                pix,
                                window,
                                (uint16_t)(sc->stride / 4u),
                                (uint16_t)sc->height,
                                sc->depth,
                                seg,
                                0);
                            xcb_generic_error_t *perr = xcb_request_check(conn, pc);
                            if (!perr) {
                                img->pixmap = pix;
                            } else {
                                free(perr);
                                all_pixmaps_ok = 0;
                            }
                        }
#endif
                    } else {
                        free(err);
                        shmdt(ptr);
                    }
                } else {
                    shmctl(shmid, IPC_RMID, NULL);
                }
            }
        }

        if (!shm_ok) {
            sc->using_shm = 0;
            all_pixmaps_ok = 0;
            void *ptr = mmap(NULL, alloc_size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (ptr == MAP_FAILED || !ptr) {
                sc->image_count = i;
                vrooom_xcb_swapchain_destroy(sc);
                return NULL;
            }
            img->mapped_ptr = ptr;
            img->is_shm = 0;
        }
    }

#ifdef VROOOM_HAVE_XCB_PRESENT
    if (all_pixmaps_ok) {
        // Register the private special event queue BEFORE selecting Present input so no
        // Present event can ever leak into the application's standard XCB/Xlib event queue.
        sc->event_id = xcb_generate_id(conn);
        sc->special_event =
            xcb_register_for_special_xge(conn, &xcb_present_id, sc->event_id, NULL);
        if (sc->special_event) {
            uint32_t event_mask = XCB_PRESENT_EVENT_MASK_CONFIGURE_NOTIFY |
                                  XCB_PRESENT_EVENT_MASK_COMPLETE_NOTIFY |
                                  XCB_PRESENT_EVENT_MASK_IDLE_NOTIFY;
            xcb_void_cookie_t sel =
                xcb_present_select_input_checked(conn, sc->event_id, window, event_mask);
            xcb_generic_error_t *serr = xcb_request_check(conn, sel);
            if (!serr) {
                sc->using_present = 1;
            } else {
                free(serr);
                sc->event_id = 0;
                teardown_present_state(sc);
            }
        } else {
            sc->event_id = 0;
            teardown_present_state(sc);
        }
    } else if (try_present) {
        // Clean up any partial pixmaps and fall back seamlessly to ShmPutImage/PutImage.
        teardown_present_state(sc);
    }
#else
    (void)all_pixmaps_ok;
#endif

    xcb_flush(conn);
    return sc;
}

int vrooom_xcb_swapchain_using_shm(const VrooomXcbSwapchain *sc) {
    return sc ? sc->using_shm : 0;
}

int vrooom_xcb_swapchain_using_present(const VrooomXcbSwapchain *sc) {
    return sc ? sc->using_present : 0;
}

void vrooom_xcb_swapchain_set_present_mode(VrooomXcbSwapchain *sc, int present_mode) {
    if (!sc) return;
    if (sc->present_mode != present_mode) {
        sc->present_mode = present_mode;
#ifdef VROOOM_HAVE_XCB_PRESENT
        if (sc->has_last_msc) {
            sc->next_target_msc = sc->last_present_msc + 1ULL;
        } else {
            sc->next_target_msc = 0;
        }
#endif
    }
}

uint32_t vrooom_xcb_swapchain_get_image(
    const VrooomXcbSwapchain *sc,
    uint32_t index,
    void **out_ptr,
    size_t *out_size,
    uint32_t *out_stride) {
    if (!sc || index >= sc->image_count) return 0;
    const VrooomXcbImage *img = &sc->images[index];
    if (out_ptr) *out_ptr = img->mapped_ptr;
    if (out_size) *out_size = img->mapped_size;
    if (out_stride) *out_stride = img->stride;
    return 1;
}

void vrooom_xcb_swapchain_release(VrooomXcbSwapchain *sc, uint32_t index) {
    if (!sc || index >= sc->image_count) return;
    VrooomXcbImage *img = &sc->images[index];
    if (img->state == VROOOM_XCB_IMG_ACQUIRED) {
        img->state = VROOOM_XCB_IMG_IDLE;
    }
}

int vrooom_xcb_swapchain_try_acquire(
    VrooomXcbSwapchain *sc,
    uint32_t *out_index,
    int *out_fd,
    uint32_t *out_presented_count,
    uint64_t *out_event_epoch,
    int *out_has_pending_seq) {
    if (out_fd) *out_fd = -1;
    if (out_presented_count) *out_presented_count = 0;
    if (out_event_epoch) *out_event_epoch = 0;
    if (out_has_pending_seq) *out_has_pending_seq = 0;
    if (!sc || !out_index || xcb_connection_has_error(sc->conn)) {
        return -2;
    }

#ifdef VROOOM_HAVE_XCB_PRESENT
    if (sc->using_present) {
        pump_present_events_nonblock(sc);
        if (sc->surface_lost || xcb_connection_has_error(sc->conn)) {
            return -2;
        }
        if (sc->out_of_date) {
            return 2;
        }
        for (uint32_t k = 0; k < sc->image_count; k++) {
            uint32_t idx = (sc->next_idx + k) % sc->image_count;
            if (sc->images[idx].state == VROOOM_XCB_IMG_IDLE) {
                sc->images[idx].state = VROOOM_XCB_IMG_ACQUIRED;
                sc->next_idx = (idx + 1u) % sc->image_count;
                *out_index = idx;
                return 0;
            }
        }
        xcb_flush(sc->conn);
        if (out_fd) *out_fd = xcb_get_file_descriptor(sc->conn);
        if (out_presented_count) *out_presented_count = sc->presented_count;
        if (out_event_epoch) *out_event_epoch = sc->event_epoch;
        if (out_has_pending_seq) {
            int pending = 0;
            for (uint32_t i = 0; i < sc->image_count; i++) {
                if (sc->images[i].has_present_seq) {
                    pending = 1;
                    break;
                }
            }
            *out_has_pending_seq = pending;
        }
        return 3; // VK_NOT_READY
    }
#endif

    *out_index = sc->next_idx;
    sc->next_idx = (sc->next_idx + 1u) % sc->image_count;
    return 0;
}

int vrooom_xcb_swapchain_probe_liveness(VrooomXcbSwapchain *sc) {
    if (!sc || !sc->conn || xcb_connection_has_error(sc->conn)) {
        return -2;
    }
#ifdef VROOOM_HAVE_XCB_PRESENT
    if (!sc->using_present) {
        return 0;
    }
    // Round-trip `xcb_get_geometry` advances XCB's processed sequence past any pending
    // `xcb_present_pixmap_checked` so BadWindow/BadMatch errors surface immediately via
    // `xcb_poll_for_reply` and destroyed windows are detected without hanging forever.
    xcb_get_geometry_cookie_t gc = xcb_get_geometry(sc->conn, sc->window);
    xcb_generic_error_t *gerr = NULL;
    xcb_get_geometry_reply_t *geom = xcb_get_geometry_reply(sc->conn, gc, &gerr);
    if (!geom) {
        free(gerr);
        sc->surface_lost = 1;
    } else {
        if (!sc->has_scaling &&
            (geom->width != sc->init_win_w || geom->height != sc->init_win_h)) {
            sc->out_of_date = 1;
        }
        free(geom);
    }
    pump_present_events_nonblock(sc);
    if (sc->surface_lost || xcb_connection_has_error(sc->conn)) {
        return -2;
    }
    if (sc->out_of_date) {
        return 2;
    }
#endif
    return 0;
}

int vrooom_xcb_swapchain_get_progress(
    VrooomXcbSwapchain *sc,
    uint32_t *out_completed_sbc,
    uint32_t *out_idle_serials,
    int *out_fd,
    uint64_t *out_event_epoch) {
    if (out_completed_sbc) *out_completed_sbc = 0;
    if (out_fd) *out_fd = -1;
    if (out_event_epoch) *out_event_epoch = 0;
    if (!sc || !sc->conn || xcb_connection_has_error(sc->conn)) {
        return -2;
    }
#ifdef VROOOM_HAVE_XCB_PRESENT
    if (sc->using_present) {
        pump_present_events_nonblock(sc);
        if (out_completed_sbc) *out_completed_sbc = sc->completed_sbc;
        if (out_idle_serials) {
            for (uint32_t i = 0; i < VROOOM_MAX_WSI_IMAGES; i++) {
                out_idle_serials[i] =
                    (i < sc->image_count) ? sc->images[i].last_idle_serial : 0;
            }
        }
        if (out_fd) *out_fd = xcb_get_file_descriptor(sc->conn);
        if (out_event_epoch) *out_event_epoch = sc->event_epoch;
        if (sc->surface_lost || xcb_connection_has_error(sc->conn)) {
            return -2;
        }
        if (sc->out_of_date) {
            return 2;
        }
    }
#else
    (void)out_idle_serials;
#endif
    return 0;
}

int vrooom_xcb_swapchain_acquire(
    VrooomXcbSwapchain *sc,
    uint64_t timeout_ns,
    uint32_t *out_index) {
    if (!sc || !out_index || xcb_connection_has_error(sc->conn)) {
        return -2;
    }

#ifdef VROOOM_HAVE_XCB_PRESENT
    if (sc->using_present) {
        uint64_t deadline_ns = UINT64_MAX;
        if (timeout_ns == 0) {
            deadline_ns = 0;
        } else if (timeout_ns != UINT64_MAX) {
            uint64_t now = xcb_mono_now_ns();
            deadline_ns =
                (UINT64_MAX - now > timeout_ns) ? (now + timeout_ns) : (UINT64_MAX - 1ULL);
        }

        int empty_spins = 0;
        uint64_t wait_start_ns = xcb_mono_now_ns();
        for (;;) {
            int fd = -1;
            uint32_t presented = 0;
            uint64_t epoch_before = 0;
            int rc = vrooom_xcb_swapchain_try_acquire(
                sc, out_index, &fd, &presented, &epoch_before, NULL);
            if (rc != 3) {
                return rc;
            }
            if (deadline_ns == 0) {
                return 3; // VK_NOT_READY
            }
            if (presented == 0) {
                return 1; // VK_TIMEOUT
            }

            int wait_ms = 5;
            uint64_t rem_ns = UINT64_MAX;
            if (deadline_ns != UINT64_MAX) {
                uint64_t now = xcb_mono_now_ns();
                if (now >= deadline_ns) {
                    return 1; // VK_TIMEOUT
                }
                rem_ns = deadline_ns - now;
                uint64_t rem_ms = (rem_ns / 1000000ULL) + ((rem_ns % 1000000ULL) != 0 ? 1ULL : 0ULL);
                wait_ms = (rem_ms > 5ULL) ? 5 : (int)rem_ms;
                if (wait_ms < 1) wait_ms = 1;
            }

            if (presented > 0 && (xcb_mono_now_ns() - wait_start_ns) >= 50000000ULL) {
                int prc = vrooom_xcb_swapchain_probe_liveness(sc);
                if (prc != 0) {
                    return prc;
                }
                wait_start_ns = xcb_mono_now_ns();
            }

            if (fd < 0) {
                return -2;
            }
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int pr = poll(&pfd, 1, wait_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return -2;
            }
            if (pr > 0 && (pfd.revents & (POLLERR | POLLNVAL))) {
                return -2;
            }
            if (pr > 0 && (pfd.revents & POLLHUP) && !(pfd.revents & POLLIN)) {
                pump_present_events_nonblock(sc);
                if (sc->surface_lost || xcb_connection_has_error(sc->conn)) {
                    return -2;
                }
            }
            pump_present_events_nonblock(sc);
            if (sc->event_epoch != epoch_before) {
                empty_spins = 0;
                wait_start_ns = xcb_mono_now_ns();
            } else if (pr > 0) {
                // Avoid 100% CPU busy-spin if another thread currently holds XCB's reader lock.
                if (++empty_spins >= 2) {
                    uint64_t sleep_ns = rem_ns < 500000ULL ? rem_ns : 500000ULL;
                    struct timespec ts;
                    ts.tv_sec = 0;
                    ts.tv_nsec = (long)sleep_ns;
                    nanosleep(&ts, NULL);
                }
            }
        }
    }
#else
    (void)timeout_ns;
#endif

    *out_index = sc->next_idx;
    sc->next_idx = (sc->next_idx + 1u) % sc->image_count;
    return 0;
}

int vrooom_xcb_swapchain_present(
    VrooomXcbSwapchain *sc, uint32_t index, uint32_t *out_serial) {
    if (out_serial) *out_serial = 0;
    if (!sc || index >= sc->image_count || xcb_connection_has_error(sc->conn)) {
        return -2;
    }
    VrooomXcbImage *img = &sc->images[index];

#ifdef VROOOM_HAVE_XCB_PRESENT
    if (sc->using_present && img->pixmap) {
        pump_present_events_nonblock(sc);
        if (sc->surface_lost || xcb_connection_has_error(sc->conn)) {
            return -2;
        }
        if (sc->out_of_date) {
            return 2;
        }

        uint32_t options = XCB_PRESENT_OPTION_NONE;
        uint64_t target_msc = 0;
        uint64_t divisor = 0;
        uint64_t remainder = 0;

        if (sc->present_mode == VROOOM_PRESENT_MODE_IMMEDIATE) {
            options |= XCB_PRESENT_OPTION_ASYNC;
            if (sc->present_caps & XCB_PRESENT_CAPABILITY_ASYNC_MAY_TEAR) {
                options |= XCB_PRESENT_OPTION_ASYNC_MAY_TEAR;
            }
        } else if (sc->present_mode == VROOOM_PRESENT_MODE_MAILBOX) {
            // Vulkan §34.8 forbids tearing in MAILBOX: omit `ASYNC` and target `msc = 0` so
            // any pending unpresented pixmap is replaced cleanly for the next vblank.
            options = XCB_PRESENT_OPTION_NONE;
            target_msc = 0;
        } else if (sc->present_mode == VROOOM_PRESENT_MODE_FIFO_LATEST_READY) {
            options = XCB_PRESENT_OPTION_NONE;
            target_msc = sc->has_last_msc ? (sc->last_present_msc + 1ULL) : 0ULL;
        } else {
            if (sc->present_mode == VROOOM_PRESENT_MODE_FIFO_RELAXED) {
                options |= XCB_PRESENT_OPTION_ASYNC;
            }
            if (sc->has_last_msc) {
                uint64_t min_msc = sc->last_present_msc + 1ULL;
                target_msc = (sc->next_target_msc > min_msc) ? sc->next_target_msc : min_msc;
                sc->next_target_msc = target_msc + 1ULL;
            } else if (sc->presented_count > 0) {
                // Queue a second FIFO frame before the first COMPLETE_NOTIFY reports the
                // initial MSC by pacing it to the next vblank boundary.
                divisor = 1;
                remainder = 0;
            }
        }

        if (img->has_present_seq) {
            xcb_discard_reply(sc->conn, img->present_seq);
            img->has_present_seq = 0;
        }
        if (img->state != VROOOM_XCB_IMG_PRESENTED) {
            img->state = VROOOM_XCB_IMG_PRESENTED;
            sc->presented_count++;
        }

        uint32_t serial = ++sc->send_sbc;
        if (serial == 0) serial = ++sc->send_sbc;
        img->last_present_serial = serial;
        if (out_serial) *out_serial = serial;

        xcb_void_cookie_t pc = xcb_present_pixmap_checked(
            sc->conn,
            sc->window,
            img->pixmap,
            serial,
            XCB_NONE,
            XCB_NONE,
            0,
            0,
            XCB_NONE,
            XCB_NONE,
            XCB_NONE,
            options,
            target_msc,
            divisor,
            remainder,
            0,
            NULL);
        img->present_seq = pc.sequence;
        img->has_present_seq = 1;
        xcb_flush(sc->conn);

        pump_present_events_nonblock(sc);
        if (sc->surface_lost || xcb_connection_has_error(sc->conn)) {
            return -2;
        }
        if (sc->out_of_date) {
            return 2;
        }
        return 0;
    }
#endif

    if (img->is_shm && !sc->needs_rb_swizzle && !sc->is_fp16 && !sc->is_a2b10g10r10 &&
        sc->depth != 30) {
        uint16_t total_w = (uint16_t)(sc->stride / 4u);
        xcb_shm_put_image(
            sc->conn,
            sc->window,
            sc->gc,
            total_w,
            (uint16_t)sc->height,
            0,
            0,
            (uint16_t)sc->width,
            (uint16_t)sc->height,
            0,
            0,
            sc->depth,
            XCB_IMAGE_FORMAT_Z_PIXMAP,
            0,
            img->shmseg,
            0);
    } else {
        uint32_t row_bytes = sc->width * 4u;
        uint32_t rows_per_chunk = sc->max_req_bytes / row_bytes;
        if (rows_per_chunk == 0) rows_per_chunk = 1;
        if (rows_per_chunk > sc->height) rows_per_chunk = sc->height;

        size_t chunk_bytes = (size_t)rows_per_chunk * (size_t)row_bytes;
        if (sc->swizzle_cap < chunk_bytes) {
            uint8_t *nb = (uint8_t *)realloc(sc->swizzle_buf, chunk_bytes);
            if (!nb) return -1;
            sc->swizzle_buf = nb;
            sc->swizzle_cap = chunk_bytes;
        }

        const uint8_t *src = (const uint8_t *)img->mapped_ptr;
        for (uint32_t y = 0; y < sc->height; y += rows_per_chunk) {
            uint32_t n_rows = sc->height - y;
            if (n_rows > rows_per_chunk) n_rows = rows_per_chunk;
            for (uint32_t r = 0; r < n_rows; r++) {
                const uint8_t *srow = src + (size_t)(y + r) * (size_t)sc->stride;
                uint8_t *drow = sc->swizzle_buf + (size_t)r * (size_t)row_bytes;
                if (sc->is_fp16) {
                    const uint16_t *hrow = (const uint16_t *)srow;
                    if (sc->depth == 30) {
                        uint32_t *dwrow = (uint32_t *)drow;
                        for (uint32_t x = 0; x < sc->width; x++) {
                            uint32_t r8 = f16_to_u8_clamped(hrow[x * 4 + 0]);
                            uint32_t g8 = f16_to_u8_clamped(hrow[x * 4 + 1]);
                            uint32_t b8 = f16_to_u8_clamped(hrow[x * 4 + 2]);
                            uint32_t r10 = (r8 << 2) | (r8 >> 6);
                            uint32_t g10 = (g8 << 2) | (g8 >> 6);
                            uint32_t b10 = (b8 << 2) | (b8 >> 6);
                            dwrow[x] = (0x3u << 30) | (r10 << 20) | (g10 << 10) | b10;
                        }
                    } else {
                        for (uint32_t x = 0; x < sc->width; x++) {
                            drow[x * 4 + 0] = f16_to_u8_clamped(hrow[x * 4 + 2]);
                            drow[x * 4 + 1] = f16_to_u8_clamped(hrow[x * 4 + 1]);
                            drow[x * 4 + 2] = f16_to_u8_clamped(hrow[x * 4 + 0]);
                            drow[x * 4 + 3] = f16_to_u8_clamped(hrow[x * 4 + 3]);
                        }
                    }
                } else if (sc->is_a2b10g10r10) {
                    const uint32_t *wrow = (const uint32_t *)srow;
                    if (sc->depth == 30) {
                        // X11 depth-30 TrueColor visuals typically use R[29:20] G[19:10] B[9:0].
                        uint32_t *dwrow = (uint32_t *)drow;
                        for (uint32_t x = 0; x < sc->width; x++) {
                            uint32_t w = wrow[x];
                            uint32_t r = w & 0x3FFu;
                            uint32_t g = (w >> 10) & 0x3FFu;
                            uint32_t b = (w >> 20) & 0x3FFu;
                            uint32_t a = (w >> 30) & 0x3u;
                            dwrow[x] = (a << 30) | (r << 20) | (g << 10) | b;
                        }
                    } else {
                        // Convert A2B10G10R10 (R[9:0], G[19:10], B[29:20], A[31:30]) -> 8-bit BGRA.
                        for (uint32_t x = 0; x < sc->width; x++) {
                            uint32_t w = wrow[x];
                            uint32_t r10 = w & 0x3FFu;
                            uint32_t g10 = (w >> 10) & 0x3FFu;
                            uint32_t b10 = (w >> 20) & 0x3FFu;
                            uint32_t a2 = (w >> 30) & 0x3u;
                            drow[x * 4 + 0] = (uint8_t)((b10 * 255u + 511u) / 1023u);
                            drow[x * 4 + 1] = (uint8_t)((g10 * 255u + 511u) / 1023u);
                            drow[x * 4 + 2] = (uint8_t)((r10 * 255u + 511u) / 1023u);
                            drow[x * 4 + 3] = (uint8_t)(a2 * 85u);
                        }
                    }
                } else if (sc->depth == 30) {
                    // Expand 8-bit RGBA/BGRA swapchain into depth-30 X11 R[29:20] G[19:10] B[9:0].
                    uint32_t *dwrow = (uint32_t *)drow;
                    for (uint32_t x = 0; x < sc->width; x++) {
                        uint32_t r8 = sc->needs_rb_swizzle ? srow[x * 4 + 0] : srow[x * 4 + 2];
                        uint32_t g8 = srow[x * 4 + 1];
                        uint32_t b8 = sc->needs_rb_swizzle ? srow[x * 4 + 2] : srow[x * 4 + 0];
                        uint32_t a2 = (uint32_t)srow[x * 4 + 3] >> 6;
                        uint32_t r10 = (r8 << 2) | (r8 >> 6);
                        uint32_t g10 = (g8 << 2) | (g8 >> 6);
                        uint32_t b10 = (b8 << 2) | (b8 >> 6);
                        dwrow[x] = (a2 << 30) | (r10 << 20) | (g10 << 10) | b10;
                    }
                } else if (sc->needs_rb_swizzle) {
                    for (uint32_t x = 0; x < sc->width; x++) {
                        drow[x * 4 + 0] = srow[x * 4 + 2];
                        drow[x * 4 + 1] = srow[x * 4 + 1];
                        drow[x * 4 + 2] = srow[x * 4 + 0];
                        drow[x * 4 + 3] = srow[x * 4 + 3];
                    }
                } else {
                    memcpy(drow, srow, row_bytes);
                }
            }
            xcb_put_image(
                sc->conn,
                XCB_IMAGE_FORMAT_Z_PIXMAP,
                sc->window,
                sc->gc,
                (uint16_t)sc->width,
                (uint16_t)n_rows,
                0,
                (int16_t)y,
                0,
                sc->depth,
                n_rows * row_bytes,
                sc->swizzle_buf);
        }
    }
    xcb_flush(sc->conn);

    // Check if the window was resized after swapchain creation (also syncs MIT-SHM with X server).
    if (!sc->has_scaling) {
        uint32_t cur_w = 0, cur_h = 0;
        if (vrooom_xcb_get_window_size(sc->conn, sc->window, &cur_w, &cur_h)) {
            if (cur_w != sc->init_win_w || cur_h != sc->init_win_h) {
                return 2; // VK_ERROR_OUT_OF_DATE_KHR
            }
        }
    } else if (img->is_shm) {
        // Ensure X server has finished reading the SHM segment before next acquire overwrites it.
        xcb_get_input_focus_reply_t *sync_rep =
            xcb_get_input_focus_reply(sc->conn, xcb_get_input_focus(sc->conn), NULL);
        free(sync_rep);
    }
    return 0;
}
