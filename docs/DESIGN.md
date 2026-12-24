# VROOOM — Architecture & Design Document

> **VROOOM**: **V**ulkan **R**ust **O**ut-**o**f-**O**rder **M**achine *(Subtitle: "No OOM in VROOOM")*
> **Repository:** `~/gits/vrooom`
> **Status:** Active Design v0.4 (Hardened Vulkan 1.4 Implementation)
> **Target:** Pure-Rust (+ minimal C Wayland/XCB WSI) 64-bit Software Vulkan 1.4 Installable Client Driver (ICD) with Cranelift Wide-Wave SIMD Shader & Sampler JIT

---

## 1. Goals & Core Design Principles

1. **Real Spec-Driven Vulkan 1.4 ICD**: Implements the Khronos Vulkan Loader ↔ ICD v7 ABI (`libvulkan_vrooom.so` + `vrooom_icd.json`) on Linux and the AOSP `hwvulkan.h` SP-HAL (`vulkan.vrooom.so`) on 64-bit Android so unmodified Vulkan 1.0–1.4 workloads (`vulkaninfo`, `vkcube`, `vkQuake`, Chromium/ANGLE, Skia/SurfaceFlinger, `VK-GL-CTS`, `Vulkan-Samples`) run via `VK_DRIVER_FILES` or `ro.hardware.vulkan=vrooom`.
   - **Spec Honesty**: Until formal Khronos CTS certification is completed, `VkPhysicalDeviceDriverProperties::conformanceVersion` and `VkPhysicalDeviceVulkan12Properties::conformanceVersion` report `0.0.0.0` per Vulkan §4.1.
   - **64-bit Only**: `vrooom-vk` enforces `#[cfg(target_pointer_width = "64")]` at compile time (`Android.bp` specifies `compile_multilib: "64"`).
2. **Bounded Steady-State Allocation & Explicit OOM Routing**:
   - Hot-path execution uses pre-allocated fixed-size generational object pools (`SlotPool` with FIFO free queue and fallible `try_insert`), 64-byte-aligned chained command token slabs (`TokenChunk` with fallible `try_new_with_dispatch` and `oom_or_overflow` propagation to `vkEndCommandBuffer`), 512-byte zero-paged `BinBlockPool` slabs (`BIN_BLOCK_POOL_CAP = 65536`), and 128-byte cache-line-padded bounded lock-free ring buffers (`BoundedRing`, `MagazineIndexPool`).
   - Host allocation failures (JIT slab `mmap`, shader/sampler compile OOM, command buffer slab overflow, descriptor/memory/swapchain pool exhaustion) return `VK_ERROR_OUT_OF_HOST_MEMORY` rather than panicking or aborting.
3. **Out-of-Order Multicore Execution with Adaptive Backpressure**:
   - Dedicated Command Processor (CP) thread per `VkDevice` consuming a per-queue FIFO submission ring with strict completion ordering (`submit_seq` contiguous watermark + `completed_epoch`).
   - Fixed-size worker pool (`1..=255` workers) serving Parallel Geometry (`ParallelGeomBatch`), Super-Tile Rasterization + Fragment Shading + ROP (`SuperTileScheduler`), Dedicated Compute Units (`ComputeUnit`), and Parallel Transfers (`ParallelTransferBatch`).
   - **Adaptive Role-Switching ("Join the Party")**: When tile/bin pools or backend queues reach high-water pressure, workers prioritize draining tiles/backend work before accepting new upstream geometry, preventing deadlock without unbounded queues.
4. **Shared Multi-Buffered Cranelift JIT Arena (`JitArenaPool`)**:
   - **Shaders & Specialized Samplers**: SPIR-V stages (Compute, Vertex, Geometry, Fragment) and specialized texture sampler helpers are compiled via Cranelift (`cranelift-*` 0.136) into a **shared per-device `JitArenaPool`** using segregated W^X `mmap` slabs (`Executable`, `ReadOnly`, `Writable`) rather than leaking a `JITModule` per shader.
   - **SHA-256 Content-Addressed Caching**: Compiled shaders are deduplicated by FIPS 180-4 SHA-256 over `(stage, SPIR-V words, entry point, specialization constants, binding remap, ISA config)`. `JITModule` metadata is dropped immediately after relocating bytes into an arena slab and issuing an `Arc`-refcounted `JitCodeLease`.
   - **Double-Buffered Quiescent Epoch Reclamation**: Standby slabs rotate cleanly once all referencing leases drop and CP quiescence advances the retirement epoch (plus explicit AArch64 icache flush + `membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)`).
5. **Direct-Threaded Command Buffer Replay**:
   - `vkCmd*` recording emits 64-byte-aligned packets in `TokenChunk` slabs paired with pre-resolved handler function pointers (`CmdFnPtr`), executing repeated command buffers via bounded direct-threaded tail dispatch (`run_threaded`) with secondary CB recursion depth bounded (`MAX_EXEC_DEPTH = 8`).
6. **Wayland, XCB, Headless & Android WSI**:
   - Linux desktop: Wayland (`VK_KHR_wayland_surface`, `zwp_linux_dmabuf_v1` with `DMA_BUF_IOCTL_SYNC` coherency + `wl_shm` fallback), X11/XCB (`VK_KHR_xcb_surface`, `MIT-SHM` + `xcb_put_image` fallback with FP16→BGRA8 presentation), and `VK_EXT_headless_surface`.
   - Android: `VK_ANDROID_native_buffer` (v10), `VK_ANDROID_external_memory_android_hardware_buffer` (v5), `VK_ANDROID_external_format_resolve` (v1), and kernel `sync_file` interop (`SYNC_IOC_MERGE`, `SYNC_IOC_FILE_INFO`, `SYNC_IOC_SET_DEADLINE`).

---

## 2. Vulkan Loader ↔ ICD Interface & Panic Firewall

- **ICD v7 Entry Points (`crates/vrooom-icd/src/lib.rs`)**:
  - `vk_icdNegotiateLoaderICDInterfaceVersion` (rejects version `0`, negotiates up to v7), `vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`, `vkGetDeviceProcAddr`.
- **Dispatchable Handles** (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `VkCommandBuffer`): Pinned `#[repr(C)]` structs whose first word is `VK_LOADER_DATA` initialized to `ICD_LOADER_MAGIC` (`0x01CDC0DE`).
- **Non-Dispatchable Handles**: 64-bit generational handles `(gen: 24b | kind: 8b | slot: 32b)` backed by per-device FIFO `SlotPool`s (`0 == VK_NULL_HANDLE`).
- **Panic Firewall**: All generated `extern "system" fn` trampolines, manual `vk_icd*` exports, Android `HMI` / HAL entry points, and worker job/tile closures wrap execution in `std::panic::catch_unwind` so Rust panics never unwind across C FFI boundaries or kill worker threads silently.

---

## 3. Spec-Driven Codegen (`scripts/`)

- `bindgen` on `scripts/wrapper.h` (`third_party/Vulkan-Headers/include/vulkan/{vulkan.h,vk_icd.h}`) → `crates/vrooom-vk/src/generated/sys.rs`.
- `scripts/gen_vk.py` subclassing `third_party/vulkan-object`'s `BaseGenerator` on `vk.xml` → `dispatch.rs`, `cmd_opcodes.rs`, `formats.rs`, `extensions.rs`, `handles.rs`.
- `scripts/gen_spirv.py` on `SPIRV-Headers` unified JSON grammars → `crates/vrooom-spirv/src/generated/grammar.rs`.

---

## 4. Pipeline, Memory Hierarchy & Multicore Scheduler

```
vkCmd* → TokenChunk (64B-aligned slabs, direct-threaded CmdFnPtr) → vkQueueSubmit
  → Per-Device CP Thread (strict per-queue FIFO + timeline/binary/fence wait queue)
    ├─► ParallelGeomBatch (VS/GS W-wide + 18-vert Clip/Cull + per-shard 8K super-tile bucketing)
    │     └─► BinBlockPool (512B blocks, 63 tri indices/block) → SuperTileScheduler (S32 or S64)
    │           └─► Exclusive Super-Tile Owner Worker (32×32 or 64×64):
    │                 ├─► SuperTileCache (L1 local + ScreenTileQuarterPool + SharedCachePool)
    │                 ├─► Coarse & Per-8×8-Tile Hi-Z (conservative (-inf,+inf) zero-paged)
    │                 ├─► Monomorphized 1× / 4× MSAA Rasterizer (i128 det, 8-bit subpixel)
    │                 ├─► Early-Z → Pull-Model FS Wave (W ∈ {4,16,64}) → Late DS → Wave ROP
    │                 └─► Direct-from-Cache 4× MSAA Resolve / Fast-Clear Plane Resolve
    ├─► ComputeUnit Array (per-worker 64 KiB LDS + 2 MiB coroutine spill slab)
    └─► ParallelTransferBatch (band-split clears, blits, copies, MSAA resolves)
```

### 4.1 8K Super-Tile Scheduler (`crates/vrooom-sched/src/tile_sched.rs`)
- Supports up to **8192 × 8192** render targets (`MAX_TILES = 1,048,576` 8×8 tiles; `MAX_SUPER_TILES = 16,384` at `S64` or `65,536` at `S32`, configurable via `VROOOM_SUPER_TILE=32|64`).
- Wait-free singly-linked intrusive FIFO queues per super-tile (`128 B` `CachePadded` headers) with a self-healing lock-free 2-tier bitmask tree (`L0`/`L1`/`L2`).
- **Exclusive Super-Tile Ownership**: At most one worker owns a super-tile at any moment (`ReleaseGuard` guarantees release even across unwind), eliminating locks/atomics inside tile caches, `HiZTable`, `MsaaPackedTable`, and `FastClearPlane`.
- **Stall Recovery**: If `BinBlockPool` (`65,536` blocks) nears exhaustion on huge draws, the CP thread drains in-flight super-tiles mid-draw and recycles magazines cleanly.

### 4.2 Tile & Shared Cache Hierarchy (`graphics.rs`, `rop.rs`, `shared_cache.rs`)
- **`SuperTileCache` + Unified 4-Quarter Planner**: Allocates 1, 2, or 4 quarters (`256 B / 512 B / 1024 B` per 8×8 tile) across up to 8 MRTs and depth/stencil (`1×` and `4× MSAA`), persisting hot super-tiles across draws via `ScreenTileQuarterPool` (`VROOOM_SCREEN_TILE_CACHE_MB`, default `16` MiB).
- **`SharedCachePool` (`crates/vrooom-jit/src/shared_cache.rs`)**: Global 64 KiB chunk pool (`VROOOM_SHARED_CACHE_MB`, default `16` MiB) serving both overflow render-target tiles and **uncached read-only texture caching** (e.g., ARM64/Android gralloc DMA-BUF textures). Texture cache tags are 64-byte aligned, keyed on full `(64-bit gen, base_va, tile_xy, bpp, src_stride, img_wh)`, use zero-atomic hit fast paths, and protect active pins with `TAG_EVICTING` CAS before `MADV_DONTNEED` reclamation (`discard_idle_textures`).
- **Fast-Clear & MSAA Packed Compression**: `FastClearPlane` defers full-tile clears until first touch or pass end; fallback direct-framebuffer writes materialize pending super-tiles immediately via `FastClearPlane::resolve_supertile` and clear `MsaaPackedTable` bits. 4× MSAA `TileMsaa4` / `TileMsaa4S8` keeps fully covered opaque pixels single-sample packed (`s0`) and resolves directly from cache.

### 4.3 Memory-Ordering Contracts & Lock Hierarchy
- **Worker Sleep / Wake Dekker Protocol**: Workers increment `sleeping_workers` (`SeqCst`), execute `fence(SeqCst)`, and re-verify all ring `approx_len()` + `has_ready_tiles()` before waiting on `wake_cv`. Producers enqueue (`Release`), execute `fence(SeqCst)`, and inspect `sleeping_workers` (`SeqCst`) before notifying `wake_cv` — mathematically eliminating lost wakeups on ARM64 / weak memory models.
- **Lock Ordering (Strict Hierarchy — Never Invert)**:
  1. `CommandQueue` / `CpShared::queue_lock` (submission intake)
  2. `DevicePools::*` individual pool mutexes (never hold two pool locks in conflicting order; `desc_sets` / `images` / `buffers` / `memories` are acquired leaf-only)
  3. `JitArenaPool` internal mutex (released *before* compiling shaders/samplers; never held across Cranelift codegen)
  4. `WakeNotify` / `FenceState` / `SemaphoreState` condvar mutexes (leaf locks only)
- **Descriptors & Inline UBOs**: `DescriptorSetState::inline_ubo` uses lazy per-set copy-on-write `Option<Arc<[u8; 1024]>>` (no global 2 MiB fixed slab limit); active draw/dispatch states retain `Arc` snapshots until completion. Compute descriptor tables track `populated_*_masks` for sparse $O(\text{bound})$ clearing.

---

## 5. Wide-Wave SIMD JIT, Geometry, MSAA, Textures & Ray Tracing

### 5.1 Configurable Wide-Wave SIMD (`W ∈ {4, 16, 64}`) & Cranelift Compiler (`vrooom-jit`)
- Logical wave width `W` (`VROOOM_WAVE_WIDTH`, default `64`) lowers to `W/4` 128-bit Cranelift `F32X4`/`I32X4` strips so every 4-lane strip is a 2×2 pixel quad and a Vulkan subgroup (`subgroupSize = 4`).
- **SPIR-V Correctness**: Full 64-bit `OpSwitch` decoding, safe integer division (`INT_MIN / -1` and div-by-zero guarded against `SIGFPE`), true floor-modulus `OpSMod`, two-phase snapshot/commit `OpPhi` edge copies (handling cyclic swaps), `fs_killed_mask_var` preserving helper & demoted lanes across `OpFunctionCall`, `OpVectorShuffle` `undef` (`0xFFFF_FFFF`) handling, `OpControlBarrier` workgroup-only coroutine lowering (`subgroupBarrier()` stays inline without yielding), heterogeneous `OpCompositeInsert`, and `EarlyFragmentTests` execution mode tracking.
- **Pull-Model Fragment Interpolation & Clipping**: `vrooom-rast` uses `i128` edge/determinant math (overflow-free up to ±32,000 px), safe 18-vertex clipping (`MAX_CLIP_POLY_VERTS = 18` for 6 frustum + 8 `ClipDistance` planes) preserving `Flat` provoking-vertex attributes and `NoPerspective` screen-space interpolation (`s = t * nxt.w / dst.w`), plus `TriangleSetup::is_line` gating line stipple strictly to lines.
- **Geometry Shaders & Transform Feedback**: Full GS invocations, adjacency topologies, layered/multiview rendering, multi-stream rasterization (`rasterization_stream`), and `VK_EXT_transform_feedback`.

### 5.2 4× MSAA, ROP, Depth/Stencil & Hi-Z (`rop.rs`, `depth_stencil.rs`)
- **4× MSAA**: Monomorphized `MSAA = false | true` rasterizer, 8-bit subpixel precision, programmable sample locations (`VK_EXT_sample_locations`), sample-rate shading (per-sample edge repetition + interior coalescing when safe), and `alphaToCoverage` / `alphaToOne` (strictly disabled on integer color attachments per Vulkan §27.6).
- **ROP & Blending**: Unaligned SIMD loads (`_mm256_loadu_ps` / `_mm_loadu_ps` on x86-64, `vld1q_*` / `vld4_u8` / `vst4_u8` on AArch64 NEON), float blending disabled on integer color formats (`VK_FORMAT_*_{UINT,SINT}`), `NaN`/`Inf`-safe `is_noop_alpha_over_wave`, `VK_FORMAT_A8_UNORM` + full-format `VkLogicOp` support on both 1× and 4× MSAA, and 16,384-entry `LINEAR_TO_SRGB_LUT` (`<= 1` 8-bit ULP).
- **Depth/Stencil & Conservative Hi-Z**: `f64` `D16`/`D24` quantization applied consistently across clears, fast-clear arming, depth comparisons, and Hi-Z updates; unclamped center depth + per-sample `dz_s[s]` clamped *after* offset; zero-paged `HiZTile` XOR-encoded so all-zero memory decodes to `(-inf, +inf)`; partial border 8×8 tiles and `NaN` depth writes poison Hi-Z conservatively; Hi-Z and Early-Z are gated off when `fs.has_mem_writes && !fs.early_fragment_tests`.

### 5.3 Texture Sampling, Compression & Ray Tracing (`texture.rs`, `sampler_jit.rs`, `astc.rs`, `etc2.rs`, `ycbcr.rs`, `rt.rs`)
- **Specialized Sampler JIT**: Unlocked compilation into `JitArenaPool` with entry bounds checks, 64-bit wrap math, per-shader cap (64 entries with epoch retirement), and full fallback supporting `1D`/`2D`/`3D`/`Cube`/array, mipmaps (`mipLodBias` on both implicit and explicit LOD per Vulkan §16.9.1), anisotropy, gather, `QueryLod`, `ASTC` LDR, `ETC2`/`EAC` (heap-allocated thread-local block caches), and multi-plane `YCbCr` (`BT.601`/`BT.709`/`BT.2020`).
- **Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`)**: 2-wide SAH BVH (`BVH2`), fixed-stack iterative DFS construction, singular TLAS transform rejection, validated AS serialization/deserialization, watertight IEEE slab `intersect_aabb` (Ize 2013 `tmax` ULP guard + exact `±0.0` axis containment), and object-space Woop–Benthin–Wald watertight triangle intersection (Vulkan §38.4.2).

### 5.4 Security & Untrusted Input Model
- **`VK_EXT_pipeline_binary` (`pipeline_bin.rs`)**: Keys include SHA-256 + target arch/ABI version; decoder validates remaining byte length before every `Vec::with_capacity`, validates strict booleans/UTF-8, rejects trailing bytes, and preserves `rasterization_stream`.
- **External Memory / Sync FDs**: `fstat` validates shared-memory fence/timeline sizes before `mmap`; `import_fd` rejects 0-byte regular files and closes duplicated FDs on failure; `sync_file` handles `EINTR` and Android `-1` merge semantics safely.

---

## 6. Target CPU / SIMD Baseline

- **x86-64**: Portable SSE2 baseline + runtime-dispatched **AVX2 + FMA** (`is_x86_feature_detected!`), no AVX-512 assumptions.
- **AArch64 (Android / ChromeOS ARM64 / Apple Silicon)**: ARMv8.0-A 64-bit baseline (NEON unconditionally enabled, no runtime feature dispatch or optional `+fp16`/SVE extensions required). Cranelift emits portable 128-bit NEON SIMD (`F32X4`/`I32X4`), and all hot runtime kernels across `texture.rs`, `rop.rs`, `graphics.rs`, `depth_stencil.rs`, and `vrooom-rast` have full ARMv8.0-A NEON SIMD parity with `x86_64` AVX2+FMA (including hardware `fcvtl` IEEE-754 FP16 texture decode, `ld4`/`st4` 8-pixel 0.16 fx16 blending, `vrshrn` MSAA4 resolve & 2×2 blit downsampling, `fcvtns` subpixel snapping, and `pretransform_wave_soa_neon`).

---

## 7. Environment Variables Reference

| Variable | Purpose |
|---|---|
| `VROOOM_THREADS` | Worker thread count (`1..=255`; defaults to available parallelism). |
| `VROOOM_WAVE_WIDTH` | Logical wave width: `4`, `16`, or `64` (default `64`). |
| `VROOOM_SUPER_TILE` | Super-tile dimension in pixels: `32` or `64` (default `64`). |
| `VROOOM_FS_VERSIONS` | `0` turns off versions of large fragment shaders with their settings built in (`crates/vrooom-icd/src/fs_versions.rs`; default on). |
| `VROOOM_TILE_QUANTUM` | Max bin blocks drained per super-tile claim before re-checking pressure. |
| `VROOOM_RAST_THREADS` | Parallel geometry/rasterization thread override. |
| `VROOOM_SPIN_ITERS` | Adaptive worker spin iterations before Condvar sleep (default `1000`). |
| `VROOOM_SCREEN_TILE_CACHE_MB` | Persistent `ScreenTileQuarterPool` size in MiB (default `16`). |
| `VROOOM_SHARED_CACHE_MB` | Global `SharedCachePool` size in MiB for overflow RTs & uncached RO textures (default `16`). |
| `VROOOM_SHARED_CACHE_DISCARD_ON_END` | `1` to `MADV_DONTNEED` idle texture cache pages on pass/barrier invalidation. |
| `VROOOM_FAST_F16` | Toggle fast FP16 arithmetic lowering in Cranelift shader JIT. |
| `VROOOM_VERIFY_IR` | `1` to run Cranelift IR verifier on every compiled shader. |
| `VROOOM_PERF_MAP` | `1` to name compiled shaders for `perf` (`/tmp/perf-<pid>.map`). |
| `VROOOM_DUMP_CLIF` / `VROOOM_DUMP_ASM` | Dump Cranelift IR / disassembled machine code for debugging. |
| `VROOOM_STATS` / `VROOOM_PROFILE` | Enable per-stage counters or nanosecond profiler summary on device drop. |
| `VROOOM_HIST` / `VROOOM_HIST_FILE` | Dump texture/framebuffer workload histograms (requires `--features workload-hist`). |
| `VROOOM_KILL` | Pipeline kill stage for bottleneck attribution (`after_vs`, `after_bin`, etc.). |
| `VROOOM_WSI_SHM` / `VROOOM_DEBUG_WSI` / `VROOOM_MAX_WSI_IMAGES` | Force `wl_shm`/SHM WSI path, enable WSI logging, or cap swapchain image count. |
| `VROOOM_TRACE_UNIMPL` | Log calls to stubbed/optional Vulkan entry points. |
| `VROOOM_API_VERSION` / `VROOOM_VENDOR_ID` / `VROOOM_DEVICE_ID` / `VROOOM_DRIVER_VERSION` | Override reported Vulkan properties for testing. |
| `VROOOM_AS_COMPAT_UUID` / `VROOOM_AS_DRIVER_UUID` | Override acceleration-structure compatibility/driver UUIDs. |
| `VROOOM_HAL_NAME_BYTES` / `VROOOM_HAL_AUTHOR_BYTES` | Override Android `hwvulkan` HAL metadata strings. |

---

## 8. Milestones & Current Status

- **M0–M3 (Complete)**: Spec-driven Vulkan 1.4 / SPIR-V codegen, fixed pools & scheduler, Wayland (`dma-buf` + `wl_shm`) + XCB (`MIT-SHM`) + Headless WSI, full graphics/compute pipelines, 8-MRT + 4× MSAA + `VK_EXT_sample_locations`, Geometry Shaders + Transform Feedback, ASTC/ETC2/YCbCr, `VK_KHR_ray_query` / `VK_KHR_acceleration_structure`, `VK_EXT_pipeline_binary`, Android 18 SP-HAL (`vulkan.vrooom.so`).
- **M4 (Complete)**: Direct-threaded command buffer dispatch, persistent `ScreenTileQuarterPool` & `SharedCachePool`, shared multi-buffered `JitArenaPool` with SHA-256 shader/sampler caching and epoch reclamation, concurrency/UB/OOM/spec hardening across all crates, full ARMv8.0-A NEON ↔ x86-64 AVX2+FMA SIMD parity across texture sampling, ROP/blending/resolve, blits, depth/stencil, and rasterization, and seamless cross-face cubemap filtering with continuous 3D cube derivatives.
- **Next**: Full Khronos CTS conformance sweep toward formal certification and further Android/ARM64 workload profiling.
