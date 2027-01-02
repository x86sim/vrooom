# Contributing Map

Where to make a change, what to wire, and what to check before opening a pull request. [CONTRIBUTING.md](../CONTRIBUTING.md) covers the license agreement, code review, and the build commands.

## Where Do I Change X?

Paths are relative to `crates/`, except `scripts/`, `tests/`, and `tools/`, which are at the repository root. "Start" is where the behavior lives; "Keep in step" lists the files that usually need the same change. Unit tests sit in `mod tests` or a `tests.rs` next to the code; C E2E tests are `tests/*_smoke.c`, registered in `scripts/run_vk_tests.sh`. In the Test column, `-p` means `cargo test --release -p ...` and "smoke" means `./scripts/run_vk_tests.sh --driver vrooom --suite local`.

| Task | Start | Keep in step | Test |
|------|-------|--------------|------|
| Extension, feature bit, or limit | `vrooom-icd/src/lib.rs` (`DEVICE_EXTENSIONS`), `vrooom-icd/src/entry/phys_dev.rs` | See the wiring checklist below | `-p vrooom-icd`, smoke |
| `vkCmd*` recording and replay | `vrooom-icd/src/entry/cmd_record.rs`, `vrooom-icd/src/entry/cmd_misc.rs` (queries, events, secondaries) | `vrooom-cmd/src/lib.rs`, `vrooom-icd/src/device/{cp_sink,cp_threaded}.rs` | `-p vrooom-cmd -p vrooom-icd`, smoke |
| Draw state, vertex fetch, geometry | `vrooom-icd/src/device/cp_draw.rs`, `vrooom-icd/src/graphics/{state,vertex,geom_shard}.rs` | `vrooom-icd/src/device/cp_gs_compute.rs` (builds its own draw state for geometry shaders) | `-p vrooom-icd`, smoke |
| Pipeline creation and cache keys | `vrooom-icd/src/entry/pipelines.rs` | `vrooom-icd/src/graphics/state.rs`, `vrooom-icd/src/pipeline_bin.rs`, `vrooom-jit/src/code_cache.rs` | `vrooom-icd/src/entry/pipelines_tests.rs` |
| Render passes, tile caches, fragment waves | `vrooom-icd/src/device/cp_renderpass.rs`, `vrooom-icd/src/graphics/{arena,tile_cache,frag_wave}.rs` | `vrooom-rop/src/types.rs` | `-p vrooom-icd`, smoke |
| Copy, blit, clear | `vrooom-icd/src/graphics/transfer.rs` | `vrooom-rop/src/blit.rs`, `vrooom-icd/src/device/cp_renderpass.rs` | `-p vrooom-icd -p vrooom-rop` |
| Images, buffers, memory, descriptors | `vrooom-icd/src/entry/{resources,descriptors}.rs` | `vrooom-icd/src/device/{resources,cp_desc}.rs`, `vrooom-tex/src/abi.rs`, `vrooom-jit/src/runtime.rs` (shader-visible ABI) | `-p vrooom-icd` |
| SPIR-V parsing, validation, spec constants | `vrooom-spirv/src/ir.rs`, `vrooom-spirv/src/ir/untyped.rs` | The JIT lowering, if the accepted input changes | `-p vrooom-spirv` |
| SPIR-V opcode or GLSL.std.450 lowering | `vrooom-jit/src/compiler/alu.rs` (`emit_inst`, `emit_ext_inst`), then `vrooom-jit/src/compiler/{mem_ops,ptr,dot_atomic,image,subgroup,structured_cf,coopmat}.rs` | `vrooom-spirv/src/ir.rs`, `vrooom-jit/src/coopmat.rs`, `vrooom-jit/src/compiler/{prepass,helpers,lower_core}.rs`, `vrooom-jit/src/compiler/{mod,wave_entry}.rs` (stage inputs and outputs), `vrooom-jit/src/runtime.rs` | `VROOOM_VERIFY_IR=1`, `-p vrooom-jit` (`compiler/tests.rs`) |
| Texture sampling | `vrooom-tex/src/texture/scalar_ops.rs` | `vrooom-tex/src/texture/{quad_fast,wave_simd}.rs`, `vrooom-jit/src/sampler_jit.rs`, `vrooom-jit/src/compiler/image.rs` | `-p vrooom-tex -p vrooom-jit` |
| Texture or attachment format | `vrooom-tex/src/texture/formats.rs` or `vrooom-tex/src/{bc,etc2,astc,ycbcr}.rs`, `vrooom-rop/src/rop/formats.rs` | `vrooom-icd/src/entry/phys_dev.rs` (`compute_format_properties`), `vrooom-icd/src/graphics/state.rs` (`vk_format_layout_and_block`), `vrooom-icd/src/graphics/vertex.rs` (vertex formats), and the sampling row | `-p vrooom-tex -p vrooom-rop -p vrooom-icd` |
| Blend, logic op, write mask, resolve | `vrooom-rop/src/rop/{formats,wave,tile,msaa_resolve}.rs` | `vrooom-icd/src/graphics/frag_wave.rs` | `-p vrooom-rop` |
| Depth, stencil, depth bounds, Hi-Z | `vrooom-rop/src/depth_stencil/{scalar,tile,msaa_hiz,depth_bounds}.rs` | `vrooom-icd/src/graphics/frag_wave.rs` | `-p vrooom-rop` |
| Clipping, triangle setup, coverage | `vrooom-rast/src/{clip,setup,edges,wave_interp}.rs` | `vrooom-icd/src/device/{cp_draw,cp_gs_compute}.rs`, `vrooom-icd/src/graphics/geom_shard.rs` | `-p vrooom-rast` |
| Ray query, acceleration structures | `vrooom-jit/src/rt.rs` | `vrooom-icd/src/device/compute_rt.rs`, `vrooom-icd/src/entry/wsi_rt.rs` | `-p vrooom-jit -p vrooom-icd` |
| Queues, fences, semaphores, scheduler | `vrooom-icd/src/device/sync.rs`, `vrooom-sched/src/{lib,tile_sched}.rs` | `vrooom-icd/src/entry/sync_debug.rs`, `vrooom-icd/src/sync_file.rs` | `-p vrooom-sched -p vrooom-icd`, `multi_queue_sync_smoke` |
| WSI | `vrooom-icd/src/wsi.rs`, `vrooom-icd/src/android.rs` | `vrooom-icd/src/entry/wsi_rt.rs`, `vrooom-icd/src/{wsi_wayland,wsi_xcb}.c` | `headless_swapchain_smoke` |
| Generated bindings and tables | `scripts/{gen_vk,gen_spirv}.py`, then `./scripts/codegen.sh` | Never hand-edit `vrooom-vk/src/generated/` or `vrooom-spirv/src/generated/` | `cargo check --workspace` |

## Wiring a Feature or Extension

Advertise only what is wired end to end. Skip the steps that do not apply:

1. **Advertise**: add the name to `DEVICE_EXTENSIONS`, set the bits in `fill_feature_struct_node` (also in the `VkPhysicalDeviceVulkan1xFeatures` struct if promoted to core), and report limits in `get_physical_device_properties2`. Leave unwired bits `VK_FALSE`.
2. **Compat layer**: mirror the extension and feature bits in `tools/vrooom_compat_layer/vrooom_compat_layer.c`, and clamp any newly advertised extension properties/limits in `clamp_properties_pnext`.
3. **Entry points**: implement them under `entry/` and list them in `delegate_vulkan_driver!` in `vrooom-icd/src/lib.rs`. Unlisted commands keep the generated stub, which only logs when `VROOOM_TRACE_UNIMPL` is set.
4. **Commands**: add the payload to `vrooom-cmd` and handle the opcode in `CpTokenSink::on_token` (`cp_sink.rs`). A direct handler in `build_cp_dispatch_table` (`cp_threaded.rs`) is optional; other opcodes fall back to `on_token`.
5. **Command processor state**: add the `CpState` field, initialize it in `device/mod.rs`, reset it in `reset_primary_cb_transient_bindings`, and set `gfx_state_dirty` when the value changes. Read it in both `cp_draw.rs` and `cp_gs_compute.rs`.
6. **Dynamic pipeline state**: append a `DYN_*` bit (never renumber), map it in `dynamic_state_bits`, leave the static value out of `hash_graphics_pipeline_key` when dynamic, and extend `DYNAMIC_STATE_VALUES` (in `entry/pipelines_tests.rs`) and the bit snapshot (in `pipeline_bin.rs`).
7. **Shaders**: validate in `vrooom-spirv` before lowering in `vrooom-jit`.
8. **Tests**: assert the extension and feature bits in a unit test, and add or extend a smoke test. A newly listed extension needs exactly one of a `FEATURE_STRUCTS` row or a `NO_FEATURE_STRUCT` entry in `vrooom-icd/src/feature_coherence_tests.rs`, and a newly answered feature struct needs a row. A new smoke test needs both the `tests` array entry and the `case` arm in `scripts/run_vk_tests.sh`.
9. **Docs**: update `docs/DESIGN.md` if it lists the capability.

## Before Opening a Pull Request

- [ ] Search open pull requests and issues for the same change.
- [ ] Run the commands in [CONTRIBUTING.md](../CONTRIBUTING.md#building-and-testing), including `cargo fmt` and Clippy. [CI](../.github/workflows/ci.yml) also runs the smoke suite with `--wave-width 16`, `--wave-width 4`, `VROOOM_SUPER_TILE=64`, and a `hardened,perfetto` build.
- [ ] A bug fix has a test that fails without it. A fast path has a differential test against its fallback (see [Fast-Path, JIT-Inline, and Fallback Equivalency](../AGENTS.md#critical-invariants--rules)).
- [ ] Every newly advertised bit is wired, tested, and mirrored in the compat layer.
- [ ] New source files, scripts, and shaders start with the Apache 2.0 license header (CI checks this).
- [ ] The title follows `type(scope): summary`, with crate short names as scope, e.g. `fix(jit): ...` or `feat(spirv,jit,icd): ...`.
- [ ] Moved or renamed files are updated in the change map above, and counts quoted in the docs still hold.
