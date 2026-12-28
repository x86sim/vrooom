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

//! Opt-in zero-overhead-when-disabled runtime telemetry (`VROOOM_STATS=1`).
//!
//! When `VROOOM_STATS=1` is set in the environment, collects atomic counters and
//! wall-clock microsecond breakdowns across API entrypoints, Command Processor,
//! rasterizer, and fragment workers, printing periodic summaries and immediate
//! anomaly/error diagnostics to stderr.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use vrooom_sched::PoisonExt;

static ENABLED: OnceLock<bool> = OnceLock::new();
static PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();
static KILL_STAGE: OnceLock<KillStage> = OnceLock::new();
static ANOMALY_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_DUMP_US: AtomicU64 = AtomicU64::new(0);
static START_TIME: OnceLock<Instant> = OnceLock::new();

/// "Infinitely fast hardware" pipeline kill switches (`VROOOM_KILL=<stage>`).
/// Drops rendering cleanly strictly AFTER the selected pipeline stage so wall-clock
/// measurements isolate the exact cost of each stage end-to-end:
/// - `draw`  : decode tokens + resolve descriptors/state only (skip VS/Setup/Bin/Workers)
/// - `vs`    : run Vertex Shader, skip Clip/Setup/Bin/Workers
/// - `setup` : run VS + Clip + TriangleSetup, skip Binning & Workers
/// - `bin`   : run VS + Setup + 64×64 Super-Tile Binning + `evaluate_tile_8x8`, skip Hi-Z/FS/DS/ROP
/// - `hiz`   : run up through 64×64/8×8 Hi-Z + Early-Z, skip FS/DS/Color ROP
/// - `fs`    : run up through Cranelift Fragment Shader, skip Depth/Stencil & Color ROP
/// - `ds`    : run up through Depth/Stencil + Hi-Z update, skip Color ROP writeback
/// - `tex`   : run full pipeline with zero-cost constant texture fetches (handled in `vrooom-jit`)
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KillStage {
    None = 0,
    AfterDraw = 1,
    AfterVs = 2,
    AfterSetup = 3,
    AfterBin = 4,
    AfterHiz = 5,
    AfterFs = 6,
    AfterDs = 7,
}

#[inline(always)]
pub fn kill_stage() -> KillStage {
    *KILL_STAGE.get_or_init(|| {
        let raw = std::env::var("VROOOM_KILL").unwrap_or_default();
        let trimmed = raw.trim().to_ascii_lowercase();
        let stage = match trimmed.as_str() {
            "" | "none" | "0" | "off" => KillStage::None,
            "draw" | "frontend" => KillStage::AfterDraw,
            "vs" | "vertex" => KillStage::AfterVs,
            "setup" | "clip" => KillStage::AfterSetup,
            "bin" | "rast" | "raster" => KillStage::AfterBin,
            "hiz" | "ez" | "earlyz" => KillStage::AfterHiz,
            "fs" | "frag" | "fragment" => KillStage::AfterFs,
            "ds" | "rop" | "color" => KillStage::AfterDs,
            "tex" | "texture" => KillStage::None,
            other => {
                eprintln!("[vrooom] unknown VROOOM_KILL='{other}' (valid: draw|vs|setup|bin|hiz|fs|ds|tex)");
                KillStage::None
            }
        };
        if !trimmed.is_empty() && trimmed != "none" && trimmed != "0" && trimmed != "off" {
            eprintln!("[vrooom] VROOOM_KILL={trimmed} active (stage={stage:?})");
        }
        stage
    })
}

#[inline(always)]
pub fn profile_enabled() -> bool {
    *PROFILE_ENABLED.get_or_init(|| {
        std::env::var("VROOOM_PROFILE")
            .ok()
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

#[derive(Default)]
struct CompProfEntry {
    local_size: [u32; 3],
    has_barrier: bool,
    spill_bytes: u32,
    dispatches: u64,
    total_wgs: u64,
    worker_ns: u64,
}

#[derive(Default)]
struct BlitProfEntry {
    count: u64,
    ns: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FsProfKey {
    pub fs_addr: usize,
    pub msaa4: bool,
    pub rt0_fmt: u32,
    pub blend_en: bool,
    pub src_c: u32,
    pub dst_c: u32,
    pub src_a: u32,
    pub dst_a: u32,
    pub wm: u8,
    pub dual_src: bool,
    pub discard: bool,
    pub sr: bool,
    pub sites: u8,
    pub fast_aff: bool,
    pub varyings: u8,
}

#[derive(Default, Copy, Clone)]
struct FsProfEntry {
    waves: u64,
    total_ns: u64,
}

struct ProfileData {
    compute: HashMap<usize, CompProfEntry>,
    blits: HashMap<(u32, u32, i32, i32, i32, i32, u32), BlitProfEntry>,
    resolves: HashMap<(u32, u32, u32, usize, usize), BlitProfEntry>,
    frags: HashMap<FsProfKey, FsProfEntry>,
}

static PROFILE: OnceLock<Mutex<ProfileData>> = OnceLock::new();
static PROFILE_ORIGIN: OnceLock<Instant> = OnceLock::new();

pub struct ProfileCounters {
    pub worker_threads: AtomicU64,
    pub worker_gfx_ns: AtomicU64,
    pub worker_gfx_claims: AtomicU64,
    pub worker_gfx_max_claim_ns: AtomicU64,
    pub worker_transfer_ns: AtomicU64,
    pub worker_transfer_jobs: AtomicU64,
    pub xfer_clear_color_ns: AtomicU64,
    pub xfer_clear_ds_ns: AtomicU64,
    pub xfer_resolve_ns: AtomicU64,
    pub xfer_flush_cache_ns: AtomicU64,
    pub worker_geom_ns: AtomicU64,
    pub worker_geom_jobs: AtomicU64,
    pub cp_draw_ns: AtomicU64,
    pub cp_draws: AtomicU64,
    pub cp_wait_barrier_ns: AtomicU64,
    pub cp_wait_barrier_calls: AtomicU64,
    pub cp_wait_end_rp_ns: AtomicU64,
    pub cp_wait_end_rp_calls: AtomicU64,
    pub cp_wait_submit_ns: AtomicU64,
    pub cp_wait_submit_calls: AtomicU64,
    pub cp_flush_cache_ns: AtomicU64,
    pub cp_flush_cache_calls: AtomicU64,
    pub cp_submit_wall_ns: AtomicU64,
    pub cp_submits: AtomicU64,
    pub cp_wait_sem_ns: AtomicU64,
    pub cp_begin_rp_ns: AtomicU64,
    pub cp_begin_rp_calls: AtomicU64,
    pub cp_end_rp_post_ns: AtomicU64,
    pub cp_resolve_subpass_ns: AtomicU64,
    pub cp_fast_clear_res_ns: AtomicU64,
    pub cp_clear_att_ns: AtomicU64,
    pub cp_clear_att_calls: AtomicU64,
    pub cp_copy_ns: AtomicU64,
    pub cp_copy_calls: AtomicU64,
    pub cp_resolve_img_ns: AtomicU64,
    pub cp_resolve_img_calls: AtomicU64,
    pub cp_bind_ns: AtomicU64,
    pub cp_bind_calls: AtomicU64,
    pub draw_msaa4: AtomicU64,
    pub draw_stencil: AtomicU64,
    pub draw_depth: AtomicU64,
    pub draw_instanced: AtomicU64,
    pub draw_total_instances: AtomicU64,
    pub draw_s8_only: AtomicU64,
    pub draw_d24s8: AtomicU64,
    pub draw_d32s8: AtomicU64,
    pub draw_no_fs: AtomicU64,
    pub draw_tri_list: AtomicU64,
    pub draw_tri_strip: AtomicU64,
    pub draw_tri_fan: AtomicU64,
    pub draw_prim_restart: AtomicU64,
    pub draw_par_ns: AtomicU64,
    pub draw_par_cnt: AtomicU64,
    pub draw_par_tris: AtomicU64,
    pub draw_ser_multi_ns: AtomicU64,
    pub draw_ser_multi_cnt: AtomicU64,
    pub draw_ser_multi_tris: AtomicU64,
    pub draw_idx_fast_ns: AtomicU64,
    pub draw_idx_fast_cnt: AtomicU64,
    pub draw_idx_fast_tris: AtomicU64,
    pub draw_generic_ns: AtomicU64,
    pub draw_generic_cnt: AtomicU64,
    pub draw_generic_tris: AtomicU64,
    pub draw_inst_uses_ii: AtomicU64,
    pub draw_inst_big_vpi: AtomicU64,
    pub draw_state_reuse_hits: AtomicU64,
    pub draw_state_reuse_misses: AtomicU64,
    pub geom_phase_a_ns: AtomicU64,
    pub geom_wait_shards_ns: AtomicU64,
    pub geom_phase_b_ns: AtomicU64,
    pub cp_par_wait_bkt_ns: AtomicU64,
    pub cp_par_wait_hlp_ns: AtomicU64,
    pub geom_alloc_slow_cnt: AtomicU64,
    pub rp_msaa4: AtomicU64,
    pub rp_resolve: AtomicU64,
    pub rp_direct_resolve: AtomicU64,
    pub present_sem_ns: AtomicU64,
    pub present_wsi_ns: AtomicU64,
    pub presents: AtomicU64,
    pub fence_wait_ns: AtomicU64,
    pub fence_waits: AtomicU64,
    pub sched_spin_ns: AtomicU64,
    pub sched_sleep_ns: AtomicU64,
    pub sched_sleeps: AtomicU64,
}

impl ProfileCounters {
    const fn new() -> Self {
        Self {
            worker_threads: AtomicU64::new(0),
            worker_gfx_ns: AtomicU64::new(0),
            worker_gfx_claims: AtomicU64::new(0),
            worker_gfx_max_claim_ns: AtomicU64::new(0),
            worker_transfer_ns: AtomicU64::new(0),
            worker_transfer_jobs: AtomicU64::new(0),
            xfer_clear_color_ns: AtomicU64::new(0),
            xfer_clear_ds_ns: AtomicU64::new(0),
            xfer_resolve_ns: AtomicU64::new(0),
            xfer_flush_cache_ns: AtomicU64::new(0),
            worker_geom_ns: AtomicU64::new(0),
            worker_geom_jobs: AtomicU64::new(0),
            cp_draw_ns: AtomicU64::new(0),
            cp_draws: AtomicU64::new(0),
            cp_wait_barrier_ns: AtomicU64::new(0),
            cp_wait_barrier_calls: AtomicU64::new(0),
            cp_wait_end_rp_ns: AtomicU64::new(0),
            cp_wait_end_rp_calls: AtomicU64::new(0),
            cp_wait_submit_ns: AtomicU64::new(0),
            cp_wait_submit_calls: AtomicU64::new(0),
            cp_flush_cache_ns: AtomicU64::new(0),
            cp_flush_cache_calls: AtomicU64::new(0),
            cp_submit_wall_ns: AtomicU64::new(0),
            cp_submits: AtomicU64::new(0),
            cp_wait_sem_ns: AtomicU64::new(0),
            cp_begin_rp_ns: AtomicU64::new(0),
            cp_begin_rp_calls: AtomicU64::new(0),
            cp_end_rp_post_ns: AtomicU64::new(0),
            cp_resolve_subpass_ns: AtomicU64::new(0),
            cp_fast_clear_res_ns: AtomicU64::new(0),
            cp_clear_att_ns: AtomicU64::new(0),
            cp_clear_att_calls: AtomicU64::new(0),
            cp_copy_ns: AtomicU64::new(0),
            cp_copy_calls: AtomicU64::new(0),
            cp_resolve_img_ns: AtomicU64::new(0),
            cp_resolve_img_calls: AtomicU64::new(0),
            cp_bind_ns: AtomicU64::new(0),
            cp_bind_calls: AtomicU64::new(0),
            draw_msaa4: AtomicU64::new(0),
            draw_stencil: AtomicU64::new(0),
            draw_depth: AtomicU64::new(0),
            draw_instanced: AtomicU64::new(0),
            draw_total_instances: AtomicU64::new(0),
            draw_s8_only: AtomicU64::new(0),
            draw_d24s8: AtomicU64::new(0),
            draw_d32s8: AtomicU64::new(0),
            draw_no_fs: AtomicU64::new(0),
            draw_tri_list: AtomicU64::new(0),
            draw_tri_strip: AtomicU64::new(0),
            draw_tri_fan: AtomicU64::new(0),
            draw_prim_restart: AtomicU64::new(0),
            draw_par_ns: AtomicU64::new(0),
            draw_par_cnt: AtomicU64::new(0),
            draw_par_tris: AtomicU64::new(0),
            draw_ser_multi_ns: AtomicU64::new(0),
            draw_ser_multi_cnt: AtomicU64::new(0),
            draw_ser_multi_tris: AtomicU64::new(0),
            draw_idx_fast_ns: AtomicU64::new(0),
            draw_idx_fast_cnt: AtomicU64::new(0),
            draw_idx_fast_tris: AtomicU64::new(0),
            draw_generic_ns: AtomicU64::new(0),
            draw_generic_cnt: AtomicU64::new(0),
            draw_generic_tris: AtomicU64::new(0),
            draw_inst_uses_ii: AtomicU64::new(0),
            draw_inst_big_vpi: AtomicU64::new(0),
            draw_state_reuse_hits: AtomicU64::new(0),
            draw_state_reuse_misses: AtomicU64::new(0),
            geom_phase_a_ns: AtomicU64::new(0),
            geom_wait_shards_ns: AtomicU64::new(0),
            geom_phase_b_ns: AtomicU64::new(0),
            cp_par_wait_bkt_ns: AtomicU64::new(0),
            cp_par_wait_hlp_ns: AtomicU64::new(0),
            geom_alloc_slow_cnt: AtomicU64::new(0),
            rp_msaa4: AtomicU64::new(0),
            rp_resolve: AtomicU64::new(0),
            rp_direct_resolve: AtomicU64::new(0),
            present_sem_ns: AtomicU64::new(0),
            present_wsi_ns: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            fence_wait_ns: AtomicU64::new(0),
            fence_waits: AtomicU64::new(0),
            sched_spin_ns: AtomicU64::new(0),
            sched_sleep_ns: AtomicU64::new(0),
            sched_sleeps: AtomicU64::new(0),
        }
    }
}

pub static PROF: ProfileCounters = ProfileCounters::new();

#[inline]
pub fn prof_touch_origin(worker_threads: usize) {
    if profile_enabled() {
        let _ = PROFILE_ORIGIN.get_or_init(Instant::now);
        if worker_threads > 0 {
            PROF.worker_threads
                .store(worker_threads as u64, Ordering::Relaxed);
        }
    }
}

#[inline]
pub fn prof_record_gfx_claim(ns: u64) {
    PROF.worker_gfx_ns.fetch_add(ns, Ordering::Relaxed);
    PROF.worker_gfx_claims.fetch_add(1, Ordering::Relaxed);
    PROF.worker_gfx_max_claim_ns
        .fetch_max(ns, Ordering::Relaxed);
}

#[inline]
pub fn prof_add_sched_idle(spin_ns: u64, sleep_ns: u64, sleeps: u64) {
    PROF.sched_spin_ns.fetch_add(spin_ns, Ordering::Relaxed);
    PROF.sched_sleep_ns.fetch_add(sleep_ns, Ordering::Relaxed);
    PROF.sched_sleeps.fetch_add(sleeps, Ordering::Relaxed);
}

fn profile_map() -> &'static Mutex<ProfileData> {
    PROFILE.get_or_init(|| {
        Mutex::new(ProfileData {
            compute: HashMap::new(),
            blits: HashMap::new(),
            resolves: HashMap::new(),
            frags: HashMap::new(),
        })
    })
}

pub fn record_fs_wave_prof(key: FsProfKey, waves: u64, ns: u64) {
    use core::cell::RefCell;
    thread_local! {
        static LOCAL_FS: RefCell<(u32, HashMap<FsProfKey, FsProfEntry>)> =
            RefCell::new((0, HashMap::new()));
    }
    LOCAL_FS.with(|cell| {
        let mut guard = cell.borrow_mut();
        let e = guard.1.entry(key).or_default();
        e.waves += waves;
        e.total_ns += ns;
        guard.0 = guard.0.wrapping_add(1);
        if guard.0 >= 1024 {
            guard.0 = 0;
            if let Ok(mut g) = profile_map().lock() {
                for (k, v) in guard.1.drain() {
                    let ge = g.frags.entry(k).or_default();
                    ge.waves += v.waves;
                    ge.total_ns += v.total_ns;
                }
            }
        }
    });
}

pub fn record_compute_dispatch(
    fn_addr: usize,
    local_size: [u32; 3],
    has_barrier: bool,
    spill_bytes: u32,
    wgs: u64,
) {
    if !profile_enabled() {
        return;
    }
    let mut g = profile_map().lock().unpoisoned();
    let e = g.compute.entry(fn_addr).or_default();
    e.local_size = local_size;
    e.has_barrier = has_barrier;
    e.spill_bytes = spill_bytes;
    e.dispatches += 1;
    e.total_wgs += wgs;
}

pub fn record_compute_worker_ns(fn_addr: usize, ns: u64) {
    if !profile_enabled() {
        return;
    }
    let mut g = profile_map().lock().unpoisoned();
    let e = g.compute.entry(fn_addr).or_default();
    e.worker_ns += ns;
}

pub fn record_blit_ns(
    src_fmt: u32,
    dst_fmt: u32,
    sw: i32,
    sh: i32,
    dw: i32,
    dh: i32,
    filter: u32,
    ns: u64,
) {
    if !profile_enabled() {
        return;
    }
    let mut g = profile_map().lock().unpoisoned();
    let e = g
        .blits
        .entry((src_fmt, dst_fmt, sw, sh, dw, dh, filter))
        .or_default();
    e.count += 1;
    e.ns += ns;
}

pub fn record_resolve_img_ns(
    src_fmt: u32,
    dst_fmt: u32,
    samples: u32,
    w: usize,
    h: usize,
    ns: u64,
) {
    if !profile_enabled() {
        return;
    }
    let mut g = profile_map().lock().unpoisoned();
    let e = g
        .resolves
        .entry((src_fmt, dst_fmt, samples, w, h))
        .or_default();
    e.count += 1;
    e.ns += ns;
}

pub fn dump_profile() {
    if !profile_enabled() {
        return;
    }
    let g = profile_map().lock().unpoisoned();
    let mut comps: Vec<_> = g.compute.iter().collect();
    comps.sort_by_key(|a| std::cmp::Reverse(a.1.worker_ns));
    let total_cs_ns: u64 = comps.iter().map(|(_, e)| e.worker_ns).sum();
    let wall_ns = PROFILE_ORIGIN
        .get()
        .map(|t| t.elapsed().as_nanos() as u64)
        .unwrap_or(0)
        .max(1);
    let wall_ms = wall_ns as f64 / 1e6;
    let nw = PROF.worker_threads.load(Ordering::Relaxed).max(1);
    let cap_ns = (wall_ns as f64) * (nw as f64);
    let pct_w = |ns: u64| (ns as f64 / cap_ns) * 100.0;
    let pct_t = |ns: u64| (ns as f64 / wall_ns as f64) * 100.0;
    let ms = |ns: u64| ns as f64 / 1e6;

    let gfx_ns = PROF.worker_gfx_ns.load(Ordering::Relaxed);
    let gfx_claims = PROF.worker_gfx_claims.load(Ordering::Relaxed);
    let gfx_max_ns = PROF.worker_gfx_max_claim_ns.load(Ordering::Relaxed);
    let xfer_ns = PROF.worker_transfer_ns.load(Ordering::Relaxed);
    let xfer_jobs = PROF.worker_transfer_jobs.load(Ordering::Relaxed);
    let geom_ns = PROF.worker_geom_ns.load(Ordering::Relaxed);
    let geom_jobs = PROF.worker_geom_jobs.load(Ordering::Relaxed);
    let spin_ns = vrooom_sched::GLOBAL_WORKER_SPIN_NS
        .load(Ordering::Relaxed)
        .max(PROF.sched_spin_ns.load(Ordering::Relaxed));
    let sleep_ns = vrooom_sched::GLOBAL_WORKER_SLEEP_NS
        .load(Ordering::Relaxed)
        .max(PROF.sched_sleep_ns.load(Ordering::Relaxed));
    let sleeps = vrooom_sched::GLOBAL_WORKER_SLEEP_COUNT
        .load(Ordering::Relaxed)
        .max(PROF.sched_sleeps.load(Ordering::Relaxed));
    let active_ns = total_cs_ns + gfx_ns + xfer_ns + geom_ns;

    eprintln!(
        "=== [vrooom-profile] Core Utilization (wall={wall_ms:.1}ms, workers={nw}, capacity={:.1}ms) ===",
        cap_ns / 1e6
    );
    eprintln!(
        "  Workers ACTIVE : {:.1}ms ({:.1}% of {nw} cores = {:.1} avg cores)",
        ms(active_ns),
        pct_w(active_ns),
        active_ns as f64 / wall_ns as f64,
    );
    eprintln!(
        "    Compute      : {:.1}ms ({:.1}%)",
        ms(total_cs_ns),
        pct_w(total_cs_ns),
    );
    eprintln!(
        "    Gfx Supertile: {:.1}ms ({:.1}%) | claims={} avg={:.1}us max={:.1}us",
        ms(gfx_ns),
        pct_w(gfx_ns),
        gfx_claims,
        if gfx_claims > 0 {
            (gfx_ns as f64 / 1e3) / gfx_claims as f64
        } else {
            0.0
        },
        gfx_max_ns as f64 / 1e3,
    );
    let xfer_cc_ns = PROF.xfer_clear_color_ns.load(Ordering::Relaxed);
    let xfer_cds_ns = PROF.xfer_clear_ds_ns.load(Ordering::Relaxed);
    let xfer_res_ns = PROF.xfer_resolve_ns.load(Ordering::Relaxed);
    let xfer_fc_ns = PROF.xfer_flush_cache_ns.load(Ordering::Relaxed);
    eprintln!(
        "    Transfer/Res : {:.1}ms ({:.1}%) | jobs={} (clrC={:.1}ms clrDS={:.1}ms res={:.1}ms flush={:.1}ms) | Geom: {:.1}ms ({:.1}%, jobs={})",
        ms(xfer_ns),
        pct_w(xfer_ns),
        xfer_jobs,
        ms(xfer_cc_ns),
        ms(xfer_cds_ns),
        ms(xfer_res_ns),
        ms(xfer_fc_ns),
        ms(geom_ns),
        pct_w(geom_ns),
        geom_jobs,
    );
    eprintln!(
        "  Workers IDLE   : spin={:.1}ms ({:.1}%) | sleep={:.1}ms ({:.1}%, wakeups={})",
        ms(spin_ns),
        pct_w(spin_ns),
        ms(sleep_ns),
        pct_w(sleep_ns),
        sleeps,
    );
    let cp_draw = PROF.cp_draw_ns.load(Ordering::Relaxed);
    let cp_draws = PROF.cp_draws.load(Ordering::Relaxed);
    let cp_wb = PROF.cp_wait_barrier_ns.load(Ordering::Relaxed);
    let cp_wbc = PROF.cp_wait_barrier_calls.load(Ordering::Relaxed);
    let cp_wrp = PROF.cp_wait_end_rp_ns.load(Ordering::Relaxed);
    let cp_wrpc = PROF.cp_wait_end_rp_calls.load(Ordering::Relaxed);
    let cp_wsub = PROF.cp_wait_submit_ns.load(Ordering::Relaxed);
    let cp_wsubc = PROF.cp_wait_submit_calls.load(Ordering::Relaxed);
    let cp_fc = PROF.cp_flush_cache_ns.load(Ordering::Relaxed);
    let cp_fcc = PROF.cp_flush_cache_calls.load(Ordering::Relaxed);
    let total_blit_ns: u64 = g.blits.values().map(|e| e.ns).sum();
    eprintln!(
        "  CP Thread      : draw={:.1}ms ({:.1}%, {}x) | waitBarrier={:.1}ms ({:.1}%, {}x) | waitEndRP={:.1}ms ({:.1}%, {}x) | waitSubmit={:.1}ms ({:.1}%, {}x) | flushCache={:.1}ms ({}x) | blit={:.1}ms",
        ms(cp_draw), pct_t(cp_draw), cp_draws,
        ms(cp_wb), pct_t(cp_wb), cp_wbc,
        ms(cp_wrp), pct_t(cp_wrp), cp_wrpc,
        ms(cp_wsub), pct_t(cp_wsub), cp_wsubc,
        ms(cp_fc), cp_fcc,
        ms(total_blit_ns),
    );
    let cp_sub_w = PROF.cp_submit_wall_ns.load(Ordering::Relaxed);
    let cp_subs = PROF.cp_submits.load(Ordering::Relaxed);
    let cp_wsem = PROF.cp_wait_sem_ns.load(Ordering::Relaxed);
    let cp_brp = PROF.cp_begin_rp_ns.load(Ordering::Relaxed);
    let cp_brpc = PROF.cp_begin_rp_calls.load(Ordering::Relaxed);
    let cp_erp_post = PROF.cp_end_rp_post_ns.load(Ordering::Relaxed);
    let cp_res_sp = PROF.cp_resolve_subpass_ns.load(Ordering::Relaxed);
    let cp_fc_res = PROF.cp_fast_clear_res_ns.load(Ordering::Relaxed);
    let cp_ca = PROF.cp_clear_att_ns.load(Ordering::Relaxed);
    let cp_cac = PROF.cp_clear_att_calls.load(Ordering::Relaxed);
    let cp_cp = PROF.cp_copy_ns.load(Ordering::Relaxed);
    let cp_cpc = PROF.cp_copy_calls.load(Ordering::Relaxed);
    let cp_ri = PROF.cp_resolve_img_ns.load(Ordering::Relaxed);
    let cp_ric = PROF.cp_resolve_img_calls.load(Ordering::Relaxed);
    let cp_bd = PROF.cp_bind_ns.load(Ordering::Relaxed);
    let cp_bdc = PROF.cp_bind_calls.load(Ordering::Relaxed);
    eprintln!(
        "  CP Breakdown   : submitWall={:.1}ms ({:.1}%, {}x) | waitSem={:.1}ms | beginRP={:.1}ms ({}x) | endRPPost={:.1}ms (resSP={:.1}ms fcRes={:.1}ms) | clearAtt={:.1}ms ({}x) | copy={:.1}ms ({}x) | resImg={:.1}ms ({}x) | bind={:.1}ms ({}x)",
        ms(cp_sub_w), pct_t(cp_sub_w), cp_subs,
        ms(cp_wsem),
        ms(cp_brp), cp_brpc,
        ms(cp_erp_post), ms(cp_res_sp), ms(cp_fc_res),
        ms(cp_ca), cp_cac,
        ms(cp_cp), cp_cpc,
        ms(cp_ri), cp_ric,
        ms(cp_bd), cp_bdc,
    );
    eprintln!(
        "  Draw Profile   : msaa4={} stencil={} depth={} instanced={} (totInst={}) noFS={} | dsFmt(s8={} d24s8={} d32s8={}) | topo(list={} strip={} fan={} restart={}) | rp(msaa4={} res={} dirRes={})",
        PROF.draw_msaa4.load(Ordering::Relaxed),
        PROF.draw_stencil.load(Ordering::Relaxed),
        PROF.draw_depth.load(Ordering::Relaxed),
        PROF.draw_instanced.load(Ordering::Relaxed),
        PROF.draw_total_instances.load(Ordering::Relaxed),
        PROF.draw_no_fs.load(Ordering::Relaxed),
        PROF.draw_s8_only.load(Ordering::Relaxed),
        PROF.draw_d24s8.load(Ordering::Relaxed),
        PROF.draw_d32s8.load(Ordering::Relaxed),
        PROF.draw_tri_list.load(Ordering::Relaxed),
        PROF.draw_tri_strip.load(Ordering::Relaxed),
        PROF.draw_tri_fan.load(Ordering::Relaxed),
        PROF.draw_prim_restart.load(Ordering::Relaxed),
        PROF.rp_msaa4.load(Ordering::Relaxed),
        PROF.rp_resolve.load(Ordering::Relaxed),
        PROF.rp_direct_resolve.load(Ordering::Relaxed),
    );
    eprintln!(
        "  Draw Paths     : par={:.1}ms ({}x, {}t) | serMulti={:.1}ms ({}x, {}t) | idxFast={:.1}ms ({}x, {}t) | generic={:.1}ms ({}x, {}t) | instII={} instBigVpi={} | stateReuse={}/{}",
        ms(PROF.draw_par_ns.load(Ordering::Relaxed)),
        PROF.draw_par_cnt.load(Ordering::Relaxed),
        PROF.draw_par_tris.load(Ordering::Relaxed),
        ms(PROF.draw_ser_multi_ns.load(Ordering::Relaxed)),
        PROF.draw_ser_multi_cnt.load(Ordering::Relaxed),
        PROF.draw_ser_multi_tris.load(Ordering::Relaxed),
        ms(PROF.draw_idx_fast_ns.load(Ordering::Relaxed)),
        PROF.draw_idx_fast_cnt.load(Ordering::Relaxed),
        PROF.draw_idx_fast_tris.load(Ordering::Relaxed),
        ms(PROF.draw_generic_ns.load(Ordering::Relaxed)),
        PROF.draw_generic_cnt.load(Ordering::Relaxed),
        PROF.draw_generic_tris.load(Ordering::Relaxed),
        PROF.draw_inst_uses_ii.load(Ordering::Relaxed),
        PROF.draw_inst_big_vpi.load(Ordering::Relaxed),
        PROF.draw_state_reuse_hits.load(Ordering::Relaxed),
        PROF.draw_state_reuse_hits.load(Ordering::Relaxed)
            + PROF.draw_state_reuse_misses.load(Ordering::Relaxed),
    );
    if PROF.draw_par_cnt.load(Ordering::Relaxed) > 0 {
        eprintln!(
            "  ParGeom Detail : phaseA={:.1}ms waitShards={:.1}ms phaseB={:.1}ms (worker+CP sum) | cpWaitBkt={:.1}ms cpWaitHlp={:.1}ms | allocSlow={}",
            ms(PROF.geom_phase_a_ns.load(Ordering::Relaxed)),
            ms(PROF.geom_wait_shards_ns.load(Ordering::Relaxed)),
            ms(PROF.geom_phase_b_ns.load(Ordering::Relaxed)),
            ms(PROF.cp_par_wait_bkt_ns.load(Ordering::Relaxed)),
            ms(PROF.cp_par_wait_hlp_ns.load(Ordering::Relaxed)),
            PROF.geom_alloc_slow_cnt.load(Ordering::Relaxed),
        );
    }
    let p_sem = PROF.present_sem_ns.load(Ordering::Relaxed);
    let p_wsi = PROF.present_wsi_ns.load(Ordering::Relaxed);
    let pres = PROF.presents.load(Ordering::Relaxed);
    let fw = PROF.fence_wait_ns.load(Ordering::Relaxed);
    let fwc = PROF.fence_waits.load(Ordering::Relaxed);
    eprintln!(
        "  App Thread     : presents={} | presentSemWait={:.1}ms ({:.1}%) | presentWSI={:.1}ms ({:.1}%) | fenceWait={:.1}ms ({:.1}%, {}x)",
        pres,
        ms(p_sem), pct_t(p_sem),
        ms(p_wsi), pct_t(p_wsi),
        ms(fw), pct_t(fw), fwc,
    );

    eprintln!("=== [vrooom-profile] Fragment Shaders (sorted by workerSum ms) ===");
    let mut frags: Vec<_> = g.frags.iter().collect();
    frags.sort_by_key(|a| std::cmp::Reverse(a.1.total_ns));
    for (k, e) in frags.iter().take(12) {
        eprintln!(
            "  FS 0x{:x} msaa4={} fmt={} blend={}(sc={} dc={} sa={} da={} wm=0x{:x}) dual={} disc={} sr={} sites={} fastAff={} vars={} | waves={} workerSum={:.1}ms (avg {:.2}us/w)",
            k.fs_addr,
            k.msaa4 as u8,
            k.rt0_fmt,
            k.blend_en as u8,
            k.src_c,
            k.dst_c,
            k.src_a,
            k.dst_a,
            k.wm,
            k.dual_src as u8,
            k.discard as u8,
            k.sr as u8,
            k.sites,
            k.fast_aff as u8,
            k.varyings,
            e.waves,
            e.total_ns as f64 / 1e6,
            if e.waves > 0 { (e.total_ns as f64 / 1e3) / (e.waves as f64) } else { 0.0 },
        );
    }
    vrooom_jit::sampler_jit::dump_sampler_profile();
    eprintln!("=== [vrooom-profile] Compute Shaders (sorted by workerSum ms) ===");
    for (&addr, e) in &comps {
        eprintln!(
            "  CS 0x{:x} local={:?} bar={} spill={}B dispatches={} wgs={} workerSum={:.1}ms (avg {:.2}us/wg)",
            addr,
            e.local_size,
            e.has_barrier as u8,
            e.spill_bytes,
            e.dispatches,
            e.total_wgs,
            e.worker_ns as f64 / 1e6,
            if e.total_wgs > 0 { (e.worker_ns as f64 / 1e3) / (e.total_wgs as f64) } else { 0.0 },
        );
    }
    let mut blits: Vec<_> = g.blits.iter().collect();
    blits.sort_by_key(|a| std::cmp::Reverse(a.1.ns));
    eprintln!("=== [vrooom-profile] ResolveImage (sorted by CP wall ms) ===");
    let mut ress: Vec<_> = g.resolves.iter().collect();
    ress.sort_by_key(|a| std::cmp::Reverse(a.1.ns));
    for (&(sf, df, samp, w, h), e) in ress.iter().take(12) {
        eprintln!(
            "  RESOLVE fmt={}->{} {}x ({}x{}) calls={} wall={:.1}ms (avg {:.2}ms)",
            sf,
            df,
            samp,
            w,
            h,
            e.count,
            e.ns as f64 / 1e6,
            (e.ns as f64 / 1e6) / (e.count.max(1) as f64),
        );
    }
    eprintln!("=== [vrooom-profile] BlitImage (sorted by CP wall ms) ===");
    for (&(sf, df, sw, sh, dw, dh, filt), e) in &blits {
        eprintln!(
            "  Blit fmt {}->{} {}x{}->{}x{} filter={} count={} wall={:.1}ms",
            sf,
            df,
            sw,
            sh,
            dw,
            dh,
            filt,
            e.count,
            e.ns as f64 / 1e6,
        );
    }
}

#[inline]
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var("VROOOM_STATS")
            .ok()
            .as_deref()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

#[inline]
pub fn now_us() -> u64 {
    let t0 = START_TIME.get_or_init(Instant::now);
    t0.elapsed().as_micros() as u64
}

pub fn log_anomaly(tag: &str, msg: &str) {
    if !enabled() {
        return;
    }
    let n = ANOMALY_COUNT.fetch_add(1, Ordering::Relaxed);
    if n < 80 {
        eprintln!("[vrooom-anomaly #{n}] {tag}: {msg}");
    } else if n == 80 {
        eprintln!("[vrooom-anomaly] (suppressing further anomaly messages)");
    }
}

pub struct GlobalStats {
    pub submits: AtomicU64,
    pub presents: AtomicU64,
    pub draws: AtomicU64,
    pub indexed_draws: AtomicU64,
    pub verts: AtomicU64,
    pub tris_in: AtomicU64,
    pub tris_clipped_out: AtomicU64,
    pub tris_culled_or_empty: AtomicU64,
    pub tris_survived: AtomicU64,
    pub waves_enq: AtomicU64,
    pub waves_hiz_rej: AtomicU64,
    pub waves_ez_rej: AtomicU64,
    pub waves_fs_ran: AtomicU64,
    pub waves_ds_surv: AtomicU64,
    pub pipe_creates: AtomicU64,
    pub barriers: AtomicU64,
    pub render_passes: AtomicU64,
    pub blits: AtomicU64,
    pub copy_b2i: AtomicU64,
    pub clears: AtomicU64,
    pub desc_sets_alloc: AtomicU64,
    pub desc_sets_fail: AtomicU64,
    pub sem_waits: AtomicU64,
    pub sem_timeouts: AtomicU64,
    pub pool_errors: AtomicU64,
    pub draws_skipped_clip: AtomicU64,
    pub draws_skipped_pipe: AtomicU64,
    pub draws_skipped_ib: AtomicU64,
    pub binding_oob: AtomicU64,
    pub wait_idle_calls: AtomicU64,
    pub tiles_claimed: AtomicU64,

    // Wall-clock timings in nanoseconds
    pub pipe_compile_ns: AtomicU64,
    pub cp_desc_ns: AtomicU64,
    pub cp_vs_ns: AtomicU64,
    pub cp_setup_ns: AtomicU64,
    pub cp_bin_ns: AtomicU64,
    pub cp_wait_idle_ns: AtomicU64,
    pub cp_sem_wait_ns: AtomicU64,
    pub cp_clear_ns: AtomicU64,
    pub cp_copy_ns: AtomicU64,
    pub cp_blit_ns: AtomicU64,
    pub present_ns: AtomicU64,
    pub worker_fs_ns: AtomicU64,
    pub worker_ds_ns: AtomicU64,
    pub worker_rop_ns: AtomicU64,
    pub worker_hiz_ns: AtomicU64,
}

impl GlobalStats {
    const fn new() -> Self {
        Self {
            submits: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            draws: AtomicU64::new(0),
            indexed_draws: AtomicU64::new(0),
            verts: AtomicU64::new(0),
            tris_in: AtomicU64::new(0),
            tris_clipped_out: AtomicU64::new(0),
            tris_culled_or_empty: AtomicU64::new(0),
            tris_survived: AtomicU64::new(0),
            waves_enq: AtomicU64::new(0),
            waves_hiz_rej: AtomicU64::new(0),
            waves_ez_rej: AtomicU64::new(0),
            waves_fs_ran: AtomicU64::new(0),
            waves_ds_surv: AtomicU64::new(0),
            pipe_creates: AtomicU64::new(0),
            barriers: AtomicU64::new(0),
            render_passes: AtomicU64::new(0),
            blits: AtomicU64::new(0),
            copy_b2i: AtomicU64::new(0),
            clears: AtomicU64::new(0),
            desc_sets_alloc: AtomicU64::new(0),
            desc_sets_fail: AtomicU64::new(0),
            sem_waits: AtomicU64::new(0),
            sem_timeouts: AtomicU64::new(0),
            pool_errors: AtomicU64::new(0),
            draws_skipped_clip: AtomicU64::new(0),
            draws_skipped_pipe: AtomicU64::new(0),
            draws_skipped_ib: AtomicU64::new(0),
            binding_oob: AtomicU64::new(0),
            wait_idle_calls: AtomicU64::new(0),
            tiles_claimed: AtomicU64::new(0),
            pipe_compile_ns: AtomicU64::new(0),
            cp_desc_ns: AtomicU64::new(0),
            cp_vs_ns: AtomicU64::new(0),
            cp_setup_ns: AtomicU64::new(0),
            cp_bin_ns: AtomicU64::new(0),
            cp_wait_idle_ns: AtomicU64::new(0),
            cp_sem_wait_ns: AtomicU64::new(0),
            cp_clear_ns: AtomicU64::new(0),
            cp_copy_ns: AtomicU64::new(0),
            cp_blit_ns: AtomicU64::new(0),
            present_ns: AtomicU64::new(0),
            worker_fs_ns: AtomicU64::new(0),
            worker_ds_ns: AtomicU64::new(0),
            worker_rop_ns: AtomicU64::new(0),
            worker_hiz_ns: AtomicU64::new(0),
        }
    }
}

pub static STATS: GlobalStats = GlobalStats::new();

pub fn maybe_dump(pools: &crate::device::DevicePools) {
    vrooom_jit::hist::maybe_dump_periodic();
    if !enabled() && !profile_enabled() {
        return;
    }
    let now = now_us();
    let prev = LAST_DUMP_US.load(Ordering::Relaxed);
    if now.saturating_sub(prev) < 2_000_000 {
        return;
    }
    if LAST_DUMP_US
        .compare_exchange(prev, now, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    if enabled() {
        dump_inner(pools, now);
    }
    if profile_enabled() {
        dump_profile();
    }
}

pub fn dump_now(pools: &crate::device::DevicePools) {
    if !enabled() {
        return;
    }
    let now = now_us();
    LAST_DUMP_US.store(now, Ordering::Relaxed);
    dump_inner(pools, now);
}

fn dump_inner(pools: &crate::device::DevicePools, now: u64) {
    let s = &STATS;
    let ms = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1_000_000.0;
    let u = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let mem = pools.memories.lock().unpoisoned().live_count();
    let buf = pools.buffers.lock().unpoisoned().live_count();
    let img = pools.images.lock().unpoisoned().live_count();
    let iv = pools.image_views.lock().unpoisoned().live_count();
    let ds = pools.desc_sets.lock().unpoisoned().live_count();
    let dp = pools.desc_pools.lock().unpoisoned().live_count();
    let pipe = pools.pipelines.lock().unpoisoned().live_count();
    let fb = pools.framebuffers.lock().unpoisoned().live_count();
    let rp = pools.render_passes.lock().unpoisoned().live_count();
    let sem = pools.semaphores.lock().unpoisoned().live_count();
    let fnc = pools.fences.lock().unpoisoned().live_count();

    eprintln!(
        "[vrooom-stats t={:.1}s] submits={} presents={} draws={} (idx={}) verts={} tris(in={} clipOut={} cullEmpty={} surv={}) waves(enq={} hizRej={} ezRej={} fsRan={} dsSurv={}) tiles={}",
        now as f64 / 1e6,
        u(&s.submits), u(&s.presents), u(&s.draws), u(&s.indexed_draws), u(&s.verts),
        u(&s.tris_in), u(&s.tris_clipped_out), u(&s.tris_culled_or_empty), u(&s.tris_survived),
        u(&s.waves_enq), u(&s.waves_hiz_rej), u(&s.waves_ez_rej), u(&s.waves_fs_ran), u(&s.waves_ds_surv),
        u(&s.tiles_claimed)
    );
    eprintln!(
        "[vrooom-stats time-ms] pipeCompile={:.1}({}x) cpDesc={:.1} cpVS={:.1} cpSetup={:.1} cpBin={:.1} cpWaitIdle={:.1}({}x) cpSemWait={:.1}({}x,to={}) cpClear={:.1}({}x) cpCopy={:.1}({}x) cpBlit={:.1}({}x) present={:.1} | workerSum(hiz={:.1} fs={:.1} ds={:.1} rop={:.1})",
        ms(&s.pipe_compile_ns), u(&s.pipe_creates),
        ms(&s.cp_desc_ns), ms(&s.cp_vs_ns), ms(&s.cp_setup_ns), ms(&s.cp_bin_ns),
        ms(&s.cp_wait_idle_ns), u(&s.wait_idle_calls),
        ms(&s.cp_sem_wait_ns), u(&s.sem_waits), u(&s.sem_timeouts),
        ms(&s.cp_clear_ns), u(&s.clears),
        ms(&s.cp_copy_ns), u(&s.copy_b2i),
        ms(&s.cp_blit_ns), u(&s.blits),
        ms(&s.present_ns),
        ms(&s.worker_hiz_ns), ms(&s.worker_fs_ns), ms(&s.worker_ds_ns), ms(&s.worker_rop_ns)
    );
    eprintln!(
        "[vrooom-stats pools] mem={mem} buf={buf} img={img} iv={iv} ds={ds}(alloc={},fail={}) dp={dp} pipe={pipe} fb={fb} rp={rp} sem={sem} fence={fnc} | errs(pool={} skipClip={} skipPipe={} skipIb={} bindOob={} barriers={} rps={})",
        u(&s.desc_sets_alloc), u(&s.desc_sets_fail),
        u(&s.pool_errors), u(&s.draws_skipped_clip), u(&s.draws_skipped_pipe),
        u(&s.draws_skipped_ib), u(&s.binding_oob), u(&s.barriers), u(&s.render_passes)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_counters_record_claims_and_idle() {
        let before_claims = PROF.worker_gfx_claims.load(Ordering::Relaxed);
        let before_ns = PROF.worker_gfx_ns.load(Ordering::Relaxed);
        prof_record_gfx_claim(1234);
        assert_eq!(
            PROF.worker_gfx_claims.load(Ordering::Relaxed),
            before_claims + 1
        );
        assert!(PROF.worker_gfx_ns.load(Ordering::Relaxed) >= before_ns + 1234);
        assert!(PROF.worker_gfx_max_claim_ns.load(Ordering::Relaxed) >= 1234);

        let before_sleeps = PROF.sched_sleeps.load(Ordering::Relaxed);
        prof_add_sched_idle(100, 200, 3);
        assert_eq!(PROF.sched_sleeps.load(Ordering::Relaxed), before_sleeps + 3);
    }

    #[test]
    fn fs_prof_key_hash_and_eq() {
        use std::collections::HashSet;
        let k1 = FsProfKey {
            fs_addr: 0x1000,
            msaa4: false,
            rt0_fmt: 37,
            blend_en: true,
            src_c: 6,
            dst_c: 7,
            src_a: 1,
            dst_a: 0,
            wm: 0xF,
            dual_src: false,
            discard: false,
            sr: false,
            sites: 1,
            fast_aff: true,
            varyings: 4,
        };
        let mut k2 = k1;
        k2.msaa4 = true;
        let mut set = HashSet::new();
        assert!(set.insert(k1));
        assert!(!set.insert(k1));
        assert!(set.insert(k2));
        assert_eq!(set.len(), 2);
    }
}
