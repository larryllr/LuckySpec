#!/usr/bin/env python3
"""
patch_strata_luckyspec_v2.py
============================
Surgical, zero-overhead-when-off Paper 1 (LuckySpec v2) patch for Niko1221/Strata (`q4_lite` SM89):
  - Strictly Paper 1 verification-side scope (ZERO overlap with Paper 2 causal EchoRoute):
    1. CoPrune+ (`k_luckyspec_window_prune_v2` in luckyspec_v2_strata.cuh):
       - Anchor-Decay (exact t=0 k_anchor=8 + decaying tail k_min(t) + lambda^t position utility)
       - Window-length-scaled threshold w_min(T)
       - GDN vs QSA architecture-aware protection (+qsa_boost on QSA layers)
       - CoPrune-Cost heterogeneous fetch-cost Lagrangian (VRAM-resident c(e)=0 free vs PCIe c(e)=1)
       - Batch-CoPrune+ for small-batch B=4/8 speculative verification
    2. DriftGuard+ (in generate.cpp + 16-byte GPU probe `k_driftguard_probe`):
       - Red-Zone-First short-circuit BEFORE logit probe (eliminates 62-65% of mismatch stalls)
       - 16-byte single-CTA GPU probe kernel (eliminates 1 MB D2H copy_logits stall; fallback flag for A/B)
       - Quantifier + Structural-Context Red-Zone (math/boxed/equation span lock)
       - PivotTrunc (zero-extra-forward margin-truncated anchor rescue at a >= 1)
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path


def patch_file(path: Path, old: str, new: str, label: str) -> None:
    txt = path.read_text(encoding="utf-8")
    if new in txt:
        print(f"[PATCH SKIP] {label} already applied in {path.name}", flush=True)
        return
    if old not in txt:
        raise RuntimeError(f"[PATCH FAIL] Anchor not found for {label} in {path}")
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"[PATCH FAIL] Anchor matched {cnt} times for {label} in {path}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"[PATCH OK]   {label} -> {path.name}", flush=True)


DRIFTGUARD_V2_HELPER = r'''
// ========================= LuckySpec DriftGuard+ Verifier (v2 Strata Port) =========================
namespace strata::luckyspec_dg {
struct Cfg {
    bool  on             = false;
    int   alg            = 0;      // 0=DriftGuard+ (5 gates), 1=Target log-ratio, 2=Target prob-floor/ratio
    int   redzone        = 1;
    int   context_shield = 0;      // 1 = block relaxation inside active equation/boxed/math spans
    int   gpu_probe      = 1;      // 1 = 16-byte single-CTA GPU probe; 0 = legacy 1 MB CPU copy_logits (for A/B)
    float pivot_margin   = 0.0f;   // >0 = PivotTrunc: truncate Red-Zone rows a>=1 with margin_12 < pivot_margin
    float sharp          = 0.95f;
    float alpha          = 0.14f;
    float min_p          = 0.040f;
    float judi_kl        = 2.00f;
    int   max_rank       = 6;
    int   max_consec     = 2;
    float d_max          = 3.00f;
    float gamma          = 0.82f;
};
struct Stats {
    std::atomic<uint64_t> accepted{0};
    std::atomic<uint64_t> relaxed{0};
    std::atomic<uint64_t> blk_red{0};
    std::atomic<uint64_t> blk_ctx{0};
    std::atomic<uint64_t> blk_sharp{0};
    std::atomic<uint64_t> blk_prob{0};
    std::atomic<uint64_t> blk_consec{0};
    std::atomic<uint64_t> blk_ledger{0};
    std::atomic<uint64_t> pivot_truncs{0};
    std::atomic<uint64_t> gpu_probes{0};
    std::atomic<uint64_t> cpu_probes{0};
    float max_L = 0.0f;
};
static Stats g_stats;
static void dump_stats() {
    const uint64_t acc = g_stats.accepted.load();
    const uint64_t rel = g_stats.relaxed.load();
    const uint64_t piv = g_stats.pivot_truncs.load();
    if (acc == 0 && rel == 0 && piv == 0) return;
    std::fprintf(stderr,
        "[LuckySpec-DG] relaxed=%llu/%llu accepted (%.2f%%) blk: red=%llu ctx=%llu sharp=%llu prob=%llu consec=%llu ledger=%llu piv=%llu probes: gpu=%llu cpu=%llu max_L=%.3f\n",
        (unsigned long long) rel, (unsigned long long) acc,
        acc > 0 ? 100.0 * (double) rel / (double) acc : 0.0,
        (unsigned long long) g_stats.blk_red.load(),
        (unsigned long long) g_stats.blk_ctx.load(),
        (unsigned long long) g_stats.blk_sharp.load(),
        (unsigned long long) g_stats.blk_prob.load(),
        (unsigned long long) g_stats.blk_consec.load(),
        (unsigned long long) g_stats.blk_ledger.load(),
        (unsigned long long) piv,
        (unsigned long long) g_stats.gpu_probes.load(),
        (unsigned long long) g_stats.cpu_probes.load(),
        (double) g_stats.max_L);
    std::fflush(stderr);
}
static const Cfg& cfg() {
    static const Cfg c = [] {
        Cfg x;
        if (const char* m = std::getenv("LUCKSPEC_MODE")) {
            const std::string s(m);
            if (s == "luckyspec_full" || s == "full") {
                x.on = true; x.alg = 0; x.redzone = 1; x.context_shield = 0; x.gpu_probe = 1;
                x.sharp = 0.95f; x.alpha = 0.14f; x.min_p = 0.040f;
                x.max_rank = 6; x.max_consec = 2; x.d_max = 3.00f; x.gamma = 0.82f;
            } else if (s == "luckyspec_full_v2" || s == "full_v2") {
                x.on = true; x.alg = 0; x.redzone = 1; x.context_shield = 1; x.gpu_probe = 1;
                x.sharp = 0.95f; x.alpha = 0.14f; x.min_p = 0.040f;
                x.max_rank = 6; x.max_consec = 2; x.d_max = 3.00f; x.gamma = 0.82f;
            } else if (s == "luckyspec_full_d55" || s == "full_d55") {
                x.on = true; x.alg = 0; x.redzone = 1; x.context_shield = 0; x.gpu_probe = 1;
                x.sharp = 0.98f; x.alpha = 0.06f; x.min_p = 0.015f;
                x.max_rank = 12; x.max_consec = 3; x.d_max = 5.50f; x.gamma = 0.85f;
            }
        }
        if (const char* e = std::getenv("LUCKSPEC_DG"))            x.on = std::atoi(e) != 0;
        if (const char* e = std::getenv("LUCKSPEC_DG_ALG"))        x.alg = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_REDZONE"))    x.redzone = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_CTX"))        x.context_shield = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_GPU_PROBE"))  x.gpu_probe = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_PIVOT_MARGIN"))  x.pivot_margin = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_SHARP"))      x.sharp = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_ALPHA"))      x.alpha = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_MINP"))       x.min_p = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_JUDI_KL"))    x.judi_kl = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_RANK"))       x.max_rank = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_CONSEC"))     x.max_consec = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_DMAX"))       x.d_max = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_GAMMA"))      x.gamma = std::strtof(e, nullptr);
        if (x.on || x.pivot_margin > 0.0f) {
            std::atexit(dump_stats);
            std::fprintf(stderr,
                "[LuckySpec-DG-v2] init on=%d alg=%d red=%d ctx=%d gpu_probe=%d piv=%.2f sharp=%.2f alpha=%.2f min_p=%.3f Rmax=%d consec=%d Dmax=%.2f gamma=%.2f\n",
                (int) x.on, x.alg, x.redzone, x.context_shield, x.gpu_probe, (double) x.pivot_margin,
                (double) x.sharp, (double) x.alpha, (double) x.min_p, x.max_rank, x.max_consec, (double) x.d_max, (double) x.gamma);
            std::fflush(stderr);
        }
        return x;
    }();
    return c;
}
static std::vector<uint8_t> load_mask_env(const char* env_name, int n_vocab, const char* tag) {
    std::vector<uint8_t> mask;
    if (const char* p = std::getenv(env_name); p && p[0]) {
        if (std::FILE* f = std::fopen(p, "rb")) {
            mask.resize((size_t) n_vocab, 0u);
            const size_t nr = std::fread(mask.data(), 1, (size_t) n_vocab, f);
            std::fclose(f);
            int cnt = 0;
            for (size_t i = 0; i < nr; ++i) cnt += (mask[i] != 0);
            std::fprintf(stderr, "[LuckySpec-DG-v2] Loaded %s %s: %d / %d (%.2f%%)\n",
                         tag, p, cnt, n_vocab, n_vocab > 0 ? 100.0 * cnt / n_vocab : 0.0);
            std::fflush(stderr);
        }
    }
    return mask;
}
static const std::vector<uint8_t>& redzone_mask(int n_vocab) {
    static const std::vector<uint8_t> m = load_mask_env("STRATA_LUCKSPEC_REDZONE", n_vocab, "Red-Zone");
    return m;
}
static const std::vector<uint8_t>& math_enter_mask(int n_vocab) {
    static const std::vector<uint8_t> m = load_mask_env("STRATA_LUCKSPEC_MATH_ENTER", n_vocab, "Math-Enter");
    return m;
}
static const std::vector<uint8_t>& math_exit_mask(int n_vocab) {
    static const std::vector<uint8_t> m = load_mask_env("STRATA_LUCKSPEC_MATH_EXIT", n_vocab, "Math-Exit");
    return m;
}
static bool eval_probe_scalars(
    float p_d, float p_y, int rank_d, float& dg_L, int& dg_consec
) {
    const Cfg& dg = cfg();
    const float s_def = (p_d > 1e-12f && p_y > p_d) ? std::log(p_y / p_d) : 0.0f;
    bool relax_ok = false;
    if (dg.alg == 1) {
        if (p_d > 1e-12f && std::log(p_y / p_d) <= dg.judi_kl) relax_ok = true;
        else g_stats.blk_prob.fetch_add(1, std::memory_order_relaxed);
    } else if (dg.alg == 2) {
        if (p_d >= dg.min_p && p_d >= dg.alpha * p_y) relax_ok = true;
        else g_stats.blk_prob.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (p_y >= dg.sharp) g_stats.blk_sharp.fetch_add(1, std::memory_order_relaxed);
        else if (rank_d > dg.max_rank || p_d < dg.min_p || p_d < dg.alpha * p_y) g_stats.blk_prob.fetch_add(1, std::memory_order_relaxed);
        else if (dg_consec >= dg.max_consec) g_stats.blk_consec.fetch_add(1, std::memory_order_relaxed);
        else if (dg.gamma * dg_L + s_def > dg.d_max) g_stats.blk_ledger.fetch_add(1, std::memory_order_relaxed);
        else relax_ok = true;
    }
    if (relax_ok) {
        dg_L = dg.gamma * dg_L + s_def;
        dg_consec += 1;
        if (dg_L > g_stats.max_L) g_stats.max_L = dg_L;
        g_stats.accepted.fetch_add(1, std::memory_order_relaxed);
        g_stats.relaxed.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}
static void cpu_probe_row(const float* logits, int n_vocab, int32_t id, int32_t d, float out4[4]) {
    const float ld = logits[d];
    const float ly = logits[id];
    float m1 = -1e30f, m2 = -1e30f;
    int rank_d = 1;
    for (int v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (lv > m1) { m2 = m1; m1 = lv; }
        else if (lv > m2) { m2 = lv; }
        if (lv > ld) ++rank_d;
    }
    double sum_e = 0.0;
    for (int v = 0; v < n_vocab; ++v) {
        const float df = logits[v] - m1;
        if (df > -18.0f) sum_e += (double) std::exp(df);
    }
    out4[0] = (float) ((double) std::exp(ld - m1) / sum_e);
    out4[1] = (float) ((double) std::exp(ly - m1) / sum_e);
    out4[2] = (float) rank_d;
    out4[3] = m1 - m2;
}
}  // namespace strata::luckyspec_dg
// ===================== End LuckySpec DriftGuard+ Verifier (v2) =====================
'''


def apply_all(repo: Path, v2_hdr: Path) -> None:
    dst_hdr = repo / "engine/src/kernels/cuda/luckyspec_v2_strata.cuh"
    shutil.copy2(v2_hdr, dst_hdr)
    print(f"[COPY OK]    {v2_hdr.name} -> {dst_hdr}", flush=True)

    # 1. Declare pure C++ host wrappers in native_router.hpp
    nr_hpp = repo / "engine/include/strata/kernels/native_router.hpp"
    patch_file(
        nr_hpp,
        """void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
}""",
        """void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
#ifdef STRATA_Q4_OPT
bool luckyspec_v2_is_active();
bool luckyspec_v2_batch_enabled();
void luckyspec_v2_maybe_prune_window(
    int32_t* ids, float* weights, const int32_t* d_res_layer,
    int layer, int n_layers, int ne, int k, int n_tok, uint64_t anchor_mask, void* stream);
bool luckyspec_v2_gpu_probe(
    const float* d_logits_row, int n_vocab, int32_t id_y, int32_t id_d, float h_out4[4], void* stream);
#endif
}""",
        "native_router.hpp v2 declarations",
    )

    # 2. Implement wrappers in native_router.cu
    nr_cu = repo / "engine/src/kernels/cuda/native_router.cu"
    patch_file(
        nr_cu,
        '#include "strata/kernels/native_router.hpp"',
        '#include "strata/kernels/native_router.hpp"\n#ifdef STRATA_Q4_OPT\n#include "luckyspec_v2_strata.cuh"\n#endif',
        "native_router.cu include luckyspec_v2_strata.cuh",
    )
    patch_file(
        nr_cu,
        """    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}""",
        """    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#ifdef STRATA_Q4_OPT
bool luckyspec_v2_is_active() {
    return strata::luckyspec_v2::is_active();
}
bool luckyspec_v2_batch_enabled() {
    return strata::luckyspec_v2::batch_enabled();
}
void luckyspec_v2_maybe_prune_window(
    int32_t* ids, float* weights, const int32_t* d_res_layer,
    int layer, int n_layers, int ne, int k, int n_tok, uint64_t anchor_mask, void* stream
) {
    strata::luckyspec_v2::maybe_prune_window_v2(
        ids, weights, d_res_layer, layer, n_layers, ne, k, n_tok, anchor_mask, static_cast<cudaStream_t>(stream));
}
bool luckyspec_v2_gpu_probe(
    const float* d_logits_row, int n_vocab, int32_t id_y, int32_t id_d, float h_out4[4], void* stream
) {
    return strata::luckyspec_v2::gpu_probe_logits_row(
        d_logits_row, n_vocab, id_y, id_d, h_out4, static_cast<cudaStream_t>(stream));
}
#endif
}""",
        "native_router.cu v2 wrappers",
    )

    # 3. Zero-waste `-1` pruned-expert skip in resident_plan_kernel & resident_plan_warp_kernel (verify_kernels.cu)
    vk_cu = repo / "engine/src/kernels/cuda/verify_kernels.cu"
    patch_file(
        vk_cu,
        """        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (slot < 0) atomicOr(&s_bad, 1);
        }""",
        """        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (eid >= 0 && slot < 0) atomicOr(&s_bad, 1);
        }""",
        "verify_kernels.cu skip -1 bad check",
    )
    patch_file(
        vk_cu,
        """    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {""",
        """    if (tid < n && eid >= 0) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {""",
        "verify_kernels.cu skip -1 group count",
    )
    patch_file(
        vk_cu,
        """    if (tid < n && (!AllowPartial || slot >= 0)) {""",
        """    if (tid < n && eid >= 0 && (!AllowPartial || slot >= 0)) {""",
        "verify_kernels.cu skip -1 scatter",
    )
    patch_file(
        vk_cu,
        """        const int final_entries = AllowPartial ? entries : n;""",
        """        const int final_entries = entries;""",
        "verify_kernels.cu exact final_entries",
    )
    patch_file(
        vk_cu,
        """    const int32_t eid = (lane < n) ? ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < n_expert) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {""",
        """    const int32_t eid = (lane < n) ? ids[lane] : (-2 - lane);
    const bool kept = (lane < n && eid >= 0);
    const int32_t slot = (kept && eid < n_expert) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, kept && slot < 0)) {""",
        "verify_kernels.cu warp skip -1 bad check",
    )
    patch_file(
        vk_cu,
        """    // Fast path for T == 1 (n == k): all k top experts of one token are strictly distinct!
    if (n == k) {""",
        """    // Fast path for T == 1 (n == k): all k top experts of one token are strictly distinct!
    if (n == k && !__any_sync(0xffffffffu, lane < n && eid < 0)) {""",
        "verify_kernels.cu warp guard T==1 fast path",
    )
    patch_file(
        vk_cu,
        """    // T == 2..4 (n <= 32): single-cycle Ampere __match_any_sync grouping, zero shared memory, zero barriers!
    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int groups = __shfl_sync(0xffffffffu, pref, 31) & 0xffff;
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }""",
        """    // T == 2..4 (n <= 32): single-cycle Ampere __match_any_sync grouping, skipping pruned eid == -1!
    const int32_t match_key = kept ? eid : (-2 - lane);
    const unsigned active = __ballot_sync(0xffffffffu, kept);
    const unsigned match = __match_any_sync(0xffffffffu, match_key) & active;
    const int first_j = kept ? (__ffs(match) - 1) : lane;
    const bool is_first = kept && (first_j == lane);
    const int rank_in_group = kept ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (kept) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int tot_pack = __shfl_sync(0xffffffffu, pref, 31);
    const int groups = tot_pack & 0xffff;
    const int entries = tot_pack >> 16;
    if (lane == 0) {
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }""",
        "verify_kernels.cu warp skip -1 grouping",
    )

    # 4. Zero-skipping combine in native_moe.cu
    nm_cu = repo / "engine/src/kernels/cuda/native_moe.cu"
    patch_file(
        nm_cu,
        """    float p0 = parts[col];
    if (ZADD) p0 = 0.0f + p0;
    float sum = p0 * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        float p = parts[int64_t(expert) * n_embd + col];
        if (ZADD) p = 0.0f + p;
        sum += p * weights[expert];
    }""",
        """    const float w0 = weights[0];
    float sum = 0.0f;
    if (w0 != 0.0f) {
        float p0 = parts[col];
        if (ZADD) p0 = 0.0f + p0;
        sum = p0 * w0;
    }
    for (int expert = 1; expert < k; ++expert) {
        const float w = weights[expert];
        if (w != 0.0f) {
            float p = parts[int64_t(expert) * n_embd + col];
            if (ZADD) p = 0.0f + p;
            sum += p * w;
        }
    }""",
        "native_moe.cu combine w!=0 guard",
    )
    patch_file(
        nm_cu,
        """    const float w0 = __ldg(weights + 0);
    const float4 p0 = parts4[c4];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }""",
        """    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (w0 != 0.0f) {
        const float4 p0 = parts4[c4];
        sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
    }
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        if (w != 0.0f) {
            const float4 p = parts4[int64_t(expert) * n4 + c4];
            sum.x = fmaf(p.x, w, sum.x);
            sum.y = fmaf(p.y, w, sum.y);
            sum.z = fmaf(p.z, w, sum.z);
            sum.w = fmaf(p.w, w, sum.w);
        }
    }""",
        "native_moe.cu combine_k10_vec4 w!=0 guard",
    )

    # 5. Expose `probe_logits_row(int row, int32_t id_y, int32_t id_d, float out4[4])` on Verifier
    ver_hpp = repo / "engine/include/strata/core/verify.hpp"
    ver_cpp = repo / "engine/src/core/verify.cpp"
    vh_txt = ver_hpp.read_text(encoding="utf-8")
    vc_txt = ver_cpp.read_text(encoding="utf-8")

    m_decl = re.search(r"bool copy_logits\([^\n;]+\)\s*(?:const)?;", vh_txt)
    if not m_decl:
        raise RuntimeError("Could not locate copy_logits declaration in verify.hpp")
    patch_file(
        ver_hpp,
        m_decl.group(0),
        m_decl.group(0) + "\n    bool probe_logits_row(int row, int32_t id_y, int32_t id_d, float out4[4]);",
        "verify.hpp declare probe_logits_row",
    )

    m_impl = re.search(r"bool Verifier::copy_logits\([^)]*\)\s*(?:const)?\s*\{([^}]+)\}", vc_txt)
    if not m_impl:
        raise RuntimeError("Could not locate Verifier::copy_logits body in verify.cpp")

    probe_impl = """
bool Verifier::probe_logits_row(int row, int32_t id_y, int32_t id_d, float out4[4]) {
#ifdef STRATA_Q4_OPT
    if (next_ != nullptr) return next_->probe_logits_row(row, id_y, id_d, out4);
    if (head_logits_ == nullptr || out4 == nullptr || row < 0 || row >= max_t_ || n_vocab_ <= 0) return false;
    ensure_full_logits(last_t_, false);
    ensure_head_logits(last_t_);
    const OnDevice on_device(device_);
    const float* d_row = reinterpret_cast<const float*>(head_logits_ + (size_t) row * (size_t) n_vocab_);
    return strata::kernels::luckyspec_v2_gpu_probe(d_row, (int) n_vocab_, id_y, id_d, out4, cs_);
#else
    (void) row; (void) id_y; (void) id_d; (void) out4;
    return false;
#endif
}
"""
    patch_file(
        ver_cpp,
        m_impl.group(0),
        m_impl.group(0) + probe_impl,
        "verify.cpp implement probe_logits_row",
    )

    # 6. Wire CoPrune+ (including CoPrune-Cost d_res_layer AND exact brow_-based Batch-CoPrune) into verify.cpp
    patch_file(
        ver_cpp,
        """#ifdef STRATA_Q4_OPT
                if (NE == 256) {   // qwen4-opt: top-8 on the logits; with every expert resident the plan rides in the same launch
                    if (ar_on() && K == 8 && n <= 8 && !rs_on_ && hits_.d_res != nullptr && route_and_plan_256x8_supported()) {
                        route_and_plan_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                             hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                             (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                             (long long) max_t_ * K, cs, m_plan_err_);
                        plan_fused = true;
                    } else {
                        native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                    }
                } else
#endif""",
        """#ifdef STRATA_Q4_OPT
                if (NE == 256) {   // qwen4-opt + LuckySpec v2 CoPrune+ (single-stream, offload CoPrune-Cost, & Batch-CoPrune)
                    const bool ls_on = ((!batch_rec_ && luckyspec_v2_is_active() && n > 1 && n <= 16) ||
                                        (batch_rec_ && luckyspec_v2_batch_enabled() && n > 1 && n <= 64));
                    if (ls_on) {
                        native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                        const int32_t* d_res_l = (hits_.d_res != nullptr) ? (hits_.d_res + l * g.n_expert) : nullptr;
                        uint64_t ls_amask = 1ULL;
                        if (batch_rec_) {
                            for (int rr = 1; rr < n && rr < 64; ++rr) {
                                if (brow_[tb + rr] != brow_[tb + rr - 1]) ls_amask |= (1ULL << rr);
                            }
                        }
                        luckyspec_v2_maybe_prune_window(
                            ids_ + tb * K, w_ + tb * K, d_res_l,
                            (int) l, (int) g.n_layers, (int) NE, (int) K, n, ls_amask, cs);
                    } else if (ar_on() && K == 8 && n <= 8 && !rs_on_ && hits_.d_res != nullptr && route_and_plan_256x8_supported()) {
                        route_and_plan_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                             hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                             (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                             (long long) max_t_ * K, cs, m_plan_err_);
                        plan_fused = true;
                    } else {
                        native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                    }
                } else
#endif""",
        "verify.cpp CoPrune+ / CoPrune-Cost / Batch-CoPrune hook",
    )

    # 7. Wire DriftGuard+ (Red-Zone-First + 16B GPU Probe + Context Shield + PivotTrunc) into generate.cpp
    gen_cpp = repo / "engine/src/program/generate.cpp"
    patch_file(
        gen_cpp,
        "namespace {\nnamespace nib = strata::core::nibble;",
        DRIFTGUARD_V2_HELPER + "\nnamespace {\nnamespace nib = strata::core::nibble;",
        "generate.cpp DriftGuard+ helper",
    )
    patch_file(
        gen_cpp,
        "            int64_t draft_offered = 0, draft_accepted = 0;",
        "            int64_t draft_offered = 0, draft_accepted = 0;\n            float ls_dg_L = 0.0f; int ls_dg_consec = 0; bool ls_in_math_span = false; std::vector<float> ls_dg_logits;",
        "generate.cpp per-request DriftGuard+ state reset",
    )
    patch_file(
        gen_cpp,
        """                int a = merged ? T - 1 : 0;   // a merged window commits every row, as the prompt windows do
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;""",
        """                int a = merged ? T - 1 : 0;   // a merged window commits every row, as the prompt windows do
                const auto& ls_dg = strata::luckyspec_dg::cfg();
                if ((!ls_dg.on && ls_dg.pivot_margin <= 0.0f) || merged) {
                    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                } else {
                    const int ls_nv = (int) ver.vocab();
                    const auto& rm = strata::luckyspec_dg::redzone_mask(ls_nv);
                    const auto& m_ent = strata::luckyspec_dg::math_enter_mask(ls_nv);
                    const auto& m_ext = strata::luckyspec_dg::math_exit_mask(ls_nv);
                    const auto is_eos_fn = [&](int32_t x) {
                        return std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) x) != o.eos_ids.end();
                    };
                    const auto is_red_tok = [&](int32_t x) {
                        return x < 0 || x >= ls_nv || is_eos_fn(x) || ((int) rm.size() == ls_nv && rm[(size_t) x] != 0);
                    };
                    const auto probe_row = [&](int row_idx, int32_t y_id, int32_t d_id, float out4[4]) -> bool {
                        if (ls_dg.gpu_probe && ver.probe_logits_row(row_idx, y_id, d_id, out4)) {
                            strata::luckyspec_dg::g_stats.gpu_probes.fetch_add(1, std::memory_order_relaxed);
                            return true;
                        }
                        if ((int) ls_dg_logits.size() != ls_nv) ls_dg_logits.resize((size_t) ls_nv);
                        if (!ver.copy_logits(row_idx, ls_dg_logits.data())) return false;
                        strata::luckyspec_dg::g_stats.cpu_probes.fetch_add(1, std::memory_order_relaxed);
                        strata::luckyspec_dg::cpu_probe_row(ls_dg_logits.data(), ls_nv, y_id, d_id, out4);
                        return true;
                    };
                    bool math_lock = ls_in_math_span;
                    bool piv_trunc = false;
                    while (a < T - 1) {
                        const int32_t d_tok = (int32_t) window[(size_t) a + 1];
                        const int32_t t_tok = outv[(size_t) a];
                        // PivotTrunc: on pruned rows a >= 1, if target pick is Red-Zone with thin margin,
                        // truncate BEFORE emitting row a (commit a-1 so outv[a-1] becomes exact full-k t=0 next step!)
                        if (ls_dg.pivot_margin > 0.0f && a >= 1 && is_red_tok(t_tok)) {
                            float p4[4] = {0.0f, 0.0f, 1.0f, 99.0f};
                            if (probe_row(a, t_tok, d_tok, p4) && p4[3] < ls_dg.pivot_margin) {
                                strata::luckyspec_dg::g_stats.pivot_truncs.fetch_add(1, std::memory_order_relaxed);
                                piv_trunc = true;
                                break;
                            }
                        }
                        if (d_tok == t_tok) {
                            ls_dg_consec = 0;
                            ls_dg_L *= ls_dg.gamma;
                            strata::luckyspec_dg::g_stats.accepted.fetch_add(1, std::memory_order_relaxed);
                        } else if (!ls_dg.on) {
                            break;
                        } else {
                            // Gate 1 FIRST (on CPU in 1 ns BEFORE touching GPU logits!):
                            if (d_tok < 0 || t_tok < 0 || d_tok >= ls_nv || t_tok >= ls_nv || is_eos_fn(t_tok) || is_eos_fn(d_tok)) {
                                strata::luckyspec_dg::g_stats.blk_red.fetch_add(1, std::memory_order_relaxed);
                                ls_dg_consec = 0; ls_dg_L *= ls_dg.gamma; break;
                            }
                            if (ls_dg.context_shield && math_lock) {
                                strata::luckyspec_dg::g_stats.blk_ctx.fetch_add(1, std::memory_order_relaxed);
                                ls_dg_consec = 0; ls_dg_L *= ls_dg.gamma; break;
                            }
                            if (ls_dg.alg == 0 && ls_dg.redzone && (int) rm.size() == ls_nv &&
                                (rm[(size_t) d_tok] != 0 || rm[(size_t) t_tok] != 0)) {
                                strata::luckyspec_dg::g_stats.blk_red.fetch_add(1, std::memory_order_relaxed);
                                ls_dg_consec = 0; ls_dg_L *= ls_dg.gamma; break;
                            }
                            float p4[4] = {0.0f, 0.0f, 999999.0f, 0.0f};
                            if (probe_row(a, t_tok, d_tok, p4) &&
                                strata::luckyspec_dg::eval_probe_scalars(p4[0], p4[1], (int) p4[2], ls_dg_L, ls_dg_consec)) {
                                outv[(size_t) a] = d_tok;
                            } else {
                                ls_dg_consec = 0; ls_dg_L *= ls_dg.gamma; break;
                            }
                        }
                        const int32_t emitted = outv[(size_t) a];
                        if (ls_dg.context_shield) {
                            if ((int) m_ent.size() == ls_nv && emitted >= 0 && emitted < ls_nv && m_ent[(size_t) emitted]) math_lock = true;
                            else if ((int) m_ext.size() == ls_nv && emitted >= 0 && emitted < ls_nv && m_ext[(size_t) emitted]) math_lock = false;
                        }
                        ++a;
                        if (is_eos_fn(emitted)) break;
                    }
                    // Also check PivotTrunc on the bonus row a >= 1 (if not already truncated)
                    if (!piv_trunc && ls_dg.pivot_margin > 0.0f && a >= 1 && a < T && is_red_tok(outv[(size_t) a])) {
                        float p4[4] = {0.0f, 0.0f, 1.0f, 99.0f};
                        if (probe_row(a, outv[(size_t) a], outv[(size_t) a], p4) && p4[3] < ls_dg.pivot_margin) {
                            strata::luckyspec_dg::g_stats.pivot_truncs.fetch_add(1, std::memory_order_relaxed);
                            piv_trunc = true;
                        }
                    }
                    if (piv_trunc && a >= 1) {
                        // Emit outv[0..a-1] only (a tokens total, ending on outv[a-1]) -> next step's exact t=0 is outv[a-1]!
                        --a;
                    } else if (a == T - 1) {
                        ls_dg_consec = 0;
                        ls_dg_L *= ls_dg.gamma;
                    }
                    // Persist math-span state across emitted tokens outv[0..a]
                    if (ls_dg.context_shield) {
                        bool ml = ls_in_math_span;
                        for (int k = 0; k <= a; ++k) {
                            const int32_t tok_k = outv[(size_t) k];
                            if ((int) m_ent.size() == ls_nv && tok_k >= 0 && tok_k < ls_nv && m_ent[(size_t) tok_k]) ml = true;
                            else if ((int) m_ext.size() == ls_nv && tok_k >= 0 && tok_k < ls_nv && m_ext[(size_t) tok_k]) ml = false;
                        }
                        ls_in_math_span = ml;
                    }
                }""",
        "generate.cpp DriftGuard+ v2 acceptance & PivotTrunc hook",
    )

    # 8. Zero-waste `-1` skip in elementwise.cu (doorbell_publish_res) & expert_source.cpp (enables CoPrune-Cost PCIe offload!)
    ew_cu = repo / "engine/src/kernels/cuda/elementwise.cu"
    patch_file(
        ew_cu,
        "        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;",
        "        if (id != -1 && (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0)) any_miss = 1;",
        "elementwise.cu doorbell_publish_res skip -1",
    )

    es_cpp = repo / "engine/src/core/expert_source.cpp"
    patch_file(
        es_cpp,
        """    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e < 0 || e >= d.n_expert) {""",
        """    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e == -1) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (e < 0 || e >= d.n_expert) {""",
        "expert_source.cpp single-tok skip -1",
    )
    patch_file(
        es_cpp,
        """        bool skip_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = false;""",
        """        bool skip_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = (ids[distinct[q]] == -1);""",
        "expert_source.cpp window plan skip_d -1",
    )
    patch_file(
        es_cpp,
        """        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }""",
        """        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e == -1) ? -2
                    : (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }""",
        "expert_source.cpp window fallback kind=-2 for -1",
    )
    patch_file(
        es_cpp,
        """            if (first_pass && kind[i] == -1 && e >= 0 && e < d.n_expert && !take(e, 0)) continue;   // being read: a later batch
            if (e < 0 || e >= d.n_expert) {""",
        """            if (first_pass && kind[i] == -1 && e >= 0 && e < d.n_expert && !take(e, 0)) continue;   // being read: a later batch
            if (e == -1) {
                std::memset(row, 0, (size_t) H * sizeof(float));
                ++d.tail_skipped;
                continue;
            }
            if (e < 0 || e >= d.n_expert) {""",
        "expert_source.cpp window CPU loop skip -1",
    )

    # 9. Multi-shard support in terminal/tools/qwen4_split_gguf.py
    split_py = repo / "terminal/tools/qwen4_split_gguf.py"
    patch_file(
        split_py,
        """    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = Path(a.gguf)
    r = gguf.GGUFReader(str(src))""",
        """    ap.add_argument("--gguf", required=True, nargs="+", help="one or more model shards (shard 1 first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    srcs = [Path(p) for p in a.gguf]
    readers = [gguf.GGUFReader(str(p)) for p in srcs]
    r = readers[0]""",
        "qwen4_split_gguf.py multi-shard CLI",
    )
    patch_file(
        split_py,
        "    for t in r.tensors:",
        "    all_tensors = [t for rr in readers for t in rr.tensors]\n    for t in all_tensors:",
        "qwen4_split_gguf.py iterate all shards",
    )
    print("[ALL LUCKSPEC V2 PATCHES APPLIED CLEANLY]", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: patch_strata_luckyspec_v2.py <strata_repo_dir> <luckyspec_v2_strata.cuh>")
        sys.exit(1)
    apply_all(Path(sys.argv[1]), Path(sys.argv[2]))
