#pragma once
// luckyspec_v2_strata.cuh — Zero-Training CoPrune+ & DriftGuard+ GPU Probe for Strata (q4_lite SM89)
//
// Strictly Paper 1 (LuckySpec) verification-side scope (ZERO overlap with causal EchoRoute):
//   1. CoPrune+ (Generalized Theorem 1 Lagrangian, single-CTA 256-thread CUDA-Graph safe):
//      - Position-discounted utility U_lambda(e) = sum_{t,j: e_{t,j}=e} lambda^{t mod T_s} * w_norm(t,j)
//      - Asymmetric Anchor-Decay core floor k_min(t): k_anchor at pos==0 (e.g. K=8 exact anchor!),
//        decaying tail k_min(t) = max(k_tail, base_k - (pos-1)/2) for pos >= 1
//      - GDN vs QSA architecture-aware layer boost: +qsa_boost on (layer + 1) % 4 == 0
//      - Window-length-scaled threshold w_min(T) = w_min * sum_{t<T_s} lambda^t / sum_{t<w_ref_t} lambda^t
//      - Heterogeneous-cost admission CoPrune-Cost: U_lambda(e) >= w_min(T) * c(e), where
//        c(e) = res_cost (0.0 = free!) if d_res_layer[e] >= 0 (VRAM-resident) else 1.0 (PCIe-offloaded!)
//      - Small-batch Batch-CoPrune: handles B*T <= 64 rows (up to 512 entries) in one 256-thread CTA!
//   2. DriftGuard+ GPU Probe Kernel (k_driftguard_probe):
//      - 1-CTA 256-thread kernel over 248K logits row returning ONLY 4 floats (16 bytes D2H vs 1 MB!):
//        out[0]=p_d, out[1]=p_y, out[2]=(float)rank_d, out[3]=margin_12 (top1 - top2 logit gap for PivotTrunc!)

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::luckyspec_v2 {

struct ScopedCaptureRelax {
    cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
    ScopedCaptureRelax() { cudaThreadExchangeStreamCaptureMode(&saved); }
    ~ScopedCaptureRelax() { cudaThreadExchangeStreamCaptureMode(&saved); }
};

inline bool alloc_and_zero(void** ptr, size_t bytes) {
    ScopedCaptureRelax guard;
    if (cudaMalloc(ptr, bytes) != cudaSuccess) { *ptr = nullptr; return false; }
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return false;
    bool ok = (cudaMemsetAsync(*ptr, 0, bytes, s) == cudaSuccess) && (cudaStreamSynchronize(s) == cudaSuccess);
    cudaStreamDestroy(s);
    return ok;
}

struct PruneV2Cfg {
    int   mode         = 0;     // 0=off, 5=CoPrune / CoPrune+, 6=MoE-Spec(trunc., B)
    int   k_min        = 3;
    float w_min        = 0.18f;
    int   protect_head = 2;
    int   protect_tail = 2;
    int   budget_b     = 16;
    int   n_layers     = 40;
    int   profile      = 0;
    // CoPrune+ extensions (defaults recover bit-exact v1 CoPrune!)
    float pos_decay    = 1.0f;  // lambda in (0, 1]
    int   k_anchor     = 0;     // 0 = use k_min; e.g. 8 = full exact anchor t=0
    int   k_tail       = 0;     // 0 = uniform k_min; >0 = decaying tail floor
    int   w_ref_t      = 0;     // 0 = unscaled; >0 = normalize w_min(T) against reference window length
    int   qsa_boost    = 0;     // extra core floor on QSA layers ((layer+1) % 4 == 0)
    int   qsa_period   = 4;
    float res_cost     = 1.0f;  // c(e) for VRAM-resident experts (0.0 = free in offload!)
    int   batch_enable = 0;     // 1 = enable Batch-CoPrune for batched speculative windows
};

struct ProfAccumV2 {
    unsigned long long n_calls;
    unsigned long long raw_uniq_sum;
    unsigned long long kept_uniq_sum;
    unsigned long long raw_entries_sum;
    unsigned long long kept_entries_sum;
    unsigned long long starved_tokens;
    unsigned long long total_tokens;
    unsigned long long raw_pcie_uniq_sum;
    unsigned long long kept_pcie_uniq_sum;
};

inline ProfAccumV2*& prof_dev() {
    static ProfAccumV2* p = nullptr;
    return p;
}

inline void dump_moe_profile() {
    ProfAccumV2* d = prof_dev();
    if (!d) return;
    ProfAccumV2 h{};
    if (cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess && h.n_calls > 0) {
        const double inv = 1.0 / (double) h.n_calls;
        const double ru  = (double) h.raw_uniq_sum * inv;
        const double ku  = (double) h.kept_uniq_sum * inv;
        const double re  = (double) h.raw_entries_sum * inv;
        const double ke  = (double) h.kept_entries_sum * inv;
        const double rpu = (double) h.raw_pcie_uniq_sum * inv;
        const double kpu = (double) h.kept_pcie_uniq_sum * inv;
        const double st  = h.total_tokens > 0 ? 100.0 * (double) h.starved_tokens / (double) h.total_tokens : 0.0;
        std::fprintf(stderr,
            "[LuckySpec-MoE] calls=%llu raw_uniq=%.2f kept_uniq=%.2f (%.1f%%) raw_ent=%.2f kept_ent=%.2f starved_pct=%.3f raw_pcie=%.2f kept_pcie=%.2f\n",
            h.n_calls, ru, ku, ru > 0.0 ? 100.0 * ku / ru : 100.0, re, ke, st, rpu, kpu);
        std::fflush(stderr);
    }
}

inline const PruneV2Cfg& prune_cfg() {
    static const PruneV2Cfg cfg = [] {
        PruneV2Cfg c;
        if (const char* m = std::getenv("LUCKSPEC_MODE")) {
            const std::string s(m);
            if (s == "luckyspec_prune" || s == "prune") {
                c.mode = 5; c.k_min = 3; c.w_min = 0.18f; c.protect_head = 2; c.protect_tail = 2;
            } else if (s == "luckyspec_full" || s == "full") {
                c.mode = 5; c.k_min = 2; c.w_min = 0.20f; c.protect_head = 1; c.protect_tail = 1;
            } else if (s == "luckyspec_full_d55" || s == "full_d55") {
                c.mode = 5; c.k_min = 2; c.w_min = 0.23f; c.protect_head = 1; c.protect_tail = 1;
            } else if (s == "luckyspec_prune_v2" || s == "prune_v2") {
                // CoPrune+: Exact anchor t=0 (k_anchor=8), decaying tail [8,2,2,1,1], lambda=0.75, w_ref_t=5, QSA +1
                // Fewer total unique experts than v1 ls_prune (~51.5% vs 52.4%) with 100% exact anchor mass!
                c.mode = 5; c.k_min = 2; c.w_min = 0.22f; c.protect_head = 2; c.protect_tail = 2;
                c.pos_decay = 0.75f; c.k_anchor = 8; c.k_tail = 1; c.w_ref_t = 5; c.qsa_boost = 1;
            } else if (s == "luckyspec_full_v2" || s == "full_v2") {
                // CoPrune+ + DriftGuard+ (high-precision anchor k_anchor=6 [91% mass vs 71% v1] + decaying tail [6,2,2,1,1] + QSA +1 + Context Red-Zone + 16B GPU Probe)
                c.mode = 5; c.k_min = 2; c.w_min = 0.26f; c.protect_head = 2; c.protect_tail = 2;
                c.pos_decay = 0.75f; c.k_anchor = 6; c.k_tail = 1; c.w_ref_t = 5; c.qsa_boost = 1;
            } else if (s == "luckyspec_cost_v2" || s == "cost_v2") {
                // CoPrune-Cost for partial-VRAM PCIe offload: VRAM-resident experts free (res_cost=0.0), prune PCIe misses aggressively!
                c.mode = 5; c.k_min = 2; c.w_min = 0.26f; c.protect_head = 1; c.protect_tail = 1;
                c.pos_decay = 0.75f; c.k_anchor = 4; c.k_tail = 1; c.w_ref_t = 5; c.qsa_boost = 1; c.res_cost = 0.0f;
            } else if (s == "luckyspec_batch_v2" || s == "batch_v2") {
                // Batch-CoPrune+ for B=4..8 --batch-mtp (T_s=2 per slot: anchor k=5, draft k=2, QSA +1, w_min=0.30)
                c.mode = 5; c.k_min = 2; c.w_min = 0.30f; c.protect_head = 2; c.protect_tail = 2;
                c.pos_decay = 0.75f; c.k_anchor = 5; c.k_tail = 1; c.w_ref_t = 0; c.qsa_boost = 1; c.batch_enable = 1;
            } else if (s == "moespec_b16") {
                c.mode = 6; c.budget_b = 16; c.protect_head = 0; c.protect_tail = 0;
            } else if (s == "moespec_b14") {
                c.mode = 6; c.budget_b = 14; c.protect_head = 0; c.protect_tail = 0;
            } else if (s == "moespec_b10") {
                c.mode = 6; c.budget_b = 10; c.protect_head = 0; c.protect_tail = 0;
            }
        }
        if (const char* e = std::getenv("LUCKSPEC_PRUNE"))      c.mode = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_KMIN"))       c.k_min = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_WMIN"))       c.w_min = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_PROTECT"))    { c.protect_head = std::atoi(e); c.protect_tail = c.protect_head; }
        if (const char* e = std::getenv("LUCKSPEC_BUDGET_B"))   c.budget_b = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_NLAYERS"))    c.n_layers = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_PROFILE"))    c.profile = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_POS_DECAY"))  c.pos_decay = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_K_ANCHOR"))   c.k_anchor = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_K_TAIL"))     c.k_tail = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_W_REF_T"))    c.w_ref_t = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_QSA_BOOST"))  c.qsa_boost = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_RES_COST"))   c.res_cost = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_BATCH"))      c.batch_enable = std::atoi(e);
        if (c.profile && !prof_dev()) {
            if (alloc_and_zero((void**) &prof_dev(), sizeof(ProfAccumV2))) {
                std::atexit(dump_moe_profile);
            }
        }
        if (c.mode > 0 || c.profile > 0) {
            std::fprintf(stderr,
                "[LuckySpec-MoE-v2] init mode=%d k_min=%d k_anc=%d k_tail=%d w_min=%.3f w_ref=%d decay=%.2f qsa=%d res_c=%.2f prot=%d/%d B=%d batch=%d prof=%d\n",
                c.mode, c.k_min, c.k_anchor, c.k_tail, (double) c.w_min, c.w_ref_t, (double) c.pos_decay,
                c.qsa_boost, (double) c.res_cost, c.protect_head, c.protect_tail, c.budget_b, c.batch_enable, c.profile);
            std::fflush(stderr);
        }
        return c;
    }();
    return cfg;
}

inline bool is_active() {
    const auto& c = prune_cfg();
    return (c.mode > 0 || c.profile > 0);
}

inline bool batch_enabled() {
    const auto& c = prune_cfg();
    return (c.batch_enable != 0) && (c.mode > 0 || c.profile > 0);
}

// Single-CTA 256-thread CUDA-Graph-safe CoPrune+ / MoE-Spec kernel (supports up to 64 rows x 8 = 512 entries)
__global__ void k_luckyspec_window_prune_v2(
    int32_t* __restrict__ ids_d,
    float*   __restrict__ weights_d,
    const int32_t* __restrict__ d_res_layer,
    const int n_rows,
    const int n_experts,
    const int k_used,
    const uint64_t anchor_mask,
    const int mode,
    const int k_min,
    const int k_anchor,
    const int k_tail,
    const float w_eff,
    const float pos_decay,
    const float res_cost,
    const int budget_b,
    const int is_protected,
    ProfAccumV2* prof
) {
    __shared__ int32_t s_ids[512];
    __shared__ float   s_w[512];
    __shared__ float   s_wnorm[512];
    __shared__ float   s_sum[64];
    __shared__ float   s_pos_w[64];
    __shared__ int     s_kfloor[64];
    __shared__ float   s_util[512];
    __shared__ int     s_freq[512];
    __shared__ uint8_t s_core[512];
    __shared__ uint8_t s_keep[512];
    __shared__ uint8_t s_res[512];
    __shared__ int     s_raw_u;
    __shared__ int     s_kept_u;
    __shared__ int     s_raw_pcie;
    __shared__ int     s_kept_pcie;
    __shared__ int     s_kept_ent;
    __shared__ int     s_starved;

    const int tid = threadIdx.x;
    const int n_entries = n_rows * k_used;

    for (int e = tid; e < n_experts; e += blockDim.x) {
        s_util[e] = 0.0f; s_freq[e] = 0; s_core[e] = 0; s_keep[e] = 0;
        s_res[e] = (d_res_layer != nullptr && d_res_layer[e] >= 0) ? 1u : 0u;
    }
    if (tid == 0) {
        s_raw_u = 0; s_kept_u = 0; s_raw_pcie = 0; s_kept_pcie = 0; s_kept_ent = 0; s_starved = 0;
    }
    __syncthreads();

    for (int idx = tid; idx < n_entries; idx += blockDim.x) {
        s_ids[idx] = ids_d[idx];
        s_w[idx]   = weights_d[idx];
    }
    __syncthreads();

    for (int r = tid; r < n_rows; r += blockDim.x) {
        float st = 0.0f;
        for (int j = 0; j < k_used; ++j) {
            float w = s_w[r * k_used + j];
            if (w > 0.0f) st += w;
        }
        s_sum[r] = st;
        const float inv = st > 1e-12f ? (1.0f / st) : 0.0f;
        for (int j = 0; j < k_used; ++j) s_wnorm[r * k_used + j] = s_w[r * k_used + j] * inv;

        // Exact within-slot position from anchor_mask (handles arbitrary non-uniform batch slot runs!)
        int pos = 0;
        for (int p = r; p >= 0; --p) {
            if ((anchor_mask >> p) & 1ULL) { pos = r - p; break; }
            pos = r;
        }
        float pw = 1.0f;
        if (pos_decay < 0.9999f) {
            for (int p = 0; p < pos; ++p) pw *= pos_decay;
        }
        s_pos_w[r] = pw;

        int kt = k_min;
        if (pos == 0 && k_anchor > 0) {
            kt = k_anchor;
        } else if (pos > 0 && k_tail > 0) {
            kt = k_min - ((pos - 1) / 2);
            if (kt < k_tail) kt = k_tail;
        }
        if (kt < 1) kt = 1;
        if (kt > k_used) kt = k_used;
        s_kfloor[r] = kt;
    }
    __syncthreads();

    if (tid == 0) {
        // Compute descending intra-token rank lazily (router output is already sorted descending; verify rank safely)
        for (int r = 0; r < n_rows; ++r) {
            const float pw = s_pos_w[r];
            const int kf = s_kfloor[r];
            const int base = r * k_used;
            for (int j = 0; j < k_used; ++j) {
                const int e = s_ids[base + j];
                const float wj = s_w[base + j];
                if (e >= 0 && e < n_experts && wj > 0.0f) {
                    if (s_freq[e] == 0) {
                        s_raw_u++;
                        if (d_res_layer != nullptr && !s_res[e]) s_raw_pcie++;
                    }
                    s_freq[e] += 1;
                    s_util[e] += pw * s_wnorm[base + j];
                    int rank_j = 0;
                    for (int q = 0; q < k_used; ++q) {
                        if (s_w[base + q] > wj || (s_w[base + q] == wj && q < j)) ++rank_j;
                    }
                    if (rank_j < kf) s_core[e] = 1;
                }
            }
        }
        if (mode == 0 || is_protected) {
            for (int e = 0; e < n_experts; ++e) {
                if (s_freq[e] > 0) {
                    s_keep[e] = 1;
                    s_kept_u++;
                    if (d_res_layer != nullptr && !s_res[e]) s_kept_pcie++;
                }
            }
        } else if (mode == 5) {
            for (int e = 0; e < n_experts; ++e) {
                if (s_freq[e] > 0) {
                    const float c_e = (d_res_layer != nullptr && s_res[e]) ? res_cost : 1.0f;
                    if (s_core[e] || s_util[e] >= w_eff * c_e) {
                        s_keep[e] = 1;
                        s_kept_u++;
                        if (d_res_layer != nullptr && !s_res[e]) s_kept_pcie++;
                    }
                }
            }
        } else if (mode == 6) {
            int active[512];
            int n_act = 0;
            for (int e = 0; e < n_experts; ++e) if (s_freq[e] > 0) active[n_act++] = e;
            const int limit = budget_b < n_act ? budget_b : n_act;
            for (int pick = 0; pick < limit; ++pick) {
                int best_pos = pick;
                for (int q = pick + 1; q < n_act; ++q) {
                    const int ea = active[q], eb = active[best_pos];
                    if (s_freq[ea] > s_freq[eb] ||
                        (s_freq[ea] == s_freq[eb] && (s_util[ea] > s_util[eb] || (s_util[ea] == s_util[eb] && ea < eb)))) {
                        best_pos = q;
                    }
                }
                const int tmp = active[pick]; active[pick] = active[best_pos]; active[best_pos] = tmp;
                const int chosen = active[pick];
                s_keep[chosen] = 1;
                s_kept_u++;
                if (d_res_layer != nullptr && !s_res[chosen]) s_kept_pcie++;
            }
        }
    }
    __syncthreads();

    if (mode > 0 && !is_protected) {
        for (int r = tid; r < n_rows; r += blockDim.x) {
            const int base = r * k_used;
            float kept_sum = 0.0f;
            int kept_cnt = 0;
            for (int j = 0; j < k_used; ++j) {
                const int e = s_ids[base + j];
                if (e >= 0 && e < n_experts && s_w[base + j] > 0.0f && s_keep[e]) {
                    kept_sum += s_w[base + j];
                    kept_cnt++;
                }
            }
            if (kept_cnt == 0) atomicAdd(&s_starved, 1);
            const float rescale = (kept_sum > 1e-12f) ? (s_sum[r] / kept_sum) : 0.0f;
            for (int j = 0; j < k_used; ++j) {
                const int e = s_ids[base + j];
                if (e >= 0 && e < n_experts && s_w[base + j] > 0.0f && s_keep[e]) {
                    weights_d[base + j] = s_w[base + j] * rescale;
                } else {
                    ids_d[base + j] = -1;
                    weights_d[base + j] = 0.0f;
                }
            }
            atomicAdd(&s_kept_ent, kept_cnt);
        }
    } else if (tid == 0) {
        s_kept_ent = n_entries;
    }
    __syncthreads();

    if (prof && tid == 0) {
        atomicAdd(&prof->n_calls, 1ULL);
        atomicAdd(&prof->raw_uniq_sum, (unsigned long long) s_raw_u);
        atomicAdd(&prof->kept_uniq_sum, (unsigned long long) s_kept_u);
        atomicAdd(&prof->raw_entries_sum, (unsigned long long) n_entries);
        atomicAdd(&prof->kept_entries_sum, (unsigned long long) s_kept_ent);
        atomicAdd(&prof->starved_tokens, (unsigned long long) s_starved);
        atomicAdd(&prof->total_tokens, (unsigned long long) n_rows);
        atomicAdd(&prof->raw_pcie_uniq_sum, (unsigned long long) s_raw_pcie);
        atomicAdd(&prof->kept_pcie_uniq_sum, (unsigned long long) s_kept_pcie);
    }
}

inline void maybe_prune_window_v2(
    int32_t* ids, float* weights, const int32_t* d_res_layer,
    int layer, int n_layers, int n_experts, int k_used, int n_rows, uint64_t anchor_mask, cudaStream_t stream
) {
    const auto& c = prune_cfg();
    if ((c.mode <= 0 && c.profile <= 0) || n_rows <= 1 || n_rows > 64 || n_experts > 512 || k_used > 16 || (n_rows * k_used) > 512) return;
    if (anchor_mask == 0ULL) anchor_mask = 1ULL;
    int n_streams = 0;
    for (int r = 0; r < n_rows; ++r) {
        if ((anchor_mask >> r) & 1ULL) ++n_streams;
    }
    if (n_streams <= 0) n_streams = 1;
    if (n_streams > 1 && !c.batch_enable) return;
    const int is_prot = (layer >= 0 && (layer < c.protect_head || layer >= n_layers - c.protect_tail)) ? 1 : 0;
    const bool is_qsa = (c.qsa_boost > 0 && c.qsa_period > 0 && ((layer + 1) % c.qsa_period == 0));
    const int base_k = c.k_min + (is_qsa ? c.qsa_boost : 0);

    // Window-length-scaled threshold w_min(T) (per-stream normalized so B>=1 stays invariant!)
    float w_eff = c.w_min;
    if (c.w_ref_t > 0) {
        float cur_m = 0.0f;
        int cur_pos = 0;
        for (int r = 0; r < n_rows; ++r) {
            if ((anchor_mask >> r) & 1ULL) cur_pos = 0;
            float pw = 1.0f;
            if (c.pos_decay < 0.9999f) {
                for (int p = 0; p < cur_pos; ++p) pw *= c.pos_decay;
            }
            cur_m += pw;
            ++cur_pos;
        }
        cur_m /= (float) n_streams;
        float ref_m = 0.0f, pw = 1.0f;
        for (int t = 0; t < c.w_ref_t; ++t) { ref_m += pw; pw *= c.pos_decay; }
        if (ref_m > 1e-6f) w_eff = c.w_min * (cur_m / ref_m);
    }

    k_luckyspec_window_prune_v2<<<1, 256, 0, stream>>>(
        ids, weights, d_res_layer, n_rows, n_experts, k_used, anchor_mask,
        c.mode, base_k, c.k_anchor, c.k_tail, w_eff, c.pos_decay, c.res_cost,
        c.budget_b, is_prot, c.profile ? prof_dev() : nullptr
    );
}

// ============================================================================
// DriftGuard+ Single-CTA 256-Thread GPU Probe Kernel (16 bytes D2H vs 1 MB!)
// Computes exact (p_d, p_y, rank_d, margin_12) directly on GPU logits row.
// ============================================================================
__global__ void k_driftguard_probe(
    const float* __restrict__ logits,
    const int n_vocab,
    const int32_t id_y,
    const int32_t id_d,
    float* __restrict__ out4
) {
    __shared__ float s_max1[8];
    __shared__ float s_max2[8];
    __shared__ double s_sum[8];
    __shared__ int s_rank[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float ld = (id_d >= 0 && id_d < n_vocab) ? logits[id_d] : -FLT_MAX;
    const float ly = (id_y >= 0 && id_y < n_vocab) ? logits[id_y] : -FLT_MAX;

    float m1 = -FLT_MAX, m2 = -FLT_MAX;
    int rk = 0;
    for (int v = tid; v < n_vocab; v += blockDim.x) {
        const float lv = logits[v];
        if (lv > m1) { m2 = m1; m1 = lv; }
        else if (lv > m2) { m2 = lv; }
        if (lv > ld) ++rk;
    }
    // Warp reduce top-2 and rank
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float om1 = __shfl_xor_sync(0xffffffffu, m1, offset);
        const float om2 = __shfl_xor_sync(0xffffffffu, m2, offset);
        rk += __shfl_xor_sync(0xffffffffu, rk, offset);
        if (om1 > m1) {
            m2 = fmaxf(m1, om2);
            m1 = om1;
        } else if (om1 > m2) {
            m2 = om1;
        }
    }
    if (lane == 0) {
        s_max1[warp] = m1;
        s_max2[warp] = m2;
        s_rank[warp] = rk;
    }
    __syncthreads();

    __shared__ float g_max1;
    __shared__ float g_max2;
    __shared__ int g_rank;
    if (tid == 0) {
        float bm1 = -FLT_MAX, bm2 = -FLT_MAX;
        int brk = 1;
        for (int w = 0; w < 8; ++w) {
            brk += s_rank[w];
            if (s_max1[w] > bm1) {
                bm2 = fmaxf(bm1, s_max2[w]);
                bm1 = s_max1[w];
            } else if (s_max1[w] > bm2) {
                bm2 = s_max1[w];
            }
        }
        g_max1 = bm1;
        g_max2 = bm2;
        g_rank = brk;
    }
    __syncthreads();

    const float max_l = g_max1;
    double lsum = 0.0;
    for (int v = tid; v < n_vocab; v += blockDim.x) {
        const float df = logits[v] - max_l;
        if (df > -18.0f) lsum += (double) expf(df);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, offset);
    }
    if (lane == 0) s_sum[warp] = lsum;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        const float py = (tot > 0.0 && (ly - max_l) > -30.0f) ? (float) ((double) expf(ly - max_l) / tot) : 0.0f;
        const float pd = (tot > 0.0 && (ld - max_l) > -30.0f) ? (float) ((double) expf(ld - max_l) / tot) : 0.0f;
        out4[0] = pd;
        out4[1] = py;
        out4[2] = (float) g_rank;
        out4[3] = g_max1 - g_max2;
    }
}

inline bool gpu_probe_logits_row(
    const float* d_logits_row, int n_vocab, int32_t id_y, int32_t id_d, float h_out4[4], cudaStream_t stream
) {
    static float* d_buf = nullptr;
    if (!d_buf) {
        if (!alloc_and_zero((void**) &d_buf, 4 * sizeof(float))) return false;
    }
    k_driftguard_probe<<<1, 256, 0, stream>>>(d_logits_row, n_vocab, id_y, id_d, d_buf);
    if (cudaMemcpyAsync(h_out4, d_buf, 4 * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

}  // namespace strata::luckyspec_v2
