"""HBM-Optimal Window-Utility MoE Pruning (Mode 5) and MoE-Spec / Ablation Baselines.

Implements the exact mathematical algorithm of `resident_plan_kernel` (mode 5/6/7/8) in
`basalt-exsplit/src/models/qwen4exp/kernels/verify_kernels.cu` in pure NumPy/PyTorch,
along with a lightweight HuggingFace/vLLM/SGLang MoE router hook.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class WindowPruneConfig:
    """Configuration for verification-window MoE expert pruning.

    Modes match `resident_plan_kernel` in `verify_kernels.cu`:
        0: Off (100% exact lossless).
        5: HBM-Optimal Aggregate Window Utility U(e) >= w_min + Core-Anchored Free Reuse + L1 Renorm.
        6: MoE-Spec (arXiv:2602.16052) fair baseline — global top-B distinct experts by U(e), no k_min floor.
        7: Ablation — Mode 5 without L1 weight renormalization.
        8: Ablation — Mode 5 without Core-Anchored Free Reuse (core top-k_min + U(e) >= w_min only).
        10: SurvMass-Knapsack — survival-weighted mass-target water-filling + U-depth + anti-starvation + free-reuse closure.
    """

    mode: int = 0
    k_min: int = 4
    w_min: float = 0.16
    protect_head: int = 2
    protect_tail: int = 2
    budget_b: int = 0  # used by mode == 6 (MoE-Spec) and optional cap in mode == 10
    theta_mid: float = 0.78
    theta_edge: float = 0.92
    tau_anchor: float = 0.65
    tau_min: float = 0.24
    surv_eta: float = 0.50
    surv_beta: float = 0.70
    anchor_exact: bool = False
    # CoPrune+ (Generalized Theorem 1 Lagrangian — zero training):
    # pos_decay=1.0, k_anchor=0, w_ref_t=0, qsa_boost=0, res_cost=1.0 recovers exact original Mode 5!
    pos_decay: float = 1.0      # geometric position discount lambda in (0, 1] for U_lambda(e)
    k_anchor: int = 0           # explicit core floor for anchor t=0 (e.g. K for exact anchor); 0 = use k_min
    k_tail: int = 0             # minimum decaying core floor for speculative tail t>=1; 0 = uniform k_min
    w_ref_t: int = 0            # if > 0, scale w_min(T) = w_min * sum_{t<T} lambda^t / sum_{t<w_ref_t} lambda^t
    qsa_boost: int = 0          # extra core floor on QSA layers ((layer_idx + 1) % qsa_period == 0)
    qsa_period: int = 4
    res_cost: float = 1.0       # heterogeneous fetch cost c(e) for VRAM-resident experts (0.0 = free in offload)


def compute_survival_weights(
    T: int,
    draft_confs: np.ndarray | list[float] | None = None,
    default_rho: float = 0.80,
    eta: float = 0.50,
    tree_reach: np.ndarray | list[float] | None = None,
    anc_mask: np.ndarray | list[int] | None = None,
    surv_floor: float = 0.35,
) -> np.ndarray:
    """Compute normalized causal survival prefix weights with anti-starvation floor for chains or trees.

    For a linear chain (anc_mask=None): lambda(t) = pi(t) + eta * sum_{s > t} pi(s).
    For an LLR speculative tree (anc_mask!=None, bit u set in anc_mask[v] iff u is ancestor/self of v):
        lambda(u) = pi(u) + eta * sum_{v != u, u in Anc(v)} pi(v).
    Returns surv_floor + (1 - surv_floor) * (lambda(u) / lambda(0)), matching C++/CUDA verify_kernels.cu & forward.cpp.
    """
    if T <= 0:
        return np.zeros(0, dtype=np.float64)
    if tree_reach is not None:
        pi = np.array([float(np.clip(tree_reach[u], 0.001, 1.0)) for u in range(T)], dtype=np.float64)
    else:
        pi = np.ones(T, dtype=np.float64)
        for t in range(1, T):
            if draft_confs is not None and (t - 1) < len(draft_confs) and draft_confs[t - 1] > 0.0:
                c = float(np.clip(draft_confs[t - 1], 0.05, 1.0))
            else:
                c = float(np.clip(default_rho, 0.05, 1.0))
            pi[t] = pi[t - 1] * c
    lam = np.zeros(T, dtype=np.float64)
    if anc_mask is not None:
        for u in range(T):
            desc = 0.0
            for v in range(T):
                if v != u and ((int(anc_mask[v]) >> u) & 1):
                    desc += float(pi[v])
            lam[u] = pi[u] + eta * desc
    else:
        for t in range(T):
            lam[t] = pi[t] + eta * float(np.sum(pi[t + 1 :]))
    raw = lam / max(float(lam[0]), 1e-12)
    sf = float(np.clip(surv_floor, 0.0, 1.0))
    return sf + (1.0 - sf) * raw


@dataclass
class WindowPruneStats:
    """Telemetry returned from pruning one verification window at one MoE layer."""

    raw_unique: int
    kept_unique: int
    raw_entries: int
    kept_entries: int
    retained_mass_mean: float
    min_token_kept_experts: int
    starved_tokens: int  # tokens left with 0 experts (can happen in MoE-Spec mode 6)
    free_reused_entries: int  # tail entries rescued for free via core_freq >= 1


def coupon_collector_expected_unique(
    n_experts: int,
    top_k: int,
    window_t: int,
    expert_probs: np.ndarray | None = None,
) -> float:
    """Proposition 1: Expected distinct experts |U(T)| activated across a window of T tokens.

    Args:
        n_experts: Total routed experts E in the layer (e.g., 512 for Qwen3.8-125B).
        top_k: Experts activated per token k (e.g., 10).
        window_t: Verification window size T.
        expert_probs: Optional per-expert marginal activation probabilities q_e summing to k
            (each in [0, 1]). If None, uses uniform q_e = k / E.
    """
    if window_t <= 0 or n_experts <= 0 or top_k <= 0:
        return 0.0
    if expert_probs is None:
        q = min(1.0, float(top_k) / float(n_experts))
        return float(n_experts) * (1.0 - (1.0 - q) ** window_t)
    q_arr = np.clip(np.asarray(expert_probs, dtype=np.float64), 0.0, 1.0)
    return float(np.sum(1.0 - np.power(1.0 - q_arr, window_t)))


def prune_window_experts(
    expert_ids: np.ndarray,
    expert_weights: np.ndarray,
    cfg: WindowPruneConfig,
    layer_idx: int = 2,
    n_layers: int = 48,
    draft_confs: np.ndarray | list[float] | None = None,
    tree_reach: np.ndarray | list[float] | None = None,
    anc_mask: np.ndarray | list[int] | None = None,
    resident_mask: np.ndarray | None = None,
    batch_size: int = 1,
) -> tuple[np.ndarray, np.ndarray, WindowPruneStats]:
    """Prune routed experts across a T-token verification window (exact match to CUDA mode 5/6/7/8).

    Args:
        expert_ids: int array of shape [T, K].
        expert_weights: float array of shape [T, K] (non-negative router weights).
        cfg: WindowPruneConfig.
        layer_idx: Layer index in [0, n_layers).
        n_layers: Total layers L (for boundary protection).

    Returns:
        (kept_mask [T, K] bool, new_weights [T, K] float32, stats WindowPruneStats)
    """
    ids = np.asarray(expert_ids, dtype=np.int64)
    w = np.asarray(expert_weights, dtype=np.float64)
    if ids.ndim != 2 or w.shape != ids.shape:
        raise ValueError(f"Expected 2D [T, K] matching shapes, got ids={ids.shape}, w={w.shape}")
    T, K = ids.shape
    raw_unique = int(len(np.unique(ids)))
    raw_entries = int(T * K)

    pmode = cfg.mode
    if pmode > 0 and (
        layer_idx < cfg.protect_head or (n_layers > 0 and layer_idx >= n_layers - cfg.protect_tail)
    ):
        pmode = 0

    if pmode == 0 or K <= 1 or T <= 0:
        kept_mask = np.ones((T, K), dtype=bool)
        stats = WindowPruneStats(
            raw_unique=raw_unique,
            kept_unique=raw_unique,
            raw_entries=raw_entries,
            kept_entries=raw_entries,
            retained_mass_mean=1.0,
            min_token_kept_experts=K,
            starved_tokens=0,
            free_reused_entries=0,
        )
        return kept_mask, w.astype(np.float32), stats

    # Per-token L1 normalization and descending rank (ties broken by slot index, matching verify_kernels.cu)
    tok_sum = np.sum(w, axis=1, keepdims=True)
    wn = np.divide(w, tok_sum, out=np.zeros_like(w), where=tok_sum > 0.0)

    ranks = np.zeros((T, K), dtype=np.int64)
    for t in range(T):
        order = sorted(range(K), key=lambda j: (-w[t, j], j))
        for r, j in enumerate(order):
            ranks[t, j] = r

    # Position weights lambda_t (supports both single-stream and Batch-CoPrune B>=1)
    B = max(1, int(batch_size))
    T_stream = max(1, T // B) if (B > 1 and T % B == 0) else T
    lam_decay = float(cfg.pos_decay)
    pos_w = np.array([lam_decay ** (t % T_stream) for t in range(T)], dtype=np.float64)

    # Aggregate window utility U_lambda(e) = sum_{t,j: ids[t,j]==e} lambda_t * w_norm(t, j)
    win_util: dict[int, float] = {}
    for t in range(T):
        pt = float(pos_w[t])
        for j in range(K):
            e = int(ids[t, j])
            win_util[e] = win_util.get(e, 0.0) + pt * float(wn[t, j])

    # Window-length-scaled admission threshold w_min(T) (per-stream normalized so B>=1 stays invariant)
    w_eff = float(cfg.w_min)
    if cfg.w_ref_t > 0:
        ref_mass = sum(lam_decay ** i for i in range(int(cfg.w_ref_t)))
        cur_mass = float(np.sum(pos_w)) / float(B)
        if ref_mass > 1e-12:
            w_eff = w_eff * (cur_mass / ref_mass)

    res_arr = np.asarray(resident_mask, dtype=bool) if resident_mask is not None else None
    is_qsa = (cfg.qsa_boost > 0 and cfg.qsa_period > 0 and ((layer_idx + 1) % cfg.qsa_period == 0))
    qsa_add = int(cfg.qsa_boost) if is_qsa else 0

    kept_mask = np.zeros((T, K), dtype=bool)
    free_reused = 0

    if pmode == 6:
        # Mode 6: MoE-Spec (arXiv:2602.16052) global top-B by U(e), ties broken by lower expert id
        B = max(1, int(cfg.budget_b))
        ranked_experts = sorted(win_util.keys(), key=lambda e: (-win_util[e], e))
        admitted = set(ranked_experts[:B])
        for t in range(T):
            for j in range(K):
                if int(ids[t, j]) in admitted:
                    kept_mask[t, j] = True
    elif pmode == 10:
        # Mode 10: SurvMass-Knapsack (exact mirror of resident_plan_kernel & window_prune_kernel pmode == 10)
        if T <= 1:
            kept_mask[:, :] = True
        else:
            lam = compute_survival_weights(
                T, draft_confs=draft_confs, eta=cfg.surv_eta, tree_reach=tree_reach, anc_mask=anc_mask
            )
            lam_tot = float(np.sum(lam))
            u_surv: dict[int, float] = {}
            for t in range(T):
                lt = float(lam[t])
                for j in range(K):
                    e = int(ids[t, j])
                    u_surv[e] = u_surv.get(e, 0.0) + lt * float(wn[t, j])
            ranked = sorted(u_surv.keys(), key=lambda e: (-u_surv[e], e))
            d_tail = (n_layers - 1 - layer_idx) if n_layers > 0 else 999
            d_edge = min(layer_idx, d_tail)
            edge_w = 1.0 / (1.0 + 0.35 * float(d_edge))
            theta_l = cfg.theta_mid + (cfg.theta_edge - cfg.theta_mid) * edge_w
            target = theta_l * lam_tot
            admitted: set[int] = set()
            acc = 0.0
            for e in ranked:
                admitted.add(e)
                acc += u_surv[e]
                if acc >= target or (cfg.budget_b > 0 and len(admitted) >= cfg.budget_b):
                    break
            if cfg.anchor_exact:
                for j in range(K):
                    admitted.add(int(ids[0, j]))
            # O(1) parallel per-token survival-modulated core floor (mirrors CUDA verify_kernels.cu & moe_ffn.cu)
            k_hi = max(1, min(K - 1, int(cfg.tau_anchor * K + 0.5)))
            k_lo = max(1, min(k_hi, int(cfg.tau_min * K + 0.5)))
            for t in range(T):
                k_floor = k_lo + int((k_hi - k_lo) * float(lam[t]) + 0.5)
                for j in range(K):
                    if int(ranks[t, j]) < k_floor:
                        admitted.add(int(ids[t, j]))
            # Free-reuse closure over admitted set
            for t in range(T):
                for j in range(K):
                    if int(ids[t, j]) in admitted:
                        kept_mask[t, j] = True
    else:
        base_k = max(1, min(int(cfg.k_min) + qsa_add, K))
        k_anchor = max(1, min(int(cfg.k_anchor), K)) if cfg.k_anchor > 0 else base_k
        k_tail = max(1, min(int(cfg.k_tail), base_k)) if cfg.k_tail > 0 else base_k
        core_mask = np.zeros((T, K), dtype=bool)
        for t in range(T):
            pos = t % T_stream
            if pos == 0:
                kt = k_anchor
            elif cfg.k_tail > 0:
                kt = max(k_tail, base_k - ((pos - 1) // 2))
            else:
                kt = base_k
            kt = max(1, min(kt, K))
            core_mask[t, :] = ranks[t, :] < kt
        core_experts = {int(ids[t, j]) for t in range(T) for j in range(K) if core_mask[t, j]}

        for t in range(T):
            for j in range(K):
                e = int(ids[t, j])
                c_e = float(cfg.res_cost) if (res_arr is not None and 0 <= e < res_arr.shape[0] and bool(res_arr[e])) else 1.0
                thresh_e = w_eff * c_e
                if core_mask[t, j]:
                    kept_mask[t, j] = True
                elif pmode == 8:
                    # Ablation: Mode-5 without Core-Anchored Free Reuse
                    if win_util[e] >= thresh_e:
                        kept_mask[t, j] = True
                else:
                    # Mode 5 / CoPrune+ (and Mode 7 w/o L1 renorm): Core-Anchored Free Reuse + U_lambda(e) >= w_min(T) * c(e)
                    in_core = e in core_experts
                    if in_core or win_util[e] >= thresh_e:
                        kept_mask[t, j] = True
                        if in_core and win_util[e] < thresh_e:
                            free_reused += 1

    # Weight update: L1 mass-preserving renormalization (except ablation Mode 7)
    new_w = np.zeros((T, K), dtype=np.float64)
    kept_sum = np.sum(np.where(kept_mask, w, 0.0), axis=1, keepdims=True)
    if pmode == 7:
        new_w = np.where(kept_mask, w, 0.0)
    else:
        scale = np.divide(tok_sum, kept_sum, out=np.zeros_like(tok_sum), where=kept_sum > 0.0)
        new_w = np.where(kept_mask, w * scale, 0.0)

    kept_ids = ids[kept_mask]
    kept_unique = int(len(np.unique(kept_ids))) if kept_ids.size > 0 else 0
    kept_entries = int(np.sum(kept_mask))
    kept_per_tok = np.sum(kept_mask, axis=1)
    retained_mass = np.sum(np.where(kept_mask, wn, 0.0), axis=1)

    stats = WindowPruneStats(
        raw_unique=raw_unique,
        kept_unique=kept_unique,
        raw_entries=raw_entries,
        kept_entries=kept_entries,
        retained_mass_mean=float(np.mean(retained_mass)) if T > 0 else 1.0,
        min_token_kept_experts=int(np.min(kept_per_tok)) if T > 0 else 0,
        starved_tokens=int(np.sum(kept_per_tok == 0)),
        free_reused_entries=free_reused,
    )
    return kept_mask, new_w.astype(np.float32), stats


@dataclass
class _LayerTelemetry:
    calls: int = 0
    raw_unique_sum: int = 0
    kept_unique_sum: int = 0
    raw_entries_sum: int = 0
    kept_entries_sum: int = 0
    retained_mass_sum: float = 0.0
    starved_tokens_sum: int = 0
    free_reused_sum: int = 0


class MoEWindowPruningPatcher:
    """Zero-training PyTorch / HuggingFace / vLLM MoE router hook for Mode-5 & MoE-Spec.

    Wraps an MoE model's per-layer gating/routing outputs during decode verification windows
    (when `1 < T <= max_verify_window`), pruning tail experts in-place and skipping their
    weight fetches in expert dispatch.
    """

    def __init__(
        self,
        cfg: WindowPruneConfig,
        n_layers: int,
        max_verify_window: int = 32,
    ) -> None:
        self.cfg = cfg
        self.n_layers = n_layers
        self.max_verify_window = max_verify_window
        self.telemetry: dict[int, _LayerTelemetry] = field(default_factory=dict)
        self.telemetry = {}
        self._handles: list[Any] = []

    def reset_telemetry(self) -> None:
        self.telemetry.clear()

    def prune_torch_routing(
        self,
        topk_ids: Any,
        topk_weights: Any,
        layer_idx: int,
    ) -> tuple[Any, Any, WindowPruneStats]:
        """Prune PyTorch `[T, K]` router `(topk_ids, topk_weights)` tensors in-place-compatible form."""
        import torch

        T = int(topk_ids.shape[0])
        if T <= 1 or T > self.max_verify_window:
            K = int(topk_ids.shape[1])
            u = int(torch.unique(topk_ids).numel()) if T > 0 else 0
            return topk_ids, topk_weights, WindowPruneStats(u, u, T * K, T * K, 1.0, K, 0, 0)

        ids_np = topk_ids.detach().cpu().numpy()
        w_np = topk_weights.detach().float().cpu().numpy()
        kept_mask, new_w, stats = prune_window_experts(
            ids_np, w_np, self.cfg, layer_idx=layer_idx, n_layers=self.n_layers
        )
        t_rec = self.telemetry.setdefault(layer_idx, _LayerTelemetry())
        t_rec.calls += 1
        t_rec.raw_unique_sum += stats.raw_unique
        t_rec.kept_unique_sum += stats.kept_unique
        t_rec.raw_entries_sum += stats.raw_entries
        t_rec.kept_entries_sum += stats.kept_entries
        t_rec.retained_mass_sum += stats.retained_mass_mean
        t_rec.starved_tokens_sum += stats.starved_tokens
        t_rec.free_reused_sum += stats.free_reused_entries

        new_w_t = torch.from_numpy(new_w).to(device=topk_weights.device, dtype=topk_weights.dtype)
        return topk_ids, new_w_t, stats

    def summary(self) -> dict[str, Any]:
        """Aggregate per-layer unique-expert reduction & retention statistics."""
        if not self.telemetry:
            return {"layers": 0}
        per_layer = {}
        ru_list, ku_list, rm_list = [], [], []
        starved = 0
        free_reused = 0
        for l_idx in sorted(self.telemetry.keys()):
            rec = self.telemetry[l_idx]
            c = max(1, rec.calls)
            ru = rec.raw_unique_sum / c
            ku = rec.kept_unique_sum / c
            rm = rec.retained_mass_sum / c
            ru_list.append(ru)
            ku_list.append(ku)
            rm_list.append(rm)
            starved += rec.starved_tokens_sum
            free_reused += rec.free_reused_sum
            per_layer[l_idx] = {
                "raw_unique": round(ru, 2),
                "kept_unique": round(ku, 2),
                "kept_ratio": round(ku / max(ru, 1e-9), 4),
                "retained_mass": round(rm, 4),
                "calls": rec.calls,
            }
        avg_ru = float(np.mean(ru_list))
        avg_ku = float(np.mean(ku_list))
        return {
            "layers": len(per_layer),
            "avg_raw_unique": round(avg_ru, 2),
            "avg_kept_unique": round(avg_ku, 2),
            "kept_unique_pct": round(100.0 * avg_ku / max(avg_ru, 1e-9), 2),
            "avg_retained_mass": round(float(np.mean(rm_list)), 4),
            "starved_tokens": starved,
            "free_reused_entries": free_reused,
            "per_layer": per_layer,
        }

    def attach_router_callback(
        self,
        modules: list[Any],
        hook_factory: Callable[[int], Callable[..., Any]],
    ) -> None:
        """Attach custom forward hooks to MoE router modules and track handles for cleanup."""
        for idx, mod in enumerate(modules):
            self._handles.append(mod.register_forward_hook(hook_factory(idx)))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
