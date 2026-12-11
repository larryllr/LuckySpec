"""CoSpec-MoE: Training-Free Window-Optimal MoE Pruning (CoPrune) & DriftGuard Verification.

Cross-engine reference implementation matching our Blackwell SM120 CUDA kernels in
`basalt-exsplit` (Qwen3.8-125B / Qwen3.5-35B-A3B) and ready to drop into HuggingFace,
vLLM, or SGLang verification loops (Qwen3-30B-A3B, Qwen3.5-35B-A3B, etc.).
"""
from __future__ import annotations

from .drift_guard import (
    DriftGuardConfig,
    DriftGuardState,
    DriftGuardVerifier,
    FSDVerifier,
    JuDiVerifier,
    build_red_zone_mask,
    is_red_token_text,
)
from .window_pruner import (
    MoEWindowPruningPatcher,
    WindowPruneConfig,
    WindowPruneStats,
    coupon_collector_expected_unique,
    prune_window_experts,
)

_COSPEC_PRUNE = (
    WindowPruneConfig(mode=5, k_min=4, w_min=0.16, protect_head=2, protect_tail=2),
    DriftGuardConfig(enabled=False),
)
_COSPEC_FULL_D30 = (
    WindowPruneConfig(mode=5, k_min=3, w_min=0.19, protect_head=1, protect_tail=1),
    DriftGuardConfig(
        enabled=True,
        redzone=True,
        sharp=0.95,
        alpha=0.14,
        min_p=0.04,
        max_rank=6,
        max_consec=2,
        d_max=3.00,
        gamma=0.82,
    ),
)
_COSPEC_FULL_D55 = (
    WindowPruneConfig(mode=5, k_min=2, w_min=0.22, protect_head=1, protect_tail=1),
    DriftGuardConfig(
        enabled=True,
        redzone=True,
        sharp=0.98,
        alpha=0.06,
        min_p=0.015,
        max_rank=12,
        max_consec=3,
        d_max=5.50,
        gamma=0.85,
    ),
)
_LUCKSPEC_PRUNE_V2 = (
    WindowPruneConfig(
        mode=5,
        k_min=2,
        w_min=0.22,
        protect_head=2,
        protect_tail=2,
        pos_decay=0.75,
        k_anchor=8,
        k_tail=1,
        w_ref_t=5,
        qsa_boost=1,
    ),
    DriftGuardConfig(enabled=False),
)
_LUCKSPEC_FULL_V2 = (
    WindowPruneConfig(
        mode=5,
        k_min=2,
        w_min=0.26,
        protect_head=2,
        protect_tail=2,
        pos_decay=0.75,
        k_anchor=6,
        k_tail=1,
        w_ref_t=5,
        qsa_boost=1,
    ),
    DriftGuardConfig(
        enabled=True,
        redzone=True,
        context_shield=True,
        sharp=0.95,
        alpha=0.14,
        min_p=0.04,
        max_rank=6,
        max_consec=2,
        d_max=3.00,
        gamma=0.82,
    ),
)
_LUCKSPEC_COST_V2 = (
    WindowPruneConfig(
        mode=5,
        k_min=2,
        w_min=0.26,
        protect_head=1,
        protect_tail=1,
        pos_decay=0.75,
        k_anchor=4,
        k_tail=1,
        w_ref_t=5,
        qsa_boost=1,
        res_cost=0.0,
    ),
    DriftGuardConfig(enabled=False),
)
_LUCKSPEC_BATCH_V2 = (
    WindowPruneConfig(
        mode=5,
        k_min=2,
        w_min=0.30,
        protect_head=2,
        protect_tail=2,
        pos_decay=0.75,
        k_anchor=5,
        k_tail=1,
        w_ref_t=0,
        qsa_boost=1,
    ),
    DriftGuardConfig(enabled=False),
)

PRESETS: dict[str, tuple[WindowPruneConfig, DriftGuardConfig]] = {
    # Canonical LuckySpec (Paper 1) operating modes
    "lossless": (WindowPruneConfig(mode=0), DriftGuardConfig(enabled=False)),
    "luckyspec_prune": _COSPEC_PRUNE,
    "luckyspec_full": _COSPEC_FULL_D30,
    "luckyspec_full_d55": _COSPEC_FULL_D55,
    "luckyspec_prune_v2": _LUCKSPEC_PRUNE_V2,
    "luckyspec_full_v2": _LUCKSPEC_FULL_V2,
    "luckyspec_cost_v2": _LUCKSPEC_COST_V2,
    "luckyspec_batch_v2": _LUCKSPEC_BATCH_V2,
    # Backward-compatible CLI/eval aliases
    "cospec_prune": _COSPEC_PRUNE,
    "cospec_full": _COSPEC_FULL_D30,
    "cospec_full_d55": _COSPEC_FULL_D55,
    "safe": _COSPEC_PRUNE,
    "balanced": _COSPEC_FULL_D30,
    "turbo": _COSPEC_FULL_D55,
}

__all__ = [
    "PRESETS",
    "WindowPruneConfig",
    "WindowPruneStats",
    "coupon_collector_expected_unique",
    "prune_window_experts",
    "MoEWindowPruningPatcher",
    "DriftGuardConfig",
    "DriftGuardState",
    "DriftGuardVerifier",
    "JuDiVerifier",
    "FSDVerifier",
    "is_red_token_text",
    "build_red_zone_mask",
]
