"""Comprehensive unit & mathematical invariant tests for CoSpec-MoE (Paper 1).

Verifies:
1. Proposition 1 (MoE Coupon-Collector Wall analytic formula vs Monte Carlo).
2. Theorem 1 (Mode-5 HBM-optimal 0-1 knapsack optimality, Core-Anchored Free Reuse
   strict Pareto dominance, L1 mass preservation, and output perturbation bound).
3. MoE-Spec (Mode 6) starvation failure mode vs Mode-5 hard core floor guarantee.
4. Proposition 2 (Bidirectional Red-Zone semantic invariance across digits, operators,
   code syntax/indentation, negations, CJK numerals/negations, special/tool tokens).
5. Theorem 2 (10,000-token stress test of O(1) Leaky-Integrator KL-Ledger bound,
   sliding-window bound, single-step bound, and amortized asymptotic drift rate).
6. Contrast with unshielded JuDi / FSD baselines on critical-token substitution.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from cospec_moe import (
    PRESETS,
    DriftGuardConfig,
    DriftGuardVerifier,
    FSDVerifier,
    JuDiVerifier,
    WindowPruneConfig,
    build_red_zone_mask,
    coupon_collector_expected_unique,
    is_red_token_text,
    prune_window_experts,
)


def test_proposition1_coupon_collector_matches_monte_carlo() -> None:
    rng = np.random.default_rng(42)
    E, K = 512, 10
    for T in (1, 4, 8, 12, 16):
        analytic = coupon_collector_expected_unique(E, K, T)
        trials = 600
        uniques = []
        for _ in range(trials):
            seen = set()
            for _t in range(T):
                picks = rng.choice(E, size=K, replace=False)
                seen.update(picks.tolist())
            uniques.append(len(seen))
        emp = float(np.mean(uniques))
        assert abs(emp - analytic) / analytic < 0.025, f"T={T}: emp={emp}, analytic={analytic}"

    # Verify steep growth from T=1 -> T=8 -> T=16 for E=512, K=10
    assert math.isclose(coupon_collector_expected_unique(512, 10, 1), 10.0, rel_tol=1e-6)
    assert coupon_collector_expected_unique(512, 10, 8) > 70.0
    assert coupon_collector_expected_unique(512, 10, 16) > 130.0


def test_theorem1_mode5_knapsack_optimality_and_l1_preservation() -> None:
    """Verify Mode-5 achieves exact 0-1 integer knapsack optimum on residual experts and preserves L1 mass."""
    rng = np.random.default_rng(123)
    for trial in range(40):
        T, K, E = 6, 8, 24
        ids = np.stack([rng.choice(E, size=K, replace=False) for _ in range(T)], axis=0)
        raw_logits = rng.normal(size=(T, K))
        w = np.exp(raw_logits)
        w = w / np.sum(w, axis=1, keepdims=True) * rng.uniform(0.5, 2.0, size=(T, 1))

        cfg = WindowPruneConfig(mode=5, k_min=2, w_min=0.22, protect_head=0, protect_tail=0)
        kept_mask, new_w, stats = prune_window_experts(ids, w, cfg, layer_idx=5, n_layers=48)

        # 1. Exact L1 mass preservation per token
        orig_sum = np.sum(w, axis=1)
        new_sum = np.sum(new_w, axis=1)
        assert np.allclose(new_sum, orig_sum, rtol=1e-5, atol=1e-5)
        assert stats.min_token_kept_experts >= 2
        assert stats.starved_tokens == 0

        # 2. Verify optimality over residual tail experts E_tail for the realized budget M_tail
        wn = w / np.sum(w, axis=1, keepdims=True)
        core_experts = set()
        for t in range(T):
            top_idx = np.argsort(-w[t])[:2]
            for j in top_idx:
                core_experts.add(int(ids[t, j]))

        tail_util: dict[int, float] = {}
        for t in range(T):
            for j in range(K):
                e = int(ids[t, j])
                if e not in core_experts:
                    tail_util[e] = tail_util.get(e, 0.0) + float(wn[t, j])

        kept_tail = {int(ids[t, j]) for t in range(T) for j in range(K) if kept_mask[t, j]} - core_experts
        m_tail = len(kept_tail)
        mode5_tail_val = sum(tail_util[e] for e in kept_tail)

        # Brute-force optimal integer knapsack for equal-cost expert budget m_tail
        all_tail = list(tail_util.keys())
        if len(all_tail) <= 14:
            best_val = max(
                (sum(tail_util[e] for e in sub) for sub in itertools.combinations(all_tail, m_tail)),
                default=0.0,
            )
            assert math.isclose(mode5_tail_val, best_val, rel_tol=1e-6, abs_tol=1e-6)

        # 3. Verify perturbation bound: ||y_hat - y||_2 <= 2 * S_t * eps_t * max_j ||f_j||_2
        feat_dim = 16
        expert_outs = rng.normal(size=(E, feat_dim))
        for t in range(T):
            y_exact = sum(w[t, j] * expert_outs[ids[t, j]] for j in range(K))
            y_prune = sum(new_w[t, j] * expert_outs[ids[t, j]] for j in range(K))
            eps_t = float(np.sum(wn[t, ~kept_mask[t]]))
            max_norm = max(float(np.linalg.norm(expert_outs[ids[t, j]])) for j in range(K))
            err = float(np.linalg.norm(y_prune - y_exact))
            assert err <= 2.0 * float(orig_sum[t]) * eps_t * max_norm + 1e-5


def test_theorem1_core_anchored_free_reuse_strictly_dominates_mode8() -> None:
    """Mode 5 retains strictly more routing mass at the EXACT same unique expert count as Mode 8."""
    # Construct a window where expert 0 is core for token 0 and tail for tokens 1..5
    ids = np.array(
        [
            [0, 1, 2, 3, 4, 5],
            [10, 11, 0, 12, 13, 14],
            [20, 21, 0, 22, 23, 24],
            [30, 31, 0, 32, 33, 34],
        ],
        dtype=np.int64,
    )
    w = np.array(
        [
            [0.50, 0.30, 0.05, 0.05, 0.05, 0.05],
            [0.50, 0.30, 0.08, 0.04, 0.04, 0.04],
            [0.50, 0.30, 0.08, 0.04, 0.04, 0.04],
            [0.50, 0.30, 0.08, 0.04, 0.04, 0.04],
        ],
        dtype=np.float32,
    )
    cfg5 = WindowPruneConfig(mode=5, k_min=2, w_min=0.90, protect_head=0, protect_tail=0)
    cfg8 = WindowPruneConfig(mode=8, k_min=2, w_min=0.90, protect_head=0, protect_tail=0)
    _, _, s5 = prune_window_experts(ids, w, cfg5)
    _, _, s8 = prune_window_experts(ids, w, cfg8)

    assert s5.kept_unique == s8.kept_unique == 8  # Zero extra HBM expert loads!
    assert s5.retained_mass_mean > s8.retained_mass_mean
    assert s5.free_reused_entries == 3  # Expert 0 rescued for free on tokens 1, 2, 3!


def test_moespec_starves_outlier_token_while_mode5_protects_floor() -> None:
    """Demonstrates MoE-Spec (Mode 6) can starve an outlier token to 0 experts; Mode 5 prevents it."""
    # Tokens 0..4 all share experts 0..5; outlier token 5 routes exclusively to experts 100..105.
    ids = np.array(
        [
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
            [100, 101, 102, 103, 104, 105],
        ],
        dtype=np.int64,
    )
    w = np.tile(np.array([0.35, 0.25, 0.15, 0.10, 0.08, 0.07], dtype=np.float32), (6, 1))
    cfg_moespec = WindowPruneConfig(mode=6, budget_b=6, protect_head=0, protect_tail=0)
    cfg_ours = WindowPruneConfig(mode=5, k_min=3, w_min=0.20, protect_head=0, protect_tail=0)

    _, w_ms, s_ms = prune_window_experts(ids, w, cfg_moespec)
    _, w_ours, s_ours = prune_window_experts(ids, w, cfg_ours)

    assert s_ms.starved_tokens == 1
    assert s_ms.min_token_kept_experts == 0
    assert float(np.sum(w_ms[5])) == 0.0  # Outlier token completely wiped out by MoE-Spec!

    assert s_ours.starved_tokens == 0
    assert s_ours.min_token_kept_experts == 3
    assert math.isclose(float(np.sum(w_ours[5])), 1.0, rel_tol=1e-5)


def test_layer_boundary_protection_and_mode0_bit_exact() -> None:
    rng = np.random.default_rng(7)
    ids = rng.integers(0, 512, size=(8, 10))
    w = rng.uniform(0.01, 1.0, size=(8, 10)).astype(np.float32)

    # Boundary layers [0, 2) and [46, 48) are untouched
    cfg = WindowPruneConfig(mode=5, k_min=2, w_min=0.50, protect_head=2, protect_tail=2)
    for layer_idx in (0, 1, 46, 47):
        mask, new_w, stats = prune_window_experts(ids, w, cfg, layer_idx=layer_idx, n_layers=48)
        assert np.all(mask)
        assert np.array_equal(new_w, w)
        assert stats.kept_unique == stats.raw_unique

    # Mode 0 is 100% lossless everywhere
    cfg0 = WindowPruneConfig(mode=0)
    mask0, new_w0, _ = prune_window_experts(ids, w, cfg0, layer_idx=20, n_layers=48)
    assert np.all(mask0)
    assert np.array_equal(new_w0, w)


def test_proposition2_bidirectional_red_zone_shield() -> None:
    vocab = [
        " the",     # 0 green
        " quickly", # 1 green
        "12",       # 2 red (digit)
        "18",       # 3 red (digit)
        " not",     # 4 red (negation)
        " very",    # 5 green
        " return",  # 6 red (python keyword)
        "    ",     # 7 red (python indent >= 2 spaces)
        " +",       # 8 red (math op)
        "不",       # 9 red (CJK negation)
        "五",       # 10 red (CJK numeral)
        "５",       # 11 red (fullwidth digit)
        "<|im_end|>", # 12 red (special/angle bracket)
        " therefore", # 13 green
    ]
    assert not is_red_token_text(" the")
    assert not is_red_token_text(" quickly")
    assert not is_red_token_text(" therefore")
    for tid in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12):
        assert is_red_token_text(vocab[tid]), f"Expected red: {vocab[tid]!r}"

    mask = build_red_zone_mask(vocab, special_ids=[12])
    cfg = DriftGuardConfig(enabled=True, redzone=True, sharp=0.99, alpha=0.01, min_p=0.001, max_rank=16, max_consec=4, d_max=10.0, gamma=0.85)
    dg = DriftGuardVerifier(cfg, mask, special_ids=[12])
    judi = JuDiVerifier(kl_threshold=2.0, special_ids=[12])
    fsd = FSDVerifier(alpha=0.05, min_p=0.01, special_ids=[12])

    # Ambiguous logit distribution where target picks "18" (0.52) and draft proposes "12" (0.40) -> low KL = 0.26!
    logits = np.full((2, len(vocab)), -20.0, dtype=np.float64)
    logits[0, 3] = math.log(0.52)
    logits[0, 2] = math.log(0.40)
    logits[0, 0] = math.log(0.08)

    # DriftGuard MUST reject 18 -> 12 (red -> red)
    a_dg, out_dg = dg.verify_window([2], [3, 0], target_logits=logits)
    assert a_dg == 0 and out_dg == [3] and dg.state.blk_redzone == 1

    # Whereas unshielded JuDi & FSD BOTH catastrophically accept 18 -> 12!
    a_judi, out_judi = judi.verify_window([2], [3, 0], target_logits=logits)
    a_fsd, out_fsd = fsd.verify_window([2], [3, 0], target_logits=logits)
    assert a_judi == 1 and out_judi[0] == 2
    assert a_fsd == 1 and out_fsd[0] == 2

    # Bidirectional check: target picks " not" (red=4) while draft proposes " very" (green=5) -> MUST block!
    logits2 = np.full((2, len(vocab)), -20.0, dtype=np.float64)
    logits2[0, 4] = math.log(0.55)
    logits2[0, 5] = math.log(0.45)
    a_bi, out_bi = dg.verify_window([5], [4, 0], target_logits=logits2)
    assert a_bi == 0 and out_bi == [4] and dg.state.blk_redzone == 2

    # Green -> Green swap (" quickly" -> " therefore") with moderate KL IS accepted cleanly!
    logits3 = np.full((2, len(vocab)), -20.0, dtype=np.float64)
    logits3[0, 1] = math.log(0.55)
    logits3[0, 13] = math.log(0.40)
    logits3[0, 0] = math.log(0.05)
    a_ok, out_ok = dg.verify_window([13], [1, 0], target_logits=logits3)
    assert a_ok == 1 and out_ok == [13, 0] and dg.state.relaxed_accepted == 1


def test_theorem2_o1_leaky_kl_ledger_10k_token_stress() -> None:
    """10,000-token adversarial stream proving Theorem 2 invariants hold at every single step."""
    vocab = [f" tok{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(64)]
    mask = build_red_zone_mask(vocab)
    assert not np.any(mask)  # all green to maximally stress the ledger brake

    cfg = PRESETS["balanced"][1]  # sharp=0.95, alpha=0.14, min_p=0.04, consec=2, d_max=3.0, gamma=0.82
    dg = DriftGuardVerifier(cfg, mask)

    rng = np.random.default_rng(2026)
    step_surprisals: list[float] = []
    n_windows = 6000  # >10,000 generated adversarial tokens
    for _ in range(n_windows):
        # Adversarial window of 6 mismatched green drafts near the alpha=0.14 threshold
        drafts = [1, 2, 3, 4, 5, 6]
        picks = [10, 11, 12, 13, 14, 15, 0]
        triples = []
        for _j in range(6):
            p_y = float(rng.uniform(0.50, 0.90))
            ratio = float(rng.uniform(0.15, 0.50))  # above alpha=0.14 so Gate 3 passes!
            p_d = max(0.05, p_y * ratio)
            triples.append((p_d, p_y, 2))
        prev_sum = dg.state.sum_surprisal
        prev_rel = dg.state.relaxed_accepted
        a, emitted = dg.verify_window(drafts, picks, probe_triples=triples)
        # Invariant 1: O(1) ledger bound holds at EVERY step
        assert dg.state.ledger <= cfg.d_max + 1e-6
        assert dg.state.max_ledger <= cfg.d_max + 1e-6
        # Invariant 2: Gate 4 consecutive spacing respected inside every window
        assert (dg.state.relaxed_accepted - prev_rel) <= cfg.max_consec
        # Track per-token surprisal sequence
        delta_s = dg.state.sum_surprisal - prev_sum
        n_rel = dg.state.relaxed_accepted - prev_rel
        for k in range(a):
            if k < n_rel:
                p_d, p_y, _ = triples[k]
                s_k = max(0.0, math.log(p_y / p_d))
                assert s_k <= math.log(1.0 / cfg.alpha) + 1e-6
                step_surprisals.append(s_k)
            else:
                step_surprisals.append(0.0)
        step_surprisals.append(0.0)  # bonus exact token
        assert math.isclose(sum(step_surprisals[-(a + 1) :]), delta_s, rel_tol=1e-5, abs_tol=1e-5)

    N = len(step_surprisals)
    assert N >= 10000
    assert dg.state.blk_ledger > 0 or dg.state.blk_consec > 0

    # Invariant 3: Amortized asymptotic drift rate bound from Theorem 2(3)
    amortized_rate = sum(step_surprisals) / N
    theorem2_bound = (1.0 - cfg.gamma) * cfg.d_max + (cfg.gamma * cfg.d_max) / N
    assert amortized_rate <= theorem2_bound + 1e-6

    # Invariant 4: Sliding-window bound over every contiguous W=8 window
    W = 8
    w_bound = (cfg.gamma ** (-(W - 1))) * cfg.d_max
    arr = np.asarray(step_surprisals, dtype=np.float64)
    win_sums = np.convolve(arr, np.ones(W), mode="valid")
    assert float(np.max(win_sums)) <= w_bound + 1e-5


def test_mode10_survmass_dominates_moespec_and_guarantees_zero_starvation() -> None:
    """Verifies Mode-10 SurvMass-Knapsack beats MoE-Spec on survival/anchor error with 0% starvation."""
    from cospec_moe.window_pruner import compute_survival_weights

    rng = np.random.default_rng(123)
    E, K, T = 512, 10, 8
    ranks = np.arange(1, E + 1, dtype=np.float64)
    base_p = 1.0 / (ranks ** 1.05)
    base_p /= base_p.sum()

    u_ms, u_m10, anc_ms, anc_m10, surv_ms, surv_m10, starv_m10 = [], [], [], [], [], [], 0
    cfg_ms = WindowPruneConfig(mode=6, budget_b=16, protect_head=0, protect_tail=0)
    cfg_m10 = WindowPruneConfig(mode=10, theta_mid=0.72, theta_edge=0.90, tau_anchor=0.60, tau_min=0.20, protect_head=0, protect_tail=0)

    for _ in range(100):
        topic = rng.choice(E, size=20, replace=False)
        p_win = base_p.copy()
        p_win[topic] += 0.35 / 20.0
        p_win /= p_win.sum()
        confs = rng.uniform(0.55, 0.90, size=T - 1)
        lam = compute_survival_weights(T, draft_confs=confs, eta=0.5)
        lam_n = lam / lam.sum()
        ids = np.zeros((T, K), dtype=np.int64)
        w = np.zeros((T, K), dtype=np.float32)
        for t in range(T):
            pt = base_p if (t > 0 and rng.random() < 0.18) else p_win
            ch = rng.choice(E, size=K, replace=False, p=pt)
            lg = rng.normal(0.0, rng.uniform(0.5, 2.0), size=K)
            wt = np.exp(lg - lg.max()); wt /= wt.sum()
            o = np.argsort(-wt)
            ids[t] = ch[o]; w[t] = wt[o].astype(np.float32)

        m_ms, _, s_ms = prune_window_experts(ids, w, cfg_ms, layer_idx=20, n_layers=48)
        m_10, w_10, s_10 = prune_window_experts(ids, w, cfg_m10, layer_idx=20, n_layers=48, draft_confs=confs)

        # Exact L1 preservation for Mode-10 on every token
        assert np.allclose(np.sum(w_10, axis=1), np.sum(w, axis=1), rtol=1e-4)
        starv_m10 += s_10.starved_tokens
        u_ms.append(s_ms.kept_unique); u_m10.append(s_10.kept_unique)
        d_ms = 1.0 - np.sum(np.where(m_ms, w, 0.0), axis=1)
        d_10 = 1.0 - np.sum(np.where(m_10, w, 0.0), axis=1)
        anc_ms.append(float(d_ms[0])); anc_m10.append(float(d_10[0]))
        surv_ms.append(float(np.sum(lam_n * d_ms))); surv_m10.append(float(np.sum(lam_n * d_10)))

    assert starv_m10 == 0
    assert np.mean(anc_m10) < 0.55 * np.mean(anc_ms)  # >45% lower anchor KV/GDN root error!
    assert np.mean(surv_m10) < np.mean(surv_ms)        # Strictly lower expected surviving error!

    # Anchor-exact override (CertDefer next-window anchor) guarantees 0.0% anchor error!
    cfg_exact = WindowPruneConfig(mode=10, theta_mid=0.65, theta_edge=0.85, tau_anchor=0.50, tau_min=0.15, anchor_exact=True, protect_head=0, protect_tail=0)
    m_ex, w_ex, _ = prune_window_experts(ids, w, cfg_exact, layer_idx=20, n_layers=48, draft_confs=confs)
    assert np.all(m_ex[0])
    assert np.allclose(w_ex[0], w[0], rtol=1e-5)


def test_tree_mode10_prioritizes_heavy_spine_over_low_reach_sibling() -> None:
    """Heavy-Child-Last DFS tree (Plan A LLR): low-reach sibling at index 1 must NOT beat heavy spine at index 2..5."""
    from cospec_moe.window_pruner import compute_survival_weights

    # DFS tree of T=6 nodes:
    #   0 (root, reach=1.0)
    #   ├── 1 (low-reach counterfactual sibling leaf, reach=0.08, no descendants)
    #   └── 2 -> 3 -> 4 -> 5 (heavy main spine, reach=[0.85, 0.72, 0.60, 0.50])
    reach = [1.0, 0.08, 0.85, 0.72, 0.60, 0.50]
    anc_mask = [
        0b000001,  # 0: {0}
        0b000011,  # 1: {0, 1}
        0b000101,  # 2: {0, 2}
        0b001101,  # 3: {0, 2, 3}
        0b011101,  # 4: {0, 2, 3, 4}
        0b111101,  # 5: {0, 2, 3, 4, 5}
    ]
    lam_raw = compute_survival_weights(6, eta=0.50, tree_reach=reach, anc_mask=anc_mask, surv_floor=0.0)
    lam = compute_survival_weights(6, eta=0.50, tree_reach=reach, anc_mask=anc_mask)
    # Raw survival: spine node 2 heavily outweighs sibling leaf 1; floored survival keeps leaf >= 0.35 (zero deep-node collapse!)
    assert lam_raw[0] == 1.0 and lam[0] == 1.0
    assert lam_raw[2] > 10.0 * lam_raw[1]
    assert lam[1] >= 0.35
    assert lam[2] > 2.0 * lam[1]
    assert lam[3] > 1.5 * lam[1]

    # Disjoint experts per node: sibling leaf 1 uses [100..107], spine node 2 uses [200..207]
    ids = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [100, 101, 102, 103, 104, 105, 106, 107],
            [200, 201, 202, 203, 204, 205, 206, 207],
            [200, 201, 210, 211, 212, 213, 214, 215],
            [200, 201, 220, 221, 222, 223, 224, 225],
            [200, 201, 230, 231, 232, 233, 234, 235],
        ],
        dtype=np.int64,
    )
    w = np.tile(np.array([0.30, 0.22, 0.14, 0.10, 0.08, 0.06, 0.05, 0.05], dtype=np.float32), (6, 1))
    cfg = WindowPruneConfig(mode=10, theta_mid=0.72, theta_edge=0.90, tau_anchor=0.60, tau_min=0.20, protect_head=0, protect_tail=0)
    mask, new_w, stats = prune_window_experts(ids, w, cfg, layer_idx=20, n_layers=40, tree_reach=reach, anc_mask=anc_mask)
    assert stats.starved_tokens == 0
    # Heavy spine node 2 must retain strictly more routing mass than low-reach sibling leaf 1!
    mass_sib1 = float(np.sum(np.where(mask[1], w[1], 0.0)))
    mass_sp2 = float(np.sum(np.where(mask[2], w[2], 0.0)))
    assert mass_sp2 > mass_sib1
    assert np.allclose(np.sum(new_w, axis=1), np.sum(w, axis=1), rtol=1e-4)


def test_canonical_presets_match_paper1_taxonomy() -> None:
    """Ensure clean LuckySpec (Paper 1) operating modes match exact configs."""
    p_loss, dg_loss = PRESETS["lossless"]
    assert p_loss.mode == 0 and not dg_loss.enabled

    p_prune, dg_prune = PRESETS["luckyspec_prune"]
    assert p_prune.mode == 5 and p_prune.k_min == 4 and not dg_prune.enabled
    assert PRESETS["safe"] == PRESETS["luckyspec_prune"] == PRESETS["cospec_prune"]

    p_full, dg_full = PRESETS["luckyspec_full"]
    assert p_full.mode == 5 and p_full.k_min == 3 and dg_full.enabled and math.isclose(dg_full.d_max, 3.0)
    assert PRESETS["balanced"] == PRESETS["luckyspec_full"] == PRESETS["cospec_full"]

    p_full55, dg_full55 = PRESETS["luckyspec_full_d55"]
    assert p_full55.mode == 5 and p_full55.k_min == 2 and dg_full55.enabled and math.isclose(dg_full55.d_max, 5.5)
    assert PRESETS["turbo"] == PRESETS["luckyspec_full_d55"] == PRESETS["cospec_full_d55"]


def test_coprune_plus_anchor_decay_cost_qsa_and_batch() -> None:
    """Verify CoPrune+ generalized Theorem 1 Lagrangian: Anchor-Decay, w_min(T), QSA boost, CoPrune-Cost, Batch-CoPrune."""
    rng = np.random.default_rng(77)
    T, K, E = 5, 8, 32
    ids = np.stack([rng.choice(E, size=K, replace=False) for _ in range(T)], axis=0)
    w = np.exp(rng.normal(size=(T, K)))
    w = (w / np.sum(w, axis=1, keepdims=True)).astype(np.float32)

    # 1. Exact anchor t=0 (k_anchor=8) + decaying tail + position discount lambda=0.75 + window-length scaling
    cfg_plus = WindowPruneConfig(
        mode=5, k_min=3, w_min=0.22, protect_head=0, protect_tail=0,
        pos_decay=0.75, k_anchor=8, k_tail=1, w_ref_t=5, qsa_boost=1, qsa_period=4,
    )
    mask_gdn, nw_gdn, st_gdn = prune_window_experts(ids, w, cfg_plus, layer_idx=6, n_layers=40)
    mask_qsa, nw_qsa, st_qsa = prune_window_experts(ids, w, cfg_plus, layer_idx=7, n_layers=40)
    # Anchor t=0 is 100% EXACT (zero pruning error on committed root token!)
    assert np.all(mask_gdn[0]) and np.allclose(nw_gdn[0], w[0], rtol=1e-5)
    assert np.all(mask_qsa[0]) and np.allclose(nw_qsa[0], w[0], rtol=1e-5)
    assert st_gdn.starved_tokens == 0 and st_qsa.starved_tokens == 0
    # QSA layer (l=7, (7+1)%4==0) retains >= experts/entries vs interior GDN layer (l=6)
    assert st_qsa.kept_entries >= st_gdn.kept_entries
    assert np.allclose(np.sum(nw_gdn, axis=1), np.sum(w, axis=1), rtol=1e-5)

    # 2. Heterogeneous-Cost CoPrune-Cost (res_cost=0.0): every VRAM-resident routed expert is admitted for FREE!
    res_mask = np.zeros(E, dtype=bool)
    res_mask[::2] = True  # even experts are VRAM-resident (0 PCIe cost), odd are offloaded (cost 1.0)
    cfg_cost = WindowPruneConfig(
        mode=5, k_min=2, w_min=0.80, protect_head=0, protect_tail=0,
        pos_decay=0.75, k_anchor=4, k_tail=1, res_cost=0.0,
    )
    m_cost, nw_cost, st_cost = prune_window_experts(ids, w, cfg_cost, layer_idx=6, n_layers=40, resident_mask=res_mask)
    assert st_cost.starved_tokens == 0
    for t in range(T):
        for j in range(K):
            if res_mask[int(ids[t, j])]:
                assert m_cost[t, j], "VRAM-resident expert with c(e)=0 must ALWAYS be admitted!"
    assert np.allclose(np.sum(nw_cost, axis=1), np.sum(w, axis=1), rtol=1e-5)

    # 3. Batch-CoPrune (B=4 streams x T=5 = 20 rows): every stream's t=0 anchor gets exact k_anchor=8!
    ids_b = np.stack([rng.choice(E, size=K, replace=False) for _ in range(20)], axis=0)
    w_b = np.exp(rng.normal(size=(20, K)))
    w_b = (w_b / np.sum(w_b, axis=1, keepdims=True)).astype(np.float32)
    m_b, nw_b, st_b = prune_window_experts(ids_b, w_b, cfg_plus, layer_idx=6, n_layers=40, batch_size=4)
    for b in range(4):
        assert np.all(m_b[b * 5]), f"Stream {b} anchor row {b*5} must be exact!"
    assert st_b.starved_tokens == 0
    assert np.allclose(np.sum(nw_b, axis=1), np.sum(w_b, axis=1), rtol=1e-5)


def test_driftguard_plus_quantifiers_context_shield_and_pivot_trunc() -> None:
    """Verify DriftGuard+ quantifier shield, equation/boxed context lock, and zero-extra-forward PivotTrunc."""
    vocab = [
        " the",       # 0 green
        " twice",     # 1 quantifier -> red when include_quantifiers=True
        " half",      # 2 quantifier -> red when include_quantifiers=True
        " quickly",   # 3 green
        " swiftly",   # 4 green
        "\\boxed{",   # 5 math enter (also red)
        "}",          # 6 math exit (also red)
        "12",         # 7 digit (red)
    ]
    assert not is_red_token_text(" twice", include_quantifiers=False)
    assert is_red_token_text(" twice", include_quantifiers=True)
    assert is_red_token_text(" half", include_quantifiers=True)
    assert not is_red_token_text(" quickly", include_quantifiers=True)

    mask = build_red_zone_mask(vocab, include_quantifiers=True)
    cfg = DriftGuardConfig(
        enabled=True, redzone=True, sharp=0.99, alpha=0.05, min_p=0.01,
        max_rank=8, max_consec=3, d_max=5.0, gamma=0.82,
        context_shield=True, pivot_margin=1.0,
    )
    dg = DriftGuardVerifier(cfg, mask, math_enter_ids=[5], math_exit_ids=[6])

    # 1. Quantifier swap (" twice" vs " half") MUST be blocked by Gate 1 BEFORE probing logits (target_logits=None!)
    a_q, out_q = dg.verify_window([2], [1, 0], target_logits=None)
    assert a_q == 0 and out_q == [1] and dg.state.blk_redzone == 1

    # 2. Structural-context math lock: once "\\boxed{" is emitted, even green->green swap is blocked without logit probe!
    a_enter, _ = dg.verify_window([5], [5, 0], target_logits=None, row_margins=[5.0, 5.0])
    assert a_enter == 1 and dg.state.in_math_span is True
    a_lock, out_lock = dg.verify_window([4], [3, 0], target_logits=None)
    assert a_lock == 0 and out_lock == [3] and dg.state.blk_redzone == 2
    # Exiting math span ("}") unlocks green->green relaxation again
    dg.verify_window([6], [6, 0], target_logits=None, row_margins=[5.0, 5.0])
    assert dg.state.in_math_span is False

    # 3. PivotTrunc: Red-Zone token ("12") at pruned row a=1 with razor-thin margin 0.4 < 1.0 stops BEFORE emitting row 1
    #    so only exact anchor out[0] ("0") is emitted, promoting row 1 to exact full-k t=0 on the next step!
    a_piv, out_piv = dg.verify_window([0, 7, 3], [0, 7, 3, 4], row_margins=[5.0, 0.4, 5.0, 5.0])
    assert a_piv == 0 and out_piv == [0] and dg.state.pivot_truncs == 1
    # High-margin Red-Zone token ("12") at a=1 with margin 3.5 >= 1.0 passes cleanly without truncation!
    a_ok, out_ok = dg.verify_window([0, 7, 3], [0, 7, 3, 4], row_margins=[5.0, 3.5, 5.0, 5.0])
    assert a_ok == 3 and out_ok == [0, 7, 3, 4] and dg.state.pivot_truncs == 1




