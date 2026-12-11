"""DriftGuard: Bidirectional Red-Zone Shield + O(1) Leaky-Integrator KL-Ledger Brake.

Bit-faithful Python counterpart of `qfn_decode.cpp` (`is_red_token_text`, `red_zone_mask`,
`accept_drafts`) plus controlled fair baselines for JuDi (arXiv:2601.04766) and FSD
(arXiv:2502.20704) for cross-engine evaluation in PyTorch / vLLM / SGLang.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

_RED_ASCII_OPS = frozenset("+-*/=<>!%^&|~()[]{}:\\'\"`#$@")
_RED_ASCII_KEYWORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "false",
        "true",
        "null",
        "nil",
        "nan",
        "inf",
        "neither",
        "nor",
        "without",
        "except",
        "unless",
        "if",
        "elif",
        "else",
        "for",
        "while",
        "return",
        "def",
        "class",
        "break",
        "continue",
        "pass",
        "yield",
        "raise",
        "assert",
    }
)
_RED_ASCII_QUANTIFIERS = frozenset(
    {
        "half", "twice", "double", "triple", "quarter", "total", "sum",
        "difference", "product", "ratio", "percent", "more", "less", "fewer",
        "remaining", "left", "each", "every", "per", "times", "divided",
        "multiplied", "plus", "minus", "equals", "altogether", "combined", "average",
    }
)
_RED_CJK_CHARS = (
    "０", "１", "２", "３", "４", "５", "６", "７", "８", "９",
    "不", "没", "非", "无", "否", "未", "别", "勿",
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千", "万", "亿",
)


def is_red_token_text(token_bytes: bytes | str, include_quantifiers: bool = False) -> bool:
    """Deterministic Red-Zone classifier matching `is_red_token_text` in `qfn_decode.cpp`."""
    if isinstance(token_bytes, bytes):
        raw = token_bytes
        text = token_bytes.decode("utf-8", errors="ignore")
    else:
        text = token_bytes
        raw = token_bytes.encode("utf-8", errors="ignore")

    if not raw:
        return True
    lead_sp = 0
    for b in raw:
        if b == 0x20:
            lead_sp += 1
        else:
            break
    if lead_sp >= 2:
        return True
    for b in raw:
        if b < 0x20 or b == 0x7F:
            return True
        if 0x30 <= b <= 0x39:  # ASCII digits 0-9
            return True
        if chr(b) in _RED_ASCII_OPS:
            return True

    core = text[1:] if text.startswith(" ") else text
    if core and len(core) <= 12 and core.isascii() and core.isalpha():
        low = core.lower()
        if low in _RED_ASCII_KEYWORDS or (include_quantifiers and low in _RED_ASCII_QUANTIFIERS):
            return True

    for ch in _RED_CJK_CHARS:
        if ch in text:
            return True
    return False


def build_red_zone_mask(
    vocab_tokens: Sequence[bytes | str],
    special_ids: Sequence[int] = (),
    special_from: int | None = None,
    include_quantifiers: bool = False,
) -> np.ndarray:
    """Build bool[n_vocab] Red-Zone shield mask from decoded vocabulary entries."""
    n_vocab = len(vocab_tokens)
    mask = np.zeros(n_vocab, dtype=bool)
    for tid in range(n_vocab):
        if special_from is not None and tid >= special_from:
            mask[tid] = True
        elif is_red_token_text(vocab_tokens[tid], include_quantifiers=include_quantifiers):
            mask[tid] = True
    for sid in special_ids:
        if 0 <= sid < n_vocab:
            mask[sid] = True
    return mask


@dataclass(frozen=True)
class DriftGuardConfig:
    """Five-gate DriftGuard configuration (mirrors `QfnRequest::DriftGuardCfg`)."""

    enabled: bool = False
    redzone: bool = True
    sharp: float = 0.95
    alpha: float = 0.14
    min_p: float = 0.04
    max_rank: int = 6
    max_consec: int = 2
    d_max: float = 3.00
    gamma: float = 0.82
    # DriftGuard+ (zero-training context shield + PivotTrunc anchor rescue):
    context_shield: bool = False  # block relaxation inside active equation/boxed/math spans
    pivot_margin: float = 0.0     # if > 0, truncate exact-match Red-Zone tokens at a>=1 with margin < pivot_margin


@dataclass
class DriftGuardState:
    """O(1)-memory streaming verification state across an entire generation."""

    ledger: float = 0.0
    max_ledger: float = 0.0
    consec_relaxed: int = 0
    in_tool_call: bool = False
    in_math_span: bool = False
    total_accepted: int = 0
    strict_accepted: int = 0
    relaxed_accepted: int = 0
    blk_redzone: int = 0
    blk_sharp: int = 0
    blk_prob: int = 0
    blk_consec: int = 0
    blk_ledger: int = 0
    pivot_truncs: int = 0
    sum_surprisal: float = 0.0

    def reset(self) -> None:
        self.ledger = 0.0
        self.max_ledger = 0.0
        self.consec_relaxed = 0
        self.in_tool_call = False
        self.in_math_span = False
        self.total_accepted = 0
        self.strict_accepted = 0
        self.relaxed_accepted = 0
        self.blk_redzone = 0
        self.blk_sharp = 0
        self.blk_prob = 0
        self.blk_consec = 0
        self.blk_ledger = 0
        self.pivot_truncs = 0
        self.sum_surprisal = 0.0


def _softmax_and_rank(logits_row: np.ndarray, draft_id: int, target_id: int) -> tuple[float, float, int]:
    """Compute (p_draft, p_target, rank_draft) matching `drift_probe_logits_kernel`."""
    row = np.asarray(logits_row, dtype=np.float64)
    l_max = float(np.max(row))
    l_q = float(row[draft_id])
    l_p = float(row[target_id])
    cut = l_max - 30.0
    shifted = row - l_max
    z = float(np.sum(np.where(row > cut, np.exp(np.clip(shifted, -80.0, 0.0)), 0.0)))
    p_d = math.exp(l_q - l_max) / z if (l_q > cut and z > 0.0) else 0.0
    p_y = math.exp(l_p - l_max) / z if (l_p > cut and z > 0.0) else 0.0
    higher = np.sum(row > l_q)
    ties_before = np.sum(row[:draft_id] == l_q)
    rank_d = int(higher + ties_before)
    return p_d, p_y, rank_d


class DriftGuardVerifier:
    """Five-gate DriftGuard verifier with provable Proposition 2 & Theorem 2 guarantees."""

    def __init__(
        self,
        cfg: DriftGuardConfig,
        red_zone_mask: np.ndarray,
        special_ids: Sequence[int] = (),
        tool_call_open: int = -1,
        tool_call_close: int = -1,
        math_enter_ids: Sequence[int] = (),
        math_exit_ids: Sequence[int] = (),
    ) -> None:
        self.cfg = cfg
        self.red_zone_mask = np.asarray(red_zone_mask, dtype=bool)
        self.special_ids = frozenset(int(x) for x in special_ids)
        self.tool_call_open = int(tool_call_open)
        self.tool_call_close = int(tool_call_close)
        self.math_enter_ids = frozenset(int(x) for x in math_enter_ids)
        self.math_exit_ids = frozenset(int(x) for x in math_exit_ids)
        self.n_vocab = int(self.red_zone_mask.shape[0])
        self.state = DriftGuardState()

    def _is_red(self, tok: int) -> bool:
        if tok < 0 or tok >= self.n_vocab or tok in self.special_ids:
            return True
        return self.cfg.redzone and bool(self.red_zone_mask[tok])

    def verify_window(
        self,
        draft_tokens: Sequence[int],
        target_picks: Sequence[int],
        target_logits: np.ndarray | None = None,
        probe_triples: Sequence[tuple[float, float, int]] | None = None,
        row_margins: Sequence[float] | None = None,
    ) -> tuple[int, list[int]]:
        """Verify `len(draft_tokens)` drafts against `target_picks` (length >= len(draft_tokens) + 1).

        Returns:
            (num_drafts_accepted `a`, emitted_tokens of length `a + 1` ending with bonus pick `target_picks[a]`).
        """
        n_drafts = len(draft_tokens)
        out = list(target_picks[: n_drafts + 1])
        st = self.state
        cfg = self.cfg

        def _row_margin(idx: int) -> float:
            if row_margins is not None:
                return float(row_margins[idx])
            if target_logits is not None:
                row = np.asarray(target_logits[idx], dtype=np.float64)
                if row.size >= 2:
                    top2 = np.partition(row, -2)[-2:]
                    return float(top2[1] - top2[0])
            return float("inf")

        if not cfg.enabled:
            a = 0
            piv_trunc = False
            while a < n_drafts:
                if cfg.pivot_margin > 0.0 and a >= 1 and self._is_red(int(out[a])):
                    if _row_margin(a) < cfg.pivot_margin:
                        st.pivot_truncs += 1
                        piv_trunc = True
                        break
                if int(draft_tokens[a]) != int(out[a]):
                    break
                a += 1
            if not piv_trunc and cfg.pivot_margin > 0.0 and a >= 1 and self._is_red(int(out[a])):
                if _row_margin(a) < cfg.pivot_margin:
                    st.pivot_truncs += 1
                    piv_trunc = True
            n_emit = a if piv_trunc else (a + 1)
            st.strict_accepted += n_emit
            st.total_accepted += n_emit
            return (a - 1 if piv_trunc else a), out[:n_emit]

        call = st.in_tool_call
        math_lock = st.in_math_span
        a = 0
        piv_trunc = False
        while a < n_drafts:
            d = int(draft_tokens[a])
            y = int(out[a])
            if cfg.pivot_margin > 0.0 and a >= 1 and self._is_red(y):
                if _row_margin(a) < cfg.pivot_margin:
                    # Truncate BEFORE emitting pruned row `a` so `out[a-1]` becomes exact full-k t=0 next step!
                    st.pivot_truncs += 1
                    piv_trunc = True
                    break
            if d == y:
                st.consec_relaxed = 0
                st.ledger *= cfg.gamma
                st.strict_accepted += 1
            else:
                # Gate 1: Bidirectional Red-Zone + Structural-Context Shield (checked BEFORE logit probe!)
                if call or (cfg.context_shield and math_lock) or self._is_red(d) or self._is_red(y):
                    st.blk_redzone += 1
                    break
                if probe_triples is not None:
                    p_d, p_y, rank_d = probe_triples[a]
                elif target_logits is not None:
                    p_d, p_y, rank_d = _softmax_and_rank(target_logits[a], d, y)
                else:
                    raise ValueError("Either target_logits or probe_triples must be provided")

                # Gate 2: Target Sharpness Guard
                if p_y >= cfg.sharp:
                    st.blk_sharp += 1
                    break
                # Gate 3: Support Rank + Relative Ratio + Absolute Probability Floor
                if rank_d > cfg.max_rank or p_d < cfg.min_p or p_d < cfg.alpha * p_y:
                    st.blk_prob += 1
                    break
                # Gate 4: Hard Anchor Consecutive Spacing
                if st.consec_relaxed >= cfg.max_consec:
                    st.blk_consec += 1
                    break
                # Gate 5: O(1) Leaky-Integrator KL-Ledger Brake
                kl = max(0.0, math.log(max(p_y, 1e-6) / max(p_d, 1e-6)))
                next_l = st.ledger * cfg.gamma + kl
                if next_l > cfg.d_max:
                    st.blk_ledger += 1
                    break

                out[a] = d
                st.ledger = next_l
                st.sum_surprisal += kl
                if st.ledger > st.max_ledger:
                    st.max_ledger = st.ledger
                st.consec_relaxed += 1
                st.relaxed_accepted += 1

            emitted = int(out[a])
            if emitted == self.tool_call_open:
                call = True
            elif emitted == self.tool_call_close:
                call = False
            if cfg.context_shield:
                if emitted in self.math_enter_ids:
                    math_lock = True
                elif emitted in self.math_exit_ids:
                    math_lock = False
            a += 1

        if not piv_trunc and cfg.pivot_margin > 0.0 and a >= 1 and self._is_red(int(out[a])):
            if _row_margin(a) < cfg.pivot_margin:
                st.pivot_truncs += 1
                piv_trunc = True

        # Final bonus token out[a] (unless PivotTrunc deferred row a to next step's exact t=0) is a hard anchor
        st.consec_relaxed = 0
        st.ledger *= cfg.gamma
        n_emit = a if piv_trunc else (a + 1)
        if not piv_trunc:
            st.strict_accepted += 1
        st.total_accepted += n_emit
        for tok in out[:n_emit]:
            if tok == self.tool_call_open:
                st.in_tool_call = True
            elif tok == self.tool_call_close:
                st.in_tool_call = False
            if cfg.context_shield:
                if tok in self.math_enter_ids:
                    st.in_math_span = True
                elif tok in self.math_exit_ids:
                    st.in_math_span = False
        return (a - 1 if piv_trunc else a), out[:n_emit]


class JuDiVerifier:
    """Fair Baseline: JuDi (arXiv:2601.04766) — training-free stepwise KL threshold only."""

    def __init__(self, kl_threshold: float = 2.0, special_ids: Sequence[int] = ()) -> None:
        self.kl_threshold = float(kl_threshold)
        self.special_ids = frozenset(int(x) for x in special_ids)
        self.relaxed_accepted = 0
        self.total_accepted = 0

    def verify_window(
        self,
        draft_tokens: Sequence[int],
        target_picks: Sequence[int],
        target_logits: np.ndarray,
    ) -> tuple[int, list[int]]:
        n_drafts = len(draft_tokens)
        out = list(target_picks[: n_drafts + 1])
        a = 0
        while a < n_drafts:
            d = int(draft_tokens[a])
            y = int(out[a])
            if d != y:
                if d in self.special_ids or y in self.special_ids:
                    break
                p_d, p_y, _ = _softmax_and_rank(target_logits[a], d, y)
                kl = math.log(max(p_y, 1e-6) / max(p_d, 1e-6))
                if p_d <= 0.0 or kl > self.kl_threshold:
                    break
                out[a] = d
                self.relaxed_accepted += 1
            a += 1
        self.total_accepted += a + 1
        return a, out[: a + 1]


class FSDVerifier:
    """Fair Baseline: Fuzzy Speculative Decoding (arXiv:2502.20704) unshielded ratio/floor."""

    def __init__(
        self,
        alpha: float = 0.06,
        min_p: float = 0.015,
        special_ids: Sequence[int] = (),
    ) -> None:
        self.alpha = float(alpha)
        self.min_p = float(min_p)
        self.special_ids = frozenset(int(x) for x in special_ids)
        self.relaxed_accepted = 0
        self.total_accepted = 0

    def verify_window(
        self,
        draft_tokens: Sequence[int],
        target_picks: Sequence[int],
        target_logits: np.ndarray,
    ) -> tuple[int, list[int]]:
        n_drafts = len(draft_tokens)
        out = list(target_picks[: n_drafts + 1])
        a = 0
        while a < n_drafts:
            d = int(draft_tokens[a])
            y = int(out[a])
            if d != y:
                if d in self.special_ids or y in self.special_ids:
                    break
                p_d, p_y, _ = _softmax_and_rank(target_logits[a], d, y)
                if p_d < self.min_p or p_d < self.alpha * p_y:
                    break
                out[a] = d
                self.relaxed_accepted += 1
            a += 1
        self.total_accepted += a + 1
        return a, out[: a + 1]
