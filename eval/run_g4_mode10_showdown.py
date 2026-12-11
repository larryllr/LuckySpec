#!/usr/bin/env python3
"""Option 3 Showdown Evaluator on Blackwell G4: Mode-10 (SurvMass-Knapsack) + CertDefer vs. MoE-Spec.

Uses the exact same `BasaltClient` + `run_benchmark_slice` harness as Paper 1 v1 (`run_g4_full_125b.py`),
with extended `CertDefer` engine-log parsing and crash-safe per-problem JSONL checkpoints.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from eval.graders import load_gsm8k_full, load_humaneval_full, load_math500_full  # noqa: E402
from eval.run_g4_full_125b import (  # noqa: E402
    BILINGUAL_14,
    BasaltClient,
    run_benchmark_slice,
    start_server,
    write_live_cfg,
)

PAT_CERT = re.compile(r"CertDefer: deferred=(\d+)/(\d+) windows \(red=(\d+) margin=(\d+)\)")


class BasaltClientExt(BasaltClient):
    """Extends BasaltClient to also parse CertDefer stats from the Basalt engine log."""

    def read_elog_telemetry(self) -> dict[str, Any]:
        self._find_elog()
        off0 = self.elog_off
        tel = super().read_elog_telemetry()
        if self.elog_path and self.elog_path.exists():
            raw = self.elog_path.read_bytes()
            etxt = raw[off0:].decode("utf-8", errors="replace")
            cm = PAT_CERT.findall(etxt)
            if cm:
                c_def = sum(int(r[0]) for r in cm)
                c_win = sum(int(r[1]) for r in cm)
                c_red = sum(int(r[2]) for r in cm)
                c_mar = sum(int(r[3]) for r in cm)
                tel["cert_deferred"] = c_def
                tel["cert_windows"] = c_win
                tel["cert_deferred_pct"] = round(100.0 * c_def / max(1, c_win), 2)
                tel["cert_def_red"] = c_red
                tel["cert_def_margin"] = c_mar
        return tel


CLIFF_ARMS: dict[str, dict[str, Any]] = {
    # Tight-budget MoE-Spec cliff curve (with 48-layer profiling)
    "ms_B10": {"route2": "off", "r2_prune": 6, "r2_budget_b": 10, "r2_protect": 0, "r2_profile": 1},
    "ms_B12": {"route2": "off", "r2_prune": 6, "r2_budget_b": 12, "r2_protect": 0, "r2_profile": 1},
    "ms_B14": {"route2": "off", "r2_prune": 6, "r2_budget_b": 14, "r2_protect": 0, "r2_profile": 1},
    "ms_B16": {"route2": "off", "r2_prune": 6, "r2_budget_b": 16, "r2_protect": 0, "r2_profile": 1},
    "ms_B19": {"route2": "off", "r2_prune": 6, "r2_budget_b": 19, "r2_protect": 0, "r2_profile": 1},
    # Pure Mode-10 (+/- CertDefer), ZERO DriftGuard (apples-to-apples vs MoE-Spec!)
    "m10_safe_nocert": {
        "route2": "off", "r2_prune": 10, "r2_theta_mid": 0.78, "r2_theta_edge": 0.92,
        "r2_tau_anchor": 0.65, "r2_tau_min": 0.24, "r2_protect": 1, "r2_cert": 0, "r2_profile": 1,
    },
    "m10_safe": {
        "route2": "off", "r2_prune": 10, "r2_theta_mid": 0.78, "r2_theta_edge": 0.92,
        "r2_tau_anchor": 0.65, "r2_tau_min": 0.24, "r2_protect": 1, "r2_cert": 1,
        "r2_cert_red": 2.0, "r2_cert_any": 0.65, "r2_profile": 1,
    },
    "m10_fast_nocert": {
        "route2": "off", "r2_prune": 10, "r2_theta_mid": 0.68, "r2_theta_edge": 0.88,
        "r2_tau_anchor": 0.55, "r2_tau_min": 0.16, "r2_protect": 1, "r2_cert": 0, "r2_profile": 1,
    },
    "m10_fast": {
        "route2": "off", "r2_prune": 10, "r2_theta_mid": 0.68, "r2_theta_edge": 0.88,
        "r2_tau_anchor": 0.55, "r2_tau_min": 0.16, "r2_protect": 1, "r2_cert": 1,
        "r2_cert_red": 2.0, "r2_cert_any": 0.65, "r2_profile": 1,
    },
    "m10_ultra": {
        "route2": "off", "r2_prune": 10, "r2_theta_mid": 0.58, "r2_theta_edge": 0.84,
        "r2_tau_anchor": 0.45, "r2_tau_min": 0.12, "r2_protect": 1, "r2_cert": 1,
        "r2_cert_red": 2.2, "r2_cert_any": 0.75, "r2_profile": 1,
    },
    # Coupled MoE-Spec + DriftGuard vs Mode-10 + CertDefer + DriftGuard!
    "ms_B16_dg": {
        "route2": "balanced", "r2_prune": 6, "r2_budget_b": 16, "r2_protect": 0, "r2_cert": 0, "r2_profile": 1,
    },
    "ms_B14_dg": {
        "route2": "balanced", "r2_prune": 6, "r2_budget_b": 14, "r2_protect": 0, "r2_cert": 0, "r2_profile": 1,
    },
    "m10_balanced": {"route2": "m10_balanced", "r2_profile": 1},
    "m10_turbo": {"route2": "m10_turbo", "r2_profile": 1},
}

FULL_ARMS: dict[str, dict[str, Any]] = {
    "M10_safe": {"route2": "m10_safe", "r2_profile": 0},
    "M10_fast": {"route2": "m10_fast", "r2_profile": 0},
    "M10_balanced": {"route2": "m10_balanced", "r2_profile": 0},
    "M10_turbo": {"route2": "m10_turbo", "r2_profile": 0},
    "B_moespec_B16_dg": {"route2": "balanced", "r2_prune": 6, "r2_budget_b": 16, "r2_protect": 0, "r2_cert": 0, "r2_profile": 0},
    "B_moespec_B12": {"route2": "off", "r2_prune": 6, "r2_budget_b": 12, "r2_protect": 0, "r2_profile": 0},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt-bin", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/paper1_datasets"))
    ap.add_argument("--phase", choices=["cliff", "full", "all"], default="all")
    ap.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arm names")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary_mode10_showdown.json"
    all_res: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    def save() -> None:
        tmp = summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(summary_path)

    gsm_all = load_gsm8k_full(args.cache_dir)
    he_all = load_humaneval_full(args.cache_dir)
    math_all = load_math500_full(args.cache_dir)
    hard4k = [m for m in math_all if int(m.get("level", 0)) >= 4][:100]

    live_cfg = args.out_dir / "live_mode10.cfg"
    write_live_cfg(live_cfg, {"route2": "off", "r2_profile": 0})
    log_path = args.out_dir / "srv_mode10.log"
    proc, port, lf = start_server(args.basalt_bin, args.model, spec=8, live_cfg_path=live_cfg, log_path=log_path)
    client = BasaltClientExt(port, log_path, lf)

    filter_arms = {a.strip() for a in args.arms.split(",") if a.strip()}

    try:
        if args.phase in ("cliff", "all"):
            print("=== PHASE A: TIGHT-BUDGET MOE-SPEC DEATH-CLIFF vs MODE-10 + CERTDEFER ===", flush=True)
            for arm, cfg in CLIFF_ARMS.items():
                if filter_arms and arm not in filter_arms:
                    continue
                write_live_cfg(live_cfg, cfg)
                print(f"\n--- [CLIFF] Arm: {arm} ---", flush=True)
                for bname, items, mtok in [
                    ("bilingual14", BILINGUAL_14, 256),
                    ("gsm8k_200", gsm_all[:200], 512),
                    ("humaneval", he_all, 512),
                ]:
                    key = f"cliff_{arm}__{bname}"
                    if key in all_res:
                        continue
                    all_res[key] = run_benchmark_slice(
                        client, f"cliff_{arm}", bname, items,
                        args.out_dir / "ckpt" / f"{key}.jsonl",
                        max_tokens=mtok, enable_thinking=False,
                    )
                    save()

        if args.phase in ("full", "all"):
            print("=== PHASE B: FULL-BUDGET 2,083-PROBLEM SHOWDOWN ===", flush=True)
            for arm, cfg in FULL_ARMS.items():
                if filter_arms and arm not in filter_arms:
                    continue
                write_live_cfg(live_cfg, cfg)
                print(f"\n--- [FULL] Arm: {arm} ---", flush=True)
                suites: list[tuple[str, list[dict[str, Any]], int, bool]] = [
                    ("bilingual14", BILINGUAL_14, 256, False),
                    ("humaneval", he_all, 512, False),
                    ("gsm8k", gsm_all, 512, False),
                    ("math500", math_all, 1536, False),
                ]
                if arm in ("M10_safe", "M10_fast", "M10_balanced", "B_moespec_B16_dg", "B_moespec_B12"):
                    suites.append(("math_hard_4k", hard4k, 4096, True))
                for bname, items, mtok, think in suites:
                    key = f"{arm}__{bname}"
                    if key in all_res:
                        continue
                    all_res[key] = run_benchmark_slice(
                        client, arm, bname, items,
                        args.out_dir / "ckpt" / f"{key}.jsonl",
                        max_tokens=mtok, enable_thinking=think,
                    )
                    save()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        lf.close()

    print(f"[DONE] Saved Mode-10 showdown results to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
