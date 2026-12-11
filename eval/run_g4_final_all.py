#!/usr/bin/env python3
"""Clean One-Click Blackwell G4 Final Verification Runner for CoSpec-MoE (Paper 1).

Executes ONLY the exact remaining verification tracks with zero clutter (no Mode-9/Mode-10/CertDefer):
  - Track 1 (`hard4k`): Fill the single remaining Table 1 cell (`CoSpec-Full D_max=5.5` on `MATH-Hard-4K`, n=100).
  - Track 2 (`planb_125b`): Final retrained Plan B (`K-MCP MTP`) + `CoSpec-Prune` / `CoSpec-Full` vs `MoE-Spec+DG` on 125B.
  - Track 3 (`stack_35b`): Fixed parallel-dedup + `Tree-DriftGuard` stacking (`DFlash` + `Plan A LLR` + `CoSpec-MoE`) on 35B-A3B.

All tracks use crash-safe per-problem JSONL checkpointing and print clean Markdown + LaTeX summary tables.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from eval.graders import load_gsm8k_full, load_humaneval_full, load_math500_full  # noqa: E402
from eval.run_g4_full_125b import (  # noqa: E402
    BILINGUAL_14,
    BasaltClient,
    free_port,
    run_benchmark_slice,
    start_server,
    write_live_cfg,
)


def start_stack_server(
    bin_path: Path,
    model_path: Path,
    spec: int,
    env_extra: dict[str, str],
    log_path: Path,
    live_cfg_path: Path | None = None,
    dflash_dir: Path | None = None,
    kv_mode: str | None = None,
    ple_io_ram: bool = False,
    decode_timing: bool = False,
    max_context: int = 16384,
) -> tuple[subprocess.Popen[Any], int, Any]:
    subprocess.run(["pkill", "-9", "-x", "basalt"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-9", "-f", "serve.server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    port = free_port()
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith((
            "BASALT_ROUTE2", "BASALT_R2_", "BASALT_QFN_LIVE_CFG", "BASALT_MTP_",
            "BASALT_DFLASH", "BASALT_MOE_", "BASALT_LLR_", "BASALT_EXSPLIT_",
            "BASALT_SPEED_MODE", "BASALT_NVFP4_", "BASALT_CUM_",
        )):
            del env[k]
    env.update(env_extra)
    if live_cfg_path is not None:
        env["BASALT_QFN_LIVE_CFG"] = str(live_cfg_path)
    cmd = [
        str(bin_path), "serve", str(model_path),
        "--port", str(port),
        "--max-context", str(max_context),
        "--parallel", "1",
        "--request-lines",
        "--spec", str(spec),
    ]
    if kv_mode:
        cmd.extend(["--kv", kv_mode])
    if ple_io_ram:
        cmd.extend(["--ple-io", "ram"])
    if dflash_dir is not None:
        cmd.extend(["--dflash", str(dflash_dir)])
    if decode_timing:
        cmd.append("--decode-timing")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            lf.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"Server exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, port, lf
        except Exception:
            time.sleep(0.5)
    proc.kill()
    lf.close()
    raise RuntimeError(f"Server failed to become healthy within 240s ({log_path})")


def resolve_planb_env(overlay_arg: Path | None, calib_mode: str, v4_json: Path) -> dict[str, str]:
    """Select the final Plan B MTP overlay (explicit path or auto-detected WiSE-FT / V4 directory)."""
    candidates = [
        overlay_arg,
        Path("/content/mtp_v4_work/wise_ft/wise_a35"),
        Path("/content/stage3_v4_outputs/qwen38_125b_mtp_v4"),
    ]
    chosen: Path | None = None
    for c in candidates:
        if c is not None and c.exists():
            chosen = c
            break
    if chosen is None:
        raise FileNotFoundError(
            "No Plan B MTP overlay found. Pass --mtp-overlay /path/to/overlay explicitly."
        )
    is_wise = "wise" in str(chosen).lower()
    if calib_mode == "auto":
        calib = "1" if is_wise else "0"
    else:
        calib = calib_mode
    env: dict[str, str] = {
        "BASALT_MTP_OVERLAY": str(chosen),
        "BASALT_MTP_EXPERTS_FMT": "q2",
        "BASALT_MTP_CALIB": calib,
    }
    if v4_json.exists():
        data = json.loads(v4_json.read_text(encoding="utf-8"))
        for section in ("summary", "meta"):
            if section in data and "best_nvfp4_2560" in data[section]:
                env["BASALT_NVFP4_2560"] = str(data[section]["best_nvfp4_2560"])
                break
    return env


def run_track_hard4k(args: argparse.Namespace, all_res: dict[str, Any], save: Any) -> None:
    """Track 1: Fill CoSpec-Full (D_max=5.5) on MATH-Hard-4K (n=100, 4K thinking)."""
    key = "R2_turbo__math_hard_4k"
    if key in all_res:
        print(f"[SKIP] {key} already complete: {all_res[key]['acc_pct']}% @ {all_res[key]['dec_tps']} tok/s", flush=True)
        return
    math_all = load_math500_full(args.cache_dir)
    hard4k = [m for m in math_all if int(m.get("level", 0)) >= 4][:100]

    print("=== TRACK 1 (Stock 125B): CoSpec-Full (D_max=5.5) on MATH-Hard-4K (n=100) ===", flush=True)
    live_cfg = args.out_dir / "live_hard4k.cfg"
    write_live_cfg(live_cfg, {"route2": "cospec_full_d55", "r2_profile": 0})
    log_path = args.out_dir / "srv_hard4k_125b.log"
    proc, port, lf = start_server(args.basalt_bin, args.model_125b, spec=8, live_cfg_path=live_cfg, log_path=log_path)
    client = BasaltClient(port, log_path, lf)
    try:
        all_res[key] = run_benchmark_slice(
            client, "R2_turbo", "math_hard_4k", hard4k,
            args.out_dir / "ckpt" / f"{key}.jsonl",
            max_tokens=4096, enable_thinking=True,
        )
        save()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        lf.close()


PLANB_125B_CLEAN_ARMS: dict[str, dict[str, Any]] = {
    "PB_lossless": {"route2": "off", "r2_profile": 0},
    "PB_cospec_prune": {"route2": "cospec_prune", "r2_profile": 0},
    "PB_cospec_full_d30": {"route2": "cospec_full", "r2_profile": 0},
    "PB_cospec_full_d55": {"route2": "cospec_full_d55", "r2_profile": 0},
    "PB_moespec_B14_dg": {"route2": "cospec_full", "r2_prune": 6, "r2_budget_b": 14, "r2_protect": 0, "r2_cert": 0, "r2_profile": 0},
}


def run_track_planb_125b(args: argparse.Namespace, all_res: dict[str, Any], save: Any) -> None:
    """Track 2: Final Plan B (K-MCP MTP) + CoSpec-MoE clean 5-arm stacking on 125B."""
    gsm_all = load_gsm8k_full(args.cache_dir)
    he_all = load_humaneval_full(args.cache_dir)
    pb_env = resolve_planb_env(args.mtp_overlay, args.mtp_calib, args.v4_showdown_json)
    print(f"=== TRACK 2 (125B Plan B): Clean 5-Arm Stacking (spec=8, env={pb_env}) ===", flush=True)
    all_res["_meta_planb_125b"] = {"spec": 8, "planb_env": pb_env}
    save()

    live_cfg = args.out_dir / "live_planb_125b.cfg"
    write_live_cfg(live_cfg, {"route2": "off", "r2_profile": 0})
    log_path = args.out_dir / "srv_planb_125b.log"
    proc, port, lf = start_stack_server(
        args.basalt_bin, args.model_125b, spec=8, env_extra=pb_env,
        log_path=log_path, live_cfg_path=live_cfg, kv_mode="int8", ple_io_ram=True, decode_timing=True,
    )
    client = BasaltClient(port, log_path, lf)
    try:
        for arm, cfg in PLANB_125B_CLEAN_ARMS.items():
            write_live_cfg(live_cfg, cfg)
            print(f"\n--- [PLANB-125B] Arm: {arm} ---", flush=True)
            for bname, items, mtok in [
                ("bilingual14", BILINGUAL_14, 256),
                ("gsm8k_200", gsm_all[:200], 512),
                ("humaneval", he_all, 512),
            ]:
                key = f"{arm}__{bname}"
                if key in all_res:
                    continue
                all_res[key] = run_benchmark_slice(
                    client, arm, bname, items,
                    args.out_dir / "ckpt" / f"{key}.jsonl",
                    max_tokens=mtok, enable_thinking=False,
                )
                save()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        lf.close()


def run_track_stack_35b(args: argparse.Namespace, all_res: dict[str, Any], save: Any) -> None:
    """Track 3: Complete Plan A (LLR) x Plan B (DFlash) x Paper 1 (CoSpec-MoE) Factorial Matrix on 35B-A3B."""
    gsm_all = load_gsm8k_full(args.cache_dir)
    he_all = load_humaneval_full(args.cache_dir)
    print("=== TRACK 3 (35B-A3B): Full Plan A (LLR) x Plan B (DFlash) x Paper 1 (CoSpec-MoE) Stacking ===", flush=True)
    arms_35b: list[tuple[str, int, Path | None, dict[str, str]]] = [
        # 1. Stock baseline & single-method isolates
        ("35B_native_lossless", 8, None, {"BASALT_MOE_DEDUP": "0", "BASALT_LLR_TREE": "0", "BASALT_ROUTE2": "off"}),
        ("35B_PlanA_LLR_native", 8, None, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "off"}),
        ("35B_PlanB_dflash_d0", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "0", "BASALT_LLR_TREE": "0", "BASALT_EXSPLIT_MODE": "2", "BASALT_ROUTE2": "off"}),
        ("35B_PlanB_dflash_d1", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "0", "BASALT_EXSPLIT_MODE": "2", "BASALT_ROUTE2": "off"}),
        # 2. Pairwise stacks: Plan B + Paper 1, and Plan A + Plan B (lossless)
        ("35B_PlanB_P1_prune", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "0", "BASALT_EXSPLIT_MODE": "2", "BASALT_ROUTE2": "cospec_prune"}),
        ("35B_PlanB_P1_full", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "0", "BASALT_EXSPLIT_MODE": "2", "BASALT_ROUTE2": "cospec_full"}),
        ("35B_PlanAB_lossless", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "off"}),
        # 3. Full 3-way stacks: Plan A + Plan B + Paper 1 (vs MoE-Spec & DEDUP=0 sanity check)
        ("35B_PlanAB_P1_prune", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "cospec_prune"}),
        ("35B_PlanAB_P1_full", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "cospec_full"}),
        ("35B_PlanAB_P1_full_d0", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "0", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "cospec_full"}),
        ("35B_PlanAB_moespec_B16", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_R2_PRUNE": "6", "BASALT_R2_BUDGET_B": "16", "BASALT_R2_PROTECT": "0"}),
    ]
    suites = [
        ("bilingual14", BILINGUAL_14, 256),
        ("gsm8k_200", gsm_all[:200], 512),
        ("humaneval", he_all, 512),
    ]
    for arm, spec, dfdir, env_extra in arms_35b:
        if all(f"{arm}__{b[0]}" in all_res for b in suites):
            continue
        log_path = args.out_dir / f"srv_{arm}.log"
        print(f"\n--- [STACK-35B] Arm: {arm} ---", flush=True)
        proc, port, lf = start_stack_server(
            args.basalt_bin, args.model_35b, spec=spec, env_extra=env_extra,
            log_path=log_path, dflash_dir=dfdir, kv_mode="int8",
        )
        client = BasaltClient(port, log_path, lf)
        try:
            for bname, items, mtok in suites:
                key = f"{arm}__{bname}"
                if key in all_res:
                    continue
                all_res[key] = run_benchmark_slice(
                    client, arm, bname, items,
                    args.out_dir / "ckpt" / f"{key}.jsonl",
                    max_tokens=mtok, enable_thinking=False,
                )
                save()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            lf.close()


def print_summary_table(all_res: dict[str, Any]) -> None:
    print("\n================ FINAL G4 SUMMARY ================", flush=True)
    if "R2_turbo__math_hard_4k" in all_res:
        r = all_res["R2_turbo__math_hard_4k"]
        ml = r.get("telemetry", {}).get("dg_max_L", "-")
        print(f"[Hard-4K] CoSpec-Full (D=5.5): {r['acc_pct']}% @ {r['dec_tps']} tok/s (max_L={ml})", flush=True)

    print("\n| Arm | B14 (tok/s) | ZH-3 | GSM8K-200 (% @ t/s) | HE-164 (% @ t/s) |", flush=True)
    print("|---|---:|---:|---:|---:|", flush=True)
    seen_arms: list[str] = []
    for k in all_res:
        if k.startswith("_") or "__" not in k:
            continue
        arm = k.split("__", 1)[0]
        if arm != "R2_turbo" and arm not in seen_arms:
            seen_arms.append(arm)
    for arm in seen_arms:
        b14 = all_res.get(f"{arm}__bilingual14", {})
        gsm = all_res.get(f"{arm}__gsm8k_200", {})
        he = all_res.get(f"{arm}__humaneval", {})
        b_s = f"{b14.get('dec_tps', '-'):.1f}" if isinstance(b14.get("dec_tps"), (int, float)) else "-"
        z_s = f"{b14.get('zh_tps', '-'):.1f}" if isinstance(b14.get("zh_tps"), (int, float)) else "-"
        g_s = f"{gsm['acc_pct']:.1f}% @ {gsm['dec_tps']:.1f}" if "acc_pct" in gsm else "-"
        h_s = f"{he['acc_pct']:.2f}% @ {he['dec_tps']:.1f}" if "acc_pct" in he else "-"
        print(f"| {arm} | {b_s} | {z_s} | {g_s} | {h_s} |", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/paper1_datasets"))
    ap.add_argument("--tracks", type=str, default="hard4k,planb_125b,stack_35b", help="Comma-separated tracks")
    ap.add_argument("--model-125b", type=Path, default=Path("/content/models/Qwen3.8-FN-NVFP4-DQ6_K.basalt"))
    ap.add_argument("--mtp-overlay", type=Path, default=None, help="Explicit Plan B MTP overlay directory")
    ap.add_argument("--mtp-calib", choices=["auto", "0", "1"], default="auto")
    ap.add_argument("--v4-showdown-json", type=Path, default=Path("/content/stage3_v4_outputs/stage3_v4_showdown.json"))
    ap.add_argument("--model-35b", type=Path, default=Path("/content/models/Qwen3.6-35B-A3B-NVFP4.basalt"))
    ap.add_argument("--dflash-35b", type=Path, default=Path("/content/mtp_v4_work/hf_qwen35_35b_dflash"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary_final_g4.json"
    all_res: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    def save() -> None:
        tmp = summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(summary_path)

    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    if "hard4k" in tracks:
        run_track_hard4k(args, all_res, save)
    if "planb_125b" in tracks:
        run_track_planb_125b(args, all_res, save)
    if "stack_35b" in tracks:
        run_track_stack_35b(args, all_res, save)

    print_summary_table(all_res)
    print(f"\n[DONE] Saved final G4 verification results to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
