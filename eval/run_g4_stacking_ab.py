#!/usr/bin/env python3
"""Joint Stacking Verifier on Blackwell G4: Plan A (LLR Tree) + Plan B (K-MCP MTP-V4 / DFlash) + Paper 1 (Mode-10 + CertDefer + DriftGuard).

Uses the exact same `BasaltClientExt` + `run_benchmark_slice` harness as Paper 1 v1 (`enable_thinking=False`,
engine-log telemetry for avg_T, verify_ms, |U_raw|, |U_kept|, DriftGuard, CertDefer).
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

from eval.graders import load_gsm8k_full, load_humaneval_full  # noqa: E402
from eval.run_g4_full_125b import (  # noqa: E402
    BILINGUAL_14,
    free_port,
    run_benchmark_slice,
    write_live_cfg,
)
from eval.run_g4_mode10_showdown import BasaltClientExt  # noqa: E402


def start_custom_server(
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


def load_planb_winner(v4_json: Path, mtp_overlay: Path) -> tuple[int, dict[str, str]]:
    """Extract Plan B's winning WiSE-FT alpha=0.35 q2 overlay + NVFP4_2560 env from stage3_v4_showdown.json."""
    wise_path = Path("/content/mtp_v4_work/wise_ft/wise_a35")
    use_wise = wise_path.exists()
    env: dict[str, str] = {
        "BASALT_MTP_OVERLAY": str(wise_path if use_wise else mtp_overlay),
        "BASALT_MTP_EXPERTS_FMT": "q2",
        # On WiSE-FT a=0.35 keep default calib; on raw V4 overlay Plan B proved calib=0 is ~+20..45 tok/s faster!
        "BASALT_MTP_CALIB": "1" if use_wise else "0",
    }
    spec = 8
    if v4_json.exists():
        data = json.loads(v4_json.read_text(encoding="utf-8"))
        if "summary" in data and "best_nvfp4_2560" in data["summary"]:
            env["BASALT_NVFP4_2560"] = str(data["summary"]["best_nvfp4_2560"])
        elif "meta" in data and "best_nvfp4_2560" in data["meta"]:
            env["BASALT_NVFP4_2560"] = str(data["meta"]["best_nvfp4_2560"])
    return spec, env


PLANB_125B_ARMS: dict[str, dict[str, Any]] = {
    "PB_mtpv4_lossless": {"route2": "off", "r2_profile": 0},
    "PB_mtpv4_mode5_bal": {"route2": "balanced", "r2_profile": 0},
    "PB_mtpv4_mode5_turbo": {"route2": "turbo", "r2_profile": 0},
    "PB_mtpv4_mode9_turbo": {"route2": "v4_turbo", "r2_kanchor": 4, "r2_budget_b": 17, "r2_wmin": 0.23, "r2_profile": 0},
    "PB_mtpv4_moespec_B14_dg": {"route2": "balanced", "r2_prune": 6, "r2_budget_b": 14, "r2_protect": 0, "r2_cert": 0, "r2_profile": 0},
    "PB_mtpv4_m10_bal_v2": {"route2": "m10_balanced", "r2_profile": 0},
    "PB_mtpv4_m10_turbo_v2": {"route2": "m10_turbo", "r2_profile": 0},
}


def run_track_125b(args: argparse.Namespace, all_res: dict[str, Any], save: Any) -> None:
    gsm_all = load_gsm8k_full(args.cache_dir)
    he_all = load_humaneval_full(args.cache_dir)

    spec, pb_env = load_planb_winner(args.v4_showdown_json, args.mtp_v4_overlay)
    print(f"=== TRACK 1 (125B): Plan B K-MCP MTP-V4 (spec={spec}, env={pb_env}) + Paper 1 Stacking ===", flush=True)
    all_res["_meta_125b"] = {"spec": spec, "planb_env": pb_env}
    save()

    live_cfg = args.out_dir / "live_stack_125b.cfg"
    write_live_cfg(live_cfg, {"route2": "off", "r2_profile": 0})
    log_path = args.out_dir / "srv_stack_125b_c1.log"
    proc, port, lf = start_custom_server(
        args.basalt_bin, args.model_125b, spec=spec, env_extra=pb_env,
        log_path=log_path, live_cfg_path=live_cfg, kv_mode="int8", ple_io_ram=True, decode_timing=True,
    )
    client = BasaltClientExt(port, log_path, lf)
    try:
        for arm, cfg in PLANB_125B_ARMS.items():
            write_live_cfg(live_cfg, cfg)
            print(f"\n--- [STACK-125B calib=1 spec=8] Arm: {arm} ---", flush=True)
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

    # Verify --spec 10 with Plan B + Mode-5/Mode-10
    log_s10 = args.out_dir / "srv_stack_125b_s10.log"
    write_live_cfg(live_cfg, {"route2": "off", "r2_profile": 0})
    proc, port, lf = start_custom_server(
        args.basalt_bin, args.model_125b, spec=10, env_extra=pb_env,
        log_path=log_s10, live_cfg_path=live_cfg, kv_mode="int8", ple_io_ram=True, decode_timing=True,
    )
    client_s10 = BasaltClientExt(port, log_s10, lf)
    try:
        for arm, cfg in [
            ("PB_mtpv4_s10_lossless", {"route2": "off", "r2_profile": 0}),
            ("PB_mtpv4_s10_mode5_turbo", {"route2": "turbo", "r2_profile": 0}),
            ("PB_mtpv4_s10_m10_turbo_v2", {"route2": "m10_turbo", "r2_profile": 0}),
        ]:
            write_live_cfg(live_cfg, cfg)
            print(f"\n--- [STACK-125B calib=1 spec=10] Arm: {arm} ---", flush=True)
            for bname, items, mtok in [
                ("bilingual14", BILINGUAL_14, 256),
                ("gsm8k_200", gsm_all[:200], 512),
                ("humaneval", he_all, 512),
            ]:
                key = f"{arm}__{bname}"
                if key in all_res:
                    continue
                all_res[key] = run_benchmark_slice(
                    client_s10, arm, bname, items,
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


def run_track_35b(args: argparse.Namespace, all_res: dict[str, Any], save: Any) -> None:
    gsm_all = load_gsm8k_full(args.cache_dir)
    he_all = load_humaneval_full(args.cache_dir)

    print("=== TRACK 2 (35B-A3B): Plan A (LLR Tree) + Plan B (DFlash) + Paper 1 (Tree-Mode-10) ===", flush=True)
    arms_35b: list[tuple[str, int, Path | None, dict[str, str]]] = [
        ("35B_native_mtp8_lossless", 8, None, {"BASALT_MOE_DEDUP": "0", "BASALT_LLR_TREE": "0", "BASALT_ROUTE2": "off"}),
        ("35B_PlanB_dflash16_lossless", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "0", "BASALT_EXSPLIT_MODE": "2", "BASALT_ROUTE2": "off"}),
        ("35B_PlanB_dflash16_mode5_turbo_d1", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "0", "BASALT_EXSPLIT_MODE": "2", "BASALT_ROUTE2": "turbo"}),
        ("35B_PlanA_LLR_dflash_lossless_d1", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "off"}),
        ("35B_PlanAB_moespec_B24_d1", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_R2_PRUNE": "6", "BASALT_R2_BUDGET_B": "24", "BASALT_R2_PROTECT": "0"}),
        ("35B_PlanAB_tree_m10_turbo_d1", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "m10_turbo"}),
        ("35B_PlanAB_mode5_turbo_d0", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "0", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "turbo"}),
        ("35B_PlanAB_mode5_turbo_d1", 16, args.dflash_35b, {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "turbo"}),
    ]
    for arm, spec, dfdir, env_extra in arms_35b:
        suites = [
            ("bilingual14", BILINGUAL_14, 256),
            ("gsm8k_200", gsm_all[:200], 512),
            ("humaneval", he_all, 512),
        ]
        if all(f"{arm}__{b[0]}" in all_res for b in suites):
            continue
        log_path = args.out_dir / f"srv_{arm}.log"
        print(f"\n--- [STACK-35B] Arm: {arm} ---", flush=True)
        proc, port, lf = start_custom_server(
            args.basalt_bin, args.model_35b, spec=spec, env_extra=env_extra,
            log_path=log_path, dflash_dir=dfdir, kv_mode="int8",
        )
        client = BasaltClientExt(port, log_path, lf)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/paper1_datasets"))
    ap.add_argument("--track", choices=["125b", "35b", "all"], default="all")
    ap.add_argument("--model-125b", type=Path, default=Path("/content/models/Qwen3.8-FN-NVFP4-DQ6_K.basalt"))
    ap.add_argument("--mtp-v4-overlay", type=Path, default=Path("/content/stage3_v4_outputs/qwen38_125b_mtp_v4"))
    ap.add_argument("--v4-showdown-json", type=Path, default=Path("/content/stage3_v4_outputs/stage3_v4_showdown.json"))
    ap.add_argument("--model-35b", type=Path, default=Path("/content/models/Qwen3.6-35B-A3B-NVFP4.basalt"))
    ap.add_argument("--dflash-35b", type=Path, default=Path("/content/mtp_v4_work/hf_qwen35_35b_dflash"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary_stacking_ab.json"
    all_res: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    def save() -> None:
        tmp = summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(summary_path)

    if args.track in ("125b", "all"):
        run_track_125b(args, all_res, save)
    if args.track in ("35b", "all"):
        run_track_35b(args, all_res, save)
    print(f"[DONE] Saved stacking verification results to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
