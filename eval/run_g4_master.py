#!/usr/bin/env python3
"""1-Click Full-Budget ("满血档") Blackwell G4 Master Orchestrator for Paper 1.

Run inside a Colab Blackwell G4 (RTX PRO 6000 96GB) runtime after uploading
`cospec_moe_paper1_bundle.tar.gz` + `basalt_exsplit_paper1_sm120.patch`:

    python3 eval/run_g4_master.py --phase all

Phases (independently resumable & crash-safe):
  build    : Clone/apply patch to basalt-exsplit, build `-DBASALT_MODELS="qwen4exp;qwen35moe"`,
             and verify 8/8 ctest bit-exact parity.
  stage1   : Qwen3.8-125B Full GSM8K-1319 + Full HumanEval-164 + Full MATH-500 + Long-CoT 4K
             across Plain AR + 9 hot-switched spec=8 arms (Zero model reload!).
  stage2   : Qwen3.8-125B T in {4, 8, 12, 16} scaling + per-layer |U_l(T)| profiling + 10 ablations.
  stage3a  : Qwen3.8-35B-A3B (256E top-8+1) on Basalt SM120 Full GSM8K/HE/MATH.
  stage3b  : vLLM + SGLang baselines on Qwen3-30B-A3B & Qwen3.5-35B-A3B (BF16/FP8).
  figures  : Regenerate all camera-ready PDF/PNG figures and archive outputs.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def phase_build(work_dir: Path, patch_path: Path) -> Path:
    repo = work_dir / "basalt_exsplit"
    if not repo.exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "https://github.com/jesdga95/basalt.git", str(repo)])
        run(["git", "checkout", "8ae27925"], cwd=repo)
    # Apply Paper 1 patch cleanly if not already applied
    diff_check = subprocess.run(["git", "diff", "--quiet"], cwd=repo)
    if diff_check.returncode == 0 and patch_path.exists():
        run(["git", "apply", "--whitespace=nowarn", str(patch_path)], cwd=repo)

    build_dir = repo / "build"
    run(
        [
            "cmake", "-S", str(repo), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=ON",
            "-DBASALT_MODELS=qwen4exp;qwen35moe",
        ]
    )
    nproc = str(os.cpu_count() or 32)
    run(["cmake", "--build", str(build_dir), "--target", "basalt", "-j", nproc])
    run(
        [
            "cmake", "--build", str(build_dir), "--target",
            "tree_e2e_cuda_test", "native_grouped_parity", "hc_fused_parity",
            "qsa_dec_attn_parity", "ple_key_rows_parity", "q80_vhead_parity",
            "s2_expert_grouped_parity", "draft_policy_test", "-j", nproc,
        ]
    )
    run(
        [
            "ctest", "--test-dir", str(build_dir), "--output-on-failure", "-R",
            "^(tree_e2e_cuda_test|native_grouped_parity|hc_fused_parity|qsa_dec_attn_parity|ple_key_rows_parity|q80_vhead_parity|s2_expert_grouped_parity|draft_policy_test)$",
        ]
    )
    return repo / "bin" / "basalt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "stage1", "stage2", "stage3a", "stage3b", "figures", "all"], default="all")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/exsplit_work"))
    ap.add_argument("--patch", type=Path, default=ROOT / "patches" / "basalt_exsplit_paper1_sm120.patch")
    ap.add_argument("--model-125b", type=Path, default=Path("/content/models/Qwen3.8-FN-NVFP4-DQ6_K.basalt"))
    ap.add_argument("--model-35b", type=Path, default=Path("/content/models/Qwen3.8-35B-A3B-Distill-NVFP4.basalt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/paper1_outputs"))
    args = ap.parse_args()

    basalt_bin = args.work_dir / "basalt_exsplit" / "bin" / "basalt"
    if args.phase in ("build", "all"):
        basalt_bin = phase_build(args.work_dir, args.patch)

    if args.phase in ("stage1", "all"):
        run([
            sys.executable, str(ROOT / "eval" / "run_g4_full_125b.py"),
            "--bin", str(basalt_bin),
            "--model", str(args.model_125b),
            "--out-dir", str(args.out_dir / "qwen125b"),
            "--stage", "plain_ar",
        ])
        run([
            sys.executable, str(ROOT / "eval" / "run_g4_full_125b.py"),
            "--bin", str(basalt_bin),
            "--model", str(args.model_125b),
            "--out-dir", str(args.out_dir / "qwen125b"),
            "--stage", "stage1",
        ])

    if args.phase in ("stage2", "all"):
        run([
            sys.executable, str(ROOT / "eval" / "run_g4_full_125b.py"),
            "--bin", str(basalt_bin),
            "--model", str(args.model_125b),
            "--out-dir", str(args.out_dir / "qwen125b"),
            "--stage", "stage2",
        ])

    if args.phase in ("stage3a", "all"):
        run([
            sys.executable, str(ROOT / "eval" / "run_g4_multimodel_and_vllm.py"),
            "--track", "basalt35b",
            "--basalt-bin", str(basalt_bin),
            "--model-35b-basalt", str(args.model_35b),
            "--out-dir", str(args.out_dir / "multimodel"),
        ])

    if args.phase in ("stage3b", "all"):
        for tr in ("vllm30b", "sglang30b", "vllm35b", "sglang35b"):
            run([
                sys.executable, str(ROOT / "eval" / "run_g4_multimodel_and_vllm.py"),
                "--track", tr,
                "--out-dir", str(args.out_dir / "multimodel"),
            ])

    if args.phase in ("figures", "all"):
        run([
            sys.executable, str(ROOT / "figures" / "generate_paper_figures.py"),
            "--out-dir", str(args.out_dir / "figures"),
        ])

    print(f"[ALL REQUESTED PHASES COMPLETE: {args.phase}]", flush=True)


if __name__ == "__main__":
    main()
