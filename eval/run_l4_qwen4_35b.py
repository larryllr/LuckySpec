#!/usr/bin/env python3
"""End-to-End L4 (Ada Lovelace SM89, 24 GiB) Evaluator for Qwen4-35B-A3B in llama.cpp.

Evaluates LuckySpec (CoPrune + DriftGuard) natively inside llama.cpp (e339c7d) on
ggml-org/Qwen4-35B-A3B-GGUF (Q4_K_M + native Q4_0 MTP, 40L, 256E top-8+1 + Engram):
  - Pre-warm: warms the 31.6 GiB GGUF (incl. 11 GiB lazy-mmapped Engram PLE table) into
              the L4 host's 52 GiB RAM page cache to eliminate cold SSD page-fault noise.
  - Stage L4-0: Pure GPU forward latency microbench (llama-bench pp3,5,7,9 + tg1).
  - Stage L4-A: Window-scaling Coupon-Collector Wall sweep across N in {0(AR), 2, 3, 4, 6, 8}
                with LUCKSPEC_PROFILE=1 measuring real 40-layer distinct experts |U(T)|,
                starved-token rate, and decode throughput on Bilingual-14.
  - Stage L4-B: End-to-end quality + decode throughput (profiler OFF) across Bilingual-14,
                Full HumanEval-164, GSM8K-200, and MATH-100 at stock-optimal N=2
                (plus wider-window N=4 comparison on Bilingual-14 / HE-164 / GSM8K-200).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))

from eval.graders import (  # noqa: E402
    grade_gsm8k,
    grade_humaneval,
    grade_math500,
    load_gsm8k_full,
    load_humaneval_full,
    load_math500_full,
)
from eval.run_g4_full_125b import BILINGUAL_14  # noqa: E402

PAT_MOE = re.compile(
    r"\[LuckySpec-MoE\] calls=(\d+) raw_uniq=([\d.]+) kept_uniq=([\d.]+) \(([\d.]+)%\) raw_ent=([\d.]+) kept_ent=([\d.]+) starved_pct=([\d.]+)"
)
PAT_DG = re.compile(
    r"\[LuckySpec-DG\] relaxed=(\d+)/(\d+) accepted \(([\d.]+)%\) blk: red=(\d+) sharp=(\d+) prob=(\d+) consec=(\d+) ledger=(\d+) max_L=([\d.]+)"
)
PAT_ACC = re.compile(
    r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)"
)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def prewarm_page_cache(models_dir: Path) -> None:
    t0 = time.time()
    print(f"[cache] warming GGUF shards in {models_dir} into OS RAM page cache ...", flush=True)
    subprocess.run(f"cat {models_dir}/*.gguf > /dev/null", shell=True, check=True)
    print(f"[cache] warm complete in {time.time()-t0:.1f}s", flush=True)


def start_llama_server(
    server_bin: Path,
    model_path: Path,
    mtp_path: Path | None,
    spec_n: int,
    env_extra: dict[str, str],
    log_path: Path,
    ctx_len: int = 4096,
) -> tuple[subprocess.Popen[Any], int, Any]:
    subprocess.run(["pkill", "-9", "-x", "llama-server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    port = free_port()
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("LUCKSPEC_"):
            del env[k]
    env.update(env_extra)

    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "-ngl", "999",
        "-fa", "1",
        "-c", str(ctx_len),
        "--port", str(port),
        "--parallel", "1",
        "--no-warmup",
        "--log-timestamps",
    ]
    if spec_n > 0 and mtp_path is not None:
        cmd.extend(["-md", str(mtp_path), "--spec-type", "draft-mtp", "--spec-draft-n-max", str(spec_n)])

    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            lf.flush()
            lf.close()
            raise RuntimeError(f"llama-server exited ({proc.returncode}):\n{log_path.read_text(errors='replace')[-2500:]}")
        try:
            _ = http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Say ok."}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=30.0,
            )
            print(f"[llama-server] ready on :{port} in {time.time()-t0:.1f}s (N={spec_n}, env={env_extra})", flush=True)
            return proc, port, lf
        except Exception:
            time.sleep(0.8)
    proc.kill()
    lf.close()
    raise RuntimeError("llama-server startup timeout")


def stop_llama_server(proc: subprocess.Popen[Any], lf: Any, log_path: Path) -> dict[str, Any]:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    try:
        lf.flush()
        lf.close()
    except Exception:
        pass

    txt = log_path.read_text(encoding="utf-8", errors="replace")
    tel: dict[str, Any] = {}
    m_moe = list(PAT_MOE.finditer(txt))
    if m_moe:
        g = m_moe[-1]
        tel["moe_calls"] = int(g.group(1))
        tel["moe_raw_uniq"] = float(g.group(2))
        tel["moe_kept_uniq"] = float(g.group(3))
        tel["moe_kept_pct"] = float(g.group(4))
        tel["moe_raw_ent"] = float(g.group(5))
        tel["moe_kept_ent"] = float(g.group(6))
        tel["moe_starved_pct"] = float(g.group(7))
    m_dg = list(PAT_DG.finditer(txt))
    if m_dg:
        g = m_dg[-1]
        tel["dg_relaxed"] = int(g.group(1))
        tel["dg_accepted"] = int(g.group(2))
        tel["dg_relaxed_pct"] = float(g.group(3))
        tel["dg_blk_red"] = int(g.group(4))
        tel["dg_blk_sharp"] = int(g.group(5))
        tel["dg_blk_prob"] = int(g.group(6))
        tel["dg_blk_consec"] = int(g.group(7))
        tel["dg_blk_ledger"] = int(g.group(8))
        tel["dg_max_L"] = float(g.group(9))
    acc_matches = list(PAT_ACC.finditer(txt))
    if acc_matches:
        tot_acc = sum(int(m.group(2)) for m in acc_matches)
        tot_gen = sum(int(m.group(3)) for m in acc_matches)
        tel["draft_acc_pct"] = round(100.0 * tot_acc / max(tot_gen, 1), 2)
        tel["mean_acc_len"] = round(sum(float(m.group(4)) for m in acc_matches) / len(acc_matches), 3)
    return tel


def run_slice(
    port: int,
    arm_name: str,
    bench_name: str,
    items: list[dict[str, Any]],
    ckpt_path: Path,
    max_tokens: int,
) -> dict[str, Any]:
    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    with ckpt_path.open("a", encoding="utf-8") as f_out:
        for idx, item in enumerate(items):
            iid = item["id"]
            if iid in done:
                continue
            if bench_name == "gsm8k":
                prompt = "Solve the following math word problem step by step. Put your final numeric answer inside \\boxed{}.\n\n" + item["q"]
            elif bench_name == "math500":
                prompt = "Solve the following math problem step by step. Put your final numeric answer inside \\boxed{}.\n\n" + item["q"]
            elif bench_name == "humaneval":
                prompt = (
                    "Complete the following Python function. Output ONLY a single ```python``` code block "
                    "containing the complete working function implementation.\n\n```python\n"
                    + item["prompt"]
                    + "```"
                )
            else:
                prompt = item["prompt"]

            t0 = time.perf_counter()
            res = http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": 42,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=600.0,
            )
            wall_s = time.perf_counter() - t0
            text = res["choices"][0]["message"].get("content") or ""
            tim = res.get("timings", {})
            n_tok = int(tim.get("predicted_n") or res.get("usage", {}).get("completion_tokens") or 0)
            dec_s = float(tim.get("predicted_ms", 0.0)) / 1000.0
            if dec_s <= 0.0:
                dec_s = wall_s
            dec_tps = n_tok / max(dec_s, 1e-9)

            ok: bool | None = None
            detail: str | None = None
            gold: str | None = None
            if bench_name == "gsm8k":
                ok, detail = grade_gsm8k(text, item["gold"])
                gold = item["gold"]
            elif bench_name == "math500":
                ok, detail = grade_math500(text, item["gold"])
                gold = item["gold"]
            elif bench_name == "humaneval":
                ok, detail = grade_humaneval(item["prompt"], text, item["test"], item["entry_point"])

            rec = {
                "id": iid,
                "cat": item.get("cat", bench_name),
                "ok": ok,
                "detail": detail,
                "gold": gold,
                "dec_toks": n_tok,
                "dec_s": round(dec_s, 4),
                "dec_tps": round(dec_tps, 2),
                "wall_s": round(wall_s, 4),
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()
            done[iid] = rec
            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                cur_rows = [done[x["id"]] for x in items if x["id"] in done]
                cur_tps = sum(r["dec_toks"] for r in cur_rows) / max(1e-9, sum(r["dec_s"] for r in cur_rows))
                acc_s = ""
                if ok is not None:
                    p = sum(1 for r in cur_rows if r["ok"])
                    acc_s = f" acc={p}/{len(cur_rows)} ({100.0*p/len(cur_rows):.1f}%)"
                print(f"  [{arm_name} | {bench_name}] {len(cur_rows)}/{len(items)} dec={cur_tps:.1f} tok/s{acc_s}", flush=True)

    rows = [done[x["id"]] for x in items]
    tot_t = sum(r["dec_toks"] for r in rows)
    tot_d = sum(r["dec_s"] for r in rows)
    tot_w = sum(r["wall_s"] for r in rows)
    summary: dict[str, Any] = {
        "arm": arm_name,
        "bench": bench_name,
        "n": len(rows),
        "tot_toks": tot_t,
        "dec_tps": round(tot_t / max(tot_d, 1e-9), 2),
        "wall_tps": round(tot_t / max(tot_w, 1e-9), 2),
    }
    if rows and rows[0]["ok"] is not None:
        n_pass = sum(1 for r in rows if r["ok"])
        summary["pass"] = n_pass
        summary["acc_pct"] = round(100.0 * n_pass / len(rows), 2)
    if bench_name == "bilingual14":
        en = [r for r in rows if r["cat"] != "zh_tech"]
        zh = [r for r in rows if r["cat"] == "zh_tech"]
        summary["en_tps"] = round(sum(r["dec_toks"] for r in en) / max(1e-9, sum(r["dec_s"] for r in en)), 2)
        summary["zh_tps"] = round(sum(r["dec_toks"] for r in zh) / max(1e-9, sum(r["dec_s"] for r in zh)), 2)
    return summary


def run_pure_forward_bench(bench_bin: Path, model_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, extra in [
        ("unpruned", {}),
        ("coprune_k3_w18", {"LUCKSPEC_MODE": "luckyspec_prune"}),
        ("coprune_k2_w20", {"LUCKSPEC_MODE": "luckyspec_full", "LUCKSPEC_DG": "0"}),
        ("coprune_k2_w23", {"LUCKSPEC_MODE": "luckyspec_full_d55", "LUCKSPEC_DG": "0"}),
        ("moespec_B14", {"LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": "14", "LUCKSPEC_PROTECT": "0"}),
        ("moespec_B16", {"LUCKSPEC_MODE": "moespec_b16"}),
    ]:
        env = os.environ.copy()
        for k in list(env):
            if k.startswith("LUCKSPEC_"):
                del env[k]
        env.update(extra)
        r = subprocess.run(
            [str(bench_bin), "-m", str(model_path), "-ngl", "999", "-fa", "1", "-p", "3,5,7,9", "-n", "1", "-r", "5", "-o", "json"],
            env=env, text=True, capture_output=True, check=True,
        )
        rows = json.loads(r.stdout)
        rec = {}
        for row in rows:
            tag = f"pp{row['n_prompt']}" if row["n_prompt"] > 0 else f"tg{row['n_gen']}"
            rec[tag] = {
                "avg_ts": round(float(row["avg_ts"]), 2),
                "stddev_ts": round(float(row["stddev_ts"]), 2),
                "avg_ms": round(float(row["avg_ns"]) / 1e6, 2),
            }
        out[name] = rec
        print(f"  [pure_fwd {name:16s}] pp3={rec['pp3']['avg_ts']} pp5={rec['pp5']['avg_ts']} pp7={rec['pp7']['avg_ts']} pp9={rec['pp9']['avg_ts']} tg1={rec['tg1']['avg_ts']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", type=Path, default=Path("/content/luckyspec_l4/llama.cpp/build/bin/llama-server"))
    ap.add_argument("--bench-bin", type=Path, default=Path("/content/luckyspec_l4/llama.cpp/build/bin/llama-bench"))
    ap.add_argument("--model", type=Path, default=Path("/content/luckyspec_l4/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"))
    ap.add_argument("--mtp", type=Path, default=Path("/content/luckyspec_l4/models/mtp-Qwen4-35B-A3B-Q4_0.gguf"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/luckyspec_l4/results"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/luckyspec_l4/datasets"))
    ap.add_argument("--stage", choices=["0", "a", "b", "all"], default="all")
    ap.add_argument("--arms", type=str, default="", help="Comma-separated Stage B arm names to run (empty = all)")
    ap.add_argument("--skip-warm", action="store_true", help="Skip GGUF page-cache prewarm if already warmed")
    ap.add_argument("--gsm-limit", type=int, default=100)
    ap.add_argument("--he-limit", type=int, default=164)
    ap.add_argument("--math-limit", type=int, default=100)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary_l4_qwen4_35b.json"
    all_res: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    def save() -> None:
        tmp = summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(summary_path)

    if not args.skip_warm:
        prewarm_page_cache(args.model.parent)

    gpu = subprocess.check_output(
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
        shell=True, text=True,
    ).strip()
    commit = subprocess.check_output(
        ["git", "-C", str(args.server_bin.parents[2]), "rev-parse", "--short", "HEAD"], text=True,
    ).strip()
    all_res["_meta"] = {
        "gpu": gpu,
        "engine": f"llama.cpp ({commit})",
        "model": args.model.name,
        "mtp": args.mtp.name,
        "page_cache_warmed": True,
    }
    save()

    # Stage L4-0: Pure GPU forward latency (llama-bench, 5 repeats)
    if args.stage in ("0", "all") and "pure_fwd_bench" not in all_res:
        print("\n=== STAGE L4-0: Pure GPU Verify Latency Microbench (llama-bench, warm RAM cache) ===", flush=True)
        all_res["pure_fwd_bench"] = run_pure_forward_bench(args.bench_bin, args.model)
        save()

    # Stage L4-A: Window-Scaling Coupon-Collector Wall (Bilingual-14, Profile ON)
    if args.stage in ("a", "all"):
        print("\n=== STAGE L4-A: Window-Scaling Coupon-Collector Wall (Bilingual-14, Profile ON) ===", flush=True)
        scale_arms: list[tuple[str, int, dict[str, str]]] = [
            ("scale_ar", 0, {"LUCKSPEC_PROFILE": "1"}),
        ]
        for n in (2, 4, 6, 8):
            scale_arms.append((f"scale_unpruned_N{n}", n, {"LUCKSPEC_PROFILE": "1"}))
            scale_arms.append((f"scale_prune_N{n}", n, {"LUCKSPEC_MODE": "luckyspec_prune", "LUCKSPEC_PROFILE": "1"}))
            scale_arms.append((f"scale_full_N{n}", n, {"LUCKSPEC_MODE": "luckyspec_full", "LUCKSPEC_PROFILE": "1"}))
            scale_arms.append((f"scale_full_d55_N{n}", n, {"LUCKSPEC_MODE": "luckyspec_full_d55", "LUCKSPEC_PROFILE": "1"}))
        # Iso-expert MoE-Spec (trunc.) points on scaling curve
        scale_arms.append(("scale_moespec_B10_N2", 2, {"LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": "10", "LUCKSPEC_PROTECT": "0", "LUCKSPEC_PROFILE": "1"}))
        scale_arms.append(("scale_moespec_B14_N4", 4, {"LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": "14", "LUCKSPEC_PROTECT": "0", "LUCKSPEC_PROFILE": "1"}))
        scale_arms.append(("scale_moespec_B16_N6", 6, {"LUCKSPEC_MODE": "moespec_b16", "LUCKSPEC_PROFILE": "1"}))
        scale_arms.append(("scale_moespec_B16_N8", 8, {"LUCKSPEC_MODE": "moespec_b16", "LUCKSPEC_PROFILE": "1"}))

        for arm, spec_n, env_extra in scale_arms:
            key = f"{arm}__bilingual14"
            if key in all_res:
                print(f"[skip] {key}: {all_res[key]['dec_tps']} tok/s", flush=True)
                continue
            log_path = args.out_dir / f"srv_{arm}.log"
            proc, port, lf = start_llama_server(args.server_bin, args.model, args.mtp if spec_n > 0 else None, spec_n, env_extra, log_path)
            try:
                rec = run_slice(port, arm, "bilingual14", BILINGUAL_14, args.out_dir / "ckpt" / f"{key}.jsonl", max_tokens=256)
            finally:
                tel = stop_llama_server(proc, lf, log_path)
            rec["telemetry"] = tel
            all_res[key] = rec
            save()
            print(f"[DONE] {key}: dec={rec['dec_tps']} tok/s (EN={rec.get('en_tps')}, ZH={rec.get('zh_tps')}) tel={tel}", flush=True)

    # Stage L4-B: End-to-End Quality + Speed (Profile OFF)
    if args.stage in ("b", "all"):
        print("\n=== STAGE L4-B: End-to-End Quality & Speed (B14 + HE-164 + GSM8K-200 + MATH-100) ===", flush=True)
        he_items = load_humaneval_full(args.cache_dir, limit=args.he_limit)
        gsm_items = load_gsm8k_full(args.cache_dir, limit=args.gsm_limit)
        math_items = load_math500_full(args.cache_dir, limit=args.math_limit)
        full_benches = [
            ("bilingual14", BILINGUAL_14, 256),
            ("humaneval", he_items, 512),
            ("gsm8k", gsm_items, 512),
            ("math500", math_items, 1024),
        ]
        n4_benches = [
            ("bilingual14", BILINGUAL_14, 256),
            ("humaneval", he_items, 512),
            ("gsm8k", gsm_items, 512),
        ]

        eval_arms: list[tuple[str, int, dict[str, str], list[tuple[str, list[dict[str, Any]], int]]]] = [
            ("l4_plain_ar", 0, {}, full_benches),
            ("l4_unpruned_N2", 2, {}, full_benches),
            ("l4_moespec_B10_N2", 2, {"LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": "10", "LUCKSPEC_PROTECT": "0"}, full_benches),
            (
                "l4_probfloor_unsh_N2",
                2,
                {
                    "LUCKSPEC_PRUNE": "5", "LUCKSPEC_KMIN": "2", "LUCKSPEC_WMIN": "0.23", "LUCKSPEC_PROTECT": "1",
                    "LUCKSPEC_DG": "1", "LUCKSPEC_DG_ALG": "2", "LUCKSPEC_DG_ALPHA": "0.04", "LUCKSPEC_DG_MINP": "0.01",
                },
                full_benches,
            ),
            ("l4_luckyspec_prune_N2", 2, {"LUCKSPEC_MODE": "luckyspec_prune"}, full_benches),
            ("l4_luckyspec_full_N2", 2, {"LUCKSPEC_MODE": "luckyspec_full"}, full_benches),
            ("l4_luckyspec_full_d55_N2", 2, {"LUCKSPEC_MODE": "luckyspec_full_d55"}, full_benches),
            # Wider-window N=4 comparison (B14 + HE-164 + GSM8K-200)
            ("l4_unpruned_N4", 4, {}, n4_benches),
            ("l4_moespec_B14_N4", 4, {"LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": "14", "LUCKSPEC_PROTECT": "0"}, n4_benches),
            ("l4_luckyspec_prune_N4", 4, {"LUCKSPEC_MODE": "luckyspec_prune"}, n4_benches),
            ("l4_luckyspec_full_N4", 4, {"LUCKSPEC_MODE": "luckyspec_full"}, n4_benches),
        ]

        arm_filter = {x.strip() for x in args.arms.split(",") if x.strip()}
        for arm, spec_n, env_extra, benches in eval_arms:
            if arm_filter and arm not in arm_filter:
                continue
            needed = [(bn, items, mtok) for bn, items, mtok in benches if f"{arm}__{bn}" not in all_res]
            if not needed:
                print(f"[skip completed arm] {arm}", flush=True)
                continue
            log_path = args.out_dir / f"srv_{arm}.log"
            proc, port, lf = start_llama_server(args.server_bin, args.model, args.mtp if spec_n > 0 else None, spec_n, env_extra, log_path)
            try:
                for bn, items, mtok in needed:
                    key = f"{arm}__{bn}"
                    all_res[key] = run_slice(port, arm, bn, items, args.out_dir / "ckpt" / f"{key}.jsonl", max_tokens=mtok)
                    save()
            finally:
                tel = stop_llama_server(proc, lf, log_path)
            all_res[f"{arm}__telemetry"] = tel
            save()
            print(f"[DONE ARM] {arm} tel={tel}", flush=True)

    print(f"\n[ALL DONE] Saved L4 Qwen4-35B-A3B results to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
