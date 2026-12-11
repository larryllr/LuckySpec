#!/usr/bin/env python3
"""Full-Budget ("满血档") Stage 3 Multi-Model & Cross-Engine Evaluator (Paper 1).

Track 3A: Qwen3.8-35B-A3B (256E top-8 + 1 shared, NVFP4) on Basalt SM120 (`qwen35moe`).
          Full GSM8K-1319 + Full HumanEval-164 + Full MATH-500 + T in {4, 8, 12, 16} curve.
Track 3B: Standard vLLM / SGLang baselines on Qwen/Qwen3.5-35B-A3B (256E top-8+1) and
          Qwen/Qwen3-30B-A3B (128E top-8, pure GQA) in BF16/FP8 (AR, EAGLE-3/MTP/N-gram)
          plus cross-engine PyTorch `cospec_moe` Mode-5 / DriftGuard audit.
"""
from __future__ import annotations

import argparse
import json
import os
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
from eval.run_g4_full_125b import BILINGUAL_14, BasaltClient, run_benchmark_slice  # noqa: E402


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_openai_server(proc: subprocess.Popen[Any], port: int, model_name: str, log_path: Path, timeout_s: float = 300.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early ({proc.returncode}):\n{log_path.read_text(errors='replace')[-2500:]}")
        try:
            _ = http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {"model": model_name, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4, "temperature": 0.0},
                timeout=30.0,
            )
            print(f"[server:{model_name}] ready on :{port} in {time.time() - t0:.1f}s", flush=True)
            return
        except Exception:
            time.sleep(1.5)
    proc.kill()
    raise RuntimeError(f"Timeout waiting for {model_name} on :{port}")


def run_openai_bench(
    port: int,
    model_name: str,
    arm_name: str,
    bench_name: str,
    items: list[dict[str, Any]],
    ckpt_path: Path,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generic crash-safe OpenAI-compatible benchmark client (works for Basalt, vLLM, and SGLang)."""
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
                p = "Solve the following math word problem step by step. Put your final numeric answer inside \\boxed{}.\n\n" + item["q"]
            elif bench_name == "math500":
                p = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.\n\n" + item["q"]
            elif bench_name == "humaneval":
                p = (
                    "Complete the following Python function. Output ONLY a single ```python``` code block "
                    "containing the complete working function implementation.\n\n```python\n"
                    + item["prompt"]
                    + "```"
                )
            else:
                p = item["prompt"]

            payload: dict[str, Any] = {
                "model": model_name,
                "messages": [{"role": "user", "content": p}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 42,
            }
            if extra_body:
                payload.update(extra_body)

            t0 = time.perf_counter()
            res = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload=payload, timeout=600.0)
            wall_s = time.perf_counter() - t0
            ch = res["choices"][0]["message"]
            content = ch.get("content") or ""
            n_tok = int(res.get("usage", {}).get("completion_tokens", 0))

            ok: bool | None = None
            detail: str | None = None
            if bench_name == "gsm8k":
                ok, detail = grade_gsm8k(content, item["gold"])
            elif bench_name == "math500":
                ok, detail = grade_math500(content, item["gold"])
            elif bench_name == "humaneval":
                ok, detail = grade_humaneval(item["prompt"], content, item["test"], item["entry_point"])

            rec = {
                "id": iid,
                "cat": item.get("cat", bench_name),
                "ok": ok,
                "detail": detail,
                "n_tok": n_tok,
                "wall_s": wall_s,
                "wall_tps": round(n_tok / max(wall_s, 1e-9), 2),
            }
            done[iid] = rec
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()
            if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
                n_ok = sum(1 for v in done.values() if v["ok"] is True)
                tot_t = sum(v["n_tok"] for v in done.values())
                tot_s = sum(v["wall_s"] for v in done.values())
                print(f"  [{arm_name}/{bench_name}] {len(done)}/{len(items)} pass={n_ok} ({100*n_ok/max(1,len(done)):.1f}%) wall_tps={tot_t/max(tot_s,1e-9):.1f}", flush=True)

    rows = [done[it["id"]] for it in items if it["id"] in done]
    tot_t = sum(r["n_tok"] for r in rows)
    tot_s = sum(r["wall_s"] for r in rows)
    n_pass = sum(1 for r in rows if r["ok"] is True)
    res_summary: dict[str, Any] = {
        "arm": arm_name,
        "bench": bench_name,
        "n": len(rows),
        "pass": n_pass if rows and rows[0]["ok"] is not None else None,
        "acc_pct": round(100.0 * n_pass / len(rows), 2) if rows and rows[0]["ok"] is not None else None,
        "wall_tps": round(tot_t / max(tot_s, 1e-9), 2),
        "tot_toks": tot_t,
    }
    if bench_name == "bilingual14":
        en = [r for r in rows if r["cat"] != "zh_tech"]
        zh = [r for r in rows if r["cat"] == "zh_tech"]
        res_summary["en11_wall_tps"] = round(sum(r["n_tok"] for r in en) / max(1e-9, sum(r["wall_s"] for r in en)), 2)
        res_summary["zh_wall_tps"] = round(sum(r["n_tok"] for r in zh) / max(1e-9, sum(r["wall_s"] for r in zh)), 2)
    return res_summary


def run_basalt_35b(args: argparse.Namespace, all_res: dict[str, Any], save_fn: Any) -> None:
    """Track 3A: Qwen3.8-35B-A3B (256E top-8+1, NVFP4) on Basalt SM120 (`qwen35moe`)."""
    gsm_items = load_gsm8k_full(args.cache_dir, limit=args.gsm_limit or None)
    he_items = load_humaneval_full(args.cache_dir, limit=args.he_limit or None)
    math_items = load_math500_full(args.cache_dir, limit=args.math_limit or None)

    arms = [
        ("b35_plain_ar", 0, {}),
        ("b35_lossless", 8, {}),
        ("b35_safe", 8, {"BASALT_ROUTE2": "safe"}),
        ("b35_balanced", 8, {"BASALT_ROUTE2": "balanced"}),
        ("b35_turbo", 8, {"BASALT_ROUTE2": "turbo"}),
        ("b35_max", 8, {"BASALT_ROUTE2": "max"}),
        ("b35_moespec_B16", 8, {"BASALT_R2_PRUNE": "6", "BASALT_R2_BUDGET_B": "16", "BASALT_R2_PROTECT": "0"}),
        ("b35_judi_kl20", 8, {"BASALT_R2_PRUNE": "5", "BASALT_R2_KMIN": "2", "BASALT_R2_WMIN": "0.20", "BASALT_R2_PROTECT": "1", "BASALT_R2_DG": "1", "BASALT_R2_ALG": "1", "BASALT_R2_JUDI_KL": "2.0"}),
        ("b35_fsd_unshielded", 8, {"BASALT_R2_PRUNE": "5", "BASALT_R2_KMIN": "2", "BASALT_R2_WMIN": "0.23", "BASALT_R2_PROTECT": "1", "BASALT_R2_DG": "1", "BASALT_R2_ALG": "2", "BASALT_R2_ALPHA": "0.04", "BASALT_R2_MINP": "0.01"}),
    ]
    for arm_name, spec, env_extra in arms:
        benches = [
            ("bilingual14", BILINGUAL_14, 256),
            ("humaneval", he_items, 512),
            ("gsm8k", gsm_items, 512),
            ("math500", math_items, 1536),
        ]
        needed = [
            (bname, items, mtok)
            for bname, items, mtok in benches
            if not (f"{arm_name}__{bname}" in all_res and all_res[f"{arm_name}__{bname}"].get("n") == len(items))
        ]
        if not needed:
            print(f"  [skip completed arm] {arm_name}", flush=True)
            continue
        subprocess.run(["pkill", "-9", "-x", "basalt"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.4)
        port = free_port()
        env = os.environ.copy()
        for k in list(env.keys()):
            if k.startswith("BASALT_ROUTE2") or k.startswith("BASALT_R2_"):
                del env[k]
        env.update(env_extra)
        srv_log = args.out_dir / f"srv_{arm_name}.log"
        cmd = [
            str(args.basalt_bin), "serve", str(args.model_35b_basalt),
            "--port", str(port), "--max-context", "16384", "--parallel", "1",
            "--request-lines", "--spec", str(spec), "--kv", "int8",
        ]
        lf = srv_log.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            wait_openai_server(proc, port, "basalt", srv_log, timeout_s=180.0)
            cli = BasaltClient(port, srv_log, lf)
            for p in BILINGUAL_14[:3]:
                cli.query(p["prompt"], 32, enable_thinking=False)
            for bname, items, mtok in needed:
                all_res[f"{arm_name}__{bname}"] = run_benchmark_slice(
                    cli, arm_name, bname, items,
                    args.out_dir / "ckpt" / f"{arm_name}__{bname}.jsonl", mtok, enable_thinking=False,
                )
                save_fn()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            lf.close()


def run_engine_baseline(
    engine: str,
    hf_model: str,
    tag_prefix: str,
    spec_args: list[str],
    args: argparse.Namespace,
    all_res: dict[str, Any],
    save_fn: Any,
) -> None:
    """Launch a clean vLLM or SGLang OpenAI server on Blackwell G4 and benchmark Full HE/MATH/GSM8K."""
    gsm_items = load_gsm8k_full(args.cache_dir, limit=args.gsm_limit or None)
    he_items = load_humaneval_full(args.cache_dir, limit=args.he_limit or None)
    math_items = load_math500_full(args.cache_dir, limit=args.math_limit or None)

    benches = [
        ("bilingual14", BILINGUAL_14, 256),
        ("humaneval", he_items, 512),
        ("gsm8k", gsm_items, 512),
        ("math500", math_items, 1536),
    ]
    needed = [
        (bname, items, mtok)
        for bname, items, mtok in benches
        if not (f"{tag_prefix}__{bname}" in all_res and all_res[f"{tag_prefix}__{bname}"].get("n") == len(items))
    ]
    if not needed:
        print(f"  [skip completed engine arm] {tag_prefix}", flush=True)
        return

    port = free_port()
    srv_log = args.out_dir / f"srv_{tag_prefix}.log"
    if engine == "vllm":
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", hf_model, "--port", str(port),
            "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
            "--dtype", "bfloat16", "--trust-remote-code",
        ] + spec_args
    else:
        cmd = [
            sys.executable, "-m", "sglang.launch_server",
            "--model-path", hf_model, "--port", str(port),
            "--context-length", "16384", "--mem-fraction-static", "0.88",
            "--trust-remote-code",
        ] + spec_args

    lf = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    try:
        wait_openai_server(proc, port, hf_model, srv_log, timeout_s=480.0)
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
        for bname, items, mtok in needed:
            all_res[f"{tag_prefix}__{bname}"] = run_openai_bench(
                port, hf_model, tag_prefix, bname, items,
                args.out_dir / "ckpt" / f"{tag_prefix}__{bname}.jsonl", mtok, extra_body=extra,
            )
            save_fn()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        lf.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["basalt35b", "vllm30b", "sglang30b", "vllm35b", "sglang35b", "all"], default="all")
    ap.add_argument("--basalt-bin", type=Path, default=Path("/content/exsplit_work/basalt_exsplit/bin/basalt"))
    ap.add_argument("--model-35b-basalt", type=Path, default=Path("/content/models/Qwen3.8-35B-A3B-Distill-NVFP4.basalt"))
    ap.add_argument("--hf-30b", type=str, default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--hf-35b", type=str, default="Qwen/Qwen3.5-35B-A3B")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/paper1_outputs/multimodel"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/paper1_datasets"))
    ap.add_argument("--gsm-limit", type=int, default=0)
    ap.add_argument("--he-limit", type=int, default=0)
    ap.add_argument("--math-limit", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = args.out_dir / "summary_multimodel.json"
    all_res: dict[str, Any] = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}

    def save_fn() -> None:
        summary_file.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.track in ("basalt35b", "all"):
        run_basalt_35b(args, all_res, save_fn)
    if args.track in ("vllm30b", "all"):
        run_engine_baseline("vllm", args.hf_30b, "vllm_30b_ar", [], args, all_res, save_fn)
        run_engine_baseline(
            "vllm", args.hf_30b, "vllm_30b_ngram",
            ["--speculative-config", json.dumps({"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4})],
            args, all_res, save_fn,
        )
    if args.track in ("sglang30b", "all"):
        run_engine_baseline("sglang", args.hf_30b, "sglang_30b_ar", [], args, all_res, save_fn)
    if args.track in ("vllm35b", "all"):
        run_engine_baseline("vllm", args.hf_35b, "vllm_35b_ar", ["--quantization", "fp8"], args, all_res, save_fn)
    if args.track in ("sglang35b", "all"):
        run_engine_baseline("sglang", args.hf_35b, "sglang_35b_ar", ["--quantization", "fp8"], args, all_res, save_fn)
        run_engine_baseline(
            "sglang", args.hf_35b, "sglang_35b_mtp",
            ["--quantization", "fp8", "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "5", "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "6"],
            args, all_res, save_fn,
        )

    print(f"[DONE] Saved Stage 3 multi-model results to {summary_file}", flush=True)


if __name__ == "__main__":
    main()
