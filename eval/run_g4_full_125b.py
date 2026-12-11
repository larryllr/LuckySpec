#!/usr/bin/env python3
"""Full-Budget ("满血档") Blackwell G4 Evaluator for Qwen3.8-125B (Paper 1 Stage 1 + Stage 2).

Key efficiency & rigor features:
  1. Zero-reload hot-switching via `BASALT_QFN_LIVE_CFG`: loads the 63.3 GiB 125B model ONCE
     and sweeps all speculative arms without model reload or CUDA-graph recapture overhead.
  2. Crash-safe per-problem JSONL checkpointing: any interrupted run resumes seamlessly at 0 wasted CU.
  3. Covers:
       - Stage 1: Full GSM8K-1319, Full HumanEval-164, Full MATH-500, Long-CoT Hard-100 (4K thinking),
                  and 14-prompt bilingual speed suite across Plain AR, Lossless(L1), Safe, Balanced,
                  Turbo, Max, MoE-Spec (top-B), JuDi (KL-only), and FSD (unshielded).
       - Stage 2: Window-scaling curve T in {1, 4, 8, 12, 16} with `BASALT_R2_PROFILE=1` per-layer
                  unique-expert telemetry |U_l(T)| + component ablations (Mode-7 no-L1, Mode-8 no-core-reuse,
                  protect=0/1/2, DG-only, Prune-only).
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

PAT_TG = re.compile(r"tg=([0-9]+)\s+([0-9.]+)t/s")
PAT_DL = re.compile(r"dl=([0-9.]+)")
PAT_MOE_PROF = re.compile(
    r"MoE profile: raw_uniq=([\d.]+) kept_uniq=([\d.]+) \(([\d.]+)%\) raw_ent=([\d.]+) kept_ent=([\d.]+) layers=(\d+) per_layer=\[([^\]]*)\]"
)
PAT_DG = re.compile(
    r"DriftGuard: relaxed=(\d+)/(\d+) accepted \(blk: red=(\d+) sharp=(\d+) prob=(\d+) consec=(\d+) ledger=(\d+), max_L=([\d.]+)\)"
)
PAT_TIMING = re.compile(
    r"(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = verify ([\d.]+).*?commit/emit ([\d.]+) \+ draft ([\d.]+)"
)

BILINGUAL_14: list[dict[str, str]] = [
    {"id": "code_edit_1", "cat": "code_edit", "prompt": "Refactor a Python LRUCache class to be thread-safe using `threading.RLock()` and add `stats()` returning hits/misses. Output only the Python code block."},
    {"id": "code_edit_2", "cat": "code_edit", "prompt": "Extend a thread-safe Python LRUCache with per-key `ttl_seconds=None` eviction on `get()`. Output only the Python code block."},
    {"id": "code_edit_3", "cat": "code_edit", "prompt": "Add `validate(self) -> None` and `to_dict(self) -> dict` to an EngineConfig dataclass checking positive limits and 0<=top_p<=1. Output only Python."},
    {"id": "humaneval_1", "cat": "humaneval", "prompt": "Write an O(n log n) Python function `longest_increasing_subsequence(nums: list[int]) -> list[int]` returning one actual LIS. Output only Python."},
    {"id": "humaneval_2", "cat": "humaneval", "prompt": "Write Dijkstra's shortest path in Python using `heapq`, returning `(float('inf'), [])` if unreachable. Output only Python."},
    {"id": "humaneval_3", "cat": "humaneval", "prompt": "Implement a Python `Trie` class with `insert`, `search` (`.` wildcard), and `count_prefix`. Output only Python."},
    {"id": "gsm8k_1", "cat": "gsm8k", "prompt": "Line A makes 240 widgets/hr for 6.5 hr, pauses 30m, then 2 hr at 80% speed (5% defective). Line B makes 180/hr for 8 hr (4% defective). Total good widgets?"},
    {"id": "gsm8k_2", "cat": "gsm8k", "prompt": "Stations X and Y are 420 km apart. Train 1 leaves X at 08:15 at 96 km/h. Train 2 leaves Y at 09:00 toward X at 114 km/h. Meet time and distance from X?"},
    {"id": "gsm8k_3", "cat": "gsm8k", "prompt": "Alex, Ben, and Cara split a $186 bill. Alex pays 25% more than Ben; Cara pays $12 less than Ben. How much does each pay?"},
    {"id": "json_1", "cat": "structured", "prompt": "Generate a valid OpenAPI 3.1.0 JSON spec for `/v1/models` and `/v1/chat/completions`. Output only JSON."},
    {"id": "json_2", "cat": "structured", "prompt": "Output a JSON array comparing 5 NVIDIA GPUs (L4, RTX 4090, A100-80GB, H100-SXM, RTX PRO 6000 Blackwell) with architecture, vram_gb, bandwidth_gbps, bf16_tflops."},
    {"id": "zh_code_1", "cat": "zh_tech", "prompt": "请用 Python 实现一个支持异步限流的令牌桶（TokenBucket），包含 `acquire(tokens=1)` 协程方法、突发容量上限与单调时钟补桶逻辑，并给出简洁中文注释。"},
    {"id": "zh_math_1", "cat": "zh_tech", "prompt": "甲乙两地相距 360 公里，货车从甲地出发时速 60 公里，1 小时后客车从乙地相向而行时速 90 公里。客车出发后几小时两车相遇？相遇点距离甲地多少公里？"},
    {"id": "zh_sys_1", "cat": "zh_tech", "prompt": "请用中文系统解释 Blackwell SM120 GPU 上超稀疏 MoE 投机解码验证窗口扩大时的集卡 HBM 带宽墙问题，并写出关键数学公式。"},
]

# Spec=8 hot-switchable arms (loaded ONCE via BASALT_QFN_LIVE_CFG!)
STAGE1_SPEC8_ARMS: dict[str, dict[str, Any]] = {
    "L1_lossless": {"route2": "off", "r2_profile": 0},
    "R2_safe": {"route2": "safe", "r2_profile": 0},
    "R2_balanced": {"route2": "balanced", "r2_profile": 0},
    "R2_turbo": {"route2": "turbo", "r2_profile": 0},
    "R2_max": {"route2": "max", "r2_profile": 0},
    "B_moespec_B19": {"route2": "off", "r2_prune": 6, "r2_budget_b": 19, "r2_protect": 0, "r2_profile": 0},
    "B_moespec_B16": {"route2": "off", "r2_prune": 6, "r2_budget_b": 16, "r2_protect": 0, "r2_profile": 0},
    "B_judi_kl20": {"route2": "off", "r2_prune": 5, "r2_kmin": 3, "r2_wmin": 0.19, "r2_protect": 1, "r2_dg": 1, "r2_alg": 1, "r2_judi_kl": 2.0},
    "B_fsd_unshielded": {"route2": "off", "r2_prune": 5, "r2_kmin": 2, "r2_wmin": 0.22, "r2_protect": 1, "r2_dg": 1, "r2_alg": 2, "r2_alpha": 0.04, "r2_minp": 0.01},
}

# Stage 2 ablations & scaling sweep configs (all hot-switchable inside spec=16 server!)
STAGE2_ABLATIONS: dict[str, dict[str, Any]] = {
    "ab_lossless": {"route2": "off", "r2_profile": 1},
    "ab_m5_safe_p2": {"route2": "safe", "r2_profile": 1},
    "ab_m5_safe_p0": {"route2": "safe", "r2_protect": 0, "r2_profile": 1},
    "ab_m7_no_l1": {"route2": "safe", "r2_prune": 7, "r2_profile": 1},
    "ab_m8_no_core_reuse": {"route2": "safe", "r2_prune": 8, "r2_profile": 1},
    "ab_moespec_B19": {"route2": "off", "r2_prune": 6, "r2_budget_b": 19, "r2_protect": 0, "r2_profile": 1},
    "ab_dg_only": {"route2": "balanced", "r2_prune": 0, "r2_profile": 1},
    "ab_prune_k3_only": {"route2": "balanced", "r2_dg": 0, "r2_profile": 1},
    "ab_balanced_full": {"route2": "balanced", "r2_profile": 1},
    "ab_max_full": {"route2": "max", "r2_profile": 1},
}


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def write_live_cfg(path: Path, cfg: dict[str, Any]) -> None:
    lines = [f"{k}={v}" for k, v in cfg.items()]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


def start_server(
    bin_path: Path,
    model_path: Path,
    spec: int,
    live_cfg_path: Path | None,
    log_path: Path,
    max_context: int = 16384,
) -> tuple[subprocess.Popen[Any], int, Any]:
    subprocess.run(["pkill", "-9", "-x", "basalt"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    port = free_port()
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith("BASALT_ROUTE2") or k.startswith("BASALT_R2_") or k == "BASALT_QFN_LIVE_CFG":
            del env[k]
    if live_cfg_path is not None:
        env["BASALT_QFN_LIVE_CFG"] = str(live_cfg_path)
    cmd = [
        str(bin_path), "serve", str(model_path),
        "--port", str(port),
        "--max-context", str(max_context),
        "--parallel", "1",
        "--request-lines",
        "--spec", str(spec),
        "--kv", "int8",
        "--ple-io", "ram",
        "--decode-timing",
    ]
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            lf.flush()
            lf.close()
            raise RuntimeError(f"basalt exited early ({proc.returncode}):\n{log_path.read_text(errors='replace')[-2000:]}")
        try:
            _ = http_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {"model": "basalt", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4, "temperature": 0.0},
                timeout=30.0,
            )
            print(f"[server] ready on :{port} in {time.time() - t0:.1f}s (spec={spec})", flush=True)
            return proc, port, lf
        except Exception:
            time.sleep(0.6)
    proc.kill()
    lf.close()
    raise RuntimeError("server startup timeout")


def stop_server(proc: subprocess.Popen[Any], lf: Any) -> None:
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


class BasaltClient:
    def __init__(self, port: int, srv_log: Path, lf: Any) -> None:
        self.port = port
        self.srv_log = srv_log
        self.lf = lf
        self.srv_off = 0
        self.elog_path: Path | None = None
        self.elog_off = 0

    def _find_elog(self) -> None:
        if self.elog_path is not None:
            return
        txt = self.srv_log.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            if "engine log:" in line:
                p = Path(line.split("engine log:")[1].strip())
                if p.exists():
                    self.elog_path = p
                    break

    def sync_offsets(self) -> None:
        self.lf.flush()
        self.srv_off = len(self.srv_log.read_text(encoding="utf-8", errors="replace"))
        self._find_elog()
        if self.elog_path and self.elog_path.exists():
            self.elog_off = self.elog_path.stat().st_size

    def query(self, prompt: str, max_tokens: int, enable_thinking: bool = False) -> dict[str, Any]:
        payload = {
            "model": "basalt",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        t0 = time.perf_counter()
        res = http_json(f"http://127.0.0.1:{self.port}/v1/chat/completions", payload=payload, timeout=600.0)
        wall_s = time.perf_counter() - t0
        time.sleep(0.02)
        self.lf.flush()
        full_s = self.srv_log.read_text(encoding="utf-8", errors="replace")
        chunk = full_s[self.srv_off :]
        self.srv_off = len(full_s)

        ch = res["choices"][0]["message"]
        content = ch.get("content") or ""
        reasoning = ch.get("reasoning_content") or ""
        n_tok = int(res.get("usage", {}).get("completion_tokens", 0))
        mt = PAT_TG.findall(chunk)
        md = PAT_DL.findall(chunk)
        dt, dtps = (int(mt[-1][0]), float(mt[-1][1])) if mt else (n_tok, n_tok / max(1e-9, wall_s))
        dl = float(md[-1]) if md else 0.0
        ds = dt / dtps if dtps > 0 else wall_s
        return {
            "content": content,
            "reasoning": reasoning,
            "n_tok": n_tok,
            "dec_toks": dt,
            "dec_tps": round(dtps, 2),
            "dec_s": ds,
            "wall_s": wall_s,
            "dl": dl,
        }

    def read_elog_telemetry(self) -> dict[str, Any]:
        self._find_elog()
        if not self.elog_path or not self.elog_path.exists():
            return {}
        raw = self.elog_path.read_bytes()
        etxt = raw[self.elog_off :].decode("utf-8", errors="replace")
        self.elog_off = len(raw)
        tel: dict[str, Any] = {}

        tm = PAT_TIMING.findall(etxt)
        if tm:
            w_sum = sum(int(r[0]) for r in tm)
            if w_sum > 0:
                tel["windows"] = w_sum
                tel["avg_T"] = round(sum(int(r[0]) * float(r[1]) for r in tm) / w_sum, 2)
                tel["tok_per_win"] = round(sum(int(r[0]) * float(r[2]) for r in tm) / w_sum, 2)
                tel["ms_per_win"] = round(sum(int(r[0]) * float(r[3]) for r in tm) / w_sum, 2)
                tel["verify_ms_per_win"] = round(sum(int(r[0]) * float(r[4]) for r in tm) / w_sum, 2)
                tel["draft_ms_per_win"] = round(sum(int(r[0]) * float(r[6]) for r in tm) / w_sum, 2)

        dg = PAT_DG.findall(etxt)
        if dg:
            rel = sum(int(r[0]) for r in dg)
            acc = sum(int(r[1]) for r in dg)
            tel["dg_relaxed"] = rel
            tel["dg_accepted"] = acc
            tel["dg_relaxed_pct"] = round(100.0 * rel / max(1, acc), 2)
            tel["dg_blk_red"] = sum(int(r[2]) for r in dg)
            tel["dg_blk_sharp"] = sum(int(r[3]) for r in dg)
            tel["dg_blk_prob"] = sum(int(r[4]) for r in dg)
            tel["dg_blk_consec"] = sum(int(r[5]) for r in dg)
            tel["dg_blk_ledger"] = sum(int(r[6]) for r in dg)
            tel["dg_max_L"] = round(max(float(r[7]) for r in dg), 2)

        mp = PAT_MOE_PROF.findall(etxt)
        if mp:
            tel["moe_raw_uniq"] = round(sum(float(r[0]) for r in mp) / len(mp), 2)
            tel["moe_kept_uniq"] = round(sum(float(r[1]) for r in mp) / len(mp), 2)
            tel["moe_kept_pct"] = round(sum(float(r[2]) for r in mp) / len(mp), 2)
            tel["moe_raw_ent"] = round(sum(float(r[3]) for r in mp) / len(mp), 2)
            tel["moe_kept_ent"] = round(sum(float(r[4]) for r in mp) / len(mp), 2)
            tel["moe_per_layer_last"] = mp[-1][6]
        return tel


def run_benchmark_slice(
    client: BasaltClient,
    arm_name: str,
    bench_name: str,
    items: list[dict[str, Any]],
    ckpt_path: Path,
    max_tokens: int,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Crash-safe per-item benchmark runner with live JSONL checkpointing."""
    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    client.sync_offsets()
    with ckpt_path.open("a", encoding="utf-8") as f_out:
        for idx, item in enumerate(items):
            iid = item["id"]
            if iid in done:
                continue
            if bench_name.startswith("gsm8k"):
                p = "Solve the following math word problem step by step. Put your final numeric answer inside \\boxed{}.\n\n" + item["q"]
            elif bench_name in ("math500", "math_hard_4k"):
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

            r = client.query(p, max_tokens=max_tokens, enable_thinking=enable_thinking)
            ok: bool | None = None
            detail: str | None = None
            if bench_name.startswith("gsm8k"):
                ok, detail = grade_gsm8k(r["content"], item["gold"])
            elif bench_name in ("math500", "math_hard_4k"):
                ok, detail = grade_math500(r["content"], item["gold"])
            elif bench_name == "humaneval":
                ok, detail = grade_humaneval(item["prompt"], r["content"], item["test"], item["entry_point"])

            rec = {
                "id": iid,
                "cat": item.get("cat", item.get("subject", bench_name)),
                "ok": ok,
                "detail": detail,
                "gold": item.get("gold"),
                "dec_toks": r["dec_toks"],
                "dec_s": r["dec_s"],
                "dec_tps": r["dec_tps"],
                "wall_s": r["wall_s"],
                "dl": r["dl"],
            }
            done[iid] = rec
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()
            if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
                n_ok = sum(1 for v in done.values() if v["ok"] is True)
                tot_dt = sum(v["dec_toks"] for v in done.values())
                tot_ds = sum(v["dec_s"] for v in done.values())
                tps = tot_dt / max(tot_ds, 1e-9)
                print(f"  [{arm_name}/{bench_name}] {len(done)}/{len(items)} pass={n_ok} ({100*n_ok/max(1,len(done)):.1f}%) tps={tps:.1f}", flush=True)

    tel = client.read_elog_telemetry()
    rows = [done[it["id"]] for it in items if it["id"] in done]
    tot_dt = sum(r["dec_toks"] for r in rows)
    tot_ds = sum(r["dec_s"] for r in rows)
    tot_ws = sum(r["wall_s"] for r in rows)
    n_pass = sum(1 for r in rows if r["ok"] is True)
    summary: dict[str, Any] = {
        "arm": arm_name,
        "bench": bench_name,
        "n": len(rows),
        "pass": n_pass if rows and rows[0]["ok"] is not None else None,
        "acc_pct": round(100.0 * n_pass / len(rows), 2) if rows and rows[0]["ok"] is not None else None,
        "dec_tps": round(tot_dt / max(tot_ds, 1e-9), 2),
        "wall_tps": round(tot_dt / max(tot_ws, 1e-9), 2),
        "avg_dl": round(sum(r["dl"] for r in rows) / max(1, len(rows)), 2),
        "tot_toks": tot_dt,
        "telemetry": tel,
    }
    if bench_name == "bilingual14":
        en = [r for r in rows if r["cat"] != "zh_tech"]
        zh = [r for r in rows if r["cat"] == "zh_tech"]
        summary["en11_tps"] = round(sum(r["dec_toks"] for r in en) / max(1e-9, sum(r["dec_s"] for r in en)), 2)
        summary["zh_tps"] = round(sum(r["dec_toks"] for r in zh) / max(1e-9, sum(r["dec_s"] for r in zh)), 2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("/content/exsplit_work/basalt_exsplit/bin/basalt"))
    ap.add_argument("--model", type=Path, default=Path("/content/models/Qwen3.8-FN-NVFP4-DQ6_K.basalt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/paper1_outputs/qwen125b"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/paper1_datasets"))
    ap.add_argument("--stage", choices=["stage1", "stage2", "plain_ar", "all"], default="all")
    ap.add_argument("--gsm-limit", type=int, default=0, help="0 = full 1319")
    ap.add_argument("--he-limit", type=int, default=0, help="0 = full 164")
    ap.add_argument("--math-limit", type=int, default=0, help="0 = full 500")
    ap.add_argument("--hard4k-limit", type=int, default=100, help="Level 4-5 MATH-500 thinking-4K slice")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = args.out_dir / "summary_125b.json"
    all_results: dict[str, Any] = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}

    gsm_items = load_gsm8k_full(args.cache_dir, limit=args.gsm_limit or None)
    he_items = load_humaneval_full(args.cache_dir, limit=args.he_limit or None)
    math_items = load_math500_full(args.cache_dir, limit=args.math_limit or None)
    hard4k_items = load_math500_full(args.cache_dir, limit=args.hard4k_limit, min_level=4)

    def save_summary() -> None:
        summary_file.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Full Plain AR baseline (spec=0)
    if args.stage in ("plain_ar", "all"):
        srv_log = args.out_dir / "srv_plain_ar.log"
        proc, port, lf = start_server(args.bin, args.model, spec=0, live_cfg_path=None, log_path=srv_log)
        try:
            cli = BasaltClient(port, srv_log, lf)
            for p in BILINGUAL_14[:3]:
                cli.query(p["prompt"], 32)
            for bname, items, mtok, thk in [
                ("bilingual14", BILINGUAL_14, 256, False),
                ("humaneval", he_items, 512, False),
                ("gsm8k", gsm_items, 512, False),
                ("math500", math_items, 1536, False),
            ]:
                k = f"plain_ar__{bname}"
                if k in all_results and all_results[k].get("n") == len(items):
                    print(f"  [skip completed] {k}", flush=True)
                    continue
                all_results[k] = run_benchmark_slice(
                    cli, "plain_ar", bname, items, args.out_dir / "ckpt" / f"{k}.jsonl", mtok, thk
                )
                save_summary()
        finally:
            stop_server(proc, lf)

    # 2. Stage 1: Single-load hot-switched spec=8 full benchmark suite
    if args.stage in ("stage1", "all"):
        live_cfg = args.out_dir / "live_spec8.cfg"
        write_live_cfg(live_cfg, STAGE1_SPEC8_ARMS["L1_lossless"])
        srv_log = args.out_dir / "srv_stage1_spec8.log"
        proc, port, lf = start_server(args.bin, args.model, spec=8, live_cfg_path=live_cfg, log_path=srv_log)
        try:
            cli = BasaltClient(port, srv_log, lf)
            for p in BILINGUAL_14[:5]:
                cli.query(p["prompt"], 48)
            for arm_name, cfg in STAGE1_SPEC8_ARMS.items():
                benches = [
                    ("bilingual14", BILINGUAL_14, 256, False),
                    ("humaneval", he_items, 512, False),
                    ("gsm8k", gsm_items, 512, False),
                    ("math500", math_items, 1536, False),
                ]
                # Long-horizon 4K thinking stress test on key comparison arms
                if arm_name in ("L1_lossless", "R2_safe", "R2_balanced", "B_judi_kl20", "B_fsd_unshielded"):
                    benches.append(("math_hard_4k", hard4k_items, 4096, True))
                needed = [
                    (bname, items, mtok, thk)
                    for bname, items, mtok, thk in benches
                    if not (f"{arm_name}__{bname}" in all_results and all_results[f"{arm_name}__{bname}"].get("n") == len(items))
                ]
                if not needed:
                    print(f"  [skip completed arm] {arm_name}", flush=True)
                    continue
                write_live_cfg(live_cfg, cfg)
                cli.query("Reply OK.", 16)  # 1 warmup to settle live cfg
                for bname, items, mtok, thk in needed:
                    all_results[f"{arm_name}__{bname}"] = run_benchmark_slice(
                        cli, arm_name, bname, items, args.out_dir / "ckpt" / f"{arm_name}__{bname}.jsonl", mtok, thk
                    )
                    save_summary()
        finally:
            stop_server(proc, lf)

    # 3. Stage 2: Window scaling T in {4, 8, 12, 16} + Per-Layer |U_l(T)| Profiling + Component Ablations
    if args.stage in ("stage2", "all"):
        live_cfg = args.out_dir / "live_stage2_spec16.cfg"
        write_live_cfg(live_cfg, {"route2": "off", "r2_profile": 1, "max_t": 8})
        srv_log = args.out_dir / "srv_stage2_spec16.log"
        proc, port, lf = start_server(args.bin, args.model, spec=16, live_cfg_path=live_cfg, log_path=srv_log)
        try:
            cli = BasaltClient(port, srv_log, lf)
            for p in BILINGUAL_14[:3]:
                cli.query(p["prompt"], 32)

            # 3a. T-scaling curve (T = 4, 8, 12, 16) with per-layer unique expert profiling
            for max_t in (4, 8, 12, 16):
                for tag, base_cfg in [
                    ("lossless", {"route2": "off", "r2_profile": 1}),
                    ("safe", {"route2": "safe", "r2_profile": 1}),
                    ("balanced", {"route2": "balanced", "r2_profile": 1}),
                    ("moespec_B36", {"route2": "off", "r2_prune": 6, "r2_budget_b": 36, "r2_protect": 0, "r2_profile": 1}),
                ]:
                    cfg = dict(base_cfg)
                    cfg["max_t"] = max_t
                    arm_key = f"tcurve_T{max_t}_{tag}"
                    if arm_key in all_results and all_results[arm_key].get("n") == len(BILINGUAL_14) and all_results[arm_key].get("telemetry"):
                        print(f"  [skip completed] {arm_key}", flush=True)
                        continue
                    write_live_cfg(live_cfg, cfg)
                    cli.query("Reply OK.", 16)
                    all_results[arm_key] = run_benchmark_slice(
                        cli, arm_key, "bilingual14", BILINGUAL_14,
                        args.out_dir / "ckpt" / f"{arm_key}.jsonl", 256, False
                    )
                    save_summary()

            # 3b. Component ablations at max_t=8 on bilingual14 + GSM8K-200 + HumanEval-164
            gsm200 = gsm_items[:200]
            for ab_name, base_cfg in STAGE2_ABLATIONS.items():
                cfg = dict(base_cfg)
                cfg["max_t"] = 8
                needed = [
                    (bname, items, mtok)
                    for bname, items, mtok in [
                        ("bilingual14", BILINGUAL_14, 256),
                        ("gsm8k_200", gsm200, 512),
                        ("humaneval", he_items, 512),
                    ]
                    if not (f"{ab_name}__{bname}" in all_results and all_results[f"{ab_name}__{bname}"].get("n") == len(items))
                ]
                if not needed:
                    print(f"  [skip completed ablation] {ab_name}", flush=True)
                    continue
                write_live_cfg(live_cfg, cfg)
                cli.query("Reply OK.", 16)
                for bname, items, mtok in needed:
                    all_results[f"{ab_name}__{bname}"] = run_benchmark_slice(
                        cli, ab_name, bname, items,
                        args.out_dir / "ckpt" / f"{ab_name}__{bname}.jsonl", mtok, False
                    )
                    save_summary()
        finally:
            stop_server(proc, lf)

    print(f"[DONE] Saved full 125B results to {summary_file}", flush=True)


if __name__ == "__main__":
    main()
