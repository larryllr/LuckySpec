#!/usr/bin/env python3
"""
End-to-End L4 (SM89) Zero-Training Evaluator for LuckySpec v2 (CoPrune+ & DriftGuard+) on Strata.

Strictly Paper 1 verification-side scope (ZERO overlap with Paper 2 causal EchoRoute / draft stack):
  - Stage 0: Build Strata q4_lite (SM89/SM80) with `patch_strata_luckyspec_v2.py`, prepare Qwen4-35B-A3B
             UD-Q4_K_M + Q8_0 native MTP (auto-reusing Plan B's wise_a70 / draft_vocab_32k if present,
             or building a 100% zero-training static 32K vocab mask in 2s), warm 11.52 GB Engram PLE RAM cache,
             and build Red-Zone v1/v2 + Structural Math-Span Enter/Exit token masks.
  - Stage 1: Core CoPrune+ & DriftGuard+ Quality + Speed Matrix (B14 + HE-164 + GSM8K-100 + MATH-100)
             + GPU-Probe vs 1MB-CPU-Probe latency ablation + w_min(T) scaling across N in {2,4,6}.
  - Stage 2: CoPrune-Cost under real partial-VRAM PCIe Offload (`--expert-cache 6500`, ~40% VRAM / 60% PCIe).
  - Stage 3: Small-Batch Batch-CoPrune+ (`--batch 4` and `--batch 8` concurrent speculative serving).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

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

WORK = Path(os.environ.get("LS_V2_WORK", "/content/luckyspec_v2_work"))
STRATA_REPO = Path(os.environ.get("LS_V2_STRATA", str(WORK / "Strata")))
BUILD_DIR = STRATA_REPO / "build-q4lite-v2"
BIN = BUILD_DIR / "strata"
MODELS = WORK / "models"
TRUNK_GGUF = WORK / "qwen4-35b-a3b-trunk40.gguf"
PACK_DIR = WORK / "pack-trunk40"
PROFILE_BIN = WORK / "expert-profile.bin"
MTP_NATIVE = WORK / "mtp_native_rt"
OUT_DIR = WORK / "results_v2"
CACHE_DIR = WORK / "datasets"

PAT_MOE_V2 = re.compile(
    r"\[LuckySpec-MoE\]\s+calls=(\d+)\s+raw_uniq=([\d.]+)\s+kept_uniq=([\d.]+)\s+\(([\d.]+)%\)\s+"
    r"raw_ent=([\d.]+)\s+kept_ent=([\d.]+)\s+starved_pct=([\d.]+)(?:\s+raw_pcie=([\d.]+)\s+kept_pcie=([\d.]+))?"
)
PAT_DG_V2 = re.compile(
    r"\[LuckySpec-DG\]\s+relaxed=(\d+)/(\d+)\s+accepted\s+\(([\d.]+)%\)\s+blk:\s+red=(\d+)\s+ctx=(\d+)\s+"
    r"sharp=(\d+)\s+prob=(\d+)\s+consec=(\d+)\s+ledger=(\d+)\s+piv=(\d+)\s+probes:\s+gpu=(\d+)\s+cpu=(\d+)\s+max_L=([\d.]+)"
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [LS-v2] {msg}", flush=True)


def sh(cmd: list[str] | str, cwd: Path | None = None, check: bool = True) -> str:
    shell = isinstance(cmd, str)
    log(f"$ {cmd if shell else ' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=cwd, shell=shell, text=True, capture_output=True)
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        raise RuntimeError(f"cmd failed ({r.returncode}): {cmd}\n{out[-3000:]}")
    return out


def detect_cuda_arch() -> str:
    cc = subprocess.check_output(
        "nvidia-smi --query-gpu=compute_cap --format=csv,noheader", shell=True, text=True
    ).strip().splitlines()[0].strip()
    return cc.replace(".", "")


def parse_telemetry(stderr_txt: str) -> dict[str, Any]:
    tel: dict[str, Any] = {}
    m = list(PAT_MOE_V2.finditer(stderr_txt))
    if m:
        g = m[-1]
        tel["moe"] = {
            "calls": int(g.group(1)),
            "raw_uniq": float(g.group(2)),
            "kept_uniq": float(g.group(3)),
            "kept_uniq_pct": float(g.group(4)),
            "raw_ent": float(g.group(5)),
            "kept_ent": float(g.group(6)),
            "starved_pct": float(g.group(7)),
        }
        if g.group(8) is not None:
            tel["moe"]["raw_pcie"] = float(g.group(8))
            tel["moe"]["kept_pcie"] = float(g.group(9))
    m2 = list(PAT_DG_V2.finditer(stderr_txt))
    if m2:
        g = m2[-1]
        tel["dg"] = {
            "relaxed": int(g.group(1)),
            "accepted": int(g.group(2)),
            "relaxed_pct": float(g.group(3)),
            "blk_red": int(g.group(4)),
            "blk_ctx": int(g.group(5)),
            "blk_sharp": int(g.group(6)),
            "blk_prob": int(g.group(7)),
            "blk_consec": int(g.group(8)),
            "blk_ledger": int(g.group(9)),
            "pivot_truncs": int(g.group(10)),
            "gpu_probes": int(g.group(11)),
            "cpu_probes": int(g.group(12)),
            "max_L": float(g.group(13)),
        }
    return tel


def format_chat_qwen4(tok: Any, user_prompt: str) -> list[int]:
    text = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(text, parse_special=True)


def build_masks(tok: Any, n_vocab: int, out_dir: Path) -> dict[str, Path]:
    """Build v1 Red-Zone, v2 Quantifier-enhanced Red-Zone, and Structural Math Enter/Exit masks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "rz_v1": out_dir / "redzone_v1.bin",
        "rz_v2": out_dir / "redzone_v2.bin",
        "math_enter": out_dir / "math_enter.bin",
        "math_exit": out_dir / "math_exit.bin",
    }
    if all(p.exists() and p.stat().st_size == n_vocab for p in paths.values()):
        return paths

    red_chars = set("0123456789+-*/%=<>!&|^~()[]{}:;\\\"'`$#@\n\r\t")
    red_kw_v1 = {
        "not", "no", "never", "none", "null", "nil", "true", "false",
        "if", "else", "elif", "for", "while", "return", "break", "continue",
        "def", "class", "import", "from", "try", "except", "raise", "assert",
        "yield", "lambda", "pass", "in", "is", "and", "or", "with", "as",
        "const", "let", "var", "fn", "func", "async", "await", "boxed",
    }
    red_quant_v2 = {
        "half", "twice", "double", "triple", "quarter", "total", "sum",
        "difference", "product", "ratio", "percent", "more", "less", "fewer",
        "remaining", "left", "each", "every", "per", "times", "divided",
        "multiplied", "plus", "minus", "equals", "altogether", "combined", "average",
    }
    red_zh = set("０１２３４５６７８９不没非无否未别勿零一二三四五六七八九十百千万亿")

    m_v1 = bytearray(n_vocab)
    m_v2 = bytearray(n_vocab)
    m_ent = bytearray(n_vocab)
    m_ext = bytearray(n_vocab)
    for tid in range(n_vocab):
        try:
            s = tok.token_bytes(tid).decode("utf-8", errors="ignore")
        except Exception:
            s = ""
        is_v1 = False
        is_q = False
        if not s or (s.startswith("<|") and s.endswith("|>")):
            is_v1 = True
        else:
            lead = 0
            for ch in s:
                if ch in (" ", "\t"):
                    lead += 1
                else:
                    break
            if lead >= 2 or any(ch in red_chars or ch in red_zh for ch in s):
                is_v1 = True
            else:
                low = s.replace(" ", "").lower()
                if low in red_kw_v1:
                    is_v1 = True
                elif low in red_quant_v2:
                    is_q = True
        if is_v1:
            m_v1[tid] = 1
            m_v2[tid] = 1
        elif is_q:
            m_v2[tid] = 1
        # Structural math-span triggers (boxed / equation lines)
        if "boxed" in s or "=" in s or "$$" in s:
            m_ent[tid] = 1
        if "\n" in s or "}" in s:
            m_ext[tid] = 1

    paths["rz_v1"].write_bytes(bytes(m_v1))
    paths["rz_v2"].write_bytes(bytes(m_v2))
    paths["math_enter"].write_bytes(bytes(m_ent))
    paths["math_exit"].write_bytes(bytes(m_ext))
    log(
        f"[MASKS] rz_v1={sum(m_v1)}/{n_vocab} ({100*sum(m_v1)/n_vocab:.2f}%), "
        f"rz_v2={sum(m_v2)}/{n_vocab} ({100*sum(m_v2)/n_vocab:.2f}%), "
        f"math_enter={sum(m_ent)}, math_exit={sum(m_ext)}"
    )
    return paths


def build_zero_train_32k_vocab(tok: Any, n_vocab: int, out_path: Path) -> Path:
    """100% zero-training 32K static vocab filter (low-ID BPE merges + common CJK/code tokens)."""
    if out_path.exists() and out_path.stat().st_size == 32768 * 4:
        return out_path
    chosen: list[int] = []
    seen: set[int] = set()
    for tid in range(min(n_vocab, 22000)):
        chosen.append(tid)
        seen.add(tid)
    for tid in range(22000, n_vocab):
        if len(chosen) >= 32768:
            break
        try:
            s = tok.token_bytes(tid).decode("utf-8")
            if any(0x4E00 <= ord(c) <= 0x9FFF for c in s):
                chosen.append(tid)
                seen.add(tid)
        except Exception:
            pass
    for tid in range(n_vocab):
        if len(chosen) >= 32768:
            break
        if tid not in seen:
            chosen.append(tid)
            seen.add(tid)
    arr = np.asarray(sorted(chosen[:32768]), dtype=np.int32)
    out_path.write_bytes(arr.tobytes())
    log(f"[VOCAB] Built 100% zero-train 32K draft vocab -> {out_path}")
    return out_path


class StrataClient:
    def __init__(
        self,
        bin_path: Path,
        pack_dir: Path,
        trunk_gguf: Path,
        ple_gguf: Path,
        profile_bin: Path,
        extra_args: list[str],
        env_extra: dict[str, str] | None = None,
        expert_cache: str = "auto",
        max_ctx: int = 4096,
    ) -> None:
        cmd = [
            str(bin_path),
            "--pack", str(pack_dir),
            "--native", str(trunk_gguf),
            "--native-dense-gguf", str(trunk_gguf),
            "--ple-gguf", str(ple_gguf),
            "--expert-profile", str(profile_bin),
            "--expert-cache", str(expert_cache),
            "--prefill", "2048",
            "--max-context", str(max_ctx),
            "--kv", "int8",
            "--prompt-cache", "0",
            "--conversation-cache-mib", "0",
            "--suffix-draft", "0",
            "--vram-reserve-mib", "512",
            "--serve",
            *extra_args,
        ]
        env = os.environ.copy()
        for k in list(env):
            if k.startswith("LUCKSPEC_") or k.startswith("STRATA_LUCKSPEC_"):
                del env[k]
        env["STRATA_NO_ARENA_THP"] = "1"
        if env_extra:
            env.update({k: str(v) for k, v in env_extra.items()})
        self.stderr_path = OUT_DIR / f"stderr_{int(time.time()*1000)}.log"
        self.stderr_f = self.stderr_path.open("w", encoding="utf-8")
        log(f"[STRATA] cache={expert_cache} args={' '.join(extra_args)} env={env_extra or {}}")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_f, text=True, bufsize=1, env=env
        )
        t0 = time.time()
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                raise RuntimeError(f"strata exited before READY (rc={rc}):\n{self.stderr_path.read_text(errors='ignore')[-2000:]}")
            if line.startswith("READY"):
                log(f"[READY] {line.strip()} ({time.time()-t0:.1f}s)")
                break

    def gen(self, prompt_ids: list[int], max_new: int = 256) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        ids_s = ",".join(str(x) for x in prompt_ids)
        t0 = time.perf_counter()
        self.proc.stdin.write(f"GEN {max_new} ckpt=0 {ids_s}\n")
        self.proc.stdin.flush()
        toks: list[int] = []
        done = ""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"strata died during GEN:\n{self.stderr_path.read_text(errors='ignore')[-2000:]}")
            s = line.strip()
            if s.startswith("T "):
                toks.append(int(s.split()[1]))
            elif s.startswith("DONE "):
                done = s
                break
            elif s.startswith("ERR "):
                raise RuntimeError(f"strata ERR: {s}")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        p = done.split()
        return {
            "tokens": toks,
            "n_gen": int(p[1]),
            "prompt_ms": float(p[3]),
            "decode_ms": float(p[4]),
            "wall_ms": wall_ms,
            "draft_acc": int(p[6]) if len(p) > 6 else 0,
            "draft_off": int(p[7]) if len(p) > 7 else 0,
        }

    def close(self) -> str:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.terminate()
                self.proc.wait(timeout=5)
        self.stderr_f.close()
        return self.stderr_path.read_text(encoding="utf-8", errors="ignore")


def eval_b14(cli: StrataClient, tok: Any, arm_name: str, max_new: int = 256) -> dict[str, Any]:
    _ = cli.gen(format_chat_qwen4(tok, "Count from 1 to 10."), max_new=16)
    tot_t, tot_dm, tot_wm, tot_acc, tot_off = 0, 0.0, 0.0, 0, 0
    en_t, en_dm, zh_t, zh_dm = 0, 0.0, 0, 0.0
    for item in BILINGUAL_14:
        p = item["prompt"] if isinstance(item, dict) else str(item)
        cat = item.get("cat", "en") if isinstance(item, dict) else ("zh_tech" if any("\u4e00" <= c <= "\u9fff" for c in p) else "en")
        r = cli.gen(format_chat_qwen4(tok, p), max_new=max_new)
        tot_t += r["n_gen"]; tot_dm += r["decode_ms"]; tot_wm += r["wall_ms"]
        tot_acc += r["draft_acc"]; tot_off += r["draft_off"]
        if cat == "zh_tech":
            zh_t += r["n_gen"]; zh_dm += r["decode_ms"]
        else:
            en_t += r["n_gen"]; en_dm += r["decode_ms"]
    rounds = max(1, tot_t - tot_acc)
    return {
        "arm": arm_name,
        "bench": "bilingual14",
        "tot_toks": tot_t,
        "dec_tps": round(tot_t / max(tot_dm / 1000.0, 1e-6), 2),
        "wall_tps": round(tot_t / max(tot_wm / 1000.0, 1e-6), 2),
        "en_tps": round(en_t / max(en_dm / 1000.0, 1e-6), 2),
        "zh_tps": round(zh_t / max(zh_dm / 1000.0, 1e-6), 2),
        "acc_rate": round(tot_acc / max(tot_off, 1), 4),
        "tpw": round(tot_t / rounds, 3) if tot_off > 0 else 1.0,
    }


def eval_graded(
    cli: StrataClient,
    tok: Any,
    arm_name: str,
    bench: str,
    items: list[dict[str, Any]],
    ckpt_path: Path,
    max_new: int,
) -> dict[str, Any]:
    done: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[str(r["id"])] = r
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if not done:
        _ = cli.gen(format_chat_qwen4(tok, "Say ok."), max_new=8)

    with ckpt_path.open("a", encoding="utf-8") as fout:
        for idx, item in enumerate(items):
            iid = str(item["id"])
            if iid in done:
                continue
            if bench == "gsm8k":
                prompt = "Solve the following math word problem step by step. Put your final numeric answer inside \\boxed{}.\n\n" + item["q"]
            elif bench == "math500":
                prompt = "Solve the following math problem step by step. Put your final numeric answer inside \\boxed{}.\n\n" + item["q"]
            else:
                prompt = (
                    "Complete the following Python function. Output ONLY a single ```python``` code block "
                    "containing the complete working function implementation.\n\n```python\n"
                    + item["prompt"] + "```"
                )
            r = cli.gen(format_chat_qwen4(tok, prompt), max_new=max_new)
            text = tok.decode(r["tokens"])
            if bench == "gsm8k":
                ok, detail = grade_gsm8k(text, item["gold"])
            elif bench == "math500":
                ok, detail = grade_math500(text, item["gold"])
            else:
                ok, detail = grade_humaneval(item["prompt"], text, item["test"], item["entry_point"])
            rec = {
                "id": iid,
                "ok": bool(ok),
                "detail": str(detail),
                "dec_toks": r["n_gen"],
                "dec_ms": round(r["decode_ms"], 2),
                "wall_ms": round(r["wall_ms"], 2),
                "draft_acc": r["draft_acc"],
                "draft_off": r["draft_off"],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done[iid] = rec
            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                rows = [done[str(x["id"])] for x in items if str(x["id"]) in done]
                p = sum(1 for x in rows if x["ok"])
                tps = sum(x["dec_toks"] for x in rows) / max(sum(x["dec_ms"] for x in rows) / 1000.0, 1e-6)
                log(f"  [{arm_name} | {bench}] {len(rows)}/{len(items)} acc={p}/{len(rows)} ({100*p/len(rows):.1f}%) dec={tps:.1f} tok/s")

    rows = [done[str(x["id"])] for x in items]
    n_pass = sum(1 for x in rows if x["ok"])
    tot_t = sum(x["dec_toks"] for x in rows)
    tot_dm = sum(x["dec_ms"] for x in rows)
    tot_wm = sum(x["wall_ms"] for x in rows)
    return {
        "arm": arm_name,
        "bench": bench,
        "n": len(rows),
        "pass": n_pass,
        "acc_pct": round(100.0 * n_pass / max(len(rows), 1), 2),
        "tot_toks": tot_t,
        "dec_tps": round(tot_t / max(tot_dm / 1000.0, 1e-6), 2),
        "wall_tps": round(tot_t / max(tot_wm / 1000.0, 1e-6), 2),
    }


def eval_batch(
    cli: StrataClient,
    tok: Any,
    arm_name: str,
    batch_size: int,
    max_new: int = 128,
) -> dict[str, Any]:
    assert cli.proc.stdin is not None and cli.proc.stdout is not None
    _ = cli.gen(format_chat_qwen4(tok, "Hello!"), max_new=8)
    prompts = [format_chat_qwen4(tok, BILINGUAL_14[i % len(BILINGUAL_14)]["prompt"]) for i in range(batch_size)]
    t0 = time.perf_counter()
    active = set()
    for b, pids in enumerate(prompts):
        cli.proc.stdin.write(f"BGEN {b} {max_new} ckpt=0 {','.join(str(x) for x in pids)}\n")
        cli.proc.stdin.flush()
        while True:
            s = cli.proc.stdout.readline().strip()
            if s.startswith(f"BADM {b} "):
                if int(s.split()[2]) == 1:
                    active.add(b)
                break
            elif s.startswith("ERR "):
                raise RuntimeError(f"BGEN ERR: {s}")
    t_dec = time.perf_counter()
    slot_toks = {b: 0 for b in range(batch_size)}
    while active:
        s = cli.proc.stdout.readline().strip()
        if s.startswith("BT "):
            slot_toks[int(s.split()[1])] += 1
        elif s.startswith("BDONE "):
            p = s.split()
            b = int(p[1])
            slot_toks[b] = int(p[2])
            active.discard(b)
    t_end = time.perf_counter()
    tot = sum(slot_toks.values())
    return {
        "arm": arm_name,
        "batch": batch_size,
        "total_tokens": tot,
        "agg_dec_tps": round(tot / max(t_end - t_dec, 1e-6), 2),
        "agg_wall_tps": round(tot / max(t_end - t0, 1e-6), 2),
    }


def eval_batch_gsm(
    cli: StrataClient,
    tok: Any,
    batch_size: int,
    gsm_items: list[dict[str, Any]],
    max_new: int = 384,
) -> dict[str, Any]:
    assert cli.proc.stdin is not None and cli.proc.stdout is not None
    n_pass = 0
    n_tot = 0
    tot_toks = 0
    t_dec_tot = 0.0
    for start in range(0, len(gsm_items), batch_size):
        chunk = gsm_items[start : start + batch_size]
        if not chunk:
            break
        active = set()
        slot_toks: dict[int, list[int]] = {b: [] for b in range(len(chunk))}
        for b, item in enumerate(chunk):
            prompt = "Solve the following math word problem step by step. Put your final numeric answer inside \\boxed{}.\n\n" + item["q"]
            pids = format_chat_qwen4(tok, prompt)
            cli.proc.stdin.write(f"BGEN {b} {max_new} ckpt=0 {','.join(str(x) for x in pids)}\n")
            cli.proc.stdin.flush()
            while True:
                s = cli.proc.stdout.readline().strip()
                if s.startswith(f"BADM {b} "):
                    if int(s.split()[2]) == 1:
                        active.add(b)
                    break
                elif s.startswith("ERR "):
                    raise RuntimeError(f"BGEN ERR: {s}")
        t0 = time.perf_counter()
        while active:
            s = cli.proc.stdout.readline().strip()
            if s.startswith("BT "):
                p = s.split()
                slot_toks[int(p[1])].append(int(p[2]))
            elif s.startswith("BDONE "):
                b = int(s.split()[1])
                active.discard(b)
        t_dec_tot += max(time.perf_counter() - t0, 1e-6)
        for b, item in enumerate(chunk):
            txt = tok.decode(slot_toks[b])
            ok, _ = grade_gsm8k(txt, item["gold"])
            n_pass += int(bool(ok))
            n_tot += 1
            tot_toks += len(slot_toks[b])
    return {
        "gsm_n": n_tot,
        "gsm_pass": n_pass,
        "gsm_acc_pct": round(100.0 * n_pass / max(n_tot, 1), 2),
        "gsm_agg_dec_tps": round(tot_toks / max(t_dec_tot, 1e-6), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["0", "1", "2", "3", "all"], default="all")
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--offload-cache-slots", type=int, default=5120, help="VRAM expert cache slots for Stage 2 consumer-16GB PCIe offload (5120 = ~58.3%% coverage)")
    ap.add_argument("--offload-gsm-limit", type=int, default=100)
    ap.add_argument("--he-limit", type=int, default=164)
    ap.add_argument("--gsm-limit", type=int, default=100)
    ap.add_argument("--math-limit", type=int, default=100)
    args = ap.parse_args()

    for d in (WORK, MODELS, OUT_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "summary_l4_luckyspec_v2.json"
    res: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    def save() -> None:
        tmp = summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(summary_path)

    # Locate or build Strata + Qwen4-35B-A3B assets (auto-reuses Plan B's warm /content/* GGUFs/pack/mtp!)
    peer_candidates = [
        p for p in [
            Path(os.environ["LS_V2_PEER_WORK"]) if os.environ.get("LS_V2_PEER_WORK") else None,
            Path("/content/strata_ztrain"),
            Path("/content/strata_work"),
            Path("/content/ztrain_work"),
            Path("/content/echoroute_v2_work"),
            Path("/content/planb_work"),
            Path("/content"),
        ] if p is not None and p.exists()
    ]
    def find_existing(rel: str, default: Path, check_sub: str | None = None) -> Path:
        for base in peer_candidates:
            cand = base / rel
            if check_sub:
                if (cand / check_sub).exists():
                    return cand
            elif cand.exists():
                return cand
        return default

    trunk_gguf = find_existing("qwen4-35b-a3b-trunk40.gguf", TRUNK_GGUF)
    if not trunk_gguf.exists():
        for base in peer_candidates:
            hits = list(base.glob("*trunk40*.gguf"))
            if hits:
                trunk_gguf = hits[0]; break
    pack_dir = find_existing("pack-trunk40", PACK_DIR, check_sub="native_experts.txt")
    if not (pack_dir / "native_experts.txt").exists():
        for base in peer_candidates:
            hits = list(base.glob("*/native_experts.txt"))
            if hits:
                pack_dir = hits[0].parent; break
    # Always use standard uniform --no-base expert-profile.bin for Paper 1 (zero overlap with Paper 2 Zipf profile!)
    profile_bin = PROFILE_BIN
    mtp_native = find_existing("mtp_native_rt", MTP_NATIVE, check_sub="experts.bin")
    if not (mtp_native / "experts.bin").exists():
        for base in peer_candidates:
            hits = list(base.glob("*mtp*/experts.bin"))
            if hits:
                mtp_native = hits[0].parent; break
    log(f"[PATHS] trunk={trunk_gguf} pack={pack_dir} mtp={mtp_native}")

    if args.stage in ("0", "all") or not BIN.exists():
        sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "datasets", "gguf", "sympy"])
        if not (STRATA_REPO / ".git").exists():
            sh(["git", "clone", "--depth", "1", "https://github.com/Niko1221/Strata.git", str(STRATA_REPO)])
        sh([sys.executable, str(WORK / "patch_strata_luckyspec_v2.py"), str(STRATA_REPO), str(WORK / "luckyspec_v2_strata.cuh")])
        diff_txt = sh(["git", "-C", str(STRATA_REPO), "diff"])
        (OUT_DIR / "luckyspec_v2_strata_sm89.patch").write_text(diff_txt, encoding="utf-8")
        log(f"[PATCH] Exported luckyspec_v2_strata_sm89.patch ({len(diff_txt):,} bytes)")
        if not BIN.exists():
            arch = detect_cuda_arch()
            sh([
                "cmake", "-S", str(STRATA_REPO / "engine"), "-B", str(BUILD_DIR), "-G", "Ninja",
                "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_NATIVE_EXPERTS=ON",
                "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_BUILD_INKLING=OFF", "-DSTRATA_BUILD_INKLING2=OFF",
                f"-DCMAKE_CUDA_ARCHITECTURES={arch}", "-DSTRATA_GEOMETRY=q4_lite",
            ])
            sh(["cmake", "--build", str(BUILD_DIR), "--target", "strata", "-j", str(os.cpu_count() or 12)])

    # Locate or download Qwen4-35B-A3B UD-Q4_K_M shards + Q8_0 MTP
    ple_shard = None
    s1_shard = None
    for d in (*[p / "models" for p in peer_candidates], *peer_candidates, MODELS):
        if d.exists():
            hits2 = list(d.rglob("*UD-Q4_K_M-00002-of-00002.gguf"))
            hits1 = list(d.rglob("*UD-Q4_K_M-00001-of-00002.gguf"))
            if hits1 and hits2:
                s1_shard, ple_shard = hits1[0], hits2[0]
                log(f"[REUSE] Found warm GGUF shards: {s1_shard} & {ple_shard}")
                break
    from huggingface_hub import hf_hub_download
    if s1_shard is None or ple_shard is None:
        log("[HF] Downloading unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M shards...")
        s1_shard = Path(hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", local_dir=str(MODELS)))
        ple_shard = Path(hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", local_dir=str(MODELS)))
    if not trunk_gguf.exists():
        sh([sys.executable, str(STRATA_REPO / "terminal/tools/qwen4_split_gguf.py"), "--gguf", str(s1_shard), "--out", str(trunk_gguf)])
    if not (pack_dir / "native_experts.txt").exists():
        sh([sys.executable, str(STRATA_REPO / "terminal/tools/iq_pack.py"), "--gguf", str(trunk_gguf), "--out", str(pack_dir), "--compat-bf16"])
    if not profile_bin.exists():
        sh([sys.executable, str(STRATA_REPO / "terminal/tools/make_profile.py"), "--no-base", "--n-layer", "40", "--n-expert", "256", "--out", str(profile_bin)])
    if not (mtp_native / "experts.bin").exists():
        mtp_q8 = None
        for d in (*[p / "models" for p in peer_candidates], *peer_candidates, MODELS):
            hits = list(d.rglob("*mtp*Q8_0*.gguf")) if d.exists() else []
            if hits:
                mtp_q8 = hits[0]; break
        if mtp_q8 is None:
            mtp_q8 = Path(hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", local_dir=str(MODELS)))
        sh([sys.executable, str(STRATA_REPO / "terminal/tools/mtp_qwen4_rt.py"), "--gguf", str(mtp_q8), "--out", str(mtp_native)])

    # Warm 11.52 GB PLE shard into Linux RAM page cache
    t0 = time.time()
    with ple_shard.open("rb") as f:
        while f.read(32 * 1024 * 1024):
            pass
    log(f"[WARM-RAM] Pre-warmed {ple_shard.name} ({ple_shard.stat().st_size/1e9:.2f} GB) in {time.time()-t0:.1f}s")

    sys.path.insert(0, str(STRATA_REPO / "terminal/tools"))
    import strata_tokenizer as ST  # type: ignore
    tok = ST.Tokenizer.from_gguf(str(trunk_gguf))
    n_vocab = 248320
    masks = build_masks(tok, n_vocab, WORK / "masks")

    # Always use 100% zero-training Native MTP Q4 + static 32K vocab for clean Paper 1 evaluation
    # (or optionally reuse wise_a70 only if LS_V2_USE_WISE=1 is explicitly set)
    wise_a70 = find_existing("wise_ft_qwen4/wise_a70", WORK / "_none", check_sub="experts.bin")
    peer_dvocab = find_existing("harvest/draft_vocab_32k.bin", WORK / "_none")
    if os.environ.get("LS_V2_USE_WISE") == "1" and (wise_a70 / "experts.bin").exists() and peer_dvocab.exists():
        mtp_dir, dvocab_bin, drafter_tag = wise_a70, peer_dvocab, "LLR-MTP-32K (wise_a70)"
    else:
        dvocab_bin = build_zero_train_32k_vocab(tok, n_vocab, WORK / "draft_vocab_32k_ztrain.bin")
        mtp_dir, drafter_tag = mtp_native, "Native MTP Q4 + Zero-Train 32K"

    gpu_info = subprocess.check_output("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", shell=True, text=True).strip()
    res["_meta"] = {
        "gpu": gpu_info,
        "strata_commit": sh(["git", "-C", str(STRATA_REPO), "rev-parse", "--short", "HEAD"]).strip(),
        "drafter": drafter_tag,
        "offload_cache_slots": args.offload_cache_slots,
    }
    save()
    if args.stage == "0":
        log("[STAGE 0 DONE]")
        return

    mtp_n4 = ["--mtp", str(mtp_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_bin), "--spec", "5", "--spec-min-p", "0"]
    arm_filter = {x.strip() for x in args.arms.split(",") if x.strip()}

    env_v1_rz = {"STRATA_LUCKSPEC_REDZONE": str(masks["rz_v1"])}
    env_v2_rz = {
        "STRATA_LUCKSPEC_REDZONE": str(masks["rz_v2"]),
        "STRATA_LUCKSPEC_MATH_ENTER": str(masks["math_enter"]),
        "STRATA_LUCKSPEC_MATH_EXIT": str(masks["math_exit"]),
    }

    # --- STAGE 1: Core CoPrune+ & DriftGuard+ Quality + Speed + GPU-Probe Ablation ---
    if args.stage in ("1", "all"):
        log("=== STAGE 1: CoPrune+ & DriftGuard+ Showdown (B14 + HE-164 + GSM8K-100 + MATH-100) ===")
        he_items = load_humaneval_full(CACHE_DIR, limit=args.he_limit)
        gsm_items = load_gsm8k_full(CACHE_DIR, limit=args.gsm_limit)
        math_items = load_math500_full(CACHE_DIR, limit=args.math_limit)
        s1 = res.setdefault("stage1_core_v2", {})

        # 1a. Quick B14 micro-ablations (GPU probe vs CPU 1MB probe + w_min(T) scaling across N=2,4,6 + profiled |U|)
        micro_arms = [
            ("micro_unpruned_N4_prof", mtp_n4, {"LUCKSPEC_PROFILE": "1"}),
            ("micro_prune_v1_N4_prof", mtp_n4, {"LUCKSPEC_MODE": "luckyspec_prune", "LUCKSPEC_PROFILE": "1"}),
            ("micro_prune_v2_N4_prof", mtp_n4, {"LUCKSPEC_MODE": "luckyspec_prune_v2", "LUCKSPEC_PROFILE": "1"}),
            ("micro_full_v1_cpu_probe", mtp_n4, {**env_v1_rz, "LUCKSPEC_MODE": "luckyspec_full", "LUCKSPEC_DG_GPU_PROBE": "0"}),
            ("micro_full_v1_gpu_probe", mtp_n4, {**env_v1_rz, "LUCKSPEC_MODE": "luckyspec_full", "LUCKSPEC_DG_GPU_PROBE": "1"}),
            ("micro_full_v2_N4_prof", mtp_n4, {**env_v2_rz, "LUCKSPEC_MODE": "luckyspec_full_v2", "LUCKSPEC_PROFILE": "1"}),
            ("micro_prune_v2_N2_prof", ["--mtp", str(mtp_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_bin), "--spec", "3", "--spec-min-p", "0"], {"LUCKSPEC_MODE": "luckyspec_prune_v2", "LUCKSPEC_PROFILE": "1"}),
            ("micro_prune_v2_N6_prof", ["--mtp", str(mtp_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_bin), "--spec", "7", "--spec-min-p", "0"], {"LUCKSPEC_MODE": "luckyspec_prune_v2", "LUCKSPEC_PROFILE": "1"}),
        ]
        for aname, eargs, eenv in micro_arms:
            if arm_filter and aname not in arm_filter:
                continue
            if aname in s1:
                continue
            cli = StrataClient(BIN, pack_dir, trunk_gguf, ple_shard, profile_bin, eargs, env_extra=eenv)
            rec = eval_b14(cli, tok, aname)
            rec["tel"] = parse_telemetry(cli.close())
            s1[aname] = rec
            save()
            log(f"[MICRO] {aname}: dec={rec['dec_tps']} wall={rec['wall_tps']} tel={rec['tel']}")

        # 1b. Full 364-item graded arms (clean profiler OFF)
        graded_arms = [
            ("v2_unpruned_N4", mtp_n4, {}),
            ("v2_ls_prune_v1_N4", mtp_n4, {"LUCKSPEC_MODE": "luckyspec_prune"}),
            ("s1b_coprune_plus_safe", mtp_n4, {
                "LUCKSPEC_MODE": "luckyspec_prune_v2",
                "LUCKSPEC_K_ANCHOR": "8", "LUCKSPEC_KMIN": "3", "LUCKSPEC_K_TAIL": "2",
                "LUCKSPEC_WMIN": "0.18", "LUCKSPEC_POS_DECAY": "0.75", "LUCKSPEC_W_REF_T": "5",
                "LUCKSPEC_QSA_BOOST": "1", "LUCKSPEC_PROTECT": "2",
            }),
            ("s1b_luckyspec_v2_full", mtp_n4, {
                **env_v2_rz,
                "LUCKSPEC_MODE": "luckyspec_full_v2",
                "LUCKSPEC_K_ANCHOR": "8", "LUCKSPEC_KMIN": "3", "LUCKSPEC_K_TAIL": "1",
                "LUCKSPEC_WMIN": "0.22", "LUCKSPEC_POS_DECAY": "0.75", "LUCKSPEC_W_REF_T": "5",
                "LUCKSPEC_QSA_BOOST": "1", "LUCKSPEC_PROTECT": "2",
                "LUCKSPEC_DG_GPU_PROBE": "1", "LUCKSPEC_DG_CTX": "1", "LUCKSPEC_PIVOT_MARGIN": "1.2",
            }),
            ("v2_ls_full_v1_N4", mtp_n4, {**env_v1_rz, "LUCKSPEC_MODE": "luckyspec_full", "LUCKSPEC_DG_GPU_PROBE": "0"}),
        ]
        for aname, eargs, eenv in graded_arms:
            if arm_filter and aname not in arm_filter:
                continue
            needed = [
                (bn, items, mn)
                for bn, items, mn in [("humaneval", he_items, 512), ("gsm8k", gsm_items, 512), ("math500", math_items, 1024)]
                if f"{aname}__{bn}" not in s1
            ]
            if not needed and f"{aname}__bilingual14" in s1:
                continue
            cli = StrataClient(BIN, pack_dir, trunk_gguf, ple_shard, profile_bin, eargs, env_extra=eenv)
            if f"{aname}__bilingual14" not in s1:
                s1[f"{aname}__bilingual14"] = eval_b14(cli, tok, aname)
                save()
            for bn, items, mn in needed:
                s1[f"{aname}__{bn}"] = eval_graded(cli, tok, aname, bn, items, OUT_DIR / "ckpt" / f"{aname}__{bn}.jsonl", mn)
                save()
            s1[f"{aname}__tel"] = parse_telemetry(cli.close())
            save()
            log(f"[DONE S1 ARM] {aname} tel={s1[f'{aname}__tel']}")

    # --- STAGE 2: CoPrune-Cost under REAL Partial-VRAM PCIe Offload ---
    if args.stage in ("2", "all"):
        log(f"=== STAGE 2: CoPrune-Cost Under Consumer-16GB PCIe Offload (--expert-cache {args.offload_cache_slots} slots) ===")
        s2 = res.setdefault("stage2_offload_cost", {})
        gsm_items = load_gsm8k_full(CACHE_DIR, limit=args.offload_gsm_limit)
        off_arms = [
            ("offload_ar", ["--spec", "2"], {"STRATA_ROUTE_TAIL_SKIP": "0"}, False),
            ("offload_unpruned_N4", mtp_n4, {"STRATA_ROUTE_TAIL_SKIP": "0", "LUCKSPEC_PROFILE": "1"}, True),
            ("offload_strata_tailskip", mtp_n4, {"STRATA_ROUTE_TAIL_SKIP": "6", "LUCKSPEC_PROFILE": "1"}, True),
            ("offload_moespec_B14", mtp_n4, {"STRATA_ROUTE_TAIL_SKIP": "0", "LUCKSPEC_MODE": "moespec_b14", "LUCKSPEC_PROFILE": "1"}, True),
            ("offload_coprune_uniform", mtp_n4, {"STRATA_ROUTE_TAIL_SKIP": "0", "LUCKSPEC_MODE": "luckyspec_cost_v2", "LUCKSPEC_RES_COST": "1.0", "LUCKSPEC_PROFILE": "1"}, True),
            ("offload_coprune_cost_bal", mtp_n4, {"STRATA_ROUTE_TAIL_SKIP": "0", "LUCKSPEC_MODE": "luckyspec_prune_v2", "LUCKSPEC_WMIN": "0.30", "LUCKSPEC_RES_COST": "0.65", "LUCKSPEC_PROFILE": "1"}, True),
            ("offload_coprune_cost", mtp_n4, {"STRATA_ROUTE_TAIL_SKIP": "0", "LUCKSPEC_MODE": "luckyspec_cost_v2", "LUCKSPEC_RES_COST": "0.0", "LUCKSPEC_PROFILE": "1"}, True),
            ("offload_coprune_cost_hi", mtp_n4, {"STRATA_ROUTE_TAIL_SKIP": "0", "LUCKSPEC_MODE": "luckyspec_cost_v2", "LUCKSPEC_RES_COST": "0.0", "LUCKSPEC_K_ANCHOR": "3", "LUCKSPEC_KMIN": "1", "LUCKSPEC_WMIN": "0.40", "LUCKSPEC_PROFILE": "1"}, True),
        ]
        for aname, eargs, eenv, run_gsm in off_arms:
            if arm_filter and aname not in arm_filter:
                continue
            gsm_key = f"{aname}__gsm8k"
            if f"{aname}__bilingual14" in s2 and ((not run_gsm) or gsm_key in s2):
                continue
            cli = StrataClient(
                BIN, pack_dir, trunk_gguf, ple_shard, profile_bin, eargs,
                env_extra=eenv, expert_cache=str(args.offload_cache_slots),
            )
            if f"{aname}__bilingual14" not in s2:
                s2[f"{aname}__bilingual14"] = eval_b14(cli, tok, aname)
                save()
            if run_gsm and gsm_key not in s2:
                s2[gsm_key] = eval_graded(cli, tok, aname, "gsm8k", gsm_items, OUT_DIR / "ckpt" / f"{aname}__gsm8k.jsonl", 512)
                save()
            s2[f"{aname}__tel"] = parse_telemetry(cli.close())
            save()
            gsm_s = f"{s2[gsm_key]['pass']}/{s2[gsm_key]['n']} ({s2[gsm_key]['acc_pct']}%)" if run_gsm else "n/a"
            log(f"[DONE S2] {aname}: B14={s2[f'{aname}__bilingual14']['dec_tps']} GSM={gsm_s} tel={s2[f'{aname}__tel']}")

    # --- STAGE 3: Small-Batch Batch-CoPrune+ (B=4 and B=8 Concurrent Serving) ---
    if args.stage in ("3", "all"):
        log("=== STAGE 3: Small-Batch Batch-CoPrune+ (B=4 and B=8) ===")
        s3 = res.setdefault("stage3_batch_coprune", {})
        gsm_batch = load_gsm8k_full(CACHE_DIR, limit=24)
        for B in (4, 8):
            bmtp = ["--batch", str(B), "--batch-mtp", *mtp_n4]
            batch_arms = [
                (f"batch_ar_B{B}", ["--batch", str(B), "--spec", "2"], {}),
                (f"batch_unpruned_B{B}", bmtp, {"LUCKSPEC_BATCH": "1", "LUCKSPEC_PROFILE": "1"}),
                (f"batch_moespec_B{B}", bmtp, {"LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": str(20 if B == 4 else 33), "LUCKSPEC_PROTECT": "0", "LUCKSPEC_BATCH": "1", "LUCKSPEC_PROFILE": "1"}),
                (f"batch_coprune_plus_B{B}", bmtp, {"LUCKSPEC_MODE": "luckyspec_batch_v2", "LUCKSPEC_PROFILE": "1"}),
                (f"batch_coprune_plus_aggr_B{B}", bmtp, {"LUCKSPEC_MODE": "luckyspec_batch_v2", "LUCKSPEC_K_ANCHOR": "4", "LUCKSPEC_KMIN": "1", "LUCKSPEC_WMIN": "0.35", "LUCKSPEC_PROFILE": "1"}),
                *([(f"batch_coprune_exact_anc_B4", bmtp, {"LUCKSPEC_MODE": "luckyspec_batch_v2", "LUCKSPEC_K_ANCHOR": "8", "LUCKSPEC_KMIN": "1", "LUCKSPEC_WMIN": "0.25", "LUCKSPEC_PROFILE": "1"})] if B == 4 else []),
            ]
            for aname, eargs, eenv in batch_arms:
                if arm_filter and aname not in arm_filter:
                    continue
                if aname in s3:
                    continue
                cli = StrataClient(BIN, pack_dir, trunk_gguf, ple_shard, profile_bin, eargs, env_extra=eenv)
                rec = eval_batch(cli, tok, aname, B, max_new=128)
                rec.update(eval_batch_gsm(cli, tok, B, gsm_batch[: (16 if B == 4 else 24)], max_new=384))
                rec["tel"] = parse_telemetry(cli.close())
                s3[aname] = rec
                save()
                log(f"[DONE S3] {aname}: agg_dec={rec['agg_dec_tps']} gsm={rec['gsm_pass']}/{rec['gsm_n']} ({rec['gsm_acc_pct']}%) gsm_tps={rec['gsm_agg_dec_tps']} tel={rec['tel']}")

    log(f"[ALL DONE] Results saved to {summary_path}")


if __name__ == "__main__":
    main()
