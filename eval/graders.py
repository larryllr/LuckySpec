"""Exact, deterministic graders & cached dataset loaders for Full GSM8K-1319, Full HumanEval-164, and Full MATH-500."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Exact Math Graders (GSM8K + MATH-500)
# ---------------------------------------------------------------------------
def extract_last_boxed(text: str) -> str | None:
    """Brace-balanced extraction of the final \\boxed{...} expression."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
        if idx < 0:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth, i = 1, start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    return text[start : i - 1].strip() if depth == 0 else None


def normalize_latex_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:d|t)frac", r"\\frac", s)
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"\s+", "", s)
    # Strip trailing punctuation or units words if purely numeric prefix
    s = s.rstrip(".")
    return s


def parse_numeric(expr: str) -> float | None:
    s = normalize_latex_expr(expr).replace(",", "")
    if not s:
        return None
    m = re.fullmatch(r"([+-]?)\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m:
        sign, num, den = m.groups()
        try:
            v = float(Fraction(num) / Fraction(den))
            return -v if sign == "-" else v
        except Exception:
            try:
                v = float(num) / float(den)
                return -v if sign == "-" else v
            except Exception:
                return None
    if "/" in s and re.fullmatch(r"[+-]?\d+(?:\.\d+)?/[+-]?\d+(?:\.\d+)?", s):
        try:
            return float(Fraction(s))
        except Exception:
            return None
    try:
        return float(s)
    except Exception:
        return None


def grade_gsm8k(generated_text: str, gold_answer: str) -> tuple[bool, str | None]:
    """Grade a GSM8K generation against canonical gold numeric answer."""
    pred = extract_last_boxed(generated_text)
    if pred is None:
        m = re.findall(r"####\s*([^\n]+)", generated_text)
        if m:
            pred = m[-1].strip()
    if pred is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", generated_text)
        pred = nums[-1].replace(",", "").strip() if nums else None
    if pred is None:
        return False, None
    pn, gn = parse_numeric(pred), parse_numeric(gold_answer)
    if pn is not None and gn is not None:
        return math.isclose(pn, gn, rel_tol=1e-4, abs_tol=1e-4), pred
    return normalize_latex_expr(pred) == normalize_latex_expr(gold_answer), pred


def grade_math500(generated_text: str, gold_answer: str) -> tuple[bool, str | None]:
    """Grade a MATH-500 generation with nested \\boxed{} parsing + numeric/LaTeX normalization."""
    pred = extract_last_boxed(generated_text)
    if pred is None:
        m = re.findall(r"(?:final answer is|answer:|####)\s*([^\n.]+)", generated_text, flags=re.IGNORECASE)
        pred = m[-1].strip() if m else None
    if pred is None:
        return False, None
    p_norm = normalize_latex_expr(pred)
    g_norm = normalize_latex_expr(gold_answer)
    if p_norm == g_norm:
        return True, pred
    pn, gn = parse_numeric(pred), parse_numeric(gold_answer)
    if pn is not None and gn is not None and math.isfinite(pn) and math.isfinite(gn):
        if math.isclose(pn, gn, rel_tol=1e-4, abs_tol=1e-4):
            return True, pred
    # Optional SymPy fallback when installed on G4
    try:
        import sympy  # type: ignore
        from sympy.parsing.latex import parse_latex  # type: ignore

        e1 = sympy.simplify(parse_latex(pred))
        e2 = sympy.simplify(parse_latex(gold_answer))
        if sympy.simplify(e1 - e2) == 0:
            return True, pred
    except Exception:
        pass
    return False, pred


# ---------------------------------------------------------------------------
# Exact HumanEval Subprocess Execution Grader (pass@1)
# ---------------------------------------------------------------------------
def extract_python_solution(prompt: str, gen: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", gen, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for b in blocks:
            if f"def {entry_point}" in b:
                return prompt + "\n\n" + b
        b0 = blocks[0]
        return (prompt + "\n\n" + b0) if f"def {entry_point}" in b0 else (prompt + "\n" + b0)
    if f"def {entry_point}" in gen:
        return prompt + "\n\n" + gen
    return prompt + gen


def grade_humaneval(
    prompt: str,
    generated_text: str,
    test_code: str,
    entry_point: str,
    timeout_s: float = 6.0,
) -> tuple[bool, str]:
    """Execute official HumanEval unit tests in an isolated Python subprocess."""
    code = extract_python_solution(prompt, generated_text, entry_point)
    script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\nprint('__HE_PASS__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0 and "__HE_PASS__" in proc.stdout:
            return True, "pass"
        lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (lines[-1] if lines else f"rc={proc.returncode}")[:160]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Cached Dataset Loaders (HuggingFace datasets -> local JSONL cache)
# ---------------------------------------------------------------------------
def load_gsm8k_full(cache_dir: Path, limit: int | None = None) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "gsm8k_test_1319.jsonl"
    if not cache_file.exists():
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("openai/gsm8k", "main", split="test")
        with cache_file.open("w", encoding="utf-8") as f:
            for idx, row in enumerate(ds):
                ans_raw = row["answer"]
                m = re.findall(r"####\s*([^\n]+)", ans_raw)
                gold = m[-1].replace(",", "").strip() if m else ans_raw.strip()
                f.write(
                    json.dumps(
                        {"id": f"gsm8k_{idx:04d}", "q": row["question"], "gold": gold},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    items = [json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return items[:limit] if limit else items


def load_humaneval_full(cache_dir: Path, limit: int | None = None) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "humaneval_164.jsonl"
    if not cache_file.exists():
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("openai/openai_humaneval", split="test")
        with cache_file.open("w", encoding="utf-8") as f:
            for row in ds:
                f.write(
                    json.dumps(
                        {
                            "id": row["task_id"].replace("/", "_"),
                            "prompt": row["prompt"],
                            "test": row["test"],
                            "entry_point": row["entry_point"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    items = [json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return items[:limit] if limit else items


def load_math500_full(cache_dir: Path, limit: int | None = None, min_level: int = 1) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "math500_test.jsonl"
    if not cache_file.exists():
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        with cache_file.open("w", encoding="utf-8") as f:
            for idx, row in enumerate(ds):
                gold = str(row.get("answer") or extract_last_boxed(str(row.get("solution", ""))) or "").strip()
                f.write(
                    json.dumps(
                        {
                            "id": f"math_{idx:03d}",
                            "q": row["problem"],
                            "gold": gold,
                            "level": int(row.get("level", 3)),
                            "subject": str(row.get("subject", "")),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    items = [json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if min_level > 1:
        items = [x for x in items if int(x.get("level", 1)) >= min_level]
    return items[:limit] if limit else items
