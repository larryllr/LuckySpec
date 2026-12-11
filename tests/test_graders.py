"""Unit tests for exact GSM8K, MATH-500, and HumanEval subprocess graders."""
from __future__ import annotations

from eval.graders import grade_gsm8k, grade_humaneval, grade_math500


def test_gsm8k_grader_variants() -> None:
    assert grade_gsm8k("So she makes 9 * 2 = \\boxed{18}.", "18")[0] is True
    assert grade_gsm8k("Final calculation:\n#### 70,000", "70000")[0] is True
    assert grade_gsm8k("Answer is \\boxed{\\frac{3}{2}}", "1.5")[0] is True
    assert grade_gsm8k("Therefore \\boxed{12}", "18")[0] is False


def test_math500_nested_boxed_grader() -> None:
    assert grade_math500("Hence \\boxed{\\dfrac{3}{4}}.", "\\frac{3}{4}")[0] is True
    assert grade_math500("We obtain \\boxed{\\left(-\\frac{5}{2}\\right)}", "-2.5")[0] is False  # parens mismatch
    assert grade_math500("We obtain \\boxed{-\\frac{5}{2}}", "-2.5")[0] is True
    assert grade_math500("Result: \\boxed{2\\sqrt{3}}", "2\\sqrt{3}")[0] is True


def test_humaneval_subprocess_grader_pass_fail_timeout() -> None:
    prompt = "def add_two(a: int, b: int) -> int:\n    \"\"\"Return a + b.\"\"\"\n"
    test_code = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"

    ok, msg = grade_humaneval(prompt, "```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```", test_code, "add_two")
    assert ok is True and msg == "pass"

    ok2, msg2 = grade_humaneval(prompt, "```python\ndef add_two(a: int, b: int) -> int:\n    return a - b\n```", test_code, "add_two")
    assert ok2 is False and "AssertionError" in msg2

    ok3, msg3 = grade_humaneval(prompt, "```python\ndef add_two(a: int, b: int) -> int:\n    while True: pass\n```", test_code, "add_two", timeout_s=0.6)
    assert ok3 is False and msg3 == "timeout"
