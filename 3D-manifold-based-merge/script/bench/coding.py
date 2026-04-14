from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import textwrap
import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import GenConfig, ModelConfig, env_info, generate_text, json_dump, load_hf_model_and_tokenizer, now_ts
from ..progress_util import piter


@dataclass
class CodingResult:
    example_id: str
    prompt: str
    generations: list[str]
    pass_at_1: bool
    bon_pass: bool  # Best-of-N (N=4) any pass
    error: str | None = None


def _extract_code_block(text: str) -> str:
    """
    Extract a python code block if present; otherwise return the raw text.
    This is a pragmatic extractor for MBPP-like outputs.
    """
    raw = text.strip()

    # Hard priority 1: first fenced code block.
    m = re.search(r"```(?:python)?\s*\n([\s\S]*?)```", raw, flags=re.I)
    if m:
        text = m.group(1).strip()
    else:
        # Hard priority 2: from first def onward.
        m2 = re.search(r"^\s*def\s+[A-Za-z_]\w*\s*\(", raw, flags=re.M)
        if m2:
            text = raw[m2.start() :].strip()
        else:
            text = raw

    # Remove obvious conversation tails frequently seen in instruction-tuned generations.
    text = re.split(r"\n(?:Human:|Assistant:|User:|Question:|System:)", text, maxsplit=1)[0]

    # Keep only content before common non-code continuation cues.
    for sep in (
        "\nPremise:",
        "\nAnswer:",
        "\nExplanation:",
        "\nThe result",
        "\nGiven ",
        "\nSure",
        "\nLet's ",
        "\nCan you",
        "\nWhat is the",
    ):
        if sep in text:
            text = text.split(sep, 1)[0].strip()
    # Handle inline contamination without newline, e.g. "...lengthPremise: ..."
    text = re.split(r"(?:Premise:|Hypothesis:|Human:|Assistant:|Question:|System:)", text, maxsplit=1)[0].strip()

    # Try to keep only top-level imports + the first function via AST.
    try:
        tree = ast.parse(text)
        kept_imports: list[str] = []
        first_func: str | None = None
        for node in tree.body:
            seg = ast.get_source_segment(text, node)
            if not seg:
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                kept_imports.append(seg)
            elif first_func is None and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first_func = seg
        if first_func:
            text = "\n\n".join([*kept_imports, first_func]).strip()
    except SyntaxError:
        # Fallback heuristic: keep lines until another function signature repeats.
        lines = text.splitlines()
        kept_lines: list[str] = []
        seen_first_def = False
        for ln in lines:
            if re.match(r"^\s*def\s+\w+\s*\(", ln):
                if seen_first_def and kept_lines and not kept_lines[-1].strip():
                    break
                seen_first_def = True
            kept_lines.append(ln)
        text = "\n".join(kept_lines).strip()
    # Final guard: keep only until the first likely non-code instruction line.
    lines = text.splitlines()
    kept: list[str] = []
    for ln in lines:
        s = ln.strip()
        if re.match(r"^(Write|Create|Implement|Answer)\b", s):
            break
        kept.append(ln)
    text = "\n".join(kept).strip()
    return _extract_first_function_block(text)


def _extract_first_function_block(code: str) -> str:
    """
    Heuristic repair when generation is contaminated:
    keep top imports + first complete function block only.
    """
    lines = code.splitlines()
    if not lines:
        return code

    import_lines: list[str] = []
    start = -1
    base_indent = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            if start < 0:
                import_lines.append(ln)
            continue
        if start < 0 and re.match(r"^(from\s+\S+\s+import\s+.+|import\s+\S+)", s):
            import_lines.append(ln)
            continue
        if re.match(r"^\s*def\s+[A-Za-z_]\w*\s*\(", ln):
            start = i
            base_indent = len(ln) - len(ln.lstrip(" "))
            break

    if start < 0:
        return code.strip()

    block: list[str] = []
    for j in range(start, len(lines)):
        ln = lines[j]
        s = ln.strip()
        indent = len(ln) - len(ln.lstrip(" "))
        # Handle " ... def xxx(" concatenated on the same line.
        if j >= start:
            inline_def = re.search(r"\sdef\s+[A-Za-z_]\w*\s*\(", ln)
            if inline_def and not re.match(r"^\s*def\s+[A-Za-z_]\w*\s*\(", ln):
                ln = ln[: inline_def.start()].rstrip()
                if ln:
                    block.append(ln)
                break
        if j > start and s and indent <= base_indent and re.match(r"^(def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*)", s):
            break
        if j > start and s.startswith("```"):
            break
        if j > start and re.match(r"^(Human:|Assistant:|User:|Question:|System:)", s):
            break
        if j > start and re.match(r"^(Write|Create|Implement|Answer)\b", s):
            break
        block.append(ln)

    merged = "\n".join([*import_lines, *block]).strip()
    return merged if merged else code.strip()


def _final_syntax_repair(code: str) -> str:
    """
    Best-effort syntax repair by trimming noisy tail lines until parseable.
    """
    cleaned = _extract_first_function_block(code).strip()
    if not cleaned:
        return cleaned
    lines = cleaned.splitlines()
    # Try progressively removing tail lines.
    for end in range(len(lines), 0, -1):
        candidate = "\n".join(lines[:end]).strip()
        if not candidate:
            continue
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue
    return cleaned


def _expected_func_names_from_tests(tests: str) -> list[str]:
    names: list[str] = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", tests):
        name = m.group(1)
        if name in {"assert", "print", "len", "range", "sum", "min", "max", "sorted", "abs", "all", "any"}:
            continue
        if name not in names:
            names.append(name)
    return names


def _align_code_to_tests(code: str, tests: str) -> str:
    """
    If tests call a function name different from generated function name,
    add a compatibility alias to reduce NameError failures.
    """
    expected = _expected_func_names_from_tests(tests)
    if not expected:
        return code
    try:
        tree = ast.parse(code)
        func_defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    except SyntaxError:
        # First try structural repair, then fallback regex.
        code = _extract_first_function_block(code)
        try:
            tree = ast.parse(code)
            func_defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        except SyntaxError:
            func_defs = re.findall(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", code, flags=re.M)
    if not func_defs:
        return code
    primary = func_defs[0]
    target: str | None = expected[0] if len(expected) == 1 else None

    # Prefer hard rename when there is a single expected callable in tests.
    if target and primary != target:
        pattern = rf"^(\s*def\s+){re.escape(primary)}(\s*\()"
        renamed = re.sub(pattern, rf"\1{target}\2", code, count=1, flags=re.M)
        if renamed != code:
            code = renamed
            primary = target
            try:
                tree2 = ast.parse(code)
                func_defs = [n.name for n in tree2.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            except SyntaxError:
                func_defs = re.findall(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", code, flags=re.M)
    aliases: list[str] = []
    for tgt in expected:
        if tgt != primary and tgt not in func_defs:
            aliases.append(f"{tgt} = {primary}")
    if not aliases:
        return code
    return code.rstrip() + "\n\n" + "\n".join(aliases) + "\n"


def _safe_python_exec(code: str, tests: str, timeout_s: int = 10) -> tuple[bool, str]:
    """
    Execute code + tests in a subprocess with a timeout.
    NOTE: This is not a perfect sandbox; intended for offline benchmarking.
    """
    # Build script without leading indentation; otherwise top-level imports may raise IndentationError.
    def _run_once(candidate_code: str) -> tuple[bool, str]:
        harness = (
        "import sys\n"
        "import json\n"
        "import math\n"
        "import heapq\n"
        "import itertools\n"
        "import functools\n"
        "import collections\n"
        "import bisect\n"
        "import statistics\n"
        "import re\n"
            "# user code\n"
            f"{candidate_code}\n"
            "# tests\n"
            f"{tests}\n"
            "print(json.dumps({'ok': True}))\n"
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "main.py"
            path.write_text(harness, encoding="utf-8")
            try:
                proc = subprocess.run(
                    ["python3", str(path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout_s,
                    check=False,
                    env={**os.environ, "PYTHONHASHSEED": "0"},
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            if proc.returncode != 0:
                return False, (proc.stderr.decode("utf-8", errors="ignore") or "runtime_error")[:2000]
            out = proc.stdout.decode("utf-8", errors="ignore").strip()
            return ("\"ok\": true" in out.lower()), out[-2000:]

    ok, msg = _run_once(code)
    if ok:
        return ok, msg
    if "SyntaxError" in msg:
        repaired = _final_syntax_repair(code)
        if repaired and repaired != code:
            return _run_once(repaired)
    return ok, msg


def _mbpp_prompt(item: dict[str, Any]) -> str:
    # HF datasets variants differ; support a few common keys.
    text = item.get("text") or item.get("prompt") or item.get("question") or ""
    # Make it explicit that we want python code only.
    return textwrap.dedent(
        f"""\
        Write ONLY valid Python code.
        Output must be a single function implementation (plus optional imports).
        Do not include markdown fences.
        Do not include explanations or extra text.

        {text}
        """
    )


def _mbpp_tests(item: dict[str, Any]) -> str:
    """
    MBPP provides tests in different formats. We try:
    - 'test_list' list[str] of asserts
    - 'test' str
    - 'tests' str
    """
    if isinstance(item.get("test_list"), list):
        return "\n".join(str(x) for x in item["test_list"])
    if isinstance(item.get("test"), str):
        return item["test"]
    if isinstance(item.get("tests"), str):
        return item["tests"]
    return ""


def load_mbpp(split: str = "test", subset: str | None = None):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("coding bench requires datasets: pip install datasets") from e

    # Most common: "mbpp" on HF. Some environments require "mbpp" without subset.
    ds = load_dataset("mbpp")
    if split not in ds:
        # fallback: first available split
        split = list(ds.keys())[0]
    return ds[split]


def run_mbpp(
    model_cfg: ModelConfig,
    gen_cfg: GenConfig,
    *,
    out_dir: str | Path,
    max_examples: int | None = None,
    bon_n: int = 4,
    timeout_s: int = 10,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_hf_model_and_tokenizer(model_cfg)

    ds = load_mbpp("test")
    n_total = len(ds)
    n_run = min(n_total, int(max_examples)) if max_examples is not None else n_total

    results: list[dict[str, Any]] = []
    pass1 = 0
    bon = 0

    gen_cfg = GenConfig(**{**gen_cfg.__dict__, "num_return_sequences": int(bon_n)})

    for idx in piter(range(n_run), desc="bench coding: MBPP", unit="sample", total=n_run):
        item = ds[idx]
        ex_id = str(item.get("task_id", idx))
        prompt = _mbpp_prompt(item)
        tests = _mbpp_tests(item)
        if not tests.strip():
            results.append(
                CodingResult(
                    example_id=ex_id,
                    prompt=prompt,
                    generations=[],
                    pass_at_1=False,
                    bon_pass=False,
                    error="missing_tests",
                ).__dict__
            )
            continue

        gens = generate_text(model, tok, prompt, gen_cfg)
        cleaned_gens = [_extract_first_function_block(_extract_code_block(g)) for g in gens]
        codes = [_align_code_to_tests(cg, tests) for cg in cleaned_gens]
        ok_list: list[bool] = []
        err_list: list[str] = []
        for c in codes:
            ok, msg = _safe_python_exec(c, tests, timeout_s=timeout_s)
            ok_list.append(ok)
            err_list.append(msg)

        p1 = bool(ok_list[0]) if ok_list else False
        b = any(ok_list)
        pass1 += int(p1)
        bon += int(b)

        results.append(
            {
                "example_id": ex_id,
                "prompt": prompt,
                "generations": cleaned_gens,
                "code": codes,
                "ok_list": ok_list,
                "err_tail": err_list,
                "pass_at_1": p1,
                "bon_pass": b,
            }
        )

    agg = {
        "task": "mbpp",
        "n_total": n_total,
        "n_eval": n_run,
        "pass_at_1": pass1 / max(n_run, 1),
        "bon_pass_rate": bon / max(n_run, 1),
        "bon_n": bon_n,
        "gen": gen_cfg.__dict__,
        "model": model_cfg.__dict__,
        "env": env_info(),
        "timestamp": now_ts(),
    }

    json_dump(out_dir / "mbpp_results.json", {"aggregate": agg, "examples": results})
    return {"aggregate": agg, "examples": results}

