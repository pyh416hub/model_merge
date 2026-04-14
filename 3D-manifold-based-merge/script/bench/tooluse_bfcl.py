from __future__ import annotations

import ast
import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import GenConfig, ModelConfig, env_info, generate_text, json_dump, load_hf_model_and_tokenizer, now_ts
from ..progress_util import piter


@dataclass
class BFCLConfig:
    dataset_name: str  # HF datasets id, if available
    split: str = "test"
    max_examples: int | None = None


def _strip_code_fences(s: str) -> str:
    m = re.search(r"```[\s\S]*?\n([\s\S]*?)```", s)
    return m.group(1).strip() if m else s.strip()


def _try_parse_json(obj_text: str) -> Any | None:
    obj_text = obj_text.strip()
    if not obj_text:
        return None
    try:
        return json.loads(obj_text)
    except Exception:
        return None


def _parse_python_call(expr: str) -> dict[str, Any] | None:
    """
    Parse a python-like function call: foo(a=1, b="x").
    Returns: {"name": str, "args": list, "kwargs": dict}
    """
    expr = expr.strip()
    try:
        node = ast.parse(expr, mode="eval").body
    except Exception:
        return None
    if not isinstance(node, ast.Call):
        return None
    name = None
    if isinstance(node.func, ast.Name):
        name = node.func.id
    elif isinstance(node.func, ast.Attribute):
        name = node.func.attr
    if not name:
        return None

    def lit(x):
        if isinstance(x, ast.Constant):
            return x.value
        return ast.unparse(x) if hasattr(ast, "unparse") else None

    args = [lit(a) for a in node.args]
    kwargs = {kw.arg: lit(kw.value) for kw in node.keywords if kw.arg is not None}
    return {"name": name, "args": args, "kwargs": kwargs}


def _normalize_call(pred_text: str) -> dict[str, Any] | None:
    """
    BFCL official eval uses AST matching. We implement a minimal structural matcher:
    - accept JSON dict with keys {name,args,kwargs} or {function,arguments}
    - accept python-like call string
    """
    s = _strip_code_fences(pred_text)
    j = _try_parse_json(s)
    if isinstance(j, dict):
        if "name" in j and ("args" in j or "kwargs" in j):
            return {"name": j.get("name"), "args": j.get("args", []), "kwargs": j.get("kwargs", {})}
        if "function" in j:
            return {"name": j.get("function"), "args": [], "kwargs": j.get("arguments", {})}
    # try find a line that looks like a call
    for line in s.splitlines():
        if "(" in line and ")" in line:
            call = _parse_python_call(line)
            if call:
                return call
    return _parse_python_call(s)


def _structural_match(pred: dict[str, Any] | None, gold: dict[str, Any] | None) -> bool:
    if not pred or not gold:
        return False
    if str(pred.get("name")) != str(gold.get("name")):
        return False
    # kwargs: allow permutation; strict key set and value equality
    pk = pred.get("kwargs") or {}
    gk = gold.get("kwargs") or {}
    if set(pk.keys()) != set(gk.keys()):
        return False
    for k in gk:
        if pk.get(k) != gk.get(k):
            return False
    # args: strict positional list equality
    pa = pred.get("args") or []
    ga = gold.get("args") or []
    return pa == ga


def load_bfcl(dataset_name: str, split: str):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("tool-use bench requires datasets: pip install datasets") from e
    ds = load_dataset(dataset_name)
    if split not in ds:
        split = list(ds.keys())[0]
    return ds[split]


def _prompt(item: dict[str, Any]) -> str:
    # BFCL entries usually include user prompt + tool schema. We keep generic.
    user = item.get("prompt") or item.get("query") or item.get("input") or ""
    tools = item.get("tools") or item.get("functions") or item.get("tool_schema") or ""
    return textwrap.dedent(
        f"""\
        You are a function calling assistant. Choose the correct function call.
        Return ONLY the function call (JSON or a single function call line).

        [Tools]
        {tools}

        [User]
        {user}
        """
    )


def _gold_call(item: dict[str, Any]) -> dict[str, Any] | None:
    # Try common gold fields.
    g = item.get("gold") or item.get("target") or item.get("answer") or item.get("call") or None
    if isinstance(g, str):
        j = _try_parse_json(g)
        if isinstance(j, dict):
            g = j
        else:
            return _normalize_call(g)
    if isinstance(g, dict):
        if "function" in g:
            return {"name": g.get("function"), "args": [], "kwargs": g.get("arguments", {})}
        if "name" in g:
            return {"name": g.get("name"), "args": g.get("args", []), "kwargs": g.get("kwargs", {})}
    return None


def run_bfcl_ast_like(
    model_cfg: ModelConfig,
    gen_cfg: GenConfig,
    cfg: BFCLConfig,
    *,
    out_dir: str | Path,
) -> dict[str, Any]:
    """
    Appendix B.3: BFCL tool-use evaluation.
    Official paper uses BFCL framework AST matching; here we provide a minimal structural matcher.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_hf_model_and_tokenizer(model_cfg)
    ds = load_bfcl(cfg.dataset_name, cfg.split)
    n_total = len(ds)
    n_run = min(n_total, int(cfg.max_examples)) if cfg.max_examples is not None else n_total

    correct = 0
    examples: list[dict[str, Any]] = []
    for i in piter(range(n_run), desc="bench tool-use: BFCL", unit="sample", total=n_run):
        item = dict(ds[i])
        prompt = _prompt(item)
        pred_text = generate_text(model, tok, prompt, gen_cfg)[0]
        pred = _normalize_call(pred_text)
        gold = _gold_call(item)
        ok = _structural_match(pred, gold)
        correct += int(ok)
        examples.append(
            {
                "example_id": str(item.get("id", i)),
                "pred_text": pred_text,
                "pred": pred,
                "gold": gold,
                "ok": ok,
                "subset": item.get("subset") or item.get("category") or item.get("split") or None,
            }
        )

    agg = {
        "task": f"bfcl:{cfg.dataset_name}",
        "metric": "ast_like_exact",
        "n_total": n_total,
        "n_eval": n_run,
        "accuracy": correct / max(n_run, 1),
        "gen": gen_cfg.__dict__,
        "model": model_cfg.__dict__,
        "env": env_info(),
        "timestamp": now_ts(),
        "note": "This is a minimal structural matcher, not the official BFCL AST evaluator.",
    }
    safe_name = cfg.dataset_name.replace("/", "__")
    json_dump(out_dir / f"{safe_name}_results.json", {"aggregate": agg, "examples": examples})
    return {"aggregate": agg, "examples": examples}

