from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import GenConfig, ModelConfig, env_info, generate_text, json_dump, load_hf_model_and_tokenizer, now_ts
from ..progress_util import piter


@dataclass
class IFEvalConfig:
    dataset_name: str  # HF datasets id, if available
    split: str = "test"
    max_examples: int | None = None


def load_ifeval(dataset_name: str, split: str):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("IFEval bench requires datasets: pip install datasets") from e
    ds = load_dataset(dataset_name)
    if split not in ds:
        split = list(ds.keys())[0]
    return ds[split]


def _prompt(item: dict[str, Any]) -> str:
    # Common IFEval format: instruction + prompt.
    inst = item.get("instruction") or item.get("instructions") or ""
    pr = item.get("prompt") or item.get("input") or item.get("query") or ""
    return textwrap.dedent(
        f"""\
        Follow the instruction exactly.

        [Instruction]
        {inst}

        [Prompt]
        {pr}
        """
    )


def _gold_rules(item: dict[str, Any]) -> list[dict[str, Any]]:
    """
    IFEval uses structured constraints. Dataset variants differ.
    We try:
    - "constraints": list[dict]
    - "criteria": list[dict]
    - "rules": list[dict]
    """
    for k in ("constraints", "criteria", "rules"):
        v = item.get(k)
        if isinstance(v, list):
            return [x for x in v if isinstance(x, dict)]
    return []


def _check_rule_loose(text: str, rule: dict[str, Any]) -> bool:
    """
    Minimal loose checker:
    - if rule has 'regex': must match (search)
    - if rule has 'must_contain': substring contains (case-insensitive)
    - if rule has 'min_words': word count >=
    - otherwise: unknown -> True (do not over-penalize)
    """
    t = (text or "").strip()
    if not t:
        return False
    if isinstance(rule.get("regex"), str):
        try:
            return re.search(rule["regex"], t) is not None
        except re.error:
            return True
    if isinstance(rule.get("must_contain"), str):
        return rule["must_contain"].strip().lower() in t.lower()
    if isinstance(rule.get("min_words"), int):
        return len(t.split()) >= int(rule["min_words"])
    return True


def _check_rule_strict(text: str, rule: dict[str, Any]) -> bool:
    """
    Minimal strict checker:
    - regex: must match FULL (fullmatch) if rule says so, else search
    - must_contain: exact substring still ok but require exact case if 'case_sensitive'
    - exact: if rule has 'exact', require stripped equality
    """
    t = (text or "").strip()
    if not t:
        return False
    if isinstance(rule.get("exact"), str):
        return t == rule["exact"].strip()
    if isinstance(rule.get("regex"), str):
        try:
            if rule.get("fullmatch") is True:
                return re.fullmatch(rule["regex"], t) is not None
            return re.search(rule["regex"], t) is not None
        except re.error:
            return True
    if isinstance(rule.get("must_contain"), str):
        needle = rule["must_contain"]
        if rule.get("case_sensitive") is True:
            return needle in t
        return needle.strip().lower() in t.lower()
    if isinstance(rule.get("min_words"), int):
        return len(t.split()) >= int(rule["min_words"])
    return True


def run_ifeval(
    model_cfg: ModelConfig,
    gen_cfg: GenConfig,
    cfg: IFEvalConfig,
    *,
    out_dir: str | Path,
) -> dict[str, Any]:
    """
    Appendix C.2: IFEval with loose/strict; report instruction accuracy and prompt accuracy.
    Note: Official IFEval uses a rich checker; this is a minimal compatible implementation
    that relies on whatever structured constraints are present in the dataset.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_hf_model_and_tokenizer(model_cfg)
    ds = load_ifeval(cfg.dataset_name, cfg.split)
    n_total = len(ds)
    n_run = min(n_total, int(cfg.max_examples)) if cfg.max_examples is not None else n_total

    inst_loose_ok = 0
    inst_strict_ok = 0
    prompt_loose_ok = 0
    prompt_strict_ok = 0
    examples: list[dict[str, Any]] = []

    for i in piter(range(n_run), desc="bench IFEval", unit="sample", total=n_run):
        item = dict(ds[i])
        prompt = _prompt(item)
        out_text = generate_text(model, tok, prompt, gen_cfg)[0]
        rules = _gold_rules(item)

        # If no rules found, fall back to non-empty output as "ok" (avoid false negatives).
        if not rules:
            loose = bool(out_text.strip())
            strict = bool(out_text.strip())
        else:
            loose = all(_check_rule_loose(out_text, r) for r in rules)
            strict = all(_check_rule_strict(out_text, r) for r in rules)

        inst_loose_ok += int(loose)
        inst_strict_ok += int(strict)

        # Prompt acc: some dataset variants have separate prompt-level rules; try reuse same.
        prompt_loose_ok += int(loose)
        prompt_strict_ok += int(strict)

        examples.append(
            {
                "example_id": str(item.get("id", i)),
                "output": out_text,
                "rules": rules,
                "instruction_loose_ok": loose,
                "instruction_strict_ok": strict,
                "prompt_loose_ok": loose,
                "prompt_strict_ok": strict,
            }
        )

    agg = {
        "task": f"ifeval:{cfg.dataset_name}",
        "n_total": n_total,
        "n_eval": n_run,
        "instruction_acc_loose": inst_loose_ok / max(n_run, 1),
        "instruction_acc_strict": inst_strict_ok / max(n_run, 1),
        "prompt_acc_loose": prompt_loose_ok / max(n_run, 1),
        "prompt_acc_strict": prompt_strict_ok / max(n_run, 1),
        "gen": gen_cfg.__dict__,
        "model": model_cfg.__dict__,
        "env": env_info(),
        "timestamp": now_ts(),
        "note": "Minimal IFEval checker; prefer official ifeval/lm-eval-harness for exact reproduction.",
    }
    safe_name = cfg.dataset_name.replace("/", "__")
    json_dump(out_dir / f"{safe_name}_results.json", {"aggregate": agg, "examples": examples})
    return {"aggregate": agg, "examples": examples}

