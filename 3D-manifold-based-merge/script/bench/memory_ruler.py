from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import GenConfig, ModelConfig, env_info, generate_text, json_dump, load_hf_model_and_tokenizer, now_ts
from ..progress_util import piter


@dataclass
class RulerConfig:
    dataset_name: str  # HF datasets repo id
    split: str = "test"
    # context lengths to evaluate; the underlying dataset may already contain length buckets.
    context_lengths: list[int] | None = None
    max_examples: int | None = None


def _substring_em(pred: str, gold: str) -> bool:
    p = (pred or "").strip().lower()
    g = (gold or "").strip().lower()
    if not g:
        return False
    return g in p


def _guess_fields(item: dict[str, Any]) -> tuple[str, str, str]:
    """
    Return (context, question, answer).
    RULER variants differ; try common names.
    """
    context = item.get("context") or item.get("document") or item.get("passage") or item.get("input") or ""
    question = item.get("question") or item.get("query") or item.get("prompt") or ""
    ans = item.get("answer") or item.get("answers") or item.get("gold") or item.get("target") or ""
    if isinstance(ans, list) and ans:
        ans = ans[0]
    return str(context), str(question), str(ans)


def _prompt(context: str, question: str) -> str:
    return textwrap.dedent(
        f"""\
        Answer the question using the given context. Return only the final answer.

        [Context]
        {context}

        [Question]
        {question}
        """
    )


def load_ruler(dataset_name: str, split: str = "test"):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("memory bench requires datasets: pip install datasets") from e

    ds = load_dataset(dataset_name)
    if split not in ds:
        split = list(ds.keys())[0]
    return ds[split]


def run_ruler_sub_em(
    model_cfg: ModelConfig,
    gen_cfg: GenConfig,
    cfg: RulerConfig,
    *,
    out_dir: str | Path,
) -> dict[str, Any]:
    """
    Appendix B.2: RULER evaluation; metric: substring exact match (sub_em).
    Note: dataset ids may vary on HF; cfg.dataset_name must be provided by user/runner defaults.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_hf_model_and_tokenizer(model_cfg)
    ds = load_ruler(cfg.dataset_name, cfg.split)
    n_total = len(ds)
    n_run = min(n_total, int(cfg.max_examples)) if cfg.max_examples is not None else n_total

    correct = 0
    examples: list[dict[str, Any]] = []

    for i in piter(range(n_run), desc="bench memory: RULER", unit="sample", total=n_run):
        item = ds[i]
        context, question, gold = _guess_fields(dict(item))
        prompt = _prompt(context, question)
        pred = generate_text(model, tok, prompt, gen_cfg)[0]
        ok = _substring_em(pred, gold)
        correct += int(ok)
        examples.append(
            {
                "example_id": str(item.get("id", i)),
                "gold": gold,
                "pred": pred,
                "ok": ok,
            }
        )

    agg = {
        "task": f"ruler:{cfg.dataset_name}",
        "metric": "sub_em",
        "n_total": n_total,
        "n_eval": n_run,
        "score": correct / max(n_run, 1),
        "gen": gen_cfg.__dict__,
        "model": model_cfg.__dict__,
        "env": env_info(),
        "timestamp": now_ts(),
    }
    safe_name = cfg.dataset_name.replace("/", "__")
    json_dump(out_dir / f"{safe_name}_results.json", {"aggregate": agg, "examples": examples})
    return {"aggregate": agg, "examples": examples}

