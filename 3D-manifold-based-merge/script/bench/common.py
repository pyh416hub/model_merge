from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def ensure_dir(p: str | Path) -> Path:
    out = Path(p)
    out.mkdir(parents=True, exist_ok=True)
    return out


def jsonl_append(path: str | Path, obj: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def json_dump(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_jsonl_index(path: str | Path) -> dict[str, dict[str, Any]]:
    """Return a dict keyed by cache_key (string)."""
    p = Path(path)
    if not p.is_file():
        return {}
    idx: dict[str, dict[str, Any]] = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = obj.get("cache_key")
            if isinstance(k, str):
                idx[k] = obj
    return idx


@dataclass
class GenConfig:
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 0.95
    do_sample: bool = True
    num_return_sequences: int = 1
    eos_token_id: int | None = None
    pad_token_id: int | None = None


@dataclass
class ModelConfig:
    model_dir: str
    device: str = "cuda"
    torch_dtype: str = "auto"  # auto|float16|bfloat16|float32
    attn_implementation: str | None = None  # e.g. "sdpa"


def _dtype_from_str(s: str) -> torch.dtype | None:
    if s in ("auto", "", None):
        return None
    if not hasattr(torch, s):
        raise ValueError(f"unknown torch dtype: {s}")
    return getattr(torch, s)


def load_hf_model_and_tokenizer(cfg: ModelConfig):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError("bench requires transformers") from e

    dtype = _dtype_from_str(cfg.torch_dtype)
    tok = AutoTokenizer.from_pretrained(cfg.model_dir, use_fast=True)

    model_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    if cfg.attn_implementation:
        model_kwargs["attn_implementation"] = cfg.attn_implementation

    model = AutoModelForCausalLM.from_pretrained(cfg.model_dir, **model_kwargs)
    model.eval()

    dev = torch.device(cfg.device)
    model.to(dev)

    # Ensure pad_token_id exists for generation.
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    return model, tok


def make_cache_key(model_dir: str, task: str, gen: GenConfig, payload: dict[str, Any]) -> str:
    base = {
        "model": str(Path(model_dir).resolve()),
        "task": task,
        "gen": gen.__dict__,
        "payload": payload,
    }
    return _sha1(json.dumps(base, sort_keys=True, ensure_ascii=False))


@torch.inference_mode()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    gen: GenConfig,
) -> list[str]:
    inp = tokenizer(prompt, return_tensors="pt")
    inp = {k: v.to(model.device) for k, v in inp.items()}
    out = model.generate(
        **inp,
        max_new_tokens=int(gen.max_new_tokens),
        do_sample=bool(gen.do_sample),
        temperature=float(gen.temperature) if gen.do_sample else None,
        top_p=float(gen.top_p) if gen.do_sample else None,
        num_return_sequences=int(gen.num_return_sequences),
        eos_token_id=gen.eos_token_id if gen.eos_token_id is not None else tokenizer.eos_token_id,
        pad_token_id=gen.pad_token_id if gen.pad_token_id is not None else tokenizer.pad_token_id,
    )
    # out shape: (num_return_sequences, seq); decode only newly generated tokens.
    in_len = int(inp["input_ids"].shape[1])
    texts: list[str] = []
    for seq in out:
        texts.append(tokenizer.decode(seq[in_len:], skip_special_tokens=True))
    return texts


def batched(it: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for i in range(0, len(it), batch_size):
        yield it[i : i + batch_size]


def now_ts() -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime())


def env_info() -> dict[str, Any]:
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch": getattr(torch, "__version__", ""),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }

