#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .coding import run_mbpp
from .common import GenConfig, ModelConfig, json_dump, now_ts
from .ifeval import IFEvalConfig, run_ifeval
from .memory_ruler import RulerConfig, run_ruler_sub_em
from .tooluse_bfcl import BFCLConfig, run_bfcl_ast_like


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bench runner (transformers + HF datasets)")
    p.add_argument("--model", required=True, help="HF model directory (merged output)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch-dtype", default="auto")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--no-sample", action="store_true")
    p.add_argument("--out-dir", default="artifacts/bench_results")
    p.add_argument("--max-examples", type=int, default=None)

    p.add_argument("--run-mbpp", action="store_true")
    p.add_argument("--bon-n", type=int, default=4)

    p.add_argument("--run-ruler", action="store_true")
    p.add_argument("--ruler-dataset", default=None, help="HF dataset id, e.g. <org>/<name>")

    p.add_argument("--run-bfcl", action="store_true")
    p.add_argument("--bfcl-dataset", default=None, help="HF dataset id for BFCL Live/Non-live")

    p.add_argument("--run-ifeval", action="store_true")
    p.add_argument("--ifeval-dataset", default=None, help="HF dataset id for IFEval")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = ModelConfig(model_dir=str(Path(args.model).resolve()), device=args.device, torch_dtype=args.torch_dtype)
    gen_cfg = GenConfig(
        max_new_tokens=int(args.max_new_tokens),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        do_sample=not bool(args.no_sample),
    )

    summary: dict[str, Any] = {"timestamp": now_ts(), "model": model_cfg.__dict__, "gen": gen_cfg.__dict__}

    if args.run_mbpp:
        summary["mbpp"] = run_mbpp(
            model_cfg,
            gen_cfg,
            out_dir=out_dir / "coding",
            max_examples=args.max_examples,
            bon_n=int(args.bon_n),
        )["aggregate"]

    if args.run_ruler:
        if not args.ruler_dataset:
            raise SystemExit("--run-ruler requires --ruler-dataset")
        summary["ruler"] = run_ruler_sub_em(
            model_cfg,
            gen_cfg,
            RulerConfig(dataset_name=str(args.ruler_dataset), max_examples=args.max_examples),
            out_dir=out_dir / "memory",
        )["aggregate"]

    if args.run_bfcl:
        if not args.bfcl_dataset:
            raise SystemExit("--run-bfcl requires --bfcl-dataset")
        summary["bfcl"] = run_bfcl_ast_like(
            model_cfg,
            gen_cfg,
            BFCLConfig(dataset_name=str(args.bfcl_dataset), max_examples=args.max_examples),
            out_dir=out_dir / "tooluse",
        )["aggregate"]

    if args.run_ifeval:
        if not args.ifeval_dataset:
            raise SystemExit("--run-ifeval requires --ifeval-dataset")
        summary["ifeval"] = run_ifeval(
            model_cfg,
            gen_cfg,
            IFEvalConfig(dataset_name=str(args.ifeval_dataset), max_examples=args.max_examples),
            out_dir=out_dir / "ifeval",
        )["aggregate"]

    json_dump(out_dir / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

