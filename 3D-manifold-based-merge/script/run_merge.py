#!/usr/bin/env python3
"""CLI：extract-deltas / merge / eval-geometry。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from .config import (
    DEFAULT_ENERGY_KEEP,
    DEFAULT_JOINT_ENERGY_KEEP,
    DEFAULT_PARAM_REGEX,
    DEFAULT_PRUNE_THRESHOLD,
    DEFAULT_TOPK_SINGULAR,
    MergeParams,
)
from .delta_extract import (
    filter_param_keys,
    load_delta_bundle,
    load_hf_state_dict,
    merge_extract_payload_with_resume,
    save_delta_bundle,
)
from .eval_geometry import layer_geometry_with_coeffs, print_geometry_json, report_layer_geometry
from .hf_export import export_hf_model_directory
from .progress_util import piter
from .viz_subspace import _safe_filename, save_merge_subspace_figure
from .merge_model import (
    _candidate_merge_keys,
    merge_from_delta_bundle,
    merge_state_dict_ties_3d,
)


def _state_dict_float32_for_eval(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """几何诊断时统一浮点 dtype，避免 base/expert 各自以不同 dtype 落盘导致候选键为空。"""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            out[k] = v.float()
        else:
            out[k] = v
    return out


def _load_safetensors_folder_state_dict(model_dir: Path) -> dict[str, torch.Tensor] | None:
    """从 HF 目录加载整模型 state_dict：支持单文件或分片 model.safetensors.index.json。"""
    from safetensors.torch import load_file

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        import json

        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            return None
        cache: dict[str, dict[str, torch.Tensor]] = {}
        state: dict[str, torch.Tensor] = {}
        n_map = len(weight_map)
        for tensor_name, filename in piter(
            weight_map.items(),
            desc=f"读分片权重 {model_dir.name}",
            unit="tensor",
            total=n_map,
        ):
            if filename not in cache:
                cache[filename] = load_file(str(model_dir / filename))
            state[tensor_name] = cache[filename][tensor_name]
        return state

    single = model_dir / "model.safetensors"
    if single.is_file():
        return dict(load_file(str(single)))
    return None


def _load_state_dict(path: str, torch_dtype: torch.dtype | None) -> dict[str, torch.Tensor]:
    p = Path(path)
    if p.is_dir():
        st_dict = _load_safetensors_folder_state_dict(p)
        if st_dict is not None:
            return st_dict
        bin_path = p / "pytorch_model.bin"
        if bin_path.is_file():
            try:
                ckpt = torch.load(bin_path, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(bin_path, map_location="cpu")
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                return dict(ckpt["state_dict"])
            return dict(ckpt)
        return load_hf_state_dict(str(p), torch_dtype=torch_dtype)

    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file

        return dict(load_file(path))
    if str(path).endswith(".bin") or str(path).endswith(".pt"):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            return dict(ckpt["state_dict"])
        if isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return dict(ckpt)
        raise ValueError(f"无法从 {path} 解析 state_dict")
    raise ValueError(f"不支持的权重路径: {path}")


def _dtype_from_arg(s: str | None) -> torch.dtype | None:
    if s is None or s == "auto":
        return None
    return getattr(torch, s)


def cmd_extract(args: argparse.Namespace) -> None:
    dtype = _dtype_from_arg(args.torch_dtype)
    base_sd = _load_state_dict(args.base, dtype)
    expert_sds = []
    for p in piter(list(args.experts), desc="加载 expert", unit="model"):
        expert_sds.append(_load_state_dict(p, dtype))
    candidates = _candidate_merge_keys(base_sd, expert_sds)
    keys = filter_param_keys(candidates, args.param_regex, args.target_keys)
    if args.max_keys is not None:
        keys = keys[: int(args.max_keys)]

    if not keys:
        print(
            "[extract] 无匹配参数键，将写出空的 deltas.pt。请检查 base/expert 是否同架构、"
            "`--param-regex` / `--target-keys`，以及是否曾有 dtype 不一致（现已按 shape+浮点匹配键）。",
            file=sys.stderr,
        )
        print(
            f"  诊断: base 键数={len(base_sd)}，2D 浮点交集候选数={len(candidates)}",
            file=sys.stderr,
        )

    dev = torch.device(args.device)
    dtype_compute = getattr(torch, args.compute_dtype)

    old_bundle: dict[str, Any] | None = None
    if not args.no_resume and Path(args.out).is_file():
        try:
            old_bundle = load_delta_bundle(args.out, map_location="cpu")
            print(f"[extract] 发现已有 {args.out}，将按配置尝试复用其中 SVD 结果", flush=True)
        except Exception as e:
            print(f"[extract] 读取已有 bundle 失败，将全量重算: {e}", flush=True)
            old_bundle = None

    if args.no_resume:
        old_bundle = None

    tk = list(args.target_keys) if args.target_keys else None
    payload, n_reuse, n_new = merge_extract_payload_with_resume(
        args.base,
        list(args.experts),
        keys,
        float(args.energy_keep),
        str(args.compute_dtype),
        args.param_regex,
        tk,
        args.max_keys,
        base_sd,
        expert_sds,
        dev,
        dtype_compute,
        old_bundle,
    )
    save_delta_bundle(args.out, payload)
    print(
        f"已写入压缩增量: {args.out}，共 {len(keys)} 个参数张量（复用 {n_reuse}，新 SVD {n_new}）。"
    )


def cmd_merge(args: argparse.Namespace) -> None:
    dtype = _dtype_from_arg(args.torch_dtype)
    base_sd = _load_state_dict(args.base, dtype)

    jek_m = None if args.subspace_topk_only else float(args.joint_energy_keep)
    params = MergeParams(
        per_delta_energy_keep=float(args.energy_keep),
        topk_singular=int(args.topk) if args.topk is not None else DEFAULT_TOPK_SINGULAR,
        joint_energy_keep=jek_m,
        prune_threshold=float(args.prune_threshold),
    )
    compute_dtype = getattr(torch, args.compute_dtype)
    device = args.device
    worker_devices = [x.strip() for x in str(args.merge_devices).split(",") if x.strip()] if args.merge_devices else None
    num_workers = int(args.merge_workers)
    merge_cuda_streams = not bool(getattr(args, "no_merge_cuda_streams", False))

    if args.delta_bundle:
        bundle = load_delta_bundle(args.delta_bundle, map_location="cpu")
        merged = merge_from_delta_bundle(
            base_sd,
            bundle,
            params,
            device=device,
            dtype_compute=compute_dtype,
            num_workers=num_workers,
            worker_devices=worker_devices,
            merge_cuda_streams=merge_cuda_streams,
        )
    else:
        if not args.experts:
            raise SystemExit("未提供 --experts 或 --delta-bundle")
        expert_sds = []
        for p in piter(list(args.experts), desc="加载 expert", unit="model"):
            expert_sds.append(_load_state_dict(p, dtype))
        merged = merge_state_dict_ties_3d(
            base_sd,
            expert_sds,
            args.target_keys,
            params,
            device=device,
            param_regex=args.param_regex,
            use_per_delta_compression=not args.no_per_delta_svd,
            dtype_compute=compute_dtype,
            num_workers=num_workers,
            worker_devices=worker_devices,
            merge_cuda_streams=merge_cuda_streams,
        )

    out_path = args.out
    if args.layout == "hf":
        if out_path.endswith((".safetensors", ".pt", ".bin")):
            raise SystemExit(
                "--layout hf 时 --out 应为目录（将写入 model.safetensors 及从 base 复制的配置文件）。"
                "若仅需单文件权重请使用: --layout weights --out xxx.safetensors"
            )
        base_p = Path(args.base).resolve()
        if not base_p.is_dir():
            raise SystemExit("HF 布局（--layout hf）要求 --base 为本地模型目录（含 config.json、分词器等）。")
        export_hf_model_directory(base_p, Path(out_path).resolve(), merged)
        print(f"已写出 HF 模型目录: {out_path}")
        print("  可直接: AutoModelForCausalLM.from_pretrained(<该目录路径>)")
        return

    if not out_path.endswith((".safetensors", ".pt")):
        raise SystemExit("--layout weights 时 --out 须以 .safetensors 或 .pt 结尾")

    out_p = Path(out_path)
    if out_p.parent != Path("."):
        out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_path.endswith(".safetensors"):
        from safetensors.torch import save_file

        contiguous = {k: v.contiguous() if isinstance(v, torch.Tensor) else v for k, v in merged.items()}
        save_file(contiguous, out_path)
    else:
        torch.save(merged, out_path)
    print(f"已写出合并权重（仅张量）: {out_path}")


def cmd_eval_geometry(args: argparse.Namespace) -> None:
    dtype = _dtype_from_arg(args.torch_dtype)
    base_sd = _state_dict_float32_for_eval(_load_state_dict(args.base, dtype))
    expert_sds: list[dict[str, torch.Tensor]] = []
    for p in piter(list(args.experts), desc="加载 expert (eval)", unit="model"):
        expert_sds.append(_state_dict_float32_for_eval(_load_state_dict(p, dtype)))
    candidates = _candidate_merge_keys(base_sd, expert_sds)
    keys = filter_param_keys(candidates, args.param_regex, args.target_keys)
    if args.max_keys is not None:
        keys = keys[: int(args.max_keys)]

    if not keys:
        print(
            "eval-geometry: 无可用参数键，因此输出 {}。常见原因：各目录权重名/shape 无交集、仅部分 expert 存在、"
            "或 `--param-regex` / `--target-keys` 过滤后为空。（若曾出现 dtype 混用，本命令已统一为 float32 再匹配。）",
            file=sys.stderr,
        )
        print(
            f"  诊断: base 键数={len(base_sd)}，"
            f"2D 浮点交集候选数={len(candidates)}",
            file=sys.stderr,
        )

    reports: dict[str, Any] = {}
    device = torch.device(args.device)
    viz_dir: Path | None = Path(args.viz_dir).resolve() if args.viz_dir else None
    if viz_dir is not None:
        viz_dir.mkdir(parents=True, exist_ok=True)

    jek = None if args.subspace_topk_only else float(args.joint_energy_keep)
    for key in piter(keys, desc="eval-geometry", unit="layer", total=len(keys)):
        W0 = base_sd[key].to(device=device)
        deltas = [sd[key].to(device=device) - W0 for sd in expert_sds]
        if viz_dir is not None:
            rep, coeffs = layer_geometry_with_coeffs(
                deltas,
                topk_singular=int(args.topk),
                joint_energy_keep=jek,
                topk_report=int(args.topk_report),
            )
            reports[key] = rep
            r = int(rep["subspace_rank"])
            if r > 0 and coeffs:
                png = viz_dir / f"{_safe_filename(key)}.png"
                save_merge_subspace_figure(
                    coeffs,
                    png,
                    layer_key=key,
                    subspace_rank=r,
                    joint_energy_keep=jek,
                    topk_singular=int(args.topk) if jek is None else None,
                    max_points_per_expert=int(args.viz_max_points),
                )
        else:
            reports[key] = report_layer_geometry(
                deltas,
                topk_singular=int(args.topk),
                joint_energy_keep=jek,
                topk_report=int(args.topk_report),
            )

    if viz_dir is not None:
        print(f"Saved subspace visualization PNGs under: {viz_dir} (one per layer; r=subspace rank)")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2, ensure_ascii=False)
        print(f"已写入 {args.json_out}")
    else:
        print_geometry_json(reports)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TIES-on-3D-Manifold CLI")
    sub = p.add_subparsers(dest="command", required=True)

    ex = sub.add_parser("extract-deltas", help="抽取并 SVD 压缩各 expert 的 ΔW")
    ex.add_argument("--base", required=True, help="base 模型目录或权重文件")
    ex.add_argument("--experts", nargs="+", required=True, help="RL 模型路径列表")
    ex.add_argument("--out", required=True, help="输出 .pt 压缩包路径")
    ex.add_argument("--device", default="cpu")
    ex.add_argument("--torch-dtype", default=None, help="加载 HF 时 torch_dtype，如 bfloat16")
    ex.add_argument("--compute-dtype", default="float32", help="SVD 计算精度")
    ex.add_argument("--energy-keep", type=float, default=DEFAULT_ENERGY_KEEP)
    ex.add_argument("--param-regex", default=DEFAULT_PARAM_REGEX)
    ex.add_argument("--target-keys", nargs="*", default=None, help="仅处理这些 state_dict key")
    ex.add_argument("--max-keys", type=int, default=None)
    ex.add_argument(
        "--no-resume",
        action="store_true",
        help="忽略已有 --out 文件，不尝试复用缓存（默认会读取同名 .pt 并跳过未变化的 SVD）",
    )
    ex.set_defaults(func=cmd_extract)

    mg = sub.add_parser("merge", help="合并权重；默认导出 HF 目录（config + tokenizer + model.safetensors）")
    mg.add_argument("--base", required=True)
    mg.add_argument("--experts", nargs="*", default=None)
    mg.add_argument("--delta-bundle", default=None, help="使用 extract-deltas 生成的 .pt")
    mg.add_argument("--out", required=True, help="hf: 输出目录路径；weights: .safetensors 或 .pt 文件路径")
    mg.add_argument(
        "--layout",
        choices=("hf", "weights"),
        default="hf",
        help="hf=从 base 复制非权重文件并写入 model.safetensors；weights=仅保存张量文件",
    )
    mg.add_argument("--device", default="cpu")
    mg.add_argument("--torch-dtype", default=None)
    mg.add_argument("--compute-dtype", default="float32")
    mg.add_argument("--energy-keep", type=float, default=DEFAULT_ENERGY_KEEP)
    mg.add_argument("--topk", type=int, default=DEFAULT_TOPK_SINGULAR)
    mg.add_argument(
        "--joint-energy-keep",
        type=float,
        default=DEFAULT_JOINT_ENERGY_KEEP,
        help="Joint SVD: cumulative singular-value energy fraction for subspace rank (default 0.9).",
    )
    mg.add_argument(
        "--subspace-topk-only",
        action="store_true",
        help="Joint subspace: use only the first --topk left singular vectors (ignore --joint-energy-keep).",
    )
    mg.add_argument("--prune-threshold", type=float, default=DEFAULT_PRUNE_THRESHOLD)
    mg.add_argument("--param-regex", default=DEFAULT_PARAM_REGEX)
    mg.add_argument("--target-keys", nargs="*", default=None)
    mg.add_argument("--no-per-delta-svd", action="store_true", help="跳过每专家 ΔW 的 95% 压缩重构")
    mg.add_argument(
        "--merge-workers",
        type=int,
        default=1,
        help="层级并行 worker 数；1 为串行。>1 可并行多个参数层加速 merge。",
    )
    mg.add_argument(
        "--merge-devices",
        default=None,
        help="可选设备列表（逗号分隔），如 'cuda:0,cuda:1'；并行时按层轮询分配。",
    )
    mg.add_argument(
        "--no-merge-cuda-streams",
        action="store_true",
        help="并行 merge 时禁用每层独立 CUDA stream（默认开启；仅调试用）。",
    )
    mg.set_defaults(func=cmd_merge)

    ev = sub.add_parser("eval-geometry", help="联合 SVD 能量与子空间秩诊断")
    ev.add_argument("--base", required=True)
    ev.add_argument("--experts", nargs="+", required=True)
    ev.add_argument("--device", default="cpu")
    ev.add_argument("--torch-dtype", default=None)
    ev.add_argument("--param-regex", default=DEFAULT_PARAM_REGEX)
    ev.add_argument("--target-keys", nargs="*", default=None)
    ev.add_argument("--max-keys", type=int, default=20)
    ev.add_argument("--topk", type=int, default=DEFAULT_TOPK_SINGULAR)
    ev.add_argument(
        "--joint-energy-keep",
        type=float,
        default=DEFAULT_JOINT_ENERGY_KEEP,
        help="Joint SVD: cumulative energy threshold for subspace rank (default 0.9).",
    )
    ev.add_argument(
        "--subspace-topk-only",
        action="store_true",
        help="Joint subspace: use only --topk singular directions (ignore --joint-energy-keep).",
    )
    ev.add_argument("--topk-report", type=int, default=8)
    ev.add_argument("--json-out", default=None)
    ev.add_argument(
        "--viz-dir",
        default=None,
        help="若设置目录，则为每层保存系数子空间散点图（r=3 为真三维；r>3 取前三维投影），需 matplotlib",
    )
    ev.add_argument(
        "--viz-max-points",
        type=int,
        default=4000,
        help="每层每个 expert 最多绘制列向量数（过大则子采样以加快出图）",
    )
    ev.set_defaults(func=cmd_eval_geometry)

    bn = sub.add_parser("bench", help="Run appendix-style benchmarks (transformers + HF datasets)")
    bn.add_argument("--model", required=True, help="HF model directory (e.g. artifacts/merged-hf-model)")
    bn.add_argument("--device", default="cuda")
    bn.add_argument("--torch-dtype", default="auto")
    bn.add_argument("--max-new-tokens", type=int, default=512)
    bn.add_argument("--temperature", type=float, default=1.0)
    bn.add_argument("--top-p", type=float, default=0.95)
    bn.add_argument("--no-sample", action="store_true")
    bn.add_argument("--out-dir", default="artifacts/bench_results")
    bn.add_argument("--max-examples", type=int, default=None)
    bn.add_argument("--run-mbpp", action="store_true")
    bn.add_argument("--bon-n", type=int, default=4)
    bn.add_argument("--run-ruler", action="store_true")
    bn.add_argument("--ruler-dataset", default=None)
    bn.add_argument("--run-bfcl", action="store_true")
    bn.add_argument("--bfcl-dataset", default=None)
    bn.add_argument("--run-ifeval", action="store_true")
    bn.add_argument("--ifeval-dataset", default=None)

    def _cmd_bench(args: argparse.Namespace) -> None:
        from .bench.run import main as bench_main

        argv2 = [
            "--model",
            args.model,
            "--device",
            args.device,
            "--torch-dtype",
            args.torch_dtype,
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--temperature",
            str(args.temperature),
            "--top-p",
            str(args.top_p),
            "--out-dir",
            args.out_dir,
        ]
        if args.no_sample:
            argv2.append("--no-sample")
        if args.max_examples is not None:
            argv2 += ["--max-examples", str(args.max_examples)]
        if args.run_mbpp:
            argv2.append("--run-mbpp")
            argv2 += ["--bon-n", str(args.bon_n)]
        if args.run_ruler:
            argv2.append("--run-ruler")
            if args.ruler_dataset:
                argv2 += ["--ruler-dataset", args.ruler_dataset]
        if args.run_bfcl:
            argv2.append("--run-bfcl")
            if args.bfcl_dataset:
                argv2 += ["--bfcl-dataset", args.bfcl_dataset]
        if args.run_ifeval:
            argv2.append("--run-ifeval")
            if args.ifeval_dataset:
                argv2 += ["--ifeval-dataset", args.ifeval_dataset]
        bench_main(argv2)

    bn.set_defaults(func=_cmd_bench)

    return p


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
