#!/usr/bin/env python3
"""快速自检：需在 torch>=2 环境下运行。

用法（在 `3D-manifold-based-merge` 目录下）::

    python3 -m script.smoke_test
"""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch
    except ImportError:
        print("SKIP: 未安装 torch，请在 torch>=2 环境中运行。", file=sys.stderr)
        return 0

    from .config import MergeParams
    from .delta_extract import build_compressed_deltas_for_key, reconstruct_delta, svd_compress_delta
    from .merge_model import merge_from_delta_bundle, ties_on_3d_manifold

    base = {"w": torch.randn(8, 6) * 0.01}
    rl1 = {"w": base["w"] + torch.randn(8, 6) * 0.02}
    rl2 = {"w": base["w"] + torch.randn(8, 6) * 0.02}
    m = ties_on_3d_manifold(
        base,
        [rl1, rl2],
        target_layers=["w"],
        device="cpu",
        topk_singular=3,
        param_regex=".*",
        prune_threshold=1e-6,
    )
    assert m["w"].shape == (8, 6) and torch.isfinite(m["w"]).all()

    rl0 = {"w": base["w"].clone()}
    m2 = ties_on_3d_manifold(base, [rl0, rl1], target_layers=["w"], device="cpu", topk_singular=3, param_regex=".*")
    assert torch.isfinite(m2["w"]).all()

    z = torch.zeros(4, 5)
    c = svd_compress_delta(z, energy_keep=0.95)
    rz = reconstruct_delta(c)
    assert rz.shape == (4, 5) and rz.abs().max().item() < 1e-6

    expert_sds = [rl1, rl2]
    comp_list = build_compressed_deltas_for_key(
        base,
        expert_sds,
        "w",
        energy_keep=0.95,
        device=torch.device("cpu"),
        dtype_compute=torch.float32,
    )
    bundle = {"keys": {"w": comp_list}}
    merged3 = merge_from_delta_bundle(
        base,
        bundle,
        MergeParams(topk_singular=3, prune_threshold=1e-6),
        device="cpu",
    )
    assert merged3["w"].shape == (8, 6) and torch.isfinite(merged3["w"]).all()

    print("smoke_test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
