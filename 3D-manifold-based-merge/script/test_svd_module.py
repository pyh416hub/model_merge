#!/usr/bin/env python3
"""
SVD 压缩模块自检（不依赖 GPU / 真实模型）。

推荐（在 3D-manifold-based-merge 目录）:
    python3 -m script.test_svd_module

也可在 script/ 目录直接跑:
    python3 test_svd_module.py

依赖: torch
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# 允许在 script/ 下执行 python test_svd_module.py（非包入口时无 parent package）
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _fro_sq(x) -> float:
    return float((x.float() ** 2).sum().item())


def test_svd_compress_reconstruct_low_rank() -> None:
    import torch

    from script.delta_extract import reconstruct_delta, svd_compress_delta

    torch.manual_seed(0)
    d, h, r_true = 32, 24, 4
    A = torch.randn(d, r_true)
    B = torch.randn(r_true, h)
    delta = A @ B

    comp = svd_compress_delta(delta, energy_keep=0.95, dtype_compute=torch.float64)
    recon = reconstruct_delta(comp, out_dtype=torch.float64)

    err = (recon - delta).norm() / (delta.norm() + 1e-12)
    assert err < 1e-5, f"低秩矩阵应几乎完全重建, rel_err={err}"
    assert comp.rank <= min(d, h)


def test_svd_energy_threshold_random() -> None:
    import torch

    from script.delta_extract import reconstruct_delta, svd_compress_delta

    torch.manual_seed(1)
    delta = torch.randn(48, 40, dtype=torch.float64)
    energy_keep = 0.95
    comp = svd_compress_delta(delta, energy_keep=energy_keep, dtype_compute=torch.float64)
    recon = reconstruct_delta(comp, out_dtype=torch.float64)

    num = _fro_sq(recon - delta)
    den = _fro_sq(delta)
    rel_err = math.sqrt(num / (den + 1e-20))

    # 截断秩下雪域能量占比应 >= energy_keep（数值误差放松）
    kept_ratio = 1.0 - (num / (den + 1e-20))
    assert kept_ratio + 1e-3 >= energy_keep, (
        f"保留能量比例应约≥{energy_keep}, 实际近似 {kept_ratio:.4f}, rel_fro={rel_err:.4f}"
    )


def test_svd_zero_matrix() -> None:
    import torch

    from script.delta_extract import reconstruct_delta, svd_compress_delta

    delta = torch.zeros(16, 12)
    comp = svd_compress_delta(delta, energy_keep=0.95)
    assert comp.rank == 0
    recon = reconstruct_delta(comp)
    assert recon.shape == delta.shape
    assert recon.abs().max() < 1e-8


def test_svd_non_square() -> None:
    import torch

    from script.delta_extract import reconstruct_delta, svd_compress_delta

    delta = torch.randn(20, 7, dtype=torch.float32)
    comp = svd_compress_delta(delta, energy_keep=0.99)
    recon = reconstruct_delta(comp)
    assert recon.shape == (20, 7)


def test_serializable_roundtrip() -> None:
    import torch

    from script.delta_extract import (
        compressed_delta_to_serializable,
        load_compressed_entry,
        reconstruct_delta,
        svd_compress_delta,
    )

    torch.manual_seed(42)
    # 低秩 ΔW：高能量阈值下重构误差极小，避免随机满秩 + energy_keep=0.9 时 rel 常 >0.2
    d, h, r = 12, 10, 3
    delta = (torch.randn(d, r) @ torch.randn(r, h)).float()
    comp = svd_compress_delta(delta, energy_keep=0.95, dtype_compute=torch.float32)
    ser = compressed_delta_to_serializable(comp)
    loaded = load_compressed_entry(
        {**ser, "shape": list(ser["shape"])},
        map_location="cpu",
    )
    recon = reconstruct_delta(loaded)
    assert recon.shape == delta.shape
    rel = (recon - delta).norm() / (delta.norm() + 1e-12)
    assert rel < 1e-4, f"序列化往返应不改变数值, rel_err={rel}"


def test_invalid_ndim() -> None:
    import torch

    from script.delta_extract import svd_compress_delta

    try:
        svd_compress_delta(torch.randn(3, 4, 5))
    except ValueError:
        return
    raise AssertionError("非 2D 应抛 ValueError")


def test_manifold_joint_svd_toy() -> None:
    import torch

    from script.manifold import lift_to_common_subspace

    torch.manual_seed(2)
    d, h, k = 10, 8, 3
    deltas = [torch.randn(d, h) * 0.1 for _ in range(k)]
    U_sub, coeffs = lift_to_common_subspace(
        deltas, topk_singular=3, joint_energy_keep=None, dtype_compute=torch.float64
    )
    assert U_sub.shape == (d, 3)
    assert len(coeffs) == k
    for c in coeffs:
        assert c.shape == (3, h)
    recons = [U_sub @ c for c in coeffs]
    for orig, rec in zip(deltas, recons):
        assert torch.isfinite(rec).all()


def main() -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("需要安装 torch: pip install torch", file=sys.stderr)
        return 1

    tests = [
        test_svd_compress_reconstruct_low_rank,
        test_svd_energy_threshold_random,
        test_svd_zero_matrix,
        test_svd_non_square,
        test_serializable_roundtrip,
        test_invalid_ndim,
        test_manifold_joint_svd_toy,
    ]
    failed: list[str] = []
    for fn in tests:
        try:
            fn()
            print(f"[ok] {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed.append(f"{fn.__name__}: {e}")
            print(f"[fail] {fn.__name__}: {e}")

    if failed:
        print(f"\n失败 {len(failed)}/{len(tests)}", file=sys.stderr)
        return 1
    print(f"\n全部通过 ({len(tests)} 项)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
