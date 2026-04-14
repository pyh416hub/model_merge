"""常数与数据结构：压缩增量、合并参数。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

DEFAULT_ENERGY_KEEP = 0.95  # 逐专家 ΔW 的 SVD 能量阈值
# 联合 SVD 子空间：默认按累计奇异值能量取秩；CLI 可用 --subspace-topk-only 仅用 topk
DEFAULT_JOINT_ENERGY_KEEP = 0.9
DEFAULT_TOPK_SINGULAR = 3
DEFAULT_PRUNE_THRESHOLD = 1e-4
DEFAULT_PARAM_REGEX = r".*\.(weight)$"


@dataclass
class CompressedDelta:
    """单层、单模型的 ΔW SVD 压缩表示。"""

    U: torch.Tensor  # (d, r)
    S: torch.Tensor  # (r,)
    Vh: torch.Tensor  # (r, h)
    rank: int
    energy_keep: float
    shape: tuple[int, ...]  # 原始 ΔW 形状 (d, h)

    def to_dict(self) -> dict[str, Any]:
        return {
            "U": self.U,
            "S": self.S,
            "Vh": self.Vh,
            "rank": self.rank,
            "energy_keep": self.energy_keep,
            "shape": self.shape,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> CompressedDelta:
        return CompressedDelta(
            U=d["U"],
            S=d["S"],
            Vh=d["Vh"],
            rank=int(d["rank"]),
            energy_keep=float(d["energy_keep"]),
            shape=tuple(d["shape"]),
        )


@dataclass
class MergeParams:
    """TIES-on-3D-Manifold 合并超参。"""

    per_delta_energy_keep: float = DEFAULT_ENERGY_KEEP
    topk_singular: int | None = DEFAULT_TOPK_SINGULAR
    """联合 SVD：若 joint_energy_keep 为 None 则取前 topk 列作为 U_sub；否则按能量阈值取秩。"""
    joint_energy_keep: float | None = DEFAULT_JOINT_ENERGY_KEEP
    """联合奇异值累计能量阈值取秩；为 None 时改由 topk_singular 固定截断。"""
    prune_threshold: float = DEFAULT_PRUNE_THRESHOLD
