"""Step 5.1：联合奇异值能量、向量间 cosine 等几何诊断。"""

from __future__ import annotations

import json
from typing import Any

import torch

from .manifold import left_singular_vectors_values, resolved_subspace_rank


def _cumsum_energy_ratio(S: torch.Tensor) -> list[float]:
    denom = float((S**2).sum().item())
    if denom < 1e-20:
        return []
    c = torch.cumsum(S**2, dim=0) / denom
    return [float(x) for x in c.cpu()]


def energy_stats_from_singular_values(S: torch.Tensor, topk_report: int = 8) -> dict[str, Any]:
    """由已有奇异值向量构造 joint_svd 报告（避免重复 SVD）。"""
    ratios = _cumsum_energy_ratio(S)
    topk_report = min(topk_report, len(ratios))
    top_prefix = ratios[:topk_report] if topk_report else []
    return {
        "singular_count": int(S.numel()),
        "top_energy_cumulative": top_prefix,
        "top3_cumulative": ratios[2] if len(ratios) >= 3 else None,
    }


def joint_svd_energy_stats(delta_W_list: list[torch.Tensor], topk_report: int = 8) -> dict[str, Any]:
    if not delta_W_list:
        return {"error": "empty"}
    mats = [d.detach().float() for d in delta_W_list]
    delta_stack = torch.cat(mats, dim=1)
    _, S = left_singular_vectors_values(delta_stack)
    return energy_stats_from_singular_values(S, topk_report=topk_report)


def mean_pairwise_cosine_flat(deltas: list[torch.Tensor]) -> float | None:
    """展平后成对余弦均值（排除自配对）。"""
    if len(deltas) < 2:
        return None
    vecs = [d.detach().float().reshape(-1) for d in deltas]
    norms = [v.norm() for v in vecs]
    if any(n.item() < 1e-12 for n in norms):
        return None

    cos_sum = 0.0
    count = 0
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            c = (vecs[i] @ vecs[j]) / (norms[i] * norms[j]).clamp_min(1e-12)
            cos_sum += float(c.item())
            count += 1
    return cos_sum / count if count else None


def layer_geometry_with_coeffs(
    deltas: list[torch.Tensor],
    topk_singular: int = 3,
    joint_energy_keep: float | None = None,
    topk_report: int = 8,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """一次联合 SVD，返回 JSON 可序列化报告 + 各 expert 的系数 C_i（形状 (r,h)，在 CPU float）。"""
    mats = [d.detach().float() for d in deltas]
    delta_stack = torch.cat(mats, dim=1)
    U, S = left_singular_vectors_values(delta_stack)
    stack_stats = energy_stats_from_singular_values(S, topk_report=topk_report)
    r = resolved_subspace_rank(U, S, topk_singular, joint_energy_keep)
    coeff_list: list[torch.Tensor] = []
    if r > 0:
        U_sub = U[:, :r]
        coeff_list = [(U_sub.T @ m).cpu() for m in mats]
    report: dict[str, Any] = {
        "joint_svd": stack_stats,
        "subspace_rank": r,
        "mean_cos_flat": mean_pairwise_cosine_flat(deltas),
    }
    return report, coeff_list


def report_layer_geometry(
    deltas: list[torch.Tensor],
    topk_singular: int = 3,
    joint_energy_keep: float | None = None,
    topk_report: int = 8,
) -> dict[str, Any]:
    """单参数的联合能量 + 系数子空间维度 + 展平 cosine 均值（不含系数张量）。"""
    rep, _ = layer_geometry_with_coeffs(
        deltas,
        topk_singular=topk_singular,
        joint_energy_keep=joint_energy_keep,
        topk_report=topk_report,
    )
    return rep


def print_geometry_json(reports: dict[str, Any], indent: int = 2) -> None:
    print(json.dumps(reports, indent=indent, ensure_ascii=False))
