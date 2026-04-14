"""联合子空间系数 C_i ∈ R^{r×h} 的可视化：展示 TIES merge 实际作用在秩 r 子空间。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _safe_filename(key: str, max_len: int = 180) -> str:
    s = key.replace("/", "__").replace("\\", "__")
    s = re.sub(r"[^a-zA-Z0-9._\-+]", "_", s)
    return s[:max_len] if len(s) > max_len else s


def _subsample_columns(coeff: torch.Tensor, max_points: int) -> torch.Tensor:
    """coeff: (r, h) -> 列子集 (r, h')。"""
    _, h = coeff.shape
    if h <= max_points:
        return coeff
    idx = torch.linspace(0, h - 1, max_points, device=coeff.device).long()
    return coeff[:, idx]


def save_merge_subspace_figure(
    coeff_list: list[torch.Tensor],
    out_path: str | Path,
    *,
    layer_key: str,
    subspace_rank: int,
    joint_energy_keep: float | None = None,
    topk_singular: int | None = None,
    max_points_per_expert: int = 4000,
    dpi: int = 130,
    title_extra: str = "",
) -> None:
    """
    将每个 expert 的系数矩阵 C_i 的 **列向量**（h 个 R^r 中的点）画成散点图。
    - r == 3：真 3D 散点；
    - r == 2：2D；
    - r == 1：1D 展开；
    - r > 3：取每个列向量 **前 3 维** 作为 3D 投影，并在标题注明真实 r。
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except ImportError as e:
        raise ImportError("Visualization requires matplotlib: pip install matplotlib") from e

    if subspace_rank <= 0 or not coeff_list:
        return

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.cm.tab10

    pts_list: list[Any] = []
    for C in coeff_list:
        C = _subsample_columns(C.detach().cpu().float(), max_points_per_expert)
        X = C.T.numpy()  # (n_pts, r)
        pts_list.append(X)

    r = subspace_rank
    if r >= 3:
        dim = 3
    elif r == 2:
        dim = 2
    else:
        dim = 1

    if joint_energy_keep is not None:
        rank_rule = (
            f"Rank rule: joint SVD cumulative singular-value energy >= {joint_energy_keep:g} "
            f"(same as eval merge --joint-energy-keep)."
        )
    else:
        tk = topk_singular if topk_singular is not None else "?"
        rank_rule = f"Rank rule: topk-only — first {tk} left singular vectors ( --subspace-topk-only )."

    if dim == 3 and r == 3:
        plot_desc = "Plot: native 3D (each point is one column of C_i in R^3)."
    elif dim == 3:
        plot_desc = (
            f"Plot: 3D scatter uses coefficient dims 1–3 only; "
            f"TRUE merge dimension is r = {r} (not a 3D subspace)."
        )
    elif dim == 2:
        plot_desc = "Plot: full 2D coefficient subspace (r=2)."
    else:
        plot_desc = "Plot: 1D coefficient subspace (r=1)."

    parts: list[str] = [
        f"ACTUAL merge subspace dimension   r = {r}",
        rank_rule,
        layer_key,
        plot_desc,
        f"TIES: element-wise merge on C_i with shape ({r}, h).",
    ]
    if title_extra.strip():
        parts.append(title_extra.strip())
    title = "\n".join(parts)

    fig = plt.figure(figsize=(10, 8), dpi=dpi)

    if dim == 3:
        ax = fig.add_subplot(111, projection="3d")
        for i, X in enumerate(pts_list):
            color = cmap(i % 10)
            Y = X[:, :3]
            ax.scatter(Y[:, 0], Y[:, 1], Y[:, 2], label=f"expert {i}", color=color, s=4, alpha=0.35)
        suf = f" (of r={r})" if r > 3 else ""
        ax.set_xlabel(f"coeff dim 1{suf}")
        ax.set_ylabel(f"coeff dim 2{suf}")
        ax.set_zlabel(f"coeff dim 3{suf}")
    elif dim == 2:
        ax = fig.add_subplot(111)
        for i, X in enumerate(pts_list):
            color = cmap(i % 10)
            ax.scatter(X[:, 0], X[:, 1], label=f"expert {i}", color=color, s=5, alpha=0.35)
        ax.set_xlabel("dim 1")
        ax.set_ylabel("dim 2")
        ax.set_aspect("equal", adjustable="datalim")
    else:
        ax = fig.add_subplot(111)
        for i, X in enumerate(pts_list):
            color = cmap(i % 10)
            ax.scatter(X[:, 0], np.zeros(X.shape[0]), label=f"expert {i}", color=color, s=5, alpha=0.4)
        ax.set_xlabel("dim 1")
        ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.suptitle(title, fontsize=9, y=0.995)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
