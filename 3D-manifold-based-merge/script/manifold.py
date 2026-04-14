"""Step 2：联合 SVD 公共子空间与投影/反投影。"""

from __future__ import annotations

import torch

from .delta_extract import load_compressed_entry, reconstruct_delta


def svd_economy(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    torch.linalg.svd(..., full_matrices=False)。对 CUDA 上 cuSOLVER 偶发 INVALID_VALUE / NaN 提示，
    先保证 contiguous，失败则回退到 CPU 上计算再搬回原设备。
    """
    if A.numel() == 0:
        raise ValueError("SVD 输入为空张量")
    if not torch.isfinite(A).all():
        raise ValueError("SVD 输入含 NaN/Inf")
    A = A.contiguous()
    dev, dt = A.device, A.dtype

    def _svd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.linalg.svd(x, full_matrices=False)

    try:
        return _svd(A)
    except Exception:
        if dev.type != "cuda":
            raise
    U, S, Vh = _svd(A.detach().cpu())
    return U.to(device=dev, dtype=dt), S.to(device=dev, dtype=dt), Vh.to(device=dev, dtype=dt)


def left_singular_vectors_values(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    仅求左奇异向量 U 和奇异值 S（不构造 Vh），用于公共子空间。
    通过 Gram 矩阵特征分解显著降低显存占用。
    """
    if A.numel() == 0:
        raise ValueError("SVD 输入为空张量")
    A = A.contiguous()
    dev, dt = A.device, A.dtype
    m, n = A.shape

    def _eigh_left(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # m <= n 时使用 A A^T（m x m），更省内存；否则走 A^T A 并回推 U
        if m <= n:
            G = x @ x.T
            evals, U = torch.linalg.eigh(G)
            evals = torch.clamp(evals, min=0)
            S = torch.sqrt(evals)
            idx = torch.arange(S.numel() - 1, -1, -1, device=S.device)
            return U[:, idx], S[idx]

        G = x.T @ x
        evals, V = torch.linalg.eigh(G)
        evals = torch.clamp(evals, min=0)
        S = torch.sqrt(evals)
        idx = torch.arange(S.numel() - 1, -1, -1, device=S.device)
        V = V[:, idx]
        S = S[idx]

        U = x @ V
        nz = S > 1e-12
        if nz.any():
            U[:, nz] = U[:, nz] / S[nz].unsqueeze(0)
        if (~nz).any():
            U[:, ~nz] = 0
        return U, S

    try:
        return _eigh_left(A)
    except Exception:
        if dev.type != "cuda":
            raise
    U, S = _eigh_left(A.detach().cpu())
    return U.to(device=dev, dtype=dt), S.to(device=dev, dtype=dt)


def _joint_rank_from_energy(S: torch.Tensor, energy_keep: float) -> int:
    denom = (S**2).sum()
    if denom.item() < 1e-20 or S.numel() == 0:
        return 0
    energy = torch.cumsum(S**2, dim=0) / denom
    thr = energy.new_tensor(energy_keep, dtype=energy.dtype)
    r = int(torch.searchsorted(energy, thr).item()) + 1
    return min(max(r, 1), S.numel())


def resolved_subspace_rank(
    U: torch.Tensor,
    S: torch.Tensor,
    topk_singular: int | None = 3,
    joint_energy_keep: float | None = None,
) -> int:
    """与 lift_to_common_subspace 相同的子空间秩 r（不做第二次 SVD 时用）。"""
    if joint_energy_keep is not None:
        r = _joint_rank_from_energy(S, joint_energy_keep)
    else:
        k = topk_singular if topk_singular is not None else 3
        r = min(k, U.shape[1])
    return int(r)


def lift_to_common_subspace(
    delta_W_list: list[torch.Tensor],
    topk_singular: int | None = 3,
    joint_energy_keep: float | None = None,
    dtype_compute: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """
    对若干同形 ΔW 按列拼接后做 SVD，取公共子空间 U_sub。

    返回:
        U_sub: (d, r)
        coeff_list: 每个为 U_sub.T @ ΔW_i，形状 (r, h)
    """
    if not delta_W_list:
        raise ValueError("delta_W_list 为空")
    shape0 = delta_W_list[0].shape
    for dw in delta_W_list:
        if dw.shape != shape0:
            raise ValueError("所有 ΔW 须同形状")

    device = delta_W_list[0].device
    mats = [d.to(dtype=dtype_compute) for d in delta_W_list]
    delta_stack = torch.cat(mats, dim=1)
    U, S = left_singular_vectors_values(delta_stack)

    r = resolved_subspace_rank(U, S, topk_singular, joint_energy_keep)

    if r == 0:
        d, h = shape0
        U_sub = U[:, :0].to(device=device, dtype=dtype_compute)
        coeff_list = [torch.zeros(0, h, device=device, dtype=dtype_compute) for _ in mats]
        return U_sub, coeff_list

    U_sub = U[:, :r].to(device=device, dtype=dtype_compute)
    coeff_list = []
    for dw in delta_W_list:
        dwc = dw.to(device=device, dtype=dtype_compute)
        coeff_list.append(U_sub.T @ dwc)
    return U_sub, coeff_list


def project_delta_to_coeff(U_sub: torch.Tensor, delta_W: torch.Tensor) -> torch.Tensor:
    return U_sub.T @ delta_W


def backproject_coeff_to_delta(U_sub: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    return U_sub @ coeff


def reconstructed_list_from_compressed(
    compressed_list: list[dict],
    device: torch.device,
    out_dtype: torch.dtype,
) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for c in compressed_list:
        entry = dict(c)
        if isinstance(entry.get("shape"), list):
            entry["shape"] = tuple(entry["shape"])
        loaded = load_compressed_entry(entry, map_location=device)
        out.append(reconstruct_delta(loaded, out_dtype=out_dtype))
    return out
