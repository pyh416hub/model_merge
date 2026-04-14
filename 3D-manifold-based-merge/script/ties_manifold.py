"""Step 3：系数矩阵上的符号选举、剪枝与 magnitude 加权投票。"""

from __future__ import annotations

import torch


def _ties_chunk_r(
    k: int,
    h: int,
    device: torch.device,
) -> int:
    """按 r 分块，限制单块内多个 (k, chunk_r, h) 中间张量的峰值显存。"""
    kh = max(k * h, 1)
    if device.type != "cuda":
        return max(1, min(256, 8_000_000 // (kh * 16)))
    # 多块 (k,chunk_r,h) 同时驻留；保守 cap，避免与大 r、大 h 时再申请 ~600MB+ 失败
    budget_elems = 35_000_000 // kh
    return max(8, min(128, budget_elems))


def ties_merge_coefficient_mats(
    coeff_list: list[torch.Tensor],
    prune_threshold: float,
) -> torch.Tensor:
    """
    对每个 (r, h) 位置，对 k 个 expert 的系数做 TIES 风格合并。

    coeff_list: 长度 k，每项形状相同 (r, h)

    全张量化、按 r 分块：避免逐元素 .item()，同时避免一次性分配多个完整 (k,r,h) 张量导致 OOM。
    """
    if not coeff_list:
        raise ValueError("coeff_list 为空")
    r, h = coeff_list[0].shape
    for c in coeff_list:
        if c.shape != (r, h):
            raise ValueError("所有系数矩阵须同形状")

    device = coeff_list[0].device
    dtype = coeff_list[0].dtype
    k = len(coeff_list)
    merged = torch.zeros((r, h), device=device, dtype=dtype)
    chunk_r = _ties_chunk_r(k, h, device)

    for r0 in range(0, r, chunk_r):
        r1 = min(r0 + chunk_r, r)
        stacked = torch.stack([c[r0:r1, :].to(dtype=dtype) for c in coeff_list], dim=0)

        mabs = stacked.abs().max(dim=0).values
        valid = mabs >= prune_threshold

        pos = (stacked > 0).sum(dim=0).to(dtype=dtype)
        neg = (stacked < 0).sum(dim=0).to(dtype=dtype)
        sum_v = stacked.sum(dim=0)
        sign = torch.where(
            pos > neg,
            torch.ones_like(sum_v),
            torch.where(
                neg > pos,
                -torch.ones_like(sum_v),
                torch.where(sum_v >= 0, torch.ones_like(sum_v), -torch.ones_like(sum_v)),
            ),
        )

        aligned = torch.where(stacked * sign.unsqueeze(0) > 0, stacked, torch.zeros_like(stacked))
        aabs = aligned.abs()
        sum_aabs = aabs.sum(dim=0)
        has_aligned = (stacked * sign.unsqueeze(0) > 0).any(dim=0)
        merged_val = sign * (aligned.pow(2).sum(dim=0) / (sum_aabs + 1e-8))
        merged_val = torch.where(has_aligned, merged_val, torch.zeros_like(merged_val))
        merged[r0:r1, :] = torch.where(valid, merged_val, torch.zeros_like(merged_val))

    return merged
