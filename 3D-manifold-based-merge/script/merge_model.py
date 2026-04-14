"""编排：按参数合并并写回 state_dict。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from typing import Any, Mapping

import torch
import torch.nn as nn

from .config import DEFAULT_ENERGY_KEEP, DEFAULT_JOINT_ENERGY_KEEP, DEFAULT_PARAM_REGEX, MergeParams
from .delta_extract import filter_param_keys, svd_compress_delta
from .manifold import lift_to_common_subspace, reconstructed_list_from_compressed
from .progress_util import piter
from .ties_manifold import ties_merge_coefficient_mats


def _as_state_dict(obj: nn.Module | Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if isinstance(obj, nn.Module):
        return dict(obj.state_dict())
    return dict(obj)


def _unique_cuda_device_keys(dev_list: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for d in dev_list:
        td = torch.device(d)
        if td.type != "cuda":
            continue
        k = str(td)
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _build_cuda_stream_pools(
    dev_list: list[str],
    num_workers: int,
    enabled: bool,
) -> dict[str, list[torch.cuda.Stream]]:
    """每张用到的 CUDA 卡上建若干 Stream，供不同 layer worker 叠加 kernel（仍受算子/显存限制）。"""
    if not enabled or not torch.cuda.is_available():
        return {}
    cuda_keys = _unique_cuda_device_keys(dev_list)
    if not cuda_keys:
        return {}
    n_streams = max(1, (int(num_workers) + len(cuda_keys) - 1) // len(cuda_keys))
    n_streams = min(n_streams, 32)
    pools: dict[str, list[torch.cuda.Stream]] = {}
    for ds in cuda_keys:
        dev = torch.device(ds)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        with torch.cuda.device(idx):
            pools[ds] = [torch.cuda.Stream() for _ in range(n_streams)]
    return pools


def _stream_for_task(
    task_index: int,
    dev_list: list[str],
    stream_pools: dict[str, list[torch.cuda.Stream]],
) -> torch.cuda.Stream | None:
    d = dev_list[task_index % len(dev_list)]
    td = torch.device(d)
    if td.type != "cuda":
        return None
    key = str(td)
    pool = stream_pools.get(key)
    if not pool:
        return None
    per_dev = sum(
        1
        for j in range(task_index + 1)
        if str(torch.device(dev_list[j % len(dev_list)])) == key
    )
    return pool[(per_dev - 1) % len(pool)]


def _candidate_merge_keys(
    base_sd: dict[str, torch.Tensor],
    rl_sds: list[dict[str, torch.Tensor]],
) -> list[str]:
    common = set(base_sd.keys())
    for sd in rl_sds:
        common &= set(sd.keys())
    out: list[str] = []
    for k in sorted(common):
        t = base_sd[k]
        if not isinstance(t, torch.Tensor):
            continue
        if t.ndim != 2 or not t.dtype.is_floating_point:
            continue
        ok = True
        for sd in rl_sds:
            u = sd[k]
            if u.shape != t.shape or not u.dtype.is_floating_point:
                ok = False
                break
        if ok:
            out.append(k)
    return out


def merge_state_dict_ties_3d(
    base_sd: dict[str, torch.Tensor],
    rl_sds: list[dict[str, torch.Tensor]],
    target_layers: list[str] | None,
    params: MergeParams,
    device: torch.device | str,
    param_regex: str | None = DEFAULT_PARAM_REGEX,
    use_per_delta_compression: bool = True,
    dtype_compute: torch.dtype = torch.float32,
    num_workers: int = 1,
    worker_devices: list[str] | None = None,
    merge_cuda_streams: bool = True,
) -> dict[str, torch.Tensor]:
    """
    对 base + 多个 RL checkpoint 的 task vector 在公共子空间内做 TIES 合并。
    若 use_per_delta_compression=True，则先对各自 ΔW 做 95% 能量截断再重构，再做联合 SVD（与 step.md 一致）。
    """
    device = torch.device(device) if isinstance(device, str) else device
    merged = {k: v.clone() for k, v in base_sd.items()}
    candidates = _candidate_merge_keys(base_sd, rl_sds)
    keys = filter_param_keys(candidates, param_regex, target_layers)
    if not keys:
        return merged

    dev_list = worker_devices if worker_devices else [str(device)]
    if num_workers <= 1:
        for key in piter(keys, desc="merge SVD+manifold+TIES", unit="layer", total=len(keys)):
            out = _merge_one_key_from_states(
                key,
                base_sd,
                rl_sds,
                params=params,
                device=dev_list[0],
                use_per_delta_compression=use_per_delta_compression,
                dtype_compute=dtype_compute,
                cuda_stream=None,
            )
            if out is not None:
                merged[key] = out
        return merged

    stream_pools = _build_cuda_stream_pools(dev_list, int(num_workers), merge_cuda_streams)
    fut2key = {}
    with ThreadPoolExecutor(max_workers=int(num_workers)) as ex:
        for i, key in enumerate(keys):
            d = dev_list[i % len(dev_list)]
            fut = ex.submit(
                _merge_one_key_from_states,
                key,
                base_sd,
                rl_sds,
                params,
                d,
                use_per_delta_compression,
                dtype_compute,
                _stream_for_task(i, dev_list, stream_pools),
            )
            fut2key[fut] = key
        for fut in piter(as_completed(fut2key), desc="merge SVD+manifold+TIES (parallel)", unit="layer", total=len(keys)):
            key = fut2key[fut]
            out = fut.result()
            if out is not None:
                merged[key] = out

    return merged


def ties_on_3d_manifold(
    base_model: nn.Module | Mapping[str, torch.Tensor],
    rl_models: list[nn.Module | Mapping[str, torch.Tensor]],
    target_layers: list[str] | None,
    *,
    topk_singular: int = 3,
    joint_energy_keep: float | None = DEFAULT_JOINT_ENERGY_KEEP,
    per_delta_energy_keep: float = DEFAULT_ENERGY_KEEP,
    prune_threshold: float = 1e-4,
    device: str | torch.device = "cpu",
    param_regex: str | None = DEFAULT_PARAM_REGEX,
    use_per_delta_compression: bool = True,
    dtype_compute: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """
    在公共低维子空间上对多个 RL 模型的增量执行 TIES 风格合并，返回完整 state_dict。

    target_layers: 若为 None，则对所有符合 param_regex 的 2D 浮点权重键合并。
    """
    base_sd = _as_state_dict(base_model)
    rl_sds = [_as_state_dict(m) for m in rl_models]
    params = MergeParams(
        per_delta_energy_keep=per_delta_energy_keep,
        topk_singular=topk_singular,
        joint_energy_keep=joint_energy_keep,
        prune_threshold=prune_threshold,
    )
    return merge_state_dict_ties_3d(
        base_sd,
        rl_sds,
        target_layers,
        params,
        device=device,
        param_regex=param_regex,
        use_per_delta_compression=use_per_delta_compression,
        dtype_compute=dtype_compute,
    )


def merge_from_delta_bundle(
    base_sd: dict[str, torch.Tensor],
    bundle: dict[str, Any],
    params: MergeParams,
    device: torch.device | str,
    dtype_compute: torch.dtype = torch.float32,
    num_workers: int = 1,
    worker_devices: list[str] | None = None,
    merge_cuda_streams: bool = True,
) -> dict[str, torch.Tensor]:
    """
    bundle 格式（由 extract 命令写出）:
      { "keys": { param_name: [ {U,S,Vh,...}, ... per expert ] }, "meta": {...} }
    """
    device = torch.device(device) if isinstance(device, str) else device
    merged = {k: v.clone() for k, v in base_sd.items()}
    keys_block = bundle.get("keys", bundle)
    items = list(keys_block.items())
    if not items:
        return merged

    dev_list = worker_devices if worker_devices else [str(device)]
    if num_workers <= 1:
        for key, comp_list in piter(items, desc="merge from bundle", unit="layer", total=len(items)):
            out = _merge_one_key_from_bundle(
                key,
                comp_list,
                base_sd=base_sd,
                params=params,
                device=dev_list[0],
                dtype_compute=dtype_compute,
                cuda_stream=None,
            )
            if out is not None:
                merged[key] = out
        return merged

    stream_pools = _build_cuda_stream_pools(dev_list, int(num_workers), merge_cuda_streams)
    fut2key = {}
    with ThreadPoolExecutor(max_workers=int(num_workers)) as ex:
        for i, (key, comp_list) in enumerate(items):
            d = dev_list[i % len(dev_list)]
            fut = ex.submit(
                _merge_one_key_from_bundle,
                key,
                comp_list,
                base_sd,
                params,
                d,
                dtype_compute,
                _stream_for_task(i, dev_list, stream_pools),
            )
            fut2key[fut] = key
        for fut in piter(as_completed(fut2key), desc="merge from bundle (parallel)", unit="layer", total=len(items)):
            key = fut2key[fut]
            out = fut.result()
            if out is not None:
                merged[key] = out
    return merged


def _merge_one_key_from_states(
    key: str,
    base_sd: dict[str, torch.Tensor],
    rl_sds: list[dict[str, torch.Tensor]],
    params: MergeParams,
    device: str | torch.device,
    use_per_delta_compression: bool,
    dtype_compute: torch.dtype,
    cuda_stream: torch.cuda.Stream | None = None,
) -> torch.Tensor | None:
    if key not in base_sd:
        return None
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    stream_ctx = torch.cuda.stream(cuda_stream) if cuda_stream is not None else nullcontext()
    with stream_ctx:
        W0 = base_sd[key].to(device=dev, non_blocking=True)
        deltas: list[torch.Tensor] = []
        for sd in rl_sds:
            Wi = sd[key].to(device=dev, non_blocking=True)
            d = Wi - W0
            if use_per_delta_compression:
                comp = svd_compress_delta(d, energy_keep=params.per_delta_energy_keep, dtype_compute=dtype_compute)
                from .delta_extract import reconstruct_delta

                d = reconstruct_delta(comp, out_dtype=dtype_compute).to(device=dev, non_blocking=True)
            deltas.append(d)
        U_sub, coeff_list = lift_to_common_subspace(
            deltas,
            topk_singular=params.topk_singular,
            joint_energy_keep=params.joint_energy_keep,
            dtype_compute=dtype_compute,
        )
        if U_sub.shape[1] == 0:
            out = None
        else:
            C_merged = ties_merge_coefficient_mats(coeff_list, params.prune_threshold)
            delta_merged = U_sub @ C_merged
            out = (W0 + delta_merged).to(
                device=base_sd[key].device, dtype=base_sd[key].dtype, non_blocking=False
            )
    if cuda_stream is not None:
        cuda_stream.synchronize()
    return out


def _merge_one_key_from_bundle(
    key: str,
    comp_list: Any,
    base_sd: dict[str, torch.Tensor],
    params: MergeParams,
    device: str | torch.device,
    dtype_compute: torch.dtype,
    cuda_stream: torch.cuda.Stream | None = None,
) -> torch.Tensor | None:
    if key not in base_sd or not isinstance(comp_list, list):
        return None
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    stream_ctx = torch.cuda.stream(cuda_stream) if cuda_stream is not None else nullcontext()
    with stream_ctx:
        W0 = base_sd[key].to(device=dev, non_blocking=True)
        deltas = reconstructed_list_from_compressed(comp_list, device=dev, out_dtype=dtype_compute)
        U_sub, coeff_list = lift_to_common_subspace(
            deltas,
            topk_singular=params.topk_singular,
            joint_energy_keep=params.joint_energy_keep,
            dtype_compute=dtype_compute,
        )
        if U_sub.shape[1] == 0:
            out = None
        else:
            C_merged = ties_merge_coefficient_mats(coeff_list, params.prune_threshold)
            delta_merged = U_sub @ C_merged
            out = (W0 + delta_merged).to(
                device=base_sd[key].device, dtype=base_sd[key].dtype, non_blocking=False
            )
    if cuda_stream is not None:
        cuda_stream.synchronize()
    return out
