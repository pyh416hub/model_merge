"""Step 1：参数增量 ΔW 与保存时 95% 能量 SVD 压缩。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from .config import DEFAULT_ENERGY_KEEP, CompressedDelta
from .progress_util import piter


def svd_compress_delta(
    delta: torch.Tensor,
    energy_keep: float = DEFAULT_ENERGY_KEEP,
    dtype_compute: torch.dtype = torch.float32,
) -> CompressedDelta:
    """
    对单个 ΔW 做 SVD，保留累计能量 >= energy_keep 的最小秩 r。
    若 Frobenius 能量过小，返回 rank=0 与空切片（重构为全零同形张量）。
    """
    shape = tuple(delta.shape)
    if delta.ndim != 2:
        raise ValueError(f"期望 2D 权重增量，得到 shape={shape}")

    work = delta.detach().to(device=delta.device, dtype=dtype_compute)
    U, S, Vh = torch.linalg.svd(work, full_matrices=False)
    denom = (S**2).sum()
    if denom.item() < 1e-20 or S.numel() == 0:
        z = torch.zeros(0, device=delta.device, dtype=dtype_compute)
        return CompressedDelta(
            U=U[:, :0],
            S=z,
            Vh=Vh[:0, :],
            rank=0,
            energy_keep=energy_keep,
            shape=shape,
        )

    energy = torch.cumsum(S**2, dim=0) / denom
    thr = energy.new_tensor(energy_keep, dtype=energy.dtype)
    r = int(torch.searchsorted(energy, thr).item()) + 1
    r = min(max(r, 1), S.numel())

    return CompressedDelta(
        U=U[:, :r].contiguous(),
        S=S[:r].contiguous(),
        Vh=Vh[:r, :].contiguous(),
        rank=r,
        energy_keep=energy_keep,
        shape=shape,
    )


def reconstruct_delta(compressed: CompressedDelta | dict[str, Any], out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """ΔW ≈ U diag(S) Vh。"""
    if isinstance(compressed, CompressedDelta):
        d = compressed.to_dict()
    else:
        d = compressed
    U, S, Vh = d["U"], d["S"], d["Vh"]
    shape = tuple(d["shape"])
    dev, dt = U.device, U.dtype
    if S.numel() == 0:
        t = torch.zeros(shape, device=dev, dtype=dt)
    else:
        t = (U * S.unsqueeze(0)) @ Vh
    if out_dtype is not None:
        t = t.to(out_dtype)
    return t


def compressed_delta_to_serializable(d: CompressedDelta) -> dict[str, Any]:
    return {
        "U": d.U.cpu(),
        "S": d.S.cpu(),
        "Vh": d.Vh.cpu(),
        "rank": d.rank,
        "energy_keep": d.energy_keep,
        "shape": list(d.shape),
    }


def load_compressed_entry(obj: dict[str, Any], map_location: str | torch.device | None = None) -> dict[str, Any]:
    U = obj["U"] if isinstance(obj["U"], torch.Tensor) else torch.tensor(obj["U"])
    S = obj["S"] if isinstance(obj["S"], torch.Tensor) else torch.tensor(obj["S"])
    Vh = obj["Vh"] if isinstance(obj["Vh"], torch.Tensor) else torch.tensor(obj["Vh"])
    if map_location is not None:
        U = U.to(map_location)
        S = S.to(map_location)
        Vh = Vh.to(map_location)
    return {
        "U": U,
        "S": S,
        "Vh": Vh,
        "rank": int(obj["rank"]),
        "energy_keep": float(obj["energy_keep"]),
        "shape": tuple(obj["shape"]),
    }


def filter_param_keys(
    keys: list[str],
    param_regex: str | None,
    target_layers: list[str] | None,
) -> list[str]:
    if target_layers is not None:
        s = set(target_layers)
        return [k for k in keys if k in s]
    if param_regex is None:
        return list(keys)
    rx = re.compile(param_regex)
    return [k for k in keys if rx.search(k)]


def build_compressed_deltas_for_key(
    base_sd: dict[str, torch.Tensor],
    expert_sds: list[dict[str, torch.Tensor]],
    key: str,
    energy_keep: float,
    device: torch.device,
    dtype_compute: torch.dtype,
) -> list[dict[str, Any]]:
    """对单个参数名，跨 expert 列表构建压缩增量（每项为可序列化 dict 结构）。"""
    W0 = base_sd[key].to(device=device)
    out: list[dict[str, Any]] = []
    inner_disable = len(expert_sds) <= 1
    for sd in piter(
        expert_sds,
        desc=f"SVD {key[:48]}{'…' if len(key) > 48 else ''}",
        unit="expert",
        leave=False,
        disable=inner_disable,
    ):
        Wi = sd[key].to(device=device)
        if W0.shape != Wi.shape:
            raise ValueError(f"形状不一致: {key} base {W0.shape} vs expert {Wi.shape}")
        delta = Wi - W0
        comp = svd_compress_delta(delta, energy_keep=energy_keep, dtype_compute=dtype_compute)
        out.append(compressed_delta_to_serializable(comp))
    return out


def save_delta_bundle(path: str, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(p))


def load_delta_bundle(path: str, map_location: str | torch.device | None = None) -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def build_extract_meta(
    base: str,
    experts: list[str],
    keys: list[str],
    energy_keep: float,
    compute_dtype: str,
    param_regex: str | None,
    target_keys: list[str] | None,
    max_keys: int | None,
) -> dict[str, Any]:
    """写入 bundle 的 meta，用于恢复时判断是否与当前配置一致。"""
    tk = list(target_keys) if target_keys else []
    return {
        "version": 1,
        "base": base,
        "experts": list(experts),
        "base_resolved": str(Path(base).resolve()),
        "experts_resolved": [str(Path(e).resolve()) for e in experts],
        "keys": list(keys),
        "energy_keep": float(energy_keep),
        "compute_dtype": str(compute_dtype),
        "param_regex": param_regex or "",
        "target_keys": tk,
        "max_keys": max_keys,
    }


def _normalize_target_keys(target_keys: list[str] | None) -> tuple[str, ...]:
    if not target_keys:
        return tuple()
    return tuple(sorted(target_keys))


def extract_settings_signature(meta: dict[str, Any]) -> tuple[Any, ...] | None:
    """与 extract 相关的、影响 SVD 结果的一致性签名（不含 keys 列表）。"""
    br = meta.get("base_resolved")
    er = meta.get("experts_resolved")
    if br is None or er is None:
        base = meta.get("base")
        ex = meta.get("experts")
        if not base or not ex:
            return None
        br = str(Path(str(base)).resolve())
        er = [str(Path(str(e)).resolve()) for e in ex]
    er_t = tuple(er)
    tk = meta.get("target_keys")
    if tk is None:
        tk_t = tuple()
    else:
        tk_t = tuple(sorted(str(x) for x in tk))
    return (
        br,
        er_t,
        float(meta.get("energy_keep", 0.0)),
        str(meta.get("compute_dtype", "float32")),
        str(meta.get("param_regex", "")),
        tk_t,
        meta.get("max_keys"),
    )


def current_extract_settings_signature(
    base: str,
    experts: list[str],
    energy_keep: float,
    compute_dtype: str,
    param_regex: str | None,
    target_keys: list[str] | None,
    max_keys: int | None,
) -> tuple[Any, ...]:
    return (
        str(Path(base).resolve()),
        tuple(str(Path(e).resolve()) for e in experts),
        float(energy_keep),
        str(compute_dtype),
        param_regex or "",
        _normalize_target_keys(target_keys),
        max_keys,
    )


def _is_valid_compressed_list(entry: Any, num_experts: int, energy_keep: float) -> bool:
    if not isinstance(entry, list) or len(entry) != num_experts:
        return False
    for item in entry:
        if not isinstance(item, dict):
            return False
        for k in ("U", "S", "Vh", "shape", "rank", "energy_keep"):
            if k not in item:
                return False
        try:
            if abs(float(item["energy_keep"]) - float(energy_keep)) > 1e-6:
                return False
        except (TypeError, ValueError):
            return False
    return True


def merge_extract_payload_with_resume(
    base: str,
    experts: list[str],
    keys: list[str],
    energy_keep: float,
    compute_dtype: str,
    param_regex: str | None,
    target_keys: list[str] | None,
    max_keys: int | None,
    base_sd: dict[str, torch.Tensor],
    expert_sds: list[dict[str, torch.Tensor]],
    device: torch.device,
    dtype_compute: torch.dtype,
    old_bundle: dict[str, Any] | None,
) -> tuple[dict[str, Any], int, int]:
    """
    若 old_bundle 与当前设置一致，则对已缓存的 key 跳过 SVD，仅计算缺失或无效项。

    返回 (payload, n_reused, n_computed)。
    """
    sig_cur = current_extract_settings_signature(
        base, experts, energy_keep, compute_dtype, param_regex, target_keys, max_keys
    )
    old_meta = (old_bundle or {}).get("meta", {})
    sig_old = extract_settings_signature(old_meta)
    can_reuse_partial = sig_old == sig_cur

    old_keys_block: dict[str, Any] = (old_bundle or {}).get("keys", {})
    n_ex = len(expert_sds)
    keys_payload: dict[str, Any] = {}
    reused = 0
    computed = 0

    if old_bundle is not None and not can_reuse_partial:
        print(
            "[extract] 已有 bundle 与当前 base/experts/energy_keep/compute_dtype/param_regex/target_keys/max_keys 不一致，全量重算 SVD",
            flush=True,
        )

    key_iter = piter(keys, desc="extract SVD", unit="layer", total=len(keys))
    for key in key_iter:
        if (
            can_reuse_partial
            and key in old_keys_block
            and _is_valid_compressed_list(old_keys_block[key], n_ex, energy_keep)
        ):
            keys_payload[key] = old_keys_block[key]
            reused += 1
            continue
        keys_payload[key] = build_compressed_deltas_for_key(
            base_sd,
            expert_sds,
            key,
            energy_keep=energy_keep,
            device=device,
            dtype_compute=dtype_compute,
        )
        computed += 1

    meta = build_extract_meta(
        base, experts, list(keys), energy_keep, compute_dtype, param_regex, target_keys, max_keys
    )
    payload = {"meta": meta, "keys": keys_payload}
    return payload, reused, computed


def load_hf_state_dict(model_path: str, torch_dtype: str | torch.dtype | None = None) -> dict[str, torch.Tensor]:
    """从 HuggingFace 目录或模型 id 加载权重 state_dict（需 transformers）。"""
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as e:
        raise ImportError("加载 HF 模型需要安装 transformers") from e

    dtype_kw: dict[str, Any] = {}
    if torch_dtype is not None:
        if isinstance(torch_dtype, str):
            dtype_kw["torch_dtype"] = getattr(torch, torch_dtype) if hasattr(torch, torch_dtype) else torch_dtype
        else:
            dtype_kw["torch_dtype"] = torch_dtype
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        **dtype_kw,
    )
    return model.state_dict()
