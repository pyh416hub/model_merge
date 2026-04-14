"""TIES-on-3D-Manifold：增量压缩、公共子空间、流形内 TIES 合并。"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__all__ = [
    "CompressedDelta",
    "MergeParams",
    "DEFAULT_ENERGY_KEEP",
    "DEFAULT_JOINT_ENERGY_KEEP",
    "DEFAULT_TOPK_SINGULAR",
    "DEFAULT_PRUNE_THRESHOLD",
    "DEFAULT_PARAM_REGEX",
    "ties_on_3d_manifold",
]

if TYPE_CHECKING:
    from .config import CompressedDelta, MergeParams

    def ties_on_3d_manifold(*args: Any, **kwargs: Any) -> Any: ...


def __getattr__(name: str) -> Any:
    if name == "ties_on_3d_manifold":
        return importlib.import_module(".merge_model", __package__).ties_on_3d_manifold
    if name in (
        "CompressedDelta",
        "MergeParams",
        "DEFAULT_ENERGY_KEEP",
        "DEFAULT_JOINT_ENERGY_KEEP",
        "DEFAULT_TOPK_SINGULAR",
        "DEFAULT_PRUNE_THRESHOLD",
        "DEFAULT_PARAM_REGEX",
    ):
        return getattr(importlib.import_module(".config", __package__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
