"""可选进度条：依赖 tqdm，可通过 TQDM_DISABLE=1 关闭。"""

from __future__ import annotations

import os
import sys
from typing import Any, Iterable, Iterator, TypeVar

T = TypeVar("T")


def _progress_disabled() -> bool:
    return os.environ.get("TQDM_DISABLE", "").strip().lower() in ("1", "true", "yes")


def piter(
    iterable: Iterable[T],
    desc: str | None = None,
    total: int | None = None,
    unit: str = "it",
    leave: bool = True,
    disable: bool = False,
    **kwargs: Any,
) -> Iterator[T]:
    if disable or _progress_disabled():
        return iter(iterable)
    try:
        from tqdm import tqdm
    except ImportError:
        return iter(iterable)
    return tqdm(
        iterable,
        desc=desc,
        total=total,
        unit=unit,
        leave=leave,
        file=sys.stderr,
        dynamic_ncols=True,
        **kwargs,
    )
