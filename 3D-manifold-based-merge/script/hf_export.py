"""将合并后的 state_dict 导出为可直接 Hugging Face from_pretrained 的目录布局。"""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

_SKIP_TOP_LEVEL_DIRS = frozenset({".git", "__pycache__", ".cache", "venv", ".venv"})


def is_hf_weight_filename(filename: str) -> bool:
    """判断 base 仓库中应跳过的权重相关文件名（不拷贝到导出目录）。"""
    n = filename.lower()
    if n in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"):
        return True
    if n.startswith("model-") and n.endswith(".safetensors") and "-of-" in n:
        return True
    return False


def _remove_stale_weight_files(export_dir: Path) -> None:
    """删除目标目录中可能残留的旧权重/分片，避免与新的单文件 model.safetensors 混用。"""
    for pattern in ("model*.safetensors", "pytorch_model*.bin"):
        for p in export_dir.glob(pattern):
            try:
                p.unlink()
            except OSError:
                pass
    idx = export_dir / "model.safetensors.index.json"
    if idx.is_file():
        try:
            idx.unlink()
        except OSError:
            pass


def _copy_hf_skeleton(base_dir: Path, export_dir: Path) -> None:
    """复制 config、tokenizer、generation_config 等非权重文件。"""
    for item in base_dir.iterdir():
        if item.name in _SKIP_TOP_LEVEL_DIRS:
            continue
        if item.is_file():
            if is_hf_weight_filename(item.name):
                continue
            shutil.copy2(item, export_dir / item.name)
        elif item.is_dir():
            dest = export_dir / item.name
            shutil.copytree(item, dest, dirs_exist_ok=True)


def export_hf_model_directory(
    base_model_dir: Path | str,
    export_dir: Path | str,
    state_dict: dict[str, torch.Tensor],
) -> None:
    """
    在 export_dir 生成与 Hugging Face Hub 单文件权重布局一致的模型目录：
    - 从 base 复制除权重外的文件；
    - 写入 model.safetensors（整模合并结果）；
    - 清除目标目录内旧分片与 index，避免加载歧义。
    """
    from safetensors.torch import save_file

    base = Path(base_model_dir).resolve()
    out = Path(export_dir).resolve()

    if not base.is_dir():
        raise ValueError(f"--base 须为 HF 模型目录: {base}")
    if out.resolve() == base.resolve():
        raise ValueError(
            "导出目录不能与 --base 相同，否则将删除 base 内原有权重。请指定新目录，例如 ./merged-hf-model"
        )

    out.mkdir(parents=True, exist_ok=True)
    _remove_stale_weight_files(out)
    _copy_hf_skeleton(base, out)
    _remove_stale_weight_files(out)

    contiguous = {k: v.contiguous() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()}
    save_file(contiguous, str(out / "model.safetensors"))
