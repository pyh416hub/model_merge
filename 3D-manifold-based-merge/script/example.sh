#!/usr/bin/env bash
#
# TIES-on-3D-Manifold 完整示例流水线：几何诊断 -> 抽取压缩增量 -> 合并权重
#
# 用法（在任意目录均可）:
#   bash /path/to/3D-manifold-based-merge/script/example.sh
#   bash script/example.sh --eval-only          # 只跑几何诊断
#   bash script/example.sh --extract-only       # 只生成 deltas.pt
#   bash script/example.sh --merge-only           # 只合并（默认直接读各 expert 目录）
#   bash script/example.sh --merge-only --merge-from-bundle   # 用 deltas.pt 合并
#   DEVICE=cuda MERGE_MAX_KEYS=8 bash script/example.sh       # 全流程但 extract 只处理 8 层
#   CUDA_VISIBLE_DEVICES=1 bash script/example.sh --eval-only # 只用物理 GPU 1（进程里 cuda 即该卡）
#   VISIBLE_GPU=1 bash script/example.sh --eval-only            # 同上简写
#
# 环境变量（可选）:
#   PYTHON            默认 python3
#   DEVICE            默认 cuda（无 GPU 时改为 cpu）；eval 拼大张量 OOM 时可设 cpu
#   CUDA_VISIBLE_DEVICES  限制可见物理 GPU，如 0 或 0,1；不设则可见全部卡
#   VISIBLE_GPU       简写：仅当未设置 CUDA_VISIBLE_DEVICES 时，export 为其值
#   QWEN_BASE_DIR     base 模型目录，默认 <仓库>/qwen-model/base
#   QWEN_RL_DIR       RL 根目录，默认 <仓库>/qwen-model/RL
#   MERGE_ARTIFACTS_DIR  输出目录，默认 <仓库>/artifacts（deltas.pt、合并 HF 目录在此，不必与模型权重同路径）
#   TORCH_DTYPE       传 --torch-dtype，如 bfloat16；不设则不加该参数
#   COMPUTE_DTYPE     默认 float32
#   EVAL_MAX_KEYS     eval-geometry 的 --max-keys，默认 20
#   MERGE_MAX_KEYS    extract-deltas 的 --max-keys；不设则处理全部匹配层（耗时长）
#   TOPK              联合子空间：若 SUBSPACE_TOPK_ONLY=1 则固定取前 TOPK 个左奇异方向；否则仅作上限相关（默认用能量取秩）
#   PRUNE_THRESHOLD   默认 1e-4
#   SKIP_EVAL / SKIP_EXTRACT / SKIP_MERGE  设为 1 跳过对应步骤
#   MERGE_USE_BUNDLE=1   全流程最后一步用 deltas.pt 合并（需先成功 extract）
#   MERGE_LAYOUT=weights MERGE_OUT=...  仅导出单文件权重（--layout weights --out *.safetensors）
#   MERGE_HF_DIR         HF 模型目录路径，默认 ${MERGE_ARTIFACTS_DIR}/merged-hf-model
#   JOINT_ENERGY_KEEP    覆盖 merge/eval 的 --joint-energy-keep（不设则 CLI 默认 0.9，按联合奇异值能量取子空间秩）
#   SUBSPACE_TOPK_ONLY=1  联合子空间仅用 TOPK 固定截断（--subspace-topk-only），忽略能量阈值
#   TQDM_DISABLE=1       关闭 SVD/合并/几何诊断等步骤的 tqdm 进度条（流水线日志更干净）
#   VIZ_DIR=...          eval-geometry 时额外写子空间系数散点图（PNG）到该目录，需 matplotlib
#   MERGE_WORKERS        merge 层级并行 worker 数；默认 1（串行）
#   MERGE_DEVICES        merge 并行设备列表（逗号分隔），如 cuda:0,cuda:1；不设则全部 worker 用 DEVICE
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON="${PYTHON:-python3}"
if [[ -n "${VISIBLE_GPU:-}" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${VISIBLE_GPU}"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES
fi

DEVICE="${DEVICE:-cuda}"
COMPUTE_DTYPE="${COMPUTE_DTYPE:-float32}"
EVAL_MAX_KEYS="${EVAL_MAX_KEYS:-20}"
TOPK="${TOPK:-3}"
PRUNE_THRESHOLD="${PRUNE_THRESHOLD:-1e-4}"
ENERGY_KEEP="${ENERGY_KEEP:-0.95}"
MERGE_WORKERS="${MERGE_WORKERS:-1}"
MERGE_DEVICES="${MERGE_DEVICES:-}"

BASE="${QWEN_BASE_DIR:-${ROOT}/qwen-model/base}"
RL="${QWEN_RL_DIR:-${ROOT}/qwen-model/RL}"
ARTIFACTS="${MERGE_ARTIFACTS_DIR:-${ROOT}/artifacts}"
DELTA_PT="${ARTIFACTS}/deltas.pt"
# 默认 merge 为 HF 目录（含 config/tokenizer + model.safetensors）；仅权重见 MERGE_LAYOUT=weights
MERGED_HF_DIR="${MERGE_HF_DIR:-${ARTIFACTS}/merged-hf-model}"
MERGED_WEIGHTS_ONLY="${ARTIFACTS}/merged.safetensors"

# 与 model-download.sh 中 RL 子目录名一致
EXPERTS=(
  "${RL}/ReasonFlux-Coder-7B"
  "${RL}/Qwen2.5-7B-Instruct-ToolRL-grpo-cold"
  "${RL}/RL-MemoryAgent-7B"
  "${RL}/ZeroSearch_google_V2_Qwen2.5_7B_Instruct"
  "${RL}/AutoTIR-Qwen2.5-7B-Instruct"
)

usage() {
  sed -n '2,45p' "$0"
}

TORCH_DTYPE_ARGS=()
if [[ -n "${TORCH_DTYPE:-}" ]]; then
  TORCH_DTYPE_ARGS=(--torch-dtype "${TORCH_DTYPE}")
fi

EXTRACT_MAX_ARGS=()
if [[ -n "${MERGE_MAX_KEYS:-}" ]]; then
  EXTRACT_MAX_ARGS=(--max-keys "${MERGE_MAX_KEYS}")
fi

SUBSPACE_TOPK_ARGS=()
if [[ "${SUBSPACE_TOPK_ONLY:-0}" == "1" ]]; then
  SUBSPACE_TOPK_ARGS=(--subspace-topk-only)
fi

MERGE_PARALLEL_ARGS=(--merge-workers "${MERGE_WORKERS}")
if [[ -n "${MERGE_DEVICES}" ]]; then
  MERGE_PARALLEL_ARGS+=(--merge-devices "${MERGE_DEVICES}")
fi

check_paths() {
  local ok=1
  if [[ ! -d "${BASE}" ]]; then
    echo "[error] 未找到 base 目录: ${BASE}" >&2
    ok=0
  fi
  local e
  for e in "${EXPERTS[@]}"; do
    if [[ ! -d "${e}" ]]; then
      echo "[error] 未找到 expert 目录: ${e}" >&2
      ok=0
    fi
  done
  if [[ "${ok}" -eq 0 ]]; then
    echo "请先运行 model-download.sh 或设置 QWEN_BASE_DIR / QWEN_RL_DIR" >&2
    exit 1
  fi
}

cmd_eval() {
  echo "========== 1/3 eval-geometry =========="
  VIZ_ARGS=()
  if [[ -n "${VIZ_DIR:-}" ]]; then
    VIZ_ARGS=(--viz-dir "${VIZ_DIR}")
  fi
  "${PYTHON}" -m script.run_merge eval-geometry \
    --base "${BASE}" \
    --experts "${EXPERTS[@]}" \
    --device "${DEVICE}" \
    --max-keys "${EVAL_MAX_KEYS}" \
    --topk "${TOPK}" \
    "${VIZ_ARGS[@]+"${VIZ_ARGS[@]}"}" \
    "${TORCH_DTYPE_ARGS[@]+"${TORCH_DTYPE_ARGS[@]}"}" \
    "${SUBSPACE_TOPK_ARGS[@]+"${SUBSPACE_TOPK_ARGS[@]}"}" \
    ${JOINT_ENERGY_KEEP:+--joint-energy-keep "${JOINT_ENERGY_KEEP}"}
}

cmd_extract() {
  echo "========== 2/3 extract-deltas =========="
  mkdir -p "${ARTIFACTS}"
  "${PYTHON}" -m script.run_merge extract-deltas \
    --base "${BASE}" \
    --experts "${EXPERTS[@]}" \
    --out "${DELTA_PT}" \
    --device "${DEVICE}" \
    --compute-dtype "${COMPUTE_DTYPE}" \
    --energy-keep "${ENERGY_KEEP}" \
    "${EXTRACT_MAX_ARGS[@]+"${EXTRACT_MAX_ARGS[@]}"}" \
    "${TORCH_DTYPE_ARGS[@]+"${TORCH_DTYPE_ARGS[@]}"}"
}

merge_cli_extra() {
  # 由 MERGE_LAYOUT 控制：默认 hf；weights 时须设置 MERGE_OUT 或使用 MERGED_WEIGHTS_ONLY
  local layout="${MERGE_LAYOUT:-hf}"
  local out_path="${MERGE_OUT:-}"
  if [[ "${layout}" == "weights" ]]; then
    out_path="${out_path:-${MERGED_WEIGHTS_ONLY}}"
    "${PYTHON}" -m script.run_merge merge \
      --base "${BASE}" \
      "$@" \
      --layout weights \
      --out "${out_path}" \
      --device "${DEVICE}" \
      --compute-dtype "${COMPUTE_DTYPE}" \
      "${MERGE_PARALLEL_ARGS[@]}" \
      --energy-keep "${ENERGY_KEEP}" \
      --topk "${TOPK}" \
      --prune-threshold "${PRUNE_THRESHOLD}" \
      "${TORCH_DTYPE_ARGS[@]+"${TORCH_DTYPE_ARGS[@]}"}" \
      "${SUBSPACE_TOPK_ARGS[@]+"${SUBSPACE_TOPK_ARGS[@]}"}" \
      ${JOINT_ENERGY_KEEP:+--joint-energy-keep "${JOINT_ENERGY_KEEP}"}
  else
    out_path="${out_path:-${MERGED_HF_DIR}}"
    mkdir -p "${out_path}"
    "${PYTHON}" -m script.run_merge merge \
      --base "${BASE}" \
      "$@" \
      --layout hf \
      --out "${out_path}" \
      --device "${DEVICE}" \
      --compute-dtype "${COMPUTE_DTYPE}" \
      "${MERGE_PARALLEL_ARGS[@]}" \
      --energy-keep "${ENERGY_KEEP}" \
      --topk "${TOPK}" \
      --prune-threshold "${PRUNE_THRESHOLD}" \
      "${TORCH_DTYPE_ARGS[@]+"${TORCH_DTYPE_ARGS[@]}"}" \
      "${SUBSPACE_TOPK_ARGS[@]+"${SUBSPACE_TOPK_ARGS[@]}"}" \
      ${JOINT_ENERGY_KEEP:+--joint-energy-keep "${JOINT_ENERGY_KEEP}"}
  fi
}

cmd_merge_disk() {
  echo "========== 3/3 merge（直接读 base + experts → HF 目录或单文件权重）=========="
  mkdir -p "${ARTIFACTS}"
  merge_cli_extra --experts "${EXPERTS[@]}"
}

cmd_merge_bundle() {
  echo "========== 3/3 merge（使用 extract 生成的 deltas.pt）=========="
  if [[ ! -f "${DELTA_PT}" ]]; then
    echo "[error] 未找到 ${DELTA_PT}，请先跑 extract 或 cmd_merge_disk" >&2
    exit 1
  fi
  mkdir -p "${ARTIFACTS}"
  merge_cli_extra --delta-bundle "${DELTA_PT}"
}

cd "${ROOT}"

EVAL_ONLY=0
EXTRACT_ONLY=0
MERGE_ONLY=0
MERGE_MODE="disk"
for arg in "$@"; do
  case "${arg}" in
    -h|--help) usage; exit 0 ;;
    --eval-only)   EVAL_ONLY=1 ;;
    --extract-only) EXTRACT_ONLY=1 ;;
    --merge-only)   MERGE_ONLY=1 ;;
    --merge-from-bundle) MERGE_MODE="bundle" ;;
  esac
done

if ! command -v "${PYTHON}" &>/dev/null; then
  echo "[error] 未找到解释器: ${PYTHON}" >&2
  exit 1
fi

check_paths

if [[ "${EVAL_ONLY}" -eq 1 ]]; then
  cmd_eval
  echo "完成（仅 eval-geometry）。"
  exit 0
fi
if [[ "${EXTRACT_ONLY}" -eq 1 ]]; then
  cmd_extract
  echo "完成（仅 extract-deltas）：${DELTA_PT}"
  exit 0
fi
if [[ "${MERGE_ONLY}" -eq 1 ]]; then
  if [[ "${MERGE_MODE}" == "bundle" ]]; then
    cmd_merge_bundle
  else
    cmd_merge_disk
  fi
  if [[ "${MERGE_LAYOUT:-hf}" == "weights" ]]; then
    echo "完成（仅 merge）：${MERGE_OUT:-${MERGED_WEIGHTS_ONLY}}"
  else
    echo "完成（仅 merge）：${MERGE_OUT:-${MERGED_HF_DIR}}"
    echo "可直接 AutoModelForCausalLM.from_pretrained 该目录。"
  fi
  exit 0
fi

# 全流程：eval -> extract -> merge（merge 默认再走一遍磁盘 expert，与 deltas 逻辑等价；若只想用 bundle 合并可设 MERGE_USE_BUNDLE=1）
if [[ "${SKIP_EVAL:-0}" != "1" ]]; then
  cmd_eval
  echo ""
fi
if [[ "${SKIP_EXTRACT:-0}" != "1" ]]; then
  cmd_extract
  echo ""
fi
if [[ "${SKIP_MERGE:-0}" != "1" ]]; then
  if [[ "${MERGE_USE_BUNDLE:-0}" == "1" ]]; then
    cmd_merge_bundle
  else
    cmd_merge_disk
  fi
  echo ""
fi

echo "========== 全部完成 =========="
echo "  压缩增量: ${DELTA_PT}"
if [[ "${MERGE_LAYOUT:-hf}" == "weights" ]]; then
  echo "  合并输出: ${MERGE_OUT:-${MERGED_WEIGHTS_ONLY}}（仅权重，需自配 config/tokenizer）"
else
  echo "  合并模型目录: ${MERGE_OUT:-${MERGED_HF_DIR}}（HF 标准布局，含 model.safetensors）"
fi
