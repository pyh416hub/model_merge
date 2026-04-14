#!/usr/bin/env bash
#
# TIES-on-3D-Manifold：仅合并三个 RL expert（与 example.sh 五模型并行存在）
#   - RL-MemoryAgent-7B
#   - ReasonFlux-Coder-7B
#   - Qwen2.5-7B-Instruct-ToolRL-grpo-cold
#
# 用法:
#   bash script/example2.sh
#   bash script/example2.sh --eval-only
#   bash script/example2.sh --extract-only
#   bash script/example2.sh --merge-only
#   bash script/example2.sh --merge-only --merge-from-bundle
#
# 单卡（物理 GPU 3，进程内为 cuda）:
#   CUDA_VISIBLE_DEVICES=3 MERGE_WORKERS=1 DEVICE=cuda bash script/example2.sh --merge-only --merge-from-bundle
#
# 另开一次实验不落盘覆盖上次结果:
#   MERGE_RUN_TAG=run2 bash script/example2.sh
#
# 产物默认写在独立子目录，不覆盖 example.sh 的 artifacts/deltas.pt、merged-hf-model：
#   根目录:   <repo>/artifacts/merge_three_experts
#             若设 MERGE_RUN_TAG=v2 则为 .../merge_three_experts_v2
#   deltas:   .../deltas.pt
#   HF 目录:  .../merged-hf-model
# 也可整目录自定义: MERGE_ARTIFACTS_DIR=/path/to/out
#
# 环境变量与 example.sh 一致（DEVICE、MERGE_WORKERS 等）。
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
_EX_ROOT="${ROOT}/artifacts"
if [[ -n "${MERGE_ARTIFACTS_DIR:-}" ]]; then
  ARTIFACTS="${MERGE_ARTIFACTS_DIR}"
elif [[ -n "${MERGE_RUN_TAG:-}" ]]; then
  ARTIFACTS="${_EX_ROOT}/merge_three_experts_${MERGE_RUN_TAG}"
else
  ARTIFACTS="${_EX_ROOT}/merge_three_experts"
fi
DELTA_PT="${ARTIFACTS}/deltas.pt"
MERGED_HF_DIR="${MERGE_HF_DIR:-${ARTIFACTS}/merged-hf-model}"
MERGED_WEIGHTS_ONLY="${ARTIFACTS}/merged.safetensors"

# 三模型（顺序即 merge / TIES 中的 expert 顺序）
EXPERTS=(
  "${RL}/RL-MemoryAgent-7B"
  "${RL}/ReasonFlux-Coder-7B"
  "${RL}/Qwen2.5-7B-Instruct-ToolRL-grpo-cold"
)

usage() {
  sed -n '2,29p' "$0"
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
    echo "请先放置三模型目录或设置 QWEN_BASE_DIR / QWEN_RL_DIR" >&2
    exit 1
  fi
}

cmd_eval() {
  echo "========== 1/3 eval-geometry（三 expert）=========="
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
  echo "========== 2/3 extract-deltas（三 expert → ${DELTA_PT}）=========="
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
  echo "========== 3/3 merge（base + 三 expert 目录）=========="
  mkdir -p "${ARTIFACTS}"
  merge_cli_extra --experts "${EXPERTS[@]}"
}

cmd_merge_bundle() {
  echo "========== 3/3 merge（bundle: ${DELTA_PT}）=========="
  if [[ ! -f "${DELTA_PT}" ]]; then
    echo "[error] 未找到 ${DELTA_PT}，请先跑 script/example2.sh --extract-only" >&2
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

echo "========== example2 全部完成（三 expert）=========="
echo "  压缩增量: ${DELTA_PT}"
if [[ "${MERGE_LAYOUT:-hf}" == "weights" ]]; then
  echo "  合并输出: ${MERGE_OUT:-${MERGED_WEIGHTS_ONLY}}"
else
  echo "  合并模型目录: ${MERGE_OUT:-${MERGED_HF_DIR}}"
fi
