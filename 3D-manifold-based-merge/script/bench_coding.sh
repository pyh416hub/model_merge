#!/usr/bin/env bash
#
# Coding benchmark runner (appendix-style, transformers + HF datasets)
#
# 用法示例:
#   bash script/bench_coding.sh
#   CUDA_VISIBLE_DEVICES=3 MODEL_DIR=artifacts/merged-hf-model bash script/bench_coding.sh
#   MAX_EXAMPLES=100 BON_N=4 bash script/bench_coding.sh
#
# 说明:
# - 当前代码已稳定支持 MBPP（Pass@1 + BoN）。
# - 其余 coding 数据集可通过 HF dataset id 作为可选项接入（见下方可选环境变量）。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_DIR="${MODEL_DIR:-${ROOT}/artifacts/merged-hf-model}"
DEVICE="${DEVICE:-cuda}"
TORCH_DTYPE="${TORCH_DTYPE:-auto}"
OUT_DIR="${OUT_DIR:-${ROOT}/artifacts/bench_results/coding}"
MAX_EXAMPLES="${MAX_EXAMPLES:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-0.95}"
BON_N="${BON_N:-4}"

# 可选: 将来扩展到其它 coding benchmark 时使用
LIVEBENCH_DATASET="${LIVEBENCH_DATASET:-}"
LIVECODEBENCH_DATASET="${LIVECODEBENCH_DATASET:-}"
CODECONTESTS_DATASET="${CODECONTESTS_DATASET:-}"
CODEFORCES_DATASET="${CODEFORCES_DATASET:-}"

# HuggingFace hub mirror (for regions where huggingface.co is unavailable)
# 默认开启镜像；若你想禁用，设 HF_MIRROR=0
HF_MIRROR="${HF_MIRROR:-1}"
if [[ "${HF_MIRROR}" == "1" ]]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi
# 在部分环境下可避免额外传输后端引起的问题
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[error] MODEL_DIR not found: ${MODEL_DIR}" >&2
  exit 1
fi

CMD=(
  "${PYTHON_BIN}" -m script.run_merge bench
  --model "${MODEL_DIR}"
  --device "${DEVICE}"
  --torch-dtype "${TORCH_DTYPE}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --temperature "${TEMPERATURE}"
  --top-p "${TOP_P}"
  --out-dir "${OUT_DIR}"
  --run-mbpp
  --bon-n "${BON_N}"
)

if [[ -n "${MAX_EXAMPLES}" ]]; then
  CMD+=(--max-examples "${MAX_EXAMPLES}")
fi

echo "== Running coding benchmark (MBPP) =="
echo "MODEL_DIR=${MODEL_DIR}"
echo "DEVICE=${DEVICE}"
echo "OUT_DIR=${OUT_DIR}"
echo "BON_N=${BON_N}"
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "HF_ENDPOINT=${HF_ENDPOINT}"
fi
if [[ -n "${MAX_EXAMPLES}" ]]; then
  echo "MAX_EXAMPLES=${MAX_EXAMPLES}"
fi

"${CMD[@]}"

echo ""
echo "Done. Results:"
echo "  ${OUT_DIR}/summary.json"
echo "  ${OUT_DIR}/coding/mbpp_results.json"

if [[ -n "${LIVEBENCH_DATASET}${LIVECODEBENCH_DATASET}${CODECONTESTS_DATASET}${CODEFORCES_DATASET}" ]]; then
  echo ""
  echo "Note: dataset IDs for additional coding benchmarks were provided,"
  echo "but current runner only executes MBPP in this script."
fi

