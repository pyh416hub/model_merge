#!/usr/bin/env bash
#
# 从 Hugging Face 下载 Qwen2.5-7B 族群：1 个 base + 5 个 RL 专家模型
#
# 默认落盘路径（可用环境变量覆盖）:
#   base  -> /NAS/huangkx/yhpi/model_merge/3D-manifold-based-merge/qwen-model/base
#   RL    -> /NAS/huangkx/yhpi/model_merge/3D-manifold-based-merge/qwen-model/RL/<子模型>
#
# 用法:
#   export HF_TOKEN=hf_xxx            # 强烈建议：镜像站 429 时官方也认 token，读写权限用只读即可
#   bash model-download.sh
#   export HF_ENDPOINT=https://huggingface.co   # 全程走官方（配合 HFtoken 更稳）
#   export HF_NO_OFFICIAL_FALLBACK=1   # 禁止失败后自动改走官方 hub
#   bash model-download.sh --base-only
#   bash model-download.sh --rl-only
#
# 可调（缓解 429）:
#   HF_DOWNLOAD_RETRIES=6              # 每个模型最大尝试轮数（每轮含镜像失败后的官方回退）
#   HF_DOWNLOAD_PAUSE_SEC=15           # 成功下载一个模型后的休息秒数（降低连续请求）
#   HF_FALLBACK_OFFICIAL=1             # 默认 1：镜像下载失败时自动用 https://huggingface.co 再试
#
# 国内镜像: 未设置 HF_ENDPOINT 时默认 https://hf-mirror.com
#
# 依赖:
#   pip install -U "huggingface_hub[cli]"   # 提供 hf / huggingface-cli
# 可选加速:
#   pip install hf_transfer && export HF_HUB_ENABLE_HF_TRANSFER=1

set -euo pipefail

# Hugging Face Hub 端点
if [[ -z "${HF_ENDPOINT:-}" ]]; then
  if [[ -n "${NO_HF_MIRROR:-}" ]]; then
    export HF_ENDPOINT="https://huggingface.co"
  else
    export HF_ENDPOINT="https://hf-mirror.com"
  fi
else
  export HF_ENDPOINT
fi

# Token：hub 同时认 HF_TOKEN 与 HUGGINGFACE_HUB_TOKEN，这里对齐一份
if [[ -n "${HF_TOKEN:-}" && -z "${HUGGINGFACE_HUB_TOKEN:-}" ]]; then
  export HUGGINGFACE_HUB_TOKEN="${HF_TOKEN}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DEFAULT_QWEN_ROOT="${SCRIPT_DIR}/qwen-model"
BASE_DIR="${QWEN_BASE_DIR:-${DEFAULT_QWEN_ROOT}/base}"
RL_ROOT="${QWEN_RL_DIR:-${DEFAULT_QWEN_ROOT}/RL}"

HF_OFFICIAL="${HF_OFFICIAL_ENDPOINT:-https://huggingface.co}"
HF_DOWNLOAD_RETRIES="${HF_DOWNLOAD_RETRIES:-6}"
HF_DOWNLOAD_PAUSE_SEC="${HF_DOWNLOAD_PAUSE_SEC:-15}"
HF_FALLBACK_OFFICIAL="${HF_FALLBACK_OFFICIAL:-1}"

require_cli() {
  if command -v hf &>/dev/null; then
    return 0
  fi
  if command -v huggingface-cli &>/dev/null; then
    return 0
  fi
  echo "未找到 hf / huggingface-cli，请安装: pip install -U 'huggingface_hub[cli]'" >&2
  exit 1
}

# 优先使用新版 hf download，避免弃用警告
_download_impl() {
  local repo_id="$1"
  local dest="$2"
  if command -v hf &>/dev/null; then
    hf download "${repo_id}" --local-dir "${dest}"
  else
    huggingface-cli download "${repo_id}" --local-dir "${dest}"
  fi
}

# 在指定 HF_ENDPOINT 下执行一次下载（当前 shell 已 export HF_ENDPOINT 时也可不传）
_download_with_endpoint() {
  local ep="$1"
  local repo_id="$2"
  local dest="$3"
  HF_ENDPOINT="${ep}" _download_impl "${repo_id}" "${dest}"
}

looks_complete() {
  local d="$1"
  [[ -f "${d}/config.json" ]] || return 1
  if [[ -f "${d}/model.safetensors" ]] || [[ -f "${d}/pytorch_model.bin" ]]; then
    return 0
  fi
  local sh
  sh=$(compgen -G "${d}/model-*.safetensors" || true)
  [[ -n "${sh}" ]]
}

download_repo_to() {
  local repo_id="$1"
  local dest="$2"
  local primary_ep="${HF_ENDPOINT}"

  if looks_complete "${dest}"; then
    echo "[skip] 已存在: ${dest}  (${repo_id})"
    return 0
  fi

  mkdir -p "${dest}"

  local attempt=0
  while (( attempt < HF_DOWNLOAD_RETRIES )); do
    ((attempt++)) || true
    echo "[download] (${primary_ep}) ${repo_id} -> ${dest}  (第 ${attempt}/${HF_DOWNLOAD_RETRIES} 次)"

    set +e
    _download_with_endpoint "${primary_ep}" "${repo_id}" "${dest}"
    local rc=$?
    set -e

    if [[ "${rc}" -eq 0 ]] && looks_complete "${dest}"; then
      echo "[done]   ${repo_id}"
      sleep "${HF_DOWNLOAD_PAUSE_SEC}"
      return 0
    fi

    echo "[warn]  下载未成功 (exit=${rc})，仓库: ${repo_id}" >&2

    # 镜像限流(429)等：自动改走官方再试（官方侧也建议带 HF_TOKEN）
    if [[ "${HF_FALLBACK_OFFICIAL}" == "1" ]] && [[ -z "${HF_NO_OFFICIAL_FALLBACK:-}" ]] && [[ "${primary_ep}" != "${HF_OFFICIAL}" ]]; then
        echo "[retry] 使用官方 Hub: ${HF_OFFICIAL}（若仍失败请确认 export HF_TOKEN=...）" >&2
        set +e
        _download_with_endpoint "${HF_OFFICIAL}" "${repo_id}" "${dest}"
        rc=$?
        set -e
        if [[ "${rc}" -eq 0 ]] && looks_complete "${dest}"; then
          echo "[done]   ${repo_id}  (via official hub)"
          sleep "${HF_DOWNLOAD_PAUSE_SEC}"
          return 0
        fi
    fi

    local wait=$(( 30 + attempt * 30 ))
    if (( wait > 300 )); then wait=300; fi
    echo "[retry] ${wait}s 后重试..." >&2
    sleep "${wait}"
  done

  echo "[error] 多次重试仍失败: ${repo_id} -> ${dest}" >&2
  echo "  建议: export HF_TOKEN=<https://huggingface.co/settings/tokens 只读即可>" >&2
  echo "  或:   export HF_ENDPOINT=${HF_OFFICIAL} 后直接重跑本脚本" >&2
  return 1
}

BASE_REPO="Qwen/Qwen2.5-7B-Instruct"

RL_MODELS=(
  "ReasonFlux-Coder-7B|Gen-Verse/ReasonFlux-Coder-7B"
  "Qwen2.5-7B-Instruct-ToolRL-grpo-cold|emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold"
  "RL-MemoryAgent-7B|BytedTsinghua-SIA/RL-MemoryAgent-7B"
  "ZeroSearch_google_V2_Qwen2.5_7B_Instruct|Alibaba-NLP/ZeroSearch_google_V2_Qwen2.5_7B_Instruct"
  "AutoTIR-Qwen2.5-7B-Instruct|Weiyifan/AutoTIR-Qwen2.5-7B-Instruct"
)

BASE_ONLY=0
RL_ONLY=0
for arg in "$@"; do
  case "${arg}" in
    --base-only) BASE_ONLY=1 ;;
    --rl-only)   RL_ONLY=1 ;;
    -h|--help)
      sed -n '2,40p' "$0"
      exit 0
      ;;
  esac
done

require_cli

if [[ -z "${HF_TOKEN:-${HUGGINGFACE_HUB_TOKEN:-}}" ]] && [[ "${HF_ENDPOINT}" == *"hf-mirror"* ]]; then
  echo "[提示] 当前为 hf-mirror，匿名 IP 易触发 429。建议在 huggingface.co 创建只读 Token 后执行:" >&2
  echo "       export HF_TOKEN=hf_xxxxx" >&2
  echo ""
fi

echo "=============================================="
echo "HF_ENDPOINT: ${HF_ENDPOINT}"
if [[ -n "${HF_TOKEN:-${HUGGINGFACE_HUB_TOKEN:-}}" ]]; then
  echo "HF_TOKEN: 已设置"
else
  echo "HF_TOKEN: 未设置"
fi
echo "Base 目录: ${BASE_DIR}"
echo "RL 目录:   ${RL_ROOT}/<子模型>"
echo "=============================================="
echo ""

if [[ "${RL_ONLY}" -eq 0 ]]; then
  download_repo_to "${BASE_REPO}" "${BASE_DIR}"
  echo ""
fi

if [[ "${BASE_ONLY}" -eq 0 ]]; then
  mkdir -p "${RL_ROOT}"
  for entry in "${RL_MODELS[@]}"; do
    IFS='|' read -r local_name repo_id <<<"${entry}"
    download_repo_to "${repo_id}" "${RL_ROOT}/${local_name}"
    echo ""
  done
fi

echo "全部完成。"
echo ""
echo "与 script/run_merge.py 配合示例:"
echo "  BASE=\"${BASE_DIR}\""
echo "  python3 -m script.run_merge extract-deltas --base \"\${BASE}\" \\"
echo "    --experts \\"
echo "      \"${RL_ROOT}/ReasonFlux-Coder-7B\" \\"
echo "      \"${RL_ROOT}/Qwen2.5-7B-Instruct-ToolRL-grpo-cold\" \\"
echo "      \"${RL_ROOT}/RL-MemoryAgent-7B\" \\"
echo "      \"${RL_ROOT}/ZeroSearch_google_V2_Qwen2.5_7B_Instruct\" \\"
echo "      \"${RL_ROOT}/AutoTIR-Qwen2.5-7B-Instruct\" \\"
echo "    --out deltas.pt --device cuda"
echo "  OUT=\"\$(pwd)/artifacts/merged-hf-model\""
echo "  mkdir -p \"\${OUT}\""
echo "  python3 -m script.run_merge merge --base \"\${BASE}\" \\"
echo "    --experts \\"
echo "      \"${RL_ROOT}/ReasonFlux-Coder-7B\" \\"
echo "      \"${RL_ROOT}/Qwen2.5-7B-Instruct-ToolRL-grpo-cold\" \\"
echo "      \"${RL_ROOT}/RL-MemoryAgent-7B\" \\"
echo "      \"${RL_ROOT}/ZeroSearch_google_V2_Qwen2.5_7B_Instruct\" \\"
echo "      \"${RL_ROOT}/AutoTIR-Qwen2.5-7B-Instruct\" \\"
echo "    --layout hf --out \"\${OUT}\" --device cuda"
echo "  # 仅权重单文件可加: --layout weights --out ./merged.safetensors"
