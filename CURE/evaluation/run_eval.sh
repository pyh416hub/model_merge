#!/usr/bin/env bash
set -euo pipefail

# Wait until GPU has enough free memory, then run eval.py.
#
# Usage:
#   bash watch_gpu1_and_run_eval.sh
#   GPU_INDEX=1 MIN_FREE_MIB=60000 CHECK_INTERVAL=20 bash watch_gpu1_and_run_eval.sh
#   PYTHON_BIN=python bash watch_gpu1_and_run_eval.sh -- --dataset MBPP_stdio
#
# Notes:
# - Default target GPU is physical GPU 1.
# - Default threshold is 60000 MiB (~60 GiB).
# - Extra args after "--" are forwarded to eval.py.

GPU_INDEX="${GPU_INDEX:-1}"
MIN_FREE_MIB="${MIN_FREE_MIB:-60000}"
CHECK_INTERVAL="${CHECK_INTERVAL:-15}"
PYTHON_BIN="${PYTHON_BIN:-python}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

EXTRA_ARGS=()
if [[ "${1:-}" == "--" ]]; then
  shift
  EXTRA_ARGS=("$@")
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[error] nvidia-smi not found" >&2
  exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[error] python interpreter not found: ${PYTHON_BIN}" >&2
  exit 1
fi

echo "[watch] target GPU index: ${GPU_INDEX}"
echo "[watch] required free memory: ${MIN_FREE_MIB} MiB"
echo "[watch] check interval: ${CHECK_INTERVAL}s"
if [[ "${#EXTRA_ARGS[@]}" -eq 0 ]]; then
  echo "[watch] command: ${PYTHON_BIN} eval.py"
else
  echo "[watch] command: ${PYTHON_BIN} eval.py ${EXTRA_ARGS[*]}"
fi

while true; do
  # Refresh terminal output each cycle (dashboard-like display).
  if command -v clear >/dev/null 2>&1; then
    clear
  fi
  echo "[watch] target GPU index: ${GPU_INDEX}"
  echo "[watch] required free memory: ${MIN_FREE_MIB} MiB"
  echo "[watch] check interval: ${CHECK_INTERVAL}s"
  if [[ "${#EXTRA_ARGS[@]}" -eq 0 ]]; then
    echo "[watch] command: ${PYTHON_BIN} eval.py"
  else
    echo "[watch] command: ${PYTHON_BIN} eval.py ${EXTRA_ARGS[*]}"
  fi
  echo ""

  MEM_LINE="$(nvidia-smi --query-gpu=memory.free,memory.used,memory.total --format=csv,noheader,nounits -i "${GPU_INDEX}" 2>/dev/null || true)"
  FREE_MIB="$(echo "${MEM_LINE}" | awk -F',' '{gsub(/ /, "", $1); print $1}')"
  USED_MIB="$(echo "${MEM_LINE}" | awk -F',' '{gsub(/ /, "", $2); print $2}')"
  TOTAL_MIB="$(echo "${MEM_LINE}" | awk -F',' '{gsub(/ /, "", $3); print $3}')"
  if [[ -z "${FREE_MIB}" || -z "${USED_MIB}" || -z "${TOTAL_MIB}" ]]; then
    echo "[watch] failed to read GPU ${GPU_INDEX}; retry in ${CHECK_INTERVAL}s..."
    sleep "${CHECK_INTERVAL}"
    continue
  fi

  NOW="$(date '+%F %T')"
  echo "[${NOW}] GPU${GPU_INDEX} mem: free=${FREE_MIB} MiB, used=${USED_MIB} MiB, total=${TOTAL_MIB} MiB"
  if [[ "${FREE_MIB}" -ge "${MIN_FREE_MIB}" ]]; then
    echo "[watch] condition met. start eval.py ..."
    if [[ "${#EXTRA_ARGS[@]}" -eq 0 ]]; then
      exec "${PYTHON_BIN}" eval.py
    else
      exec "${PYTHON_BIN}" eval.py "${EXTRA_ARGS[@]}"
    fi
  fi
  sleep "${CHECK_INTERVAL}"
done

