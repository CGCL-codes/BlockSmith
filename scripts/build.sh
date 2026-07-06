#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVCC_BIN="${NVCC:-nvcc}"
SM="${SM:-89}"
DEV_ID="${DEV_ID:-0}"
BUILD_TF32="${BUILD_TF32:-1}"
BUILD_FP16="${BUILD_FP16:-1}"

echo "BlockSmith release root: ${ROOT_DIR}"
echo "NVCC=${NVCC_BIN} SM=${SM} DEV_ID=${DEV_ID}"

echo "==> Building GPU preprocessing tools"
make -C "${ROOT_DIR}/preprocess" cuda NVCC="${NVCC_BIN}" SM="${SM}"

mkdir -p "${ROOT_DIR}/build/spmm"

if [[ "${BUILD_TF32}" == "1" ]]; then
  echo "==> Building TF32 SpMM drivers"
  declare -A TF32_SOURCES=(
    [32]="main_tf32_n32.cu"
    [64]="main_tf32_n64.cu"
    [128]="main_tf32_n128.cu"
    [256]="main_tf32_n256.cu"
  )
  for n in 32 64 128 256; do
    "${NVCC_BIN}" -std=c++11 -O3 -arch="sm_${SM}" \
      -DDEV_ID="${DEV_ID}" --use_fast_math -Xptxas -dlcm=ca \
      "${ROOT_DIR}/spmm/tf32/${TF32_SOURCES[$n]}" \
      -o "${ROOT_DIR}/build/spmm/tcspmm_tf32_n${n}"
  done
fi

if [[ "${BUILD_FP16}" == "1" ]]; then
  echo "==> Building FP16 SpMM driver"
  "${NVCC_BIN}" -std=c++17 -O3 -arch="sm_${SM}" \
    -DDEV_ID="${DEV_ID}" --use_fast_math -lineinfo -Xcompiler -fopenmp \
    "${ROOT_DIR}/spmm/fp16/main_fp16.cu" \
    -o "${ROOT_DIR}/build/spmm/tcspmm_fp16"
fi

echo "Build finished."
