#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: ./run.sh <Model: UniDepthV2|DepthPro|Metric3Dv2> </abs/path/to/input_image> </abs/path/to/output_dir>"
  exit 1
fi

MODEL="$1"; shift
INPUT_IMAGE="$1"; shift
OUTPUT_DIR="$1"; shift

if [[ ! -f "${INPUT_IMAGE}" ]]; then
  echo "Input image not found: ${INPUT_IMAGE}"; exit 1
fi
mkdir -p "${OUTPUT_DIR}"

case "${MODEL}" in
  UniDepthV2)
    bash UniDepthV2/run.sh "${INPUT_IMAGE}" "${OUTPUT_DIR}"
    ;;
  DepthPro)
    echo "DepthPro: not implemented in this repo yet." >&2; exit 2
    ;;
  Metric3Dv2)
    echo "Metric3Dv2: not implemented in this repo yet." >&2; exit 2
    ;;
  *)
    echo "Unknown model: ${MODEL}" >&2; exit 3
    ;;
 esac
