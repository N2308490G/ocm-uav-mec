#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 PROJECT_ROOT SUPPLEMENT_PDF COMPLETED_FORMAL_CONFIG [--execute]" >&2
  exit 64
fi

ROOT=$(cd "$1" && pwd)
SUPPLEMENT=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
CONFIG=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
EXECUTE=${4:-}
if [[ -n "$EXECUTE" && "$EXECUTE" != "--execute" ]]; then
  echo "fourth argument must be --execute" >&2
  exit 64
fi
PYTHON=${PYTHON:-python3}

export CUDA_VISIBLE_DEVICES=""
export NVIDIA_VISIBLE_DEVICES=void
export HIP_VISIBLE_DEVICES=""
export ROCR_VISIBLE_DEVICES=""
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$ROOT"
"$PYTHON" -m clean_room_ojtrta.close_protocol_gate \
  --project-root "$ROOT" \
  --supplement "$SUPPLEMENT" \
  --config "$CONFIG"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
FORMAL_ARGS=(
  --project-root "$ROOT"
  --config "$CONFIG"
  --phase alignment
  --manifest "$ROOT/clean_room_ojtrta/manifests/${STAMP}_alignment_manifest.json"
)
if [[ "$EXECUTE" == "--execute" ]]; then
  FORMAL_ARGS+=(--execute)
fi
"$PYTHON" -m clean_room_ojtrta.formal_60cell "${FORMAL_ARGS[@]}"

if [[ "$EXECUTE" == "--execute" ]]; then
  echo "Protocol gate closed and non-holdout paired alignment execution started/completed."
else
  echo "Protocol gate closed and the non-holdout alignment manifest prepared."
  echo "No formal controller episode and no reserved holdout seed were executed."
fi

