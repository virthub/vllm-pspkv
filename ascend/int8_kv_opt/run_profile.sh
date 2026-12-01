#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL=${1:?model path required}
INPUT=${2:-512}
MAX_OUTPUTS=${3:-64}
DECODE_STEPS=${4:-16}
export PSPKV_INT8_WORKER=profile_int8.py
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}
exec bash "$SOURCE/run.sh" \
  --model "$MODEL" --input "$INPUT" --max-outputs "$MAX_OUTPUTS" \
  --decode-steps "$DECODE_STEPS" \
  --modes baseline int8_fused \
  --output-dir /results/profile
