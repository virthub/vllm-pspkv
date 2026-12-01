#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PSPKV_INT8_WORKER=native_b1_benchmark.py
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}
exec bash "$SOURCE/run.sh" \
  --models /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 16384 --outputs 512 --batch 1 --rounds 3 \
  --modes baseline int8_fused int8_graph --fused-prefill --quality "$@"
