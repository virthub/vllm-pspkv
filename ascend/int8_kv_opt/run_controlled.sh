#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PSPKV_INT8_WORKER=controlled_benchmark.py
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}
exec bash "$SOURCE/run.sh" \
  --models /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-7B \
  --input 512 --outputs 64 --batch 1 --rounds 4 \
  --execution eager --quality "$@"
