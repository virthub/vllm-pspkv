#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Explicit small-model preset; the default 4B experiment and legacy paths are unchanged.
set -euo pipefail
SOURCE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$SOURCE_ROOT/run.sh" \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 4096 --outputs 4 --rounds 2 --warmup-input 4096 "$@"
