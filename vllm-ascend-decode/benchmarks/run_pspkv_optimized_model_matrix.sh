#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CARD=${1:-4}
RESULTS=${2:-/root/zhang/pspkv-decode-models-optimized-$(date +%Y%m%d-%H%M%S)}
FIXTURE=${3:-/root/zhang/pspkv-decode-20261113/assets/pspkv_int8_patch.py}
exec bash "$HERE/run_pspkv_model_matrix.sh" "$CARD" "$RESULTS" "$FIXTURE" optimized
