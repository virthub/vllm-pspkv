#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CHECK_PYTHON=${PSPKV_PYTHON:-$REPO_ROOT/.venv/bin/python}
cd "$REPO_ROOT"
test -x "$CHECK_PYTHON"

"$CHECK_PYTHON" -m unittest discover -s tests/standalone -v
"$CHECK_PYTHON" -m unittest discover \
  -s vllm-ascend-decode/tests/ut/ops -p 'test_pspkv_*.py' -v
"$CHECK_PYTHON" -m unittest discover \
  -s vllm-ascend-decode/tests/ut/_tools -p 'test_pspkv_*.py' -v
"$CHECK_PYTHON" -m pytest --noconftest \
  tests/v1/attention/test_psp_kv_virthub_reconcile.py \
  tests/v1/attention/test_psp_kv_ascend_arena.py \
  tests/v1/attention/test_psp_kv_ascend_reference.py \
  tests/v1/attention/test_psp_kv_ascend_strategy.py \
  tests/v1/attention/test_psp_kv_ascend_packed.py \
  tests/v1/attention/test_psp_kv_ascend_policy.py \
  tests/v1/attention/test_psp_kv_ascend_finite.py \
  tests/v1/attention/test_psp_kv_ascend_batch.py \
  -k 'not test_virthub_connector_sync_block_pool_contract' -q
