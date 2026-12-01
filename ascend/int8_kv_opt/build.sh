#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
ROOT=${PSPKV_INT8_ROOT:-/root/zhang/pspkv-int8-opt-20261112}
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$ROOT/assets"
SOURCES=(writer attention_ops dispatch prefill folded graph_writer)
LIBS=(libint8-writer libint8-ops libint8-dispatch libint8-prefill64 libint8-folded libint8-graph)
for i in "${!SOURCES[@]}"; do
  temporary="${LIBS[$i]}.building-$$.so"
  docker run --rm --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v "$SOURCE:/int8:ro" -v "$ROOT/assets:/assets" \
    -v /root/zhang/pspkv-native-build:/workspace/pspkv-native-build:ro \
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
    --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
exec /workspace/pspkv-native-build/.venv/bin/python /int8/native/build.py "$@"
' bash "/assets/$temporary" --source "${SOURCES[$i]}.asc"
  mv "$ROOT/assets/$temporary" "$ROOT/assets/${LIBS[$i]}.so"
done
sha256sum "$ROOT"/assets/*.so
