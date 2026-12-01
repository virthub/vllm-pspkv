#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
: "${NPU_ID:?Choose an idle physical NPU}"
: "${FP32_SOURCE_ROOT:?Directory containing ascend/native and gate scripts}"
: "${FP32_EXPERIMENT_DIR:?Isolated output directory}"
IMAGE=quay.io/ascend/vllm-ascend:v0.20.2rc1
mkdir -p "$FP32_EXPERIMENT_DIR"
docker run --rm --volumes-from pspkv-cube-dev-20261027 \
  -v "$FP32_SOURCE_ROOT:/source:ro" -v "$FP32_EXPERIMENT_DIR:/fp32" \
  --entrypoint bash "$IMAGE" -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
    /workspace/pspkv-native-build/.venv/bin/python /source/ascend/native/build.py \
      --source pspkv_fp32_probe.asc --link-tiling /fp32/libfp32probe.so
    /workspace/pspkv-native-build/.venv/bin/python /source/ascend/audit_fp32_transport.py \
      --sdk-root /usr/local/Ascend/ascend-toolkit/latest --output /fp32/transport.json
  ' > "$FP32_EXPERIMENT_DIR/build-and-audit.log" 2>&1
docker run --rm --shm-size=1g --volumes-from pspkv-cube-dev-20261027 \
  --device "/dev/davinci$NPU_ID" --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v "$FP32_SOURCE_ROOT:/source:ro" -v "$FP32_EXPERIMENT_DIR:/fp32" \
  --entrypoint bash "$IMAGE" -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
    timeout 180 /workspace/pspkv-native-build/.venv/bin/python \
      /source/ascend/check_fp32_gate_npu.py --library /fp32/libfp32probe.so \
      --output /fp32/strict-fp32.json
  ' > "$FP32_EXPERIMENT_DIR/strict-fp32.log" 2>&1
echo "Strict FP32 matrix checks passed."
if ! grep -q '"direct_transport_proven": true' "$FP32_EXPERIMENT_DIR/transport.json"; then
  echo "Fusion gate not passed: no verified GM-free FP32 transport. Model benchmark not started."
  exit 3
fi
echo "Transport gate passed."
