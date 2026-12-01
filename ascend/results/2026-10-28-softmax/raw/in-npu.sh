#!/usr/bin/env bash
set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
L=/root/zhang/pspkv-load-20261028
docker run --rm --name "pspkv-softmax-$1" --shm-size=1g --device /dev/davinci4 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --volumes-from pspkv-cube-dev-20261027 \
-v "$R:/softmax" -v "$L:/load" -v /root/zhang/pspkv-quality-20261027:/quality \
-v "$L/source-v1:/workspace/pspkv-src:ro" \
-v "$L/serve-aot-v1/strategy.py:/workspace/pspkv-src/vllm/v1/attention/backends/psp_kv_ascend_strategy.py:ro" \
-v "$L/serve-aot-v1/finite.py:/workspace/pspkv-src/vllm/v1/attention/backends/psp_kv_ascend_finite.py:ro" \
-v "$L/serve-aot-v1/batch.py:/workspace/pspkv-src/vllm/v1/attention/backends/psp_kv_ascend_batch.py:ro" \
-e PYTHONPATH=/load/serve-aot-v1:/softmax:/experiment/checks-source/ascend:/workspace/pspkv-src -e PSPKV_ASCEND_NATIVE_LIB=/load/libpspkv_native_v3.so \
--entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c 'set -e; source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1; eval "$1"' bash "$2"

