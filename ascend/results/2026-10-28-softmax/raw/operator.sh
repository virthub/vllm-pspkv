#!/usr/bin/env bash
set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
L=/root/zhang/pspkv-load-20261028
C=${1:-/quality/libpspkv_cube_v11.so}
O=${2:-baseline}
docker run --rm --name "pspkv-softmax-$O" --shm-size=1g --device /dev/davinci4 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --volumes-from pspkv-cube-dev-20261027 \
-v "$R:/softmax" -v "$L:/load" -v /root/zhang/pspkv-quality-20261027:/quality \
-v "$L/source-v1:/workspace/pspkv-src:ro" \
-v "$L/serve-aot-v1/strategy.py:/workspace/pspkv-src/vllm/v1/attention/backends/psp_kv_ascend_strategy.py:ro" \
-v "$L/serve-aot-v1/finite.py:/workspace/pspkv-src/vllm/v1/attention/backends/psp_kv_ascend_finite.py:ro" \
-e PYTHONPATH=/softmax:/workspace/pspkv-src -e PSPKV_ASCEND_NATIVE_LIB=/load/libpspkv_native_v3.so \
--entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
/workspace/pspkv-native-build/.venv/bin/python /softmax/benchmark_cube_ablation_npu.py --cube-library "$1" --output "/softmax/$2.json" --splits 4
' bash "${C/\/root\/zhang\/pspkv-softmax-20261028/\/softmax}" "$O"
touch "$R/$O.done"

