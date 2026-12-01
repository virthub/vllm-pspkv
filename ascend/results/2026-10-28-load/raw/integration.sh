set -e
R=/root/zhang/pspkv-load-20261028
prior=$(cat "$R/regression.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
docker run --rm --name pspkv-load-integration-v3 --platform linux/arm64 --shm-size=1g --device /dev/davinci4 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --volumes-from pspkv-cube-dev-20261027 -v "$R:/load" -v /root/zhang/pspkv-quality-20261027:/quality -v "$R/source-v1:/workspace/pspkv-src:ro" -v "$R/serve-v1/batch.py:/workspace/pspkv-src/vllm/v1/attention/backends/psp_kv_ascend_batch.py:ro" -v "$R/serve-v1/strategy.py:/workspace/pspkv-src/vllm/v1/attention/backends/psp_kv_ascend_strategy.py:ro" -e PYTHONPATH=/load/serve-v1:/experiment/checks-source/ascend:/workspace/pspkv-src -e PSPKV_ASCEND_NATIVE_LIB=/load/libpspkv_native_v3.so --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
/workspace/pspkv-native-build/.venv/bin/python /load/check_batch_attention_npu.py --cube-library /quality/libpspkv_cube_v11.so --output /load/check-attention-final.json > /load/check-attention-final.log 2>&1'
echo attention_integration_complete

