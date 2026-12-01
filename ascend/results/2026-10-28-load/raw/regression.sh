set -e
R=/root/zhang/pspkv-load-20261028
prior=$(cat "$R/aot-v1.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
docker run --rm --name pspkv-load-regression-v3 --platform linux/arm64 --shm-size=1g --device /dev/davinci4 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --volumes-from pspkv-cube-dev-20261027 -v "$R:/load" -e PYTHONPATH=/experiment/checks-source/ascend:/workspace/pspkv-src -e PSPKV_ASCEND_NATIVE_LIB=/load/libpspkv_native_v3.so --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
cd /workspace/pspkv-src
PSPKV_TEST_DEVICE=npu /workspace/pspkv-native-build/.venv/bin/python -m pytest tests/v1/attention/test_psp_kv_correctness.py tests/v1/attention/test_psp_kv_mixed_precision.py tests/v1/attention/test_psp_kv_ascend_copy.py -q -p no:cacheprovider > /load/regression-v3.log 2>&1
/workspace/pspkv-native-build/.venv/bin/python /load/check_batch_writer_npu.py --output /load/check-batch-final.json > /load/check-batch-final.log 2>&1'
echo regression_complete

