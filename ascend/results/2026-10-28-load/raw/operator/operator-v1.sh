set -e
R=/root/zhang/pspkv-load-20261028
docker run --rm --name pspkv-load-kernel-v1 --platform linux/arm64 --shm-size=1g --device /dev/davinci4 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --volumes-from pspkv-cube-dev-20261027 -v "$R:/load" -v /root/zhang/pspkv-quality-20261027:/quality -e PYTHONPATH=/quality/final11-fp8:/experiment/checks-source/ascend:/workspace/pspkv-src -e PSPKV_ASCEND_NATIVE_LIB=/quality/libpspkv_native_v9.so --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
/workspace/pspkv-native-build/.venv/bin/python /load/benchmark_kv_load_npu.py --cube-library /quality/libpspkv_cube_v11.so --output /load/operator-v1.json'

