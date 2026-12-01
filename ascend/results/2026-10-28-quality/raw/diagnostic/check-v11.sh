set -e
prior=$(cat /root/zhang/pspkv-quality-20261027/check-v10.pid)
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
while [[ -n "$(docker ps -q --filter name=pspkv-quality-build-v11)" ]]; do sleep 2; done
docker run --rm --name pspkv-quality-check-v11 --platform linux/arm64 --shm-size=1g --device /dev/davinci4 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --volumes-from pspkv-cube-dev-20261027 -v /root/zhang/pspkv-quality-20261027:/quality -e PYTHONPATH=/experiment/checks-source/ascend:/workspace/pspkv-src -e PSPKV_ASCEND_NATIVE_LIB=/quality/libpspkv_native_v9.so --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
/workspace/pspkv-native-build/.venv/bin/python /quality/check_channel_fp4_npu.py --reference-file /quality/finite_codec_v4.py --cube-library /quality/libpspkv_cube_v11.so --residual --profile --lengths 3,127,128,129,135,255,256,8192 --output /quality/residual-v11.json > /quality/residual-v11.log 2>&1
for heads in 4 48 52 64; do
/workspace/pspkv-native-build/.venv/bin/python /quality/check_channel_fp4_npu.py --reference-file /quality/finite_codec_v4.py --cube-library /quality/libpspkv_cube_v11.so --residual --query-heads "$heads" --lengths 3,129 --output /quality/residual-v11-h"$heads".json > /quality/residual-v11-h"$heads".log 2>&1
done
/workspace/pspkv-native-build/.venv/bin/python /experiment/checks-source/ascend/check_nvidia_strategies_npu.py --reference-file /experiment/serving-encode/develop-reference.py --cube-library /quality/libpspkv_cube_v11.so --profile-cube --lengths 3,135,8192 --iterations 10 --output /quality/cube-v11-matrix.json > /quality/cube-v11-matrix.log 2>&1
/workspace/pspkv-native-build/.venv/bin/python /experiment/checks-source/ascend/check_cube_mixed_npu.py --reference-file /experiment/serving-encode/develop-reference.py --library /quality/libpspkv_cube_v11.so --output /quality/cube-v11-mixed.json > /quality/cube-v11-mixed.log 2>&1
'
echo kernel_validation_complete

