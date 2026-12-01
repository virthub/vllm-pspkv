set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
prior=$(cat "$R/before.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q bf16_reference_complete "$R/before.log"
bash "$R/in-npu.sh" checks '
P=/workspace/pspkv-native-build/.venv/bin/python
for version in before gather16; do
$P /quant/check_fp8_reader_npu.py --library /quant/libpspkv_probe-"$version".so --output /quant/probe-"$version".json > /quant/probe-"$version".log 2>&1
done
$P /experiment/checks-source/ascend/check_cube_mixed_npu.py --reference-file /experiment/serving-encode/develop-reference.py --library /quant/libpspkv_cube-page16.so --output /quant/mixed-page16.json > /quant/mixed-page16.log 2>&1
$P /experiment/checks-source/ascend/check_nvidia_strategies_npu.py --reference-file /experiment/serving-encode/develop-reference.py --cube-library /quant/libpspkv_cube-page16.so --profile-cube --lengths 3,135,8192 --iterations 3 --output /quant/matrix-page16.json > /quant/matrix-page16.log 2>&1
$P /quant/check_quant_scales_npu.py --cube-library /quant/libpspkv_cube-page16.so --output /quant/quant-scales.json > /quant/quant-scales.log 2>&1
$P /load/check_batch_attention_npu.py --cube-library /quant/libpspkv_cube-page16.so --output /quant/batch-legacy-page16.json > /quant/batch-legacy-page16.log 2>&1
$P /quant/benchmark_cube_ablation_npu.py --cube-library /quant/libpspkv_cube-page16.so --output /quant/gather16.json --splits 4 > /quant/gather16.log 2>&1
'
echo quant_kernel_checks_complete

