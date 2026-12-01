set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
bash "$R/in-npu.sh" checks-v2 '
P=/workspace/pspkv-native-build/.venv/bin/python
$P /quant/check_quant_scales_npu.py --cube-library /quant/libpspkv_cube-page16.so --output /quant/quant-scales.json > /quant/quant-scales-v2.log 2>&1
$P /load/check_batch_attention_npu.py --cube-library /quant/libpspkv_cube-page16.so --output /quant/batch-legacy-page16.json > /quant/batch-legacy-page16.log 2>&1
$P /quant/benchmark_cube_ablation_npu.py --cube-library /quant/libpspkv_cube-page16.so --output /quant/gather16.json --splits 4 > /quant/gather16.log 2>&1
'
echo quant_kernel_checks_complete
