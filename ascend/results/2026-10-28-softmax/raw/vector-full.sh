set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
bash "$R/in-npu.sh" vector-finish '
P=/workspace/pspkv-native-build/.venv/bin/python
$P /load/check_batch_attention_npu.py --cube-library /softmax/libpspkv_cube_vector.so --output /softmax/batch-vector-full.json > /softmax/batch-vector-full.log 2>&1
$P /softmax/benchmark_cube_ablation_npu.py --cube-library /softmax/libpspkv_cube_vector.so --output /softmax/vector-full.json --splits 4
'
echo vector-full_validation_complete

