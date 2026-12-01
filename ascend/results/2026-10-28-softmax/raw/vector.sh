set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
bash "$R/in-npu.sh" vector-check '/workspace/pspkv-native-build/.venv/bin/python /experiment/checks-source/ascend/check_cube_mixed_npu.py --reference-file /experiment/serving-encode/develop-reference.py --library /softmax/libpspkv_cube_vector.so --output /softmax/mixed-vector.json'
bash "$R/in-npu.sh" vector-bench '/workspace/pspkv-native-build/.venv/bin/python /softmax/benchmark_cube_ablation_npu.py --cube-library /softmax/libpspkv_cube_vector.so --output /softmax/vector.json --splits 4'
echo vector_validation_complete

