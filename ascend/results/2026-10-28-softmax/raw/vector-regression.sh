set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
bash "$R/in-npu.sh" vector-full-validation '
P=/workspace/pspkv-native-build/.venv/bin/python
$P /experiment/checks-source/ascend/check_cube_mixed_npu.py --reference-file /experiment/serving-encode/develop-reference.py --library /softmax/libpspkv_cube_vector.so --output /softmax/mixed-vector-full.json > /softmax/mixed-vector-full.log 2>&1
$P /experiment/checks-source/ascend/check_nvidia_strategies_npu.py --reference-file /experiment/serving-encode/develop-reference.py --cube-library /softmax/libpspkv_cube_vector.so --profile-cube --lengths 3,127,128,129,135,511,512,513,8192 --iterations 3 --output /softmax/matrix-vector-full.json > /softmax/matrix-vector-full.log 2>&1
$P /quality/check_channel_fp4_npu.py --reference-file /quality/finite_codec_v4.py --cube-library /softmax/libpspkv_cube_vector.so --residual --profile --lengths 3,127,128,129,135,511,512,513,8192 --output /softmax/residual-vector-full.json > /softmax/residual-vector-full.log 2>&1
for heads in 4 32 48 52 64; do
$P /quality/check_channel_fp4_npu.py --reference-file /quality/finite_codec_v4.py --cube-library /softmax/libpspkv_cube_vector.so --residual --query-heads "$heads" --lengths 3,129,513 --output /softmax/residual-vector-full-h"$heads".json > /softmax/residual-vector-full-h"$heads".log 2>&1
done
$P /load/check_batch_attention_npu.py --cube-library /softmax/libpspkv_cube_vector.so --output /softmax/batch-vector-full.json > /softmax/batch-vector-full.log 2>&1
$P /softmax/benchmark_cube_ablation_npu.py --cube-library /softmax/libpspkv_cube_vector.so --output /softmax/vector-full.json --splits 4
'
echo vector-full_validation_complete

