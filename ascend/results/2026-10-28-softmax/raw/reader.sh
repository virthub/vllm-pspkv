set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
prior=$(cat "$R/model-before.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q before_model_complete "$R/model-before.log"
bash "$R/in-npu.sh" reader-validation '
P=/workspace/pspkv-native-build/.venv/bin/python
$P /experiment/checks-source/ascend/check_cube_mixed_npu.py --reference-file /experiment/serving-encode/develop-reference.py --library /softmax/libpspkv_cube_reader.so --output /softmax/mixed-reader.json > /softmax/mixed-reader.log 2>&1
$P /experiment/checks-source/ascend/check_nvidia_strategies_npu.py --reference-file /experiment/serving-encode/develop-reference.py --cube-library /softmax/libpspkv_cube_reader.so --profile-cube --lengths 3,127,128,129,135,511,512,513,8192 --iterations 3 --output /softmax/matrix-reader.json > /softmax/matrix-reader.log 2>&1
$P /quality/check_channel_fp4_npu.py --reference-file /quality/finite_codec_v4.py --cube-library /softmax/libpspkv_cube_reader.so --residual --profile --lengths 3,127,128,129,135,511,512,513,8192 --output /softmax/residual-reader.json > /softmax/residual-reader.log 2>&1
for heads in 4 32 48 52 64; do
$P /quality/check_channel_fp4_npu.py --reference-file /quality/finite_codec_v4.py --cube-library /softmax/libpspkv_cube_reader.so --residual --query-heads "$heads" --lengths 3,129,513 --output /softmax/residual-reader-h"$heads".json > /softmax/residual-reader-h"$heads".log 2>&1
done
$P /load/check_batch_attention_npu.py --cube-library /softmax/libpspkv_cube_reader.so --output /softmax/batch-reader.json > /softmax/batch-reader.log 2>&1
$P /softmax/benchmark_cube_ablation_npu.py --cube-library /softmax/libpspkv_cube_reader.so --output /softmax/reader.json --splits 4
'
echo reader_validation_complete

