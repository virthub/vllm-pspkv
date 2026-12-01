set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
prior=$(cat "$R/isolate-reader.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q reader_isolation_complete "$R/isolate-reader.log"
grep -q '^cast 0$' "$R/isolation-status.txt"
bash "$R/in-npu.sh" cast-final-validation '
P=/workspace/pspkv-native-build/.venv/bin/python
$P /experiment/checks-source/ascend/check_nvidia_strategies_npu.py --reference-file /experiment/serving-encode/develop-reference.py --cube-library /softmax/libpspkv_cube_cast.so --profile-cube --lengths 3,127,128,129,135,511,512,513,8192 --iterations 3 --output /softmax/matrix-cast.json > /softmax/matrix-cast.log 2>&1
$P /quality/check_channel_fp4_npu.py --reference-file /quality/finite_codec_v4.py --cube-library /softmax/libpspkv_cube_cast.so --residual --profile --lengths 3,127,128,129,135,511,512,513,8192 --output /softmax/residual-cast.json > /softmax/residual-cast.log 2>&1
$P /load/check_batch_attention_npu.py --cube-library /softmax/libpspkv_cube_cast.so --output /softmax/batch-cast.json > /softmax/batch-cast.log 2>&1
'
echo cast_validation_complete
bash "$R/model-after.sh" "$R/libpspkv_cube_cast.so"
echo final_model_pipeline_complete

