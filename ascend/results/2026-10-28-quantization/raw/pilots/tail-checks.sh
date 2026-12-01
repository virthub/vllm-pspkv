set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
prior=$(cat "$R/micro.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q quant_micro_complete "$R/micro.log"
bash "$R/in-npu.sh" tail-checks '
P=/workspace/pspkv-native-build/.venv/bin/python
export PSPKV_ASCEND_NATIVE_LIB=/quant/libpspkv_native-tail.so
for window in 128 256 512; do
$P /quant/check_channel_fp4_npu.py --reference-file /quality/finite_codec_v4.py --cube-library /quant/libpspkv_cube-tail.so --residual --tail-tokens "$window" --profile --lengths 3,127,128,129,255,256,257,511,512,513,8192 --output /quant/tail-"$window".json > /quant/tail-"$window".log 2>&1
done
cd /workspace/pspkv-src
PSPKV_TEST_DEVICE=npu $P -m pytest tests/v1/attention/test_psp_kv_correctness.py tests/v1/attention/test_psp_kv_mixed_precision.py tests/v1/attention/test_psp_kv_ascend_copy.py -q -p no:cacheprovider > /quant/regression-tail.log 2>&1
'
echo quant_tail_checks_complete

