set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
prior=$(cat "$R/exact-oracle-r2.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q fp4_pilots_complete "$R/fp4-pilots-r2.log"
bash "$R/in-npu.sh" tail-copy '
export PSPKV_ASCEND_NATIVE_LIB=/quant/libpspkv_native-exact.so
/workspace/pspkv-native-build/.venv/bin/python /quant/benchmark_tail_copy_npu.py --output /quant/tail-copy.json > /quant/tail-copy.log 2>&1
'
echo tail_copy_complete

