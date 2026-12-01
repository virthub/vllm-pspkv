set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
prior=$(cat "$R/fp4-pilots-r2.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q fp4_pilots_complete "$R/fp4-pilots-r2.log"
bash "$R/in-npu.sh" exact-oracle '
export PSPKV_ASCEND_NATIVE_LIB=/quant/libpspkv_native-exact.so
/workspace/pspkv-native-build/.venv/bin/python /quant/check_quant_scales_npu.py --exact-scale --cube-library /quant/libpspkv_cube-tail.so --output /quant/scales-exact-final.json > /quant/scales-exact-final.log 2>&1
'
echo exact_byte_oracle_complete

