set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
prior=$(cat "$R/previews.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q all_previews_complete "$R/previews.log"
bash "$R/in-npu.sh" micro '
P=/workspace/pspkv-native-build/.venv/bin/python
for bits in 32 16; do
for mode in legacy shared page group64 group32; do
group=0
extra=""
case "$mode" in
shared) group=128; extra=--shared;;
page) group=128;;
group64) group=64;;
group32) group=32;;
esac
$P /quant/benchmark_quantization_npu.py --cube-library /quant/libpspkv_cube-page"$bits".so --scale-group "$group" $extra --cases 8192:32,131072:1 --splits 4 --output /quant/micro-"$bits"-"$mode".json > /quant/micro-"$bits"-"$mode".log 2>&1
done
done'
echo quant_micro_complete

