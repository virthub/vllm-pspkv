set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
prior=$(cat "$R/vector-full.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q vector-full_validation_complete "$R/vector-full.log"
test -f "$R/libpspkv_cube_cast.so"
test -f "$R/libpspkv_cube_sync.so"
bash "$R/in-npu.sh" reader-isolation '
P=/workspace/pspkv-native-build/.venv/bin/python
for variant in cast sync; do
rc=0
$P /experiment/checks-source/ascend/check_cube_mixed_npu.py --reference-file /experiment/serving-encode/develop-reference.py --library /softmax/libpspkv_cube_"$variant".so --output /softmax/mixed-"$variant".json > /softmax/mixed-"$variant".log 2>&1 || rc=$?
echo "$variant $rc" >> /softmax/isolation-status.txt
if [[ "$rc" == 0 ]]; then
$P /softmax/benchmark_cube_ablation_npu.py --cube-library /softmax/libpspkv_cube_"$variant".so --output /softmax/"$variant".json --splits 4
fi
done
'
echo reader_isolation_complete

