set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
prior=$(cat "$R/final.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q final_model_pipeline_complete "$R/final.log"
bash "$R/in-npu.sh" split-scan '/workspace/pspkv-native-build/.venv/bin/python /softmax/benchmark_cube_ablation_npu.py --cube-library /softmax/libpspkv_cube_cast.so --output /softmax/split-scan.json --splits 4,5,10,20 --cases 8192:32,32768:32,131072:1,131072:2'
echo split_scan_complete

