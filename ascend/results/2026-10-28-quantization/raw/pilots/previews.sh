set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
L=/root/zhang/pspkv-load-20261028
grep -q quant_kernel_checks_complete "$R/checks-v2.log"
bash "$R/in-npu.sh" adapter '
P=/workspace/pspkv-native-build/.venv/bin/python
for mode in shared page group64 group32; do
$P /quant/check_batch_attention_npu.py --cube-library /quant/libpspkv_cube-page16.so --scale-mode "$mode" --output /quant/adapter-"$mode".json > /quant/adapter-"$mode".log 2>&1
done'
echo grouped_adapter_checks_complete
env NPU_ID=4 STRATEGY_FORMAT=enhanced SOURCE_ROOT="$L/source-v1" NATIVE_LIBRARY_PATH="$L/libpspkv_native_v3.so" CUBE_LIBRARY_PATH=/root/zhang/pspkv-softmax-20261028/libpspkv_cube_cast.so DECODE_PATH=cube ATTENTION_SPLITS=4 KEY_CENTER=1 BATCH_MODE=1 MAX_NUM_SEQS=32 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 GRAPH_CAPTURE_SIZES='[1,2,4,8,16,32]' CANDIDATE_COMPILE_MODE=3 QUALITY_CONTROL_DIR="$R/control-all" QUALITY_WINDOWS=3 QUALITY_LENGTHS=3,135,8192 QUALITY_DECODE_TOKENS=512 QUALITY_SHORT_DECODE_TOKENS=512 QUALITY_TEXT_FILE=wikitext600.txt QUALITY_SOURCE_URL=https://huggingface.co/datasets/Salesforce/wikitext CLIENT_MODE=load LOAD_CASES='8192:32,130944:1' LOAD_ROUNDS=1 LOAD_OUTPUT_TOKENS=64 STRATEGY_DIR="$R/serve-before-perf" STRATEGY_PRECISIONS=e4m3 RUN_TAG=quant-before-perf BASE_PORT=19054 QUALITY_CONTROL_DIR='' QUANT_AUDIT=0 RUN_BASELINES=0 bash "$R/serve-before-perf/run_nvidia_strategies.sh"
echo original_performance_complete
cp "$R/control-all/quantization-audit.jsonl" "$R/audit-before.jsonl"
for mode in shared page group64 group32; do
cp -a "$R/serve-base" "$R/serve-$mode"
rm -f "$R/control-all/quantization-audit.jsonl" "$R/control-all/scores.jsonl"
env NPU_ID=4 STRATEGY_FORMAT=enhanced SOURCE_ROOT="$L/source-v1" NATIVE_LIBRARY_PATH="$L/libpspkv_native_v3.so" CUBE_LIBRARY_PATH=/root/zhang/pspkv-softmax-20261028/libpspkv_cube_cast.so DECODE_PATH=cube ATTENTION_SPLITS=4 KEY_CENTER=1 BATCH_MODE=1 MAX_NUM_SEQS=32 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 GRAPH_CAPTURE_SIZES='[1,2,4,8,16,32]' CANDIDATE_COMPILE_MODE=3 QUALITY_CONTROL_DIR="$R/control-all" QUALITY_WINDOWS=3 QUALITY_LENGTHS=3,135,8192 QUALITY_DECODE_TOKENS=512 QUALITY_SHORT_DECODE_TOKENS=512 QUALITY_TEXT_FILE=wikitext600.txt QUALITY_SOURCE_URL=https://huggingface.co/datasets/Salesforce/wikitext CLIENT_MODE=load LOAD_CASES='8192:32,130944:1' LOAD_ROUNDS=1 LOAD_OUTPUT_TOKENS=64 NATIVE_LIBRARY_PATH="$R/libpspkv_native-page.so" CUBE_LIBRARY_PATH="$R/libpspkv_cube-page32.so" STRATEGY_DIR="$R/serve-$mode" STRATEGY_PRECISIONS=e4m3 FP8_SCALE_MODE="$mode" RUN_TAG="quant-$mode" BASE_PORT=19056 QUALITY_DISTRIBUTION_MODE=compare QUANT_AUDIT=1 QUALITY_WINDOWS=1 CLIENT_MODE=quality RUN_BASELINES=0 bash "$R/serve-$mode/run_nvidia_strategies.sh"
cp "$R/control-all/quantization-audit.jsonl" "$R/audit-$mode.jsonl"
echo "preview_complete $mode"
done
echo all_previews_complete

