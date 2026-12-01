set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
L=/root/zhang/pspkv-load-20261028
prior=$(cat "$R/exact.pid")
while kill -0 "$prior" 2>/dev/null; do sleep 2; done
grep -q all_exact_previews_complete "$R/exact.log"
cp -a "$R/serve-tail" "$R/serve-custom-bf16"
env NPU_ID=4 STRATEGY_FORMAT=enhanced SOURCE_ROOT="$L/source-v1" NATIVE_LIBRARY_PATH="$L/libpspkv_native_v3.so" CUBE_LIBRARY_PATH=/root/zhang/pspkv-softmax-20261028/libpspkv_cube_cast.so DECODE_PATH=cube ATTENTION_SPLITS=4 KEY_CENTER=1 BATCH_MODE=1 MAX_NUM_SEQS=32 MAX_MODEL_LEN=16384 GPU_MEMORY_UTILIZATION=0.85 GRAPH_CAPTURE_SIZES='[1,2,4,8,16,32]' CANDIDATE_COMPILE_MODE=3 QUALITY_CONTROL_DIR="$R/control-all" QUALITY_WINDOWS=3 QUALITY_LENGTHS=3,135,8192 QUALITY_DECODE_TOKENS=1024 QUALITY_SHORT_DECODE_TOKENS=1024 QUALITY_TEXT_FILE=wikitext600.txt QUALITY_SOURCE_URL=https://huggingface.co/datasets/Salesforce/wikitext CLIENT_MODE=load LOAD_CASES='8192:32,130944:1' LOAD_ROUNDS=1 LOAD_OUTPUT_TOKENS=64 STRATEGY_DIR="$R/serve-custom-bf16" STRATEGY_PRECISIONS=lossless BATCH_MODE=0 CANDIDATE_COMPILE_MODE=0 MAX_NUM_SEQS=1 GRAPH_CAPTURE_SIZES='[1]' NATIVE_LIBRARY_PATH="$R/libpspkv_native-tail.so" CUBE_LIBRARY_PATH="$R/libpspkv_cube-tail.so" RUN_TAG=quant-custom-bf16-r2 BASE_PORT=19060 QUALITY_CONTROL_DIR="$R/control-fp4" QUALITY_LENGTHS=3 QUALITY_WINDOWS=3 QUALITY_DISTRIBUTION_MODE=record QUALITY_REFERENCE_LABEL=custom-bf16-mode0 QUANT_AUDIT=0 CLIENT_MODE=quality RUN_BASELINES=0 bash "$R/serve-custom-bf16/run_nvidia_strategies.sh"
echo custom_bf16_quality_complete
for window in 128 256 512; do
cp -a "$R/serve-tail" "$R/serve-fp4-$window"
env NPU_ID=4 STRATEGY_FORMAT=enhanced SOURCE_ROOT="$L/source-v1" NATIVE_LIBRARY_PATH="$L/libpspkv_native_v3.so" CUBE_LIBRARY_PATH=/root/zhang/pspkv-softmax-20261028/libpspkv_cube_cast.so DECODE_PATH=cube ATTENTION_SPLITS=4 KEY_CENTER=1 BATCH_MODE=1 MAX_NUM_SEQS=32 MAX_MODEL_LEN=16384 GPU_MEMORY_UTILIZATION=0.85 GRAPH_CAPTURE_SIZES='[1,2,4,8,16,32]' CANDIDATE_COMPILE_MODE=3 QUALITY_CONTROL_DIR="$R/control-all" QUALITY_WINDOWS=3 QUALITY_LENGTHS=3,135,8192 QUALITY_DECODE_TOKENS=1024 QUALITY_SHORT_DECODE_TOKENS=1024 QUALITY_TEXT_FILE=wikitext600.txt QUALITY_SOURCE_URL=https://huggingface.co/datasets/Salesforce/wikitext CLIENT_MODE=load LOAD_CASES='8192:32,130944:1' LOAD_ROUNDS=1 LOAD_OUTPUT_TOKENS=64 STRATEGY_DIR="$R/serve-fp4-$window" STRATEGY_PRECISIONS=fp4 FP4_CODEC=finite SCALE_MODE=channel FP4_RESIDUAL_TOKENS="$window" BATCH_MODE=0 CANDIDATE_COMPILE_MODE=0 MAX_NUM_SEQS=1 GRAPH_CAPTURE_SIZES='[1]' NATIVE_LIBRARY_PATH="$R/libpspkv_native-tail.so" CUBE_LIBRARY_PATH="$R/libpspkv_cube-tail.so" RUN_TAG="quant-fp4-r2-$window" BASE_PORT=19062 QUALITY_CONTROL_DIR="$R/control-fp4" QUALITY_LENGTHS=3 QUALITY_WINDOWS=3 QUALITY_DISTRIBUTION_MODE=compare QUALITY_REFERENCE_LABEL=custom-bf16-mode0 QUANT_AUDIT=0 CLIENT_MODE=quality RUN_BASELINES=0 bash "$R/serve-fp4-$window/run_nvidia_strategies.sh"
echo "fp4_quality_complete $window"
done
echo fp4_pilots_complete

