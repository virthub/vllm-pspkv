set -euo pipefail
R=/root/zhang/pspkv-quant-20261028
L=/root/zhang/pspkv-load-20261028
for item in reader16 page16; do
cp -a "$R/serve-base" "$R/serve-final-$item"
native="$L/libpspkv_native_v3.so"; cube="$R/libpspkv_cube_gather16.so"; mode=legacy
if [[ "$item" == page16 ]]; then native="$R/libpspkv_native-exact.so"; cube="$R/libpspkv_cube-tail.so"; mode=page; fi
env NPU_ID=4 STRATEGY_FORMAT=enhanced SOURCE_ROOT="$L/source-v1" NATIVE_LIBRARY_PATH="$L/libpspkv_native_v3.so" CUBE_LIBRARY_PATH=/root/zhang/pspkv-softmax-20261028/libpspkv_cube_cast.so DECODE_PATH=cube ATTENTION_SPLITS=4 KEY_CENTER=1 BATCH_MODE=1 MAX_NUM_SEQS=32 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 GRAPH_CAPTURE_SIZES='[1,2,4,8,16,32]' CANDIDATE_COMPILE_MODE=3 QUALITY_CONTROL_DIR="$R/control-all" QUALITY_WINDOWS=3 QUALITY_LENGTHS=3,135,8192 QUALITY_DECODE_TOKENS=512 QUALITY_SHORT_DECODE_TOKENS=512 QUALITY_TEXT_FILE=wikitext600.txt QUALITY_SOURCE_URL=https://huggingface.co/datasets/Salesforce/wikitext CLIENT_MODE=load LOAD_CASES='8192:32,130944:1' LOAD_ROUNDS=1 LOAD_OUTPUT_TOKENS=64 STRATEGY_DIR="$R/serve-final-$item" NATIVE_LIBRARY_PATH="$native" CUBE_LIBRARY_PATH="$cube" STRATEGY_PRECISIONS=e4m3 FP8_SCALE_MODE="$mode" FP8_SCALE_POWER2=0 RUN_TAG="quant-final-$item" BASE_PORT=19064 QUALITY_DISTRIBUTION_MODE=compare QUANT_AUDIT=0 RUN_BASELINES=0 bash "$R/serve-final-$item/run_nvidia_strategies.sh"
echo "final_profile_complete $item"
done
echo final_fp8_complete
bash "$R/fp4-pilots-retry.sh"
echo all_final_complete

