set -euo pipefail
R=/root/zhang/pspkv-softmax-20261028
L=/root/zhang/pspkv-load-20261028
env NPU_ID=4 STRATEGY_FORMAT=enhanced STRATEGY_DIR="$R/serve-before" SOURCE_ROOT="$L/source-v1" NATIVE_LIBRARY_PATH="$L/libpspkv_native_v3.so" CUBE_LIBRARY_PATH=/root/zhang/pspkv-quality-20261027/libpspkv_cube_v11.so DECODE_PATH=cube ATTENTION_SPLITS=4 STRATEGY_PRECISIONS=e4m3 KEY_CENTER=1 BATCH_MODE=1 MAX_NUM_SEQS=32 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 GRAPH_CAPTURE_SIZES='[1,2,4,8,16,32]' CANDIDATE_COMPILE_MODE=3 RUN_TAG=softmax-before BASE_PORT=19044 QUALITY_CONTROL_DIR="$R/control-before" QUALITY_WINDOWS=3 QUALITY_LENGTHS=135,8192 QUALITY_TEXT_FILE=wikitext600.txt QUALITY_SOURCE_URL=https://huggingface.co/datasets/Salesforce/wikitext CLIENT_MODE=load LOAD_CASES='8192:1,8192:32,130944:1,130944:2' LOAD_ROUNDS=1 LOAD_OUTPUT_TOKENS=64 RUN_BASELINES=0 bash "$R/serve-before/run_nvidia_strategies.sh"
echo before_model_complete

