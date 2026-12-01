set -e
R=/root/zhang/pspkv-load-20261028
docker run --rm --name pspkv-load-check-v2 --platform linux/arm64 --shm-size=1g --device /dev/davinci4 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --volumes-from pspkv-cube-dev-20261027 -v "$R:/load" -e PYTHONPATH=/experiment/checks-source/ascend:/workspace/pspkv-src -e PSPKV_ASCEND_NATIVE_LIB=/load/libpspkv_native_v2.so --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
/workspace/pspkv-native-build/.venv/bin/python /load/check_batch_writer_npu.py --output /load/check-batch-v2.json' > "$R/check-batch-v2.log" 2>&1
echo batch_writer_passed
env NPU_ID=4 STRATEGY_FORMAT=enhanced STRATEGY_DIR="$R/serve-v1" SOURCE_ROOT="$R/source-v1" NATIVE_LIBRARY_PATH="$R/libpspkv_native_v2.so" CUBE_LIBRARY_PATH=/root/zhang/pspkv-quality-20261027/libpspkv_cube_v11.so DECODE_PATH=cube ATTENTION_SPLITS=4 STRATEGY_PRECISIONS=e4m3 KEY_CENTER=1 BATCH_MODE=1 MAX_NUM_SEQS=32 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85 GRAPH_CAPTURE_SIZES='[1,2,4,8,16,32]' RUN_TAG=load-v1 BASE_PORT=19040 QUALITY_CONTROL_DIR="$R/control-v1" QUALITY_WINDOWS=1 QUALITY_LENGTHS=135,8192 QUALITY_TEXT_FILE=wikitext600.txt QUALITY_SOURCE_URL=https://huggingface.co/datasets/Salesforce/wikitext CLIENT_MODE=load LOAD_CASES='8192:1,8192:4,8192:16,8192:32,32640:1,32640:4,32640:16,32640:32,65408:1,65408:2,130944:1,130944:2' LOAD_ROUNDS=1 LOAD_OUTPUT_TOKENS=64 RUN_BASELINES=1 bash "$R/serve-v1/run_nvidia_strategies.sh"
echo whole_model_load_complete

