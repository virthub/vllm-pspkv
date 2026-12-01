set -e
R=/root/zhang/pspkv-quality-20261027
common=(NPU_ID=4 STRATEGY_FORMAT=enhanced SOURCE_ROOT="$R/source-v1" NATIVE_LIBRARY_PATH="$R/libpspkv_native_v9.so" CUBE_LIBRARY_PATH="$R/libpspkv_cube_v11.so" DECODE_PATH=cube ATTENTION_SPLITS=4 KEY_CENTER=1 BENCHMARK_PAIRS=6 QUALITY_WINDOWS=3 QUALITY_LENGTHS=3,135,1024,8192 QUALITY_TEXT_FILE=wikitext600.txt QUALITY_SOURCE_URL=https://huggingface.co/datasets/Salesforce/wikitext QUALITY_SHORT_DECODE_TOKENS=512 RUN_BASELINES=1)
env "${common[@]}" STRATEGY_DIR="$R/final11-fp8" STRATEGY_PRECISIONS=e4m3 FP4_CODEC=legacy SCALE_MODE=block FP4_RESIDUAL_TOKENS=0 RUN_TAG=quality-final11-fp8 BASE_PORT=19032 QUALITY_CONTROL_DIR="$R/control-final11-fp8" bash "$R/final11-fp8/run_nvidia_strategies.sh"
env "${common[@]}" STRATEGY_DIR="$R/final11-fp4" STRATEGY_PRECISIONS=fp4 FP4_CODEC=finite SCALE_MODE=channel FP4_RESIDUAL_TOKENS=128 RUN_INITIAL_BASELINE=0 RUN_TAG=quality-final11-fp4 BASE_PORT=19034 QUALITY_CONTROL_DIR="$R/control-final11-fp4" bash "$R/final11-fp4/run_nvidia_strategies.sh"
echo whole_model_validation_complete

