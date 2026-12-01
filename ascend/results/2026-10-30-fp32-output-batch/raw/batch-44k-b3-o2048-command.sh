set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
/workspace/pspkv-native-build/.venv/bin/python /run32/model-batch-memory.py --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507 --library /run32/libfp32vector-v8.so --cube-library /run32/libfp32cube-v4.so --writer-library /run32/libfp32writer.so --text /run32/text.txt --modes fp32_torch,fp32_cube,fp16_cube --reference-mode fp32_torch --quantize-after-prefill --prefill-query-tile 128 --splits 4  --cases 135:3 --outputs 32 --output-checkpoints 16,32 --rounds 1 --warmup-rounds 0 --output /run32/smoke-memory-b3.json
/workspace/pspkv-native-build/.venv/bin/python - <<'PY'
import json
r=json.load(open('/run32/smoke-memory-b3.json'))
rows=[x for x in r['cases'] if not x['warmup']]
assert r['complete'] and len(rows)==3
assert all(x['token_ids']==rows[0]['token_ids'] for x in rows)
print('Memory-safe prefill smoke passed',flush=True)
PY
/workspace/pspkv-native-build/.venv/bin/python /run32/model-batch-memory.py --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507 --library /run32/libfp32vector-v8.so --cube-library /run32/libfp32cube-v4.so --writer-library /run32/libfp32writer.so --text /run32/text.txt --modes fp32_torch,fp32_cube,fp16_cube --reference-mode fp32_torch --quantize-after-prefill --prefill-query-tile 128 --splits 4  --cases 45056:3 --outputs 2048 --output-checkpoints 512,1024,2048 --rounds 2 --warmup-rounds 1 --warmup-tokens 4096 --output /run32/batch-44k-b3-o2048.json
