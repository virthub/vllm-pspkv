#!/usr/bin/env bash
set -euo pipefail
NAME=${NAME:-pspkv-c8-single}
CARD=${CARD:-6}
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --network host --shm-size=2g \
  --device /dev/davinci$CARD \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /root/vllm-ascend-smoke-cache:/root/.cache \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/platform.py:/vllm-workspace/vllm-ascend/vllm_ascend/platform.py \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/quantization/methods/kv_c8.py:/vllm-workspace/vllm-ascend/vllm_ascend/quantization/methods/kv_c8.py \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/attention/int8_kv_bootstrap.py:/vllm-workspace/vllm-ascend/vllm_ascend/attention/int8_kv_bootstrap.py \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/attention/attention_v1.py:/vllm-workspace/vllm-ascend/vllm_ascend/attention/attention_v1.py \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/__init__.py:/vllm-workspace/vllm-ascend/vllm_ascend/__init__.py \
  -e VLLM_USE_MODELSCOPE=True -e VLLM_LOGGING_LEVEL=INFO \
  -e VLLM_ASCEND_INT8_KV=1 -e HCCL_OP_EXPANSION_MODE=AIV \
  quay.io/ascend/vllm-ascend:v0.22.1rc1 \
  vllm serve Qwen/Qwen3-0.6B --host 0.0.0.0 --port 13800 \
    --tensor-parallel-size 1 --max-model-len 8192 --max-num-seqs 8 \
    --gpu-memory-utilization 0.6 --enforce-eager \
    --trust-remote-code --no-enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"NONE"}' \
  > /root/zhang/pspkv-pd-20261117/c8-single.log 2>&1
echo started "$NAME"
