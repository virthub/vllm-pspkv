#!/usr/bin/env bash
set -euo pipefail
NAME=${NAME:-pspkv-pd-c8}
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --network host --shm-size=2g \
  --device /dev/davinci4 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64 \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /root/vllm-ascend-smoke-cache:/root/.cache \
  -v /root/zhang/pspkv-pd-20261117:/workspace/pd \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/attention/int8_kv_bootstrap.py:/vllm-workspace/vllm-ascend/vllm_ascend/attention/int8_kv_bootstrap.py \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/attention/attention_v1.py:/vllm-workspace/vllm-ascend/vllm_ascend/attention/attention_v1.py \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/__init__.py:/vllm-workspace/vllm-ascend/vllm_ascend/__init__.py \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/platform.py:/vllm-workspace/vllm-ascend/vllm_ascend/platform.py \
  -v /root/zhang/vllm-ascend-0221/vllm_ascend/quantization/methods/kv_c8.py:/vllm-workspace/vllm-ascend/vllm_ascend/quantization/methods/kv_c8.py \
  -e HCCL_OP_EXPANSION_MODE=AIV -e LD_LIBRARY_PATH=/usr/local/lib \
  -e VLLM_USE_MODELSCOPE=True -e VLLM_LOGGING_LEVEL=INFO -e HCCL_BUFFSIZE=1024 \
  -e VLLM_ASCEND_INT8_KV=1 -e PD_PREFILL_EAGER=1 -e PD_DECODE_EAGER=1 \
  quay.io/ascend/vllm-ascend:v0.22.1rc1 \
  python /workspace/pd/launch_single_node_pd.py \
    --model Qwen/Qwen3-0.6B \
    --prefill-npus 0 --decode-npus 1 --tp-size 1 \
    --kv-connector MooncakeConnectorV1 \
    --proxy-script /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --max-model-len 8192 --max-num-seqs 8 --gpu-memory-utilization 0.6 \
    --prefill-port 13900 --decode-port 13901 --proxy-port 18081 \
    --log-dir /workspace/pd/logs-c8
echo started "$NAME"
