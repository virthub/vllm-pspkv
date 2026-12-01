#!/usr/bin/env bash
# FP16 1P1D baseline: stock image, MooncakeConnectorV1, no C8 patch, no INT8.
# Equivalent to /root/zhang/pspkv-pd-20261117/start_pd_v2.sh but:
#   * protected dir mounted read-only (logs-v2 untouched)
#   * own log dir under /root/zhang/pspkv-pd-c8-debug
#   * ports 14950/14951/18081 (avoid clashing with pspkv-pd-v2)
set -euo pipefail
NAME=${NAME:-pdc8-fp16}
DBG=/root/zhang/pspkv-pd-c8-debug
LOGDIR=$DBG/logs-fp16
mkdir -p "$LOGDIR"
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
  -v /root/zhang/pspkv-pd-20261117:/workspace/pd:ro \
  -v "$DBG:/workspace/dbg" \
  -e HCCL_OP_EXPANSION_MODE=AIV -e LD_LIBRARY_PATH=/usr/local/lib \
  -e VLLM_USE_MODELSCOPE=True -e VLLM_LOGGING_LEVEL=INFO -e HCCL_BUFFSIZE=1024 \
  quay.io/ascend/vllm-ascend:v0.22.1rc1 \
  python /workspace/pd/launch_single_node_pd.py \
    --model Qwen/Qwen3-0.6B \
    --prefill-npus 0 --decode-npus 1 --tp-size 1 \
    --kv-connector MooncakeConnectorV1 \
    --proxy-script /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --max-model-len 8192 --max-num-seqs 8 --gpu-memory-utilization 0.6 \
    --prefill-port 14950 --decode-port 14951 --proxy-port 18081 \
    --prefill-kv-port 33000 --decode-kv-port 33100 \
    --log-dir /workspace/dbg/logs-fp16
echo "started $NAME  (P=card4:14950 kv33000, D=card7:14951 kv33100, V1, FP16, proxy=18081)"
echo "logs: $LOGDIR/"
