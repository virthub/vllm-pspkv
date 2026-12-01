#!/usr/bin/env bash
# One-off diagnostic for the torch_npu set_device hang on worker03 (NPU 0/1).
set -u
BASE=/root/zhang/pspkv-cp-comm-20261106/micro
LOG=$BASE/diag-$(date +%Y%m%d-%H%M%S).log
exec >"$LOG" 2>&1
echo "diag start $(date -Is)"

IMAGE=quay.io/ascend/vllm-ascend:v0.20.2rc1
COMMON=(--rm --network host --ipc host
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro
  -v /usr/local/dcmi:/usr/local/dcmi:ro
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro)

PY='
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -u -c "
import os, time
t0 = time.time()
import torch, torch_npu
print(\"import ok\", round(time.time()-t0, 2), flush=True)
dev = int(os.environ[\"DEV\"])
torch.npu.set_device(dev)
print(\"set_device\", dev, \"ok\", round(time.time()-t0, 2), flush=True)
x = torch.ones(1024, device=\"npu\")
torch.npu.synchronize()
print(\"tensor ok sum=\", x.sum().item(), \"t=\", round(time.time()-t0, 2), flush=True)
"
'

run_one() {
  local name=$1 t0 rc
  shift
  t0=$(date +%s)
  echo "=== $name start $(date -Is) ==="
  docker rm -f "$name" >/dev/null 2>&1 || true
  timeout --signal=KILL 70 docker run --rm --name "$name" "${COMMON[@]}" "$@"
  rc=$?
  echo "=== $name rc=$rc duration=$(( $(date +%s) - t0 ))s ==="
  docker rm -f "$name" >/dev/null 2>&1 || true
}

run_one diag-av0 -e ASCEND_VISIBLE_DEVICES=0 -e DEV=0 \
  --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  --entrypoint bash "$IMAGE" -c "$PY"

run_one diag-av1 -e ASCEND_VISIBLE_DEVICES=1 -e DEV=0 \
  --device /dev/davinci1 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  --entrypoint bash "$IMAGE" -c "$PY"

run_one diag-rt0 -e ASCEND_RT_VISIBLE_DEVICES=0 -e DEV=0 \
  --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  --entrypoint bash "$IMAGE" -c "$PY"

# Full two-rank run with ASCEND_RT_VISIBLE_DEVICES remapping (torch_npu 2.10 convention).
echo "=== two-rank (ASCEND_RT_VISIBLE_DEVICES=0,1) start $(date -Is) ==="
rm -rf "$BASE/results/diag-rt"
mkdir -p "$BASE/results/diag-rt"
timeout --signal=KILL 180 docker run --rm --name diag-rt \
  --network host --ipc host \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1 \
  -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=300 -e MICRO_VARIANT=diag-rt \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v "$BASE/scripts:/bench:ro" -v "$BASE/results/diag-rt:/results" \
  --entrypoint bash "$IMAGE" -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /bench
exec python -u launch.py
'
echo "=== two-rank rc=$? $(date -Is) ==="
docker rm -f diag-rt >/dev/null 2>&1 || true
echo "diag done $(date -Is)"
