#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CARD=2
RUN=/root/zhang/pspkv-mixed-int8-cube-20261123
BUILD=/root/zhang/pspkv-native-build
MODELS=/root/zhang/models
CACHE=/root/vllm-ascend-smoke-cache
IMAGE=quay.io/ascend/vllm-ascend:v0.20.2rc1
CONTROL=/root/zhang/pspkv-cube-graph-20261123/assets/libpspkv-pipe.so
CONTAINER=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --card) CARD=$2; shift 2 ;;
    --run-dir) RUN=$2; shift 2 ;;
    --build-root) BUILD=$2; shift 2 ;;
    --models-dir) MODELS=$2; shift 2 ;;
    --control-library) CONTROL=$2; shift 2 ;;
    --image) IMAGE=$2; shift 2 ;;
    --container) CONTAINER=$2; shift 2 ;;
    build|verify|verify-legacy|paired|kernel|model|summary|opt-summary|worker) TASK=$1; shift; break ;;
    *) echo "Usage: $0 [--card N] [--run-dir DIR] {build|verify|verify-legacy|paired|kernel|model|summary} [arguments]" >&2; exit 2 ;;
  esac
done
[[ ${TASK:-} && $CARD =~ ^[0-9]+$ && -d $BUILD/.venv ]] || exit 2
mkdir -p "$RUN/assets" "$RUN/results"
if [[ -n $CONTAINER ]]; then
  [[ $TASK != worker ]] || exit 2
  docker inspect --format '{{range .HostConfig.Devices}}{{println .PathOnHost}}{{end}}' "$CONTAINER" |
    grep -Fxq "/dev/davinci$CARD" || { echo 'Worker maps a different card'; exit 2; }
  MOUNT=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/plugin"}}{{.Source}}{{end}}{{end}}' "$CONTAINER")
  [[ $MOUNT == "$SOURCE" ]] || { echo 'Worker source mount differs'; exit 2; }
  MOUNT=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/results"}}{{.Source}}{{end}}{{end}}' "$CONTAINER")
  [[ $MOUNT == "$RUN/results" ]] || { echo 'Worker result mount differs'; exit 2; }
elif [[ $TASK != build && $TASK != summary && $TASK != opt-summary ]]; then
  STATE=$(npu-smi info -t proc-mem -i "$CARD" -c 0)
  [[ $STATE == *"No process in device."* ]] || { echo "$STATE"; echo 'Card occupied; nothing stopped'; exit 1; }
fi
EXTRA=()
case "$TASK" in
  build) COMMAND=(/plugin/csrc/attention/pspkv_decode/build.py /assets/libpspkv-mixed-cube.so --source mixed_cube.asc) ;;
  verify) COMMAND=(/plugin/benchmarks/verify_pspkv_mixed_cube.py --library /assets/libpspkv-mixed-cube.so --output /results/verify.json) ;;
  verify-legacy) COMMAND=(/plugin/benchmarks/verify_pspkv_mixed.py --library /assets/libpspkv-mixed-cube.so --output /results/verify-legacy.json) ;;
  paired)
    [[ -f $CONTROL ]] || exit 2
    sha256sum "$CONTROL" > "$RUN/results/control-library.sha256"
    EXTRA+=(-v "$CONTROL:/control.so:ro")
    COMMAND=(/plugin/benchmarks/bench_pspkv_cube_graph.py --library /control.so --skip-verify --output /results/paired.json) ;;
  kernel) COMMAND=(/plugin/benchmarks/bench_pspkv_mixed_cube.py --library /assets/libpspkv-mixed-cube.so --output /results/mixed-kernel.json) ;;
  model) COMMAND=(/plugin/benchmarks/bench_pspkv_mixed_cube_vllm.py --library /assets/libpspkv-mixed-cube.so --output /results/model.json) ;;
  summary) COMMAND=(/plugin/benchmarks/summarize_pspkv_mixed_cube.py /results --output /results/COMPARISON.md) ;;
  opt-summary) COMMAND=(/plugin/benchmarks/summarize_pspkv_mixed_opt.py /results --output /results/OPT_COMPARISON.md) ;;
  worker) COMMAND=(-c 'import threading,torch,torch_npu; torch.npu.set_device(0); hold=torch.ones(1,device="npu"); torch.npu.synchronize(); print("PSPKV_WORKER_READY",flush=True); threading.Event().wait()') ;;
esac
if [[ -n $CONTAINER ]]; then
  docker exec -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e OMP_NUM_THREADS=4 "$CONTAINER" bash -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec /workspace/pspkv-native-build/.venv/bin/python -u "$@"
  ' bash "${COMMAND[@]}" "$@" 2>&1 | tee "$RUN/results/$TASK-$(date +%Y%m%d-%H%M%S).log"
  exit
fi
DETACH=()
NAME="pspkv-mixed-cube-$TASK-$(date +%s)-$$"
if [[ $TASK == worker ]]; then DETACH=(-d); echo "$NAME" > "$RUN/results/worker-container.txt"; fi
docker run --rm "${DETACH[@]}" --name "$NAME" --shm-size=4g \
  --device "/dev/davinci$CARD" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_VISIBLE_DEVICES=$CARD" -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e OMP_NUM_THREADS=4 \
  -v "$SOURCE:/plugin:ro" -v "$RUN/assets:/assets" -v "$RUN/results:/results" \
  -v "$BUILD:/workspace/pspkv-native-build:ro" -v "$MODELS:/models:ro" -v "$CACHE:/root/.cache" \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  "${EXTRA[@]}" --entrypoint bash "$IMAGE" -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec /workspace/pspkv-native-build/.venv/bin/python -u "$@"
  ' bash "${COMMAND[@]}" "$@" 2>&1 | tee "$RUN/results/$TASK-$(date +%Y%m%d-%H%M%S).log"
