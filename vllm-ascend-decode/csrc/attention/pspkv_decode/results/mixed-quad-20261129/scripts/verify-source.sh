#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-quad-20261129
read -r WORKER < "$TASK_ROOT/quality-retry/results/worker-container.txt"
docker cp "$TASK_ROOT/source-r2-sha256.json" "$WORKER:/tmp/source-manifest.json"
docker cp "$TASK_ROOT/verify_source.py" "$WORKER:/tmp/verify_source.py"
docker exec "$WORKER" /workspace/pspkv-native-build/.venv/bin/python /tmp/verify_source.py > "$TASK_ROOT/results/source-full-verification.txt"
