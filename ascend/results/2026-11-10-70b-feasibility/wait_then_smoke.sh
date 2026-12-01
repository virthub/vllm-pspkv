#!/usr/bin/env bash
# Wait (up to ~25 min) until cards 1,4,6,7 are all free, then launch the 72B TP=4 smoke.
set -u
WORKDIR=/root/zhang/70b-feasibility-20261110
for attempt in $(seq 1 50); do
  all_free=1
  for card in 1 4 6 7; do
    state=$(npu-smi info -t proc-mem -i "$card" -c 0 2>/dev/null || true)
    if [[ "$state" != *'No process in device.'* ]]; then all_free=0; break; fi
  done
  if [[ "$all_free" == 1 ]]; then
    echo "$(date -Is) cards free, launching 72B smoke" >> "$WORKDIR/wait-then-smoke.log"
    bash "$WORKDIR/run_smoke_72b.sh" >> "$WORKDIR/wait-then-smoke.log" 2>&1
    exit 0
  fi
  sleep 30
done
echo "$(date -Is) timeout waiting for cards" >> "$WORKDIR/wait-then-smoke.log"
