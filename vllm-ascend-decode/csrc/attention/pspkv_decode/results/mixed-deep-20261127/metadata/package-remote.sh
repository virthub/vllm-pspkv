#!/usr/bin/env bash
set -euo pipefail
RUN=/root/zhang/pspkv-mixed-deep-20261127
while [[ ! -f $RUN/model/results/exit-code || ! -f $RUN/pair-final/results/exit-code || ! -f $RUN/quality-long/results/exit-code ]]; do sleep 10; done
[[ $(cat "$RUN/model/results/exit-code") == 0 && $(cat "$RUN/pair-final/results/exit-code") == 0 && $(cat "$RUN/quality-long/results/exit-code") == 0 ]] || exit 3
cd "$RUN/model/results"
find . -maxdepth 1 -type f -print0 > "$RUN/model-review-files.list"
find profiles -name kernel_details.csv -type f -print0 >> "$RUN/model-review-files.list"
tar --null -T "$RUN/model-review-files.list" -czf "$RUN/model-results-review.tar.gz"
cd "$RUN/quality-long/results"
tar -czf "$RUN/quality-long-results-review.tar.gz" .
cd "$RUN"
tar -czf pair-results-review.tar.gz pair-retry/results pair-debug/results pair-mutation/results pair-final/results
npu-smi info -t proc-mem -i 2 -c 0 > resource-after-npu2.txt
npu-smi info -t proc-mem -i 3 -c 0 > resource-after-npu3.txt
sha256sum assets/*.so pair-final/assets/*.so > libraries.sha256
echo 0 > package-exit-code
