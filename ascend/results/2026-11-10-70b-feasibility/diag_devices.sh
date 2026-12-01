#!/usr/bin/env bash
for v in UNSET 1 1,4 1,4,6,7 0,1,2,3; do
  echo "== [$v]"
  if [ "$v" = UNSET ]; then
    unset ASCEND_RT_VISIBLE_DEVICES
  else
    export ASCEND_RT_VISIBLE_DEVICES="$v"
  fi
  python -c 'import torch, torch_npu; print("count", torch.npu.device_count()); print("list", list(range(torch.npu.device_count())))' 2>&1 | grep -E "count|Error|error|Exception" | tail -3
done
