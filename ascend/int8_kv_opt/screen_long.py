# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Screen longer KV reads before choosing full-model validation workloads."""

import json
from pathlib import Path

import torch
from micro import run_case


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261112)
    torch.ops.load_library("/assets/libint8-ops.so")
    torch.ops.load_library("/assets/libint8-dispatch.so")
    rows = []
    for case in (
        (8, 16, 8, 16384),
        (4, 16, 8, 32768),
        (4, 32, 8, 32768),
        (16, 16, 8, 16384),
    ):
        rows.append(run_case(*case))
        Path("/results/micro.json").write_text(json.dumps(rows, indent=2))
    Path("/results/complete.json").write_text('{"complete":true}')


if __name__ == "__main__":
    main()
