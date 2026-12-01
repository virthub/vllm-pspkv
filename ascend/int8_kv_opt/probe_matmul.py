# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Verify raw INT8 Cube matmul before using it in attention."""

import json
from pathlib import Path

import torch
import torch_npu

torch.set_num_threads(4)
torch.npu.set_device(0)
torch.manual_seed(20261112)
rows = []
for b, m, k, n in ((8, 2, 128, 576), (8, 2, 576, 128)):
    x = torch.randint(-127, 128, (b, m, k), device="npu", dtype=torch.int8)
    y = torch.randint(-127, 128, (b, n, k), device="npu", dtype=torch.int8).transpose(
        1, 2
    )
    scale = torch.full((1,), 1 / 65536.0, device="npu", dtype=torch.float32)
    try:
        tscale = torch_npu.npu_trans_quant_param(scale)
        out = torch_npu.npu_quant_matmul(x, y, tscale, output_dtype=torch.float16)
        torch.npu.synchronize()
        ref = torch.bmm(x.cpu().float(), y.cpu().float()) / 65536
        diff = (out.cpu().float() - ref).abs().max().item()
        row = dict(
            shape=[b, m, k, n],
            passed=bool(torch.allclose(out.cpu().float(), ref, rtol=0.001, atol=0.001)),
            max_abs=diff,
        )
    except Exception as exc:
        row = dict(shape=[b, m, k, n], passed=False, error=str(exc)[:3000])
    rows.append(row)
    print(json.dumps(row), flush=True)
Path("/results/matmul.json").write_text(json.dumps(rows, indent=2))
