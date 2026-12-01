# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Small allocation, matmul and CPU handoff probe on the selected physical card."""

import torch
import torch_npu  # noqa: F401

torch.npu.set_device(0)
x = torch.ones(64, 64, device="npu", dtype=torch.float16)
y = x @ x
torch.npu.synchronize()
assert y.cpu().eq(64).all()
print("Selected NPU allocation/matmul/CPU handoff passed", flush=True)
