# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Verify fused writer byte equality, tail masking and bounded destination writes."""

import json
from pathlib import Path
from types import SimpleNamespace

import runtime
import torch
from micro import measure


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261112)
    torch.ops.load_library("/assets/libint8-prefill64.so")
    rows = []
    for batch, heads, length in ((1, 4, 3), (2, 8, 135), (16, 8, 16384)):
        capacity = ((length + 64 + 127) // 128) * 128
        k = torch.randn(batch, length, heads, 128, device="npu", dtype=torch.float16)
        k = k.transpose(1, 2)
        v = torch.randn_like(k)
        layers = []
        timings = []
        for fused in (False, True):
            rt = SimpleNamespace(
                mode="int8_cube_opt",
                phase="prefill",
                capacity=capacity,
                fused_prefill=fused,
            )
            layer = runtime.Int8Layer(rt)
            layer.lazy_initialization(k, v)
            layer.keys.fill_(42)
            layer.values.fill_(42)
            layer.update(k, v)
            layers.append(layer)

            def write(layer=layer, k=k, v=v):
                layer.used = 0
                layer.update(k, v)

            timings.append(measure(write, iterations=4))
        reference, fused = layers
        for a, b in ((reference.keys, fused.keys), (reference.values, fused.values)):
            assert torch.equal(a[:, :, :length], b[:, :, :length])
            assert (b[:, :, length:] == 42).all().item()
        rows.append(
            dict(
                batch=batch,
                heads=heads,
                length=length,
                bytes_equal=True,
                tail_preserved=True,
                quant_write_ms=dict(reference=timings[0], fused=timings[1]),
            )
        )
        print(json.dumps(rows[-1]), flush=True)
    Path("/results/verify-prefill.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
