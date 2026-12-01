# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ensure graph replay reads the GPU slot instead of freezing its capture value."""

import json
from pathlib import Path

import torch


def main():
    torch.npu.set_device(0)
    torch.ops.load_library("/assets/libint8-graph.so")
    rows = []
    for dtype in (torch.float16, torch.int8):
        src = torch.full((2, 4, 1, 128), 3.0, device="npu", dtype=torch.float16)
        k = torch.full((2, 4, 128, 128), 42, device="npu", dtype=dtype)
        v = torch.full_like(k, 42)
        center = torch.zeros(1, 4, 1, 128, device="npu")
        scales = torch.ones_like(center)
        pos = torch.zeros(1, device="npu", dtype=torch.int32)

        def write(src=src, k=k, v=v, center=center, scales=scales, pos=pos):
            torch.ops.pspkv_int8_graph.write(
                src, src, k, v, center, scales, scales, pos
            )

        write()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            write()
        torch.npu.synchronize()
        k.fill_(42)
        v.fill_(42)
        for slot in (1, 32, 127):
            pos.fill_(slot)
            graph.replay()
        torch.npu.synchronize()
        for cache in (k, v):
            cpu = cache.cpu()
            assert (cpu[:, :, [1, 32, 127]] == 3).all()
            cpu[:, :, [1, 32, 127]] = 42
            assert (cpu == 42).all(), "Capture slot or untouched slot was overwritten"
        rows.append(dict(dtype=str(dtype), dynamic_slots=[1, 32, 127], passed=True))
        del graph
    print(json.dumps(rows), flush=True)
    Path("/results/verify-graph-writer.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
