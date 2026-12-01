# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check batched FP8 writes against the existing per-request scalar codec."""

# Each graph is replayed before advancing to the next fixture.
# ruff: noqa: B023

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(20261028)
    native = load_native_fp8_ops()
    rows = []
    for batch in (1, 3, 8, 32):
        blocks = batch * 3
        offsets = torch.arange(blocks, dtype=torch.int32, device="npu") * 65536
        source = torch.randn(batch, 36, 128, device="npu").bfloat16()
        key, value = source[:, 28:32], source[:, 32:]
        centers = torch.randn(blocks, 4, 128, device="npu") * 20
        firsts = torch.randperm(blocks, device="npu").int()[:batch].contiguous()
        pages = torch.randperm(blocks, device="npu").long()[:batch]
        within = torch.tensor(([0, 1, 127] * batch)[:batch], device="npu")
        slots = pages * 128 + within
        for code in (1, 2):
            scales = torch.rand(blocks, 4, device="npu") + 0.1
            keys = torch.full((blocks * 65536,), 85, dtype=torch.uint8, device="npu")
            values = keys.clone()
            expected_k, expected_v = keys.clone(), values.clone()
            expected_scales = scales.clone()
            for seq in range(batch):
                if within[seq].item() == 0:
                    expected_scales[pages[seq]].fill_(1)
                native.strategy_scatter_kv(
                    key[seq : seq + 1],
                    value[seq : seq + 1],
                    expected_k,
                    expected_v,
                    slots[seq : seq + 1],
                    offsets,
                    expected_scales,
                    code,
                    False,
                    centers[firsts[seq].long()].contiguous(),
                )

            scales.copy_(expected_scales)

            def run():
                native.strategy_scatter_batch(
                    key,
                    value,
                    keys,
                    values,
                    slots,
                    offsets,
                    scales,
                    centers,
                    firsts,
                    code,
                )

            run()
            for actual, expected in [
                (keys, expected_k),
                (values, expected_v),
                (scales, expected_scales),
            ]:
                torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                run()
            # Reorder request identities and mutate source values in place.
            firsts.copy_(firsts.flip(0))
            source.mul_(0.5)
            keys.fill_(85)
            values.fill_(85)
            expected_k.fill_(85)
            expected_v.fill_(85)
            for seq in range(batch):
                native.strategy_scatter_kv(
                    key[seq : seq + 1],
                    value[seq : seq + 1],
                    expected_k,
                    expected_v,
                    slots[seq : seq + 1],
                    offsets,
                    scales,
                    code,
                    False,
                    centers[firsts[seq].long()].contiguous(),
                )
            graph.replay()
            torch.testing.assert_close(keys.cpu(), expected_k.cpu(), atol=0, rtol=0)
            torch.testing.assert_close(values.cpu(), expected_v.cpu(), atol=0, rtol=0)
            rows.append(
                {
                    "batch": batch,
                    "code": code,
                    "byte_exact": True,
                    "graph_request_reorder": True,
                }
            )
    args.output.write_text(json.dumps({"passed": True, "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
