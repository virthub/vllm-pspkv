# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare generic lossless scatter with specialized BF16 ring DataCopy."""

# Each callback is captured/measured before the fixture changes.
# ruff: noqa: B023

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from analyze_attention_performance import measure

from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261028)
    torch.npu.set_device(0)
    native = load_native_fp8_ops()
    rows = []

    def timing(function):
        function()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(16):
                function()
        return {k: v / 16 for k, v in measure(graph.replay, 20, 5).items()}

    for window in (128, 256, 512):
        for count in (1, window):
            projection = torch.randn(count, 36, 128, device="npu").bfloat16()
            key, value = projection[:, 28:32], projection[:, 32:]
            positions = torch.arange(count, dtype=torch.int64, device="npu")
            tails = [
                torch.zeros(4, window, 128, dtype=torch.bfloat16, device="npu")
                for _ in range(2)
            ]

            def copy():
                native.quant_store_tail(key, value, positions, *tails)

            copy()
            for source, tail in zip((key, value), tails):
                torch.testing.assert_close(
                    tail[:, :count].cpu(), source.transpose(0, 1).cpu(), atol=0, rtol=0
                )
            row = {
                "window": window,
                "tokens": count,
                "raw_copy_ms": timing(copy),
                "bytes_exact": True,
            }
            if window == 128:
                destinations = [t.view(torch.uint8).flatten() for t in tails]
                offsets = torch.zeros(1, dtype=torch.int32, device="npu")
                scales = torch.ones(1, 4, dtype=torch.float32, device="npu")

                def old():
                    native.strategy_scatter_kv(
                        key, value, *destinations, positions, offsets, scales, 0
                    )

                old()
                for source, tail in zip((key, value), tails):
                    torch.testing.assert_close(
                        tail[:, :count].cpu(),
                        source.transpose(0, 1).cpu(),
                        atol=0,
                        rtol=0,
                    )
                row["old_generic_ms"] = timing(old)
            rows.append(row)
    args.output.write_text(json.dumps({"complete": True, "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
