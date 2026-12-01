# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exhaust all FP8 byte values, including signed zero and non-finite inputs."""

# Every timing callback is consumed before the next code/scale.
# ruff: noqa: B023

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from analyze_attention_performance import measure

from vllm.v1.attention.backends.psp_kv_ascend_ops import packed_lookup_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.library))
    e4, e5, _ = packed_lookup_tables(torch.device("npu:0"))
    permutation = torch.zeros(32, dtype=torch.int32, device="npu")
    cases = []
    for rows in (32, 64):
        cpu = torch.arange(256).byte().repeat(rows // 2)
        source = cpu.npu()
        out = torch.empty(rows * 128, dtype=torch.bfloat16, device="npu")
        for code in (1, 2):
            dtype = torch.float8_e4m3fn if code == 1 else torch.float8_e5m2
            for scale in (2**-10, 0.00351, 1.0, 8.0, 2**10):

                def call():
                    torch.ops.psp_kv_ascend_reader_probe.decode(
                        source, out, e4, e5, permutation, code, scale, rows
                    )

                call()
                actual = out.cpu()
                expected = (cpu.view(dtype).float() * scale).bfloat16()
                torch.testing.assert_close(
                    actual, expected, atol=0, rtol=0, equal_nan=True
                )
                finite = expected.isfinite()
                assert torch.equal(
                    actual.view(torch.int16)[finite], expected.view(torch.int16)[finite]
                )
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for _ in range(16):
                        call()
                timing = measure(graph.replay, 20, 5)
                cases.append(
                    {
                        "rows": rows,
                        "code": code,
                        "scale": scale,
                        "finite_bits_exact": True,
                        "timing_ms": {k: v / 16 for k, v in timing.items()},
                    }
                )
    args.output.write_text(json.dumps({"complete": True, "cases": cases}, indent=2))
    print("passed", len(cases), flush=True)


if __name__ == "__main__":
    main()
