# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check fused FP32/FP16 KV writes, including mutable graph slots."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261029)
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.library))
    rows = []
    for batch in (1, 16):
        for dtype in (torch.float32, torch.float16):
            keys = torch.zeros(batch, 8, 512, 128, dtype=dtype, device="npu")
            values = torch.zeros_like(keys)
            newkeys = torch.randn(batch, 8, 1, 128, device="npu") * 100
            newvalues = torch.randn_like(newkeys) * 100
            lengths = torch.ones(batch, dtype=torch.int32, device="npu")
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                torch.ops.psp_kv_fp32_writer.write(
                    newkeys, newvalues, keys, values, lengths
                )
            expected_k, expected_v = keys.cpu(), values.cpu()
            source_k, source_v = newkeys.to(dtype).cpu(), newvalues.to(dtype).cpu()
            for step in (1, 64, 65, 128, 135, 511):
                positions = torch.tensor(
                    [(step + i) % 512 for i in range(batch)], dtype=torch.int32
                )
                lengths.copy_((positions + 1).to("npu"))
                graph.replay()
                for i, position in enumerate(positions.tolist()):
                    expected_k[i, :, position] = source_k[i, :, 0]
                    expected_v[i, :, position] = source_v[i, :, 0]
                torch.testing.assert_close(keys.cpu(), expected_k, atol=0, rtol=0)
                torch.testing.assert_close(values.cpu(), expected_v, atol=0, rtol=0)
            rows.append({"batch": batch, "dtype": str(dtype), "graph_slot_changes": 6})
            print(rows[-1], flush=True)
    args.output.write_text(json.dumps({"passed": True, "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
