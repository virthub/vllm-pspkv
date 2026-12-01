# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check the controlled model's tiled causal FP32 prefill against CPU FP64."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import fp32_model_experiment as experiment
import torch
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--query-tiles", default="0")
    args = parser.parse_args()
    query_tiles = [int(n) for n in args.query_tiles.split(",")]
    if args.batch < 1 or any(n not in (0, 32, 64, 128, 256) for n in query_tiles):
        parser.error("batch must be positive and query tiles must be 0/32/64/128/256")
    torch.set_num_threads(2)
    torch.manual_seed(20261029)
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    rows = []
    for qlen, offset in ((3, 0), (135, 0), (129, 4096), (512, 17)):
        length, batch = offset + qlen, args.batch
        q = torch.randn(batch, 32, qlen, 128, device="npu")
        k = torch.randn(batch, 8, length, 128, device="npu")
        v = torch.randn_like(k)
        for dtype in (torch.float32, torch.float16):
            kk, vv = k.to(dtype), v.to(dtype)
            qc = q.cpu().double().reshape(batch, 8, 4, qlen, 128)
            kc, vc = kk.cpu().double(), vv.cpu().double()
            scores = torch.einsum("bhgqd,bhkd->bhgqk", qc, kc) * 128**-0.5
            mask = torch.arange(length)[None, :] > torch.arange(offset, length)[:, None]
            scores.masked_fill_(mask, -torch.inf)
            reference = torch.einsum("bhgqk,bhkd->bhgqd", scores.softmax(-1), vc)
            reference = reference.reshape(batch, 32, qlen, 128).transpose(1, 2)
            for transposed in (False, True):
                state = SimpleNamespace(
                    used=length, dtype=dtype, transposed_v=transposed
                )
                for tile in query_tiles:
                    experiment.ACTIVE = SimpleNamespace(
                        layers=[state], mode="fp32_torch", prefill_query_tile=tile
                    )
                    values = vv.transpose(-1, -2).contiguous() if transposed else vv
                    actual, _ = experiment.attention(
                        SimpleNamespace(layer_idx=0),
                        q,
                        kk,
                        values,
                        None,
                        scaling=128**-0.5,
                    )
                    actual = actual.cpu().double()
                    torch.testing.assert_close(actual, reference, atol=3e-6, rtol=3e-5)
                    rows.append(
                        {
                            "queries": qlen,
                            "offset": offset,
                            "batch": batch,
                            "query_tile": tile,
                            "dtype": str(dtype),
                            "transposed_v": transposed,
                            "max_abs_error": (actual - reference).abs().max().item(),
                        }
                    )
        print(qlen, offset, "passed", flush=True)
    args.output.write_text(json.dumps({"passed": True, "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
