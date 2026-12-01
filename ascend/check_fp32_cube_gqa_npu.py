# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check the FP32 Cube decode kernel across GQA group sizes.

The Cube path pads every tile to 16 query rows and keeps per-head softmax
state past the widest reduction batch, so the supported group sizes are a
property of the kernel implementation, not of any model.  This script builds
synthetic grouped-query tensors for each group size and compares the operator
against a Torch grouped-BMM reference.  Group sizes above 8 are rejected by
the operator because the group*CUBE_TILE probability buffer no longer fits the
UB alongside the decoder staging buffers.

Run inside the vLLM-Ascend image with the extension built by
``ascend/native/build.py --source pspkv_fp32_cube_pipe.asc --link-tiling``.
"""

import argparse
import json
import math
import sys

import torch
import torch_npu  # noqa: F401

PARTIALS_BYTES = 96 * 1024 * 1024
HEAD_DIM = 128


def reference(query, keys, values, lengths, scale):
    """FP32 grouped BMM reference over the loaded prefix of each stream."""
    batch, heads, _ = query.shape
    kv_heads = keys.shape[1]
    group = heads // kv_heads
    out = torch.empty_like(query)
    for stream in range(batch):
        length = int(lengths[stream])
        q = query[stream].reshape(kv_heads, group, HEAD_DIM)
        k = keys[stream, :, :length].float()
        v = values[stream, :, :length].float()
        scores = torch.einsum("kgd,kld->kgl", q, k) * scale
        probability = scores.softmax(-1)
        out[stream] = torch.einsum("kgl,kld->kgd", probability, v).reshape(
            heads, HEAD_DIM
        )
    return out


def make_workspace(batch, heads, splits, device):
    # Same sizing rule as ascend/fp32_model_experiment.py: the operator needs
    # PARTIALS_BYTES before the merge buffer, and the harness keeps a 128 MiB
    # scratch so per-core GM tiles stay inside the reserved prefix.
    floats = max(
        128 * 1024 * 1024 // 4, PARTIALS_BYTES // 4 + batch * heads * splits * 144
    )
    return torch.empty(floats, dtype=torch.float32, device=device)


def check_group(group, args, operator):
    torch.manual_seed(20261110 + group)
    batch, kv_heads = args.batch, args.kv_heads
    heads = group * kv_heads
    length_list = [min(length, args.capacity) for length in args.lengths][:batch]
    while len(length_list) < batch:
        length_list.append(length_list[-1])
    lengths = torch.tensor(length_list, dtype=torch.int32, device="npu")
    query = torch.randn(batch, heads, HEAD_DIM, device="npu") * 0.5
    dtype = torch.float16 if args.dtype == "half" else torch.float32
    keys = (
        torch.randn(batch, kv_heads, args.capacity, HEAD_DIM, device="npu") * 0.5
    ).to(dtype)
    values = (
        torch.randn(batch, kv_heads, args.capacity, HEAD_DIM, device="npu") * 0.5
    ).to(dtype)
    out = torch.empty(batch, heads, HEAD_DIM, dtype=torch.float32, device="npu")
    workspace = make_workspace(batch, heads, args.splits, "npu")
    scale = 1.0 / math.sqrt(HEAD_DIM)
    operator(
        query,
        keys,
        values,
        lengths,
        out,
        workspace,
        args.splits,
        scale,
    )
    torch.npu.synchronize()
    expected = reference(query, keys, values, lengths, scale)
    difference = (out - expected).abs()
    magnitude = expected.abs().clamp_min(1e-6)
    record = {
        "group": group,
        "heads": heads,
        "dtype": args.dtype,
        "splits": args.splits,
        "lengths": length_list,
        "max_abs_error": float(difference.max()),
        "max_relative_error": float((difference / magnitude).max()),
        "mean_abs_error": float(difference.mean()),
    }
    record["passed"] = record["max_abs_error"] <= args.tolerance
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--groups", default="1,2,4,6,8")
    parser.add_argument("--dtype", default="half", choices=["half", "float"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--lengths", default="37,1024,2048,2100")
    parser.add_argument("--splits", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=2e-3)
    parser.add_argument("--output")
    args = parser.parse_args()
    args.lengths = [int(value) for value in args.lengths.split(",")]

    torch.npu.set_device(0)
    torch.ops.load_library(str(args.library))
    operator = torch.ops.psp_kv_fp32_cube.attention
    records = []
    for group in [int(value) for value in args.groups.split(",")]:
        record = check_group(group, args, operator)
        records.append(record)
        print(json.dumps(record), flush=True)
    report = {
        "library": str(args.library),
        "groups": [record["group"] for record in records],
        "dtype": args.dtype,
        "splits": args.splits,
        "tolerance": args.tolerance,
        "passed": all(record["passed"] for record in records),
        "records": records,
    }
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(report, handle, indent=2)
    print(json.dumps({"passed": report["passed"]}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
