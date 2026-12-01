# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU diagnosis of a real layer's captured cache and softmax sensitivity."""

import argparse
import json
from pathlib import Path

import torch

from vllm.v1.attention.backends.psp_kv_ascend_finite import (
    decode_finite_e2m1,
    encode_finite_e2m1,
)


def simulate(key, value, precision, center=False, channel=False):
    k, v = key.float(), value.float()
    if center:
        k = k - k.mean(0, keepdim=True)
    restored_k, restored_v = torch.empty_like(k), torch.empty_like(v)
    limit = 6 if precision == "fp4" else 240
    for start in range(0, len(k), 128):
        a, b = k[start : start + 128], v[start : start + 128]
        if channel:
            scale_k = a.abs().amax(0, keepdim=True) / limit
            scale_v = b.abs().amax(-1, keepdim=True) / limit
        else:
            maximum = torch.maximum(a.abs().amax((0, 2)), b.abs().amax((0, 2)))
            scale_k = scale_v = maximum[None, :, None] / limit
        scale_k = scale_k.clamp_min(1e-8)
        scale_v = scale_v.clamp_min(1e-8)
        for source, scale, destination in (
            (a, scale_k, restored_k[start : start + 128]),
            (b, scale_v, restored_v[start : start + 128]),
        ):
            if precision == "fp4":
                encoded = encode_finite_e2m1(source / scale)
                decoded = decode_finite_e2m1(encoded)
            else:
                decoded = (source / scale).to(torch.float8_e4m3fn).float()
            destination.copy_((decoded * scale).bfloat16().float())
    return restored_k, restored_v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = torch.load(args.capture, weights_only=True, map_location="cpu")
    q, key, value = data["query"].float(), data["key"].float(), data["value"].float()
    group = q.shape[0] // key.shape[1]

    def attention(k, v):
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        logits = torch.einsum("hd,lhd->hl", q, k) / q.shape[-1] ** 0.5
        probability = logits.softmax(-1)
        output = torch.einsum("hl,lhd->hd", probability, v)
        return probability, output, logits

    reference_p, reference_o, reference_logits = attention(key, value)
    rows = []

    def compare(name, k, v):
        p, output, logits = attention(k, v)
        delta = logits - reference_logits
        delta = delta - delta.mean(-1, keepdim=True)
        rows.append(
            {
                "variant": name,
                "logit_error_std_per_head": delta.std(-1).tolist(),
                "softmax_kl_per_head": (
                    reference_p
                    * (reference_p.clamp_min(1e-30).log() - p.clamp_min(1e-30).log())
                )
                .sum(-1)
                .tolist(),
                "output_relative_rmse": (
                    (output - reference_o).square().mean().sqrt()
                    / reference_o.square().mean().sqrt().clamp_min(1e-12)
                ).item(),
            }
        )

    if data["code"] == 1:
        decoded = []
        for raw in data["cache"]:
            pages = (
                raw.view(torch.float8_e4m3fn).float().view(-1, key.shape[1], 128, 128)
            )
            pages = (pages * data["scales"][:, :, None, None]).bfloat16().float()
            decoded.append(
                pages.permute(0, 2, 1, 3).reshape(-1, key.shape[1], 128)[: len(key)]
            )
        compare("actual_cache_fp8", *decoded)
    for precision in ("e4m3", "fp4"):
        for centered in (False, True):
            for channel in (False, True):
                k, v = simulate(key, value, precision, centered, channel)
                compare(
                    f"{precision}:center={centered}:channel_k_token_v={channel}", k, v
                )
    args.output.write_text(json.dumps({"length": len(key), "cases": rows}, indent=2))
    for row in rows:
        print(
            row["variant"], row["output_relative_rmse"], max(row["softmax_kl_per_head"])
        )


if __name__ == "__main__":
    main()
