# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Synchronized legacy block-scale inspection for quality experiments.

Centered/channel-scaled profiles use the teacher-forced quality client instead.
This diagnostic intentionally refuses those formats rather than reporting
incorrect row errors with legacy decoding rules.
"""

import json
import os
from pathlib import Path

import torch

_LAYERS = {}
_COUNTS = {}
_DECODE_INPUTS = {}


def audit(
    query,
    key,
    value,
    keys,
    values,
    slots,
    codes,
    offsets,
    scales,
    rope,
    from_logits=False,
):
    if (
        os.environ.get("PSPKV_KEY_CENTER", "0") == "1"
        or os.environ.get("PSPKV_SCALE_MODE", "block") != "block"
        or os.environ.get("PSPKV_FP4_CODEC", "legacy") != "legacy"
    ):
        raise ValueError("Cache row audit supports only uncentered legacy block scales")
    identity = keys.data_ptr()
    if key.shape[0] == 1 and not from_logits:
        _DECODE_INPUTS[identity] = (
            query,
            key,
            value,
            keys,
            values,
            slots,
            codes,
            offsets,
            scales,
            rope,
        )
        return
    directory = Path(os.environ["PSPKV_QUALITY_CONTROL_DIR"])
    plan_file = directory / "plan.json"
    if not plan_file.exists():
        return
    plan = json.loads(plan_file.read_text())
    layer = _LAYERS.setdefault(identity, len(_LAYERS))
    if layer not in (0, 14, 27):
        return
    counter = (plan["id"], layer)
    count = _COUNTS.get(counter, 0)
    if count >= 5:
        return
    _COUNTS[counter] = count + 1
    row = key.shape[0] - 1
    original = [key[row].float().cpu(), value[row].float().cpu()]
    if rope is not None:
        position = rope[1].item()
        rotation = rope[2][position].float().cpu()
        cos, sin = rotation[:64], rotation[64:]
        a, b = original[0][:, :64], original[0][:, 64:]
        original[0] = torch.cat((a * cos - b * sin, b * cos + a * sin), -1)
        original[0] = original[0].bfloat16().float()
    slot = slots[row].item()
    physical, within = divmod(slot, 128)
    code = codes[physical].item()
    base = offsets[physical].item()
    row_bytes = (256, 128, 128, 64)[code]
    scale = scales[physical].cpu()
    records = []
    if layer == 0 and count == 0 and key.shape[0] > 1:
        physical_pages = (slots[::128] // 128).cpu().tolist()
        logical_bytes = []
        for cache in (keys, values):
            chunks = []
            for physical_page in physical_pages:
                address = offsets[physical_page].item()
                size = key.shape[1] * 128 * row_bytes
                chunks.append(cache[address : address + size].cpu())
            logical_bytes.append(torch.cat(chunks))
        torch.save(
            {
                "query": query[-1].cpu(),
                "key": key.cpu(),
                "value": value.cpu(),
                "cache": logical_bytes,
                "code": code,
                "scales": scales[
                    torch.tensor(physical_pages, device=scales.device)
                ].cpu(),
            },
            directory / f"{plan['id']}-prefill.pt",
        )
    for stream, cache in enumerate((keys, values)):
        for head in range(key.shape[1]):
            address = base + (head * 128 + within) * row_bytes
            encoded = cache[address : address + row_bytes].cpu()
            source = original[stream][head]
            if code == 0:
                decoded = encoded.view(torch.bfloat16).float()
                mismatch = 0
            elif code in (1, 2):
                dtype = (torch.float8_e4m3fn, torch.float8_e5m2)[code - 1]
                decoded = encoded.view(dtype).float() * scale[head]
                limit = (448, 57344)[code - 1]
                expected = (source / scale[head]).clamp(-limit, limit).to(dtype)
                mismatch = (expected.view(torch.uint8) != encoded).sum().item()
            else:
                from vllm.v1.attention.backends.psp_kv_ascend_reference import (
                    decode_e2m1,
                )

                nibble = torch.stack((encoded & 15, encoded >> 4), -1).flatten()
                decoded = decode_e2m1(nibble) * scale[head]
                mismatch = None
            records.append(
                {
                    "stream": "v" if stream else "k",
                    "head": head,
                    "scale": scale[head].item(),
                    "maxabs": source.abs().max().item(),
                    "relative_rmse": (
                        (decoded - source).square().mean().sqrt()
                        / source.square().mean().sqrt().clamp_min(1e-12)
                    ).item(),
                    "encoder_byte_mismatches": mismatch,
                    "source_first8": source[:8].tolist(),
                    "decoded_first8": decoded[:8].tolist(),
                }
            )
    with (directory / "cache-audit.jsonl").open("a") as handle:
        handle.write(
            json.dumps(
                {
                    "case": plan["id"],
                    "layer": layer,
                    "step": count,
                    "input_tokens": key.shape[0],
                    "slot": slot,
                    "code": code,
                    "records": records,
                }
            )
            + "\n"
        )


def audit_decode():
    for record in _DECODE_INPUTS.values():
        audit(*record, from_logits=True)
