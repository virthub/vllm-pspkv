# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Explicitly synchronized FP8 page telemetry; never enable during timing."""

import json
import os
from pathlib import Path

import torch

RECORDS = {}
LAYERS = {}
SEEN = set()


def register(identity, state, key, value, slots, lengths, tables, code, keys, values):
    RECORDS[identity, key.shape[0]] = (
        state,
        key,
        value,
        slots,
        lengths,
        tables,
        code,
        keys,
        values,
    )


def sample_decode(plan, position):
    if position < 1 or (position != 1 and position % 32 != 0):
        return
    directory = Path(os.environ["PSPKV_QUALITY_CONTROL_DIR"])
    for (identity, batch), record in RECORDS.items():
        if batch != 1:
            continue
        state, key, value, slots, lengths, tables, code, keys, values = record
        slot, length = int(slots[0].item()), int(lengths[0].item())
        if slot < 0 or length <= 0:
            continue
        layer = LAYERS.setdefault(identity, len(LAYERS))
        if layer not in (0, 14, 27) or (plan["id"], position, layer) in SEEN:
            continue
        SEEN.add((plan["id"], position, layer))
        physical = tables[0, : (length + 127) // 128].long()
        page, within = divmod(slot, 128)
        scales = state.scales.index_select(0, physical).cpu()
        current = state.scales[page].cpu()
        if scales.ndim == 5:
            scales = scales[..., 0]
            current = current[..., 0]
        center = state.centers[int(physical[0].item())].cpu()
        sources = (key[0].float().cpu() - center, value[0].float().cpu())
        records = []
        for stream, source in enumerate(sources):
            for head in range(source.shape[0]):
                chosen = (
                    current[head]
                    if current.ndim == 1
                    else current[head, stream, within // (128 // current.shape[-1])]
                )
                limit = 448.0 if code == 1 else 57344.0
                dtype = torch.float8_e4m3fn if code == 1 else torch.float8_e5m2
                normalized = source[head] / chosen
                address = int(state.offsets[page].item()) + (head * 128 + within) * 128
                encoded = (keys if stream == 0 else values)[
                    address : address + 128
                ].cpu()
                restored = encoded.view(dtype).float() * chosen
                expected = normalized.clamp(-limit, limit).to(dtype).view(torch.uint8)
                reciprocal = torch.tensor(1.0 / float(chosen), dtype=torch.float32)
                expected_reciprocal = (
                    (source[head] * reciprocal)
                    .clamp(-limit, limit)
                    .to(dtype)
                    .view(torch.uint8)
                )
                records.append(
                    {
                        "stream": "k" if stream == 0 else "v",
                        "head": head,
                        "scale": float(chosen),
                        "maxabs": source[head].abs().max().item(),
                        "clipped": int((normalized.abs() > limit).sum()),
                        "encoder_byte_mismatches": int((encoded != expected).sum()),
                        "encoder_byte_mismatches_vs_reciprocal": int(
                            (encoded != expected_reciprocal).sum()
                        ),
                        "relative_rmse": float(
                            (restored - source[head]).norm()
                            / source[head].norm().clamp_min(1e-12)
                        ),
                    }
                )
        row = {
            "id": plan["id"],
            "key": plan.get("comparison_key"),
            "position": position,
            "length": length,
            "layer": layer,
            "page": page,
            "within": within,
            "active_pages": len(physical),
            "scale_elements": scales.numel(),
            "scale_eq_one": int((scales == 1).sum()),
            "records": records,
        }
        with (directory / "quantization-audit.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
