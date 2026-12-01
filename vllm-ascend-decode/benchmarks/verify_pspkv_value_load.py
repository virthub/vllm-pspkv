# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check both INT8 V loaders against an independent CPU INT32 matrix product."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe-unsupported", action="store_true", help="Also record the experimental GQA=1 exchange")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.library.resolve()))
    records = []
    # Start with one page; its descriptor footprint fits L0B even if an
    # experimental gap were interpreted differently. Stop on any mismatch
    # before increasing the repetition count to a full four-page group.
    for tokens in (128, 256, 384, 512):
        for l1_tokens in sorted({tokens, 512}):
            for seed in range(4):
                torch.manual_seed(291130 + seed)
                p = torch.randint(-127, 128, (16, tokens), dtype=torch.int8)
                v = torch.randint(-127, 128, (tokens, 128), dtype=torch.int8)
                expected = p.int() @ v.int()
                p_device, v_device = p.npu(), v.npu()
                for batched in (False, True):
                    result = torch.empty((16, 128), dtype=torch.int32, device="npu")
                    torch.ops.pspkv_value_probe.run(p_device, v_device, result, l1_tokens, batched)
                    actual = result.cpu()
                    difference = int((actual - expected).abs().max())
                    records.append(
                        dict(tokens=tokens, l1_tokens=l1_tokens, seed=seed, batched=batched, max_abs=difference)
                    )
                    print("VALUE_LOAD_CHECK", records[-1], flush=True)
                    args.output.write_text(json.dumps(dict(passed=difference == 0, cases=records), indent=2) + "\n")
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for rows in (2, 4):
        for seed in range(4):
            torch.manual_seed(291131 + seed)
            query = torch.randint(-127, 128, (4 * rows, 128), dtype=torch.int8)
            keys = torch.randint(-127, 128, (512, 128), dtype=torch.int8)
            expected = torch.stack(
                [query[p * rows : (p + 1) * rows].int() @ keys[p * 128 : (p + 1) * 128].int().T for p in range(4)]
            )
            q_device, k_device = query.npu(), keys.npu()
            full_result = torch.full((512 * 1024,), 2_000_000_000, dtype=torch.int32, device="npu")
            torch.ops.pspkv_value_probe.qk(q_device, k_device, full_result, rows, True, True)
            full_memory = full_result.cpu()
            full_actual = full_memory[: 4 * rows * 512].reshape(4 * rows, 512)
            interleaved_keys = keys.reshape(4, 8, 16, 128).permute(1, 0, 2, 3).reshape(512, 128)
            full_expected = query.int() @ interleaved_keys.int().T
            full_record = dict(
                kind="qk_keys_layout",
                rows=rows,
                seed=seed,
                max_abs=int((full_actual - full_expected).abs().max()),
                extra_writes=int((full_memory[4 * rows * 512 :] != 2_000_000_000).sum()),
                mismatches_per_row=(full_actual != full_expected).sum(dim=-1).tolist(),
            )
            records.append(full_record)
            print("QK_LAYOUT_CHECK", full_record, flush=True)
            for batched in (False, True):
                if rows == 2 and batched and not args.probe_unsupported:
                    continue
                # Keep a large sentinel region while characterizing ND
                # stride semantics; record every write outside the payload.
                result = torch.full((512 * 1024,), 2_000_000_000, dtype=torch.int32, device="npu")
                torch.ops.pspkv_value_probe.qk(q_device, k_device, result, rows, batched)
                memory = result.cpu()
                active = 4 * rows * 128
                written = (memory != 2_000_000_000).nonzero().flatten()
                actual = memory[:active]
                if batched:
                    actual = actual.reshape(8, rows, 4, 16).permute(2, 1, 0, 3).reshape(4, rows, 128)
                else:
                    actual = actual.reshape(4, rows, 128)
                difference = int((actual - expected).abs().max())
                record = dict(
                    kind="qk_exchange",
                    rows=rows,
                    seed=seed,
                    batched=batched,
                    max_abs=difference,
                    written_count=written.numel(),
                    written_last=int(written[-1]),
                    extra_writes=int((memory[active:] != 2_000_000_000).sum()),
                    mismatches_per_row=(actual != expected).sum(dim=-1).tolist(),
                )
                if batched and difference:
                    full = (query.int() @ keys.int().T).reshape(4 * rows, 32, 16)
                    mapping = []
                    for page in range(4):
                        for row in range(rows):
                            matches = (full == actual[page, row, :16]).all(dim=-1).nonzero().tolist()
                            mapping.append(dict(page=page, row=row, token0_matches=matches))
                    record["mapping"] = mapping
                records.append(record)
                print("QK_EXCHANGE_CHECK", records[-1], flush=True)
                args.output.write_text(json.dumps(dict(passed=difference == 0, cases=records), indent=2) + "\n")
                if not batched:
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    passed = all(r["max_abs"] == 0 and r.get("extra_writes", 0) == 0 for r in records)
    args.output.write_text(
        json.dumps(
            dict(
                passed=passed,
                library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                cases=records,
            ),
            indent=2,
        )
        + "\n"
    )
    print("VALUE_LOAD_VERIFIED" if passed else "VALUE_LOAD_FAILED", len(records), flush=True)
    assert passed, "A layout probe differs from CPU INT32 matmul or writes outside its payload"


if __name__ == "__main__":
    main()
