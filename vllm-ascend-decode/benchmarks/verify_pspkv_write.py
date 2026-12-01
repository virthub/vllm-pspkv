# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise validation of fused C8 quantize + paged scatter on NPU."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(113)
    torch.ops.load_library(args.library)
    records = []
    for tokens, heads in ((1, 2), (2, 8), (8, 8)):
        for strided in (False, True):
            for index_type in (torch.int32, torch.int64):
                source = torch.randn(tokens, heads * (3 if strided else 2), 128, device="npu").half() * 30
                k, v = source[:, :heads], source[:, heads : 2 * heads]
                if not strided:
                    k, v = k.contiguous(), v.contiguous()
                # Ties, saturation and the largest finite FP16 value are intentional.
                k[0, 0, :8] = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, 127.5, -128.5, 65504], device="npu").half()
                coeffs = [torch.rand(heads, 128, device="npu").half() * 10 + 0.1 for _ in range(4)]
                coeffs[0][0, :8] = 1
                coeffs[1][0, :8] = 0
                ck = torch.full((4, 128, heads, 128), -23, dtype=torch.int8, device="npu")
                cv = ck.clone()
                refk, refv = ck.clone(), cv.clone()
                slot_values = [511, 127, 129, 255, 1, 64, 384, 390][:tokens]
                slots = torch.tensor(slot_values, dtype=index_type, device="npu")
                status = torch.empty(tokens, 8, dtype=torch.int32, device="npu")
                rk = (k * coeffs[0] + coeffs[1]).round().clamp(-128, 127).to(torch.int8)
                rv = (v * coeffs[2] + coeffs[3]).round().clamp(-128, 127).to(torch.int8)
                for row, slot in enumerate(slot_values):
                    refk.view(-1, heads, 128)[slot] = rk[row]
                    refv.view(-1, heads, 128)[slot] = rv[row]
                torch.ops.pspkv_ascend_write.scatter(k, v, ck, cv, *coeffs, slots, status)
                assert torch.equal(ck.cpu(), refk.cpu()), "K must match FP16 torch arithmetic bitwise"
                assert torch.equal(cv.cpu(), refv.cpu()), "V must match FP16 torch arithmetic bitwise"
                assert not status.cpu().any()
                unchanged_k, unchanged_v = ck.clone(), cv.clone()
                slots.fill_(-1)
                torch.ops.pspkv_ascend_write.scatter(k, v, ck, cv, *coeffs, slots, status)
                assert torch.equal(ck.cpu(), unchanged_k.cpu()) and torch.equal(cv.cpu(), unchanged_v.cpu())
                assert (status.cpu() == 1).all()
                slots.fill_(512)
                torch.ops.pspkv_ascend_write.scatter(k, v, ck, cv, *coeffs, slots, status)
                assert torch.equal(ck.cpu(), unchanged_k.cpu()) and torch.equal(cv.cpu(), unchanged_v.cpu())
                assert (status.cpu() == 1).all()
                record = dict(
                    tokens=tokens, heads=heads, strided=strided, index_type=str(index_type), bitwise_equal=True
                )
                records.append(record)
                print("PASS", record, flush=True)
    slots.copy_(torch.tensor(slot_values, dtype=index_type, device="npu"))
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        torch.ops.pspkv_ascend_write.scatter(k, v, ck, cv, *coeffs, slots, status)
    new_slots = [(slot + 1) % 512 for slot in slot_values]
    slots.copy_(torch.tensor(new_slots, dtype=index_type, device="npu"))
    for row, slot in enumerate(new_slots):
        refk.view(-1, heads, 128)[slot] = rk[row]
        refv.view(-1, heads, 128)[slot] = rv[row]
    graph.replay()
    assert torch.equal(ck.cpu(), refk.cpu()) and torch.equal(cv.cpu(), refv.cpu())
    assert not status.cpu().any()
    print("PASS graph replay with changed device slots", flush=True)
    args.output.write_text(json.dumps(dict(cases=records, graph_replay=True), indent=2) + "\n")


if __name__ == "__main__":
    main()
