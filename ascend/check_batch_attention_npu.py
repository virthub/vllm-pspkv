# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise request isolation, mixed batches and padded replay end to end."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import shared_metadata
import torch
import torch_npu  # noqa: F401

from vllm.v1.attention.backends import psp_kv_ascend_batch as batch_ops
from vllm.v1.attention.backends.psp_kv_ascend_strategy import read_strategy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scale-mode",
        default="legacy",
        choices=("legacy", "shared", "page", "group64", "group32"),
    )
    args = parser.parse_args()
    os.environ.update(
        PSPKV_PRECISION="e4m3",
        PSPKV_FORMAT="enhanced",
        PSPKV_KEY_CENTER="1",
        PSPKV_STRATEGY_DECODE_PATH="cube",
        PSPKV_ASCEND_CUBE_LIB=str(args.cube_library),
        PSPKV_ASCEND_SPLITS="4",
        PSPKV_ASCEND_FULL_GRAPH="1",
        PSPKV_FP8_SCALE_MODE=args.scale_mode,
    )
    read_strategy.cache_clear()
    torch.npu.set_device(0)
    torch.manual_seed(20261028)
    tables = torch.tensor([[7, 1, 5], [2, 6, 3]], dtype=torch.int32, device="npu")
    keys = torch.full((10 * 65536,), 85, dtype=torch.uint8, device="npu")
    values = keys.clone()
    owner = None
    shared_metadata.current_owner = lambda: owner
    rows = []
    from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops

    native = load_native_fp8_ops()

    def verify_write(data, slots, selected_tables):
        state = next(iter(batch_ops.STATES.values()))
        expected_k, expected_v = keys.clone(), values.clone()
        for seq in range(data.shape[0]):
            if slots[seq].item() < 0:
                continue
            first = selected_tables[seq, 0].item()
            if state.scales.ndim == 5:
                page, within = divmod(int(slots[seq].item()), 128)
                group = 128 // state.scales.shape[3]
                scale = state.scales[page, :, :, within // group, 0].cpu()
                sources = (
                    data[seq, 28:32].cpu().float() - state.centers[first].cpu(),
                    data[seq, 32:].cpu().float(),
                )
                for stream, source in enumerate(sources):
                    expected = (
                        (source / scale[:, stream, None])
                        .clamp(-448, 448)
                        .to(torch.float8_e4m3fn)
                        .view(torch.uint8)
                    )
                    for head in range(4):
                        address = (
                            int(state.offsets[page].item())
                            + (head * 128 + within) * 128
                        )
                        cache = keys if stream == 0 else values
                        torch.testing.assert_close(
                            cache[address : address + 128].cpu(),
                            expected[head],
                            rtol=0,
                            atol=0,
                        )
                continue
            native.strategy_scatter_kv(
                data[seq : seq + 1, 28:32],
                data[seq : seq + 1, 32:],
                expected_k,
                expected_v,
                slots[seq : seq + 1],
                state.offsets,
                state.scales,
                1,
                False,
                state.centers[first].contiguous(),
            )
        torch.testing.assert_close(keys.cpu(), expected_k.cpu(), atol=0, rtol=0)
        torch.testing.assert_close(values.cpu(), expected_v.cpu(), atol=0, rtol=0)

    def metadata(lengths, counts, slots, decodes):
        nonlocal owner
        cumulative = torch.tensor(counts).cumsum(0).tolist()
        meta = SimpleNamespace(
            num_actual_tokens=sum(counts),
            actual_seq_lengths_q=cumulative,
            seq_lens_list=lengths,
            num_decodes=decodes,
            block_tables=tables[: len(lengths)],
            slot_mapping=slots,
            psp_kv_device_seq_lens=torch.tensor(
                lengths, dtype=torch.int32, device="npu"
            ),
        )
        owner = SimpleNamespace(attn_metadata={"layer": meta}, capturing=False)
        return meta

    def forward(data, meta, out):
        total = data.shape[0]
        return batch_ops.batch_attention(
            data[:, :28].reshape(total, -1),
            data[:, 28:32].reshape(total, -1),
            data[:, 32:].reshape(total, -1),
            keys,
            values,
            meta,
            out,
            128**-0.5,
        )

    def expected(data, lengths, selected_tables):
        state = next(iter(batch_ops.STATES.values()))
        k = keys.cpu().view(10, 4, 128, 128).view(torch.float8_e4m3fn).float()
        v = values.cpu().view(10, 4, 128, 128).view(torch.float8_e4m3fn).float()
        scales = state.scales[:10].cpu()
        if scales.ndim == 5:
            group = 128 // scales.shape[3]
            sk = scales[:, :, 0, :, 0].repeat_interleave(group, dim=2)
            sv = scales[:, :, 1, :, 0].repeat_interleave(group, dim=2)
        else:
            sk = sv = scales[:, :, None].expand(-1, -1, 128)
        k = (k * sk[..., None]).bfloat16().float()
        v = (v * sv[..., None]).bfloat16().float()
        outputs = []
        for seq, length in enumerate(lengths):
            pages = selected_tables[seq, : (length + 127) // 128].cpu().long()
            kk = k[pages].permute(0, 2, 1, 3).reshape(-1, 4, 128)[:length]
            vv = v[pages].permute(0, 2, 1, 3).reshape(-1, 4, 128)[:length]
            kk = kk.repeat_interleave(7, 1).permute(1, 2, 0)
            vv = vv.repeat_interleave(7, 1).permute(1, 0, 2)
            q = data[seq, :28].cpu().float()
            prob = torch.softmax((q[:, None, :] @ kk).squeeze(1) * 128**-0.5, -1)
            outputs.append((prob[:, None, :] @ vv).squeeze(1))
        return torch.stack(outputs)

    # Two different request centers; partial last pages and shuffled physical pages.
    lengths = [127, 255]
    slots = torch.cat(
        [
            (
                tables[i, : ((n + 127) // 128)].long()[:, None] * 128
                + torch.arange(128, device="npu")
            ).flatten()[:n]
            for i, n in enumerate(lengths)
        ]
    )
    data = torch.randn(sum(lengths), 36, 128, device="npu").bfloat16()
    data[:127, 28:32] += 20
    data[127:, 28:32] -= 40
    out = torch.empty(sum(lengths), 3584, dtype=torch.bfloat16, device="npu")
    forward(data, metadata(lengths, lengths, slots, 0), out)
    assert out.isfinite().all()
    state = next(iter(batch_ops.STATES.values()))
    for physical, lo, hi in ((7, 0, 127), (2, 127, 382)):
        torch.testing.assert_close(
            state.centers[physical].cpu(),
            data[lo:hi, 28:32].cpu().mean(0, dtype=torch.float32),
            atol=1e-5,
            rtol=1e-6,
        )
    rows.append({"case": "independent_prefill_centers", "passed": True})
    data = torch.randn(2, 36, 128, device="npu").bfloat16()
    data[0, 28:32] += 20
    data[1, 28:32] -= 40
    lens = [128, 256]
    slots = torch.stack(
        [
            tables[i, (n - 1) // 128].long() * 128 + (n - 1) % 128
            for i, n in enumerate(lens)
        ]
    )
    meta = metadata(lens, [1, 1], slots, 2)
    out = torch.empty(2, 3584, dtype=torch.bfloat16, device="npu")
    forward(data, meta, out)
    verify_write(data, meta.slot_mapping, tables)
    torch.testing.assert_close(
        out.cpu().view(2, 28, 128).float(),
        expected(data, lens, tables),
        atol=0.01,
        rtol=0.01,
    )
    owner = SimpleNamespace(attn_metadata={"layer": meta}, capturing=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward(data, meta, out)
    # Reorder requests while crossing the page boundary in a captured graph.
    tables.copy_(tables.flip(0))
    meta.psp_kv_device_seq_lens.copy_(torch.tensor([257, 129], device="npu").int())
    meta.slot_mapping.copy_(
        torch.stack([tables[0, 2].long() * 128, tables[1, 1].long() * 128])
    )
    data.copy_(data.flip(0))
    graph.replay()
    verify_write(data, meta.slot_mapping, tables)
    torch.testing.assert_close(
        out.cpu().view(2, 28, 128).float(),
        expected(data, [257, 129], tables),
        atol=0.01,
        rtol=0.01,
    )
    rows.append({"case": "reordered_boundary_replay", "passed": True})
    # A padded graph row must not reset a live sequence's page scales.
    state = next(iter(batch_ops.STATES.values()))
    # Make the padded table alias a live page whose scale must be reset.
    # Without the sentinel, duplicate index_copy entries could restore 2.0.
    tables[1, 0] = 3
    state.scales[3].fill_(2)
    before = state.scales.cpu().clone()
    if args.scale_mode == "legacy":
        before[3].fill_(1)
    meta.psp_kv_device_seq_lens[1] = 0
    meta.slot_mapping[1] = -1
    graph.replay()
    if args.scale_mode == "legacy":
        torch.testing.assert_close(state.scales.cpu(), before, atol=0, rtol=0)
    else:
        other = torch.arange(before.shape[0]) != 3
        torch.testing.assert_close(
            state.scales.cpu()[other], before[other], atol=0, rtol=0
        )
        assert (state.scales[3, :, :, 0, 0].cpu() > 0).all()
        assert (state.scales[3, :, :, 0, 0].cpu() < 2).all()
        verify_write(data, meta.slot_mapping, tables)
    torch.testing.assert_close(
        out[:1].cpu().view(1, 28, 128).float(),
        expected(data[:1], [257], tables[:1]),
        atol=0.01,
        rtol=0.01,
    )
    rows.append({"case": "padded_row_isolation", "passed": True})
    # Reuse the completed request's first page for a new prompt, beside decode.
    table_before = tables.clone()
    tables[1].copy_(torch.tensor([7, 4, 8], dtype=torch.int32, device="npu"))
    data = torch.randn(1 + 135, 36, 128, device="npu").bfloat16()
    data[0, 28:32] -= 40
    data[1:, 28:32] += 80
    slots = torch.cat(
        (
            torch.tensor([3 * 128 + 1], dtype=torch.int64, device="npu"),
            (
                tables[1, :2].long()[:, None] * 128 + torch.arange(128, device="npu")
            ).flatten()[:135],
        )
    )
    out = torch.empty(136, 3584, dtype=torch.bfloat16, device="npu")
    meta = metadata([258, 135], [1, 135], slots, 1)
    old_scales = state.scales.cpu().clone()
    old_center = state.centers[2].cpu().clone()
    forward(data, meta, out)
    verify_write(data[:1], meta.slot_mapping[:1], tables[:1])
    torch.testing.assert_close(state.centers[2].cpu(), old_center, atol=0, rtol=0)
    torch.testing.assert_close(
        state.centers[7].cpu(),
        data[1:, 28:32].cpu().mean(0, dtype=torch.float32),
        atol=1e-5,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        out[:1].cpu().view(1, 28, 128).float(),
        expected(data[:1], [258], tables[:1]),
        atol=0.01,
        rtol=0.01,
    )
    active_pages = table_before[0].long().cpu()
    if args.scale_mode != "legacy":
        active_pages = active_pages[active_pages != 3]
    torch.testing.assert_close(
        state.scales.cpu()[active_pages], old_scales[active_pages], atol=0, rtol=0
    )
    rows.append({"case": "mixed_prefill_decode_and_page_reuse", "passed": True})
    args.output.write_text(json.dumps({"passed": True, "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
