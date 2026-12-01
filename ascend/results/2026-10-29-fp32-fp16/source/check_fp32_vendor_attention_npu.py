# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check installed vendor attention support and FP32 arithmetic for decode."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu


def reference(q, k, v, scale):
    q = q.cpu().double().reshape(1, 8, 4, 128)
    k, v = k.cpu().double(), v.cpu().double()
    scores = torch.einsum("bhgd,bhtd->bhgt", q, k) * scale
    return torch.einsum("bhgt,bhtd->bhgd", scores.softmax(-1), v).reshape(1, 32, 1, 128)


def call(operator, q, k, v, scale):
    if operator == "infer":
        return torch_npu.npu_fused_infer_attention_score(
            q,
            k,
            v,
            num_heads=32,
            num_key_value_heads=8,
            input_layout="BNSD",
            actual_seq_lengths=[1],
            actual_seq_lengths_kv=[k.shape[2]],
            scale=scale,
        )[0]
    return torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        32,
        "BNSD",
        scale=scale,
        keep_prob=1.0,
        inner_precise=int(operator[-1]),
    )[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(20261029)
    query = torch.randn(1, 32, 1, 128, device="npu")
    key = torch.randn(1, 8, 128, 128, device="npu")
    value = torch.randn_like(key)
    rows = []
    for operator in ("infer", "fusion0", "fusion1", "fusion2"):
        for qdtype, kdtype in (
            (torch.float16, torch.float16),
            (torch.float32, torch.float32),
            (torch.float32, torch.float16),
        ):
            row = {
                "operator": operator,
                "query_dtype": str(qdtype),
                "kv_dtype": str(kdtype),
            }
            try:
                q, k, v = (
                    query.to(qdtype).clone(),
                    key.to(kdtype).clone(),
                    value.to(kdtype).clone(),
                )
                out = call(operator, q, k, v, 128**-0.5)
                actual = out.cpu().double()
                oracle = reference(q, k, v, 128**-0.5)
                row.update(
                    accepted=True,
                    output_dtype=str(out.dtype),
                    random_max_abs_error=(actual - oracle).abs().max().item(),
                )
                if qdtype == torch.float32:
                    errors = []
                    q.zero_()
                    k.zero_()
                    v.zero_()
                    q[..., 0], q[..., 1] = 1 + 2**-12, -1
                    k[:, :, 0, :2] = 1000
                    v[:, :, 0, 0] = 1
                    errors.append(
                        (
                            call(operator, q, k, v, 128**-0.5).cpu().double()
                            - reference(q, k, v, 128**-0.5)
                        )
                        .abs()
                        .max()
                        .item()
                    )
                    q.zero_()
                    k.zero_()
                    v[:, :, :64] = 1 + 2**-12
                    v[:, :, 64:] = -1
                    errors.append(
                        (
                            call(operator, q, k, v, 128**-0.5).cpu().double()
                            - reference(q, k, v, 128**-0.5)
                        )
                        .abs()
                        .max()
                        .item()
                    )
                    row["sensitive_max_abs_errors"] = errors
                    row["fp32_arithmetic_checks_passed"] = (
                        row["random_max_abs_error"] < 3e-6 and max(errors) < 3e-6
                    )
            except RuntimeError as exc:
                row.update(accepted=False, error=str(exc))
            rows.append(row)
            args.output.write_text(
                json.dumps({"cases": rows, "complete": False}, indent=2)
            )
            print({k: v for k, v in row.items() if k != "error"}, flush=True)
    args.output.write_text(json.dumps({"cases": rows, "complete": True}, indent=2))


if __name__ == "__main__":
    main()
