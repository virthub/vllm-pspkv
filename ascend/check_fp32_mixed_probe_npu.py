# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Test SDK mixed FP32-A / FP16-B Matmul without a GM expansion."""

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
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.ops.load_library(str(args.library))
    workspace = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device="npu")
    report = {"supported": False, "fp32_checks_passed": False, "cases": []}
    try:
        for k, n in ((128, 64), (512, 128)):
            a = torch.randn(16, k, dtype=torch.float32, device="npu")
            b = torch.randn(k, n, device="npu").half()
            c = torch.empty(16, n, dtype=torch.float32, device="npu")
            torch.ops.psp_kv_fp32_mixed_probe.matmul(a, b, c, workspace, False)
            actual = c.cpu().double()
            oracle = a.cpu().double() @ b.cpu().double()
            bound = (
                a.cpu().double().abs() @ b.cpu().double().abs()
            ) * k * 2**-23 + 1e-8
            assert torch.all((actual - oracle).abs() <= bound)
            report["cases"].append(
                {"k": k, "n": n, "max_abs_error": (actual - oracle).abs().max().item()}
            )
            for delta in (2**-12, 2**-20):
                a.zero_()
                b.zero_()
                a[:, 0], a[:, 1] = 1 + delta, -1
                b[:2] = 1
                torch.ops.psp_kv_fp32_mixed_probe.matmul(a, b, c, workspace, False)
                assert torch.equal(c.cpu(), torch.full((16, n), delta))
        report.update(supported=True, fp32_checks_passed=True)
    except (RuntimeError, AssertionError) as exc:
        report["error"] = str(exc)
    args.output.write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
