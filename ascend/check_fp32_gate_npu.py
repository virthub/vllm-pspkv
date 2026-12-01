# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Hardware prerequisite: strict FP32 matmul before FP16 KV integration."""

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
    torch.manual_seed(20261029)
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.ops.load_library(str(args.library))
    workspace = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device="npu")
    cases = []
    report = {
        "strict_fp32": True,
        "allow_hf32": torch.npu.matmul.allow_hf32,
        "cases": cases,
        "passed": False,
    }
    for shape in ((16, 128, 64), (16, 512, 128)):
        m, k, n = shape
        for sensitive in (False, True):
            a, b = torch.randn(m, k), torch.randn(k, n)
            if sensitive:
                a.zero_()
                b.zero_()
                a[0, 0], a[0, 1] = 1 + 2**-12, -1
                b[0, 0], b[1, 0] = 1, 1
                a[1, 0], b[0, 1] = 1 + 2**-20, 1 + 2**-20
            reference = a.double() @ b.double()
            an, bn = a.npu(), b.npu()
            output = torch.empty(m, n, dtype=torch.float32, device="npu")
            torch.ops.psp_kv_fp32_probe.matmul(an, bn, output, workspace, False)
            actual = output.cpu().double()
            error = (actual - reference).abs()
            bound = 1e-6 + 8 * torch.finfo(torch.float32).eps * (
                a.double().abs() @ b.double().abs()
            )
            passed = bool(actual.isfinite().all() and (error <= bound).all())
            if sensitive:
                passed = passed and actual[0, 0].item() == 2**-12
            cases.append(
                {
                    "shape": shape,
                    "sensitive": sensitive,
                    "max_abs_error": error.max().item(),
                    "passed": passed,
                }
            )
            args.output.write_text(json.dumps(report, indent=2))
            assert passed, cases[-1]
    report["passed"] = True
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
