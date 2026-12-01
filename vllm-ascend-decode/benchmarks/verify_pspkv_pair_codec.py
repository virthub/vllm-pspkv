# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independently check pair encoders, certificates, fallbacks and FP32 reconstruction."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def fixtures():
    for rows in (1, 2, 4, 8):
        for exponent in (-145, -120, -100, -60, -49, -48, -32, -8, 0, 8, 32, 48, 49, 60, 100):
            generator = torch.Generator().manual_seed(301130 + rows + exponent)
            for kind in ("normal", "positive", "sparse", "constant"):
                x = torch.randn(rows, 128, generator=generator)
                if kind == "positive":
                    x = x.abs()
                if kind == "sparse":
                    x.zero_()
                    x[:, 13] = 1.0
                if kind == "constant":
                    x.fill_(1.0)
                x *= 2.0**exponent
                for supplied in (False, True):
                    yield dict(kind=kind, exponent=exponent, rows=rows, supplied=supplied, budget=1e-4), x
        for kind in ("zero", "rounding", "power_edge", "nan", "positive_inf", "negative_inf"):
            x = torch.zeros(rows, 128)
            if kind == "rounding":
                x[:] = (torch.arange(128).float() - 63.5) / 64
            if kind == "power_edge":
                x[:, 0] = torch.nextafter(torch.tensor(2.0), torch.tensor(0.0))
                x[:, 1] = 2.0
                x[:, 2] = torch.nextafter(torch.tensor(2.0), torch.tensor(3.0))
                x[:, 3:] = 0.1234567
            if kind in ("nan", "positive_inf", "negative_inf"):
                x.fill_(0.75)
                x[-1, 71] = {"nan": float("nan"), "positive_inf": float("inf"), "negative_inf": -float("inf")}[kind]
            for supplied in (False, True):
                yield dict(kind=kind, exponent=0, rows=rows, supplied=supplied, budget=1e-4), x
        for budget in (0.0, 1e-8, 4e-6, 1e-5):
            x = torch.linspace(-3.0, 3.0, rows * 128).reshape(rows, 128)
            for supplied in (False, True):
                yield dict(kind="strict_budget", exponent=0, rows=rows, supplied=supplied, budget=budget), x
        for factor in (0.5, 2.0):
            x = torch.linspace(0.0, 1.0, rows * 128).reshape(rows, 128)
            yield dict(kind="wrong_supplied_max", rows=rows, supplied=True, budget=1e-4, maximum_factor=factor), x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.library.resolve()))
    bound = float(torch.tensor(4e-6, dtype=torch.float32))
    records = []
    active = {1: 0, 2: 0}
    for index, (case, source) in enumerate(fixtures()):
        rows = source.shape[0]
        source_device = source.npu()
        old_payload = old_scales = None
        for mode in (0, 1, 2):
            # Guard regions must survive even fallback and nonfinite inputs.
            payload_memory = torch.full((2 * rows * 128 + 256,), -113, dtype=torch.int8, device="npu")
            payload = payload_memory[: 2 * rows * 128].reshape(2 * rows, 128)
            stats_memory = torch.full((320,), 2.0e20, dtype=torch.float32, device="npu")
            stats = stats_memory[:256]
            torch.ops.pspkv_pair_probe.encode(
                source_device, payload, stats, mode, case["budget"], case["supplied"], case.get("maximum_factor", 1.0)
            )
            actual, values = payload.cpu(), stats.cpu()
            assert (payload_memory[2 * rows * 128 :].cpu() == -113).all()
            assert (stats_memory[256:].cpu() == 2.0e20).all()
            scales = torch.stack((values[32 : 32 + rows], values[160 : 160 + rows]))
            measured = float(values[248])
            certified = mode != 0 and measured == -bound
            if certified:
                active[mode] += 1
            if mode == 0:
                old_payload, old_scales = actual, scales
            elif mode == 1 or not certified:
                # This includes strict budgets, scale extremes and NaNs.
                torch.testing.assert_close(actual, old_payload, atol=0, rtol=0)
                torch.testing.assert_close(scales, old_scales, atol=0, rtol=0, equal_nan=True)
            record = dict(**case, mode=mode, analytic_certificate=certified, reported_error=measured)
            if torch.isfinite(source).all() and torch.isfinite(scales).all():
                reconstructed = actual[:rows].float() * scales[0, :, None]
                reconstructed += actual[rows:].float() * scales[1, :, None]
                error = (reconstructed.double() - source.double()).square().sum(dim=-1)
                denominator = source.double().square().sum(dim=-1) + 1e-20
                nmse = float((error / denominator).max())
                record["independent_nmse"] = nmse
                if certified:
                    assert nmse <= bound, record
                    assert nmse <= case["budget"], record
            else:
                assert not certified, record
            if case["budget"] < 1e-5:
                assert not certified, record
            records.append(record)
        if index % 25 == 0:
            print("PAIR_CODEC_CHECK", index, case, active, flush=True)
    assert active[1] > 100 and active[2] > 100, active
    result = dict(
        passed=True,
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        analytic_bound=bound,
        analytic_active=active,
        cases=records,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PAIR_CODEC_VERIFIED", len(records), active, flush=True)


if __name__ == "__main__":
    main()
