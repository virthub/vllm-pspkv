# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrate Scalar timestamps around pipe-scoped cross-core waits.

This is a synchronization probe, not an attention speed measurement.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("At least three repetitions are required for the controlled-delay probe")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.library))
    records = []
    for cores in (1, 20):
        result = torch.zeros(cores, 3, 16, dtype=torch.int64, device="npu")
        for delay in (0, 1000, 5000, 20000, 100000):
            for mode in (0, 1, 2):
                samples = []
                for _ in range(args.repeats):
                    result.fill_(-1)
                    torch.ops.pspkv_wait_probe.run(result, delay, mode, cores)
                    data = result.cpu().tolist()
                    for core, actors in enumerate(data):
                        assert actors[0][5] == mode and actors[2][3] == delay
                        assert actors[0][0] > 0 and actors[2][0] > 0
                        assert actors[0][1] - actors[0][0] == actors[0][3]
                        assert actors[0][2] - actors[0][0] == actors[0][4]
                        assert actors[2][1] - actors[2][0] == actors[2][2]
                        assert actors[2][2] >= delay
                        assert actors[0][3] >= 0 and actors[0][4] >= actors[0][3]
                        samples.append(dict(core=core, aic=actors[0], aiv1=actors[2]))
                row = dict(
                    cores=cores,
                    delay_ticks=delay,
                    mode=mode,
                    median_issue_ticks=statistics.median(x["aic"][3] for x in samples),
                    median_completion_ticks=statistics.median(x["aic"][4] for x in samples),
                    samples=samples,
                )
                records.append(row)
                print("WAIT_CALIBRATION", {k: v for k, v in row.items() if k != "samples"}, flush=True)
    summaries = []
    for cores in (1, 20):
        summary = {"cores": cores}
        for mode in (0, 1, 2):
            baseline = next(r for r in records if r["cores"] == cores and r["mode"] == mode and not r["delay_ticks"])
            delayed = next(
                r for r in records if r["cores"] == cores and r["mode"] == mode and r["delay_ticks"] == 100000
            )
            summary[str(mode)] = dict(
                issue_delay_response=(delayed["median_issue_ticks"] - baseline["median_issue_ticks"]) / 100000,
                completion_delay_response=(delayed["median_completion_ticks"] - baseline["median_completion_ticks"])
                / 100000,
            )
        summaries.append(summary)
    # A near-unit delay response is required in BOTH launch geometries. A
    # low natural issue interval cannot be called a low exposed wait unless
    # it is known to respond to the producer's controlled delay.
    validated = {
        name: all(0.8 <= summary[str(mode)][field] <= 1.2 for summary in summaries)
        for name, mode, field in (
            ("natural_scalar_wait_responds_to_delay", 0, "issue_delay_response"),
            ("mte2_scalar_completion_responds_to_delay", 1, "completion_delay_response"),
            ("pipe_all_completion_responds_to_delay", 2, "completion_delay_response"),
        )
    }
    args.output.write_text(
        json.dumps(
            dict(
                kind="wait-timer-calibration; not attention",
                library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                mode_names={0: "no_added_fence", 1: "MTE2_to_S_completion", 2: "PIPE_ALL_completion"},
                validated=validated,
                interpretation=(
                    "Natural Scalar wait timestamps respond to this controlled producer delay; "
                    "attention instrumentation overhead still needs separate measurement."
                    if validated["natural_scalar_wait_responds_to_delay"]
                    else "Natural Scalar issue intervals have NOT been validated as exposed waits. "
                    "Completion-fenced attention traces alter overlap and cannot replace natural stall measurements."
                ),
                summaries=summaries,
                records=records,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
