# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize diagnostic-only actor stages. Never infer full-model shares."""

import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path


def interval_overlap_fraction(interval, other):
    start, end = interval
    begin, finish = other
    if end <= start or finish < begin:
        raise ValueError("Invalid positive-duration sample interval")
    return max(0, min(end, finish) - max(start, begin)) / (end - start)


def summarize(profile):
    by_actor = {(r["core"], r["role"]): r for r in profile["records"]}
    if len(by_actor) != len(profile["records"]):
        raise ValueError("Duplicate actor records")
    actors = []
    for role in ("aiv0", "aiv1", "aic"):
        records = [r for r in profile["records"] if r["role"] == role]
        if not records:
            raise ValueError("Missing actor")
        totals, counts = Counter(), Counter()
        for record in records:
            for stage, value in record["stages"].items():
                totals[stage] += value["total_us"]
                counts[stage] += value["count"]
        span = sum(r["span_us"] for r in records)
        for stage, count in counts.items():
            if count:
                actors.append(
                    dict(
                        role=role,
                        stage=stage,
                        count=count,
                        total_us=totals[stage],
                        per_call_us=totals[stage] / count,
                        fraction_of_actor_span_pct=100 * totals[stage] / span,
                    )
                )
    fractions = []
    for (core, role), record in by_actor.items():
        if role != "aiv1":
            continue
        cube = by_actor[core, "aic"]
        for page, query in enumerate(record["events"][2:]):
            value = cube["events"][page]
            if all(query[:2]) and all(value[2:]):
                fractions.append(interval_overlap_fraction(query[:2], value[2:]))
    return dict(
        actors=actors,
        q_i_plus_2_pv_i_overlap=dict(
            samples=len(fractions),
            nonzero=sum(f > 0 for f in fractions),
            mean_query_duration_fraction_pct=100 * sum(fractions) / len(fractions) if fractions else None,
            scope="Instrumented first-job first-eight-page samples only; not uninstrumented utilization",
        ),
    )


def timeline(case, destination):
    profiles = [
        (name, profile)
        for name, profile in case["stage_profiles"].items()
        if name.startswith("selected_int8_pair_qk_pv")
    ]
    # Shared axis across panels. Each actor's absolute system tick is first
    # normalized to that launch's origin; do not stretch faster launches.
    duration = max(
        (
            max(max(event) for r in profile["records"] if r["core"] == 0 for event in r["events"])
            - min(r["begin_tick"] for r in profile["records"] if r["core"] == 0)
        )
        / profile["cycle_frequency_mhz"]
        for _, profile in profiles
    )
    width = 1160
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{160 + 230 * len(profiles)}">',
        '<rect width="100%" height="100%" fill="white"/>',
        "<style>text{font-family:monospace;font-size:12px;fill:#182238}</style>",
        '<text x="20" y="25">Diagnostic timeline: first job, core 0, eight pages; '
        "extra barriers perturb overlap.</text>",
        '<text x="20" y="45">Blue Q prepare; gray relay; orange QK + prefetch; '
        "green PV; purple score-read to P-publish.</text>",
    ]
    for panel, (name, profile) in enumerate(profiles):
        records = {r["role"]: r for r in profile["records"] if r["core"] == 0}
        origin = min(r["begin_tick"] for r in records.values())
        freq = profile["cycle_frequency_mhz"]
        x = lambda tick, origin=origin, freq=freq, duration=duration: 120 + (tick - origin) / freq / duration * 1000
        top = 90 + panel * 230
        elements.append(f'<text x="20" y="{top - 15}">{html.escape(name)}</text>')
        for role, y in (("aiv1", top + 15), ("aic", top + 70), ("aiv0", top + 125)):
            elements.append(f'<text x="20" y="{y + 16}">{role}</text>')
            elements.append(f'<path d="M120,{y + 30} H1120" stroke="#cad0db"/>')
            for page, event in enumerate(records[role]["events"]):
                ranges = (
                    [(event[0], event[1], "#3182ce", "Q"), (event[1], event[2], "#a0aec0", "relay")]
                    if role == "aiv1"
                    else [(event[0], event[1], "#ed8936", "QK"), (event[2], event[3], "#38a169", "PV")]
                    if role == "aic"
                    else [(event[1], event[2], "#9f7aea", "SM/P")]
                )
                for start, finish, color, label in ranges:
                    if not start or finish <= start:
                        continue
                    elements.append(
                        f'<rect x="{x(start):.2f}" y="{y}" width="{x(finish) - x(start):.2f}" '
                        f'height="24" fill="{color}">'
                        f"<title>{role} page {page} {label}: {(finish - start) / freq:.3f} us</title></rect>"
                    )
                    if x(finish) - x(start) > 20:
                        elements.append(f'<text x="{x(start) + 2:.2f}" y="{y + 16}">{page}</text>')
        for tick in range(6):
            elements.append(f'<text x="{120 + tick * 200}" y="{top + 180}">{duration * tick / 5:.1f} us</text>')
    elements.append("</svg>")
    destination.write_text("\n".join(elements))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    rows, records = [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in payload["records"]:
        for name, profile in case["stage_profiles"].items():
            summary = summarize(profile)
            records.append(dict(batch=case["batch"], input_tokens=case["input_tokens"], variant=name, **summary))
            rows.extend(
                dict(batch=case["batch"], input_tokens=case["input_tokens"], variant=name, **actor)
                for actor in summary["actors"]
            )
        timeline(case, args.output.with_name(f"timeline-b{case['batch']}-ctx{case['input_tokens']}.svg"))
    result = dict(
        kind="diagnostic_stage_isolation_not_end_to_end_shares",
        records=records,
        warning="Instrumentation adds PIPE_ALL barriers. Actor totals overlap; do not add percentages across actors.",
    )
    args.output.write_text(json.dumps(result, indent=2))
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for record in records:
        print(record["batch"], record["input_tokens"], record["variant"], record["q_i_plus_2_pv_i_overlap"])


if __name__ == "__main__":
    main()
