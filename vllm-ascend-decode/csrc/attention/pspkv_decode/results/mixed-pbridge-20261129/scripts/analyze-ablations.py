"""Keep each screening run separate; the split is fixed for each workload."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
args = parser.parse_args()
rows = []
for revision, card in (("r1", 4), ("r2b", 1), ("r3", 1)):
    for batch in (1, 8):
        data = json.loads((args.root / f"screen-{revision}-b{batch}.json").read_text())
        record = data["records"][0]
        assert record["batch"] == batch and record["input_tokens"] == 32768
        assert record["splits"] == (5 if batch == 1 else 8)
        base = record["ms"]["selected_int8_pair_qk_pv_group4_prefetch"]
        for name, ms in record["ms"].items():
            if not name.startswith("selected_int8_pair_qk_pv_group4"):
                continue
            rows.append(dict(revision=revision, card=card, batch=batch,
                             splits=record["splits"], preset=name.removeprefix("selected_int8_pair_qk_pv_"),
                             ms=ms, baseline_ms=base, time_reduction_pct=100 * (1 - ms / base)))
(args.root / "ablations.json").write_text(json.dumps(rows, indent=2) + "\n")
for r in rows:
    print(r["revision"], r["batch"], r["preset"], f'{r["ms"]:.6f}', f'{r["time_reduction_pct"]:.3f}%')
