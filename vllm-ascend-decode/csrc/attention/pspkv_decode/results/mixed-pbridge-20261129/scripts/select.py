"""Select with fixed B1/s5 and B8/s8 workloads; no split scan."""

import hashlib
import json
import math
from pathlib import Path

root = Path("/results")
names = (root / "passed-r3-presets.txt").read_text().strip().split(",")[1:]
scores = []
for name in names:
    gains = []
    for batch in (1, 8):
        data = json.loads((root / f"screen-r3-b{batch}.json").read_text())
        case = data["records"][0]
        assert case["batch"] == batch and case["input_tokens"] == 32768
        baseline = case["ms"]["selected_int8_pair_qk_pv_group4_prefetch"]
        candidate = case["ms"]["selected_int8_pair_qk_pv_" + name]
        gains.append(100 * (1 - candidate / baseline))
    scores.append(dict(name=name, time_reduction_pct=gains,
                       score=math.prod(1 / (1 - x / 100) for x in gains) ** 0.5))
selected = max(scores, key=lambda r: r["score"])["name"]
assert all(x > 0 for x in next(r for r in scores if r["name"] == selected)["time_reduction_pct"])
(root / "selection.json").write_text(json.dumps(dict(
    selected=selected, baseline="group4_prefetch", operator_only=True,
    fixed_splits={"B1": 5, "B8": 8}, candidates=scores), indent=2) + "\n")
(root / "selected-preset.txt").write_text(selected + "\n")
lines = []
for name in ("libpspkv-mixed-cube.so", "libpspkv-mixed-cube-previous.so"):
    path = Path("/assets") / name
    lines.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + str(path) + "\n")
(root / "selected-libraries-container.sha256").write_text("".join(lines))
print(json.dumps(dict(selected=selected, candidates=scores), indent=2), flush=True)
