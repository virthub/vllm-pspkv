"""Validate the evidence structure independently of printed pass messages."""

import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
args = parser.parse_args()
root = args.root

def read(name):
    return json.loads((root / name).read_text())

group = read("group-r3-exact-full.json")
assert group["passed"] and len(group["checks"]) == 1800
replay = read("group-r3-replay.json")
assert replay["passed"] and len(replay["records"]) == 120
assert len(replay["lifecycle"]) == 10
assert all(r["replays"] == 8 and r["old_page_controls_poisoned_and_untouched"] for r in replay["records"])
for name, record in replay["lifecycle"].items():
    assert record["writer"]["writer_graph_seal_and_new_fp16_tail"]
    scratch = record["scratch"]
    assert scratch["quad_int8_path"] and scratch["page_count"] == 41
    assert scratch["guards_unchanged"] and scratch["scratch_bytes"] == 10 * 1024**2
prefix = read("prefix-r3.json")
assert prefix["passed"] and len(prefix["cases"]) == 840
general = read("verify-r3-full.json")
assert len(general["checks"]) == 6784
for name in replay["lifecycle"]:
    assert general["stream_graph"][name]["scratch"]["quad_int8_path"]
    assert general["stream_graph"][name]["scratch"]["guards_unchanged"]
env = read("environment-r3.json")
assert env["library_sha256"]["libpspkv-mixed-cube-previous.so"] == "99667f9da23a66ecfe1c720af24ceb87d7edbfbab40d9c1af71f831b2c849f70"
assert env["library_sha256"]["libpspkv-mixed-cube.so"] == "91163223b3414d153085754d3c473008402fa81a3f31bad788f86a70477fc40b"
assert env["library_sha256"]["libpspkv-pbridge-r3.so"] == env["library_sha256"]["libpspkv-mixed-cube.so"]
result = dict(passed=True, main_npu_checks=len(general["checks"]),
              bitwise_cases=len(group["checks"]), mutation_cases=len(replay["records"]),
              replays_per_mutation=8, old_controls_poisoned_and_untouched=120,
              lifecycle_presets=len(replay["lifecycle"]), prefix_cases=len(prefix["cases"]),
              libraries=env["library_sha256"])
(root / "validation-summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
