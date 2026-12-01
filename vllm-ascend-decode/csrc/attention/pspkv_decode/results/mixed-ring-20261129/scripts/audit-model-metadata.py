"""Require the intended model, policy, binary and source on every valid row."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("--manifest", type=Path, required=True)
args = parser.parse_args()
manifest = json.loads(args.manifest.read_text())
expected_old = "91163223b3414d153085754d3c473008402fa81a3f31bad788f86a70477fc40b"
environment = json.loads((args.root.parent / "diagnostics/environment-final.json").read_text())
expected_new = environment["library_sha256"]["libpspkv-mixed-cube.so"]
selected = (args.root.parent / "diagnostics/selected-preset.txt").read_text().strip()
files = sorted(args.root.glob("model-*.json")) + sorted(args.root.glob("audit-*.json")) + sorted(args.root.glob("quality-*-*.json"))
assert len(files) == (14 if args.root.name == "main" else 9), (args.root, len(files))
for path in files:
    d = json.loads(path.read_text())
    assert d["validation"]["eligible_for_speedup"], path
    assert d["model"] == "/models/Qwen3-1.7B" and d["graph"], path
    assert d["kv_nmse"] == 5e-5 and d["q_nmse"] == d["p_nmse"] == 1e-4, path
    assert d["prefill_engine"] == "native", path
    assert all(manifest[name] == value for name, value in d["source_sha256"].items()), path
    assert d["splits"] == (8 if d["batch"] == 8 else 5), path
    if d["variant"] == "previous_int8":
        assert d["library_sha256"] == expected_old and d["cube_optimization"] == "group4_command", path
    elif d["variant"].startswith("optimized"):
        assert d["library_sha256"] == expected_new and d["cube_optimization"] == selected, path
    if d["variant"] != "native":
        assert d["prefill_writer"] == "direct", path
    if path.name.startswith("quality-"):
        assert d["decode_logprobs"] and d["output_tokens"] == 192 and len(d["records"]) == 2, path
    else:
        assert not d["decode_logprobs"] and d["input_tokens"] == 32768, path
        assert d["output_tokens"] == 32 and len(d["records"]) == 3, path
        assert d["kv_bytes"] == (32 if d["batch"] == 8 else 8) * 1024**3, path
print(f"All {len(files)} model files have the intended metadata and passed runtime admission.")
