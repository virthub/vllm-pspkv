"""Collect immutable evidence, check it, then render and checksum delivery."""

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

base = Path(__file__).resolve().parent
project = base.parent / "vllm-ascend-decode"
decode = project / "csrc/attention/pspkv_decode"
result = decode / "results/mixed-pbridge-20261129"
assert not result.exists(), result
result.mkdir()
with tarfile.open(base / "delivery-raw.tar.gz") as archive:
    archive.extractall(result, filter="data")

manifest = json.loads((base / "source-r3-sha256.json").read_text())
assert manifest == json.loads((result / "source-sha256.json").read_text())
assert len(manifest) == 42
for name, expected in manifest.items():
    assert hashlib.sha256((project / name).read_bytes()).hexdigest() == expected, name
for name in ("source-final.tar.gz", "changes.patch", "changed-sources.json"):
    shutil.copy2(base / name, result / name)
(result / "inputs").mkdir()
shutil.copy2(base / "sonnet.txt", result / "inputs/sonnet.txt")
for name in ("before-source.tar.gz", "before-sha256.json", "source-r2-final.tar.gz", "source-r2-sha256.json"):
    shutil.copy2(base / name, result / "source-archives" / name)
for path in base.glob("cpu-*.log"):
    shutil.copy2(path, result / "diagnostics" / path.name)
shutil.copy2(base / "cpu-commands.txt", result / "diagnostics/cpu-commands.txt")
for name in ("analyze.py", "analyze-validation.py", "analyze-ablations.py", "audit-model-metadata.py", "render-report.py", "finalize-local.py", "select.py"):
    shutil.copy2(base / name, result / "scripts" / name)

def run(script, arguments, log):
    completed = subprocess.run([sys.executable, str(base / script), *map(str, arguments)],
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (result / log).write_text(completed.stdout)
    print(completed.stdout)
    completed.check_returncode()

run("analyze-validation.py", [result / "diagnostics"], "diagnostics/validation-analysis.log")
run("analyze-ablations.py", [result / "diagnostics"], "diagnostics/ablation-analysis.log")
for folder in ("main", "quality"):
    run("audit-model-metadata.py", [result / folder, "--manifest", result / "source-sha256.json"], folder + "/metadata-audit.log")
run("analyze.py", [result / "main", "--quality-root", result / "quality"], "main/final-analysis.log")
summary = json.loads((result / "main/summary.json").read_text())
assert len(summary["models"]) == len(summary["inverse"]) == 2
assert len(summary["quality"]) == 3 and len(summary["profile"]) == 14
assert all(r["samples"] == 3 for r in summary["profile"])
environment = json.loads((result / "diagnostics/environment-final.json").read_text())
assert all(manifest[name] == value for name, value in environment["source_sha256"].items())
source_check = (result / "diagnostics/final-source-verification.txt").read_text().splitlines()
assert len(source_check) == 42 and all(line.endswith(": OK") for line in source_check)
for folder, name in (("diagnostics", "final"), ("diagnostics", "validation-r3"), ("diagnostics", "screen-r3"),
                     ("main", "model-final"), ("quality", "quality"), ("diagnostics", "profile")):
    assert (result / folder / f"{name}-exit-code").read_text().strip() == "0", (folder, name)
assert (result / "quality/quality-card.txt").read_text().strip() == "1"
report = decode / "MIXED_PBRIDGE_REPORT_20261129.zh-CN.md"
run("render-report.py", [result, report], "diagnostics/report-generation.log")
(result / "documentation").mkdir()
for name in ("README.zh-CN.md", "MIXED_PBRIDGE_20261129.zh-CN.md", "MIXED_PBRIDGE_REPORT_20261129.zh-CN.md"):
    shutil.copy2(decode / name, result / "documentation" / name)
delivery = dict(status="validated", selected="group4_command", flags=1800990623,
                fixed_splits={"B1_32K": 5, "B8_32K": 8}, split_scan=False,
                source_files=42, main_model_configurations=8, inverse_configurations=6,
                quality_configurations=9, quality_rounds=2, quality_output_tokens=192,
                cpu_tests=56, main_npu_checks=6784, bitwise_cases=1800,
                mutation_cases=120, prefix_cases=840,
                library_sha256=environment["library_sha256"])
(result / "delivery.json").write_text(json.dumps(delivery, indent=2) + "\n")
paths = sorted(p for p in result.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
(result / "SHA256SUMS").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p.relative_to(result)) + "\n" for p in paths))
with tarfile.open(base / "delivery-final.tar.gz", "w:gz") as archive:
    archive.add(result, arcname=".")
digest = hashlib.sha256((base / "delivery-final.tar.gz").read_bytes()).hexdigest()
(base / "delivery-final.sha256").write_text(digest + "  delivery-final.tar.gz\n")
print(f"Verified {len(paths)} delivered files; final archive SHA256 {digest}")
