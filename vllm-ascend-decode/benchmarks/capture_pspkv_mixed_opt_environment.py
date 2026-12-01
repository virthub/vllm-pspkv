# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture delivery hashes without initializing or timing an accelerator."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/plugin"))
    parser.add_argument("--assets", type=Path, default=Path("/assets"))
    parser.add_argument("--output", type=Path, default=Path("/results/environment.json"))
    args = parser.parse_args()
    files = [
        "csrc/attention/pspkv_decode/" + name
        for name in (
            "mixed_cube.asc",
            "mixed_cube_worker.h",
            "mixed_cube_vector.h",
            "mixed_cube_stream.h",
            "mixed_cube_dual.h",
            "mixed_cube_timing.h",
            "mixed_cube_softmax.h",
            "mixed_cube_group_worker.h",
            "mixed_cube_group_query.h",
            "mixed_cube_group.h",
            "mixed_cube_group_batch.h",
            "mixed_cube_quad_worker.h",
            "mixed_cube_quad_timing.h",
            "mixed_cube_quad_query.h",
            "mixed_cube_quad.h",
            "mixed_cube_quad_softmax.h",
            "mixed_cube_value_probe.asc",
            "mixed_cube_wait_probe.asc",
            "mixed_cube_pair_guard.h",
            "mixed_cube_pair_probe.asc",
            "mixed_kv.asc",
            "mixed_attention.asc",
            "mixed_prefill_quant.h",
            "mixed_prefill_write.h",
            "build.py",
        )
    ]
    files += ["vllm_ascend/ops/pspkv_mixed.py", "vllm_ascend/attention/pspkv_mixed.py"]
    files += [
        "benchmarks/" + name
        for name in (
            "bench_pspkv_mixed_cube.py",
            "bench_pspkv_mixed_cube_vllm.py",
            "verify_pspkv_mixed_cube.py",
            "verify_pspkv_vscale.py",
            "verify_pspkv_group.py",
            "verify_pspkv_group_pipeline.py",
            "verify_pspkv_quad_prefix.py",
            "verify_pspkv_value_load.py",
            "verify_pspkv_wait_probe.py",
            "verify_pspkv_pair_codec.py",
            "run_pspkv_mixed_cube.sh",
            "run_pspkv_mixed_opt.sh",
            "summarize_pspkv_mixed_opt.py",
            "pspkv_benchmark_validity.py",
        )
    ]
    result = dict(
        platform=platform.platform(),
        python=sys.version,
        executable=sys.executable,
        cann_home=os.environ.get("ASCEND_HOME_PATH"),
        packages={name: importlib.metadata.version(name) for name in ("torch", "torch-npu", "vllm", "vllm-ascend")},
        source_sha256={name: hashlib.sha256((args.root / name).read_bytes()).hexdigest() for name in files},
        library_sha256={file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in args.assets.glob("*.so")},
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["packages"]))


if __name__ == "__main__":
    main()
