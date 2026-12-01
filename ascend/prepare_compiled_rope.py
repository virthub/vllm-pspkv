# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prepare an isolated plugin registration overlay; never edit installed files."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original = args.source.read_bytes()
    source = original.decode()
    newline = "\r\n" if b"\r\n" in original else "\n"
    needle = (
        'op_name="npu_rotary_embedding",' + newline + "    op_func=rope_forward_oot,"
    )
    if source.count(needle) != 1:
        raise RuntimeError("Plugin registration changed; refusing an ambiguous patch")
    patched = source.replace(
        needle,
        'op_name="npu_rotary_embedding",'
        + newline
        + '    op_func=__import__("pipeline_runtime", '
        'fromlist=["compiled_rope_dispatch"]).compiled_rope_dispatch,',
    ).encode()
    args.output.write_bytes(patched)
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(
            {
                "original_sha256": hashlib.sha256(original).hexdigest(),
                "patched_sha256": hashlib.sha256(patched).hexdigest(),
                "change": "Only the npu_rotary_embedding registered callable changes",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
