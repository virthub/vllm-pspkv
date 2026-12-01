#!/usr/bin/env python3
"""Disable the model runner's prefill quantize-and-scatter block.

Why: with ``apply_e2e_minimal.py`` in place the attention backend writes the
current step's K/V itself (``_store_current_kv``), for prefill and decode alike.
The runner block that remains is dead and broken on its own: it calls
``_C.quantize_and_scatter_kv`` (the op lives in ``torch.ops.psp_kv``), passes 8
arguments where the schema wants 9 (no ``block_offsets``), and feeds
``self.prefill_kv_scratch`` which nothing ever fills.  Leaving it enabled makes
the first real request die with ``AttributeError: module 'vllm._C' has no
attribute 'quantize_and_scatter_kv'``.

Usage: apply_store_fix.py [--revert]
"""
from __future__ import annotations

import argparse
import pathlib
import shutil

TARGET = pathlib.Path.home() / "pspkv-osdi" / "src" / "vllm" / "v1" / "worker" / "gpu_model_runner.py"

ORIG = (
    "            if self.prefill_kv_scratch is not None "
    "and self.precision_table is not None:\n"
)
PATCHED = (
    "            # PSP-KV: the attention backend writes K/V for every step "
    "(_store_current_kv),\n"
    "            # so this runner-side prefill-only scatter is disabled.\n"
    "            if False:  # noqa: SIM223  (see patches/apply_store_fix.py)\n"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    src = TARGET.read_text()
    if args.revert:
        if PATCHED not in src:
            print("nothing to revert")
            return 0
        TARGET.write_text(src.replace(PATCHED, ORIG))
        print("reverted")
        return 0
    if PATCHED in src:
        print("already patched")
        return 0
    if ORIG not in src:
        raise SystemExit("anchor not found; runner already modified differently")
    backup = TARGET.with_suffix(".py.orig-store")
    if not backup.exists():
        shutil.copy2(TARGET, backup)
    TARGET.write_text(src.replace(ORIG, PATCHED))
    print("disabled runner-side prefill scatter (backup: %s)" % backup.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
