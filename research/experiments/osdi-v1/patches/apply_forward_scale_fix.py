#!/usr/bin/env python3
"""Fix the softmax scale lookup in the PSP-KV decode ``forward``.

``PSPKVAttentionImpl.forward`` read ``layer.scale``; this vLLM version's
``Attention`` module has no ``scale`` attribute (the impl stores the value as
``self.scale = float(scale)`` in ``__init__``).  Every decode step therefore
raised ``AttributeError: 'Attention' object has no attribute 'scale'``.

Usage: apply_forward_scale_fix.py [--revert]
"""
from __future__ import annotations

import argparse
import pathlib
import shutil

TARGET = (
    pathlib.Path.home() / "pspkv-osdi" / "src" / "vllm" / "v1" / "attention"
    / "backends" / "psp_kv_attn.py"
)

ORIG = (
    "        # layer.scale may be None; use default scaling factor if so.\n"
    "        softmax_scale = (\n"
    "            layer.scale if layer.scale is not None else (1.0 / (head_size ** 0.5))\n"
    "        )\n"
)
PATCHED = (
    "        # The Attention module has no ``scale`` attribute in this vLLM\n"
    "        # version; the impl keeps the value (set in __init__).\n"
    "        softmax_scale = float(self.scale)\n"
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
        raise SystemExit("anchor not found; forward scale already modified")
    backup = TARGET.with_suffix(".py.orig-fwdscale")
    if not backup.exists():
        shutil.copy2(TARGET, backup)
    TARGET.write_text(src.replace(ORIG, PATCHED))
    print("forward softmax_scale now read from impl (backup: %s)" % backup.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
