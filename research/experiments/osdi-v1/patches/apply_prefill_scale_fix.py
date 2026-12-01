#!/usr/bin/env python3
"""Fix the softmax scale lookup in the PSP-KV prefill fallback.

``PSPKVAttentionImpl._prefill_forward`` read ``layer.scale``, but in this vLLM
version the ``Attention`` layer does not expose a ``scale`` attribute -- the
value lives on the impl (``self.scale = float(scale)`` in
``PSPKVAttentionImpl.__init__``).  The first request therefore died with
``AttributeError: 'Attention' object has no attribute 'scale'``.

Usage: apply_prefill_scale_fix.py [--revert]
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
    "        scale = float(layer.scale) if layer.scale is not None "
    "else (1.0 / (head_size ** 0.5))\n"
)
PATCHED = (
    "        # The Attention module has no ``scale`` attribute in this vLLM\n"
    "        # version; the impl keeps the value (set in __init__).\n"
    "        scale = float(self.scale)\n"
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
        raise SystemExit("anchor not found; prefill fallback already modified")
    backup = TARGET.with_suffix(".py.orig-scale")
    if not backup.exists():
        shutil.copy2(TARGET, backup)
    TARGET.write_text(src.replace(ORIG, PATCHED))
    print("prefill scale now read from impl (backup: %s)" % backup.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
