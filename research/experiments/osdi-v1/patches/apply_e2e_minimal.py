#!/usr/bin/env python
"""Minimal engine wiring for the PSP-KV CUDA path (isolated experiment patch).

The 2026-11-14 audit found four gaps that make a real model request impossible
on the CUDA path.  This script applies the *smallest* set of edits that turns
the op-level kernels into an end-to-end decode path, and nothing else:

  1. ``CommonAttentionMetadata`` gains ``block_offsets`` so the variable-stride
     kernels can locate a physical block inside the byte container.
  2. The model runner materialises that table for the fixed 16-bit container
     (``kv_heads * block_size * head_size * 2`` bytes per block, per stream).
  3. The attention backend writes the current step's projected K/V into the
     container (``quantize_and_scatter_kv``) for prefill *and* decode -- the
     kernels themselves are read-only.
  4. The basic format (``format_generation == 0``) reads the compressed pages
     directly (``psp_attention_basic``) instead of dequantising the whole arena
     into a dense staging buffer every step.

Not touched: precision policy, capacity accounting, Ascend paths, kernels.

Usage:
  python apply_e2e_minimal.py --root /path/to/repo [--revert]
"""

import argparse
import shutil
import sys
from pathlib import Path

EDITS = []


def edit(path: str, old: str, new: str, label: str):
    EDITS.append((path, old, new, label))


# ---------------------------------------------------------------- metadata --
edit(
    "vllm/v1/attention/backend.py",
    '    format_generation: int = 1\n'
    '    """0=Basic, 1=Enhanced, 2=BT-KV. Determines which PSP-KV kernel to dispatch."""\n',
    '    format_generation: int = 1\n'
    '    """0=Basic, 1=Enhanced, 2=BT-KV. Determines which PSP-KV kernel to dispatch."""\n'
    '    block_offsets: torch.Tensor | None = None\n'
    '    """(max_num_blocks,) int32 byte offset of each physical block inside the\n'
    '    uint8 KV container.  The PSP-KV kernels address blocks by byte offset\n'
    '    (variable-stride layout), so this table is mandatory for every dispatch."""\n',
    "CommonAttentionMetadata.block_offsets",
)

# ------------------------------------------------------------- model runner --
edit(
    "vllm/v1/worker/gpu_model_runner.py",
    '        self.tma_descriptors = torch.zeros(total_blocks, 16, dtype=torch.uint64, device=self.device)\n',
    '        self.tma_descriptors = torch.zeros(total_blocks, 16, dtype=torch.uint64, device=self.device)\n'
    '\n'
    '        # PSP-KV: byte offset of every physical block inside the KV container.\n'
    '        # The container is fixed-width (16-bit per element): each block owns\n'
    '        # num_kv_heads * block_size * head_size * 2 bytes per K/V stream, so\n'
    '        # the offsets are a plain arithmetic progression for now.  A policy\n'
    '        # that actually shrinks the container must replace this with a\n'
    '        # cumulative sum over the per-block widths.\n'
    '        psp_block_size = int(getattr(self.cache_config, "block_size", 16) or 16)\n'
    '        if psp_block_size != 16:\n'
    '            raise ValueError(\n'
    '                f"PSP-KV kernels assume 16-token blocks, got {psp_block_size}"\n'
    '            )\n'
    '        container_bytes = (\n'
    '            self.num_kv_heads * psp_block_size\n'
    '            * self.model_config.get_head_size() * 2\n'
    '        )\n'
    '        self.block_offsets = (\n'
    '            torch.arange(total_blocks, dtype=torch.int32, device=self.device)\n'
    '            * container_bytes\n'
    '        )\n',
    "runner: block_offsets table",
)

edit(
    "vllm/v1/worker/gpu_model_runner.py",
    '            # ----- PSP-KV Extensions -----\n'
    '            precision_table=self.precision_table,\n'
    '            scale_table=self.scale_table,\n',
    '            # ----- PSP-KV Extensions -----\n'
    '            precision_table=self.precision_table,\n'
    '            block_offsets=getattr(self, "block_offsets", None),\n'
    '            scale_table=self.scale_table,\n',
    "runner: pass block_offsets into metadata",
)

# ---------------------------------------------------------- attention backend --
edit(
    "vllm/v1/attention/backends/psp_kv_attn.py",
    '        meta = attn_metadata.common_metadata\n'
    '\n'
    '        # ===== Prefill detection (safe for CUDA Graph) =====\n',
    '        meta = attn_metadata.common_metadata\n'
    '\n'
    '        # The KV container is a uint8 byte buffer; the kernels address it by\n'
    '        # byte offset, so the typed view must be taken here.\n'
    '        k_cache = kv_cache[0].view(torch.uint8)\n'
    '        v_cache = kv_cache[1].view(torch.uint8)\n'
    '\n'
    '        # The PSP-KV kernels are read-only: the current step\'s projected K/V\n'
    '        # has to reach the container before a page can be read back.  This is\n'
    '        # the write half of the lifecycle and applies to prefill and decode\n'
    '        # alike (slot_mapping already names every live token).\n'
    '        self._store_current_kv(k_cache, v_cache, key, value, meta)\n'
    '\n'
    '        # ===== Prefill detection (safe for CUDA Graph) =====\n',
    "backend: byte view + KV store",
)

edit(
    "vllm/v1/attention/backends/psp_kv_attn.py",
    '        # Unpack key and value caches from unified cache [2, num_blocks, ...].\n'
    '        k_cache = kv_cache[0]\n'
    '        v_cache = kv_cache[1]\n'
    '\n',
    '',
    "backend: drop duplicate cache unpacking",
)

edit(
    "vllm/v1/attention/backends/psp_kv_attn.py",
    '        if format_gen == 0:\n'
    '            # Basic format: staging path. Dequantize the compressed byte buffer\n'
    '            # into a uniform target-precision buffer, then run the transparent\n'
    '            # (uniform) consumer that needs no inner-precision metadata.\n'
    '            num_blocks = meta.precision_table.numel()\n'
    '            block_size = 16  # PSP-KV block size\n'
    '            k_staging = torch.empty(\n'
    '                num_blocks, num_kv_heads, block_size, head_size,\n'
    '                dtype=query.dtype, device=query.device,\n'
    '            )\n'
    '            v_staging = torch.empty_like(k_staging)\n'
    '            scale_table = getattr(meta, "scale_table", None)\n'
    '            if scale_table is None:\n'
    '                scale_table = torch.ones(num_blocks, num_kv_heads,\n'
    '                                         dtype=torch.float32, device=query.device)\n'
    '            ops.psp_dequantize_kv(\n'
    '                k_cache, v_cache, block_offsets, meta.precision_table,\n'
    '                scale_table, num_blocks, num_kv_heads, block_size, head_size,\n'
    '                k_staging, v_staging,\n'
    '            )\n'
    '            ops.psp_attention_uniform(\n'
    '                query, k_staging, v_staging, block_tables, context_lens,\n'
    '                softmax_scale, num_kv_heads, head_size, output,\n'
    '            )\n',
    '        if format_gen == 0:\n'
    '            # Basic format: read the compressed pages in place.  The earlier\n'
    '            # staging variant dequantised the whole arena on every step, which\n'
    '            # makes the decode time independent of the context length and the\n'
    '            # measurement meaningless.\n'
    '            ops.psp_attention_basic(\n'
    '                query,\n'
    '                k_cache,\n'
    '                v_cache,\n'
    '                block_tables,\n'
    '                context_lens,\n'
    '                meta.precision_table,\n'
    '                block_offsets,\n'
    '                softmax_scale,\n'
    '                num_kv_heads,\n'
    '                head_size,\n'
    '                output,\n'
    '            )\n',
    "backend: direct basic-format read",
)

# the store helper itself
STORE_HELPER = '''
    def _store_current_kv(self, k_cache, v_cache, key, value, meta) -> None:
        """Quantise the current step's K/V into the compressed container.

        Prefill and decode both arrive here with the tokens named by
        ``meta.slot_mapping``.  When the runner has not produced the tables (old
        checkpoints, unit tests that stub metadata) the store is skipped rather
        than crashing, so the read path can still be exercised in isolation.
        """
        if key is None or value is None:
            return
        block_offsets = getattr(meta, "block_offsets", None)
        precision_table = getattr(meta, "precision_table", None)
        slot_mapping = getattr(meta, "slot_mapping", None)
        if block_offsets is None or precision_table is None or slot_mapping is None:
            return

        num_tokens = key.shape[0]
        if num_tokens == 0:
            return
        num_kv_heads = key.shape[1]
        head_size = key.shape[2]

        scratch = torch.empty(
            (num_tokens, 2, num_kv_heads, head_size),
            dtype=key.dtype,
            device=key.device,
        )
        scratch[:, 0].copy_(key.reshape(num_tokens, num_kv_heads, head_size))
        scratch[:, 1].copy_(value.reshape(num_tokens, num_kv_heads, head_size))

        scale_table = getattr(meta, "scale_table", None)
        if scale_table is None:
            scale_table = torch.ones(
                block_offsets.numel(), num_kv_heads,
                dtype=torch.float32, device=key.device,
            )
        block_tables = getattr(meta, "block_tables", None)
        if block_tables is None:
            block_tables = meta.block_table_tensor
        if slot_mapping.dtype != torch.int64:
            slot_mapping = slot_mapping.to(torch.int64)

        ops = _get_psp_kv_ops()
        ops.quantize_and_scatter_kv(
            scratch,
            k_cache,
            v_cache,
            block_tables,
            slot_mapping,
            precision_table,
            block_offsets,
            scale_table,
            num_tokens,
        )

    def _prefill_forward(
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    root = Path(args.root).resolve()

    if args.revert:
        for path in {e[0] for e in EDITS}:
            orig = root / (path + ".orig")
            if orig.exists():
                shutil.copy2(orig, root / path)
                print(f"restored {path}")
        return 0

    # unique files get one backup each
    for path in {e[0] for e in EDITS}:
        f = root / path
        backup = root / (path + ".orig")
        if not backup.exists():
            shutil.copy2(f, backup)

    for path, old, new, label in EDITS:
        f = root / path
        text = f.read_text(encoding="utf-8")
        if old not in text:
            print(f"FAIL anchor missing: {label} ({path})", file=sys.stderr)
            return 2
        if text.count(old) != 1:
            print(f"FAIL anchor ambiguous: {label}", file=sys.stderr)
            return 2
        f.write_text(text.replace(old, new), encoding="utf-8")
        print(f"ok   {label}")

    # helper method: insert before the existing _prefill_forward definition
    f = root / "vllm/v1/attention/backends/psp_kv_attn.py"
    text = f.read_text(encoding="utf-8")
    marker = "    def _prefill_forward(\n"
    if text.count(marker) != 1:
        print("FAIL cannot place _store_current_kv", file=sys.stderr)
        return 2
    text = text.replace(marker, STORE_HELPER, 1)
    f.write_text(text, encoding="utf-8")
    print("ok   backend: _store_current_kv helper")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
