#!/usr/bin/env python3
"""Packed-fp4 smoke test: the packed layout is a byte-layout change, so the
adaptive engine's greedy output must be IDENTICAL with and without
PSPKV_PACK_FP4."""
import os
import sys

sys.path.insert(0, "/root/workspace/vllm-pspkv")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_E", "0.01")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams  # noqa: E402

PROMPT = (
    "The history of the printing press begins in the fifteenth century. "
    "Johannes Gutenberg, a goldsmith from Mainz, developed movable type "
    "around the year 1440, an invention that transformed Europe."
) * 6


def run(packed: bool) -> list[int]:
    if packed:
        os.environ["PSPKV_PACK_FP4"] = "1"
    else:
        os.environ.pop("PSPKV_PACK_FP4", None)
    llm = LLM(
        model="Qwen/Qwen3-0.6B",
        attention_backend="PSP_KV",
        block_size=128,
        enforce_eager=True,
        max_model_len=512,
        gpu_memory_utilization=0.6,
        dtype="float16",
        enable_prefix_caching=False,
    )
    tok = llm.get_tokenizer()
    ids = tok(PROMPT, add_special_tokens=False)["input_ids"]
    out = llm.generate(
        [ids],
        SamplingParams(max_tokens=32, temperature=0, ignore_eos=True),
        use_tqdm=False,
    )[0]
    return out.outputs[0].token_ids


import torch  # noqa: E402

unpacked = run(False)
del_ = None
torch.cuda.empty_cache()
packed = run(True)
print("UNPACKED:", unpacked[:10], "...", flush=True)
print("PACKED:  ", packed[:10], "...", flush=True)
print("PACKED_MATCH:", unpacked == packed, flush=True)
