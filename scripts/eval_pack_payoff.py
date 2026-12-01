#!/usr/bin/env python3
"""Quantify the packed-fp4 GPU layout's payoff: for each E, the fp4-K group
ratio, the fp4 blocks, and the GPU-cache bytes a packed layout would save."""
import os
import sys

sys.path.insert(0, "/root/workspace/vllm-pspkv")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams  # noqa: E402

MODEL = os.environ.get("PSPKV_EVAL_MODEL", "Qwen/Qwen3-0.6B")
PROMPT = (
    "The history of the printing press begins in the fifteenth century. "
    "Johannes Gutenberg, a goldsmith from Mainz, developed movable type "
    "around the year 1440, an invention that transformed Europe."
) * 6


def main() -> int:
    import torch  # noqa: PLC0415

    tokenizer_prompt_ids = None
    for e in ("0.01", "0.02", "0.05", "0.1"):
        os.environ["PSPKV_ADAPTIVE_E"] = e
        llm = LLM(
            model=MODEL, attention_backend="PSP_KV", block_size=128,
            enforce_eager=True, max_model_len=512, gpu_memory_utilization=0.6,
            dtype="float16", enable_prefix_caching=False,
        )
        tok = llm.get_tokenizer()
        ids = tok(PROMPT, add_special_tokens=False)["input_ids"]
        llm.generate(
            [ids],
            SamplingParams(max_tokens=32, temperature=0, ignore_eos=True),
            use_tqdm=False,
        )
        runner = llm.llm_engine.model_executor.driver_worker.model_runner
        stats = runner.psp_kv_stats(0)
        k_counts = stats.get("k_fmt_counts", {})
        total_blocks = sum(k_counts.values())
        fp4_blocks = k_counts.get("3", 0)
        state = runner.psp_kv_state
        # fp4-K group ratio from the k_fmt_table (all layers, used blocks).
        kft = state.k_fmt_table  # [layers, blocks, kv, groups]
        if kft is not None:
            kft_flat = kft.reshape(-1)
            groups = int(kft_flat.numel())
            fp4_groups = int((kft_flat == 3).sum().item())
        else:
            groups, fp4_groups = 0, 0
        # A packed layout halves the bytes of every fp4 group (16 bytes/group
        # at fp8 width -> 8 bytes packed); K is half the cache, so the cache
        # fraction saved = fp4_group_ratio * 0.5 * 0.5.
        ratio = fp4_groups / groups if groups else 0.0
        print(
            f"E={e}: fp4-K groups {fp4_groups}/{groups} = {ratio*100:.2f}%  "
            f"fp4 blocks {fp4_blocks}/{total_blocks}  "
            f"cache bytes saved by packing ~{ratio*25:.2f}%",
            flush=True,
        )
        del llm
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
